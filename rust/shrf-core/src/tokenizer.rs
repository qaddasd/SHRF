//! Zero-dependency ByteLevel BPE + added special-tokens tokenizer reading standard HuggingFace
//! `tokenizer.json`, plus lossless byte-fallback mode and streaming UTF-8 token decoding.
use std::alloc::{alloc, dealloc, Layout as AllocLayout};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::slice;

use crate::json::{parse_json, JsonVal};

#[no_mangle]
pub extern "C" fn shrf_tokenizer_abi_version() -> u32 {
    1
}

fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut assigned = [false; 256];
    for b in (33u16..=126).chain(161..=172).chain(174..=255) {
        let ch = char::from_u32(u32::from(b)).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
        assigned[b as usize] = true;
    }
    let mut extra = 256u32;
    for (b, &is_set) in assigned.iter().enumerate() {
        if !is_set {
            let ch = char::from_u32(extra).unwrap();
            b2u[b] = ch;
            u2b.insert(ch, b as u8);
            extra += 1;
        }
    }
    (b2u, u2b)
}

fn cfg_find_type<'a>(cfg: Option<&'a JsonVal>, target: &str) -> Option<&'a JsonVal> {
    let v = cfg?;
    if v.get("type").and_then(JsonVal::as_str) == Some(target) {
        return Some(v);
    }
    for key in ["pretokenizers", "decoders", "normalizers"] {
        if let Some(arr) = v.get(key).and_then(JsonVal::as_arr) {
            for child in arr {
                if let Some(hit) = cfg_find_type(Some(child), target) {
                    return Some(hit);
                }
            }
        }
    }
    None
}

/// Zero-dep UTF-8 scanner matching GPT-2 / `_ByteLevelBPEBackend._SPLIT_RE`:
/// `'[sStTrRmMdD]|'ve|'ll|'re| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+`
fn gpt2_split(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let is_letter = |c: char| c.is_alphabetic();
    let is_digit = |c: char| c.is_numeric();

    while i < n {
        let start_byte = chars[i].0;
        let c0 = chars[i].1;

        // 1. Contractions: '[sStTrRmMdD] | 've | 'll | 're
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1;
            if matches!(
                c1,
                's' | 'S' | 't' | 'T' | 'r' | 'R' | 'm' | 'M' | 'd' | 'D'
            ) {
                let end_byte = if i + 2 < n {
                    chars[i + 2].0
                } else {
                    text.len()
                };
                out.push(text[start_byte..end_byte].to_string());
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1;
                if (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') || (c1 == 'r' && c2 == 'e')
                {
                    let end_byte = if i + 3 < n {
                        chars[i + 3].0
                    } else {
                        text.len()
                    };
                    out.push(text[start_byte..end_byte].to_string());
                    i += 3;
                    continue;
                }
            }
        }

        // Check optional leading space ' ' for branches 2, 3, 4
        let has_sp = c0 == ' ';
        let j0 = if has_sp { i + 1 } else { i };

        // 2.  ?[^\W\d_]+
        if j0 < n && is_letter(chars[j0].1) {
            let mut j = j0 + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            let end_byte = if j < n { chars[j].0 } else { text.len() };
            out.push(text[start_byte..end_byte].to_string());
            i = j;
            continue;
        }

        // 3.  ?\d{1,3}
        if j0 < n && is_digit(chars[j0].1) {
            let mut j = j0 + 1;
            let lim = (j0 + 3).min(n);
            while j < lim && is_digit(chars[j].1) {
                j += 1;
            }
            let end_byte = if j < n { chars[j].0 } else { text.len() };
            out.push(text[start_byte..end_byte].to_string());
            i = j;
            continue;
        }

        // 4.  ?(?:[^\s\w]|_)+  (matches punctuation and underscores, matching Python _SPLIT_RE)
        if j0 < n
            && !chars[j0].1.is_whitespace()
            && !is_letter(chars[j0].1)
            && !is_digit(chars[j0].1)
        {
            let mut j = j0 + 1;
            while j < n
                && !chars[j].1.is_whitespace()
                && !is_letter(chars[j].1)
                && !is_digit(chars[j].1)
            {
                j += 1;
            }
            let end_byte = if j < n { chars[j].0 } else { text.len() };
            out.push(text[start_byte..end_byte].to_string());
            i = j;
            continue;
        }

        // 5. \s+(?!\S)|\s+
        if c0.is_whitespace() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            if j < n && j - i > 1 {
                j -= 1;
            }
            let end_byte = if j < n { chars[j].0 } else { text.len() };
            out.push(text[start_byte..end_byte].to_string());
            i = j;
            continue;
        }

        // Fallback: single char (e.g., standalone '_' or non-letter word char)
        let end_byte = if i + 1 < n {
            chars[i + 1].0
        } else {
            text.len()
        };
        out.push(text[start_byte..end_byte].to_string());
        i += 1;
    }
    out
}

#[derive(Clone, Debug)]
enum NormalizerStep {
    Lowercase,
    Prepend(String),
    ReplaceString(String, String),
}

#[derive(Clone, Debug)]
enum PretokStep {
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    Metaspace {
        replacement: String,
        add_prefix_space: bool,
        split: bool,
    },
    Digits {
        individual: bool,
    },
    SplitString {
        pat: String,
        behavior: String,
        invert: bool,
    },
    SplitGpt2,
}

fn parse_normalizers(cfg: Option<&JsonVal>, out: &mut Vec<NormalizerStep>) {
    let Some(v) = cfg else {
        return;
    };
    match v.get("type").and_then(JsonVal::as_str) {
        Some("Sequence") => {
            if let Some(arr) = v.get("normalizers").and_then(JsonVal::as_arr) {
                for child in arr {
                    parse_normalizers(Some(child), out);
                }
            }
        }
        Some("Lowercase") => out.push(NormalizerStep::Lowercase),
        Some("Prepend") => {
            if let Some(p) = v.get("prepend").and_then(JsonVal::as_str) {
                out.push(NormalizerStep::Prepend(p.to_string()));
            }
        }
        Some("Replace") => {
            if let Some(pat) = v
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(JsonVal::as_str)
            {
                let content = v
                    .get("content")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_string();
                out.push(NormalizerStep::ReplaceString(pat.to_string(), content));
            }
        }
        _ => {}
    }
}

fn parse_pretokenizers(cfg: Option<&JsonVal>, use_byte_level: bool, out: &mut Vec<PretokStep>) {
    let Some(v) = cfg else {
        if use_byte_level {
            out.push(PretokStep::SplitGpt2);
        }
        return;
    };
    match v.get("type").and_then(JsonVal::as_str) {
        Some("Sequence") => {
            if let Some(arr) = v.get("pretokenizers").and_then(JsonVal::as_arr) {
                for child in arr {
                    parse_pretokenizers(Some(child), use_byte_level, out);
                }
            }
        }
        Some("ByteLevel") => {
            let add_prefix_space = v
                .get("add_prefix_space")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let use_regex = v
                .get("use_regex")
                .and_then(JsonVal::as_bool)
                .unwrap_or(true);
            out.push(PretokStep::ByteLevel {
                add_prefix_space,
                use_regex,
            });
        }
        Some("Metaspace") => {
            let replacement = v
                .get("replacement")
                .and_then(JsonVal::as_str)
                .unwrap_or("\u{2581}")
                .to_string();
            let add_prefix_space = match v.get("prepend_scheme").and_then(JsonVal::as_str) {
                Some(s) => s == "always" || s == "first",
                None => v
                    .get("add_prefix_space")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(true),
            };
            let split = v.get("split").and_then(JsonVal::as_bool).unwrap_or(true);
            out.push(PretokStep::Metaspace {
                replacement,
                add_prefix_space,
                split,
            });
        }
        Some("Digits") => {
            let individual = v
                .get("individual_digits")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            out.push(PretokStep::Digits { individual });
        }
        Some("Split") => {
            let behavior = v
                .get("behavior")
                .and_then(JsonVal::as_str)
                .unwrap_or("Isolated")
                .to_string();
            let invert = v.get("invert").and_then(JsonVal::as_bool).unwrap_or(false);
            if let Some(pat) = v
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(JsonVal::as_str)
            {
                out.push(PretokStep::SplitString {
                    pat: pat.to_string(),
                    behavior,
                    invert,
                });
            } else {
                out.push(PretokStep::SplitGpt2);
            }
        }
        _ => {
            if use_byte_level {
                out.push(PretokStep::SplitGpt2);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct BpeData {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    use_byte_level: bool,
    byte_fallback: bool,
    metaspace_replacement: Option<String>,
    metaspace_strip_prefix: bool,
    normalizers: Vec<NormalizerStep>,
    pretokenizers: Vec<PretokStep>,
}

#[derive(Clone, Debug)]
enum TokenizerKind {
    ByteFallback,
    Bpe(Box<BpeData>),
}

#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    kind: TokenizerKind,
    /// Sorted longest-first for greedy longest-match added/special token scanning.
    added_sorted: Vec<(String, u32)>,
    added_set: HashSet<String>,
    special_ids: HashSet<u32>,
    vocab_size: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

impl BpeTokenizer {
    /// Lossless byte-level fallback tokenizer matching Python `UniversalTokenizer()` byte mode:
    /// IDs `0..256` = raw bytes, `256` = `<bos>`, `257` = `<eos>`, `258` = `<pad>`.
    pub fn byte_fallback() -> Self {
        let mut added_sorted = vec![
            ("<bos>".to_string(), 256u32),
            ("<eos>".to_string(), 257u32),
            ("<pad>".to_string(), 258u32),
        ];
        added_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        let added_set: HashSet<String> = added_sorted.iter().map(|(k, _)| k.clone()).collect();
        let special_ids: HashSet<u32> = [256, 257, 258].into_iter().collect();
        Self {
            kind: TokenizerKind::ByteFallback,
            added_sorted,
            added_set,
            special_ids,
            vocab_size: 259,
            bos_token_id: Some(256),
            eos_token_id: Some(257),
            pad_token_id: Some(258),
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let tok_cfg_path = path.parent().map(|p| p.join("tokenizer_config.json"));
        let tok_cfg_bytes = tok_cfg_path.and_then(|p| std::fs::read(p).ok());
        Self::from_json_bytes(&bytes, tok_cfg_bytes.as_deref())
    }

    pub fn from_json_bytes(
        json_bytes: &[u8],
        tokenizer_config_bytes: Option<&[u8]>,
    ) -> Result<Self, String> {
        let root = parse_json(json_bytes)?;
        let model = root
            .get("model")
            .ok_or_else(|| "tokenizer.json missing 'model'".to_string())?;
        let model_type = model.get("type").and_then(JsonVal::as_str).unwrap_or("BPE");
        if model_type != "BPE" {
            return Err(format!(
                "Native BpeTokenizer supports BPE tokenizer.json (got {model_type:?})"
            ));
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(JsonVal::as_obj)
            .ok_or_else(|| "tokenizer.json missing model.vocab".to_string())?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token = HashMap::with_capacity(vocab_obj.len() + 64);
        let mut max_id = 0u32;
        for (tok, id_val) in vocab_obj {
            let tid = id_val
                .as_usize()
                .ok_or_else(|| format!("invalid vocab id for {tok:?}"))?
                as u32;
            vocab.insert(tok.clone(), tid);
            id_to_token.insert(tid, tok.clone());
            max_id = max_id.max(tid);
        }

        let mut added_map: HashMap<String, u32> = HashMap::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(JsonVal::as_arr) {
            for entry in arr {
                let Some(tid) = entry.get("id").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(content) = entry.get("content").and_then(JsonVal::as_str) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                let tid = tid as u32;
                added_map.insert(content.to_string(), tid);
                id_to_token.insert(tid, content.to_string());
                max_id = max_id.max(tid);
                if entry
                    .get("special")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false)
                {
                    special_ids.insert(tid);
                }
            }
        }

        let mut bpe_ranks: HashMap<(String, String), usize> = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(JsonVal::as_arr) {
            bpe_ranks.reserve(merges.len());
            for (rank, item) in merges.iter().enumerate() {
                if let Some(s) = item.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = item.as_arr() {
                    if pair.len() >= 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let norm_cfg = root.get("normalizer");
        let pretok_cfg = root.get("pre_tokenizer");
        let dec_cfg = root.get("decoder");

        let has_bytelevel = cfg_find_type(pretok_cfg, "ByteLevel").is_some()
            || cfg_find_type(dec_cfg, "ByteLevel").is_some();
        let metaspace_pre = cfg_find_type(pretok_cfg, "Metaspace");
        let metaspace_dec = cfg_find_type(dec_cfg, "Metaspace");
        let has_metaspace = metaspace_pre.is_some() || metaspace_dec.is_some();
        let byte_fallback = model
            .get("byte_fallback")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false)
            || cfg_find_type(dec_cfg, "ByteFallback").is_some();

        let use_byte_level = if has_bytelevel {
            true
        } else {
            !(has_metaspace
                || dec_cfg.is_some_and(|v| !matches!(v, JsonVal::Null))
                || byte_fallback
                || (vocab.contains_key("\u{2581}") && !vocab.contains_key("\u{0120}")))
        };

        let ms_cfg = metaspace_dec.or(metaspace_pre);
        let (metaspace_replacement, metaspace_strip_prefix) = if let Some(mc) = ms_cfg {
            let repl = mc
                .get("replacement")
                .and_then(JsonVal::as_str)
                .unwrap_or("\u{2581}")
                .to_string();
            let strip = match mc.get("prepend_scheme").and_then(JsonVal::as_str) {
                Some(s) => s == "always" || s == "first",
                None => mc
                    .get("add_prefix_space")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(true),
            };
            (Some(repl), strip)
        } else if !use_byte_level
            && (vocab.contains_key("\u{2581}") || cfg_find_type(norm_cfg, "Prepend").is_some())
        {
            let rep_dec = cfg_find_type(dec_cfg, "Replace");
            let repl = if rep_dec
                .and_then(|r| r.get("pattern"))
                .and_then(|p| p.get("String"))
                .and_then(JsonVal::as_str)
                == Some("\u{2581}")
                || vocab.contains_key("\u{2581}")
            {
                Some("\u{2581}".to_string())
            } else {
                None
            };
            let strip_dec = cfg_find_type(dec_cfg, "Strip");
            let prepend_norm = cfg_find_type(norm_cfg, "Prepend");
            let strip = (strip_dec
                .and_then(|s| s.get("content"))
                .and_then(JsonVal::as_str)
                == Some(" ")
                && strip_dec
                    .and_then(|s| s.get("start"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(0)
                    > 0)
                || prepend_norm
                    .and_then(|p| p.get("prepend"))
                    .and_then(JsonVal::as_str)
                    == Some("\u{2581}");
            (repl, strip)
        } else {
            (None, false)
        };

        let mut normalizers = Vec::new();
        parse_normalizers(norm_cfg, &mut normalizers);
        let mut pretokenizers = Vec::new();
        parse_pretokenizers(pretok_cfg, use_byte_level, &mut pretokenizers);

        let tok_cfg = tokenizer_config_bytes.and_then(|b| parse_json(b).ok());
        let resolve_special = |field: &str, cands: &[&str]| -> Option<u32> {
            if let Some(ref cfg) = tok_cfg {
                let tok = cfg.get(field).and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("content").and_then(JsonVal::as_str))
                });
                if let Some(t) = tok {
                    if let Some(&id) = added_map.get(t).or_else(|| vocab.get(t)) {
                        return Some(id);
                    }
                }
            }
            for &c in cands {
                if let Some(&id) = added_map.get(c).or_else(|| vocab.get(c)) {
                    return Some(id);
                }
            }
            None
        };

        let bos_token_id = resolve_special("bos_token", &["<|startoftext|>", "<bos>", "<s>"]);
        let eos_token_id = resolve_special(
            "eos_token",
            &["<|im_end|>", "<|endoftext|>", "<eos>", "</s>"],
        );
        let pad_token_id = resolve_special("pad_token", &["<|pad|>", "<pad>"]);

        let mut added_sorted: Vec<(String, u32)> = added_map.into_iter().collect();
        added_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        let added_set: HashSet<String> = added_sorted.iter().map(|(k, _)| k.clone()).collect();
        let vocab_size = if id_to_token.is_empty() {
            0
        } else {
            (max_id as usize) + 1
        };
        let (b2u, u2b) = build_byte_unicode_tables();

        Ok(Self {
            kind: TokenizerKind::Bpe(Box::new(BpeData {
                vocab,
                id_to_token,
                bpe_ranks,
                b2u,
                u2b,
                use_byte_level,
                byte_fallback,
                metaspace_replacement,
                metaspace_strip_prefix,
                normalizers,
                pretokenizers,
            })),
            added_sorted,
            added_set,
            special_ids,
            vocab_size,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    fn apply_normalizers(steps: &[NormalizerStep], text: &str) -> String {
        let mut s = text.to_string();
        for step in steps {
            match step {
                NormalizerStep::Lowercase => s = s.to_lowercase(),
                NormalizerStep::Prepend(p) => {
                    if !s.is_empty() {
                        s = format!("{p}{s}");
                    }
                }
                NormalizerStep::ReplaceString(from, to) => {
                    s = s.replace(from.as_str(), to.as_str());
                }
            }
        }
        s
    }

    fn apply_pretokenizers(steps: &[PretokStep], text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        if steps.is_empty() {
            return vec![text.to_string()];
        }
        let mut pieces = vec![text.to_string()];
        for step in steps {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in &pieces {
                if piece.is_empty() {
                    continue;
                }
                match step {
                    PretokStep::SplitGpt2 => next.extend(gpt2_split(piece)),
                    PretokStep::ByteLevel {
                        add_prefix_space,
                        use_regex,
                    } => {
                        let s = if *add_prefix_space && !piece.starts_with(' ') {
                            format!(" {piece}")
                        } else {
                            piece.clone()
                        };
                        if *use_regex {
                            next.extend(gpt2_split(&s));
                        } else {
                            next.push(s);
                        }
                    }
                    PretokStep::Metaspace {
                        replacement,
                        add_prefix_space,
                        split,
                    } => {
                        let mut t = piece.replace(' ', replacement.as_str());
                        if *add_prefix_space && !t.starts_with(replacement.as_str()) {
                            t = format!("{replacement}{t}");
                        }
                        if *split && !replacement.is_empty() {
                            let rlen = replacement.len();
                            let mut start = 0usize;
                            while start < t.len() {
                                let from = if t[start..].starts_with(replacement.as_str()) {
                                    start + rlen
                                } else {
                                    start
                                };
                                match t[from..].find(replacement.as_str()) {
                                    None => {
                                        if start < t.len() {
                                            next.push(t[start..].to_string());
                                        }
                                        break;
                                    }
                                    Some(rel) => {
                                        let idx = from + rel;
                                        if idx > start {
                                            next.push(t[start..idx].to_string());
                                        }
                                        start = idx;
                                    }
                                }
                            }
                        } else if !t.is_empty() {
                            next.push(t);
                        }
                    }
                    PretokStep::Digits { individual } => {
                        let mut cur = String::new();
                        let mut in_dig = false;
                        for ch in piece.chars() {
                            let d = ch.is_ascii_digit();
                            if d {
                                if *individual {
                                    if !cur.is_empty() {
                                        next.push(std::mem::take(&mut cur));
                                    }
                                    next.push(ch.to_string());
                                    in_dig = false;
                                } else {
                                    if !in_dig && !cur.is_empty() {
                                        next.push(std::mem::take(&mut cur));
                                    }
                                    cur.push(ch);
                                    in_dig = true;
                                }
                            } else {
                                if in_dig && !cur.is_empty() {
                                    next.push(std::mem::take(&mut cur));
                                }
                                cur.push(ch);
                                in_dig = false;
                            }
                        }
                        if !cur.is_empty() {
                            next.push(cur);
                        }
                    }
                    PretokStep::SplitString {
                        pat,
                        behavior,
                        invert,
                    } => {
                        if pat.is_empty() {
                            next.push(piece.clone());
                            continue;
                        }
                        let mut segs: Vec<(String, bool)> = Vec::new();
                        let mut pos = 0usize;
                        while let Some(rel) = piece[pos..].find(pat.as_str()) {
                            let m_start = pos + rel;
                            let m_end = m_start + pat.len();
                            if m_start > pos {
                                segs.push((piece[pos..m_start].to_string(), false));
                            }
                            segs.push((piece[m_start..m_end].to_string(), true));
                            pos = m_end;
                        }
                        if pos < piece.len() {
                            segs.push((piece[pos..].to_string(), false));
                        }
                        if *invert {
                            for seg in &mut segs {
                                seg.1 = !seg.1;
                            }
                        }
                        match behavior.as_str() {
                            "Removed" => {
                                for (s, delim) in segs {
                                    if !delim && !s.is_empty() {
                                        next.push(s);
                                    }
                                }
                            }
                            "MergedWithPrevious" => {
                                let mut prev_delim = false;
                                for (s, delim) in segs {
                                    if s.is_empty() {
                                        continue;
                                    }
                                    if delim && !prev_delim && !next.is_empty() {
                                        next.last_mut().unwrap().push_str(&s);
                                        prev_delim = true;
                                    } else {
                                        next.push(s);
                                        prev_delim = delim;
                                    }
                                }
                            }
                            "MergedWithNext" => {
                                let mut pending = false;
                                for (s, delim) in segs {
                                    if s.is_empty() {
                                        continue;
                                    }
                                    if !delim {
                                        if pending && !next.is_empty() {
                                            next.last_mut().unwrap().push_str(&s);
                                            pending = false;
                                        } else {
                                            next.push(s);
                                        }
                                    } else {
                                        next.push(s);
                                        pending = true;
                                    }
                                }
                            }
                            "Contiguous" => {
                                let mut prev_delim = false;
                                for (s, delim) in segs {
                                    if s.is_empty() {
                                        continue;
                                    }
                                    if delim && prev_delim && !next.is_empty() {
                                        next.last_mut().unwrap().push_str(&s);
                                    } else {
                                        next.push(s);
                                    }
                                    prev_delim = delim;
                                }
                            }
                            _ => {
                                for (s, _) in segs {
                                    if !s.is_empty() {
                                        next.push(s);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            pieces = next;
        }
        pieces
    }

    fn bpe_merge(token: &str, ranks: &HashMap<(String, String), usize>) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() < 2 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(word.len() - 1) {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = ranks.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut next_word = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    next_word.push(merged);
                    i += 2;
                } else {
                    next_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = next_word;
            if word.len() < 2 {
                break;
            }
        }
        word
    }

    fn encode_plain(
        &self,
        chunk: &str,
        cache: &mut HashMap<String, Vec<String>>,
        out: &mut Vec<u32>,
    ) {
        if chunk.is_empty() {
            return;
        }
        match &self.kind {
            TokenizerKind::ByteFallback => {
                for &b in chunk.as_bytes() {
                    out.push(u32::from(b));
                }
            }
            TokenizerKind::Bpe(bpe) => {
                let BpeData {
                    vocab,
                    bpe_ranks,
                    b2u,
                    use_byte_level,
                    byte_fallback,
                    normalizers,
                    pretokenizers,
                    ..
                } = bpe.as_ref();
                let norm = Self::apply_normalizers(normalizers, chunk);
                for piece in Self::apply_pretokenizers(pretokenizers, &norm) {
                    let encoded = if *use_byte_level {
                        piece.as_bytes().iter().map(|&b| b2u[b as usize]).collect()
                    } else {
                        piece
                    };
                    let bpe_toks = if let Some(cached) = cache.get(&encoded) {
                        cached.clone()
                    } else {
                        let merged = Self::bpe_merge(&encoded, bpe_ranks);
                        cache.insert(encoded, merged.clone());
                        merged
                    };
                    for tok in bpe_toks {
                        if let Some(&tid) = vocab.get(&tok) {
                            out.push(tid);
                        } else {
                            for ch in tok.chars() {
                                let cs = ch.to_string();
                                if let Some(&tid) = vocab.get(&cs) {
                                    out.push(tid);
                                } else if *byte_fallback {
                                    let mut buf = [0u8; 4];
                                    for &b in ch.encode_utf8(&mut buf).as_bytes() {
                                        let bt = format!("<0x{b:02X}>");
                                        if let Some(&tid) = vocab.get(&bt) {
                                            out.push(tid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        let mut cache: HashMap<String, Vec<String>> = HashMap::new();
        if self.added_sorted.is_empty() {
            self.encode_plain(text, &mut cache, &mut out);
        } else {
            let mut pos = 0usize;
            while pos < text.len() {
                let mut best: Option<(usize, usize, u32)> = None;
                for (tok, tid) in &self.added_sorted {
                    if tok.is_empty() {
                        continue;
                    }
                    if let Some(rel) = text[pos..].find(tok.as_str()) {
                        let start = pos + rel;
                        let better = match best {
                            None => true,
                            Some((b_start, b_len, _)) => {
                                start < b_start || (start == b_start && tok.len() > b_len)
                            }
                        };
                        if better {
                            best = Some((start, tok.len(), *tid));
                            if start == pos {
                                break;
                            }
                        }
                    }
                }
                match best {
                    None => {
                        self.encode_plain(&text[pos..], &mut cache, &mut out);
                        break;
                    }
                    Some((start, len, tid)) => {
                        if start > pos {
                            self.encode_plain(&text[pos..start], &mut cache, &mut out);
                        }
                        out.push(tid);
                        pos = start + len;
                    }
                }
            }
        }
        if add_eos {
            if let Some(eos) = self.eos_token_id {
                out.push(eos);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        match &self.kind {
            TokenizerKind::ByteFallback => {
                let mut pieces = String::new();
                let mut byte_buf = Vec::new();
                for &tid in ids {
                    if skip_special_tokens && self.special_ids.contains(&tid) {
                        continue;
                    }
                    if tid < 256 {
                        byte_buf.push(tid as u8);
                    } else {
                        if !byte_buf.is_empty() {
                            pieces.push_str(&String::from_utf8_lossy(&byte_buf));
                            byte_buf.clear();
                        }
                        if let Some((tok, _)) = self.added_sorted.iter().find(|(_, id)| *id == tid)
                        {
                            pieces.push_str(tok);
                        }
                    }
                }
                if !byte_buf.is_empty() {
                    pieces.push_str(&String::from_utf8_lossy(&byte_buf));
                }
                pieces
            }
            TokenizerKind::Bpe(bpe) => {
                let BpeData {
                    id_to_token,
                    u2b,
                    use_byte_level,
                    metaspace_replacement,
                    metaspace_strip_prefix,
                    ..
                } = bpe.as_ref();
                let mut pieces = String::new();
                let mut byte_buf: Vec<u8> = Vec::new();
                if *use_byte_level {
                    for &tid in ids {
                        if skip_special_tokens && self.special_ids.contains(&tid) {
                            continue;
                        }
                        let Some(tok) = id_to_token.get(&tid) else {
                            continue;
                        };
                        if self.added_set.contains(tok) {
                            if !byte_buf.is_empty() {
                                pieces.push_str(&String::from_utf8_lossy(&byte_buf));
                                byte_buf.clear();
                            }
                            pieces.push_str(tok);
                        } else {
                            for ch in tok.chars() {
                                if let Some(&b) = u2b.get(&ch) {
                                    byte_buf.push(b);
                                } else {
                                    if !byte_buf.is_empty() {
                                        pieces.push_str(&String::from_utf8_lossy(&byte_buf));
                                        byte_buf.clear();
                                    }
                                    pieces.push(ch);
                                }
                            }
                        }
                    }
                    if !byte_buf.is_empty() {
                        pieces.push_str(&String::from_utf8_lossy(&byte_buf));
                    }
                    return pieces;
                }

                let mut plain_buf = String::new();
                let flush_bytes = |byte_buf: &mut Vec<u8>, plain_buf: &mut String| {
                    if !byte_buf.is_empty() {
                        plain_buf.push_str(&String::from_utf8_lossy(byte_buf));
                        byte_buf.clear();
                    }
                };
                let flush_plain =
                    |byte_buf: &mut Vec<u8>, plain_buf: &mut String, out: &mut String| {
                        flush_bytes(byte_buf, plain_buf);
                        if !plain_buf.is_empty() {
                            let mut seg = std::mem::take(plain_buf);
                            if let Some(ref repl) = metaspace_replacement {
                                seg = seg.replace(repl.as_str(), " ");
                                if *metaspace_strip_prefix && seg.starts_with(' ') {
                                    seg.remove(0);
                                }
                            }
                            out.push_str(&seg);
                        }
                    };

                for &tid in ids {
                    if skip_special_tokens && self.special_ids.contains(&tid) {
                        continue;
                    }
                    let Some(tok) = id_to_token.get(&tid) else {
                        continue;
                    };
                    if self.added_set.contains(tok) {
                        flush_plain(&mut byte_buf, &mut plain_buf, &mut pieces);
                        pieces.push_str(tok);
                    } else if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                        if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                            byte_buf.push(b);
                            continue;
                        }
                        flush_bytes(&mut byte_buf, &mut plain_buf);
                        plain_buf.push_str(tok);
                    } else {
                        flush_bytes(&mut byte_buf, &mut plain_buf);
                        plain_buf.push_str(tok);
                    }
                }
                flush_plain(&mut byte_buf, &mut plain_buf, &mut pieces);
                pieces
            }
        }
    }

    /// Create an incremental streaming UTF-8 decoder for token-by-token CLI / SSE emission.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> TokenStreamDecoder<'_> {
        TokenStreamDecoder {
            tok: self,
            skip_special: skip_special_tokens,
            pending_bytes: Vec::new(),
            emitted_any: false,
        }
    }
}

pub struct TokenStreamDecoder<'a> {
    tok: &'a BpeTokenizer,
    skip_special: bool,
    pending_bytes: Vec<u8>,
    emitted_any: bool,
}

impl<'a> TokenStreamDecoder<'a> {
    fn drain_valid_utf8(&mut self, out: &mut String) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(e) => {
                    let up_to = e.valid_up_to();
                    if up_to > 0 {
                        out.push_str(std::str::from_utf8(&self.pending_bytes[..up_to]).unwrap());
                        self.pending_bytes.drain(..up_to);
                    }
                    if let Some(bad_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending_bytes.drain(..bad_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at tail: keep until next token!
                        break;
                    }
                }
            }
        }
    }

    pub fn push(&mut self, tid: u32) -> String {
        if self.skip_special && self.tok.special_ids.contains(&tid) {
            return String::new();
        }
        let mut out = String::new();
        match &self.tok.kind {
            TokenizerKind::ByteFallback => {
                if tid < 256 {
                    self.pending_bytes.push(tid as u8);
                    self.drain_valid_utf8(&mut out);
                } else {
                    out.push_str(&self.flush());
                    if let Some((s, _)) = self.tok.added_sorted.iter().find(|(_, id)| *id == tid) {
                        out.push_str(s);
                    }
                }
            }
            TokenizerKind::Bpe(bpe) => {
                let BpeData {
                    id_to_token,
                    u2b,
                    use_byte_level,
                    metaspace_replacement,
                    metaspace_strip_prefix,
                    ..
                } = bpe.as_ref();
                let Some(tok) = id_to_token.get(&tid) else {
                    return out;
                };
                if self.tok.added_set.contains(tok) {
                    out.push_str(&self.flush());
                    out.push_str(tok);
                    self.emitted_any = true;
                    return out;
                }
                if *use_byte_level {
                    for ch in tok.chars() {
                        if let Some(&b) = u2b.get(&ch) {
                            self.pending_bytes.push(b);
                        } else {
                            self.drain_valid_utf8(&mut out);
                            out.push(ch);
                        }
                    }
                    self.drain_valid_utf8(&mut out);
                } else if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        self.pending_bytes.push(b);
                        self.drain_valid_utf8(&mut out);
                    } else {
                        out.push_str(&self.flush());
                        out.push_str(tok);
                    }
                } else {
                    out.push_str(&self.flush());
                    let mut seg = tok.clone();
                    if let Some(ref repl) = metaspace_replacement {
                        seg = seg.replace(repl.as_str(), " ");
                        if *metaspace_strip_prefix && !self.emitted_any && seg.starts_with(' ') {
                            seg.remove(0);
                        }
                    }
                    out.push_str(&seg);
                }
            }
        }
        if !out.is_empty() {
            self.emitted_any = true;
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }
}

// ---------- C ABI Exports ----------

fn alloc_tok(tok: BpeTokenizer) -> *mut BpeTokenizer {
    let mem = unsafe { alloc(AllocLayout::new::<BpeTokenizer>()).cast::<BpeTokenizer>() };
    if mem.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        mem.write(tok);
    }
    mem
}

/// Load a HuggingFace `tokenizer.json` from a UTF-8 file path.
///
/// # Safety
/// `path_ptr` must point to `path_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn shrf_tokenizer_load(
    path_ptr: *const u8,
    path_len: usize,
) -> *mut BpeTokenizer {
    if path_ptr.is_null() || path_len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = std::str::from_utf8(slice::from_raw_parts(path_ptr, path_len)) else {
        return std::ptr::null_mut();
    };
    match BpeTokenizer::from_file(Path::new(path_str)) {
        Ok(tok) => alloc_tok(tok),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn shrf_tokenizer_byte_fallback() -> *mut BpeTokenizer {
    alloc_tok(BpeTokenizer::byte_fallback())
}

/// # Safety
/// `tok` must be null or returned once by `shrf_tokenizer_load` / `shrf_tokenizer_byte_fallback`.
#[no_mangle]
pub unsafe extern "C" fn shrf_tokenizer_free(tok: *mut BpeTokenizer) {
    if !tok.is_null() && tok.is_aligned() {
        tok.drop_in_place();
        dealloc(tok.cast::<u8>(), AllocLayout::new::<BpeTokenizer>());
    }
}

/// # Safety
/// `tok` must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_tokenizer_vocab_size(tok: *const BpeTokenizer) -> usize {
    if tok.is_null() || !tok.is_aligned() {
        return 0;
    }
    (&*tok).vocab_size()
}

/// Encode UTF-8 text into `out_ids` (up to `out_cap`). Writes full required token count to `*out_len`.
/// Returns `1` on success, `-2` if `out_cap` is too small, `-1` on invalid arguments.
///
/// # Safety
/// All non-null pointers must be valid and aligned.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_tokenizer_encode(
    tok: *const BpeTokenizer,
    text_ptr: *const u8,
    text_len: usize,
    add_bos: bool,
    add_eos: bool,
    out_ids: *mut u32,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if tok.is_null()
        || !tok.is_aligned()
        || out_len.is_null()
        || !out_len.is_aligned()
        || (text_len > 0 && text_ptr.is_null())
    {
        return -1;
    }
    let text_bytes = if text_len > 0 {
        slice::from_raw_parts(text_ptr, text_len)
    } else {
        &[]
    };
    let Ok(text) = std::str::from_utf8(text_bytes) else {
        return -1;
    };
    let ids = (&*tok).encode(text, add_bos, add_eos);
    *out_len = ids.len();
    if ids.len() > out_cap {
        return -2;
    }
    if !ids.is_empty() {
        if out_ids.is_null() || !out_ids.is_aligned() {
            return -1;
        }
        slice::from_raw_parts_mut(out_ids, ids.len()).copy_from_slice(&ids);
    }
    1
}

/// Decode token IDs into UTF-8 bytes (`out_buf`, capacity `out_cap`). Writes required byte count to `*out_len`.
/// Returns `1` on success, `-2` if `out_cap` is too small, `-1` on invalid arguments.
///
/// # Safety
/// All non-null pointers must be valid and aligned.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_tokenizer_decode(
    tok: *const BpeTokenizer,
    ids_ptr: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if tok.is_null()
        || !tok.is_aligned()
        || out_len.is_null()
        || !out_len.is_aligned()
        || (ids_len > 0 && (ids_ptr.is_null() || !ids_ptr.is_aligned()))
    {
        return -1;
    }
    let ids = if ids_len > 0 {
        slice::from_raw_parts(ids_ptr, ids_len)
    } else {
        &[]
    };
    let text = (&*tok).decode(ids, skip_special_tokens);
    let bytes = text.as_bytes();
    *out_len = bytes.len();
    if bytes.len() > out_cap {
        return -2;
    }
    if !bytes.is_empty() {
        if out_buf.is_null() {
            return -1;
        }
        slice::from_raw_parts_mut(out_buf, bytes.len()).copy_from_slice(bytes);
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_fallback_roundtrip_and_utf8_streaming() {
        let tok = BpeTokenizer::byte_fallback();
        assert_eq!(tok.vocab_size(), 259);
        let text = "Hello Привет 😀!";
        let ids = tok.encode(text, true, true);
        assert_eq!(ids.first(), Some(&256));
        assert_eq!(ids.last(), Some(&257));
        assert_eq!(tok.decode(&ids, true), text);
        assert_eq!(tok.decode(&ids, false), format!("<bos>{text}<eos>"));

        // Stream decoding multi-byte UTF-8 emits valid text without U+FFFD splits!
        let mut sd = tok.stream_decoder(true);
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&sd.push(id));
        }
        streamed.push_str(&sd.flush());
        assert_eq!(streamed, text);
    }

    #[test]
    fn bytelevel_bpe_json_merges_and_special_tokens() {
        let (b2u, _) = build_byte_unicode_tables();
        let mut vocab_entries = Vec::new();
        for b in 0u8..=255 {
            let ch = b2u[b as usize];
            let escaped = crate::json::json_escape(&ch.to_string());
            vocab_entries.push(format!("{escaped}:{b}"));
        }
        // Add merged tokens: "he" -> 256, "ll" -> 257, "hello" -> 258, "Ġworld" -> 259
        let g = b2u[b' ' as usize];
        vocab_entries.push("\"he\":256".into());
        vocab_entries.push("\"ll\":257".into());
        vocab_entries.push("\"hel\":258".into());
        vocab_entries.push("\"hell\":259".into());
        vocab_entries.push("\"hello\":260".into());
        vocab_entries.push(format!("\"{g}w\":261"));
        vocab_entries.push(format!("\"{g}wo\":262"));
        vocab_entries.push(format!("\"{g}wor\":263"));
        vocab_entries.push(format!("\"{g}worl\":264"));
        vocab_entries.push(format!("\"{g}world\":265"));
        let json = format!(
            r#"{{
              "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": [
                  "h e", "he l", "hel l", "hell o",
                  "{g} w", "{g}w o", "{g}wo r", "{g}wor l", "{g}worl d"
                ]
              }},
              "added_tokens": [
                {{"id": 266, "content": "<|bos|>", "special": true}},
                {{"id": 267, "content": "<|eos|>", "special": true}}
              ],
              "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
              "decoder": {{"type": "ByteLevel"}}
            }}"#,
            vocab_entries.join(",")
        );
        let tok = BpeTokenizer::from_json_bytes(json.as_bytes(), None).unwrap();
        let ids = tok.encode("<|bos|>hello world!<|eos|>", false, false);
        assert_eq!(ids, vec![266, 260, 265, u32::from(b'!'), 267]);
        assert_eq!(tok.decode(&ids, true), "hello world!");
        assert_eq!(tok.decode(&ids, false), "<|bos|>hello world!<|eos|>");

        // Empty added_tokens content must not infinite-loop; underscores & spaces must roundtrip
        let json_empty = format!(
            r#"{{
              "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}},
              "added_tokens": [{{"id": 266, "content": "", "special": true}}],
              "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
              "decoder": {{"type": "ByteLevel"}}
            }}"#,
            vocab_entries.join(",")
        );
        let tok2 = BpeTokenizer::from_json_bytes(json_empty.as_bytes(), None).unwrap();
        let code = "def my_func(a_b):   return _x";
        let c_ids = tok2.encode(code, false, false);
        assert_eq!(tok2.decode(&c_ids, true), code);
    }
}
