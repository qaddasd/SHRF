//! Zero-dependency ByteLevel BPE + added special-tokens tokenizer reading standard HuggingFace
//! `tokenizer.json`, plus lossless byte-fallback mode and streaming UTF-8 token decoding.
use std::alloc::{alloc, dealloc, Layout as AllocLayout};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::slice;
use std::sync::Mutex;

use crate::ffi::{disjoint_bytes, ffi_guard, valid_ptr, valid_span};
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
/// `'(?:[sStTmMdD]|ve|VE|ll|LL|re|RE)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+`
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

        // 1. Contractions: 2-char ('ve|'VE|'ll|'LL|'re|'RE) checked before 1-char ('[sStTmMdD]).
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1;
            if i + 2 < n {
                let c2 = chars[i + 2].1;
                if matches!(
                    (c1, c2),
                    ('v', 'e') | ('V', 'E') | ('l', 'l') | ('L', 'L') | ('r', 'e') | ('R', 'E')
                ) {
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
            if matches!(c1, 's' | 'S' | 't' | 'T' | 'm' | 'M' | 'd' | 'D') {
                let end_byte = if i + 2 < n {
                    chars[i + 2].0
                } else {
                    text.len()
                };
                out.push(text[start_byte..end_byte].to_string());
                i += 2;
                continue;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrependScheme {
    Always,
    First,
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitBehavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl SplitBehavior {
    fn parse(raw: &str) -> Result<Self, String> {
        let norm: String = raw
            .chars()
            .filter(|&c| c != '_')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "removed" => Ok(Self::Removed),
            "isolated" => Ok(Self::Isolated),
            "mergedwithprevious" => Ok(Self::MergedWithPrevious),
            "mergedwithnext" => Ok(Self::MergedWithNext),
            "contiguous" => Ok(Self::Contiguous),
            _ => Err(format!("unsupported Split behavior: {raw:?}")),
        }
    }
}

#[derive(Clone, Debug)]
enum PretokStep {
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    Metaspace {
        replacement: String,
        prepend_scheme: PrependScheme,
        split: bool,
    },
    Digits {
        individual: bool,
    },
    SplitString {
        pat: String,
        behavior: SplitBehavior,
        invert: bool,
    },
    SplitNonWhitespace {
        behavior: SplitBehavior,
        invert: bool,
    },
    SplitWhitespace {
        behavior: SplitBehavior,
        invert: bool,
    },
    SplitGpt2,
}

fn parse_normalizers(cfg: Option<&JsonVal>, out: &mut Vec<NormalizerStep>) -> Result<(), String> {
    let Some(v) = cfg else {
        return Ok(());
    };
    if matches!(v, JsonVal::Null) {
        return Ok(());
    }
    match v.get("type").and_then(JsonVal::as_str) {
        Some("Sequence") => {
            if let Some(arr) = v.get("normalizers").and_then(JsonVal::as_arr) {
                for child in arr {
                    parse_normalizers(Some(child), out)?;
                }
            }
            Ok(())
        }
        Some("Lowercase") => {
            out.push(NormalizerStep::Lowercase);
            Ok(())
        }
        Some("Prepend") => {
            if let Some(p) = v.get("prepend").and_then(JsonVal::as_str) {
                out.push(NormalizerStep::Prepend(p.to_string()));
            }
            Ok(())
        }
        Some("Replace") => {
            let pat_obj = v.get("pattern");
            if let Some(pat) = pat_obj
                .and_then(|p| p.get("String"))
                .and_then(JsonVal::as_str)
            {
                let content = v
                    .get("content")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_string();
                out.push(NormalizerStep::ReplaceString(pat.to_string(), content));
                Ok(())
            } else if let Some(rx) = pat_obj
                .and_then(|p| p.get("Regex"))
                .and_then(JsonVal::as_str)
            {
                Err(format!(
                    "unsupported normalizer Replace Regex pattern: {rx:?}"
                ))
            } else {
                Err("unsupported normalizer Replace pattern".to_string())
            }
        }
        Some(other) => Err(format!("unsupported normalizer type: {other:?}")),
        None => Err("normalizer object missing 'type'".to_string()),
    }
}

fn is_known_gpt2_regex(pat: &str) -> bool {
    pat.contains("'s")
        || pat.contains("'[sS]")
        || pat.contains("(?i:'s")
        || (pat.contains(r"\p{L}") && pat.contains(r"\p{N}"))
}

fn parse_pretokenizers(
    cfg: Option<&JsonVal>,
    use_byte_level: bool,
    out: &mut Vec<PretokStep>,
) -> Result<(), String> {
    let Some(v) = cfg else {
        if use_byte_level {
            out.push(PretokStep::SplitGpt2);
        }
        return Ok(());
    };
    if matches!(v, JsonVal::Null) {
        if use_byte_level {
            out.push(PretokStep::SplitGpt2);
        }
        return Ok(());
    }
    match v.get("type").and_then(JsonVal::as_str) {
        Some("Sequence") => {
            if let Some(arr) = v.get("pretokenizers").and_then(JsonVal::as_arr) {
                for child in arr {
                    parse_pretokenizers(Some(child), use_byte_level, out)?;
                }
            }
            Ok(())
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
            Ok(())
        }
        Some("Metaspace") => {
            let replacement = v
                .get("replacement")
                .and_then(JsonVal::as_str)
                .unwrap_or("\u{2581}")
                .to_string();
            let prepend_scheme = match v.get("prepend_scheme").and_then(JsonVal::as_str) {
                Some("always") => PrependScheme::Always,
                Some("first") => PrependScheme::First,
                Some("never") => PrependScheme::Never,
                Some(other) => {
                    return Err(format!("unsupported Metaspace prepend_scheme: {other:?}"));
                }
                None => {
                    if v.get("add_prefix_space")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(true)
                    {
                        PrependScheme::First
                    } else {
                        PrependScheme::Never
                    }
                }
            };
            let split = v.get("split").and_then(JsonVal::as_bool).unwrap_or(true);
            out.push(PretokStep::Metaspace {
                replacement,
                prepend_scheme,
                split,
            });
            Ok(())
        }
        Some("Digits") => {
            let individual = v
                .get("individual_digits")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            out.push(PretokStep::Digits { individual });
            Ok(())
        }
        Some("Split") => {
            let behavior_raw = v
                .get("behavior")
                .and_then(JsonVal::as_str)
                .unwrap_or("Isolated");
            let behavior = SplitBehavior::parse(behavior_raw)?;
            let invert = v.get("invert").and_then(JsonVal::as_bool).unwrap_or(false);
            let pat_obj = v.get("pattern");
            if let Some(pat) = pat_obj
                .and_then(|p| p.get("String"))
                .and_then(JsonVal::as_str)
            {
                out.push(PretokStep::SplitString {
                    pat: pat.to_string(),
                    behavior,
                    invert,
                });
                Ok(())
            } else if let Some(pat) = pat_obj
                .and_then(|p| p.get("Regex"))
                .and_then(JsonVal::as_str)
            {
                if pat == r"[^\s]+" || pat == r"\S+" {
                    out.push(PretokStep::SplitNonWhitespace { behavior, invert });
                    Ok(())
                } else if pat == r"\s+" {
                    out.push(PretokStep::SplitWhitespace { behavior, invert });
                    Ok(())
                } else if is_known_gpt2_regex(pat) && behavior == SplitBehavior::Isolated && !invert
                {
                    out.push(PretokStep::SplitGpt2);
                    Ok(())
                } else {
                    Err(format!("unsupported Split Regex pattern: {pat:?}"))
                }
            } else {
                Err("Split pre_tokenizer missing pattern.String or pattern.Regex".to_string())
            }
        }
        Some(other) => Err(format!("unsupported pre_tokenizer type: {other:?}")),
        None => Err("pre_tokenizer object missing 'type'".to_string()),
    }
}

const BPE_CACHE_LIMIT: usize = 65_536;
const OOV_SYM: u32 = u32::MAX;

#[derive(Debug)]
struct BpeData {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    char_to_sym: HashMap<char, u32>,
    sym_str: Vec<String>,
    sym_vocab: Vec<Option<u32>>,
    merge_table: HashMap<(u32, u32), (usize, u32)>,
    bpe_cache: Mutex<HashMap<String, Vec<u32>>>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    use_byte_level: bool,
    byte_fallback: bool,
    unk_token_id: Option<u32>,
    metaspace_replacement: Option<String>,
    metaspace_strip_prefix: bool,
    normalizers: Vec<NormalizerStep>,
    pretokenizers: Vec<PretokStep>,
}

impl Clone for BpeData {
    fn clone(&self) -> Self {
        Self {
            vocab: self.vocab.clone(),
            id_to_token: self.id_to_token.clone(),
            char_to_sym: self.char_to_sym.clone(),
            sym_str: self.sym_str.clone(),
            sym_vocab: self.sym_vocab.clone(),
            merge_table: self.merge_table.clone(),
            bpe_cache: Mutex::new(HashMap::new()),
            b2u: self.b2u,
            u2b: self.u2b.clone(),
            use_byte_level: self.use_byte_level,
            byte_fallback: self.byte_fallback,
            unk_token_id: self.unk_token_id,
            metaspace_replacement: self.metaspace_replacement.clone(),
            metaspace_strip_prefix: self.metaspace_strip_prefix,
            normalizers: self.normalizers.clone(),
            pretokenizers: self.pretokenizers.clone(),
        }
    }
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
    /// Index buckets into `added_sorted` keyed by first UTF-8 byte (each bucket longest-first).
    added_by_first_byte: Box<[Vec<usize>; 256]>,
    added_ids: HashSet<u32>,
    special_ids: HashSet<u32>,
    vocab_size: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

fn single_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_none() {
        Some(ch)
    } else {
        None
    }
}

fn build_added_index(added_sorted: &[(String, u32)]) -> Box<[Vec<usize>; 256]> {
    let mut buckets: Vec<Vec<usize>> = (0..256).map(|_| Vec::new()).collect();
    for (idx, (tok, _)) in added_sorted.iter().enumerate() {
        if let Some(&b0) = tok.as_bytes().first() {
            buckets[b0 as usize].push(idx);
        }
    }
    buckets.into_boxed_slice().try_into().expect("256 buckets")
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
        let added_by_first_byte = build_added_index(&added_sorted);
        let added_ids: HashSet<u32> = added_sorted.iter().map(|&(_, id)| id).collect();
        let special_ids: HashSet<u32> = [256, 257, 258].into_iter().collect();
        Self {
            kind: TokenizerKind::ByteFallback,
            added_sorted,
            added_by_first_byte,
            added_ids,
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
            let tid_u = id_val
                .as_usize()
                .ok_or_else(|| format!("invalid vocab id for {tok:?}"))?;
            let tid = u32::try_from(tid_u)
                .map_err(|_| format!("vocab id out of u32 range for {tok:?}: {tid_u}"))?;
            vocab.insert(tok.clone(), tid);
            id_to_token.insert(tid, tok.clone());
            max_id = max_id.max(tid);
        }

        let mut added_map: HashMap<String, u32> = HashMap::new();
        let mut added_ids: HashSet<u32> = HashSet::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(JsonVal::as_arr) {
            for entry in arr {
                let Some(tid_u) = entry.get("id").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Ok(tid) = u32::try_from(tid_u) else {
                    return Err(format!("added_token id out of u32 range: {tid_u}"));
                };
                let Some(content) = entry.get("content").and_then(JsonVal::as_str) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                added_map.insert(content.to_string(), tid);
                added_ids.insert(tid);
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

        // Build integer symbol table + merge table for O(L log L) allocation-free BPE merging.
        let mut sym_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab.len() + 256);
        let mut sym_str: Vec<String> = Vec::with_capacity(vocab.len() + 256);
        let mut sym_vocab: Vec<Option<u32>> = Vec::with_capacity(vocab.len() + 256);
        let mut char_to_sym: HashMap<char, u32> = HashMap::with_capacity(512);
        let intern_sym = |s: &str,
                          sym_to_id: &mut HashMap<String, u32>,
                          sym_str: &mut Vec<String>,
                          sym_vocab: &mut Vec<Option<u32>>,
                          char_to_sym: &mut HashMap<char, u32>,
                          vocab: &HashMap<String, u32>|
         -> Result<u32, String> {
            if let Some(&id) = sym_to_id.get(s) {
                return Ok(id);
            }
            let id = u32::try_from(sym_str.len())
                .map_err(|_| "BPE symbol table exceeds u32 capacity".to_string())?;
            if id == OOV_SYM {
                return Err("BPE symbol table exceeds u32 capacity".to_string());
            }
            let owned = s.to_string();
            let v = vocab.get(s).copied();
            if let Some(ch) = single_char(s) {
                char_to_sym.insert(ch, id);
            }
            sym_to_id.insert(owned.clone(), id);
            sym_str.push(owned);
            sym_vocab.push(v);
            Ok(id)
        };
        for tok in vocab.keys() {
            if single_char(tok).is_some() {
                intern_sym(
                    tok,
                    &mut sym_to_id,
                    &mut sym_str,
                    &mut sym_vocab,
                    &mut char_to_sym,
                    &vocab,
                )?;
            }
        }

        let mut merge_table: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(JsonVal::as_arr) {
            merge_table.reserve(merges.len());
            for (rank, item) in merges.iter().enumerate() {
                let pair_opt: Option<(&str, &str)> = if let Some(s) = item.as_str() {
                    if let Some(rest) = s.strip_prefix("  ") {
                        Some((" ", rest))
                    } else {
                        s.split_once(' ')
                    }
                } else if let Some(pair) = item.as_arr() {
                    if pair.len() >= 2 {
                        pair[0].as_str().zip(pair[1].as_str())
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair_opt {
                    let sa = intern_sym(
                        a,
                        &mut sym_to_id,
                        &mut sym_str,
                        &mut sym_vocab,
                        &mut char_to_sym,
                        &vocab,
                    )?;
                    let sb = intern_sym(
                        b,
                        &mut sym_to_id,
                        &mut sym_str,
                        &mut sym_vocab,
                        &mut char_to_sym,
                        &vocab,
                    )?;
                    let mut merged = String::with_capacity(a.len() + b.len());
                    merged.push_str(a);
                    merged.push_str(b);
                    let sm = intern_sym(
                        &merged,
                        &mut sym_to_id,
                        &mut sym_str,
                        &mut sym_vocab,
                        &mut char_to_sym,
                        &vocab,
                    )?;
                    merge_table.insert((sa, sb), (rank, sm));
                }
            }
        }

        let unk_token_id = model
            .get("unk_token")
            .and_then(JsonVal::as_str)
            .and_then(|u| added_map.get(u).or_else(|| vocab.get(u)).copied());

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
        parse_normalizers(norm_cfg, &mut normalizers)?;
        let mut pretokenizers = Vec::new();
        parse_pretokenizers(pretok_cfg, use_byte_level, &mut pretokenizers)?;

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
        let added_by_first_byte = build_added_index(&added_sorted);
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
                char_to_sym,
                sym_str,
                sym_vocab,
                merge_table,
                bpe_cache: Mutex::new(HashMap::new()),
                b2u,
                u2b,
                use_byte_level,
                byte_fallback,
                unk_token_id,
                metaspace_replacement,
                metaspace_strip_prefix,
                normalizers,
                pretokenizers,
            })),
            added_sorted,
            added_by_first_byte,
            added_ids,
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

    fn apply_split_behavior(
        mut segs: Vec<(String, bool)>,
        behavior: SplitBehavior,
        invert: bool,
        next: &mut Vec<String>,
    ) {
        if invert {
            for seg in &mut segs {
                seg.1 = !seg.1;
            }
        }
        let base = next.len();
        match behavior {
            SplitBehavior::Removed => {
                for (s, delim) in segs {
                    if !delim && !s.is_empty() {
                        next.push(s);
                    }
                }
            }
            SplitBehavior::MergedWithPrevious => {
                let mut prev_delim = false;
                for (s, delim) in segs {
                    if s.is_empty() {
                        continue;
                    }
                    if delim && !prev_delim && next.len() > base {
                        next.last_mut().unwrap().push_str(&s);
                        prev_delim = true;
                    } else {
                        next.push(s);
                        prev_delim = delim;
                    }
                }
            }
            SplitBehavior::MergedWithNext => {
                let mut pending = false;
                for (s, delim) in segs {
                    if s.is_empty() {
                        continue;
                    }
                    if !delim {
                        if pending && next.len() > base {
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
            SplitBehavior::Contiguous => {
                let mut prev_delim = false;
                for (s, delim) in segs {
                    if s.is_empty() {
                        continue;
                    }
                    if delim && prev_delim && next.len() > base {
                        next.last_mut().unwrap().push_str(&s);
                    } else {
                        next.push(s);
                    }
                    prev_delim = delim;
                }
            }
            SplitBehavior::Isolated => {
                for (s, _) in segs {
                    if !s.is_empty() {
                        next.push(s);
                    }
                }
            }
        }
    }

    fn apply_pretokenizers(steps: &[PretokStep], text: &str, is_first_chunk: bool) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        if steps.is_empty() {
            return vec![text.to_string()];
        }
        let mut pieces = vec![text.to_string()];
        for step in steps {
            let mut next = Vec::with_capacity(pieces.len());
            for (piece_idx, piece) in pieces.iter().enumerate() {
                if piece.is_empty() {
                    continue;
                }
                let is_first = is_first_chunk && piece_idx == 0;
                match step {
                    PretokStep::SplitGpt2 => next.extend(gpt2_split(piece)),
                    PretokStep::ByteLevel {
                        add_prefix_space,
                        use_regex,
                    } => {
                        let s = if *add_prefix_space && is_first && !piece.starts_with(' ') {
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
                        prepend_scheme,
                        split,
                    } => {
                        let mut t = piece.replace(' ', replacement.as_str());
                        let do_prepend = match prepend_scheme {
                            PrependScheme::Always => true,
                            PrependScheme::First => is_first,
                            PrependScheme::Never => false,
                        };
                        if do_prepend && !t.starts_with(replacement.as_str()) {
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
                            let d = ch.is_numeric();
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
                        Self::apply_split_behavior(segs, *behavior, *invert, &mut next);
                    }
                    PretokStep::SplitNonWhitespace { behavior, invert } => {
                        let mut segs: Vec<(String, bool)> = Vec::new();
                        let mut start = 0usize;
                        let mut cur_match: Option<bool> = None;
                        for (idx, ch) in piece.char_indices() {
                            let is_m = !ch.is_whitespace();
                            if let Some(prev_m) = cur_match {
                                if prev_m != is_m {
                                    segs.push((piece[start..idx].to_string(), prev_m));
                                    start = idx;
                                    cur_match = Some(is_m);
                                }
                            } else {
                                cur_match = Some(is_m);
                            }
                        }
                        if let Some(prev_m) = cur_match {
                            if start < piece.len() {
                                segs.push((piece[start..].to_string(), prev_m));
                            }
                        }
                        Self::apply_split_behavior(segs, *behavior, *invert, &mut next);
                    }
                    PretokStep::SplitWhitespace { behavior, invert } => {
                        let mut segs: Vec<(String, bool)> = Vec::new();
                        let mut start = 0usize;
                        let mut cur_match: Option<bool> = None;
                        for (idx, ch) in piece.char_indices() {
                            let is_m = ch.is_whitespace();
                            if let Some(prev_m) = cur_match {
                                if prev_m != is_m {
                                    segs.push((piece[start..idx].to_string(), prev_m));
                                    start = idx;
                                    cur_match = Some(is_m);
                                }
                            } else {
                                cur_match = Some(is_m);
                            }
                        }
                        if let Some(prev_m) = cur_match {
                            if start < piece.len() {
                                segs.push((piece[start..].to_string(), prev_m));
                            }
                        }
                        Self::apply_split_behavior(segs, *behavior, *invert, &mut next);
                    }
                }
            }
            pieces = next;
        }
        pieces
    }

    fn emit_fallback_char(bpe: &BpeData, ch: char, out: &mut Vec<u32>) {
        let mut cbuf = [0u8; 4];
        let cs = ch.encode_utf8(&mut cbuf);
        if let Some(&tid) = bpe.vocab.get(cs) {
            out.push(tid);
            return;
        }
        if bpe.byte_fallback {
            for &b in cs.as_bytes() {
                let bt = format!("<0x{b:02X}>");
                if let Some(&tid) = bpe.vocab.get(&bt) {
                    out.push(tid);
                } else if let Some(unk) = bpe.unk_token_id {
                    out.push(unk);
                }
            }
        } else if let Some(unk) = bpe.unk_token_id {
            out.push(unk);
        } else {
            for &b in cs.as_bytes() {
                let bt = format!("<0x{b:02X}>");
                if let Some(&tid) = bpe.vocab.get(&bt) {
                    out.push(tid);
                } else {
                    let mut ubuf = [0u8; 4];
                    let us = bpe.b2u[b as usize].encode_utf8(&mut ubuf);
                    if let Some(&tid) = bpe.vocab.get(us) {
                        out.push(tid);
                    }
                }
            }
        }
    }

    /// O(L log L) doubly-linked-list + min-heap integer-ID BPE matching simultaneous-rank BPE.
    fn bpe_encode_piece(bpe: &BpeData, token: &str) -> Vec<u32> {
        {
            let guard = bpe.bpe_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = guard.get(token) {
                return cached.clone();
            }
        }

        const NONE: usize = usize::MAX;
        let chars: Vec<char> = token.chars().collect();
        let n = chars.len();
        let mut ids = Vec::with_capacity(n);

        if n == 0 {
            return ids;
        }
        if n == 1 {
            let ch = chars[0];
            if let Some(&sid) = bpe.char_to_sym.get(&ch) {
                if let Some(tid) = bpe.sym_vocab[sid as usize] {
                    ids.push(tid);
                } else {
                    Self::emit_fallback_char(bpe, ch, &mut ids);
                }
            } else {
                Self::emit_fallback_char(bpe, ch, &mut ids);
            }
        } else {
            let mut sym: Vec<u32> = chars
                .iter()
                .map(|c| bpe.char_to_sym.get(c).copied().unwrap_or(OOV_SYM))
                .collect();
            let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
            let mut next: Vec<usize> = (0..n)
                .map(|i| if i + 1 == n { NONE } else { i + 1 })
                .collect();
            let mut alive = vec![true; n];
            let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::with_capacity(n);

            for i in 0..(n - 1) {
                let a = sym[i];
                let b = sym[i + 1];
                if a != OOV_SYM && b != OOV_SYM {
                    if let Some(&(r, _)) = bpe.merge_table.get(&(a, b)) {
                        heap.push(Reverse((r, i, i + 1)));
                    }
                }
            }

            let mut merged_nodes: Vec<usize> = Vec::new();
            while let Some(&Reverse((cur_rank, _, _))) = heap.peek() {
                merged_nodes.clear();
                while let Some(&Reverse((r, i, j))) = heap.peek() {
                    if r != cur_rank {
                        break;
                    }
                    heap.pop();
                    if !(alive[i] && alive[j] && next[i] == j) {
                        continue;
                    }
                    let Some(&(actual_r, merged_sym)) = bpe.merge_table.get(&(sym[i], sym[j]))
                    else {
                        continue;
                    };
                    if actual_r != r {
                        continue;
                    }
                    sym[i] = merged_sym;
                    alive[j] = false;
                    let k = next[j];
                    next[i] = k;
                    if k != NONE {
                        prev[k] = i;
                    }
                    merged_nodes.push(i);
                }
                for &i in &merged_nodes {
                    if !alive[i] {
                        continue;
                    }
                    let p = prev[i];
                    if p != NONE && sym[p] != OOV_SYM {
                        if let Some(&(rp, _)) = bpe.merge_table.get(&(sym[p], sym[i])) {
                            heap.push(Reverse((rp, p, i)));
                        }
                    }
                    let k = next[i];
                    if k != NONE && sym[k] != OOV_SYM {
                        if let Some(&(rk, _)) = bpe.merge_table.get(&(sym[i], sym[k])) {
                            heap.push(Reverse((rk, i, k)));
                        }
                    }
                }
            }

            let mut idx = 0usize;
            while idx != NONE {
                let s = sym[idx];
                if s != OOV_SYM {
                    if let Some(tid) = bpe.sym_vocab[s as usize] {
                        ids.push(tid);
                    } else {
                        for ch in bpe.sym_str[s as usize].chars() {
                            Self::emit_fallback_char(bpe, ch, &mut ids);
                        }
                    }
                } else {
                    Self::emit_fallback_char(bpe, chars[idx], &mut ids);
                }
                idx = next[idx];
            }
        }

        {
            let mut guard = bpe.bpe_cache.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= BPE_CACHE_LIMIT {
                guard.clear();
            }
            guard.insert(token.to_string(), ids.clone());
        }
        ids
    }

    fn encode_plain(&self, chunk: &str, is_first_chunk: bool, out: &mut Vec<u32>) {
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
                let norm = Self::apply_normalizers(&bpe.normalizers, chunk);
                for piece in Self::apply_pretokenizers(&bpe.pretokenizers, &norm, is_first_chunk) {
                    let encoded: String = if bpe.use_byte_level {
                        piece
                            .as_bytes()
                            .iter()
                            .map(|&b| bpe.b2u[b as usize])
                            .collect()
                    } else {
                        piece
                    };
                    let piece_ids = Self::bpe_encode_piece(bpe, &encoded);
                    out.extend_from_slice(&piece_ids);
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
        if self.added_sorted.is_empty() {
            self.encode_plain(text, true, &mut out);
        } else {
            let bytes = text.as_bytes();
            let n = bytes.len();
            let mut pos = 0usize;
            let mut scan = 0usize;
            while scan < n {
                let bucket = &self.added_by_first_byte[bytes[scan] as usize];
                let mut hit: Option<(usize, u32)> = None;
                for &idx in bucket {
                    let (ref tok, tid) = self.added_sorted[idx];
                    if bytes[scan..].starts_with(tok.as_bytes()) {
                        hit = Some((tok.len(), tid));
                        break;
                    }
                }
                if let Some((tok_len, tid)) = hit {
                    if scan > pos {
                        self.encode_plain(&text[pos..scan], pos == 0, &mut out);
                    }
                    out.push(tid);
                    pos = scan + tok_len;
                    scan = pos;
                } else {
                    scan += 1;
                }
            }
            if pos < n {
                self.encode_plain(&text[pos..], pos == 0, &mut out);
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
                        if self.added_ids.contains(&tid) {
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
                let mut first_seg = true;
                let flush_bytes = |byte_buf: &mut Vec<u8>, plain_buf: &mut String| {
                    if !byte_buf.is_empty() {
                        plain_buf.push_str(&String::from_utf8_lossy(byte_buf));
                        byte_buf.clear();
                    }
                };
                let flush_plain = |byte_buf: &mut Vec<u8>,
                                   plain_buf: &mut String,
                                   out: &mut String,
                                   first_seg: &mut bool| {
                    flush_bytes(byte_buf, plain_buf);
                    if !plain_buf.is_empty() {
                        let mut seg = std::mem::take(plain_buf);
                        if let Some(ref repl) = metaspace_replacement {
                            seg = seg.replace(repl.as_str(), " ");
                            if *first_seg && *metaspace_strip_prefix && seg.starts_with(' ') {
                                seg.remove(0);
                            }
                        }
                        out.push_str(&seg);
                        *first_seg = false;
                    }
                };

                for &tid in ids {
                    if skip_special_tokens && self.special_ids.contains(&tid) {
                        continue;
                    }
                    let Some(tok) = id_to_token.get(&tid) else {
                        continue;
                    };
                    if self.added_ids.contains(&tid) {
                        flush_plain(&mut byte_buf, &mut plain_buf, &mut pieces, &mut first_seg);
                        pieces.push_str(tok);
                        first_seg = false;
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
                flush_plain(&mut byte_buf, &mut plain_buf, &mut pieces, &mut first_seg);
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
                if self.tok.added_ids.contains(&tid) {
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
                            out.push_str(&self.flush());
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
    ffi_guard!(std::ptr::null_mut(), {
        if path_len == 0 || !valid_span(path_ptr, path_len) {
            return std::ptr::null_mut();
        }
        let Ok(path_str) = std::str::from_utf8(slice::from_raw_parts(path_ptr, path_len)) else {
            return std::ptr::null_mut();
        };
        match BpeTokenizer::from_file(Path::new(path_str)) {
            Ok(tok) => alloc_tok(tok),
            Err(_) => std::ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub extern "C" fn shrf_tokenizer_byte_fallback() -> *mut BpeTokenizer {
    ffi_guard!(std::ptr::null_mut(), {
        alloc_tok(BpeTokenizer::byte_fallback())
    })
}

/// # Safety
/// `tok` must be null or returned once by `shrf_tokenizer_load` / `shrf_tokenizer_byte_fallback`.
#[no_mangle]
pub unsafe extern "C" fn shrf_tokenizer_free(tok: *mut BpeTokenizer) {
    ffi_guard!((), {
        if valid_ptr(tok) {
            tok.drop_in_place();
            dealloc(tok.cast::<u8>(), AllocLayout::new::<BpeTokenizer>());
        }
    })
}

/// # Safety
/// `tok` must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_tokenizer_vocab_size(tok: *const BpeTokenizer) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(tok) {
            return 0;
        }
        (&*tok).vocab_size()
    })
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
    ffi_guard!(-1, {
        if !valid_ptr(tok)
            || !valid_ptr(out_len)
            || !valid_span(text_ptr, text_len)
            || (out_cap > 0 && !out_ids.is_null() && !valid_span(out_ids, out_cap))
        {
            return -1;
        }
        let out_len_bytes = std::mem::size_of::<usize>();
        if !disjoint_bytes(text_ptr, text_len, out_len.cast::<u8>(), out_len_bytes) {
            return -1;
        }
        if out_cap > 0 && !out_ids.is_null() {
            let Some(out_ids_bytes) = out_cap.checked_mul(std::mem::size_of::<u32>()) else {
                return -1;
            };
            if !disjoint_bytes(text_ptr, text_len, out_ids.cast::<u8>(), out_ids_bytes)
                || !disjoint_bytes(
                    out_ids.cast::<u8>(),
                    out_ids_bytes,
                    out_len.cast::<u8>(),
                    out_len_bytes,
                )
            {
                return -1;
            }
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
            if !valid_span(out_ids, ids.len()) {
                return -1;
            }
            slice::from_raw_parts_mut(out_ids, ids.len()).copy_from_slice(&ids);
        }
        1
    })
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
    ffi_guard!(-1, {
        if !valid_ptr(tok)
            || !valid_ptr(out_len)
            || !valid_span(ids_ptr, ids_len)
            || (out_cap > 0 && !out_buf.is_null() && !valid_span(out_buf, out_cap))
        {
            return -1;
        }
        let Some(ids_bytes) = ids_len.checked_mul(std::mem::size_of::<u32>()) else {
            return -1;
        };
        let out_len_bytes = std::mem::size_of::<usize>();
        if !disjoint_bytes(
            ids_ptr.cast::<u8>(),
            ids_bytes,
            out_len.cast::<u8>(),
            out_len_bytes,
        ) {
            return -1;
        }
        if out_cap > 0
            && !out_buf.is_null()
            && (!disjoint_bytes(ids_ptr.cast::<u8>(), ids_bytes, out_buf, out_cap)
                || !disjoint_bytes(out_buf, out_cap, out_len.cast::<u8>(), out_len_bytes))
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
            if !valid_span(out_buf, bytes.len()) {
                return -1;
            }
            slice::from_raw_parts_mut(out_buf, bytes.len()).copy_from_slice(bytes);
        }
        1
    })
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

    #[test]
    fn bpe_contraction_metaspace_unk_merges_and_stream_flush() {
        // 1. "you're" contraction split -> ["you", "'re"]
        let pieces = gpt2_split("you're we've they'll YOU'RE");
        assert_eq!(
            pieces,
            vec!["you", "'re", " we", "'ve", " they", "'ll", " YOU", "'RE"]
        );

        // 2. Metaspace prepend_scheme="first" + added token + OOV -> unk_token_id + space merge "  a"
        let ms_json = r#"{
          "model": {
            "type": "BPE",
            "vocab": {"<unk>":0,"\u2581":1,"H":2,"e":3,"l":4,"o":5,"w":6,"r":7,"d":8,"<|sep|>":9," ":10,"a":11," a":12},
            "merges": ["  a"],
            "unk_token": "<unk>"
          },
          "added_tokens": [{"id": 9, "content": "<|sep|>", "special": false}],
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first"},
          "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first"}
        }"#;
        let tok_ms = BpeTokenizer::from_json_bytes(ms_json.as_bytes(), None).unwrap();
        let ids_ms = tok_ms.encode("Hello<|sep|>world", false, false);
        assert_eq!(tok_ms.decode(&ids_ms, true), "Hello<|sep|>world");
        let ids_oov = tok_ms.encode("H\u{1F680}o", false, false);
        assert!(ids_oov.contains(&0));

        // 3. Space merge "  a" without Metaspace
        let sp_json = r#"{
          "model": {
            "type": "BPE",
            "vocab": {" ": 0, "a": 1, " a": 2},
            "merges": ["  a"]
          },
          "pre_tokenizer": null,
          "decoder": {"type": "BPEDecoder"}
        }"#;
        let tok_sp = BpeTokenizer::from_json_bytes(sp_json.as_bytes(), None).unwrap();
        assert_eq!(tok_sp.encode(" a", false, false), vec![2]);

        // 4. Snake-case Split behavior & unknown regex rejection
        let sn_json = r#"{
          "model": {"type": "BPE", "vocab": {"a":0,"b":1,"-":2,"a-":3}, "merges": ["a -"]},
          "pre_tokenizer": {"type": "Split", "pattern": {"String": "-"}, "behavior": "merged_with_previous", "invert": false},
          "decoder": {"type": "BPEDecoder"}
        }"#;
        let tok_sn = BpeTokenizer::from_json_bytes(sn_json.as_bytes(), None).unwrap();
        assert_eq!(tok_sn.encode("a-b", false, false), vec![3, 1]);

        let bad_rx_json = r#"{
          "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
          "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "[a-z]+[0-9]+"}, "behavior": "Isolated", "invert": false}
        }"#;
        assert!(BpeTokenizer::from_json_bytes(bad_rx_json.as_bytes(), None).is_err());

        // 5. O(L log L) 512-char merge chain
        let (b2u, _) = build_byte_unicode_tables();
        let mut vocab_entries: Vec<String> = (0u8..=255)
            .map(|b| {
                let esc = crate::json::json_escape(&b2u[b as usize].to_string());
                format!("{esc}:{b}")
            })
            .collect();
        let mut merges = Vec::new();
        let mut cur = "a".to_string();
        let mut next_id = 256u32;
        for _ in 0..9 {
            let nxt = format!("{cur}{cur}");
            vocab_entries.push(format!("\"{nxt}\":{next_id}"));
            merges.push(format!("\"{cur} {cur}\""));
            cur = nxt;
            next_id += 1;
        }
        let chain_json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[{}]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},"decoder":{{"type":"ByteLevel"}}}}"#,
            vocab_entries.join(","),
            merges.join(",")
        );
        let tok_chain = BpeTokenizer::from_json_bytes(chain_json.as_bytes(), None).unwrap();
        assert_eq!(
            tok_chain.encode(&"a".repeat(512), false, false),
            vec![next_id - 1]
        );

        // 6. TokenStreamDecoder flushes incomplete UTF-8 before non-u2b char (no reordering)
        let mut sd = tok_chain.stream_decoder(true);
        // Push lead byte of 4-byte emoji (0xF0) alone, then flush via another check
        let s1 = sd.push(0xF0);
        assert!(s1.is_empty());
        assert_eq!(sd.flush(), "\u{FFFD}");
    }
}
