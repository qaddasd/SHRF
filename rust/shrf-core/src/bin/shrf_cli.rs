//! Standalone zero-external-dep Rust CLI for SHRF:
//!   shrf-cli --self-test
//!   shrf-cli --bench [--layers 8] [--d-model 512] [--steps 64] [--q8]
//!   shrf-cli --model-dir <dir> [--tokens 1,2,3] [--max-new 32] [--q8]
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use shrf_core::engine::{
    shrf_engine_add_attn_block, shrf_engine_add_local_block, shrf_engine_add_omega_block,
    shrf_engine_prefill_ids, DecoderEngine, EngineAttnSpec, EngineLocalSpec, EngineMeta,
    EngineMlpSpec, EngineWrapSpec,
};
use shrf_core::omega::{
    shrf_omega_free, shrf_omega_new, shrf_omega_set_weights, shrf_omega_step, OmegaConfig,
};
use shrf_core::search::shrf_episodic_distances_f32;

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Num(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {c} at {}", self.i)),
        }
    }
    fn expect_bytes(&mut self, s: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(s) {
            self.i += s.len();
            Ok(())
        } else {
            Err("invalid literal".into())
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.i += 1; // '"'
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("bad unicode escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                            .map_err(|_| "bad utf8")?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                let start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                let seg = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad utf8")?;
                out.push_str(seg);
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.i += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad num")?;
        let n: f64 = s.parse().map_err(|_| format!("bad float {s}"))?;
        Ok(JsonVal::Num(n))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse()?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut map = HashMap::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.b.get(self.i) != Some(&b'"') {
                return Err("expected object key".into());
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let val = self.parse()?;
            map.insert(key, val);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

fn parse_json(text: &[u8]) -> Result<JsonVal, String> {
    let mut p = JsonParser { b: text, i: 0 };
    p.parse()
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h >> 15)) << 31;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

struct SafetensorsReader {
    file: File,
    data_offset: u64,
    tensors: HashMap<String, (String, u64, u64)>,
}

impl SafetensorsReader {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr_len_buf = [0u8; 8];
        file.read_exact(&mut hdr_len_buf)
            .map_err(|e| format!("read header len: {e}"))?;
        let hdr_len = u64::from_le_bytes(hdr_len_buf) as usize;
        if hdr_len > 100 * 1024 * 1024 {
            return Err("safetensors header exceeds 100 MiB safety limit".into());
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let parsed = parse_json(&hdr_bytes)?;
        let JsonVal::Obj(obj) = parsed else {
            return Err("safetensors header is not JSON object".into());
        };
        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| format!("missing dtype for {name}"))?
                .to_string();
            let offs = val
                .get("data_offsets")
                .and_then(JsonVal::as_arr)
                .ok_or_else(|| format!("missing data_offsets for {name}"))?;
            let start = offs
                .first()
                .and_then(JsonVal::as_usize)
                .ok_or("bad offset")? as u64;
            let end = offs
                .get(1)
                .and_then(JsonVal::as_usize)
                .ok_or("bad offset")? as u64;
            if end < start {
                return Err(format!("invalid data_offsets [{start}, {end}] for {name}"));
            }
            tensors.insert(name, (dtype, start, end));
        }
        Ok(Self {
            file,
            data_offset: 8 + hdr_len as u64,
            tensors,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (dtype, start, end) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?
            .clone();
        let nbytes = usize::try_from(end - start)
            .map_err(|_| format!("tensor {name} size overflows usize"))?;
        let seek_pos = self
            .data_offset
            .checked_add(start)
            .ok_or_else(|| format!("offset overflow for {name}"))?;
        self.file
            .seek(SeekFrom::Start(seek_pos))
            .map_err(|e| format!("seek {name}: {e}"))?;
        let mut raw = vec![0u8; nbytes];
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        match dtype.as_str() {
            "F32" => {
                if !nbytes.is_multiple_of(4) {
                    return Err(format!("unaligned F32 byte length {nbytes} for {name}"));
                }
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            "F64" => {
                if !nbytes.is_multiple_of(8) {
                    return Err(format!("unaligned F64 byte length {nbytes} for {name}"));
                }
                Ok(raw
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                    .collect())
            }
            "BF16" => {
                if !nbytes.is_multiple_of(2) {
                    return Err(format!("unaligned BF16 byte length {nbytes} for {name}"));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            "F16" => {
                if !nbytes.is_multiple_of(2) {
                    return Err(format!("unaligned F16 byte length {nbytes} for {name}"));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            other => Err(format!("unsupported safetensors dtype {other} for {name}")),
        }
    }
}

struct SafetensorsStore {
    shards: Vec<SafetensorsReader>,
    index: HashMap<String, usize>,
}

impl SafetensorsStore {
    fn open_dir(dir: &Path) -> Result<Self, String> {
        let single_path = dir.join("model.safetensors");
        if single_path.is_file() {
            let reader = SafetensorsReader::open(&single_path)?;
            let index = reader
                .tensors
                .keys()
                .map(|name| (name.clone(), 0usize))
                .collect();
            return Ok(Self {
                shards: vec![reader],
                index,
            });
        }

        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let idx_bytes = std::fs::read(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let idx_json = parse_json(&idx_bytes)?;
            let Some(JsonVal::Obj(weight_map)) = idx_json.get("weight_map") else {
                return Err("model.safetensors.index.json missing weight_map object".into());
            };
            if weight_map.is_empty() {
                return Err("model.safetensors.index.json weight_map is empty".into());
            }

            let mut shard_ids: HashMap<String, usize> = HashMap::new();
            let mut shards: Vec<SafetensorsReader> = Vec::new();
            let mut index: HashMap<String, usize> = HashMap::with_capacity(weight_map.len());
            for (tensor_name, shard_val) in weight_map {
                let shard_rel = shard_val
                    .as_str()
                    .ok_or_else(|| format!("non-string shard name for {tensor_name}"))?;
                let rel_path = Path::new(shard_rel);
                if rel_path.is_absolute()
                    || rel_path.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    return Err(format!("unsafe shard path {shard_rel:?} in safetensors index"));
                }
                let shard_idx = if let Some(&existing) = shard_ids.get(shard_rel) {
                    existing
                } else {
                    let full_path = dir.join(rel_path);
                    if !full_path.is_file() {
                        return Err(format!(
                            "missing safetensors shard {} referenced by model.safetensors.index.json",
                            full_path.display()
                        ));
                    }
                    let reader = SafetensorsReader::open(&full_path)?;
                    let id = shards.len();
                    shards.push(reader);
                    shard_ids.insert(shard_rel.to_string(), id);
                    id
                };
                if !shards[shard_idx].has(tensor_name) {
                    return Err(format!(
                        "tensor {tensor_name} not found in indexed shard {shard_rel}"
                    ));
                }
                index.insert(tensor_name.clone(), shard_idx);
            }
            return Ok(Self { shards, index });
        }

        Err(
            "neither model.safetensors nor model.safetensors.index.json found (export with save_pretrained(..., use_safetensors=True))"
                .into(),
        )
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        self.shards[shard_idx].read_f32(name)
    }
}

fn resolve_swa_window(cfg: &JsonVal) -> usize {
    if let Some(win) = cfg
        .get("sliding_window")
        .and_then(JsonVal::as_usize)
        .filter(|&w| w > 0)
    {
        return win;
    }
    let max_pos = cfg
        .get("max_position_embeddings")
        .and_then(JsonVal::as_usize)
        .filter(|&v| v > 0)
        .unwrap_or(4096);
    let effective_chunk = cfg
        .get("chunk_size")
        .and_then(JsonVal::as_usize)
        .filter(|&v| v > 0)
        .unwrap_or_else(|| max_pos.min(512));
    effective_chunk.clamp(4, 256)
}

fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA24B_AED4_963E_E407;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn build_synthetic_hybrid(
    layers: usize,
    d_model: usize,
    vocab: usize,
    q8: bool,
) -> Result<Box<DecoderEngine>, String> {
    let mut eng = DecoderEngine::new(EngineMeta {
        vocab_size: vocab,
        d_model,
        tie_word_embeddings: 1,
        quantize_q8: usize::from(q8),
        ponder_steps: 1,
        rms_norm_eps: 1e-6,
        ponder_threshold: 0.99,
    })
    .ok_or("failed to create engine")?;
    let emb = pseudo_vec(vocab * d_model, 1, 0.05);
    let norm = vec![1.0f32; d_model];
    assert!(eng.set_embeddings(&emb, None, &norm));

    let mlp_h = (d_model * 8) / 3;
    let w1 = pseudo_vec(mlp_h * d_model, 10, 0.05);
    let w3 = pseudo_vec(mlp_h * d_model, 11, 0.05);
    let w2 = pseudo_vec(d_model * mlp_h, 12, 0.05);
    let wrap = EngineWrapSpec {
        ln1_w: norm.as_ptr(),
        post_ln1_w: std::ptr::null(),
        ln2_w: norm.as_ptr(),
        post_ln2_w: std::ptr::null(),
        mem_gate_w: std::ptr::null(),
        mem_gate_b: 0.0,
        local_lags: 0,
        local_rank: 0,
        local_reduce: std::ptr::null(),
        local_taps: std::ptr::null(),
        local_expand: std::ptr::null(),
    };
    let mlp = EngineMlpSpec {
        hidden: mlp_h,
        num_experts: 1,
        top_k: 1,
        router_w: std::ptr::null(),
        w1: w1.as_ptr(),
        w3: w3.as_ptr(),
        w2: w2.as_ptr(),
    };

    let mut boxed = Box::new(eng);
    let omega_cfg = OmegaConfig {
        d_model,
        sem_heads: 2,
        assoc_heads: 2,
        assoc_slots: 16,
        assoc_top_k: 2,
        r_key: 12,
        d_value: 16,
        write_lag: 1,
        use_rope: 1,
        surprise_gate: 1,
        use_output_gate: 0,
        route_tau: 0.1,
        gate_power: 1.0,
        rope_theta: 10000.0,
        use_short_conv: 0,
        short_conv_size: 4,
        use_output_norm: 0,
        assoc_decay: 0,
    };
    let ow = pseudo_vec(
        omega_cfg.layout().map(|l| l.weights_len).unwrap_or(0),
        99,
        0.05,
    );
    let nh = (d_model / 64).max(2);
    let hd = d_model / nh;
    let qw = pseudo_vec(nh * hd * d_model, 21, 0.05);
    let kw = pseudo_vec(nh * hd * d_model, 22, 0.05);
    let vw = pseudo_vec(nh * hd * d_model, 23, 0.05);
    let oww = pseudo_vec(d_model * nh * hd, 24, 0.05);
    let attn = EngineAttnSpec {
        num_heads: nh,
        num_kv_heads: nh,
        head_dim: hd,
        window_size: 256,
        has_window: 1,
        has_bias: 0,
        has_qk_norm: 0,
        has_gate: 0,
        rope_half: 0,
        norm_eps: 1e-6,
        rope_theta: 10000.0,
        partial_rotary_factor: 1.0,
        q_w: qw.as_ptr(),
        q_b: std::ptr::null(),
        k_w: kw.as_ptr(),
        k_b: std::ptr::null(),
        v_w: vw.as_ptr(),
        v_b: std::ptr::null(),
        o_w: oww.as_ptr(),
        o_b: std::ptr::null(),
        q_norm: std::ptr::null(),
        k_norm: std::ptr::null(),
        gate_w: std::ptr::null(),
        gate_b: std::ptr::null(),
    };
    let eng_ptr: *mut DecoderEngine = &mut *boxed;
    for l in 0..layers {
        unsafe {
            if l + 1 < layers {
                if !shrf_engine_add_omega_block(eng_ptr, wrap, mlp, omega_cfg, ow.as_ptr()) {
                    return Err("failed adding omega block".into());
                }
            } else if !shrf_engine_add_attn_block(eng_ptr, wrap, mlp, attn) {
                return Err("failed adding attn block".into());
            }
        }
    }
    Ok(boxed)
}

fn run_self_test() -> Result<(), String> {
    // 1. Test Omega C ABI
    let cfg = OmegaConfig {
        d_model: 32,
        sem_heads: 2,
        assoc_heads: 2,
        assoc_slots: 8,
        assoc_top_k: 2,
        r_key: 8,
        d_value: 8,
        write_lag: 1,
        use_rope: 1,
        surprise_gate: 1,
        use_output_gate: 0,
        route_tau: 0.1,
        gate_power: 1.0,
        rope_theta: 10000.0,
        use_short_conv: 1,
        short_conv_size: 4,
        use_output_norm: 1,
        assoc_decay: 1,
    };
    let st = shrf_omega_new(cfg, 2);
    if st.is_null() {
        return Err("shrf_omega_new returned null".into());
    }
    let wlen = cfg.layout().unwrap().weights_len;
    let w = pseudo_vec(wlen, 7, 0.08);
    let x = pseudo_vec(2 * 32, 8, 1.0);
    let mut out = vec![0.0f32; 2 * 32];
    unsafe {
        if !shrf_omega_set_weights(st, w.as_ptr(), w.len()) {
            shrf_omega_free(st);
            return Err("shrf_omega_set_weights failed".into());
        }
        if !shrf_omega_step(
            st,
            x.as_ptr(),
            out.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
        ) {
            shrf_omega_free(st);
            return Err("shrf_omega_step failed".into());
        }
        shrf_omega_free(st);
    }
    if !out.iter().all(|v| v.is_finite()) {
        return Err("non-finite omega output".into());
    }

    // 2. Test episodic distance search
    let bank = [1.0f32, 0.0, 0.0, 1.0, 3.0, 4.0];
    let q = [0.0f32, 0.0];
    let mut dists = [0.0f32; 3];
    unsafe {
        if !shrf_episodic_distances_f32(bank.as_ptr(), 3, 2, q.as_ptr(), dists.as_mut_ptr(), false)
        {
            return Err("shrf_episodic_distances_f32 failed".into());
        }
    }
    if (dists[2] - 5.0).abs() > 1e-5 {
        return Err("episodic L2 distance mismatch".into());
    }

    // 3. Test FP32 vs Q8 decoder parity
    let mut eng32 = build_synthetic_hybrid(4, 64, 128, false)?;
    let mut eng8 = build_synthetic_hybrid(4, 64, 128, true)?;
    let prompt = [3u32, 11, 42, 7];
    let mut l32 = vec![0.0f32; 128];
    let mut l8 = vec![0.0f32; 128];
    unsafe {
        let p32: *mut DecoderEngine = &mut *eng32;
        let p8: *mut DecoderEngine = &mut *eng8;
        if !shrf_engine_prefill_ids(p32, prompt.as_ptr(), prompt.len(), l32.as_mut_ptr()) {
            return Err("prefill f32 failed".into());
        }
        if !shrf_engine_prefill_ids(p8, prompt.as_ptr(), prompt.len(), l8.as_mut_ptr()) {
            return Err("prefill q8 failed".into());
        }
    }
    let dot: f32 = l32.iter().zip(&l8).map(|(a, b)| a * b).sum();
    let n1: f32 = l32.iter().map(|a| a * a).sum::<f32>().sqrt();
    let n2: f32 = l8.iter().map(|b| b * b).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-8);
    if cos < 0.98 {
        return Err(format!("Q8 parity cosine {cos:.4} below 0.98"));
    }
    println!("SELF-TEST PASSED (omega=ok, search=ok, decoder_f32_vs_q8_cos={cos:.5})");
    Ok(())
}

fn run_bench(layers: usize, d_model: usize, steps: usize, q8: bool) -> Result<(), String> {
    let mut eng = build_synthetic_hybrid(layers, d_model, 4096, q8)?;
    let mut logits = vec![0.0f32; 4096];
    for t in 0..8u32 {
        if !eng.step_token(t + 1, &mut logits) {
            return Err("warmup step failed".into());
        }
    }
    let t0 = Instant::now();
    for t in 0..steps {
        if !eng.step_token(((t * 17 + 3) % 4096) as u32, &mut logits) {
            return Err("bench step failed".into());
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let ms_per_tok = (dt * 1000.0) / (steps as f64);
    let tok_per_s = (steps as f64) / dt;
    println!(
        "BENCH layers={layers} d_model={d_model} mode={} steps={steps}: {ms_per_tok:.3} ms/tok ({tok_per_s:.1} tok/s)",
        if q8 { "Q8_0" } else { "FP32" }
    );
    Ok(())
}

fn run_model_dir(
    dir: &Path,
    tokens: &[u32],
    max_new: usize,
    temp: f32,
    top_k: usize,
    q8: bool,
) -> Result<(), String> {
    let cfg_bytes =
        std::fs::read(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
    let cfg = parse_json(&cfg_bytes)?;
    let mut sf = SafetensorsStore::open_dir(dir)?;
    if cfg
        .get("episodic_retrieval")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false)
        || sf.has("episodic_bridge.ep_q.weight")
    {
        return Err(
            "Model enables episodic_bridge which is not supported by native shrf-cli yet; run generation via Python SHRFForCausalLM"
                .into(),
        );
    }

    let vocab = cfg
        .get("vocab_size")
        .and_then(JsonVal::as_usize)
        .ok_or("vocab_size")?;
    let d_model = cfg
        .get("hidden_size")
        .and_then(JsonVal::as_usize)
        .ok_or("hidden_size")?;
    let n_layers = cfg
        .get("num_hidden_layers")
        .and_then(JsonVal::as_usize)
        .ok_or("num_hidden_layers")?;
    let mlp_h = cfg
        .get("intermediate_size")
        .and_then(JsonVal::as_usize)
        .ok_or("intermediate_size")?;
    let tied = cfg
        .get("tie_word_embeddings")
        .and_then(JsonVal::as_bool)
        .unwrap_or(true);
    let eps = cfg
        .get("rms_norm_eps")
        .and_then(JsonVal::as_f64)
        .unwrap_or(1e-6);
    let ponder_steps = cfg
        .get("ponder_steps")
        .and_then(JsonVal::as_usize)
        .unwrap_or(1);
    let ponder_thresh = cfg
        .get("ponder_threshold")
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.99);
    let num_experts = cfg
        .get("num_experts")
        .and_then(JsonVal::as_usize)
        .unwrap_or(1);
    let top_k_moe = cfg
        .get("num_experts_per_tok")
        .and_then(JsonVal::as_usize)
        .unwrap_or(2);
    let eos_id = cfg
        .get("eos_token_id")
        .and_then(JsonVal::as_usize)
        .map(|x| x as u32);

    let mut eng = Box::new(
        DecoderEngine::new(EngineMeta {
            vocab_size: vocab,
            d_model,
            tie_word_embeddings: usize::from(tied),
            quantize_q8: usize::from(q8),
            ponder_steps,
            rms_norm_eps: eps,
            ponder_threshold: ponder_thresh,
        })
        .ok_or("invalid EngineMeta")?,
    );

    let emb = sf.read_f32("embed.weight")?;
    let head = if !tied && sf.has("lm_head.weight") {
        Some(sf.read_f32("lm_head.weight")?)
    } else {
        None
    };
    let fnorm = sf.read_f32("final.weight")?;
    if !eng.set_embeddings(&emb, head.as_deref(), &fnorm) {
        return Err("set_embeddings failed".into());
    }
    if ponder_steps > 1 && sf.has("ponder_norm.weight") {
        let pn = sf.read_f32("ponder_norm.weight")?;
        let pp = sf.read_f32("ponder_proj.weight")?;
        let phw = sf.read_f32("ponder_halt.weight")?;
        let phb = sf.read_f32("ponder_halt.bias")?;
        if !eng.set_ponder(&pn, &pp, &phw, phb[0]) {
            return Err("set_ponder failed".into());
        }
    }

    let ltypes: Vec<String> = match cfg.get("layer_types").and_then(JsonVal::as_arr) {
        Some(arr) => arr
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect(),
        None => vec!["omega".to_string(); n_layers],
    };

    let eng_ptr: *mut DecoderEngine = &mut *eng;
    for i in 0..n_layers {
        let pfx = format!("blocks.{i}");
        let ln1 = sf.read_f32(&format!("{pfx}.ln1.weight"))?;
        let ln2 = sf.read_f32(&format!("{pfx}.ln2.weight"))?;
        let pln1 = if sf.has(&format!("{pfx}.post_ln1.weight")) {
            Some(sf.read_f32(&format!("{pfx}.post_ln1.weight"))?)
        } else {
            None
        };
        let pln2 = if sf.has(&format!("{pfx}.post_ln2.weight")) {
            Some(sf.read_f32(&format!("{pfx}.post_ln2.weight"))?)
        } else {
            None
        };
        let mgw = if sf.has(&format!("{pfx}.memory_gate.weight")) {
            Some((
                sf.read_f32(&format!("{pfx}.memory_gate.weight"))?,
                sf.read_f32(&format!("{pfx}.memory_gate.bias"))?[0],
            ))
        } else {
            None
        };
        let loc_pair = if sf.has(&format!("{pfx}.local.taps")) {
            let red = sf.read_f32(&format!("{pfx}.local.reduce.weight"))?;
            let taps = sf.read_f32(&format!("{pfx}.local.taps"))?;
            let exp = sf.read_f32(&format!("{pfx}.local.expand.weight"))?;
            let rank = taps.len();
            let lags = cfg
                .get("local_lags")
                .and_then(JsonVal::as_usize)
                .unwrap_or(3);
            let r = rank / lags.max(1);
            Some((lags, r, red, taps, exp))
        } else {
            None
        };

        let (router_w, w1, w3, w2) = if num_experts == 1 {
            (
                Vec::new(),
                sf.read_f32(&format!("{pfx}.mlp.w1.weight"))?,
                sf.read_f32(&format!("{pfx}.mlp.w3.weight"))?,
                sf.read_f32(&format!("{pfx}.mlp.w2.weight"))?,
            )
        } else {
            let rw = sf.read_f32(&format!("{pfx}.mlp.router.weight"))?;
            let mut a1 = Vec::new();
            let mut a3 = Vec::new();
            let mut a2 = Vec::new();
            for e in 0..num_experts {
                a1.extend_from_slice(&sf.read_f32(&format!("{pfx}.mlp.experts.{e}.w1.weight"))?);
                a3.extend_from_slice(&sf.read_f32(&format!("{pfx}.mlp.experts.{e}.w3.weight"))?);
                a2.extend_from_slice(&sf.read_f32(&format!("{pfx}.mlp.experts.{e}.w2.weight"))?);
            }
            (rw, a1, a3, a2)
        };

        let wrap = EngineWrapSpec {
            ln1_w: ln1.as_ptr(),
            post_ln1_w: pln1.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
            ln2_w: ln2.as_ptr(),
            post_ln2_w: pln2.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
            mem_gate_w: mgw.as_ref().map_or(std::ptr::null(), |g| g.0.as_ptr()),
            mem_gate_b: mgw.as_ref().map_or(0.0, |g| g.1),
            local_lags: loc_pair.as_ref().map_or(0, |l| l.0),
            local_rank: loc_pair.as_ref().map_or(0, |l| l.1),
            local_reduce: loc_pair.as_ref().map_or(std::ptr::null(), |l| l.2.as_ptr()),
            local_taps: loc_pair.as_ref().map_or(std::ptr::null(), |l| l.3.as_ptr()),
            local_expand: loc_pair.as_ref().map_or(std::ptr::null(), |l| l.4.as_ptr()),
        };
        let mlp = EngineMlpSpec {
            hidden: mlp_h,
            num_experts,
            top_k: top_k_moe,
            router_w: if router_w.is_empty() {
                std::ptr::null()
            } else {
                router_w.as_ptr()
            },
            w1: w1.as_ptr(),
            w3: w3.as_ptr(),
            w2: w2.as_ptr(),
        };

        let kind = ltypes.get(i).map(String::as_str).unwrap_or("omega");
        match kind {
            "omega" => {
                let dcfg = cfg.get("delta_config");
                let sem_h = dcfg
                    .and_then(|c| c.get("sem_heads"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(2);
                let ah = dcfg
                    .and_then(|c| c.get("assoc_heads"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(1);
                let slots = dcfg
                    .and_then(|c| c.get("assoc_slots"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(4);
                let top_k_a = dcfg
                    .and_then(|c| c.get("assoc_top_k"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(0);
                let r_k = dcfg
                    .and_then(|c| c.get("r_key"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(12);
                let d_v = dcfg
                    .and_then(|c| c.get("d_value"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(16);
                let write_lag = dcfg
                    .and_then(|c| c.get("write_lag"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(1);
                let use_rope = usize::from(
                    dcfg.and_then(|c| c.get("use_rope"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                );
                let surp_gate = usize::from(sf.has(&format!("{pfx}.mem.a_surprise.weight")));
                let use_ogate = usize::from(sf.has(&format!("{pfx}.mem.o_gate.weight")));
                let use_sconv = usize::from(sf.has(&format!("{pfx}.mem.short_conv.weight")));
                let conv_w_opt = if use_sconv == 1 {
                    Some(sf.read_f32(&format!("{pfx}.mem.short_conv.weight"))?)
                } else {
                    None
                };
                let conv_k = conv_w_opt
                    .as_ref()
                    .map(|cw| cw.len() / (2 * sem_h * r_k).max(1))
                    .or_else(|| {
                        dcfg.and_then(|c| c.get("short_conv_size"))
                            .and_then(JsonVal::as_usize)
                    })
                    .unwrap_or(4);
                let use_onorm = usize::from(sf.has(&format!("{pfx}.mem.o_norm")));
                let assoc_decay = usize::from(sf.has(&format!("{pfx}.mem.a_alpha.weight")));
                let route_tau = dcfg
                    .and_then(|c| c.get("route_tau"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(0.1);
                let gate_power = dcfg
                    .and_then(|c| c.get("gate_power"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(1.0);
                let rope_theta = dcfg
                    .and_then(|c| c.get("rope_theta"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(10000.0);

                let ocfg = OmegaConfig {
                    d_model,
                    sem_heads: sem_h,
                    assoc_heads: ah,
                    assoc_slots: slots,
                    assoc_top_k: top_k_a,
                    r_key: r_k,
                    d_value: d_v,
                    write_lag,
                    use_rope,
                    surprise_gate: surp_gate,
                    use_output_gate: use_ogate,
                    route_tau,
                    gate_power,
                    rope_theta,
                    use_short_conv: use_sconv,
                    short_conv_size: conv_k,
                    use_output_norm: use_onorm,
                    assoc_decay,
                };
                let mut packed = Vec::new();
                for sub in [
                    "sq.weight",
                    "sk.weight",
                    "sv.weight",
                    "ak.weight",
                    "aq_delta.weight",
                    "av.weight",
                    "s_alpha.weight",
                    "s_alpha.bias",
                    "s_beta.weight",
                    "s_beta.bias",
                    "a_route",
                    "a_rbias",
                    "a_beta.weight",
                    "a_beta.bias",
                ] {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.{sub}"))?);
                }
                if surp_gate == 1 {
                    packed
                        .extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.a_surprise.weight"))?);
                }
                if use_ogate == 1 {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.o_gate.weight"))?);
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.o_gate.bias"))?);
                }
                if let Some(cw) = conv_w_opt {
                    packed.extend_from_slice(&cw);
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.short_conv.bias"))?);
                }
                if use_onorm == 1 {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.o_norm"))?);
                }
                if assoc_decay == 1 {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.a_alpha.weight"))?);
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.a_alpha.bias"))?);
                }
                packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.W_o.weight"))?);
                unsafe {
                    if !shrf_engine_add_omega_block(eng_ptr, wrap, mlp, ocfg, packed.as_ptr()) {
                        return Err(format!("block {i} omega load failed"));
                    }
                }
            }
            "gqa" | "swa" => {
                let nh = cfg
                    .get("num_attention_heads")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(8);
                let nkv = cfg
                    .get("num_key_value_heads")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(nh);
                let hd = cfg
                    .get("head_dim")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(d_model / nh);
                let qw = sf.read_f32(&format!("{pfx}.mem.q_proj.weight"))?;
                let kw = sf.read_f32(&format!("{pfx}.mem.k_proj.weight"))?;
                let vw = sf.read_f32(&format!("{pfx}.mem.v_proj.weight"))?;
                let ow = sf.read_f32(&format!("{pfx}.mem.o_proj.weight"))?;
                let qb = if sf.has(&format!("{pfx}.mem.q_proj.bias")) {
                    sf.read_f32(&format!("{pfx}.mem.q_proj.bias"))?
                } else {
                    Vec::new()
                };
                let kb = if sf.has(&format!("{pfx}.mem.k_proj.bias")) {
                    sf.read_f32(&format!("{pfx}.mem.k_proj.bias"))?
                } else {
                    Vec::new()
                };
                let vb = if sf.has(&format!("{pfx}.mem.v_proj.bias")) {
                    sf.read_f32(&format!("{pfx}.mem.v_proj.bias"))?
                } else {
                    Vec::new()
                };
                let ob = if sf.has(&format!("{pfx}.mem.o_proj.bias")) {
                    sf.read_f32(&format!("{pfx}.mem.o_proj.bias"))?
                } else {
                    Vec::new()
                };
                let qn = sf.has(&format!("{pfx}.mem.q_norm"));
                let (qnw, knw) = if qn {
                    (
                        sf.read_f32(&format!("{pfx}.mem.q_norm"))?,
                        sf.read_f32(&format!("{pfx}.mem.k_norm"))?,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let hg = sf.has(&format!("{pfx}.mem.gate_proj.weight"));
                let (gw, gb) = if hg {
                    (
                        sf.read_f32(&format!("{pfx}.mem.gate_proj.weight"))?,
                        if sf.has(&format!("{pfx}.mem.gate_proj.bias")) {
                            sf.read_f32(&format!("{pfx}.mem.gate_proj.bias"))?
                        } else {
                            Vec::new()
                        },
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let has_bias = !qb.is_empty()
                    || !kb.is_empty()
                    || !vb.is_empty()
                    || !ob.is_empty()
                    || !gb.is_empty();
                let sw = if kind == "swa" {
                    Some(resolve_swa_window(&cfg))
                } else {
                    None
                };
                let theta = if kind == "swa" {
                    cfg.get("sliding_rope_theta")
                        .and_then(JsonVal::as_f64)
                        .or_else(|| cfg.get("rope_theta").and_then(JsonVal::as_f64))
                        .unwrap_or(10000.0)
                } else {
                    cfg.get("rope_theta")
                        .and_then(JsonVal::as_f64)
                        .unwrap_or(10000.0)
                };
                let prf = if kind == "swa" {
                    cfg.get("sliding_partial_rotary_factor")
                        .and_then(JsonVal::as_f64)
                        .or_else(|| cfg.get("partial_rotary_factor").and_then(JsonVal::as_f64))
                        .unwrap_or(1.0)
                } else {
                    cfg.get("partial_rotary_factor")
                        .and_then(JsonVal::as_f64)
                        .unwrap_or(1.0)
                };
                let rhalf = match cfg.get("rope_layout").and_then(JsonVal::as_str) {
                    Some("half") => 1,
                    Some("half_zerotail") => 2,
                    _ => 0,
                };
                let spec = EngineAttnSpec {
                    num_heads: nh,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    window_size: sw.unwrap_or(0),
                    has_window: usize::from(sw.is_some()),
                    has_bias: usize::from(has_bias),
                    has_qk_norm: usize::from(qn),
                    has_gate: usize::from(hg),
                    rope_half: rhalf,
                    norm_eps: eps,
                    rope_theta: theta,
                    partial_rotary_factor: prf,
                    q_w: qw.as_ptr(),
                    q_b: if qb.is_empty() {
                        std::ptr::null()
                    } else {
                        qb.as_ptr()
                    },
                    k_w: kw.as_ptr(),
                    k_b: if kb.is_empty() {
                        std::ptr::null()
                    } else {
                        kb.as_ptr()
                    },
                    v_w: vw.as_ptr(),
                    v_b: if vb.is_empty() {
                        std::ptr::null()
                    } else {
                        vb.as_ptr()
                    },
                    o_w: ow.as_ptr(),
                    o_b: if ob.is_empty() {
                        std::ptr::null()
                    } else {
                        ob.as_ptr()
                    },
                    q_norm: if qnw.is_empty() {
                        std::ptr::null()
                    } else {
                        qnw.as_ptr()
                    },
                    k_norm: if knw.is_empty() {
                        std::ptr::null()
                    } else {
                        knw.as_ptr()
                    },
                    gate_w: if gw.is_empty() {
                        std::ptr::null()
                    } else {
                        gw.as_ptr()
                    },
                    gate_b: if gb.is_empty() {
                        std::ptr::null()
                    } else {
                        gb.as_ptr()
                    },
                };
                unsafe {
                    if !shrf_engine_add_attn_block(eng_ptr, wrap, mlp, spec) {
                        return Err(format!("block {i} attn load failed"));
                    }
                }
            }
            "local" | "gated_local" => {
                let gated = sf.has(&format!("{pfx}.mem.in_proj.weight"));
                let taps = sf.read_f32(&format!("{pfx}.mem.taps"))?;
                let (iw, ow, width, in_b_name, out_b_name) = if gated {
                    (
                        sf.read_f32(&format!("{pfx}.mem.in_proj.weight"))?,
                        sf.read_f32(&format!("{pfx}.mem.out_proj.weight"))?,
                        d_model,
                        format!("{pfx}.mem.in_proj.bias"),
                        format!("{pfx}.mem.out_proj.bias"),
                    )
                } else {
                    (
                        sf.read_f32(&format!("{pfx}.mem.reduce.weight"))?,
                        sf.read_f32(&format!("{pfx}.mem.expand.weight"))?,
                        cfg.get("local_rank")
                            .and_then(JsonVal::as_usize)
                            .unwrap_or(32),
                        format!("{pfx}.mem.reduce.bias"),
                        format!("{pfx}.mem.expand.bias"),
                    )
                };
                let has_bias = sf.has(&out_b_name) || sf.has(&in_b_name);
                let in_b = if sf.has(&in_b_name) {
                    sf.read_f32(&in_b_name)?
                } else {
                    Vec::new()
                };
                let out_b = if sf.has(&out_b_name) {
                    sf.read_f32(&out_b_name)?
                } else {
                    Vec::new()
                };
                let lags = taps.len() / width.max(1);
                let spec = EngineLocalSpec {
                    gated: usize::from(gated),
                    include_current: usize::from(
                        cfg.get("conv_include_current")
                            .and_then(JsonVal::as_bool)
                            .unwrap_or(false),
                    ),
                    lags,
                    width,
                    has_bias: usize::from(has_bias),
                    in_or_reduce_w: iw.as_ptr(),
                    in_or_reduce_b: if in_b.is_empty() {
                        std::ptr::null()
                    } else {
                        in_b.as_ptr()
                    },
                    taps: taps.as_ptr(),
                    out_or_expand_w: ow.as_ptr(),
                    out_or_expand_b: if out_b.is_empty() {
                        std::ptr::null()
                    } else {
                        out_b.as_ptr()
                    },
                };
                unsafe {
                    if !shrf_engine_add_local_block(eng_ptr, wrap, mlp, spec) {
                        return Err(format!("block {i} local load failed"));
                    }
                }
            }
            other => return Err(format!("unsupported block kind {other} for shrf-cli")),
        }
    }

    let mut out = Vec::with_capacity(max_new);
    let t0 = Instant::now();
    if !eng.generate(tokens, max_new, eos_id, temp, top_k, &mut out) {
        return Err("generation failed".into());
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("prompt_tokens={tokens:?}");
    println!(
        "generated_tokens={out:?} ({:.2} tok/s)",
        (out.len() as f64) / dt.max(1e-9)
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage:\n  shrf-cli --self-test\n  shrf-cli --bench [--layers N] [--d-model D] [--steps S] [--q8]\n  shrf-cli --model-dir DIR [--tokens 1,2,3] [--max-new N] [--temp F] [--top-k K] [--q8]"
        );
        return;
    }

    let mut layers = 6usize;
    let mut d_model = 256usize;
    let mut steps = 64usize;
    let mut q8 = false;
    let mut max_new = 16usize;
    let mut temp = 0.0f32;
    let mut top_k = 0usize;
    let mut tokens: Vec<u32> = vec![1, 2, 3];
    let mut model_dir: Option<PathBuf> = None;
    let mut do_self_test = false;
    let mut do_bench = false;

    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--self-test" => do_self_test = true,
            "--bench" => do_bench = true,
            "--q8" => q8 = true,
            "--layers" if idx + 1 < args.len() => {
                idx += 1;
                layers = args[idx].parse().unwrap_or(6);
            }
            "--d-model" if idx + 1 < args.len() => {
                idx += 1;
                d_model = args[idx].parse().unwrap_or(256);
            }
            "--steps" if idx + 1 < args.len() => {
                idx += 1;
                steps = args[idx].parse().unwrap_or(64);
            }
            "--max-new" if idx + 1 < args.len() => {
                idx += 1;
                max_new = args[idx].parse().unwrap_or(16);
            }
            "--temp" if idx + 1 < args.len() => {
                idx += 1;
                temp = args[idx].parse().unwrap_or(0.0);
            }
            "--top-k" if idx + 1 < args.len() => {
                idx += 1;
                top_k = args[idx].parse().unwrap_or(0);
            }
            "--model-dir" if idx + 1 < args.len() => {
                idx += 1;
                model_dir = Some(PathBuf::from(&args[idx]));
            }
            "--tokens" if idx + 1 < args.len() => {
                idx += 1;
                tokens = args[idx]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .collect();
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        idx += 1;
    }

    let res = if do_self_test {
        run_self_test()
    } else if do_bench {
        run_bench(layers, d_model, steps, q8)
    } else if let Some(dir) = model_dir {
        run_model_dir(&dir, &tokens, max_new, temp, top_k, q8)
    } else {
        Ok(())
    };
    if let Err(err) = res {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &[f32])]) {
        let mut offset = 0usize;
        let mut entries = Vec::new();
        let mut payload = Vec::new();
        for &(name, vals) in tensors {
            let nbytes = vals.len() * 4;
            let end = offset + nbytes;
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
                vals.len()
            ));
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            offset = end;
        }
        let header = format!("{{{}}}", entries.join(","));
        let hdr_bytes = header.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn swa_window_fallback_matches_python() {
        let c_null = parse_json(br#"{"sliding_window": null, "max_position_embeddings": 4096}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_null), 256);

        let c_small_ctx = parse_json(br#"{"sliding_window": null, "max_position_embeddings": 64}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_small_ctx), 64);

        let c_chunk = parse_json(br#"{"sliding_window": null, "chunk_size": 32, "max_position_embeddings": 4096}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_chunk), 32);

        let c_tiny = parse_json(br#"{"sliding_window": null, "chunk_size": 2, "max_position_embeddings": 2}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_tiny), 4);

        let c_explicit = parse_json(br#"{"sliding_window": 12, "chunk_size": 64}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_explicit), 12);
    }

    #[test]
    fn safetensors_store_loads_single_and_sharded_and_rejects_traversal() {
        let base = std::env::temp_dir().join(format!("shrf_cli_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // Sharded store
        let sharded = base.join("sharded");
        std::fs::create_dir_all(&sharded).unwrap();
        write_minimal_safetensors(&sharded.join("shard-1.safetensors"), &[("a", &[1.5, -2.0])]);
        write_minimal_safetensors(&sharded.join("shard-2.safetensors"), &[("b", &[3.25, 4.5, 5.0])]);
        std::fs::write(
            sharded.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-1.safetensors","b":"shard-2.safetensors"}}"#,
        )
        .unwrap();

        let mut store = SafetensorsStore::open_dir(&sharded).unwrap();
        assert!(store.has("a") && store.has("b") && !store.has("c"));
        assert_eq!(store.read_f32("a").unwrap(), vec![1.5, -2.0]);
        assert_eq!(store.read_f32("b").unwrap(), vec![3.25, 4.5, 5.0]);

        // Reject path traversal
        let bad = base.join("bad_index");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(
            bad.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"../sharded/shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert!(SafetensorsStore::open_dir(&bad).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}
