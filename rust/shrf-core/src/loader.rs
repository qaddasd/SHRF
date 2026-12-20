//! Shared zero-dep Safetensors loader and synthetic model builders for `shrf-cli`, `shrf-serve`, and `shrf-bench`.
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path};

use crate::engine::{
    shrf_engine_add_attn_block, shrf_engine_add_local_block, shrf_engine_add_omega_block_v2,
    DecoderEngine, EngineAttnSpec, EngineLocalSpec, EngineMeta, EngineMlpSpec, EngineWrapSpec,
};
use crate::ffi::{try_vec_filled, try_vec_with_capacity};
use crate::json::{parse_json, JsonVal};
use crate::omega::{OmegaConfig, OmegaConfigV2};
use crate::quant::QuantMode;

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

type TensorMeta = (String, u64, u64, Option<Vec<usize>>);

pub struct SafetensorsReader {
    file: File,
    data_offset: u64,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len();
        let mut hdr_len_buf = [0u8; 8];
        file.read_exact(&mut hdr_len_buf)
            .map_err(|e| format!("read header len: {e}"))?;
        let hdr_len_u64 = u64::from_le_bytes(hdr_len_buf);
        if hdr_len_u64 > 100 * 1024 * 1024 {
            return Err("safetensors header exceeds 100 MiB safety limit".into());
        }
        let data_offset = 8u64
            .checked_add(hdr_len_u64)
            .ok_or("safetensors header length overflow")?;
        if data_offset > file_len {
            return Err(format!(
                "safetensors header length {hdr_len_u64} exceeds file size {file_len}"
            ));
        }
        let hdr_len = usize::try_from(hdr_len_u64)
            .map_err(|_| "safetensors header length overflows usize".to_string())?;
        let mut hdr_bytes =
            try_vec_filled(hdr_len, 0u8).ok_or("OOM allocating safetensors header buffer")?;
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
            let end_pos = data_offset
                .checked_add(end)
                .ok_or_else(|| format!("end offset overflow for {name}"))?;
            if end_pos > file_len {
                return Err(format!(
                    "tensor {name} end {end_pos} exceeds safetensors file length {file_len}"
                ));
            }
            let shape = match val.get("shape") {
                Some(JsonVal::Arr(arr)) => {
                    let mut dims = Vec::with_capacity(arr.len());
                    for d in arr {
                        dims.push(
                            d.as_usize()
                                .ok_or_else(|| format!("invalid shape dim for {name}"))?,
                        );
                    }
                    Some(dims)
                }
                Some(_) => return Err(format!("non-array shape for {name}")),
                None => None,
            };
            tensors.insert(name, (dtype, start, end, shape));
        }
        Ok(Self {
            file,
            data_offset,
            tensors,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (dtype, start, end, shape) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?
            .clone();
        if end < start {
            return Err(format!("invalid tensor bounds [{start}, {end}) for {name}"));
        }
        let elem_bytes: usize = match dtype.as_str() {
            "F32" => 4,
            "F64" => 8,
            "BF16" | "F16" => 2,
            other => return Err(format!("unsupported safetensors dtype {other} for {name}")),
        };
        let nbytes = usize::try_from(end - start)
            .map_err(|_| format!("tensor {name} size overflows usize"))?;
        if !nbytes.is_multiple_of(elem_bytes) {
            return Err(format!("unaligned {dtype} byte length {nbytes} for {name}"));
        }
        let n_elems = nbytes / elem_bytes;
        if let Some(ref dims) = shape {
            let expected_elems = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("shape product overflow for {name}"))?;
            if expected_elems != n_elems {
                return Err(format!(
                    "safetensors shape mismatch for {name}: shape implies {expected_elems} elements but data_offsets has {n_elems}"
                ));
            }
        }
        let file_len = self
            .file
            .metadata()
            .map_err(|e| format!("metadata {name}: {e}"))?
            .len();
        let seek_pos = self
            .data_offset
            .checked_add(start)
            .ok_or_else(|| format!("offset overflow for {name}"))?;
        let end_pos = self
            .data_offset
            .checked_add(end)
            .ok_or_else(|| format!("end offset overflow for {name}"))?;
        if end_pos > file_len {
            return Err(format!(
                "tensor {name} end {end_pos} exceeds safetensors file length {file_len}"
            ));
        }
        self.file
            .seek(SeekFrom::Start(seek_pos))
            .map_err(|e| format!("seek {name}: {e}"))?;
        let mut raw = try_vec_filled(nbytes, 0u8)
            .ok_or_else(|| format!("OOM reading {nbytes} bytes for {name}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        let mut out = try_vec_with_capacity::<f32>(n_elems)
            .ok_or_else(|| format!("OOM converting {n_elems} elements for {name}"))?;
        match dtype.as_str() {
            "F32" => {
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            "F64" => {
                for c in raw.chunks_exact(8) {
                    out.push(
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32,
                    );
                }
            }
            "BF16" => {
                for c in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
            }
            "F16" => {
                for c in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }
}

pub struct SafetensorsStore {
    shards: Vec<SafetensorsReader>,
    index: HashMap<String, usize>,
}

impl SafetensorsStore {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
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
                    return Err(format!(
                        "unsafe shard path {shard_rel:?} in safetensors index"
                    ));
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

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        self.shards[shard_idx].read_f32(name)
    }
}

pub fn resolve_swa_window(cfg: &JsonVal) -> usize {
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

pub struct LoadedModel {
    pub engine: Box<DecoderEngine>,
    pub eos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub model_name: String,
}

fn parse_eos_token_ids(cfg: &JsonVal) -> Result<Vec<u32>, String> {
    match cfg.get("eos_token_id") {
        None | Some(JsonVal::Null) => Ok(Vec::new()),
        Some(JsonVal::Num(_)) => {
            let v = cfg
                .get("eos_token_id")
                .and_then(JsonVal::as_usize)
                .ok_or("invalid eos_token_id")?;
            let id = u32::try_from(v).map_err(|_| "eos_token_id out of u32 range")?;
            Ok(vec![id])
        }
        Some(JsonVal::Arr(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let v = item
                    .as_usize()
                    .ok_or("invalid entry in eos_token_id array")?;
                let id = u32::try_from(v).map_err(|_| "eos_token_id entry out of u32 range")?;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Ok(out)
        }
        Some(_) => Err("invalid eos_token_id in config.json".into()),
    }
}

fn normalize_layer_alias(raw: &str) -> Result<&'static str, String> {
    match raw.to_ascii_lowercase().as_str() {
        "shrf" => Ok("shrf"),
        "omega" => Ok("omega"),
        "gqa" | "attention" => Ok("gqa"),
        "swa" | "sliding" => Ok("swa"),
        "local" => Ok("local"),
        "gated_local" => Ok("gated_local"),
        _ => Err(format!("Unsupported block type {raw:?}")),
    }
}

/// Resolve `layer_types` matching `shrf/decoder.py:resolve_layer_types` 1-to-1.
pub fn resolve_layer_types_cfg(
    val: Option<&JsonVal>,
    n_layers: usize,
) -> Result<Vec<String>, String> {
    if n_layers == 0 {
        return Err("num_hidden_layers must be positive".into());
    }
    match val {
        None | Some(JsonVal::Null) => Ok(vec!["omega".to_string(); n_layers]),
        Some(JsonVal::Arr(arr)) => {
            if arr.len() != n_layers {
                return Err(format!(
                    "Expected {n_layers} entries in layer_types, got {}",
                    arr.len()
                ));
            }
            let mut out = Vec::with_capacity(n_layers);
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or("non-string entry in layer_types array")?;
                out.push(normalize_layer_alias(s)?.to_string());
            }
            Ok(out)
        }
        Some(JsonVal::Str(preset)) => match preset.to_ascii_lowercase().as_str() {
            "shrf" => Ok(vec!["shrf".to_string(); n_layers]),
            "omega" | "omega_v2" | "omega_v3" | "omega_v4" => {
                Ok(vec!["omega".to_string(); n_layers])
            }
            "gqa" | "attention" => Ok(vec!["gqa".to_string(); n_layers]),
            "swa" | "sliding" => Ok(vec!["swa".to_string(); n_layers]),
            "local" => Ok(vec!["local".to_string(); n_layers]),
            "gated_local" => Ok(vec!["gated_local".to_string(); n_layers]),
            "hybrid" | "hybrid_4_1" | "hybrid_v3" | "hybrid_v4" | "hybrid_3_1" => {
                if n_layers == 1 {
                    return Ok(vec!["omega".to_string()]);
                }
                Ok((0..n_layers)
                    .map(|i| {
                        if (i + 1) % 4 == 0 || (n_layers < 4 && i == n_layers - 1) {
                            "gqa".to_string()
                        } else {
                            "omega".to_string()
                        }
                    })
                    .collect())
            }
            "hybrid_8_1" => {
                if n_layers == 1 {
                    return Ok(vec!["omega".to_string()]);
                }
                Ok((0..n_layers)
                    .map(|i| {
                        if (i + 1) % 8 == 0 || (n_layers < 8 && i == n_layers - 1) {
                            "gqa".to_string()
                        } else {
                            "omega".to_string()
                        }
                    })
                    .collect())
            }
            "hybrid_swa" | "foundation" | "universal" => {
                if n_layers == 1 {
                    return Ok(vec!["omega".to_string()]);
                }
                Ok((0..n_layers)
                    .map(|i| {
                        if (i + 1) % 4 == 0 || (n_layers < 4 && i == n_layers - 1) {
                            "gqa".to_string()
                        } else if (i + 1) % 2 == 0 {
                            "swa".to_string()
                        } else {
                            "omega".to_string()
                        }
                    })
                    .collect())
            }
            "lfm_hybrid" => {
                const PAT: [&str; 4] = ["gated_local", "omega", "swa", "gqa"];
                Ok((0..n_layers).map(|i| PAT[i % 4].to_string()).collect())
            }
            other => Err(format!("Unknown layer_types preset {other:?}")),
        },
        Some(_) => Err("invalid layer_types in config.json".into()),
    }
}

fn checked_len(actual: usize, expected: usize, label: &str) -> Result<(), String> {
    if actual != expected {
        return Err(format!(
            "{label} length mismatch: expected {expected} elements, got {actual}"
        ));
    }
    Ok(())
}

fn push_checked(
    dst: &mut Vec<f32>,
    tensor: Vec<f32>,
    expected: usize,
    label: &str,
) -> Result<(), String> {
    checked_len(tensor.len(), expected, label)?;
    dst.extend_from_slice(&tensor);
    Ok(())
}

pub fn load_model_dir(dir: &Path, quant: QuantMode) -> Result<LoadedModel, String> {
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
            "Model enables episodic_bridge which is not supported by native DecoderEngine yet; run via Python SHRFForCausalLM"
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
    let eos_ids = parse_eos_token_ids(&cfg)?;
    let eos_id = eos_ids.first().copied();

    let mut eng = Box::new(
        DecoderEngine::new(EngineMeta {
            vocab_size: vocab,
            d_model,
            tie_word_embeddings: usize::from(tied),
            quantize_q8: quant as usize,
            ponder_steps,
            rms_norm_eps: eps,
            ponder_threshold: ponder_thresh,
        })
        .ok_or("invalid EngineMeta")?,
    );

    let emb = sf.read_f32("embed.weight")?;
    let vd = vocab
        .checked_mul(d_model)
        .ok_or("vocab_size * hidden_size overflow")?;
    checked_len(emb.len(), vd, "embed.weight")?;
    let head = if !tied && sf.has("lm_head.weight") {
        let h = sf.read_f32("lm_head.weight")?;
        checked_len(h.len(), vd, "lm_head.weight")?;
        Some(h)
    } else {
        None
    };
    let fnorm = sf.read_f32("final.weight")?;
    checked_len(fnorm.len(), d_model, "final.weight")?;
    if !eng.set_embeddings(&emb, head.as_deref(), &fnorm) {
        return Err("set_embeddings failed".into());
    }
    if ponder_steps > 1 && sf.has("ponder_norm.weight") {
        let dd = d_model
            .checked_mul(d_model)
            .ok_or("hidden_size^2 overflow")?;
        let pn = sf.read_f32("ponder_norm.weight")?;
        let pp = sf.read_f32("ponder_proj.weight")?;
        let phw = sf.read_f32("ponder_halt.weight")?;
        let phb = sf.read_f32("ponder_halt.bias")?;
        checked_len(pn.len(), d_model, "ponder_norm.weight")?;
        checked_len(pp.len(), dd, "ponder_proj.weight")?;
        checked_len(phw.len(), d_model, "ponder_halt.weight")?;
        checked_len(phb.len(), 1, "ponder_halt.bias")?;
        if !eng.set_ponder(&pn, &pp, &phw, phb[0]) {
            return Err("set_ponder failed".into());
        }
    }

    let ltypes = resolve_layer_types_cfg(cfg.get("layer_types"), n_layers)?;

    for i in 0..n_layers {
        let pfx = format!("blocks.{i}");
        let ln1 = sf.read_f32(&format!("{pfx}.ln1.weight"))?;
        let ln2 = sf.read_f32(&format!("{pfx}.ln2.weight"))?;
        if ln1.len() != d_model || ln2.len() != d_model {
            return Err(format!("block {i} ln1/ln2 length mismatch"));
        }
        let pln1 = if sf.has(&format!("{pfx}.post_ln1.weight")) {
            let v = sf.read_f32(&format!("{pfx}.post_ln1.weight"))?;
            if v.len() != d_model {
                return Err(format!("block {i} post_ln1 length mismatch"));
            }
            Some(v)
        } else {
            None
        };
        let pln2 = if sf.has(&format!("{pfx}.post_ln2.weight")) {
            let v = sf.read_f32(&format!("{pfx}.post_ln2.weight"))?;
            if v.len() != d_model {
                return Err(format!("block {i} post_ln2 length mismatch"));
            }
            Some(v)
        } else {
            None
        };
        let mgw = if sf.has(&format!("{pfx}.memory_gate.weight")) {
            let mw = sf.read_f32(&format!("{pfx}.memory_gate.weight"))?;
            let mb = sf.read_f32(&format!("{pfx}.memory_gate.bias"))?;
            checked_len(mw.len(), d_model, &format!("{pfx}.memory_gate.weight"))?;
            checked_len(mb.len(), 1, &format!("{pfx}.memory_gate.bias"))?;
            Some((mw, mb[0]))
        } else {
            None
        };
        let loc_pair = if sf.has(&format!("{pfx}.local.taps")) {
            let red = sf.read_f32(&format!("{pfx}.local.reduce.weight"))?;
            let taps = sf.read_f32(&format!("{pfx}.local.taps"))?;
            let exp = sf.read_f32(&format!("{pfx}.local.expand.weight"))?;
            let lags = cfg
                .get("local_lags")
                .and_then(JsonVal::as_usize)
                .unwrap_or(3);
            if lags == 0 {
                return Err(format!("block {i} invalid local_lags=0"));
            }
            if taps.is_empty() || !taps.len().is_multiple_of(lags) {
                return Err(format!(
                    "block {i} local.taps length {} not a positive multiple of local_lags={lags}",
                    taps.len()
                ));
            }
            let r = taps.len() / lags;
            let rd = r
                .checked_mul(d_model)
                .ok_or_else(|| format!("block {i} local projection size overflow"))?;
            checked_len(red.len(), rd, &format!("{pfx}.local.reduce.weight"))?;
            checked_len(exp.len(), rd, &format!("{pfx}.local.expand.weight"))?;
            Some((lags, r, red, taps, exp))
        } else {
            None
        };

        if mlp_h == 0 || num_experts == 0 {
            return Err(format!(
                "block {i} invalid MLP config intermediate_size={mlp_h}, num_experts={num_experts}"
            ));
        }
        let hd_len = mlp_h
            .checked_mul(d_model)
            .ok_or_else(|| format!("block {i} MLP weight size overflow"))?;
        let (router_w, w1, w3, w2) = if num_experts == 1 {
            let mw1 = sf.read_f32(&format!("{pfx}.mlp.w1.weight"))?;
            let mw3 = sf.read_f32(&format!("{pfx}.mlp.w3.weight"))?;
            let mw2 = sf.read_f32(&format!("{pfx}.mlp.w2.weight"))?;
            checked_len(mw1.len(), hd_len, &format!("{pfx}.mlp.w1.weight"))?;
            checked_len(mw3.len(), hd_len, &format!("{pfx}.mlp.w3.weight"))?;
            checked_len(mw2.len(), hd_len, &format!("{pfx}.mlp.w2.weight"))?;
            (Vec::new(), mw1, mw3, mw2)
        } else {
            if top_k_moe == 0 || top_k_moe > num_experts {
                return Err(format!(
                    "block {i} invalid MoE top_k={top_k_moe} for num_experts={num_experts}"
                ));
            }
            let router_len = num_experts
                .checked_mul(d_model)
                .ok_or_else(|| format!("block {i} MoE router size overflow"))?;
            let rw = sf.read_f32(&format!("{pfx}.mlp.router.weight"))?;
            checked_len(rw.len(), router_len, &format!("{pfx}.mlp.router.weight"))?;
            let total_mlp = num_experts
                .checked_mul(hd_len)
                .ok_or_else(|| format!("block {i} MoE MLP total size overflow"))?;
            let mut a1 = try_vec_with_capacity::<f32>(total_mlp)
                .ok_or_else(|| format!("block {i} OOM allocating MoE w1"))?;
            let mut a3 = try_vec_with_capacity::<f32>(total_mlp)
                .ok_or_else(|| format!("block {i} OOM allocating MoE w3"))?;
            let mut a2 = try_vec_with_capacity::<f32>(total_mlp)
                .ok_or_else(|| format!("block {i} OOM allocating MoE w2"))?;
            for e in 0..num_experts {
                let n1 = format!("{pfx}.mlp.experts.{e}.w1.weight");
                let n3 = format!("{pfx}.mlp.experts.{e}.w3.weight");
                let n2 = format!("{pfx}.mlp.experts.{e}.w2.weight");
                push_checked(&mut a1, sf.read_f32(&n1)?, hd_len, &n1)?;
                push_checked(&mut a3, sf.read_f32(&n3)?, hd_len, &n3)?;
                push_checked(&mut a2, sf.read_f32(&n2)?, hd_len, &n2)?;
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
                let conv_k = if let Some(cw) = conv_w_opt.as_ref() {
                    let conv_dim = 2usize
                        .checked_mul(sem_h)
                        .and_then(|v| v.checked_mul(r_k))
                        .ok_or_else(|| format!("block {i} omega short_conv size overflow"))?;
                    if conv_dim == 0 || cw.is_empty() || !cw.len().is_multiple_of(conv_dim) {
                        return Err(format!(
                            "block {i} short_conv.weight length {} is not a positive multiple of {conv_dim}",
                            cw.len()
                        ));
                    }
                    cw.len() / conv_dim
                } else {
                    dcfg.and_then(|c| c.get("short_conv_size"))
                        .and_then(JsonVal::as_usize)
                        .unwrap_or(4)
                };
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
                let beta_scale = dcfg
                    .and_then(|c| c.get("beta_scale"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(1.0);
                let prior_surprise = usize::from(
                    dcfg.and_then(|c| c.get("prior_surprise"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                );
                let randomized_routing = usize::from(
                    dcfg.and_then(|c| c.get("randomized_routing"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                );
                let dual_hash_routing = usize::from(
                    dcfg.and_then(|c| c.get("dual_hash_routing"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                );
                let route_salt = if randomized_routing == 1 || dual_hash_routing == 1 {
                    let (k0, _) = crate::episodic::os_random_sip_keys();
                    k0
                } else {
                    0
                };

                let ocfg = OmegaConfigV2 {
                    base: OmegaConfig {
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
                    },
                    beta_scale,
                    prior_surprise,
                    randomized_routing,
                    dual_hash_routing,
                    route_salt,
                };
                let layout = ocfg
                    .layout()
                    .ok_or_else(|| format!("block {i} invalid omega configuration"))?;
                let mut packed = try_vec_with_capacity::<f32>(layout.weights_len)
                    .ok_or_else(|| format!("block {i} OOM allocating omega weights"))?;
                let mut push_omega =
                    |dst: &mut Vec<f32>, sub: &str, expected: usize| -> Result<(), String> {
                        let full = format!("{pfx}.mem.{sub}");
                        push_checked(dst, sf.read_f32(&full)?, expected, &full)
                    };
                push_omega(&mut packed, "sq.weight", layout.sk_off - layout.sq_off)?;
                push_omega(&mut packed, "sk.weight", layout.sv_off - layout.sk_off)?;
                push_omega(&mut packed, "sv.weight", layout.ak_off - layout.sv_off)?;
                if ah > 0 {
                    push_omega(&mut packed, "ak.weight", layout.aqd_off - layout.ak_off)?;
                    push_omega(
                        &mut packed,
                        "aq_delta.weight",
                        layout.av_off - layout.aqd_off,
                    )?;
                    push_omega(&mut packed, "av.weight", layout.sa_w_off - layout.av_off)?;
                }
                push_omega(
                    &mut packed,
                    "s_alpha.weight",
                    layout.sa_b_off - layout.sa_w_off,
                )?;
                push_omega(
                    &mut packed,
                    "s_alpha.bias",
                    layout.sb_w_off - layout.sa_b_off,
                )?;
                push_omega(
                    &mut packed,
                    "s_beta.weight",
                    layout.sb_b_off - layout.sb_w_off,
                )?;
                push_omega(
                    &mut packed,
                    "s_beta.bias",
                    layout.route_off - layout.sb_b_off,
                )?;
                if ah > 0 {
                    push_omega(&mut packed, "a_route", layout.rbias_off - layout.route_off)?;
                    push_omega(&mut packed, "a_rbias", layout.ab_w_off - layout.rbias_off)?;
                    push_omega(
                        &mut packed,
                        "a_beta.weight",
                        layout.ab_b_off - layout.ab_w_off,
                    )?;
                    push_omega(
                        &mut packed,
                        "a_beta.bias",
                        layout.surp_off - layout.ab_b_off,
                    )?;
                }
                if ocfg.has_surprise() {
                    push_omega(
                        &mut packed,
                        "a_surprise.weight",
                        layout.ogate_w_off - layout.surp_off,
                    )?;
                }
                if use_ogate == 1 {
                    push_omega(
                        &mut packed,
                        "o_gate.weight",
                        layout.ogate_b_off - layout.ogate_w_off,
                    )?;
                    push_omega(
                        &mut packed,
                        "o_gate.bias",
                        layout.conv_w_off - layout.ogate_b_off,
                    )?;
                }
                if let Some(cw) = conv_w_opt {
                    push_checked(
                        &mut packed,
                        cw,
                        layout.conv_b_off - layout.conv_w_off,
                        &format!("{pfx}.mem.short_conv.weight"),
                    )?;
                    push_omega(
                        &mut packed,
                        "short_conv.bias",
                        layout.onorm_off - layout.conv_b_off,
                    )?;
                }
                if use_onorm == 1 {
                    push_omega(&mut packed, "o_norm", layout.aa_w_off - layout.onorm_off)?;
                }
                if assoc_decay == 1 && ah > 0 {
                    push_omega(
                        &mut packed,
                        "a_alpha.weight",
                        layout.aa_b_off - layout.aa_w_off,
                    )?;
                    push_omega(&mut packed, "a_alpha.bias", layout.wo_off - layout.aa_b_off)?;
                }
                push_omega(
                    &mut packed,
                    "W_o.weight",
                    layout.weights_len - layout.wo_off,
                )?;
                checked_len(
                    packed.len(),
                    layout.weights_len,
                    &format!("{pfx}.mem packed omega weights"),
                )?;
                unsafe {
                    let eng_ptr: *mut DecoderEngine = &mut *eng;
                    if !shrf_engine_add_omega_block_v2(eng_ptr, wrap, mlp, ocfg, packed.as_ptr()) {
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
                if nh == 0 || nkv == 0 || nh % nkv != 0 {
                    return Err(format!(
                        "block {i} invalid attention heads nh={nh}, nkv={nkv}"
                    ));
                }
                let hd = cfg
                    .get("head_dim")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(d_model / nh);
                if hd == 0 {
                    return Err(format!("block {i} invalid head_dim=0"));
                }
                let q_len = nh
                    .checked_mul(hd)
                    .ok_or_else(|| format!("block {i} attention q_len overflow"))?;
                let kv_len = nkv
                    .checked_mul(hd)
                    .ok_or_else(|| format!("block {i} attention kv_len overflow"))?;
                let qd_len = q_len
                    .checked_mul(d_model)
                    .ok_or_else(|| format!("block {i} attention q_proj size overflow"))?;
                let kvd_len = kv_len
                    .checked_mul(d_model)
                    .ok_or_else(|| format!("block {i} attention kv_proj size overflow"))?;
                let qw = sf.read_f32(&format!("{pfx}.mem.q_proj.weight"))?;
                let kw = sf.read_f32(&format!("{pfx}.mem.k_proj.weight"))?;
                let vw = sf.read_f32(&format!("{pfx}.mem.v_proj.weight"))?;
                let ow = sf.read_f32(&format!("{pfx}.mem.o_proj.weight"))?;
                checked_len(qw.len(), qd_len, &format!("{pfx}.mem.q_proj.weight"))?;
                checked_len(kw.len(), kvd_len, &format!("{pfx}.mem.k_proj.weight"))?;
                checked_len(vw.len(), kvd_len, &format!("{pfx}.mem.v_proj.weight"))?;
                checked_len(ow.len(), qd_len, &format!("{pfx}.mem.o_proj.weight"))?;
                let qb = if sf.has(&format!("{pfx}.mem.q_proj.bias")) {
                    let v = sf.read_f32(&format!("{pfx}.mem.q_proj.bias"))?;
                    checked_len(v.len(), q_len, &format!("{pfx}.mem.q_proj.bias"))?;
                    v
                } else {
                    Vec::new()
                };
                let kb = if sf.has(&format!("{pfx}.mem.k_proj.bias")) {
                    let v = sf.read_f32(&format!("{pfx}.mem.k_proj.bias"))?;
                    checked_len(v.len(), kv_len, &format!("{pfx}.mem.k_proj.bias"))?;
                    v
                } else {
                    Vec::new()
                };
                let vb = if sf.has(&format!("{pfx}.mem.v_proj.bias")) {
                    let v = sf.read_f32(&format!("{pfx}.mem.v_proj.bias"))?;
                    checked_len(v.len(), kv_len, &format!("{pfx}.mem.v_proj.bias"))?;
                    v
                } else {
                    Vec::new()
                };
                let ob = if sf.has(&format!("{pfx}.mem.o_proj.bias")) {
                    let v = sf.read_f32(&format!("{pfx}.mem.o_proj.bias"))?;
                    checked_len(v.len(), d_model, &format!("{pfx}.mem.o_proj.bias"))?;
                    v
                } else {
                    Vec::new()
                };
                let qn = sf.has(&format!("{pfx}.mem.q_norm"));
                let (qnw, knw) = if qn {
                    let qv = sf.read_f32(&format!("{pfx}.mem.q_norm"))?;
                    let kv = sf.read_f32(&format!("{pfx}.mem.k_norm"))?;
                    checked_len(qv.len(), hd, &format!("{pfx}.mem.q_norm"))?;
                    checked_len(kv.len(), hd, &format!("{pfx}.mem.k_norm"))?;
                    (qv, kv)
                } else {
                    (Vec::new(), Vec::new())
                };
                let hg = sf.has(&format!("{pfx}.mem.gate_proj.weight"));
                let (gw, gb) = if hg {
                    let gw_len = nh
                        .checked_mul(d_model)
                        .ok_or_else(|| format!("block {i} gate_proj size overflow"))?;
                    let gwv = sf.read_f32(&format!("{pfx}.mem.gate_proj.weight"))?;
                    checked_len(gwv.len(), gw_len, &format!("{pfx}.mem.gate_proj.weight"))?;
                    let gbv = if sf.has(&format!("{pfx}.mem.gate_proj.bias")) {
                        let v = sf.read_f32(&format!("{pfx}.mem.gate_proj.bias"))?;
                        checked_len(v.len(), nh, &format!("{pfx}.mem.gate_proj.bias"))?;
                        v
                    } else {
                        Vec::new()
                    };
                    (gwv, gbv)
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
                    let eng_ptr: *mut DecoderEngine = &mut *eng;
                    if !shrf_engine_add_attn_block(eng_ptr, wrap, mlp, spec) {
                        return Err(format!("block {i} attn load failed"));
                    }
                }
            }
            "local" | "gated_local" => {
                let gated = sf.has(&format!("{pfx}.mem.in_proj.weight"));
                let taps = sf.read_f32(&format!("{pfx}.mem.taps"))?;
                let (iw, ow, width, in_w_name, out_w_name, in_b_name, out_b_name) = if gated {
                    (
                        sf.read_f32(&format!("{pfx}.mem.in_proj.weight"))?,
                        sf.read_f32(&format!("{pfx}.mem.out_proj.weight"))?,
                        d_model,
                        format!("{pfx}.mem.in_proj.weight"),
                        format!("{pfx}.mem.out_proj.weight"),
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
                        format!("{pfx}.mem.reduce.weight"),
                        format!("{pfx}.mem.expand.weight"),
                        format!("{pfx}.mem.reduce.bias"),
                        format!("{pfx}.mem.expand.bias"),
                    )
                };
                if width == 0 {
                    return Err(format!("block {i} invalid local width=0"));
                }
                if taps.is_empty() || !taps.len().is_multiple_of(width) {
                    return Err(format!(
                        "block {i} mem.taps length {} is not a positive multiple of width={width}",
                        taps.len()
                    ));
                }
                let lags = taps.len() / width;
                let in_rows = if gated {
                    3usize
                        .checked_mul(d_model)
                        .ok_or_else(|| format!("block {i} gated_local size overflow"))?
                } else {
                    width
                };
                let in_w_len = in_rows
                    .checked_mul(d_model)
                    .ok_or_else(|| format!("block {i} local in_proj size overflow"))?;
                let out_w_len = d_model
                    .checked_mul(width)
                    .ok_or_else(|| format!("block {i} local out_proj size overflow"))?;
                checked_len(iw.len(), in_w_len, &in_w_name)?;
                checked_len(ow.len(), out_w_len, &out_w_name)?;
                let has_bias = sf.has(&out_b_name) || sf.has(&in_b_name);
                let in_b = if sf.has(&in_b_name) {
                    let v = sf.read_f32(&in_b_name)?;
                    checked_len(v.len(), in_rows, &in_b_name)?;
                    v
                } else {
                    Vec::new()
                };
                let out_b = if sf.has(&out_b_name) {
                    let v = sf.read_f32(&out_b_name)?;
                    checked_len(v.len(), d_model, &out_b_name)?;
                    v
                } else {
                    Vec::new()
                };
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
                    let eng_ptr: *mut DecoderEngine = &mut *eng;
                    if !shrf_engine_add_local_block(eng_ptr, wrap, mlp, spec) {
                        return Err(format!("block {i} local load failed"));
                    }
                }
            }
            other => return Err(format!("unsupported block kind {other} for native engine")),
        }

        if num_experts > 1 {
            let rb_name = format!("{pfx}.mlp.router_bias");
            let rb = if sf.has(&rb_name) {
                let v = sf.read_f32(&rb_name)?;
                checked_len(v.len(), num_experts, &rb_name)?;
                Some(v)
            } else {
                None
            };
            let sw1_name = format!("{pfx}.mlp.shared_expert.w1.weight");
            let sw3_name = format!("{pfx}.mlp.shared_expert.w3.weight");
            let sw2_name = format!("{pfx}.mlp.shared_expert.w2.weight");
            let shared = if sf.has(&sw1_name) {
                let sw1 = sf.read_f32(&sw1_name)?;
                let sw3 = sf.read_f32(&sw3_name)?;
                let sw2 = sf.read_f32(&sw2_name)?;
                if sw1.is_empty() || !sw1.len().is_multiple_of(d_model) {
                    return Err(format!(
                        "{sw1_name} length {} not a positive multiple of hidden_size={d_model}",
                        sw1.len()
                    ));
                }
                let sh = sw1.len() / d_model;
                checked_len(sw3.len(), sw1.len(), &sw3_name)?;
                checked_len(sw2.len(), sw1.len(), &sw2_name)?;
                Some((sh, sw1, sw3, sw2))
            } else {
                None
            };
            if rb.is_some() || shared.is_some() {
                let (sh, sw1, sw3, sw2) = match shared {
                    Some((sh, w1, w3, w2)) => (sh, Some(w1), Some(w3), Some(w2)),
                    None => (0, None, None, None),
                };
                if !eng.set_block_moe_ext(
                    i,
                    rb.as_deref(),
                    sh,
                    sw1.as_deref(),
                    sw3.as_deref(),
                    sw2.as_deref(),
                ) {
                    return Err(format!(
                        "block {i} MoE ext (router_bias/shared_expert) load failed"
                    ));
                }
            }
        }
    }

    let model_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shrf-model")
        .to_string();
    Ok(LoadedModel {
        engine: eng,
        eos_token_id: eos_id,
        eos_token_ids: eos_ids,
        model_name,
    })
}

pub fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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

/// Build a synthetic `omega_v2`, `omega_v3`, or `hybrid_v3` (3:1 Omega-v3 + GQA) model
/// for self-tests and native benchmarking.
pub fn build_synthetic_model(
    preset: &str,
    layers: usize,
    d_model: usize,
    vocab: usize,
    quant: QuantMode,
) -> Result<Box<DecoderEngine>, String> {
    if layers == 0 || d_model == 0 || vocab == 0 {
        return Err("layers, d_model, and vocab must all be >= 1".into());
    }
    let vd = vocab
        .checked_mul(d_model)
        .ok_or("vocab * d_model overflow")?;
    let mut eng = DecoderEngine::new(EngineMeta {
        vocab_size: vocab,
        d_model,
        tie_word_embeddings: 1,
        quantize_q8: quant as usize,
        ponder_steps: 1,
        rms_norm_eps: 1e-6,
        ponder_threshold: 0.99,
    })
    .ok_or("failed to create engine")?;
    let emb = pseudo_vec(vd, 1, 0.05);
    let norm = vec![1.0f32; d_model];
    if !eng.set_embeddings(&emb, None, &norm) {
        return Err("set_embeddings failed".into());
    }

    let mlp_h = (d_model.checked_mul(8).ok_or("d_model * 8 overflow")? / 3).max(1);
    let hd_mlp = mlp_h
        .checked_mul(d_model)
        .ok_or("mlp_h * d_model overflow")?;
    let w1 = pseudo_vec(hd_mlp, 10, 0.05);
    let w3 = pseudo_vec(hd_mlp, 11, 0.05);
    let w2 = pseudo_vec(hd_mlp, 12, 0.05);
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
    let is_v3 = preset == "omega_v3" || preset == "hybrid_v3";
    let (sem_h, ah, slots, r_k, d_v) = if is_v3 {
        let rk = if d_model >= 256 {
            64
        } else if d_model >= 128 {
            32
        } else if d_model >= 64 {
            16
        } else {
            12
        };
        (
            (d_model / 128).max(2),
            (d_model / 256).max(1),
            4usize,
            rk,
            rk,
        )
    } else {
        (2usize, 2usize, 16usize, 12usize, 16usize)
    };
    let omega_cfg = OmegaConfigV2 {
        base: OmegaConfig {
            d_model,
            sem_heads: sem_h,
            assoc_heads: ah,
            assoc_slots: slots,
            assoc_top_k: 2,
            r_key: r_k,
            d_value: d_v,
            write_lag: usize::from(!is_v3),
            use_rope: 1,
            surprise_gate: 1,
            use_output_gate: usize::from(is_v3),
            route_tau: 0.1,
            gate_power: 1.0,
            rope_theta: 10000.0,
            use_short_conv: 1,
            short_conv_size: 4,
            use_output_norm: 1,
            assoc_decay: 0,
        },
        beta_scale: if is_v3 { 2.0 } else { 1.0 },
        prior_surprise: usize::from(is_v3),
        randomized_routing: usize::from(is_v3),
        dual_hash_routing: usize::from(is_v3),
        route_salt: 0x5A17_C0DE_1234_5678,
    };
    let ow = pseudo_vec(
        omega_cfg.layout().map(|l| l.weights_len).unwrap_or(0),
        99,
        0.05,
    );

    let nh = {
        let cand = (d_model / 64).max(2);
        if d_model >= cand && d_model.is_multiple_of(cand) {
            cand
        } else {
            1
        }
    };
    let hd = d_model / nh;
    let qw = pseudo_vec(nh * hd * d_model, 21, 0.05);
    let kw = pseudo_vec(nh * hd * d_model, 22, 0.05);
    let vw = pseudo_vec(nh * hd * d_model, 23, 0.05);
    let oww = pseudo_vec(d_model * nh * hd, 24, 0.05);
    let attn = EngineAttnSpec {
        num_heads: nh,
        num_kv_heads: nh,
        head_dim: hd,
        window_size: 0,
        has_window: 0,
        has_bias: 0,
        has_qk_norm: 0,
        has_gate: 0,
        rope_half: 1,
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
        let is_gqa = preset == "hybrid_v3"
            && ((l + 1) % 4 == 0 || (layers < 4 && l + 1 == layers && layers > 1));
        let is_legacy_hybrid = preset == "hybrid" && l + 1 == layers && layers > 1;
        unsafe {
            if is_gqa || is_legacy_hybrid {
                if !shrf_engine_add_attn_block(eng_ptr, wrap, mlp, attn) {
                    return Err("failed adding attn block".into());
                }
            } else if !shrf_engine_add_omega_block_v2(eng_ptr, wrap, mlp, omega_cfg, ow.as_ptr()) {
                return Err("failed adding omega block".into());
            }
        }
    }
    Ok(boxed)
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
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn swa_window_fallback_matches_python() {
        let c_null =
            parse_json(br#"{"sliding_window": null, "max_position_embeddings": 4096}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_null), 256);

        let c_small_ctx =
            parse_json(br#"{"sliding_window": null, "max_position_embeddings": 64}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_small_ctx), 64);

        let c_chunk = parse_json(
            br#"{"sliding_window": null, "chunk_size": 32, "max_position_embeddings": 4096}"#,
        )
        .unwrap();
        assert_eq!(resolve_swa_window(&c_chunk), 32);

        let c_tiny = parse_json(
            br#"{"sliding_window": null, "chunk_size": 2, "max_position_embeddings": 2}"#,
        )
        .unwrap();
        assert_eq!(resolve_swa_window(&c_tiny), 4);

        let c_explicit = parse_json(br#"{"sliding_window": 12, "chunk_size": 64}"#).unwrap();
        assert_eq!(resolve_swa_window(&c_explicit), 12);
    }

    #[test]
    fn safetensors_store_loads_single_and_sharded_and_rejects_traversal() {
        let base = std::env::temp_dir().join(format!("shrf_loader_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let sharded = base.join("sharded");
        std::fs::create_dir_all(&sharded).unwrap();
        write_minimal_safetensors(&sharded.join("shard-1.safetensors"), &[("a", &[1.5, -2.0])]);
        write_minimal_safetensors(
            &sharded.join("shard-2.safetensors"),
            &[("b", &[3.25, 4.5, 5.0])],
        );
        std::fs::write(
            sharded.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-1.safetensors","b":"shard-2.safetensors"}}"#,
        )
        .unwrap();

        let mut store = SafetensorsStore::open_dir(&sharded).unwrap();
        assert!(store.has("a") && store.has("b") && !store.has("c"));
        assert_eq!(store.read_f32("a").unwrap(), vec![1.5, -2.0]);
        assert_eq!(store.read_f32("b").unwrap(), vec![3.25, 4.5, 5.0]);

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

    #[test]
    fn load_model_dir_rejects_truncated_tensors_without_ub() {
        let base =
            std::env::temp_dir().join(format!("shrf_loader_trunc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let vocab = 16usize;
        let d = 8usize;
        let mlp_h = 12usize;
        let nh = 2usize;
        let nkv = 2usize;
        let hd = 4usize;
        let sem_h = 1usize;
        let ah = 1usize;
        let slots = 2usize;
        let rk = 4usize;
        let dv = 4usize;
        let loc_lags = 2usize;
        let loc_r = 4usize;

        let config_json = format!(
            r#"{{
                "vocab_size": {vocab},
                "hidden_size": {d},
                "num_hidden_layers": 3,
                "intermediate_size": {mlp_h},
                "tie_word_embeddings": false,
                "ponder_steps": 2,
                "num_attention_heads": {nh},
                "num_key_value_heads": {nkv},
                "head_dim": {hd},
                "local_lags": {loc_lags},
                "local_rank": {loc_r},
                "layer_types": ["omega", "gqa", "gated_local"],
                "delta_config": {{
                    "sem_heads": {sem_h},
                    "assoc_heads": {ah},
                    "assoc_slots": {slots},
                    "assoc_top_k": 1,
                    "r_key": {rk},
                    "d_value": {dv}
                }}
            }}"#
        );

        let build_tensors = || -> Vec<(String, Vec<f32>)> {
            let mut t: Vec<(String, Vec<f32>)> = vec![
                ("embed.weight".into(), vec![0.05; vocab * d]),
                ("lm_head.weight".into(), vec![0.05; vocab * d]),
                ("final.weight".into(), vec![1.0; d]),
                ("ponder_norm.weight".into(), vec![1.0; d]),
                ("ponder_proj.weight".into(), vec![0.05; d * d]),
                ("ponder_halt.weight".into(), vec![0.05; d]),
                ("ponder_halt.bias".into(), vec![0.0]),
            ];
            for i in 0..3 {
                let p = format!("blocks.{i}");
                t.push((format!("{p}.ln1.weight"), vec![1.0; d]));
                t.push((format!("{p}.ln2.weight"), vec![1.0; d]));
                t.push((format!("{p}.mlp.w1.weight"), vec![0.05; mlp_h * d]));
                t.push((format!("{p}.mlp.w3.weight"), vec![0.05; mlp_h * d]));
                t.push((format!("{p}.mlp.w2.weight"), vec![0.05; d * mlp_h]));
            }
            // Block 0: omega + block.local wrapper
            t.push(("blocks.0.local.reduce.weight".into(), vec![0.05; loc_r * d]));
            t.push(("blocks.0.local.taps".into(), vec![0.1; loc_lags * loc_r]));
            t.push(("blocks.0.local.expand.weight".into(), vec![0.05; d * loc_r]));
            t.push(("blocks.0.mem.sq.weight".into(), vec![0.05; sem_h * rk * d]));
            t.push(("blocks.0.mem.sk.weight".into(), vec![0.05; sem_h * rk * d]));
            t.push(("blocks.0.mem.sv.weight".into(), vec![0.05; sem_h * dv * d]));
            t.push(("blocks.0.mem.ak.weight".into(), vec![0.05; ah * rk * d]));
            t.push((
                "blocks.0.mem.aq_delta.weight".into(),
                vec![0.05; ah * rk * d],
            ));
            t.push(("blocks.0.mem.av.weight".into(), vec![0.05; ah * dv * d]));
            t.push((
                "blocks.0.mem.s_alpha.weight".into(),
                vec![0.05; sem_h * rk * d],
            ));
            t.push(("blocks.0.mem.s_alpha.bias".into(), vec![1.0; sem_h * rk]));
            t.push(("blocks.0.mem.s_beta.weight".into(), vec![0.05; sem_h * d]));
            t.push(("blocks.0.mem.s_beta.bias".into(), vec![0.0; sem_h]));
            t.push(("blocks.0.mem.a_route".into(), vec![0.1; ah * slots * rk]));
            t.push(("blocks.0.mem.a_rbias".into(), vec![0.0; ah * slots]));
            t.push(("blocks.0.mem.a_beta.weight".into(), vec![0.05; ah * d]));
            t.push(("blocks.0.mem.a_beta.bias".into(), vec![0.0; ah]));
            t.push((
                "blocks.0.mem.W_o.weight".into(),
                vec![0.05; d * (sem_h + ah) * dv],
            ));

            // Block 1: gqa with biases, qk_norm, and gate_proj
            t.push(("blocks.1.mem.q_proj.weight".into(), vec![0.05; nh * hd * d]));
            t.push((
                "blocks.1.mem.k_proj.weight".into(),
                vec![0.05; nkv * hd * d],
            ));
            t.push((
                "blocks.1.mem.v_proj.weight".into(),
                vec![0.05; nkv * hd * d],
            ));
            t.push(("blocks.1.mem.o_proj.weight".into(), vec![0.05; d * nh * hd]));
            t.push(("blocks.1.mem.q_proj.bias".into(), vec![0.0; nh * hd]));
            t.push(("blocks.1.mem.k_proj.bias".into(), vec![0.0; nkv * hd]));
            t.push(("blocks.1.mem.v_proj.bias".into(), vec![0.0; nkv * hd]));
            t.push(("blocks.1.mem.o_proj.bias".into(), vec![0.0; d]));
            t.push(("blocks.1.mem.q_norm".into(), vec![1.0; hd]));
            t.push(("blocks.1.mem.k_norm".into(), vec![1.0; hd]));
            t.push(("blocks.1.mem.gate_proj.weight".into(), vec![0.05; nh * d]));
            t.push(("blocks.1.mem.gate_proj.bias".into(), vec![0.0; nh]));

            // Block 2: gated_local with biases
            t.push(("blocks.2.mem.in_proj.weight".into(), vec![0.05; 3 * d * d]));
            t.push(("blocks.2.mem.in_proj.bias".into(), vec![0.0; 3 * d]));
            t.push(("blocks.2.mem.taps".into(), vec![0.1; 2 * d]));
            t.push(("blocks.2.mem.out_proj.weight".into(), vec![0.05; d * d]));
            t.push(("blocks.2.mem.out_proj.bias".into(), vec![0.0; d]));
            t
        };

        let write_case = |dir: &Path, tensors: &[(String, Vec<f32>)]| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("config.json"), &config_json).unwrap();
            let refs: Vec<(&str, &[f32])> = tensors
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            write_minimal_safetensors(&dir.join("model.safetensors"), &refs);
        };

        // 1. Complete model loads cleanly.
        let ok_dir = base.join("valid");
        write_case(&ok_dir, &build_tensors());
        assert!(load_model_dir(&ok_dir, QuantMode::F32).is_ok());

        // 2. Truncating ANY tensor across embeddings, ponder, wrap.local, MLP, omega, gqa, gated_local must return Err cleanly.
        for target in [
            "embed.weight",
            "lm_head.weight",
            "final.weight",
            "ponder_proj.weight",
            "ponder_halt.bias",
            "blocks.0.local.reduce.weight",
            "blocks.0.local.taps",
            "blocks.0.mlp.w1.weight",
            "blocks.0.mem.W_o.weight",
            "blocks.1.mem.q_proj.bias",
            "blocks.1.mem.k_norm",
            "blocks.1.mem.gate_proj.weight",
            "blocks.1.mem.gate_proj.bias",
            "blocks.2.mem.in_proj.weight",
            "blocks.2.mem.out_proj.bias",
            "blocks.2.mem.taps",
        ] {
            let mut tensors = build_tensors();
            let entry = tensors
                .iter_mut()
                .find(|(name, _)| name == target)
                .unwrap_or_else(|| panic!("missing test tensor {target}"));
            entry.1.pop();
            let bad_dir = base.join(format!("bad_{}", target.replace('.', "_")));
            write_case(&bad_dir, &tensors);
            let res = load_model_dir(&bad_dir, QuantMode::F32);
            assert!(
                res.is_err(),
                "expected Err for truncated tensor {target}, got Ok"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn loader_presets_eos_array_and_truncated_header_guard() {
        // 1. Preset parity with shrf/decoder.py:resolve_layer_types
        assert_eq!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("foundation".into())), 8).unwrap(),
            vec!["omega", "swa", "omega", "gqa", "omega", "swa", "omega", "gqa"]
        );
        assert_eq!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("hybrid_v3".into())), 6).unwrap(),
            vec!["omega", "omega", "omega", "gqa", "omega", "omega"]
        );
        assert_eq!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("hybrid_4_1".into())), 8).unwrap(),
            vec!["omega", "omega", "omega", "gqa", "omega", "omega", "omega", "gqa"]
        );
        assert_eq!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("hybrid_8_1".into())), 4).unwrap(),
            vec!["omega", "omega", "omega", "gqa"]
        );
        assert_eq!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("lfm_hybrid".into())), 5).unwrap(),
            vec!["gated_local", "omega", "swa", "gqa", "gated_local"]
        );
        assert!(
            resolve_layer_types_cfg(Some(&JsonVal::Str("nonexistent_preset".into())), 4).is_err()
        );

        // 2. eos_token_id scalar and array
        let cfg_arr = parse_json(br#"{"eos_token_id":[2,3,2]}"#).unwrap();
        assert_eq!(parse_eos_token_ids(&cfg_arr).unwrap(), vec![2, 3]);
        let cfg_one = parse_json(br#"{"eos_token_id":151645}"#).unwrap();
        assert_eq!(parse_eos_token_ids(&cfg_one).unwrap(), vec![151645]);

        // 3. Truncated 8-byte safetensors claiming 99 MiB header must fail immediately without OOM
        let tmp =
            std::env::temp_dir().join(format!("shrf_trunc_hdr_{}.safetensors", std::process::id()));
        let claimed: u64 = 99 * 1024 * 1024;
        std::fs::write(&tmp, claimed.to_le_bytes()).unwrap();
        let err = SafetensorsReader::open(&tmp).err().unwrap_or_default();
        let _ = std::fs::remove_file(&tmp);
        assert!(err.contains("exceeds file size"), "unexpected err: {err}");
    }
}
