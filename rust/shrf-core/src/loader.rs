//! Shared zero-dep Safetensors loader and synthetic model builders for `shrf-cli`, `shrf-serve`, and `shrf-bench`.
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path};

use crate::engine::{
    shrf_engine_add_attn_block, shrf_engine_add_local_block, shrf_engine_add_omega_block_v2,
    DecoderEngine, EngineAttnSpec, EngineLocalSpec, EngineMeta, EngineMlpSpec, EngineWrapSpec,
};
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

pub struct SafetensorsReader {
    file: File,
    data_offset: u64,
    tensors: HashMap<String, (String, u64, u64)>,
}

impl SafetensorsReader {
    pub fn open(path: &Path) -> Result<Self, String> {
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

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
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
                    .map(|c| {
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                    })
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
    pub model_name: String,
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
    let eos_id = cfg
        .get("eos_token_id")
        .and_then(JsonVal::as_usize)
        .map(|x| x as u32);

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
                let mut packed = Vec::new();
                for sub in ["sq.weight", "sk.weight", "sv.weight"] {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.{sub}"))?);
                }
                if ah > 0 {
                    for sub in ["ak.weight", "aq_delta.weight", "av.weight"] {
                        packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.{sub}"))?);
                    }
                }
                for sub in [
                    "s_alpha.weight",
                    "s_alpha.bias",
                    "s_beta.weight",
                    "s_beta.bias",
                ] {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.{sub}"))?);
                }
                if ah > 0 {
                    for sub in ["a_route", "a_rbias", "a_beta.weight", "a_beta.bias"] {
                        packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.{sub}"))?);
                    }
                }
                if ocfg.has_surprise() {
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
                if assoc_decay == 1 && ah > 0 {
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.a_alpha.weight"))?);
                    packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.a_alpha.bias"))?);
                }
                packed.extend_from_slice(&sf.read_f32(&format!("{pfx}.mem.W_o.weight"))?);
                unsafe {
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
            other => return Err(format!("unsupported block kind {other} for native engine")),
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
    let emb = pseudo_vec(vocab * d_model, 1, 0.05);
    let norm = vec![1.0f32; d_model];
    if !eng.set_embeddings(&emb, None, &norm) {
        return Err("set_embeddings failed".into());
    }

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
}
