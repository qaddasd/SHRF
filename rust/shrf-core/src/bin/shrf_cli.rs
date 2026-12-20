//! Standalone zero-external-dep Rust CLI for SHRF:
//!   shrf-cli --self-test
//!   shrf-cli --bench [--layers 8] [--d-model 512] [--steps 64] [--quant f32|q8|q4] [--preset hybrid_v3|omega_v3|omega_v2]
//!   shrf-cli --model-dir <dir> [--tokenizer <path>] [--prompt "text" | --tokens 1,2,3] [--max-new 32] [--quant f32|q8|q4]
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use shrf_core::engine::{shrf_engine_prefill_ids, DecoderEngine};
use shrf_core::episodic::{EpisodicStore, ExactKey, DTYPE_F32};
use shrf_core::loader::{build_synthetic_model, load_model_dir, pseudo_vec};
use shrf_core::omega::{
    shrf_omega_free, shrf_omega_new_v2, shrf_omega_set_weights, shrf_omega_step, OmegaConfig,
    OmegaConfigV2,
};
use shrf_core::quant::QuantMode;
use shrf_core::search::shrf_episodic_distances_f32;
use shrf_core::tokenizer::BpeTokenizer;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n1: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let n2: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    dot / (n1 * n2).max(1e-8)
}

fn run_self_test() -> Result<(), String> {
    // 1. Test Omega-v3 C ABI (beta_scale=2.0, prior_surprise=1, dual_hash_routing=1)
    let cfg = OmegaConfigV2 {
        base: OmegaConfig {
            d_model: 32,
            sem_heads: 2,
            assoc_heads: 2,
            assoc_slots: 8,
            assoc_top_k: 2,
            r_key: 8,
            d_value: 8,
            write_lag: 0,
            use_rope: 1,
            surprise_gate: 1,
            use_output_gate: 1,
            route_tau: 0.1,
            gate_power: 1.0,
            rope_theta: 10000.0,
            use_short_conv: 1,
            short_conv_size: 4,
            use_output_norm: 1,
            assoc_decay: 1,
        },
        beta_scale: 2.0,
        prior_surprise: 1,
        randomized_routing: 1,
        dual_hash_routing: 1,
        route_salt: 0xDEAD_BEEF_1337_CAFE,
    };
    let st = shrf_omega_new_v2(cfg, 2);
    if st.is_null() {
        return Err("shrf_omega_new_v2 returned null".into());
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

    // 2. Test episodic distance search + keyed SipHash-1-3 EpisodicStore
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
    let mut ep = EpisodicStore::new(16, None).ok_or("EpisodicStore::new failed")?;
    let k_bytes: Vec<u8> = [1.0f32, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    ep.write(
        ExactKey {
            dtype_tag: DTYPE_F32,
            shape: vec![2],
            bytes: k_bytes.clone(),
        },
        DTYPE_F32,
        vec![1],
        42.0f32.to_le_bytes().to_vec(),
        None,
        None,
    );
    if ep.recall_exact(DTYPE_F32, &[2], &k_bytes, -1).is_none() {
        return Err("EpisodicStore exact recall failed".into());
    }
    let hits = ep.recall_approx(&[0.99, 0.01], 1, None, true);
    if hits.len() != 1 || hits[0].1 > 1e-3 {
        return Err("EpisodicStore SIMD approx recall failed".into());
    }

    // 3. Test native tokenizer roundtrip
    let tok = BpeTokenizer::byte_fallback();
    let sample = "SHRF Omega-v3 native UTF-8 🚀";
    let ids = tok.encode(sample, false, false);
    if tok.decode(&ids, true) != sample {
        return Err("BpeTokenizer byte-fallback roundtrip mismatch".into());
    }

    // 4. Test FP32 vs Q8_0 vs Q4_0 hybrid_v3 decoder parity
    let mut eng32 = build_synthetic_model("hybrid_v3", 4, 64, 128, QuantMode::F32)?;
    let mut eng8 = build_synthetic_model("hybrid_v3", 4, 64, 128, QuantMode::Q8_0)?;
    let mut eng4 = build_synthetic_model("hybrid_v3", 4, 64, 128, QuantMode::Q4_0)?;
    let prompt = [3u32, 11, 42, 7];
    let mut l32 = vec![0.0f32; 128];
    let mut l8 = vec![0.0f32; 128];
    let mut l4 = vec![0.0f32; 128];
    unsafe {
        let p32: *mut DecoderEngine = &mut *eng32;
        let p8: *mut DecoderEngine = &mut *eng8;
        let p4: *mut DecoderEngine = &mut *eng4;
        if !shrf_engine_prefill_ids(p32, prompt.as_ptr(), prompt.len(), l32.as_mut_ptr()) {
            return Err("prefill f32 failed".into());
        }
        if !shrf_engine_prefill_ids(p8, prompt.as_ptr(), prompt.len(), l8.as_mut_ptr()) {
            return Err("prefill q8 failed".into());
        }
        if !shrf_engine_prefill_ids(p4, prompt.as_ptr(), prompt.len(), l4.as_mut_ptr()) {
            return Err("prefill q4 failed".into());
        }
    }
    let cos8 = cosine_sim(&l32, &l8);
    let cos4 = cosine_sim(&l32, &l4);
    if cos8 < 0.99 {
        return Err(format!("Q8 parity cosine {cos8:.4} below 0.99"));
    }
    if cos4 < 0.985 {
        return Err(format!("Q4 parity cosine {cos4:.4} below 0.985"));
    }
    println!(
        "SELF-TEST PASSED (omega_v3=ok, episodic=ok, tokenizer=ok, f32_vs_q8_cos={cos8:.5}, f32_vs_q4_cos={cos4:.5})"
    );
    Ok(())
}

fn run_bench(
    preset: &str,
    layers: usize,
    d_model: usize,
    steps: usize,
    quant: QuantMode,
) -> Result<(), String> {
    if layers == 0 || d_model == 0 || steps == 0 {
        return Err("--layers, --d-model, and --steps must all be >= 1".into());
    }
    let mut eng = build_synthetic_model(preset, layers, d_model, 4096, quant)?;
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
    let mb = (eng.weight_bytes() as f64) / (1024.0 * 1024.0);
    println!(
        "BENCH preset={preset} layers={layers} d_model={d_model} quant={} mem={mb:.2}MiB steps={steps}: {ms_per_tok:.3} ms/tok ({tok_per_s:.1} tok/s)",
        quant.as_str()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_model_dir(
    dir: &Path,
    tokenizer_path: Option<&Path>,
    prompt_text: Option<&str>,
    tokens: &[u32],
    max_new: usize,
    temp: f32,
    top_k: usize,
    quant: QuantMode,
) -> Result<(), String> {
    let mut loaded = load_model_dir(dir, quant)?;

    let tokenizer_opt = if let Some(tp) = tokenizer_path {
        Some(BpeTokenizer::from_file(tp)?)
    } else if prompt_text.is_some() {
        let auto_path = dir.join("tokenizer.json");
        if auto_path.is_file() {
            Some(BpeTokenizer::from_file(&auto_path)?)
        } else {
            Some(BpeTokenizer::byte_fallback())
        }
    } else {
        None
    };

    if let (Some(text), Some(tok)) = (prompt_text, tokenizer_opt.as_ref()) {
        let mut prompt_ids = tok.encode(text, false, false);
        if prompt_ids.is_empty() {
            if let Some(bos) = tok.bos_token_id {
                prompt_ids.push(bos);
            } else {
                return Err("Prompt encoded to zero tokens".into());
            }
        }
        let eos_ids: Vec<u32> = if !loaded.eos_token_ids.is_empty() {
            loaded.eos_token_ids.clone()
        } else if let Some(tok_eos) = tok.eos_token_id {
            vec![tok_eos]
        } else {
            Vec::new()
        };
        let mut out_ids = Vec::with_capacity(max_new);
        let mut stream_dec = tok.stream_decoder(true);
        let mut stdout = io::stdout();
        let t0 = Instant::now();
        let ok = loaded.engine.generate_stream_eos_slice(
            &prompt_ids,
            max_new,
            &eos_ids,
            temp,
            top_k,
            |tid| {
                out_ids.push(tid);
                let chunk = stream_dec.push(tid);
                if !chunk.is_empty() {
                    let _ = stdout.write_all(chunk.as_bytes());
                    let _ = stdout.flush();
                }
                true
            },
        );
        if !ok {
            return Err("generation failed".into());
        }
        let tail = stream_dec.flush();
        if !tail.is_empty() {
            let _ = stdout.write_all(tail.as_bytes());
        }
        println!();
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[shrf-cli] prompt_tokens={} generated_tokens={} quant={} ({:.2} tok/s)",
            prompt_ids.len(),
            out_ids.len(),
            quant.as_str(),
            (out_ids.len() as f64) / dt.max(1e-9)
        );
        return Ok(());
    }

    if tokens.is_empty() {
        return Err("--tokens must contain at least one token ID".into());
    }
    let mut out = Vec::with_capacity(max_new);
    let t0 = Instant::now();
    let ok = loaded.engine.generate_stream_eos_slice(
        tokens,
        max_new,
        &loaded.eos_token_ids,
        temp,
        top_k,
        |tid| {
            out.push(tid);
            true
        },
    );
    if !ok {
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

fn parse_usize_min(flag: &str, raw: &str, min_val: usize) -> usize {
    match raw.parse::<usize>() {
        Ok(v) if v >= min_val => v,
        _ => {
            eprintln!("Invalid {flag} value {raw:?} (expected integer >= {min_val})");
            std::process::exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage:\n  shrf-cli --self-test\n  shrf-cli --bench [--preset hybrid_v3|omega_v3|omega_v2] [--layers N] [--d-model D] [--steps S] [--quant f32|q8|q4] [--q8]\n  shrf-cli --model-dir DIR [--tokenizer PATH] [--prompt TEXT | --tokens 1,2,3] [--max-new N] [--temp F] [--top-k K] [--quant f32|q8|q4] [--q8]"
        );
        return;
    }

    let mut preset = "hybrid_v3".to_string();
    let mut layers = 6usize;
    let mut d_model = 256usize;
    let mut steps = 64usize;
    let mut quant = QuantMode::F32;
    let mut max_new = 16usize;
    let mut temp = 0.0f32;
    let mut top_k = 0usize;
    let mut tokens: Vec<u32> = vec![1, 2, 3];
    let mut model_dir: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut prompt_text: Option<String> = None;
    let mut do_self_test = false;
    let mut do_bench = false;

    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--self-test" => do_self_test = true,
            "--bench" => do_bench = true,
            "--q8" => quant = QuantMode::Q8_0,
            "--q4" => quant = QuantMode::Q4_0,
            "--quant" if idx + 1 < args.len() => {
                idx += 1;
                quant = match QuantMode::from_name(&args[idx]) {
                    Some(q) => q,
                    None => {
                        eprintln!("Invalid --quant value {:?} (expected f32|q8|q4)", args[idx]);
                        std::process::exit(2);
                    }
                };
            }
            "--preset" if idx + 1 < args.len() => {
                idx += 1;
                preset = args[idx].clone();
            }
            "--layers" if idx + 1 < args.len() => {
                idx += 1;
                layers = parse_usize_min("--layers", &args[idx], 1);
            }
            "--d-model" if idx + 1 < args.len() => {
                idx += 1;
                d_model = parse_usize_min("--d-model", &args[idx], 1);
            }
            "--steps" if idx + 1 < args.len() => {
                idx += 1;
                steps = parse_usize_min("--steps", &args[idx], 1);
            }
            "--max-new" if idx + 1 < args.len() => {
                idx += 1;
                max_new = parse_usize_min("--max-new", &args[idx], 1);
            }
            "--temp" if idx + 1 < args.len() => {
                idx += 1;
                temp = match args[idx].parse::<f32>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => v,
                    _ => {
                        eprintln!(
                            "Invalid --temp value {:?} (expected finite float >= 0.0)",
                            args[idx]
                        );
                        std::process::exit(2);
                    }
                };
            }
            "--top-k" if idx + 1 < args.len() => {
                idx += 1;
                top_k = parse_usize_min("--top-k", &args[idx], 0);
            }
            "--model-dir" | "--model" if idx + 1 < args.len() => {
                idx += 1;
                model_dir = Some(PathBuf::from(&args[idx]));
            }
            "--tokenizer" if idx + 1 < args.len() => {
                idx += 1;
                tokenizer_path = Some(PathBuf::from(&args[idx]));
            }
            "--prompt" if idx + 1 < args.len() => {
                idx += 1;
                prompt_text = Some(args[idx].clone());
            }
            "--tokens" if idx + 1 < args.len() => {
                idx += 1;
                let mut parsed = Vec::new();
                for part in args[idx].split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match trimmed.parse::<u32>() {
                        Ok(id) => parsed.push(id),
                        Err(_) => {
                            eprintln!("Invalid token ID {:?} in --tokens", trimmed);
                            std::process::exit(2);
                        }
                    }
                }
                if parsed.is_empty() {
                    eprintln!("--tokens must contain at least one valid u32 token ID");
                    std::process::exit(2);
                }
                tokens = parsed;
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
        run_bench(&preset, layers, d_model, steps, quant)
    } else if let Some(dir) = model_dir {
        run_model_dir(
            &dir,
            tokenizer_path.as_deref(),
            prompt_text.as_deref(),
            &tokens,
            max_new,
            temp,
            top_k,
            quant,
        )
    } else {
        Ok(())
    };
    if let Err(err) = res {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}
