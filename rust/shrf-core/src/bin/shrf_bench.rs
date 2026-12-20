//! Native zero-dep benchmark suite for SHRF Rust Core:
//!   1. FP32 vs Q8_0 vs Q4_0 single-token decode (`tok/s`, `ms/tok`), batched prefill (`tok/s`),
//!      weight memory footprint (`MiB`), and logit cosine similarity vs FP32.
//!   2. `omega_v2` vs `omega_v3` vs `hybrid_v3` CPU throughput across quant modes.
//!   3. `EpisodicStore` keyed SipHash-1-3 vs deterministic FNV-1a under adversarial collision
//!      streams (arXiv:2612.15100), plus AVX2+FMA SIMD cosine/L2 approximate recall latency (`us`).
//!
//! Usage:
//!   shrf-bench [--layers 8] [--d-model 512] [--vocab 4096] [--steps 48] [--prefill 64] [--json]
use std::time::Instant;

use shrf_core::episodic::{EpisodicStore, ExactKey, HashMode, DTYPE_F32};
use shrf_core::loader::{build_synthetic_model, pseudo_vec};
use shrf_core::quant::QuantMode;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n1: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let n2: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    dot / (n1 * n2).max(1e-8)
}

struct ModelBenchResult {
    preset: String,
    quant: &'static str,
    weight_mib: f64,
    decode_tok_s: f64,
    decode_ms_tok: f64,
    prefill_tok_s: f64,
    cos_vs_f32: f32,
}

#[allow(clippy::too_many_arguments)]
fn bench_model(
    preset: &str,
    layers: usize,
    d_model: usize,
    vocab: usize,
    decode_steps: usize,
    prefill_len: usize,
    quant: QuantMode,
    ref_logits: Option<&[f32]>,
) -> Result<(ModelBenchResult, Vec<f32>), String> {
    let mut eng = build_synthetic_model(preset, layers, d_model, vocab, quant)?;
    let weight_mib = (eng.weight_bytes() as f64) / (1024.0 * 1024.0);

    // Measure batched prefill
    let prompt: Vec<u32> = (0..prefill_len)
        .map(|i| ((i * 13 + 5) % vocab) as u32)
        .collect();
    // Warmup prefill + reset
    eng.prefill_hidden_batch(&prompt[..prompt.len().min(8)]);
    eng.reset();

    let mut last_logits = vec![0.0f32; vocab];
    let t_pf = Instant::now();
    if prompt.len() > 1 && !eng.prefill_hidden_batch(&prompt[..prompt.len() - 1]) {
        return Err("prefill benchmark failed".into());
    }
    if !eng.step_token(*prompt.last().unwrap(), &mut last_logits) {
        return Err("prefill benchmark step failed".into());
    }
    let dt_pf = t_pf.elapsed().as_secs_f64();
    let prefill_tok_s = (prefill_len as f64) / dt_pf.max(1e-9);

    let cos_vs_f32 = match ref_logits {
        Some(r) => cosine_sim(r, &last_logits),
        None => 1.0,
    };

    // Measure single-token decode
    for t in 0..4usize {
        if !eng.step_token(((t * 7 + 1) % vocab) as u32, &mut last_logits) {
            return Err("decode warmup step failed".into());
        }
    }
    let t_dec = Instant::now();
    for t in 0..decode_steps {
        if !eng.step_token(((t * 17 + 3) % vocab) as u32, &mut last_logits) {
            return Err("decode benchmark failed".into());
        }
    }
    let dt_dec = t_dec.elapsed().as_secs_f64();
    let decode_tok_s = (decode_steps as f64) / dt_dec.max(1e-9);
    let decode_ms_tok = (dt_dec * 1000.0) / (decode_steps as f64);

    // Compute deterministic parity logits on fresh state for accurate F32 vs Q8/Q4 comparison
    eng.reset();
    let parity_prompt: Vec<u32> = [3u32, 11, 29, 47, 5, 19, 37, 61]
        .iter()
        .map(|&tok| tok % (vocab as u32))
        .collect();
    if !eng.prefill_hidden_batch(&parity_prompt[..parity_prompt.len() - 1]) {
        return Err("parity prefill failed".into());
    }
    let mut parity_logits = vec![0.0f32; vocab];
    if !eng.step_token(*parity_prompt.last().unwrap(), &mut parity_logits) {
        return Err("parity step failed".into());
    }
    let cos_parity = match ref_logits {
        Some(r) => cosine_sim(r, &parity_logits),
        None => cos_vs_f32,
    };

    Ok((
        ModelBenchResult {
            preset: preset.to_string(),
            quant: quant.as_str(),
            weight_mib,
            decode_tok_s,
            decode_ms_tok,
            prefill_tok_s,
            cos_vs_f32: cos_parity,
        },
        parity_logits,
    ))
}

struct CollisionBenchResult {
    n_keys: usize,
    lookups: usize,
    det_ops_s: f64,
    det_mean_probe: f64,
    det_max_probe: u64,
    sip_ops_s: f64,
    sip_mean_probe: f64,
    sip_max_probe: u64,
    speedup: f64,
}

fn bench_episodic_collisions(n_keys: usize, lookup_rounds: usize) -> CollisionBenchResult {
    let mut det =
        EpisodicStore::with_hash_mode(n_keys, None, HashMode::DeterministicFnv1a).unwrap();
    let mut sip = EpisodicStore::new(n_keys, None).unwrap();
    let mask = (det.table_capacity() - 1) as u64;

    // Adaptive adversary crafts n_keys distinct keys mapping into bucket 0 of FNV-1a table!
    let mut adv_keys = Vec::with_capacity(n_keys);
    let mut nonce = 0u64;
    while adv_keys.len() < n_keys {
        let bytes = nonce.to_le_bytes().to_vec();
        let h = HashMode::DeterministicFnv1a.hash_key(4, &[1], &bytes);
        if (h & mask) == 0 {
            adv_keys.push(ExactKey {
                dtype_tag: 4,
                shape: vec![1],
                bytes,
            });
        }
        nonce += 1;
    }

    let val = 1u64.to_le_bytes().to_vec();
    let total_lookups = n_keys * lookup_rounds;

    let t_det = Instant::now();
    for k in &adv_keys {
        det.write(k.clone(), 4, vec![1], val.clone(), None, None);
    }
    let mut hits_det = 0usize;
    for _ in 0..lookup_rounds {
        for k in &adv_keys {
            if det
                .recall_exact(k.dtype_tag, &k.shape, &k.bytes, -1)
                .is_some()
            {
                hits_det += 1;
            }
        }
    }
    let dt_det = t_det.elapsed().as_secs_f64();
    assert_eq!(hits_det, total_lookups);

    let t_sip = Instant::now();
    for k in &adv_keys {
        sip.write(k.clone(), 4, vec![1], val.clone(), None, None);
    }
    let mut hits_sip = 0usize;
    for _ in 0..lookup_rounds {
        for k in &adv_keys {
            if sip
                .recall_exact(k.dtype_tag, &k.shape, &k.bytes, -1)
                .is_some()
            {
                hits_sip += 1;
            }
        }
    }
    let dt_sip = t_sip.elapsed().as_secs_f64();
    assert_eq!(hits_sip, total_lookups);

    let st_det = det.stats();
    let st_sip = sip.stats();
    let total_ops = (n_keys + total_lookups) as f64;
    let det_ops_s = total_ops / dt_det.max(1e-9);
    let sip_ops_s = total_ops / dt_sip.max(1e-9);

    CollisionBenchResult {
        n_keys,
        lookups: total_lookups,
        det_ops_s,
        det_mean_probe: st_det.total_probes as f64 / st_det.total_lookups.max(1) as f64,
        det_max_probe: st_det.max_probe_len,
        sip_ops_s,
        sip_mean_probe: st_sip.total_probes as f64 / st_sip.total_lookups.max(1) as f64,
        sip_max_probe: st_sip.max_probe_len,
        speedup: sip_ops_s / det_ops_s.max(1e-9),
    }
}

struct SimdRecallResult {
    n_entries: usize,
    dim: usize,
    cosine_us: f64,
    l2_us: f64,
}

fn bench_simd_recall(n_entries: usize, dim: usize, queries: usize) -> SimdRecallResult {
    let mut store = EpisodicStore::new(n_entries, None).unwrap();
    let data = pseudo_vec(n_entries * dim, 2026, 1.0);
    let val = 0.0f32.to_le_bytes().to_vec();
    for i in 0..n_entries {
        let row = &data[i * dim..(i + 1) * dim];
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.write(
            ExactKey {
                dtype_tag: DTYPE_F32,
                shape: vec![dim],
                bytes,
            },
            DTYPE_F32,
            vec![1],
            val.clone(),
            None,
            None,
        );
    }
    let q = pseudo_vec(dim, 9999, 1.0);
    // Warmup
    let _ = store.recall_approx(&q, 5, None, true);
    let t_cos = Instant::now();
    for _ in 0..queries {
        let hits = store.recall_approx(&q, 5, None, true);
        std::hint::black_box(hits);
    }
    let cosine_us = (t_cos.elapsed().as_secs_f64() * 1e6) / (queries as f64);

    let t_l2 = Instant::now();
    for _ in 0..queries {
        let hits = store.recall_approx(&q, 5, None, false);
        std::hint::black_box(hits);
    }
    let l2_us = (t_l2.elapsed().as_secs_f64() * 1e6) / (queries as f64);

    SimdRecallResult {
        n_entries,
        dim,
        cosine_us,
        l2_us,
    }
}

fn parse_pos_usize(flag: &str, raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(v) if v >= 1 => v,
        _ => {
            eprintln!("Invalid {flag} value {raw:?} (expected integer >= 1)");
            std::process::exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut layers = 8usize;
    let mut d_model = 512usize;
    let mut vocab = 4096usize;
    let mut steps = 48usize;
    let mut prefill = 64usize;
    let mut json_mode = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--layers" if i + 1 < args.len() => {
                i += 1;
                layers = parse_pos_usize("--layers", &args[i]);
            }
            "--d-model" if i + 1 < args.len() => {
                i += 1;
                d_model = parse_pos_usize("--d-model", &args[i]);
            }
            "--vocab" if i + 1 < args.len() => {
                i += 1;
                vocab = parse_pos_usize("--vocab", &args[i]);
            }
            "--steps" if i + 1 < args.len() => {
                i += 1;
                steps = parse_pos_usize("--steps", &args[i]);
            }
            "--prefill" if i + 1 < args.len() => {
                i += 1;
                prefill = parse_pos_usize("--prefill", &args[i]);
            }
            "--json" => json_mode = true,
            "--help" | "-h" => {
                println!(
                    "Usage: shrf-bench [--layers 8] [--d-model 512] [--vocab 4096] [--steps 48] [--prefill 64] [--json]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let mut model_results = Vec::new();
    for preset in ["hybrid_v3", "omega_v3", "omega_v2"] {
        let (r_f32, ref_logits) = bench_model(
            preset,
            layers,
            d_model,
            vocab,
            steps,
            prefill,
            QuantMode::F32,
            None,
        )
        .expect("f32 bench failed");
        model_results.push(r_f32);
        let (r_q8, _) = bench_model(
            preset,
            layers,
            d_model,
            vocab,
            steps,
            prefill,
            QuantMode::Q8_0,
            Some(&ref_logits),
        )
        .expect("q8 bench failed");
        model_results.push(r_q8);
        let (r_q4, _) = bench_model(
            preset,
            layers,
            d_model,
            vocab,
            steps,
            prefill,
            QuantMode::Q4_0,
            Some(&ref_logits),
        )
        .expect("q4 bench failed");
        model_results.push(r_q4);
    }

    let coll = bench_episodic_collisions(1024, 10);
    let simd_results = vec![
        bench_simd_recall(256, 128, 200),
        bench_simd_recall(1024, 128, 100),
        bench_simd_recall(4096, 128, 40),
    ];

    if json_mode {
        println!("{{");
        println!("  \"config\": {{\"layers\": {layers}, \"d_model\": {d_model}, \"vocab\": {vocab}, \"decode_steps\": {steps}, \"prefill_len\": {prefill}}},");
        println!("  \"models\": [");
        for (idx, m) in model_results.iter().enumerate() {
            let comma = if idx + 1 < model_results.len() {
                ","
            } else {
                ""
            };
            println!(
                "    {{\"preset\": \"{}\", \"quant\": \"{}\", \"weight_mib\": {:.2}, \"decode_tok_s\": {:.2}, \"decode_ms_tok\": {:.3}, \"prefill_tok_s\": {:.2}, \"cos_vs_f32\": {:.5}}}{comma}",
                m.preset, m.quant, m.weight_mib, m.decode_tok_s, m.decode_ms_tok, m.prefill_tok_s, m.cos_vs_f32
            );
        }
        println!("  ],");
        println!(
            "  \"episodic_collision\": {{\"n_keys\": {}, \"lookups\": {}, \"det_fnv1a_ops_s\": {:.1}, \"det_mean_probe\": {:.2}, \"det_max_probe\": {}, \"keyed_siphash13_ops_s\": {:.1}, \"sip_mean_probe\": {:.2}, \"sip_max_probe\": {}, \"speedup\": {:.2}}},",
            coll.n_keys, coll.lookups, coll.det_ops_s, coll.det_mean_probe, coll.det_max_probe, coll.sip_ops_s, coll.sip_mean_probe, coll.sip_max_probe, coll.speedup
        );
        println!("  \"episodic_simd_recall\": [");
        for (idx, s) in simd_results.iter().enumerate() {
            let comma = if idx + 1 < simd_results.len() {
                ","
            } else {
                ""
            };
            println!(
                "    {{\"n_entries\": {}, \"dim\": {}, \"cosine_us\": {:.2}, \"l2_us\": {:.2}}}{comma}",
                s.n_entries, s.dim, s.cosine_us, s.l2_us
            );
        }
        println!("  ]");
        println!("}}");
        return;
    }

    println!("=== SHRF Native Rust Benchmark ({layers}L, d={d_model}, V={vocab}, prefill={prefill}, decode={steps}) ===");
    println!(
        "{:<12} {:<6} {:>9} {:>12} {:>11} {:>13} {:>10}",
        "Preset", "Quant", "Mem(MiB)", "Decode(t/s)", "Latency(ms)", "Prefill(t/s)", "Cos/F32"
    );
    for m in &model_results {
        println!(
            "{:<12} {:<6} {:>9.2} {:>12.1} {:>11.3} {:>13.1} {:>10.5}",
            m.preset,
            m.quant,
            m.weight_mib,
            m.decode_tok_s,
            m.decode_ms_tok,
            m.prefill_tok_s,
            m.cos_vs_f32
        );
    }
    println!();
    println!(
        "=== EpisodicStore Adversarial Collision Test (arXiv:2612.15100, N={} colliding keys, {} lookups) ===",
        coll.n_keys, coll.lookups
    );
    println!(
        "  Deterministic FNV-1a : {:>10.0} ops/s | mean_probe={:>6.2} | max_probe={}",
        coll.det_ops_s, coll.det_mean_probe, coll.det_max_probe
    );
    println!(
        "  Keyed SipHash-1-3    : {:>10.0} ops/s | mean_probe={:>6.2} | max_probe={} | speedup={:.1}x",
        coll.sip_ops_s, coll.sip_mean_probe, coll.sip_max_probe, coll.speedup
    );
    println!();
    println!("=== EpisodicStore AVX2+FMA SIMD Approximate Recall (top_k=5) ===");
    for s in &simd_results {
        println!(
            "  N={:<5} dim={:<4} | cosine={:>7.2} us/query | l2={:>7.2} us/query",
            s.n_entries, s.dim, s.cosine_us, s.l2_us
        );
    }
}
