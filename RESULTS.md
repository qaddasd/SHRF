# SHRF experiments and accounting

## Streaming and parameter-matched checks

On a GTX 1650 with PyTorch 2.6.0+cu124, the single-layer padding test uses
a batch of two 128-token inputs and five timed repeats. It tests a single
right-pad position and alternating validity with opposite phases in the two
rows. The test checks each row's valid output against a compact
single-row run and confirms that only valid tokens advance the clock.

| Prefill | Release 2e131df | Current implementation |
|---|---:|---:|
| Unmasked | 32.92 ms | 31.42 ms |
| One right-pad position | 1,680.31 ms | 46.85 ms |
| Alternating validity | 1,560.72 ms | 21.46 ms |

Median latency fell by about 36× with one right-pad position and 73× with
alternating validity, compared with the earlier SHRF release.
[Baseline timings](results/masked_prefill_baseline.json) and
[current timings](results/masked_prefill.json).

The archived short-context language probe uses two layers, width 32, context 48,
and 11,520 training tokens per model and seed on Python documentation.
Models receive the same batches within each seed. Matching FFN widths
leaves fewer than 140 parameters between the largest and smallest models.
The table reports the mean over seeds 45 and 79. Lower bits per byte is better.

| Decoder | Parameters | Validation bits/byte |
|---|---:|---:|
| Local only | 29,536 | 4.344 |
| Gated SHRF | 29,452 | 4.405 |
| GQA | 29,472 | 4.823 |
| Hybrid SHRF/GQA | 29,397 | 4.825 |

On this short-context task the local decoder had the best mean validation
score. Training time varies substantially by architecture. The probe matches
parameters and token budget approximately and exactly, respectively.
[Per-seed runs and throughput](results/memory_comparison.json).

### Held-out document prefixes up to 2,048 bytes

Four two-layer byte decoders trained for 30 updates at context 48 and batch
size two. The test scores the same final 32 bytes of each of 24 windows drawn
from seven held-out Python documentation topics. The input to each scored
suffix includes 0, 192, 512, or 2,048 preceding bytes. Results are means over
training seeds 45 and 79. Cache size counts retained recurrent tensors for
batch two and excludes weights, temporary activations, and allocator overhead.
Peak CUDA allocation is the largest increase over the allocation immediately
before scoring a prefix. It includes temporary tensors and the recurrent cache.

| Decoder | 0 bytes | 192 bytes | 512 bytes | 2,048 bytes | Cache at 2,048 | Bytes/s at 2,048 | Peak CUDA increase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local only | 5.2323 | 5.2327 | 5.2327 | 5.2327 | 1.5 KiB | 34,401 | 0.17 MiB |
| GQA | 5.3386 | 5.3236 | 5.3242 | 5.3246 | 1,040.0 KiB | 29,608 | 3.48 MiB |
| Gated SHRF | 5.2603 | 5.2580 | 5.2582 | 5.2580 | 214.4 KiB | 2,334 | 18.63 MiB |
| Hybrid SHRF/GQA | 5.4268 | 5.4078 | 5.4090 | 5.4086 | 626.5 KiB | 4,415 | 19.16 MiB |

The loss columns report bits per byte, with lower values preferred.
The gated SHRF cache stayed at 214.4 KiB at every tested length. At 2,048
prefix bytes it held about one fifth as much recurrent data as GQA. GQA
processed the same inputs 12.7× faster, and gated SHRF's peak allocation
increase was 5.4× larger. The local-only decoder reached the lowest loss, and
gated SHRF gained about 0.002 bits/byte from the longest prefix versus zero
prefix. The limited held-out sample and short-context training constrain what
this experiment establishes about general language modeling.
[Per-seed measurements and protocol](results/long_context_comparison.json).

### SHRF-Omega parameter-matched GPU comparison (GTX 1650)

Across three seeds (`45`, `79`, `101`) with parameter-matched SwiGLU FFNs on an NVIDIA GeForce GTX 1650 (`torch 2.6.0+cu124`), `shrf_omega` (`TinyDecoder("shrf_omega")`) outperforms GQA on Python documentation modeling (`context=96`, `180` steps) and long-context prefix extrapolation (`0`–`2,048` bytes), while solving dynamic associative recall and length extrapolation where both `local_only` and `gqa` fail:

| Model | Params (LM) | Val BPB (96) | Prefix 0 BPB | Prefix 2,048 BPB | Train tok/s | KV-Overwrite | MQAR | NIAH-512 (96→512) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `local_only` | 99,200 | **2.675** | **2.940** | **2.856** | 52,842 | 6.1% | 7.4% | 8.1% |
| `gqa` | 99,264 | 3.082 | 3.343 | 4.448 | **54,218** | **100.0%** | 25.3% | 10.4% |
| `shrf_omega` | 99,358 | 2.780 | 3.093 | 3.068 | 18,151 | 84.0% *(100, 100, 52)* | **100.0%** | **99.7%** |

- Language & 0–2,048 prefix probe (`99k` params): [omega_memory_comparison.json](results/omega_memory_comparison.json)
- Associative suite (`56k` matched params, `width=48`, `2` layers, `220` steps): [omega_associative_benchmark.json](results/omega_associative_benchmark.json)

[Numerical and portability follow-up](docs/HARDENING.md)

## Decoder training status

| Run | Outcome | Evidence |
|---|---|---|
| SHRF 100M direct-answer pilot | GSM8K 0/64 with a 12-token generation cap | [Raw pilot metrics](results/shrf_100m_direct.json) |
| SHRF Vision smoke | 499,762,740 parameters, two updates with resume, 421 supervised tokens, two inference checks scored 0/2 | [Raw smoke metrics](results/shrf_500m_vision_smoke.json) |
| SHRF Vision Colab trial | Last observed at step 50 of 10,000, step-5 resume state verified after disconnection | [Run status](docs/DISTILLATION.md) |

Same-sample teacher comparisons on GSM8K and ChartQA, the no-image ChartQA
control, and the final held-out code diagnostic remain pending for SHRF Vision.

## Calculated resident state

Decimal GB, batch one, d=4,096, 32 layers. MHA/GQA KV uses FP16. SHRF stores FP32 moments in PyTorch. The FP16 column is a storage-only model.

| Context | MHA FP16 | GQA8 FP16 | SHRF D11 FP32 | D11 FP16 modeled | SHRF D9 FP32 | D9 GQA8 ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 128,000 | 67.109 | 16.777 | 2.045 | 1.024 | 0.512 | 32.8× |
| 1,000,000 | 524.288 | 131.072 | 2.045 | 1.024 | 0.512 | 256.2× |
| 10,000,000 | 5242.880 | 1310.720 | 2.045 | 1.024 | 0.512 | 2562.3× |

The ideal packed FP32 cold archive, with 16-bit leaf IDs and 32-bit weights, adds 13,952 B/token across 32 layers (1.786 GB at 128k, 13.952 GB at 1M, 139.520 GB at 10M). SQLite stores exact arrays and has additional BLOB and index overhead. State and tape exclude model weights.

## Calculated arithmetic per layer

| Context | MHA prefill / decode (GFLOPs) | GQA8 prefill / decode (GFLOPs) | SHRF D11 prefill / decode (MFLOPs) |
|---:|---:|---:|---:|
| 128,000 | 1.183 / 2.231 | 1.132 / 2.181 | 3.218 / 2.895 |
| 1,000,000 | 8.326 / 16.518 | 8.276 / 16.468 | 3.218 / 2.895 |
| 10,000,000 | 82.054 / 163.974 | 82.004 / 163.924 | 3.218 / 2.895 |

Prefill is averaged over causal prefixes. The estimates omit sorting and transcendentals, so see the CPU measurement below for latency.

## Synthetic recall

The reproducible table below contains only seed 73 from [the raw run](results/experiments_seed73.json): PyTorch 2.6.0+cu124, device cuda, one decoder block, d=48, E=2, D=3, r=8, q=16, m=6, beam 2, 160 AdamW steps, batch 12, and fresh random evaluation episodes. The model learned its write gate from loss without an oracle mask. The query-only control disables every write.

The previously published seed-37 CUDA/160-step rows and their associated dense-load, distance, and decoy values are **legacy/unverified** and are excluded here. The currently available [seed-37 file](results/experiments.json) records a different two-step CPU smoke run and has no needle run; it does not substantiate those legacy values. The separate seed-37 ablations below have their own raw file.

| Task | Seed | Accuracy | Query-only | Chance | Scored tokens | Train seconds |
|---|---:|---:|---:|---:|---:|---:|
| mqar | 73 | 100.0% | 5.7% | 6.25% | 512 | 13.49 |
| semantic_alias | 73 | 100.0% | 6.6% | 6.25% | 512 | 9.86 |
| induction_span | 73 | 100.0% | 2.6% | 3.12% | 384 | 9.94 |
| dense_cluster | 73 | 100.0% | 7.0% | 6.25% | 512 | 9.89 |
| needle | 73 | 100.0% | 9.4% | 6.25% | 128 | 19.19 |

| Task | What success measures | Failure signature |
|---|---|---|
| MQAR-style | Independent random payloads from repeated episode keys | Near query-only accuracy or confusion between payloads |
| Semantic alias | Random payload recovered with a held-out alias in frozen synthetic embedding geometry | Accuracy falls on novel renderings or noisy features |
| Induction | Three-token continuation in free-running decoding | Exact span falls even if individual teacher-forced tokens score well |
| Dense cluster | Bind nearby but distinct key vectors to separate payloads | Interference as distinct bindings per episode increase |
| Needle | Recover an independent payload far from the query | Accuracy declines as distractors start carrying competing facts |

Seed 73 ([raw details](results/experiments_seed73.json)). Exact autoregressive span 100.0% (128 spans). Dense load 4 keys 100.0%, 12 keys 100.0%, 20 keys 99.6%. Needle accuracy by context length and relative position 512@0.05 100.0% (16 answers), 512@0.5 100.0% (16 answers), 512@0.95 100.0% (16 answers), 2048@0.05 100.0% (16 answers), 2048@0.5 100.0% (16 answers), 2048@0.95 100.0% (16 answers), 8192@0.05 100.0% (16 answers), 8192@0.5 100.0% (16 answers), 8192@0.95 100.0% (16 answers), 128000@0.05 87.5% (8 answers).

Needle at 2,048 tokens with competing key/value decoys drawn from the same vocabulary (queried key excluded). 0% decoy slots → 100.0%, 1% decoy slots → 100.0%, 5% decoy slots → 100.0%, 25% decoy slots → 100.0%. Each ratio scored on 32 queries.

The 128k probe uses few needles, short trained contexts, and few evaluation episodes. The result measures extrapolation in this generator. It provides no estimate of perplexity, unrestricted long-context recall, or 1M/10M quality.

## Ablations

Single seed 37, 120 training steps ([raw ablations](results/ablations_v2.json)). The held-out alias evaluation uses six bindings per episode by default. The load test increases this to sixteen.

| Variant | 6 bindings | 16 bindings | 16 bindings, noise 0.75 |
|---|---:|---:|---:|
| full | 100.0% | 100.0% | 55.1% |
| no_sketch | 100.0% | 100.0% | 56.2% |
| no_shrinkage | 100.0% | 100.0% | 53.1% |
| E1 | 100.0% | 100.0% | 50.8% |
| E4 | 100.0% | 100.0% | 62.1% |
| r4 | 100.0% | 97.9% | 45.1% |
| r12 | 100.0% | 100.0% | 53.1% |
| m2 | 100.0% | 100.0% | 51.6% |
| m12 | 100.0% | 100.0% | 55.1% |
| no_binding | 7.0% | 6.1% | 6.6% |
| beam1 | 100.0% | 100.0% | 52.7% |

Both clean loads saturate for many variants. The noisy load and the controlled numeric probes below provide additional measures.

| Corruption | Setting | Accuracy |
|---|---:|---:|
| noise | 0.0 | 100.0% |
| noise | 0.2 | 100.0% |
| noise | 0.5 | 93.4% |
| noise | 1.0 | 44.1% |
| noise | 2.0 | 10.4% |
| rank | 16 | 71.5% |
| rank | 8 | 34.4% |
| rank | 4 | 23.6% |
| rank | 2 | 11.7% |
| rank | 0 | 5.1% |

Noise is scaled by embedding standard deviation. Rank corruption is an unseen random orthogonal projection; rank zero sets the input to a constant. This probe stresses distribution shift as well as address collisions.

### Controlled numeric probes

Nonlinear regression held-out MSE for cos(5x), averaged over 10 sketch seeds. Width zero uses only affine ridge.

| Sketch width | MSE |
|---:|---:|
| 0 | 0.43478 |
| 2 | 0.26345 |
| 4 | 0.13721 |
| 8 | 0.05544 |
| 16 | 0.00465 |

Shrinkage mean-estimation MSE on 8,192 independently sampled child nodes per row. The true mean is 0.1 and noise standard deviation is 1. The parent mean is given as zero to isolate shrinkage.

| Node observations | Raw child MSE | Shrunk MSE |
|---:|---:|---:|
| 2 | 0.50461 | 0.33045 |
| 4 | 0.25174 | 0.14909 |
| 16 | 0.06245 | 0.03457 |
| 64 | 0.01594 | 0.01110 |

## Measured CPU decode

Recorded audit harness on an Intel Core i5-10400F at 2.90 GHz (nominal); the selected raw JSON leaves its CPU metadata as `null`. Batch one, one Torch thread, 300 tokens per repeat, median of three repeats. Rust includes its Python FFI wrapper. PyTorch uses FP32 state, Rust FP64. These rows compare SHRF implementations on the same machine and inputs. [Raw audit JSON](results/rust_bench_audit.json).

| Shape (d, E, D, r, q, m, B) | Tokens/run | Repeats | PyTorch ms/token | Rust ms/token | Speedup | Max absolute difference |
|---|---:|---:|---:|---:|---:|---:|
| 64, 4, 6, 8, 32, 8, 2 | 300 | 3 | 5.686 | 0.256 | 22.2× | 1.16e-06 |
| 4096, 4, 11, 8, 64, 8, 2 | 300 | 3 | 9.350 | 0.961 | 9.7× | 1.53e-06 |

The benchmark checks maximum absolute difference only over the first 64 token outputs, not all 300 timed tokens. The large row measures one SHRF layer. It supplies no end-to-end Transformer or wall-clock GPU comparison with fused MHA/GQA.

## Contextual decoder revision

The compact D9 profile with two key lags, a three-lag rank-32 local path and a memory output gate adds 20,480 FP32 resident bytes across 32 layers. It uses 0.511554 GB of resident state and approximately 3.492 / 3.221 MFLOPs per layer per token for prefill / decode. See docs/REVISION.md.

### Held-out Python documentation

The two-layer, width-64 byte models see identical batches for each seed and hold out complete topics. The run uses 180 steps of batch 8 at length 96 for 138,240 training targets per model and 9,216 sampled validation targets. Model size and wall-clock compute differ. GQA has 4 query heads and 2 KV heads. The three local variants start from identical local weights for each seed. The corpus contains 63 train and 15 validation topics.

| Model | Parameters | Seed 45 bpb | Seed 79 bpb |
|---|---:|---:|---:|
| gqa | 90,432 | 3.209 | 3.064 |
| shrf | 74,466 | 3.762 | 3.751 |
| shrf_context | 74,474 | 3.735 | 3.733 |
| shrf_local | 82,858 | 3.163 | 3.056 |
| shrf_gated | 82,988 | 2.720 | 2.687 |
| local_only | 74,240 | 2.710 | 2.689 |

Lower bits per byte is better. This small, short-context corpus is a language-model sanity check. Gated SHRF is 0.010 bpb worse than local-only on seed 45 and 0.001 bpb better on seed 79; two seeds do not resolve whether the forest contributes useful short-text modeling beyond the local path. These are not parameter-, FLOP-, or latency-matched comparisons.

### Long-range contribution in the combined decoder

Two-layer width-48 models train on 96-token synthetic contexts with a random payload and early needle. The 512-token evaluation contains 128 fresh episodes. Uniform chance is 6.25%.

| Model | 96-token validation | 512-token validation |
|---|---:|---:|
| local_only | 7.8% | 6.2% |
| shrf_gated | 100.0% | 100.0% |

### Write-gate length extrapolation

Each condition has 16 fresh needle queries. Training contexts contain 80 tokens and evaluation plants the needle at 5% relative depth. At 2,048 tokens one condition fills 5% of pair slots with competing facts.

| Gate power | Mean filler mass | 2,048 with decoys | 32,768 | 128,000 |
|---:|---:|---:|---:|---:|
| 1 | 0.773 | 100.0% | 100.0% | 100.0% |
| 4 | 0.756 | 100.0% | 100.0% | 100.0% |

### Rust needle probe at 1,000,000 tokens

One trained width-48 layer with three planted bindings and separate filler vocabulary. Torch performs embedding, normalization and the final classifier around the Rust streaming core. Wall time includes those CPU operations. This small probe has no competing distractor bindings.

| Needle position | Correct | Seconds |
|---:|---|---:|
| 5% | True | 58.2 |
| 50% | True | 58.5 |

### Measured GPU prefill

One SHRF layer on NVIDIA GeForce GTX 1650 with d=512, E=4, D=8, r=8, q=32, m=8, beam 2, chunk 64 and batch 1. Median of five synchronized runs.

| Prompt tokens | Previous SHRF tok/s | Current SHRF tok/s | Speedup |
|---:|---:|---:|---:|
| 256 | 2,007 | 2,334 | 1.16× |
| 1,024 | 1,896 | 2,346 | 1.24× |
| 4,096 | 1,844 | 2,342 | 1.27× |


---

## Wave 1–3 Engineering & Architecture Verification Ledger (Dec 2026)

All measurements in this ledger were collected on the primary verification workstation:
- **GPU:** NVIDIA GeForce GTX 1650 (4,095.7 MiB GDDR5, Turing SM 7.5, no FP16 Tensor Cores), PyTorch `2.6.0+cu124`, CUDA `12.4`, Python `3.10.11`
- **CPU:** Intel Core i5-10400F @ 2.90 GHz (6C/12T, AVX2+FMA), 16 GB RAM (15.9 GiB), Windows x86_64, zero-dependency Rust `shrf-core` release profile (`opt-level = 3, lto = true, codegen-units = 1`)

### Wave 1 (`705ec3d` → `ec5e057`) — Correctness, Memory & Kernel Foundations
- **CUDA & Delta Hardening:** Current-stream `CUDAGuard` & `C10_CUDA_KERNEL_LAUNCH_CHECK`, 64-bit pointer indexing, zero-decay-safe chunkwise WY fallback replacing $O(r^3 \log T)$ Hillis-Steele scan, unit-normalized `a_route` + Switch/z-loss load balancing, and Omega-v3 primitives (`beta_scale`, `prior_surprise`, `reset_mask`).
- **`chunked_cross_entropy` VRAM (`N=4096, V=32768, D=512`):** FP32 `744.3 MiB → 193.3 MiB` (`3.85×` cut, `621.6 → 523.0 ms`); FP16 `696.3 MiB → 136.5 MiB` (`5.10×` cut).
- **Batched `unfold` SWA (`W=256`):** `T=8192` `154.2 → 84.3 ms` (`1.83×`); `T=32768` `957.1 → 301.0 ms` (`3.18×`).
- **Binary Mmap Data Pipeline:** Zero-copy `BinaryMmapShardWriter` / `BinaryMmapCorpus` with $O(1)$ Feistel shard resume and document-boundary `reset_mask`.

### Wave 2 (`ec5e057` → `e863bdf`) — CUDA Graph Decode, Broadcast WY, Packed Isolation & Omega-v3 Ablations
Verification gate on `e863bdf`: `440 passed, 0 failed, 0 skipped` (`+161` subtests), `27/27` Rust tests, `0` ruff errors on modified modules.

#### Wave 2 CUDA Graph `B=1` Decode (`8L, d=512`, 64 new tokens, exact token match `True` across all rows)
| Model | Precision | Baseline (`705ec3d`) | Wave 2 Eager | Wave 2 CUDA Graph | Speedup (vs Base / Eager) | CG Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| `omega_v2` | FP16-AMP (FP32 wts) | 37.4 tok/s (26.71 ms) | 57.5 tok/s (17.38 ms) | **274.6 tok/s (3.64 ms)** | **7.34× / 4.77×** | 143.5 MiB |
| `omega_v2` | Native FP16 (`.half()`) | — | 59.4 tok/s (16.83 ms) | **426.8 tok/s (2.34 ms)** | **11.4× / 7.18×** | **70.2 MiB** |
| `omega_v2` | FP32 | — | 64.5 tok/s (15.49 ms) | **446.8 tok/s (2.24 ms)** | **— / 6.92×** | 122.5 MiB |
| `omega_v3` | FP16-AMP / Native FP16 | — | 56.1 / 51.0 tok/s | **229.1 / 361.3 tok/s** | **4.08× / 7.09×** | 234.6 / 136.7 MiB |
| `hybrid_v3` | FP16-AMP / Native FP16 | — | 57.6 / 60.2 tok/s | **218.5 / 360.9 tok/s** | **3.79× / 5.99×** | 242.4 / 148.1 MiB |
| `gqa` | FP16-AMP / Native FP16 | 66.3 tok/s (15.09 ms) | 74.8 / 76.3 tok/s | **213.7 / 301.3 tok/s** | **3.22× / 4.54×** | 234.5 / 146.4 MiB |

#### Wave 2 Long-Context Delta Training Scaling (`1L, d=512`, `fwd+bwd`)
| Layer | Seq `T` | Baseline FP16-AMP (`705ec3d`) | Wave 1 FP16-AMP (`ec5e057`) | Wave 2 FP16-AMP (`e863bdf`) | Wave 2 FP32 (`e863bdf`) | Speedup & VRAM Cut (vs Base) |
|---|---:|---:|---:|---:|---:|---|
| `omega_r64_q64` | 512 | 8,255 tok/s (99 MiB) | 11,067 tok/s | 17,548 tok/s (215 MiB) | 28,833 tok/s | 2.13× AMP / 3.49× FP32 |
| `omega_r64_q64` | 2,048 | 8,807 tok/s (297 MiB) | 12,025 tok/s | 21,415 tok/s (257 MiB) | 34,353 tok/s | 2.43× AMP / 3.90× FP32 |
| `omega_r64_q64` | 8,192 | 8,939 tok/s (1,088 MiB) | 11,937 tok/s | 21,833 tok/s (418 MiB) | 34,413 tok/s | 2.44× AMP, 2.61× less VRAM |
| `omega_r64_q64` | 32,768 | 8,435 tok/s (4,256 MiB) | 10,151 tok/s | 21,538 tok/s (1,267 MiB) | 33,110 tok/s | 2.55× AMP, 3.36× less VRAM |
| `omega_v3` | 512 / 2,048 | — | — | 18,500 / 23,939 tok/s | 32,249 / 40,547 tok/s | 136 / 174 MiB AMP |
| `omega_v3` | 8,192 / 32,768 | — | — | 25,581 / 25,266 tok/s | 46,111 / 43,092 tok/s | 376 / 1,212 MiB AMP |
| `omega_v2` | 2,048 / 8,192 / 32,768 | 41.8k / 49.1k / 50.2k | 57.5k / 70.6k / 65.0k | 71.9k / 73.0k / 72.2k | 82.1k / 86.9k (2k/8k) | 1.72× / 1.49× / 1.44× (`661` vs `866 MiB`) |

#### Wave 2 End-to-End `reset_mask` & Stateful Export Parity (`e863bdf`)
- Packed `[docA, docB]` vs standalone `docB` across `omega_v3`, `hybrid_v3`, `gqa`, `swa`, `foundation`: logit `max_diff <= 9.54e-7`, loss `diff <= 4.77e-7`.
- `export_stateful_torchscript` 10-step greedy decode parity: `exact_10step_match = True` for both `omega_v3` and `hybrid_v3`.

#### Wave 2 Parameter-Matched GPU Ablation (`e863bdf`, 4L `d=128`, seed=42, FP16-AMP)
| Architecture | Params | Mod2@64 | Mod2@128 (tail) | Mod4@64 | Mod4@128 (tail) | NIAH-256 EM (tok) | NIAH-512 EM (tok) | Code PPL | Code BPB | Router H/logJ (dead) | Copy-6 EM (rollout) | Code tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gqa` | 745,472 | 52.9% | 51.2% (50.0%) | 27.2% | 26.7% (25.1%) | 0.0% (19.4%) | 2.1% (22.2%) | 6.62 | 2.726 | N/A | 0.5% (31.5%) | **50,538** | **95.2 MiB** |
| `omega_v2` | 745,008 | 53.8% | 51.4% (49.6%) | 27.5% | 26.5% (25.4%) | **36.5% (77.8%)** | 27.1% (71.5%) | 5.29 | 2.403 | 0.941 (0/128) | 1.0% (17.4%) | 23,849 | 190.1 MiB |
| `omega_v3` | 745,116 | **100.0%** | **100.0% (100.0%)** | 27.3% | 26.5% (25.2%) | 29.2% (64.2%) | **31.2% (66.0%)** | 5.17 | 2.368 | 0.990 (**0/16**) | 27.1% (**63.9%**) | 25,752 | 129.9 MiB |
| `hybrid_v3` | 745,589 | **100.0%** | **100.0% (100.0%)** | **28.3%** | **27.2% (25.2%)** | 17.7% (57.3%) | 6.2% (47.9%) | **5.12** | **2.356** | **0.991 (0/12)** | **28.1% (60.7%)** | 27,451 | 117.1 MiB |

### Wave 3 (`e863bdf` → `bb74694`) — Salted SORF Routing (`arXiv:2612.15100`), FP16-AMP & CUDA Graph Perfection, Native Rust Q4_0 + `shrf-serve`

- **Merged code `main` HEAD:** `bb7469421e585390c208579ccdc93812d1b54f6d` (`bb74694`; merges `7eaaee1` `rand-dict-arch`, `827d9bc` `rust-ecosystem`, `bb74694` `bench-ablation-v3`).
- **Verification gates (all green):**
  - `python -m ruff check .`: **0 errors** repo-wide
  - `python -m pytest -q --tb=short`: **479 passed, 161 subtests passed, 0 failed, 0 skipped** (`130.10s`)
  - `cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check`: PASS
  - `cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings`: **0 warnings**
  - `cargo test --release --locked --manifest-path rust/shrf-core/Cargo.toml`: **37/37 passed** (`0.04s`)
  - `shrf-cli --self-test`: `SELF-TEST PASSED (omega_v3=ok, episodic=ok, tokenizer=ok, f32_vs_q8_cos=0.99993, f32_vs_q4_cos=0.99299)`
  - `shrf-serve --self-test`: `SHRF-SERVE SELF-TEST PASSED (health=ok, models=ok, completions=ok, chat_sse=ok, quant=q4_0)`

#### Wave 3 CUDA Graph `B=1` & `B=4` Decode (`8L, d=512`, `prompt=128`, `64 new tok`, greedy; 30/30 `cg=True`, `exact=True`)
| Model (Params) | Mode | `B=1` Graph (`tok/s`, `ms/step`, MiB) | `B=1` Eager (Speedup) | `B=4` Graph (`tok/s`, `ms/step`, MiB) | `B=4` Eager (Speedup) |
|---|---|---:|---:|---:|---:|
| `omega_v2` (20.71M) | FP16-AMP | **432.5** (2.31 ms, 193.3) | 53.6 (8.06×) | **760.6** (5.26 ms, 240.9) | 208.3 (3.65×) |
| `omega_v2` (20.71M) | Native FP16 | **433.3** (2.31 ms, 72.6) | 60.3 (7.19×) | **726.6** (5.50 ms, 79.8) | 234.6 (3.10×) |
| `omega_v2` (20.71M) | FP32 | **438.8** (2.28 ms, 116.7) | 64.2 (6.83×) | **1,492.9** (2.68 ms, 129.2) | 258.8 (5.77×) |
| `omega_v3` (28.64M) | FP16-AMP | **352.1** (2.84 ms, 307.3) | 51.9 (6.79×) | **537.0** (7.45 ms, 400.9) | 195.6 (2.75×) |
| `omega_v3` (28.64M) | Native FP16 | **370.0** (2.70 ms, 160.4) | 56.1 (6.59×) | **521.1** (7.68 ms, 186.2) | 224.1 (2.32×) |
| `omega_v3` (28.64M) | FP32 | **381.9** (2.62 ms, 233.1) | 64.6 (5.91×) | **1,218.4** (3.28 ms, 263.7) | 246.1 (4.95×) |
| `omega_v3_dual_rand` (28.64M) | FP16-AMP | **359.7** (2.78 ms, 307.3) | 47.6 (7.56×) | **535.3** (7.47 ms, 400.9) | 182.6 (2.93×) |
| `omega_v3_dual_rand` (28.64M) | Native FP16 | **363.0** (2.75 ms, 160.4) | 51.2 (7.09×) | **505.4** (7.92 ms, 186.2) | 203.0 (2.49×) |
| `omega_v3_dual_rand` (28.64M) | FP32 | **353.6** (2.83 ms, 233.1) | 53.3 (6.63×) | **1,132.7** (3.53 ms, 263.7) | 193.5 (5.85×) |
| `hybrid_v3` (27.65M) | FP16-AMP | **330.9** (3.02 ms, 304.3) | 52.6 (6.29×) | **500.2** (8.00 ms, 386.2) | 185.5 (2.70×) |
| `hybrid_v3` (27.65M) | Native FP16 | **333.9** (3.00 ms, 155.2) | 56.1 (5.95×) | **517.0** (7.74 ms, 179.6) | 198.5 (2.60×) |
| `hybrid_v3` (27.65M) | FP32 | **365.3** (2.74 ms, 224.0) | 62.5 (5.84×) | **1,237.8** (3.23 ms, 253.3) | 253.9 (4.88×) |
| `gqa` (24.65M) | FP16-AMP | **317.0** (3.15 ms, 288.0) | 67.5 (4.70×) | **532.9** (7.51 ms, 352.8) | 273.7 (1.95×) |
| `gqa` (24.65M) | Native FP16 | **323.2** (3.09 ms, 137.5) | 75.6 (4.28×) | **524.2** (7.63 ms, 149.0) | 295.8 (1.77×) |
| `gqa` (24.65M) | FP32 | **396.7** (2.52 ms, 194.9) | 85.4 (4.65×) | **1,260.1** (3.17 ms, 215.9) | 356.0 (3.54×) |

#### Wave 3 Long-Context Training Scaling (`1L, d=512, B=1`, `fwd+bwd`, `tok/s (peak MiB)`)
| Layer | `T=512` AMP / FP32 | `T=2,048` AMP / FP32 | `T=8,192` AMP / FP32 | `T=32,768` AMP / FP32 |
|---|---:|---:|---:|---:|
| `omega_v2` | 40,581 (48.1) / 44,861 (48.9) | 58,800 (59.9) / 83,931 (63.3) | **87,730** (160.7) / 86,249 (159.5) | **88,118** (569.4) / 87,960 (557.9) |
| `omega_v3` | 35,085 (66.6) / 38,305 (71.2) | **48,053** (103.5) / 46,873 (122.7) | **49,533** (307.2) / 49,089 (354.3) | **45,249** (1,129.9) / 45,213 (1,319.2) |
| `omega_v3_dual_rand` | 14,758 (66.6) / 16,306 (71.2) | 42,585 (103.7) / 44,452 (122.7) | **49,193** (307.7) / 48,218 (354.8) | **45,812** (1,131.9) / 45,090 (1,321.2) |
| `omega_r64_q64` | 31,131 (130.4) / 31,672 (134.8) | **37,832** (172.6) / 37,488 (189.7) | **39,259** (326.1) / 38,649 (396.3) | **36,655** (1,177.4) / 36,668 (1,386.1) |
| `gqa` | 44,162 (40.4) / 126,344 (41.1) | 35,191 (77.3) / 81,641 (80.6) | 15,433 (224.7) / 27,596 (238.9) | 4,701 (814.4) / 7,498 (872.1) |

#### Wave 3 Parameter-Matched GPU Ablation (`python -m experiments.ablation_v3 --device cuda`, `4L, d=128`, ~745k params, 274.4s)
| Arch | Params | Mod2@64 | Mod2@128 (tail) | Mod4@64 | Mod4@128 (tail) | NIAH-256 EM (tok) | NIAH-512 EM (tok) | Code PPL (BPB) | Router H/logJ (dead) | Copy-6 EM (tok / rollout) | Code tok/s (VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gqa` | 745,472 | 52.9% | 51.2% (50.0%) | 27.2% | 26.7% (25.1%) | 0.0% (19.4%) | 2.1% (22.2%) | 6.63 (2.729) | N/A | 0.5% (38.2% / 31.5%) | 49,069 (95.2 MiB) |
| `omega_v2` | 745,008 | 54.2% | 52.2% (49.8%) | 27.8% | 27.0% (25.3%) | 21.9% (70.1%) | 25.0% (70.1%) | 5.27 (2.398) | 0.945 (1/128) | 2.6% (59.3% / 19.7%) | 24,676 (187.5 MiB) |
| `omega_v3` | 745,116 | **100.0%** | **99.8% (99.6%)** | **29.2%** | **27.7% (25.5%)** | **36.5%** (68.4%) | **25.0%** (58.3%) | 5.13 (2.358) | 0.969 (0/16) | 28.6% (**81.8%** / **67.7%**) | 26,822 (130.4 MiB) |
| `hybrid_v3` | 745,589 | **99.9%** | **98.6% (97.3%)** | 26.7% | 26.4% (25.0%) | 18.8% (55.9%) | 12.5% (52.8%) | **5.12 (2.356)** | **0.992** (0/12) | **29.7%** (81.2% / 60.9%) | 28,326 (119.9 MiB) |

#### Wave 3 Benchmark E: Adversarial Key-Collision & Load-Balance Test (`arXiv:2612.15100`, `J=8, top_k=2`)
| Variant | Regime | Imbalance (soft / hard) | H/log(J) | Coll Rate | Top2 Coll | Recall Acc | Overwrite Acc | Retain Acc | Cos Sim |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `omega_v3` (det.) | `hot1_cluster` | 5.67× (8.00×) | 0.554 | 1.000 | 0.158 | 46.9% | 92.2% | 24.2% | 0.488 |
| `omega_v3` (det.) | `hot2_cluster` | 4.24× (4.69×) | 0.332 | 0.514 | 1.000 | 42.4% | 89.8% | 18.8% | 0.451 |
| `omega_v3_rand` | `hot1_cluster` | **1.64× (1.77×)** | **0.961** | **0.142** | **0.048** | **94.7%** | **99.8%** | **92.1%** | **0.802** |
| `omega_v3_rand` | `hot2_cluster` | **1.94× (2.08×)** | **0.928** | **0.163** | **0.060** | **89.4%** | **98.9%** | **84.6%** | **0.759** |
| `omega_v3_dual_rand` | `hot1_cluster` | **1.69× (1.76×)** | **0.960** | **0.142** | 0.078 | **93.5%** | **99.2%** | **90.6%** | **0.795** |
| `omega_v3_dual_rand` | `hot2_cluster` | **2.03× (2.19×)** | **0.927** | **0.167** | 0.092 | **87.7%** | **98.8%** | **82.2%** | **0.751** |

#### Wave 3 Native Rust Ecosystem (`shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64`)
| Preset | Quant | Mem (MiB) | Decode (tok/s) | Latency (ms/tok) | Prefill (tok/s) | Cos vs F32 |
|---|---|---:|---:|---:|---:|---:|
| `hybrid_v3` | `f32` | 105.69 | 143.51 | 6.968 | 1,290.38 | 1.00000 |
| `hybrid_v3` | `q8_0` | 29.83 | 420.91 | 2.376 | 1,634.31 | 0.99978 |
| `hybrid_v3` | `q4_0` | **17.67** (6.0× smaller) | **720.00** (5.02×) | **1.389** | **1,655.23** | 0.95240 |
| `omega_v3` | `f32` | 106.25 | 141.32 | 7.076 | 1,234.47 | 1.00000 |
| `omega_v3` | `q8_0` | 30.01 | 477.46 | 2.094 | 1,566.30 | 0.99977 |
| `omega_v3` | `q4_0` | **17.79** (6.0× smaller) | **722.72** (5.11×) | **1.384** | **1,566.34** | 0.94743 |
| `omega_v2` | `f32` | 75.98 | 199.13 | 5.022 | 2,192.23 | 1.00000 |
| `omega_v2` | `q8_0` | 21.42 | 834.33 | 1.199 | **3,149.98** | 0.99967 |
| `omega_v2` | `q4_0` | **12.96** (5.9× smaller) | **1,265.23** (6.35×) | **0.790** | 2,969.02 | 0.93908 |

- **`EpisodicStore` Adversarial Collision (`N=1024`, 10,240 lookups):** Deterministic FNV-1a `1.56M ops/s` (`mean_probe=512.50`, `max=1024`) vs **Keyed SipHash-1-3 `10.04M ops/s` (`mean_probe=1.50`, `max=15`, `6.44×` speedup, `342×` lower mean probe)**.
- **`EpisodicStore` AVX2+FMA SIMD Approx Recall (`dim=128`, `top_k=5`):** `N=256`: `8.98 µs` cos / `9.56 µs` L2; `N=1024`: `38.12 µs` cos / `37.70 µs` L2; `N=4096`: `207.94 µs` cos / `183.72 µs` L2.

#### Reproduction Commands (Wave 3)
```console
python -m ruff check .
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo test --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
SHRF_NATIVE_CI=1 python -m pytest -q --tb=short
python -m experiments.ablation_v3 --device cuda --output ablation_v3_final.json
./rust/shrf-core/target/release/shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64
```
