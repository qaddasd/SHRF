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

---

### Wave 4 (`bf747bd` → Hardened `v6` + `SHRF-Omega v4`) — Full Technical Audit Remediation, Split-KV FlashDecoding v6, Numerical Hardening & Rust v6

- **Hardware / Software:** NVIDIA GeForce GTX 1650 (TU117, CC 7.5 Turing, 14 SMs, 4,096 MiB VRAM, no FP16 Tensor Cores, `memory_fraction=0.95` = `3.80 GiB` cap), Intel Core i5-10400F (6C/12T AVX2+FMA), Python `3.10.11`, PyTorch `2.6.0+cu124`, CUDA `12.4` / `nvcc` `13.0`.
- **CUDA Extension Upgrade:** `shrf_delta_cuda_v5_p3_w6` (BEFORE) → **`shrf_delta_cuda_v6_audit`** (AFTER).
- **Verification Gate (all green):**
  - `python -m ruff check .`: **0 errors** repo-wide
  - `SHRF_NATIVE_CI=1 python -m pytest -q --tb=short` (CUDA): **545 passed, 0 failed**
  - `CUDA_VISIBLE_DEVICES="" SHRF_NATIVE_CI=1 python -m pytest -q --tb=short` (CPU): **481 passed, 0 failed**
  - `cargo fmt -- --check` & `cargo clippy --locked --all-targets -- -D warnings`: **0 warnings**
  - `cargo test --locked --manifest-path rust/shrf-core/Cargo.toml`: **50 passed, 0 failed**
  - Adversarial regression gate (`tests/test_audit_comprehensive_fixes.py` + audit repros): **36/36 passed** (`27/27` CPU + `9/9` CUDA)
  - Strict `SHRFDeltaLayer` `torch._dynamo.explain`: **`3 → 0` graph breaks** (`1` clean graph)

#### Wave 4 Autoregressive Inference BEFORE vs AFTER (`SHRFForCausalLM.generate()`, `max_new=64`, FP16-AMP, Fresh-Runner Warmed Clocks)

![Wave-4 FlashDecoding v6 & CUDA Graph Speedups](docs/assets/wave4-decode-speedups.png)

| Model | Workload (`B`, `ctx`, `pad`, `fast`, `CG`) | BEFORE (ms/tok) | BEFORE (tok/s) | AFTER (ms/tok) | AFTER (tok/s) | **Speedup** | BEFORE → AFTER Peak VRAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`70m_gqa`** | `B=1, ctx=8192, CG=True` | 92.562 | 10.8 | **7.643** *(7.423)* | **130.8** *(134.7)* | **12.11–12.47×** | 735.1 → **707.4** *(KV buf: `96.0→49.5 MB`, `-48.4%`)* | Split-KV FlashDecoding v6 + `kv_cap` `16384→8448`; prefill `3047→1757 ms` (**1.73×**) |
| **`70m_gqa`** | `B=1, ctx=2048, CG=True` | 26.522 | 37.7 | **5.399** | **185.2** | **4.91×** | 564.4 → 746.6* | Split-KV FlashDecoding v6 (*multi-runner cache) |
| **`70m_gqa`** | `B=1, ctx=512, CG=True` | 9.902 | 101.0 | **4.835** | **206.8** | **2.05×** | 500.8 → 553.1 | Split-KV FlashDecoding v6 |
| **`70m_gqa`** | `B=1, ctx=8192, Eager (CG=False)` | 49.460 | 20.2 | **25.824** | **38.7** | **1.92×** | 645.8 → 656.5 | Eager `AttentionLayer._span` wired to `cuda_static_kv_decode` |
| **`70m_hybrid_v3`** | `B=1, ctx=8192, CG=True` | 26.843 | 37.3 | **6.205** *(5.695)* | **161.2** *(175.6)* | **4.33–4.71×** | 624.2 → 695.7 | Split-KV FlashDecoding on 3 GQA layers; prefill `1959→1536 ms` (**1.28×**) |
| **`70m_hybrid_v3`** | `B=1, ctx=2048, CG=True` | 10.453 | 95.7 | **5.269** | **189.8** | **1.98×** | 571.8 → 664.0 | Split-KV FlashDecoding v6 |
| **`70m_hybrid_v3`** | `B=1, ctx=512, CG=True` | 5.853 | 170.9 | **5.181** | **193.0** | **1.13×** | 551.3 → 646.2 | Faster GQA + `delta_assoc_sparse_inplace` register-cached `s_reg` |
| **`70m_hybrid_v3`** | `B=1, ctx=512, Left-Padded, CG=True` | 29.336 *(CG=No)* | 34.1 | **5.259** *(CG=Yes)* | **190.1** | **5.58×** | 477.9 → 640.9 | Left-padded prompts now engage static CUDA Graphs |
| **`70m_hybrid_v3`** | `B=1, ctx=8192, Left-Padded, CG=True` | 48.580 *(CG=No)* | 20.6 | **5.363** *(CG=Yes)* | **186.5** | **9.06×** | — | Split-KV + Left-Pad CG; padded 8K prefill `3408.6→1365.5 ms` (**2.50×** via hoisted `MaskPlan`) |
| **`70m_hybrid_v3`** | `B=4, ctx=512, CG=True + EOS` | 12.676 | 315.6 | **10.577** | **378.2** | **1.20×** | 646.1 → 746.0 | Device-only EOS mask: `_local_scalar_dense` syncs **`67 → 5` (13.4× fewer)** |
| **`70m_hybrid_v3`** | `B=4, ctx=512, Left-Padded, CG=True` | 41.759 *(CG=No)* | 95.8 | **11.002** *(CG=Yes)* | **363.6** | **3.80×** | 539.3 → 711.1 | Batched left-padded CUDA Graph |
| **`70m_hybrid_v3`** | `B=4, ctx=512, Early-EOS (row 0 @ step 8)` | ~41.8 *(CG torn down)* | ~95.8 | **10.215** *(CG=Yes)* | **391.6** | **~4.09×** | — | CUDA Graph stays active across partial-batch EOS |
| **`70m_hybrid_v3`** | `B=1, ctx=512, Manual Eager (fp16_amp)` | 61.740 | 16.2 | **28.125** | **35.6** | **2.20×** | 411.7 → 454.3 | `_w_cat_cache` populated under `@inference_mode` |
| **`70m_hybrid_v3`** | `B=1, ctx=512, Manual Eager (fp32)` | 29.640 | 33.7 | **24.827** | **40.3** | **1.19×** | 300.9 → 343.0 | `_w_cat_cache` + `_route_cache` in `_span` |
| **`70m_hybrid_v3`** | `B=1, ctx=512, Eager Strict (fast=False)` | 113.001 | 8.8 | **87.462** | **11.4** | **1.29×** | 483.1 → 741.4* | `_binding_tensor_dicts` eliminates `122,560` `named_modules` calls |
| **`70m_omega_v3`** | `B=1, ctx=512, CG=True` | 4.713 | 212.2 | 5.279 *(5.068)* | 189.4 *(197.3)* | 0.93× | 565.3 → 678.3 | Flat $`O(1)`$ decode (`ctx=512..8192`) with P0-3 pair-tied RoPE + unbiased routing |
| **`70m_omega_v3`** | `B=1, ctx=8192, CG=True` | 4.638 | 215.6 | 5.868 *(5.008)* | 170.4 *(199.7)* | 0.93× | 571.2 → 679.4 | Prefill `1570→1459 ms` (**1.08×**) |

- **`torch.profiler` Delta (`70m_hybrid_v3`):** `gen_cg_B4_eos` (`64` tok): `aten::_local_scalar_dense` **`67 → 5`** (**13.4× fewer syncs**); `decode_eager_B1_fast` (`20` steps): `aten::cat` `840→480` calls (**`342.07 → 34.63 ms`, 9.88× faster**), `aten::copy_` `3,860→3,320` calls (**`422.00 → 136.04 ms`, 3.10× faster**), `aten::_local_scalar_dense` = **`0`**.

#### Wave 4 Single-Layer & Full-Decoder Training Scaling (`GTX 1650`, 3.80 GiB Cap)

![Wave-4 Layer AMP & Full-Decoder Training Scaling](docs/assets/wave4-layer-training-scaling.png)

| Layer (`1L, B=1, d=512`, Fwd+Bwd ms) | `T` | BEFORE FP32 | AFTER FP32 | **FP32 Gain** | BEFORE FP16-AMP | AFTER FP16-AMP | **AMP Gain** | BEFORE Native-16 | AFTER Native-16 | **Native-16 Gain** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gated_local`** | 512 | 2.59 | 2.64 | 0.98× | 10.87 | **2.67** | **4.07×** | 10.33 | **2.76** | **3.74×** |
| **`gated_local`** | 2048 | 9.16 | 9.37 | 0.98× | 40.23 | **12.30** | **3.27×** | 40.91 | **10.25** | **3.99×** |
| **`gated_local`** | 8192 | 37.41 | 39.33 | 0.95× | 163.78 | **34.23** | **4.78×** | 166.51 | **35.13** | **4.74×** |
| **`gqa`** | 2048 | 27.51 | 27.23 | 1.01× | 37.69 | **28.74** | **1.31×** | 60.04 | **28.55** | **2.10×** |
| **`gqa`** | 8192 | 309.47 | 314.17 | 0.99× | 455.84 | **319.14** | **1.43×** | 535.70 | **316.66** | **1.69×** |
| **`omega_v2`** | 2048 | 26.77 | **19.38** | **1.38×** | 24.84 | **20.00** | **1.24×** | 28.05 | **23.31** | **1.20×** |
| **`omega_v2`** | 8192 | 95.46 | **74.85** | **1.28×** | 93.22 | **77.88** | **1.20×** | 111.12 | **79.90** | **1.39×** |
| **`omega_v3`** | 2048 | 42.86 | 47.90 | 0.89× | 43.69 | 48.00 | 0.91× | 80.18 | **55.84** | **1.44×** |
| **`omega_v3`** | 8192 | 167.02 | 186.03 | 0.90× | 167.79 | 187.96 | 0.89× | 323.73 | **217.59** | **1.49×** |

| Full Decoder (`ckpt=True`, Subprocess-Isolated) | Mode | `T` | BEFORE (ms) | BEFORE (tok/s) | AFTER (ms) | AFTER (tok/s) | **Speedup** | BEFORE → AFTER Alloc (MB) | AFTER MFU (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `70m_hybrid_v3` | `fp32` | 512 | 320.05 | 1,600 | 348.92 | 1,467 | 0.92× | 735.4 → 742.2 | 20.93% |
| `70m_hybrid_v3` | `fp32` | 2048 | 1,281.93 | 1,598 | 1,382.65 | 1,481 | 0.93× | 1,069.9 → 1,074.5 | 22.01% |
| `70m_hybrid_v3` | `fp32` | 8192 | 5,976.39 | 1,371 | 6,594.51 | 1,242 | 0.91× | 2,465.1 → 2,487.8 | 21.40% |
| `70m_hybrid_v3` | `fp32_strict` | 512 | 483.58 | 1,059 | 503.77 | 1,016 | 0.96× | 614.1 → 613.9 | 14.50% |
| `70m_hybrid_v3` | `fp32_strict` | 2048 | 1,548.94 | 1,322 | **1,510.36** | **1,356** | **1.03×** | 754.9 → 754.9 | 20.15% |
| **`70m_hybrid_v3`** | **`fp16_amp`** | 512 | 371.04 | 1,380 | 377.68 | 1,356 | 0.98× | 701.9 → 736.3 | 19.34% |
| **`70m_hybrid_v3`** | **`fp16_amp`** | 2048 | 1,542.94 | 1,327 | **1,457.14** | **1,405** | **1.06×** | 928.0 → 1,074.0 | 20.88% |
| **`70m_hybrid_v3`** | **`fp16_amp`** | 8192 | 7,736.15 | 1,059 | **6,885.23** | **1,190** | **1.12×** | 1,910.2 → 2,471.9 | **20.50%** |
| `70m_omega_v3` | `fp32` | 2048 | 1,434.36 | 1,428 | 1,459.85 | 1,403 | 0.98× | 1,204.9 → 1,209.0 | 20.33% |
| `70m_omega_v3` | `fp32` | 8192 | 5,787.71 | 1,415 | 6,611.08 | 1,239 | 0.88× | 2,915.3 → 2,934.8 | 17.96% |
| `100m_hybrid_v3` (`155.71M`) | `fp32` | 2048 | 2,594.94 | 789 | 2,662.98 | 769 | 0.97× | 2,211.7 → 2,221.3 | 25.05% |
| **`100m_hybrid_v3` (`155.71M`)** | **`fp16_amp`** | 2048 | 2,865.00 | 715 | **2,713.41** | **755** | **1.06×** | 1,928.1 → 2,209.5 | 24.59% |
| `100m_hybrid_v3` (`155.71M`) | `fp16_amp` | 8192 | OOM | — | OOM *(short 68 MiB @ 3.80 GiB)* | — | — | >3,400 → >3,800 | — |

*Honest Training Notes:* FP16-AMP training is **+6% to +12.4% faster**, narrowing the TU117 GTX 1650 FP16-AMP vs FP32 penalty from **29.4% → 4.4%** at `T=8192`. Pure FP32 `omega_v3` pays ~8–10% on TU117 (`1/32`-rate FP64) for P1-1 FP64 `T_inv` conditioning (preventing `0.881` state divergence at `T=16,384, beta=2.0`). `100m_hybrid_v3 T=8192` still exceeds `3.80 GiB` by `68 MiB`, queued for custom `_span` backward activation recomputation.

#### Wave 4 Numerical Stability & Mathematical Hardening Ledger

![Wave-4 Numerical Stability & Precision Hardening](docs/assets/wave4-numerical-hardening.png)

| Audit Item | BEFORE (`bf747bd`) | AFTER (Wave-4 `v6`) | **Improvement / Parity** |
|---|---|---|---|
| **P0-1 FP16 Chunked CE** (`V=32k, N=2048`) | `cos=0.6911`, `rel_err=1.028`; `GradScaler=65536` `N=1` → `Inf/NaN` | **`cos=0.999999`**, **`rel_err=2.0e-4`**; `GradScaler=65536` finite | **~5,000× tighter**, zero overflow |
| **P0-1 FP16 Chunked KL** (`V=32k, N=1024, T=2`) | `cos=0.4956`, `rel_err=0.985`; `N=1` `GradScaler=65536` → `Inf/NaN` | **`cos=0.999999`**, **`rel_err=3.62e-4`** *(native FP16 `0.035021` vs `0.035019` IEEE-754 floor)* | **~2,700× tighter**, zero overflow |
| **P0-2 Aux-Loss-Free Routing** (`ckpt=True`, DDP) | `a_route.grad cos=+0.0108, rel_L2=1.4901`; `SwiGLUMoE CheckpointError`; DDP drift `0.200` | Exact checkpoint grad parity; zero `CheckpointError`; **`ddp_diff = 0.00e+00`** | **100% resolved** (post-bwd callback + `all_reduce` + zero-center) |
| **P0-3 RoPE × Channel Decay** (`lag=10 / 20`) | `|a-b|/(a+b)=1.000`, spread `0.08375` (lag 10) / `0.03909` (lag 20) | Pair-tied `alpha_i == alpha_{i+r/2}`: spread **`1.86e-8` / `7.45e-9`** | **~4.5M–5.2M×** shift-invariance restoration |
| **P0-4/P1 `EpisodicBridge`** (FIFO / dup-key / `use_cache`) | Chunked FIFO diff `1.851`; dup-key `1.239`; `use_cache` `1.376`; dead gate `0.0` | **`0.0`** chunked FIFO/dup-key/`use_cache` parity; `ep_out ~ N(0,1e-3)` + STE | **100% exact parity** |
| **P1-1 WY Conditioning** (`T=16,384, beta=2.0`) | FP32 `T_inv` ($`\kappa_2(L)=1660`$ at $`C=32`$): state error `0.881` | FP64 `32×32` `T_inv` solve: state error **`1.67e-3`** | **527× lower state error** |
| **P2 RoPE Phase Drift** (`pos = 1,000,000`) | FP32 `t * inv_freq`: phase error `2.92e-2 rad` | FP64-phase RoPE: phase error **`2.38e-7 rad`** | **122,000× tighter** |
| **`SHRF-Omega v4` (`omega_v4` / `hybrid_v4`)** | Max init half-life `170` tok; rank-1 $`\mathbb{Z}_2`$; `49.1%` signed surprise suppression | Log-space `[4, 16,384]`; `n_householder=2` $`SO(r_k)`$; norm surprise; all-proj `ShortConv`; `SiLU` gate | Opt-in preset, 100% `v3` backward-compatible |

#### Wave 4 Rust `shrf-core` v6, FFI, Quantization & `torch.compile`

![Wave-4 Rust shrf-core v6 FFI, BPE & Quantization Speedups](docs/assets/wave4-rust-ecosystem.png)

![Wave-4 System Schemas: FlashDecoding v6, Aux-Free Routing & Rust v6](docs/assets/wave4-system-schemas.png)

| Benchmark / Safety Gate | BEFORE (`v5`) | AFTER (`v6`) | **Verified Change** |
|---|---:|---:|---|
| **C ABI Panic & Memory Safety** (`71` v6 exports) | `0/66` `catch_unwind` (5 triggerable `0xC0000409` aborts + NULL write UB) | **`71/71`** (`64` `ffi_guard!` `catch_unwind` + `7` const ABI getters) + `valid_span`/`disjoint`/`try_reserve_exact` | **Zero FFI panics/UB** |
| **`RustEpisodicTier(256×64).export_bank`** | `34.33 ms` (512+ FFI calls) | **`0.0494 ms` (`49.4 µs`)** | **694.9× faster** (1 bulk C-ABI call) |
| **`RustEpisodicTier(256×64).nearest(k=5)`** | `601.9 µs` | **`266.91 µs`** | **2.26× faster** (batch retrieval + SIMD) |
| **`RustBpeTokenizer` 512-char merge chain** | `24.17 ms`–`140+ ms` ($`O(L^2)`$–$`O(L^3)`$) | **`0.1964 ms` cold / `0.0146 ms` warm** | **123×–1,600×+ faster** ($`O(L\log L)`$ DLL + heap + cache) |
| **`RustOmega` `omega_v2` / `omega_v3` (`d=512, B=1`)** | `51.88 µs` / `272.53 µs` (`step`) | **`37.49 µs`** / **`117.25 µs`** (`step_into`) | **1.38× / 2.32× faster** (zero-alloc) |
| **`RustDecoderEngine` `hybrid_v3` (`8L d=512 V=4096`)** | `f32: 132.7` / `q8: 344.6` / `q4: 516.0` tok/s *(legacy `cos=0.939`)* | `step_into`: **`f32: 138.8` / `q8: 377.5` / `q4: 503.4`** (`gen: 514.5`) | **+5–10%** (`f32/q8`); **Q4_0 20-seed median `cos=0.995` (min `0.986`, `20/20 > 0.985`)** |
| **`RustDecoderEngine` `omega_v3` (`8L d=512 V=4096`)** | `f32: 121.7` / `q8: 321.7` / `q4: 243.9` tok/s | `step_into`: **`f32: 133.2` / `q8: 334.3` / `q4: 423.5`** (`gen: 508.7`) | **+4–74%** (`step_into`) |
| **`SwiGLUMoE` Rust Parity** (`router_bias` + `shared_expert`) | `max_abs=1.36`, `cos=0.844 / 0.886` | **`max_abs=2.77e-6`, `cos=1.000000`** | **Exact parity restored** |
| **Strict `SHRFDeltaLayer` `torch._dynamo.explain`** | `3` graph breaks (`4` graphs) | **`0` graph breaks (`1` graph)** | **3 → 0 breaks** |

#### Reproduction Commands (Wave 4)
```console
python -m ruff check .
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo test --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
SHRF_NATIVE_CI=1 python -m pytest -q --tb=short
CUDA_VISIBLE_DEVICES="" SHRF_NATIVE_CI=1 python -m pytest -q --tb=short
python -m pytest -q tests/test_audit_comprehensive_fixes.py
python experiments/plot_audit_figures.py
```
