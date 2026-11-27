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
