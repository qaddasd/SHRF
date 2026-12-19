# SHRF & SHRF-Omega: Dual-Mode Householder Delta-Rule and Randomized Associative Sequence Memory

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](pyproject.toml)
[![CUDA Custom Ops](https://img.shields.io/badge/CUDA-WY%20%26%20Graph%20Ops-76b900.svg)](shrf/_cuda_ops.py)
[![Rust Zero-Dep](https://img.shields.io/badge/Rust-shrf--core%20(0%20deps)-dea584.svg)](rust/shrf-core/Cargo.toml)
[![Technical Report](https://img.shields.io/badge/Paper-PDF%20(32%20pp.)-b31b1b.svg)](paper/SHRF_Technical_Report.pdf)
[![Manus Labs Telegram](https://img.shields.io/badge/Telegram-manus__labs-26A5E4.svg)](https://t.me/manus_labs)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Abstract.** **SHRF** (*Shrinkage Heap Regression Forest*) and **SHRF-Omega** (`SHRFDeltaLayer`, presets `omega_v2`, `omega_v3`, and `hybrid_v3`) implement a modular sequence-memory architecture for causal language models developed by **Manus Labs** ([Telegram](https://t.me/manus_labs)), combining strictly $`O(1)`$ recurrent state per token, exact zero-decay-safe chunkwise WY parallel training, Householder-generalized Delta-Rule updates ($`\beta_t \in (0, 2]`$) for cyclic state tracking, per-stream salted randomized associative routing motivated by dynamic dictionary lower bounds (Yingchareonthawornchai & Zuzic, 2026), end-to-end packed document isolation (`reset_mask`), zero-break full-block `torch.compile` + `FlexAttention` + Triton-compiled chunked cross-entropy training (scaling to **38,389 tok/s** on NVIDIA H100-80GB), static-cache CUDA Graph decoding, and a zero-external-dependency native Rust inference ecosystem (`shrf-core`: FP32/Q8_0/Q4_0 AVX2+FMA engine, keyed SipHash-1-3 `EpisodicStore`, native ByteLevel BPE tokenizer, `shrf-cli`, `shrf-serve`, and `shrf-bench`). End-to-end validation includes **SHRF-350M**, a randomly initialized `362.64M`-parameter bilingual (`RU + EN + Code + Math`) `hybrid_v3` foundation and chat model trained over `1.887B` unique pretraining tokens and `98.3M` assistant-only SFT tokens across NVIDIA L4, A100-40GB/80GB, and H100-80GB GPUs and exported as a `368 MiB` `Q8_0` GGUF v3 artifact.

[Technical Report (PDF)](paper/SHRF_Technical_Report.pdf) · [LaTeX Source](paper/shrf_technical_report.tex) · [Mathematical Formalization](docs/FORMALIZATION.md) · [Rust Ecosystem Spec](docs/RUST_ECOSYSTEM.md) · [Complexity Model](docs/COMPLEXITY.md) · [Benchmark Ledger](RESULTS.md) · [Streaming & Snapshots](docs/STREAMING.md) · [Reproducing Experiments](docs/REPRODUCING.md) · [Critical Audit & Roadmap](SHRF_CRITICAL_AUDIT_AND_ROADMAP.md)

---

## 1. Motivation & Theoretical Foundations

### 1.1 $`O(1)`$ Recurrent State, Householder Delta-Rule, and Prior-Surprise Gating
Standard Transformer decoders maintain a key-value cache whose memory and per-token decode arithmetic grow linearly with sequence length $`T`$, forcing quadratic $`O(T^2)`$ training complexity. Conversely, classical linear RNNs with purely positive decays ($`\alpha_t \in (0, 1)`$, $`\beta_t \in (0, 1]`$) suffer from two fundamental bottlenecks: (i) strictly non-negative state-transition eigenvalues prevent exact parity or cyclic group tracking ($`\mathbb{Z}_2, \mathbb{Z}_4`$), and (ii) fixed-rank dense states experience capacity interference when overwriting long-range key-value bindings.

**SHRF-Omega v3 (`SHRFDeltaLayer`)** addresses both issues within a unified $`O(1)`$-state architecture:
1. **Householder Delta-Rule Updates (`beta_scale = 2.0`):** Extending step rates to $`\beta_t \in (0, 2]`$ permits eigenvalues of the rank-1 update operator $`(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)`$ to reach $`-1`$ (exact Householder reflections) while preserving spectral stability $`\|I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\|_2 \le 1`$, unlocking exact length-extrapolated state tracking.
2. **Dual-Mode Semantic + Routed Associative Memory:** Multi-timescale semantic KDA heads (`sem_heads`) capture continuous local and global language statistics, while sparse top-$`k`$ key-routed associative slots (`assoc_heads * assoc_slots`) provide low-interference persistent bindings with exact Delta overwriting.
3. **Causal Pre-Update Surprise Gating (`prior_surprise = True`, `write_lag = 0`):** Associative write gates are modulated by the strictly pre-update semantic prediction error $`\mathbf{v}_t^{\text{sem}} - (S_{t-1}^{\text{sem}})^\top (\boldsymbol{\alpha}_t \odot \mathbf{k}_t)`$, computed in a single fused WY scan pass (`return_pred=True`) without a hardcoded single-token `pos+1` shortcut.

### 1.2 Connection to Dynamic Dictionary Lower Bounds (arXiv:2612.15100)
Whereas Fredman, Komlós, and Szemerédi (1984) proved that *static* dictionaries of $`N`$ keys admit deterministic $`O(N)`$-space structures with worst-case $`O(1)`$ lookups, **Yingchareonthawornchai and Zuzic (2026)** (*Constant-Time Dynamic Dictionaries Need Randomness*, `arXiv:2612.15100`, formally verified in Lean) proved that **no deterministic $`O(N)`$-space dynamic dictionary** can support online insertions and lookups in $`O(1)`$ time—not even amortized: in the cell-probe model, an adaptive sequence of $`O(N)`$ operations forces $`\Omega(N \log\log\log N)`$ total time (and strictly $`O(1)`$ lookups force polynomial insertion time).

We carefully distinguish exact discrete dictionaries from continuous neural memory rather than overclaiming an equivalence:
- **Exact Discrete Dynamic Dictionary (`rust/shrf-core/src/episodic.rs`):** `EpisodicStore` stores arbitrary exact `(dtype_tag, shape, raw_bytes)` keys with online insert, revision, FIFO eviction, and lookup. Directly operationalizing the lower bound, each store seeds a per-instance 128-bit **keyed SipHash-1-3** Robin-Hood hash table from OS entropy so adaptive key sequences cannot trigger worst-case probe-chain collapse.
- **Continuous Neural Associative Routing (`shrf/delta.py`):** While `SHRFDeltaLayer` operates on fixed-budget continuous rank-1 slots rather than an asymptotically growing discrete dictionary, a deterministic routing matrix $`\hat{A}_{\text{route}}`$ induces fixed Voronoi partitions on $`\mathbb{S}^{r-1}`$ that an adaptive or clustered key stream can collapse onto 1–2 hot slots. SHRF-Omega v3 provides opt-in **per-stream salted orthogonal routing** (`randomized_routing=True`) and **2-table Power-of-Two-Choices salted routing** (`dual_hash_routing=True`) keyed by a per-stream 64-bit `route_salt` persisted in `SHRFDeltaState`, randomizing Voronoi slot boundaries per stream while preserving exact query-key consistency ($`\mathbf{q} \approx \mathbf{k}`$) and full end-to-end differentiability.

### 1.3 Hybrid Composition (`hybrid_v3`) and Packed Document Isolation (`reset_mask`)
To combine $`O(1)`$ state tracking and long-context memory efficiency with exact multi-token span copy, SHRF provides arbitrary per-layer composition (`"omega"`, `"omega_v2"`, `"omega_v3"`, `"shrf"`, `"gqa"`, `"swa"`, `"local"`, `"gated_local"`), with **`hybrid_v3`** implementing a canonical **3:1 schedule** (`[omega_v3, omega_v3, omega_v3, gqa]`). All block types and loss paths support end-to-end boolean **`reset_mask`** (`[B, T]`), guaranteeing exact zero-leakage isolation ($`\le 10^{-6}`$ logit and gradient parity vs standalone documents) during packed multi-document training.

---

## 2. Mathematical Formulation

A complete derivation of Classic SHRF, SHRF-Omega v2/v3, chunkwise WY parallelization, salted routing, and `reset_mask` invariants is given in [docs/FORMALIZATION.md](docs/FORMALIZATION.md). The core SHRF-Omega v3 equations are summarized below.

### 2.1 Householder Delta-Rule Recurrence
With depthwise-convolved, $`\ell_2`$-normalized keys/queries ($`\|\mathbf{k}_t\|_2 = \|\mathbf{q}_t\|_2 = 1`$), channel-wise decay $`\boldsymbol{\alpha}_t \in (0, 1)^r`$, and step rate $`\beta_t = s_\beta \sigma(\mathbf{w}_\beta^\top \mathbf{x}_t + b_\beta) \in (0, 2]`$ ($`s_\beta = 2.0`$ in `omega_v3`):

$$
D_t = \mathrm{diag}(\boldsymbol{\alpha}_t) S_{t-1}, \qquad \hat{\mathbf{v}}_{t|t-1} = D_t^\top \mathbf{k}_t, \qquad \mathbf{w}_t = \beta_t (\mathbf{v}_t - \hat{\mathbf{v}}_{t|t-1})
$$

$$
S_t = D_t + \mathbf{k}_t \mathbf{w}_t^\top = (I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathrm{diag}(\boldsymbol{\alpha}_t) S_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top, \qquad \mathbf{y}_t = S_t^\top \mathbf{q}_t
$$

### 2.2 Zero-Decay-Safe Chunkwise WY Parallelization
Over each chunk of length $`C`$ (e.g., $`C = 32`$) with prefix/suffix channel decay products $`D_{i,c} = \prod_{m=0}^{i} \alpha_{m,c}`$, $`E_{i,c} = \prod_{m=i+1}^{C-1} \alpha_{m,c}`$, $`P_c = D_{C-1,c}`$, and strictly lower-triangular key Gram matrix $`K_{i,j} = \langle \mathbf{k}_i, \mathbf{k}_j \odot \prod_{m=j+1}^{i} \boldsymbol{\alpha}_m \rangle`$ ($`i > j`$):

$$
\bigl(I_C + \mathrm{diag}(\boldsymbol{\beta}) K\bigr) \begin{bmatrix} \tilde{U} & \tilde{W} \end{bmatrix} = \begin{bmatrix} \mathrm{diag}(\boldsymbol{\beta}) V & \mathrm{diag}(\boldsymbol{\beta})(K_{\text{raw}} \odot D) \end{bmatrix}, \qquad W = \tilde{U} - \tilde{W} S_0
$$

$$
Y = (Q_{\text{raw}} \odot D) S_0 + Q W, \qquad \hat{V}_{\text{prior}} = (K_{\text{raw}} \odot D) S_0 + K W, \qquad S_C = \mathrm{diag}(P) S_0 + (K_{\text{raw}} \odot E)^\top W
$$

This avoids $`\log/\exp`$ clamping (exact at $`\alpha = 0`$), runs in $`O(T C r + T r q)`$ FLOPs and $`O(T r + T q)`$ activation memory, and recovers pre-update surprise $`\hat{V}_{\text{prior}}`$ in a single pass.

### 2.3 Salted Randomized Multi-Slot Associative Routing (3-Round SORF)
For associative head $`a`$ with unit-normalized anchors $`\hat{A}_{\text{route}}^{(a)} \in \mathbb{R}^{J \times r}`$ and per-stream 64-bit salt $`s_b \in \mathbb{Z}_{2^{64}}`$, a deterministic $`O(r \log r)`$ 3-round overlapping Walsh-Hadamard SORF orthogonal operator $`Q_{a,t}(s_b) = \prod_{m=0}^{2}(D_{a,t}^{(m)} W_r) \in O(r)`$ (bit-exact across Python/CUDA and Rust `shrf-core`) rotates the slot partition per stream:

$$
\hat{A}_{\text{eff}}^{(b,a)} = \hat{A}_{\text{route}}^{(a)} Q_{a,0}(s_b), \qquad \boldsymbol{\ell}_{b,t}^{(a)}(\mathbf{u}) = \frac{\hat{A}_{\text{eff}}^{(b,a)} \mathbf{u} + \mathbf{b}_{\text{route}}^{(a)}}{\tau}
$$

With `dual_hash_routing = True`, slots are partitioned into two independently salted tables ($`J_0 = \lfloor J/2 \rfloor`$ under $`Q_{a,0}(s_b)`$, $`J_1 = J - J_0`$ under $`Q_{a,1}(s_b)`$), selecting top-$`\lfloor k/2 \rfloor`$ and top-$`\lceil k/2 \rceil`$ slots respectively under a joint softmax so correlated keys cannot collide simultaneously in both tables. Training enforces Switch-style load balancing plus router $`z`$-loss to prevent dead-slot collapse.

### 2.4 Hybrid-v3 Layer Schedule

```math
\mathrm{layer\_types}(\texttt{"hybrid\_v3"}, L) = \bigl(\texttt{omega\_v3},\; \texttt{omega\_v3},\; \texttt{omega\_v3},\; \texttt{gqa}\bigr)^{\times \lceil L/4 \rceil}_{1:L}
```

---

## 3. Architecture & System Overview

```mermaid
flowchart TB
    subgraph DATA["Packed Data and Tokenization"]
        MMAP["BinaryMmapCorpus (.bin/.idx)<br/>O(1) Feistel shard resume + reset_mask"]
        TOK["UniversalTokenizer (Python)<br/>Rust ByteLevel BPE (tokenizer.rs)"]
    end

    subgraph PYCUDA["PyTorch / Custom CUDA Stack (shrf/)"]
        EMB["Token Embedding + RMSNorm"]
        SCHED{"Modular Block Scheduler (layer_types)<br/>reset_mask causal isolation"}
        OMEGA["SHRFDeltaLayer (Omega-v3)<br/>Sem KDA (beta in (0,2], prior_surprise)<br/>+ Salted 1/2-Table Assoc Slots"]
        WY["CUDA Custom Ops (shrf_delta)<br/>Chunkwise WY · Broadcast Assoc WY<br/>Fused T=1 · CUDA Graph Static Decode"]
        HYB["AttentionLayer (GQA / SWA · RoPE)<br/>LocalLayer · Classic SHRFLayer"]
        HEAD["Chunked Cross-Entropy / KL<br/>SHRFForCausalLM · SHRFHFForCausalLM<br/>Stateful TorchScript / ONNX / GGUF"]
    end

    subgraph RUST["Zero-Dep Native Rust Ecosystem (rust/shrf-core/)"]
        RENG["DecoderEngine (engine.rs · omega.rs)<br/>FP32 / Q8_0 / Q4_0 AVX2+FMA<br/>MatvecPool + Tiled Batched Prefill"]
        REPI["EpisodicStore (episodic.rs)<br/>Keyed SipHash-1-3 Robin-Hood Table<br/>+ AVX2 SIMD Cosine Recall"]
        BINS["Standalone Binaries<br/>shrf-cli · shrf-serve (OpenAI SSE) · shrf-bench"]
    end

    MMAP --> EMB
    TOK --> EMB
    EMB --> SCHED
    SCHED -->|"3x omega_v3"| OMEGA
    OMEGA --> WY
    WY --> HEAD
    SCHED -->|"1x gqa / swa / local / shrf"| HYB
    HYB --> HEAD
    HEAD -.->|"C ABI v1/v2 · GGUF / safetensors"| RENG
    HEAD -.->|"RustEpisodicTier / backend=rust"| REPI
    RENG --> BINS
    REPI --> BINS
```

Static SVG reference diagrams: [SHRF-Omega Architecture](docs/assets/omega-architecture.svg) · [Classic SHRF Architecture](docs/assets/architecture.svg).

---

## 4. Empirical Results & Ablations

All metrics below were measured directly on the merged codebase (`main` commit `bb74694`) using a single workstation: **NVIDIA GeForce GTX 1650** (4 GiB GDDR5, Turing SM 7.5, no FP16 Tensor Cores), **Intel Core i5-10400F @ 2.90 GHz** (6C/12T, AVX2+FMA, 16 GB RAM), Python `3.10.11`, PyTorch `2.6.0+cu124`, CUDA `12.4`, and zero-dependency Rust `shrf-core` (`--release`).

### 4.1 Static-Cache CUDA Graph Autoregressive Decode (`8L, d=512`, `prompt=128`, `64 new tok`)
All 30 `(model, precision, batch)` configurations achieved `use_cuda_graph=True` and **`exact_token_match=True`** against eager decoding (FP16-AMP pre-casts and pins fused projections inside `_CUDAGraphDecodeRunner`, matching Native FP16 within `0.2–5%`):

| Model (Params) | Precision | `B=1` CUDA Graph (`ms/step`, VRAM) | `B=1` Eager (Speedup) | `B=4` CUDA Graph (`ms/step`, VRAM) | `B=4` Eager (Speedup) |
|---|---|---:|---:|---:|---:|
| `omega_v2` (20.71M) | FP16-AMP | **432.5 tok/s** (2.31 ms, 193.3 MiB) | 53.6 (**8.06×**) | **760.6 tok/s** (5.26 ms, 240.9 MiB) | 208.3 (3.65×) |
| `omega_v2` (20.71M) | Native FP16 | **433.3 tok/s** (2.31 ms, 72.6 MiB) | 60.3 (**7.19×**) | **726.6 tok/s** (5.50 ms, 79.8 MiB) | 234.6 (3.10×) |
| `omega_v2` (20.71M) | FP32 | **438.8 tok/s** (2.28 ms, 116.7 MiB) | 64.2 (6.83×) | **1,492.9 tok/s** (2.68 ms, 129.2 MiB) | 258.8 (**5.77×**) |
| `omega_v3` (28.64M) | FP16-AMP | **352.1 tok/s** (2.84 ms, 307.3 MiB) | 51.9 (6.79×) | **537.0 tok/s** (7.45 ms, 400.9 MiB) | 195.6 (2.75×) |
| `omega_v3` (28.64M) | Native FP16 / FP32 | **370.0 / 381.9 tok/s** (160.4 / 233.1 MiB) | 56.1 / 64.6 (6.59× / 5.91×) | **521.1 / 1,218.4 tok/s** (186.2 / 263.7 MiB) | 224.1 / 246.1 (2.32× / 4.95×) |
| `omega_v3_dual_rand` (28.64M) | FP16-AMP | **359.7 tok/s** (2.78 ms, 307.3 MiB) | 47.6 (**7.56×**) | **535.3 tok/s** (7.47 ms, 400.9 MiB) | 182.6 (2.93×) |
| `hybrid_v3` (27.65M) | FP16-AMP | **330.9 tok/s** (3.02 ms, 304.3 MiB) | 52.6 (6.29×) | **500.2 tok/s** (8.00 ms, 386.2 MiB) | 185.5 (2.70×) |
| `hybrid_v3` (27.65M) | Native FP16 / FP32 | **333.9 / 365.3 tok/s** (155.2 / 224.0 MiB) | 56.1 / 62.5 (5.95× / 5.84×) | **517.0 / 1,237.8 tok/s** (179.6 / 253.3 MiB) | 198.5 / 253.9 (2.60× / 4.88×) |
| `gqa` (24.65M) | FP16-AMP | **317.0 tok/s** (3.15 ms, 288.0 MiB) | 67.5 (4.70×) | **532.9 tok/s** (7.51 ms, 352.8 MiB) | 273.7 (1.95×) |
| `gqa` (24.65M) | Native FP16 / FP32 | **323.2 / 396.7 tok/s** (137.5 / 194.9 MiB) | 75.6 / 85.4 (4.28× / 4.65×) | **524.2 / 1,260.1 tok/s** (149.0 / 215.9 MiB) | 295.8 / 356.0 (1.77× / 3.54×) |

*Note: Timings include the 128-token prefill plus 64 decode steps inside `SHRFForCausalLM.generate`. Enabling 3-round SORF + 2-table dual-hash routing (`omega_v3_dual_rand`) incurs ~0% decode latency overhead. Because the GTX 1650 lacks FP16 Tensor Cores, compute-bound `B=4` FP32 GEMMs outpace FP16 GEMMs.*

### 4.2 Long-Context Training Throughput & Peak VRAM Scaling (`1L, d=512, B=1`, `fwd+bwd`)
At $`T = 32{,}768`$ in FP16-AMP, **`omega_v2` is 18.7× faster**, **`omega_v3` is 9.6× faster**, and **`omega_r64_q64` ($`J=16`$) is 7.8× faster** than quadratic `gqa`. Hardware-adaptive `_FP32LinearFn` + packed WY CUDA kernels allow FP16-AMP to match or beat FP32 at $`T \ge 2{,}048`$ while reducing peak VRAM by `14–18%`:

| Layer (`1L, d=512, B=1`) | `T=512` AMP / FP32 | `T=2,048` AMP / FP32 | `T=8,192` AMP / FP32 | `T=32,768` AMP / FP32 |
|---|---:|---:|---:|---:|
| `omega_v2` | 40,581 (48.1) / 44,861 (48.9) | 58,800 (59.9) / 83,931 (63.3) | **87,730** (160.7) / 86,249 (159.5) | **88,118** (569.4) / 87,960 (557.9) |
| `omega_v3` | 35,085 (66.6) / 38,305 (71.2) | **48,053** (103.5) / 46,873 (122.7) | **49,533** (307.2) / 49,089 (354.3) | **45,249** (1,129.9) / 45,213 (1,319.2) |
| `omega_v3_dual_rand` | 14,758 (66.6) / 16,306 (71.2) | 42,585 (103.7) / 44,452 (122.7) | **49,193** (307.7) / 48,218 (354.8) | **45,812** (1,131.9) / 45,090 (1,321.2) |
| `omega_r64_q64` (`J=16`) | 31,131 (130.4) / 31,672 (134.8) | **37,832** (172.6) / 37,488 (189.7) | **39,259** (326.1) / 38,649 (396.3) | **36,655** (1,177.4) / 36,668 (1,386.1) |
| `gqa` | 44,162 (40.4) / **126,344** (41.1) | 35,191 (77.3) / 81,641 (80.6) | 15,433 (224.7) / 27,596 (238.9) | 4,701 (814.4) / 7,498 (872.1) |

*(Entries report `tok/s (peak MiB)`.)*

### 4.3 Parameter-Matched GPU Architecture Ablation (`experiments/ablation_v3.py`, `4L, d=128`, ~745k params)
All four architectures are FFN-width matched within `0.08%` parameters and trained on strictly disjoint train/eval splits (`FP16-AMP`, GTX 1650):

| Arch | Params | Mod2@64 | Mod2@128 (tail) | Mod4@64 | Mod4@128 (tail) | NIAH-256 EM (tok) | NIAH-512 EM (tok) | Code PPL (BPB) | Router $H/\log J$ (dead) | Copy-6 EM (tok / rollout) | Code tok/s (VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gqa` | 745,472 | 52.9% | 51.2% (50.0%) | 27.2% | 26.7% (25.1%) | 0.0% (19.4%) | 2.1% (22.2%) | 6.63 (2.729) | N/A | 0.5% (38.2% / 31.5%) | **49,069** (**95.2 MiB**) |
| `omega_v2` | 745,008 | 54.2% | 52.2% (49.8%) | 27.8% | 27.0% (25.3%) | 21.9% (70.1%) | **25.0%** (70.1%) | 5.27 (2.398) | 0.945 (1/128) | 2.6% (59.3% / 19.7%) | 24,676 (187.5 MiB) |
| `omega_v3` | 745,116 | **100.0%** | **99.8% (99.6%)** | **29.2%** | **27.7% (25.5%)** | **36.5%** (68.4%) | **25.0%** (58.3%) | 5.13 (2.358) | 0.969 (**0/16**) | 28.6% (**81.8%** / **67.7%**) | 26,822 (130.4 MiB) |
| `hybrid_v3` | 745,589 | **99.9%** | **98.6% (97.3%)** | 26.7% | 26.4% (25.0%) | 18.8% (55.9%) | 12.5% (52.8%) | **5.12 (2.356)** | **0.992** (**0/12**) | **29.7%** (81.2% / 60.9%) | 28,326 (119.9 MiB) |

**Key Observations:**
- **Householder State Tracking (`beta_scale=2.0`):** `omega_v3` and `hybrid_v3` solve Mod-2 parity at `99.9–100.0%` and extrapolate `2×` in length (`64 → 128`) at `98.6–99.8%`, whereas `gqa` and `omega_v2` (`beta_scale=1.0`) remain at `~50%` chance.
- **Language Modeling, Copy & Dead-Slot Prevention:** `hybrid_v3` (`PPL 5.12`, `Copy-6 EM 29.7%`) and `omega_v3` (`PPL 5.13`, `NIAH-256 36.5%`, `Copy-6 rollout 67.7%`) outperform both `omega_v2` (`5.27`, `2.6%` Copy-6) and `gqa` (`6.63`, `0.5%` Copy-6), with **0 dead slots** (`H/log J = 0.969–0.992`). Meanwhile, `gqa` retains the short-context (`T=256`) throughput and VRAM lead.

### 4.4 Adversarial Key-Collision & Load-Balance Evaluation (`arXiv:2612.15100`, Benchmark E)
Black-box deterministic router probing (`probe_adversarial_keys`) constructs distinct unit keys targeting hot slot `0` (`hot1_cluster`) or top-2 slots `{0, 1}` (`hot2_cluster`, starving 6/8 slots) on identical-weight `SHRFDeltaLayer` instances ($`J=8`$, $`\text{top-}k=2`$, $`K=3 r_{\text{key}}`$ writes + $`r_{\text{key}}`$ in-place overwrites across 16 streams × 4 trials):

| Variant | Regime | Imbalance (soft / hard) ↓ | $H/\log J$ ↑ | Coll Rate ↓ | Top-2 Coll ↓ | Recall Acc ↑ | Overwrite Acc ↑ | Retention Acc ↑ | Cos Sim ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `omega_v3` (deterministic) | `hot1_cluster` | 5.67× (8.00×) | 0.554 | 1.000 | 0.158 | 46.9% | 92.2% | 24.2% | 0.488 |
| `omega_v3` (deterministic) | `hot2_cluster` | 4.24× (4.69×) | 0.332 | 0.514 | 1.000 | 42.4% | 89.8% | 18.8% | 0.451 |
| `omega_v3_rand` (SORF) | `hot1_cluster` | **1.64× (1.77×)** | **0.961** | **0.142** | **0.048** | **94.7%** | **99.8%** | **92.1%** | **0.802** |
| `omega_v3_rand` (SORF) | `hot2_cluster` | **1.94× (2.08×)** | **0.928** | **0.163** | **0.060** | **89.4%** | **98.9%** | **84.6%** | **0.759** |
| `omega_v3_dual_rand` (2-table) | `hot1_cluster` | **1.69× (1.76×)** | **0.960** | **0.142** | 0.078 | **93.5%** | **99.2%** | **90.6%** | **0.795** |
| `omega_v3_dual_rand` (2-table) | `hot2_cluster` | **2.03× (2.19×)** | **0.927** | **0.167** | 0.092 | **87.7%** | **98.8%** | **82.2%** | **0.751** |

Per-stream salted SORF routing (`omega_v3_rand` and `omega_v3_dual_rand`) collapses adversarial load imbalance from `5.67–8.00×` down to `1.64–2.19×`, boosts routing entropy from `0.332–0.554` to `0.927–0.961`, and lifts associative recall from `42.4–46.9%` to **`87.7–94.7%`** (non-overwritten retention from `18.8–24.2%` to **`82.2–92.1%`**).

### 4.5 Native Rust Ecosystem (`shrf-bench`, Intel i5-10400F AVX2+FMA CPU)
Measured with `shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64`:

| Preset (`8L, d=512, V=4096`) | Quant | Weights (MiB) | Decode (tok/s) | Latency (ms/tok) | Tiled Prefill (tok/s) | Logit Cos vs F32 |
|---|---|---:|---:|---:|---:|---:|
| `hybrid_v3` | `f32` | 105.69 | 143.51 | 6.968 | 1,290.38 | 1.00000 |
| `hybrid_v3` | `q8_0` | 29.83 (3.5× smaller) | 420.91 (2.93×) | 2.376 | 1,634.31 | 0.99978 |
| `hybrid_v3` | `q4_0` | **17.67 (6.0× smaller)** | **720.00 (5.02×)** | **1.389** | **1,655.23** | 0.95240 |
| `omega_v3` | `f32` | 106.25 | 141.32 | 7.076 | 1,234.47 | 1.00000 |
| `omega_v3` | `q8_0` | 30.01 (3.5× smaller) | 477.46 (3.38×) | 2.094 | 1,566.30 | 0.99977 |
| `omega_v3` | `q4_0` | **17.79 (6.0× smaller)** | **722.72 (5.11×)** | **1.384** | **1,566.34** | 0.94743 |
| `omega_v2` | `f32` | 75.98 | 199.13 | 5.022 | 2,192.23 | 1.00000 |
| `omega_v2` | `q8_0` | 21.42 (3.5× smaller) | 834.33 (4.19×) | 1.199 | **3,149.98** | 0.99967 |
| `omega_v2` | `q4_0` | **12.96 (5.9× smaller)** | **1,265.23 (6.35×)** | **0.790** | 2,969.02 | 0.93908 |

- **Keyed `EpisodicStore` Adversarial Hash-Collision Stress (`N=1024`, 10,240 lookups):** Deterministic FNV-1a collapses to `1.56M ops/s` (`mean_probe = 512.50`, `max = 1024`), whereas OS-CSPRNG keyed **SipHash-1-3** sustains **`10.04M ops/s`** (`mean_probe = 1.50`, `max = 15` — **`6.44×` faster**, **`342×` shorter mean probe chain**).
- **AVX2+FMA SIMD Approximate Recall (`dim=128`, `top_k=5`):** `N=256`: **`8.98 µs`** cosine / `9.56 µs` L2 · `N=1024`: **`38.12 µs`** cosine / `37.70 µs` L2 · `N=4096`: **`207.94 µs`** cosine / `183.72 µs` L2.

### 4.6 End-to-End Bilingual Model: SHRF-350M (`hybrid_v3`, `362.64M` Parameters)

To validate SHRF-Omega v3 beyond controlled ablations and single-layer microbenchmarks, we trained **SHRF-350M** from random initialization across four datacenter GPU tiers (NVIDIA L4, A100-40GB, A100-80GB, and H100-80GB HBM3) using a custom bilingual Byte-Level BPE tokenizer, six open streaming pretraining corpora, five assistant-only SFT corpora, and quantized `Q8_0` GGUF v3 export.

#### Architecture, Parameter Accounting & State Compression
| Component / Hyperparameter | Exact Value | Parameter / State Metric | Exact Size |
|---|---|---|---:|
| Layer schedule (`hybrid_v3`, 3:1) | `18 omega_v3 + 6 gqa` (GQA at `3, 7, 11, 15, 19, 23`) | Total parameters (tied embeddings) | **362,639,620** (`362.64M`) |
| Width / FFN (`d / I`) | `1,024 / 3,072` (`3× SwiGLU`) | Non-embedding parameters | `312,307,972` (`312.31M`) |
| GQA attention (`H_q / H_kv / d_h`) | `16 / 4 / 64` (`rope_theta=500,000`, QK-Norm, head gate) | Tied embeddings (`V = 49,152`) | `50,331,648` (`50.33M`) |
| Omega-v3 (`H_s / H_a / J / top-k`) | `8 / 2 / 4 / 2` (`r = q = 64`, `beta_scale = 2.0`, `prior_surprise`, aux-loss-free) | `18 omega_v3` / `6 gqa` blocks | `239.84M` / `72.46M` |
| Tokenizer (custom Byte-Level BPE) | `49,152` vocab, NFC, `Digits(individual_digits=True)`, 10 chat/think tags | Constant recurrent state (`B=1`, FP32) | **4.73 MiB** (`4,956,096 B`) |
| Fertility (matched RU vs. EN probe) | `22` tokens RU vs. `21` tokens EN | GQA KV slope (`B=1`, FP16, `6L` vs. `24L`) | **6,144 B/tok** (vs. `24,576 B/tok`) |
| Quantized deployment artifact | `shrf_350m_q8_0.gguf` (GGUF v3 `Q8_0`) | Resident state @ `T=32,768` (`B=1`) | **196.72 MiB** (vs. `768.00 MiB`, **3.90×**) |

#### Multi-GPU Training Throughput & Full-Stack Optimizations (`T=2,048`, BF16 AMP, FP32 Master Weights)
Profiling packed multi-document training exposed four systems bottlenecks: (i) Dynamo graph breaks from `is_current_stream_capturing()` guards and non-contiguous CUDA WY backward `.register_fake` metadata; (ii) dense boolean `reset_mask` disabling FlashAttention-2 in GQA layers; (iii) a fixed `8M`-element buffer cap fragmenting `chunked_cross_entropy` into `170`-token micro-GEMMs at `V=49,152`; and (iv) PyArrow arena inflation (`82.1–84.2 GiB` host RAM) across six concurrent streaming Parquet datasets. Fixing all four yields zero-break full-block `torch.compile(fullgraph=True)` (FP32 parity: `loss diff = 0.0`, `max grad diff = 1.34e-7`), shared `FlexAttention` document-isolated `BlockMask` dispatch (`9.77e-4` max FP16 diff vs. SDPA), VRAM-adaptive `128M`-element Triton-compiled softmax CE chunks, and a **`3.7×` host-RAM reduction** (`82.1 → 21.7–22.2 GiB` via `system_memory_pool`, Parquet column projection, `MALLOC_ARENA_MAX=2`, and `malloc_trim(0)`):

| GPU / Stage | Optimization Stack | Batch (`micro × accum`) | Steady Throughput | Speedup vs. L4 | Peak VRAM | Host RAM |
|---|---|---:|---:|---:|---:|---:|
| NVIDIA L4 (22 GiB) — Pretrain | Full (`blocks` + Flex + Triton CE) | `4 × 16` (`131K` tok) | `7,053–7,092 tok/s` | `1.00×` | `16.24 GiB` | `25.6 GiB` |
| A100-SXM4-40GB — Pretrain | Baseline (`mlp` compile) | `8 × 8` (`131K` tok) | `12,921–12,948 tok/s` | `1.83×` | `34.98 GiB` | `80.2 GiB` |
| A100-SXM4-80GB — Pretrain | Baseline (`mlp` compile + low-RAM) | `8 × 8` (`131K` tok) | `13,023–13,048 tok/s` | `1.84×` | `34.71 GiB` | `21.9 GiB` |
| **A100-SXM4-80GB — Pretrain** | **Full (`blocks` + Flex + 128M Triton CE)** | **`16 × 4`** (`131K` tok) | **`22,450–22,820 tok/s`** | **`3.21×`** (**`1.75×` A100**) | `45.43 GiB` | **`21.7 GiB`** |
| **H100-80GB HBM3 — Cooldown** | **Full (`blocks` + Flex + 128M Triton CE)** | **`16 × 4`** (`131K` tok) | **`38,209–38,389 tok/s`** | **`5.42×`** (**`2.94×` base A100**) | `47.07 GiB` | — |
| H100-80GB HBM3 — Stage 2 SFT | Full (`blocks` + Flex + 128M Triton CE) | `8 × 4` (`65.5K` tok) | **`28,032 tok/s`** (mean) | — | — | — |

#### Training Trajectory, Corpora & Exported Artifact
- **Pretraining (`1.887B` unique tokens, WSD schedule `lr = 6e-4`, `aux_loss_free_balance=True`):** Six open streaming sources (`FineWeb-Edu sample-10BT` 30%, `Cosmopedia-v2` 20%, `FineWeb-2 rus_Cyrl` 20%, Russian `Wikipedia` 10%, `FineMath-4+` 10%, `Vezora/Tested-143k-Python-Alpaca` 10%). Cross-entropy dropped from `~9.99` (`PPL ~21,846`) → `3.22` (`PPL 25.1`, `229.4M tok`) → `2.97` (`PPL 19.4`, `491.5M tok`) → `2.75` (`PPL 15.7`, `819.2M tok`) → **`2.53` (`PPL 12.6`, `1,835.0M tok`; best batches `CE 2.15 / PPL 8.6`)**. Auxiliary router $z$-loss remained negligible (`4e-5 → 5.2e-4`). A final `400`-step H100 cosine cooldown (`52.4M tok`, `lr: 2e-4 → 2e-5`) completed at **`1,887.4M` total unique tokens** (`CE 2.6327 / PPL 13.9`, min `2.4758 / PPL 11.9`).
- **Stage 2 Chat & Reasoning SFT (`98.3M` packed dialogue tokens on H100):** Five open streaming corpora (`IlyaGusev/saiga_scored` 30%, `Vikhrmodels/GrandMaster-PRO-MAX` 25%, `HuggingFaceH4/ultrachat_200k` 20%, `m-a-p/CodeFeedback-Filtered-Instruction` 15%, `open-r1/OpenR1-Math-220k` 10%) with strict assistant-only loss masking (`-100` on system/user turns), `1,500` steps (`lr: 5e-5 → 2.5e-6`). Loss decreased from `1.9841` (step 20) to **`1.4764` min** (step 1,160; final 10-interval mean **`1.6615`**).
- **Quantized Artifact:** `shrf_350m_q8_0.gguf` — **`385,828,192` bytes (`367.95 MiB`, `1.064 B/param`)**, `3.76×` smaller than FP32 master weights. *(Weights remain private and are not published to GitHub/Hugging Face Hub.)*

#### Honest Zero-Shot Qualitative Assessment & Token-Budget Analysis
Probed unedited immediately after SFT (`temp=0.6, top_p=0.9, rep_penalty=1.12, max_new=160`), **SHRF-350M-Chat** cleanly handles fluent bilingual (`RU`/`EN`) assistant turn-taking, markdown sections/lists, fenced Python blocks, and `<|end|>` termination. However, factual recall (e.g., Earth–Sun distance), algorithmic synthesis (`binary_search`), data-structure distinctions (`stack` vs. `queue`), and multi-digit arithmetic (`17 × 24`) exhibit hallucinations. This matches scaling-law expectations: **`1.887B` tokens across `362.64M` parameters equals only `5.2` tokens/parameter** — roughly **`3.8×` below the Chinchilla-optimal ratio** (`20` tok/param ≈ `7.25B` tokens) and far below modern overtrained compact LLMs (`1,000–3,000+` tok/param).

Historical benchmarks, classic SHRF synthetic recall suites, and full Wave 1–3 provenance logs are archived in [RESULTS.md](RESULTS.md).

---

## 5. Native Rust Ecosystem (`shrf-core`)

`rust/shrf-core/` compiles with **zero external crate dependencies** into both a shared C ABI library (`shrf_core.dll` / `libshrf_core.so` / `libshrf_core.dylib`) and three standalone native binaries. See [docs/RUST_ECOSYSTEM.md](docs/RUST_ECOSYSTEM.md) for the complete C ABI, quantization, and server specification.

```console
# Build release library and all binaries (shrf-cli, shrf-serve, shrf-bench)
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml

# Run native self-tests & benchmark harness
./rust/shrf-core/target/release/shrf-cli --self-test
./rust/shrf-core/target/release/shrf-serve --self-test
./rust/shrf-core/target/release/shrf-bench

# Native BPE text generation (zero Python runtime)
./rust/shrf-core/target/release/shrf-cli \
    --model-dir models/my-shrf-hybrid \
    --tokenizer models/my-shrf-hybrid/tokenizer.json \
    --prompt "Explain constant-space recurrent memory:" --max-new 64 --quant q4

# OpenAI-compatible HTTP/1.1 + SSE inference server
./rust/shrf-core/target/release/shrf-serve \
    --model models/my-shrf-hybrid \
    --tokenizer models/my-shrf-hybrid/tokenizer.json \
    --quant q8 --host 127.0.0.1 --port 8080
```

Python FFI bindings (`shrf/rust_backend.py` and `shrf/episodic.py`):
- **`RustDecoderEngine(model, quant="f32" | "q8" | "q4")`**: full hybrid decoder (`omega_v3`, `hybrid_v3`, `gqa`, `swa`, `local`, `gated_local`, `SwiGLUMoE`, `PonderNet`) with batched tiled prefill and `MatvecPool` multithreading.
- **`RustEpisodicTier` / `EpisodicTier(..., backend="rust")`**: keyed SipHash-1-3 Robin-Hood exact dynamic dictionary with AVX2+FMA SIMD cosine approximate recall and full Python snapshot compatibility.

---

## 6. Installation, Quickstart & Production Workflows

### Requirements & Installation
Python 3.10+, PyTorch 2.6+, NumPy (`>=1.26`). CUDA toolkit is optional (enables JIT-compiled `shrf_delta::*` custom ops and CUDA Graph decode). Rust 1.75+ is optional for native CPU binaries and FFI.

```console
python -m pip install -e ".[test,dev]"
```

### 6.1 `omega_v3` & `hybrid_v3` with Packed `reset_mask` and `chunked_cross_entropy`
```python
import torch
from shrf import SHRFForCausalLM, SHRFUniversalConfig, chunked_cross_entropy

cfg = SHRFUniversalConfig(
    vocab_size=32_768,
    hidden_size=512,
    num_hidden_layers=8,
    intermediate_size=1408,
    layer_types="hybrid_v3",  # 3:1 omega_v3 + gqa (or "omega_v3")
    delta_config={"randomized_routing": True, "dual_hash_routing": True},
)
model = SHRFForCausalLM(cfg).cuda()

# Packed two-document batch with strict cross-document isolation + chunked CE loss
input_ids = torch.randint(0, cfg.vocab_size, (2, 1024), device="cuda")
reset_mask = torch.zeros_like(input_ids, dtype=torch.bool)
reset_mask[:, 0] = True
reset_mask[:, 512] = True  # Second document begins at position 512

# SHRFForCausalLM automatically uses chunked_cross_entropy (<=32 MiB logit buffer)
# and masks cross-document targets to -100 whenever labels is passed.
out = model(input_ids, labels=input_ids, reset_mask=reset_mask, chunk_loss_tokens=512)
(out.loss + out.aux_loss).backward()
```

### 6.2 Zero-Copy `BinaryMmapCorpus` Streaming Dataset
```python
from shrf import BinaryMmapCorpus, BinaryMmapShardWriter, make_binary_dataloader

with BinaryMmapShardWriter("data/shards", vocab_size=32_768, eos_token_id=2) as writer:
    writer.add_document(list(range(10, 400)))
    writer.add_document(list(range(50, 450)))

# Direct zero-copy corpus iteration or PyTorch DataLoader
corpus = BinaryMmapCorpus("data/shards", seq_len=512, seed=42)
loader = make_binary_dataloader("data/shards", seq_len=512, batch_size=4, seed=42, num_workers=0)
batch = next(iter(loader))  # dict with input_ids, labels, reset_mask
```

### 6.3 Static-Cache CUDA Graph Decode, Stateful Export & Hugging Face Interop
```python
from shrf import (
    SHRFForCausalLM,
    export_gguf,
    export_stateful_onnx,
    export_stateful_torchscript,
    shrf_from_hf_config,
    transplant_hf_weights,
)

# CUDA Graph B=1 / B>1 decode (auto-enabled on CUDA with fast_mode)
out_ids = model.eval().generate(input_ids[:1, :32], max_new_tokens=64, use_cuda_graph=True)

# Stateful flat-tensor TorchScript / ONNX autoregressive decode export + GGUF v3
export_stateful_torchscript(model, "artifacts/hybrid_v3_stateful.pt", seq_len=1)
export_stateful_onnx(model, "artifacts/hybrid_v3_stateful.onnx", seq_len=1)
export_gguf(model, "artifacts/hybrid_v3_q8.gguf", quantize="q8_0")

# Zero-dep HF config translation & weight transplant (or optional transformers SHRFHFForCausalLM)
shrf_cfg = shrf_from_hf_config("path/to/hf/config.json", layer_types="hybrid_v3")
shrf_model = SHRFForCausalLM(shrf_cfg)
report = transplant_hf_weights(shrf_model, hf_state_dict)
shrf_model.save_pretrained("models/transplanted-hybrid-v3")
```

When Hugging Face `transformers` is installed, `shrf.SHRFHFConfig` and `shrf.SHRFHFForCausalLM` (`shrf/hf_adapter.py`) subclass `PreTrainedConfig`, `PreTrainedModel`, and `GenerationMixin` directly for `Trainer`, `PEFT`/LoRA, and `lm-eval-harness`.

---

## 7. Reproducibility & Verification

Run the full verification and benchmark suite from the repository root:

```console
# 1. Static lint check (0 errors repo-wide)
python -m ruff check .

# 2. Native Rust formatting, clippy lints, unit tests, and release build
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo test --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml

# 3. Full Python + CUDA + Native Rust test suite (479 passed, 161 subtests passed, 0 failed, 0 skipped)
SHRF_NATIVE_CI=1 python -m pytest -q --tb=short

# 4. Parameter-matched GPU ablation suite (Benchmarks A–E incl. Adversarial Key-Collision)
python -m experiments.ablation_v3 --device cuda --output results/ablation_v3_run.json

# 5. Native Rust CPU throughput & keyed SipHash-1-3 collision benchmark
./rust/shrf-core/target/release/shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64
```

Additional legacy and diagnostic scripts are documented in [docs/REPRODUCING.md](docs/REPRODUCING.md).

---

## 8. Honest Limitations & Future Scaling

To maintain strict scientific transparency (see also [SHRF_CRITICAL_AUDIT_AND_ROADMAP.md](SHRF_CRITICAL_AUDIT_AND_ROADMAP.md)):

1. **Compute & Token-Budget Scope:** Core synthetic ablations and CUDA Graph measurements ran on a single consumer NVIDIA GeForce GTX 1650 (4 GiB, Turing SM 7.5). End-to-end **SHRF-350M** (`362.64M` params, Section 4.6) scaled across single-GPU NVIDIA L4, A100-40GB/80GB, and H100-80GB HBM3 runs over `1.887B` pretraining tokens (`5.2` tokens/param) plus `98.3M` SFT tokens. Because this token budget is `~3.8×` below Chinchilla-optimal (`20` tok/param), factual recall, algorithmic code synthesis, and multi-digit arithmetic remain under-trained; multi-node FSDP2/TP pretraining at `1B–7B+` scale (`100B–1T` tokens) and formal downstream suites (`lm-eval-harness`, MMLU-Pro, GSM8K, LiveCodeBench, RULER-128K) remain future work.
2. **Short-Context GQA Prefill & Peak VRAM Advantage:** At short sequence lengths ($`T \le 512`$), optimized Memory-Efficient SDPA GQA layers remain faster in raw forward/backward tokens per second and use less activation memory than dual-branch Delta-Forest layers; SHRF-Omega's wall-clock and memory crossover advantages materialize at longer contexts ($`T \ge 4096`$) and constant-memory streaming decode.
3. **Finite-Capacity Recurrent State Tradeoffs:** Fixed-dimension matrix states ($`r \times q`$ per head/slot) cannot store an unbounded number of arbitrary independent facts without interference; higher-order cyclic state tracking (e.g., Mod-4) and multi-needle recall depend directly on head capacity $`(r, q)`$ and training budget, which is why `hybrid_v3` (periodic GQA) and exact `EpisodicStore` tiers are provided as complementary mechanisms.
4. **Future Engineering Roadmap:** Multi-GPU FSDP2 / Tensor Parallelism integration, FP8/BF16 Tensor-Core `wy_stage2` kernels (replacing scalar FP32 FMA inner loops) on Hopper/Blackwell GPUs, PagedAttention integration for hybrid GQA layers under high-concurrency batched serving, and Chinchilla-to-overtrained (`10B–100B+` token) checkpoints evaluated on standard downstream benchmarks (`lm-eval-harness`).

---

## 9. Citation & References

If you use SHRF or SHRF-Omega in your research, please cite this repository:

```bibtex
@misc{shrf2026,
  title  = {SHRF \& SHRF-Omega: Dual-Mode Householder Delta-Rule and Randomized Associative Sequence Memory},
  year   = {2026},
  note   = {Modular O(1)-state sequence-memory library with CUDA WY kernels and zero-dependency Rust runtime}
}
```

### Key Theoretical & Architectural References
- **Yingchareonthawornchai, S., & Zuzic, G. (2026).** *Constant-Time Dynamic Dictionaries Need Randomness.* `arXiv:2612.15100`.
- **Yu, F. X., et al. (2016).** *Orthogonal Random Features.* NeurIPS 2016.
- **Yang, S., Kautz, J., & Hatamizadeh, A. (2024).** *Gated Delta Networks: Improving Mamba2 with Delta Rule.* `arXiv:2412.06464`.
- **Grazzi, R., et al. (2024).** *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues.* `arXiv:2411.12537`.
- **Ainslie, J., et al. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023.
- **Arora, S., et al. (2024).** *Zoology: Measuring and Improving Recall in Efficient Language Models.* ICLR 2024.

---

## Repository Map

| Path | Description |
|---|---|
| [shrf/delta.py](shrf/delta.py) & [shrf/_cuda_ops.py](shrf/_cuda_ops.py) | `SHRFDeltaLayer` (`omega_v2`/`omega_v3`), salted 1/2-table randomized routing, zero-decay-safe chunkwise WY, `shrf_delta::*` CUDA custom ops |
| [shrf/decoder.py](shrf/decoder.py) & [shrf/integration.py](shrf/integration.py) | Modular `SHRFDecoder`, `omega_v3_defaults`, `hybrid_v3`, `chunked_cross_entropy`, `SwiGLUMoE`, `reset_mask` isolation |
| [shrf/attention.py](shrf/attention.py) & [shrf/layer.py](shrf/layer.py) | `AttentionLayer` (GQA/SWA, RoPE, QK-Norm, `reset_mask` doc-ID masking), `LocalLayer`, Classic `SHRFLayer` |
| [shrf/hf.py](shrf/hf.py), [shrf/hf_adapter.py](shrf/hf_adapter.py), [shrf/convert.py](shrf/convert.py) | `SHRFUniversalConfig`, `SHRFForCausalLM` (CUDA Graph decode), optional HF `SHRFHFForCausalLM`, weight transplant |
| [shrf/export.py](shrf/export.py) & [shrf/data.py](shrf/data.py) | Stateful & stateless TorchScript/ONNX export, GGUF v3 Q8_0/F16/F32, `BinaryMmapCorpus` & `BinaryMmapShardWriter` |
| [shrf/rust_backend.py](shrf/rust_backend.py) & [shrf/episodic.py](shrf/episodic.py) | Python FFI (`RustDecoderEngine`, `RustOmegaEngine`, `RustEpisodicTier`), versioned `EpisodicTier` |
| [rust/shrf-core/](rust/shrf-core/) | Zero-dep Rust runtime (FP32/Q8_0/Q4_0 AVX2+FMA, keyed SipHash-1-3 `EpisodicStore`, BPE tokenizer, `shrf-cli`, `shrf-serve`, `shrf-bench`) |
| [experiments/](experiments/) | Parameter-matched GPU ablation suite (`ablation_v3.py`), associative/memory benchmarks, DDP trainer, HF importer |
| [docs/](docs/) | [Formalization](docs/FORMALIZATION.md), [Rust Ecosystem](docs/RUST_ECOSYSTEM.md), [Complexity](docs/COMPLEXITY.md), [Streaming](docs/STREAMING.md), [Reproducing](docs/REPRODUCING.md), [Hardening](docs/HARDENING.md), [Curriculum](docs/CURRICULUM.md), [Reasoning](docs/REASONING.md), [100M Pilot](docs/SHRF_100M.md), [Distillation](docs/DISTILLATION.md), [Revision](docs/REVISION.md) |
| [tests/](tests/) | Comprehensive unit, gradient, CUDA `custom_op`/Graph, parity, `reset_mask`, ablation, and Rust native CI suites |

## License

Released under the [MIT License](LICENSE).
