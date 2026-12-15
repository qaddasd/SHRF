# Native Rust Ecosystem (`rust/shrf-core`)

`shrf-core` is a **zero-external-dependency** Rust crate (`rust/shrf-core/`) providing high-throughput CPU inference, quantization (`FP32` / `Q8_0` / `Q4_0`), keyed randomized episodic storage, native ByteLevel BPE tokenization, standalone CLI/HTTP serving binaries, and a stable backward-compatible C ABI (`v1` + `v2`) consumed by Python (`shrf/rust_backend.py`, `shrf/episodic.py`). Because `Cargo.toml` carries zero third-party crate dependencies, builds are deterministic, fast, offline-safe, and portable across Windows, Linux, and macOS.

---

## 1. Crate & Binary Architecture

```text
rust/shrf-core/
├── Cargo.toml                  # crate-type = ["cdylib", "rlib"], zero external crates, LTO release profile
└── src/
    ├── lib.rs                  # Classic SHRF FP64 recurrent engine & C ABI (shrf_abi_version = 5)
    ├── omega.rs                # SHRF-Omega v1/v2/v3 multi-threaded engine, SORF routing & C ABI (v1 + v2)
    ├── engine.rs               # Full hybrid DecoderEngine (omega, gqa, swa, local, gated_local, MoE, Ponder)
    ├── quant.rs                # Symmetric block-32 Q8_0 & Q4_0 quantization + 2x4 tiled AVX2/FMA GEMM
    ├── pool.rs                 # Cache-line-isolated persistent MatvecPool (spin-then-park workers)
    ├── search.rs               # AVX2/FMA vector distance kernels (dot, L2, cosine) & token search
    ├── episodic.rs             # Keyed SipHash-1-3 Robin-Hood EpisodicStore + SIMD cosine/L2 recall
    ├── json.rs                 # Zero-dep JSON parser/emitter for model configs, tokenizer.json & HTTP API
    ├── loader.rs               # Native safetensors / model directory weight loader (FP32 / Q8_0 / Q4_0)
    ├── tokenizer.rs            # Native ByteLevel BPE + special-token tokenizer (HF tokenizer.json)
    └── bin/
        ├── shrf_cli.rs         # Standalone CLI (BPE text generation, --preset, --quant, --self-test)
        ├── shrf_serve.rs       # Zero-dep multi-client HTTP/1.1 OpenAI-compatible server (JSON + SSE)
        └── shrf_bench.rs       # Native benchmark harness (FP32/Q8_0/Q4_0, Omega-v3/Hybrid-v3, EpisodicStore)
```

### Build & Quality Gates

```console
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo test  --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
```

Built artifacts are emitted under `rust/shrf-core/target/release/`:
- Shared library: `shrf_core.dll` (Windows), `libshrf_core.so` (Linux), `libshrf_core.dylib` (macOS)
- Standalone binaries: `shrf-cli`, `shrf-serve`, `shrf-bench`

---

## 2. Parallel Execution & SIMD Quantization (`pool.rs`, `quant.rs`, `engine.rs`)

### Persistent Worker Pool (`MatvecPool`)
`src/pool.rs` implements a persistent worker thread pool with `#[repr(align(64))]` cache-line-isolated `WorkerSlot`s and an acquire/release spin-then-park protocol (`2000` spin iterations before `Condvar` sleep) with unwind-safe `JoinGuard` synchronization. This eliminates per-token OS thread spawn/wake jitter during autoregressive decoding.

### Weight Precision & Quantization Modes (`quant_mode`)
`DecoderEngine` supports three runtime weight representations selected per engine instance (`quant="f32" | "q8" | "q4"` in Python, `--quant f32|q8|q4` in CLI/server):

| Mode | `quant_mode` | Block Size | Storage Layout per 32 Weights | Bits / Weight | SIMD Kernel (`x86_64`) |
|---|---:|---:|---|---:|---|
| **FP32** | `0` | — | `32 × f32` (`128 B`) | `32.0` | AVX2+FMA 2-accumulator 16-wide (`dot_f32_avx2`) |
| **Q8_0** | `1` | `32` | `1 × f32` scale + `32 × i8` (`36 B`) | `9.0` | AVX2+FMA 2-row fused `dot_q8_block_f32_2rows_avx2` |
| **Q4_0** | `2` | `32` | `1 × f32` scale + `16 × u8` packed 4-bit nibbles `[-8, 7]` (`20 B`) | `5.0` | AVX2+FMA 2-row unrolled nibble unpack + FMA dot |

*Accuracy retention in `Q4_0` mode:* Tiny gating projections plus `embed` and `lm_head` are retained at `Q8_0`, shrinking total decoder weight memory by **`~6×`** while retaining `0.99299` end-to-end logit cosine on the 4-layer `d=64` self-test model and `0.939–0.952` on 8-layer `d=512` random-weight benchmarks (`Q8_0` retains `0.99967–0.99993` cosine at `3.5×` smaller footprint).

### Cache-Blocked 2×4 Register-Tiled Prefill (`M > 1`)
When prefilling prompts of length $M > 1$, `DecoderEngine::prefill_ids` dispatches `matmul_batch` using cache-blocked 2×4 register tiling across token batches while advancing recurrent states causally, delivering multi-fold speedup over token-by-token `step()` while matching step-by-step decode to `< 5e-5`.

---

## 3. C ABI Specification (`v1` & `v2`)

All legacy `v1` C ABI symbols remain strictly backward-compatible; Wave 3 adds `v2` configuration extensions for `Omega-v3`, bit-exact 3-round overlapping-WHT SORF + 2-table dual-hash routing, `Q4_0` quantization, native `EpisodicStore`, and `RustBpeTokenizer`.

### 3.1 Classic SHRF (`lib.rs`, `shrf_abi_version() == 5`)
- `shrf_new(Config) -> *mut State`
- `shrf_set_weights(*mut State, *const f64, usize) -> bool`
- `shrf_step(*mut State, *const f64, *mut f64, f64) -> bool`
- `shrf_decode(*mut State, *const f64, *mut f64, usize, *const f64) -> usize`
- `shrf_reset(*mut State)`, `shrf_free(*mut State)`

### 3.2 SHRF-Omega (`omega.rs`, `v1 == 1` & `v2 == 2`)
- **v1 ABI** (`shrf_omega_abi_version() == 1`): `shrf_omega_new`, `shrf_omega_set_weights`, `shrf_omega_step`, `shrf_omega_decode`, `shrf_omega_export_state_v2`, `shrf_omega_import_state_v2`, `shrf_omega_reset`, `shrf_omega_free`.
- **v2 ABI** (`shrf_omega_v2_abi_version() == 2`): `shrf_omega_new_v2`, `shrf_omega_set_route_salts`, `shrf_omega_get_route_salts`. Supports `beta_scale` $\in (0, 2]$, `prior_surprise`, `assoc_heads == 0` (semantic-only layers), and bit-exact 3-round overlapping-WHT SORF (`randomized_routing`) + 2-table Power-of-Two-Choices (`dual_hash_routing`) with per-stream `route_salt: u64` matching Python `SHRFDeltaLayer` to `< 1e-4`.

### 3.3 Full Hybrid Decoder Engine (`engine.rs`, `v1 == 1` & `v2 == 2`)
- **v1 ABI** (`shrf_engine_abi_version() == 1`): `shrf_engine_new`, `shrf_engine_set_embeddings`, `shrf_engine_set_ponder`, `shrf_engine_add_omega_block`, `shrf_engine_add_attn_block` (GQA/SWA with RoPE/QK-Norm/head-gate), `shrf_engine_add_local_block` (FIR / double-gated short conv), `shrf_engine_step_token`, `shrf_engine_prefill_ids`, `shrf_engine_generate`, `shrf_engine_reset`, `shrf_engine_free`.
- **v2 ABI** (`shrf_engine_v2_abi_version() == 2`): `shrf_engine_add_omega_block_v2`, `shrf_engine_set_route_salt`, `shrf_engine_weight_bytes`, plus `quant_mode` (`0=F32`, `1=Q8_0`, `2=Q4_0`).

### 3.4 Native Keyed Randomized `EpisodicStore` (`episodic.rs`)
Directly operationalizes **Yingchareonthawornchai & Zuzic (`arXiv:2612.15100`, 2026)** for exact dynamic key-value storage:
- **OS-CSPRNG Keyed SipHash-1-3:** Each `EpisodicStore` instance initializes a fresh 128-bit SipHash-1-3 key `(k0, k1)` from OS entropy (or an explicit `seed` for deterministic tests), hashing exact `(dtype_tag, shape, raw_bytes)` keys so adaptive adversaries cannot induce probe-chain collapse.
- **Robin-Hood Open Addressing with Backward-Shift Deletion:** Bounds probe-length variance with **zero tombstones** (maintaining clean probe lengths under sustained insert/erase/evict workloads).
- **$O(1)$ Intrusive FIFO Eviction & Revision History:** Bounded distinct-key capacity with full per-key revision history, optional `revisions_per_key` pruning, and probe telemetry (`stats`).
- **AVX2+FMA SIMD Approximate Recall:** Vectorized cosine and L2 nearest-neighbor search over stored float32 key vectors.
- **C ABI:** `shrf_episodic_abi_version`, `shrf_episodic_create`, `shrf_episodic_destroy`, `shrf_episodic_write`, `shrf_episodic_recall_exact`, `shrf_episodic_recall_approx`, `shrf_episodic_erase`, `shrf_episodic_clear`, `shrf_episodic_len`, `shrf_episodic_revision_count`, `shrf_episodic_stats`.

### 3.5 Native ByteLevel BPE Tokenizer (`tokenizer.rs`)
`src/tokenizer.rs` implements a zero-dependency Hugging Face `tokenizer.json` ByteLevel BPE tokenizer (including added/special tokens, byte-level fallback, and streaming UTF-8 decoding) exposed via the `shrf_tokenizer_*` C ABI and Python `RustBpeTokenizer`, achieving exact parity with `shrf.UniversalTokenizer`.

---

## 4. Standalone Binaries & CLI Usage

### 4.1 `shrf-cli` — Standalone Native Generation & Diagnostics
Supported flags: `--model-dir <dir>`, `--tokenizer <path>`, `--prompt "text"`, `--tokens <csv>`, `--quant f32|q8|q4`, `--max-new <n>`, `--temperature <f>`, `--top-k <k>`, `--preset <name>`, `--self-test`.

```console
# Built-in self-test (verifies omega_v3, episodic, tokenizer, Q8_0/Q4_0 cosine parity)
./rust/shrf-core/target/release/shrf-cli --self-test

# Native BPE text generation with zero Python runtime
./rust/shrf-core/target/release/shrf-cli \
    --model-dir models/my-shrf-hybrid \
    --tokenizer models/my-shrf-hybrid/tokenizer.json \
    --prompt "The mathematical structure of Delta-Rule memory" \
    --max-new 64 --quant q4 --temperature 0.0
```

### 4.2 `shrf-serve` — Zero-Dependency OpenAI-Compatible HTTP/SSE Server
Built directly on `std::net::TcpListener` supporting concurrent clients and:
- `GET /health` — server readiness & quantization metadata
- `GET /v1/models` — loaded model descriptor
- `POST /v1/completions` — text completions (JSON & `stream: true` SSE)
- `POST /v1/chat/completions` — OpenAI chat completions (JSON & `stream: true` SSE)

Supported flags: `--model <dir>`, `--tokenizer <path>`, `--quant f32|q8|q4`, `--host <addr>`, `--port <port>`, `--self-test`.

```console
# Built-in HTTP/SSE self-test
./rust/shrf-core/target/release/shrf-serve --self-test

# Launch inference server
./rust/shrf-core/target/release/shrf-serve \
    --model models/my-shrf-hybrid \
    --tokenizer models/my-shrf-hybrid/tokenizer.json \
    --quant q4 --host 127.0.0.1 --port 8080
```

Example `curl` request:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "shrf",
    "messages": [{"role": "user", "content": "Explain O(1) recurrent state."}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": true
  }'
```

### 4.3 `shrf-bench` — Native Performance & Collision Harness
Supported flags: `--layers <L>`, `--d-model <D>`, `--vocab <V>`, `--steps <S>`, `--prefill <M>`, `--json`.

```console
./rust/shrf-core/target/release/shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64
```

Measures:
1. Single-token decode (`tok/s`, `ms/tok`), weight footprint (`MiB`), batched tiled prefill (`tok/s`), and logit cosine parity across `FP32`, `Q8_0`, and `Q4_0` for `hybrid_v3`, `omega_v3`, and `omega_v2`.
2. Adversarial hash-collision throughput (`ops/s`) and probe-length statistics comparing deterministic `FNV-1a` vs OS-CSPRNG keyed `SipHash-1-3` in `EpisodicStore`.
3. AVX2+FMA SIMD approximate recall latency (`µs`, cosine and L2) across store capacities.

---

## 5. Python FFI Usage (`shrf/rust_backend.py` & `shrf/episodic.py`)

### Full Hybrid Decoder (`RustDecoderEngine`)
```python
from shrf import SHRFForCausalLM, SHRFUniversalConfig
from shrf.rust_backend import RustDecoderEngine

cfg = SHRFUniversalConfig(
    vocab_size=4096, hidden_size=256, num_hidden_layers=4,
    intermediate_size=704, layer_types="hybrid_v3",
    delta_config={"randomized_routing": True, "dual_hash_routing": True},
)
model = SHRFForCausalLM(cfg).eval()

with RustDecoderEngine(model, quant="q4") as engine:  # "f32" | "q8" | "q4"
    logits = engine.prefill([1, 2, 3, 4])
    tokens = engine.generate([1, 2, 3, 4], max_new_tokens=32, temperature=0.0)
```

### Native Keyed Randomized Episodic Memory (`RustEpisodicTier` / `EpisodicTier`)
```python
import torch
from shrf.episodic import EpisodicTier

# Transparent Rust backend ("python" | "rust" | "auto") with exact format-1 snapshot compatibility
tier = EpisodicTier(capacity=1024, backend="rust")
tier.write(torch.randn(64), torch.randn(64), timestamp=1)
snap = tier.snapshot()  # 100% portable between backend="rust" and backend="python"
```

---

## 6. Measured CPU Benchmarks (`main` commit `bb74694`)

Measured on **Intel Core i5-10400F @ 2.90 GHz** (6C/12T, AVX2+FMA, Windows x86_64, 16 GB RAM, `cargo build --release`, `37/37` Rust tests passed, `0` clippy warnings):

- `shrf-cli --self-test`: `SELF-TEST PASSED (omega_v3=ok, episodic=ok, tokenizer=ok, f32_vs_q8_cos=0.99993, f32_vs_q4_cos=0.99299)`
- `shrf-serve --self-test`: `SHRF-SERVE SELF-TEST PASSED (health=ok, models=ok, completions=ok, chat_sse=ok, quant=q4_0)`

### 6.1 Hybrid & Omega Decoder Throughput (`shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64`)

| Preset | Quant | Weights (MiB) | Decode (tok/s) | Latency (ms/tok) | Tiled Prefill (tok/s) | Logit Cos vs F32 |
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

### 6.2 `EpisodicStore` Adversarial Collision & AVX2+FMA SIMD Recall (`arXiv:2612.15100`)

| Hash Mode (`N=1,024`, `10,240` lookups) | Throughput (ops/s) ↑ | Mean Probe Length ↓ | Max Probe Length ↓ | Speedup |
|---|---:|---:|---:|---:|
| Deterministic `FNV-1a` (adversarial keys) | 1.56M | 512.50 | 1,024 | 1.00× |
| **OS-CSPRNG Keyed `SipHash-1-3`** | **10.04M** | **1.50** | **15** | **6.44×** (`342×` lower mean probe) |

| SIMD Approx Recall (`dim=128`, `top_k=5`) | Cosine Latency (µs) | L2 Latency (µs) |
|---:|---:|---:|
| `N = 256` | **8.98 µs** | 9.56 µs |
| `N = 1,024` | **38.12 µs** | 37.70 µs |
| `N = 4,096` | **207.94 µs** | 183.72 µs |
