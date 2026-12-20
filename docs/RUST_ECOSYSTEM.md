# Native Rust Ecosystem (`rust/shrf-core` v6)

`shrf-core` is a **zero-external-dependency** Rust crate (`rust/shrf-core/`) providing high-throughput CPU inference, hardened SIMD quantization (`FP32` / `Q8_0` / `Q4_0`), keyed randomized episodic storage with bulk C-ABI transfer, $O(L \log L)$ native ByteLevel BPE tokenization, standalone CLI/HTTP serving binaries, and a panic-safe, backward-compatible C ABI (`v1` + `v2`, **71 `extern "C"` exports**) consumed by Python (`shrf/rust_backend.py`, `shrf/episodic.py`). Because `Cargo.toml` carries zero third-party crate dependencies, builds are deterministic, fast, offline-safe, and portable across Windows, Linux, and macOS.

---

## 1. Crate & Binary Architecture

```text
rust/shrf-core/
├── Cargo.toml                  # crate-type = ["cdylib", "rlib"], zero external crates, LTO release profile
└── src/
    ├── ffi.rs                  # Hardened FFI boundary: ffi_guard! (catch_unwind), valid_span, disjoint_slices, fallible Vec
    ├── lib.rs                  # Classic SHRF FP64 recurrent engine & C ABI (shrf_abi_version = 5)
    ├── omega.rs                # SHRF-Omega v1/v2/v3 engine, pair-tied RoPE decay, 3-round SORF routing & C ABI (v1 + v2)
    ├── engine.rs               # Full hybrid DecoderEngine (omega, gqa, swa, local, gated_local, SwiGLUMoE ext, Ponder)
    ├── quant.rs                # Hardened block-32 Q8_0 & Q4_0 quantization, Q8_SCRATCH TLS, 2x4 tiled AVX2/FMA GEMM
    ├── pool.rs                 # Cache-line-isolated persistent MatvecPool (spin-then-park workers)
    ├── search.rs               # AVX2/FMA vector distance kernels (dot, L2, cosine) & token search
    ├── episodic.rs             # Keyed SipHash-1-3 Robin-Hood EpisodicStore, SIMD recall & bulk F32 C-ABI export
    ├── json.rs                 # Strict RFC 8259 zero-dep JSON parser/emitter (surrogate recovery, exact int/finite checks)
    ├── loader.rs               # Native safetensors loader (1-to-1 preset parity, array EOS, header/shape bounds, MoE ext)
    ├── tokenizer.rs            # O(L log L) integer-ID DLL+heap ByteLevel BPE + O(N) added-token scanner + UTF-8 stream
    └── bin/
        ├── shrf_cli.rs         # Standalone CLI (BPE generation, multi-EOS, strict arg validation, --self-test)
        ├── shrf_serve.rs       # Hardened HTTP/1.1 OpenAI server (decoupled mpsc SSE, incremental body, 400/413/501/503)
        └── shrf_bench.rs       # Native benchmark harness (FP32/Q8_0/Q4_0, Omega-v3/Hybrid-v3, EpisodicStore)
```

### Build & Quality Gates

```console
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo test  --locked           --manifest-path rust/shrf-core/Cargo.toml
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
```

Verified Wave-4 gate: **`50/50` Rust unit & integration tests passing (`48` lib + `2` `shrf-serve`), `0` compiler warnings**, plus **`23/23`** Python native tests (`tests/test_native.py`, `tests/test_p0_rust.py`, `tests/test_p3_rust_eco.py`) and **`5/5`** Wave-4 comprehensive Rust/tokenizer regression tests (`tests/test_audit_comprehensive_fixes.py`).

Built artifacts are emitted under `rust/shrf-core/target/release/`:
- Shared library: `shrf_core.dll` (Windows), `libshrf_core.so` (Linux), `libshrf_core.dylib` (macOS)
- Standalone binaries: `shrf-cli`, `shrf-serve`, `shrf-bench`

---

## 2. Hardened C-ABI Safety Boundary (`src/ffi.rs`)

Wave-4 introduced `src/ffi.rs` to eliminate undefined behavior, panic unwinding across `extern "C"`, OOM process aborts, and mutable-aliasing UB across all **71** `extern "C"` exports (`7` pure-constant `*_abi_version() -> u32` getters + **`64` `ffi_guard!`-protected FFI entry points**):

| Safety Primitive (`src/ffi.rs`) | Guarantee Enforced |
|---|---|
| **`ffi_guard!($fallback, $body)`** | Wraps every non-trivial `extern "C"` body in `std::panic::catch_unwind(AssertUnwindSafe(...))`, returning a typed error sentinel (`false`, `0`, `-1`, or `null_mut()`) instead of unwinding across C ABI (UB). |
| **`valid_ptr<T>(ptr)`** | Rejects null and misaligned pointers (`!ptr.is_null() && ptr.is_aligned()`). |
| **`valid_span<T>(ptr, len)`** | Validates non-null + alignment for `len > 0`, `len.checked_mul(size_of::<T>()) <= isize::MAX`, and non-wrapping address range `addr.checked_add(nbytes)` before constructing any Rust slice. |
| **`disjoint_bytes` / `disjoint_slices`** | Rejects overlapping input/output buffers *before* creating `&mut [T]`, preventing Rust mutable-aliasing UB even on hostile C/Python callers. |
| **`try_vec_filled` / `try_vec_with_capacity`** | Uses `Vec::try_reserve_exact` on attacker-controlled sizes (KV cache `window_size`, `max_new_tokens`, safetensors headers/tensors, MoE weight packs), returning clean error sentinels instead of aborting on OOM (`0xC0000409`). |
| **Monotonic Counter Overflow Guards** | `OmegaState` (`count == u64::MAX`) and `EpisodicStore` (`next_sequence == u64::MAX` / `occurrence_count == u64::MAX`) fail cleanly *before* mutating internal state. |
| **Weight Finiteness Validation (`all_finite`)** | All uploaded weights, biases, RMSNorm gains, router weights, and `SwiGLUMoE` extensions are validated finite at ingestion (`engine.rs`, `omega.rs`). |

---

## 3. Parallel Execution & Hardened SIMD Quantization (`pool.rs`, `quant.rs`, `engine.rs`, `omega.rs`)

### Persistent Worker Pool (`MatvecPool`)
`src/pool.rs` implements a persistent worker thread pool with `#[repr(align(64))]` cache-line-isolated `WorkerSlot`s and an acquire/release spin-then-park protocol (`2000` spin iterations before `Condvar` sleep) with unwind-safe `JoinGuard` synchronization. In Wave-4:
- `omega.rs` dispatches large $B = 1$ matvecs (`rows >= 32 && work >= 16_384`) to `MatvecPool` via `matvec_maybe_par` without nested parallelism when $B \ge 2$.
- `engine.rs` parallelizes `AttnBlockMem::attend_step_core` across attention heads via `MatvecPool` when `past_len >= 128 && num_heads >= 2`.
- `DecoderEngine::reset()` shrinks oversized temporary prefill scratch buffers (`> 65,536` floats) via `shrink_if_oversized` so peak prefill allocations are reclaimed cleanly.

### Hardened Block-32 Quantization (`quant.rs`) & Recurrent `Q8_0` Promotion (`engine.rs`)
`DecoderEngine` supports three runtime weight representations (`quant="f32" | "q8" | "q4"` in Python, `--quant f32|q8|q4` in CLI/server):

| Mode | `quant_mode` | Block Size | Storage Layout per 32 Weights | Bits / Weight | SIMD Kernel (`x86_64`) |
|---|---:|---:|---|---:|---|
| **FP32** | `0` | — | `32 × f32` (`128 B`) | `32.0` | AVX2+FMA 2-accumulator 16-wide (`dot_f32_avx2`) |
| **Q8_0** | `1` | `32` | `1 × f32` scale ($\max_j |w_{b,j}| / 127$) + `32 × i8` (`36 B`) | `9.0` | AVX2+FMA 2-row/4-row integer `maddubs` (`dot_q8_q8_*_avx2`) |
| **Q4_0** | `2` | `32` | `1 × f32` scale ($w_{b,j^*} / -8$) + `16 × u8` nibbles `[-8, 7]` (`20 B`) | `5.0` | AVX2+FMA 2-row nibble unpack + integer `maddubs` |

**Wave-4 Quantization Hardening (`quant.rs`):**
- **Explicit AVX2 NaN/Inf Detection:** `_mm256_cmp_ps::<_CMP_UNORD_Q>` detects NaN lanes *before* `_mm256_max_ps` (which on x86 silently returns the finite operand for `vmaxps(NaN, finite)`), propagating `scale = f32::NAN` and zeroed codes consistently across scalar and AVX2 paths.
- **Subnormal Overflow Guard (`Q8_MIN_SCALE_ABS = 1e-36`):** Prevents `127.0 / max_abs` from overflowing to `+Inf` on subnormal inputs (`~1e-38`, which previously caused `_mm256_cvtps_epi32` to saturate zero lanes to `+127`), cleanly zeroing subnormal blocks (`scale = 0.0`).
- **Bit-Exact Scalar/AVX2 Rounding:** Scalar `quantize_row_q8_scalar` and `WeightMatrix::from_slice` (`Q8_0` and `Q4_0`) use IEEE-754 `f32::round_ties_even()` matching AVX2 `_mm256_cvtps_epi32` bit-for-bit.
- **Zero-Alloc Thread-Local Scratch (`Q8_SCRATCH`):** Replaces 72 KiB stack arrays and per-token/per-chunk `Vec` allocations in `with_quantized_row` and `with_quantized_batch` with a `thread_local! RefCell<(Vec<i8>, Vec<f32>)>` scratch buffer (with re-entrancy fallback).

**Recurrent `Q8_0` Promotion under `Q4_0` (`engine.rs`):**
Under `P0-3` pair-tied RoPE semantic decay ($\alpha_i = \alpha_{i+r/2} = \sigma(\tfrac{1}{2}(z_i + z_{i+r/2}))$) and Householder Delta-Rule steps ($\beta \in (0, 2]$), 4-bit angular noise in recurrent key/value/decay projections compounds exponentially over long sequences. When `quant == QuantMode::Q4_0`, `OmegaBlockMem` promotes its small recurrent projections (`sq`, `sk`, `sv`, `ak`, `aqd`, `av`, `sa_w`, `sb_w`, `ab_w`, `aa_w`), along with `embed`, `lm_head`, and `SwiGLUMoE::router`, to `Q8_0`, while keeping all parameter-dominant matrices (`SwiGLU` `w1/w3/w2`, `Attention` `q/k/v/o_proj`, `Local`, `W_o`, `o_gate`) at 4-bit `Q4_0`. On 20 random seeds of 4-layer `hybrid_v3` ($T = 40$), this lifts `Q4_0` logit cosine from `12/20` seeds below `0.985` to **`20/20 > 0.985` (`min = 0.98638`, `median = 0.99486`, `max = 0.99640`)** while maintaining **`5.2×–5.7×`** weight compression vs FP32 (`19.73 MiB` vs `105.69 MiB` on 8L `d=512` `hybrid_v3`).

### Numerical Parity & Decode Hardening (`omega.rs`, `engine.rs`)
- **Pair-Tied RoPE Semantic Decay (`P0-3`):** `OmegaState::step_semantic_branch` (shared by both `RustOmega` and `RustDecoderEngine`) symmetrizes `sa` across half-split RoPE pairs `(i, i + r/2)` before `sigmoid`, achieving **`max_abs = 2.98e-6, cos = 1.00000000`** vs PyTorch `SHRFDeltaLayer`.
- **`SwiGLUMoE` `aux_loss_free` & `shared_expert`:** `MlpEngine::Moe` applies `router_bias` strictly to post-softmax selection scores (leaving gathered routing weights unbiased, matching `shrf/integration.py:191-196`) and adds `shared_expert` output; parity improved from `max_abs = 1.36` to **`2.77e-6, cos = 1.00000000`**.
- **Overflow-Safe Sampling & Norms:** `top_k < vocab` sampling selects top-$k$ on raw unscaled logits first and subtracts `max_v` in `f64` before applying `1 / temperature` (preventing `+Inf` collapse at small temperatures such as `1e-5`); `apply_rms_heads` uses max-abs scaling to prevent `f32` square overflow.
- **Prefill Ponder Skip & Multi-EOS:** `generate_stream_eos_slice` and `shrf_engine_prefill_ids` skip wasted ponder refinement on prefix positions `ids[..len-1]` (evaluating ponder only on the final token) and support multi-EOS arrays `&[u32]`.

---

## 4. C ABI Specification (`v1` & `v2`, 71 Exports)

All legacy `v1` C ABI symbols remain strictly backward-compatible.

### 4.1 Classic SHRF (`lib.rs`, `shrf_abi_version() == 5`, 7 exports)
`shrf_abi_version`, `shrf_new`, `shrf_set_weights`, `shrf_step`, `shrf_decode`, `shrf_reset`, `shrf_free`.

### 4.2 SHRF-Omega (`omega.rs`, `v1 == 1` & `v2 == 2`, 15 exports)
- **v1 ABI:** `shrf_omega_abi_version`, `shrf_omega_new`, `shrf_omega_set_weights`, `shrf_omega_step`, `shrf_omega_prefill`, `shrf_omega_export_state`, `shrf_omega_import_state`, `shrf_omega_export_state_v2`, `shrf_omega_import_state_v2`, `shrf_omega_reset`, `shrf_omega_free`.
- **v2 ABI:** `shrf_omega_v2_abi_version`, `shrf_omega_new_v2`, `shrf_omega_set_route_salts`, `shrf_omega_get_route_salts`. Supports `beta_scale` $\in (0, 2]$, `prior_surprise`, `assoc_heads == 0`, pair-tied RoPE semantic decay, and bit-exact 3-round overlapping-WHT SORF + 2-table Power-of-Two-Choices routing.

### 4.3 Full Hybrid Decoder Engine (`engine.rs`, `v1 == 1` & `v2 == 2`, 18 exports)
- **v1 ABI:** `shrf_engine_abi_version`, `shrf_engine_new`, `shrf_engine_set_embeddings`, `shrf_engine_set_ponder`, `shrf_engine_add_omega_block`, `shrf_engine_add_attn_block` (GQA/SWA with RoPE/QK-Norm/head-gate), `shrf_engine_add_local_block` (FIR / double-gated short conv), `shrf_engine_step_token`, `shrf_engine_prefill_ids`, `shrf_engine_generate`, `shrf_engine_reset`, `shrf_engine_free`.
- **v2 ABI:** `shrf_engine_v2_abi_version`, `shrf_engine_add_omega_block_v2`, `shrf_engine_set_route_salt`, `shrf_engine_weight_bytes`, plus Wave-4 additions:
  - `shrf_engine_set_block_moe_ext(eng, block_idx, router_bias, shared_hidden, shared_w1, shared_w3, shared_w2) -> bool`
  - `shrf_engine_set_seed(eng, seed) -> bool`

### 4.4 Keyed Randomized `EpisodicStore` & SIMD Distance (`episodic.rs` + `search.rs`, 24 exports)
Directly operationalizes **Yingchareonthawornchai & Zuzic (`arXiv:2612.15100`, 2026)** for exact dynamic key-value storage:
- **OS-CSPRNG Keyed SipHash-1-3:** Per-instance 128-bit key `(k0, k1)` from `BCryptGenRandom` (Windows) / `/dev/urandom` (Unix) hashing `(dtype_tag, shape, raw_bytes)`.
- **Robin-Hood Probing with Backward-Shift Deletion & $O(1)$ FIFO Eviction:** Zero tombstones, full revision history, optional `revisions_per_key` pruning.
- **Partial-Select Top-$k$ SIMD Recall:** `recall_approx` uses `select_nth_unstable_by` ($O(N + k \log k)$ instead of full $O(N \log N)$ sort) with AVX2+FMA cosine/L2 kernels (`shrf_episodic_distances_f32` in `search.rs`).
- **23 C-ABI Exports in `episodic.rs`:** `shrf_episodic_abi_version`, `shrf_episodic_create`, `shrf_episodic_destroy`, `shrf_episodic_len`, `shrf_episodic_revision_count`, `shrf_episodic_next_sequence`, `shrf_episodic_clear`, `shrf_episodic_stats`, `shrf_episodic_write`, `shrf_episodic_recall_exact`, `shrf_episodic_recall_approx`, `shrf_episodic_erase`, `shrf_episodic_fifo_ids`, `shrf_episodic_get_entry_info`, `shrf_episodic_get_entry_rev`, `shrf_episodic_last_evicted_key`, `shrf_episodic_last_removed_rev`, `shrf_episodic_restore_fact_begin`, `shrf_episodic_restore_fact_rev`, `shrf_episodic_set_next_sequence`, plus Wave-4 bulk/recovery exports:
  - `shrf_episodic_all_keys_in_range_f32(store) -> bool` (auto-recovers SIMD fast path after non-f32 keys are erased/evicted)
  - `shrf_episodic_export_bank_f32(store, key_dim, val_dim, out_keys, out_vals, cap_rows, out_written) -> i32` (single-call bulk bank export — **695× faster** than per-entry FFI!)
  - `shrf_episodic_get_latest_f32_batch(store, entry_ids, count, key_dim, val_dim, out_keys, out_vals, out_metas) -> i32` (single-call top-$k$ hit hydration — **2.26× faster** `nearest()`)

### 4.5 $O(L \log L)$ Native ByteLevel BPE Tokenizer (`tokenizer.rs`, 7 exports)
- **Exports:** `shrf_tokenizer_abi_version`, `shrf_tokenizer_load`, `shrf_tokenizer_byte_fallback`, `shrf_tokenizer_free`, `shrf_tokenizer_vocab_size`, `shrf_tokenizer_encode`, `shrf_tokenizer_decode`.
- **Wave-4 Algorithmic & Parity Rewrite:**
  - **$O(L \log L)$ Integer-ID BPE Engine:** Doubly-linked list (`sym`, `prev`, `next`, `alive`) + min-heap (`BinaryHeap<Reverse<(rank, i, j)>>`) with simultaneous-rank left-to-right batching (zero `String` allocations in the merge loop) and a thread-safe bounded `Mutex<HashMap<String, Vec<u32>>>` cache (`65,536` entries) — reducing a 512-char merge chain from `~140 ms` ($O(L^3)$) to **`0.196 ms` cold / `0.015 ms` warm**.
  - **$O(N)$ First-Byte Added-Token Scanner:** 256-bucket index sorted longest-first eliminates $O(N \cdot |\text{added}|)$ repeated scans.
  - **Exact HF / Python Parity:** Fixed contraction splitting (`"you're"` $\to$ `["you", "'re"]`, matching `'re/'RE/'ve/'VE/'ll/'LL` before 1-char contractions), `"  a"` space-merge parsing, `unk_token_id` OOV fallback, `PrependScheme::{Always, First, Never}` (`is_first` tracking across added tokens and `Sequence` pieces), snake_case `Split` behaviors (`merged_with_previous`, `removed`, etc.) with per-piece isolation, explicit `Err` on unsupported normalizers (e.g., `NFC`/`Replace(Regex)`) or arbitrary unknown `Split` regexes, `added_ids` ID-based decoding + `first_seg` prefix stripping, and `TokenStreamDecoder` flushing incomplete UTF-8 sequences before non-`u2b` characters.

### 4.6 Safetensors Loader & Strict JSON (`loader.rs`, `json.rs`)
- **`loader.rs`:** 1-to-1 `resolve_layer_types_cfg` parity with `shrf/decoder.py:resolve_layer_types` (`foundation`, `universal`, `hybrid_swa`, `hybrid_v3`, `hybrid_v4`, `hybrid_4_1`, `hybrid_8_1`, `lfm_hybrid`, `omega_v2/v3/v4`, rejecting unknown presets), scalar or array `eos_token_id` (`eos_token_ids: Vec<u32>`), automatic loading of `SwiGLUMoE` `router_bias` & `shared_expert` weights, safetensors header-length vs `file_len` OOM guard and `"shape"` product validation, and fallible allocations.
- **`json.rs`:** Strict RFC 8259 parser rejecting trailing non-whitespace tokens, non-finite numbers (`1e309`), fractional/lossy float-to-int conversions (enforcing exact integer within $\pm(2^{53}-1)$), and invalid escapes, plus multi-surrogate recovery (`\uD83D\uD83D\uDE00` $\to$ `\u{FFFD}😀`).

---

## 5. Standalone Binaries & Hardened HTTP/SSE Architecture

### 5.1 `shrf-cli` — Standalone Native Generation & Diagnostics
Supported flags: `--model-dir <dir>`, `--tokenizer <path>`, `--prompt "text"`, `--tokens <csv>`, `--quant f32|q8|q4`, `--max-new <n>`, `--temp <f>`, `--top-k <k>`, `--preset <name>`, `--bench`, `--self-test`. All numeric flags reject `0` or non-numeric input with exit code `2`; multi-EOS arrays from `config.json` are honored natively.

```console
./rust/shrf-core/target/release/shrf-cli --self-test
./rust/shrf-core/target/release/shrf-cli \
    --model-dir models/my-shrf-hybrid \
    --prompt "The mathematical structure of Delta-Rule memory" \
    --max-new 64 --quant q4 --temp 0.0
```

### 5.2 `shrf-serve` — Hardened Non-Blocking OpenAI HTTP/SSE Server
Built directly on `std::net::TcpListener` supporting `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, and `OPTIONS`:

```text
TCP Client ──► Non-blocking reject_overloaded (503 if active >= 64; never stalls accept())
           ──► Incremental 16 KiB HTTP Reader (deadline + try_reserve; 400 dup CL / malformed, 413 >16 MiB, 501 TE)
           ──► Strict JSON Validation (max_tokens ∈ [1,4096], finite temp ≥ 0, in-vocab prompt IDs)
           ──► Streaming (SSE):
                 [Producer Thread] locks Mutex<DecoderEngine> ─► generate_stream_eos_slice ─► tx.try_send(SseEvent)
                                                                                                │ (mpsc::sync_channel,
                 [HTTP Conn Thread] ◄──────────────────── drains rx, writes SSE frames ◄────────┘  0 lock held on TCP I/O!)
```

**Wave-4 Production Hardening:**
- **Zero Lock Held Across Network I/O:** Streaming requests decouple generation from TCP writes via a bounded `std::sync::mpsc::sync_channel` (`try_send`). Even if an adversarial SSE client stalls reading completely, the producer fills the channel and releases `Mutex<DecoderEngine>` in milliseconds (concurrent `max_tokens=1` completes in `16 ms`), and client disconnect (`TrySendError::Disconnected`) aborts generation within 1 token.
- **Anti-DoS & Anti-Smuggling HTTP Parser:** Incremental 16 KiB body reads prevent 16 MiB pre-allocation DoS from unfulfilled `Content-Length`; duplicate `Content-Length` returns `400`, `Transfer-Encoding` returns `501`, oversized payloads return `413`, and malformed request lines/headers return explicit `400` JSON errors.
- **Exact OpenAI Semantics & Startup Safety:** `finish_reason` reports `"stop"` whenever EOS is hit (even when `emitted == max_tokens`), out-of-vocab prompt token IDs return `400` instead of silent modulo corruption, RNG is seeded from OS CSPRNG entropy on startup, and invalid `--port` or corrupt `tokenizer.json` fails fast instead of silently falling back.

```console
./rust/shrf-core/target/release/shrf-serve --self-test
./rust/shrf-core/target/release/shrf-serve \
    --model models/my-shrf-hybrid --quant q4 --host 127.0.0.1 --port 8080
```

### 5.3 `shrf-bench` — Native Performance & Collision Harness
Validates `--layers`, `--d-model`, `--vocab`, `--steps`, `--prefill` $\ge 1$ (exit code `2` on invalid input) and reduces `parity_prompt` modulo `vocab` while asserting every benchmark step succeeds.

```console
./rust/shrf-core/target/release/shrf-bench --layers 8 --d-model 512 --vocab 4096 --steps 48 --prefill 64 --json
```

---

## 6. Python FFI Usage (`shrf/rust_backend.py` & `shrf/episodic.py`)

Wave-4 hardened all Python bindings (`_bytes_buf(b"") -> (None, None)`, `native_episodic_distances(n, 0) -> 0.0/1.0`, `valid_mask.bool().to(uint8)`, strict `u32`/`i64`/`u64` range checks rejecting `bool`/negative/overflow wraps, atomic lock across `RustOmega` state+salts, strict `RustEpisodicTier.restore()` validation, automatic SIMD recovery after erase/evict) and added zero-allocation `step_into` and convenience constructors (`RustDecoderEngine.from_decoder`, `RustBpeTokenizer.from_file`):

```python
import torch
from shrf import SHRFForCausalLM, SHRFUniversalConfig
from shrf.episodic import EpisodicTier
from shrf.rust_backend import RustBpeTokenizer, RustDecoderEngine

cfg = SHRFUniversalConfig(
    vocab_size=4096, hidden_size=256, num_hidden_layers=4,
    intermediate_size=704, layer_types="hybrid_v3",
    delta_config={"randomized_routing": True, "dual_hash_routing": True},
)
model = SHRFForCausalLM(cfg).eval()

with RustDecoderEngine.from_decoder(model, quant="q4") as engine:  # "f32" | "q8" | "q4"
    engine.set_seed(42)
    logits = engine.prefill([1, 2, 3, 4])
    buf = torch.empty(engine.vocab_size, dtype=torch.float32)
    engine.step_into(5, buf)  # zero per-token output allocation
    tokens = engine.generate([1, 2, 3, 4], max_new_tokens=32, temperature=0.0)

# Transparent Rust episodic backend with single-call bulk export_bank (695x faster)
tier = EpisodicTier(capacity=1024, backend="rust")
tier.write(torch.randn(64), torch.randn(64), timestamp=1)
keys, vals = tier.export_bank(64, 64)
```

---

## 7. Verified Wave-4 Benchmarks

Measured on **Intel Core i5-10400F @ 2.90 GHz** (6C/12T, AVX2+FMA, Windows x86\_64, 16 GB RAM, `cargo build --release --locked`, `50/50` Rust tests, `0` warnings):

- `shrf-cli --self-test`: `SELF-TEST PASSED (omega_v3=ok, episodic=ok, tokenizer=ok, f32_vs_q8_cos=0.99991, f32_vs_q4_cos=0.99346)`
- `shrf-serve --self-test`: `SHRF-SERVE SELF-TEST PASSED (health=ok, models=ok, completions=ok, chat_sse=ok, overload_503=ok, quant=q4_0)`

### 7.1 Wave-4 Python↔Rust FFI, Episodic & Tokenizer Speedups (BEFORE vs AFTER)

| Workload | BEFORE (Wave 3) | AFTER (Wave 4 / `v6`) | Speedup | Key Change |
|---|---:|---:|---:|---|
| **`RustEpisodicTier(256×64).export_bank`** | 34.33 ms | **0.0494 ms** (`49.4 µs`) | **694.9×** | Bulk `shrf_episodic_export_bank_f32` (512+ FFI calls $\to$ 1) |
| **`RustBpeTokenizer` 512-char merge chain** | ~140+ ms ($O(L^3)$) | **0.196 ms cold / 0.015 ms warm** | **~700×+** | $O(L \log L)$ DLL + min-heap integer-ID BPE + bounded cache |
| **`RustOmega` `omega_v3` (`d=512, B=1`)** | 272.5 µs (`step`) | **117.3 µs** (`step_into`) | **2.32×** | Zero-alloc `step_into` + `matvec_maybe_par` |
| **`RustEpisodicTier(256×64).nearest(k=5)`** | 601.9 µs | **266.9 µs** | **2.26×** | Bulk `shrf_episodic_get_latest_f32_batch` + partial-select |
| **`RustOmega` `omega_v2` (`d=512, B=1`)** | 51.9 µs (`step`) | **37.5 µs** (`step_into`) | **1.38×** | Zero-alloc `step_into` + zero-copy contiguous f32 path |
| **`RustDecoderEngine` `hybrid_v3` `8L d=512 V=4096`** | `f32`: 132.7 / `q8`: 344.6 / `q4`: 516.0 tok/s | `step_into`: **`f32`: 138.8 / `q8`: 377.5 / `q4`: 503.4** (`gen`: **514.5**) | **+5–10% (`f32`/`q8`)** | `q4` promotes Omega recurrent projections to `Q8_0` (`median cos = 0.995`) |
| **`RustDecoderEngine` `omega_v3` `8L d=512 V=4096`** | `f32`: 121.7 / `q8`: 321.7 / `q4`: 243.9 tok/s | `step_into`: **`f32`: 133.2 / `q8`: 334.3 / `q4`: 423.5** (`gen`: **508.7**) | **+4–74%** | Zero-alloc `step_into` + `Q8_SCRATCH` TLS |
| **`SwiGLUMoE` (`aux_loss_free` + `shared_expert`)** | `max_abs = 1.36` (dropped) | **`max_abs = 2.77e-6`, `cos = 1.000000`** | **Exact parity** | `shrf_engine_set_block_moe_ext` + `loader.rs` support |

### 7.2 Weight Footprint & `Q4_0` 20-Seed Accuracy (`8L d=512 V=4096` + `4L d=128`)

| Preset (`8L, d=512, V=4096`) | `FP32` (MiB) | `Q8_0` (MiB) | `Q4_0` (MiB, w/ Q8 recurrent promotion) | Compression (`FP32 / Q4_0`) |
|---|---:|---:|---:|---:|
| `hybrid_v3` | 105.69 | 29.87 (`3.5×`) | **19.73** | **5.36×** |
| `omega_v3` | 106.25 | 30.06 (`3.5×`) | **20.54** | **5.17×** |
| `omega_v2` | 75.98 | 21.46 (`3.5×`) | **13.31** | **5.71×** |

Across 20 random seeds of 4-layer `hybrid_v3` (`d=128, H_mlp=205, T=40`), promoted `Q4_0` vs `FP32` logit cosine is **`min = 0.98638`, `median = 0.99486`, `max = 0.99640`** (`20/20 > 0.985`).

### 7.3 `EpisodicStore` Adversarial Collision Defense (`arXiv:2612.15100`)

| Hash Mode (`N = 1,024`, `10,240` lookups) | Throughput (ops/s) ↑ | Mean Probe Length ↓ | Max Probe Length ↓ | Speedup |
|---|---:|---:|---:|---:|
| Deterministic `FNV-1a` (adversarial bucket-0 keys) | 1.54M | 512.50 | 1,024 | 1.00× |
| **OS-CSPRNG Keyed `SipHash-1-3`** | **10.38M** | **1.47** | **12** | **6.73×** (`349×` lower mean probe) |
