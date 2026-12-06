# SHRF & SHRF-Omega

**SHRF (Shrinkage Heap Regression Forest)** and **SHRF-Omega (`SHRFDeltaLayer`)** form a modular sequence-memory architecture for language models combining **$O(1)$ recurrent inference**, **chunkwise parallel training**, **arbitrary hybrid layer composition**, **huge vocabularies (128k–256k+)**, and **zero-dependency Hugging Face interoperability**, backed by transactional caches and an optional Rust native decoder.

- Universal modular hybrids (`"omega"`, `"omega_v2"`, `"shrf"`, `"gqa"`, `"swa"`, `"local"`, `"gated_local"`), **custom CUDA `v4` scan/in-place kernels**, **`checkpoint_blocks`** activation checkpointing, **GGUF/TorchScript/ONNX** export, and a **Rust AVX2/FMA batched prefill & Q8_0 decoder** (`shrf-cli` / `RustDecoderEngine`).

- [Mathematical Formalization](docs/FORMALIZATION.md) · [Complexity Model](docs/COMPLEXITY.md) · [Measured Results & Benchmarks](RESULTS.md)
- [Streaming API & Snapshots](docs/STREAMING.md) · [Reproducing Experiments](docs/REPRODUCING.md) · [Audit & Roadmap](SHRF_CRITICAL_AUDIT_AND_ROADMAP.md)

---

## Architecture Overview

![SHRF-Omega & Universal Modular Hybrid Architecture](docs/assets/omega-architecture.svg)

### Dual-Mode Memory + Universal Hybrid Pipeline

```mermaid
flowchart TD
    IN["Tokens · UniversalTokenizer (Byte / BPE / HF 128k+)"] --> EMB["Embedding + RMSNorm (valid_mask)"]
    EMB --> MIX{"Per-layer scheduler (layer_types)"}
    MIX -->|"omega (SHRFDeltaLayer)"| SEM["Semantic KDA Heads (lag=0, multi-timescale α)"]
    MIX -->|"omega (SHRFDeltaLayer)"| ASS["Routed Associative Slots (lag=1, α=1, exact overwrite)"]
    SEM --> SCAN["Unified 4D-GEMM delta_scan (Chunkwise WY ≡ 1-token step)"]
    ASS --> SCAN
    MIX -->|"shrf (SHRFLayer)"| FOREST["Shrinkage Heap Forest + Ridge / Cholesky"]
    MIX -->|"gqa / swa"| ATTN["GQA / Sliding-Window Attention (RoPE, qk_norm, head_gate)"]
    MIX -->|"local / gated_local"| LOC["CausalLocalMixer / Double-Gated Short Conv"]
    SCAN --> OUT["Residual + SwiGLU FFN (+ Optional Sandwich Norm)"]
    FOREST --> OUT
    ATTN --> OUT
    LOC --> OUT
    OUT --> CACHE[("RecurrentCache · EpisodicTier · IDTape SQLite · SHA-256 Snapshot")]
    OUT --> HEAD["Chunked Cross-Entropy / Tied or Untied LM Head"]
```

Classic SHRF diagram: [docs/assets/architecture.svg](docs/assets/architecture.svg).

### Why SHRF-Omega (`SHRFDeltaLayer`)
1. **Unified 4D-GEMM `delta_scan` & CUDA `v4` Custom Ops** ([shrf/delta.py](shrf/delta.py), [shrf/_cuda_ops.py](shrf/_cuda_ops.py)): Replaces the slow $O(N \log N)$ per-node FP64 Cholesky loop with exact chunkwise WY triangular solves (including zero-decay-safe sub-chunk handling), PyTorch `@torch.library.custom_op` (`torch.compile` compatible), two-level backward checkpointing (`outer_chk=16/32`), and zero-allocation in-place `T=1` CUDA kernels (`atol=1e-5` parity across chunk sizes).
2. **Semantic + Persistent Associative Specialization (`omega` & `omega_v2`)**:
   - **Semantic KDA heads (`write_lag=0`)**: normalized keys/queries with learned channel-wise multi-timescale decays and fused gate/decay projections (`omega_v2_defaults(width)` / `--delta-preset omega_v2`) for natural language fluency and long-context stability.
   - **Key-routed associative slots (`write_lag=1`)**: successor key binding ($k_{t-1} \to v_t$), shared key manifold (`ak` + zero-init `aq_delta`), sharp key routing (`route_tau=0.1`), write-gated persistence ($\alpha = 1$), and Delta overwrite ($v_1 \to v_2$).
3. **Episodic, Rolling KV & Transactional Memory**: `SHRFDecoder(..., memory_mode="omega" | "omega_v2", episodic_capacity=...)` integrates FP16-safe `EpisodicBridge` (`write_threshold` STE/mask), `EpisodicTier` (`memorize` / `recall`), rolling static KV buffers (`fast_mode(True)`), `RecurrentCache` (`fork`, `reorder`, `rollback`), `StreamTransaction` rollback on non-finite states, and SHA-256 verified portable snapshots.

---

## Benchmarks

### SHRF-Omega vs Local-Only & GQA (GTX 1650 · 3 Seeds)

![SHRF-Omega vs Local-Only & GQA Benchmarks](docs/assets/omega-benchmarks.png)

Parameter-matched 2-layer decoders trained on NVIDIA GeForce GTX 1650 (`torch 2.6.0+cu124`, seeds `45`, `79`, `101`):

| Model | Params (LM) | Val BPB (ctx=96) ↓ | Prefix 0 BPB ↓ | Prefix 2,048 BPB ↓ | Train tok/s ↑ | KV-Overwrite | MQAR | NIAH-512 (96→512) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `local_only` | 99,200 | **2.675** | **2.940** | **2.856** | 52,842 | 6.1% | 7.4% | 8.1% |
| `gqa` | 99,264 | 3.082 | 3.343 | 4.448 | **54,218** | **100.0%** | 25.3% | 10.4% |
| `shrf_omega` | 99,358 | 2.780 | 3.093 | 3.068 | 18,151 | 84.0% *(100, 100, 52)* | **100.0%** | **99.7%** |

- Natural language & 0–2,048 prefix extrapolation: [results/omega_memory_comparison.json](results/omega_memory_comparison.json) via [experiments/compare_memory.py](experiments/compare_memory.py)
- Associative memory suite (`56k` matched params, `width=48`, 220 steps): [results/omega_associative_benchmark.json](results/omega_associative_benchmark.json) via [experiments/assoc_benchmark.py](experiments/assoc_benchmark.py)

### Long-Context CUDA `v4`, Full-Model & Native Rust Throughput (GTX 1650 4 GiB / AVX2)

Measured on NVIDIA GeForce GTX 1650 (`torch 2.6.0+cu124`, AMP `float16`, CUDA memory cap `88%` to avoid WDDM shared-RAM spill) and CPU (`torch.set_num_threads(4)`):

| Layer / Mode (`B=1`, CUDA AMP) | T=512 | T=2,048 | T=8,192 | T=32,768 |
|---|---:|---:|---:|---:|
| `omega_v2` CUDA `v4` (`r=12, q=16, d=256`, fwd only) | 89.2k tok/s *(6.9 MB)* | 232.6k tok/s *(28.8 MB)* | 242.9k tok/s *(107.7 MB)* | **321.2k tok/s** *(416.6 MB)* |
| `omega_v2` CUDA `v4` (`r=12, q=16, d=256`, fwd+bwd) | 31.0k tok/s *(11.6 MB)* | 47.5k tok/s *(46.6 MB)* | 52.7k tok/s *(181.7 MB)* | **52.1k tok/s** *(729.0 MB)* |
| `omega_v2_bighead` CUDA `v4` (`r=64, q=64, d=512`, fwd+bwd) | 7.9k tok/s *(74.9 MB)* | 8.9k tok/s *(266.2 MB)* | 8.9k tok/s *(1,026.9 MB¹)* | OOM *(>3.52 GiB)* |
| `omega_v2` PyTorch fallback (`r=72, d=512`, fwd+bwd) | 1.4k tok/s *(691.9 MB)* | 1.3k tok/s *(2,390.6 MB)* | OOM *(>3.52 GiB)* | — |
| `AttentionLayer GQA` (`H=4, KV=2, d=256`, fwd+bwd) | 75.6k tok/s *(5.7 MB)* | 68.0k tok/s *(20.7 MB)* | 29.4k tok/s *(81.1 MB)* | 8.9k tok/s *(322.4 MB)* |
| `AttentionLayer SWA` (`W=256, d=256`, fwd+bwd) | 66.5k tok/s *(5.9 MB)* | 78.9k tok/s *(22.2 MB)* | 62.6k tok/s *(88.4 MB)* | 33.1k tok/s *(353.4 MB)* |
| `LocalLayer gated_local` (`lags=7, d=256`, fwd+bwd) | 119.5k tok/s *(3.0 MB)* | 165.6k tok/s *(10.5 MB)* | 172.8k tok/s *(36.8 MB)* | 158.4k tok/s *(144.8 MB)* |

*¹ Two-level checkpointing in `v4` cut `omega_v2_bighead` (`T=8,192`) delta VRAM from **1,899.2 MB** to **1,026.9 MB** (`971.5 ms → 915.4 ms`).*

Full 6-layer decoders (`d=512, L=6, V=32,000`) & native Rust backend:

| Target (`d=512, L=6`) | Train `T=8,192` (`chk=0` / `chk=1`) | Decode `B=1` (`fast=1` / `fast=0`) | Decode `B=4` (`fast=1`) | Peak Train VRAM (`chk=0` → `chk=1`) |
|---|---:|---:|---:|---:|
| `omega_v2_d512` | 1,363 / 1,235 tok/s | **42.6** / 22.3 tok/s | **93.3 tok/s** | 3,039.1 MB → **1,437.6 MB** |
| `hybrid_4_1_d512` (`4×omega + 1×gqa + ...`) | 1,426 / 1,262 tok/s | **60.2** / 30.5 tok/s | **142.6 tok/s** | 2,623.4 MB → **1,441.2 MB** |
| `gqa_d512` | 999 / 859 tok/s | 83.8 / 48.6 tok/s | 170.6 tok/s | 2,782.9 MB → 1,457.1 MB |
| `omega_v2_episodic` | 1,364 / 1,235 tok/s | **39.0** tok/s | **95.9 tok/s** | 3,112.4 MB → **1,510.8 MB** |

- **Rust `shrf-cli` (`L=6, d=512, steps=64`, CPU)**: **208.5 tok/s** (`4.80 ms/tok`, FP32) · **777.0 tok/s** (`1.29 ms/tok`, Q8_0).
- **Rust `RustDecoderEngine` batched GEMM prefill** (`4` layers `[omega, gqa, swa, gated_local]`, `d=256, M=256`): **8,388 tok/s** FP32 (**5.75×** vs `step`) and **11,056 tok/s** Q8_0 (**2.07×** vs `step`, `cos=1.000000` parity).

### Modeled Resident State & Classic SHRF Snapshot

![SHRF benchmark charts for modeled memory, measured GPU prefill, and synthetic recall](docs/assets/benchmarks.png)

![Log-log chart of calculated resident state at 128k, 1M, and 10M tokens for GQA-8 and compact SHRF](docs/assets/resident-memory.png)

Full benchmark history, masked prefill timings, and ablations are recorded in [RESULTS.md](RESULTS.md).

---

## Core Capabilities & Usage

### 1. SHRF-Omega Decoder with Streaming Cache & Episodic Recall

```python
import torch
from shrf import SHRFDecoder

model = SHRFDecoder(
    vocab_size=4096, width=256, layers=4, mlp_hidden=704, context=128,
    memory_mode="omega", episodic_capacity=256,
).eval()

tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
last_logits, cache = model.prefill(tokens, valid_mask=mask)

# Store & recall exact facts with revision history
model.memorize(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([42.0, 7.0]), cache)
episode = model.recall(torch.tensor([1.0, 0.0, 0.0, 0.0]), cache)

# Portable SHA-256 verified stream checkpoint
ckpt = model.snapshot_stream(cache)
restored = model.restore_stream(ckpt)
next_logits, restored = model.prefill(last_logits.argmax(-1), restored)
```

### 2. Arbitrary Modular Hybrids (`layer_types`), `omega_v2` & Huge Vocabularies

Compose any per-layer sequence of `"omega"`, `"shrf"`, `"gqa"`, `"swa"`, `"local"`, and `"gated_local"` (or presets `"omega_v2"`, `"hybrid_1_1"`, `"hybrid_4_1"`, `"hybrid_8_1"`, `"hybrid_swa"`, `"lfm_hybrid"`), with `checkpoint_blocks=True`, untied heads, and memory-bounded `chunked_cross_entropy` for `128k–256k+` vocabularies:

```python
import torch
from shrf import SHRFDecoder, chunked_cross_entropy

decoder = SHRFDecoder(
    vocab_size=131_072, width=512, layers=4, mlp_hidden=1408, context=256,
    layer_types=["omega", "swa", "omega", "gqa"],
    tie_word_embeddings=False,
    attention_cfg={"num_heads": 8, "num_kv_heads": 2, "window_size": 128, "qk_norm": True},
)
ids = torch.randint(0, 131_072, (2, 32))
hidden, _, aux = decoder(ids, return_hidden=True)
loss = decoder.compute_loss(hidden[:, :-1], ids[:, 1:], chunk_tokens=512) + aux
loss.backward()
```

### 3. Hugging Face Interoperability, Tokenizer & Cross-Model Conversion

`SHRFUniversalConfig`, `SHRFForCausalLM`, `UniversalTokenizer`, `shrf_from_hf_config`, and `transplant_hf_weights` work cleanly in pure PyTorch (streaming `.safetensors` reader, `mmap` loading for `.bin`, pure-Python ByteLevel BPE for `tokenizer.json`), and automatically use `transformers` / `safetensors` / `tokenizers` if installed:

```python
from shrf import SHRFForCausalLM, shrf_from_hf_config, transplant_hf_weights

# Translate Llama / Qwen / Mistral / Gemma / LFM config.json into SHRF hybrid or pure Omega
cfg = shrf_from_hf_config("path/to/hf/config.json", layer_types="omega_hybrid")
model = SHRFForCausalLM(cfg)
report = transplant_hf_weights(model, hf_state_dict)
model.save_pretrained("models/my-shrf-hybrid")
```

Import directly from Hugging Face Hub and chat in the terminal:

```console
python -m experiments.import_hf_model --repo LiquidAI/LFM3-1.7B --output models/LFM3-1.7B-SHRF --layer-types auto
python -m experiments.chat --model models/LFM3-1.7B-SHRF
```

On Windows, [chat_shrf.bat](chat_shrf.bat) opens a UTF-8 console running `python -m experiments.chat`.

---

## Quick Start & Verification

Python 3.10+, PyTorch 2.6+, NumPy. CUDA is optional. The Rust crate compiles cleanly on Windows, Linux, and macOS.

```console
python -m pip install -e ".[test]"
python -m pytest -q
python -m ruff check .
python -m experiments.demo
```

Build and verify the native Rust backend:

```console
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo test --locked --manifest-path rust/shrf-core/Cargo.toml
cargo clippy --locked --manifest-path rust/shrf-core/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path rust/shrf-core/Cargo.toml -- --check
SHRF_NATIVE_CI=1 python -m pytest -q tests/test_native.py
```

Reproduce the GPU benchmarks:

```console
python -m experiments.compare_memory --device cuda --models local_only gqa shrf_omega --prefix-lengths 0 256 512 1024 2048
python -m experiments.assoc_benchmark --device cuda
python -m experiments.plot_readme
```

---

## Source Map

| Path | Contents |
|---|---|
| [shrf/delta.py](shrf/delta.py) & [shrf/_cuda_ops.py](shrf/_cuda_ops.py) | `SHRFDeltaConfig`, `SHRFDeltaLayer`, 4D-GEMM chunkwise WY `delta_scan`, CUDA `v4` custom ops & two-level checkpointing |
| [shrf/layer.py](shrf/layer.py) | Classic `SHRFLayer`, Shrinkage Heap Forest & ridge/sketch regression |
| [shrf/attention.py](shrf/attention.py) & [shrf/integration.py](shrf/integration.py) | `AttentionLayer` (GQA & SWA, static rolling KV, RoPE, QK-Norm, head gate), `LocalLayer`, `RMSNorm`, `SwiGLUMoE`, `optimizer_param_groups` |
| [shrf/decoder.py](shrf/decoder.py) & [shrf/distill.py](shrf/distill.py) | Modular `SHRFDecoder`, `omega_v2_defaults`, `EpisodicBridge`, `chunked_cross_entropy`, cross-architecture distillation |
| [shrf/hf.py](shrf/hf.py), [shrf/convert.py](shrf/convert.py), [shrf/export.py](shrf/export.py) | `SHRFUniversalConfig`, `SHRFForCausalLM` (sharded `.index.json`, `checkpoint_blocks`), HF weight transplant, GGUF Q8_0/F32, TorchScript & ONNX export |
| [shrf/tokenizer.py](shrf/tokenizer.py) & [shrf/tools.py](shrf/tools.py) | `UniversalTokenizer` (byte fallback, pure-Python ByteLevel BPE, HF bridge), streaming `generate_with_tools` |
| [shrf/cache.py](shrf/cache.py), [shrf/_snapshot.py](shrf/_snapshot.py), [shrf/_stream.py](shrf/_stream.py) | `RecurrentCache` (`fork`/`reorder`/`rollback`), SHA-256 snapshot verification, transaction rollback, `fast_mode` |
| [shrf/episodic.py](shrf/episodic.py) & [shrf/tape.py](shrf/tape.py) | Versioned `EpisodicTier` and cold `IDTape` SQLite archive |
| [rust/shrf-core/](rust/shrf-core/) | Native Rust recurrent decoder (`MatvecPool`, batched AVX2/FMA GEMM prefill, `Q8_0`, `shrf-cli`) and C ABI ([shrf/rust_backend.py](shrf/rust_backend.py)) |
| [experiments/](experiments/) | Benchmarks, HF importer, interactive terminal chat, resumable DDP streaming (`train_100m.py`), math SFT (`math_sft.py`), distillation |
| [results/](results/) | Raw reproducible JSON benchmark logs |
| [tests/](tests/) | Unit, gradient, CUDA `v4`, parity, streaming, native Rust, hybrid, and HF interop tests (`325` tests + `161` subtests; `5` native CI tests; `12` Rust unit tests) |

---

## Additional Guides & Historical Diagnostics

- [Fable & Instruction Training](docs/CURRICULUM.md) · [Bilingual Reasoning & Digit Module](docs/REASONING.md)
- [100M Pilot](docs/SHRF_100M.md) · [500M Vision Distillation Setup](docs/DISTILLATION.md)
- [Hardening & Numerics](docs/HARDENING.md) · [Contextual Routing & Local Value Path](docs/REVISION.md)

## License

[MIT License](LICENSE)
