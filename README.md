# SHRF & SHRF-Omega

**SHRF (Shrinkage Heap Regression Forest)** and **SHRF-Omega (`SHRFDeltaLayer`)** form a modular sequence-memory architecture for language models combining **$O(1)$ recurrent inference**, **chunkwise parallel training**, **arbitrary hybrid layer composition**, **huge vocabularies (128k–256k+)**, and **zero-dependency Hugging Face interoperability**, backed by transactional caches and an optional Rust native decoder.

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
1. **Unified 4D-GEMM `delta_scan`** ([shrf/delta.py](shrf/delta.py)): Replaces the slow $O(N \log N)$ per-node FP64 Cholesky loop with exact chunkwise WY triangular solves in training and a fast single-step recurrent update at inference (`atol=1e-5` parity across arbitrary chunk sizes).
2. **Semantic + Persistent Associative Specialization**:
   - **Semantic KDA heads (`write_lag=0`)**: normalized keys/queries with learned channel-wise multi-timescale decays for natural language fluency and stable long-context extrapolation.
   - **Key-routed associative slots (`write_lag=1`)**: successor key binding ($k_{t-1} \to v_t$), shared key manifold (`ak` + zero-init `aq_delta`), sharp key routing (`route_tau=0.1`), write-gated persistence ($\alpha = 1$), and Delta overwrite ($v_1 \to v_2$).
3. **Episodic & Transactional Memory**: `SHRFDecoder(..., memory_mode="omega", episodic_capacity=...)` integrates `EpisodicTier` (`memorize` / `recall`), `RecurrentCache` (`fork`, `reorder`, `rollback`), `StreamTransaction` rollback on non-finite states, and SHA-256 verified portable snapshots.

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

### 2. Arbitrary Modular Hybrids (`layer_types`) & Huge Vocabularies

Compose any per-layer sequence of `"omega"`, `"shrf"`, `"gqa"`, `"swa"`, `"local"`, and `"gated_local"` (or presets `"hybrid_4_1"`, `"hybrid_8_1"`, `"hybrid_swa"`, `"lfm_hybrid"`), with untied heads and memory-bounded `chunked_cross_entropy` for `128k–256k+` vocabularies:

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
| [shrf/delta.py](shrf/delta.py) | `SHRFDeltaConfig`, `SHRFDeltaLayer`, 4D-GEMM chunkwise WY `delta_scan`, `SHRFDeltaState` |
| [shrf/layer.py](shrf/layer.py) | Classic `SHRFLayer`, Shrinkage Heap Forest & ridge/sketch regression |
| [shrf/attention.py](shrf/attention.py) | `AttentionLayer` (GQA & SWA, interleaved/split-half partial RoPE, QK-Norm, head gate), `LocalLayer` |
| [shrf/decoder.py](shrf/decoder.py) | Modular `SHRFDecoder`, `resolve_layer_types`, `chunked_cross_entropy`, `resize_token_embeddings` |
| [shrf/hf.py](shrf/hf.py) & [shrf/convert.py](shrf/convert.py) | `SHRFUniversalConfig`, `SHRFForCausalLM`, `.safetensors` loader, HF config/weight transplant |
| [shrf/tokenizer.py](shrf/tokenizer.py) | `UniversalTokenizer` (byte fallback, extensible vocab, pure-Python ByteLevel BPE, HF bridge) |
| [shrf/cache.py](shrf/cache.py), [shrf/_snapshot.py](shrf/_snapshot.py), [shrf/_stream.py](shrf/_stream.py) | `RecurrentCache` (`fork`/`reorder`/`rollback`), SHA-256 snapshot verification, transaction rollback |
| [shrf/episodic.py](shrf/episodic.py) & [shrf/tape.py](shrf/tape.py) | Versioned `EpisodicTier` and cold `IDTape` SQLite archive |
| [rust/shrf-core/](rust/shrf-core/) | Native Rust recurrent decoder and C ABI (`shrf/rust_backend.py`) |
| [experiments/](experiments/) | Benchmarks, HF importer, interactive terminal chat, plot generator, curriculum/distill pipelines |
| [results/](results/) | Raw reproducible JSON benchmark logs |
| [tests/](tests/) | Unit, gradient, parity, streaming, native Rust, hybrid, and HF interop tests (`278` tests + `161` subtests) |

---

## Additional Guides & Historical Diagnostics

- [Fable & Instruction Training](docs/CURRICULUM.md) · [Bilingual Reasoning & Digit Module](docs/REASONING.md)
- [100M Pilot](docs/SHRF_100M.md) · [500M Vision Distillation Setup](docs/DISTILLATION.md)
- [Hardening & Numerics](docs/HARDENING.md) · [Contextual Routing & Local Value Path](docs/REVISION.md)

## License

[MIT License](LICENSE)
