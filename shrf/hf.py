"""Hugging Face ecosystem interoperability wrapper for SHRF & SHRF-Omega CausalLMs."""
from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ._stream import fast_mode
from .attention import AttentionConfig, LocalConfig
from .cache import RecurrentCache
from .config import SHRFConfig
from .decoder import (
    SHRFDecoder,
    chunked_cross_entropy,
    omega_v2_defaults,
    omega_v3_defaults,
    resolve_layer_types,
)
from .delta import SHRFDeltaConfig

_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
)


@dataclass
class CausalLMOutput:
    """Hugging Face-compatible CausalLM return structure."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    past_key_values: RecurrentCache | None = None
    aux_loss: Tensor | None = None

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)


@dataclass
class SHRFUniversalConfig:
    """Serializable universal configuration compatible with Hugging Face config.json."""

    vocab_size: int = 4096
    hidden_size: int = 512
    num_hidden_layers: int = 8
    intermediate_size: int = 1408
    max_position_embeddings: int = 4096
    layer_types: list[str] | str = "omega"
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    sliding_window: int | None = 256
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0
    rope_layout: str = "interleaved"
    sliding_rope_theta: float | None = None
    sliding_partial_rotary_factor: float | None = None
    qk_norm: bool = False
    head_gate: bool = False
    attention_bias: bool = False
    sandwich_norm: bool = False
    local_lags: int = 3
    local_rank: int = 32
    conv_include_current: bool = False
    episodic_capacity: int | None = None
    episodic_revisions: int | None = None
    episodic_retrieval: bool = False
    episodic_top_k: int = 2
    episodic_dim: int | None = None
    episodic_write_threshold: float = 0.5
    num_experts: int = 1
    num_experts_per_tok: int = 2
    moe_aux_weight: float = 0.01
    ponder_steps: int = 1
    ponder_threshold: float = 0.99
    ponder_aux_weight: float = 0.0
    modality_cfg: dict[str, Any] | None = None
    chunk_size: int | None = None
    delta_config: dict[str, Any] = field(default_factory=dict)
    shrf_config: dict[str, Any] = field(default_factory=dict)
    bos_token_id: int | None = 256
    eos_token_id: int | None = 257
    pad_token_id: int | None = 258
    model_type: str = "shrf"
    architectures: list[str] = field(default_factory=lambda: ["SHRFForCausalLM"])

    def resolved_layer_types(self) -> tuple[str, ...]:
        return resolve_layer_types(self.layer_types, self.num_hidden_layers, memory_mode="omega")

    def build_decoder(self, *, dtype: torch.dtype | None = None) -> SHRFDecoder:
        layers_resolved = self.resolved_layer_types()
        effective_chunk = self.chunk_size or min(self.max_position_embeddings, 512)
        attn_cfg = AttentionConfig(
            d_model=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            window_size=None,
            rope_theta=self.rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
            rope_layout=self.rope_layout,
            qk_norm=self.qk_norm,
            head_gate=self.head_gate,
            bias=self.attention_bias,
            norm_eps=self.rms_norm_eps,
        )
        swa_cfg = AttentionConfig(
            d_model=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            window_size=self.sliding_window,
            rope_theta=self.rope_theta if self.sliding_rope_theta is None else self.sliding_rope_theta,
            partial_rotary_factor=(
                self.partial_rotary_factor
                if self.sliding_partial_rotary_factor is None
                else self.sliding_partial_rotary_factor
            ),
            rope_layout=self.rope_layout,
            qk_norm=self.qk_norm,
            head_gate=self.head_gate,
            bias=self.attention_bias,
            norm_eps=self.rms_norm_eps,
        )
        local_cfg = LocalConfig(
            d_model=self.hidden_size,
            lags=self.local_lags,
            rank=self.local_rank,
            include_current=self.conv_include_current,
        )
        lt_lower = self.layer_types.lower() if isinstance(self.layer_types, str) else ""
        is_v2_preset = lt_lower in ("omega_v2", "foundation", "universal")
        is_v3_preset = lt_lower == "omega_v3"
        preset_defaults = (
            omega_v3_defaults(self.hidden_size)
            if is_v3_preset
            else (omega_v2_defaults(self.hidden_size) if is_v2_preset else {})
        )
        merged_delta_dict = {
            **preset_defaults,
            **{k: v for k, v in self.delta_config.items() if k not in ("d_model", "chunk_size")},
        }
        delta_cfg = (
            SHRFDeltaConfig(d_model=self.hidden_size, chunk_size=effective_chunk, **merged_delta_dict)
            if merged_delta_dict and "omega" in layers_resolved
            else None
        )
        shrf_cfg = (
            SHRFConfig(d_model=self.hidden_size,
                       **{k: v for k, v in self.shrf_config.items() if k != "d_model"})
            if self.shrf_config and "shrf" in layers_resolved
            else None
        )
        base_cfg = delta_cfg if delta_cfg is not None else shrf_cfg

        class _DefaultDtype:
            def __init__(self, target_dtype: torch.dtype):
                self.target = target_dtype
                self.prev = torch.get_default_dtype()

            def __enter__(self):
                torch.set_default_dtype(self.target)

            def __exit__(self, *_):
                torch.set_default_dtype(self.prev)

        with (_DefaultDtype(dtype) if dtype is not None else nullcontext()):
            return SHRFDecoder(
                vocab_size=self.vocab_size,
                width=self.hidden_size,
                layers=self.num_hidden_layers,
                mlp_hidden=self.intermediate_size,
                context=effective_chunk,
                cfg=base_cfg,
                delta_cfg=delta_cfg,
                shrf_cfg=shrf_cfg,
                memory_mode="omega" if "omega" in layers_resolved else "shrf",
                local_lags=self.local_lags,
                local_rank=self.local_rank,
                episodic_capacity=self.episodic_capacity,
                episodic_revisions=self.episodic_revisions,
                layer_types=(
                    self.layer_types
                    if (is_v2_preset or is_v3_preset)
                    else layers_resolved
                ),
                tie_word_embeddings=self.tie_word_embeddings,
                attention_cfg=attn_cfg,
                sliding_attention_cfg=swa_cfg,
                local_cfg=local_cfg,
                rms_norm_eps=self.rms_norm_eps,
                sandwich_norm=self.sandwich_norm,
                num_experts=self.num_experts,
                num_experts_per_tok=self.num_experts_per_tok,
                moe_aux_weight=self.moe_aux_weight,
                episodic_retrieval=self.episodic_retrieval,
                episodic_top_k=self.episodic_top_k,
                episodic_dim=self.episodic_dim,
                episodic_write_threshold=self.episodic_write_threshold,
                ponder_steps=self.ponder_steps,
                ponder_threshold=self.ponder_threshold,
                ponder_aux_weight=self.ponder_aux_weight,
                modality_cfg=self.modality_cfg,
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        lt_lower = self.layer_types.lower() if isinstance(self.layer_types, str) else ""
        if lt_lower in ("omega_v2", "foundation", "universal", "omega_v3"):
            defs = omega_v3_defaults(self.hidden_size) if lt_lower == "omega_v3" else omega_v2_defaults(self.hidden_size)
            defs["decay_bias_range"] = list(defs["decay_bias_range"])
            data["delta_config"] = {
                **defs,
                **{k: v for k, v in self.delta_config.items() if k not in ("d_model", "chunk_size")},
            }
        data["layer_types"] = list(self.resolved_layer_types())
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SHRFUniversalConfig:
        valid_fields = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> SHRFUniversalConfig:
        path = Path(model_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        return cls.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))


class SHRFForCausalLM(nn.Module):
    """Universal CausalLM compatible with Hugging Face style APIs, giant vocabs, and hybrid states."""

    def __init__(self, config: SHRFUniversalConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.config = config
        self.model = config.build_decoder(dtype=dtype)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed = value

    def resize_token_embeddings(self, new_vocab_size: int) -> nn.Embedding:
        self.model.resize_token_embeddings(new_vocab_size)
        self.config.vocab_size = new_vocab_size
        return self.model.embed

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        past_key_values: RecurrentCache | None = None,
        labels: Tensor | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
        chunk_loss_tokens: int | None = 512,
        write_weight: Tensor | None = None,
        checkpoint_blocks: bool = False,
    ) -> CausalLMOutput:
        valid_mask = None if attention_mask is None else attention_mask.bool()
        if labels is not None and logits_to_keep is None:
            # Memory-efficient path for huge vocabularies: skip full [B, T, V] materialization unless requested.
            hidden, next_states, aux = self.model(
                input_ids,
                past_key_values,
                write_weight=write_weight,
                valid_mask=valid_mask,
                checkpoint_blocks=checkpoint_blocks,
                return_hidden=True,
            )
            shift_h = hidden[:, :-1]
            shift_labels = labels[:, 1:]
            if valid_mask is not None:
                shift_labels = shift_labels.masked_fill(~(valid_mask[:, :-1] & valid_mask[:, 1:]), -100)
            loss = chunked_cross_entropy(
                self.model.final(shift_h),
                self.model._output_weight(),
                shift_labels,
                chunk_tokens=512 if chunk_loss_tokens is None else chunk_loss_tokens,
            )
            cache = past_key_values if isinstance(past_key_values, RecurrentCache) else (
                RecurrentCache(next_states) if (use_cache and next_states is not None) else None
            )
            return CausalLMOutput(loss=loss, logits=None, past_key_values=cache, aux_loss=aux)

        logits, next_states, aux = self.model(
            input_ids,
            past_key_values,
            write_weight=write_weight,
            valid_mask=valid_mask,
            checkpoint_blocks=checkpoint_blocks,
            logits_to_keep=logits_to_keep,
        )
        loss = None
        if labels is not None:
            if logits.shape[1] < 2:
                raise ValueError("Computing loss requires logits_to_keep >= 2 or logits_to_keep=None")
            if valid_mask is not None and not bool(valid_mask.all()):
                raise ValueError("Use logits_to_keep=None when computing loss with padded attention_mask")
            shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
            shift_labels = labels[:, -(logits.shape[1] - 1) :].reshape(-1)
            loss = nn.functional.cross_entropy(shift_logits.float(), shift_labels)
        cache = past_key_values if isinstance(past_key_values, RecurrentCache) else (
            RecurrentCache(next_states) if (use_cache and next_states is not None) else None
        )
        return CausalLMOutput(loss=loss, logits=logits, past_key_values=cache, aux_loss=aux)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 32,
        *,
        attention_mask: Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        fast: bool = True,
    ) -> Tensor:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if eos_token_id is None:
            eos_set = {self.config.eos_token_id} if self.config.eos_token_id is not None else set()
        elif isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = {int(t) for t in eos_token_id}

        valid_mask = None if attention_mask is None else attention_mask.bool()
        with fast_mode(fast):
            logits, cache = self.model.prefill(input_ids, valid_mask=valid_mask)
            batch, prompt_len = input_ids.shape
            out = input_ids.new_empty((batch, prompt_len + max_new_tokens))
            out[:, :prompt_len] = input_ids
            written = 0
            finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
            any_finished = False
            pad_id = 0 if self.config.pad_token_id is None else int(self.config.pad_token_id)

            for step_idx in range(max_new_tokens):
                step_logits = logits[:, -1]
                if temperature <= 0.0:
                    next_tok = step_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = step_logits.float() / temperature
                    if top_k is not None and 0 < top_k < scaled.shape[-1]:
                        vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < vals[:, -1:], -torch.inf)
                    next_tok = torch.multinomial(scaled.softmax(dim=-1), num_samples=1)
                if batch == 1:
                    out[:, prompt_len + step_idx] = next_tok[:, 0]
                    written += 1
                    if eos_set and int(next_tok.item()) in eos_set:
                        break
                    if step_idx + 1 < max_new_tokens:
                        logits, _, _ = self.model(next_tok, cache, return_last_logits=True)
                else:
                    if any_finished:
                        next_tok = torch.where(finished[:, None], torch.full_like(next_tok, pad_id), next_tok)
                    out[:, prompt_len + step_idx] = next_tok[:, 0]
                    written += 1
                    if eos_set:
                        hit = torch.zeros_like(finished)
                        for eid in eos_set:
                            hit = hit | (next_tok[:, 0] == eid)
                        if bool(hit.any()):
                            finished = finished | hit
                            any_finished = True
                            if bool(finished.all()):
                                break
                    if step_idx + 1 < max_new_tokens:
                        if any_finished:
                            step_mask = (~finished)[:, None]
                            logits, _, _ = self.model(next_tok, cache, valid_mask=step_mask, return_last_logits=True)
                        else:
                            logits, _, _ = self.model(next_tok, cache, return_last_logits=True)
        return out[:, : prompt_len + written]

    def save_pretrained(self, save_directory: str | Path, *, use_safetensors: bool = True) -> Path:
        out = self.config.save_pretrained(save_directory)
        state = self.model.state_dict()
        # Avoid shared-storage safetensors error when embeddings are tied cleanly.
        if self.model.tie_word_embeddings:
            state = {k: v.contiguous() for k, v in state.items()}
        if use_safetensors:
            save_safetensors_file(state, out / "model.safetensors")
            return out
        torch.save(state, out / "pytorch_model.bin")
        return out

    def export_gguf(self, path: str | Path, *, quantize: str = "f32") -> Path:
        """Export model config and weights to GGUF v3 binary format (f32, f16, or q8_0)."""
        from .export import export_gguf

        return export_gguf(self, path, quantize=quantize)

    def export_torchscript(self, path: str | Path, *, seq_len: int = 16) -> Path:
        """Export a traced stateless TorchScript prefill graph (.pt)."""
        from .export import export_torchscript

        return export_torchscript(self, path, seq_len=seq_len)

    def export_onnx(self, path: str | Path, *, seq_len: int = 16, opset_version: int = 17) -> Path:
        """Export an ONNX prefill graph with dynamic batch/sequence axes."""
        from .export import export_onnx

        return export_onnx(self, path, seq_len=seq_len, opset_version=opset_version)

    @classmethod
    def from_pretrained(
        cls,
        model_directory: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> SHRFForCausalLM:
        directory = Path(model_directory)
        config = SHRFUniversalConfig.from_pretrained(directory)
        instance = cls(config, dtype=dtype)
        state = _load_state_dict(directory, map_location=map_location)
        instance.model.load_state_dict(state, strict=True)
        return instance.to(map_location)


_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


_TORCH_TO_SAFETENSORS = {v: k for k, v in _SAFETENSORS_DTYPES.items()}


def save_safetensors_file(tensors: dict[str, Tensor], path: str | Path, metadata: dict[str, str] | None = None) -> Path:
    """Write tensors to .safetensors using `safetensors` if available or pure-Python streaming."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import save_file

        clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        save_file(clean, str(out_path), metadata=metadata)
        return out_path
    except ImportError:
        pass

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        if tensor.dtype not in _TORCH_TO_SAFETENSORS:
            raise ValueError(f"Unsupported safetensors dtype {tensor.dtype} for {name!r}")
        cpu_t = tensor.detach().cpu().contiguous()
        raw_bytes = cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()
        end = offset + len(raw_bytes)
        header[name] = {
            "dtype": _TORCH_TO_SAFETENSORS[tensor.dtype],
            "shape": list(cpu_t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(out_path, "wb") as handle:
        handle.write(struct.pack("<Q", len(hdr_bytes)))
        handle.write(hdr_bytes)
        for chunk in chunks:
            handle.write(chunk)
    return out_path


def load_safetensors_file(path: str | Path, *, device: str | torch.device = "cpu") -> dict[str, Tensor]:
    """Load tensors from a .safetensors file using `safetensors` if available or pure-Python streaming."""
    try:
        from safetensors.torch import load_file

        return load_file(str(path), device=str(device))
    except ImportError:
        pass
    target_device = torch.device(device)
    tensors: dict[str, Tensor] = {}
    with open(path, "rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size).decode("utf-8"))
        data_offset = 8 + header_size
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
            start, end = meta["data_offsets"]
            shape = tuple(meta["shape"])
            nbytes = end - start
            if nbytes == 0:
                t = torch.empty(shape, dtype=dtype)
            else:
                handle.seek(data_offset + start)
                raw = torch.empty(nbytes, dtype=torch.uint8)
                mv = memoryview(raw.numpy())
                read = 0
                while read < nbytes:
                    chunk = handle.readinto(mv[read:])
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading tensor {name!r} from {path!r}")
                    read += chunk
                mv.release()
                t = raw.view(dtype).reshape(shape)
            tensors[name] = t.to(target_device) if target_device.type != "cpu" else t
    return tensors


def _load_torch_weights(path: Path, *, map_location="cpu") -> dict[str, Tensor]:
    try:
        loaded = torch.load(path, map_location=map_location, weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        loaded = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], dict):
        return loaded["model"]
    return loaded


def _load_state_dict(directory: Path, *, map_location="cpu") -> dict[str, Tensor]:
    sf_path = directory / "model.safetensors"
    if sf_path.is_file():
        return load_safetensors_file(sf_path, device=map_location)
    sf_index = directory / "model.safetensors.index.json"
    if sf_index.is_file():
        weight_map = json.loads(sf_index.read_text(encoding="utf-8")).get("weight_map", {})
        merged: dict[str, Tensor] = {}
        for shard_name in dict.fromkeys(weight_map.values()):
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path!r} referenced by {sf_index!r}")
            merged.update(load_safetensors_file(shard_path, device=map_location))
        return merged
    pt_index = directory / "pytorch_model.bin.index.json"
    if pt_index.is_file():
        weight_map = json.loads(pt_index.read_text(encoding="utf-8")).get("weight_map", {})
        merged = {}
        for shard_name in dict.fromkeys(weight_map.values()):
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint shard {shard_path!r} referenced by {pt_index!r}")
            merged.update(_load_torch_weights(shard_path, map_location=map_location))
        return merged
    for name in _WEIGHT_FILES[1:]:
        candidate = directory / name
        if candidate.is_file():
            return _load_torch_weights(candidate, map_location=map_location)
    raise FileNotFoundError(f"No weights file ({', '.join(_WEIGHT_FILES)}) found in {directory!r}")
