"""External runtime exporters for SHRF models (GGUF v3, TorchScript, and ONNX)."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch import Tensor, nn

from ._stream import fast_mode
from .attention import AttentionLayer, AttentionState, LocalLayer, LocalState
from .delta import SHRFDeltaLayer, SHRFDeltaState

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

# GGML tensor quantization / storage types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
_Q8_BLOCK_SIZE = 32
_Q8_BLOCK_BYTES = 34  # 2-byte float16 scale + 32 int8 values


def _pack_gguf_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, value: Any) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    if isinstance(value, bool):
        out += struct.pack("<I?", _GGUF_TYPE_BOOL, value)
    elif isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            out += struct.pack("<II", _GGUF_TYPE_UINT32, value)
        elif -0x80000000 <= value <= 0x7FFFFFFF:
            out += struct.pack("<Ii", _GGUF_TYPE_INT32, value)
        elif 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            out += struct.pack("<IQ", _GGUF_TYPE_UINT64, value)
        elif -0x8000000000000000 <= value <= 0x7FFFFFFFFFFFFFFF:
            out += struct.pack("<Iq", _GGUF_TYPE_INT64, value)
        else:
            raise ValueError(f"GGUF integer out of 64-bit range for {key!r}: {value}")
    elif isinstance(value, float):
        out += struct.pack("<If", _GGUF_TYPE_FLOAT32, float(value))
    elif isinstance(value, str):
        out += struct.pack("<I", _GGUF_TYPE_STRING) + _pack_gguf_str(value)
    elif isinstance(value, (list, tuple)):
        n = len(value)
        if n == 0:
            out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_STRING, 0)
        elif all(isinstance(item, bool) for item in value):
            out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_BOOL, n)
            out += struct.pack(f"<{n}?", *value)
        elif all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            min_v = min(value)
            max_v = max(value)
            if -0x80000000 <= min_v and max_v <= 0x7FFFFFFF:
                out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_INT32, n)
                out += struct.pack(f"<{n}i", *value)
            elif -0x8000000000000000 <= min_v and max_v <= 0x7FFFFFFFFFFFFFFF:
                out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_INT64, n)
                out += struct.pack(f"<{n}q", *value)
            elif 0 <= min_v and max_v <= 0xFFFFFFFFFFFFFFFF:
                out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_UINT64, n)
                out += struct.pack(f"<{n}Q", *value)
            else:
                raise ValueError(f"GGUF integer array out of 64-bit range for {key!r}")
        elif all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
            out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_FLOAT32, n)
            out += struct.pack(f"<{n}f", *(float(item) for item in value))
        else:
            out += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_STRING, n)
            for item in value:
                out += _pack_gguf_str(str(item))
    else:
        raise TypeError(f"Unsupported GGUF metadata value type for {key!r}: {type(value).__name__}")
    return bytes(out)


def quantize_q8_0_gguf(tensor: Tensor) -> bytes:
    """Quantize a tensor whose last dim is divisible by 32 into GGML Q8_0 blocks."""
    if tensor.numel() % _Q8_BLOCK_SIZE != 0 or tensor.shape[-1] % _Q8_BLOCK_SIZE != 0:
        raise ValueError("Q8_0 requires tensor last dimension to be a multiple of 32")
    arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy().reshape(-1, _Q8_BLOCK_SIZE)
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    quants = np.clip(np.rint(arr * inv), -127, 127).astype(np.int8)
    packed = np.empty((arr.shape[0], _Q8_BLOCK_BYTES), dtype=np.uint8)
    packed[:, :2] = scales.view(np.uint8)
    packed[:, 2:] = quants.view(np.uint8)
    return packed.tobytes()


def dequantize_q8_0_gguf(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q8_0 block bytes back into float32 NumPy array of `shape`."""
    numel = 1
    for dim in shape:
        numel *= dim
    if numel % _Q8_BLOCK_SIZE != 0:
        raise ValueError("Q8_0 shape product must be divisible by 32")
    n_blocks = numel // _Q8_BLOCK_SIZE
    expected = n_blocks * _Q8_BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for Q8_0 payload, got {len(raw)}")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, _Q8_BLOCK_BYTES)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    quants = buf[:, 2:].view(np.int8).astype(np.float32)
    return (quants * scales).reshape(shape)


_STREAM_CHUNK_ELEMS = 4 * 1024 * 1024  # ~16 MB working buffer per streaming chunk


def _is_quant_excluded_tensor(name: str) -> bool:
    """Sensitive 2D norm/routing parameters must stay in FP32 during GGUF quantization."""
    if not name:
        return False
    leaf = name.rsplit(".", 1)[-1]
    return (
        leaf in ("o_norm", "a_route", "a_rbias", "router_bias", "image_positions")
        or name.endswith((".o_norm", ".o_norm.weight", ".a_route"))
    )


def _choose_ggml_type_and_nbytes(tensor: Tensor, quantize: str, name: str = "") -> tuple[int, int]:
    """Determine GGML storage type and exact byte size without buffering payload bytes."""
    numel = int(tensor.numel())
    if tensor.is_floating_point() and not _is_quant_excluded_tensor(name):
        if quantize == "q8_0" and tensor.ndim >= 2 and tensor.shape[-1] % _Q8_BLOCK_SIZE == 0:
            # Check in bounded chunks whether any Q8_0 block's fp16 scale underflows or overflows.
            flat = tensor.detach().reshape(-1)
            blocks_per_chunk = max(1, _STREAM_CHUNK_ELEMS // _Q8_BLOCK_SIZE)
            elems_per_chunk = blocks_per_chunk * _Q8_BLOCK_SIZE
            bad_scale = False
            for start in range(0, numel, elems_per_chunk):
                chunk = flat[start : start + elems_per_chunk].cpu().to(torch.float32).contiguous()
                arr = chunk.numpy().reshape(-1, _Q8_BLOCK_SIZE)
                max_abs = np.max(np.abs(arr), axis=1)
                with np.errstate(over="ignore", invalid="ignore"):
                    scales_f16 = (max_abs / 127.0).astype(np.float16).astype(np.float32)
                if np.any(~np.isfinite(scales_f16)) or np.any((max_abs > 0.0) & (scales_f16 == 0.0)):
                    bad_scale = True
                    break
            if not bad_scale:
                return GGML_TYPE_Q8_0, (numel // _Q8_BLOCK_SIZE) * _Q8_BLOCK_BYTES
        if quantize == "f16" and tensor.ndim >= 2:
            flat = tensor.detach().reshape(-1)
            bad_f16 = False
            for start in range(0, numel, _STREAM_CHUNK_ELEMS):
                chunk = flat[start : start + _STREAM_CHUNK_ELEMS].cpu().to(torch.float32)
                if chunk.numel() > 0:
                    f16_vals = chunk.to(torch.float16)
                    if bool(torch.isfinite(chunk).all()) and not bool(torch.isfinite(f16_vals).all()):
                        bad_f16 = True
                        break
            if not bad_f16:
                return GGML_TYPE_F16, numel * 2
    return GGML_TYPE_F32, numel * 4


def _write_tensor_payload_gguf(fh, tensor: Tensor, ggml_type: int) -> int:
    """Stream a single tensor's serialized GGML payload directly to ``fh`` in bounded chunks."""
    flat = tensor.detach().reshape(-1)
    numel = int(flat.numel())
    written = 0
    if ggml_type == GGML_TYPE_Q8_0:
        blocks_per_chunk = max(1, _STREAM_CHUNK_ELEMS // _Q8_BLOCK_SIZE)
        elems_per_chunk = blocks_per_chunk * _Q8_BLOCK_SIZE
        for start in range(0, numel, elems_per_chunk):
            chunk = flat[start : start + elems_per_chunk].cpu().to(torch.float32).contiguous()
            raw = quantize_q8_0_gguf(chunk.view(-1, _Q8_BLOCK_SIZE))
            fh.write(raw)
            written += len(raw)
        return written
    if ggml_type == GGML_TYPE_F16:
        for start in range(0, numel, _STREAM_CHUNK_ELEMS):
            chunk = flat[start : start + _STREAM_CHUNK_ELEMS].cpu().to(torch.float16).contiguous()
            raw = chunk.numpy().astype("<f2", copy=False).tobytes()
            fh.write(raw)
            written += len(raw)
        return written
    if ggml_type == GGML_TYPE_F32:
        for start in range(0, numel, _STREAM_CHUNK_ELEMS):
            chunk = flat[start : start + _STREAM_CHUNK_ELEMS].cpu().to(torch.float32).contiguous()
            raw = chunk.numpy().astype("<f4", copy=False).tobytes()
            fh.write(raw)
            written += len(raw)
        return written
    raise ValueError(f"Unsupported GGML tensor type {ggml_type}")


def _extract_gguf_tokenizer_kvs(tokenizer: Any) -> list[tuple[str, Any]]:
    """Extract standard llama.cpp ``tokenizer.ggml.*`` metadata entries from a tokenizer."""
    backend = getattr(tokenizer, "_hf", None)
    tokens: list[str]
    model_name: str

    if backend is None and hasattr(tokenizer, "_tokens"):
        tokens = []
        for raw in tokenizer._tokens:
            if isinstance(raw, bytes):
                try:
                    tokens.append(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    tokens.append("".join(f"<0x{b:02X}>" for b in raw))
            else:
                tokens.append(str(raw))
        model_name = "llama"
    else:
        src = backend if backend is not None else tokenizer
        id_to_tok = getattr(src, "id_to_token", None)
        if isinstance(id_to_tok, dict):
            vocab_len = max((int(k) for k in id_to_tok.keys()), default=-1) + 1
            tokens = [str(id_to_tok.get(i, "")) for i in range(vocab_len)]
            model_name = "gpt2" if bool(getattr(src, "_use_byte_level", False)) else "llama"
        elif hasattr(src, "get_vocab"):
            vocab = src.get_vocab()
            vocab_len = max((int(v) for v in vocab.values()), default=-1) + 1
            tokens = [""] * vocab_len
            for tok, idx in vocab.items():
                tokens[int(idx)] = str(tok)
            cls_name = type(src).__name__.lower()
            model_name = "llama" if ("llama" in cls_name or "sentencepiece" in cls_name or "spm" in cls_name) else "gpt2"
        else:
            raise TypeError(
                f"Cannot extract GGUF vocabulary from tokenizer of type {type(tokenizer).__name__}"
            )

    kvs: list[tuple[str, Any]] = [
        ("tokenizer.ggml.model", model_name),
        ("tokenizer.ggml.tokens", tokens),
    ]
    merges: list[str] = []
    if backend is not None or not hasattr(tokenizer, "_tokens"):
        src = backend if backend is not None else tokenizer
        bpe_ranks = getattr(src, "bpe_ranks", None)
        if isinstance(bpe_ranks, dict) and bpe_ranks:
            merges = [
                f"{pair[0]} {pair[1]}"
                for pair, _ in sorted(bpe_ranks.items(), key=lambda kv: kv[1])
            ]
        else:
            raw_json = getattr(src, "_raw_json_text", None)
            if raw_json is None and hasattr(src, "backend_tokenizer") and hasattr(src.backend_tokenizer, "to_str"):
                raw_json = src.backend_tokenizer.to_str()
            elif raw_json is None and hasattr(src, "to_str"):
                raw_json = src.to_str()
            if isinstance(raw_json, str):
                try:
                    raw_merges = (json.loads(raw_json).get("model") or {}).get("merges") or ()
                    for item in raw_merges:
                        if isinstance(item, str):
                            merges.append(item)
                        elif isinstance(item, (list, tuple)) and len(item) == 2:
                            merges.append(f"{item[0]} {item[1]}")
                except (ValueError, TypeError, AttributeError):
                    merges = []
    if merges:
        kvs.append(("tokenizer.ggml.merges", merges))
    for attr, gguf_key in (
        ("bos_token_id", "tokenizer.ggml.bos_token_id"),
        ("eos_token_id", "tokenizer.ggml.eos_token_id"),
        ("pad_token_id", "tokenizer.ggml.padding_token_id"),
        ("unk_token_id", "tokenizer.ggml.unknown_token_id"),
    ):
        val = getattr(tokenizer, attr, None)
        if val is None and backend is not None:
            val = getattr(backend, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            kvs.append((gguf_key, int(val)))
    return kvs


def _tensor_payload_gguf(tensor: Tensor, quantize: str, name: str = "") -> tuple[int, bytes]:
    cpu_t = tensor.detach().cpu().contiguous()
    if not _is_quant_excluded_tensor(name):
        if quantize == "q8_0" and cpu_t.ndim >= 2 and cpu_t.shape[-1] % _Q8_BLOCK_SIZE == 0:
            arr = cpu_t.to(torch.float32).numpy().reshape(-1, _Q8_BLOCK_SIZE)
            max_abs = np.max(np.abs(arr), axis=1)
            with np.errstate(over="ignore", invalid="ignore"):
                scales_f16 = (max_abs / 127.0).astype(np.float16).astype(np.float32)
            if not (np.any(~np.isfinite(scales_f16)) or np.any((max_abs > 0.0) & (scales_f16 == 0.0))):
                return GGML_TYPE_Q8_0, quantize_q8_0_gguf(cpu_t)
        if quantize == "f16" and cpu_t.ndim >= 2:
            f32_t = cpu_t.to(torch.float32)
            f16_t = f32_t.to(torch.float16)
            if not (bool(torch.isfinite(f32_t).all()) and not bool(torch.isfinite(f16_t).all())):
                return GGML_TYPE_F16, f16_t.numpy().tobytes()
    return GGML_TYPE_F32, cpu_t.to(torch.float32).numpy().tobytes()


def export_gguf(
    model: nn.Module,
    path: str | Path,
    *,
    quantize: str = "f32",
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    tokenizer: Any | None = None,
) -> Path:
    """Export a SHRFForCausalLM (or SHRFDecoder) model to a GGUF v3 binary file."""
    if quantize not in ("f32", "f16", "q8_0"):
        raise ValueError("quantize must be one of 'f32', 'f16', 'q8_0'")
    if alignment < 1 or (alignment & (alignment - 1)) != 0:
        raise ValueError("alignment must be a positive power of two")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = getattr(model, "config", None)
    decoder = getattr(model, "model", model)
    cfg_dict = cfg.to_dict() if cfg is not None and hasattr(cfg, "to_dict") else {}

    file_type_map = {"f32": 0, "f16": 1, "q8_0": 7}
    kv_entries: list[tuple[str, Any]] = [
        ("general.architecture", "shrf"),
        ("general.name", str(cfg_dict.get("model_type", "shrf"))),
        ("general.file_type", file_type_map[quantize]),
        ("general.alignment", alignment),
    ]
    if cfg is not None:
        kv_entries.extend([
            ("shrf.vocab_size", int(cfg.vocab_size)),
            ("shrf.context_length", int(cfg.max_position_embeddings)),
            ("shrf.embedding_length", int(cfg.hidden_size)),
            ("shrf.block_count", int(cfg.num_hidden_layers)),
            ("shrf.feed_forward_length", int(cfg.intermediate_size)),
            ("shrf.attention.head_count", int(cfg.num_attention_heads)),
            ("shrf.attention.head_count_kv", int(cfg.num_key_value_heads or cfg.num_attention_heads)),
            ("shrf.attention.layer_norm_rms_epsilon", float(cfg.rms_norm_eps)),
            ("shrf.rope.freq_base", float(cfg.rope_theta)),
            ("shrf.layer_types", list(cfg.resolved_layer_types())),
            ("shrf.config_json", json.dumps(cfg_dict, sort_keys=True)),
        ])
    else:
        kv_entries.append(("shrf.block_count", int(len(getattr(decoder, "blocks", ())))))
    if tokenizer is not None:
        kv_entries.extend(_extract_gguf_tokenizer_kvs(tokenizer))

    state = decoder.state_dict()
    # Pass 1: compute tensor descriptors & offsets without holding serialized bytes in RAM.
    tensors_meta: list[tuple[str, tuple[int, ...], int, int, int]] = []
    cur_off = 0
    for name, tensor in state.items():
        shape = tuple(int(d) for d in tensor.shape) if tensor.ndim > 0 else (1,)
        ggml_type, nbytes = _choose_ggml_type_and_nbytes(tensor, quantize, name=name)
        pad = (alignment - (cur_off % alignment)) % alignment
        cur_off += pad
        tensors_meta.append((name, shape, ggml_type, cur_off, nbytes))
        cur_off += nbytes

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors_meta), len(kv_entries))
    for key, value in kv_entries:
        header += _pack_gguf_kv(key, value)
    for name, shape, ggml_type, offset, _nbytes in tensors_meta:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(shape))
        # GGML stores dimensions fastest-varying first (reversed from PyTorch row-major).
        for dim in reversed(shape):
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", ggml_type, offset)

    header_pad = (alignment - (len(header) % alignment)) % alignment
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    try:
        # Pass 2: stream tensor payloads directly to a temporary file and rename atomically.
        with tmp_path.open("wb") as fh:
            fh.write(header)
            if header_pad:
                fh.write(b"\x00" * header_pad)
            written = 0
            for name, _shape, ggml_type, offset, expected_nbytes in tensors_meta:
                if offset > written:
                    fh.write(b"\x00" * (offset - written))
                    written = offset
                n_written = _write_tensor_payload_gguf(fh, state[name], ggml_type)
                if n_written != expected_nbytes:
                    raise RuntimeError(
                        f"GGUF streaming size mismatch for {name!r}: wrote {n_written} != expected {expected_nbytes}"
                    )
                written += n_written
            fh.flush()
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _read_exact(fh, n: int, file_size: int) -> bytes:
    if n < 0 or fh.tell() + n > file_size:
        raise ValueError(f"Truncated or corrupt GGUF file: requested {n} bytes past EOF ({file_size})")
    raw = fh.read(n)
    if len(raw) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF file: expected {n} bytes, got {len(raw)}")
    return raw


def _read_gguf_str(fh, file_size: int) -> str:
    (n,) = struct.unpack("<Q", _read_exact(fh, 8, file_size))
    return _read_exact(fh, n, file_size).decode("utf-8")


def _read_gguf_val(fh, vtype: int, file_size: int) -> Any:
    if vtype == _GGUF_TYPE_UINT32:
        return struct.unpack("<I", _read_exact(fh, 4, file_size))[0]
    if vtype == _GGUF_TYPE_INT32:
        return struct.unpack("<i", _read_exact(fh, 4, file_size))[0]
    if vtype == _GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", _read_exact(fh, 4, file_size))[0]
    if vtype == _GGUF_TYPE_BOOL:
        return struct.unpack("<?", _read_exact(fh, 1, file_size))[0]
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_str(fh, file_size)
    if vtype == _GGUF_TYPE_UINT64:
        return struct.unpack("<Q", _read_exact(fh, 8, file_size))[0]
    if vtype == _GGUF_TYPE_INT64:
        return struct.unpack("<q", _read_exact(fh, 8, file_size))[0]
    if vtype == _GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", _read_exact(fh, 8, file_size))[0]
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12, file_size))
        if count > file_size:
            raise ValueError(f"GGUF array count {count} exceeds file size {file_size}")
        return [_read_gguf_val(fh, elem_type, file_size) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type {vtype}")


def read_gguf(path: str | Path, *, load_tensors: bool = False) -> dict[str, Any]:
    """Read GGUF v3 header, metadata, tensor descriptors, and optionally dequantize payloads."""
    src = Path(path)
    file_size = src.stat().st_size
    with src.open("rb") as fh:
        magic = _read_exact(fh, 4, file_size)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20, file_size))
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version}")
        if kv_count > file_size or tensor_count > file_size:
            raise ValueError("GGUF header counts exceed file size")
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_str(fh, file_size)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4, file_size))
            metadata[key] = _read_gguf_val(fh, vtype, file_size)
        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment < 1 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF alignment {alignment}")
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(tensor_count):
            name = _read_gguf_str(fh, file_size)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4, file_size))
            if n_dims > 16:
                raise ValueError(f"Invalid GGUF tensor rank {n_dims} for {name!r}")
            ne = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims, file_size))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12, file_size))
            tensors[name] = {
                "shape": tuple(reversed(ne)),
                "ggml_type": ggml_type,
                "offset": offset,
            }
        pos = fh.tell()
        data_start = pos + ((alignment - (pos % alignment)) % alignment)
        if data_start > file_size:
            raise ValueError(f"GGUF data section start {data_start} exceeds file size {file_size}")
        if load_tensors:
            for name, info in tensors.items():
                shape = info["shape"]
                numel = 1
                for dim in shape:
                    numel *= dim
                gtype = info["ggml_type"]
                abs_offset = data_start + info["offset"]
                if abs_offset < data_start or abs_offset > file_size:
                    raise ValueError(f"GGUF tensor {name!r} offset {info['offset']} out of file bounds")
                fh.seek(abs_offset)
                if gtype == GGML_TYPE_F32:
                    raw = _read_exact(fh, numel * 4, file_size)
                    info["data"] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
                elif gtype == GGML_TYPE_F16:
                    raw = _read_exact(fh, numel * 2, file_size)
                    info["data"] = np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
                elif gtype == GGML_TYPE_Q8_0:
                    if numel % _Q8_BLOCK_SIZE != 0:
                        raise ValueError(f"GGUF Q8_0 tensor {name!r} numel {numel} not divisible by {_Q8_BLOCK_SIZE}")
                    raw = _read_exact(fh, (numel // _Q8_BLOCK_SIZE) * _Q8_BLOCK_BYTES, file_size)
                    info["data"] = dequantize_q8_0_gguf(raw, shape)
                else:
                    raise ValueError(f"Unsupported GGML tensor type {gtype} for {name!r}")
    return {
        "version": version,
        "metadata": metadata,
        "tensors": tensors,
        "data_start": data_start,
    }


class _StatelessPrefillWrapper(nn.Module):
    """ONNX/TorchScript-traceable stateless wrapper returning causal logits."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, input_ids: Tensor) -> Tensor:
        with fast_mode(True):
            logits, _, _ = self.decoder(input_ids, checkpoint_blocks=False)
        return logits


@torch.no_grad()
def export_torchscript(
    model: nn.Module,
    path: str | Path,
    *,
    seq_len: int = 16,
) -> Path:
    """Export a traced stateless TorchScript prefill graph (.pt) for C++/libtorch deployment."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decoder = getattr(model, "model", model).eval()
    device = next(decoder.parameters()).device
    wrapper = _StatelessPrefillWrapper(decoder).eval()
    sample = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    traced = torch.jit.trace(wrapper, (sample,), check_trace=False)
    torch.jit.save(traced, str(out_path))
    return out_path


@torch.no_grad()
def export_onnx(
    model: nn.Module,
    path: str | Path,
    *,
    seq_len: int = 16,
    opset_version: int = 17,
) -> Path:
    """Export a stateless prefill ONNX graph with dynamic batch and sequence axes."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decoder = getattr(model, "model", model).eval()
    device = next(decoder.parameters()).device
    wrapper = _StatelessPrefillWrapper(decoder).eval()
    sample = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    try:
        torch.onnx.export(
            wrapper,
            (sample,),
            str(out_path),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=opset_version,
            dynamo=False,
        )
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        if "onnx" in str(exc).lower():
            raise RuntimeError(
                "ONNX export requires the 'onnx' package (install with `pip install onnx`)."
            ) from exc
        raise
    return out_path


def _describe_state_layout(decoder: nn.Module) -> list[dict[str, Any]]:
    if getattr(decoder, "episodic_bridge", None) is not None or getattr(decoder, "episodic_capacity", None) is not None:
        raise ValueError(
            "Stateful decode export does not support episodic memory banks "
            "(episodic_retrieval=True or episodic_capacity is set); "
            "disable episodic memory or use eager RecurrentCache streaming."
        )
    layout: list[dict[str, Any]] = []
    for idx, block in enumerate(decoder.blocks):
        mem = block.mem
        if isinstance(mem, SHRFDeltaLayer):
            has_conv = bool(mem.cfg.use_short_conv and mem.cfg.short_conv_size > 1)
            has_salt = bool(mem.cfg.randomized_routing or mem.cfg.dual_hash_routing)
            entry: dict[str, Any] = {
                "index": idx,
                "kind": "omega",
                "has_conv": has_conv,
                "has_salt": has_salt,
                "has_local": block.local is not None,
            }
        elif isinstance(mem, AttentionLayer):
            entry = {
                "index": idx,
                "kind": "attention",
                "window_size": mem.cfg.window_size,
                "has_local": block.local is not None,
            }
        elif isinstance(mem, LocalLayer):
            entry = {
                "index": idx,
                "kind": "local",
                "has_local": block.local is not None,
            }
        else:
            raise ValueError(
                "Stateful decode export supports omega, gqa, swa, local, and gated_local blocks "
                f"(got {type(mem).__name__} at layer {idx})"
            )
        layout.append(entry)
    return layout


def _state_tensor_names(layout: list[dict[str, Any]]) -> tuple[list[str], set[str]]:
    names: list[str] = []
    kv_names: set[str] = set()
    for entry in layout:
        i = entry["index"]
        kind = entry["kind"]
        if kind == "omega":
            names.extend((f"layer_{i}_memory", f"layer_{i}_previous_key", f"layer_{i}_count"))
            if entry["has_conv"]:
                names.append(f"layer_{i}_conv_state")
            if entry.get("has_salt"):
                names.append(f"layer_{i}_route_salt")
        elif kind == "attention":
            k_name, v_name = f"layer_{i}_k_cache", f"layer_{i}_v_cache"
            names.extend((k_name, v_name, f"layer_{i}_count"))
            kv_names.add(k_name)
            kv_names.add(v_name)
        elif kind == "local":
            names.extend((f"layer_{i}_history", f"layer_{i}_count"))
        if entry["has_local"]:
            names.append(f"layer_{i}_local_history")
    return names, kv_names


def _flatten_states(layout: list[dict[str, Any]], states: list[Any]) -> list[Tensor]:
    flat: list[Tensor] = []
    for entry, block_state in zip(layout, states, strict=True):
        if entry["has_local"]:
            mem_state, local_hist = block_state
        else:
            mem_state, local_hist = block_state, None
        kind = entry["kind"]
        if kind == "omega":
            flat.extend((mem_state.memory, mem_state.previous_key, mem_state.count))
            if entry["has_conv"]:
                flat.append(mem_state.conv_state)
            if entry.get("has_salt"):
                flat.append(mem_state.route_salt)
        elif kind == "attention":
            flat.extend((mem_state.k_cache, mem_state.v_cache, mem_state.count))
        elif kind == "local":
            flat.extend((mem_state.history, mem_state.count))
        if entry["has_local"]:
            flat.append(local_hist)
    return flat


def _unflatten_states(layout: list[dict[str, Any]], flat: tuple[Tensor, ...]) -> list[Any]:
    states: list[Any] = []
    pos = 0
    for entry in layout:
        kind = entry["kind"]
        if kind == "omega":
            memory = flat[pos]
            previous_key = flat[pos + 1]
            count = flat[pos + 2]
            pos += 3
            conv_state = None
            if entry["has_conv"]:
                conv_state = flat[pos]
                pos += 1
            route_salt = None
            if entry.get("has_salt"):
                route_salt = flat[pos]
                pos += 1
            mem_state: Any = SHRFDeltaState(
                memory=memory,
                previous_key=previous_key,
                count=count,
                conv_state=conv_state,
                route_salt=route_salt,
            )
        elif kind == "attention":
            k_cache = flat[pos]
            v_cache = flat[pos + 1]
            count = flat[pos + 2]
            pos += 3
            mem_state = AttentionState(k_cache=k_cache, v_cache=v_cache, count=count)
            mem_state._has_left_pad = False
            mem_state._uniform_pos = None
        elif kind == "local":
            history = flat[pos]
            count = flat[pos + 1]
            pos += 2
            mem_state = LocalState(history=history, count=count)
        else:
            raise ValueError(f"Unsupported stateful export block kind {kind!r}")
        if entry["has_local"]:
            local_hist = flat[pos]
            pos += 1
            states.append((mem_state, local_hist))
        else:
            states.append(mem_state)
    if pos != len(flat):
        raise ValueError(f"Expected {pos} flat state tensors, got {len(flat)}")
    return states


def flatten_decoder_state(model: nn.Module, states: Any) -> tuple[Tensor, ...]:
    """Flatten a `RecurrentCache` or block state list into flat tensors for stateful export."""
    decoder = getattr(model, "model", model)
    layout = _describe_state_layout(decoder)
    state_list = list(states)
    return tuple(_flatten_states(layout, state_list))


def init_stateful_export_inputs(
    model: nn.Module,
    batch_size: int = 1,
    *,
    device: torch.device | str | None = None,
) -> tuple[Tensor, ...]:
    """Allocate initial zero flat state tensors matching the stateful TorchScript/ONNX graph."""
    decoder = getattr(model, "model", model)
    layout = _describe_state_layout(decoder)
    cache = decoder.new_cache(batch_size)
    flat = _flatten_states(layout, list(cache))
    if device is not None:
        target = torch.device(device)
        flat = [t.to(target) for t in flat]
    return tuple(flat)


def _sample_trace_states(
    decoder: nn.Module,
    layout: list[dict[str, Any]],
    device: torch.device,
) -> tuple[Tensor, ...]:
    cache = decoder.new_cache(1)
    states = list(cache)
    for idx, entry in enumerate(layout):
        if entry["kind"] != "attention":
            continue
        win = entry["window_size"]
        keep = None if win is None else max(0, win - 1)
        sample_past = 2 if keep is None else min(2, keep)
        block_state = states[idx]
        mem = block_state[0] if entry["has_local"] else block_state
        if sample_past > 0:
            cfg = decoder.blocks[idx].mem.cfg
            dtype = mem.k_cache.dtype
            mem.k_cache = torch.zeros((1, cfg.num_kv_heads, sample_past, cfg.head_dim), device=device, dtype=dtype)
            mem.v_cache = torch.zeros((1, cfg.num_kv_heads, sample_past, cfg.head_dim), device=device, dtype=dtype)
            mem.count = torch.full((1,), sample_past, device=device, dtype=torch.long)
            mem._has_left_pad = False
            mem._uniform_pos = None
    flat = _flatten_states(layout, states)
    return tuple(t.to(device) for t in flat)


class _StatefulDecodeWrapper(nn.Module):
    """Flat-tensor stateful decode wrapper accepting `(input_ids, *flat_state_tensors)`."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder
        self._layout = _describe_state_layout(decoder)

    def forward(self, input_ids: Tensor, *flat_state_tensors: Tensor) -> tuple[Tensor, ...]:
        states = _unflatten_states(self._layout, flat_state_tensors)
        with fast_mode(True):
            logits, next_states, _ = self.decoder(input_ids, states, checkpoint_blocks=False)
        return (logits, *_flatten_states(self._layout, next_states))


@torch.no_grad()
def export_stateful_torchscript(
    model: nn.Module,
    path: str | Path,
    *,
    seq_len: int = 1,
) -> Path:
    """Export a stateful autoregressive decode TorchScript graph (.pt) with flat recurrent state I/O."""
    if type(seq_len) is not int or seq_len < 1:
        raise ValueError("seq_len must be a positive integer")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decoder = getattr(model, "model", model).eval()
    device = next(decoder.parameters()).device
    wrapper = _StatefulDecodeWrapper(decoder).eval()
    sample_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    sample_states = _sample_trace_states(decoder, wrapper._layout, device)
    traced = torch.jit.trace(wrapper, (sample_ids, *sample_states), check_trace=False)
    torch.jit.save(traced, str(out_path))
    return out_path


@torch.no_grad()
def export_stateful_onnx(
    model: nn.Module,
    path: str | Path,
    *,
    seq_len: int = 1,
    opset_version: int = 17,
) -> Path:
    """Export a stateful autoregressive decode ONNX graph with flat recurrent state I/O."""
    if type(seq_len) is not int or seq_len < 1:
        raise ValueError("seq_len must be a positive integer")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decoder = getattr(model, "model", model).eval()
    device = next(decoder.parameters()).device
    wrapper = _StatefulDecodeWrapper(decoder).eval()
    sample_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    sample_states = _sample_trace_states(decoder, wrapper._layout, device)
    state_names, kv_names = _state_tensor_names(wrapper._layout)
    input_names = ["input_ids", *state_names]
    output_names = ["logits", *(f"next_{name}" for name in state_names)]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "seq"},
        "logits": {0: "batch", 1: "seq"},
    }
    for name in state_names:
        in_axes = {0: "batch"}
        out_axes = {0: "batch"}
        if name in kv_names:
            in_axes[2] = "past_seq"
            out_axes[2] = "next_past_seq"
        dynamic_axes[name] = in_axes
        dynamic_axes[f"next_{name}"] = out_axes
    try:
        torch.onnx.export(
            wrapper,
            (sample_ids, *sample_states),
            str(out_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            dynamo=False,
        )
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        if "onnx" in str(exc).lower():
            raise RuntimeError(
                "ONNX export requires the 'onnx' package (install with `pip install onnx`)."
            ) from exc
        raise
    return out_path
