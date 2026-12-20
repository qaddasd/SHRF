"""Batch-one CPU decoder backed by the SHRF Rust cdylib."""
import ctypes
import math
import sys
from pathlib import Path
from threading import Lock

import numpy as np
import torch


class _Config(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in (
        "d", "trees", "depth", "r", "q", "m", "beam", "lag", "shrinkage", "context_lags")] + [
        (name, ctypes.c_double) for name in (
            "rho", "sketch_rho", "tau", "kappa_min", "kappa_max", "gate_power", "decay")]


_PTR = ctypes.POINTER(ctypes.c_double)
_F32_PTR = ctypes.POINTER(ctypes.c_float)
_U32_PTR = ctypes.POINTER(ctypes.c_uint32)
_U64_PTR = ctypes.POINTER(ctypes.c_uint64)
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_NATIVE = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}
_EPISODIC_LIB = None
_EPISODIC_LIB_LOCK = Lock()


def _validate_token_id(token_id, vocab_size: int | None = None, *, label: str = "token_id") -> int:
    from numbers import Integral

    if isinstance(token_id, bool) or not isinstance(token_id, Integral):
        raise ValueError(f"{label} must be an integer, got {type(token_id).__name__}")
    tid = int(token_id)
    if tid < 0 or tid > 0xFFFFFFFF:
        raise ValueError(f"{label}={tid} out of uint32 range")
    if vocab_size is not None and tid >= vocab_size:
        raise ValueError(f"{label}={tid} out of range for vocab_size={vocab_size}")
    return tid


def _validate_u32_ids(ids, *, vocab_size: int | None = None, label: str = "token_ids") -> np.ndarray:
    from numbers import Integral

    if isinstance(ids, torch.Tensor):
        if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
            raise ValueError(f"{label} must be an integer tensor")
        raw_np = ids.detach().cpu().reshape(-1).numpy()
        if raw_np.size > 0:
            if np.issubdtype(raw_np.dtype, np.signedinteger):
                if int(raw_np.min()) < 0:
                    raise ValueError(f"{label} must be non-negative")
            max_v = int(raw_np.max())
            if max_v > 0xFFFFFFFF:
                raise ValueError(f"{label} contains value {max_v} out of uint32 range")
            if vocab_size is not None and max_v >= vocab_size:
                raise ValueError(f"{label} contains value {max_v} >= vocab_size={vocab_size}")
        return np.ascontiguousarray(raw_np, dtype=np.uint32)
    if isinstance(ids, np.ndarray):
        if ids.dtype == np.bool_ or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"{label} must contain integers")
        flat = ids.reshape(-1)
        if flat.size > 0:
            if np.issubdtype(flat.dtype, np.signedinteger) and int(flat.min()) < 0:
                raise ValueError(f"{label} must be non-negative")
            max_v = int(flat.max())
            if max_v > 0xFFFFFFFF:
                raise ValueError(f"{label} contains value {max_v} out of uint32 range")
            if vocab_size is not None and max_v >= vocab_size:
                raise ValueError(f"{label} contains value {max_v} >= vocab_size={vocab_size}")
        return np.ascontiguousarray(flat, dtype=np.uint32)
    seq = list(ids)
    validated = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise ValueError(f"{label} entries must be integers, got {type(item).__name__}")
        iv = int(item)
        if iv < 0 or iv > 0xFFFFFFFF:
            raise ValueError(f"{label} entry {iv} out of uint32 range")
        if vocab_size is not None and iv >= vocab_size:
            raise ValueError(f"{label} entry {iv} >= vocab_size={vocab_size}")
        validated.append(iv)
    return np.ascontiguousarray(validated, dtype=np.uint32)


def _validate_i64(val: int, label: str) -> int:
    iv = int(val)
    if iv < -(1 << 63) or iv >= (1 << 63):
        raise ValueError(f"{label}={iv} out of int64 range")
    return iv


def _validate_u64(val: int, label: str) -> int:
    iv = int(val)
    if iv < 0 or iv >= (1 << 64):
        raise ValueError(f"{label}={iv} out of uint64 range")
    return iv


def _f32_arr(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1))


def _ptr_f32(arr: np.ndarray | None):
    return None if arr is None or arr.size == 0 else arr.ctypes.data_as(_F32_PTR)


def _pack_omega_weights(layer) -> np.ndarray:
    c = layer.cfg
    ah = int(c.assoc_heads)
    pieces = [
        layer.sq.weight,
        layer.sk.weight,
        layer.sv.weight,
    ]
    if ah > 0:
        pieces.extend((layer.ak.weight, layer.aq_delta.weight, layer.av.weight))
    pieces.extend((
        layer.s_alpha.weight,
        layer.s_alpha.bias,
        layer.s_beta.weight,
        layer.s_beta.bias,
    ))
    if ah > 0:
        pieces.extend((layer.a_route, layer.a_rbias, layer.a_beta.weight, layer.a_beta.bias))
    if ah > 0 and getattr(layer, "a_surprise", None) is not None:
        pieces.append(layer.a_surprise.weight)
    if c.use_output_gate:
        pieces.extend((layer.o_gate.weight, layer.o_gate.bias))
    if c.use_short_conv:
        pieces.extend((layer.short_conv.weight, layer.short_conv.bias))
    if c.use_output_norm:
        pieces.append(layer.o_norm)
    if ah > 0 and c.assoc_decay:
        pieces.extend((layer.a_alpha.weight, layer.a_alpha.bias))
    pieces.append(layer.W_o.weight)
    return np.ascontiguousarray(
        np.concatenate([p.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1) for p in pieces])
    )


class _OmegaConfig(ctypes.Structure):
    _fields_ = [
        ("d_model", ctypes.c_size_t),
        ("sem_heads", ctypes.c_size_t),
        ("assoc_heads", ctypes.c_size_t),
        ("assoc_slots", ctypes.c_size_t),
        ("assoc_top_k", ctypes.c_size_t),
        ("r_key", ctypes.c_size_t),
        ("d_value", ctypes.c_size_t),
        ("write_lag", ctypes.c_size_t),
        ("use_rope", ctypes.c_size_t),
        ("surprise_gate", ctypes.c_size_t),
        ("use_output_gate", ctypes.c_size_t),
        ("route_tau", ctypes.c_double),
        ("gate_power", ctypes.c_double),
        ("rope_theta", ctypes.c_double),
        ("use_short_conv", ctypes.c_size_t),
        ("short_conv_size", ctypes.c_size_t),
        ("use_output_norm", ctypes.c_size_t),
        ("assoc_decay", ctypes.c_size_t),
    ]


class _OmegaConfigV2(ctypes.Structure):
    _fields_ = [
        ("base", _OmegaConfig),
        ("beta_scale", ctypes.c_double),
        ("prior_surprise", ctypes.c_size_t),
        ("randomized_routing", ctypes.c_size_t),
        ("dual_hash_routing", ctypes.c_size_t),
        ("route_salt", ctypes.c_uint64),
    ]


def _omega_c_cfg(layer) -> _OmegaConfig:
    c = layer.cfg
    return _OmegaConfig(
        d_model=c.d_model,
        sem_heads=c.sem_heads,
        assoc_heads=c.assoc_heads,
        assoc_slots=c.assoc_slots if c.assoc_heads > 0 else 0,
        assoc_top_k=0 if (c.assoc_top_k is None or c.assoc_heads == 0) else int(c.assoc_top_k),
        r_key=c.r_key,
        d_value=c.d_value,
        write_lag=c.write_lag,
        use_rope=int(bool(c.use_rope)),
        surprise_gate=int(bool(c.surprise_gate)),
        use_output_gate=int(bool(c.use_output_gate)),
        route_tau=float(c.route_tau),
        gate_power=float(c.gate_power),
        rope_theta=float(c.rope_theta),
        use_short_conv=int(bool(c.use_short_conv)),
        short_conv_size=c.short_conv_size if c.use_short_conv else 0,
        use_output_norm=int(bool(c.use_output_norm)),
        assoc_decay=int(bool(c.assoc_decay)),
    )


def _omega_c_cfg_v2(layer, *, route_salt: int = 0) -> _OmegaConfigV2:
    c = layer.cfg
    return _OmegaConfigV2(
        base=_omega_c_cfg(layer),
        beta_scale=float(getattr(c, "beta_scale", 1.0)),
        prior_surprise=int(bool(getattr(c, "prior_surprise", False))),
        randomized_routing=int(bool(getattr(c, "randomized_routing", False))),
        dual_hash_routing=int(bool(getattr(c, "dual_hash_routing", False))),
        route_salt=int(route_salt) & 0xFFFFFFFFFFFFFFFF,
    )


def _resolve_quant_mode(quant: str | None, quantize_q8: bool) -> int:
    if quant is not None:
        key = str(quant).strip().lower()
        mapping = {
            "f32": 0, "fp32": 0, "float32": 0,
            "q8": 1, "q8_0": 1, "int8": 1,
            "q4": 2, "q4_0": 2, "int4": 2,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported quant mode {quant!r}; expected 'f32', 'q8', or 'q4'")
        return mapping[key]
    return 1 if quantize_q8 else 0


class _EngineMeta(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_size_t),
        ("d_model", ctypes.c_size_t),
        ("tie_word_embeddings", ctypes.c_size_t),
        ("quantize_q8", ctypes.c_size_t),
        ("ponder_steps", ctypes.c_size_t),
        ("rms_norm_eps", ctypes.c_double),
        ("ponder_threshold", ctypes.c_double),
    ]


class _EngineMlpSpec(ctypes.Structure):
    _fields_ = [
        ("hidden", ctypes.c_size_t),
        ("num_experts", ctypes.c_size_t),
        ("top_k", ctypes.c_size_t),
        ("router_w", _F32_PTR),
        ("w1", _F32_PTR),
        ("w3", _F32_PTR),
        ("w2", _F32_PTR),
    ]


class _EngineWrapSpec(ctypes.Structure):
    _fields_ = [
        ("ln1_w", _F32_PTR),
        ("post_ln1_w", _F32_PTR),
        ("ln2_w", _F32_PTR),
        ("post_ln2_w", _F32_PTR),
        ("mem_gate_w", _F32_PTR),
        ("mem_gate_b", ctypes.c_float),
        ("local_lags", ctypes.c_size_t),
        ("local_rank", ctypes.c_size_t),
        ("local_reduce", _F32_PTR),
        ("local_taps", _F32_PTR),
        ("local_expand", _F32_PTR),
    ]


class _EngineAttnSpec(ctypes.Structure):
    _fields_ = [
        ("num_heads", ctypes.c_size_t),
        ("num_kv_heads", ctypes.c_size_t),
        ("head_dim", ctypes.c_size_t),
        ("window_size", ctypes.c_size_t),
        ("has_window", ctypes.c_size_t),
        ("has_bias", ctypes.c_size_t),
        ("has_qk_norm", ctypes.c_size_t),
        ("has_gate", ctypes.c_size_t),
        ("rope_half", ctypes.c_size_t),
        ("norm_eps", ctypes.c_double),
        ("rope_theta", ctypes.c_double),
        ("partial_rotary_factor", ctypes.c_double),
        ("q_w", _F32_PTR),
        ("q_b", _F32_PTR),
        ("k_w", _F32_PTR),
        ("k_b", _F32_PTR),
        ("v_w", _F32_PTR),
        ("v_b", _F32_PTR),
        ("o_w", _F32_PTR),
        ("o_b", _F32_PTR),
        ("q_norm", _F32_PTR),
        ("k_norm", _F32_PTR),
        ("gate_w", _F32_PTR),
        ("gate_b", _F32_PTR),
    ]


class _EngineLocalSpec(ctypes.Structure):
    _fields_ = [
        ("gated", ctypes.c_size_t),
        ("include_current", ctypes.c_size_t),
        ("lags", ctypes.c_size_t),
        ("width", ctypes.c_size_t),
        ("has_bias", ctypes.c_size_t),
        ("in_or_reduce_w", _F32_PTR),
        ("in_or_reduce_b", _F32_PTR),
        ("taps", _F32_PTR),
        ("out_or_expand_w", _F32_PTR),
        ("out_or_expand_b", _F32_PTR),
    ]


class NativePrefillError(ValueError):
    """A streaming prefill stopped after accepting a prefix.

    The decoder state includes ``accepted`` tokens. Retry only the unaccepted
    suffix, or call :meth:`RustSHRF.reset` before replaying the whole input.
    ``partial_output`` owns its storage and is safe to keep across a retry.
    """

    def __init__(self, accepted, partial_output):
        self.accepted = accepted
        self.accepted_count = accepted
        self.accepted_position = accepted
        self.partial_output = partial_output
        super().__init__(
            f"Native prefill rejected input or projection after {accepted} accepted tokens"
        )


def _default_library_path():
    pkg_dir = Path(__file__).resolve().parent
    filename = _NATIVE.get(sys.platform, "libshrf_core.so")
    packaged = pkg_dir / "_native" / filename
    if packaged.is_file():
        return packaged
    return pkg_dir.parent / "rust" / "shrf-core" / "target" / "release" / filename


class RustSHRF:
    def __init__(self, layer, library_path=None):
        if library_path is None:
            library_path = _default_library_path()
        if not Path(library_path).is_file():
            raise FileNotFoundError("Build the decoder with cargo build --release --manifest-path rust/shrf-core/Cargo.toml")
        self.library_path = Path(library_path).resolve()
        lib = self.lib = ctypes.CDLL(str(self.library_path))
        if not hasattr(lib, "shrf_abi_version") or lib.shrf_abi_version() != 5:
            raise RuntimeError("Rebuild the native library for the current SHRF ABI")
        lib.shrf_new.argtypes = [_Config]
        lib.shrf_new.restype = ctypes.c_void_p
        lib.shrf_set_weights.argtypes = [ctypes.c_void_p, _PTR, ctypes.c_size_t]
        lib.shrf_set_weights.restype = ctypes.c_bool
        lib.shrf_step.argtypes = [ctypes.c_void_p, _PTR, _PTR, ctypes.c_double]
        lib.shrf_step.restype = ctypes.c_bool
        lib.shrf_decode.argtypes = [ctypes.c_void_p, _PTR, _PTR, ctypes.c_size_t, _PTR]
        lib.shrf_decode.restype = ctypes.c_size_t
        for fn in (lib.shrf_reset, lib.shrf_free):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None
        c = layer.cfg
        if c.sketch_width and 0 < c.sketch_slots < c.n_leaves:
            raise ValueError("Rust expects a full sketch or sketch_budget=0")
        sketch_width = c.sketch_width if c.sketch_slots else 0
        self._lock = Lock()
        self.d = c.d_model
        self._handle = lib.shrf_new(_Config(c.d_model, c.n_trees, c.depth, c.r_key, c.d_value,
                                          sketch_width, c.beam, c.write_lag, int(c.use_shrinkage),
                                          c.context_lags, c.ridge, c.sketch_ridge, c.tau,
                                          c.kappa_min, c.kappa_max, c.gate_power, c.decay))
        if not self._handle:
            raise ValueError("Invalid native decoder configuration")
        pieces = [layer.W_k, layer.W_v.weight, layer.W_o.weight, layer.write_gate.weight,
                  layer.write_gate.bias, layer.routing.dirs, layer.routing.theta]
        if sketch_width:
            pieces += [layer.sketch.omega, layer.sketch.phase]
        if layer.context_mix is not None:
            pieces.append(layer.context_mix)
        weight = np.concatenate([p.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
                                 for p in pieces])
        if not self.lib.shrf_set_weights(self._handle, self._ptr(weight), weight.size):
            self.close()
            raise ValueError("Native model weights are invalid or use an incompatible layout")

    @staticmethod
    def _ptr(array):
        return array.ctypes.data_as(_PTR)

    @staticmethod
    def _disjoint(left, right):
        if not left.nbytes or not right.nbytes:
            return True
        left_start, right_start = left.ctypes.data, right.ctypes.data
        return left_start + left.nbytes <= right_start or right_start + right.nbytes <= left_start

    @staticmethod
    def _output_array(out, shape):
        if (out.shape != shape or out.device.type != "cpu" or out.dtype != torch.float64
                or out.requires_grad or not out.is_contiguous()):
            raise ValueError(
                "Native output must be a contiguous float64 CPU tensor without gradients and with the input shape"
            )
        return out.detach().numpy()

    def step(self, x, *, write_weight=1.0):
        """Decode one token, keeping FP64 if the input dtype would overflow."""
        out = torch.empty(self.d, dtype=torch.float64)
        self.step_into(x, out, write_weight=write_weight)
        return self._fit_output(out, x.dtype)

    @staticmethod
    def _fit_output(out, dtype):
        if dtype == out.dtype or not bool((out.abs() > torch.finfo(dtype).max).any()):
            return out.to(dtype)
        return out

    def step_into(self, x, out, *, write_weight=1.0):
        """Decode into a caller-owned FP64 tensor without returning its storage.

        Reusing ``out`` avoids per-call output allocation. The input and output
        must not overlap; copy any result that must survive a later reuse.
        """
        if x.shape != (self.d,) or x.device.type != "cpu" or not x.is_floating_point():
            raise ValueError("Native decoder expects a floating-point CPU tensor of shape [d_model]")
        if not math.isfinite(write_weight) or not 0 <= write_weight <= 1:
            raise ValueError("write_weight must be finite and in [0, 1]")
        dst = self._output_array(out, (self.d,))
        src = x.detach().to(torch.float64).contiguous().numpy()
        if not self._disjoint(src, dst):
            raise ValueError("Native input and output buffers must be disjoint")
        with self._lock:
            if not self.lib.shrf_step(self._live_handle(), self._ptr(src), self._ptr(dst), write_weight):
                raise ValueError("Native input or projection must be finite and within the accumulation range")
            torch.autograd.graph.increment_version(out)

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native decoder is closed")
        return self._handle

    def prefill(self, x, *, write_weight=None):
        """Stream [time, width] through the same state in one FFI call.

        :class:`NativePrefillError` exposes an accepted prefix and independent
        partial output if a later projection fails. Retry only its suffix, or
        reset before replaying the full input.
        Output stays in FP64 if any value exceeds the range of the input dtype.
        """
        out = torch.empty(x.shape, dtype=torch.float64)
        self.prefill_into(x, out, write_weight=write_weight)
        return self._fit_output(out, x.dtype)

    def prefill_into(self, x, out, *, write_weight=None):
        """Prefill into caller-owned FP64 storage without returning that storage.

        ``out`` must have exactly ``x.shape`` and be disjoint from the input and
        optional weights. On partial failure the exception's ``partial_output``
        is an independent copy, so reusing ``out`` cannot invalidate it.
        """
        if x.ndim != 2 or x.shape[1] != self.d or x.device.type != "cpu" or not x.is_floating_point():
            raise ValueError("Native prefill expects a floating-point CPU tensor of shape [time, d_model]")
        dst = self._output_array(out, x.shape)
        weight = None
        if write_weight is not None:
            if (write_weight.shape != (x.shape[0],) or write_weight.device.type != "cpu"
                    or write_weight.is_complex()):
                raise ValueError("Native prefill weights must be a CPU tensor of shape [time]")
            weight = write_weight.detach().to(torch.float64).contiguous().numpy()
            if not (np.isfinite(weight) & (weight >= 0) & (weight <= 1)).all():
                raise ValueError("write_weight must be finite and in [0, 1]")
        src = x.detach().to(torch.float64).contiguous().numpy()
        if not self._disjoint(src, dst):
            raise ValueError("Native input and output buffers must be disjoint")
        if weight is not None and not self._disjoint(weight, dst):
            raise ValueError("Native weight and output buffers must be disjoint")
        with self._lock:
            accepted = self.lib.shrf_decode(self._live_handle(), self._ptr(src), self._ptr(dst), len(src),
                                            None if weight is None else self._ptr(weight))
            if accepted:
                torch.autograd.graph.increment_version(out)
            if accepted != len(src):
                partial = self._fit_output(out[:accepted].detach().clone(), x.dtype)
                raise NativePrefillError(accepted, partial)

    def reset(self):
        with self._lock:
            self.lib.shrf_reset(self._live_handle())

    def close(self):
        with self._lock:
            if self._handle is not None:
                self.lib.shrf_free(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


def _load_episodic_fn():
    global _EPISODIC_LIB
    with _EPISODIC_LIB_LOCK:
        if _EPISODIC_LIB is False:
            return None
        if _EPISODIC_LIB is not None:
            return _EPISODIC_LIB
        path = _default_library_path()
        if not path.is_file():
            _EPISODIC_LIB = False
            return None
        try:
            lib = ctypes.CDLL(str(path.resolve()))
            fn = lib.shrf_episodic_distances_f32
        except (OSError, AttributeError):
            _EPISODIC_LIB = False
            return None
        fn.argtypes = [
            _F32_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _F32_PTR,
            _F32_PTR,
            ctypes.c_bool,
        ]
        fn.restype = ctypes.c_bool
        _EPISODIC_LIB = (lib, fn)
        return _EPISODIC_LIB


def native_episodic_distances(
    bank: torch.Tensor,
    query: torch.Tensor,
    *,
    cosine: bool = False,
) -> torch.Tensor | None:
    """Compute exact L2 or cosine distances via native Rust SIMD kernel when available."""
    loaded = _load_episodic_fn()
    if loaded is None:
        return None
    if (
        bank.ndim != 2
        or query.ndim != 1
        or bank.shape[1] != query.shape[0]
        or bank.device.type != "cpu"
        or query.device.type != "cpu"
        or bank.dtype != torch.float32
        or query.dtype != torch.float32
    ):
        return None
    n, dim = bank.shape
    if n == 0:
        return torch.empty(0, dtype=torch.float32)
    if dim == 0:
        return torch.full((n,), 1.0 if cosine else 0.0, dtype=torch.float32)
    bank_np = bank.detach().contiguous().numpy()
    query_np = query.detach().contiguous().numpy()
    out = torch.empty(n, dtype=torch.float32)
    out_np = out.numpy()
    _, fn = loaded
    ok = fn(
        bank_np.ctypes.data_as(_F32_PTR),
        n,
        dim,
        query_np.ctypes.data_as(_F32_PTR),
        out_np.ctypes.data_as(_F32_PTR),
        bool(cosine),
    )
    return out if ok else None


class RustOmega:
    """Native multi-threaded float32 CPU backend for SHRFDeltaLayer (Omega v1/v2/v3)."""

    def __init__(self, layer, batch: int = 1, *, route_salts=None, library_path=None):
        if batch < 1:
            raise ValueError("batch must be >= 1")
        if library_path is None:
            library_path = _default_library_path()
        if not Path(library_path).is_file():
            raise FileNotFoundError(
                "Build the decoder with cargo build --release --manifest-path rust/shrf-core/Cargo.toml"
            )
        self.library_path = Path(library_path).resolve()
        lib = self.lib = ctypes.CDLL(str(self.library_path))
        if not hasattr(lib, "shrf_omega_abi_version") or lib.shrf_omega_abi_version() != 1:
            raise RuntimeError("Rebuild the native library for current Omega ABI v1")

        lib.shrf_omega_new.argtypes = [_OmegaConfig, ctypes.c_size_t]
        lib.shrf_omega_new.restype = ctypes.c_void_p
        self._has_v2 = hasattr(lib, "shrf_omega_new_v2")
        if self._has_v2:
            lib.shrf_omega_new_v2.argtypes = [_OmegaConfigV2, ctypes.c_size_t]
            lib.shrf_omega_new_v2.restype = ctypes.c_void_p
        self._has_salts = (
            hasattr(lib, "shrf_omega_set_route_salts")
            and hasattr(lib, "shrf_omega_get_route_salts")
        )
        if self._has_salts:
            lib.shrf_omega_set_route_salts.argtypes = [ctypes.c_void_p, _U64_PTR, ctypes.c_size_t]
            lib.shrf_omega_set_route_salts.restype = ctypes.c_bool
            lib.shrf_omega_get_route_salts.argtypes = [ctypes.c_void_p, _U64_PTR, ctypes.c_size_t]
            lib.shrf_omega_get_route_salts.restype = ctypes.c_bool
        lib.shrf_omega_set_weights.argtypes = [ctypes.c_void_p, _F32_PTR, ctypes.c_size_t]
        lib.shrf_omega_set_weights.restype = ctypes.c_bool
        lib.shrf_omega_step.argtypes = [ctypes.c_void_p, _F32_PTR, _F32_PTR, _F32_PTR, _U8_PTR]
        lib.shrf_omega_step.restype = ctypes.c_bool
        lib.shrf_omega_prefill.argtypes = [
            ctypes.c_void_p, _F32_PTR, _F32_PTR, ctypes.c_size_t, _F32_PTR, _U8_PTR,
        ]
        lib.shrf_omega_prefill.restype = ctypes.c_size_t
        for fn in (lib.shrf_omega_reset, lib.shrf_omega_free):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None
        self._has_state_v2 = (
            hasattr(lib, "shrf_omega_export_state_v2")
            and hasattr(lib, "shrf_omega_import_state_v2")
        )
        if self._has_state_v2:
            lib.shrf_omega_export_state_v2.argtypes = [
                ctypes.c_void_p,
                _F32_PTR, ctypes.c_size_t,
                _F32_PTR, ctypes.c_size_t,
                _F32_PTR, ctypes.c_size_t,
                _U64_PTR, ctypes.c_size_t,
            ]
            lib.shrf_omega_export_state_v2.restype = ctypes.c_bool
            lib.shrf_omega_import_state_v2.argtypes = [
                ctypes.c_void_p,
                _F32_PTR, ctypes.c_size_t,
                _F32_PTR, ctypes.c_size_t,
                _F32_PTR, ctypes.c_size_t,
                _U64_PTR, ctypes.c_size_t,
            ]
            lib.shrf_omega_import_state_v2.restype = ctypes.c_bool

        self._lock = Lock()
        self.cfg = layer.cfg
        self.batch = int(batch)
        self.d = int(layer.cfg.d_model)
        needs_v2 = (
            float(getattr(self.cfg, "beta_scale", 1.0)) != 1.0
            or bool(getattr(self.cfg, "prior_surprise", False))
            or bool(getattr(self.cfg, "randomized_routing", False))
            or bool(getattr(self.cfg, "dual_hash_routing", False))
            or int(self.cfg.assoc_heads) == 0
        )
        if self._has_v2:
            self._handle = lib.shrf_omega_new_v2(_omega_c_cfg_v2(layer), self.batch)
        elif needs_v2:
            raise RuntimeError("Rebuild the native library for Omega-v3 (shrf_omega_new_v2) support")
        else:
            self._handle = lib.shrf_omega_new(_omega_c_cfg(layer), self.batch)
        if not self._handle:
            raise ValueError("Invalid native Omega configuration")
        try:
            weights = _pack_omega_weights(layer)
            if not lib.shrf_omega_set_weights(self._handle, weights.ctypes.data_as(_F32_PTR), weights.size):
                raise ValueError("Native Omega rejected layer weights")
            if route_salts is not None:
                self.set_route_salts(route_salts)
        except Exception:
            self.close()
            raise

    def _prepare_route_salts(self, salts) -> np.ndarray:
        if isinstance(salts, torch.Tensor):
            raw = salts.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist()
        elif isinstance(salts, int) and not isinstance(salts, bool):
            raw = [salts] * self.batch
        else:
            raw = [int(v) for v in salts]
        if len(raw) != self.batch:
            raise ValueError(f"Expected {self.batch} route salts, got {len(raw)}")
        return np.ascontiguousarray([int(v) & 0xFFFFFFFFFFFFFFFF for v in raw], dtype=np.uint64)

    def _set_route_salts_locked(self, arr: np.ndarray) -> None:
        if not self.lib.shrf_omega_set_route_salts(
            self._live_handle(), arr.ctypes.data_as(_U64_PTR), arr.size,
        ):
            raise ValueError("Native Omega rejected route salts")

    def _get_route_salts_locked(self) -> torch.Tensor:
        arr = np.empty(self.batch, dtype=np.uint64)
        if not self.lib.shrf_omega_get_route_salts(
            self._live_handle(), arr.ctypes.data_as(_U64_PTR), arr.size,
        ):
            raise RuntimeError("Native Omega get_route_salts failed")
        return torch.from_numpy(arr.view(np.int64).copy())

    def set_route_salts(self, salts) -> None:
        """Set per-batch 64-bit route salts (matching SHRFDeltaState.route_salt)."""
        if not self._has_salts:
            raise RuntimeError("Rebuild the native library for shrf_omega_set_route_salts support")
        arr = self._prepare_route_salts(salts)
        with self._lock:
            self._set_route_salts_locked(arr)

    def get_route_salts(self) -> torch.Tensor:
        """Return per-batch 64-bit route salts as an int64 tensor."""
        if not self._has_salts:
            raise RuntimeError("Rebuild the native library for shrf_omega_get_route_salts support")
        with self._lock:
            return self._get_route_salts_locked()

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native Omega engine is closed")
        return self._handle

    def step_into(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        *,
        write_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Step one token into a caller-owned contiguous float32 CPU tensor."""
        if x.shape != (self.batch, self.d) or x.device.type != "cpu" or not x.is_floating_point():
            raise ValueError(f"Expected CPU float tensor of shape ({self.batch}, {self.d})")
        if (
            out.shape != (self.batch, self.d)
            or out.device.type != "cpu"
            or out.dtype != torch.float32
            or out.requires_grad
            or not out.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous CPU float32 output tensor of shape ({self.batch}, {self.d})")
        xd = x.detach()
        src = xd.numpy() if (xd.dtype == torch.float32 and xd.is_contiguous()) else np.ascontiguousarray(xd.to(torch.float32).numpy())
        dst = out.detach().numpy()
        if write_weight is not None:
            if write_weight.device.type != "cpu" or write_weight.shape != (self.batch,):
                raise ValueError(f"Expected CPU write_weight of shape ({self.batch},)")
        if valid_mask is not None:
            if valid_mask.device.type != "cpu" or valid_mask.shape != (self.batch,):
                raise ValueError(f"Expected CPU valid_mask of shape ({self.batch},)")
        ww = None if write_weight is None else np.ascontiguousarray(write_weight.detach().to(torch.float32).numpy().reshape(-1))
        vm = None if valid_mask is None else np.ascontiguousarray(valid_mask.detach().bool().to(torch.uint8).numpy().reshape(-1))
        with self._lock:
            ok = self.lib.shrf_omega_step(
                self._live_handle(),
                src.ctypes.data_as(_F32_PTR),
                dst.ctypes.data_as(_F32_PTR),
                None if ww is None else ww.ctypes.data_as(_F32_PTR),
                None if vm is None else vm.ctypes.data_as(_U8_PTR),
            )
            if not ok:
                raise ValueError("Native Omega step failed validation")
            torch.autograd.graph.increment_version(out)

    def step(
        self,
        x: torch.Tensor,
        *,
        write_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst_t = torch.empty((self.batch, self.d), dtype=torch.float32)
        self.step_into(x, dst_t, write_weight=write_weight, valid_mask=valid_mask)
        return dst_t if x.dtype == torch.float32 else dst_t.to(x.dtype)

    def prefill(
        self,
        x: torch.Tensor,
        *,
        write_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            x.ndim != 3
            or x.shape[0] != self.batch
            or x.shape[2] != self.d
            or x.device.type != "cpu"
            or not x.is_floating_point()
        ):
            raise ValueError(f"Expected CPU floating-point tensor of shape ({self.batch}, T, {self.d})")
        t_len = x.shape[1]
        if t_len == 0:
            return torch.empty_like(x)
        xd = x.detach()
        src = xd.numpy() if (xd.dtype == torch.float32 and xd.is_contiguous()) else np.ascontiguousarray(xd.to(torch.float32).numpy())
        dst_t = torch.empty(x.shape, dtype=torch.float32)
        dst = dst_t.numpy()
        if write_weight is not None:
            if write_weight.device.type != "cpu" or write_weight.shape != (self.batch, t_len):
                raise ValueError(f"Expected CPU write_weight of shape ({self.batch}, {t_len})")
        if valid_mask is not None:
            if valid_mask.device.type != "cpu" or valid_mask.shape != (self.batch, t_len):
                raise ValueError(f"Expected CPU valid_mask of shape ({self.batch}, {t_len})")
        ww = None if write_weight is None else np.ascontiguousarray(write_weight.detach().to(torch.float32).numpy())
        vm = None if valid_mask is None else np.ascontiguousarray(valid_mask.detach().bool().to(torch.uint8).numpy())
        with self._lock:
            accepted = self.lib.shrf_omega_prefill(
                self._live_handle(),
                src.ctypes.data_as(_F32_PTR),
                dst.ctypes.data_as(_F32_PTR),
                t_len,
                None if ww is None else ww.ctypes.data_as(_F32_PTR),
                None if vm is None else vm.ctypes.data_as(_U8_PTR),
            )
            if accepted != t_len:
                raise ValueError(f"Native Omega prefill failed after {accepted}/{t_len} steps")
        return dst_t if x.dtype == torch.float32 else dst_t.to(x.dtype)

    def reset(self):
        with self._lock:
            self.lib.shrf_omega_reset(self._live_handle())

    def export_state(self) -> dict[str, torch.Tensor | None]:
        """Export full recurrent state (including conv_state) as CPU tensors matching SHRFDeltaState."""
        if not self._has_state_v2:
            raise RuntimeError("Rebuild the native library for shrf_omega_export_state_v2 support")
        c = self.cfg
        mem = torch.empty((self.batch, c.total_heads, c.r_key, c.d_value), dtype=torch.float32)
        prev = torch.empty((self.batch, c.assoc_heads, c.r_key), dtype=torch.float32)
        has_conv = bool(c.use_short_conv and c.short_conv_size > 1)
        conv = (
            torch.empty((self.batch, 2 * c.sem_heads * c.r_key, c.short_conv_size - 1), dtype=torch.float32)
            if has_conv else None
        )
        cnt_np = np.empty(self.batch, dtype=np.uint64)
        mem_np = mem.numpy()
        prev_np = prev.numpy()
        conv_np = None if conv is None else conv.numpy()
        uses_salt = bool(
            c.assoc_heads > 0
            and (getattr(c, "randomized_routing", False) or getattr(c, "dual_hash_routing", False))
        )
        with self._lock:
            ok = self.lib.shrf_omega_export_state_v2(
                self._live_handle(),
                mem_np.ctypes.data_as(_F32_PTR),
                mem_np.size,
                None if prev_np.size == 0 else prev_np.ctypes.data_as(_F32_PTR),
                prev_np.size,
                None if conv_np is None else conv_np.ctypes.data_as(_F32_PTR),
                0 if conv_np is None else conv_np.size,
                cnt_np.ctypes.data_as(_U64_PTR),
                cnt_np.size,
            )
            if not ok:
                raise RuntimeError("Native Omega export_state_v2 failed")
            salts = self._get_route_salts_locked() if (uses_salt and self._has_salts) else None
        return {
            "memory": mem,
            "previous_key": prev,
            "conv_state": conv,
            "count": torch.from_numpy(cnt_np.astype(np.int64, copy=True)),
            "route_salt": salts,
        }

    def import_state(self, state) -> None:
        """Import full recurrent state (dict or SHRFDeltaState, including conv_state)."""
        if not self._has_state_v2:
            raise RuntimeError("Rebuild the native library for shrf_omega_import_state_v2 support")
        c = self.cfg
        getter = state.__getitem__ if isinstance(state, dict) else lambda k: getattr(state, k)
        mem_t = getter("memory")
        prev_t = getter("previous_key")
        conv_t = state.get("conv_state") if isinstance(state, dict) else getattr(state, "conv_state", None)
        cnt_t = getter("count")

        exp_mem = (self.batch, c.total_heads, c.r_key, c.d_value)
        exp_prev = (self.batch, c.assoc_heads, c.r_key)
        has_conv = bool(c.use_short_conv and c.short_conv_size > 1)
        exp_conv = (self.batch, 2 * c.sem_heads * c.r_key, c.short_conv_size - 1) if has_conv else None

        if tuple(mem_t.shape) != exp_mem:
            raise ValueError(f"Expected memory shape {exp_mem}, got {tuple(mem_t.shape)}")
        if tuple(prev_t.shape) != exp_prev:
            raise ValueError(f"Expected previous_key shape {exp_prev}, got {tuple(prev_t.shape)}")
        if tuple(cnt_t.shape) != (self.batch,):
            raise ValueError(f"Expected count shape {(self.batch,)}, got {tuple(cnt_t.shape)}")
        if has_conv:
            if conv_t is None or tuple(conv_t.shape) != exp_conv:
                raise ValueError(f"Expected conv_state shape {exp_conv}")
            conv_np = np.ascontiguousarray(conv_t.detach().to(device="cpu", dtype=torch.float32).numpy())
        else:
            if conv_t is not None and conv_t.numel() > 0:
                raise ValueError("Unexpected non-empty conv_state for layer without short_conv")
            conv_np = None

        cnt_i64 = np.ascontiguousarray(cnt_t.detach().to(device="cpu", dtype=torch.int64).numpy())
        if (cnt_i64 < 0).any():
            raise ValueError("count entries must be non-negative")
        cnt_np = np.ascontiguousarray(cnt_i64, dtype=np.uint64)
        mem_np = np.ascontiguousarray(mem_t.detach().to(device="cpu", dtype=torch.float32).numpy())
        prev_np = np.ascontiguousarray(prev_t.detach().to(device="cpu", dtype=torch.float32).numpy())
        salt_t = state.get("route_salt") if isinstance(state, dict) else getattr(state, "route_salt", None)
        salt_arr = self._prepare_route_salts(salt_t) if (salt_t is not None and self._has_salts) else None
        with self._lock:
            ok = self.lib.shrf_omega_import_state_v2(
                self._live_handle(),
                mem_np.ctypes.data_as(_F32_PTR),
                mem_np.size,
                None if prev_np.size == 0 else prev_np.ctypes.data_as(_F32_PTR),
                prev_np.size,
                None if conv_np is None else conv_np.ctypes.data_as(_F32_PTR),
                0 if conv_np is None else conv_np.size,
                cnt_np.ctypes.data_as(_U64_PTR),
                cnt_np.size,
            )
            if not ok:
                raise ValueError("Native Omega import_state_v2 rejected state tensors")
            if salt_arr is not None:
                self._set_route_salts_locked(salt_arr)

    def close(self):
        with self._lock:
            if self._handle is not None:
                self.lib.shrf_omega_free(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


RustOmegaEngine = RustOmega


class RustDecoderEngine:
    """Native multi-threaded FP32 / Q8_0 / Q4_0 CPU DecoderEngine binding for SHRFForCausalLM / SHRFDecoder."""

    def __init__(
        self,
        model,
        *,
        quant: str | None = None,
        quantize_q8: bool = False,
        route_salts: dict[int, int] | list[int] | None = None,
        library_path=None,
    ):
        decoder = getattr(model, "model", model)
        if getattr(decoder, "episodic_bridge", None) is not None:
            raise ValueError("Native DecoderEngine does not support episodic_bridge yet")
        if getattr(decoder, "modality", None) is not None or getattr(decoder, "vision", None) is not None:
            raise ValueError("Native DecoderEngine only supports text-only decoders")

        quant_mode = _resolve_quant_mode(quant, quantize_q8)
        self.quant_mode = {0: "f32", 1: "q8_0", 2: "q4_0"}[quant_mode]

        if library_path is None:
            library_path = _default_library_path()
        if not Path(library_path).is_file():
            raise FileNotFoundError(
                "Build the decoder with cargo build --release --manifest-path rust/shrf-core/Cargo.toml"
            )
        self.library_path = Path(library_path).resolve()
        lib = self.lib = ctypes.CDLL(str(self.library_path))
        if not hasattr(lib, "shrf_engine_abi_version") or lib.shrf_engine_abi_version() != 1:
            raise RuntimeError("Rebuild the native library for current Engine ABI v1")

        lib.shrf_engine_new.argtypes = [_EngineMeta]
        lib.shrf_engine_new.restype = ctypes.c_void_p
        for fn in (lib.shrf_engine_reset, lib.shrf_engine_free):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None
        lib.shrf_engine_set_embeddings.argtypes = [ctypes.c_void_p, _F32_PTR, _F32_PTR, _F32_PTR]
        lib.shrf_engine_set_embeddings.restype = ctypes.c_bool
        lib.shrf_engine_set_ponder.argtypes = [ctypes.c_void_p, _F32_PTR, _F32_PTR, _F32_PTR, ctypes.c_float]
        lib.shrf_engine_set_ponder.restype = ctypes.c_bool
        lib.shrf_engine_add_omega_block.argtypes = [
            ctypes.c_void_p, _EngineWrapSpec, _EngineMlpSpec, _OmegaConfig, _F32_PTR,
        ]
        lib.shrf_engine_add_omega_block.restype = ctypes.c_bool
        self._has_omega_v2 = hasattr(lib, "shrf_engine_add_omega_block_v2")
        if self._has_omega_v2:
            lib.shrf_engine_add_omega_block_v2.argtypes = [
                ctypes.c_void_p, _EngineWrapSpec, _EngineMlpSpec, _OmegaConfigV2, _F32_PTR,
            ]
            lib.shrf_engine_add_omega_block_v2.restype = ctypes.c_bool
        self._has_route_salt = hasattr(lib, "shrf_engine_set_route_salt")
        if self._has_route_salt:
            lib.shrf_engine_set_route_salt.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64]
            lib.shrf_engine_set_route_salt.restype = ctypes.c_bool
        self._has_moe_ext = hasattr(lib, "shrf_engine_set_block_moe_ext")
        if self._has_moe_ext:
            lib.shrf_engine_set_block_moe_ext.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, _F32_PTR,
                ctypes.c_size_t, _F32_PTR, _F32_PTR, _F32_PTR,
            ]
            lib.shrf_engine_set_block_moe_ext.restype = ctypes.c_bool
        self._has_set_seed = hasattr(lib, "shrf_engine_set_seed")
        if self._has_set_seed:
            lib.shrf_engine_set_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.shrf_engine_set_seed.restype = ctypes.c_bool
        self._has_weight_bytes = hasattr(lib, "shrf_engine_weight_bytes")
        if self._has_weight_bytes:
            lib.shrf_engine_weight_bytes.argtypes = [ctypes.c_void_p]
            lib.shrf_engine_weight_bytes.restype = ctypes.c_size_t
        lib.shrf_engine_add_attn_block.argtypes = [
            ctypes.c_void_p, _EngineWrapSpec, _EngineMlpSpec, _EngineAttnSpec,
        ]
        lib.shrf_engine_add_attn_block.restype = ctypes.c_bool
        lib.shrf_engine_add_local_block.argtypes = [
            ctypes.c_void_p, _EngineWrapSpec, _EngineMlpSpec, _EngineLocalSpec,
        ]
        lib.shrf_engine_add_local_block.restype = ctypes.c_bool
        lib.shrf_engine_step_token.argtypes = [ctypes.c_void_p, ctypes.c_uint32, _F32_PTR]
        lib.shrf_engine_step_token.restype = ctypes.c_bool
        lib.shrf_engine_prefill_ids.argtypes = [ctypes.c_void_p, _U32_PTR, ctypes.c_size_t, _F32_PTR]
        lib.shrf_engine_prefill_ids.restype = ctypes.c_bool
        lib.shrf_engine_generate.argtypes = [
            ctypes.c_void_p, _U32_PTR, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int64, ctypes.c_float, ctypes.c_size_t, _U32_PTR,
        ]
        lib.shrf_engine_generate.restype = ctypes.c_size_t

        self._lock = Lock()
        self.vocab_size = int(decoder.embed.weight.shape[0])
        self.d_model = int(decoder.embed.weight.shape[1])
        meta = _EngineMeta(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            tie_word_embeddings=int(bool(decoder.tie_word_embeddings)),
            quantize_q8=quant_mode,
            ponder_steps=int(decoder.ponder_steps),
            rms_norm_eps=float(decoder.final.eps),
            ponder_threshold=float(decoder.ponder_threshold),
        )
        self._handle = lib.shrf_engine_new(meta)
        if not self._handle:
            raise ValueError("Invalid native DecoderEngine meta configuration")

        try:
            emb_w = _f32_arr(decoder.embed.weight)
            lm_w = None if decoder.lm_head is None else _f32_arr(decoder.lm_head.weight)
            fn_w = _f32_arr(decoder.final.weight)
            if not lib.shrf_engine_set_embeddings(
                self._handle, _ptr_f32(emb_w), _ptr_f32(lm_w), _ptr_f32(fn_w),
            ):
                raise ValueError("Failed to upload embeddings to native DecoderEngine")

            if getattr(decoder, "ponder_halt", None) is not None:
                pn_w = _f32_arr(decoder.ponder_norm.weight)
                pp_w = _f32_arr(decoder.ponder_proj.weight)
                ph_w = _f32_arr(decoder.ponder_halt.weight)
                ph_b = float(decoder.ponder_halt.bias.item())
                if not lib.shrf_engine_set_ponder(
                    self._handle, _ptr_f32(pn_w), _ptr_f32(pp_w), _ptr_f32(ph_w), ph_b,
                ):
                    raise ValueError("Failed to upload ponder parameters to native DecoderEngine")

            from .attention import AttentionLayer, LocalLayer
            from .delta import SHRFDeltaLayer
            from .integration import SwiGLUMoE

            for blk_idx, blk in enumerate(decoder.blocks):
                keep_alive = []
                ln1_w = _f32_arr(blk.ln1.weight)
                ln2_w = _f32_arr(blk.ln2.weight)
                pln1_w = None if blk.post_ln1 is None else _f32_arr(blk.post_ln1.weight)
                pln2_w = None if blk.post_ln2 is None else _f32_arr(blk.post_ln2.weight)
                mg_w = None if blk.memory_gate is None else _f32_arr(blk.memory_gate.weight)
                mg_b = 0.0 if blk.memory_gate is None else float(blk.memory_gate.bias.item())
                if blk.local is not None:
                    loc_red = _f32_arr(blk.local.reduce.weight)
                    loc_taps = _f32_arr(blk.local.taps)
                    loc_exp = _f32_arr(blk.local.expand.weight)
                    loc_lags, loc_rank = blk.local.lags, blk.local.taps.shape[1]
                    keep_alive.extend((loc_red, loc_taps, loc_exp))
                else:
                    loc_red = loc_taps = loc_exp = None
                    loc_lags = loc_rank = 0
                keep_alive.extend((ln1_w, ln2_w, pln1_w, pln2_w, mg_w))
                wrap = _EngineWrapSpec(
                    ln1_w=_ptr_f32(ln1_w),
                    post_ln1_w=_ptr_f32(pln1_w),
                    ln2_w=_ptr_f32(ln2_w),
                    post_ln2_w=_ptr_f32(pln2_w),
                    mem_gate_w=_ptr_f32(mg_w),
                    mem_gate_b=mg_b,
                    local_lags=loc_lags,
                    local_rank=loc_rank,
                    local_reduce=_ptr_f32(loc_red),
                    local_taps=_ptr_f32(loc_taps),
                    local_expand=_ptr_f32(loc_exp),
                )

                if isinstance(blk.mlp, SwiGLUMoE):
                    router_w = _f32_arr(blk.mlp.router.weight)
                    mw1 = np.ascontiguousarray(np.concatenate([_f32_arr(e.w1.weight) for e in blk.mlp.experts]))
                    mw3 = np.ascontiguousarray(np.concatenate([_f32_arr(e.w3.weight) for e in blk.mlp.experts]))
                    mw2 = np.ascontiguousarray(np.concatenate([_f32_arr(e.w2.weight) for e in blk.mlp.experts]))
                    mlp_h = blk.mlp.experts[0].w1.weight.shape[0]
                    num_exp, top_k_m = blk.mlp.num_experts, blk.mlp.top_k
                else:
                    router_w = None
                    mw1 = _f32_arr(blk.mlp.w1.weight)
                    mw3 = _f32_arr(blk.mlp.w3.weight)
                    mw2 = _f32_arr(blk.mlp.w2.weight)
                    mlp_h = blk.mlp.w1.weight.shape[0]
                    num_exp, top_k_m = 1, 1
                keep_alive.extend((router_w, mw1, mw3, mw2))
                mlp = _EngineMlpSpec(
                    hidden=mlp_h,
                    num_experts=num_exp,
                    top_k=top_k_m,
                    router_w=_ptr_f32(router_w),
                    w1=_ptr_f32(mw1),
                    w3=_ptr_f32(mw3),
                    w2=_ptr_f32(mw2),
                )

                if isinstance(blk.mem, SHRFDeltaLayer):
                    ow = _pack_omega_weights(blk.mem)
                    keep_alive.append(ow)
                    salt = 0
                    if isinstance(route_salts, dict):
                        salt = int(route_salts.get(blk_idx, 0))
                    elif isinstance(route_salts, (list, tuple)) and blk_idx < len(route_salts):
                        salt = int(route_salts[blk_idx])
                    if self._has_omega_v2:
                        ok_add = lib.shrf_engine_add_omega_block_v2(
                            self._handle, wrap, mlp, _omega_c_cfg_v2(blk.mem, route_salt=salt), _ptr_f32(ow),
                        )
                    else:
                        ok_add = lib.shrf_engine_add_omega_block(
                            self._handle, wrap, mlp, _omega_c_cfg(blk.mem), _ptr_f32(ow),
                        )
                    if not ok_add:
                        raise ValueError("Failed to upload omega block to native DecoderEngine")
                elif isinstance(blk.mem, AttentionLayer):
                    ac = blk.mem.cfg
                    qw = _f32_arr(blk.mem.q_proj.weight)
                    kw = _f32_arr(blk.mem.k_proj.weight)
                    vw = _f32_arr(blk.mem.v_proj.weight)
                    ow = _f32_arr(blk.mem.o_proj.weight)
                    qb = None if blk.mem.q_proj.bias is None else _f32_arr(blk.mem.q_proj.bias)
                    kb = None if blk.mem.k_proj.bias is None else _f32_arr(blk.mem.k_proj.bias)
                    vb = None if blk.mem.v_proj.bias is None else _f32_arr(blk.mem.v_proj.bias)
                    ob = None if blk.mem.o_proj.bias is None else _f32_arr(blk.mem.o_proj.bias)
                    qnw = None if blk.mem.q_norm is None else _f32_arr(blk.mem.q_norm)
                    knw = None if blk.mem.k_norm is None else _f32_arr(blk.mem.k_norm)
                    gw = None if blk.mem.gate_proj is None else _f32_arr(blk.mem.gate_proj.weight)
                    gb = (
                        None
                        if (blk.mem.gate_proj is None or blk.mem.gate_proj.bias is None)
                        else _f32_arr(blk.mem.gate_proj.bias)
                    )
                    keep_alive.extend((qw, kw, vw, ow, qb, kb, vb, ob, qnw, knw, gw, gb))
                    rope_mode = {"interleaved": 0, "half": 1, "half_zerotail": 2}.get(ac.rope_layout)
                    if rope_mode is None:
                        raise ValueError(f"Unsupported native rope_layout {ac.rope_layout!r}")
                    spec = _EngineAttnSpec(
                        num_heads=ac.num_heads,
                        num_kv_heads=ac.num_kv_heads,
                        head_dim=ac.head_dim,
                        window_size=0 if ac.window_size is None else int(ac.window_size),
                        has_window=int(ac.window_size is not None),
                        has_bias=int(any(b is not None for b in (qb, kb, vb, ob, gb))),
                        has_qk_norm=int(qnw is not None),
                        has_gate=int(gw is not None),
                        rope_half=rope_mode,
                        norm_eps=float(ac.norm_eps),
                        rope_theta=float(ac.rope_theta),
                        partial_rotary_factor=float(ac.partial_rotary_factor),
                        q_w=_ptr_f32(qw), q_b=_ptr_f32(qb),
                        k_w=_ptr_f32(kw), k_b=_ptr_f32(kb),
                        v_w=_ptr_f32(vw), v_b=_ptr_f32(vb),
                        o_w=_ptr_f32(ow), o_b=_ptr_f32(ob),
                        q_norm=_ptr_f32(qnw), k_norm=_ptr_f32(knw),
                        gate_w=_ptr_f32(gw), gate_b=_ptr_f32(gb),
                    )
                    if not lib.shrf_engine_add_attn_block(self._handle, wrap, mlp, spec):
                        raise ValueError("Failed to upload attention block to native DecoderEngine")
                elif isinstance(blk.mem, LocalLayer):
                    lc = blk.mem.cfg
                    taps = _f32_arr(blk.mem.taps)
                    if lc.gated:
                        iw = _f32_arr(blk.mem.in_proj.weight)
                        ow = _f32_arr(blk.mem.out_proj.weight)
                        ib = None if blk.mem.in_proj.bias is None else _f32_arr(blk.mem.in_proj.bias)
                        ob = None if blk.mem.out_proj.bias is None else _f32_arr(blk.mem.out_proj.bias)
                    else:
                        iw = _f32_arr(blk.mem.reduce.weight)
                        ow = _f32_arr(blk.mem.expand.weight)
                        ib = None if blk.mem.reduce.bias is None else _f32_arr(blk.mem.reduce.bias)
                        ob = None if blk.mem.expand.bias is None else _f32_arr(blk.mem.expand.bias)
                    keep_alive.extend((taps, iw, ow, ib, ob))
                    spec = _EngineLocalSpec(
                        gated=int(bool(lc.gated)),
                        include_current=int(bool(lc.include_current)),
                        lags=lc.lags,
                        width=blk.mem.width,
                        has_bias=int(ib is not None or ob is not None),
                        in_or_reduce_w=_ptr_f32(iw),
                        in_or_reduce_b=_ptr_f32(ib),
                        taps=_ptr_f32(taps),
                        out_or_expand_w=_ptr_f32(ow),
                        out_or_expand_b=_ptr_f32(ob),
                    )
                    if not lib.shrf_engine_add_local_block(self._handle, wrap, mlp, spec):
                        raise ValueError("Failed to upload local block to native DecoderEngine")
                else:
                    raise ValueError(f"Unsupported native block type {type(blk.mem).__name__}")

                if isinstance(blk.mlp, SwiGLUMoE):
                    rb_t = getattr(blk.mlp, "router_bias", None)
                    se = getattr(blk.mlp, "shared_expert", None)
                    if rb_t is not None or se is not None:
                        if not self._has_moe_ext:
                            raise RuntimeError(
                                "Rebuild the native library for SwiGLUMoE router_bias/shared_expert support"
                            )
                        rb_arr = None if rb_t is None else _f32_arr(rb_t)
                        if se is not None:
                            sw1 = _f32_arr(se.w1.weight)
                            sw3 = _f32_arr(se.w3.weight)
                            sw2 = _f32_arr(se.w2.weight)
                            sh_h = int(se.w1.weight.shape[0])
                        else:
                            sw1 = sw3 = sw2 = None
                            sh_h = 0
                        keep_alive.extend((rb_arr, sw1, sw3, sw2))
                        if not lib.shrf_engine_set_block_moe_ext(
                            self._handle,
                            blk_idx,
                            _ptr_f32(rb_arr),
                            sh_h,
                            _ptr_f32(sw1),
                            _ptr_f32(sw3),
                            _ptr_f32(sw2),
                        ):
                            raise ValueError("Failed to upload SwiGLUMoE router_bias/shared_expert")
        except Exception:
            self.close()
            raise

    @classmethod
    def from_decoder(
        cls,
        model,
        *,
        quant: str | None = None,
        quantize_q8: bool = False,
        route_salts: dict[int, int] | list[int] | None = None,
        library_path=None,
    ) -> "RustDecoderEngine":
        return cls(
            model,
            quant=quant,
            quantize_q8=quantize_q8,
            route_salts=route_salts,
            library_path=library_path,
        )

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native DecoderEngine is closed")
        return self._handle

    def step_into(self, token_id: int, out: torch.Tensor) -> None:
        """Decode one token into a caller-owned contiguous float32 CPU logits buffer."""
        tid = _validate_token_id(token_id, self.vocab_size)
        if (
            out.shape != (self.vocab_size,)
            or out.device.type != "cpu"
            or out.dtype != torch.float32
            or out.requires_grad
            or not out.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous CPU float32 output tensor of shape ({self.vocab_size},)")
        arr = out.detach().numpy()
        with self._lock:
            if not self.lib.shrf_engine_step_token(
                self._live_handle(), tid, arr.ctypes.data_as(_F32_PTR),
            ):
                raise ValueError(f"Native DecoderEngine step failed for token_id={tid}")
            torch.autograd.graph.increment_version(out)

    def step(self, token_id: int) -> torch.Tensor:
        out = torch.empty(self.vocab_size, dtype=torch.float32)
        self.step_into(token_id, out)
        return out

    def prefill(self, token_ids) -> torch.Tensor:
        ids = _validate_u32_ids(token_ids, vocab_size=self.vocab_size, label="token_ids")
        if ids.size == 0:
            raise ValueError("prefill requires at least one token ID")
        out = torch.empty(self.vocab_size, dtype=torch.float32)
        arr = out.numpy()
        with self._lock:
            if not self.lib.shrf_engine_prefill_ids(
                self._live_handle(), ids.ctypes.data_as(_U32_PTR), ids.size, arr.ctypes.data_as(_F32_PTR),
            ):
                raise ValueError("Native DecoderEngine prefill failed")
        return out

    def generate(
        self,
        prompt_ids,
        max_new_tokens: int = 32,
        *,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> list[int]:
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        ids = _validate_u32_ids(prompt_ids, vocab_size=self.vocab_size, label="prompt_ids")
        if ids.size == 0:
            raise ValueError("prompt_ids must not be empty")
        eos = -1 if eos_token_id is None else _validate_token_id(eos_token_id, label="eos_token_id")
        if max_new_tokens < 1:
            return []
        out = np.empty(int(max_new_tokens), dtype=np.uint32)
        with self._lock:
            n = self.lib.shrf_engine_generate(
                self._live_handle(),
                ids.ctypes.data_as(_U32_PTR),
                ids.size,
                int(max_new_tokens),
                eos,
                float(temperature),
                int(top_k),
                out.ctypes.data_as(_U32_PTR),
            )
            if n == 0:
                raise RuntimeError("Native DecoderEngine generation failed")
        return out[:n].tolist()

    def set_seed(self, seed: int) -> None:
        if not self._has_set_seed:
            raise RuntimeError("Rebuild the native library for shrf_engine_set_seed support")
        with self._lock:
            if not self.lib.shrf_engine_set_seed(self._live_handle(), int(seed) & 0xFFFFFFFFFFFFFFFF):
                raise RuntimeError("Failed setting native DecoderEngine RNG seed")

    def set_route_salt(self, layer_idx: int, salt: int) -> None:
        if not self._has_route_salt:
            raise RuntimeError("Rebuild the native library for shrf_engine_set_route_salt support")
        with self._lock:
            if not self.lib.shrf_engine_set_route_salt(
                self._live_handle(), int(layer_idx), int(salt) & 0xFFFFFFFFFFFFFFFF,
            ):
                raise ValueError(f"Failed setting route_salt on layer {layer_idx}")

    @property
    def weight_bytes(self) -> int:
        if not self._has_weight_bytes:
            return 0
        with self._lock:
            return int(self.lib.shrf_engine_weight_bytes(self._live_handle()))

    def reset(self):
        with self._lock:
            self.lib.shrf_engine_reset(self._live_handle())

    def close(self):
        with self._lock:
            if self._handle is not None:
                self.lib.shrf_engine_free(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


_SIZE_PTR = ctypes.POINTER(ctypes.c_size_t)
_DTYPE_TO_TAG: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float64: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
    torch.int64: 4,
    torch.int32: 5,
    torch.int16: 6,
    torch.int8: 7,
    torch.uint8: 8,
    torch.bool: 9,
    torch.complex64: 10,
    torch.complex128: 11,
}
_TAG_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_TAG.items()}


def _tensor_to_raw(tensor: torch.Tensor) -> tuple[int, tuple[int, ...], bytes]:
    t = tensor.detach().cpu().contiguous()
    tag = _DTYPE_TO_TAG.get(t.dtype)
    if tag is None:
        raise TypeError(f"Unsupported episodic tensor dtype {t.dtype}")
    if t.numel() == 0:
        raw = b""
    elif t.is_complex():
        raw = torch.view_as_real(t).contiguous().view(torch.uint8).numpy().tobytes()
    else:
        raw = t.view(torch.uint8).numpy().tobytes()
    return tag, tuple(int(s) for s in t.shape), raw


def _raw_to_tensor(tag: int, shape: tuple[int, ...], raw: bytes) -> torch.Tensor:
    dtype = _TAG_TO_DTYPE[int(tag)]
    if not raw:
        return torch.empty(shape, dtype=dtype)
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if dtype == torch.complex64:
        return torch.view_as_complex(u8.view(torch.float32).reshape(*shape, 2)).clone()
    if dtype == torch.complex128:
        return torch.view_as_complex(u8.view(torch.float64).reshape(*shape, 2)).clone()
    return u8.view(dtype).reshape(shape).clone()


class _EpisodicStats(ctypes.Structure):
    _fields_ = [
        ("total_lookups", ctypes.c_uint64),
        ("total_probes", ctypes.c_uint64),
        ("total_inserts", ctypes.c_uint64),
        ("total_insert_probes", ctypes.c_uint64),
        ("max_probe_len", ctypes.c_uint64),
        ("table_capacity", ctypes.c_size_t),
        ("len", ctypes.c_size_t),
        ("revision_count", ctypes.c_size_t),
    ]


class _EpisodicWriteMeta(ctypes.Structure):
    _fields_ = [
        ("written_timestamp", ctypes.c_int64),
        ("written_version", ctypes.c_uint64),
        ("written_occurrence", ctypes.c_uint64),
        ("written_sequence", ctypes.c_uint64),
        ("did_evict", ctypes.c_uint8),
        ("did_prune", ctypes.c_uint8),
        ("evicted_insertion", ctypes.c_uint64),
        ("evicted_revisions", ctypes.c_size_t),
    ]


class _EpisodicRevMeta(ctypes.Structure):
    _fields_ = [
        ("timestamp", ctypes.c_int64),
        ("version", ctypes.c_uint64),
        ("occurrence", ctypes.c_uint64),
        ("sequence", ctypes.c_uint64),
        ("insertion", ctypes.c_uint64),
        ("entry_id", ctypes.c_size_t),
    ]


def _shape_arr(shape: tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(shape, dtype=np.uintp)


def _bytes_buf(data: bytes):
    if not data:
        return None, None
    arr = np.frombuffer(data, dtype=np.uint8)
    return arr, arr.ctypes.data_as(_U8_PTR)


class RustEpisodicTier:
    """Native Rust keyed SipHash-1-3 Robin-Hood episodic memory with AVX2+FMA SIMD recall."""

    def __init__(
        self,
        capacity: int = 1024,
        *,
        revisions_per_key: int | None = None,
        seed: tuple[int, int] | int | None = None,
        library_path=None,
    ):
        from numbers import Integral

        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if revisions_per_key is not None:
            if isinstance(revisions_per_key, bool) or not isinstance(revisions_per_key, Integral) or revisions_per_key < 1:
                raise ValueError("revisions_per_key must be positive")
            revisions_per_key = int(revisions_per_key)

        if library_path is None:
            library_path = _default_library_path()
        if not Path(library_path).is_file():
            raise FileNotFoundError(
                "Build the native library with cargo build --release --manifest-path rust/shrf-core/Cargo.toml"
            )
        self.library_path = Path(library_path).resolve()
        lib = self.lib = ctypes.CDLL(str(self.library_path))
        if not hasattr(lib, "shrf_episodic_abi_version") or lib.shrf_episodic_abi_version() != 1:
            raise RuntimeError("Rebuild the native library for shrf_episodic ABI v1")

        lib.shrf_episodic_create.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_bool,
        ]
        lib.shrf_episodic_create.restype = ctypes.c_void_p
        lib.shrf_episodic_destroy.argtypes = [ctypes.c_void_p]
        lib.shrf_episodic_destroy.restype = None
        lib.shrf_episodic_len.argtypes = [ctypes.c_void_p]
        lib.shrf_episodic_len.restype = ctypes.c_size_t
        lib.shrf_episodic_revision_count.argtypes = [ctypes.c_void_p]
        lib.shrf_episodic_revision_count.restype = ctypes.c_size_t
        lib.shrf_episodic_next_sequence.argtypes = [ctypes.c_void_p]
        lib.shrf_episodic_next_sequence.restype = ctypes.c_uint64
        lib.shrf_episodic_clear.argtypes = [ctypes.c_void_p]
        lib.shrf_episodic_clear.restype = ctypes.c_size_t
        lib.shrf_episodic_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EpisodicStats)]
        lib.shrf_episodic_stats.restype = ctypes.c_bool
        lib.shrf_episodic_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_int64,
            ctypes.c_bool, ctypes.c_uint64,
            ctypes.POINTER(_EpisodicWriteMeta),
        ]
        lib.shrf_episodic_write.restype = ctypes.c_bool
        lib.shrf_episodic_recall_exact.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_int64,
            _U8_PTR, _SIZE_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
            ctypes.POINTER(_EpisodicRevMeta),
        ]
        lib.shrf_episodic_recall_exact.restype = ctypes.c_int32
        lib.shrf_episodic_recall_approx.argtypes = [
            ctypes.c_void_p, _F32_PTR, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_float, ctypes.c_bool,
            _SIZE_PTR, _F32_PTR,
        ]
        lib.shrf_episodic_recall_approx.restype = ctypes.c_size_t
        lib.shrf_episodic_erase.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_int64,
        ]
        lib.shrf_episodic_erase.restype = ctypes.c_size_t
        lib.shrf_episodic_fifo_ids.argtypes = [ctypes.c_void_p, _SIZE_PTR, ctypes.c_size_t]
        lib.shrf_episodic_fifo_ids.restype = ctypes.c_size_t
        lib.shrf_episodic_get_entry_info.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            _U8_PTR, _SIZE_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U64_PTR, _U64_PTR, _SIZE_PTR,
        ]
        lib.shrf_episodic_get_entry_info.restype = ctypes.c_int32
        lib.shrf_episodic_get_entry_rev.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            _U8_PTR, _SIZE_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
            ctypes.POINTER(_EpisodicRevMeta),
        ]
        lib.shrf_episodic_get_entry_rev.restype = ctypes.c_int32
        lib.shrf_episodic_last_evicted_key.argtypes = [
            ctypes.c_void_p,
            _U8_PTR, _SIZE_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
        ]
        lib.shrf_episodic_last_evicted_key.restype = ctypes.c_int32
        lib.shrf_episodic_last_removed_rev.argtypes = [
            ctypes.c_void_p, ctypes.c_uint8, ctypes.c_size_t,
            _U8_PTR, _SIZE_PTR, ctypes.c_size_t, _SIZE_PTR,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
            ctypes.POINTER(_EpisodicRevMeta),
        ]
        lib.shrf_episodic_last_removed_rev.restype = ctypes.c_int32
        lib.shrf_episodic_restore_fact_begin.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ]
        lib.shrf_episodic_restore_fact_begin.restype = ctypes.c_size_t
        lib.shrf_episodic_restore_fact_rev.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint8, _SIZE_PTR, ctypes.c_size_t, _U8_PTR, ctypes.c_size_t,
            ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ]
        lib.shrf_episodic_restore_fact_rev.restype = ctypes.c_bool
        lib.shrf_episodic_set_next_sequence.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.shrf_episodic_set_next_sequence.restype = None
        self._has_all_f32_check = hasattr(lib, "shrf_episodic_all_keys_in_range_f32")
        if self._has_all_f32_check:
            lib.shrf_episodic_all_keys_in_range_f32.argtypes = [ctypes.c_void_p]
            lib.shrf_episodic_all_keys_in_range_f32.restype = ctypes.c_bool
        self._has_export_bank_f32 = hasattr(lib, "shrf_episodic_export_bank_f32")
        if self._has_export_bank_f32:
            lib.shrf_episodic_export_bank_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                _F32_PTR, _F32_PTR, ctypes.c_size_t, _SIZE_PTR,
            ]
            lib.shrf_episodic_export_bank_f32.restype = ctypes.c_int32
        self._has_batch_latest_f32 = hasattr(lib, "shrf_episodic_get_latest_f32_batch")
        if self._has_batch_latest_f32:
            lib.shrf_episodic_get_latest_f32_batch.argtypes = [
                ctypes.c_void_p, _SIZE_PTR, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t,
                _F32_PTR, _F32_PTR, ctypes.POINTER(_EpisodicRevMeta),
            ]
            lib.shrf_episodic_get_latest_f32_batch.restype = ctypes.c_int32

        self._lock = Lock()
        self.capacity = int(capacity)
        self.revisions_per_key = revisions_per_key
        if seed is None:
            use_os, k0, k1 = True, 0, 0
        elif isinstance(seed, tuple) and len(seed) == 2:
            use_os, k0, k1 = False, int(seed[0]) & 0xFFFFFFFFFFFFFFFF, int(seed[1]) & 0xFFFFFFFFFFFFFFFF
        else:
            s = int(seed) & 0xFFFFFFFFFFFFFFFF
            use_os, k0, k1 = False, s, (s ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._handle = lib.shrf_episodic_create(
            self.capacity, 0 if revisions_per_key is None else revisions_per_key, k0, k1, use_os,
        )
        if not self._handle:
            raise ValueError("Failed to allocate native EpisodicStore")
        self._has_non_f32_keys = False
        self._last_f32_val_dim: int | None = None

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native EpisodicStore is closed")
        return self._handle

    def __len__(self) -> int:
        with self._lock:
            return int(self.lib.shrf_episodic_len(self._live_handle()))

    @property
    def revision_count(self) -> int:
        with self._lock:
            return int(self.lib.shrf_episodic_revision_count(self._live_handle()))

    def probe_stats(self) -> dict[str, int | float]:
        st = _EpisodicStats()
        with self._lock:
            if not self.lib.shrf_episodic_stats(self._live_handle(), ctypes.byref(st)):
                raise RuntimeError("shrf_episodic_stats failed")
        lookups = int(st.total_lookups)
        probes = int(st.total_probes)
        return {
            "total_lookups": lookups,
            "total_probes": probes,
            "mean_probe_len": (probes / lookups) if lookups > 0 else 0.0,
            "total_inserts": int(st.total_inserts),
            "total_insert_probes": int(st.total_insert_probes),
            "max_probe_len": int(st.max_probe_len),
            "table_capacity": int(st.table_capacity),
            "len": int(st.len),
            "revision_count": int(st.revision_count),
        }

    def _read_entry_info_locked(self, entry_id: int) -> tuple[torch.Tensor, int, int, int]:
        h = self._live_handle()
        k_dtype = ctypes.c_uint8()
        k_ndim = ctypes.c_size_t()
        k_nbytes = ctypes.c_size_t()
        ins = ctypes.c_uint64()
        occ_cnt = ctypes.c_uint64()
        rev_cnt = ctypes.c_size_t()
        shape_buf = np.empty(4, dtype=np.uintp)
        bytes_buf = np.empty(256, dtype=np.uint8)
        rc = self.lib.shrf_episodic_get_entry_info(
            h, entry_id,
            ctypes.byref(k_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(k_ndim),
            bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(k_nbytes),
            ctypes.byref(ins), ctypes.byref(occ_cnt), ctypes.byref(rev_cnt),
        )
        if rc == -2:
            shape_buf = np.empty(max(1, k_ndim.value), dtype=np.uintp)
            bytes_buf = np.empty(max(1, k_nbytes.value), dtype=np.uint8)
            rc = self.lib.shrf_episodic_get_entry_info(
                h, entry_id,
                ctypes.byref(k_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(k_ndim),
                bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(k_nbytes),
                ctypes.byref(ins), ctypes.byref(occ_cnt), ctypes.byref(rev_cnt),
            )
        if rc != 1:
            raise RuntimeError(f"Failed reading native episodic entry {entry_id}")
        k_shape = tuple(int(shape_buf[i]) for i in range(k_ndim.value))
        k_raw = bytes(bytes_buf[: k_nbytes.value].tobytes())
        return _raw_to_tensor(k_dtype.value, k_shape, k_raw), int(ins.value), int(occ_cnt.value), int(rev_cnt.value)

    def _read_entry_rev_locked(self, entry_id: int, rev_idx: int, key_tensor: torch.Tensor):
        from .episodic import Episode

        h = self._live_handle()
        v_dtype = ctypes.c_uint8()
        v_ndim = ctypes.c_size_t()
        v_nbytes = ctypes.c_size_t()
        meta = _EpisodicRevMeta()
        shape_buf = np.empty(4, dtype=np.uintp)
        bytes_buf = np.empty(256, dtype=np.uint8)
        rc = self.lib.shrf_episodic_get_entry_rev(
            h, entry_id, rev_idx,
            ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
            bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
            ctypes.byref(meta),
        )
        if rc == -2:
            shape_buf = np.empty(max(1, v_ndim.value), dtype=np.uintp)
            bytes_buf = np.empty(max(1, v_nbytes.value), dtype=np.uint8)
            rc = self.lib.shrf_episodic_get_entry_rev(
                h, entry_id, rev_idx,
                ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
                bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
                ctypes.byref(meta),
            )
        if rc != 1:
            raise RuntimeError(f"Failed reading revision {rev_idx} of entry {entry_id}")
        v_shape = tuple(int(shape_buf[i]) for i in range(v_ndim.value))
        v_raw = bytes(bytes_buf[: v_nbytes.value].tobytes())
        val = _raw_to_tensor(v_dtype.value, v_shape, v_raw)
        return Episode(
            key_tensor.clone(), val,
            int(meta.timestamp), int(meta.version), int(meta.occurrence), int(meta.sequence),
        )

    def _read_removed_rev_locked(self, source: int, rev_idx: int, key_tensor: torch.Tensor):
        from .episodic import Episode

        h = self._live_handle()
        v_dtype = ctypes.c_uint8()
        v_ndim = ctypes.c_size_t()
        v_nbytes = ctypes.c_size_t()
        meta = _EpisodicRevMeta()
        shape_buf = np.empty(4, dtype=np.uintp)
        bytes_buf = np.empty(256, dtype=np.uint8)
        rc = self.lib.shrf_episodic_last_removed_rev(
            h, source, rev_idx,
            ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
            bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
            ctypes.byref(meta),
        )
        if rc == -2:
            shape_buf = np.empty(max(1, v_ndim.value), dtype=np.uintp)
            bytes_buf = np.empty(max(1, v_nbytes.value), dtype=np.uint8)
            rc = self.lib.shrf_episodic_last_removed_rev(
                h, source, rev_idx,
                ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
                bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
                ctypes.byref(meta),
            )
        if rc != 1:
            return None
        v_shape = tuple(int(shape_buf[i]) for i in range(v_ndim.value))
        v_raw = bytes(bytes_buf[: v_nbytes.value].tobytes())
        val = _raw_to_tensor(v_dtype.value, v_shape, v_raw)
        return Episode(
            key_tensor.clone(), val,
            int(meta.timestamp), int(meta.version), int(meta.occurrence), int(meta.sequence),
        )

    def _read_evicted_key_locked(self) -> torch.Tensor:
        h = self._live_handle()
        k_dtype = ctypes.c_uint8()
        k_ndim = ctypes.c_size_t()
        k_nbytes = ctypes.c_size_t()
        shape_buf = np.empty(4, dtype=np.uintp)
        bytes_buf = np.empty(256, dtype=np.uint8)
        rc = self.lib.shrf_episodic_last_evicted_key(
            h,
            ctypes.byref(k_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(k_ndim),
            bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(k_nbytes),
        )
        if rc == -2:
            shape_buf = np.empty(max(1, k_ndim.value), dtype=np.uintp)
            bytes_buf = np.empty(max(1, k_nbytes.value), dtype=np.uint8)
            rc = self.lib.shrf_episodic_last_evicted_key(
                h,
                ctypes.byref(k_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(k_ndim),
                bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(k_nbytes),
            )
        if rc != 1:
            raise RuntimeError("Failed reading last evicted key")
        k_shape = tuple(int(shape_buf[i]) for i in range(k_ndim.value))
        k_raw = bytes(bytes_buf[: k_nbytes.value].tobytes())
        return _raw_to_tensor(k_dtype.value, k_shape, k_raw)

    def _fifo_ids_locked(self) -> list[int]:
        h = self._live_handle()
        n = int(self.lib.shrf_episodic_len(h))
        if n == 0:
            return []
        buf = np.empty(n, dtype=np.uintp)
        got = int(self.lib.shrf_episodic_fifo_ids(h, buf.ctypes.data_as(_SIZE_PTR), n))
        return [int(buf[i]) for i in range(min(got, n))]

    def write(self, keys: torch.Tensor, values: torch.Tensor, *, timestamps=None, versions=None):
        from .episodic import Episode, EpisodicTier, Eviction, WriteResult, _cpu_vector

        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise TypeError("keys and values must be torch.Tensor instances")
        if keys.ndim == 1:
            if values.ndim != 1:
                raise ValueError("stream keys require a stream value vector")
            keys, values = keys.unsqueeze(0), values.unsqueeze(0)
        elif keys.ndim == 2:
            if values.ndim != 2 or values.shape[0] != keys.shape[0]:
                raise ValueError("batched keys and values must have equal batch dimensions")
        else:
            raise ValueError("keys must have shape [D] or [B,D]")
        batch = keys.shape[0]
        times = EpisodicTier._metadata(timestamps, batch, "timestamps")
        nums = EpisodicTier._metadata(versions, batch, "versions")
        for x in times:
            if x is not None:
                _validate_i64(x, "timestamps")
        for x in nums:
            if x is not None:
                if x < 0:
                    raise ValueError("versions must be non-negative")
                _validate_u64(x, "versions")
        key_rows = [_cpu_vector(k, "keys") for k in keys]
        value_rows = [_cpu_vector(v, "values") for v in values]
        encoded = [(_tensor_to_raw(k), _tensor_to_raw(v)) for k, v in zip(key_rows, value_rows, strict=True)]

        written, evicted, pruned = [], [], []
        with self._lock:
            h = self._live_handle()
            for k_t, v_t, ((k_tag, k_sh, k_raw), (v_tag, v_sh, v_raw)), ts, ver in zip(
                key_rows, value_rows, encoded, times, nums, strict=True,
            ):
                if k_tag != 0 or k_t.numel() == 0 or not bool(torch.isfinite(k_t).all()):
                    self._has_non_f32_keys = True
                else:
                    amax = float(k_t.abs().amax())
                    if amax >= 1e12 or (0.0 < amax < 1e-12):
                        self._has_non_f32_keys = True
                if v_tag == 0 and len(v_sh) == 1 and v_sh[0] > 0:
                    self._last_f32_val_dim = v_sh[0]
                ks_arr = _shape_arr(k_sh)
                vs_arr = _shape_arr(v_sh)
                _kb_keep, kb_ptr = _bytes_buf(k_raw)
                _vb_keep, vb_ptr = _bytes_buf(v_raw)
                wmeta = _EpisodicWriteMeta()
                ok = self.lib.shrf_episodic_write(
                    h,
                    k_tag, ks_arr.ctypes.data_as(_SIZE_PTR), ks_arr.size, kb_ptr, len(k_raw),
                    v_tag, vs_arr.ctypes.data_as(_SIZE_PTR), vs_arr.size, vb_ptr, len(v_raw),
                    ts is not None, 0 if ts is None else int(ts),
                    ver is not None, 0 if ver is None else int(ver),
                    ctypes.byref(wmeta),
                )
                if not ok:
                    raise RuntimeError("Native shrf_episodic_write failed")
                if wmeta.did_evict:
                    ev_key = self._read_evicted_key_locked()
                    ev_revs = tuple(
                        self._read_removed_rev_locked(0, ri, ev_key)
                        for ri in range(wmeta.evicted_revisions)
                    )
                    evicted.append(Eviction(ev_key.clone(), ev_revs, int(wmeta.evicted_insertion)))
                    if self._has_non_f32_keys and self._has_all_f32_check:
                        self._has_non_f32_keys = not bool(self.lib.shrf_episodic_all_keys_in_range_f32(h))
                if wmeta.did_prune:
                    pr = self._read_removed_rev_locked(1, 0, k_t)
                    if pr is not None:
                        pruned.append(pr)
                written.append(
                    Episode(
                        k_t.clone(), v_t.clone(),
                        int(wmeta.written_timestamp), int(wmeta.written_version),
                        int(wmeta.written_occurrence), int(wmeta.written_sequence),
                    )
                )
        return WriteResult(tuple(written), tuple(evicted), tuple(pruned))

    def query(self, key: torch.Tensor, *, occurrence: int = -1):
        from .episodic import Episode, EpisodicTier, _cpu_vector

        occurrence = EpisodicTier._occurrence(occurrence)
        vector = _cpu_vector(key, "key")
        k_tag, k_sh, k_raw = _tensor_to_raw(vector)
        ks_arr = _shape_arr(k_sh)
        _kb_keep, kb_ptr = _bytes_buf(k_raw)
        v_dtype = ctypes.c_uint8()
        v_ndim = ctypes.c_size_t()
        v_nbytes = ctypes.c_size_t()
        meta = _EpisodicRevMeta()
        shape_buf = np.empty(4, dtype=np.uintp)
        bytes_buf = np.empty(256, dtype=np.uint8)
        with self._lock:
            h = self._live_handle()
            rc = self.lib.shrf_episodic_recall_exact(
                h,
                k_tag, ks_arr.ctypes.data_as(_SIZE_PTR), ks_arr.size, kb_ptr, len(k_raw),
                int(occurrence),
                ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
                bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
                ctypes.byref(meta),
            )
            if rc == -2:
                shape_buf = np.empty(max(1, v_ndim.value), dtype=np.uintp)
                bytes_buf = np.empty(max(1, v_nbytes.value), dtype=np.uint8)
                rc = self.lib.shrf_episodic_recall_exact(
                    h,
                    k_tag, ks_arr.ctypes.data_as(_SIZE_PTR), ks_arr.size, kb_ptr, len(k_raw),
                    int(occurrence),
                    ctypes.byref(v_dtype), shape_buf.ctypes.data_as(_SIZE_PTR), shape_buf.size, ctypes.byref(v_ndim),
                    bytes_buf.ctypes.data_as(_U8_PTR), bytes_buf.size, ctypes.byref(v_nbytes),
                    ctypes.byref(meta),
                )
        if rc == 0:
            return None
        if rc != 1:
            raise RuntimeError("Native shrf_episodic_recall_exact failed")
        v_shape = tuple(int(shape_buf[i]) for i in range(v_ndim.value))
        v_raw = bytes(bytes_buf[: v_nbytes.value].tobytes())
        return Episode(
            vector.clone(), _raw_to_tensor(v_dtype.value, v_shape, v_raw),
            int(meta.timestamp), int(meta.version), int(meta.occurrence), int(meta.sequence),
        )

    def nearest(
        self,
        key: torch.Tensor,
        *,
        top_k: int = 1,
        tolerance: float | None = None,
        cosine: bool = False,
    ):
        from numbers import Integral, Real

        from .episodic import Episode, Match, _cpu_vector, _scaled_vector, _unit_vector

        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, Real)
            or tolerance < 0
            or not math.isfinite(tolerance)
        ):
            raise ValueError("tolerance must be finite and non-negative")
        query = _cpu_vector(key, "key")
        if query.is_complex() or not torch.isfinite(query).all():
            raise ValueError("nearest query must be finite and real")

        q_amax = float(query.abs().amax()) if query.numel() > 0 else 0.0
        can_query_simd = (
            query.dtype == torch.float32
            and query.numel() > 0
            and q_amax < 1e12
            and (q_amax == 0.0 or q_amax >= 1e-12)
        )
        if can_query_simd:
            with self._lock:
                h = self._live_handle()
                if self._has_non_f32_keys and self._has_all_f32_check:
                    self._has_non_f32_keys = not bool(self.lib.shrf_episodic_all_keys_in_range_f32(h))
                if not self._has_non_f32_keys:
                    q_np = np.ascontiguousarray(query.numpy(), dtype=np.float32)
                    out_ids = np.empty(int(top_k), dtype=np.uintp)
                    out_dists = np.empty(int(top_k), dtype=np.float32)
                    got = int(
                        self.lib.shrf_episodic_recall_approx(
                            h,
                            q_np.ctypes.data_as(_F32_PTR),
                            q_np.size,
                            int(top_k),
                            tolerance is not None,
                            0.0 if tolerance is None else float(tolerance),
                            bool(cosine),
                            out_ids.ctypes.data_as(_SIZE_PTR),
                            out_dists.ctypes.data_as(_F32_PTR),
                        )
                    )
                    if got == 0:
                        return ()
                    val_dim = self._last_f32_val_dim
                    if self._has_batch_latest_f32 and val_dim is not None and val_dim > 0:
                        k_batch = torch.empty((got, q_np.size), dtype=torch.float32)
                        v_batch = torch.empty((got, val_dim), dtype=torch.float32)
                        metas = (_EpisodicRevMeta * got)()
                        rc = self.lib.shrf_episodic_get_latest_f32_batch(
                            h,
                            out_ids.ctypes.data_as(_SIZE_PTR),
                            got,
                            q_np.size,
                            val_dim,
                            k_batch.numpy().ctypes.data_as(_F32_PTR),
                            v_batch.numpy().ctypes.data_as(_F32_PTR),
                            metas,
                        )
                        if rc == 1:
                            return tuple(
                                Match(
                                    Episode(
                                        k_batch[idx].clone(),
                                        v_batch[idx].clone(),
                                        int(metas[idx].timestamp),
                                        int(metas[idx].version),
                                        int(metas[idx].occurrence),
                                        int(metas[idx].sequence),
                                    ),
                                    float(out_dists[idx]),
                                )
                                for idx in range(got)
                            )
                    matches = []
                    for idx in range(got):
                        eid = int(out_ids[idx])
                        k_t, _, _, rev_cnt = self._read_entry_info_locked(eid)
                        ep = self._read_entry_rev_locked(eid, rev_cnt - 1, k_t)
                        matches.append(Match(ep, float(out_dists[idx])))
                    return tuple(matches)

        q64 = query.to(torch.float64)
        unit_q = _unit_vector(q64) if cosine else None
        ranked = []
        with self._lock:
            for eid in self._fifo_ids_locked():
                k_t, ins, _, rev_cnt = self._read_entry_info_locked(eid)
                if k_t.shape != q64.shape or k_t.is_complex() or not torch.isfinite(k_t).all():
                    continue
                cand = k_t.to(torch.float64)
                if cosine:
                    uc = _unit_vector(cand)
                    dist = (
                        1.0
                        if unit_q is None or uc is None
                        else float((1 - torch.dot(unit_q, uc)).clamp(0, 2))
                    )
                else:
                    diff, scale = _scaled_vector(q64 - cand)
                    dist = float(torch.linalg.vector_norm(diff)) * scale if math.isfinite(scale) else scale
                if tolerance is None or dist <= tolerance:
                    ep = self._read_entry_rev_locked(eid, rev_cnt - 1, k_t)
                    ranked.append((dist, ins, ep))
        ranked.sort(key=lambda row: (row[0], row[1]))
        return tuple(Match(ep, dist) for dist, _, ep in ranked[: int(top_k)])

    def export_bank(self, dim: int, val_dim: int, device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        with self._lock:
            h = self._live_handle()
            n = int(self.lib.shrf_episodic_len(h))
            if n == 0:
                return (
                    torch.empty((0, dim), device=device, dtype=dtype),
                    torch.empty((0, val_dim), device=device, dtype=dtype),
                )
            if dim > 0 and val_dim > 0 and self._has_export_bank_f32:
                k_buf = torch.empty((n, dim), dtype=torch.float32)
                v_buf = torch.empty((n, val_dim), dtype=torch.float32)
                written = ctypes.c_size_t(0)
                rc = self.lib.shrf_episodic_export_bank_f32(
                    h,
                    int(dim),
                    int(val_dim),
                    k_buf.numpy().ctypes.data_as(_F32_PTR),
                    v_buf.numpy().ctypes.data_as(_F32_PTR),
                    n,
                    ctypes.byref(written),
                )
                if rc == 1:
                    w = int(written.value)
                    if w == 0:
                        return (
                            torch.empty((0, dim), device=device, dtype=dtype),
                            torch.empty((0, val_dim), device=device, dtype=dtype),
                        )
                    return (
                        k_buf[:w].to(device=device, dtype=dtype),
                        v_buf[:w].to(device=device, dtype=dtype),
                    )
            ks, vs = [], []
            for eid in self._fifo_ids_locked():
                k_t, _, _, rev_cnt = self._read_entry_info_locked(eid)
                if k_t.shape == (dim,):
                    ep = self._read_entry_rev_locked(eid, rev_cnt - 1, k_t)
                    if ep.value.shape == (val_dim,):
                        ks.append(k_t)
                        vs.append(ep.value)
        if not ks:
            return (
                torch.empty((0, dim), device=device, dtype=dtype),
                torch.empty((0, val_dim), device=device, dtype=dtype),
            )
        return (
            torch.stack(ks, dim=0).to(device=device, dtype=dtype),
            torch.stack(vs, dim=0).to(device=device, dtype=dtype),
        )

    def time_range(self, start: int | None = None, end: int | None = None, *, key: torch.Tensor | None = None):
        from .episodic import _cpu_vector, _integer, _key_id

        if start is not None:
            start = _integer(start, "start")
        if end is not None:
            end = _integer(end, "end")
        if start is not None and end is not None and end < start:
            raise ValueError("end must not precede start")
        target_id = None if key is None else _key_id(_cpu_vector(key, "key"))
        episodes = []
        with self._lock:
            for eid in self._fifo_ids_locked():
                k_t, _, _, rev_cnt = self._read_entry_info_locked(eid)
                if target_id is not None and _key_id(k_t) != target_id:
                    continue
                for ri in range(rev_cnt):
                    ep = self._read_entry_rev_locked(eid, ri, k_t)
                    if (start is None or ep.timestamp >= start) and (end is None or ep.timestamp < end):
                        episodes.append(ep)
        episodes.sort(key=lambda x: (x.timestamp, x.sequence))
        return tuple(episodes)

    def erase(self, key: torch.Tensor, *, occurrence: int | None = None):
        from .episodic import EpisodicTier, _cpu_vector

        vector = _cpu_vector(key, "key")
        if occurrence is not None:
            occurrence = EpisodicTier._occurrence(occurrence)
        k_tag, k_sh, k_raw = _tensor_to_raw(vector)
        ks_arr = _shape_arr(k_sh)
        _kb_keep, kb_ptr = _bytes_buf(k_raw)
        with self._lock:
            h = self._live_handle()
            n_removed = int(
                self.lib.shrf_episodic_erase(
                    h,
                    k_tag, ks_arr.ctypes.data_as(_SIZE_PTR), ks_arr.size, kb_ptr, len(k_raw),
                    occurrence is not None, 0 if occurrence is None else int(occurrence),
                )
            )
            removed = [
                self._read_removed_rev_locked(2, ri, vector)
                for ri in range(n_removed)
            ]
            if n_removed > 0 and self._has_non_f32_keys and self._has_all_f32_check:
                self._has_non_f32_keys = not bool(self.lib.shrf_episodic_all_keys_in_range_f32(h))
        return tuple(r for r in removed if r is not None)

    def clear(self) -> int:
        with self._lock:
            self._has_non_f32_keys = False
            self._last_f32_val_dim = None
            return int(self.lib.shrf_episodic_clear(self._live_handle()))

    def snapshot(self) -> dict:
        facts = []
        with self._lock:
            next_seq = int(self.lib.shrf_episodic_next_sequence(self._live_handle()))
            for eid in self._fifo_ids_locked():
                k_t, ins, occ_cnt, rev_cnt = self._read_entry_info_locked(eid)
                revisions = []
                for ri in range(rev_cnt):
                    ep = self._read_entry_rev_locked(eid, ri, k_t)
                    revisions.append({
                        "value": ep.value.clone(),
                        "timestamp": ep.timestamp,
                        "version": ep.version,
                        "occurrence": ep.occurrence,
                        "sequence": ep.sequence,
                    })
                facts.append({
                    "key": k_t.clone(),
                    "insertion": ins,
                    "occurrence_count": occ_cnt,
                    "revisions": revisions,
                })
        return {
            "format": 1,
            "capacity": self.capacity,
            "revisions_per_key": self.revisions_per_key,
            "next_sequence": next_seq,
            "facts": facts,
        }

    @classmethod
    def restore(cls, snapshot, *, seed=None, library_path=None) -> "RustEpisodicTier":
        from collections.abc import Mapping

        from .episodic import _cpu_vector, _integer, _key_id

        if not isinstance(snapshot, Mapping) or snapshot.get("format") != 1:
            raise ValueError("unsupported episodic snapshot")
        if "capacity" not in snapshot or "next_sequence" not in snapshot or "facts" not in snapshot:
            raise ValueError("invalid episodic snapshot")
        tier = cls(
            snapshot["capacity"],
            revisions_per_key=snapshot.get("revisions_per_key"),
            seed=seed,
            library_path=library_path,
        )
        try:
            next_sequence = _validate_u64(_integer(snapshot["next_sequence"], "next_sequence"), "next_sequence")
            if not isinstance(snapshot["facts"], list):
                raise ValueError("invalid episodic snapshot")
            if len(snapshot["facts"]) > tier.capacity:
                raise ValueError("snapshot exceeds capacity")
            seen_keys = set()
            sequences = set()
            prev_insertion = -1
            with tier._lock:
                h = tier._live_handle()
                for raw_fact in snapshot["facts"]:
                    if not isinstance(raw_fact, Mapping):
                        raise ValueError("invalid episodic snapshot")
                    try:
                        raw_key = raw_fact["key"]
                        raw_revs = raw_fact["revisions"]
                        raw_ins = raw_fact["insertion"]
                        raw_occ_cnt = raw_fact["occurrence_count"]
                    except (KeyError, TypeError) as exc:
                        raise ValueError("invalid episodic snapshot") from exc
                    k_t = _cpu_vector(raw_key, "snapshot key")
                    kid = _key_id(k_t)
                    if kid in seen_keys or not isinstance(raw_revs, list):
                        raise ValueError("duplicate or malformed fact in snapshot")
                    seen_keys.add(kid)
                    insertion = _validate_u64(_integer(raw_ins, "insertion"), "insertion")
                    occurrence_count = _validate_u64(_integer(raw_occ_cnt, "occurrence_count"), "occurrence_count")
                    if insertion <= prev_insertion or insertion >= next_sequence:
                        raise ValueError("invalid insertion order in snapshot")
                    prev_insertion = insertion
                    if not raw_revs:
                        raise ValueError("snapshot facts must have revisions")
                    if tier.revisions_per_key is not None and len(raw_revs) > tier.revisions_per_key:
                        raise ValueError("snapshot exceeds revisions_per_key")
                    k_tag, k_sh, k_raw = _tensor_to_raw(k_t)
                    if k_tag != 0 or k_t.numel() == 0 or not bool(torch.isfinite(k_t).all()):
                        tier._has_non_f32_keys = True
                    else:
                        amax = float(k_t.abs().amax())
                        if amax >= 1e12 or (0.0 < amax < 1e-12):
                            tier._has_non_f32_keys = True
                    ks_arr = _shape_arr(k_sh)
                    _kb_keep, kb_ptr = _bytes_buf(k_raw)
                    prev_occ = 0
                    prev_seq = -1
                    entry_id = None
                    for raw in raw_revs:
                        if not isinstance(raw, Mapping):
                            raise ValueError("invalid episodic snapshot")
                        try:
                            raw_val = raw["value"]
                            raw_ts = raw["timestamp"]
                            raw_ver = raw["version"]
                            raw_occ = raw["occurrence"]
                            raw_seq = raw["sequence"]
                        except (KeyError, TypeError) as exc:
                            raise ValueError("invalid episodic snapshot") from exc
                        v_t = _cpu_vector(raw_val, "snapshot value")
                        timestamp = _validate_i64(_integer(raw_ts, "timestamp"), "timestamp")
                        version = _validate_u64(_integer(raw_ver, "version"), "version")
                        occurrence = _validate_u64(_integer(raw_occ, "occurrence"), "occurrence")
                        sequence = _validate_u64(_integer(raw_seq, "sequence"), "sequence")
                        if (
                            occurrence <= prev_occ
                            or occurrence > occurrence_count
                            or sequence < insertion
                            or sequence >= next_sequence
                            or sequence in sequences
                        ):
                            raise ValueError("invalid revision metadata in snapshot")
                        if prev_seq >= 0 and sequence <= prev_seq:
                            raise ValueError("non-monotonic revision order in snapshot")
                        prev_occ = occurrence
                        prev_seq = sequence
                        sequences.add(sequence)
                        v_tag, v_sh, v_raw = _tensor_to_raw(v_t)
                        if v_tag == 0 and len(v_sh) == 1 and v_sh[0] > 0:
                            tier._last_f32_val_dim = v_sh[0]
                        vs_arr = _shape_arr(v_sh)
                        _vb_keep, vb_ptr = _bytes_buf(v_raw)
                        if entry_id is None:
                            eid = int(
                                tier.lib.shrf_episodic_restore_fact_begin(
                                    h,
                                    k_tag, ks_arr.ctypes.data_as(_SIZE_PTR), ks_arr.size, kb_ptr, len(k_raw),
                                    insertion, occurrence_count,
                                    v_tag, vs_arr.ctypes.data_as(_SIZE_PTR), vs_arr.size, vb_ptr, len(v_raw),
                                    timestamp, version, occurrence, sequence,
                                )
                            )
                            if eid == ctypes.c_size_t(-1).value:
                                raise ValueError("Native episodic restore rejected fact")
                            entry_id = eid
                        else:
                            ok = tier.lib.shrf_episodic_restore_fact_rev(
                                h, entry_id,
                                v_tag, vs_arr.ctypes.data_as(_SIZE_PTR), vs_arr.size, vb_ptr, len(v_raw),
                                timestamp, version, occurrence, sequence,
                            )
                            if not ok:
                                raise ValueError("Native episodic restore rejected revision")
                tier.lib.shrf_episodic_set_next_sequence(h, next_sequence)
            return tier
        except Exception:
            tier.close()
            raise

    def close(self):
        with self._lock:
            if self._handle is not None:
                self.lib.shrf_episodic_destroy(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


class RustBpeTokenizer:
    """Native zero-dependency Rust ByteLevel BPE & byte-fallback tokenizer wrapper."""

    def __init__(self, tokenizer_json_path=None, *, library_path=None):
        if library_path is None:
            library_path = _default_library_path()
        if not Path(library_path).is_file():
            raise FileNotFoundError(
                "Build the native library with cargo build --release --manifest-path rust/shrf-core/Cargo.toml"
            )
        self.library_path = Path(library_path).resolve()
        lib = self.lib = ctypes.CDLL(str(self.library_path))
        if not hasattr(lib, "shrf_tokenizer_abi_version") or lib.shrf_tokenizer_abi_version() != 1:
            raise RuntimeError("Rebuild the native library for shrf_tokenizer ABI v1")

        lib.shrf_tokenizer_load.argtypes = [_U8_PTR, ctypes.c_size_t]
        lib.shrf_tokenizer_load.restype = ctypes.c_void_p
        lib.shrf_tokenizer_byte_fallback.argtypes = []
        lib.shrf_tokenizer_byte_fallback.restype = ctypes.c_void_p
        lib.shrf_tokenizer_free.argtypes = [ctypes.c_void_p]
        lib.shrf_tokenizer_free.restype = None
        lib.shrf_tokenizer_vocab_size.argtypes = [ctypes.c_void_p]
        lib.shrf_tokenizer_vocab_size.restype = ctypes.c_size_t
        lib.shrf_tokenizer_encode.argtypes = [
            ctypes.c_void_p, _U8_PTR, ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_bool,
            _U32_PTR, ctypes.c_size_t, _SIZE_PTR,
        ]
        lib.shrf_tokenizer_encode.restype = ctypes.c_int32
        lib.shrf_tokenizer_decode.argtypes = [
            ctypes.c_void_p, _U32_PTR, ctypes.c_size_t,
            ctypes.c_bool,
            _U8_PTR, ctypes.c_size_t, _SIZE_PTR,
        ]
        lib.shrf_tokenizer_decode.restype = ctypes.c_int32

        self._lock = Lock()
        if tokenizer_json_path is None:
            self._handle = lib.shrf_tokenizer_byte_fallback()
        else:
            p_bytes = str(Path(tokenizer_json_path)).encode("utf-8")
            arr = np.frombuffer(p_bytes, dtype=np.uint8)
            self._handle = lib.shrf_tokenizer_load(arr.ctypes.data_as(_U8_PTR), arr.size)
        if not self._handle:
            raise ValueError(f"Failed loading native BpeTokenizer from {tokenizer_json_path!r}")

    @classmethod
    def from_file(cls, tokenizer_json_path, *, library_path=None) -> "RustBpeTokenizer":
        return cls(tokenizer_json_path, library_path=library_path)

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native BpeTokenizer is closed")
        return self._handle

    @property
    def vocab_size(self) -> int:
        with self._lock:
            return int(self.lib.shrf_tokenizer_vocab_size(self._live_handle()))

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        arr = np.frombuffer(raw, dtype=np.uint8) if raw else None
        ptr = None if arr is None else arr.ctypes.data_as(_U8_PTR)
        cap = max(16, len(raw) + 4)
        out = np.empty(cap, dtype=np.uint32)
        out_len = ctypes.c_size_t()
        with self._lock:
            h = self._live_handle()
            rc = self.lib.shrf_tokenizer_encode(
                h, ptr, len(raw), bool(add_bos), bool(add_eos),
                out.ctypes.data_as(_U32_PTR), out.size, ctypes.byref(out_len),
            )
            if rc == -2:
                out = np.empty(max(1, out_len.value), dtype=np.uint32)
                rc = self.lib.shrf_tokenizer_encode(
                    h, ptr, len(raw), bool(add_bos), bool(add_eos),
                    out.ctypes.data_as(_U32_PTR), out.size, ctypes.byref(out_len),
                )
        if rc != 1:
            raise RuntimeError("Native shrf_tokenizer_encode failed")
        return out[: out_len.value].tolist()

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        arr = _validate_u32_ids(ids, label="ids")
        ptr = None if arr.size == 0 else arr.ctypes.data_as(_U32_PTR)
        cap = max(32, arr.size * 8 + 16)
        out = np.empty(cap, dtype=np.uint8)
        out_len = ctypes.c_size_t()
        with self._lock:
            h = self._live_handle()
            rc = self.lib.shrf_tokenizer_decode(
                h, ptr, arr.size, bool(skip_special_tokens),
                out.ctypes.data_as(_U8_PTR), out.size, ctypes.byref(out_len),
            )
            if rc == -2:
                out = np.empty(max(1, out_len.value), dtype=np.uint8)
                rc = self.lib.shrf_tokenizer_decode(
                    h, ptr, arr.size, bool(skip_special_tokens),
                    out.ctypes.data_as(_U8_PTR), out.size, ctypes.byref(out_len),
                )
        if rc != 1:
            raise RuntimeError("Native shrf_tokenizer_decode failed")
        return out[: out_len.value].tobytes().decode("utf-8", errors="replace")

    def close(self):
        with self._lock:
            if self._handle is not None:
                self.lib.shrf_tokenizer_free(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()
