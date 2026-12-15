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


def _f32_arr(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1))


def _ptr_f32(arr: np.ndarray | None):
    return None if arr is None or arr.size == 0 else arr.ctypes.data_as(_F32_PTR)


def _pack_omega_weights(layer) -> np.ndarray:
    c = layer.cfg
    pieces = [
        layer.sq.weight,
        layer.sk.weight,
        layer.sv.weight,
        layer.ak.weight,
        layer.aq_delta.weight,
        layer.av.weight,
        layer.s_alpha.weight,
        layer.s_alpha.bias,
        layer.s_beta.weight,
        layer.s_beta.bias,
        layer.a_route,
        layer.a_rbias,
        layer.a_beta.weight,
        layer.a_beta.bias,
    ]
    if c.surprise_gate:
        pieces.append(layer.a_surprise.weight)
    if c.use_output_gate:
        pieces.extend((layer.o_gate.weight, layer.o_gate.bias))
    if c.use_short_conv:
        pieces.extend((layer.short_conv.weight, layer.short_conv.bias))
    if c.use_output_norm:
        pieces.append(layer.o_norm)
    if c.assoc_decay:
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


def _omega_c_cfg(layer) -> _OmegaConfig:
    c = layer.cfg
    return _OmegaConfig(
        d_model=c.d_model,
        sem_heads=c.sem_heads,
        assoc_heads=c.assoc_heads,
        assoc_slots=c.assoc_slots,
        assoc_top_k=0 if c.assoc_top_k is None else int(c.assoc_top_k),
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
    if n == 0 or dim == 0:
        return torch.empty(n, dtype=torch.float32)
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
    """Native multi-threaded float32 CPU backend for SHRFDeltaLayer (Omega v1/v2)."""

    def __init__(self, layer, batch: int = 1, library_path=None):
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
        self._handle = lib.shrf_omega_new(_omega_c_cfg(layer), self.batch)
        if not self._handle:
            raise ValueError("Invalid native Omega configuration")
        weights = _pack_omega_weights(layer)
        if not lib.shrf_omega_set_weights(self._handle, weights.ctypes.data_as(_F32_PTR), weights.size):
            self.close()
            raise ValueError("Native Omega rejected layer weights")

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native Omega engine is closed")
        return self._handle

    def step(
        self,
        x: torch.Tensor,
        *,
        write_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.shape != (self.batch, self.d) or x.device.type != "cpu" or not x.is_floating_point():
            raise ValueError(f"Expected CPU float tensor of shape ({self.batch}, {self.d})")
        src = np.ascontiguousarray(x.detach().to(torch.float32).numpy())
        dst_t = torch.empty((self.batch, self.d), dtype=torch.float32)
        dst = dst_t.numpy()
        ww = None if write_weight is None else np.ascontiguousarray(write_weight.detach().to(torch.float32).numpy().reshape(-1))
        vm = None if valid_mask is None else np.ascontiguousarray(valid_mask.detach().to(torch.uint8).numpy().reshape(-1))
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
        return dst_t.to(x.dtype)

    def prefill(
        self,
        x: torch.Tensor,
        *,
        write_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != self.batch or x.shape[2] != self.d or x.device.type != "cpu":
            raise ValueError(f"Expected CPU tensor of shape ({self.batch}, T, {self.d})")
        t_len = x.shape[1]
        if t_len == 0:
            return torch.empty_like(x)
        src = np.ascontiguousarray(x.detach().to(torch.float32).numpy())
        dst_t = torch.empty(x.shape, dtype=torch.float32)
        dst = dst_t.numpy()
        ww = None if write_weight is None else np.ascontiguousarray(write_weight.detach().to(torch.float32).numpy())
        vm = None if valid_mask is None else np.ascontiguousarray(valid_mask.detach().to(torch.uint8).numpy())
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
        return dst_t.to(x.dtype)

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
        with self._lock:
            ok = self.lib.shrf_omega_export_state_v2(
                self._live_handle(),
                mem_np.ctypes.data_as(_F32_PTR),
                mem_np.size,
                prev_np.ctypes.data_as(_F32_PTR),
                prev_np.size,
                None if conv_np is None else conv_np.ctypes.data_as(_F32_PTR),
                0 if conv_np is None else conv_np.size,
                cnt_np.ctypes.data_as(_U64_PTR),
                cnt_np.size,
            )
            if not ok:
                raise RuntimeError("Native Omega export_state_v2 failed")
        return {
            "memory": mem,
            "previous_key": prev,
            "conv_state": conv,
            "count": torch.from_numpy(cnt_np.astype(np.int64, copy=True)),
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
        with self._lock:
            ok = self.lib.shrf_omega_import_state_v2(
                self._live_handle(),
                mem_np.ctypes.data_as(_F32_PTR),
                mem_np.size,
                prev_np.ctypes.data_as(_F32_PTR),
                prev_np.size,
                None if conv_np is None else conv_np.ctypes.data_as(_F32_PTR),
                0 if conv_np is None else conv_np.size,
                cnt_np.ctypes.data_as(_U64_PTR),
                cnt_np.size,
            )
            if not ok:
                raise ValueError("Native Omega import_state_v2 rejected state tensors")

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


class RustDecoderEngine:
    """Native multi-threaded FP32 / Q8_0 CPU DecoderEngine binding for SHRFForCausalLM / SHRFDecoder."""

    def __init__(self, model, *, quantize_q8: bool = False, library_path=None):
        decoder = getattr(model, "model", model)
        if getattr(decoder, "episodic_bridge", None) is not None:
            raise ValueError("Native DecoderEngine does not support episodic_bridge yet")
        if getattr(decoder, "modality", None) is not None or getattr(decoder, "vision", None) is not None:
            raise ValueError("Native DecoderEngine only supports text-only decoders")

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
            quantize_q8=int(bool(quantize_q8)),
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

            for blk in decoder.blocks:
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
                    if not lib.shrf_engine_add_omega_block(
                        self._handle, wrap, mlp, _omega_c_cfg(blk.mem), _ptr_f32(ow),
                    ):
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
        except Exception:
            self.close()
            raise

    def _live_handle(self):
        if self._handle is None:
            raise RuntimeError("Native DecoderEngine is closed")
        return self._handle

    def step(self, token_id: int) -> torch.Tensor:
        out = torch.empty(self.vocab_size, dtype=torch.float32)
        arr = out.numpy()
        with self._lock:
            if not self.lib.shrf_engine_step_token(
                self._live_handle(), int(token_id), arr.ctypes.data_as(_F32_PTR),
            ):
                raise ValueError(f"Native DecoderEngine step failed for token_id={token_id}")
        return out

    def prefill(self, token_ids) -> torch.Tensor:
        ids = np.ascontiguousarray(np.asarray(token_ids, dtype=np.uint32).reshape(-1))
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
        if max_new_tokens < 1:
            return []
        ids = np.ascontiguousarray(np.asarray(prompt_ids, dtype=np.uint32).reshape(-1))
        if ids.size == 0:
            raise ValueError("prompt_ids must not be empty")
        out = np.empty(int(max_new_tokens), dtype=np.uint32)
        eos = -1 if eos_token_id is None else int(eos_token_id)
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
