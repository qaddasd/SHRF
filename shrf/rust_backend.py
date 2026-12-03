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
_NATIVE = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}
_EPISODIC_LIB = None
_EPISODIC_LIB_LOCK = Lock()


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
