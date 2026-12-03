"""Optional fused CUDA kernel for exact channel-gated DeltaNet scan (forward + backward)."""
from __future__ import annotations

import glob
import os
import shutil
import warnings
from functools import lru_cache

import torch

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

namespace {

__device__ __forceinline__ float warp_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int MAX_R>
__global__ void delta_scan_fwd_kernel(
    const float* __restrict__ K,     // [BH, T, R]
    const float* __restrict__ V,     // [BH, T, Q]
    const float* __restrict__ Q,     // [BH, T, R]
    const float* __restrict__ A,     // [BH, T, R]
    const float* __restrict__ B,     // [BH, T]
    const float* __restrict__ S0,    // [BH, R, Q]
    float* __restrict__ Y,           // [BH, T, Q]
    float* __restrict__ S_out,       // [BH, R, Q]
    float* __restrict__ S_chk,       // [BH, n_chk, R, Q] or nullptr
    int T, int R, int Q_dim, int chk_stride, int n_chk
) {
    const int bh = blockIdx.x;
    const int j = threadIdx.x;
    const bool active = (j < Q_dim);

    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = smem + R;
    float* sa = smem + 2 * R;

    float s[MAX_R];
    if (active) {
        const float* s0_ptr = S0 + bh * R * Q_dim + j;
        for (int i = 0; i < R; ++i) {
            s[i] = s0_ptr[i * Q_dim];
        }
    }

    for (int t = 0; t < T; ++t) {
        if (S_chk != nullptr && (t % chk_stride) == 0 && active) {
            const int c = t / chk_stride;
            float* chk_ptr = S_chk + ((bh * n_chk + c) * R) * Q_dim + j;
            for (int i = 0; i < R; ++i) {
                chk_ptr[i * Q_dim] = s[i];
            }
        }

        const int base_r = (bh * T + t) * R;
        for (int i = j; i < R; i += blockDim.x) {
            sk[i] = K[base_r + i];
            sq[i] = Q[base_r + i];
            sa[i] = A[base_r + i];
        }
        __syncthreads();

        if (active) {
            const float beta = B[bh * T + t];
            const float v_val = V[(bh * T + t) * Q_dim + j];
            float pred = 0.0f;
            for (int i = 0; i < R; ++i) {
                const float d = s[i] * sa[i];
                s[i] = d;
                pred = fmaf(sk[i], d, pred);
            }
            const float w = beta * (v_val - pred);
            float out = 0.0f;
            for (int i = 0; i < R; ++i) {
                const float ns = fmaf(sk[i], w, s[i]);
                s[i] = ns;
                out = fmaf(sq[i], ns, out);
            }
            Y[(bh * T + t) * Q_dim + j] = out;
        }
        __syncthreads();
    }

    if (active) {
        float* sout_ptr = S_out + bh * R * Q_dim + j;
        for (int i = 0; i < R; ++i) {
            sout_ptr[i * Q_dim] = s[i];
        }
    }
}

template <int MAX_R, int CHK>
__global__ void delta_scan_bwd_kernel(
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Q,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ S_chk,
    const float* __restrict__ dY,
    const float* __restrict__ dS_out,
    float* __restrict__ dK,
    float* __restrict__ dV,
    float* __restrict__ dQ,
    float* __restrict__ dA,
    float* __restrict__ dB,
    float* __restrict__ dS0,
    int T, int R, int Q_dim, int n_chk
) {
    const int bh = blockIdx.x;
    const int j = threadIdx.x;
    const bool active = (j < Q_dim);
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    // Shared layout:
    // sk[R], sq[R], sa[R], red_k[num_warps * R], red_q[num_warps * R], red_a[num_warps * R], red_b[num_warps]
    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = sk + R;
    float* sa = sq + R;
    float* red_k = sa + R;
    float* red_q = red_k + num_warps * R;
    float* red_a = red_q + num_warps * R;
    float* red_b = red_a + num_warps * R;

    float ds[MAX_R];
    if (active) {
        const float* ds_ptr = dS_out + bh * R * Q_dim + j;
        for (int i = 0; i < R; ++i) {
            ds[i] = ds_ptr[i * Q_dim];
        }
    } else {
        for (int i = 0; i < MAX_R; ++i) {
            ds[i] = 0.0f;
        }
    }

    float s_hist[CHK][MAX_R];
    float p_hist[CHK];
    float w_hist[CHK];

    for (int c = n_chk - 1; c >= 0; --c) {
        const int t0 = c * CHK;
        const int clen = min(CHK, T - t0);

        float s[MAX_R];
        if (active) {
            const float* chk_ptr = S_chk + ((bh * n_chk + c) * R) * Q_dim + j;
            for (int i = 0; i < R; ++i) {
                s[i] = chk_ptr[i * Q_dim];
            }
        }

        // Forward replay within chunk [t0, t0 + clen)
        for (int step = 0; step < clen; ++step) {
            const int t = t0 + step;
            const int base_r = (bh * T + t) * R;
            for (int i = j; i < R; i += blockDim.x) {
                sk[i] = K[base_r + i];
                sa[i] = A[base_r + i];
            }
            __syncthreads();

            if (active) {
                const float beta = B[bh * T + t];
                const float v_val = V[(bh * T + t) * Q_dim + j];
                float pred = 0.0f;
                for (int i = 0; i < R; ++i) {
                    s_hist[step][i] = s[i];
                    const float d = s[i] * sa[i];
                    s[i] = d;
                    pred = fmaf(sk[i], d, pred);
                }
                const float w = beta * (v_val - pred);
                p_hist[step] = pred;
                w_hist[step] = w;
                for (int i = 0; i < R; ++i) {
                    s[i] = fmaf(sk[i], w, s[i]);
                }
            }
            __syncthreads();
        }

        // Reverse sweep within chunk
        for (int step = clen - 1; step >= 0; --step) {
            const int t = t0 + step;
            const int base_r = (bh * T + t) * R;
            for (int i = j; i < R; i += blockDim.x) {
                sk[i] = K[base_r + i];
                sq[i] = Q[base_r + i];
                sa[i] = A[base_r + i];
            }
            __syncthreads();

            const float beta = active ? B[bh * T + t] : 0.0f;
            const float v_val = active ? V[(bh * T + t) * Q_dim + j] : 0.0f;
            const float gy = active ? dY[(bh * T + t) * Q_dim + j] : 0.0f;
            const float pred_val = active ? p_hist[step] : 0.0f;
            const float w_val = active ? w_hist[step] : 0.0f;

            float dw = 0.0f;
            if (active) {
                for (int i = 0; i < R; ++i) {
                    ds[i] = fmaf(sq[i], gy, ds[i]);
                    dw = fmaf(sk[i], ds[i], dw);
                }
                dV[(bh * T + t) * Q_dim + j] = beta * dw;
            }
            const float db_local = active ? (v_val - pred_val) * dw : 0.0f;
            const float db_w = warp_sum(db_local);
            if (lane == 0) {
                red_b[warp] = db_w;
            }

            const float dp = active ? (-beta * dw) : 0.0f;
            for (int i = 0; i < R; ++i) {
                float dk_loc = 0.0f;
                float dq_loc = 0.0f;
                float da_loc = 0.0f;
                if (active) {
                    const float s_prev = s_hist[step][i];
                    const float a_val = sa[i];
                    const float d_val = s_prev * a_val;
                    const float s_next = fmaf(sk[i], w_val, d_val);
                    const float ds_cur = ds[i];
                    const float dd = fmaf(sk[i], dp, ds_cur);
                    dq_loc = s_next * gy;
                    dk_loc = fmaf(ds_cur, w_val, d_val * dp);
                    da_loc = s_prev * dd;
                    ds[i] = a_val * dd;
                }
                const float dk_w = warp_sum(dk_loc);
                const float dq_w = warp_sum(dq_loc);
                const float da_w = warp_sum(da_loc);
                if (lane == 0) {
                    red_k[warp * R + i] = dk_w;
                    red_q[warp * R + i] = dq_w;
                    red_a[warp * R + i] = da_w;
                }
            }
            __syncthreads();

            if (j == 0) {
                float tb = 0.0f;
                for (int w = 0; w < num_warps; ++w) tb += red_b[w];
                dB[bh * T + t] = tb;
            }
            for (int i = j; i < R; i += blockDim.x) {
                float tk = 0.0f, tq = 0.0f, ta = 0.0f;
                for (int w = 0; w < num_warps; ++w) {
                    tk += red_k[w * R + i];
                    tq += red_q[w * R + i];
                    ta += red_a[w * R + i];
                }
                dK[base_r + i] = tk;
                dQ[base_r + i] = tq;
                dA[base_r + i] = ta;
            }
            __syncthreads();
        }
    }

    if (active) {
        float* ds0_ptr = dS0 + bh * R * Q_dim + j;
        for (int i = 0; i < R; ++i) {
            ds0_ptr[i * Q_dim] = ds[i];
        }
    }
}

inline int pick_threads(int q_dim) {
    int t = 32;
    while (t < q_dim && t < 128) t <<= 1;
    return t;
}

}  // namespace

std::vector<torch::Tensor> delta_scan_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0,
    bool save_chk
) {
    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int chk_stride = (R <= 16) ? 8 : 4;
    const int n_chk = save_chk ? ((T + chk_stride - 1) / chk_stride) : 0;

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto S0_c = S0.contiguous().view({BH, R, Q_dim});

    auto Y = torch::empty({BH, T, Q_dim}, K.options());
    auto S_out = torch::empty({BH, R, Q_dim}, K.options());
    auto S_chk = save_chk ? torch::empty({BH, n_chk, R, Q_dim}, K.options())
                          : torch::empty({0}, K.options());

    const int threads = pick_threads(Q_dim);
    const size_t smem = 3 * R * sizeof(float);
    float* chk_ptr = save_chk ? S_chk.data_ptr<float>() : nullptr;

    if (R <= 16) {
        delta_scan_fwd_kernel<16><<<BH, threads, smem>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr,
            T, R, Q_dim, chk_stride, n_chk
        );
    } else {
        delta_scan_fwd_kernel<64><<<BH, threads, smem>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr,
            T, R, Q_dim, chk_stride, n_chk
        );
    }
    return {Y.view({batch, heads, T, Q_dim}), S_out.view({batch, heads, R, Q_dim}), S_chk};
}

std::vector<torch::Tensor> delta_scan_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_chk,
    torch::Tensor dY, torch::Tensor dS_out
) {
    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int chk_stride = (R <= 16) ? 8 : 4;
    const int n_chk = (T + chk_stride - 1) / chk_stride;

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto dY_c = dY.contiguous().view({BH, T, Q_dim});
    auto dS_c = dS_out.contiguous().view({BH, R, Q_dim});

    auto dK = torch::empty_like(K_c);
    auto dV = torch::empty_like(V_c);
    auto dQ = torch::empty_like(Q_c);
    auto dA = torch::empty_like(A_c);
    auto dB = torch::empty_like(B_c);
    auto dS0 = torch::empty({BH, R, Q_dim}, K.options());

    const int threads = pick_threads(Q_dim);
    const int num_warps = (threads + 31) >> 5;
    const size_t smem = (3 * R + 3 * num_warps * R + num_warps) * sizeof(float);

    if (R <= 16) {
        delta_scan_bwd_kernel<16, 8><<<BH, threads, smem>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk.data_ptr<float>(),
            dY_c.data_ptr<float>(), dS_c.data_ptr<float>(),
            dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
            dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
            T, R, Q_dim, n_chk
        );
    } else {
        delta_scan_bwd_kernel<64, 4><<<BH, threads, smem>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk.data_ptr<float>(),
            dY_c.data_ptr<float>(), dS_c.data_ptr<float>(),
            dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
            dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
            T, R, Q_dim, n_chk
        );
    }

    return {
        dK.view({batch, heads, T, R}),
        dV.view({batch, heads, T, Q_dim}),
        dQ.view({batch, heads, T, R}),
        dA.view({batch, heads, T, R}),
        dB.view({batch, heads, T}),
        dS0.view({batch, heads, R, Q_dim}),
    };
}
"""

_CPP_DECL = """
std::vector<torch::Tensor> delta_scan_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0,
    bool save_chk
);
std::vector<torch::Tensor> delta_scan_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_chk,
    torch::Tensor dY, torch::Tensor dS_out
);
"""


def _ensure_windows_compiler_path() -> bool:
    if os.name != "nt":
        return shutil.which("g++") is not None or shutil.which("clang++") is not None
    if shutil.which("cl") is not None:
        return True
    for pattern in (
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\*\VC\Tools\MSVC\*\bin\Hostx64\x64",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\*\VC\Tools\MSVC\*\bin\Hostx64\x64",
        r"C:\Program Files\Microsoft Visual Studio\2022\*\VC\Tools\MSVC\*\bin\Hostx64\x64",
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\BuildTools\VC\Tools\MSVC\*\bin\Hostx64\x64",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            os.environ["PATH"] = matches[-1] + os.pathsep + os.environ.get("PATH", "")
            return True
    return False


def _find_nvcc() -> bool:
    if shutil.which("nvcc") is not None:
        return True
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root and os.path.isfile(os.path.join(root, "bin", "nvcc.exe" if os.name == "nt" else "nvcc")):
            return True
    if os.name == "nt":
        matches = glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe")
        if matches:
            return True
    return False


@lru_cache(maxsize=1)
def get_delta_cuda_module():
    """Compile or load the cached CUDA DeltaNet extension when available; otherwise return None."""
    if os.environ.get("SHRF_DISABLE_CUDA_KERNELS", "").lower() in {"1", "true", "yes"}:
        return None
    if not torch.cuda.is_available():
        return None
    if not _find_nvcc():
        return None
    if not _ensure_windows_compiler_path():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        extra_cuda = ["-O3"]
        if os.name == "nt":
            extra_cuda.append("-allow-unsupported-compiler")
        return load_inline(
            name="shrf_delta_cuda_v1",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SOURCE],
            functions=["delta_scan_fwd", "delta_scan_bwd"],
            extra_cuda_cflags=extra_cuda,
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover - graceful fallback when toolchain unavailable
        warnings.warn(f"Falling back to PyTorch delta_scan (CUDA build failed: {exc})", RuntimeWarning, stacklevel=2)
        return None


class _CudaDeltaScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, q, alpha, beta, state):
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        need_grad = ctx.needs_input_grad
        save_chk = any(need_grad)
        y, s_out, s_chk = mod.delta_scan_fwd(k, v, q, alpha, beta, state, save_chk)
        if save_chk:
            ctx.save_for_backward(k, v, q, alpha, beta, s_chk)
            ctx.mod = mod
        return y, s_out

    @staticmethod
    def backward(ctx, grad_y, grad_s):
        k, v, q, alpha, beta, s_chk = ctx.saved_tensors
        dy = torch.zeros_like(v) if grad_y is None else grad_y
        ds = torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1])) if grad_s is None else grad_s
        dk, dv, dq, da, db, ds0 = ctx.mod.delta_scan_bwd(k, v, q, alpha, beta, s_chk, dy, ds)
        return dk, dv, dq, da, db, ds0


def cuda_delta_scan_available(k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None) -> bool:
    """Return True if shapes, dtype, and device qualify for the fused float32 CUDA kernel."""
    if not k.is_cuda or k.shape[-1] > 64 or v.shape[-1] > 128 or k.shape[2] <= 1:
        return False
    if k.dtype == torch.float64 or (state is not None and state.dtype == torch.float64):
        return False
    return get_delta_cuda_module() is not None


def cuda_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused CUDA forward/backward for float32 inputs [B, H, T, r/q]."""
    return _CudaDeltaScanFn.apply(k, v, q, alpha, beta, state)
