"""Fused CUDA kernels for channel-gated DeltaNet scan, Chunkwise WY, broadcast assoc, and T=1 decode."""
from __future__ import annotations

import glob
import os
import shutil
import warnings
from functools import lru_cache

import torch

_OUTER_CHK = 64
_WY_C = 32
_WY_SUPER_CHUNKS = 16  # 16 * 32 = 512 tokens per superchunk

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

namespace {

template <int WIDTH>
__device__ __forceinline__ float warp_sum(float val) {
    constexpr unsigned mask = (WIDTH == 16) ? 0x0000ffffu : 0xffffffffu;
    #pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

template <int WIDTH>
__device__ __forceinline__ void warp_sum2(float& a, float& b) {
    constexpr unsigned mask = (WIDTH == 16) ? 0x0000ffffu : 0xffffffffu;
    #pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(mask, a, offset);
        b += __shfl_down_sync(mask, b, offset);
    }
}

template <int WIDTH>
__device__ __forceinline__ void warp_sum3(float& a, float& b, float& c) {
    constexpr unsigned mask = (WIDTH == 16) ? 0x0000ffffu : 0xffffffffu;
    #pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(mask, a, offset);
        b += __shfl_down_sync(mask, b, offset);
        c += __shfl_down_sync(mask, c, offset);
    }
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

template <int MAX_R>
__global__ void delta_step_fwd_kernel(
    const float* __restrict__ K,     // [B, H, R]
    const float* __restrict__ V,     // [B, H, Q]
    const float* __restrict__ Q,     // [B, H, R]
    const float* __restrict__ A,     // [B, H, R]
    const float* __restrict__ B,     // [B, H]
    const float* S0,                 // [B, H, R, Q] (arbitrary BH stride; may alias S_out)
    float* __restrict__ Y,           // [B, H, Q]
    float* S_out,                    // [B, H, R, Q] (may alias S0 for inplace!)
    int H, int R, int Q_dim,
    int64_t s0_stride_b, int64_t s0_stride_h,
    int64_t so_stride_b, int64_t so_stride_h
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tx = threadIdx.x;
    const int j = blockIdx.y * blockDim.x + tx;
    const bool active = (j < Q_dim);

    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = smem + R;
    float* sa = smem + 2 * R;

    const int64_t base_r = static_cast<int64_t>(bh) * R;
    for (int i = tx; i < R; i += blockDim.x) {
        sk[i] = K[base_r + i];
        sq[i] = Q[base_r + i];
        sa[i] = A[base_r + i];
    }
    __syncthreads();

    if (!active) return;

    const float* s0_ptr = S0 + static_cast<int64_t>(b) * s0_stride_b + static_cast<int64_t>(h) * s0_stride_h + j;
    float* sout_ptr = S_out + static_cast<int64_t>(b) * so_stride_b + static_cast<int64_t>(h) * so_stride_h + j;
    const float beta = B[bh];
    const float v_val = V[static_cast<int64_t>(bh) * Q_dim + j];

    float d_arr[MAX_R];
    float pred = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        if (i < R) {
            const float d = s0_ptr[static_cast<int64_t>(i) * Q_dim] * sa[i];
            d_arr[i] = d;
            pred = fmaf(sk[i], d, pred);
        }
    }
    const float w = beta * (v_val - pred);
    float out = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        if (i < R) {
            const float ns = fmaf(sk[i], w, d_arr[i]);
            sout_ptr[static_cast<int64_t>(i) * Q_dim] = ns;
            out = fmaf(sq[i], ns, out);
        }
    }
    Y[static_cast<int64_t>(bh) * Q_dim + j] = out;
}

template <int MAX_R>
__global__ void delta_assoc_sparse_inplace_kernel(
    const float* __restrict__ K_w,      // [BH, R]
    const float* __restrict__ V,        // [BH, Q]
    const float* __restrict__ Q_in,     // [BH, R]
    const float* __restrict__ A_opt,    // [BH, R] or nullptr
    const int64_t* __restrict__ w_idx,  // [BH, k_top]
    const float* __restrict__ w_beta,   // [BH, k_top]
    const int64_t* __restrict__ r_idx,  // [BH, k_top]
    const float* __restrict__ r_probs,  // [BH, k_top]
    float* __restrict__ mem,            // [B, ah*J, R, Q] slice starting at H_s
    float* __restrict__ Y,              // [BH, Q]
    int ah, int J, int R, int Q_dim, int k_top, bool has_alpha,
    int64_t mem_stride_b, int64_t mem_stride_h
) {
    const int ba = blockIdx.x;
    const int b = ba / ah;
    const int a = ba - b * ah;
    const int tx = threadIdx.x;
    const int j = blockIdx.y * blockDim.x + tx;
    const bool active = (j < Q_dim);

    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = sk + R;
    float* sa = sq + R;
    float* sw_beta = sa + R;
    float* sr_probs = sw_beta + k_top;
    int* sw_idx = reinterpret_cast<int*>(sr_probs + k_top);
    int* sr_idx = sw_idx + k_top;

    const int64_t base_r = static_cast<int64_t>(ba) * R;
    for (int i = tx; i < R; i += blockDim.x) {
        sk[i] = K_w[base_r + i];
        sq[i] = Q_in[base_r + i];
        if (has_alpha) {
            sa[i] = A_opt[base_r + i];
        }
    }
    const int64_t base_k = static_cast<int64_t>(ba) * k_top;
    for (int m = tx; m < k_top; m += blockDim.x) {
        sw_beta[m] = w_beta[base_k + m];
        sr_probs[m] = r_probs[base_k + m];
        sw_idx[m] = static_cast<int>(w_idx[base_k + m]);
        sr_idx[m] = static_cast<int>(r_idx[base_k + m]);
    }
    __syncthreads();

    if (!active) return;

    float* base_mem = mem + static_cast<int64_t>(b) * mem_stride_b + (static_cast<int64_t>(a) * J) * mem_stride_h + j;
    if (has_alpha) {
        for (int slot = 0; slot < J; ++slot) {
            float* m_ptr = base_mem + static_cast<int64_t>(slot) * mem_stride_h;
            for (int i = 0; i < R; ++i) {
                m_ptr[static_cast<int64_t>(i) * Q_dim] *= sa[i];
            }
        }
    }

    const float v_val = V[static_cast<int64_t>(ba) * Q_dim + j];
    if constexpr (MAX_R <= 64) {
        float s_reg[MAX_R];
        for (int m = 0; m < k_top; ++m) {
            const int slot = sw_idx[m];
            const float beta = sw_beta[m];
            float* m_ptr = base_mem + static_cast<int64_t>(slot) * mem_stride_h;
            float pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                if (i < R) {
                    const float sv = m_ptr[static_cast<int64_t>(i) * Q_dim];
                    s_reg[i] = sv;
                    pred = fmaf(sk[i], sv, pred);
                }
            }
            const float delta = beta * (v_val - pred);
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                if (i < R) {
                    m_ptr[static_cast<int64_t>(i) * Q_dim] = fmaf(sk[i], delta, s_reg[i]);
                }
            }
        }
    } else {
        for (int m = 0; m < k_top; ++m) {
            const int slot = sw_idx[m];
            const float beta = sw_beta[m];
            float* m_ptr = base_mem + static_cast<int64_t>(slot) * mem_stride_h;
            float pred = 0.0f;
            for (int i = 0; i < R; ++i) {
                pred = fmaf(sk[i], m_ptr[static_cast<int64_t>(i) * Q_dim], pred);
            }
            const float delta = beta * (v_val - pred);
            for (int i = 0; i < R; ++i) {
                m_ptr[static_cast<int64_t>(i) * Q_dim] = fmaf(sk[i], delta, m_ptr[static_cast<int64_t>(i) * Q_dim]);
            }
        }
    }

    float y_acc = 0.0f;
    for (int m = 0; m < k_top; ++m) {
        const int slot = sr_idx[m];
        const float rp = sr_probs[m];
        const float* m_ptr = base_mem + static_cast<int64_t>(slot) * mem_stride_h;
        float yr = 0.0f;
        for (int i = 0; i < R; ++i) {
            yr = fmaf(sq[i], m_ptr[static_cast<int64_t>(i) * Q_dim], yr);
        }
        y_acc = fmaf(rp, yr, y_acc);
    }
    Y[static_cast<int64_t>(ba) * Q_dim + j] = y_acc;
}

template <int MAX_R, int OUTER>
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
    int T, int R, int Q_dim, int n_chk
) {
    const int bh = blockIdx.x;
    const int tx = threadIdx.x;
    const int j = blockIdx.y * blockDim.x + tx;
    const bool active = (j < Q_dim);

    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = smem + MAX_R;
    float* sa = smem + 2 * MAX_R;

    float s[MAX_R];
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        s[i] = 0.0f;
    }
    if (active) {
        const float* s0_ptr = S0 + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                s[i] = s0_ptr[static_cast<int64_t>(i) * Q_dim];
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        if (S_chk != nullptr && (t % OUTER) == 0 && active) {
            const int c = t / OUTER;
            float* chk_ptr = S_chk + ((static_cast<int64_t>(bh) * n_chk + c) * R) * Q_dim + j;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                if (i < R) {
                    chk_ptr[static_cast<int64_t>(i) * Q_dim] = s[i];
                }
            }
        }

        const int64_t base_r = (static_cast<int64_t>(bh) * T + t) * R;
        for (int i = tx; i < MAX_R; i += blockDim.x) {
            if (i < R) {
                sk[i] = K[base_r + i];
                sq[i] = Q[base_r + i];
                sa[i] = A[base_r + i];
            } else {
                sk[i] = 0.0f;
                sq[i] = 0.0f;
                sa[i] = 0.0f;
            }
        }
        __syncthreads();

        if (active) {
            const float beta = B[static_cast<int64_t>(bh) * T + t];
            const float v_val = V[(static_cast<int64_t>(bh) * T + t) * Q_dim + j];
            float pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                const float d = s[i] * sa[i];
                s[i] = d;
                pred = fmaf(sk[i], d, pred);
            }
            const float w = beta * (v_val - pred);
            float out = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                const float ns = fmaf(sk[i], w, s[i]);
                s[i] = ns;
                out = fmaf(sq[i], ns, out);
            }
            Y[(static_cast<int64_t>(bh) * T + t) * Q_dim + j] = out;
        }
        __syncthreads();
    }

    if (active) {
        float* sout_ptr = S_out + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                sout_ptr[static_cast<int64_t>(i) * Q_dim] = s[i];
            }
        }
    }
}

template <int MAX_R, int OUTER, int SUB, int BQ>
__global__ void delta_scan_bwd_kernel(
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Q,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ S_chk,
    const float* __restrict__ dY,
    const float* __restrict__ dS_out,
    float* __restrict__ S_sub,   // [gridDim.x * gridDim.y, max(1, OUTER/SUB - 1), R, BQ]
    float* __restrict__ dK,
    float* __restrict__ dV,
    float* __restrict__ dQ,
    float* __restrict__ dA,
    float* __restrict__ dB,
    float* __restrict__ dS0,
    int T, int R, int Q_dim, int n_chk
) {
    constexpr int NUM_WARPS = (BQ + 31) / 32;
    constexpr int WARP_WIDTH = (BQ < 32) ? BQ : 32;
    constexpr unsigned WARP_MASK = (BQ == 16) ? 0x0000ffffu : 0xffffffffu;
    constexpr int MAX_SUBS = OUTER / SUB;
    constexpr int SUB_SLOTS = (MAX_SUBS > 1) ? (MAX_SUBS - 1) : 1;
    const int bh = blockIdx.x;
    const int64_t cta_id = static_cast<int64_t>(bh) * gridDim.y + blockIdx.y;
    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int j = blockIdx.y * BQ + tx;
    const bool active = (j < Q_dim);
    const bool use_atomic = (gridDim.y > 1);

    extern __shared__ float smem[];
    float* sk = smem;
    float* sq = sk + MAX_R;
    float* sa = sq + MAX_R;
    float* warp_k = sa + MAX_R;
    float* warp_q = warp_k + NUM_WARPS * R;
    float* warp_a = warp_q + NUM_WARPS * R;
    float* warp_db = warp_a + NUM_WARPS * R;
    float* s_hist = warp_db + NUM_WARPS;

    float* my_sub = S_sub + cta_id * SUB_SLOTS * R * BQ + tx;

    float ds[MAX_R];
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        ds[i] = 0.0f;
    }
    if (active) {
        const float* ds_ptr = dS_out + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                ds[i] = ds_ptr[static_cast<int64_t>(i) * Q_dim];
            }
        }
    }

    float p_hist[SUB];
    float w_hist[SUB];

    for (int c = n_chk - 1; c >= 0; --c) {
        const int t0 = c * OUTER;
        const int clen = min(OUTER, T - t0);
        const int n_sub = (clen + SUB - 1) / SUB;

        float s[MAX_R];
        if constexpr (MAX_SUBS > 1) {
            if (n_sub > 1) {
                #pragma unroll
                for (int i = 0; i < MAX_R; ++i) {
                    s[i] = 0.0f;
                }
                if (active) {
                    const float* chk_ptr = S_chk + ((static_cast<int64_t>(bh) * n_chk + c) * R) * Q_dim + j;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        if (i < R) {
                            s[i] = chk_ptr[static_cast<int64_t>(i) * Q_dim];
                        }
                    }
                }
                const int pre_len = (n_sub - 1) * SUB;
                for (int step = 0; step < pre_len; ++step) {
                    const int t = t0 + step;
                    const int64_t base_r = (static_cast<int64_t>(bh) * T + t) * R;
                    for (int i = tx; i < MAX_R; i += BQ) {
                        if (i < R) {
                            sk[i] = K[base_r + i];
                            sa[i] = A[base_r + i];
                        } else {
                            sk[i] = 0.0f;
                            sa[i] = 0.0f;
                        }
                    }
                    __syncthreads();

                    if (active) {
                        const float beta = B[static_cast<int64_t>(bh) * T + t];
                        const float v_val = V[(static_cast<int64_t>(bh) * T + t) * Q_dim + j];
                        float pred = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < MAX_R; ++i) {
                            const float d = s[i] * sa[i];
                            s[i] = d;
                            pred = fmaf(sk[i], d, pred);
                        }
                        const float w = beta * (v_val - pred);
                        #pragma unroll
                        for (int i = 0; i < MAX_R; ++i) {
                            s[i] = fmaf(sk[i], w, s[i]);
                        }
                        if (((step + 1) % SUB) == 0) {
                            const int sub_slot = (step + 1) / SUB - 1;
                            float* sp = my_sub + static_cast<int64_t>(sub_slot) * R * BQ;
                            #pragma unroll
                            for (int i = 0; i < MAX_R; ++i) {
                                if (i < R) {
                                    sp[i * BQ] = s[i];
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int sub = n_sub - 1; sub >= 0; --sub) {
            const int sub_t0 = t0 + sub * SUB;
            const int sub_len = min(SUB, clen - sub * SUB);

            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                s[i] = 0.0f;
            }
            if (active) {
                if (sub > 0 && MAX_SUBS > 1) {
                    const float* sp = my_sub + static_cast<int64_t>(sub - 1) * R * BQ;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        if (i < R) {
                            s[i] = sp[i * BQ];
                        }
                    }
                } else {
                    const float* sp = S_chk + ((static_cast<int64_t>(bh) * n_chk + c) * R) * Q_dim + j;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        if (i < R) {
                            s[i] = sp[static_cast<int64_t>(i) * Q_dim];
                        }
                    }
                }
            }

            for (int u = 0; u < sub_len; ++u) {
                const int t = sub_t0 + u;
                const int64_t base_r = (static_cast<int64_t>(bh) * T + t) * R;
                for (int i = tx; i < MAX_R; i += BQ) {
                    if (i < R) {
                        sk[i] = K[base_r + i];
                        sa[i] = A[base_r + i];
                    } else {
                        sk[i] = 0.0f;
                        sa[i] = 0.0f;
                    }
                }
                __syncthreads();

                if (active) {
                    const float beta = B[static_cast<int64_t>(bh) * T + t];
                    const float v_val = V[(static_cast<int64_t>(bh) * T + t) * Q_dim + j];
                    float pred = 0.0f;
                    const int hist_off = u * R * BQ + tx;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        if (i < R) {
                            s_hist[hist_off + i * BQ] = s[i];
                        }
                        const float d = s[i] * sa[i];
                        s[i] = d;
                        pred = fmaf(sk[i], d, pred);
                    }
                    const float w = beta * (v_val - pred);
                    p_hist[u] = pred;
                    w_hist[u] = w;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        s[i] = fmaf(sk[i], w, s[i]);
                    }
                }
                __syncthreads();
            }

            for (int u = sub_len - 1; u >= 0; --u) {
                const int t = sub_t0 + u;
                const int64_t base_r = (static_cast<int64_t>(bh) * T + t) * R;
                for (int i = tx; i < MAX_R; i += BQ) {
                    if (i < R) {
                        sk[i] = K[base_r + i];
                        sq[i] = Q[base_r + i];
                        sa[i] = A[base_r + i];
                    } else {
                        sk[i] = 0.0f;
                        sq[i] = 0.0f;
                        sa[i] = 0.0f;
                    }
                }
                __syncthreads();

                const float beta = active ? B[static_cast<int64_t>(bh) * T + t] : 0.0f;
                const float v_val = active ? V[(static_cast<int64_t>(bh) * T + t) * Q_dim + j] : 0.0f;
                const float gy = active ? dY[(static_cast<int64_t>(bh) * T + t) * Q_dim + j] : 0.0f;
                const float pred_val = active ? p_hist[u] : 0.0f;
                const float w_val = active ? w_hist[u] : 0.0f;

                float dw = 0.0f;
                if (active) {
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        ds[i] = fmaf(sq[i], gy, ds[i]);
                        dw = fmaf(sk[i], ds[i], dw);
                    }
                    dV[(static_cast<int64_t>(bh) * T + t) * Q_dim + j] = beta * dw;
                }
                const float db_local = active ? (v_val - pred_val) * dw : 0.0f;
                const float db_w = warp_sum<WARP_WIDTH>(db_local);
                if (lane == 0) {
                    warp_db[warp] = db_w;
                }

                const float dp = active ? (-beta * dw) : 0.0f;
                const int hist_off = u * R * BQ + tx;
                #pragma unroll
                for (int i = 0; i < MAX_R; ++i) {
                    if (i < R) {
                        float dk_loc = 0.0f;
                        float dq_loc = 0.0f;
                        float da_loc = 0.0f;
                        if (active) {
                            const float s_prev = s_hist[hist_off + i * BQ];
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
                        warp_sum3<WARP_WIDTH>(dk_loc, dq_loc, da_loc);
                        if (lane == 0) {
                            warp_k[warp * R + i] = dk_loc;
                            warp_q[warp * R + i] = dq_loc;
                            warp_a[warp * R + i] = da_loc;
                        }
                    }
                }
                if constexpr (NUM_WARPS == 1) {
                    __syncwarp(WARP_MASK);
                } else {
                    __syncthreads();
                }

                float db_sum = 0.0f;
                if (tx == 0) {
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        db_sum += warp_db[w];
                    }
                }
                if (use_atomic) {
                    if (tx == 0) {
                        atomicAdd(&dB[static_cast<int64_t>(bh) * T + t], db_sum);
                    }
                    for (int i = tx; i < R; i += BQ) {
                        float dk_sum = 0.0f, dq_sum = 0.0f, da_sum = 0.0f;
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            dk_sum += warp_k[w * R + i];
                            dq_sum += warp_q[w * R + i];
                            da_sum += warp_a[w * R + i];
                        }
                        atomicAdd(&dK[base_r + i], dk_sum);
                        atomicAdd(&dQ[base_r + i], dq_sum);
                        atomicAdd(&dA[base_r + i], da_sum);
                    }
                } else {
                    if (tx == 0) {
                        dB[static_cast<int64_t>(bh) * T + t] = db_sum;
                    }
                    for (int i = tx; i < R; i += BQ) {
                        float dk_sum = 0.0f, dq_sum = 0.0f, da_sum = 0.0f;
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            dk_sum += warp_k[w * R + i];
                            dq_sum += warp_q[w * R + i];
                            da_sum += warp_a[w * R + i];
                        }
                        dK[base_r + i] = dk_sum;
                        dQ[base_r + i] = dq_sum;
                        dA[base_r + i] = da_sum;
                    }
                }
                if constexpr (NUM_WARPS > 1) {
                    __syncthreads();
                } else {
                    __syncwarp(WARP_MASK);
                }
            }
        }
    }

    if (active) {
        float* ds0_ptr = dS0 + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                ds0_ptr[static_cast<int64_t>(i) * Q_dim] = ds[i];
            }
        }
    }
}

// ============================================================================
// Chunkwise WY (C=32) Fused Stage-1 Forward, Broadcast T_inv Solver, & Stage-1 Backward
// ============================================================================

__global__ void wy_stage1_fwd_kernel(
    const float* __restrict__ K,        // [BH, T, R]
    const float* __restrict__ Q,        // [BH, T, R]
    const float* __restrict__ A,        // [BH, T, R]
    const float* __restrict__ B,        // [BH, T] or nullptr (shared-head mode)
    float* __restrict__ K_dec0,         // [BH * M, 32, R]
    float* __restrict__ Q_dec0,         // [BH * M, 32, R]
    float* __restrict__ K_end,          // [BH * M, 32, R]
    float* __restrict__ end_dec,        // [BH * M, R]
    float* __restrict__ QK_out,         // [BH * M, 32, 32]
    float* __restrict__ KK_out,         // [BH * M, 32, 32] or nullptr
    float* __restrict__ T_inv_out,      // [BH * M, 32, 32] or nullptr
    float* __restrict__ T_inv_B_out,    // [BH * M, 32, 32] or nullptr
    int T, int R, int t0, int M
) {
    constexpr int C = 32;
    const int chunk_id = blockIdx.x;
    const int bh = chunk_id / M;
    const int m = chunk_id - bh * M;
    const int t_base = t0 + m * C;
    const int clen = max(0, min(C, T - t_base));
    const int tx = threadIdx.x;
    const int warp = tx >> 5;
    const int lane = tx & 31;

    __shared__ float sK[C * 64];
    __shared__ float sQ[C * 64];
    __shared__ float sA[C * 64];
    __shared__ float sKK[C * C];
    __shared__ float sB[C];

    const int64_t seq_base = (static_cast<int64_t>(bh) * T + t_base) * R;
    float* qk_chunk = QK_out + static_cast<int64_t>(chunk_id) * C * C;

    if (tx < C) {
        sB[tx] = (B != nullptr && tx < clen) ? B[static_cast<int64_t>(bh) * T + t_base + tx] : 0.0f;
    }
    for (int idx = tx; idx < C * C; idx += blockDim.x) {
        const int i = idx >> 5;
        const int j = idx & 31;
        if (j > i) {
            sKK[idx] = 0.0f;
            qk_chunk[idx] = 0.0f;
        }
    }

    for (int r0 = 0; r0 < R; r0 += 64) {
        const int r_tile = min(64, R - r0);
        for (int idx = tx; idx < C * 64; idx += blockDim.x) {
            const int i = idx >> 6;
            const int rl = idx & 63;
            if (i < clen && rl < r_tile) {
                const int64_t off = seq_base + static_cast<int64_t>(i) * R + (r0 + rl);
                sK[idx] = K[off];
                sQ[idx] = Q[off];
                sA[idx] = A[off];
            } else {
                sK[idx] = 0.0f;
                sQ[idx] = 0.0f;
                sA[idx] = (rl < r_tile) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        // Compute K_dec0, Q_dec0, K_end, end_dec in parallel across rl = 0..r_tile-1
        if (tx < r_tile) {
            const int rl = tx;
            const int r = r0 + rl;
            const int64_t c_base = static_cast<int64_t>(chunk_id) * C * R + r;
            float p = 1.0f;
            for (int i = 0; i < C; ++i) {
                p *= sA[i * 64 + rl];
                K_dec0[c_base + i * R] = sK[i * 64 + rl] * p;
                Q_dec0[c_base + i * R] = sQ[i * 64 + rl] * p;
            }
            end_dec[static_cast<int64_t>(chunk_id) * R + r] = p;

            float pe = 1.0f;
            for (int i = C - 1; i >= 0; --i) {
                K_end[c_base + i * R] = sK[i * 64 + rl] * pe;
                pe *= sA[i * 64 + rl];
            }
        }

        // Accumulate lower-triangular sKK (i > j) and QK_out (i >= j) using 8 warps
        for (int j = warp; j < C; j += 8) {
            float v0 = sK[j * 64 + lane];
            float v1 = sK[j * 64 + lane + 32];
            float qk0 = sQ[j * 64 + lane] * v0 + sQ[j * 64 + lane + 32] * v1;
            qk0 = warp_sum<32>(qk0);
            if (lane == 0) {
                if (r0 == 0) {
                    sKK[j * C + j] = 0.0f;
                    qk_chunk[j * C + j] = qk0;
                } else {
                    qk_chunk[j * C + j] += qk0;
                }
            }
            for (int i = j + 1; i < C; ++i) {
                v0 *= sA[i * 64 + lane];
                v1 *= sA[i * 64 + lane + 32];
                float kk = sK[i * 64 + lane] * v0 + sK[i * 64 + lane + 32] * v1;
                float qk = sQ[i * 64 + lane] * v0 + sQ[i * 64 + lane + 32] * v1;
                warp_sum2<32>(kk, qk);
                if (lane == 0) {
                    if (r0 == 0) {
                        sKK[i * C + j] = kk;
                        qk_chunk[i * C + j] = qk;
                    } else {
                        sKK[i * C + j] += kk;
                        qk_chunk[i * C + j] += qk;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (KK_out != nullptr) {
        float* kk_chunk = KK_out + static_cast<int64_t>(chunk_id) * C * C;
        for (int idx = tx; idx < C * C; idx += blockDim.x) {
            kk_chunk[idx] = sKK[idx];
        }
    }

    // Solve T_inv = (I + diag(B) * KK)^{-1} in FP64 in warp 0 (condition number O(C^2) ~ 1660 at beta=2).
    if ((T_inv_out != nullptr || T_inv_B_out != nullptr) && tx < C) {
        const int j = tx;
        const double bj = static_cast<double>(sB[j]);
        double col[C];
        for (int i = 0; i < C; ++i) {
            double val;
            if (j > i) {
                val = 0.0;
            } else if (j == i) {
                val = 1.0;
            } else {
                const double bi = static_cast<double>(sB[i]);
                if (bi == 0.0) {
                    val = 0.0;
                } else {
                    double acc = 0.0;
                    for (int m_k = j; m_k < i; ++m_k) {
                        acc = fma(-bi * static_cast<double>(sKK[i * C + m_k]), col[m_k], acc);
                    }
                    val = acc;
                }
            }
            col[i] = val;
            const int64_t out_off = static_cast<int64_t>(chunk_id) * C * C + i * C + j;
            if (T_inv_out != nullptr) {
                T_inv_out[out_off] = static_cast<float>(val);
            }
            if (T_inv_B_out != nullptr) {
                T_inv_B_out[out_off] = static_cast<float>(val * bj);
            }
        }
    }
}

__global__ void wy_solve_tinv_broadcast_kernel(
    const float* __restrict__ KK_a,      // [BA * M, 32, 32]
    const float* __restrict__ W_beta,    // [BA, J, T]
    float* __restrict__ T_inv_out,       // [BA, M, J, 32, 32] or nullptr
    float* __restrict__ T_inv_B_out,     // [BA, M, J, 32, 32]
    int J, int T, int t0, int M
) {
    constexpr int C = 32;
    const int blk = blockIdx.x;  // indexes (ba * M + m) * J + j_slot
    const int j_slot = blk % J;
    const int ba_m = blk / J;
    const int ba = ba_m / M;
    const int m = ba_m - ba * M;
    const int t_base = t0 + m * C;
    const int clen = max(0, min(C, T - t_base));
    const int col = threadIdx.x;  // 0..31

    const float b_col_f = (col < clen)
        ? W_beta[(static_cast<int64_t>(ba) * J + j_slot) * T + t_base + col]
        : 0.0f;

    const unsigned active_mask = __ballot_sync(0xffffffffu, b_col_f != 0.0f);
    const int64_t base_out = static_cast<int64_t>(blk) * C * C;

    if (active_mask == 0u) {
        for (int i = 0; i < C; ++i) {
            if (T_inv_out != nullptr) {
                T_inv_out[base_out + i * C + col] = (i == col) ? 1.0f : 0.0f;
            }
            T_inv_B_out[base_out + i * C + col] = 0.0f;
        }
        return;
    }

    __shared__ float sB[C];
    __shared__ float sKK[C * C];
    sB[col] = b_col_f;
    const float* kk = KK_a + static_cast<int64_t>(ba_m) * C * C;
    for (int i = 0; i < C; ++i) {
        sKK[i * C + col] = kk[i * C + col];
    }
    __syncwarp(0xffffffffu);

    const double b_col = static_cast<double>(b_col_f);
    double tcol[C];
    for (int i = 0; i < C; ++i) {
        double val;
        if (col > i) {
            val = 0.0;
        } else if (col == i) {
            val = 1.0;
        } else {
            const double bi = static_cast<double>(sB[i]);
            if (bi == 0.0) {
                val = 0.0;
            } else {
                double acc = 0.0;
                const float* kk_row = sKK + i * C;
                for (int k_m = col; k_m < i; ++k_m) {
                    acc = fma(-bi * static_cast<double>(kk_row[k_m]), tcol[k_m], acc);
                }
                val = acc;
            }
        }
        tcol[i] = val;
        if (T_inv_out != nullptr) {
            T_inv_out[base_out + i * C + col] = static_cast<float>(val);
        }
        T_inv_B_out[base_out + i * C + col] = static_cast<float>(val * b_col);
    }
}

__global__ void wy_stage1_bwd_kernel(
    const float* __restrict__ K,        // [BH, T, R]
    const float* __restrict__ Q,        // [BH, T, R]
    const float* __restrict__ A,        // [BH, T, R]
    const float* __restrict__ dK_dec0,  // [BH * M, 32, R]
    const float* __restrict__ dQ_dec0,  // [BH * M, 32, R]
    const float* __restrict__ dK_end,   // [BH * M, 32, R]
    const float* __restrict__ dEnd_dec, // [BH * M, R]
    const float* __restrict__ dKK,      // [BH * M, 32, 32]
    const float* __restrict__ dQK,      // [BH * M, 32, 32]
    float* __restrict__ dK,             // [BH, T, R]
    float* __restrict__ dQ,             // [BH, T, R]
    float* __restrict__ dA,             // [BH, T, R]
    int T, int R, int t0, int M
) {
    // Packed 12 KiB shared memory (down from 40 KiB -> 4-5x higher SM CTA occupancy):
    // sMat[i*32+j] holds dQK[i,j] for i >= j, and sMat[j*32+i] holds dKK[i,j] for i > j.
    // Grid: (BM, (R + 31) / 32), Block: 32 (1 warp, 1 feature r per lane).
    constexpr int C = 32;
    const int chunk_id = blockIdx.x;
    const int r0 = blockIdx.y * 32;
    const int bh = chunk_id / M;
    const int m = chunk_id - bh * M;
    const int t_base = t0 + m * C;
    const int clen = max(0, min(C, T - t_base));
    const int tx = threadIdx.x;  // 0..31

    if (clen == 0) return;

    __shared__ float sMat[C * C];   // 4 KiB (packed dQK lower+diag & dKK strictly lower transposed)
    __shared__ float sK[C * 32];    // 4 KiB
    __shared__ float sA[C * 32];    // 4 KiB

    const int64_t mat_base = static_cast<int64_t>(chunk_id) * C * C;
    for (int idx = tx; idx < C * C; idx += 32) {
        const int row = idx >> 5;
        const int col = idx & 31;
        sMat[idx] = (row >= col)
            ? dQK[mat_base + idx]
            : dKK[mat_base + col * C + row];
    }
    __syncwarp(0xffffffffu);

    const int r = r0 + tx;
    if (r >= R) return;

    const int64_t seq_base = (static_cast<int64_t>(bh) * T + t_base) * R + r;
    const int64_t c_base = static_cast<int64_t>(chunk_id) * C * R + r;

    float q_col[C];
    float dq_col[C];
    float dk_col[C];
    float da_col[C];
    for (int i = 0; i < clen; ++i) {
        const int64_t off = seq_base + static_cast<int64_t>(i) * R;
        sK[i * 32 + tx] = K[off];
        sA[i * 32 + tx] = A[off];
        q_col[i] = Q[off];
        dq_col[i] = 0.0f;
        dk_col[i] = 0.0f;
        da_col[i] = 0.0f;
    }

    float p_arr[C];

    // 1. Backprop through KK (i > j) and QK (i >= j)
    for (int j = 0; j < clen; ++j) {
        float p = sK[j * 32 + tx];
        p_arr[j] = p;
        for (int i = j + 1; i < clen; ++i) {
            p *= sA[i * 32 + tx];
            p_arr[i] = p;
        }
        float dp = 0.0f;
        for (int i = clen - 1; i >= j; --i) {
            const float g_qk = sMat[i * C + j];
            const float pi = p_arr[i];
            dq_col[i] = fmaf(g_qk, pi, dq_col[i]);
            dp = fmaf(g_qk, q_col[i], dp);
            if (i > j) {
                const float g_kk = sMat[j * C + i];
                const float ai = sA[i * 32 + tx];
                dk_col[i] = fmaf(g_kk, pi, dk_col[i]);
                dp = fmaf(g_kk, sK[i * 32 + tx], dp);
                da_col[i] = fmaf(dp, p_arr[i - 1], da_col[i]);
                dp *= ai;
            }
        }
        dk_col[j] += dp;
    }

    // 2. Backprop through K_dec0, Q_dec0, end_dec
    {
        float d0 = 1.0f;
        for (int i = 0; i < clen; ++i) {
            d0 *= sA[i * 32 + tx];
            p_arr[i] = d0;
        }
        float dp = dEnd_dec[static_cast<int64_t>(chunk_id) * R + r];
        for (int i = clen - 1; i >= 0; --i) {
            const float g_kd = dK_dec0[c_base + i * R];
            const float g_qd = dQ_dec0[c_base + i * R];
            dk_col[i] = fmaf(g_kd, p_arr[i], dk_col[i]);
            dq_col[i] = fmaf(g_qd, p_arr[i], dq_col[i]);
            dp = fmaf(g_kd, sK[i * 32 + tx], dp);
            dp = fmaf(g_qd, q_col[i], dp);
            const float prev_d0 = (i > 0) ? p_arr[i - 1] : 1.0f;
            da_col[i] = fmaf(dp, prev_d0, da_col[i]);
            dp *= sA[i * 32 + tx];
        }
    }

    // 3. Backprop through K_end
    {
        float we = 1.0f;
        for (int i = clen - 1; i >= 0; --i) {
            p_arr[i] = we;
            if (i > 0) {
                we *= sA[i * 32 + tx];
            }
        }
        float dp = 0.0f;
        for (int i = 0; i < clen; ++i) {
            const float g_ke = dK_end[c_base + i * R];
            dk_col[i] = fmaf(g_ke, p_arr[i], dk_col[i]);
            dp = fmaf(g_ke, sK[i * 32 + tx], dp);
            if (i + 1 < clen) {
                da_col[i + 1] = fmaf(dp, p_arr[i + 1], da_col[i + 1]);
                dp *= sA[(i + 1) * 32 + tx];
            }
        }
    }

    for (int i = 0; i < clen; ++i) {
        const int64_t out_off = seq_base + static_cast<int64_t>(i) * R;
        dK[out_off] = dk_col[i];
        dQ[out_off] = dq_col[i];
        dA[out_off] = da_col[i];
    }
}

template <int MAX_R>
__global__ void wy_stage2_fwd_kernel(
    const float* __restrict__ U,          // [BH, M, 32, Q] (if J==1) or [BA, M, J, 32, Q] (if J>1)
    const float* __restrict__ W_mat,      // [BH, M, 32, R] (if J==1) or [BA, M, J, 32, R] (if J>1)
    const float* __restrict__ K_end,      // [BA, M, 32, R]
    const float* __restrict__ end_dec,    // [BA, M, R] or nullptr
    float* __restrict__ S_cur,            // [BH, R, Q] (in-place updated!)
    float* __restrict__ S_chunks,         // [BH, M, R, Q] (if J==1) or [BA, M, J, R, Q] (if J>1)
    float* __restrict__ W_all,            // [BH, M, 32, Q] (if J==1) or [BA, M, J, 32, Q] (if J>1)
    int J, int M, int R, int Q_dim, bool has_alpha, bool update_last_state
) {
    constexpr int C = 32;
    const int bh = blockIdx.x;
    const int ba = (J == 1) ? bh : (bh / J);
    const int j_slot = (J == 1) ? 0 : (bh - ba * J);
    const int tx = threadIdx.x;
    const int j = blockIdx.y * blockDim.x + tx;
    const bool active = (j < Q_dim);

    __shared__ float s_tile[8 * MAX_R];

    float s[MAX_R];
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        s[i] = 0.0f;
    }
    if (active) {
        const float* sp = S_cur + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                s[i] = sp[static_cast<int64_t>(i) * Q_dim];
            }
        }
    }

    const int64_t row_stride = static_cast<int64_t>(J) * Q_dim;
    const int64_t j_off = static_cast<int64_t>(j_slot) * Q_dim + j;
    for (int m = 0; m < M; ++m) {
        const int64_t bam = static_cast<int64_t>(ba) * M + m;
        const int64_t bhm = (J == 1) ? bam : (bam * J + j_slot);
        if (active) {
            float* scp = S_chunks + (bam * R) * row_stride + j_off;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                if (i < R) {
                    scp[static_cast<int64_t>(i) * row_stride] = s[i];
                }
            }
        }

        // Compute W_all[bam, c, j_slot, j] = U[bhm, c, j] - dot(W_mat[bhm, c, :], s[:])
        const float* wm_base = W_mat + bhm * C * R;
        const float* u_base = U + bhm * C * Q_dim + j;
        float* wa_base = W_all + (bam * C) * row_stride + j_off;
        for (int c0 = 0; c0 < C; c0 += 8) {
            for (int idx = tx; idx < 8 * MAX_R; idx += blockDim.x) {
                const int u = idx / MAX_R;
                const int r = idx - u * MAX_R;
                s_tile[idx] = (r < R) ? wm_base[static_cast<int64_t>(c0 + u) * R + r] : 0.0f;
            }
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float pred = 0.0f;
                    const float* row = s_tile + u * MAX_R;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        pred = fmaf(row[i], s[i], pred);
                    }
                    wa_base[static_cast<int64_t>(c0 + u) * row_stride] =
                        u_base[static_cast<int64_t>(c0 + u) * Q_dim] - pred;
                }
            }
            __syncthreads();
        }

        if (m + 1 < M || update_last_state) {
            if (active && has_alpha) {
                const float* ed_ptr = end_dec + bam * R;
                #pragma unroll
                for (int i = 0; i < MAX_R; ++i) {
                    if (i < R) {
                        s[i] *= ed_ptr[i];
                    }
                }
            }
            const float* ke_base = K_end + bam * C * R;
            for (int c0 = 0; c0 < C; c0 += 8) {
                for (int idx = tx; idx < 8 * MAX_R; idx += blockDim.x) {
                    const int u = idx / MAX_R;
                    const int r = idx - u * MAX_R;
                    s_tile[idx] = (r < R) ? ke_base[static_cast<int64_t>(c0 + u) * R + r] : 0.0f;
                }
                __syncthreads();
                if (active) {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float wv = wa_base[static_cast<int64_t>(c0 + u) * row_stride];
                        const float* row = s_tile + u * MAX_R;
                        #pragma unroll
                        for (int i = 0; i < MAX_R; ++i) {
                            s[i] = fmaf(row[i], wv, s[i]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (active && update_last_state) {
        float* sp = S_cur + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                sp[static_cast<int64_t>(i) * Q_dim] = s[i];
            }
        }
    }
}

template <int MAX_R>
__global__ void wy_stage2_bwd_kernel(
    const float* __restrict__ dW_y,       // [BH, M, 32, Q] (if J==1) or [BA, M, J, 32, Q] (if J>1)
    const float* __restrict__ dS_y,       // [BH, M, R, Q] (if J==1) or [BA, M, J, R, Q] (if J>1)
    const float* __restrict__ K_end,      // [BA, M, 32, R]
    const float* __restrict__ W_mat,      // [BH, M, 32, R] (if J==1) or [BA, M, J, 32, R] (if J>1)
    const float* __restrict__ end_dec,    // [BA, M, R] or nullptr
    float* __restrict__ dS_cur,           // [BH, R, Q] (in-place updated!)
    float* __restrict__ dS_chunks,        // [BH, M, R, Q] (if J==1) or [BA, M, J, R, Q] (if J>1)
    float* __restrict__ dW_all,           // [BH, M, 32, Q] (if J==1) or [BA, M, J, 32, Q] (if J>1)
    int J, int M, int R, int Q_dim, bool has_alpha
) {
    constexpr int C = 32;
    const int bh = blockIdx.x;
    const int ba = (J == 1) ? bh : (bh / J);
    const int j_slot = (J == 1) ? 0 : (bh - ba * J);
    const int tx = threadIdx.x;
    const int j = blockIdx.y * blockDim.x + tx;
    const bool active = (j < Q_dim);

    __shared__ float s_tile[8 * MAX_R];

    float ds[MAX_R];
    #pragma unroll
    for (int i = 0; i < MAX_R; ++i) {
        ds[i] = 0.0f;
    }
    if (active) {
        const float* dsp = dS_cur + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                ds[i] = dsp[static_cast<int64_t>(i) * Q_dim];
            }
        }
    }

    const int64_t row_stride = static_cast<int64_t>(J) * Q_dim;
    const int64_t j_off = static_cast<int64_t>(j_slot) * Q_dim + j;
    for (int m = M - 1; m >= 0; --m) {
        const int64_t bam = static_cast<int64_t>(ba) * M + m;
        const int64_t bhm = (J == 1) ? bam : (bam * J + j_slot);
        if (active) {
            float* dscp = dS_chunks + (bam * R) * row_stride + j_off;
            #pragma unroll
            for (int i = 0; i < MAX_R; ++i) {
                if (i < R) {
                    dscp[static_cast<int64_t>(i) * row_stride] = ds[i];
                }
            }
        }

        // dW_all[bhm, c, j] = dW_y[bam, c, j_slot, j] + dot(K_end[bam, c, :], ds[:])
        const float* ke_base = K_end + bam * C * R;
        const float* dwy_base = dW_y + (bam * C) * row_stride + j_off;
        float* dwa_base = dW_all + bhm * C * Q_dim + j;
        for (int c0 = 0; c0 < C; c0 += 8) {
            for (int idx = tx; idx < 8 * MAX_R; idx += blockDim.x) {
                const int u = idx / MAX_R;
                const int r = idx - u * MAX_R;
                s_tile[idx] = (r < R) ? ke_base[static_cast<int64_t>(c0 + u) * R + r] : 0.0f;
            }
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float dot = 0.0f;
                    const float* row = s_tile + u * MAX_R;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        dot = fmaf(row[i], ds[i], dot);
                    }
                    dwa_base[static_cast<int64_t>(c0 + u) * Q_dim] =
                        dwy_base[static_cast<int64_t>(c0 + u) * row_stride] + dot;
                }
            }
            __syncthreads();
        }

        // ds[:] = ds[:] * end_dec + dS_y - sum_c W_mat[c, :] * dW_all[c, j]
        if (active) {
            const float* dsy_ptr = dS_y + (bam * R) * row_stride + j_off;
            if (has_alpha) {
                const float* ed_ptr = end_dec + bam * R;
                #pragma unroll
                for (int i = 0; i < MAX_R; ++i) {
                    if (i < R) {
                        ds[i] = fmaf(ds[i], ed_ptr[i], dsy_ptr[static_cast<int64_t>(i) * row_stride]);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < MAX_R; ++i) {
                    if (i < R) {
                        ds[i] += dsy_ptr[static_cast<int64_t>(i) * row_stride];
                    }
                }
            }
        }

        const float* wm_base = W_mat + bhm * C * R;
        for (int c0 = 0; c0 < C; c0 += 8) {
            for (int idx = tx; idx < 8 * MAX_R; idx += blockDim.x) {
                const int u = idx / MAX_R;
                const int r = idx - u * MAX_R;
                s_tile[idx] = (r < R) ? wm_base[static_cast<int64_t>(c0 + u) * R + r] : 0.0f;
            }
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float dwv = dwa_base[static_cast<int64_t>(c0 + u) * Q_dim];
                    const float* row = s_tile + u * MAX_R;
                    #pragma unroll
                    for (int i = 0; i < MAX_R; ++i) {
                        ds[i] = fmaf(-row[i], dwv, ds[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        float* dsp = dS_cur + static_cast<int64_t>(bh) * R * Q_dim + j;
        #pragma unroll
        for (int i = 0; i < MAX_R; ++i) {
            if (i < R) {
                dsp[static_cast<int64_t>(i) * Q_dim] = ds[i];
            }
        }
    }
}

void launch_wy_stage2_fwd(
    const torch::Tensor& U, const torch::Tensor& W_mat, const torch::Tensor& K_end,
    const float* end_dec_ptr, torch::Tensor& S_cur, torch::Tensor& S_chunks, torch::Tensor& W_all,
    int BH, int J, int M, int R, int Q_dim, bool has_alpha, bool update_last_state, cudaStream_t stream
) {
    const int threads = (Q_dim <= 32) ? 32 : 64;
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    if (R <= 16) {
        wy_stage2_fwd_kernel<16><<<grid, threads, 0, stream>>>(
            U.data_ptr<float>(), W_mat.data_ptr<float>(), K_end.data_ptr<float>(), end_dec_ptr,
            S_cur.data_ptr<float>(), S_chunks.data_ptr<float>(), W_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha, update_last_state
        );
    } else if (R <= 32) {
        wy_stage2_fwd_kernel<32><<<grid, threads, 0, stream>>>(
            U.data_ptr<float>(), W_mat.data_ptr<float>(), K_end.data_ptr<float>(), end_dec_ptr,
            S_cur.data_ptr<float>(), S_chunks.data_ptr<float>(), W_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha, update_last_state
        );
    } else if (R <= 64) {
        wy_stage2_fwd_kernel<64><<<grid, threads, 0, stream>>>(
            U.data_ptr<float>(), W_mat.data_ptr<float>(), K_end.data_ptr<float>(), end_dec_ptr,
            S_cur.data_ptr<float>(), S_chunks.data_ptr<float>(), W_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha, update_last_state
        );
    } else {
        TORCH_CHECK(R <= 128, "wy_stage2_fwd supports R <= 128");
        wy_stage2_fwd_kernel<128><<<grid, threads, 0, stream>>>(
            U.data_ptr<float>(), W_mat.data_ptr<float>(), K_end.data_ptr<float>(), end_dec_ptr,
            S_cur.data_ptr<float>(), S_chunks.data_ptr<float>(), W_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha, update_last_state
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_wy_stage2_bwd(
    const torch::Tensor& dW_y, const torch::Tensor& dS_y, const torch::Tensor& K_end,
    const torch::Tensor& W_mat, const float* end_dec_ptr, torch::Tensor& dS_cur,
    torch::Tensor& dS_chunks, torch::Tensor& dW_all,
    int BH, int J, int M, int R, int Q_dim, bool has_alpha, cudaStream_t stream
) {
    const int threads = (Q_dim <= 32) ? 32 : 64;
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    if (R <= 16) {
        wy_stage2_bwd_kernel<16><<<grid, threads, 0, stream>>>(
            dW_y.data_ptr<float>(), dS_y.data_ptr<float>(), K_end.data_ptr<float>(),
            W_mat.data_ptr<float>(), end_dec_ptr, dS_cur.data_ptr<float>(),
            dS_chunks.data_ptr<float>(), dW_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha
        );
    } else if (R <= 32) {
        wy_stage2_bwd_kernel<32><<<grid, threads, 0, stream>>>(
            dW_y.data_ptr<float>(), dS_y.data_ptr<float>(), K_end.data_ptr<float>(),
            W_mat.data_ptr<float>(), end_dec_ptr, dS_cur.data_ptr<float>(),
            dS_chunks.data_ptr<float>(), dW_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha
        );
    } else if (R <= 64) {
        wy_stage2_bwd_kernel<64><<<grid, threads, 0, stream>>>(
            dW_y.data_ptr<float>(), dS_y.data_ptr<float>(), K_end.data_ptr<float>(),
            W_mat.data_ptr<float>(), end_dec_ptr, dS_cur.data_ptr<float>(),
            dS_chunks.data_ptr<float>(), dW_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha
        );
    } else {
        TORCH_CHECK(R <= 128, "wy_stage2_bwd supports R <= 128");
        wy_stage2_bwd_kernel<128><<<grid, threads, 0, stream>>>(
            dW_y.data_ptr<float>(), dS_y.data_ptr<float>(), K_end.data_ptr<float>(),
            W_mat.data_ptr<float>(), end_dec_ptr, dS_cur.data_ptr<float>(),
            dS_chunks.data_ptr<float>(), dW_all.data_ptr<float>(),
            J, M, R, Q_dim, has_alpha
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Fused T=1 Decode Prep & Post Kernels (Eliminate ~50 tiny launches/layer)
// ============================================================================

template <typename scalar_t>
__global__ void delta_t1_prep_kernel(
    const scalar_t* __restrict__ proj,      // [B, proj_dim]
    scalar_t* __restrict__ conv_state,      // [B, 2*H_s*R, k_sz - 1] or nullptr
    const scalar_t* __restrict__ conv_w,    // [2*H_s*R, k_sz] or nullptr
    const scalar_t* __restrict__ conv_b,    // [2*H_s*R] or nullptr
    const float* __restrict__ inv_freq,     // [R/2] or nullptr
    const int64_t* __restrict__ count,      // [B]
    float* __restrict__ sq_out,             // [B, H_s, R]
    float* __restrict__ sk_out,             // [B, H_s, R]
    float* __restrict__ sv_out,             // [B, H_s, Q]
    float* __restrict__ sa_out,             // [B, H_s, R]
    float* __restrict__ sb_out,             // [B, H_s]
    float* __restrict__ ak_out,             // [B, ah, R]
    float* __restrict__ aq_out,             // [B, ah, R]
    float* __restrict__ av_out,             // [B, ah, Q]
    float* __restrict__ ab_out,             // [B, ah]
    float* __restrict__ aa_out,             // [B, ah, R] or nullptr
    int proj_dim, int H_s, int ah, int R, int Q_dim, int k_sz,
    float beta_scale, bool has_rope, bool has_a_alpha
) {
    const int b = blockIdx.x;
    const int unit = blockIdx.y;  // 0..H_s-1 = semantic heads, H_s..H_s+ah-1 = assoc heads
    const int tx = threadIdx.x;   // blockDim.x = 64 (or 128 if Q_dim > 64)
    const int lane = tx & 31;
    const int warp = tx >> 5;

    const scalar_t* p_row = proj + static_cast<int64_t>(b) * proj_dim;
    const int sq_off = 0;
    const int sk_off = H_s * R;
    const int sv_off = 2 * H_s * R;
    const int ak_off = sv_off + H_s * Q_dim;
    const int aqd_off = ak_off + ah * R;
    const int av_off = aqd_off + ah * R;
    const int sa_off = av_off + ah * Q_dim;
    const int sb_off = sa_off + H_s * R;
    const int ab_off = sb_off + H_s;
    const int aa_off = ab_off + ah;

    __shared__ float buf0[128];
    __shared__ float buf1[128];
    __shared__ float warp_red0[4];
    __shared__ float warp_red1[4];

    if (unit < H_s) {
        const int h = unit;
        const int conv_dim = 2 * H_s * R;
        const int hist_len = k_sz - 1;

        // 1. Load sq and sk (with optional short_conv + in-place shift + SiLU)
        float q_val = 0.0f;
        float k_val = 0.0f;
        if (tx < R) {
            const int ch_q = h * R + tx;
            const int ch_k = H_s * R + h * R + tx;
            const float raw_q = static_cast<float>(p_row[sq_off + ch_q]);
            const float raw_k = static_cast<float>(p_row[sk_off + ch_k - H_s * R]);
            if (k_sz > 0) {
                const float bq = (conv_b != nullptr) ? static_cast<float>(conv_b[ch_q]) : 0.0f;
                const float bk = (conv_b != nullptr) ? static_cast<float>(conv_b[ch_k]) : 0.0f;
                float yq = raw_q * static_cast<float>(conv_w[ch_q * k_sz + (k_sz - 1)]) + bq;
                float yk = raw_k * static_cast<float>(conv_w[ch_k * k_sz + (k_sz - 1)]) + bk;
                if (hist_len > 0) {
                    scalar_t* cs_q = conv_state + (static_cast<int64_t>(b) * conv_dim + ch_q) * hist_len;
                    scalar_t* cs_k = conv_state + (static_cast<int64_t>(b) * conv_dim + ch_k) * hist_len;
                    for (int t = 0; t < hist_len; ++t) {
                        yq = fmaf(static_cast<float>(cs_q[t]), static_cast<float>(conv_w[ch_q * k_sz + t]), yq);
                        yk = fmaf(static_cast<float>(cs_k[t]), static_cast<float>(conv_w[ch_k * k_sz + t]), yk);
                    }
                    for (int t = 0; t + 1 < hist_len; ++t) {
                        cs_q[t] = cs_q[t + 1];
                        cs_k[t] = cs_k[t + 1];
                    }
                    cs_q[hist_len - 1] = p_row[sq_off + ch_q];
                    cs_k[hist_len - 1] = p_row[sk_off + h * R + tx];
                }
                q_val = siluf_fast(yq);
                k_val = siluf_fast(yk);
            } else {
                q_val = raw_q;
                k_val = raw_k;
            }
            buf0[tx] = q_val;
            buf1[tx] = k_val;
        }

        // 2. L2 normalize sq & sk (matching F.normalize eps=1e-6)
        float q_sq = (tx < R) ? (q_val * q_val) : 0.0f;
        float k_sq = (tx < R) ? (k_val * k_val) : 0.0f;
        warp_sum2<32>(q_sq, k_sq);
        if (lane == 0) {
            warp_red0[warp] = q_sq;
            warp_red1[warp] = k_sq;
        }
        __syncthreads();
        const int nwarps = blockDim.x >> 5;
        float tot_q = 0.0f, tot_k = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            tot_q += warp_red0[w];
            tot_k += warp_red1[w];
        }
        const float inv_nq = 1.0f / fmaxf(sqrtf(tot_q), 1e-6f);
        const float inv_nk = 1.0f / fmaxf(sqrtf(tot_k), 1e-6f);
        if (tx < R) {
            buf0[tx] *= inv_nq;
            buf1[tx] *= inv_nk;
        }
        __syncthreads();

        // 3. Optional half-RoPE (FP64 phase) + write sq, sk, pair-tied s_alpha
        const int64_t r_base = (static_cast<int64_t>(b) * H_s + h) * R;
        if (has_rope) {
            const int half = R >> 1;
            const double pos = static_cast<double>(count[b]);
            if (tx < half) {
                const double angle = pos * static_cast<double>(inv_freq[tx]);
                const float s_val = static_cast<float>(sin(angle));
                const float c_val = static_cast<float>(cos(angle));
                const float q1 = buf0[tx], q2 = buf0[tx + half];
                sq_out[r_base + tx] = fmaf(q1, c_val, -q2 * s_val);
                sq_out[r_base + tx + half] = fmaf(q2, c_val, q1 * s_val);
                const float k1 = buf1[tx], k2 = buf1[tx + half];
                sk_out[r_base + tx] = fmaf(k1, c_val, -k2 * s_val);
                sk_out[r_base + tx + half] = fmaf(k2, c_val, k1 * s_val);
            }
            if ((R & 1) == 0) {
                if (tx < half) {
                    const float a0 = static_cast<float>(p_row[sa_off + h * R + tx]);
                    const float a1 = static_cast<float>(p_row[sa_off + h * R + tx + half]);
                    const float sig = sigmoidf_fast(0.5f * (a0 + a1));
                    sa_out[r_base + tx] = sig;
                    sa_out[r_base + tx + half] = sig;
                }
            } else if (tx < R) {
                sa_out[r_base + tx] = sigmoidf_fast(static_cast<float>(p_row[sa_off + h * R + tx]));
            }
        } else if (tx < R) {
            sq_out[r_base + tx] = buf0[tx];
            sk_out[r_base + tx] = buf1[tx];
            sa_out[r_base + tx] = sigmoidf_fast(static_cast<float>(p_row[sa_off + h * R + tx]));
        }
        if (tx == 0) {
            sb_out[static_cast<int64_t>(b) * H_s + h] =
                sigmoidf_fast(static_cast<float>(p_row[sb_off + h])) * beta_scale;
        }
        for (int j = tx; j < Q_dim; j += blockDim.x) {
            sv_out[(static_cast<int64_t>(b) * H_s + h) * Q_dim + j] =
                static_cast<float>(p_row[sv_off + h * Q_dim + j]);
        }
    } else {
        const int a = unit - H_s;
        float k_val = 0.0f;
        float q_val = 0.0f;
        if (tx < R) {
            k_val = static_cast<float>(p_row[ak_off + a * R + tx]);
            q_val = k_val + static_cast<float>(p_row[aqd_off + a * R + tx]);
        }
        float k_sq = (tx < R) ? (k_val * k_val) : 0.0f;
        float q_sq = (tx < R) ? (q_val * q_val) : 0.0f;
        warp_sum2<32>(k_sq, q_sq);
        if (lane == 0) {
            warp_red0[warp] = k_sq;
            warp_red1[warp] = q_sq;
        }
        __syncthreads();
        const int nwarps = blockDim.x >> 5;
        float tot_k = 0.0f, tot_q = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            tot_k += warp_red0[w];
            tot_q += warp_red1[w];
        }
        const float inv_nk = 1.0f / fmaxf(sqrtf(tot_k), 1e-6f);
        const float inv_nq = 1.0f / fmaxf(sqrtf(tot_q), 1e-6f);
        const int64_t r_base = (static_cast<int64_t>(b) * ah + a) * R;
        if (tx < R) {
            ak_out[r_base + tx] = k_val * inv_nk;
            aq_out[r_base + tx] = q_val * inv_nq;
            if (has_a_alpha) {
                aa_out[r_base + tx] = sigmoidf_fast(static_cast<float>(p_row[aa_off + a * R + tx]));
            }
        }
        if (tx == 0) {
            ab_out[static_cast<int64_t>(b) * ah + a] = static_cast<float>(p_row[ab_off + a]);
        }
        for (int j = tx; j < Q_dim; j += blockDim.x) {
            av_out[(static_cast<int64_t>(b) * ah + a) * Q_dim + j] =
                static_cast<float>(p_row[av_off + a * Q_dim + j]);
        }
    }
}

template <typename out_t>
__global__ void delta_t1_post_kernel(
    const float* __restrict__ y_sem,    // [B, H_s, Q]
    const float* __restrict__ y_ass,    // [B, ah, Q]
    const float* __restrict__ o_norm,   // [H_s + ah, Q] or nullptr
    const out_t* __restrict__ o_gate_r, // [B, (H_s + ah) * Q] or nullptr
    const float* __restrict__ ak,       // [B, ah, R]
    float* __restrict__ prev_key,       // [B, ah, R] (mutated in-place)
    int64_t* __restrict__ count,        // [B] (mutated in-place: += 1)
    out_t* __restrict__ y_out,          // [B, (H_s + ah) * Q]
    int H_s, int ah, int R, int Q_dim, int og_stride
) {
    const int b = blockIdx.x;
    const int unit = blockIdx.y;
    const int H_tot = H_s + ah;
    const int tx = threadIdx.x;

    if (unit == H_tot) {
        const int tot_r = ah * R;
        const int64_t base = static_cast<int64_t>(b) * tot_r;
        for (int i = tx; i < tot_r; i += blockDim.x) {
            prev_key[base + i] = ak[base + i];
        }
        if (tx == 0) {
            count[b] += 1;
        }
        return;
    }

    const int h = unit;
    const float* src = (h < H_s)
        ? (y_sem + (static_cast<int64_t>(b) * H_s + h) * Q_dim)
        : (y_ass + (static_cast<int64_t>(b) * ah + (h - H_s)) * Q_dim);

    __shared__ float warp_red[4];
    float sq_sum = 0.0f;
    if (o_norm != nullptr) {
        for (int j = tx; j < Q_dim; j += blockDim.x) {
            const float v = src[j];
            sq_sum = fmaf(v, v, sq_sum);
        }
        sq_sum = warp_sum<32>(sq_sum);
        if ((tx & 31) == 0) {
            warp_red[tx >> 5] = sq_sum;
        }
        __syncthreads();
        const int nwarps = blockDim.x >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            tot += warp_red[w];
        }
        const float inv_rms = rsqrtf(tot / static_cast<float>(Q_dim) + 1e-6f);
        const float* norm_row = o_norm + static_cast<int64_t>(h) * Q_dim;
        out_t* dst = y_out + (static_cast<int64_t>(b) * H_tot + h) * Q_dim;
        const out_t* og = (o_gate_r != nullptr)
            ? (o_gate_r + static_cast<int64_t>(b) * og_stride + static_cast<int64_t>(h) * Q_dim)
            : nullptr;
        for (int j = tx; j < Q_dim; j += blockDim.x) {
            float val = src[j] * inv_rms * norm_row[j];
            if (og != nullptr) {
                val *= sigmoidf_fast(static_cast<float>(og[j]));
            }
            dst[j] = static_cast<out_t>(val);
        }
    } else {
        out_t* dst = y_out + (static_cast<int64_t>(b) * H_tot + h) * Q_dim;
        const out_t* og = (o_gate_r != nullptr)
            ? (o_gate_r + static_cast<int64_t>(b) * og_stride + static_cast<int64_t>(h) * Q_dim)
            : nullptr;
        for (int j = tx; j < Q_dim; j += blockDim.x) {
            float val = src[j];
            if (og != nullptr) {
                val *= sigmoidf_fast(static_cast<float>(og[j]));
            }
            dst[j] = static_cast<out_t>(val);
        }
    }
}

// ============================================================================
// Fused Per-Stream Salted Orthogonal Routing (3-Round Overlapping-WHT SORF)
// ============================================================================

__device__ __forceinline__ uint32_t mix32_dev(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x045d9f3bu;
    x = (x ^ (x >> 16)) * 0x045d9f3bu;
    return x ^ (x >> 16);
}

__device__ __forceinline__ float route_sign_dev(
    uint32_t lo, uint32_t hi, int head_idx, int table_idx, int round_m, int dim_i, int R
) {
    const uint32_t idx = static_cast<uint32_t>(((head_idx * 2 + table_idx) * 3 + round_m) * R + dim_i);
    const uint32_t tag = idx * 0x09e3779bu + 0x7f4a7c15u;
    const uint32_t h = mix32_dev(mix32_dev(lo ^ tag) ^ hi);
    return ((h & 1u) == 0u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void fwht_norm_smem(float* s, int offset, int p, int tx) {
    if (p <= 1) return;
    for (int stride = 1; stride < p; stride <<= 1) {
        __syncthreads();
        if (tx < (p >> 1)) {
            const int blk = tx / stride;
            const int j = tx - blk * stride;
            const int idx0 = offset + blk * (stride << 1) + j;
            const int idx1 = idx0 + stride;
            const float a = s[idx0];
            const float b = s[idx1];
            s[idx0] = a + b;
            s[idx1] = a - b;
        }
    }
    __syncthreads();
    const float inv_sqrt_p = 1.0f / sqrtf(static_cast<float>(p));
    if (tx < p) {
        s[offset + tx] *= inv_sqrt_p;
    }
    __syncthreads();
}

__global__ void delta_salted_route_kernel(
    const float* __restrict__ base_dir,  // [ah, J, R] normalized
    const int64_t* __restrict__ salt,    // [B]
    float* __restrict__ out_dir,         // [B, ah, J, R]
    int ah, int J, int R, int J0, bool dual_hash, float scale
) {
    const int ba = blockIdx.x;
    const int j_slot = blockIdx.y;
    const int b = ba / ah;
    const int a = ba - b * ah;
    const int tx = threadIdx.x;

    __shared__ float sv[128];
    const int64_t in_off = (static_cast<int64_t>(a) * J + j_slot) * R;
    if (tx < R) {
        sv[tx] = base_dir[in_off + tx];
    }
    __syncthreads();

    const uint64_t su = static_cast<uint64_t>(salt[b]);
    const uint32_t lo = static_cast<uint32_t>(su & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFull);
    const int table_idx = (dual_hash && j_slot >= J0) ? 1 : 0;

    int p = 1;
    while ((p << 1) <= R) p <<= 1;

    for (int m = 0; m < 3; ++m) {
        if (tx < R) {
            sv[tx] *= route_sign_dev(lo, hi, a, table_idx, m, tx, R);
        }
        if (p > 1) {
            if (p == R) {
                fwht_norm_smem(sv, 0, p, tx);
            } else {
                fwht_norm_smem(sv, 0, p, tx);
                fwht_norm_smem(sv, R - p, p, tx);
            }
        } else {
            __syncthreads();
        }
    }

    const int64_t out_off = ((static_cast<int64_t>(b) * ah + a) * J + j_slot) * R;
    if (tx < R) {
        out_dir[out_off + tx] = sv[tx] * scale;
    }
}

// ============================================================================
// FlashDecoding Split-KV Static KV-Cache Decode Kernel (CUDA-Graph-Safe)
// ============================================================================

__device__ __forceinline__ float load_q_typed(const void* ptr, int64_t idx, int dt) {
    if (dt == 0) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == 1) return static_cast<float>(reinterpret_cast<const at::Half*>(ptr)[idx]);
    if (dt == 2) return static_cast<float>(reinterpret_cast<const at::BFloat16*>(ptr)[idx]);
    return static_cast<float>(reinterpret_cast<const double*>(ptr)[idx]);
}

__device__ __forceinline__ void store_q_typed(void* ptr, int64_t idx, float val, int dt) {
    if (dt == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dt == 1) {
        reinterpret_cast<at::Half*>(ptr)[idx] = static_cast<at::Half>(val);
    } else if (dt == 2) {
        reinterpret_cast<at::BFloat16*>(ptr)[idx] = static_cast<at::BFloat16>(val);
    } else {
        reinterpret_cast<double*>(ptr)[idx] = static_cast<double>(val);
    }
}

template <typename kv_t, int MAX_E>
__global__ void static_kv_decode_split_kernel(
    const void* __restrict__ q_ptr,            // [B, H, 1, D] in q_dt
    const kv_t* __restrict__ k_buf,            // [B, H_kv, cap, D]
    const kv_t* __restrict__ v_buf,            // [B, H_kv, cap, D]
    const int64_t* __restrict__ write_pos_ptr, // [1] int64 on GPU
    const int64_t* __restrict__ slot_pos,      // [cap] int64 or nullptr (SWA)
    const bool* __restrict__ valid_mask_buf,   // [B, cap] bool or nullptr (left-pad)
    void* __restrict__ out_ptr,                // [B, H, 1, D] in q_dt (used when num_splits == 1)
    float* __restrict__ part_o,                // [B*H, num_splits, D] (used when num_splits > 1)
    float* __restrict__ part_m,                // [B*H, num_splits]
    float* __restrict__ part_l,                // [B*H, num_splits]
    int H, int H_kv, int cap, int D, int window_size, int num_splits, int q_dt
) {
    constexpr int BLOCK_WARPS = 4;
    const int bh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int groups = H / H_kv;
    const int h_kv = h / groups;
    const int tx = threadIdx.x;  // 0..127
    const int lane = tx & 31;
    const int warp = tx >> 5;

    const int64_t wpos = write_pos_ptr[0];
    const int active_len = (window_size == 0)
        ? ((wpos < 0) ? 0 : static_cast<int>((wpos + 1 < static_cast<int64_t>(cap)) ? (wpos + 1) : static_cast<int64_t>(cap)))
        : cap;

    const int chunk = (active_len + num_splits - 1) / num_splits;
    const int s_start = sp * chunk;
    const int s_end = (s_start + chunk < active_len) ? (s_start + chunk) : active_len;

    const int64_t q_base = static_cast<int64_t>(bh) * D;
    const float scale = rsqrtf(static_cast<float>(D));

    float q_reg[MAX_E];
    float o_reg[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        const int d = lane + (e << 5);
        q_reg[e] = (d < D) ? (load_q_typed(q_ptr, q_base + d, q_dt) * scale) : 0.0f;
        o_reg[e] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    const int64_t kv_head_base = (static_cast<int64_t>(b) * H_kv + h_kv) * cap;
    const bool* vm_row = (valid_mask_buf != nullptr) ? (valid_mask_buf + static_cast<int64_t>(b) * cap) : nullptr;

    for (int s = s_start + warp; s < s_end; s += BLOCK_WARPS) {
        if (window_size > 0) {
            const int64_t sp_val = slot_pos[s];
            if (sp_val < 0 || (wpos - sp_val) >= static_cast<int64_t>(window_size)) {
                continue;
            }
        }
        if (vm_row != nullptr && !vm_row[s]) {
            continue;
        }
        const int64_t kv_off = (kv_head_base + s) * D;
        const kv_t* k_row = k_buf + kv_off;
        const kv_t* v_row = v_buf + kv_off;

        float score = 0.0f;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + (e << 5);
            if (d < D) {
                score = fmaf(q_reg[e], static_cast<float>(k_row[d]), score);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            score += __shfl_xor_sync(0xffffffffu, score, off);
        }

        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + (e << 5);
            if (d < D) {
                o_reg[e] = fmaf(p, static_cast<float>(v_row[d]), o_reg[e] * alpha);
            }
        }
        m_w = m_new;
    }

    __shared__ float sm_m[BLOCK_WARPS];
    __shared__ float sm_l[BLOCK_WARPS];
    __shared__ float sm_o[BLOCK_WARPS * MAX_E * 32];

    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        sm_o[(warp * MAX_E + e) * 32 + lane] = o_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < BLOCK_WARPS; ++w) {
            m_tot = fmaxf(m_tot, sm_m[w]);
        }
        float l_tot = 0.0f;
        float o_tot[MAX_E];
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            o_tot[e] = 0.0f;
        }
        if (m_tot > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < BLOCK_WARPS; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float fac = expf(sm_m[w] - m_tot);
                    l_tot += lw * fac;
                    #pragma unroll
                    for (int e = 0; e < MAX_E; ++e) {
                        const int d = lane + (e << 5);
                        if (d < D) {
                            o_tot[e] = fmaf(fac, sm_o[(w * MAX_E + e) * 32 + lane], o_tot[e]);
                        }
                    }
                }
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        if (num_splits == 1) {
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                const int d = lane + (e << 5);
                if (d < D) {
                    store_q_typed(out_ptr, q_base + d, o_tot[e] * inv_l, q_dt);
                }
            }
        } else {
            const int64_t p_idx = static_cast<int64_t>(bh) * num_splits + sp;
            if (lane == 0) {
                part_m[p_idx] = m_tot;
                part_l[p_idx] = l_tot;
            }
            float* po = part_o + p_idx * D;
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                const int d = lane + (e << 5);
                if (d < D) {
                    po[d] = o_tot[e] * inv_l;
                }
            }
        }
    }
}

__global__ void static_kv_decode_reduce_kernel(
    const float* __restrict__ part_o,  // [B*H, num_splits, D]
    const float* __restrict__ part_m,  // [B*H, num_splits]
    const float* __restrict__ part_l,  // [B*H, num_splits]
    void* __restrict__ out_ptr,        // [B*H, D] in q_dt
    int num_splits, int D, int q_dt
) {
    const int bh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= D) return;

    const float* pm = part_m + static_cast<int64_t>(bh) * num_splits;
    const float* pl = part_l + static_cast<int64_t>(bh) * num_splits;
    const float* po = part_o + static_cast<int64_t>(bh) * num_splits * D + d;

    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        if (pl[sp] > 0.0f) {
            m_max = fmaxf(m_max, pm[sp]);
        }
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < num_splits; ++sp) {
            const float ls = pl[sp];
            if (ls > 0.0f) {
                const float w = ls * expf(pm[sp] - m_max);
                l_sum += w;
                acc = fmaf(w, po[static_cast<int64_t>(sp) * D], acc);
            }
        }
    }
    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    store_q_typed(out_ptr, static_cast<int64_t>(bh) * D + d, val, q_dt);
}

int scalar_type_to_tag(at::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    if (st == torch::kFloat64) return 3;
    TORCH_CHECK(false, "static_kv_decode supports float32, float16, bfloat16, float64");
    return 0;
}

torch::Tensor pad_time_3d(const torch::Tensor& x, int t0, int slen, int pad_len) {
    auto sub = x.narrow(1, t0, slen);
    if (slen == pad_len) {
        return sub.contiguous();
    }
    auto out = torch::zeros({x.size(0), pad_len, x.size(2)}, x.options());
    out.narrow(1, 0, slen).copy_(sub);
    return out;
}

torch::Tensor pad_time_2d(const torch::Tensor& x, int t0, int slen, int pad_len) {
    auto sub = x.narrow(1, t0, slen);
    if (slen == pad_len) {
        return sub.contiguous();
    }
    auto out = torch::zeros({x.size(0), pad_len}, x.options());
    out.narrow(1, 0, slen).copy_(sub);
    return out;
}

}  // namespace

std::vector<torch::Tensor> delta_step_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_step_fwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = K.size(0), heads = K.size(1), R = K.size(2), Q_dim = V.size(2);
    const int BH = batch * heads;

    auto Y = torch::empty({batch, heads, 1, Q_dim}, K.options());
    auto S_out = torch::empty({batch, heads, R, Q_dim}, K.options());
    if (BH == 0 || Q_dim == 0 || R == 0) {
        return {Y, S_out};
    }

    auto K_c = K.contiguous();
    auto V_c = V.contiguous();
    auto Q_c = Q.contiguous();
    auto A_c = A.contiguous();
    auto B_c = B.contiguous();
    const bool s0_inner_contig = (S0.stride(3) == 1 && S0.stride(2) == Q_dim);
    auto S0_v = s0_inner_contig ? S0 : S0.contiguous();

    const int threads = 32;
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    const size_t smem = 3 * R * sizeof(float);
    const int64_t s0_sb = S0_v.stride(0), s0_sh = S0_v.stride(1);
    const int64_t so_sb = S_out.stride(0), so_sh = S_out.stride(1);

    if (R <= 16) {
        delta_step_fwd_kernel<16><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_v.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), heads, R, Q_dim,
            s0_sb, s0_sh, so_sb, so_sh
        );
    } else if (R <= 32) {
        delta_step_fwd_kernel<32><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_v.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), heads, R, Q_dim,
            s0_sb, s0_sh, so_sb, so_sh
        );
    } else if (R <= 64) {
        delta_step_fwd_kernel<64><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_v.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), heads, R, Q_dim,
            s0_sb, s0_sh, so_sb, so_sh
        );
    } else {
        TORCH_CHECK(R <= 128, "delta_step_fwd supports R <= 128");
        delta_step_fwd_kernel<128><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_v.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), heads, R, Q_dim,
            s0_sb, s0_sh, so_sb, so_sh
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {Y, S_out};
}

torch::Tensor delta_step_inplace_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_mem, int64_t head_offset
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_step_inplace_fwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = K.size(0), heads = K.size(1), R = K.size(2), Q_dim = V.size(2);
    const int BH = batch * heads;

    auto Y = torch::empty({batch, heads, 1, Q_dim}, K.options());
    if (BH == 0 || Q_dim == 0 || R == 0) {
        return Y;
    }

    auto K_c = K.contiguous();
    auto V_c = V.contiguous();
    auto Q_c = Q.contiguous();
    auto A_c = A.contiguous();
    auto B_c = B.contiguous();
    auto S_sub = S_mem.narrow(1, head_offset, heads);
    TORCH_CHECK(S_sub.stride(3) == 1 && S_sub.stride(2) == Q_dim, "S_mem inner dimensions must be contiguous");

    const int threads = 32;
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    const size_t smem = 3 * R * sizeof(float);
    const int64_t sb = S_sub.stride(0), sh = S_sub.stride(1);
    float* s_ptr = S_sub.data_ptr<float>();

    if (R <= 16) {
        delta_step_fwd_kernel<16><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), s_ptr,
            Y.data_ptr<float>(), s_ptr, heads, R, Q_dim, sb, sh, sb, sh
        );
    } else if (R <= 32) {
        delta_step_fwd_kernel<32><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), s_ptr,
            Y.data_ptr<float>(), s_ptr, heads, R, Q_dim, sb, sh, sb, sh
        );
    } else if (R <= 64) {
        delta_step_fwd_kernel<64><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), s_ptr,
            Y.data_ptr<float>(), s_ptr, heads, R, Q_dim, sb, sh, sb, sh
        );
    } else {
        TORCH_CHECK(R <= 128, "delta_step_inplace_fwd supports R <= 128");
        delta_step_fwd_kernel<128><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), s_ptr,
            Y.data_ptr<float>(), s_ptr, heads, R, Q_dim, sb, sh, sb, sh
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

torch::Tensor delta_assoc_sparse_inplace_fwd(
    torch::Tensor K_w, torch::Tensor V, torch::Tensor Q_in, torch::Tensor A_opt,
    torch::Tensor w_idx, torch::Tensor w_beta, torch::Tensor r_idx, torch::Tensor r_probs,
    torch::Tensor S_mem, int64_t head_offset, int64_t J
) {
    TORCH_CHECK(K_w.is_cuda() && K_w.scalar_type() == torch::kFloat32, "delta_assoc_sparse_inplace_fwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(K_w.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = K_w.size(0), ah = K_w.size(1), R = K_w.size(2), Q_dim = V.size(2);
    const int k_top = w_idx.size(2);
    const bool has_alpha = A_opt.numel() > 0;

    auto Y = torch::empty({batch, ah, Q_dim}, K_w.options());
    if (batch == 0 || ah == 0 || Q_dim == 0 || R == 0) {
        return Y;
    }

    auto K_c = K_w.contiguous();
    auto V_c = V.contiguous();
    auto Q_c = Q_in.contiguous();
    auto A_c = has_alpha ? A_opt.contiguous() : A_opt;
    auto wi_c = w_idx.contiguous();
    auto wb_c = w_beta.contiguous();
    auto ri_c = r_idx.contiguous();
    auto rp_c = r_probs.contiguous();
    auto S_sub = S_mem.narrow(1, head_offset, ah * J);
    TORCH_CHECK(S_sub.stride(3) == 1 && S_sub.stride(2) == Q_dim, "S_mem inner dimensions must be contiguous");

    const int threads = 32;
    const dim3 grid(batch * ah, (Q_dim + threads - 1) / threads);
    const size_t smem = (3 * R + 2 * k_top) * sizeof(float) + (2 * k_top) * sizeof(int);
    const float* a_ptr = has_alpha ? A_c.data_ptr<float>() : nullptr;
    const int64_t sb = S_sub.stride(0), sh = S_sub.stride(1);

    if (R <= 16) {
        delta_assoc_sparse_inplace_kernel<16><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(), a_ptr,
            wi_c.data_ptr<int64_t>(), wb_c.data_ptr<float>(), ri_c.data_ptr<int64_t>(), rp_c.data_ptr<float>(),
            S_sub.data_ptr<float>(), Y.data_ptr<float>(), ah, static_cast<int>(J), R, Q_dim, k_top, has_alpha, sb, sh
        );
    } else if (R <= 32) {
        delta_assoc_sparse_inplace_kernel<32><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(), a_ptr,
            wi_c.data_ptr<int64_t>(), wb_c.data_ptr<float>(), ri_c.data_ptr<int64_t>(), rp_c.data_ptr<float>(),
            S_sub.data_ptr<float>(), Y.data_ptr<float>(), ah, static_cast<int>(J), R, Q_dim, k_top, has_alpha, sb, sh
        );
    } else if (R <= 64) {
        delta_assoc_sparse_inplace_kernel<64><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(), a_ptr,
            wi_c.data_ptr<int64_t>(), wb_c.data_ptr<float>(), ri_c.data_ptr<int64_t>(), rp_c.data_ptr<float>(),
            S_sub.data_ptr<float>(), Y.data_ptr<float>(), ah, static_cast<int>(J), R, Q_dim, k_top, has_alpha, sb, sh
        );
    } else {
        TORCH_CHECK(R <= 128, "delta_assoc_sparse_inplace_fwd supports R <= 128");
        delta_assoc_sparse_inplace_kernel<128><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(), a_ptr,
            wi_c.data_ptr<int64_t>(), wb_c.data_ptr<float>(), ri_c.data_ptr<int64_t>(), rp_c.data_ptr<float>(),
            S_sub.data_ptr<float>(), Y.data_ptr<float>(), ah, static_cast<int>(J), R, Q_dim, k_top, has_alpha, sb, sh
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

std::vector<torch::Tensor> delta_scan_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0,
    bool save_chk
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_scan_fwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int outer_chk = (R <= 16) ? 16 : ((R <= 32) ? 32 : 64);
    const int n_chk = save_chk ? ((T + outer_chk - 1) / outer_chk) : 0;

    auto Y = torch::empty({BH, T, Q_dim}, K.options());
    auto S_out = torch::empty({BH, R, Q_dim}, K.options());
    auto S_chk = save_chk ? torch::empty({BH, n_chk, R, Q_dim}, K.options())
                          : torch::empty({0}, K.options());
    if (BH == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BH > 0 && R > 0 && Q_dim > 0) {
            S_out.copy_(S0.contiguous().view({BH, R, Q_dim}));
        }
        return {Y.view({batch, heads, T, Q_dim}), S_out.view({batch, heads, R, Q_dim}), S_chk};
    }

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto S0_c = S0.contiguous().view({BH, R, Q_dim});

    const int threads = (Q_dim <= 32) ? 32 : 64;
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    const int max_r = (R <= 16) ? 16 : ((R <= 32) ? 32 : ((R <= 64) ? 64 : 128));
    const size_t smem = 3 * max_r * sizeof(float);
    float* chk_ptr = save_chk ? S_chk.data_ptr<float>() : nullptr;

    if (R <= 16) {
        delta_scan_fwd_kernel<16, 16><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr, T, R, Q_dim, n_chk
        );
    } else if (R <= 32) {
        delta_scan_fwd_kernel<32, 32><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr, T, R, Q_dim, n_chk
        );
    } else if (R <= 64) {
        delta_scan_fwd_kernel<64, 64><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr, T, R, Q_dim, n_chk
        );
    } else {
        TORCH_CHECK(R <= 128, "delta_scan_fwd supports R <= 128");
        delta_scan_fwd_kernel<128, 64><<<grid, threads, smem, stream>>>(
            K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
            A_c.data_ptr<float>(), B_c.data_ptr<float>(), S0_c.data_ptr<float>(),
            Y.data_ptr<float>(), S_out.data_ptr<float>(), chk_ptr, T, R, Q_dim, n_chk
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {Y.view({batch, heads, T, Q_dim}), S_out.view({batch, heads, R, Q_dim}), S_chk};
}

std::vector<torch::Tensor> delta_scan_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_chk,
    torch::Tensor dY, torch::Tensor dS_out
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_scan_bwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int outer_chk = (R <= 16) ? 16 : ((R <= 32) ? 32 : 64);
    const int n_chk = (T + outer_chk - 1) / outer_chk;
    const int sub = (R <= 16) ? 8 : ((R <= 32) ? 4 : ((R <= 64) ? 2 : 1));
    const int max_r = (R <= 16) ? 16 : ((R <= 32) ? 32 : ((R <= 64) ? 64 : 128));
    const int bq = (Q_dim <= 32) ? 32 : 64;
    const int num_warps = (bq + 31) / 32;
    const int q_tiles = (Q_dim + bq - 1) / bq;
    const int max_subs = outer_chk / sub;

    auto dK = (q_tiles > 1) ? torch::zeros({BH, T, R}, K.options()) : torch::empty({BH, T, R}, K.options());
    auto dV = torch::empty({BH, T, Q_dim}, V.options());
    auto dQ = (q_tiles > 1) ? torch::zeros({BH, T, R}, Q.options()) : torch::empty({BH, T, R}, Q.options());
    auto dA = (q_tiles > 1) ? torch::zeros({BH, T, R}, A.options()) : torch::empty({BH, T, R}, A.options());
    auto dB = (q_tiles > 1) ? torch::zeros({BH, T}, B.options()) : torch::empty({BH, T}, B.options());
    auto dS0 = torch::empty({BH, R, Q_dim}, K.options());
    if (BH == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BH > 0 && R > 0 && Q_dim > 0) {
            dS0.copy_(dS_out.contiguous().view({BH, R, Q_dim}));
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

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto S_chk_c = S_chk.contiguous();
    auto dY_c = dY.contiguous().view({BH, T, Q_dim});
    auto dS_c = dS_out.contiguous().view({BH, R, Q_dim});

    auto S_sub = (max_subs > 1)
        ? torch::empty({static_cast<int64_t>(BH) * q_tiles, max_subs - 1, R, bq}, K.options())
        : torch::empty({1}, K.options());

    const dim3 grid(BH, q_tiles);
    const size_t smem = (3 * max_r + 3 * num_warps * R + num_warps + sub * R * bq) * sizeof(float);

    if (R <= 16) {
        if (bq == 32) {
            delta_scan_bwd_kernel<16, 16, 8, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<16, 16, 8, 64><<<grid, 64, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    } else if (R <= 32) {
        if (bq == 32) {
            delta_scan_bwd_kernel<32, 32, 4, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<32, 32, 4, 64><<<grid, 64, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    } else if (R <= 64) {
        if (bq == 32) {
            delta_scan_bwd_kernel<64, 64, 2, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<64, 64, 2, 64><<<grid, 64, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    } else {
        TORCH_CHECK(R <= 128, "delta_scan_bwd supports R <= 128");
        if (bq == 32) {
            delta_scan_bwd_kernel<128, 64, 1, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<128, 64, 1, 64><<<grid, 64, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {
        dK.view({batch, heads, T, R}),
        dV.view({batch, heads, T, Q_dim}),
        dQ.view({batch, heads, T, R}),
        dA.view({batch, heads, T, R}),
        dB.view({batch, heads, T}),
        dS0.view({batch, heads, R, Q_dim}),
    };
}

// ============================================================================
// Chunkwise WY C++ Entry Points (Superchunked = 512 tokens, cuBLAS GEMMs)
// ============================================================================

std::vector<torch::Tensor> delta_scan_wy_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0,
    bool save_chk, bool return_pred
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_scan_wy_fwd requires CUDA float32");
    c10::impl::ExcludeDispatchKeyGuard guard_no_autocast(c10::autocast_dispatch_keyset);
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int C = 32;
    constexpr int SUPER_CHUNKS = 16;
    constexpr int SUPER_LEN = C * SUPER_CHUNKS;

    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int n_super = (T + SUPER_LEN - 1) / SUPER_LEN;
    auto opts = K.options();

    auto Y = torch::empty({BH, T, Q_dim}, opts);
    auto S_out = torch::empty({BH, R, Q_dim}, opts);
    auto S_super = save_chk ? torch::empty({BH, n_super, R, Q_dim}, opts) : torch::empty({0}, opts);
    auto P_out = return_pred ? torch::empty({BH, T, Q_dim}, opts) : torch::empty({0}, opts);

    if (BH == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BH > 0 && R > 0 && Q_dim > 0) {
            S_out.copy_(S0.contiguous().view({BH, R, Q_dim}));
        }
        auto p_ret = return_pred ? P_out.view({batch, heads, T, Q_dim}) : P_out;
        return {Y.view({batch, heads, T, Q_dim}), S_out.view({batch, heads, R, Q_dim}), S_super, p_ret};
    }

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto S_cur = S0.contiguous().view({BH, R, Q_dim}).clone();

    const int M_max = std::min(SUPER_CHUNKS, (T + C - 1) / C);
    const int BM_max = BH * M_max;
    auto K_dec0_ws = torch::empty({BM_max, C, R}, opts);
    auto Q_dec0_ws = torch::empty({BM_max, C, R}, opts);
    auto K_end_ws = torch::empty({BM_max, C, R}, opts);
    auto end_dec_ws = torch::empty({BM_max, R}, opts);
    auto QK_ws = torch::empty({BM_max, C, C}, opts);
    auto KK_ws = return_pred ? torch::empty({BM_max, C, C}, opts) : torch::empty({0}, opts);
    auto T_inv_B_ws = torch::empty({BM_max, C, C}, opts);
    auto S_chunks_ws = torch::empty({BM_max, R, Q_dim}, opts);
    auto W_all_ws = torch::empty({BM_max, C, Q_dim}, opts);

    for (int sc = 0; sc < n_super; ++sc) {
        const int t0 = sc * SUPER_LEN;
        const int slen = std::min(SUPER_LEN, T - t0);
        const int M = (slen + C - 1) / C;
        const int BM = BH * M;

        if (save_chk) {
            S_super.select(1, sc).copy_(S_cur);
        }

        auto K_dec0 = K_dec0_ws.narrow(0, 0, BM);
        auto Q_dec0 = Q_dec0_ws.narrow(0, 0, BM);
        auto K_end = K_end_ws.narrow(0, 0, BM);
        auto end_dec = end_dec_ws.narrow(0, 0, BM).view({BH, M, R});
        auto QK = QK_ws.narrow(0, 0, BM);
        auto KK = return_pred ? KK_ws.narrow(0, 0, BM) : KK_ws;
        auto T_inv_B = T_inv_B_ws.narrow(0, 0, BM);

        wy_stage1_fwd_kernel<<<BM, 256, 0, stream>>>(
            K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(), B_c.data_ptr<float>(),
            K_dec0.data_ptr<float>(), Q_dec0.data_ptr<float>(), K_end.data_ptr<float>(),
            end_dec.data_ptr<float>(), QK.data_ptr<float>(),
            return_pred ? KK.data_ptr<float>() : nullptr,
            nullptr, T_inv_B.data_ptr<float>(),
            T, R, t0, M
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto V_pad = pad_time_3d(V_c, t0, slen, M * C).view({BM, C, Q_dim});
        auto U = at::bmm(T_inv_B, V_pad).view({BH, M, C, Q_dim});
        auto W_mat = at::bmm(T_inv_B, K_dec0).view({BH, M, C, R});

        auto S_chunks = S_chunks_ws.narrow(0, 0, BM).view({BH, M, R, Q_dim});
        auto W_all = W_all_ws.narrow(0, 0, BM).view({BH, M, C, Q_dim});
        launch_wy_stage2_fwd(
            U, W_mat, K_end, end_dec.data_ptr<float>(), S_cur, S_chunks, W_all,
            BH, 1, M, R, Q_dim, true, true, stream
        );

        auto S_flat = S_chunks.view({BM, R, Q_dim});
        auto W_flat = W_all.view({BM, C, Q_dim});
        auto Y_pad = (at::bmm(Q_dec0, S_flat) + at::bmm(QK, W_flat)).view({BH, M * C, Q_dim});
        Y.narrow(1, t0, slen).copy_(Y_pad.narrow(1, 0, slen));
        if (return_pred) {
            auto P_pad = (at::bmm(K_dec0, S_flat) + at::bmm(KK, W_flat)).view({BH, M * C, Q_dim});
            P_out.narrow(1, t0, slen).copy_(P_pad.narrow(1, 0, slen));
        }
    }

    S_out.copy_(S_cur);
    auto p_ret = return_pred ? P_out.view({batch, heads, T, Q_dim}) : P_out;
    return {Y.view({batch, heads, T, Q_dim}), S_out.view({batch, heads, R, Q_dim}), S_super, p_ret};
}

std::vector<torch::Tensor> delta_scan_wy_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_super,
    torch::Tensor dY, torch::Tensor dS_out, torch::Tensor dP_opt
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_scan_wy_bwd requires CUDA float32");
    c10::impl::ExcludeDispatchKeyGuard guard_no_autocast(c10::autocast_dispatch_keyset);
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int C = 32;
    constexpr int SUPER_CHUNKS = 16;
    constexpr int SUPER_LEN = C * SUPER_CHUNKS;

    const int batch = K.size(0), heads = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int BH = batch * heads;
    const int n_super = (T + SUPER_LEN - 1) / SUPER_LEN;
    const bool has_dp = dP_opt.numel() > 0;
    auto opts = K.options();

    auto dK = torch::empty({BH, T, R}, opts);
    auto dV = torch::empty({BH, T, Q_dim}, opts);
    auto dQ = torch::empty({BH, T, R}, opts);
    auto dA = torch::empty({BH, T, R}, opts);
    auto dB = torch::empty({BH, T}, opts);
    auto dS0 = torch::empty({BH, R, Q_dim}, opts);

    if (BH == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BH > 0 && R > 0 && Q_dim > 0) {
            dS0.copy_(dS_out.contiguous().view({BH, R, Q_dim}));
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

    auto K_c = K.contiguous().view({BH, T, R});
    auto V_c = V.contiguous().view({BH, T, Q_dim});
    auto Q_c = Q.contiguous().view({BH, T, R});
    auto A_c = A.contiguous().view({BH, T, R});
    auto B_c = B.contiguous().view({BH, T});
    auto S_super_c = S_super.contiguous();
    auto dY_c = dY.contiguous().view({BH, T, Q_dim});
    auto dP_c = has_dp ? dP_opt.contiguous().view({BH, T, Q_dim}) : dP_opt;
    auto dS_cur = dS_out.contiguous().view({BH, R, Q_dim}).clone();

    // Pre-allocate reusable superchunk workspace once across all superchunk iterations.
    const int M_max = std::min(SUPER_CHUNKS, (T + C - 1) / C);
    const int BM_max = BH * M_max;
    const int r_tiles = (R + 31) / 32;
    auto K_dec0_ws = torch::empty({BM_max, C, R}, opts);
    auto Q_dec0_ws = torch::empty({BM_max, C, R}, opts);
    auto K_end_ws = torch::empty({BM_max, C, R}, opts);
    auto end_dec_ws = torch::empty({BM_max, R}, opts);
    auto QK_ws = torch::empty({BM_max, C, C}, opts);
    auto KK_ws = torch::empty({BM_max, C, C}, opts);
    auto T_inv_ws = torch::empty({BM_max, C, C}, opts);
    auto T_inv_B_ws = torch::empty({BM_max, C, C}, opts);
    auto S_cur_ws = torch::empty({BH, R, Q_dim}, opts);
    auto S_chunks_ws = torch::empty({BM_max, R, Q_dim}, opts);
    auto W_all_ws = torch::empty({BM_max, C, Q_dim}, opts);
    auto dS_chunks_ws = torch::empty({BM_max, R, Q_dim}, opts);
    auto dW_all_ws = torch::empty({BM_max, C, Q_dim}, opts);

    for (int sc = n_super - 1; sc >= 0; --sc) {
        const int t0 = sc * SUPER_LEN;
        const int slen = std::min(SUPER_LEN, T - t0);
        const int M = (slen + C - 1) / C;
        const int BM = BH * M;

        auto K_dec0 = K_dec0_ws.narrow(0, 0, BM);
        auto Q_dec0 = Q_dec0_ws.narrow(0, 0, BM);
        auto K_end = K_end_ws.narrow(0, 0, BM);
        auto end_dec = end_dec_ws.narrow(0, 0, BM).view({BH, M, R});
        auto QK = QK_ws.narrow(0, 0, BM);
        auto KK = KK_ws.narrow(0, 0, BM);
        auto T_inv = T_inv_ws.narrow(0, 0, BM);
        auto T_inv_B = T_inv_B_ws.narrow(0, 0, BM);

        wy_stage1_fwd_kernel<<<BM, 256, 0, stream>>>(
            K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(), B_c.data_ptr<float>(),
            K_dec0.data_ptr<float>(), Q_dec0.data_ptr<float>(), K_end.data_ptr<float>(),
            end_dec.data_ptr<float>(), QK.data_ptr<float>(), KK.data_ptr<float>(),
            T_inv.data_ptr<float>(), T_inv_B.data_ptr<float>(),
            T, R, t0, M
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto V_pad = pad_time_3d(V_c, t0, slen, M * C).view({BM, C, Q_dim});
        auto B_pad = pad_time_2d(B_c, t0, slen, M * C).view({BM, C, 1});
        auto U = at::bmm(T_inv_B, V_pad).view({BH, M, C, Q_dim});
        auto W_mat = at::bmm(T_inv_B, K_dec0).view({BH, M, C, R});

        // Replay Stage 2 forward from S_super[sc] in 1 fused CUDA kernel
        S_cur_ws.copy_(S_super_c.select(1, sc));
        auto S_chunks = S_chunks_ws.narrow(0, 0, BM).view({BH, M, R, Q_dim});
        auto W_all = W_all_ws.narrow(0, 0, BM).view({BH, M, C, Q_dim});
        launch_wy_stage2_fwd(
            U, W_mat, K_end, end_dec.data_ptr<float>(), S_cur_ws, S_chunks, W_all,
            BH, 1, M, R, Q_dim, true, false, stream
        );

        auto S_flat = S_chunks.view({BM, R, Q_dim});
        auto W_flat = W_all.view({BM, C, Q_dim});
        auto dY_pad = pad_time_3d(dY_c, t0, slen, M * C).view({BM, C, Q_dim});

        // Stage 3 backward
        auto dQ_dec0 = at::bmm(dY_pad, S_flat.transpose(1, 2));
        auto dS_y = at::bmm(Q_dec0.transpose(1, 2), dY_pad).view({BH, M, R, Q_dim});
        auto dQK = at::bmm(dY_pad, W_flat.transpose(1, 2));
        auto dW_y = at::bmm(QK.transpose(1, 2), dY_pad);

        torch::Tensor dK_dec0;
        torch::Tensor dKK;
        if (has_dp) {
            auto dP_pad = pad_time_3d(dP_c, t0, slen, M * C).view({BM, C, Q_dim});
            dK_dec0 = at::bmm(dP_pad, S_flat.transpose(1, 2));
            dS_y = dS_y + at::bmm(K_dec0.transpose(1, 2), dP_pad).view({BH, M, R, Q_dim});
            dKK = at::bmm(dP_pad, W_flat.transpose(1, 2));
            dW_y = dW_y + at::bmm(KK.transpose(1, 2), dP_pad);
        }

        // Stage 2 backward in 1 fused CUDA kernel + 1 batched GEMM for dK_end!
        auto dS_chunks = dS_chunks_ws.narrow(0, 0, BM).view({BH, M, R, Q_dim});
        auto dW_all = dW_all_ws.narrow(0, 0, BM).view({BH, M, C, Q_dim});
        launch_wy_stage2_bwd(
            dW_y.view({BH, M, C, Q_dim}), dS_y, K_end, W_mat, end_dec.data_ptr<float>(),
            dS_cur, dS_chunks, dW_all, BH, 1, M, R, Q_dim, true, stream
        );
        auto dK_end = at::bmm(W_flat, dS_chunks.view({BM, R, Q_dim}).transpose(1, 2));
        auto dEnd_dec = (S_chunks * dS_chunks).sum(-1);

        // Implicit triangular solve backward: Z = T_inv^T @ dW_all
        auto Z = at::bmm(T_inv.transpose(1, 2), dW_all.view({BM, C, Q_dim}));
        auto BZ = Z * B_pad;
        dV.narrow(1, t0, slen).copy_(BZ.view({BH, M * C, Q_dim}).narrow(1, 0, slen));

        auto dK_from_z = at::bmm(BZ, S_flat.transpose(1, 2));
        auto dKK_from_z = at::bmm(BZ, W_flat.transpose(1, 2));
        if (has_dp) {
            dK_dec0 = dK_dec0 - dK_from_z;
            dKK = dKK - dKK_from_z;
        } else {
            dK_dec0 = -dK_from_z;
            dKK = -dKK_from_z;
        }

        auto pred_pad = at::bmm(K_dec0, S_flat) + at::bmm(KK, W_flat);
        auto dB_pad = (Z * (V_pad - pred_pad)).sum(-1).view({BH, M * C});
        dB.narrow(1, t0, slen).copy_(dB_pad.narrow(1, 0, slen));

        const dim3 grid_bwd(BM, r_tiles);
        wy_stage1_bwd_kernel<<<grid_bwd, 32, 0, stream>>>(
            K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(),
            dK_dec0.data_ptr<float>(), dQ_dec0.data_ptr<float>(), dK_end.data_ptr<float>(),
            dEnd_dec.data_ptr<float>(), dKK.data_ptr<float>(), dQK.data_ptr<float>(),
            dK.data_ptr<float>(), dQ.data_ptr<float>(), dA.data_ptr<float>(),
            T, R, t0, M
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    dS0.copy_(dS_cur);
    return {
        dK.view({batch, heads, T, R}),
        dV.view({batch, heads, T, Q_dim}),
        dQ.view({batch, heads, T, R}),
        dA.view({batch, heads, T, R}),
        dB.view({batch, heads, T}),
        dS0.view({batch, heads, R, Q_dim}),
    };
}

// ============================================================================
// Broadcasted Associative Superchunked WY (Zero J-fold K/V/Q/A/Y Expansion!)
// ============================================================================

std::vector<torch::Tensor> delta_assoc_wy_fwd(
    torch::Tensor K,       // [B, ah, T, R]
    torch::Tensor V,       // [B, ah, T, Q]
    torch::Tensor Q,       // [B, ah, T, R]
    torch::Tensor A_opt,   // [B, ah, T, R] or empty
    torch::Tensor W_beta,  // [B, ah, J, T]
    torch::Tensor R_prob,  // [B, ah, J, T]
    torch::Tensor S0,      // [B, ah, J, R, Q]
    bool save_chk
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_assoc_wy_fwd requires CUDA float32");
    c10::impl::ExcludeDispatchKeyGuard guard_no_autocast(c10::autocast_dispatch_keyset);
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int C = 32;
    constexpr int SUPER_CHUNKS = 16;
    constexpr int SUPER_LEN = C * SUPER_CHUNKS;

    const int batch = K.size(0), ah = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int J = W_beta.size(2);
    const int BA = batch * ah;
    const int BAJ = BA * J;
    const int n_super = (T + SUPER_LEN - 1) / SUPER_LEN;
    const bool has_alpha = A_opt.numel() > 0;
    auto opts = K.options();

    auto Y_ass = torch::empty({BA, T, Q_dim}, opts);
    auto S_out = torch::empty({BAJ, R, Q_dim}, opts);
    auto S_super = save_chk ? torch::empty({BAJ, n_super, R, Q_dim}, opts) : torch::empty({0}, opts);

    if (BAJ == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BAJ > 0 && R > 0 && Q_dim > 0) {
            S_out.copy_(S0.contiguous().view({BAJ, R, Q_dim}));
        }
        return {Y_ass.view({batch, ah, T, Q_dim}), S_out.view({batch, ah, J, R, Q_dim}), S_super};
    }

    auto K_c = K.contiguous().view({BA, T, R});
    auto V_c = V.contiguous().view({BA, T, Q_dim});
    auto Q_c = Q.contiguous().view({BA, T, R});
    auto A_c = has_alpha ? A_opt.contiguous().view({BA, T, R}) : A_opt;
    auto Wb_c = W_beta.contiguous().view({BA, J, T});
    auto Rp_c = R_prob.contiguous().view({BA, J, T});
    auto S_cur = S0.contiguous().view({BAJ, R, Q_dim}).clone();

    const int M_max = std::min(SUPER_CHUNKS, (T + C - 1) / C);
    const int BM_a_max = BA * M_max;
    auto K_dec0_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto Q_dec0_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto K_end_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto end_dec_a_ws = has_alpha ? torch::empty({BM_a_max, R}, opts) : torch::empty({0}, opts);
    auto QK_a_ws = has_alpha ? torch::empty({BM_a_max, C, C}, opts) : torch::empty({0}, opts);
    auto KK_a_ws = has_alpha ? torch::empty({BM_a_max, C, C}, opts) : torch::empty({0}, opts);
    auto T_inv_B_ws = torch::empty({BM_a_max, J, C, C}, opts);
    auto S_chunks_ws = torch::empty({BM_a_max, R, J, Q_dim}, opts);
    auto W_all_ws = torch::empty({BM_a_max, C, J, Q_dim}, opts);

    for (int sc = 0; sc < n_super; ++sc) {
        const int t0 = sc * SUPER_LEN;
        const int slen = std::min(SUPER_LEN, T - t0);
        const int M = (slen + C - 1) / C;
        const int BM_a = BA * M;
        const int BM_j = BM_a * J;

        if (save_chk) {
            S_super.select(1, sc).copy_(S_cur);
        }

        torch::Tensor K_dec0_a, Q_dec0_a, K_end_a, end_dec_a, QK_a, KK_a;
        if (has_alpha) {
            K_dec0_a = K_dec0_a_ws.narrow(0, 0, BM_a);
            Q_dec0_a = Q_dec0_a_ws.narrow(0, 0, BM_a);
            K_end_a = K_end_a_ws.narrow(0, 0, BM_a);
            end_dec_a = end_dec_a_ws.narrow(0, 0, BM_a).view({BA, M, R});
            QK_a = QK_a_ws.narrow(0, 0, BM_a);
            KK_a = KK_a_ws.narrow(0, 0, BM_a);
            wy_stage1_fwd_kernel<<<BM_a, 256, 0, stream>>>(
                K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(), nullptr,
                K_dec0_a.data_ptr<float>(), Q_dec0_a.data_ptr<float>(), K_end_a.data_ptr<float>(),
                end_dec_a.data_ptr<float>(), QK_a.data_ptr<float>(), KK_a.data_ptr<float>(),
                nullptr, nullptr, T, R, t0, M
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            auto K_pad = pad_time_3d(K_c, t0, slen, M * C).view({BM_a, C, R});
            auto Q_pad = pad_time_3d(Q_c, t0, slen, M * C).view({BM_a, C, R});
            K_dec0_a = K_pad;
            Q_dec0_a = Q_pad;
            K_end_a = K_pad;
            KK_a = at::bmm(K_pad, K_pad.transpose(1, 2)).tril(-1);
            QK_a = at::bmm(Q_pad, K_pad.transpose(1, 2)).tril(0);
        }

        auto T_inv_B = T_inv_B_ws.narrow(0, 0, BM_a);
        wy_solve_tinv_broadcast_kernel<<<BM_j, 32, 0, stream>>>(
            KK_a.data_ptr<float>(), Wb_c.data_ptr<float>(),
            nullptr, T_inv_B.data_ptr<float>(),
            J, T, t0, M
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto V_pad = pad_time_3d(V_c, t0, slen, M * C).view({BM_a, C, Q_dim});
        auto T_inv_B_2d = T_inv_B.view({BM_a, J * C, C});
        // Keep chunk-major [BM_a, J, C, ...] directly — ZERO permutes!
        auto U = at::bmm(T_inv_B_2d, V_pad).view({BM_j, C, Q_dim});
        auto W_mat = at::bmm(T_inv_B_2d, K_dec0_a).view({BM_j, C, R});

        auto S_chunks = S_chunks_ws.narrow(0, 0, BM_a);
        auto W_all = W_all_ws.narrow(0, 0, BM_a);
        launch_wy_stage2_fwd(
            U, W_mat, K_end_a, has_alpha ? end_dec_a.data_ptr<float>() : nullptr,
            S_cur, S_chunks, W_all, BAJ, J, M, R, Q_dim, has_alpha, true, stream
        );

        // Zero-copy shared Q_dec0_a @ S + QK_a @ W via [BM_a, C, R] @ [BM_a, R, J*Q_dim]
        auto S_pack = S_chunks.view({BM_a, R, J * Q_dim});
        auto W_pack = W_all.view({BM_a, C, J * Q_dim});
        auto Y_slot = (at::bmm(Q_dec0_a, S_pack) + at::bmm(QK_a, W_pack))
            .view({BA, M * C, J, Q_dim}).narrow(1, 0, slen);
        auto rp_sub = Rp_c.narrow(2, t0, slen).transpose(1, 2).unsqueeze(-1);  // [BA, slen, J, 1]
        Y_ass.narrow(1, t0, slen).copy_((Y_slot * rp_sub).sum(2));
    }

    S_out.copy_(S_cur);
    return {Y_ass.view({batch, ah, T, Q_dim}), S_out.view({batch, ah, J, R, Q_dim}), S_super};
}

std::vector<torch::Tensor> delta_assoc_wy_bwd(
    torch::Tensor K,       // [B, ah, T, R]
    torch::Tensor V,       // [B, ah, T, Q]
    torch::Tensor Q,       // [B, ah, T, R]
    torch::Tensor A_opt,   // [B, ah, T, R] or empty
    torch::Tensor W_beta,  // [B, ah, J, T]
    torch::Tensor R_prob,  // [B, ah, J, T]
    torch::Tensor S_super, // [BAJ, n_super, R, Q]
    torch::Tensor dY_ass,  // [B, ah, T, Q]
    torch::Tensor dS_out   // [B, ah, J, R, Q]
) {
    TORCH_CHECK(K.is_cuda() && K.scalar_type() == torch::kFloat32, "delta_assoc_wy_bwd requires CUDA float32");
    c10::impl::ExcludeDispatchKeyGuard guard_no_autocast(c10::autocast_dispatch_keyset);
    const at::cuda::CUDAGuard device_guard(K.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int C = 32;
    constexpr int SUPER_CHUNKS = 16;
    constexpr int SUPER_LEN = C * SUPER_CHUNKS;

    const int batch = K.size(0), ah = K.size(1), T = K.size(2), R = K.size(3), Q_dim = V.size(3);
    const int J = W_beta.size(2);
    const int BA = batch * ah;
    const int BAJ = BA * J;
    const int n_super = (T + SUPER_LEN - 1) / SUPER_LEN;
    const bool has_alpha = A_opt.numel() > 0;
    auto opts = K.options();

    auto dK = torch::empty({BA, T, R}, opts);
    auto dV = torch::empty({BA, T, Q_dim}, opts);
    auto dQ = torch::empty({BA, T, R}, opts);
    auto dA = has_alpha ? torch::empty({BA, T, R}, opts) : torch::empty({0}, opts);
    auto dW_beta = torch::empty({BA, J, T}, opts);
    auto dR_prob = torch::empty({BA, J, T}, opts);
    auto dS0 = torch::empty({BAJ, R, Q_dim}, opts);

    if (BAJ == 0 || T == 0 || Q_dim == 0 || R == 0) {
        if (BAJ > 0 && R > 0 && Q_dim > 0) {
            dS0.copy_(dS_out.contiguous().view({BAJ, R, Q_dim}));
        }
        return {
            dK.view({batch, ah, T, R}),
            dV.view({batch, ah, T, Q_dim}),
            dQ.view({batch, ah, T, R}),
            has_alpha ? dA.view({batch, ah, T, R}) : dA,
            dW_beta.view({batch, ah, J, T}),
            dR_prob.view({batch, ah, J, T}),
            dS0.view({batch, ah, J, R, Q_dim}),
        };
    }

    auto K_c = K.contiguous().view({BA, T, R});
    auto V_c = V.contiguous().view({BA, T, Q_dim});
    auto Q_c = Q.contiguous().view({BA, T, R});
    auto A_c = has_alpha ? A_opt.contiguous().view({BA, T, R}) : A_opt;
    auto Wb_c = W_beta.contiguous().view({BA, J, T});
    auto Rp_c = R_prob.contiguous().view({BA, J, T});
    auto S_super_c = S_super.contiguous();
    auto dY_c = dY_ass.contiguous().view({BA, T, Q_dim});
    auto dS_cur = dS_out.contiguous().view({BAJ, R, Q_dim}).clone();

    // Pre-allocate reusable superchunk workspace once across all superchunk iterations.
    const int M_max = std::min(SUPER_CHUNKS, (T + C - 1) / C);
    const int BM_a_max = BA * M_max;
    const int r_tiles = (R + 31) / 32;
    auto K_dec0_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto Q_dec0_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto K_end_a_ws = has_alpha ? torch::empty({BM_a_max, C, R}, opts) : torch::empty({0}, opts);
    auto end_dec_a_ws = has_alpha ? torch::empty({BM_a_max, R}, opts) : torch::empty({0}, opts);
    auto QK_a_ws = has_alpha ? torch::empty({BM_a_max, C, C}, opts) : torch::empty({0}, opts);
    auto KK_a_ws = has_alpha ? torch::empty({BM_a_max, C, C}, opts) : torch::empty({0}, opts);
    auto T_inv_ws = torch::empty({BM_a_max, J, C, C}, opts);
    auto T_inv_B_ws = torch::empty({BM_a_max, J, C, C}, opts);
    auto S_cur_ws = torch::empty({BAJ, R, Q_dim}, opts);
    auto S_chunks_ws = torch::empty({BM_a_max, R, J, Q_dim}, opts);
    auto W_all_ws = torch::empty({BM_a_max, C, J, Q_dim}, opts);
    auto dY_slot_ws = torch::empty({BM_a_max, C, J, Q_dim}, opts);
    auto dS_chunks_ws = torch::empty({BM_a_max, R, J, Q_dim}, opts);
    auto dW_all_ws = torch::empty({BM_a_max, J, C, Q_dim}, opts);

    for (int sc = n_super - 1; sc >= 0; --sc) {
        const int t0 = sc * SUPER_LEN;
        const int slen = std::min(SUPER_LEN, T - t0);
        const int M = (slen + C - 1) / C;
        const int BM_a = BA * M;
        const int BM_j = BM_a * J;

        torch::Tensor K_dec0_a, Q_dec0_a, K_end_a, end_dec_a, QK_a, KK_a;
        if (has_alpha) {
            K_dec0_a = K_dec0_a_ws.narrow(0, 0, BM_a);
            Q_dec0_a = Q_dec0_a_ws.narrow(0, 0, BM_a);
            K_end_a = K_end_a_ws.narrow(0, 0, BM_a);
            end_dec_a = end_dec_a_ws.narrow(0, 0, BM_a).view({BA, M, R});
            QK_a = QK_a_ws.narrow(0, 0, BM_a);
            KK_a = KK_a_ws.narrow(0, 0, BM_a);
            wy_stage1_fwd_kernel<<<BM_a, 256, 0, stream>>>(
                K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(), nullptr,
                K_dec0_a.data_ptr<float>(), Q_dec0_a.data_ptr<float>(), K_end_a.data_ptr<float>(),
                end_dec_a.data_ptr<float>(), QK_a.data_ptr<float>(), KK_a.data_ptr<float>(),
                nullptr, nullptr, T, R, t0, M
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            auto K_pad = pad_time_3d(K_c, t0, slen, M * C).view({BM_a, C, R});
            auto Q_pad = pad_time_3d(Q_c, t0, slen, M * C).view({BM_a, C, R});
            K_dec0_a = K_pad;
            Q_dec0_a = Q_pad;
            K_end_a = K_pad;
            KK_a = at::bmm(K_pad, K_pad.transpose(1, 2)).tril(-1);
            QK_a = at::bmm(Q_pad, K_pad.transpose(1, 2)).tril(0);
        }

        auto T_inv = T_inv_ws.narrow(0, 0, BM_a);
        auto T_inv_B = T_inv_B_ws.narrow(0, 0, BM_a);
        wy_solve_tinv_broadcast_kernel<<<BM_j, 32, 0, stream>>>(
            KK_a.data_ptr<float>(), Wb_c.data_ptr<float>(),
            T_inv.data_ptr<float>(), T_inv_B.data_ptr<float>(),
            J, T, t0, M
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto V_pad = pad_time_3d(V_c, t0, slen, M * C).view({BM_a, C, Q_dim});
        auto T_inv_B_2d = T_inv_B.view({BM_a, J * C, C});
        // Keep chunk-major [BM_a, J, C, ...] directly — ZERO permutes!
        auto U = at::bmm(T_inv_B_2d, V_pad).view({BM_j, C, Q_dim});
        auto W_mat = at::bmm(T_inv_B_2d, K_dec0_a).view({BM_j, C, R});
        // Replay Stage 2 forward from S_super[sc] in 1 fused CUDA kernel (zero-copy packed layout!)
        S_cur_ws.copy_(S_super_c.select(1, sc));
        auto S_chunks = S_chunks_ws.narrow(0, 0, BM_a);
        auto W_all = W_all_ws.narrow(0, 0, BM_a);
        launch_wy_stage2_fwd(
            U, W_mat, K_end_a, has_alpha ? end_dec_a.data_ptr<float>() : nullptr,
            S_cur_ws, S_chunks, W_all, BAJ, J, M, R, Q_dim, has_alpha, false, stream
        );

        // Recover Y_slot for dR_prob, and build dY_slot = dY_ass * R_prob
        auto S_pack = S_chunks.view({BM_a, R, J * Q_dim});
        auto W_pack = W_all.view({BM_a, C, J * Q_dim});
        auto Y_slot_full = (at::bmm(Q_dec0_a, S_pack) + at::bmm(QK_a, W_pack)).view({BA, M * C, J, Q_dim});
        auto dY_sub = dY_c.narrow(1, t0, slen);  // [BA, slen, Q_dim]
        auto rp_sub = Rp_c.narrow(2, t0, slen);  // [BA, J, slen]
        dR_prob.narrow(2, t0, slen).copy_(
            (Y_slot_full.narrow(1, 0, slen) * dY_sub.unsqueeze(2)).sum(-1).transpose(1, 2)
        );

        // dY_slot_pack: [BM_a, C, J * Q_dim] (zero padded for i >= clen!)
        auto dY_slot_pad = dY_slot_ws.narrow(0, 0, BM_a).view({BA, M * C, J, Q_dim});
        if (slen < M * C) {
            dY_slot_pad.narrow(1, slen, M * C - slen).zero_();
        }
        dY_slot_pad.narrow(1, 0, slen).copy_(dY_sub.unsqueeze(2) * rp_sub.transpose(1, 2).unsqueeze(-1));
        auto dY_pack = dY_slot_pad.view({BM_a, C, J * Q_dim});

        // Stage 3 backward (ZERO-COPY directly in [BM_a, R/C, J, Q_dim]!)
        auto dQ_dec0_a = at::bmm(dY_pack, S_pack.transpose(1, 2));  // [BM_a, C, R]
        auto dQK_a = at::bmm(dY_pack, W_pack.transpose(1, 2));      // [BM_a, C, C]
        auto dS_y = at::bmm(Q_dec0_a.transpose(1, 2), dY_pack);     // [BM_a, R, J * Q_dim]
        auto dW_y = at::bmm(QK_a.transpose(1, 2), dY_pack);         // [BM_a, C, J * Q_dim]

        // Stage 2 backward in 1 fused CUDA kernel + 1 batched GEMM for dK_end_a!
        auto dS_chunks = dS_chunks_ws.narrow(0, 0, BM_a);
        auto dW_all = dW_all_ws.narrow(0, 0, BM_a);
        launch_wy_stage2_bwd(
            dW_y, dS_y, K_end_a, W_mat, has_alpha ? end_dec_a.data_ptr<float>() : nullptr,
            dS_cur, dS_chunks, dW_all, BAJ, J, M, R, Q_dim, has_alpha, stream
        );
        auto dS_pack = dS_chunks.view({BM_a, R, J * Q_dim});
        auto dK_end_a = at::bmm(W_pack, dS_pack.transpose(1, 2));  // [BM_a, C, R]
        auto dEnd_dec_a = has_alpha
            ? (S_chunks * dS_chunks).view({BA, M, R, J * Q_dim}).sum(-1)
            : torch::empty({0}, opts);

        // Implicit triangular solve backward: dW_all is ALREADY chunk-major [BM_j, C, Q_dim] — ZERO permute!
        auto Z_jm = at::bmm(T_inv.view({BM_j, C, C}).transpose(1, 2), dW_all.view({BM_j, C, Q_dim}));  // [BM_j, C, Q_dim]

        auto Wb_pad = pad_time_2d(Wb_c.view({BAJ, T}), t0, slen, M * C)
            .view({BA, J, M, C}).permute({0, 2, 1, 3}).contiguous().view({BM_j, C, 1});
        auto BZ_jm = Z_jm * Wb_pad;  // [BM_j, C, Q_dim]

        // dV summed across J directly!
        auto dV_sub = BZ_jm.view({BA, M, J, C, Q_dim}).sum(2).view({BA, M * C, Q_dim});
        dV.narrow(1, t0, slen).copy_(dV_sub.narrow(1, 0, slen));

        // dK_dec0_a and dKK_a summed across J directly via [BM_a, C, J*Q_dim]!
        auto BZ_pack = BZ_jm.view({BM_a, J, C, Q_dim}).transpose(1, 2).contiguous().view({BM_a, C, J * Q_dim});
        auto dK_dec0_a = -at::bmm(BZ_pack, S_pack.transpose(1, 2));  // [BM_a, C, R]
        auto dKK_a = -at::bmm(BZ_pack, W_pack.transpose(1, 2));      // [BM_a, C, C]

        // pred_pad = K_dec0_a @ S_pack + KK_a @ W_pack -> [BM_a, C, J, Q_dim]
        auto pred_acj = (at::bmm(K_dec0_a, S_pack) + at::bmm(KK_a, W_pack)).view({BM_a, C, J, Q_dim});
        auto Z_acj = Z_jm.view({BM_a, J, C, Q_dim}).transpose(1, 2);  // zero-copy view!
        auto V_exp = V_pad.unsqueeze(2).expand({BM_a, C, J, Q_dim});
        auto dWb_pad = (Z_acj * (V_exp - pred_acj))
            .sum(-1)  // [BM_a, C, J]
            .view({BA, M * C, J}).transpose(1, 2).contiguous();  // [BA, J, M * C]
        dW_beta.narrow(2, t0, slen).copy_(dWb_pad.narrow(2, 0, slen));

        // Stage 1 backward ONLY on BA heads (16x smaller when J=16!)
        if (has_alpha) {
            const dim3 grid_bwd(BM_a, r_tiles);
            wy_stage1_bwd_kernel<<<grid_bwd, 32, 0, stream>>>(
                K_c.data_ptr<float>(), Q_c.data_ptr<float>(), A_c.data_ptr<float>(),
                dK_dec0_a.data_ptr<float>(), dQ_dec0_a.data_ptr<float>(),
                dK_end_a.view({BM_a, C, R}).data_ptr<float>(),
                dEnd_dec_a.view({BM_a, R}).data_ptr<float>(),
                dKK_a.data_ptr<float>(), dQK_a.data_ptr<float>(),
                dK.data_ptr<float>(), dQ.data_ptr<float>(), dA.data_ptr<float>(),
                T, R, t0, M
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            auto dQK_l = dQK_a.tril(0);
            auto dKK_s = dKK_a.tril(-1);
            auto dQ_sub = (dQ_dec0_a + at::bmm(dQK_l, K_dec0_a)).view({BA, M * C, R});
            auto dK_sub = (
                dK_dec0_a
                + dK_end_a.view({BM_a, C, R})
                + at::bmm(dQK_l.transpose(1, 2), Q_dec0_a)
                + at::bmm(dKK_s + dKK_s.transpose(1, 2), K_dec0_a)
            ).view({BA, M * C, R});
            dQ.narrow(1, t0, slen).copy_(dQ_sub.narrow(1, 0, slen));
            dK.narrow(1, t0, slen).copy_(dK_sub.narrow(1, 0, slen));
        }
    }

    dS0.copy_(dS_cur);
    return {
        dK.view({batch, ah, T, R}),
        dV.view({batch, ah, T, Q_dim}),
        dQ.view({batch, ah, T, R}),
        has_alpha ? dA.view({batch, ah, T, R}) : dA,
        dW_beta.view({batch, ah, J, T}),
        dR_prob.view({batch, ah, J, T}),
        dS0.view({batch, ah, J, R, Q_dim}),
    };
}

// ============================================================================
// Fused T=1 Decode Prep & Post Entry Points
// ============================================================================

std::vector<torch::Tensor> delta_t1_prep_fwd(
    torch::Tensor proj,        // [B, proj_dim]
    torch::Tensor conv_state,  // [B, 2*H_s*R, k_sz - 1] or empty
    torch::Tensor conv_w,      // [2*H_s*R, k_sz] or empty
    torch::Tensor conv_b,      // [2*H_s*R] or empty
    torch::Tensor inv_freq,    // [R/2] float32 or empty
    torch::Tensor count,       // [B] int64
    int64_t H_s, int64_t ah, int64_t R, int64_t Q_dim, int64_t k_sz,
    double beta_scale, bool has_a_alpha
) {
    TORCH_CHECK(proj.is_cuda(), "delta_t1_prep_fwd requires CUDA tensor");
    TORCH_CHECK(k_sz <= 1 || conv_state.is_contiguous(), "delta_t1_prep_fwd requires contiguous conv_state");
    const at::cuda::CUDAGuard device_guard(proj.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto proj_c = proj.contiguous();
    const int batch = proj_c.size(0);
    const int proj_dim = proj_c.size(1);
    auto f32 = proj_c.options().dtype(torch::kFloat32);

    auto sq = torch::empty({batch, H_s, R}, f32);
    auto sk = torch::empty({batch, H_s, R}, f32);
    auto sv = torch::empty({batch, H_s, Q_dim}, f32);
    auto sa = torch::empty({batch, H_s, R}, f32);
    auto sb = torch::empty({batch, H_s}, f32);
    auto ak = torch::empty({batch, ah, R}, f32);
    auto aq = torch::empty({batch, ah, R}, f32);
    auto av = torch::empty({batch, ah, Q_dim}, f32);
    auto ab = torch::empty({batch, ah}, f32);
    auto aa = has_a_alpha ? torch::empty({batch, ah, R}, f32) : torch::empty({0}, f32);

    if (batch == 0) {
        return {sq, sk, sv, sa, sb, ak, aq, av, ab, aa};
    }

    const bool has_rope = inv_freq.numel() > 0;
    const bool has_conv_b = (k_sz > 0) && (conv_b.numel() > 0);
    auto cw_c = (k_sz > 0) ? conv_w.contiguous() : conv_w;
    auto cb_c = has_conv_b ? conv_b.contiguous() : conv_b;
    auto if_c = has_rope ? inv_freq.contiguous() : inv_freq;
    auto cnt_c = count.contiguous();

    TORCH_CHECK(R >= 1 && R <= 128, "delta_t1_prep_fwd supports 1 <= R <= 128");
    const int threads = (Q_dim > 64 || R > 64) ? 128 : 64;
    const dim3 grid(batch, static_cast<unsigned int>(H_s + ah));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, proj_c.scalar_type(), "delta_t1_prep_fwd", [&] {
            delta_t1_prep_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                proj_c.data_ptr<scalar_t>(),
                (k_sz > 1) ? conv_state.data_ptr<scalar_t>() : nullptr,
                (k_sz > 0) ? cw_c.data_ptr<scalar_t>() : nullptr,
                has_conv_b ? cb_c.data_ptr<scalar_t>() : nullptr,
                has_rope ? if_c.data_ptr<float>() : nullptr,
                cnt_c.data_ptr<int64_t>(),
                sq.data_ptr<float>(), sk.data_ptr<float>(), sv.data_ptr<float>(),
                sa.data_ptr<float>(), sb.data_ptr<float>(),
                ak.data_ptr<float>(), aq.data_ptr<float>(), av.data_ptr<float>(),
                ab.data_ptr<float>(), has_a_alpha ? aa.data_ptr<float>() : nullptr,
                proj_dim, static_cast<int>(H_s), static_cast<int>(ah),
                static_cast<int>(R), static_cast<int>(Q_dim), static_cast<int>(k_sz),
                static_cast<float>(beta_scale), has_rope, has_a_alpha
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sq, sk, sv, sa, sb, ak, aq, av, ab, aa};
}

torch::Tensor delta_t1_post_fwd(
    torch::Tensor y_sem,      // [B, H_s, 1, Q] float32
    torch::Tensor y_ass,      // [B, ah, Q] float32
    torch::Tensor o_norm,     // [H_s + ah, Q] float32 or empty
    torch::Tensor o_gate_r,   // [B, (H_s + ah) * Q] out_dtype or empty
    torch::Tensor ak,         // [B, ah, R] float32
    torch::Tensor prev_key,   // [B, ah, R] float32 (mutated in-place)
    torch::Tensor count,      // [B] int64 (mutated in-place)
    torch::Tensor dtype_ref   // 0-elem/small tensor carrying output dtype
) {
    TORCH_CHECK(y_sem.is_cuda() && y_sem.scalar_type() == torch::kFloat32, "delta_t1_post_fwd requires CUDA float32");
    const at::cuda::CUDAGuard device_guard(y_sem.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = y_sem.size(0);
    const int H_s = y_sem.size(1);
    const int Q_dim = y_sem.size(3);
    const int ah = y_ass.size(1);
    const int R = ak.size(2);
    const int H_tot = H_s + ah;

    auto y_out = torch::empty({batch, 1, H_tot * Q_dim}, y_sem.options().dtype(dtype_ref.scalar_type()));
    if (batch == 0) {
        return y_out;
    }

    auto ys_c = y_sem.contiguous();
    auto ya_c = y_ass.contiguous();
    auto ak_c = ak.contiguous();
    const bool has_norm = o_norm.numel() > 0;
    const bool has_gate = o_gate_r.numel() > 0;
    auto on_c = has_norm ? o_norm.to(torch::kFloat32).contiguous() : o_norm;
    auto og_c = has_gate ? o_gate_r.to(dtype_ref.scalar_type()).contiguous() : o_gate_r;
    const int og_stride = has_gate ? static_cast<int>(og_c.stride(0)) : 0;

    const int threads = (Q_dim > 64 || ah * R > 64) ? 128 : 64;
    const dim3 grid(batch, static_cast<unsigned int>(H_tot + 1));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, dtype_ref.scalar_type(), "delta_t1_post_fwd", [&] {
            delta_t1_post_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                ys_c.data_ptr<float>(), ya_c.data_ptr<float>(),
                has_norm ? on_c.data_ptr<float>() : nullptr,
                has_gate ? og_c.data_ptr<scalar_t>() : nullptr,
                ak_c.data_ptr<float>(), prev_key.data_ptr<float>(), count.data_ptr<int64_t>(),
                y_out.data_ptr<scalar_t>(),
                H_s, ah, R, Q_dim, og_stride
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_out;
}

torch::Tensor delta_salted_route_fwd(
    torch::Tensor base_dir,  // [ah, J, R] float32 normalized
    torch::Tensor salt,      // [B] int64
    bool dual_hash,
    double scale
) {
    TORCH_CHECK(base_dir.is_cuda() && base_dir.scalar_type() == torch::kFloat32,
                "delta_salted_route_fwd requires CUDA float32 base_dir");
    TORCH_CHECK(salt.is_cuda() && salt.scalar_type() == torch::kInt64,
                "delta_salted_route_fwd requires CUDA int64 salt");
    const at::cuda::CUDAGuard device_guard(base_dir.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int batch = salt.size(0);
    const int ah = base_dir.size(0);
    const int J = base_dir.size(1);
    const int R = base_dir.size(2);
    TORCH_CHECK(R >= 1 && R <= 128, "delta_salted_route_fwd supports 1 <= R <= 128");

    auto out = torch::empty({batch, ah, J, R}, base_dir.options());
    if (batch == 0 || ah == 0 || J == 0) {
        return out;
    }

    auto bd_c = base_dir.contiguous();
    auto salt_c = salt.contiguous();
    const int threads = (R <= 32) ? 32 : ((R <= 64) ? 64 : 128);
    const dim3 grid(batch * ah, J);
    delta_salted_route_kernel<<<grid, threads, 0, stream>>>(
        bd_c.data_ptr<float>(),
        salt_c.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        ah, J, R, J / 2, dual_hash, static_cast<float>(scale)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor static_kv_decode_fwd(
    torch::Tensor q,               // [B, H, 1, D]
    torch::Tensor k_buf,           // [B, H_kv, cap, D]
    torch::Tensor v_buf,           // [B, H_kv, cap, D]
    torch::Tensor write_pos,       // [1] or [] int64 on GPU
    int64_t window_size,           // 0 for full GQA, >0 for SWA
    torch::Tensor slot_pos,        // [cap] int64 or empty
    torch::Tensor valid_mask_buf   // [B, cap] bool or empty
) {
    TORCH_CHECK(q.is_cuda() && k_buf.is_cuda() && v_buf.is_cuda(), "static_kv_decode requires CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && q.size(2) == 1, "static_kv_decode expects q [B, H, 1, D]");
    TORCH_CHECK(k_buf.dim() == 4 && v_buf.dim() == 4, "static_kv_decode expects k_buf/v_buf [B, H_kv, cap, D]");
    TORCH_CHECK(k_buf.scalar_type() == v_buf.scalar_type(), "k_buf and v_buf dtypes must match");
    TORCH_CHECK(write_pos.is_cuda() && write_pos.scalar_type() == torch::kInt64 && write_pos.numel() >= 1,
                "write_pos must be a non-empty CUDA int64 tensor");

    const at::cuda::CUDAGuard device_guard(q.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(1));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k_buf.size(1));
    const int cap = static_cast<int>(k_buf.size(2));
    TORCH_CHECK(H_kv > 0 && (H % H_kv) == 0, "H must be divisible by H_kv");
    TORCH_CHECK(D >= 1 && D <= 256, "static_kv_decode supports 1 <= D <= 256");
    TORCH_CHECK(window_size == 0 || (slot_pos.numel() >= cap && slot_pos.scalar_type() == torch::kInt64),
                "SWA static_kv_decode requires slot_pos [cap] int64");

    auto out = torch::empty_like(q);
    if (B == 0 || H == 0 || cap == 0 || D == 0) {
        out.zero_();
        return out;
    }

    auto q_c = q.contiguous();
    auto k_c = k_buf.contiguous();
    auto v_c = v_buf.contiguous();
    auto wp_c = write_pos.contiguous();
    const bool has_sp = (window_size > 0) && (slot_pos.numel() > 0);
    auto sp_c = has_sp ? slot_pos.contiguous() : slot_pos;
    const bool has_vm = valid_mask_buf.numel() > 0;
    auto vm_c = has_vm ? valid_mask_buf.to(torch::kBool).contiguous() : valid_mask_buf;

    const int BH = B * H;
    const int q_dt = scalar_type_to_tag(q_c.scalar_type());

    // Static split-KV heuristic (independent of write_pos -> 100% CUDA-Graph-safe)
    int num_splits = 1;
    if (cap > 256) {
        const int max_by_cap = std::min(32, (cap + 127) / 128);
        const int want = (64 + BH - 1) / std::max(1, BH);
        num_splits = std::max(1, std::min(max_by_cap, want));
        if (cap >= 2048 && num_splits < 4) {
            num_splits = std::min(max_by_cap, 4);
        }
    }

    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto part_o = (num_splits > 1) ? torch::empty({BH, num_splits, D}, f32_opts) : torch::empty({0}, f32_opts);
    auto part_m = (num_splits > 1) ? torch::empty({BH, num_splits}, f32_opts) : torch::empty({0}, f32_opts);
    auto part_l = (num_splits > 1) ? torch::empty({BH, num_splits}, f32_opts) : torch::empty({0}, f32_opts);

    const dim3 grid(BH, num_splits);
    const int64_t* sp_ptr = has_sp ? sp_c.data_ptr<int64_t>() : nullptr;
    const bool* vm_ptr = has_vm ? vm_c.data_ptr<bool>() : nullptr;
    float* po_ptr = (num_splits > 1) ? part_o.data_ptr<float>() : nullptr;
    float* pm_ptr = (num_splits > 1) ? part_m.data_ptr<float>() : nullptr;
    float* pl_ptr = (num_splits > 1) ? part_l.data_ptr<float>() : nullptr;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, k_c.scalar_type(), "static_kv_decode_fwd", [&] {
            if (D <= 64) {
                static_kv_decode_split_kernel<scalar_t, 2><<<grid, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr<scalar_t>(), v_c.data_ptr<scalar_t>(),
                    wp_c.data_ptr<int64_t>(), sp_ptr, vm_ptr,
                    out.data_ptr(), po_ptr, pm_ptr, pl_ptr,
                    H, H_kv, cap, D, static_cast<int>(window_size), num_splits, q_dt
                );
            } else if (D <= 128) {
                static_kv_decode_split_kernel<scalar_t, 4><<<grid, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr<scalar_t>(), v_c.data_ptr<scalar_t>(),
                    wp_c.data_ptr<int64_t>(), sp_ptr, vm_ptr,
                    out.data_ptr(), po_ptr, pm_ptr, pl_ptr,
                    H, H_kv, cap, D, static_cast<int>(window_size), num_splits, q_dt
                );
            } else {
                static_kv_decode_split_kernel<scalar_t, 8><<<grid, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr<scalar_t>(), v_c.data_ptr<scalar_t>(),
                    wp_c.data_ptr<int64_t>(), sp_ptr, vm_ptr,
                    out.data_ptr(), po_ptr, pm_ptr, pl_ptr,
                    H, H_kv, cap, D, static_cast<int>(window_size), num_splits, q_dt
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (num_splits > 1) {
        const int red_threads = ((D + 31) / 32) * 32;
        static_kv_decode_reduce_kernel<<<BH, red_threads, 0, stream>>>(
            po_ptr, pm_ptr, pl_ptr, out.data_ptr(), num_splits, D, q_dt
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
"""

_CPP_DECL = """
std::vector<torch::Tensor> delta_step_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0
);
torch::Tensor delta_step_inplace_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_mem, int64_t head_offset
);
torch::Tensor delta_assoc_sparse_inplace_fwd(
    torch::Tensor K_w, torch::Tensor V, torch::Tensor Q_in, torch::Tensor A_opt,
    torch::Tensor w_idx, torch::Tensor w_beta, torch::Tensor r_idx, torch::Tensor r_probs,
    torch::Tensor S_mem, int64_t head_offset, int64_t J
);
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
std::vector<torch::Tensor> delta_scan_wy_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S0,
    bool save_chk, bool return_pred
);
std::vector<torch::Tensor> delta_scan_wy_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A, torch::Tensor B, torch::Tensor S_super,
    torch::Tensor dY, torch::Tensor dS_out, torch::Tensor dP_opt
);
std::vector<torch::Tensor> delta_assoc_wy_fwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A_opt, torch::Tensor W_beta, torch::Tensor R_prob,
    torch::Tensor S0, bool save_chk
);
std::vector<torch::Tensor> delta_assoc_wy_bwd(
    torch::Tensor K, torch::Tensor V, torch::Tensor Q,
    torch::Tensor A_opt, torch::Tensor W_beta, torch::Tensor R_prob,
    torch::Tensor S_super, torch::Tensor dY_ass, torch::Tensor dS_out
);
std::vector<torch::Tensor> delta_t1_prep_fwd(
    torch::Tensor proj, torch::Tensor conv_state, torch::Tensor conv_w,
    torch::Tensor conv_b, torch::Tensor inv_freq, torch::Tensor count,
    int64_t H_s, int64_t ah, int64_t R, int64_t Q_dim, int64_t k_sz,
    double beta_scale, bool has_a_alpha
);
torch::Tensor delta_t1_post_fwd(
    torch::Tensor y_sem, torch::Tensor y_ass, torch::Tensor o_norm,
    torch::Tensor o_gate_r, torch::Tensor ak, torch::Tensor prev_key,
    torch::Tensor count, torch::Tensor dtype_ref
);
torch::Tensor delta_salted_route_fwd(
    torch::Tensor base_dir, torch::Tensor salt, bool dual_hash, double scale
);
torch::Tensor static_kv_decode_fwd(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor write_pos, int64_t window_size,
    torch::Tensor slot_pos, torch::Tensor valid_mask_buf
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
            name="shrf_delta_cuda_v6_audit",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SOURCE],
            functions=[
                "delta_step_fwd",
                "delta_step_inplace_fwd",
                "delta_assoc_sparse_inplace_fwd",
                "delta_scan_fwd",
                "delta_scan_bwd",
                "delta_scan_wy_fwd",
                "delta_scan_wy_bwd",
                "delta_assoc_wy_fwd",
                "delta_assoc_wy_bwd",
                "delta_t1_prep_fwd",
                "delta_t1_post_fwd",
                "delta_salted_route_fwd",
                "static_kv_decode_fwd",
            ],
            extra_cuda_cflags=extra_cuda,
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover - graceful fallback when toolchain unavailable
        warnings.warn(f"Falling back to PyTorch delta_scan (CUDA build failed: {exc})", RuntimeWarning, stacklevel=2)
        return None


_HAS_TORCH_LIBRARY_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _HAS_TORCH_LIBRARY_CUSTOM_OP:
    @torch.library.custom_op("shrf::delta_scan_op", mutates_args=())
    def _delta_scan_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        y, s_out, s_chk = mod.delta_scan_fwd(k, v, q, alpha, beta, state, save_chk)
        return y, s_out, s_chk

    @_delta_scan_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, heads, length, r = k.shape
        q_dim = v.shape[-1]
        bh = batch * heads
        outer_chk = 16 if r <= 16 else (32 if r <= 32 else 64)
        n_chk = (length + outer_chk - 1) // outer_chk if save_chk else 0
        y = k.new_empty((batch, heads, length, q_dim))
        s_out = k.new_empty((batch, heads, r, q_dim))
        s_chk = k.new_empty((bh, n_chk, r, q_dim)) if save_chk else k.new_empty((0,))
        return y, s_out, s_chk

    @torch.library.custom_op("shrf::delta_scan_bwd_op", mutates_args=())
    def _delta_scan_bwd_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_chk: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        dk, dv, dq, da, db, ds0 = mod.delta_scan_bwd(k, v, q, alpha, beta, s_chk, dy, ds_out)
        return dk, dv, dq, da, db, ds0

    @_delta_scan_bwd_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_chk: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0_shape = (k.shape[0], k.shape[1], k.shape[3], v.shape[-1])
        return (
            k.new_empty(k.shape),
            v.new_empty(v.shape),
            q.new_empty(q.shape),
            alpha.new_empty(alpha.shape),
            beta.new_empty(beta.shape),
            k.new_empty(s0_shape),
        )

    def _delta_scan_setup_context(ctx, inputs, output):
        k, v, q, alpha, beta, _state, save_chk = inputs
        _y, _s_out, s_chk = output
        if save_chk:
            ctx.save_for_backward(k, v, q, alpha, beta, s_chk)

    def _delta_scan_backward(ctx, grad_y, grad_s, grad_chk):
        del grad_chk
        k, v, q, alpha, beta, s_chk = ctx.saved_tensors
        dy = torch.zeros_like(v) if grad_y is None else grad_y.to(torch.float32)
        ds = (
            torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1]))
            if grad_s is None else grad_s.to(torch.float32)
        )
        dk, dv, dq, da, db, ds0 = torch.ops.shrf.delta_scan_bwd_op(k, v, q, alpha, beta, s_chk, dy, ds)
        return dk, dv, dq, da, db, ds0, None

    _delta_scan_op.register_autograd(_delta_scan_backward, setup_context=_delta_scan_setup_context)

    @torch.library.custom_op("shrf::delta_scan_wy_op", mutates_args=())
    def _delta_scan_wy_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
        return_pred: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        y, s_out, s_super, p_out = mod.delta_scan_wy_fwd(k, v, q, alpha, beta, state, save_chk, return_pred)
        return y, s_out, s_super, p_out

    @_delta_scan_wy_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
        return_pred: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, heads, length, r = k.shape
        q_dim = v.shape[-1]
        bh = batch * heads
        super_len = _WY_C * _WY_SUPER_CHUNKS
        n_super = (length + super_len - 1) // super_len if save_chk else 0
        y = k.new_empty((batch, heads, length, q_dim))
        s_out = k.new_empty((batch, heads, r, q_dim))
        s_super = k.new_empty((bh, n_super, r, q_dim)) if save_chk else k.new_empty((0,))
        p_out = k.new_empty((batch, heads, length, q_dim)) if return_pred else k.new_empty((0,))
        return y, s_out, s_super, p_out

    @torch.library.custom_op("shrf::delta_scan_wy_bwd_op", mutates_args=())
    def _delta_scan_wy_bwd_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_super: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
        dp_opt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        dk, dv, dq, da, db, ds0 = mod.delta_scan_wy_bwd(k, v, q, alpha, beta, s_super, dy, ds_out, dp_opt)
        return dk, dv, dq, da, db, ds0

    @_delta_scan_wy_bwd_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_super: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
        dp_opt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0_shape = (k.shape[0], k.shape[1], k.shape[3], v.shape[-1])
        return (
            k.new_empty(k.shape),
            v.new_empty(v.shape),
            q.new_empty(q.shape),
            alpha.new_empty(alpha.shape),
            beta.new_empty(beta.shape),
            k.new_empty(s0_shape),
        )

    def _delta_scan_wy_setup_context(ctx, inputs, output):
        k, v, q, alpha, beta, _state, save_chk, _return_pred = inputs
        _y, _s_out, s_super, _p_out = output
        if save_chk:
            ctx.save_for_backward(k, v, q, alpha, beta, s_super)

    def _delta_scan_wy_backward(ctx, grad_y, grad_s, grad_super, grad_p):
        del grad_super
        k, v, q, alpha, beta, s_super = ctx.saved_tensors
        dy = torch.zeros_like(v) if grad_y is None else grad_y.to(torch.float32)
        ds = (
            torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1]))
            if grad_s is None else grad_s.to(torch.float32)
        )
        dp = k.new_empty((0,)) if grad_p is None else grad_p.to(torch.float32)
        dk, dv, dq, da, db, ds0 = torch.ops.shrf.delta_scan_wy_bwd_op(k, v, q, alpha, beta, s_super, dy, ds, dp)
        return dk, dv, dq, da, db, ds0, None, None

    _delta_scan_wy_op.register_autograd(_delta_scan_wy_backward, setup_context=_delta_scan_wy_setup_context)

    @torch.library.custom_op("shrf::delta_assoc_wy_op", mutates_args=())
    def _delta_assoc_wy_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        a_opt: torch.Tensor,
        w_beta: torch.Tensor,
        r_prob: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        y, s_out, s_super = mod.delta_assoc_wy_fwd(k, v, q, a_opt, w_beta, r_prob, state, save_chk)
        return y, s_out, s_super

    @_delta_assoc_wy_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        a_opt: torch.Tensor,
        w_beta: torch.Tensor,
        r_prob: torch.Tensor,
        state: torch.Tensor,
        save_chk: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, ah, length, r = k.shape
        q_dim = v.shape[-1]
        slots = w_beta.shape[2]
        super_len = _WY_C * _WY_SUPER_CHUNKS
        n_super = (length + super_len - 1) // super_len if save_chk else 0
        y = k.new_empty((batch, ah, length, q_dim))
        s_out = k.new_empty((batch, ah, slots, r, q_dim))
        s_super = k.new_empty((batch * ah * slots, n_super, r, q_dim)) if save_chk else k.new_empty((0,))
        return y, s_out, s_super

    @torch.library.custom_op("shrf::delta_assoc_wy_bwd_op", mutates_args=())
    def _delta_assoc_wy_bwd_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        a_opt: torch.Tensor,
        w_beta: torch.Tensor,
        r_prob: torch.Tensor,
        s_super: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        dk, dv, dq, da, dwb, drp, ds0 = mod.delta_assoc_wy_bwd(
            k, v, q, a_opt, w_beta, r_prob, s_super, dy, ds_out,
        )
        return dk, dv, dq, da, dwb, drp, ds0

    @_delta_assoc_wy_bwd_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        a_opt: torch.Tensor,
        w_beta: torch.Tensor,
        r_prob: torch.Tensor,
        s_super: torch.Tensor,
        dy: torch.Tensor,
        ds_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, ah, _, r = k.shape
        q_dim = v.shape[-1]
        slots = w_beta.shape[2]
        da = a_opt.new_empty(a_opt.shape) if a_opt.numel() > 0 else k.new_empty((0,))
        return (
            k.new_empty(k.shape),
            v.new_empty(v.shape),
            q.new_empty(q.shape),
            da,
            w_beta.new_empty(w_beta.shape),
            r_prob.new_empty(r_prob.shape),
            k.new_empty((batch, ah, slots, r, q_dim)),
        )

    def _delta_assoc_wy_setup_context(ctx, inputs, output):
        k, v, q, a_opt, w_beta, r_prob, _state, save_chk = inputs
        _y, _s_out, s_super = output
        if save_chk:
            ctx.save_for_backward(k, v, q, a_opt, w_beta, r_prob, s_super)
            ctx.has_alpha = a_opt.numel() > 0

    def _delta_assoc_wy_backward(ctx, grad_y, grad_s, grad_super):
        del grad_super
        k, v, q, a_opt, w_beta, r_prob, s_super = ctx.saved_tensors
        dy = torch.zeros_like(v) if grad_y is None else grad_y.to(torch.float32)
        if grad_s is None:
            ds = k.new_zeros((k.shape[0], k.shape[1], w_beta.shape[2], k.shape[3], v.shape[-1]))
        else:
            ds = grad_s.to(torch.float32)
        dk, dv, dq, da, dwb, drp, ds0 = torch.ops.shrf.delta_assoc_wy_bwd_op(
            k, v, q, a_opt, w_beta, r_prob, s_super, dy, ds,
        )
        return dk, dv, dq, (da if ctx.has_alpha else None), dwb, drp, ds0, None

    _delta_assoc_wy_op.register_autograd(_delta_assoc_wy_backward, setup_context=_delta_assoc_wy_setup_context)

    @torch.library.custom_op("shrf::delta_step_op", mutates_args=())
    def _delta_step_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        y, s_out = mod.delta_step_fwd(k, v, q, alpha, beta, state)
        return y, s_out

    @_delta_step_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, heads, r = k.shape
        q_dim = v.shape[-1]
        return k.new_empty((batch, heads, 1, q_dim)), k.new_empty((batch, heads, r, q_dim))

    @torch.library.custom_op("shrf::delta_step_inplace_op", mutates_args=("s_mem",))
    def _delta_step_inplace_op(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_mem: torch.Tensor,
        head_offset: int,
    ) -> torch.Tensor:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        return mod.delta_step_inplace_fwd(k, v, q, alpha, beta, s_mem, head_offset)

    @_delta_step_inplace_op.register_fake
    def _(
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s_mem: torch.Tensor,
        head_offset: int,
    ) -> torch.Tensor:
        return k.new_empty((k.shape[0], k.shape[1], 1, v.shape[-1]))

    @torch.library.custom_op("shrf::delta_assoc_sparse_inplace_op", mutates_args=("s_mem",))
    def _delta_assoc_sparse_inplace_op(
        k_w: torch.Tensor,
        v: torch.Tensor,
        q_in: torch.Tensor,
        a_opt: torch.Tensor,
        w_idx: torch.Tensor,
        w_beta: torch.Tensor,
        r_idx: torch.Tensor,
        r_probs: torch.Tensor,
        s_mem: torch.Tensor,
        head_offset: int,
        slots: int,
    ) -> torch.Tensor:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        return mod.delta_assoc_sparse_inplace_fwd(
            k_w, v, q_in, a_opt, w_idx, w_beta, r_idx, r_probs, s_mem, head_offset, slots,
        )

    @_delta_assoc_sparse_inplace_op.register_fake
    def _(
        k_w: torch.Tensor,
        v: torch.Tensor,
        q_in: torch.Tensor,
        a_opt: torch.Tensor,
        w_idx: torch.Tensor,
        w_beta: torch.Tensor,
        r_idx: torch.Tensor,
        r_probs: torch.Tensor,
        s_mem: torch.Tensor,
        head_offset: int,
        slots: int,
    ) -> torch.Tensor:
        return k_w.new_empty((k_w.shape[0], k_w.shape[1], v.shape[-1]))

    @torch.library.custom_op("shrf::delta_t1_prep_op", mutates_args=("conv_state",))
    def _delta_t1_prep_op(
        proj: torch.Tensor,
        conv_state: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor,
        inv_freq: torch.Tensor,
        count: torch.Tensor,
        h_s: int,
        ah: int,
        r: int,
        q_dim: int,
        k_sz: int,
        beta_scale: float,
        has_a_alpha: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        out = mod.delta_t1_prep_fwd(
            proj, conv_state, conv_w, conv_b, inv_freq, count,
            h_s, ah, r, q_dim, k_sz, beta_scale, has_a_alpha,
        )
        return tuple(out)

    @_delta_t1_prep_op.register_fake
    def _(
        proj: torch.Tensor,
        conv_state: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor,
        inv_freq: torch.Tensor,
        count: torch.Tensor,
        h_s: int,
        ah: int,
        r: int,
        q_dim: int,
        k_sz: int,
        beta_scale: float,
        has_a_alpha: bool,
    ):
        b = proj.shape[0]
        f32 = {"dtype": torch.float32}
        return (
            proj.new_empty((b, h_s, r), **f32),
            proj.new_empty((b, h_s, r), **f32),
            proj.new_empty((b, h_s, q_dim), **f32),
            proj.new_empty((b, h_s, r), **f32),
            proj.new_empty((b, h_s), **f32),
            proj.new_empty((b, ah, r), **f32),
            proj.new_empty((b, ah, r), **f32),
            proj.new_empty((b, ah, q_dim), **f32),
            proj.new_empty((b, ah), **f32),
            proj.new_empty((b, ah, r), **f32) if has_a_alpha else proj.new_empty((0,), **f32),
        )

    @torch.library.custom_op("shrf::delta_t1_post_op", mutates_args=("prev_key", "count"))
    def _delta_t1_post_op(
        y_sem: torch.Tensor,
        y_ass: torch.Tensor,
        o_norm: torch.Tensor,
        o_gate_r: torch.Tensor,
        ak: torch.Tensor,
        prev_key: torch.Tensor,
        count: torch.Tensor,
        dtype_ref: torch.Tensor,
    ) -> torch.Tensor:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        return mod.delta_t1_post_fwd(y_sem, y_ass, o_norm, o_gate_r, ak, prev_key, count, dtype_ref)

    @_delta_t1_post_op.register_fake
    def _(
        y_sem: torch.Tensor,
        y_ass: torch.Tensor,
        o_norm: torch.Tensor,
        o_gate_r: torch.Tensor,
        ak: torch.Tensor,
        prev_key: torch.Tensor,
        count: torch.Tensor,
        dtype_ref: torch.Tensor,
    ) -> torch.Tensor:
        return y_sem.new_empty(
            (y_sem.shape[0], 1, (y_sem.shape[1] + y_ass.shape[1]) * y_sem.shape[3]),
            dtype=dtype_ref.dtype,
        )

    @torch.library.custom_op("shrf::delta_salted_route_op", mutates_args=())
    def _delta_salted_route_op(
        base_dir: torch.Tensor,
        salt: torch.Tensor,
        dual_hash: bool,
        scale: float,
    ) -> torch.Tensor:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        return mod.delta_salted_route_fwd(base_dir, salt, dual_hash, scale)

    @_delta_salted_route_op.register_fake
    def _(
        base_dir: torch.Tensor,
        salt: torch.Tensor,
        dual_hash: bool,
        scale: float,
    ) -> torch.Tensor:
        return base_dir.new_empty((salt.shape[0], base_dir.shape[0], base_dir.shape[1], base_dir.shape[2]))

    @torch.library.custom_op("shrf::static_kv_decode_op", mutates_args=())
    def _static_kv_decode_op(
        q: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        write_pos: torch.Tensor,
        window_size: int,
        slot_pos: torch.Tensor,
        valid_mask_buf: torch.Tensor,
    ) -> torch.Tensor:
        mod = get_delta_cuda_module()
        if mod is None:
            raise RuntimeError("CUDA delta module unavailable")
        return mod.static_kv_decode_fwd(
            q, k_buf, v_buf, write_pos, window_size, slot_pos, valid_mask_buf,
        )

    @_static_kv_decode_op.register_fake
    def _(
        q: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        write_pos: torch.Tensor,
        window_size: int,
        slot_pos: torch.Tensor,
        valid_mask_buf: torch.Tensor,
    ) -> torch.Tensor:
        return q.new_empty(q.shape)
else:  # pragma: no cover - fallback for PyTorch < 2.4 without torch.library.custom_op
    class _DeltaScanFallbackFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, k, v, q, alpha, beta, state, save_chk):
            mod = get_delta_cuda_module()
            y, s_out, s_chk = mod.delta_scan_fwd(k, v, q, alpha, beta, state, save_chk)
            if save_chk:
                ctx.save_for_backward(k, v, q, alpha, beta, s_chk)
            return y, s_out

        @staticmethod
        def backward(ctx, grad_y, grad_s):
            k, v, q, alpha, beta, s_chk = ctx.saved_tensors
            dy = torch.zeros_like(v) if grad_y is None else grad_y
            ds = (
                torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1]))
                if grad_s is None else grad_s
            )
            mod = get_delta_cuda_module()
            dk, dv, dq, da, db, ds0 = mod.delta_scan_bwd(k, v, q, alpha, beta, s_chk, dy, ds)
            return dk, dv, dq, da, db, ds0, None

    class _DeltaScanWYFallbackFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, k, v, q, alpha, beta, state, save_chk, return_pred):
            mod = get_delta_cuda_module()
            y, s_out, s_super, p_out = mod.delta_scan_wy_fwd(k, v, q, alpha, beta, state, save_chk, return_pred)
            if save_chk:
                ctx.save_for_backward(k, v, q, alpha, beta, s_super)
            return y, s_out, p_out

        @staticmethod
        def backward(ctx, grad_y, grad_s, grad_p):
            k, v, q, alpha, beta, s_super = ctx.saved_tensors
            dy = torch.zeros_like(v) if grad_y is None else grad_y
            ds = (
                torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1]))
                if grad_s is None else grad_s
            )
            dp = k.new_empty((0,)) if grad_p is None else grad_p
            mod = get_delta_cuda_module()
            dk, dv, dq, da, db, ds0 = mod.delta_scan_wy_bwd(k, v, q, alpha, beta, s_super, dy, ds, dp)
            return dk, dv, dq, da, db, ds0, None, None

    class _DeltaAssocWYFallbackFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, k, v, q, a_opt, w_beta, r_prob, state, save_chk):
            mod = get_delta_cuda_module()
            y, s_out, s_super = mod.delta_assoc_wy_fwd(k, v, q, a_opt, w_beta, r_prob, state, save_chk)
            if save_chk:
                ctx.save_for_backward(k, v, q, a_opt, w_beta, r_prob, s_super)
                ctx.has_alpha = a_opt.numel() > 0
            return y, s_out

        @staticmethod
        def backward(ctx, grad_y, grad_s):
            k, v, q, a_opt, w_beta, r_prob, s_super = ctx.saved_tensors
            dy = torch.zeros_like(v) if grad_y is None else grad_y
            ds = (
                k.new_zeros((k.shape[0], k.shape[1], w_beta.shape[2], k.shape[3], v.shape[-1]))
                if grad_s is None else grad_s
            )
            mod = get_delta_cuda_module()
            dk, dv, dq, da, dwb, drp, ds0 = mod.delta_assoc_wy_bwd(
                k, v, q, a_opt, w_beta, r_prob, s_super, dy, ds,
            )
            return dk, dv, dq, (da if ctx.has_alpha else None), dwb, drp, ds0, None


_assume_constant = (
    torch._dynamo.assume_constant_result
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "assume_constant_result")
    else (lambda fn: fn)
)


@_assume_constant
def _cuda_module_available() -> bool:
    return get_delta_cuda_module() is not None


_SM_COUNT_CACHE: dict[int, int] = {}


def _cuda_sm_count(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 16
    idx = 0 if device.index is None else int(device.index)
    cached = _SM_COUNT_CACHE.get(idx)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        return 16
    try:
        cnt = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    except Exception:
        cnt = 16
    _SM_COUNT_CACHE[idx] = cnt
    return cnt


def _should_use_wy_scan(k: torch.Tensor, v: torch.Tensor, *, return_pred: bool = False) -> bool:
    """Dispatch large-state or low-BH long-sequence scans to Chunkwise WY GEMMs where faster."""
    length = k.shape[2]
    r = k.shape[3]
    q_dim = v.shape[-1]
    if return_pred:
        return length >= 2 and r <= 128
    if q_dim > 128 or r > 64:
        return length >= 2 and r <= 128
    if r >= 32:
        return length >= 64
    bh = k.shape[0] * k.shape[1]
    return length >= 256 and bh < _cuda_sm_count(k.device)


def is_cuda_static_kv_decode_available() -> bool:
    """Return True if the CUDA FlashDecoding static KV-cache kernel is compiled and ready."""
    return _cuda_module_available()


def cuda_static_kv_decode(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    write_pos: torch.Tensor,
    window_size: int = 0,
    slot_pos: torch.Tensor | None = None,
    valid_mask_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe split-KV FlashDecoding over static GQA/SWA buffers with zero host syncs.

    Args:
        q: ``[B, H, 1, D]`` query tensor (``D <= 256``).
        k_buf: ``[B, H_kv, cap, D]`` static key cache buffer.
        v_buf: ``[B, H_kv, cap, D]`` static value cache buffer.
        write_pos: ``[1]`` (or scalar) GPU ``int64`` tensor holding the newest written token index.
        window_size: ``0`` for full causal GQA (`0..write_pos`), ``> 0`` for SWA ring buffer.
        slot_pos: optional ``[cap]`` GPU ``int64`` ring-slot positions (required when ``window_size > 0``).
        valid_mask_buf: optional ``[B, cap]`` GPU ``bool`` validity mask (for left-padded prompts).
    """
    sp = q.new_empty((0,), dtype=torch.long) if slot_pos is None else slot_pos
    vm = q.new_empty((0,), dtype=torch.bool) if valid_mask_buf is None else valid_mask_buf
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.static_kv_decode_op(q, k_buf, v_buf, write_pos, int(window_size), sp, vm)
    return get_delta_cuda_module().static_kv_decode_fwd(q, k_buf, v_buf, write_pos, int(window_size), sp, vm)


def cuda_delta_scan_available(k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None) -> bool:
    """Return True if shapes, dtype, and device qualify for the fused float32 CUDA scan."""
    if not k.is_cuda or k.shape[-1] > 128 or k.shape[2] <= 1:
        return False
    if v.shape[-1] > 128 and k.shape[2] < 2:
        return False
    if k.dtype != torch.float32 or v.dtype != torch.float32 or (state is not None and state.dtype != torch.float32):
        return False
    return _cuda_module_available()


def cuda_delta_assoc_wy_available(
    k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None
) -> bool:
    """Return True if shapes, dtype, and device qualify for broadcasted associative WY CUDA scan."""
    if not k.is_cuda or k.shape[-1] > 128 or k.shape[2] <= 1:
        return False
    if k.dtype != torch.float32 or v.dtype != torch.float32 or (state is not None and state.dtype != torch.float32):
        return False
    return _cuda_module_available()


def cuda_delta_step_available(k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None) -> bool:
    """Return True if shapes, dtype, and device qualify for the fused float32 single-step kernel."""
    if not k.is_cuda or k.shape[-1] > 128 or v.shape[-1] > 128:
        return False
    if k.dtype != torch.float32 or v.dtype != torch.float32 or (state is not None and state.dtype != torch.float32):
        return False
    return _cuda_module_available()


def cuda_delta_step(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused single-step CUDA forward kernel for float32 [B, H, r/q] inputs."""
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_step_op(k, v, q, alpha, beta, state)
    y, s_out = get_delta_cuda_module().delta_step_fwd(k, v, q, alpha, beta, state)
    return y, s_out


def cuda_delta_step_inplace(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s_mem: torch.Tensor,
    head_offset: int = 0,
) -> torch.Tensor:
    """Run in-place single-step CUDA forward kernel mutating s_mem[:, head_offset:head_offset+H]."""
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_step_inplace_op(k, v, q, alpha, beta, s_mem, head_offset)
    return get_delta_cuda_module().delta_step_inplace_fwd(k, v, q, alpha, beta, s_mem, head_offset)


def cuda_delta_assoc_sparse_inplace(
    k_w: torch.Tensor,
    v: torch.Tensor,
    q_in: torch.Tensor,
    a_opt: torch.Tensor | None,
    w_idx: torch.Tensor,
    w_beta: torch.Tensor,
    r_idx: torch.Tensor,
    r_probs: torch.Tensor,
    s_mem: torch.Tensor,
    head_offset: int,
    slots: int,
) -> torch.Tensor:
    """Run fused sparse top-k associative step mutating s_mem[:, head_offset:head_offset+ah*slots]."""
    a_arg = k_w.new_empty((0,)) if a_opt is None else a_opt
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_assoc_sparse_inplace_op(
            k_w, v, q_in, a_arg, w_idx, w_beta, r_idx, r_probs, s_mem, head_offset, slots,
        )
    return get_delta_cuda_module().delta_assoc_sparse_inplace_fwd(
        k_w, v, q_in, a_arg, w_idx, w_beta, r_idx, r_probs, s_mem, head_offset, slots,
    )


def cuda_delta_t1_prep(
    proj: torch.Tensor,
    conv_state: torch.Tensor | None,
    conv_w: torch.Tensor | None,
    conv_b: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    count: torch.Tensor,
    h_s: int,
    ah: int,
    r: int,
    q_dim: int,
    k_sz: int,
    beta_scale: float,
    has_a_alpha: bool,
):
    """Run fused T=1 projection prep (short_conv + SiLU + L2 norm + RoPE + sigmoid + conv shift)."""
    empty_p = proj.new_empty((0,))
    empty_f = proj.new_empty((0,), dtype=torch.float32)
    cs = empty_p if conv_state is None else conv_state
    cw = empty_p if conv_w is None else conv_w
    cb = empty_p if conv_b is None else conv_b
    inf = empty_f if inv_freq is None else inv_freq
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_t1_prep_op(
            proj, cs, cw, cb, inf, count, h_s, ah, r, q_dim, k_sz, float(beta_scale), bool(has_a_alpha),
        )
    return tuple(
        get_delta_cuda_module().delta_t1_prep_fwd(
            proj, cs, cw, cb, inf, count, h_s, ah, r, q_dim, k_sz, float(beta_scale), bool(has_a_alpha),
        )
    )


def cuda_delta_t1_post(
    y_sem: torch.Tensor,
    y_ass: torch.Tensor,
    o_norm: torch.Tensor | None,
    o_gate_r: torch.Tensor | None,
    ak: torch.Tensor,
    prev_key: torch.Tensor,
    count: torch.Tensor,
    dtype_ref: torch.Tensor,
) -> torch.Tensor:
    """Run fused T=1 output concat + per-head RMSNorm + output gate + in-place prev_key & count update."""
    on = y_sem.new_empty((0,)) if o_norm is None else o_norm
    og = dtype_ref.new_empty((0,)) if o_gate_r is None else o_gate_r
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_t1_post_op(y_sem, y_ass, on, og, ak, prev_key, count, dtype_ref)
    return get_delta_cuda_module().delta_t1_post_fwd(y_sem, y_ass, on, og, ak, prev_key, count, dtype_ref)


_FP16_GEMM_FASTER_CACHE: dict[int, bool] = {}


def cuda_fp16_gemm_faster(device: torch.device) -> bool:
    """Empirically detect once per CUDA device whether FP16 GEMM beats FP32 SGEMM.

    Tensor-Core GPUs (RTX 20/30/40, T4, L4, A100, H100) return True (FP16 3x-8x faster).
    Non-Tensor-Core GPUs (e.g. GTX 1650/1660 TU117/TU116, Pascal) where cuBLAS FP16 GEMM
    falls back slower than FP32 SGEMM return False so FP16-AMP avoids counterproductive
    FP32->FP16->FP32 double-casts on large training GEMMs.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return True
    idx = 0 if device.index is None else int(device.index)
    cached = _FP16_GEMM_FASTER_CACHE.get(idx)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return True
    try:
        with torch.inference_mode(False), torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            a32 = torch.randn((512, 512), device=device, dtype=torch.float32)
            b32 = torch.randn((512, 512), device=device, dtype=torch.float32)
            a16 = a32.half()
            b16 = b32.half()
            for _ in range(3):
                torch.mm(a32, b32)
                torch.mm(a16, b16)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(6):
                torch.mm(a32, b32)
            ev1.record()
            for _ in range(6):
                torch.mm(a16, b16)
            ev2.record()
            ev2.synchronize()
            t32 = ev0.elapsed_time(ev1)
            t16 = ev1.elapsed_time(ev2)
            faster = bool(t16 <= t32 * 1.1)
    except Exception:  # pragma: no cover - defensive fallback
        faster = True
    _FP16_GEMM_FASTER_CACHE[idx] = faster
    return faster


def cuda_delta_salted_route(
    base_dir: torch.Tensor,
    salt: torch.Tensor,
    dual_hash: bool,
    scale: float,
) -> torch.Tensor:
    """Run fused CUDA 3-round overlapping-WHT SORF transform on normalized [ah, J, R] anchors."""
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        return torch.ops.shrf.delta_salted_route_op(base_dir, salt, bool(dual_hash), float(scale))
    return get_delta_cuda_module().delta_salted_route_fwd(base_dir, salt, bool(dual_hash), float(scale))


def cuda_delta_scan_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    return_pred: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run superchunked Chunkwise WY CUDA forward/backward for float32 inputs [B, H, T, r/q]."""
    save_chk = torch.is_grad_enabled() and any(
        t.requires_grad for t in (k, v, q, alpha, beta, state)
    )
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        y, s_out, _, p_out = torch.ops.shrf.delta_scan_wy_op(
            k, v, q, alpha, beta, state, save_chk, return_pred,
        )
    else:
        y, s_out, p_out = _DeltaScanWYFallbackFn.apply(
            k, v, q, alpha, beta, state, save_chk, return_pred,
        )
    if return_pred:
        return y, s_out, p_out
    return y, s_out


def cuda_delta_assoc_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    a_opt: torch.Tensor | None,
    w_beta: torch.Tensor,
    r_prob: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run broadcasted superchunked WY associative scan without J-fold K/V/Q/A/Y expansion."""
    save_chk = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (k, v, q, a_opt, w_beta, r_prob, state)
    )
    a_arg = k.new_empty((0,)) if a_opt is None else a_opt
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        y_ass, s_out, _ = torch.ops.shrf.delta_assoc_wy_op(k, v, q, a_arg, w_beta, r_prob, state, save_chk)
    else:
        y_ass, s_out = _DeltaAssocWYFallbackFn.apply(k, v, q, a_arg, w_beta, r_prob, state, save_chk)
    return y_ass, s_out


def cuda_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    return_pred: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused CUDA forward/backward for float32 inputs [B, H, T, r/q]."""
    if _should_use_wy_scan(k, v, return_pred=return_pred):
        return cuda_delta_scan_wy(k, v, q, alpha, beta, state, return_pred=return_pred)
    save_chk = torch.is_grad_enabled() and any(
        t.requires_grad for t in (k, v, q, alpha, beta, state)
    )
    if _HAS_TORCH_LIBRARY_CUSTOM_OP:
        y, s_out, _ = torch.ops.shrf.delta_scan_op(k, v, q, alpha, beta, state, save_chk)
    else:
        y, s_out = _DeltaScanFallbackFn.apply(k, v, q, alpha, beta, state, save_chk)
    return y, s_out
