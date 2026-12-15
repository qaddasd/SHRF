"""Fused CUDA kernels for channel-gated DeltaNet scan, single-step, and sparse associative updates."""
from __future__ import annotations

import glob
import os
import shutil
import warnings
from functools import lru_cache

import torch

_OUTER_CHK = 64

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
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
__device__ __forceinline__ void warp_sum3(float& a, float& b, float& c) {
    constexpr unsigned mask = (WIDTH == 16) ? 0x0000ffffu : 0xffffffffu;
    #pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(mask, a, offset);
        b += __shfl_down_sync(mask, b, offset);
        c += __shfl_down_sync(mask, c, offset);
    }
}

template <int MAX_R>
__global__ void delta_step_fwd_kernel(
    const float* __restrict__ K,     // [B, H, R]
    const float* __restrict__ V,     // [B, H, Q]
    const float* __restrict__ Q,     // [B, H, R]
    const float* __restrict__ A,     // [B, H, R]
    const float* __restrict__ B,     // [B, H]
    const float* __restrict__ S0,    // [B, H, R, Q] (arbitrary BH stride)
    float* __restrict__ Y,           // [B, H, Q]
    float* __restrict__ S_out,       // [B, H, R, Q] (may alias S0 for inplace!)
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
    for (int i = 0; i < R; ++i) {
        const float d = s0_ptr[static_cast<int64_t>(i) * Q_dim] * sa[i];
        d_arr[i] = d;
        pred = fmaf(sk[i], d, pred);
    }
    const float w = beta * (v_val - pred);
    float out = 0.0f;
    for (int i = 0; i < R; ++i) {
        const float ns = fmaf(sk[i], w, d_arr[i]);
        sout_ptr[static_cast<int64_t>(i) * Q_dim] = ns;
        out = fmaf(sq[i], ns, out);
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
    float k_reg[MAX_R];
    for (int i = 0; i < R; ++i) {
        k_reg[i] = sk[i];
    }

    for (int m = 0; m < k_top; ++m) {
        const int slot = sw_idx[m];
        const float beta = sw_beta[m];
        float* m_ptr = base_mem + static_cast<int64_t>(slot) * mem_stride_h;
        float pred = 0.0f;
        for (int i = 0; i < R; ++i) {
            pred = fmaf(k_reg[i], m_ptr[static_cast<int64_t>(i) * Q_dim], pred);
        }
        const float delta = beta * (v_val - pred);
        for (int i = 0; i < R; ++i) {
            m_ptr[static_cast<int64_t>(i) * Q_dim] = fmaf(k_reg[i], delta, m_ptr[static_cast<int64_t>(i) * Q_dim]);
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

    // Shared layout:
    // sk[MAX_R], sq[MAX_R], sa[MAX_R], warp_k[NUM_WARPS * R], warp_q[NUM_WARPS * R],
    // warp_a[NUM_WARPS * R], warp_db[NUM_WARPS], s_hist[SUB * R * BQ]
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

        // 2) Reverse sweep across sub-chunks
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

            // Sub-chunk forward replay into shared s_hist[u][i][tx]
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

            // Sub-chunk backward sweep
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

    const int threads = (Q_dim <= 16) ? 16 : 32;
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
    } else {
        delta_step_fwd_kernel<64><<<grid, threads, smem, stream>>>(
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

    const int threads = (Q_dim <= 16) ? 16 : 32;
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
    } else {
        delta_step_fwd_kernel<64><<<grid, threads, smem, stream>>>(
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

    const int threads = (Q_dim <= 16) ? 16 : 32;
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
    } else {
        delta_assoc_sparse_inplace_kernel<64><<<grid, threads, smem, stream>>>(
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
    const int outer_chk = (R <= 16) ? 16 : 32;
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

    const int threads = (Q_dim <= 16) ? 16 : ((Q_dim <= 32) ? 32 : 64);
    const dim3 grid(BH, (Q_dim + threads - 1) / threads);
    const int max_r = (R <= 16) ? 16 : ((R <= 32) ? 32 : 64);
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
    } else {
        delta_scan_fwd_kernel<64, 32><<<grid, threads, smem, stream>>>(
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
    const int outer_chk = (R <= 16) ? 16 : 32;
    const int n_chk = (T + outer_chk - 1) / outer_chk;
    const int sub = (R <= 16) ? 8 : ((R <= 32) ? 4 : 2);
    const int max_r = (R <= 16) ? 16 : ((R <= 32) ? 32 : 64);
    const int bq = (Q_dim <= 16) ? 16 : 32;
    const int num_warps = 1;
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
        if (bq == 16) {
            delta_scan_bwd_kernel<16, 16, 8, 16><<<grid, 16, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<16, 16, 8, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    } else if (R <= 32) {
        if (bq == 16) {
            delta_scan_bwd_kernel<32, 32, 4, 16><<<grid, 16, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<32, 32, 4, 32><<<grid, 32, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        }
    } else {
        if (bq == 16) {
            delta_scan_bwd_kernel<64, 32, 2, 16><<<grid, 16, smem, stream>>>(
                K_c.data_ptr<float>(), V_c.data_ptr<float>(), Q_c.data_ptr<float>(),
                A_c.data_ptr<float>(), B_c.data_ptr<float>(), S_chk_c.data_ptr<float>(),
                dY_c.data_ptr<float>(), dS_c.data_ptr<float>(), S_sub.data_ptr<float>(),
                dK.data_ptr<float>(), dV.data_ptr<float>(), dQ.data_ptr<float>(),
                dA.data_ptr<float>(), dB.data_ptr<float>(), dS0.data_ptr<float>(),
                T, R, Q_dim, n_chk
            );
        } else {
            delta_scan_bwd_kernel<64, 32, 2, 32><<<grid, 32, smem, stream>>>(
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
            name="shrf_delta_cuda_v5",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SOURCE],
            functions=[
                "delta_step_fwd",
                "delta_step_inplace_fwd",
                "delta_assoc_sparse_inplace_fwd",
                "delta_scan_fwd",
                "delta_scan_bwd",
            ],
            extra_cuda_cflags=extra_cuda,
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover - graceful fallback when toolchain unavailable
        warnings.warn(f"Falling back to PyTorch delta_scan (CUDA build failed: {exc})", RuntimeWarning, stacklevel=2)
        return None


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
    outer_chk = 16 if r <= 16 else 32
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
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(q),
        torch.empty_like(alpha),
        torch.empty_like(beta),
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
    dy = torch.zeros_like(v) if grad_y is None else grad_y
    ds = torch.zeros_like(k[:, :, 0, :].unsqueeze(-1).expand(-1, -1, -1, v.shape[-1])) if grad_s is None else grad_s
    dk, dv, dq, da, db, ds0 = torch.ops.shrf.delta_scan_bwd_op(k, v, q, alpha, beta, s_chk, dy, ds)
    return dk, dv, dq, da, db, ds0, None


_delta_scan_op.register_autograd(_delta_scan_backward, setup_context=_delta_scan_setup_context)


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


def cuda_delta_scan_available(k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None) -> bool:
    """Return True if shapes, dtype, and device qualify for the fused float32 CUDA kernel."""
    if not k.is_cuda or k.shape[-1] > 64 or v.shape[-1] > 128 or k.shape[2] <= 1:
        return False
    if k.dtype != torch.float32 or v.dtype != torch.float32 or (state is not None and state.dtype != torch.float32):
        return False
    return get_delta_cuda_module() is not None


def cuda_delta_step_available(k: torch.Tensor, v: torch.Tensor, state: torch.Tensor | None = None) -> bool:
    """Return True if shapes, dtype, and device qualify for the fused float32 single-step kernel."""
    if not k.is_cuda or k.shape[-1] > 64 or v.shape[-1] > 128:
        return False
    if k.dtype != torch.float32 or v.dtype != torch.float32 or (state is not None and state.dtype != torch.float32):
        return False
    return get_delta_cuda_module() is not None


def cuda_delta_step(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused single-step CUDA forward kernel for float32 [B, H, r/q] inputs."""
    return torch.ops.shrf.delta_step_op(k, v, q, alpha, beta, state)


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
    return torch.ops.shrf.delta_step_inplace_op(k, v, q, alpha, beta, s_mem, head_offset)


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
    return torch.ops.shrf.delta_assoc_sparse_inplace_op(
        k_w, v, q_in, a_arg, w_idx, w_beta, r_idx, r_probs, s_mem, head_offset, slots,
    )


def cuda_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused CUDA forward/backward for float32 inputs [B, H, T, r/q]."""
    save_chk = torch.is_grad_enabled() and any(
        t.requires_grad for t in (k, v, q, alpha, beta, state)
    )
    y, s_out, _ = torch.ops.shrf.delta_scan_op(k, v, q, alpha, beta, state, save_chk)
    return y, s_out
