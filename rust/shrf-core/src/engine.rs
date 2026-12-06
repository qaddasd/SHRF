//! End-to-end zero-external-dep CPU Decoder Engine for SHRF, SHRF-Omega, GQA/SWA, Local, and MoE models.
//! Supports both full-precision FP32 and symmetric per-row Q8_0 (4x smaller) weights.
use std::alloc::{alloc, dealloc, Layout as AllocLayout};
use std::slice;

use crate::omega::{sigmoid_f32, OmegaConfig, OmegaLayout, OmegaScratch, OmegaState};
use crate::pool::MatvecPool;
use crate::search::dot_f32;

#[no_mangle]
pub extern "C" fn shrf_engine_abi_version() -> u32 {
    1
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineMeta {
    pub vocab_size: usize,
    pub d_model: usize,
    pub tie_word_embeddings: usize,
    pub quantize_q8: usize,
    pub ponder_steps: usize,
    pub rms_norm_eps: f64,
    pub ponder_threshold: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineMlpSpec {
    pub hidden: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub router_w: *const f32,
    pub w1: *const f32,
    pub w3: *const f32,
    pub w2: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineWrapSpec {
    pub ln1_w: *const f32,
    pub post_ln1_w: *const f32,
    pub ln2_w: *const f32,
    pub post_ln2_w: *const f32,
    pub mem_gate_w: *const f32,
    pub mem_gate_b: f32,
    pub local_lags: usize,
    pub local_rank: usize,
    pub local_reduce: *const f32,
    pub local_taps: *const f32,
    pub local_expand: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineAttnSpec {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub window_size: usize,
    pub has_window: usize,
    pub has_bias: usize,
    pub has_qk_norm: usize,
    pub has_gate: usize,
    pub rope_half: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub q_w: *const f32,
    pub q_b: *const f32,
    pub k_w: *const f32,
    pub k_b: *const f32,
    pub v_w: *const f32,
    pub v_b: *const f32,
    pub o_w: *const f32,
    pub o_b: *const f32,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub gate_w: *const f32,
    pub gate_b: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineLocalSpec {
    pub gated: usize,
    pub include_current: usize,
    pub lags: usize,
    pub width: usize,
    pub has_bias: usize,
    pub in_or_reduce_w: *const f32,
    pub in_or_reduce_b: *const f32,
    pub taps: *const f32,
    pub out_or_expand_w: *const f32,
    pub out_or_expand_b: *const f32,
}

#[derive(Clone)]
pub(crate) enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q8 {
        rows: usize,
        cols: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_f32_avx2(q_row: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = q_row.len().min(x.len());
    let pq = q_row.as_ptr();
    let px = x.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= len {
        let q8_0 = _mm_loadl_epi64(pq.add(i) as *const __m128i);
        let qf_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_0));
        acc0 = _mm256_fmadd_ps(qf_0, _mm256_loadu_ps(px.add(i)), acc0);
        let q8_1 = _mm_loadl_epi64(pq.add(i + 8) as *const __m128i);
        let qf_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_1));
        acc1 = _mm256_fmadd_ps(qf_1, _mm256_loadu_ps(px.add(i + 8)), acc1);
        i += 16;
    }
    if i + 8 <= len {
        let q8_0 = _mm_loadl_epi64(pq.add(i) as *const __m128i);
        let qf_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_0));
        acc0 = _mm256_fmadd_ps(qf_0, _mm256_loadu_ps(px.add(i)), acc0);
        i += 8;
    }
    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < len {
        total += f32::from(*pq.add(i)) * *px.add(i);
        i += 1;
    }
    total
}

#[inline]
fn dot_q8_f32(q_row: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_f32_avx2(q_row, x) };
        }
    }
    let (mut left, mut right) = (q_row.chunks_exact(8), x.chunks_exact(8));
    let mut sums = [0.0f32; 8];
    for (u, v) in left.by_ref().zip(right.by_ref()) {
        for i in 0..8 {
            sums[i] += f32::from(u[i]) * v[i];
        }
    }
    let mut total =
        (sums[0] + sums[1]) + (sums[2] + sums[3]) + (sums[4] + sums[5]) + (sums[6] + sums[7]);
    for (&qi, &xi) in left.remainder().iter().zip(right.remainder()) {
        total += f32::from(qi) * xi;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_4_avx2(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = w.len();
    let pw = w.as_ptr();
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 8 <= len {
        let wv = _mm256_loadu_ps(pw.add(i));
        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p0.add(i)), a0);
        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p1.add(i)), a1);
        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p2.add(i)), a2);
        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p3.add(i)), a3);
        i += 8;
    }
    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ];
    while i < len {
        let wi = *pw.add(i);
        out[0] += wi * *p0.add(i);
        out[1] += wi * *p1.add(i);
        out[2] += wi * *p2.add(i);
        out[3] += wi * *p3.add(i);
        i += 1;
    }
    out
}

#[inline]
fn dot_f32_4(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_4_avx2(w, x0, x1, x2, x3) };
        }
    }
    let mut out = [0.0f32; 4];
    for i in 0..w.len() {
        let wi = w[i];
        out[0] += wi * x0[i];
        out[1] += wi * x1[i];
        out[2] += wi * x2[i];
        out[3] += wi * x3[i];
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_f32_4_avx2(q: &[i8], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = q.len();
    let pq = q.as_ptr();
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 8 <= len {
        let q8 = _mm_loadl_epi64(pq.add(i) as *const __m128i);
        let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        a0 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(p0.add(i)), a0);
        a1 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(p1.add(i)), a1);
        a2 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(p2.add(i)), a2);
        a3 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(p3.add(i)), a3);
        i += 8;
    }
    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ];
    while i < len {
        let qf = f32::from(*pq.add(i));
        out[0] += qf * *p0.add(i);
        out[1] += qf * *p1.add(i);
        out[2] += qf * *p2.add(i);
        out[3] += qf * *p3.add(i);
        i += 1;
    }
    out
}

#[inline]
fn dot_q8_f32_4(q: &[i8], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_f32_4_avx2(q, x0, x1, x2, x3) };
        }
    }
    let mut out = [0.0f32; 4];
    for i in 0..q.len() {
        let qf = f32::from(q[i]);
        out[0] += qf * x0[i];
        out[1] += qf * x1[i];
        out[2] += qf * x2[i];
        out[3] += qf * x3[i];
    }
    out
}

impl WeightMatrix {
    pub(crate) fn from_slice(rows: usize, cols: usize, src: &[f32], quantize_q8: bool) -> Self {
        debug_assert_eq!(rows * cols, src.len());
        if !quantize_q8 {
            return Self::F32 {
                rows,
                cols,
                data: src.to_vec(),
            };
        }
        let mut data = Vec::with_capacity(src.len());
        let mut scales = Vec::with_capacity(rows);
        for row in src.chunks_exact(cols) {
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
            scales.push(scale);
            for &v in row {
                data.push((v * inv).round().clamp(-127.0, 127.0) as i8);
            }
        }
        Self::Q8 {
            rows,
            cols,
            data,
            scales,
        }
    }

    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                let rows = *rows;
                let cols = *cols;
                if rows * cols >= 65_536 && rows >= 32 {
                    let pool = MatvecPool::global();
                    let threads = pool.max_threads.min(rows / 16).max(1);
                    let out_ptr = out.as_mut_ptr() as usize;
                    let w_slice = data.as_slice();
                    pool.parallel_for(threads, |tid, n_threads| {
                        let start = (rows * tid) / n_threads;
                        let end = (rows * (tid + 1)) / n_threads;
                        if start < end {
                            let dst_slice = unsafe {
                                slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(start),
                                    end - start,
                                )
                            };
                            let w_sub = &w_slice[start * cols..end * cols];
                            for (dst, row) in dst_slice.iter_mut().zip(w_sub.chunks_exact(cols)) {
                                *dst = dot_f32(row, x);
                            }
                        }
                    });
                } else {
                    for (dst, row) in out[..rows].iter_mut().zip(data.chunks_exact(cols)) {
                        *dst = dot_f32(row, x);
                    }
                }
            }
            Self::Q8 {
                rows,
                cols,
                data,
                scales,
            } => {
                let rows = *rows;
                let cols = *cols;
                if rows * cols >= 65_536 && rows >= 32 {
                    let pool = MatvecPool::global();
                    let threads = pool.max_threads.min(rows / 16).max(1);
                    let out_ptr = out.as_mut_ptr() as usize;
                    let w_slice = data.as_slice();
                    let s_slice = scales.as_slice();
                    pool.parallel_for(threads, |tid, n_threads| {
                        let start = (rows * tid) / n_threads;
                        let end = (rows * (tid + 1)) / n_threads;
                        if start < end {
                            let dst_slice = unsafe {
                                slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(start),
                                    end - start,
                                )
                            };
                            let w_sub = &w_slice[start * cols..end * cols];
                            let s_sub = &s_slice[start..end];
                            for ((dst, row), &scale) in dst_slice
                                .iter_mut()
                                .zip(w_sub.chunks_exact(cols))
                                .zip(s_sub)
                            {
                                *dst = dot_q8_f32(row, x) * scale;
                            }
                        }
                    });
                } else {
                    for ((dst, row), &scale) in out[..rows]
                        .iter_mut()
                        .zip(data.chunks_exact(cols))
                        .zip(scales)
                    {
                        *dst = dot_q8_f32(row, x) * scale;
                    }
                }
            }
        }
    }

    pub(crate) fn write_embed_row(&self, row_idx: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { cols, data, .. } => {
                let start = row_idx * *cols;
                dst.copy_from_slice(&data[start..start + *cols]);
            }
            Self::Q8 {
                cols, data, scales, ..
            } => {
                let start = row_idx * *cols;
                let scale = scales[row_idx];
                for (d, &q) in dst.iter_mut().zip(&data[start..start + *cols]) {
                    *d = f32::from(q) * scale;
                }
            }
        }
    }

    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Q8 { rows, .. } => *rows,
        }
    }

    pub(crate) fn matmul_batch(&self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.matvec(x_seq, out_seq);
            }
            return;
        }
        let rows = self.rows();
        let cols = match self {
            Self::F32 { cols, .. } | Self::Q8 { cols, .. } => *cols,
        };
        let work = seq_len.saturating_mul(rows).saturating_mul(cols);
        let pool = MatvecPool::global();
        let threads = if work >= 65_536 && rows >= 16 {
            pool.max_threads.min(rows / 8).max(1)
        } else {
            1
        };
        let out_ptr = out_seq.as_mut_ptr() as usize;
        match self {
            Self::F32 { data, .. } => {
                let w_slice = data.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let r_start = (rows * tid) / n_threads;
                    let r_end = (rows * (tid + 1)) / n_threads;
                    for r in r_start..r_end {
                        let w_row = &w_slice[r * cols..(r + 1) * cols];
                        let mut t = 0usize;
                        while t + 4 <= seq_len {
                            let x0 = &x_seq[t * cols..(t + 1) * cols];
                            let x1 = &x_seq[(t + 1) * cols..(t + 2) * cols];
                            let x2 = &x_seq[(t + 2) * cols..(t + 3) * cols];
                            let x3 = &x_seq[(t + 3) * cols..(t + 4) * cols];
                            let vals = dot_f32_4(w_row, x0, x1, x2, x3);
                            unsafe {
                                let base = out_ptr as *mut f32;
                                *base.add(t * rows + r) = vals[0];
                                *base.add((t + 1) * rows + r) = vals[1];
                                *base.add((t + 2) * rows + r) = vals[2];
                                *base.add((t + 3) * rows + r) = vals[3];
                            }
                            t += 4;
                        }
                        while t < seq_len {
                            let xt = &x_seq[t * cols..(t + 1) * cols];
                            let val = dot_f32(w_row, xt);
                            unsafe {
                                *(out_ptr as *mut f32).add(t * rows + r) = val;
                            }
                            t += 1;
                        }
                    }
                });
            }
            Self::Q8 { data, scales, .. } => {
                let w_slice = data.as_slice();
                let s_slice = scales.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let r_start = (rows * tid) / n_threads;
                    let r_end = (rows * (tid + 1)) / n_threads;
                    for r in r_start..r_end {
                        let q_row = &w_slice[r * cols..(r + 1) * cols];
                        let scale = s_slice[r];
                        let mut t = 0usize;
                        while t + 4 <= seq_len {
                            let x0 = &x_seq[t * cols..(t + 1) * cols];
                            let x1 = &x_seq[(t + 1) * cols..(t + 2) * cols];
                            let x2 = &x_seq[(t + 2) * cols..(t + 3) * cols];
                            let x3 = &x_seq[(t + 3) * cols..(t + 4) * cols];
                            let vals = dot_q8_f32_4(q_row, x0, x1, x2, x3);
                            unsafe {
                                let base = out_ptr as *mut f32;
                                *base.add(t * rows + r) = vals[0] * scale;
                                *base.add((t + 1) * rows + r) = vals[1] * scale;
                                *base.add((t + 2) * rows + r) = vals[2] * scale;
                                *base.add((t + 3) * rows + r) = vals[3] * scale;
                            }
                            t += 4;
                        }
                        while t < seq_len {
                            let xt = &x_seq[t * cols..(t + 1) * cols];
                            let val = dot_q8_f32(q_row, xt) * scale;
                            unsafe {
                                *(out_ptr as *mut f32).add(t * rows + r) = val;
                            }
                            t += 1;
                        }
                    }
                });
            }
        }
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn rms_norm_slice(x: &[f32], weight: &[f32], eps: f64, out: &mut [f32]) {
    let floor = (eps as f32).sqrt();
    let max_abs = x.iter().fold(floor, |m, &v| m.max(v.abs()));
    let inv_scale = 1.0 / max_abs;
    let mut sq_sum = 0.0f32;
    for &v in x {
        let s = v * inv_scale;
        sq_sum += s * s;
    }
    let ratio = floor * inv_scale;
    let inv_rms = 1.0 / (sq_sum / (x.len() as f32) + ratio * ratio).sqrt();
    for ((dst, &xi), &wi) in out.iter_mut().zip(x).zip(weight) {
        *dst = wi * ((xi * inv_scale) * inv_rms);
    }
}

struct SwiGluEngine {
    w1: WeightMatrix,
    w3: WeightMatrix,
    w2: WeightMatrix,
    h1: Vec<f32>,
    h3: Vec<f32>,
}

impl SwiGluEngine {
    fn new(d: usize, hidden: usize, w1: &[f32], w3: &[f32], w2: &[f32], quantize_q8: bool) -> Self {
        Self {
            w1: WeightMatrix::from_slice(hidden, d, w1, quantize_q8),
            w3: WeightMatrix::from_slice(hidden, d, w3, quantize_q8),
            w2: WeightMatrix::from_slice(d, hidden, w2, quantize_q8),
            h1: vec![0.0; hidden],
            h3: vec![0.0; hidden],
        }
    }

    fn forward_add(&mut self, x: &[f32], weight: f32, out: &mut [f32], tmp: &mut [f32]) {
        self.w1.matvec(x, &mut self.h1);
        self.w3.matvec(x, &mut self.h3);
        for (a, &b) in self.h1.iter_mut().zip(self.h3.iter()) {
            *a = silu_f32(*a) * b;
        }
        self.w2.matvec(&self.h1, tmp);
        for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
            *dst += weight * v;
        }
    }

    fn prefill(&mut self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        let hid = self.h1.len();
        let mut h1_all = vec![0.0f32; seq_len * hid];
        let mut h3_all = vec![0.0f32; seq_len * hid];
        self.w1.matmul_batch(x_seq, seq_len, &mut h1_all);
        self.w3.matmul_batch(x_seq, seq_len, &mut h3_all);
        for (a, &b) in h1_all.iter_mut().zip(h3_all.iter()) {
            *a = silu_f32(*a) * b;
        }
        self.w2.matmul_batch(&h1_all, seq_len, out_seq);
    }
}

enum MlpEngine {
    Dense(SwiGluEngine),
    Moe {
        router: WeightMatrix,
        experts: Vec<SwiGluEngine>,
        top_k: usize,
        logits: Vec<f32>,
        chosen: Vec<(usize, f32)>,
    },
}

impl MlpEngine {
    fn forward(&mut self, x: &[f32], out: &mut [f32], tmp: &mut [f32]) {
        out.fill(0.0);
        match self {
            Self::Dense(s) => s.forward_add(x, 1.0, out, tmp),
            Self::Moe {
                router,
                experts,
                top_k,
                logits,
                chosen,
            } => {
                let n = experts.len();
                router.matvec(x, logits);
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_p = 0.0f32;
                for p in logits.iter_mut() {
                    let e = (*p - max_l).exp();
                    *p = e;
                    sum_p += e;
                }
                let inv_p = 1.0 / sum_p.max(1e-12);
                for (i, p) in logits.iter_mut().enumerate() {
                    *p *= inv_p;
                    chosen[i] = (i, *p);
                }
                chosen.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let k = (*top_k).min(n);
                let w_sum: f32 = chosen[..k].iter().map(|c| c.1).sum::<f32>().max(1e-8);
                for &(idx, w) in &chosen[..k] {
                    experts[idx].forward_add(x, w / w_sum, out, tmp);
                }
            }
        }
    }

    fn prefill(
        &mut self,
        x_seq: &[f32],
        seq_len: usize,
        d: usize,
        out_seq: &mut [f32],
        tmp: &mut [f32],
    ) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.forward(x_seq, out_seq, tmp);
            }
            return;
        }
        match self {
            Self::Dense(s) => s.prefill(x_seq, seq_len, out_seq),
            Self::Moe { .. } => {
                for t in 0..seq_len {
                    self.forward(
                        &x_seq[t * d..(t + 1) * d],
                        &mut out_seq[t * d..(t + 1) * d],
                        tmp,
                    );
                }
            }
        }
    }
}

struct CausalLocalMixerEngine {
    lags: usize,
    rank: usize,
    reduce: WeightMatrix,
    expand: WeightMatrix,
    taps: Vec<f32>, // [lags * rank]
    history: Vec<f32>,
    cur: Vec<f32>,
    mixed: Vec<f32>,
}

impl CausalLocalMixerEngine {
    fn new(
        d: usize,
        lags: usize,
        rank: usize,
        reduce: &[f32],
        taps: &[f32],
        expand: &[f32],
        quantize_q8: bool,
    ) -> Self {
        Self {
            lags,
            rank,
            reduce: WeightMatrix::from_slice(rank, d, reduce, quantize_q8),
            expand: WeightMatrix::from_slice(d, rank, expand, quantize_q8),
            taps: taps.to_vec(),
            history: vec![0.0; lags * rank],
            cur: vec![0.0; rank],
            mixed: vec![0.0; rank],
        }
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
    }

    fn mix_step(&mut self) {
        self.mixed.fill(0.0);
        for lag in 0..self.lags {
            let h_idx = self.lags - 1 - lag;
            let h_row = &self.history[h_idx * self.rank..(h_idx + 1) * self.rank];
            let t_row = &self.taps[lag * self.rank..(lag + 1) * self.rank];
            for r in 0..self.rank {
                self.mixed[r] += h_row[r] * t_row[r];
            }
        }
        for pos in 0..(self.lags - 1) {
            let src_off = (pos + 1) * self.rank;
            let dst_off = pos * self.rank;
            self.history
                .copy_within(src_off..src_off + self.rank, dst_off);
        }
        let last_off = (self.lags - 1) * self.rank;
        self.history[last_off..last_off + self.rank].copy_from_slice(&self.cur);
    }

    fn step_add(&mut self, x: &[f32], out: &mut [f32], tmp: &mut [f32]) {
        self.reduce.matvec(x, &mut self.cur);
        self.mix_step();
        self.expand.matvec(&self.mixed, tmp);
        for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
            *dst += v;
        }
    }

    fn prefill_add(&mut self, x_seq: &[f32], seq_len: usize, d: usize, out_seq: &mut [f32]) {
        if seq_len == 0 {
            return;
        }
        let r = self.rank;
        let mut cur_all = vec![0.0f32; seq_len * r];
        let mut mix_all = vec![0.0f32; seq_len * r];
        let mut tmp_out = vec![0.0f32; seq_len * d];
        self.reduce.matmul_batch(x_seq, seq_len, &mut cur_all);
        for t in 0..seq_len {
            self.cur.copy_from_slice(&cur_all[t * r..(t + 1) * r]);
            self.mix_step();
            mix_all[t * r..(t + 1) * r].copy_from_slice(&self.mixed);
        }
        self.expand.matmul_batch(&mix_all, seq_len, &mut tmp_out);
        for (dst, &v) in out_seq.iter_mut().zip(tmp_out.iter()) {
            *dst += v;
        }
    }
}

struct OmegaBlockMem {
    cfg: OmegaConfig,
    layout: OmegaLayout,
    sq: WeightMatrix,
    sk: WeightMatrix,
    sv: WeightMatrix,
    ak: WeightMatrix,
    aqd: WeightMatrix,
    av: WeightMatrix,
    sa_w: WeightMatrix,
    sa_b: Vec<f32>,
    sb_w: WeightMatrix,
    sb_b: Vec<f32>,
    route_w: Vec<f32>,
    rbias_w: Vec<f32>,
    ab_w: WeightMatrix,
    ab_b: Vec<f32>,
    surp_w: Vec<f32>,
    ogate_w: Option<WeightMatrix>,
    ogate_b: Vec<f32>,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    onorm_w: Vec<f32>,
    aa_w: Option<WeightMatrix>,
    aa_b: Vec<f32>,
    wo: WeightMatrix,
    memory: Vec<f32>,
    prev_key: Vec<f32>,
    conv_state: Vec<f32>,
    count: u64,
    inv_freqs: Vec<f32>,
    sc: OmegaScratch,
}

impl OmegaBlockMem {
    fn from_packed(cfg: OmegaConfig, packed: &[f32], quantize_q8: bool) -> Option<Self> {
        let layout = cfg.layout()?;
        if packed.len() != layout.weights_len || !packed.iter().all(|v| v.is_finite()) {
            return None;
        }
        let d = cfg.d_model;
        let hs = cfg.sem_heads;
        let ah = cfg.assoc_heads;
        let r = cfg.r_key;
        let q = cfg.d_value;

        let mut inv_freqs = Vec::new();
        if cfg.use_rope == 1 {
            let half = r / 2;
            let rf = r as f64;
            for k in 0..half {
                inv_freqs.push((1.0 / cfg.rope_theta.powf((2 * k) as f64 / rf)) as f32);
            }
        }
        Some(Self {
            cfg,
            layout,
            sq: WeightMatrix::from_slice(
                hs * r,
                d,
                &packed[layout.sq_off..layout.sk_off],
                quantize_q8,
            ),
            sk: WeightMatrix::from_slice(
                hs * r,
                d,
                &packed[layout.sk_off..layout.sv_off],
                quantize_q8,
            ),
            sv: WeightMatrix::from_slice(
                hs * q,
                d,
                &packed[layout.sv_off..layout.ak_off],
                quantize_q8,
            ),
            ak: WeightMatrix::from_slice(
                ah * r,
                d,
                &packed[layout.ak_off..layout.aqd_off],
                quantize_q8,
            ),
            aqd: WeightMatrix::from_slice(
                ah * r,
                d,
                &packed[layout.aqd_off..layout.av_off],
                quantize_q8,
            ),
            av: WeightMatrix::from_slice(
                ah * q,
                d,
                &packed[layout.av_off..layout.sa_w_off],
                quantize_q8,
            ),
            sa_w: WeightMatrix::from_slice(
                hs * r,
                d,
                &packed[layout.sa_w_off..layout.sa_b_off],
                quantize_q8,
            ),
            sa_b: packed[layout.sa_b_off..layout.sb_w_off].to_vec(),
            sb_w: WeightMatrix::from_slice(
                hs,
                d,
                &packed[layout.sb_w_off..layout.sb_b_off],
                quantize_q8,
            ),
            sb_b: packed[layout.sb_b_off..layout.route_off].to_vec(),
            route_w: packed[layout.route_off..layout.rbias_off].to_vec(),
            rbias_w: packed[layout.rbias_off..layout.ab_w_off].to_vec(),
            ab_w: WeightMatrix::from_slice(
                ah,
                d,
                &packed[layout.ab_w_off..layout.ab_b_off],
                quantize_q8,
            ),
            ab_b: packed[layout.ab_b_off..layout.surp_off].to_vec(),
            surp_w: packed[layout.surp_off..layout.ogate_w_off].to_vec(),
            ogate_w: if cfg.use_output_gate == 1 {
                Some(WeightMatrix::from_slice(
                    (hs + ah) * q,
                    d,
                    &packed[layout.ogate_w_off..layout.ogate_b_off],
                    quantize_q8,
                ))
            } else {
                None
            },
            ogate_b: packed[layout.ogate_b_off..layout.conv_w_off].to_vec(),
            conv_w: packed[layout.conv_w_off..layout.conv_b_off].to_vec(),
            conv_b: packed[layout.conv_b_off..layout.onorm_off].to_vec(),
            onorm_w: packed[layout.onorm_off..layout.aa_w_off].to_vec(),
            aa_w: if cfg.assoc_decay == 1 {
                Some(WeightMatrix::from_slice(
                    ah * r,
                    d,
                    &packed[layout.aa_w_off..layout.aa_b_off],
                    quantize_q8,
                ))
            } else {
                None
            },
            aa_b: packed[layout.aa_b_off..layout.wo_off].to_vec(),
            wo: WeightMatrix::from_slice(d, (hs + ah) * q, &packed[layout.wo_off..], quantize_q8),
            memory: vec![0.0; layout.mem_per_batch],
            prev_key: vec![0.0; layout.prev_per_batch],
            conv_state: vec![0.0; layout.conv_per_batch],
            count: 0,
            inv_freqs,
            sc: OmegaScratch::new(cfg),
        })
    }

    fn reset(&mut self) {
        self.memory.fill(0.0);
        self.prev_key.fill(0.0);
        self.conv_state.fill(0.0);
        self.count = 0;
    }

    fn step_recurrent_core(&mut self) {
        OmegaState::apply_short_conv_inplace(
            self.cfg,
            &self.conv_w,
            &self.conv_b,
            &mut self.conv_state,
            &mut self.sc,
        );
        OmegaState::step_semantic_branch(
            self.cfg,
            self.layout.head_stride,
            &self.sa_b,
            &self.sb_b,
            &self.inv_freqs,
            1.0,
            &mut self.memory,
            self.count,
            &mut self.sc,
        );
        OmegaState::step_assoc_branch(
            self.cfg,
            self.layout.head_stride,
            &self.ab_b,
            &self.aa_b,
            &self.route_w,
            &self.rbias_w,
            &self.surp_w,
            1.0,
            &mut self.memory,
            &mut self.prev_key,
            &mut self.count,
            &mut self.sc,
        );
        OmegaState::apply_output_norm_inplace(self.cfg, &self.onorm_w, &mut self.sc);
    }

    fn step(&mut self, x: &[f32], out: &mut [f32]) {
        self.sq.matvec(x, &mut self.sc.sq);
        self.sk.matvec(x, &mut self.sc.sk);
        self.sv.matvec(x, &mut self.sc.sv);
        self.sa_w.matvec(x, &mut self.sc.sa);
        self.sb_w.matvec(x, &mut self.sc.sb);
        self.ak.matvec(x, &mut self.sc.ak);
        self.aqd.matvec(x, &mut self.sc.aq);
        self.av.matvec(x, &mut self.sc.av);
        self.ab_w.matvec(x, &mut self.sc.ab_logits);
        if let Some(aaw) = &self.aa_w {
            aaw.matvec(x, &mut self.sc.aa);
        }
        self.step_recurrent_core();
        if let Some(ogw) = &self.ogate_w {
            ogw.matvec(x, &mut self.sc.ogate);
            for ((y_val, &g_val), &b_val) in self
                .sc
                .y_concat
                .iter_mut()
                .zip(self.sc.ogate.iter())
                .zip(self.ogate_b.iter())
            {
                *y_val *= sigmoid_f32(g_val + b_val);
            }
        }
        self.wo.matvec(&self.sc.y_concat, out);
    }

    fn prefill(&mut self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.step(x_seq, out_seq);
            }
            return;
        }
        let hs = self.cfg.sem_heads;
        let ah = self.cfg.assoc_heads;
        let r = self.cfg.r_key;
        let q = self.cfg.d_value;
        let y_dim = (hs + ah) * q;

        let mut sq_all = vec![0.0f32; seq_len * hs * r];
        let mut sk_all = vec![0.0f32; seq_len * hs * r];
        let mut sv_all = vec![0.0f32; seq_len * hs * q];
        let mut sa_all = vec![0.0f32; seq_len * hs * r];
        let mut sb_all = vec![0.0f32; seq_len * hs];
        let mut ak_all = vec![0.0f32; seq_len * ah * r];
        let mut aqd_all = vec![0.0f32; seq_len * ah * r];
        let mut av_all = vec![0.0f32; seq_len * ah * q];
        let mut ab_all = vec![0.0f32; seq_len * ah];
        self.sq.matmul_batch(x_seq, seq_len, &mut sq_all);
        self.sk.matmul_batch(x_seq, seq_len, &mut sk_all);
        self.sv.matmul_batch(x_seq, seq_len, &mut sv_all);
        self.sa_w.matmul_batch(x_seq, seq_len, &mut sa_all);
        self.sb_w.matmul_batch(x_seq, seq_len, &mut sb_all);
        self.ak.matmul_batch(x_seq, seq_len, &mut ak_all);
        self.aqd.matmul_batch(x_seq, seq_len, &mut aqd_all);
        self.av.matmul_batch(x_seq, seq_len, &mut av_all);
        self.ab_w.matmul_batch(x_seq, seq_len, &mut ab_all);

        let aa_all = if let Some(aaw) = &self.aa_w {
            let mut buf = vec![0.0f32; seq_len * ah * r];
            aaw.matmul_batch(x_seq, seq_len, &mut buf);
            Some(buf)
        } else {
            None
        };
        let og_all = if let Some(ogw) = &self.ogate_w {
            let mut buf = vec![0.0f32; seq_len * y_dim];
            ogw.matmul_batch(x_seq, seq_len, &mut buf);
            Some(buf)
        } else {
            None
        };

        let mut y_all = vec![0.0f32; seq_len * y_dim];
        for t in 0..seq_len {
            self.sc
                .sq
                .copy_from_slice(&sq_all[t * hs * r..(t + 1) * hs * r]);
            self.sc
                .sk
                .copy_from_slice(&sk_all[t * hs * r..(t + 1) * hs * r]);
            self.sc
                .sv
                .copy_from_slice(&sv_all[t * hs * q..(t + 1) * hs * q]);
            self.sc
                .sa
                .copy_from_slice(&sa_all[t * hs * r..(t + 1) * hs * r]);
            self.sc.sb.copy_from_slice(&sb_all[t * hs..(t + 1) * hs]);
            self.sc
                .ak
                .copy_from_slice(&ak_all[t * ah * r..(t + 1) * ah * r]);
            self.sc
                .aq
                .copy_from_slice(&aqd_all[t * ah * r..(t + 1) * ah * r]);
            self.sc
                .av
                .copy_from_slice(&av_all[t * ah * q..(t + 1) * ah * q]);
            self.sc
                .ab_logits
                .copy_from_slice(&ab_all[t * ah..(t + 1) * ah]);
            if let Some(buf) = &aa_all {
                self.sc
                    .aa
                    .copy_from_slice(&buf[t * ah * r..(t + 1) * ah * r]);
            }
            self.step_recurrent_core();
            if let Some(buf) = &og_all {
                let g_slice = &buf[t * y_dim..(t + 1) * y_dim];
                for ((y_val, &g_val), &b_val) in self
                    .sc
                    .y_concat
                    .iter_mut()
                    .zip(g_slice.iter())
                    .zip(self.ogate_b.iter())
                {
                    *y_val *= sigmoid_f32(g_val + b_val);
                }
            }
            y_all[t * y_dim..(t + 1) * y_dim].copy_from_slice(&self.sc.y_concat);
        }
        self.wo.matmul_batch(&y_all, seq_len, out_seq);
    }
}

struct AttnBlockMem {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window_size: Option<usize>,
    norm_eps: f64,
    rope_half: bool,
    rotary_dim: usize,
    inv_freqs: Vec<f32>,
    q_proj: WeightMatrix,
    q_bias: Option<Vec<f32>>,
    k_proj: WeightMatrix,
    k_bias: Option<Vec<f32>>,
    v_proj: WeightMatrix,
    v_bias: Option<Vec<f32>>,
    o_proj: WeightMatrix,
    o_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    gate_proj: Option<(WeightMatrix, Option<Vec<f32>>)>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    count: usize,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    attn_out: Vec<f32>,
}

impl AttnBlockMem {
    fn from_spec(d: usize, spec: &EngineAttnSpec, quantize_q8: bool) -> Option<Self> {
        let nh = spec.num_heads;
        let nkv = spec.num_kv_heads;
        let hd = spec.head_dim;
        if nh == 0
            || nkv == 0
            || hd == 0
            || !nh.is_multiple_of(nkv)
            || !hd.is_multiple_of(2)
            || spec.q_w.is_null()
            || spec.k_w.is_null()
            || spec.v_w.is_null()
            || spec.o_w.is_null()
        {
            return None;
        }
        let q_len = nh * hd;
        let kv_len = nkv * hd;
        let has_bias = spec.has_bias == 1;
        let q_w = unsafe { slice::from_raw_parts(spec.q_w, q_len * d) };
        let k_w = unsafe { slice::from_raw_parts(spec.k_w, kv_len * d) };
        let v_w = unsafe { slice::from_raw_parts(spec.v_w, kv_len * d) };
        let o_w = unsafe { slice::from_raw_parts(spec.o_w, d * q_len) };

        let q_bias = if has_bias && !spec.q_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.q_b, q_len) }.to_vec())
        } else {
            None
        };
        let k_bias = if has_bias && !spec.k_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.k_b, kv_len) }.to_vec())
        } else {
            None
        };
        let v_bias = if has_bias && !spec.v_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.v_b, kv_len) }.to_vec())
        } else {
            None
        };
        let o_bias = if has_bias && !spec.o_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.o_b, d) }.to_vec())
        } else {
            None
        };
        let q_norm = if spec.has_qk_norm == 1 && !spec.q_norm.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.q_norm, hd) }.to_vec())
        } else {
            None
        };
        let k_norm = if spec.has_qk_norm == 1 && !spec.k_norm.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.k_norm, hd) }.to_vec())
        } else {
            None
        };
        let gate_proj = if spec.has_gate == 1 && !spec.gate_w.is_null() {
            let gw = unsafe { slice::from_raw_parts(spec.gate_w, nh * d) };
            let gb = if has_bias && !spec.gate_b.is_null() {
                Some(unsafe { slice::from_raw_parts(spec.gate_b, nh) }.to_vec())
            } else {
                None
            };
            Some((WeightMatrix::from_slice(nh, d, gw, quantize_q8), gb))
        } else {
            None
        };

        let rope_half = spec.rope_half == 1;
        let theta = spec.rope_theta;
        let mut inv_freqs = Vec::new();
        let rotary_dim;
        if rope_half {
            let rope_angles = ((spec.partial_rotary_factor * (hd as f64)) as usize) / 2;
            let hdf = hd as f64;
            for k in 0..rope_angles {
                inv_freqs.push((1.0 / theta.powf((2 * k) as f64 / hdf)) as f32);
            }
            inv_freqs.resize(hd / 2, 0.0);
            rotary_dim = hd;
        } else {
            let raw = (hd as f64 * spec.partial_rotary_factor) as usize;
            rotary_dim = raw - (raw % 2);
            let rdf = rotary_dim as f64;
            for k in 0..(rotary_dim / 2) {
                inv_freqs.push((1.0 / theta.powf((2 * k) as f64 / rdf)) as f32);
            }
        }

        let window_size = if spec.has_window == 1 {
            Some(spec.window_size.max(1))
        } else {
            None
        };
        let init_cap = match window_size {
            Some(w) => w.saturating_sub(1),
            None => 256,
        };
        let k_cache = if window_size.is_some() {
            vec![0.0; init_cap * kv_len]
        } else {
            Vec::with_capacity(init_cap * kv_len)
        };
        let v_cache = if window_size.is_some() {
            vec![0.0; init_cap * kv_len]
        } else {
            Vec::with_capacity(init_cap * kv_len)
        };

        Some(Self {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            window_size,
            norm_eps: spec.norm_eps,
            rope_half,
            rotary_dim,
            inv_freqs,
            q_proj: WeightMatrix::from_slice(q_len, d, q_w, quantize_q8),
            q_bias,
            k_proj: WeightMatrix::from_slice(kv_len, d, k_w, quantize_q8),
            k_bias,
            v_proj: WeightMatrix::from_slice(kv_len, d, v_w, quantize_q8),
            v_bias,
            o_proj: WeightMatrix::from_slice(d, q_len, o_w, quantize_q8),
            o_bias,
            q_norm,
            k_norm,
            gate_proj,
            k_cache,
            v_cache,
            count: 0,
            q_buf: vec![0.0; q_len],
            k_buf: vec![0.0; kv_len],
            v_buf: vec![0.0; kv_len],
            gate_buf: vec![0.0; nh],
            attn_out: vec![0.0; q_len],
        })
    }

    fn reset(&mut self) {
        self.count = 0;
        if self.window_size.is_some() {
            self.k_cache.fill(0.0);
            self.v_cache.fill(0.0);
        } else {
            self.k_cache.clear();
            self.v_cache.clear();
        }
    }

    fn apply_rms_heads(buf: &mut [f32], heads: usize, hd: usize, w: &[f32], eps: f64) {
        let eps_f = eps as f32;
        for h in 0..heads {
            let sl = &mut buf[h * hd..(h + 1) * hd];
            let mut sq = 0.0f32;
            for &v in sl.iter() {
                sq += v * v;
            }
            let inv_rms = 1.0 / (sq / (hd as f32) + eps_f).sqrt();
            for (d, &wi) in sl.iter_mut().zip(w.iter()) {
                *d = *d * inv_rms * wi;
            }
        }
    }

    fn apply_rope_buf(
        buf: &mut [f32],
        heads: usize,
        pos: usize,
        hd: usize,
        rope_half: bool,
        rotary_dim: usize,
        inv_freqs: &[f32],
    ) {
        if inv_freqs.is_empty() {
            return;
        }
        let p = pos as f32;
        if rope_half {
            let half = hd / 2;
            for h in 0..heads {
                let v = &mut buf[h * hd..(h + 1) * hd];
                for (k, &inv_f) in inv_freqs.iter().enumerate() {
                    let (sin_a, cos_a) = (p * inv_f).sin_cos();
                    let x1 = v[k];
                    let x2 = v[k + half];
                    v[k] = x1 * cos_a - x2 * sin_a;
                    v[k + half] = x2 * cos_a + x1 * sin_a;
                }
            }
        } else {
            let pairs = rotary_dim / 2;
            for h in 0..heads {
                let v = &mut buf[h * hd..(h + 1) * hd];
                for (k, &inv_f) in inv_freqs.iter().take(pairs).enumerate() {
                    let (sin_a, cos_a) = (p * inv_f).sin_cos();
                    let x1 = v[2 * k];
                    let x2 = v[2 * k + 1];
                    v[2 * k] = x1 * cos_a - x2 * sin_a;
                    v[2 * k + 1] = x1 * sin_a + x2 * cos_a;
                }
            }
        }
    }

    fn attend_step_core(&mut self, has_gate: bool) {
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let hd = self.head_dim;
        let kv_len = nkv * hd;
        let groups = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();

        if let Some(b) = &self.q_bias {
            for (d, &bi) in self.q_buf.iter_mut().zip(b) {
                *d += bi;
            }
        }
        if let Some(b) = &self.k_bias {
            for (d, &bi) in self.k_buf.iter_mut().zip(b) {
                *d += bi;
            }
        }
        if let Some(b) = &self.v_bias {
            for (d, &bi) in self.v_buf.iter_mut().zip(b) {
                *d += bi;
            }
        }
        if let Some(qn) = &self.q_norm {
            Self::apply_rms_heads(&mut self.q_buf, nh, hd, qn, self.norm_eps);
        }
        if let Some(kn) = &self.k_norm {
            Self::apply_rms_heads(&mut self.k_buf, nkv, hd, kn, self.norm_eps);
        }

        Self::apply_rope_buf(
            &mut self.q_buf,
            nh,
            self.count,
            hd,
            self.rope_half,
            self.rotary_dim,
            &self.inv_freqs,
        );
        Self::apply_rope_buf(
            &mut self.k_buf,
            nkv,
            self.count,
            hd,
            self.rope_half,
            self.rotary_dim,
            &self.inv_freqs,
        );

        self.attn_out.fill(0.0);
        let past_len = match self.window_size {
            Some(w) => self.count.min(w.saturating_sub(1)),
            None => self.count,
        };
        let cap = self.window_size.map_or(0, |w| w.saturating_sub(1));
        let ring_start = if self.window_size.is_some() && self.count > cap && cap > 0 {
            self.count % cap
        } else {
            0
        };

        for h in 0..nh {
            let kvh = h / groups;
            let q_h = &self.q_buf[h * hd..(h + 1) * hd];
            let acc_h = &mut self.attn_out[h * hd..(h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            let mut sum_exp = 0.0f32;

            for step_idx in 0..past_len {
                let slot = if self.window_size.is_some() {
                    (ring_start + step_idx) % cap
                } else {
                    step_idx
                };
                let k_off = slot * kv_len + kvh * hd;
                let k_p = &self.k_cache[k_off..k_off + hd];
                let v_p = &self.v_cache[k_off..k_off + hd];
                let s = dot_f32(q_h, k_p) * scale;
                if s > max_s {
                    let alpha = if max_s.is_finite() {
                        (max_s - s).exp()
                    } else {
                        0.0
                    };
                    for a in acc_h.iter_mut() {
                        *a *= alpha;
                    }
                    sum_exp = sum_exp * alpha + 1.0;
                    max_s = s;
                    for (a, &vi) in acc_h.iter_mut().zip(v_p) {
                        *a += vi;
                    }
                } else {
                    let w = (s - max_s).exp();
                    sum_exp += w;
                    for (a, &vi) in acc_h.iter_mut().zip(v_p) {
                        *a += w * vi;
                    }
                }
            }

            let k_c = &self.k_buf[kvh * hd..(kvh + 1) * hd];
            let v_c = &self.v_buf[kvh * hd..(kvh + 1) * hd];
            let s = dot_f32(q_h, k_c) * scale;
            if s > max_s {
                let alpha = if max_s.is_finite() {
                    (max_s - s).exp()
                } else {
                    0.0
                };
                for a in acc_h.iter_mut() {
                    *a *= alpha;
                }
                sum_exp = sum_exp * alpha + 1.0;
                for (a, &vi) in acc_h.iter_mut().zip(v_c) {
                    *a += vi;
                }
            } else {
                let w = (s - max_s).exp();
                sum_exp += w;
                for (a, &vi) in acc_h.iter_mut().zip(v_c) {
                    *a += w * vi;
                }
            }

            let inv_sum = 1.0 / sum_exp.max(1e-12);
            for a in acc_h.iter_mut() {
                *a *= inv_sum;
            }
        }

        if has_gate {
            let gb = self.gate_proj.as_ref().and_then(|(_, b)| b.as_ref());
            for h in 0..nh {
                let mut g = self.gate_buf[h];
                if let Some(bias) = gb {
                    g += bias[h];
                }
                let sig = sigmoid_f32(g);
                for a in &mut self.attn_out[h * hd..(h + 1) * hd] {
                    *a *= sig;
                }
            }
        }

        if self.window_size.is_some() {
            if cap > 0 {
                let dst_slot = self.count % cap;
                let off = dst_slot * kv_len;
                self.k_cache[off..off + kv_len].copy_from_slice(&self.k_buf);
                self.v_cache[off..off + kv_len].copy_from_slice(&self.v_buf);
            }
        } else {
            self.k_cache.extend_from_slice(&self.k_buf);
            self.v_cache.extend_from_slice(&self.v_buf);
        }
        self.count += 1;
    }

    fn step(&mut self, x: &[f32], out: &mut [f32]) {
        self.q_proj.matvec(x, &mut self.q_buf);
        self.k_proj.matvec(x, &mut self.k_buf);
        self.v_proj.matvec(x, &mut self.v_buf);
        let has_gate = if let Some((gw, _)) = &self.gate_proj {
            gw.matvec(x, &mut self.gate_buf);
            true
        } else {
            false
        };
        self.attend_step_core(has_gate);
        self.o_proj.matvec(&self.attn_out, out);
        if let Some(ob) = &self.o_bias {
            for (d, &bi) in out.iter_mut().zip(ob) {
                *d += bi;
            }
        }
    }

    fn prefill(&mut self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.step(x_seq, out_seq);
            }
            return;
        }
        let q_len = self.q_buf.len();
        let kv_len = self.k_buf.len();
        let nh = self.num_heads;
        let mut q_all = vec![0.0f32; seq_len * q_len];
        let mut k_all = vec![0.0f32; seq_len * kv_len];
        let mut v_all = vec![0.0f32; seq_len * kv_len];
        self.q_proj.matmul_batch(x_seq, seq_len, &mut q_all);
        self.k_proj.matmul_batch(x_seq, seq_len, &mut k_all);
        self.v_proj.matmul_batch(x_seq, seq_len, &mut v_all);
        let gate_all = if let Some((gw, _)) = &self.gate_proj {
            let mut g = vec![0.0f32; seq_len * nh];
            gw.matmul_batch(x_seq, seq_len, &mut g);
            Some(g)
        } else {
            None
        };
        let mut attn_all = vec![0.0f32; seq_len * q_len];
        for t in 0..seq_len {
            self.q_buf
                .copy_from_slice(&q_all[t * q_len..(t + 1) * q_len]);
            self.k_buf
                .copy_from_slice(&k_all[t * kv_len..(t + 1) * kv_len]);
            self.v_buf
                .copy_from_slice(&v_all[t * kv_len..(t + 1) * kv_len]);
            if let Some(ga) = &gate_all {
                self.gate_buf.copy_from_slice(&ga[t * nh..(t + 1) * nh]);
            }
            self.attend_step_core(gate_all.is_some());
            attn_all[t * q_len..(t + 1) * q_len].copy_from_slice(&self.attn_out);
        }
        self.o_proj.matmul_batch(&attn_all, seq_len, out_seq);
        if let Some(ob) = &self.o_bias {
            let d = ob.len();
            for row in out_seq.chunks_exact_mut(d) {
                for (dst, &bi) in row.iter_mut().zip(ob) {
                    *dst += bi;
                }
            }
        }
    }
}

struct LocalBlockMem {
    gated: bool,
    include_current: bool,
    lags: usize,
    width: usize,
    in_or_reduce: WeightMatrix,
    in_or_reduce_b: Option<Vec<f32>>,
    taps: Vec<f32>,
    out_or_expand: WeightMatrix,
    out_or_expand_b: Option<Vec<f32>>,
    history: Vec<f32>,
    proj_buf: Vec<f32>,
    mixed_buf: Vec<f32>,
}

impl LocalBlockMem {
    fn from_spec(d: usize, spec: &EngineLocalSpec, quantize_q8: bool) -> Option<Self> {
        if spec.lags == 0
            || spec.width == 0
            || spec.in_or_reduce_w.is_null()
            || spec.taps.is_null()
            || spec.out_or_expand_w.is_null()
        {
            return None;
        }
        let gated = spec.gated == 1;
        let w = spec.width;
        let in_rows = if gated { 3 * d } else { w };
        if gated && w != d {
            return None;
        }
        let has_bias = spec.has_bias == 1;
        let in_w = unsafe { slice::from_raw_parts(spec.in_or_reduce_w, in_rows * d) };
        let taps = unsafe { slice::from_raw_parts(spec.taps, spec.lags * w) }.to_vec();
        let out_w = unsafe { slice::from_raw_parts(spec.out_or_expand_w, d * w) };
        let in_b = if has_bias && !spec.in_or_reduce_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.in_or_reduce_b, in_rows) }.to_vec())
        } else {
            None
        };
        let out_b = if has_bias && !spec.out_or_expand_b.is_null() {
            Some(unsafe { slice::from_raw_parts(spec.out_or_expand_b, d) }.to_vec())
        } else {
            None
        };
        let include_current = spec.include_current == 1;
        let hlen = if include_current {
            spec.lags - 1
        } else {
            spec.lags
        };
        Some(Self {
            gated,
            include_current,
            lags: spec.lags,
            width: w,
            in_or_reduce: WeightMatrix::from_slice(in_rows, d, in_w, quantize_q8),
            in_or_reduce_b: in_b,
            taps,
            out_or_expand: WeightMatrix::from_slice(d, w, out_w, quantize_q8),
            out_or_expand_b: out_b,
            history: vec![0.0; hlen * w],
            proj_buf: vec![0.0; in_rows],
            mixed_buf: vec![0.0; w],
        })
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
    }

    fn local_step_core(&mut self) {
        if let Some(b) = &self.in_or_reduce_b {
            for (d, &bi) in self.proj_buf.iter_mut().zip(b) {
                *d += bi;
            }
        }
        let w = self.width;
        let hlen = if self.include_current {
            self.lags - 1
        } else {
            self.lags
        };

        self.mixed_buf.fill(0.0);
        if self.include_current {
            for pos in 0..hlen {
                let h_row = &self.history[pos * w..(pos + 1) * w];
                let t_row = &self.taps[pos * w..(pos + 1) * w];
                for i in 0..w {
                    self.mixed_buf[i] += h_row[i] * t_row[i];
                }
            }
            let t_last = &self.taps[(self.lags - 1) * w..self.lags * w];
            if self.gated {
                for (i, &t_val) in t_last.iter().enumerate() {
                    let seq_i = self.proj_buf[i] * self.proj_buf[2 * w + i];
                    self.mixed_buf[i] = (self.mixed_buf[i] + seq_i * t_val) * self.proj_buf[w + i];
                }
            } else {
                for (i, &t_val) in t_last.iter().enumerate() {
                    self.mixed_buf[i] += self.proj_buf[i] * t_val;
                }
            }
        } else {
            for lag in 0..self.lags {
                let h_row = &self.history[(self.lags - 1 - lag) * w..(self.lags - lag) * w];
                let t_row = &self.taps[lag * w..(lag + 1) * w];
                for i in 0..w {
                    self.mixed_buf[i] += h_row[i] * t_row[i];
                }
            }
            if self.gated {
                for i in 0..w {
                    self.mixed_buf[i] *= self.proj_buf[w + i];
                }
            }
        }

        if hlen > 0 {
            for pos in 0..(hlen - 1) {
                self.history
                    .copy_within((pos + 1) * w..(pos + 2) * w, pos * w);
            }
            let last = (hlen - 1) * w;
            if self.gated {
                for i in 0..w {
                    self.history[last + i] = self.proj_buf[i] * self.proj_buf[2 * w + i];
                }
            } else {
                self.history[last..last + w].copy_from_slice(&self.proj_buf[..w]);
            }
        }
    }

    fn step(&mut self, x: &[f32], out: &mut [f32]) {
        self.in_or_reduce.matvec(x, &mut self.proj_buf);
        self.local_step_core();
        self.out_or_expand.matvec(&self.mixed_buf, out);
        if let Some(ob) = &self.out_or_expand_b {
            for (d, &bi) in out.iter_mut().zip(ob) {
                *d += bi;
            }
        }
    }

    fn prefill(&mut self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.step(x_seq, out_seq);
            }
            return;
        }
        let in_w = self.proj_buf.len();
        let w = self.width;
        let mut proj_all = vec![0.0f32; seq_len * in_w];
        let mut mixed_all = vec![0.0f32; seq_len * w];
        self.in_or_reduce
            .matmul_batch(x_seq, seq_len, &mut proj_all);
        for t in 0..seq_len {
            self.proj_buf
                .copy_from_slice(&proj_all[t * in_w..(t + 1) * in_w]);
            self.local_step_core();
            mixed_all[t * w..(t + 1) * w].copy_from_slice(&self.mixed_buf);
        }
        self.out_or_expand
            .matmul_batch(&mixed_all, seq_len, out_seq);
        if let Some(ob) = &self.out_or_expand_b {
            let d = ob.len();
            for row in out_seq.chunks_exact_mut(d) {
                for (dst, &bi) in row.iter_mut().zip(ob) {
                    *dst += bi;
                }
            }
        }
    }
}

enum BlockMem {
    Omega(Box<OmegaBlockMem>),
    Attn(Box<AttnBlockMem>),
    Local(Box<LocalBlockMem>),
}

impl BlockMem {
    fn reset(&mut self) {
        match self {
            Self::Omega(m) => m.reset(),
            Self::Attn(m) => m.reset(),
            Self::Local(m) => m.reset(),
        }
    }

    fn step(&mut self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Omega(m) => m.step(x, out),
            Self::Attn(m) => m.step(x, out),
            Self::Local(m) => m.step(x, out),
        }
    }

    fn prefill(&mut self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        match self {
            Self::Omega(m) => m.prefill(x_seq, seq_len, out_seq),
            Self::Attn(m) => m.prefill(x_seq, seq_len, out_seq),
            Self::Local(m) => m.prefill(x_seq, seq_len, out_seq),
        }
    }
}

struct BlockEngine {
    ln1_w: Vec<f32>,
    post_ln1_w: Option<Vec<f32>>,
    ln2_w: Vec<f32>,
    post_ln2_w: Option<Vec<f32>>,
    mem_gate: Option<(Vec<f32>, f32)>,
    local: Option<CausalLocalMixerEngine>,
    mem: BlockMem,
    mlp: MlpEngine,
}

impl BlockEngine {
    fn build_wrap(
        d: usize,
        wrap: &EngineWrapSpec,
        mlp: &EngineMlpSpec,
        mem: BlockMem,
        quantize_q8: bool,
    ) -> Option<Self> {
        if wrap.ln1_w.is_null()
            || wrap.ln2_w.is_null()
            || mlp.w1.is_null()
            || mlp.w3.is_null()
            || mlp.w2.is_null()
        {
            return None;
        }
        let ln1_w = unsafe { slice::from_raw_parts(wrap.ln1_w, d) }.to_vec();
        let ln2_w = unsafe { slice::from_raw_parts(wrap.ln2_w, d) }.to_vec();
        let post_ln1_w = if !wrap.post_ln1_w.is_null() {
            Some(unsafe { slice::from_raw_parts(wrap.post_ln1_w, d) }.to_vec())
        } else {
            None
        };
        let post_ln2_w = if !wrap.post_ln2_w.is_null() {
            Some(unsafe { slice::from_raw_parts(wrap.post_ln2_w, d) }.to_vec())
        } else {
            None
        };
        let mem_gate = if !wrap.mem_gate_w.is_null() {
            Some((
                unsafe { slice::from_raw_parts(wrap.mem_gate_w, d) }.to_vec(),
                wrap.mem_gate_b,
            ))
        } else {
            None
        };
        let local = if wrap.local_lags > 0
            && wrap.local_rank > 0
            && !wrap.local_reduce.is_null()
            && !wrap.local_taps.is_null()
            && !wrap.local_expand.is_null()
        {
            let red = unsafe { slice::from_raw_parts(wrap.local_reduce, wrap.local_rank * d) };
            let taps = unsafe {
                slice::from_raw_parts(wrap.local_taps, wrap.local_lags * wrap.local_rank)
            };
            let exp = unsafe { slice::from_raw_parts(wrap.local_expand, d * wrap.local_rank) };
            Some(CausalLocalMixerEngine::new(
                d,
                wrap.local_lags,
                wrap.local_rank,
                red,
                taps,
                exp,
                quantize_q8,
            ))
        } else {
            None
        };

        let hid = mlp.hidden;
        let ne = mlp.num_experts;
        if hid == 0 || ne == 0 {
            return None;
        }
        let mlp_engine = if ne == 1 {
            let w1 = unsafe { slice::from_raw_parts(mlp.w1, hid * d) };
            let w3 = unsafe { slice::from_raw_parts(mlp.w3, hid * d) };
            let w2 = unsafe { slice::from_raw_parts(mlp.w2, d * hid) };
            MlpEngine::Dense(SwiGluEngine::new(d, hid, w1, w3, w2, quantize_q8))
        } else {
            if mlp.router_w.is_null() || mlp.top_k == 0 || mlp.top_k > ne {
                return None;
            }
            let rw = unsafe { slice::from_raw_parts(mlp.router_w, ne * d) };
            let w1_all = unsafe { slice::from_raw_parts(mlp.w1, ne * hid * d) };
            let w3_all = unsafe { slice::from_raw_parts(mlp.w3, ne * hid * d) };
            let w2_all = unsafe { slice::from_raw_parts(mlp.w2, ne * d * hid) };
            let mut experts = Vec::with_capacity(ne);
            for e in 0..ne {
                let s1 = &w1_all[e * hid * d..(e + 1) * hid * d];
                let s3 = &w3_all[e * hid * d..(e + 1) * hid * d];
                let s2 = &w2_all[e * d * hid..(e + 1) * d * hid];
                experts.push(SwiGluEngine::new(d, hid, s1, s3, s2, quantize_q8));
            }
            MlpEngine::Moe {
                router: WeightMatrix::from_slice(ne, d, rw, quantize_q8),
                experts,
                top_k: mlp.top_k,
                logits: vec![0.0; ne],
                chosen: vec![(0, 0.0); ne],
            }
        };

        Some(Self {
            ln1_w,
            post_ln1_w,
            ln2_w,
            post_ln2_w,
            mem_gate,
            local,
            mem,
            mlp: mlp_engine,
        })
    }
}

struct PonderEngine {
    norm_w: Vec<f32>,
    proj_w: WeightMatrix,
    halt_w: Vec<f32>,
    halt_b: f32,
}

pub struct DecoderEngine {
    meta: EngineMeta,
    embed: Option<WeightMatrix>,
    lm_head: Option<WeightMatrix>,
    final_norm: Vec<f32>,
    ponder: Option<PonderEngine>,
    blocks: Vec<BlockEngine>,
    // Preallocated scratch buffers (zero steady-state alloc)
    hidden: Vec<f32>,
    norm_buf: Vec<f32>,
    mem_out: Vec<f32>,
    tmp_buf: Vec<f32>,
    ffn_out: Vec<f32>,
    ponder_acc: Vec<f32>,
    ponder_norm: Vec<f32>,
    ponder_delta: Vec<f32>,
    top_k_buf: Vec<(usize, f32)>,
    rng_state: u64,
}

impl DecoderEngine {
    pub fn new(meta: EngineMeta) -> Option<Self> {
        if meta.vocab_size == 0
            || meta.d_model == 0
            || meta.ponder_steps == 0
            || meta.rms_norm_eps <= 0.0
        {
            return None;
        }
        let d = meta.d_model;
        Some(Self {
            meta,
            embed: None,
            lm_head: None,
            final_norm: vec![1.0; d],
            ponder: None,
            blocks: Vec::new(),
            hidden: vec![0.0; d],
            norm_buf: vec![0.0; d],
            mem_out: vec![0.0; d],
            tmp_buf: vec![0.0; d],
            ffn_out: vec![0.0; d],
            ponder_acc: vec![0.0; d],
            ponder_norm: vec![0.0; d],
            ponder_delta: vec![0.0; d],
            top_k_buf: vec![(0, 0.0); meta.vocab_size],
            rng_state: 0x9E37_79B9_7F4A_7C15,
        })
    }

    pub fn set_embeddings(
        &mut self,
        embed_w: &[f32],
        lm_head_w: Option<&[f32]>,
        final_norm_w: &[f32],
    ) -> bool {
        let v = self.meta.vocab_size;
        let d = self.meta.d_model;
        if embed_w.len() != v * d
            || final_norm_w.len() != d
            || !embed_w.iter().all(|x| x.is_finite())
            || !final_norm_w.iter().all(|x| x.is_finite())
        {
            return false;
        }
        if let Some(hw) = lm_head_w {
            if hw.len() != v * d || !hw.iter().all(|x| x.is_finite()) {
                return false;
            }
        }
        let q8 = self.meta.quantize_q8 == 1;
        self.embed = Some(WeightMatrix::from_slice(v, d, embed_w, q8));
        self.lm_head = lm_head_w.map(|hw| WeightMatrix::from_slice(v, d, hw, q8));
        self.final_norm.copy_from_slice(final_norm_w);
        true
    }

    pub fn set_ponder(
        &mut self,
        norm_w: &[f32],
        proj_w: &[f32],
        halt_w: &[f32],
        halt_b: f32,
    ) -> bool {
        let d = self.meta.d_model;
        if norm_w.len() != d
            || proj_w.len() != d * d
            || halt_w.len() != d
            || !halt_b.is_finite()
            || !norm_w.iter().all(|x| x.is_finite())
            || !proj_w.iter().all(|x| x.is_finite())
            || !halt_w.iter().all(|x| x.is_finite())
        {
            return false;
        }
        let q8 = self.meta.quantize_q8 == 1;
        self.ponder = Some(PonderEngine {
            norm_w: norm_w.to_vec(),
            proj_w: WeightMatrix::from_slice(d, d, proj_w, q8),
            halt_w: halt_w.to_vec(),
            halt_b,
        });
        true
    }

    pub fn reset(&mut self) {
        for blk in &mut self.blocks {
            blk.mem.reset();
            if let Some(loc) = &mut blk.local {
                loc.reset();
            }
        }
    }

    pub fn step_hidden_only(&mut self, token_id: u32) -> bool {
        let idx = token_id as usize;
        let Some(embed) = &self.embed else {
            return false;
        };
        if idx >= embed.rows() {
            return false;
        }
        embed.write_embed_row(idx, &mut self.hidden);
        let d = self.meta.d_model;
        let eps = self.meta.rms_norm_eps;

        for blk in &mut self.blocks {
            rms_norm_slice(&self.hidden, &blk.ln1_w, eps, &mut self.norm_buf);
            blk.mem.step(&self.norm_buf, &mut self.mem_out);
            if let Some((gw, gb)) = &blk.mem_gate {
                let sig = sigmoid_f32(dot_f32(gw, &self.norm_buf) + *gb);
                for v in &mut self.mem_out {
                    *v *= sig;
                }
            }
            if let Some(loc) = &mut blk.local {
                loc.step_add(&self.norm_buf, &mut self.mem_out, &mut self.tmp_buf);
            }
            if let Some(pln1) = &blk.post_ln1_w {
                self.tmp_buf.copy_from_slice(&self.mem_out);
                rms_norm_slice(&self.tmp_buf, pln1, eps, &mut self.mem_out);
            }
            for i in 0..d {
                self.hidden[i] += self.mem_out[i];
            }
            rms_norm_slice(&self.hidden, &blk.ln2_w, eps, &mut self.norm_buf);
            blk.mlp
                .forward(&self.norm_buf, &mut self.ffn_out, &mut self.tmp_buf);
            if let Some(pln2) = &blk.post_ln2_w {
                self.tmp_buf.copy_from_slice(&self.ffn_out);
                rms_norm_slice(&self.tmp_buf, pln2, eps, &mut self.ffn_out);
            }
            for i in 0..d {
                self.hidden[i] += self.ffn_out[i];
            }
        }

        if let Some(ponder) = &self.ponder {
            let steps = self.meta.ponder_steps;
            let thresh = self.meta.ponder_threshold as f32;
            self.ponder_acc.fill(0.0);
            let mut rem = 1.0f32;
            for step in 0..steps {
                let halt_p = sigmoid_f32(dot_f32(&ponder.halt_w, &self.hidden) + ponder.halt_b);
                let weight = if step + 1 == steps { rem } else { rem * halt_p };
                rms_norm_slice(&self.hidden, &ponder.norm_w, eps, &mut self.ponder_norm);
                ponder
                    .proj_w
                    .matvec(&self.ponder_norm, &mut self.ponder_delta);
                for i in 0..d {
                    let cur = self.hidden[i] + silu_f32(self.ponder_delta[i]);
                    self.hidden[i] = cur;
                    self.ponder_acc[i] += weight * cur;
                }
                rem *= 1.0 - halt_p;
                if rem < (1.0 - thresh) {
                    if step + 1 < steps {
                        for i in 0..d {
                            self.ponder_acc[i] += rem * self.hidden[i];
                        }
                    }
                    break;
                }
            }
            self.hidden.copy_from_slice(&self.ponder_acc);
        }
        true
    }

    pub fn compute_logits(&mut self, logits_out: &mut [f32]) -> bool {
        let eps = self.meta.rms_norm_eps;
        rms_norm_slice(&self.hidden, &self.final_norm, eps, &mut self.norm_buf);
        let head = if self.meta.tie_word_embeddings == 1 {
            self.embed.as_ref()
        } else {
            self.lm_head.as_ref().or(self.embed.as_ref())
        };
        let Some(w) = head else {
            return false;
        };
        if logits_out.len() != w.rows() {
            return false;
        }
        w.matvec(&self.norm_buf, logits_out);
        true
    }

    pub fn prefill_hidden_batch(&mut self, tokens: &[u32]) -> bool {
        if tokens.is_empty() {
            return true;
        }
        if tokens.len() == 1 {
            return self.step_hidden_only(tokens[0]);
        }
        let Some(embed) = &self.embed else {
            return false;
        };
        let v_rows = embed.rows();
        if tokens.iter().any(|&t| (t as usize) >= v_rows) {
            return false;
        }
        let d = self.meta.d_model;
        let eps = self.meta.rms_norm_eps;
        const CHUNK: usize = 32;
        let mut h_seq = vec![0.0f32; CHUNK * d];
        let mut norm_seq = vec![0.0f32; CHUNK * d];
        let mut mem_seq = vec![0.0f32; CHUNK * d];
        let mut ffn_seq = vec![0.0f32; CHUNK * d];

        for chunk in tokens.chunks(CHUNK) {
            let m = chunk.len();
            let hs = &mut h_seq[..m * d];
            let ns = &mut norm_seq[..m * d];
            let ms = &mut mem_seq[..m * d];
            let fs = &mut ffn_seq[..m * d];
            for (t, &tok) in chunk.iter().enumerate() {
                embed.write_embed_row(tok as usize, &mut hs[t * d..(t + 1) * d]);
            }
            for blk in &mut self.blocks {
                for t in 0..m {
                    rms_norm_slice(
                        &hs[t * d..(t + 1) * d],
                        &blk.ln1_w,
                        eps,
                        &mut ns[t * d..(t + 1) * d],
                    );
                }
                blk.mem.prefill(ns, m, ms);
                if let Some((gw, gb)) = &blk.mem_gate {
                    for t in 0..m {
                        let sig = sigmoid_f32(dot_f32(gw, &ns[t * d..(t + 1) * d]) + *gb);
                        for v in &mut ms[t * d..(t + 1) * d] {
                            *v *= sig;
                        }
                    }
                }
                if let Some(loc) = &mut blk.local {
                    loc.prefill_add(ns, m, d, ms);
                }
                if let Some(pln1) = &blk.post_ln1_w {
                    for t in 0..m {
                        self.tmp_buf.copy_from_slice(&ms[t * d..(t + 1) * d]);
                        rms_norm_slice(&self.tmp_buf, pln1, eps, &mut ms[t * d..(t + 1) * d]);
                    }
                }
                for (dst, &v) in hs.iter_mut().zip(ms.iter()) {
                    *dst += v;
                }
                for t in 0..m {
                    rms_norm_slice(
                        &hs[t * d..(t + 1) * d],
                        &blk.ln2_w,
                        eps,
                        &mut ns[t * d..(t + 1) * d],
                    );
                }
                blk.mlp.prefill(ns, m, d, fs, &mut self.tmp_buf);
                if let Some(pln2) = &blk.post_ln2_w {
                    for t in 0..m {
                        self.tmp_buf.copy_from_slice(&fs[t * d..(t + 1) * d]);
                        rms_norm_slice(&self.tmp_buf, pln2, eps, &mut fs[t * d..(t + 1) * d]);
                    }
                }
                for (dst, &v) in hs.iter_mut().zip(fs.iter()) {
                    *dst += v;
                }
            }
            self.hidden.copy_from_slice(&hs[(m - 1) * d..m * d]);
        }
        true
    }

    pub fn step_token(&mut self, token_id: u32, logits_out: &mut [f32]) -> bool {
        self.step_hidden_only(token_id) && self.compute_logits(logits_out)
    }

    fn next_rand_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        temperature: f32,
        top_k: usize,
        out_ids: &mut Vec<u32>,
    ) -> bool {
        if prompt.is_empty() || self.embed.is_none() {
            return false;
        }
        if !self.prefill_hidden_batch(&prompt[..prompt.len() - 1]) {
            return false;
        }
        let v = self.meta.vocab_size;
        let mut logits = vec![0.0f32; v];
        let mut cur = *prompt.last().unwrap();
        for _ in 0..max_new_tokens {
            if !self.step_token(cur, &mut logits) {
                return false;
            }
            let next_id = if temperature <= 0.0 || top_k == 1 {
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &val) in logits.iter().enumerate() {
                    if val > best_v {
                        best_v = val;
                        best_i = i;
                    }
                }
                best_i as u32
            } else {
                let inv_t = 1.0 / temperature;
                let k = if top_k == 0 || top_k > v { v } else { top_k };
                if k == v {
                    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for (i, &val) in logits.iter().enumerate() {
                        let p = ((val - max_v) * inv_t).exp();
                        self.top_k_buf[i] = (i, p);
                        sum += p;
                    }
                    let u = self.next_rand_f32() * sum;
                    let mut acc = 0.0f32;
                    let mut chosen = self.top_k_buf[v - 1].0;
                    for &(id, p) in &self.top_k_buf {
                        acc += p;
                        if acc >= u {
                            chosen = id;
                            break;
                        }
                    }
                    chosen as u32
                } else {
                    for (i, &val) in logits.iter().enumerate() {
                        self.top_k_buf[i] = (i, val * inv_t);
                    }
                    self.top_k_buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let max_v = self.top_k_buf[0].1;
                    let mut sum = 0.0f32;
                    for item in &mut self.top_k_buf[..k] {
                        let p = (item.1 - max_v).exp();
                        item.1 = p;
                        sum += p;
                    }
                    let u = self.next_rand_f32() * sum;
                    let mut acc = 0.0f32;
                    let mut chosen = self.top_k_buf[k - 1].0;
                    for &(id, p) in &self.top_k_buf[..k] {
                        acc += p;
                        if acc >= u {
                            chosen = id;
                            break;
                        }
                    }
                    chosen as u32
                }
            };
            out_ids.push(next_id);
            cur = next_id;
            if eos_token_id.is_some_and(|eos| next_id == eos) {
                break;
            }
        }
        true
    }
}

#[no_mangle]
pub extern "C" fn shrf_engine_new(meta: EngineMeta) -> *mut DecoderEngine {
    let Some(engine) = DecoderEngine::new(meta) else {
        return std::ptr::null_mut();
    };
    let mem = unsafe { alloc(AllocLayout::new::<DecoderEngine>()).cast::<DecoderEngine>() };
    if mem.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        mem.write(engine);
    }
    mem
}

/// # Safety
/// `eng` must be null or returned by `shrf_engine_new`.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_free(eng: *mut DecoderEngine) {
    if !eng.is_null() {
        eng.drop_in_place();
        dealloc(eng.cast::<u8>(), AllocLayout::new::<DecoderEngine>());
    }
}

/// # Safety
/// `eng` must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_reset(eng: *mut DecoderEngine) {
    if !eng.is_null() && eng.is_aligned() {
        (&mut *eng).reset();
    }
}

/// # Safety
/// `eng` must be valid and input buffers must match dimensions (`vocab * d` and `d`).
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_set_embeddings(
    eng: *mut DecoderEngine,
    embed_w: *const f32,
    lm_head_w: *const f32,
    final_norm_w: *const f32,
) -> bool {
    if eng.is_null()
        || !eng.is_aligned()
        || embed_w.is_null()
        || !embed_w.is_aligned()
        || final_norm_w.is_null()
        || !final_norm_w.is_aligned()
        || (!lm_head_w.is_null() && !lm_head_w.is_aligned())
    {
        return false;
    }
    let e = &mut *eng;
    let vd = e.meta.vocab_size * e.meta.d_model;
    let d = e.meta.d_model;
    let emb = slice::from_raw_parts(embed_w, vd);
    let head = if lm_head_w.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(lm_head_w, vd))
    };
    let fnw = slice::from_raw_parts(final_norm_w, d);
    e.set_embeddings(emb, head, fnw)
}

/// # Safety
/// `eng` must be valid and ponder weight pointers must match `[d]`, `[d*d]`, `[d]`.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_set_ponder(
    eng: *mut DecoderEngine,
    norm_w: *const f32,
    proj_w: *const f32,
    halt_w: *const f32,
    halt_b: f32,
) -> bool {
    if eng.is_null()
        || !eng.is_aligned()
        || norm_w.is_null()
        || !norm_w.is_aligned()
        || proj_w.is_null()
        || !proj_w.is_aligned()
        || halt_w.is_null()
        || !halt_w.is_aligned()
    {
        return false;
    }
    let e = &mut *eng;
    let d = e.meta.d_model;
    let nw = slice::from_raw_parts(norm_w, d);
    let pw = slice::from_raw_parts(proj_w, d * d);
    let hw = slice::from_raw_parts(halt_w, d);
    e.set_ponder(nw, pw, hw, halt_b)
}

/// # Safety
/// All pointers in `wrap`, `mlp`, and `omega_w` must be valid for the block dimensions.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_add_omega_block(
    eng: *mut DecoderEngine,
    wrap: EngineWrapSpec,
    mlp: EngineMlpSpec,
    cfg: OmegaConfig,
    omega_w: *const f32,
) -> bool {
    if eng.is_null() || !eng.is_aligned() || omega_w.is_null() || !omega_w.is_aligned() {
        return false;
    }
    let e = &mut *eng;
    if cfg.d_model != e.meta.d_model {
        return false;
    }
    let Some(layout) = cfg.layout() else {
        return false;
    };
    let w_slice = slice::from_raw_parts(omega_w, layout.weights_len);
    let q8 = e.meta.quantize_q8 == 1;
    let Some(om) = OmegaBlockMem::from_packed(cfg, w_slice, q8) else {
        return false;
    };
    let Some(blk) = BlockEngine::build_wrap(
        e.meta.d_model,
        &wrap,
        &mlp,
        BlockMem::Omega(Box::new(om)),
        q8,
    ) else {
        return false;
    };
    e.blocks.push(blk);
    true
}

/// # Safety
/// All pointers in `wrap`, `mlp`, and `attn` must be valid for the block dimensions.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_add_attn_block(
    eng: *mut DecoderEngine,
    wrap: EngineWrapSpec,
    mlp: EngineMlpSpec,
    attn: EngineAttnSpec,
) -> bool {
    if eng.is_null() || !eng.is_aligned() {
        return false;
    }
    let e = &mut *eng;
    let q8 = e.meta.quantize_q8 == 1;
    let Some(am) = AttnBlockMem::from_spec(e.meta.d_model, &attn, q8) else {
        return false;
    };
    let Some(blk) = BlockEngine::build_wrap(
        e.meta.d_model,
        &wrap,
        &mlp,
        BlockMem::Attn(Box::new(am)),
        q8,
    ) else {
        return false;
    };
    e.blocks.push(blk);
    true
}

/// # Safety
/// All pointers in `wrap`, `mlp`, and `loc` must be valid for the block dimensions.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_add_local_block(
    eng: *mut DecoderEngine,
    wrap: EngineWrapSpec,
    mlp: EngineMlpSpec,
    loc: EngineLocalSpec,
) -> bool {
    if eng.is_null() || !eng.is_aligned() {
        return false;
    }
    let e = &mut *eng;
    let q8 = e.meta.quantize_q8 == 1;
    let Some(lm) = LocalBlockMem::from_spec(e.meta.d_model, &loc, q8) else {
        return false;
    };
    let Some(blk) = BlockEngine::build_wrap(
        e.meta.d_model,
        &wrap,
        &mlp,
        BlockMem::Local(Box::new(lm)),
        q8,
    ) else {
        return false;
    };
    e.blocks.push(blk);
    true
}

/// # Safety
/// `eng` must be valid and `logits_out` must hold `vocab_size` writable `f32` entries.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_step_token(
    eng: *mut DecoderEngine,
    token_id: u32,
    logits_out: *mut f32,
) -> bool {
    if eng.is_null() || !eng.is_aligned() || logits_out.is_null() || !logits_out.is_aligned() {
        return false;
    }
    let e = &mut *eng;
    let out = slice::from_raw_parts_mut(logits_out, e.meta.vocab_size);
    e.step_token(token_id, out)
}

/// # Safety
/// `eng` must be valid, `token_ids` must hold `len` valid ids, `last_logits_out` `vocab_size` floats.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_prefill_ids(
    eng: *mut DecoderEngine,
    token_ids: *const u32,
    len: usize,
    last_logits_out: *mut f32,
) -> bool {
    if eng.is_null()
        || !eng.is_aligned()
        || token_ids.is_null()
        || !token_ids.is_aligned()
        || last_logits_out.is_null()
        || !last_logits_out.is_aligned()
        || len == 0
    {
        return false;
    }
    let e = &mut *eng;
    let ids = slice::from_raw_parts(token_ids, len);
    if !e.prefill_hidden_batch(&ids[..len - 1]) {
        return false;
    }
    let out = slice::from_raw_parts_mut(last_logits_out, e.meta.vocab_size);
    e.step_token(ids[len - 1], out)
}

/// # Safety
/// `eng` must be valid, `prompt_ids` holds `prompt_len`, `out_ids` holds `max_new_tokens`.
#[no_mangle]
pub unsafe extern "C" fn shrf_engine_generate(
    eng: *mut DecoderEngine,
    prompt_ids: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    eos_token_id: i64,
    temperature: f32,
    top_k: usize,
    out_ids: *mut u32,
) -> usize {
    if eng.is_null()
        || !eng.is_aligned()
        || prompt_ids.is_null()
        || out_ids.is_null()
        || prompt_len == 0
    {
        return 0;
    }
    let e = &mut *eng;
    let prompt = slice::from_raw_parts(prompt_ids, prompt_len);
    let eos = if eos_token_id >= 0 {
        Some(eos_token_id as u32)
    } else {
        None
    };
    let mut gen = Vec::with_capacity(max_new_tokens);
    if !e.generate(prompt, max_new_tokens, eos, temperature, top_k, &mut gen) {
        return 0;
    }
    let n = gen.len().min(max_new_tokens);
    slice::from_raw_parts_mut(out_ids, n).copy_from_slice(&gen[..n]);
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn build_omega_weights(cfg: OmegaConfig) -> Vec<f32> {
        let layout = cfg.layout().unwrap();
        let mut w = det_vec(layout.weights_len, 0.12, 42);
        for b in &mut w[layout.sa_b_off..layout.sb_w_off] {
            *b = 2.5;
        }
        w
    }

    fn build_test_engine(q8: bool, moe: bool, ponder: usize) -> DecoderEngine {
        let meta = EngineMeta {
            vocab_size: 32,
            d_model: 16,
            tie_word_embeddings: 1,
            quantize_q8: usize::from(q8),
            ponder_steps: ponder,
            rms_norm_eps: 1e-6,
            ponder_threshold: 0.99,
        };
        let mut eng = DecoderEngine::new(meta).unwrap();
        let d = meta.d_model;
        let v = meta.vocab_size;
        let emb = det_vec(v * d, 0.2, 1);
        let fnorm = vec![1.0f32; d];
        eng.set_embeddings(&emb, None, &fnorm);
        if ponder > 1 {
            let pw = det_vec(d * d, 0.1, 9);
            let hw = det_vec(d, 0.05, 10);
            eng.set_ponder(&fnorm, &pw, &hw, 0.5);
        }

        let hid = 24usize;
        let ne = if moe { 3 } else { 1 };
        let router_w = det_vec(ne * d, 0.2, 77);
        let w1 = det_vec(ne * hid * d, 0.15, 78);
        let w3 = det_vec(ne * hid * d, 0.15, 79);
        let w2 = det_vec(ne * d * hid, 0.15, 80);

        let omega_cfg = OmegaConfig {
            d_model: d,
            sem_heads: 2,
            assoc_heads: 2,
            assoc_slots: 4,
            assoc_top_k: 2,
            r_key: 4,
            d_value: 8,
            write_lag: 1,
            use_rope: 1,
            surprise_gate: 1,
            use_output_gate: 1,
            route_tau: 0.1,
            gate_power: 1.0,
            rope_theta: 10000.0,
            use_short_conv: 1,
            short_conv_size: 4,
            use_output_norm: 1,
            assoc_decay: 1,
        };
        let mut ow = build_omega_weights(omega_cfg);
        let ol = omega_cfg.layout().unwrap();
        for b in &mut ow[ol.ogate_w_off..ol.ogate_b_off] {
            *b = 0.05;
        }
        for b in &mut ow[ol.ogate_b_off..ol.conv_w_off] {
            *b = 1.0;
        }
        for b in &mut ow[ol.onorm_off..ol.aa_w_off] {
            *b = 1.0;
        }
        let wrap = EngineWrapSpec {
            ln1_w: fnorm.as_ptr(),
            post_ln1_w: std::ptr::null(),
            ln2_w: fnorm.as_ptr(),
            post_ln2_w: std::ptr::null(),
            mem_gate_w: std::ptr::null(),
            mem_gate_b: 0.0,
            local_lags: 0,
            local_rank: 0,
            local_reduce: std::ptr::null(),
            local_taps: std::ptr::null(),
            local_expand: std::ptr::null(),
        };
        let mlp = EngineMlpSpec {
            hidden: hid,
            num_experts: ne,
            top_k: if moe { 2 } else { 1 },
            router_w: router_w.as_ptr(),
            w1: w1.as_ptr(),
            w3: w3.as_ptr(),
            w2: w2.as_ptr(),
        };
        unsafe {
            assert!(shrf_engine_add_omega_block(
                &mut eng,
                wrap,
                mlp,
                omega_cfg,
                ow.as_ptr()
            ));
        }

        let nh = 4usize;
        let nkv = 2usize;
        let hd = 4usize;
        let qw = det_vec(nh * hd * d, 0.15, 11);
        let kw = det_vec(nkv * hd * d, 0.15, 12);
        let vw = det_vec(nkv * hd * d, 0.15, 13);
        let oww = det_vec(d * nh * hd, 0.15, 14);
        let qn = vec![1.0f32; hd];
        let kn = vec![1.0f32; hd];
        let attn = EngineAttnSpec {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            window_size: 4,
            has_window: 1,
            has_bias: 0,
            has_qk_norm: 1,
            has_gate: 0,
            rope_half: 1,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            q_w: qw.as_ptr(),
            q_b: std::ptr::null(),
            k_w: kw.as_ptr(),
            k_b: std::ptr::null(),
            v_w: vw.as_ptr(),
            v_b: std::ptr::null(),
            o_w: oww.as_ptr(),
            o_b: std::ptr::null(),
            q_norm: qn.as_ptr(),
            k_norm: kn.as_ptr(),
            gate_w: std::ptr::null(),
            gate_b: std::ptr::null(),
        };
        unsafe {
            assert!(shrf_engine_add_attn_block(&mut eng, wrap, mlp, attn));
        }

        let in_w = det_vec(3 * d * d, 0.15, 21);
        let taps = det_vec(3 * d, 0.2, 22);
        let out_w = det_vec(d * d, 0.15, 23);
        let loc = EngineLocalSpec {
            gated: 1,
            include_current: 1,
            lags: 3,
            width: d,
            has_bias: 0,
            in_or_reduce_w: in_w.as_ptr(),
            in_or_reduce_b: std::ptr::null(),
            taps: taps.as_ptr(),
            out_or_expand_w: out_w.as_ptr(),
            out_or_expand_b: std::ptr::null(),
        };
        unsafe {
            assert!(shrf_engine_add_local_block(&mut eng, wrap, mlp, loc));
        }
        eng
    }

    #[test]
    fn engine_f32_and_q8_step_reset_and_parity() {
        let mut f32_eng = build_test_engine(false, true, 2);
        let mut q8_eng = build_test_engine(true, true, 2);
        let prompt = [1u32, 7, 3, 19, 4, 12];
        let mut l_step = vec![0.0f32; 32];
        for &tok in &prompt {
            assert!(f32_eng.step_token(tok, &mut l_step));
        }
        assert!(l_step.iter().all(|v| v.is_finite()));

        // Reset & replay must match identically
        f32_eng.reset();
        let mut l_prefill = vec![0.0f32; 32];
        unsafe {
            assert!(shrf_engine_prefill_ids(
                &mut f32_eng,
                prompt.as_ptr(),
                prompt.len(),
                l_prefill.as_mut_ptr()
            ));
        }
        for (a, b) in l_step.iter().zip(&l_prefill) {
            assert!((a - b).abs() < 1e-6);
        }

        // Q8 logits should remain closely correlated with FP32
        let mut l_q8 = vec![0.0f32; 32];
        for &tok in &prompt {
            assert!(q8_eng.step_token(tok, &mut l_q8));
        }
        let dot: f32 = l_step.iter().zip(&l_q8).map(|(a, b)| a * b).sum();
        let n1: f32 = l_step.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n2: f32 = l_q8.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (n1 * n2).max(1e-8);
        assert!(cos > 0.99, "Q8 cosine similarity too low: {cos}");
    }
}
