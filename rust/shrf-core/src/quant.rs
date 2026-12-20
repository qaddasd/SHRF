//! Quantized weight storage (FP32, block-32 Q8_0, block-32 Q4_0) and tiled AVX2+FMA GEMM/matvec kernels.
use std::cell::RefCell;
use std::slice;

use crate::pool::MatvecPool;
use crate::search::dot_f32;

pub const Q_BLOCK: usize = 32;
pub const Q4_BYTES_PER_BLOCK: usize = Q_BLOCK / 2;
const ROW_ALIGN: usize = 16; // 16 * sizeof(f32) = 64 bytes (1 cache line)
/// Minimum block `max_abs` below which `127.0 / max_abs` would overflow `f32::MAX` (`~3.73e-37`).
const Q8_MIN_SCALE_ABS: f32 = 1e-36;
const MIN_F32_WORK_PER_THREAD: usize = 65_536;
const MIN_Q8_WORK_PER_THREAD: usize = 131_072;
const MIN_Q4_WORK_PER_THREAD: usize = 163_840;

thread_local! {
    static Q8_SCRATCH: RefCell<(Vec<i8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

#[inline]
fn choose_threads(
    pool: &MatvecPool,
    work: usize,
    rows: usize,
    min_work_per_thread: usize,
) -> usize {
    let chunks = rows.div_ceil(ROW_ALIGN);
    if chunks < 2 || work < min_work_per_thread.saturating_mul(2) {
        return 1;
    }
    let by_work = work / min_work_per_thread;
    pool.max_threads.min(chunks).min(by_work).max(1)
}

#[inline]
fn partition_rows_aligned(rows: usize, tid: usize, n_threads: usize) -> (usize, usize) {
    let chunks = rows.div_ceil(ROW_ALIGN);
    let c_start = (chunks * tid) / n_threads;
    let c_end = (chunks * (tid + 1)) / n_threads;
    (
        (c_start * ROW_ALIGN).min(rows),
        (c_end * ROW_ALIGN).min(rows),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum QuantMode {
    F32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
}

impl QuantMode {
    #[inline]
    pub fn from_usize(v: usize) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::Q8_0),
            2 => Some(Self::Q4_0),
            _ => None,
        }
    }

    #[inline]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Some(Self::F32),
            "q8" | "q8_0" | "int8" => Some(Self::Q8_0),
            "q4" | "q4_0" | "int4" => Some(Self::Q4_0),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

#[derive(Clone)]
pub enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    /// Symmetric 32-element block Q8_0 (rows zero-padded to `padded_cols = blocks_per_row * 32`).
    Q8 {
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        padded_cols: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Symmetric 32-element block Q4_0:
    /// Each block stores 1 `f32` scale + 16 packed bytes (5.0 bits/weight).
    /// Split-half nibble layout: byte `j` (`0..16`) holds element `j` in low nibble
    /// (`b & 0x0F`, offset by +8 -> `[-8, 7]`) and element `j + 16` in high nibble
    /// (`(b >> 4) & 0x0F`, offset by +8 -> `[-8, 7]`). Tail elements past `cols` are 0 (`u4 = 8`).
    Q4 {
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        bytes_per_row: usize,
        data: Vec<u8>,
        scales: Vec<f32>,
    },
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

// ---------- F32 AVX2+FMA kernels ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_2rows_avx2(wa: &[f32], wb: &[f32], x: &[f32]) -> [f32; 2] {
    use std::arch::x86_64::*;
    let len = wa.len().min(wb.len()).min(x.len());
    let pa = wa.as_ptr();
    let pb = wb.as_ptr();
    let px = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let x0 = _mm256_loadu_ps(px.add(i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), x0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb.add(i)), x0, b0);
        let x1 = _mm256_loadu_ps(px.add(i + 8));
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), x1, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(pb.add(i + 8)), x1, b1);
        i += 16;
    }
    if i + 8 <= len {
        let x0 = _mm256_loadu_ps(px.add(i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), x0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb.add(i)), x0, b0);
        i += 8;
    }
    let mut out = [
        hsum256_ps(_mm256_add_ps(a0, a1)),
        hsum256_ps(_mm256_add_ps(b0, b1)),
    ];
    while i < len {
        let xi = *px.add(i);
        out[0] += *pa.add(i) * xi;
        out[1] += *pb.add(i) * xi;
        i += 1;
    }
    out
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_2x4_avx2(
    wa: &[f32],
    wb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 2] {
    use std::arch::x86_64::*;
    let len = wa.len();
    let pa = wa.as_ptr();
    let pb = wb.as_ptr();
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut b0, mut b1, mut b2, mut b3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 8 <= len {
        let wva = _mm256_loadu_ps(pa.add(i));
        let wvb = _mm256_loadu_ps(pb.add(i));
        let v0 = _mm256_loadu_ps(p0.add(i));
        a0 = _mm256_fmadd_ps(wva, v0, a0);
        b0 = _mm256_fmadd_ps(wvb, v0, b0);
        let v1 = _mm256_loadu_ps(p1.add(i));
        a1 = _mm256_fmadd_ps(wva, v1, a1);
        b1 = _mm256_fmadd_ps(wvb, v1, b1);
        let v2 = _mm256_loadu_ps(p2.add(i));
        a2 = _mm256_fmadd_ps(wva, v2, a2);
        b2 = _mm256_fmadd_ps(wvb, v2, b2);
        let v3 = _mm256_loadu_ps(p3.add(i));
        a3 = _mm256_fmadd_ps(wva, v3, a3);
        b3 = _mm256_fmadd_ps(wvb, v3, b3);
        i += 8;
    }
    let mut out = [
        [
            hsum256_ps(a0),
            hsum256_ps(a1),
            hsum256_ps(a2),
            hsum256_ps(a3),
        ],
        [
            hsum256_ps(b0),
            hsum256_ps(b1),
            hsum256_ps(b2),
            hsum256_ps(b3),
        ],
    ];
    while i < len {
        let fa = *pa.add(i);
        let fb = *pb.add(i);
        let s0 = *p0.add(i);
        let s1 = *p1.add(i);
        let s2 = *p2.add(i);
        let s3 = *p3.add(i);
        out[0][0] += fa * s0;
        out[0][1] += fa * s1;
        out[0][2] += fa * s2;
        out[0][3] += fa * s3;
        out[1][0] += fb * s0;
        out[1][1] += fb * s1;
        out[1][2] += fb * s2;
        out[1][3] += fb * s3;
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

#[inline]
fn dot_f32_2x4(
    wa: &[f32],
    wb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_2x4_avx2(wa, wb, x0, x1, x2, x3) };
        }
    }
    [dot_f32_4(wa, x0, x1, x2, x3), dot_f32_4(wb, x0, x1, x2, x3)]
}

#[inline]
fn matvec_f32_slice(w_sub: &[f32], cols: usize, x: &[f32], dst_slice: &mut [f32]) {
    let rows = dst_slice.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut r = 0usize;
            while r + 2 <= rows {
                let wa = &w_sub[r * cols..(r + 1) * cols];
                let wb = &w_sub[(r + 1) * cols..(r + 2) * cols];
                let vals = unsafe { dot_f32_2rows_avx2(wa, wb, x) };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                r += 2;
            }
            if r < rows {
                dst_slice[r] = dot_f32(&w_sub[r * cols..(r + 1) * cols], x);
            }
            return;
        }
    }
    for (dst, row) in dst_slice.iter_mut().zip(w_sub.chunks_exact(cols)) {
        *dst = dot_f32(row, x);
    }
}

// ---------- Block-32 Q8_0 activation quantization ----------

fn quantize_row_q8_scalar(x: &[f32], q_out: &mut [i8], s_out: &mut [f32]) {
    for (b, blk) in x.chunks(Q_BLOCK).enumerate() {
        let off = b * Q_BLOCK;
        let mut max_abs = 0.0f32;
        let mut has_non_finite = false;
        for &v in blk {
            if !v.is_finite() {
                has_non_finite = true;
            } else {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if has_non_finite {
            s_out[b] = f32::NAN;
            q_out[off..off + Q_BLOCK].fill(0);
        } else if max_abs > Q8_MIN_SCALE_ABS {
            s_out[b] = max_abs * (1.0 / 127.0);
            let inv = 127.0 / max_abs;
            for (j, &v) in blk.iter().enumerate() {
                q_out[off + j] = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            for j in blk.len()..Q_BLOCK {
                q_out[off + j] = 0;
            }
        } else {
            s_out[b] = 0.0;
            q_out[off..off + Q_BLOCK].fill(0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_q8_avx2(x: &[f32], q_out: &mut [i8], s_out: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let n_full = len / Q_BLOCK;
    let px = x.as_ptr();
    let pq = q_out.as_mut_ptr();
    let ps = s_out.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0);
    let cmin = _mm256_set1_ps(-127.0);
    let cmax = _mm256_set1_ps(127.0);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for b in 0..n_full {
        let off = b * Q_BLOCK;
        let v0 = _mm256_loadu_ps(px.add(off));
        let v1 = _mm256_loadu_ps(px.add(off + 8));
        let v2 = _mm256_loadu_ps(px.add(off + 16));
        let v3 = _mm256_loadu_ps(px.add(off + 24));

        // Explicitly detect any NaN lane before vmaxps (x86 vmaxps(NaN, finite) returns finite!).
        let u01 = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0),
            _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1),
        );
        let u23 = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_UNORD_Q>(v2, v2),
            _mm256_cmp_ps::<_CMP_UNORD_Q>(v3, v3),
        );
        let has_nan = _mm256_movemask_ps(_mm256_or_ps(u01, u23)) != 0;

        let m01 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v0),
            _mm256_andnot_ps(sign_mask, v1),
        );
        let m23 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v2),
            _mm256_andnot_ps(sign_mask, v3),
        );
        let m = _mm256_max_ps(m01, m23);
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_movehdup_ps(m2));
        let max_abs = _mm_cvtss_f32(m1);

        if has_nan || !max_abs.is_finite() {
            *ps.add(b) = f32::NAN;
            _mm256_storeu_si256(pq.add(off) as *mut __m256i, _mm256_setzero_si256());
        } else if max_abs > Q8_MIN_SCALE_ABS {
            *ps.add(b) = max_abs * (1.0 / 127.0);
            let inv = _mm256_set1_ps(127.0 / max_abs);
            let i0 = _mm256_cvtps_epi32(_mm256_max_ps(
                _mm256_min_ps(_mm256_mul_ps(v0, inv), cmax),
                cmin,
            ));
            let i1 = _mm256_cvtps_epi32(_mm256_max_ps(
                _mm256_min_ps(_mm256_mul_ps(v1, inv), cmax),
                cmin,
            ));
            let i2 = _mm256_cvtps_epi32(_mm256_max_ps(
                _mm256_min_ps(_mm256_mul_ps(v2, inv), cmax),
                cmin,
            ));
            let i3 = _mm256_cvtps_epi32(_mm256_max_ps(
                _mm256_min_ps(_mm256_mul_ps(v3, inv), cmax),
                cmin,
            ));
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let p0123 = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(p0123, perm);
            _mm256_storeu_si256(pq.add(off) as *mut __m256i, ordered);
        } else {
            *ps.add(b) = 0.0;
            _mm256_storeu_si256(pq.add(off) as *mut __m256i, _mm256_setzero_si256());
        }
    }
    let rem_start = n_full * Q_BLOCK;
    if rem_start < len {
        quantize_row_q8_scalar(
            &x[rem_start..len],
            &mut q_out[rem_start..rem_start + Q_BLOCK],
            &mut s_out[n_full..n_full + 1],
        );
    }
}

#[inline]
fn quantize_row_q8(x: &[f32], q_out: &mut [i8], s_out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { quantize_row_q8_avx2(x, q_out, s_out) };
            return;
        }
    }
    quantize_row_q8_scalar(x, q_out, s_out);
}

#[inline]
fn with_quantized_row<R>(x: &[f32], cols: usize, f: impl FnOnce(&[i8], &[f32]) -> R) -> R {
    let blocks = cols.div_ceil(Q_BLOCK);
    let padded = blocks * Q_BLOCK;
    Q8_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let (ref mut q, ref mut s) = *guard;
            if q.len() < padded {
                q.resize(padded, 0i8);
            }
            if s.len() < blocks {
                s.resize(blocks, 0.0f32);
            }
            quantize_row_q8(&x[..cols], &mut q[..padded], &mut s[..blocks]);
            f(&q[..padded], &s[..blocks])
        } else {
            let mut q = vec![0i8; padded];
            let mut s = vec![0.0f32; blocks];
            quantize_row_q8(&x[..cols], &mut q, &mut s);
            f(&q, &s)
        }
    })
}

#[inline]
fn with_quantized_batch<R>(
    x_seq: &[f32],
    seq_len: usize,
    cols: usize,
    f: impl FnOnce(&[i8], &[f32]) -> R,
) -> R {
    let blocks = cols.div_ceil(Q_BLOCK);
    let padded = blocks * Q_BLOCK;
    let total_q = seq_len * padded;
    let total_s = seq_len * blocks;
    Q8_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let (ref mut q, ref mut s) = *guard;
            if q.len() < total_q {
                q.resize(total_q, 0i8);
            }
            if s.len() < total_s {
                s.resize(total_s, 0.0f32);
            }
            for t in 0..seq_len {
                quantize_row_q8(
                    &x_seq[t * cols..(t + 1) * cols],
                    &mut q[t * padded..(t + 1) * padded],
                    &mut s[t * blocks..(t + 1) * blocks],
                );
            }
            f(&q[..total_q], &s[..total_s])
        } else {
            let mut q = vec![0i8; total_q];
            let mut s = vec![0.0f32; total_s];
            for t in 0..seq_len {
                quantize_row_q8(
                    &x_seq[t * cols..(t + 1) * cols],
                    &mut q[t * padded..(t + 1) * padded],
                    &mut s[t * blocks..(t + 1) * blocks],
                );
            }
            f(&q, &s)
        }
    })
}

// ---------- Integer AVX2+FMA Q8_0 x Q8_0 kernels ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_block_ps(
    abs_u: std::arch::x86_64::__m256i,
    signed_v: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let p16 = _mm256_maddubs_epi16(abs_u, signed_v);
    let p32 = _mm256_madd_epi16(p16, ones);
    _mm256_cvtepi32_ps(p32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_q8_avx2(qw: &[i8], sw: &[f32], qx: &[i8], sx: &[f32], blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let pw = qw.as_ptr();
    let psw = sw.as_ptr();
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let vw = _mm256_loadu_si256(pw.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let signed_w = _mm256_sign_epi8(vw, vx);
        let d = _mm256_set1_ps(*psw.add(b) * *psx.add(b));
        acc = _mm256_fmadd_ps(dot_u8_i8_block_ps(abs_x, signed_w, ones), d, acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_q8_2rows_avx2(
    w_sub: &[i8],
    s_sub: &[f32],
    padded_cols: usize,
    blocks: usize,
    qx: &[i8],
    sx: &[f32],
) -> [f32; 2] {
    use std::arch::x86_64::*;
    let pw0 = w_sub.as_ptr();
    let pw1 = pw0.add(padded_cols);
    let ps0 = s_sub.as_ptr();
    let ps1 = ps0.add(blocks);
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let sx_b = *psx.add(b);

        let w0 = _mm256_loadu_si256(pw0.add(off) as *const __m256i);
        let d0 = _mm256_set1_ps(*ps0.add(b) * sx_b);
        acc0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w0, vx), ones),
            d0,
            acc0,
        );

        let w1 = _mm256_loadu_si256(pw1.add(off) as *const __m256i);
        let d1 = _mm256_set1_ps(*ps1.add(b) * sx_b);
        acc1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w1, vx), ones),
            d1,
            acc1,
        );
    }
    [hsum256_ps(acc0), hsum256_ps(acc1)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_q8_4rows_avx2(
    w_sub: &[i8],
    s_sub: &[f32],
    padded_cols: usize,
    blocks: usize,
    qx: &[i8],
    sx: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let pw0 = w_sub.as_ptr();
    let pw1 = pw0.add(padded_cols);
    let pw2 = pw1.add(padded_cols);
    let pw3 = pw2.add(padded_cols);
    let ps0 = s_sub.as_ptr();
    let ps1 = ps0.add(blocks);
    let ps2 = ps1.add(blocks);
    let ps3 = ps2.add(blocks);
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let sx_b = *psx.add(b);

        let w0 = _mm256_loadu_si256(pw0.add(off) as *const __m256i);
        acc0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w0, vx), ones),
            _mm256_set1_ps(*ps0.add(b) * sx_b),
            acc0,
        );

        let w1 = _mm256_loadu_si256(pw1.add(off) as *const __m256i);
        acc1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w1, vx), ones),
            _mm256_set1_ps(*ps1.add(b) * sx_b),
            acc1,
        );

        let w2 = _mm256_loadu_si256(pw2.add(off) as *const __m256i);
        acc2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w2, vx), ones),
            _mm256_set1_ps(*ps2.add(b) * sx_b),
            acc2,
        );

        let w3 = _mm256_loadu_si256(pw3.add(off) as *const __m256i);
        acc3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w3, vx), ones),
            _mm256_set1_ps(*ps3.add(b) * sx_b),
            acc3,
        );
    }
    [
        hsum256_ps(acc0),
        hsum256_ps(acc1),
        hsum256_ps(acc2),
        hsum256_ps(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q8_q8_1x4_avx2(
    qw: &[i8],
    sw: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let pw = qw.as_ptr();
    let psw = sw.as_ptr();
    let (p0, p1, p2, p3) = (qx0.as_ptr(), qx1.as_ptr(), qx2.as_ptr(), qx3.as_ptr());
    let (s0, s1, s2, s3) = (sx0.as_ptr(), sx1.as_ptr(), sx2.as_ptr(), sx3.as_ptr());
    let ones = _mm256_set1_epi16(1);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vw = _mm256_loadu_si256(pw.add(off) as *const __m256i);
        let abs_w = _mm256_sign_epi8(vw, vw);
        let sw_b = *psw.add(b);

        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
        a0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x0, vw), ones),
            _mm256_set1_ps(sw_b * *s0.add(b)),
            a0,
        );

        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
        a1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x1, vw), ones),
            _mm256_set1_ps(sw_b * *s1.add(b)),
            a1,
        );

        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
        a2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x2, vw), ones),
            _mm256_set1_ps(sw_b * *s2.add(b)),
            a2,
        );

        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
        a3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x3, vw), ones),
            _mm256_set1_ps(sw_b * *s3.add(b)),
            a3,
        );
    }
    [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q8_q8_2x4_avx2(
    qa: &[i8],
    sa: &[f32],
    qb: &[i8],
    sb: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [[f32; 4]; 2] {
    use std::arch::x86_64::*;
    let (pqa, pqb) = (qa.as_ptr(), qb.as_ptr());
    let (psa, psb) = (sa.as_ptr(), sb.as_ptr());
    let (p0, p1, p2, p3) = (qx0.as_ptr(), qx1.as_ptr(), qx2.as_ptr(), qx3.as_ptr());
    let (s0, s1, s2, s3) = (sx0.as_ptr(), sx1.as_ptr(), sx2.as_ptr(), sx3.as_ptr());
    let ones = _mm256_set1_epi16(1);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut b0, mut b1, mut b2, mut b3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let sx0_b = *s0.add(b);
        let sx1_b = *s1.add(b);
        let sx2_b = *s2.add(b);
        let sx3_b = *s3.add(b);

        let wa = _mm256_loadu_si256(pqa.add(off) as *const __m256i);
        let abs_wa = _mm256_sign_epi8(wa, wa);
        let swa = *psa.add(b);

        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
        a0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x0, wa), ones),
            _mm256_set1_ps(swa * sx0_b),
            a0,
        );
        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
        a1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x1, wa), ones),
            _mm256_set1_ps(swa * sx1_b),
            a1,
        );
        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
        a2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x2, wa), ones),
            _mm256_set1_ps(swa * sx2_b),
            a2,
        );
        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
        a3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x3, wa), ones),
            _mm256_set1_ps(swa * sx3_b),
            a3,
        );

        let wb = _mm256_loadu_si256(pqb.add(off) as *const __m256i);
        let abs_wb = _mm256_sign_epi8(wb, wb);
        let swb = *psb.add(b);

        b0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x0, wb), ones),
            _mm256_set1_ps(swb * sx0_b),
            b0,
        );
        b1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x1, wb), ones),
            _mm256_set1_ps(swb * sx1_b),
            b1,
        );
        b2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x2, wb), ones),
            _mm256_set1_ps(swb * sx2_b),
            b2,
        );
        b3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x3, wb), ones),
            _mm256_set1_ps(swb * sx3_b),
            b3,
        );
    }
    [
        [
            hsum256_ps(a0),
            hsum256_ps(a1),
            hsum256_ps(a2),
            hsum256_ps(a3),
        ],
        [
            hsum256_ps(b0),
            hsum256_ps(b1),
            hsum256_ps(b2),
            hsum256_ps(b3),
        ],
    ]
}

fn dot_q8_q8_scalar(qw: &[i8], sw: &[f32], qx: &[i8], sx: &[f32], blocks: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let mut acc = 0i32;
        for j in 0..Q_BLOCK {
            acc += i32::from(qw[off + j]) * i32::from(qx[off + j]);
        }
        total += (acc as f32) * (sw[b] * sx[b]);
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q8_q8_1x4(
    qw: &[i8],
    sw: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                dot_q8_q8_1x4_avx2(qw, sw, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks)
            };
        }
    }
    [
        dot_q8_q8_scalar(qw, sw, qx0, sx0, blocks),
        dot_q8_q8_scalar(qw, sw, qx1, sx1, blocks),
        dot_q8_q8_scalar(qw, sw, qx2, sx2, blocks),
        dot_q8_q8_scalar(qw, sw, qx3, sx3, blocks),
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q8_q8_2x4(
    qa: &[i8],
    sa: &[f32],
    qb: &[i8],
    sb: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                dot_q8_q8_2x4_avx2(
                    qa, sa, qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks,
                )
            };
        }
    }
    [
        dot_q8_q8_1x4(qa, sa, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks),
        dot_q8_q8_1x4(qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks),
    ]
}

#[inline]
fn matvec_q8_q8_slice(
    w_sub: &[i8],
    s_sub: &[f32],
    padded_cols: usize,
    blocks: usize,
    qx: &[i8],
    sx: &[f32],
    dst_slice: &mut [f32],
) {
    let rows = dst_slice.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut r = 0usize;
            while r + 4 <= rows {
                let vals = unsafe {
                    dot_q8_q8_4rows_avx2(
                        &w_sub[r * padded_cols..(r + 4) * padded_cols],
                        &s_sub[r * blocks..(r + 4) * blocks],
                        padded_cols,
                        blocks,
                        qx,
                        sx,
                    )
                };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                dst_slice[r + 2] = vals[2];
                dst_slice[r + 3] = vals[3];
                r += 4;
            }
            while r + 2 <= rows {
                let vals = unsafe {
                    dot_q8_q8_2rows_avx2(
                        &w_sub[r * padded_cols..(r + 2) * padded_cols],
                        &s_sub[r * blocks..(r + 2) * blocks],
                        padded_cols,
                        blocks,
                        qx,
                        sx,
                    )
                };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                r += 2;
            }
            if r < rows {
                dst_slice[r] = unsafe {
                    dot_q8_q8_avx2(
                        &w_sub[r * padded_cols..(r + 1) * padded_cols],
                        &s_sub[r * blocks..(r + 1) * blocks],
                        qx,
                        sx,
                        blocks,
                    )
                };
            }
            return;
        }
    }
    for (r, dst) in dst_slice.iter_mut().enumerate() {
        *dst = dot_q8_q8_scalar(
            &w_sub[r * padded_cols..(r + 1) * padded_cols],
            &s_sub[r * blocks..(r + 1) * blocks],
            qx,
            sx,
            blocks,
        );
    }
}

// ---------- Integer AVX2+FMA Q4_0 x Q8_0 kernels (split-half 16-byte blocks) ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_q4_block_i8(
    pq: *const u8,
    mask: std::arch::x86_64::__m256i,
    eight: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let packed = _mm_loadu_si128(pq as *const __m128i);
    let hi = _mm_srli_epi16(packed, 4);
    let both = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(packed), hi);
    _mm256_sub_epi8(_mm256_and_si256(both, mask), eight)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_avx2(qw: &[u8], sw: &[f32], qx: &[i8], sx: &[f32], blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let pw = qw.as_ptr();
    let psw = sw.as_ptr();
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let mask = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let vw = unpack_q4_block_i8(pw.add(b * Q4_BYTES_PER_BLOCK), mask, eight);
        let d = _mm256_set1_ps(*psw.add(b) * *psx.add(b));
        acc = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(vw, vx), ones),
            d,
            acc,
        );
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_2rows_avx2(
    w_sub: &[u8],
    s_sub: &[f32],
    bytes_per_row: usize,
    blocks: usize,
    qx: &[i8],
    sx: &[f32],
) -> [f32; 2] {
    use std::arch::x86_64::*;
    let pw0 = w_sub.as_ptr();
    let pw1 = pw0.add(bytes_per_row);
    let ps0 = s_sub.as_ptr();
    let ps1 = ps0.add(blocks);
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let mask = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..blocks {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let sx_b = *psx.add(b);

        let w0 = unpack_q4_block_i8(pw0.add(boff), mask, eight);
        acc0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w0, vx), ones),
            _mm256_set1_ps(*ps0.add(b) * sx_b),
            acc0,
        );

        let w1 = unpack_q4_block_i8(pw1.add(boff), mask, eight);
        acc1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w1, vx), ones),
            _mm256_set1_ps(*ps1.add(b) * sx_b),
            acc1,
        );
    }
    [hsum256_ps(acc0), hsum256_ps(acc1)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_4rows_avx2(
    w_sub: &[u8],
    s_sub: &[f32],
    bytes_per_row: usize,
    blocks: usize,
    qx: &[i8],
    sx: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let pw0 = w_sub.as_ptr();
    let pw1 = pw0.add(bytes_per_row);
    let pw2 = pw1.add(bytes_per_row);
    let pw3 = pw2.add(bytes_per_row);
    let ps0 = s_sub.as_ptr();
    let ps1 = ps0.add(blocks);
    let ps2 = ps1.add(blocks);
    let ps3 = ps2.add(blocks);
    let pqx = qx.as_ptr();
    let psx = sx.as_ptr();
    let mask = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let sx_b = *psx.add(b);

        let w0 = unpack_q4_block_i8(pw0.add(boff), mask, eight);
        acc0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w0, vx), ones),
            _mm256_set1_ps(*ps0.add(b) * sx_b),
            acc0,
        );

        let w1 = unpack_q4_block_i8(pw1.add(boff), mask, eight);
        acc1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w1, vx), ones),
            _mm256_set1_ps(*ps1.add(b) * sx_b),
            acc1,
        );

        let w2 = unpack_q4_block_i8(pw2.add(boff), mask, eight);
        acc2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w2, vx), ones),
            _mm256_set1_ps(*ps2.add(b) * sx_b),
            acc2,
        );

        let w3 = unpack_q4_block_i8(pw3.add(boff), mask, eight);
        acc3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_x, _mm256_sign_epi8(w3, vx), ones),
            _mm256_set1_ps(*ps3.add(b) * sx_b),
            acc3,
        );
    }
    [
        hsum256_ps(acc0),
        hsum256_ps(acc1),
        hsum256_ps(acc2),
        hsum256_ps(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q4_q8_1x4_avx2(
    qw: &[u8],
    sw: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let pw = qw.as_ptr();
    let psw = sw.as_ptr();
    let (p0, p1, p2, p3) = (qx0.as_ptr(), qx1.as_ptr(), qx2.as_ptr(), qx3.as_ptr());
    let (s0, s1, s2, s3) = (sx0.as_ptr(), sx1.as_ptr(), sx2.as_ptr(), sx3.as_ptr());
    let mask = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let off = b * Q_BLOCK;
        let vw = unpack_q4_block_i8(pw.add(b * Q4_BYTES_PER_BLOCK), mask, eight);
        let abs_w = _mm256_sign_epi8(vw, vw);
        let sw_b = *psw.add(b);

        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
        a0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x0, vw), ones),
            _mm256_set1_ps(sw_b * *s0.add(b)),
            a0,
        );
        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
        a1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x1, vw), ones),
            _mm256_set1_ps(sw_b * *s1.add(b)),
            a1,
        );
        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
        a2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x2, vw), ones),
            _mm256_set1_ps(sw_b * *s2.add(b)),
            a2,
        );
        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
        a3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_w, _mm256_sign_epi8(x3, vw), ones),
            _mm256_set1_ps(sw_b * *s3.add(b)),
            a3,
        );
    }
    [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q4_q8_2x4_avx2(
    qa: &[u8],
    sa: &[f32],
    qb: &[u8],
    sb: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [[f32; 4]; 2] {
    use std::arch::x86_64::*;
    let (pqa, pqb) = (qa.as_ptr(), qb.as_ptr());
    let (psa, psb) = (sa.as_ptr(), sb.as_ptr());
    let (p0, p1, p2, p3) = (qx0.as_ptr(), qx1.as_ptr(), qx2.as_ptr(), qx3.as_ptr());
    let (s0, s1, s2, s3) = (sx0.as_ptr(), sx1.as_ptr(), sx2.as_ptr(), sx3.as_ptr());
    let mask = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut b0, mut b1, mut b2, mut b3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..blocks {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let sx0_b = *s0.add(b);
        let sx1_b = *s1.add(b);
        let sx2_b = *s2.add(b);
        let sx3_b = *s3.add(b);

        let wa = unpack_q4_block_i8(pqa.add(boff), mask, eight);
        let abs_wa = _mm256_sign_epi8(wa, wa);
        let swa = *psa.add(b);

        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
        a0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x0, wa), ones),
            _mm256_set1_ps(swa * sx0_b),
            a0,
        );
        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
        a1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x1, wa), ones),
            _mm256_set1_ps(swa * sx1_b),
            a1,
        );
        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
        a2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x2, wa), ones),
            _mm256_set1_ps(swa * sx2_b),
            a2,
        );
        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
        a3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wa, _mm256_sign_epi8(x3, wa), ones),
            _mm256_set1_ps(swa * sx3_b),
            a3,
        );

        let wb = unpack_q4_block_i8(pqb.add(boff), mask, eight);
        let abs_wb = _mm256_sign_epi8(wb, wb);
        let swb = *psb.add(b);

        b0 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x0, wb), ones),
            _mm256_set1_ps(swb * sx0_b),
            b0,
        );
        b1 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x1, wb), ones),
            _mm256_set1_ps(swb * sx1_b),
            b1,
        );
        b2 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x2, wb), ones),
            _mm256_set1_ps(swb * sx2_b),
            b2,
        );
        b3 = _mm256_fmadd_ps(
            dot_u8_i8_block_ps(abs_wb, _mm256_sign_epi8(x3, wb), ones),
            _mm256_set1_ps(swb * sx3_b),
            b3,
        );
    }
    [
        [
            hsum256_ps(a0),
            hsum256_ps(a1),
            hsum256_ps(a2),
            hsum256_ps(a3),
        ],
        [
            hsum256_ps(b0),
            hsum256_ps(b1),
            hsum256_ps(b2),
            hsum256_ps(b3),
        ],
    ]
}

fn dot_q4_q8_scalar(qw: &[u8], sw: &[f32], qx: &[i8], sx: &[f32], blocks: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..blocks {
        let blk = &qw[b * Q4_BYTES_PER_BLOCK..(b + 1) * Q4_BYTES_PER_BLOCK];
        let off = b * Q_BLOCK;
        let mut acc = 0i32;
        for (j, &byte) in blk.iter().enumerate() {
            let lo = i32::from(byte & 0x0F) - 8;
            let hi = i32::from((byte >> 4) & 0x0F) - 8;
            acc += lo * i32::from(qx[off + j]);
            acc += hi * i32::from(qx[off + j + 16]);
        }
        total += (acc as f32) * (sw[b] * sx[b]);
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q4_q8_1x4(
    qw: &[u8],
    sw: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                dot_q4_q8_1x4_avx2(qw, sw, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks)
            };
        }
    }
    [
        dot_q4_q8_scalar(qw, sw, qx0, sx0, blocks),
        dot_q4_q8_scalar(qw, sw, qx1, sx1, blocks),
        dot_q4_q8_scalar(qw, sw, qx2, sx2, blocks),
        dot_q4_q8_scalar(qw, sw, qx3, sx3, blocks),
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q4_q8_2x4(
    qa: &[u8],
    sa: &[f32],
    qb: &[u8],
    sb: &[f32],
    qx0: &[i8],
    sx0: &[f32],
    qx1: &[i8],
    sx1: &[f32],
    qx2: &[i8],
    sx2: &[f32],
    qx3: &[i8],
    sx3: &[f32],
    blocks: usize,
) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                dot_q4_q8_2x4_avx2(
                    qa, sa, qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks,
                )
            };
        }
    }
    [
        dot_q4_q8_1x4(qa, sa, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks),
        dot_q4_q8_1x4(qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, blocks),
    ]
}

#[inline]
fn matvec_q4_q8_slice(
    w_sub: &[u8],
    s_sub: &[f32],
    blocks: usize,
    bytes_per_row: usize,
    qx: &[i8],
    sx: &[f32],
    dst_slice: &mut [f32],
) {
    let rows = dst_slice.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut r = 0usize;
            while r + 4 <= rows {
                let vals = unsafe {
                    dot_q4_q8_4rows_avx2(
                        &w_sub[r * bytes_per_row..(r + 4) * bytes_per_row],
                        &s_sub[r * blocks..(r + 4) * blocks],
                        bytes_per_row,
                        blocks,
                        qx,
                        sx,
                    )
                };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                dst_slice[r + 2] = vals[2];
                dst_slice[r + 3] = vals[3];
                r += 4;
            }
            while r + 2 <= rows {
                let vals = unsafe {
                    dot_q4_q8_2rows_avx2(
                        &w_sub[r * bytes_per_row..(r + 2) * bytes_per_row],
                        &s_sub[r * blocks..(r + 2) * blocks],
                        bytes_per_row,
                        blocks,
                        qx,
                        sx,
                    )
                };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                r += 2;
            }
            if r < rows {
                dst_slice[r] = unsafe {
                    dot_q4_q8_avx2(
                        &w_sub[r * bytes_per_row..(r + 1) * bytes_per_row],
                        &s_sub[r * blocks..(r + 1) * blocks],
                        qx,
                        sx,
                        blocks,
                    )
                };
            }
            return;
        }
    }
    for (r, dst) in dst_slice.iter_mut().enumerate() {
        *dst = dot_q4_q8_scalar(
            &w_sub[r * bytes_per_row..(r + 1) * bytes_per_row],
            &s_sub[r * blocks..(r + 1) * blocks],
            qx,
            sx,
            blocks,
        );
    }
}

impl WeightMatrix {
    pub fn from_slice(rows: usize, cols: usize, src: &[f32], quant: QuantMode) -> Self {
        assert_eq!(
            rows.checked_mul(cols),
            Some(src.len()),
            "WeightMatrix::from_slice shape mismatch ({rows}x{cols} != {})",
            src.len()
        );
        if rows == 0 || cols == 0 {
            return match quant {
                QuantMode::F32 => Self::F32 {
                    rows,
                    cols,
                    data: Vec::new(),
                },
                QuantMode::Q8_0 => {
                    let bpr = cols.div_ceil(Q_BLOCK);
                    Self::Q8 {
                        rows,
                        cols,
                        blocks_per_row: bpr,
                        padded_cols: bpr * Q_BLOCK,
                        data: Vec::new(),
                        scales: Vec::new(),
                    }
                }
                QuantMode::Q4_0 => {
                    let bpr = cols.div_ceil(Q_BLOCK);
                    Self::Q4 {
                        rows,
                        cols,
                        blocks_per_row: bpr,
                        bytes_per_row: bpr * Q4_BYTES_PER_BLOCK,
                        data: Vec::new(),
                        scales: Vec::new(),
                    }
                }
            };
        }
        match quant {
            QuantMode::F32 => Self::F32 {
                rows,
                cols,
                data: src.to_vec(),
            },
            QuantMode::Q8_0 => {
                let blocks_per_row = cols.div_ceil(Q_BLOCK);
                let padded_cols = blocks_per_row * Q_BLOCK;
                let mut data = Vec::with_capacity(rows * padded_cols);
                let mut scales = Vec::with_capacity(rows * blocks_per_row);
                for row in src.chunks_exact(cols) {
                    for blk in row.chunks(Q_BLOCK) {
                        let mut max_abs = 0.0f32;
                        let mut has_non_finite = false;
                        for &v in blk {
                            if !v.is_finite() {
                                has_non_finite = true;
                            } else {
                                let a = v.abs();
                                if a > max_abs {
                                    max_abs = a;
                                }
                            }
                        }
                        if has_non_finite {
                            scales.push(f32::NAN);
                            data.resize(data.len() + Q_BLOCK, 0i8);
                        } else if max_abs > Q8_MIN_SCALE_ABS {
                            scales.push(max_abs / 127.0);
                            let inv = 127.0 / max_abs;
                            for &v in blk {
                                data.push((v * inv).round_ties_even().clamp(-127.0, 127.0) as i8);
                            }
                            if blk.len() < Q_BLOCK {
                                data.resize(data.len() + (Q_BLOCK - blk.len()), 0i8);
                            }
                        } else {
                            scales.push(0.0);
                            data.resize(data.len() + Q_BLOCK, 0i8);
                        }
                    }
                }
                Self::Q8 {
                    rows,
                    cols,
                    blocks_per_row,
                    padded_cols,
                    data,
                    scales,
                }
            }
            QuantMode::Q4_0 => {
                let blocks_per_row = cols.div_ceil(Q_BLOCK);
                let bytes_per_row = blocks_per_row * Q4_BYTES_PER_BLOCK;
                let mut data = Vec::with_capacity(rows * bytes_per_row);
                let mut scales = Vec::with_capacity(rows * blocks_per_row);
                for row in src.chunks_exact(cols) {
                    for blk in row.chunks(Q_BLOCK) {
                        let mut max_abs = 0.0f32;
                        let mut max_signed = 0.0f32;
                        let mut has_non_finite = false;
                        for &v in blk {
                            if !v.is_finite() {
                                has_non_finite = true;
                            } else {
                                let a = v.abs();
                                if a > max_abs {
                                    max_abs = a;
                                    max_signed = v;
                                }
                            }
                        }
                        if has_non_finite {
                            scales.push(f32::NAN);
                            data.resize(data.len() + Q4_BYTES_PER_BLOCK, 0x88u8);
                        } else if max_abs > Q8_MIN_SCALE_ABS {
                            let scale = max_signed / -8.0;
                            let inv = 1.0 / scale;
                            scales.push(scale);
                            for j in 0..Q4_BYTES_PER_BLOCK {
                                let lo = if j < blk.len() {
                                    ((blk[j] * inv).round_ties_even().clamp(-8.0, 7.0) as i8 + 8)
                                        as u8
                                } else {
                                    8u8
                                };
                                let hi = if j + 16 < blk.len() {
                                    ((blk[j + 16] * inv).round_ties_even().clamp(-8.0, 7.0) as i8
                                        + 8) as u8
                                } else {
                                    8u8
                                };
                                data.push((lo & 0x0F) | ((hi & 0x0F) << 4));
                            }
                        } else {
                            scales.push(0.0);
                            data.resize(data.len() + Q4_BYTES_PER_BLOCK, 0x88u8);
                        }
                    }
                }
                Self::Q4 {
                    rows,
                    cols,
                    blocks_per_row,
                    bytes_per_row,
                    data,
                    scales,
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::Q8 { data, scales, .. } => data.len() + scales.len() * std::mem::size_of::<f32>(),
            Self::Q4 { data, scales, .. } => data.len() + scales.len() * std::mem::size_of::<f32>(),
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Q8 { rows, .. } | Self::Q4 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Q8 { cols, .. } | Self::Q4 { cols, .. } => *cols,
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        assert!(
            x.len() >= cols && out.len() >= rows,
            "WeightMatrix::matvec buffer too small (x={} < {}, out={} < {})",
            x.len(),
            cols,
            out.len(),
            rows
        );
        if rows == 0 || cols == 0 {
            if rows > 0 {
                out[..rows].fill(0.0);
            }
            return;
        }
        let work = rows.saturating_mul(cols);
        match self {
            Self::F32 { data, .. } => {
                let pool = MatvecPool::global();
                let threads = choose_threads(pool, work, rows, MIN_F32_WORK_PER_THREAD);
                if threads > 1 {
                    let out_ptr = out.as_mut_ptr() as usize;
                    let w_slice = data.as_slice();
                    pool.parallel_for(threads, |tid, n_threads| {
                        let (start, end) = partition_rows_aligned(rows, tid, n_threads);
                        if start < end {
                            let dst_slice = unsafe {
                                slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(start),
                                    end - start,
                                )
                            };
                            let w_sub = &w_slice[start * cols..end * cols];
                            matvec_f32_slice(w_sub, cols, x, dst_slice);
                        }
                    });
                } else {
                    matvec_f32_slice(data, cols, x, &mut out[..rows]);
                }
            }
            Self::Q8 {
                blocks_per_row,
                padded_cols,
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
                let pcols = *padded_cols;
                with_quantized_row(x, cols, |qx, sx| {
                    let pool = MatvecPool::global();
                    let threads = choose_threads(pool, work, rows, MIN_Q8_WORK_PER_THREAD);
                    if threads > 1 {
                        let out_ptr = out.as_mut_ptr() as usize;
                        let w_slice = data.as_slice();
                        let s_slice = scales.as_slice();
                        pool.parallel_for(threads, |tid, n_threads| {
                            let (start, end) = partition_rows_aligned(rows, tid, n_threads);
                            if start < end {
                                let dst_slice = unsafe {
                                    slice::from_raw_parts_mut(
                                        (out_ptr as *mut f32).add(start),
                                        end - start,
                                    )
                                };
                                let w_sub = &w_slice[start * pcols..end * pcols];
                                let s_sub = &s_slice[start * bpr..end * bpr];
                                matvec_q8_q8_slice(w_sub, s_sub, pcols, bpr, qx, sx, dst_slice);
                            }
                        });
                    } else {
                        matvec_q8_q8_slice(data, scales, pcols, bpr, qx, sx, &mut out[..rows]);
                    }
                });
            }
            Self::Q4 {
                blocks_per_row,
                bytes_per_row,
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
                let bypr = *bytes_per_row;
                with_quantized_row(x, cols, |qx, sx| {
                    let pool = MatvecPool::global();
                    let threads = choose_threads(pool, work, rows, MIN_Q4_WORK_PER_THREAD);
                    if threads > 1 {
                        let out_ptr = out.as_mut_ptr() as usize;
                        let w_slice = data.as_slice();
                        let s_slice = scales.as_slice();
                        pool.parallel_for(threads, |tid, n_threads| {
                            let (start, end) = partition_rows_aligned(rows, tid, n_threads);
                            if start < end {
                                let dst_slice = unsafe {
                                    slice::from_raw_parts_mut(
                                        (out_ptr as *mut f32).add(start),
                                        end - start,
                                    )
                                };
                                let w_sub = &w_slice[start * bypr..end * bypr];
                                let s_sub = &s_slice[start * bpr..end * bpr];
                                matvec_q4_q8_slice(w_sub, s_sub, bpr, bypr, qx, sx, dst_slice);
                            }
                        });
                    } else {
                        matvec_q4_q8_slice(data, scales, bpr, bypr, qx, sx, &mut out[..rows]);
                    }
                });
            }
        }
    }

    pub fn write_embed_row(&self, row_idx: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { cols, data, .. } => {
                let start = row_idx * *cols;
                dst.copy_from_slice(&data[start..start + *cols]);
            }
            Self::Q8 {
                cols,
                blocks_per_row,
                padded_cols,
                data,
                scales,
                ..
            } => {
                let row_start = row_idx * *padded_cols;
                let row_q = &data[row_start..row_start + *cols];
                let row_s = &scales[row_idx * *blocks_per_row..(row_idx + 1) * *blocks_per_row];
                for ((dst_blk, q_blk), &scale) in dst
                    .chunks_mut(Q_BLOCK)
                    .zip(row_q.chunks(Q_BLOCK))
                    .zip(row_s.iter())
                {
                    for (d, &q) in dst_blk.iter_mut().zip(q_blk.iter()) {
                        *d = f32::from(q) * scale;
                    }
                }
            }
            Self::Q4 {
                cols,
                blocks_per_row,
                bytes_per_row,
                data,
                scales,
                ..
            } => {
                let row_q = &data[row_idx * *bytes_per_row..(row_idx + 1) * *bytes_per_row];
                let row_s = &scales[row_idx * *blocks_per_row..(row_idx + 1) * *blocks_per_row];
                let len = *cols;
                for (b, &scale) in row_s.iter().enumerate() {
                    let start = b * Q_BLOCK;
                    let end = (start + Q_BLOCK).min(len);
                    let rem = end - start;
                    let blk = &row_q[b * Q4_BYTES_PER_BLOCK..(b + 1) * Q4_BYTES_PER_BLOCK];
                    let lo_n = rem.min(16);
                    for j in 0..lo_n {
                        dst[start + j] = ((i32::from(blk[j] & 0x0F) - 8) as f32) * scale;
                    }
                    for j in 16..rem {
                        dst[start + j] =
                            ((i32::from((blk[j - 16] >> 4) & 0x0F) - 8) as f32) * scale;
                    }
                }
            }
        }
    }

    /// Cache-tiled 2x4 AVX2+FMA batched matrix multiply (`out[t, r] = dot(W[r], x[t])`).
    pub fn matmul_batch(&self, x_seq: &[f32], seq_len: usize, out_seq: &mut [f32]) {
        if seq_len <= 1 {
            if seq_len == 1 {
                self.matvec(x_seq, out_seq);
            }
            return;
        }
        let rows = self.rows();
        let cols = self.cols();
        let req_x = seq_len.checked_mul(cols).expect("matmul_batch x overflow");
        let req_out = seq_len
            .checked_mul(rows)
            .expect("matmul_batch out overflow");
        assert!(
            x_seq.len() >= req_x && out_seq.len() >= req_out,
            "WeightMatrix::matmul_batch buffer too small (x={} < {}, out={} < {})",
            x_seq.len(),
            req_x,
            out_seq.len(),
            req_out
        );
        if rows == 0 || cols == 0 {
            if rows > 0 {
                out_seq[..seq_len * rows].fill(0.0);
            }
            return;
        }
        let work = seq_len.saturating_mul(rows).saturating_mul(cols);
        let pool = MatvecPool::global();
        let min_work = match self {
            Self::F32 { .. } => MIN_F32_WORK_PER_THREAD,
            Self::Q8 { .. } => MIN_Q8_WORK_PER_THREAD,
            Self::Q4 { .. } => MIN_Q4_WORK_PER_THREAD,
        };
        let threads = choose_threads(pool, work, rows, min_work);
        let out_ptr = out_seq.as_mut_ptr() as usize;
        const ROW_TILE: usize = 64;

        match self {
            Self::F32 { data, .. } => {
                let w_slice = data.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let (r_start, r_end) = partition_rows_aligned(rows, tid, n_threads);
                    let base = out_ptr as *mut f32;
                    let mut rb = r_start;
                    while rb < r_end {
                        let re = (rb + ROW_TILE).min(r_end);
                        let mut t = 0usize;
                        while t + 4 <= seq_len {
                            let x0 = &x_seq[t * cols..(t + 1) * cols];
                            let x1 = &x_seq[(t + 1) * cols..(t + 2) * cols];
                            let x2 = &x_seq[(t + 2) * cols..(t + 3) * cols];
                            let x3 = &x_seq[(t + 3) * cols..(t + 4) * cols];
                            let mut r = rb;
                            while r + 2 <= re {
                                let wa = &w_slice[r * cols..(r + 1) * cols];
                                let wb = &w_slice[(r + 1) * cols..(r + 2) * cols];
                                let vals = dot_f32_2x4(wa, wb, x0, x1, x2, x3);
                                unsafe {
                                    *base.add(t * rows + r) = vals[0][0];
                                    *base.add((t + 1) * rows + r) = vals[0][1];
                                    *base.add((t + 2) * rows + r) = vals[0][2];
                                    *base.add((t + 3) * rows + r) = vals[0][3];
                                    *base.add(t * rows + r + 1) = vals[1][0];
                                    *base.add((t + 1) * rows + r + 1) = vals[1][1];
                                    *base.add((t + 2) * rows + r + 1) = vals[1][2];
                                    *base.add((t + 3) * rows + r + 1) = vals[1][3];
                                }
                                r += 2;
                            }
                            if r < re {
                                let w_row = &w_slice[r * cols..(r + 1) * cols];
                                let vals = dot_f32_4(w_row, x0, x1, x2, x3);
                                unsafe {
                                    *base.add(t * rows + r) = vals[0];
                                    *base.add((t + 1) * rows + r) = vals[1];
                                    *base.add((t + 2) * rows + r) = vals[2];
                                    *base.add((t + 3) * rows + r) = vals[3];
                                }
                            }
                            t += 4;
                        }
                        while t < seq_len {
                            let xt = &x_seq[t * cols..(t + 1) * cols];
                            let dst_slice = unsafe {
                                slice::from_raw_parts_mut(base.add(t * rows + rb), re - rb)
                            };
                            matvec_f32_slice(&w_slice[rb * cols..re * cols], cols, xt, dst_slice);
                            t += 1;
                        }
                        rb = re;
                    }
                });
            }
            Self::Q8 {
                blocks_per_row,
                padded_cols,
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
                let pcols = *padded_cols;
                let w_slice = data.as_slice();
                let s_slice = scales.as_slice();
                with_quantized_batch(x_seq, seq_len, cols, |qx_all, sx_all| {
                    pool.parallel_for(threads, |tid, n_threads| {
                        let (r_start, r_end) = partition_rows_aligned(rows, tid, n_threads);
                        let base = out_ptr as *mut f32;
                        let mut rb = r_start;
                        while rb < r_end {
                            let re = (rb + ROW_TILE).min(r_end);
                            let mut t = 0usize;
                            while t + 4 <= seq_len {
                                let qx0 = &qx_all[t * pcols..(t + 1) * pcols];
                                let qx1 = &qx_all[(t + 1) * pcols..(t + 2) * pcols];
                                let qx2 = &qx_all[(t + 2) * pcols..(t + 3) * pcols];
                                let qx3 = &qx_all[(t + 3) * pcols..(t + 4) * pcols];
                                let sx0 = &sx_all[t * bpr..(t + 1) * bpr];
                                let sx1 = &sx_all[(t + 1) * bpr..(t + 2) * bpr];
                                let sx2 = &sx_all[(t + 2) * bpr..(t + 3) * bpr];
                                let sx3 = &sx_all[(t + 3) * bpr..(t + 4) * bpr];
                                let mut r = rb;
                                while r + 2 <= re {
                                    let qa = &w_slice[r * pcols..(r + 1) * pcols];
                                    let qb = &w_slice[(r + 1) * pcols..(r + 2) * pcols];
                                    let sa = &s_slice[r * bpr..(r + 1) * bpr];
                                    let sb = &s_slice[(r + 1) * bpr..(r + 2) * bpr];
                                    let vals = dot_q8_q8_2x4(
                                        qa, sa, qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, bpr,
                                    );
                                    unsafe {
                                        *base.add(t * rows + r) = vals[0][0];
                                        *base.add((t + 1) * rows + r) = vals[0][1];
                                        *base.add((t + 2) * rows + r) = vals[0][2];
                                        *base.add((t + 3) * rows + r) = vals[0][3];
                                        *base.add(t * rows + r + 1) = vals[1][0];
                                        *base.add((t + 1) * rows + r + 1) = vals[1][1];
                                        *base.add((t + 2) * rows + r + 1) = vals[1][2];
                                        *base.add((t + 3) * rows + r + 1) = vals[1][3];
                                    }
                                    r += 2;
                                }
                                if r < re {
                                    let q_row = &w_slice[r * pcols..(r + 1) * pcols];
                                    let s_row = &s_slice[r * bpr..(r + 1) * bpr];
                                    let vals = dot_q8_q8_1x4(
                                        q_row, s_row, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, bpr,
                                    );
                                    unsafe {
                                        *base.add(t * rows + r) = vals[0];
                                        *base.add((t + 1) * rows + r) = vals[1];
                                        *base.add((t + 2) * rows + r) = vals[2];
                                        *base.add((t + 3) * rows + r) = vals[3];
                                    }
                                }
                                t += 4;
                            }
                            while t < seq_len {
                                let qxt = &qx_all[t * pcols..(t + 1) * pcols];
                                let sxt = &sx_all[t * bpr..(t + 1) * bpr];
                                let dst_slice = unsafe {
                                    slice::from_raw_parts_mut(base.add(t * rows + rb), re - rb)
                                };
                                matvec_q8_q8_slice(
                                    &w_slice[rb * pcols..re * pcols],
                                    &s_slice[rb * bpr..re * bpr],
                                    pcols,
                                    bpr,
                                    qxt,
                                    sxt,
                                    dst_slice,
                                );
                                t += 1;
                            }
                            rb = re;
                        }
                    });
                });
            }
            Self::Q4 {
                blocks_per_row,
                bytes_per_row,
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
                let bypr = *bytes_per_row;
                let pcols = bpr * Q_BLOCK;
                let w_slice = data.as_slice();
                let s_slice = scales.as_slice();
                with_quantized_batch(x_seq, seq_len, cols, |qx_all, sx_all| {
                    pool.parallel_for(threads, |tid, n_threads| {
                        let (r_start, r_end) = partition_rows_aligned(rows, tid, n_threads);
                        let base = out_ptr as *mut f32;
                        let mut rb = r_start;
                        while rb < r_end {
                            let re = (rb + ROW_TILE).min(r_end);
                            let mut t = 0usize;
                            while t + 4 <= seq_len {
                                let qx0 = &qx_all[t * pcols..(t + 1) * pcols];
                                let qx1 = &qx_all[(t + 1) * pcols..(t + 2) * pcols];
                                let qx2 = &qx_all[(t + 2) * pcols..(t + 3) * pcols];
                                let qx3 = &qx_all[(t + 3) * pcols..(t + 4) * pcols];
                                let sx0 = &sx_all[t * bpr..(t + 1) * bpr];
                                let sx1 = &sx_all[(t + 1) * bpr..(t + 2) * bpr];
                                let sx2 = &sx_all[(t + 2) * bpr..(t + 3) * bpr];
                                let sx3 = &sx_all[(t + 3) * bpr..(t + 4) * bpr];
                                let mut r = rb;
                                while r + 2 <= re {
                                    let qa = &w_slice[r * bypr..(r + 1) * bypr];
                                    let qb = &w_slice[(r + 1) * bypr..(r + 2) * bypr];
                                    let sa = &s_slice[r * bpr..(r + 1) * bpr];
                                    let sb = &s_slice[(r + 1) * bpr..(r + 2) * bpr];
                                    let vals = dot_q4_q8_2x4(
                                        qa, sa, qb, sb, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, bpr,
                                    );
                                    unsafe {
                                        *base.add(t * rows + r) = vals[0][0];
                                        *base.add((t + 1) * rows + r) = vals[0][1];
                                        *base.add((t + 2) * rows + r) = vals[0][2];
                                        *base.add((t + 3) * rows + r) = vals[0][3];
                                        *base.add(t * rows + r + 1) = vals[1][0];
                                        *base.add((t + 1) * rows + r + 1) = vals[1][1];
                                        *base.add((t + 2) * rows + r + 1) = vals[1][2];
                                        *base.add((t + 3) * rows + r + 1) = vals[1][3];
                                    }
                                    r += 2;
                                }
                                if r < re {
                                    let q_row = &w_slice[r * bypr..(r + 1) * bypr];
                                    let s_row = &s_slice[r * bpr..(r + 1) * bpr];
                                    let vals = dot_q4_q8_1x4(
                                        q_row, s_row, qx0, sx0, qx1, sx1, qx2, sx2, qx3, sx3, bpr,
                                    );
                                    unsafe {
                                        *base.add(t * rows + r) = vals[0];
                                        *base.add((t + 1) * rows + r) = vals[1];
                                        *base.add((t + 2) * rows + r) = vals[2];
                                        *base.add((t + 3) * rows + r) = vals[3];
                                    }
                                }
                                t += 4;
                            }
                            while t < seq_len {
                                let qxt = &qx_all[t * pcols..(t + 1) * pcols];
                                let sxt = &sx_all[t * bpr..(t + 1) * bpr];
                                let dst_slice = unsafe {
                                    slice::from_raw_parts_mut(base.add(t * rows + rb), re - rb)
                                };
                                matvec_q4_q8_slice(
                                    &w_slice[rb * bypr..re * bypr],
                                    &s_slice[rb * bpr..re * bpr],
                                    bpr,
                                    bypr,
                                    qxt,
                                    sxt,
                                    dst_slice,
                                );
                                t += 1;
                            }
                            rb = re;
                        }
                    });
                });
            }
        }
    }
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

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let n1: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let n2: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
        dot / (n1 * n2).max(1e-8)
    }

    #[test]
    fn q4_block32_accuracy_odd_dims_and_tiled_gemm_parity() {
        for &(rows, cols) in &[
            (64usize, 512usize),
            (37usize, 309usize),
            (17usize, 19usize),
            (9usize, 33usize),
            (20usize, 4128usize), // > STACK_Q8_COLS (4096) exercises heap fallback
        ] {
            let w = det_vec(rows * cols, 0.08, 1234 + (rows * 7 + cols) as u64);
            let wm_f32 = WeightMatrix::from_slice(rows, cols, &w, QuantMode::F32);
            let wm_q8 = WeightMatrix::from_slice(rows, cols, &w, QuantMode::Q8_0);
            let wm_q4 = WeightMatrix::from_slice(rows, cols, &w, QuantMode::Q4_0);

            assert!(wm_q4.memory_bytes() < wm_q8.memory_bytes());
            assert!(wm_q8.memory_bytes() < wm_f32.memory_bytes());

            let x = det_vec(cols, 1.0, 567);
            let mut y_f32 = vec![0.0f32; rows];
            let mut y_q8 = vec![0.0f32; rows];
            let mut y_q4 = vec![0.0f32; rows];
            wm_f32.matvec(&x, &mut y_f32);
            wm_q8.matvec(&x, &mut y_q8);
            wm_q4.matvec(&x, &mut y_q4);

            let cos_q8 = cosine(&y_f32, &y_q8);
            let cos_q4 = cosine(&y_f32, &y_q4);
            assert!(cos_q8 > 0.999, "Q8 cosine {cos_q8:.6} for {rows}x{cols}");
            assert!(cos_q4 > 0.99, "Q4 cosine {cos_q4:.6} for {rows}x{cols}");

            // Tiled batched GEMM (seq_len=9 exercises 2x4 tiles + 1-tail) must match single matvec!
            let seq = 9usize;
            let x_seq = det_vec(seq * cols, 1.0, 890);
            for (name, wm) in [("f32", &wm_f32), ("q8", &wm_q8), ("q4", &wm_q4)] {
                let mut yb = vec![0.0f32; seq * rows];
                wm.matmul_batch(&x_seq, seq, &mut yb);
                let mut y1 = vec![0.0f32; rows];
                for t in 0..seq {
                    wm.matvec(&x_seq[t * cols..(t + 1) * cols], &mut y1);
                    for r in 0..rows {
                        let diff = (yb[t * rows + r] - y1[r]).abs();
                        assert!(
                            diff < 1e-4,
                            "{name} tiled gemm mismatch at t={t} r={r} ({rows}x{cols}): diff={diff}"
                        );
                    }
                }
            }

            // Embed row dequantization parity
            let mut emb_q4 = vec![0.0f32; cols];
            wm_q4.write_embed_row(rows - 1, &mut emb_q4);
            let orig_row = &w[(rows - 1) * cols..rows * cols];
            assert!(cosine(orig_row, &emb_q4) > 0.99);
        }
    }

    #[test]
    fn row_partitions_are_cache_line_aligned_and_cover_all_rows() {
        for rows in [16usize, 17, 32, 37, 64, 137, 512, 1365, 4096] {
            for n_threads in [1usize, 2, 3, 4, 8, 12, 16] {
                let mut prev_end = 0usize;
                for tid in 0..n_threads {
                    let (start, end) = partition_rows_aligned(rows, tid, n_threads);
                    assert_eq!(start, prev_end);
                    assert!(start <= end && end <= rows);
                    assert_eq!(start % ROW_ALIGN, 0, "unaligned start={start}");
                    if end < rows {
                        assert_eq!(end % ROW_ALIGN, 0, "unaligned internal end={end}");
                    }
                    prev_end = end;
                }
                assert_eq!(prev_end, rows);
            }
        }
    }

    #[test]
    fn avx2_q8_and_q4_integer_kernels_match_scalar() {
        let rows = 19usize;
        let cols = 133usize;
        let w = det_vec(rows * cols, 0.12, 4242);
        let x = det_vec(cols, 1.5, 9999);
        let wm_q8 = WeightMatrix::from_slice(rows, cols, &w, QuantMode::Q8_0);
        let wm_q4 = WeightMatrix::from_slice(rows, cols, &w, QuantMode::Q4_0);

        let blocks = cols.div_ceil(Q_BLOCK);
        let padded = blocks * Q_BLOCK;
        let mut qx_avx = vec![0i8; padded];
        let mut sx_avx = vec![0.0f32; blocks];
        quantize_row_q8(&x, &mut qx_avx, &mut sx_avx);

        let mut y_q8 = vec![0.0f32; rows];
        wm_q8.matvec(&x, &mut y_q8);
        if let WeightMatrix::Q8 {
            padded_cols,
            blocks_per_row,
            data,
            scales,
            ..
        } = &wm_q8
        {
            for (r, &actual) in y_q8.iter().enumerate() {
                let expected = dot_q8_q8_scalar(
                    &data[r * *padded_cols..(r + 1) * *padded_cols],
                    &scales[r * *blocks_per_row..(r + 1) * *blocks_per_row],
                    &qx_avx,
                    &sx_avx,
                    *blocks_per_row,
                );
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "Q8 scalar vs SIMD mismatch at r={r}: {actual} vs {expected}"
                );
            }
        }

        let mut y_q4 = vec![0.0f32; rows];
        wm_q4.matvec(&x, &mut y_q4);
        if let WeightMatrix::Q4 {
            bytes_per_row,
            blocks_per_row,
            data,
            scales,
            ..
        } = &wm_q4
        {
            for (r, &actual) in y_q4.iter().enumerate() {
                let expected = dot_q4_q8_scalar(
                    &data[r * *bytes_per_row..(r + 1) * *bytes_per_row],
                    &scales[r * *blocks_per_row..(r + 1) * *blocks_per_row],
                    &qx_avx,
                    &sx_avx,
                    *blocks_per_row,
                );
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "Q4 scalar vs SIMD mismatch at r={r}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn weight_matrix_handles_zero_dims_safely() {
        for q in [QuantMode::F32, QuantMode::Q8_0, QuantMode::Q4_0] {
            let wm = WeightMatrix::from_slice(4, 0, &[], q);
            let mut out = vec![1.0f32; 4];
            wm.matvec(&[], &mut out);
            assert_eq!(out, vec![0.0f32; 4]);
        }
    }
}
