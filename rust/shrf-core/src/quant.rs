//! Quantized weight storage (FP32, block-32 Q8_0, block-32 Q4_0) and tiled AVX2+FMA GEMM/matvec kernels.
use std::slice;

use crate::pool::MatvecPool;
use crate::search::dot_f32;

pub const Q_BLOCK: usize = 32;
pub const Q4_BYTES_PER_BLOCK: usize = Q_BLOCK / 2;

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
    Q8 {
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Symmetric 32-element block Q4_0:
    /// Each block stores 1 `f32` scale + 16 packed bytes (5.0 bits/weight).
    /// Split-half nibble layout: byte `j` (`0..16`) holds element `j` in low nibble
    /// (`b & 0x0F`, offset by +8 -> `[-7, 7]`) and element `j + 16` in high nibble
    /// (`(b >> 4) & 0x0F`, offset by +8 -> `[-7, 7]`). Tail elements past `cols` are 0 (`u4 = 8`).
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

// ---------- Q8_0 AVX2+FMA kernels ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_block_f32_avx2(q_row: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = q_row.len().min(x.len());
    let n_full = len / Q_BLOCK;
    let pq = q_row.as_ptr();
    let px = x.as_ptr();
    let ps = scales.as_ptr();
    let mut acc = _mm256_setzero_ps();
    for b in 0..n_full {
        let off = b * Q_BLOCK;
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off) as *const __m128i
        )));
        let mut s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(px.add(off)));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off + 8) as *const __m128i
        )));
        let mut s1 = _mm256_mul_ps(q1, _mm256_loadu_ps(px.add(off + 8)));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off + 16) as *const __m128i
        )));
        s0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(px.add(off + 16)), s0);
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off + 24) as *const __m128i
        )));
        s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(px.add(off + 24)), s1);
        let sv = _mm256_set1_ps(*ps.add(b));
        acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), sv, acc);
    }
    let mut total = hsum256_ps(acc);
    let mut i = n_full * Q_BLOCK;
    if i < len {
        let mut tacc = _mm256_setzero_ps();
        while i + 8 <= len {
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pq.add(i) as *const __m128i
            )));
            tacc = _mm256_fmadd_ps(q0, _mm256_loadu_ps(px.add(i)), tacc);
            i += 8;
        }
        let mut tail = hsum256_ps(tacc);
        while i < len {
            tail += f32::from(*pq.add(i)) * *px.add(i);
            i += 1;
        }
        total += tail * *ps.add(n_full);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_block_f32_2rows_avx2(
    q_a: &[i8],
    s_a: &[f32],
    q_b: &[i8],
    s_b: &[f32],
    x: &[f32],
) -> [f32; 2] {
    use std::arch::x86_64::*;
    let len = q_a.len().min(q_b.len()).min(x.len());
    let n_full = len / Q_BLOCK;
    let pqa = q_a.as_ptr();
    let pqb = q_b.as_ptr();
    let psa = s_a.as_ptr();
    let psb = s_b.as_ptr();
    let px = x.as_ptr();
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    for b in 0..n_full {
        let off = b * Q_BLOCK;
        let x0 = _mm256_loadu_ps(px.add(off));
        let qa0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqa.add(off) as *const __m128i
        )));
        let qb0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqb.add(off) as *const __m128i
        )));
        let mut sa0 = _mm256_mul_ps(qa0, x0);
        let mut sb0 = _mm256_mul_ps(qb0, x0);

        let x1 = _mm256_loadu_ps(px.add(off + 8));
        let qa1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqa.add(off + 8) as *const __m128i
        )));
        let qb1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqb.add(off + 8) as *const __m128i
        )));
        let mut sa1 = _mm256_mul_ps(qa1, x1);
        let mut sb1 = _mm256_mul_ps(qb1, x1);

        let x2 = _mm256_loadu_ps(px.add(off + 16));
        let qa2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqa.add(off + 16) as *const __m128i
        )));
        let qb2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqb.add(off + 16) as *const __m128i
        )));
        sa0 = _mm256_fmadd_ps(qa2, x2, sa0);
        sb0 = _mm256_fmadd_ps(qb2, x2, sb0);

        let x3 = _mm256_loadu_ps(px.add(off + 24));
        let qa3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqa.add(off + 24) as *const __m128i
        )));
        let qb3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pqb.add(off + 24) as *const __m128i
        )));
        sa1 = _mm256_fmadd_ps(qa3, x3, sa1);
        sb1 = _mm256_fmadd_ps(qb3, x3, sb1);

        acc_a = _mm256_fmadd_ps(_mm256_add_ps(sa0, sa1), _mm256_set1_ps(*psa.add(b)), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_add_ps(sb0, sb1), _mm256_set1_ps(*psb.add(b)), acc_b);
    }
    let mut out = [hsum256_ps(acc_a), hsum256_ps(acc_b)];
    let mut i = n_full * Q_BLOCK;
    if i < len {
        let mut ta = _mm256_setzero_ps();
        let mut tb = _mm256_setzero_ps();
        while i + 8 <= len {
            let xv = _mm256_loadu_ps(px.add(i));
            let qa = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pqa.add(i) as *const __m128i
            )));
            let qb = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pqb.add(i) as *const __m128i
            )));
            ta = _mm256_fmadd_ps(qa, xv, ta);
            tb = _mm256_fmadd_ps(qb, xv, tb);
            i += 8;
        }
        let mut rem_a = hsum256_ps(ta);
        let mut rem_b = hsum256_ps(tb);
        while i < len {
            let xi = *px.add(i);
            rem_a += f32::from(*pqa.add(i)) * xi;
            rem_b += f32::from(*pqb.add(i)) * xi;
            i += 1;
        }
        out[0] += rem_a * *psa.add(n_full);
        out[1] += rem_b * *psb.add(n_full);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_block_f32_4_avx2(
    q: &[i8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = q.len();
    let n_full = len / Q_BLOCK;
    let pq = q.as_ptr();
    let ps = scales.as_ptr();
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for b in 0..n_full {
        let off = b * Q_BLOCK;
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off) as *const __m128i
        )));
        let mut t0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p0.add(off)));
        let mut t1 = _mm256_mul_ps(q0, _mm256_loadu_ps(p1.add(off)));
        let mut t2 = _mm256_mul_ps(q0, _mm256_loadu_ps(p2.add(off)));
        let mut t3 = _mm256_mul_ps(q0, _mm256_loadu_ps(p3.add(off)));

        for step in [8usize, 16, 24] {
            let idx = off + step;
            let qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pq.add(idx) as *const __m128i
            )));
            t0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p0.add(idx)), t0);
            t1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p1.add(idx)), t1);
            t2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p2.add(idx)), t2);
            t3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p3.add(idx)), t3);
        }
        let sv = _mm256_set1_ps(*ps.add(b));
        a0 = _mm256_fmadd_ps(t0, sv, a0);
        a1 = _mm256_fmadd_ps(t1, sv, a1);
        a2 = _mm256_fmadd_ps(t2, sv, a2);
        a3 = _mm256_fmadd_ps(t3, sv, a3);
    }
    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ];
    let mut i = n_full * Q_BLOCK;
    if i < len {
        let (mut t0, mut t1, mut t2, mut t3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        while i + 8 <= len {
            let qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pq.add(i) as *const __m128i
            )));
            t0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p0.add(i)), t0);
            t1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p1.add(i)), t1);
            t2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p2.add(i)), t2);
            t3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p3.add(i)), t3);
            i += 8;
        }
        let mut r0 = hsum256_ps(t0);
        let mut r1 = hsum256_ps(t1);
        let mut r2 = hsum256_ps(t2);
        let mut r3 = hsum256_ps(t3);
        while i < len {
            let qf = f32::from(*pq.add(i));
            r0 += qf * *p0.add(i);
            r1 += qf * *p1.add(i);
            r2 += qf * *p2.add(i);
            r3 += qf * *p3.add(i);
            i += 1;
        }
        let sc = *ps.add(n_full);
        out[0] += r0 * sc;
        out[1] += r1 * sc;
        out[2] += r2 * sc;
        out[3] += r3 * sc;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q8_block_f32_2x4_avx2(
    qa: &[i8],
    sa: &[f32],
    qb: &[i8],
    sb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 2] {
    use std::arch::x86_64::*;
    let len = qa.len();
    let n_full = len / Q_BLOCK;
    let (pqa, pqb) = (qa.as_ptr(), qb.as_ptr());
    let (psa, psb) = (sa.as_ptr(), sb.as_ptr());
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
    for b in 0..n_full {
        let off = b * Q_BLOCK;
        let sva = _mm256_set1_ps(*psa.add(b));
        let svb = _mm256_set1_ps(*psb.add(b));
        for step in [0usize, 8, 16, 24] {
            let idx = off + step;
            let wa = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    pqa.add(idx) as *const __m128i
                ))),
                sva,
            );
            let wb = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    pqb.add(idx) as *const __m128i
                ))),
                svb,
            );
            let v0 = _mm256_loadu_ps(p0.add(idx));
            a0 = _mm256_fmadd_ps(wa, v0, a0);
            b0 = _mm256_fmadd_ps(wb, v0, b0);
            let v1 = _mm256_loadu_ps(p1.add(idx));
            a1 = _mm256_fmadd_ps(wa, v1, a1);
            b1 = _mm256_fmadd_ps(wb, v1, b1);
            let v2 = _mm256_loadu_ps(p2.add(idx));
            a2 = _mm256_fmadd_ps(wa, v2, a2);
            b2 = _mm256_fmadd_ps(wb, v2, b2);
            let v3 = _mm256_loadu_ps(p3.add(idx));
            a3 = _mm256_fmadd_ps(wa, v3, a3);
            b3 = _mm256_fmadd_ps(wb, v3, b3);
        }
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
    let mut i = n_full * Q_BLOCK;
    if i < len {
        let sca = *psa.add(n_full);
        let scb = *psb.add(n_full);
        let (mut ra0, mut ra1, mut ra2, mut ra3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut rb0, mut rb1, mut rb2, mut rb3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        while i < len {
            let fa = f32::from(*pqa.add(i));
            let fb = f32::from(*pqb.add(i));
            let s0 = *p0.add(i);
            let s1 = *p1.add(i);
            let s2 = *p2.add(i);
            let s3 = *p3.add(i);
            ra0 += fa * s0;
            ra1 += fa * s1;
            ra2 += fa * s2;
            ra3 += fa * s3;
            rb0 += fb * s0;
            rb1 += fb * s1;
            rb2 += fb * s2;
            rb3 += fb * s3;
            i += 1;
        }
        out[0][0] += ra0 * sca;
        out[0][1] += ra1 * sca;
        out[0][2] += ra2 * sca;
        out[0][3] += ra3 * sca;
        out[1][0] += rb0 * scb;
        out[1][1] += rb1 * scb;
        out[1][2] += rb2 * scb;
        out[1][3] += rb3 * scb;
    }
    out
}

#[inline]
fn dot_q8_block_f32(q_row: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_block_f32_avx2(q_row, scales, x) };
        }
    }
    let mut total = 0.0f32;
    for ((q_blk, x_blk), &scale) in q_row
        .chunks(Q_BLOCK)
        .zip(x.chunks(Q_BLOCK))
        .zip(scales.iter())
    {
        let mut acc = 0.0f32;
        for (&qi, &xi) in q_blk.iter().zip(x_blk.iter()) {
            acc += f32::from(qi) * xi;
        }
        total += acc * scale;
    }
    total
}

#[inline]
fn dot_q8_block_f32_4(
    q: &[i8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_block_f32_4_avx2(q, scales, x0, x1, x2, x3) };
        }
    }
    let mut out = [0.0f32; 4];
    for (b, (q_blk, &scale)) in q.chunks(Q_BLOCK).zip(scales.iter()).enumerate() {
        let off = b * Q_BLOCK;
        let (mut r0, mut r1, mut r2, mut r3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (j, &qi) in q_blk.iter().enumerate() {
            let qf = f32::from(qi);
            let idx = off + j;
            r0 += qf * x0[idx];
            r1 += qf * x1[idx];
            r2 += qf * x2[idx];
            r3 += qf * x3[idx];
        }
        out[0] += r0 * scale;
        out[1] += r1 * scale;
        out[2] += r2 * scale;
        out[3] += r3 * scale;
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q8_block_f32_2x4(
    qa: &[i8],
    sa: &[f32],
    qb: &[i8],
    sb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_block_f32_2x4_avx2(qa, sa, qb, sb, x0, x1, x2, x3) };
        }
    }
    [
        dot_q8_block_f32_4(qa, sa, x0, x1, x2, x3),
        dot_q8_block_f32_4(qb, sb, x0, x1, x2, x3),
    ]
}

#[inline]
fn matvec_q8_slice(
    w_sub: &[i8],
    s_sub: &[f32],
    cols: usize,
    blocks_per_row: usize,
    x: &[f32],
    dst_slice: &mut [f32],
) {
    let rows = dst_slice.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut r = 0usize;
            while r + 2 <= rows {
                let qa = &w_sub[r * cols..(r + 1) * cols];
                let qb = &w_sub[(r + 1) * cols..(r + 2) * cols];
                let sa = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
                let sb = &s_sub[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
                let vals = unsafe { dot_q8_block_f32_2rows_avx2(qa, sa, qb, sb, x) };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                r += 2;
            }
            if r < rows {
                let qa = &w_sub[r * cols..(r + 1) * cols];
                let sa = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
                dst_slice[r] = unsafe { dot_q8_block_f32_avx2(qa, sa, x) };
            }
            return;
        }
    }
    for r in 0..rows {
        let q_row = &w_sub[r * cols..(r + 1) * cols];
        let s_row = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
        dst_slice[r] = dot_q8_block_f32(q_row, s_row, x);
    }
}

// ---------- Q4_0 AVX2+FMA kernels (split-half 16-byte blocks) ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_block_f32_avx2(q_row: &[u8], scales: &[f32], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let len = cols.min(x.len());
    let n_full = len / Q_BLOCK;
    let pq = q_row.as_ptr();
    let px = x.as_ptr();
    let ps = scales.as_ptr();
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();

    for b in 0..n_full {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let packed = _mm_loadu_si128(pq.add(boff) as *const __m128i);
        let lo16 = _mm_sub_epi8(_mm_and_si128(packed, mask), bias);
        let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), bias);

        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
        let mut s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(px.add(off)));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16)));
        let mut s1 = _mm256_mul_ps(q1, _mm256_loadu_ps(px.add(off + 8)));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
        s0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(px.add(off + 16)), s0);
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16)));
        s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(px.add(off + 24)), s1);

        let sv = _mm256_set1_ps(*ps.add(b));
        acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), sv, acc);
    }

    let mut total = hsum256_ps(acc);
    let start = n_full * Q_BLOCK;
    if start < len {
        let blk = &q_row[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let rem = len - start;
        let mut tail = 0.0f32;
        let lo_n = rem.min(16);
        for (j, &byte) in blk.iter().enumerate().take(lo_n) {
            let qv = i32::from(byte & 0x0F) - 8;
            tail += (qv as f32) * *px.add(start + j);
        }
        for j in 16..rem {
            let qv = i32::from((blk[j - 16] >> 4) & 0x0F) - 8;
            tail += (qv as f32) * *px.add(start + j);
        }
        total += tail * *ps.add(n_full);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_block_f32_2rows_avx2(
    q_a: &[u8],
    s_a: &[f32],
    q_b: &[u8],
    s_b: &[f32],
    x: &[f32],
    cols: usize,
) -> [f32; 2] {
    use std::arch::x86_64::*;
    let len = cols.min(x.len());
    let n_full = len / Q_BLOCK;
    let pqa = q_a.as_ptr();
    let pqb = q_b.as_ptr();
    let psa = s_a.as_ptr();
    let psb = s_b.as_ptr();
    let px = x.as_ptr();
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();

    for b in 0..n_full {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let pa = _mm_loadu_si128(pqa.add(boff) as *const __m128i);
        let pb = _mm_loadu_si128(pqb.add(boff) as *const __m128i);
        let loa = _mm_sub_epi8(_mm_and_si128(pa, mask), bias);
        let hia = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pa, 4), mask), bias);
        let lob = _mm_sub_epi8(_mm_and_si128(pb, mask), bias);
        let hib = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pb, 4), mask), bias);

        let x0 = _mm256_loadu_ps(px.add(off));
        let mut sa0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(loa)), x0);
        let mut sb0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lob)), x0);

        let x1 = _mm256_loadu_ps(px.add(off + 8));
        let mut sa1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(loa))),
            x1,
        );
        let mut sb1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lob))),
            x1,
        );

        let x2 = _mm256_loadu_ps(px.add(off + 16));
        sa0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hia)), x2, sa0);
        sb0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hib)), x2, sb0);

        let x3 = _mm256_loadu_ps(px.add(off + 24));
        sa1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hia))),
            x3,
            sa1,
        );
        sb1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hib))),
            x3,
            sb1,
        );

        acc_a = _mm256_fmadd_ps(_mm256_add_ps(sa0, sa1), _mm256_set1_ps(*psa.add(b)), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_add_ps(sb0, sb1), _mm256_set1_ps(*psb.add(b)), acc_b);
    }

    let mut out = [hsum256_ps(acc_a), hsum256_ps(acc_b)];
    let start = n_full * Q_BLOCK;
    if start < len {
        let ba = &q_a[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let bb = &q_b[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let rem = len - start;
        let mut ta = 0.0f32;
        let mut tb = 0.0f32;
        let lo_n = rem.min(16);
        for j in 0..lo_n {
            let xi = *px.add(start + j);
            ta += ((i32::from(ba[j] & 0x0F) - 8) as f32) * xi;
            tb += ((i32::from(bb[j] & 0x0F) - 8) as f32) * xi;
        }
        for j in 16..rem {
            let xi = *px.add(start + j);
            ta += ((i32::from((ba[j - 16] >> 4) & 0x0F) - 8) as f32) * xi;
            tb += ((i32::from((bb[j - 16] >> 4) & 0x0F) - 8) as f32) * xi;
        }
        out[0] += ta * *psa.add(n_full);
        out[1] += tb * *psb.add(n_full);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_block_f32_4_avx2(
    q: &[u8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    cols: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = cols;
    let n_full = len / Q_BLOCK;
    let pq = q.as_ptr();
    let ps = scales.as_ptr();
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );

    for b in 0..n_full {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let packed = _mm_loadu_si128(pq.add(boff) as *const __m128i);
        let lo16 = _mm_sub_epi8(_mm_and_si128(packed, mask), bias);
        let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), bias);
        let sv = _mm256_set1_ps(*ps.add(b));

        let qs = [
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), sv),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16))),
                sv,
            ),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), sv),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16))),
                sv,
            ),
        ];
        for (k, &qv) in qs.iter().enumerate() {
            let idx = off + k * 8;
            a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p0.add(idx)), a0);
            a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p1.add(idx)), a1);
            a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p2.add(idx)), a2);
            a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p3.add(idx)), a3);
        }
    }

    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
    ];
    let start = n_full * Q_BLOCK;
    if start < len {
        let blk = &q[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let rem = len - start;
        let (mut r0, mut r1, mut r2, mut r3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let lo_n = rem.min(16);
        for (j, &byte) in blk.iter().enumerate().take(lo_n) {
            let qf = (i32::from(byte & 0x0F) - 8) as f32;
            let idx = start + j;
            r0 += qf * *p0.add(idx);
            r1 += qf * *p1.add(idx);
            r2 += qf * *p2.add(idx);
            r3 += qf * *p3.add(idx);
        }
        for j in 16..rem {
            let qf = (i32::from((blk[j - 16] >> 4) & 0x0F) - 8) as f32;
            let idx = start + j;
            r0 += qf * *p0.add(idx);
            r1 += qf * *p1.add(idx);
            r2 += qf * *p2.add(idx);
            r3 += qf * *p3.add(idx);
        }
        let sc = *ps.add(n_full);
        out[0] += r0 * sc;
        out[1] += r1 * sc;
        out[2] += r2 * sc;
        out[3] += r3 * sc;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q4_block_f32_2x4_avx2(
    qa: &[u8],
    sa: &[f32],
    qb: &[u8],
    sb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    cols: usize,
) -> [[f32; 4]; 2] {
    use std::arch::x86_64::*;
    let len = cols;
    let n_full = len / Q_BLOCK;
    let (pqa, pqb) = (qa.as_ptr(), qb.as_ptr());
    let (psa, psb) = (sa.as_ptr(), sb.as_ptr());
    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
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

    for b in 0..n_full {
        let boff = b * Q4_BYTES_PER_BLOCK;
        let off = b * Q_BLOCK;
        let pa = _mm_loadu_si128(pqa.add(boff) as *const __m128i);
        let pb = _mm_loadu_si128(pqb.add(boff) as *const __m128i);
        let loa = _mm_sub_epi8(_mm_and_si128(pa, mask), bias);
        let hia = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pa, 4), mask), bias);
        let lob = _mm_sub_epi8(_mm_and_si128(pb, mask), bias);
        let hib = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pb, 4), mask), bias);
        let sva = _mm256_set1_ps(*psa.add(b));
        let svb = _mm256_set1_ps(*psb.add(b));

        let a_parts = [loa, _mm_srli_si128::<8>(loa), hia, _mm_srli_si128::<8>(hia)];
        let b_parts = [lob, _mm_srli_si128::<8>(lob), hib, _mm_srli_si128::<8>(hib)];
        for k in 0..4 {
            let idx = off + k * 8;
            let wa = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_parts[k])), sva);
            let wb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_parts[k])), svb);
            let v0 = _mm256_loadu_ps(p0.add(idx));
            a0 = _mm256_fmadd_ps(wa, v0, a0);
            b0 = _mm256_fmadd_ps(wb, v0, b0);
            let v1 = _mm256_loadu_ps(p1.add(idx));
            a1 = _mm256_fmadd_ps(wa, v1, a1);
            b1 = _mm256_fmadd_ps(wb, v1, b1);
            let v2 = _mm256_loadu_ps(p2.add(idx));
            a2 = _mm256_fmadd_ps(wa, v2, a2);
            b2 = _mm256_fmadd_ps(wb, v2, b2);
            let v3 = _mm256_loadu_ps(p3.add(idx));
            a3 = _mm256_fmadd_ps(wa, v3, a3);
            b3 = _mm256_fmadd_ps(wb, v3, b3);
        }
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
    let start = n_full * Q_BLOCK;
    if start < len {
        let ba = &qa[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let bb = &qb[n_full * Q4_BYTES_PER_BLOCK..(n_full + 1) * Q4_BYTES_PER_BLOCK];
        let rem = len - start;
        let (mut ra0, mut ra1, mut ra2, mut ra3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut rb0, mut rb1, mut rb2, mut rb3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let lo_n = rem.min(16);
        for j in 0..lo_n {
            let fa = (i32::from(ba[j] & 0x0F) - 8) as f32;
            let fb = (i32::from(bb[j] & 0x0F) - 8) as f32;
            let idx = start + j;
            let (s0, s1, s2, s3) = (*p0.add(idx), *p1.add(idx), *p2.add(idx), *p3.add(idx));
            ra0 += fa * s0;
            ra1 += fa * s1;
            ra2 += fa * s2;
            ra3 += fa * s3;
            rb0 += fb * s0;
            rb1 += fb * s1;
            rb2 += fb * s2;
            rb3 += fb * s3;
        }
        for j in 16..rem {
            let fa = (i32::from((ba[j - 16] >> 4) & 0x0F) - 8) as f32;
            let fb = (i32::from((bb[j - 16] >> 4) & 0x0F) - 8) as f32;
            let idx = start + j;
            let (s0, s1, s2, s3) = (*p0.add(idx), *p1.add(idx), *p2.add(idx), *p3.add(idx));
            ra0 += fa * s0;
            ra1 += fa * s1;
            ra2 += fa * s2;
            ra3 += fa * s3;
            rb0 += fb * s0;
            rb1 += fb * s1;
            rb2 += fb * s2;
            rb3 += fb * s3;
        }
        let sca = *psa.add(n_full);
        let scb = *psb.add(n_full);
        out[0][0] += ra0 * sca;
        out[0][1] += ra1 * sca;
        out[0][2] += ra2 * sca;
        out[0][3] += ra3 * sca;
        out[1][0] += rb0 * scb;
        out[1][1] += rb1 * scb;
        out[1][2] += rb2 * scb;
        out[1][3] += rb3 * scb;
    }
    out
}

#[inline]
fn dot_q4_block_f32(q_row: &[u8], scales: &[f32], x: &[f32], cols: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_block_f32_avx2(q_row, scales, x, cols) };
        }
    }
    let len = cols.min(x.len());
    let mut total = 0.0f32;
    for (b, &scale) in scales.iter().enumerate() {
        let start = b * Q_BLOCK;
        if start >= len {
            break;
        }
        let end = (start + Q_BLOCK).min(len);
        let rem = end - start;
        let blk = &q_row[b * Q4_BYTES_PER_BLOCK..(b + 1) * Q4_BYTES_PER_BLOCK];
        let mut acc = 0.0f32;
        let lo_n = rem.min(16);
        for j in 0..lo_n {
            acc += ((i32::from(blk[j] & 0x0F) - 8) as f32) * x[start + j];
        }
        for j in 16..rem {
            acc += ((i32::from((blk[j - 16] >> 4) & 0x0F) - 8) as f32) * x[start + j];
        }
        total += acc * scale;
    }
    total
}

#[inline]
fn dot_q4_block_f32_4(
    q: &[u8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_block_f32_4_avx2(q, scales, x0, x1, x2, x3, cols) };
        }
    }
    let mut out = [0.0f32; 4];
    for (b, &scale) in scales.iter().enumerate() {
        let start = b * Q_BLOCK;
        if start >= cols {
            break;
        }
        let end = (start + Q_BLOCK).min(cols);
        let rem = end - start;
        let blk = &q[b * Q4_BYTES_PER_BLOCK..(b + 1) * Q4_BYTES_PER_BLOCK];
        let (mut r0, mut r1, mut r2, mut r3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let lo_n = rem.min(16);
        for (j, &byte) in blk.iter().enumerate().take(lo_n) {
            let qf = (i32::from(byte & 0x0F) - 8) as f32;
            let idx = start + j;
            r0 += qf * x0[idx];
            r1 += qf * x1[idx];
            r2 += qf * x2[idx];
            r3 += qf * x3[idx];
        }
        for j in 16..rem {
            let qf = (i32::from((blk[j - 16] >> 4) & 0x0F) - 8) as f32;
            let idx = start + j;
            r0 += qf * x0[idx];
            r1 += qf * x1[idx];
            r2 += qf * x2[idx];
            r3 += qf * x3[idx];
        }
        out[0] += r0 * scale;
        out[1] += r1 * scale;
        out[2] += r2 * scale;
        out[3] += r3 * scale;
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_q4_block_f32_2x4(
    qa: &[u8],
    sa: &[f32],
    qb: &[u8],
    sb: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    cols: usize,
) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_block_f32_2x4_avx2(qa, sa, qb, sb, x0, x1, x2, x3, cols) };
        }
    }
    [
        dot_q4_block_f32_4(qa, sa, x0, x1, x2, x3, cols),
        dot_q4_block_f32_4(qb, sb, x0, x1, x2, x3, cols),
    ]
}

#[inline]
fn matvec_q4_slice(
    w_sub: &[u8],
    s_sub: &[f32],
    cols: usize,
    blocks_per_row: usize,
    bytes_per_row: usize,
    x: &[f32],
    dst_slice: &mut [f32],
) {
    let rows = dst_slice.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut r = 0usize;
            while r + 2 <= rows {
                let qa = &w_sub[r * bytes_per_row..(r + 1) * bytes_per_row];
                let qb = &w_sub[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row];
                let sa = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
                let sb = &s_sub[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
                let vals = unsafe { dot_q4_block_f32_2rows_avx2(qa, sa, qb, sb, x, cols) };
                dst_slice[r] = vals[0];
                dst_slice[r + 1] = vals[1];
                r += 2;
            }
            if r < rows {
                let qa = &w_sub[r * bytes_per_row..(r + 1) * bytes_per_row];
                let sa = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
                dst_slice[r] = unsafe { dot_q4_block_f32_avx2(qa, sa, x, cols) };
            }
            return;
        }
    }
    for r in 0..rows {
        let q_row = &w_sub[r * bytes_per_row..(r + 1) * bytes_per_row];
        let s_row = &s_sub[r * blocks_per_row..(r + 1) * blocks_per_row];
        dst_slice[r] = dot_q4_block_f32(q_row, s_row, x, cols);
    }
}

impl WeightMatrix {
    pub fn from_slice(rows: usize, cols: usize, src: &[f32], quant: QuantMode) -> Self {
        debug_assert_eq!(rows * cols, src.len());
        match quant {
            QuantMode::F32 => Self::F32 {
                rows,
                cols,
                data: src.to_vec(),
            },
            QuantMode::Q8_0 => {
                let blocks_per_row = cols.div_ceil(Q_BLOCK);
                let mut data = Vec::with_capacity(src.len());
                let mut scales = Vec::with_capacity(rows * blocks_per_row);
                for row in src.chunks_exact(cols) {
                    for blk in row.chunks(Q_BLOCK) {
                        let max_abs = blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
                        scales.push(scale);
                        for &v in blk {
                            data.push((v * inv).round().clamp(-127.0, 127.0) as i8);
                        }
                    }
                }
                Self::Q8 {
                    rows,
                    cols,
                    blocks_per_row,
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
                        for &v in blk {
                            let a = v.abs();
                            if a > max_abs {
                                max_abs = a;
                                max_signed = v;
                            }
                        }
                        let scale = if max_abs > 0.0 {
                            max_signed / -8.0
                        } else {
                            0.0
                        };
                        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
                        scales.push(scale);
                        for j in 0..Q4_BYTES_PER_BLOCK {
                            let lo = if j < blk.len() {
                                ((blk[j] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8
                            } else {
                                8u8
                            };
                            let hi = if j + 16 < blk.len() {
                                ((blk[j + 16] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8
                            } else {
                                8u8
                            };
                            data.push((lo & 0x0F) | ((hi & 0x0F) << 4));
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
        if rows == 0 || cols == 0 {
            if rows > 0 {
                out[..rows].fill(0.0);
            }
            return;
        }
        match self {
            Self::F32 { data, .. } => {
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
                            matvec_f32_slice(w_sub, cols, x, dst_slice);
                        }
                    });
                } else {
                    matvec_f32_slice(data, cols, x, &mut out[..rows]);
                }
            }
            Self::Q8 {
                blocks_per_row,
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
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
                            let s_sub = &s_slice[start * bpr..end * bpr];
                            matvec_q8_slice(w_sub, s_sub, cols, bpr, x, dst_slice);
                        }
                    });
                } else {
                    matvec_q8_slice(data, scales, cols, bpr, x, &mut out[..rows]);
                }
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
                            let w_sub = &w_slice[start * bypr..end * bypr];
                            let s_sub = &s_slice[start * bpr..end * bpr];
                            matvec_q4_slice(w_sub, s_sub, cols, bpr, bypr, x, dst_slice);
                        }
                    });
                } else {
                    matvec_q4_slice(data, scales, cols, bpr, bypr, x, &mut out[..rows]);
                }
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
                data,
                scales,
                ..
            } => {
                let row_q = &data[row_idx * *cols..(row_idx + 1) * *cols];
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
        if rows == 0 || cols == 0 {
            if rows > 0 {
                out_seq[..seq_len * rows].fill(0.0);
            }
            return;
        }
        let work = seq_len.saturating_mul(rows).saturating_mul(cols);
        let pool = MatvecPool::global();
        let threads = if work >= 65_536 && rows >= 16 {
            pool.max_threads.min(rows / 8).max(1)
        } else {
            1
        };
        let out_ptr = out_seq.as_mut_ptr() as usize;
        const ROW_TILE: usize = 64;

        match self {
            Self::F32 { data, .. } => {
                let w_slice = data.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let r_start = (rows * tid) / n_threads;
                    let r_end = (rows * (tid + 1)) / n_threads;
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
                data,
                scales,
                ..
            } => {
                let bpr = *blocks_per_row;
                let w_slice = data.as_slice();
                let s_slice = scales.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let r_start = (rows * tid) / n_threads;
                    let r_end = (rows * (tid + 1)) / n_threads;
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
                                let qa = &w_slice[r * cols..(r + 1) * cols];
                                let qb = &w_slice[(r + 1) * cols..(r + 2) * cols];
                                let sa = &s_slice[r * bpr..(r + 1) * bpr];
                                let sb = &s_slice[(r + 1) * bpr..(r + 2) * bpr];
                                let vals = dot_q8_block_f32_2x4(qa, sa, qb, sb, x0, x1, x2, x3);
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
                                let q_row = &w_slice[r * cols..(r + 1) * cols];
                                let s_row = &s_slice[r * bpr..(r + 1) * bpr];
                                let vals = dot_q8_block_f32_4(q_row, s_row, x0, x1, x2, x3);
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
                            matvec_q8_slice(
                                &w_slice[rb * cols..re * cols],
                                &s_slice[rb * bpr..re * bpr],
                                cols,
                                bpr,
                                xt,
                                dst_slice,
                            );
                            t += 1;
                        }
                        rb = re;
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
                let w_slice = data.as_slice();
                let s_slice = scales.as_slice();
                pool.parallel_for(threads, |tid, n_threads| {
                    let r_start = (rows * tid) / n_threads;
                    let r_end = (rows * (tid + 1)) / n_threads;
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
                                let qa = &w_slice[r * bypr..(r + 1) * bypr];
                                let qb = &w_slice[(r + 1) * bypr..(r + 2) * bypr];
                                let sa = &s_slice[r * bpr..(r + 1) * bpr];
                                let sb = &s_slice[(r + 1) * bpr..(r + 2) * bpr];
                                let vals =
                                    dot_q4_block_f32_2x4(qa, sa, qb, sb, x0, x1, x2, x3, cols);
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
                                let vals = dot_q4_block_f32_4(q_row, s_row, x0, x1, x2, x3, cols);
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
                            matvec_q4_slice(
                                &w_slice[rb * bypr..re * bypr],
                                &s_slice[rb * bpr..re * bpr],
                                cols,
                                bpr,
                                bypr,
                                xt,
                                dst_slice,
                            );
                            t += 1;
                        }
                        rb = re;
                    }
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
}
