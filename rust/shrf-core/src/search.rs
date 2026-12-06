//! High-speed SIMD-friendly vector distance search and greedy tokenization helpers.
use std::slice;

use crate::pool::MatvecPool;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    if i + 8 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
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
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= len {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
        );
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        i += 16;
    }
    if i + 8 <= len {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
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
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let (mut left, mut right) = (a.chunks_exact(8), b.chunks_exact(8));
    let mut sums = [0.0f32; 8];
    for (u, v) in left.by_ref().zip(right.by_ref()) {
        for i in 0..8 {
            sums[i] += u[i] * v[i];
        }
    }
    let mut total =
        (sums[0] + sums[1]) + (sums[2] + sums[3]) + (sums[4] + sums[5]) + (sums[6] + sums[7]);
    for (&x, &y) in left.remainder().iter().zip(right.remainder()) {
        total += x * y;
    }
    total
}

#[inline]
pub(crate) fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { l2_sq_f32_avx2(a, b) };
        }
    }
    let (mut left, mut right) = (a.chunks_exact(8), b.chunks_exact(8));
    let mut sums = [0.0f32; 8];
    for (u, v) in left.by_ref().zip(right.by_ref()) {
        for i in 0..8 {
            let d = u[i] - v[i];
            sums[i] += d * d;
        }
    }
    let mut total =
        (sums[0] + sums[1]) + (sums[2] + sums[3]) + (sums[4] + sums[5]) + (sums[6] + sums[7]);
    for (&x, &y) in left.remainder().iter().zip(right.remainder()) {
        let d = x - y;
        total += d * d;
    }
    total
}

fn compute_distances_slice(
    bank: &[f32],
    dim: usize,
    query: &[f32],
    q_norm: f32,
    cosine: bool,
    out: &mut [f32],
) {
    for (row, dst) in bank.chunks_exact(dim).zip(out.iter_mut()) {
        if cosine {
            if q_norm == 0.0 {
                *dst = 1.0;
            } else {
                let r_norm = dot_f32(row, row).sqrt();
                if r_norm == 0.0 {
                    *dst = 1.0;
                } else {
                    let sim = (dot_f32(row, query) / (r_norm * q_norm)).clamp(-1.0, 1.0);
                    *dst = (1.0 - sim).clamp(0.0, 2.0);
                }
            }
        } else {
            *dst = l2_sq_f32(row, query).sqrt();
        }
    }
}

/// Compute L2 or cosine distances from `query` (`[dim]`) to `n` rows of `bank` (`[n, dim]`).
///
/// # Safety
/// `bank` must contain `n * dim` readable `f32` values, `query` must contain `dim` readable
/// `f32` values, and `out` must point to `n` writable `f32` values disjoint from inputs.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_distances_f32(
    bank: *const f32,
    n: usize,
    dim: usize,
    query: *const f32,
    out: *mut f32,
    cosine: bool,
) -> bool {
    if n == 0 || dim == 0 {
        return n == 0 && !out.is_null();
    }
    if bank.is_null()
        || query.is_null()
        || out.is_null()
        || !bank.is_aligned()
        || !query.is_aligned()
        || !out.is_aligned()
    {
        return false;
    }
    let Some(total) = n.checked_mul(dim) else {
        return false;
    };
    let bank_s = slice::from_raw_parts(bank, total);
    let query_s = slice::from_raw_parts(query, dim);
    let out_s = slice::from_raw_parts_mut(out, n);
    let q_norm = if cosine {
        dot_f32(query_s, query_s).sqrt()
    } else {
        0.0
    };

    if total >= 32_768 && n >= 64 {
        let pool = MatvecPool::global();
        let workers = pool.max_threads.min(n / 16).max(1);
        let bank_ptr = bank_s.as_ptr() as usize;
        let out_ptr = out_s.as_mut_ptr() as usize;
        pool.parallel_for(workers, |tid, n_threads| {
            let start = (n * tid) / n_threads;
            let end = (n * (tid + 1)) / n_threads;
            if start < end {
                let len = end - start;
                let b_part = unsafe {
                    slice::from_raw_parts((bank_ptr as *const f32).add(start * dim), len * dim)
                };
                let o_part =
                    unsafe { slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), len) };
                compute_distances_slice(b_part, dim, query_s, q_norm, cosine, o_part);
            }
        });
    } else {
        compute_distances_slice(bank_s, dim, query_s, q_norm, cosine, out_s);
    }
    true
}
