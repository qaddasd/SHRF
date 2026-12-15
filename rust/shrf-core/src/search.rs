//! High-speed SIMD-friendly vector distance search and greedy tokenization helpers.
use std::slice;

use crate::omega::buffers_disjoint;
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
    let Some(bank_bytes) = total.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    let Some(query_bytes) = dim.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    let Some(out_bytes) = n.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    if !buffers_disjoint(bank as usize, bank_bytes, out as usize, out_bytes)
        || !buffers_disjoint(query as usize, query_bytes, out as usize, out_bytes)
    {
        return false;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_l2_match_scalar_across_lengths() {
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 513] {
            let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13 - 2.1).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.29 + 0.7).cos()).collect();
            let ref_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let ref_l2: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            assert!(
                (dot_f32(&a, &b) - ref_dot).abs() < 1e-4,
                "dot mismatch at len={len}"
            );
            assert!(
                (l2_sq_f32(&a, &b) - ref_l2).abs() < 1e-4,
                "l2 mismatch at len={len}"
            );
        }
    }

    #[test]
    fn episodic_distances_l2_cosine_parallel_and_ffi_guards() {
        // Large parallel path (total >= 32768, n >= 64)
        let n = 128usize;
        let dim = 260usize; // non-multiple of 16 to exercise scalar tails in parallel
        let bank: Vec<f32> = (0..n * dim).map(|i| ((i as f32) * 0.017).sin()).collect();
        let query: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.031).cos()).collect();
        let mut out_l2 = vec![0.0f32; n];
        let mut out_cos = vec![0.0f32; n];

        unsafe {
            assert!(shrf_episodic_distances_f32(
                bank.as_ptr(),
                n,
                dim,
                query.as_ptr(),
                out_l2.as_mut_ptr(),
                false
            ));
            assert!(shrf_episodic_distances_f32(
                bank.as_ptr(),
                n,
                dim,
                query.as_ptr(),
                out_cos.as_mut_ptr(),
                true
            ));
        }

        let q_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        for r in 0..n {
            let row = &bank[r * dim..(r + 1) * dim];
            let expected_l2 = row
                .iter()
                .zip(&query)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            let r_norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let dot: f32 = row.iter().zip(&query).map(|(a, b)| a * b).sum();
            let expected_cos = (1.0 - (dot / (r_norm * q_norm)).clamp(-1.0, 1.0)).clamp(0.0, 2.0);
            assert!(
                (out_l2[r] - expected_l2).abs() < 1e-4,
                "row={r} l2 mismatch"
            );
            assert!(
                (out_cos[r] - expected_cos).abs() < 1e-4,
                "row={r} cos mismatch"
            );
        }

        // Zero query cosine returns 1.0
        let zero_q = vec![0.0f32; dim];
        let mut z_out = vec![0.0f32; 4];
        unsafe {
            assert!(shrf_episodic_distances_f32(
                bank.as_ptr(),
                4,
                dim,
                zero_q.as_ptr(),
                z_out.as_mut_ptr(),
                true
            ));
        }
        assert!(z_out.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        // Guard checks: null, overlap, overflow, misalignment
        let mut buf = vec![1.0f32; 16];
        unsafe {
            assert!(!shrf_episodic_distances_f32(
                std::ptr::null(),
                4,
                4,
                query.as_ptr(),
                z_out.as_mut_ptr(),
                false
            ));
            assert!(!shrf_episodic_distances_f32(
                buf.as_ptr(),
                4,
                4,
                query.as_ptr(),
                buf.as_mut_ptr(),
                false
            ));
            assert!(!shrf_episodic_distances_f32(
                bank.as_ptr(),
                usize::MAX,
                2,
                query.as_ptr(),
                z_out.as_mut_ptr(),
                false
            ));
            let bad_ptr = (buf.as_mut_ptr() as *mut u8).add(1) as *mut f32;
            assert!(!shrf_episodic_distances_f32(
                bank.as_ptr(),
                2,
                4,
                query.as_ptr(),
                bad_ptr,
                false
            ));
        }
    }
}
