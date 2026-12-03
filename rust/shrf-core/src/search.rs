//! High-speed SIMD-friendly vector distance search and greedy tokenization helpers.
use std::slice;

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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
        let workers = std::thread::available_parallelism()
            .map_or(2, |p| p.get())
            .min(8);
        let chunk_rows = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut bank_rem = bank_s;
            let mut out_rem = out_s;
            while !out_rem.is_empty() {
                let take = chunk_rows.min(out_rem.len());
                let (b_part, b_next) = bank_rem.split_at(take * dim);
                let (o_part, o_next) = out_rem.split_at_mut(take);
                bank_rem = b_next;
                out_rem = o_next;
                scope.spawn(move || {
                    compute_distances_slice(b_part, dim, query_s, q_norm, cosine, o_part);
                });
            }
        });
    } else {
        compute_distances_slice(bank_s, dim, query_s, q_norm, cosine, out_s);
    }
    true
}
