//! Multi-threaded, zero-allocation native engine for SHRF-Omega (v1/v2/v3 SHRFDeltaLayer).
//! Supports Householder beta_scale in (0, 2], prior_surprise, assoc_heads == 0,
//! and bit-exact 3-round overlapping-WHT SORF randomized & 2-table dual-hash routing (arXiv:2612.15100).
use std::alloc::{alloc, dealloc, Layout as AllocLayout};
use std::slice;

use crate::pool::MatvecPool;
use crate::search::dot_f32;

#[no_mangle]
pub extern "C" fn shrf_omega_abi_version() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn shrf_omega_v2_abi_version() -> u32 {
    2
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmegaConfig {
    pub d_model: usize,
    pub sem_heads: usize,
    pub assoc_heads: usize,
    pub assoc_slots: usize,
    pub assoc_top_k: usize, // 0 => dense softmax across all assoc_slots
    pub r_key: usize,
    pub d_value: usize,
    pub write_lag: usize,
    pub use_rope: usize,
    pub surprise_gate: usize,
    pub use_output_gate: usize,
    pub route_tau: f64,
    pub gate_power: f64,
    pub rope_theta: f64,
    pub use_short_conv: usize,
    pub short_conv_size: usize,
    pub use_output_norm: usize,
    pub assoc_decay: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmegaConfigV2 {
    pub base: OmegaConfig,
    pub beta_scale: f64,
    pub prior_surprise: usize,
    pub randomized_routing: usize,
    pub dual_hash_routing: usize,
    pub route_salt: u64,
}

impl OmegaConfig {
    #[inline]
    pub fn into_v2(self) -> OmegaConfigV2 {
        OmegaConfigV2 {
            base: self,
            beta_scale: 1.0,
            prior_surprise: 0,
            randomized_routing: 0,
            dual_hash_routing: 0,
            route_salt: 0,
        }
    }

    pub fn layout(self) -> Option<OmegaLayout> {
        self.into_v2().layout()
    }
}

#[derive(Clone, Copy)]
pub struct OmegaLayout {
    pub total_heads: usize,
    pub sq_off: usize,
    pub sk_off: usize,
    pub sv_off: usize,
    pub ak_off: usize,
    pub aqd_off: usize,
    pub av_off: usize,
    pub sa_w_off: usize,
    pub sa_b_off: usize,
    pub sb_w_off: usize,
    pub sb_b_off: usize,
    pub route_off: usize,
    pub rbias_off: usize,
    pub ab_w_off: usize,
    pub ab_b_off: usize,
    pub surp_off: usize,
    pub ogate_w_off: usize,
    pub ogate_b_off: usize,
    pub conv_w_off: usize,
    pub conv_b_off: usize,
    pub onorm_off: usize,
    pub aa_w_off: usize,
    pub aa_b_off: usize,
    pub wo_off: usize,
    pub weights_len: usize,
    pub head_stride: usize,
    pub mem_per_batch: usize,
    pub prev_per_batch: usize,
    pub conv_per_batch: usize,
    pub eff_route_per_batch: usize,
}

impl OmegaConfigV2 {
    #[inline]
    pub fn uses_salted_routing(self) -> bool {
        self.base.assoc_heads > 0 && (self.randomized_routing == 1 || self.dual_hash_routing == 1)
    }

    #[inline]
    pub fn has_surprise(self) -> bool {
        self.base.assoc_heads > 0 && (self.base.surprise_gate == 1 || self.prior_surprise == 1)
    }

    pub fn layout(self) -> Option<OmegaLayout> {
        let b = self.base;
        if b.d_model == 0
            || b.sem_heads == 0
            || b.r_key == 0
            || b.d_value == 0
            || b.write_lag > 1
            || b.use_rope > 1
            || b.surprise_gate > 1
            || b.use_output_gate > 1
            || b.use_short_conv > 1
            || (b.use_short_conv == 1 && b.short_conv_size == 0)
            || b.use_output_norm > 1
            || b.assoc_decay > 1
            || (b.use_rope == 1 && !b.r_key.is_multiple_of(2))
            || !b.route_tau.is_finite()
            || b.route_tau <= 0.0
            || !b.gate_power.is_finite()
            || !(1.0..=16.0).contains(&b.gate_power)
            || !b.rope_theta.is_finite()
            || b.rope_theta <= 0.0
            || !self.beta_scale.is_finite()
            || !(self.beta_scale > 0.0 && self.beta_scale <= 2.0)
            || self.prior_surprise > 1
            || self.randomized_routing > 1
            || self.dual_hash_routing > 1
        {
            return None;
        }
        if b.assoc_heads > 0 {
            if b.assoc_slots == 0 || b.assoc_top_k > b.assoc_slots {
                return None;
            }
            if self.dual_hash_routing == 1
                && (b.assoc_slots < 2 || (b.assoc_top_k != 0 && b.assoc_top_k < 2))
            {
                return None;
            }
        }
        let d = b.d_model;
        let hs = b.sem_heads;
        let ah = b.assoc_heads;
        let j = if ah > 0 { b.assoc_slots } else { 0 };
        let r = b.r_key;
        let q = b.d_value;

        let total_heads = hs.checked_add(ah.checked_mul(j)?)?;
        let sq_len = hs.checked_mul(r)?.checked_mul(d)?;
        let sk_len = sq_len;
        let sv_len = hs.checked_mul(q)?.checked_mul(d)?;
        let ak_len = ah.checked_mul(r)?.checked_mul(d)?;
        let aqd_len = ak_len;
        let av_len = ah.checked_mul(q)?.checked_mul(d)?;
        let sa_w_len = sq_len;
        let sa_b_len = hs.checked_mul(r)?;
        let sb_w_len = hs.checked_mul(d)?;
        let sb_b_len = hs;
        let route_len = ah.checked_mul(j)?.checked_mul(r)?;
        let rbias_len = ah.checked_mul(j)?;
        let ab_w_len = ah.checked_mul(d)?;
        let ab_b_len = ah;
        let surp_len = if self.has_surprise() {
            ah.checked_mul(hs)?.checked_mul(q)?
        } else {
            0
        };
        let y_cat_len = hs.checked_add(ah)?.checked_mul(q)?;
        let ogate_w_len = if b.use_output_gate == 1 {
            y_cat_len.checked_mul(d)?
        } else {
            0
        };
        let ogate_b_len = if b.use_output_gate == 1 { y_cat_len } else { 0 };
        let conv_dim = 2usize.checked_mul(hs)?.checked_mul(r)?;
        let conv_w_len = if b.use_short_conv == 1 {
            conv_dim.checked_mul(b.short_conv_size)?
        } else {
            0
        };
        let conv_b_len = if b.use_short_conv == 1 { conv_dim } else { 0 };
        let onorm_len = if b.use_output_norm == 1 { y_cat_len } else { 0 };
        let aa_w_len = if b.assoc_decay == 1 && ah > 0 {
            ak_len
        } else {
            0
        };
        let aa_b_len = if b.assoc_decay == 1 && ah > 0 {
            ah.checked_mul(r)?
        } else {
            0
        };
        let wo_len = d.checked_mul(y_cat_len)?;

        let mut off = 0usize;
        let mut advance = |len: usize| -> Option<usize> {
            let cur = off;
            off = off.checked_add(len)?;
            Some(cur)
        };
        let sq_off = advance(sq_len)?;
        let sk_off = advance(sk_len)?;
        let sv_off = advance(sv_len)?;
        let ak_off = advance(ak_len)?;
        let aqd_off = advance(aqd_len)?;
        let av_off = advance(av_len)?;
        let sa_w_off = advance(sa_w_len)?;
        let sa_b_off = advance(sa_b_len)?;
        let sb_w_off = advance(sb_w_len)?;
        let sb_b_off = advance(sb_b_len)?;
        let route_off = advance(route_len)?;
        let rbias_off = advance(rbias_len)?;
        let ab_w_off = advance(ab_w_len)?;
        let ab_b_off = advance(ab_b_len)?;
        let surp_off = advance(surp_len)?;
        let ogate_w_off = advance(ogate_w_len)?;
        let ogate_b_off = advance(ogate_b_len)?;
        let conv_w_off = advance(conv_w_len)?;
        let conv_b_off = advance(conv_b_len)?;
        let onorm_off = advance(onorm_len)?;
        let aa_w_off = advance(aa_w_len)?;
        let aa_b_off = advance(aa_b_len)?;
        let wo_off = advance(wo_len)?;
        let weights_len = off;

        let head_stride = r.checked_mul(q)?;
        let mem_per_batch = total_heads.checked_mul(head_stride)?;
        let prev_per_batch = ah.checked_mul(r)?;
        let conv_per_batch = if b.use_short_conv == 1 && b.short_conv_size > 1 {
            conv_dim.checked_mul(b.short_conv_size - 1)?
        } else {
            0
        };
        let eff_route_per_batch = if self.uses_salted_routing() {
            route_len
        } else {
            0
        };

        Some(OmegaLayout {
            total_heads,
            sq_off,
            sk_off,
            sv_off,
            ak_off,
            aqd_off,
            av_off,
            sa_w_off,
            sa_b_off,
            sb_w_off,
            sb_b_off,
            route_off,
            rbias_off,
            ab_w_off,
            ab_b_off,
            surp_off,
            ogate_w_off,
            ogate_b_off,
            conv_w_off,
            conv_b_off,
            onorm_off,
            aa_w_off,
            aa_b_off,
            wo_off,
            weights_len,
            head_stride,
            mem_per_batch,
            prev_per_batch,
            conv_per_batch,
            eff_route_per_batch,
        })
    }
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn l2_normalize_inplace(v: &mut [f32]) {
    let norm = dot_f32(v, v).sqrt().max(1e-6);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub(crate) fn normalize_routes_inplace(routes: &mut [f32], r: usize) {
    if r == 0 || routes.is_empty() {
        return;
    }
    for row in routes.chunks_exact_mut(r) {
        l2_normalize_inplace(row);
    }
}

// ---------- Bit-exact 3-Round Overlapping-WHT SORF (arXiv:2612.15100) ----------

#[inline]
fn mix32(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x045D_9F3B);
    x = (x ^ (x >> 16)).wrapping_mul(0x045D_9F3B);
    x ^ (x >> 16)
}

#[inline]
fn sorf_sign(salt: u64, head: usize, table: usize, round: usize, r: usize, dim: usize) -> f32 {
    let lo = (salt & 0xFFFF_FFFF) as u32;
    let hi = ((salt >> 32) & 0xFFFF_FFFF) as u32;
    let idx = (((head * 2 + table) * 3 + round) * r + dim) as u32;
    let tag = idx.wrapping_mul(0x09E3_779B).wrapping_add(0x7F4A_7C15);
    let h = mix32(mix32(lo ^ tag) ^ hi);
    if (h & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

fn fwht_norm(v: &mut [f32]) {
    let p = v.len();
    if p <= 1 {
        return;
    }
    let mut stride = 1usize;
    while stride < p {
        let step = stride * 2;
        let mut base = 0usize;
        while base < p {
            for j in 0..stride {
                let a = v[base + j];
                let b = v[base + stride + j];
                v[base + j] = a + b;
                v[base + stride + j] = a - b;
            }
            base += step;
        }
        stride = step;
    }
    let inv_sqrt = 1.0f32 / (p as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Apply the deterministic 3-round overlapping-WHT SORF transform per (head, table)
/// onto already L2-normalized `base_routes` (`[ah, j, r]`), writing to `out` (`[ah, j, r]`).
pub(crate) fn compute_effective_routes(
    base_routes: &[f32],
    ah: usize,
    j: usize,
    r: usize,
    salt: u64,
    dual_hash: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(base_routes.len(), ah * j * r);
    debug_assert_eq!(out.len(), ah * j * r);
    out.copy_from_slice(base_routes);
    if ah == 0 || j == 0 || r == 0 {
        return;
    }
    let p = 1usize << (usize::BITS - 1 - r.leading_zeros());
    let j0 = j / 2;
    for a in 0..ah {
        for slot in 0..j {
            let t = usize::from(dual_hash && slot >= j0);
            let off = (a * j + slot) * r;
            let v = &mut out[off..off + r];
            for m in 0..3 {
                for (i, vi) in v.iter_mut().enumerate() {
                    *vi *= sorf_sign(salt, a, t, m, r, i);
                }
                if p > 1 {
                    if p == r {
                        fwht_norm(v);
                    } else {
                        fwht_norm(&mut v[..p]);
                        fwht_norm(&mut v[r - p..r]);
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn apply_rope_half_inplace(v: &mut [f32], pos: u64, inv_freqs: &[f32]) {
    let half = v.len() / 2;
    let p = pos as f32;
    for (k, &inv_f) in inv_freqs.iter().enumerate() {
        let angle = p * inv_f;
        let (sin_a, cos_a) = angle.sin_cos();
        let x1 = v[k];
        let x2 = v[k + half];
        v[k] = x1 * cos_a - x2 * sin_a;
        v[k + half] = x2 * cos_a + x1 * sin_a;
    }
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    if rows == 0 {
        return;
    }
    for (dst, row) in out[..rows].iter_mut().zip(w.chunks_exact(cols)) {
        *dst = dot_f32(row, x);
    }
}

fn matvec_maybe_par(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    allow_par: bool,
) {
    if rows == 0 {
        return;
    }
    let work = rows.saturating_mul(cols);
    if allow_par && rows >= 32 && work >= 16_384 {
        let pool = MatvecPool::global();
        let threads = pool.max_threads.min(rows / 16).min(work / 8_192).max(1);
        if threads >= 2 {
            let w_ptr = w.as_ptr() as usize;
            let x_ptr = x.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            pool.parallel_for(threads, |tid, n_threads| {
                let start = (rows * tid) / n_threads;
                let end = (rows * (tid + 1)) / n_threads;
                if start < end {
                    let xr = unsafe { slice::from_raw_parts(x_ptr as *const f32, cols) };
                    let wr = unsafe {
                        slice::from_raw_parts(
                            (w_ptr as *const f32).add(start * cols),
                            (end - start) * cols,
                        )
                    };
                    let or = unsafe {
                        slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start)
                    };
                    for (dst, row) in or.iter_mut().zip(wr.chunks_exact(cols)) {
                        *dst = dot_f32(row, xr);
                    }
                }
            });
            return;
        }
    }
    matvec(w, rows, cols, x, out);
}

fn select_topk_range(
    logits: &[f32],
    start: usize,
    end: usize,
    k: usize,
    dst: &mut [(usize, f32)],
) -> usize {
    let avail = end.saturating_sub(start);
    let want = k.min(avail);
    if want == 0 {
        return 0;
    }
    let mut picked = 0usize;
    for (s, &val) in logits.iter().enumerate().take(end).skip(start) {
        if picked < want {
            dst[picked] = (s, val);
            picked += 1;
            if picked == want {
                let mut min_i = 0;
                for i in 1..want {
                    if dst[i].1 < dst[min_i].1 {
                        min_i = i;
                    }
                }
                dst.swap(0, min_i);
            }
        } else if val > dst[0].1 {
            dst[0] = (s, val);
            let mut min_i = 0;
            for i in 1..want {
                if dst[i].1 < dst[min_i].1 {
                    min_i = i;
                }
            }
            dst.swap(0, min_i);
        }
    }
    picked
}

#[allow(clippy::too_many_arguments)]
fn route_probs_sparse(
    key: &[f32],
    routes: &[f32],
    bias: &[f32],
    slots: usize,
    r: usize,
    inv_tau: f32,
    top_k: usize,
    dual_hash: bool,
    logits: &mut [f32],
    chosen: &mut [(usize, f32)],
) -> usize {
    for (s, (row, &b)) in routes.chunks_exact(r).zip(bias.iter()).enumerate() {
        logits[s] = (dot_f32(key, row) + b) * inv_tau;
    }
    let k = if top_k == 0 || top_k >= slots {
        slots
    } else {
        top_k
    };
    if k == slots {
        let max_v = logits[..slots]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (s, &val) in logits[..slots].iter().enumerate() {
            let e = (val - max_v).exp();
            chosen[s] = (s, e);
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        for item in chosen[..slots].iter_mut() {
            item.1 *= inv;
        }
        return slots;
    }
    let count = if dual_hash && slots >= 2 && k >= 2 {
        let j0 = slots / 2;
        let k0 = k / 2;
        let k1 = k - k0;
        let n0 = select_topk_range(logits, 0, j0, k0, &mut chosen[..k0]);
        let n1 = select_topk_range(logits, j0, slots, k1, &mut chosen[n0..n0 + k1]);
        n0 + n1
    } else {
        select_topk_range(logits, 0, slots, k, &mut chosen[..k])
    };
    let max_v = chosen[..count]
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for item in chosen[..count].iter_mut() {
        let e = (item.1 - max_v).exp();
        item.1 = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for item in chosen[..count].iter_mut() {
        item.1 *= inv;
    }
    count
}

pub(crate) struct OmegaScratch {
    pub(crate) sq: Vec<f32>,
    pub(crate) sk: Vec<f32>,
    pub(crate) sv: Vec<f32>,
    pub(crate) sa: Vec<f32>,
    pub(crate) sb: Vec<f32>,
    pub(crate) sem_prior_pred: Vec<f32>,
    pub(crate) ak: Vec<f32>,
    pub(crate) aq: Vec<f32>,
    pub(crate) av: Vec<f32>,
    pub(crate) ab_logits: Vec<f32>,
    pub(crate) aa: Vec<f32>,
    pub(crate) pred: Vec<f32>,
    pub(crate) y_concat: Vec<f32>,
    pub(crate) ogate: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) w_chosen: Vec<(usize, f32)>,
    pub(crate) r_chosen: Vec<(usize, f32)>,
}

const MAX_OMEGA_STATE_BYTES: usize = 512 * 1024 * 1024;

fn account_bytes(total: &mut usize, len: usize, elem_size: usize) -> Option<()> {
    *total = total.checked_add(len.checked_mul(elem_size)?)?;
    if *total > MAX_OMEGA_STATE_BYTES {
        return None;
    }
    Some(())
}

fn try_zeroed<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    out.resize(len, value);
    Some(out)
}

impl OmegaScratch {
    pub(crate) fn try_new(cfg: OmegaConfigV2) -> Option<Self> {
        let c = cfg.base;
        let hs = c.sem_heads;
        let ah = c.assoc_heads;
        let j = if ah > 0 { c.assoc_slots } else { 0 };
        let r = c.r_key;
        let q = c.d_value;
        let hs_r = hs.checked_mul(r)?;
        let hs_q = hs.checked_mul(q)?;
        let ah_r = ah.checked_mul(r)?;
        let ah_q = ah.checked_mul(q)?;
        let y_len = hs.checked_add(ah)?.checked_mul(q)?;
        let aa_len = if c.assoc_decay == 1 && ah > 0 {
            ah_r
        } else {
            0
        };
        let prior_len = if cfg.prior_surprise == 1 && ah > 0 {
            hs_q
        } else {
            0
        };
        Some(Self {
            sq: try_zeroed(hs_r, 0.0)?,
            sk: try_zeroed(hs_r, 0.0)?,
            sv: try_zeroed(hs_q, 0.0)?,
            sa: try_zeroed(hs_r, 0.0)?,
            sb: try_zeroed(hs, 0.0)?,
            sem_prior_pred: try_zeroed(prior_len, 0.0)?,
            ak: try_zeroed(ah_r, 0.0)?,
            aq: try_zeroed(ah_r, 0.0)?,
            av: try_zeroed(ah_q, 0.0)?,
            ab_logits: try_zeroed(ah, 0.0)?,
            aa: try_zeroed(aa_len, 0.0)?,
            pred: try_zeroed(q, 0.0)?,
            y_concat: try_zeroed(y_len, 0.0)?,
            ogate: try_zeroed(y_len, 0.0)?,
            logits: try_zeroed(j, 0.0)?,
            w_chosen: try_zeroed(j, (0, 0.0))?,
            r_chosen: try_zeroed(j, (0, 0.0))?,
        })
    }

    fn estimated_bytes(cfg: OmegaConfigV2) -> Option<usize> {
        let c = cfg.base;
        let hs = c.sem_heads;
        let ah = c.assoc_heads;
        let j = if ah > 0 { c.assoc_slots } else { 0 };
        let r = c.r_key;
        let q = c.d_value;
        let hs_r = hs.checked_mul(r)?;
        let hs_q = hs.checked_mul(q)?;
        let ah_r = ah.checked_mul(r)?;
        let ah_q = ah.checked_mul(q)?;
        let y_len = hs.checked_add(ah)?.checked_mul(q)?;
        let aa_len = if c.assoc_decay == 1 && ah > 0 {
            ah_r
        } else {
            0
        };
        let prior_len = if cfg.prior_surprise == 1 && ah > 0 {
            hs_q
        } else {
            0
        };
        let f32_elems = hs_r
            .checked_mul(3)?
            .checked_add(hs_q)?
            .checked_add(hs)?
            .checked_add(prior_len)?
            .checked_add(ah_r.checked_mul(2)?)?
            .checked_add(ah_q)?
            .checked_add(ah)?
            .checked_add(aa_len)?
            .checked_add(q)?
            .checked_add(y_len.checked_mul(2)?)?
            .checked_add(j)?;
        let chosen_bytes = j
            .checked_mul(2)?
            .checked_mul(std::mem::size_of::<(usize, f32)>())?;
        f32_elems
            .checked_mul(std::mem::size_of::<f32>())?
            .checked_add(chosen_bytes)?
            .checked_add(std::mem::size_of::<OmegaScratch>())
    }
}

pub struct OmegaState {
    pub(crate) cfg: OmegaConfigV2,
    pub(crate) layout: OmegaLayout,
    pub(crate) batch: usize,
    pub(crate) weights: Vec<f32>,
    pub(crate) route_salts: Vec<u64>,
    pub(crate) eff_routes: Vec<f32>,
    pub(crate) memory: Vec<f32>,
    pub(crate) previous_key: Vec<f32>,
    pub(crate) conv_state: Vec<f32>,
    pub(crate) count: Vec<u64>,
    pub(crate) inv_freqs: Vec<f32>,
    pub(crate) scratches: Vec<OmegaScratch>,
}

impl OmegaState {
    pub(crate) fn new_v2(cfg: OmegaConfigV2, batch: usize) -> Option<Self> {
        let layout = cfg.layout()?;
        if batch == 0 {
            return None;
        }
        let total_mem = batch.checked_mul(layout.mem_per_batch)?;
        let total_prev = batch.checked_mul(layout.prev_per_batch)?;
        let total_conv = batch.checked_mul(layout.conv_per_batch)?;
        let total_eff_routes = batch.checked_mul(layout.eff_route_per_batch)?;
        let half = if cfg.base.use_rope == 1 {
            cfg.base.r_key / 2
        } else {
            0
        };
        let per_scratch = OmegaScratch::estimated_bytes(cfg)?;

        let mut total_bytes = std::mem::size_of::<OmegaState>();
        account_bytes(
            &mut total_bytes,
            layout.weights_len,
            std::mem::size_of::<f32>(),
        )?;
        account_bytes(&mut total_bytes, batch, std::mem::size_of::<u64>())?;
        account_bytes(
            &mut total_bytes,
            total_eff_routes,
            std::mem::size_of::<f32>(),
        )?;
        account_bytes(&mut total_bytes, total_mem, std::mem::size_of::<f32>())?;
        account_bytes(&mut total_bytes, total_prev, std::mem::size_of::<f32>())?;
        account_bytes(&mut total_bytes, total_conv, std::mem::size_of::<f32>())?;
        account_bytes(&mut total_bytes, batch, std::mem::size_of::<u64>())?;
        account_bytes(&mut total_bytes, half, std::mem::size_of::<f32>())?;
        account_bytes(&mut total_bytes, batch, per_scratch)?;

        let mut inv_freqs = Vec::new();
        inv_freqs.try_reserve_exact(half).ok()?;
        if cfg.base.use_rope == 1 {
            let theta = cfg.base.rope_theta;
            let rf = cfg.base.r_key as f64;
            for k in 0..half {
                let f = 1.0 / theta.powf((2 * k) as f64 / rf);
                inv_freqs.push(f as f32);
            }
        }
        let mut scratches = Vec::new();
        scratches.try_reserve_exact(batch).ok()?;
        for _ in 0..batch {
            scratches.push(OmegaScratch::try_new(cfg)?);
        }
        Some(Self {
            cfg,
            layout,
            batch,
            weights: try_zeroed(layout.weights_len, 0.0)?,
            route_salts: try_zeroed(batch, cfg.route_salt)?,
            eff_routes: try_zeroed(total_eff_routes, 0.0)?,
            memory: try_zeroed(total_mem, 0.0)?,
            previous_key: try_zeroed(total_prev, 0.0)?,
            conv_state: try_zeroed(total_conv, 0.0)?,
            count: try_zeroed(batch, 0)?,
            inv_freqs,
            scratches,
        })
    }

    pub(crate) fn recompute_eff_routes(&mut self) {
        if !self.cfg.uses_salted_routing() {
            return;
        }
        let ah = self.cfg.base.assoc_heads;
        let j = self.cfg.base.assoc_slots;
        let r = self.cfg.base.r_key;
        let stride = self.layout.eff_route_per_batch;
        let base_routes = &self.weights[self.layout.route_off..self.layout.rbias_off];
        let dual = self.cfg.dual_hash_routing == 1;
        for bi in 0..self.batch {
            compute_effective_routes(
                base_routes,
                ah,
                j,
                r,
                self.route_salts[bi],
                dual,
                &mut self.eff_routes[bi * stride..(bi + 1) * stride],
            );
        }
    }

    pub(crate) fn apply_short_conv_inplace(
        cfg: OmegaConfigV2,
        conv_w: &[f32],
        conv_b: &[f32],
        conv_state: &mut [f32],
        sc: &mut OmegaScratch,
    ) {
        let c = cfg.base;
        if c.use_short_conv != 1 {
            return;
        }
        let hs_r = c.sem_heads * c.r_key;
        let conv_dim = 2 * hs_r;
        let k_sz = c.short_conv_size;
        let hist_len = k_sz - 1;
        for ch in 0..conv_dim {
            let cur_in = if ch < hs_r {
                sc.sq[ch]
            } else {
                sc.sk[ch - hs_r]
            };
            let w_ch = &conv_w[ch * k_sz..(ch + 1) * k_sz];
            let mut sum = conv_b[ch] + w_ch[k_sz - 1] * cur_in;
            if hist_len > 0 {
                let hist = &mut conv_state[ch * hist_len..(ch + 1) * hist_len];
                for t in 0..hist_len {
                    sum += w_ch[t] * hist[t];
                }
                for t in 0..hist_len - 1 {
                    hist[t] = hist[t + 1];
                }
                hist[hist_len - 1] = cur_in;
            }
            let silu_val = sum * sigmoid_f32(sum);
            if ch < hs_r {
                sc.sq[ch] = silu_val;
            } else {
                sc.sk[ch - hs_r] = silu_val;
            }
        }
    }

    pub(crate) fn apply_output_norm_inplace(
        cfg: OmegaConfigV2,
        onorm_w: &[f32],
        sc: &mut OmegaScratch,
    ) {
        let c = cfg.base;
        if c.use_output_norm != 1 {
            return;
        }
        let heads = c.sem_heads + c.assoc_heads;
        let q = c.d_value;
        for h in 0..heads {
            let yh = &mut sc.y_concat[h * q..(h + 1) * q];
            let onw = &onorm_w[h * q..(h + 1) * q];
            let inv_rms = 1.0 / (dot_f32(yh, yh) / (q as f32) + 1e-6).sqrt();
            for (y_val, &w_val) in yh.iter_mut().zip(onw.iter()) {
                *y_val = *y_val * inv_rms * w_val;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_semantic_branch(
        cfg: OmegaConfigV2,
        head_stride: usize,
        sa_b: &[f32],
        sb_b: &[f32],
        inv_freqs: &[f32],
        write_weight: f32,
        mem: &mut [f32],
        count: u64,
        sc: &mut OmegaScratch,
    ) {
        let c = cfg.base;
        let hs = c.sem_heads;
        let r = c.r_key;
        let q = c.d_value;
        let beta_scale = cfg.beta_scale as f32;
        let save_prior = cfg.prior_surprise == 1 && c.assoc_heads > 0;
        for (dst, &b) in sc.sa.iter_mut().zip(sa_b) {
            *dst += b;
        }
        // Pair-tie semantic decay logits across half-split RoPE pairs (i, i + r/2)
        // so decay commutes with 2D RoPE rotations (exact match with shrf/delta.py).
        if c.use_rope == 1 && r.is_multiple_of(2) {
            let half = r / 2;
            for h in 0..hs {
                let sa_h = &mut sc.sa[h * r..(h + 1) * r];
                for i in 0..half {
                    let avg = 0.5 * (sa_h[i] + sa_h[i + half]);
                    let sig = sigmoid_f32(avg);
                    sa_h[i] = sig;
                    sa_h[i + half] = sig;
                }
            }
        } else {
            for dst in sc.sa.iter_mut() {
                *dst = sigmoid_f32(*dst);
            }
        }
        for (dst, &b) in sc.sb.iter_mut().zip(sb_b) {
            *dst = sigmoid_f32(*dst + b) * beta_scale * write_weight;
        }
        for h in 0..hs {
            let sq_h = &mut sc.sq[h * r..(h + 1) * r];
            let sk_h = &mut sc.sk[h * r..(h + 1) * r];
            l2_normalize_inplace(sq_h);
            l2_normalize_inplace(sk_h);
            if c.use_rope == 1 {
                apply_rope_half_inplace(sq_h, count, inv_freqs);
                apply_rope_half_inplace(sk_h, count, inv_freqs);
            }
            let sv_h = &sc.sv[h * q..(h + 1) * q];
            let sa_h = &sc.sa[h * r..(h + 1) * r];
            let beta = sc.sb[h];
            let mem_h = &mut mem[h * head_stride..(h + 1) * head_stride];

            sc.pred.fill(0.0);
            for i in 0..r {
                let decay = sa_h[i];
                let k_val = sk_h[i];
                let row = &mut mem_h[i * q..(i + 1) * q];
                for (col, r_val) in row.iter_mut().enumerate().take(q) {
                    let dec = *r_val * decay;
                    *r_val = dec;
                    sc.pred[col] += k_val * dec;
                }
            }
            if save_prior {
                sc.sem_prior_pred[h * q..(h + 1) * q].copy_from_slice(&sc.pred);
            }
            for (col, &sv_val) in sv_h.iter().enumerate().take(q) {
                sc.pred[col] = beta * (sv_val - sc.pred[col]);
            }
            let y_h = &mut sc.y_concat[h * q..(h + 1) * q];
            y_h.fill(0.0);
            for i in 0..r {
                let k_val = sk_h[i];
                let q_val = sq_h[i];
                let row = &mut mem_h[i * q..(i + 1) * q];
                for (col, r_val) in row.iter_mut().enumerate().take(q) {
                    let ns = *r_val + k_val * sc.pred[col];
                    *r_val = ns;
                    y_h[col] += q_val * ns;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_assoc_branch(
        cfg: OmegaConfigV2,
        head_stride: usize,
        ab_b: &[f32],
        aa_b: &[f32],
        route_w: &[f32],
        rbias_w: &[f32],
        surp_w: &[f32],
        write_weight: f32,
        mem: &mut [f32],
        prev_key: &mut [f32],
        count: &mut u64,
        sc: &mut OmegaScratch,
    ) {
        let c = cfg.base;
        let hs = c.sem_heads;
        let ah = c.assoc_heads;
        if ah == 0 {
            *count = count.saturating_add(1);
            return;
        }
        let j = c.assoc_slots;
        let r = c.r_key;
        let q = c.d_value;

        for (dst, &b) in sc.ab_logits.iter_mut().zip(ab_b) {
            *dst += b;
        }
        if c.assoc_decay == 1 {
            for (dst, &b) in sc.aa.iter_mut().zip(aa_b) {
                *dst = sigmoid_f32(*dst + b);
            }
        }
        if cfg.has_surprise() {
            let sem_len = hs * q;
            let ref_pred = if cfg.prior_surprise == 1 {
                sc.sem_prior_pred.as_slice()
            } else {
                &sc.y_concat[..sem_len]
            };
            for (dst, row) in sc.ab_logits.iter_mut().zip(surp_w.chunks_exact(sem_len)) {
                let mut s = 0.0f32;
                for (i, &r_val) in row.iter().enumerate().take(sem_len) {
                    s += r_val * (sc.sv[i] - ref_pred[i]);
                }
                *dst += s;
            }
        }

        let inv_tau = (1.0 / c.route_tau) as f32;
        let gp = c.gate_power as f32;
        let beta_scale = cfg.beta_scale as f32;
        let dual_hash = cfg.dual_hash_routing == 1;
        for a in 0..ah {
            let ak_raw = &sc.ak[a * r..(a + 1) * r];
            for (i, &ak_val) in ak_raw.iter().enumerate().take(r) {
                sc.aq[a * r + i] += ak_val;
            }
            l2_normalize_inplace(&mut sc.ak[a * r..(a + 1) * r]);
            l2_normalize_inplace(&mut sc.aq[a * r..(a + 1) * r]);

            let mut abeta = sigmoid_f32(sc.ab_logits[a]);
            if (gp - 1.0).abs() > 1e-6 {
                abeta = abeta.powf(gp);
            }
            abeta *= beta_scale * write_weight;
            if c.write_lag == 1 && *count == 0 {
                abeta = 0.0;
            }

            let ak_cur = &sc.ak[a * r..(a + 1) * r];
            let aq_cur = &sc.aq[a * r..(a + 1) * r];
            let av_cur = &sc.av[a * q..(a + 1) * q];
            let ak_write = if c.write_lag == 1 {
                &prev_key[a * r..(a + 1) * r]
            } else {
                ak_cur
            };

            let routes_a = &route_w[a * j * r..(a + 1) * j * r];
            let rbias_a = &rbias_w[a * j..(a + 1) * j];

            let nw = route_probs_sparse(
                ak_write,
                routes_a,
                rbias_a,
                j,
                r,
                inv_tau,
                c.assoc_top_k,
                dual_hash,
                &mut sc.logits,
                &mut sc.w_chosen,
            );
            let nr = route_probs_sparse(
                aq_cur,
                routes_a,
                rbias_a,
                j,
                r,
                inv_tau,
                c.assoc_top_k,
                dual_hash,
                &mut sc.logits,
                &mut sc.r_chosen,
            );

            let mem_a_off = (hs + a * j) * head_stride;
            let mem_a = &mut mem[mem_a_off..mem_a_off + j * head_stride];

            if c.assoc_decay == 1 {
                let aa_a = &sc.aa[a * r..(a + 1) * r];
                for slot in 0..j {
                    let slot_mem = &mut mem_a[slot * head_stride..(slot + 1) * head_stride];
                    for (i, &decay) in aa_a.iter().enumerate().take(r) {
                        for col_val in slot_mem[i * q..(i + 1) * q].iter_mut() {
                            *col_val *= decay;
                        }
                    }
                }
            }

            if abeta > 0.0 {
                for &(slot, w_prob) in &sc.w_chosen[..nw] {
                    let b_slot = abeta * w_prob;
                    if b_slot == 0.0 {
                        continue;
                    }
                    let slot_mem = &mut mem_a[slot * head_stride..(slot + 1) * head_stride];
                    sc.pred.fill(0.0);
                    for i in 0..r {
                        let kw = ak_write[i];
                        let row = &slot_mem[i * q..(i + 1) * q];
                        for (col, &r_val) in row.iter().enumerate().take(q) {
                            sc.pred[col] += kw * r_val;
                        }
                    }
                    for (col, &av_val) in av_cur.iter().enumerate().take(q) {
                        sc.pred[col] = b_slot * (av_val - sc.pred[col]);
                    }
                    for i in 0..r {
                        let kw = ak_write[i];
                        let row = &mut slot_mem[i * q..(i + 1) * q];
                        for (col, r_val) in row.iter_mut().enumerate().take(q) {
                            *r_val += kw * sc.pred[col];
                        }
                    }
                }
            }

            let y_a = &mut sc.y_concat[(hs + a) * q..(hs + a + 1) * q];
            y_a.fill(0.0);
            for &(slot, r_prob) in &sc.r_chosen[..nr] {
                if r_prob == 0.0 {
                    continue;
                }
                let slot_mem = &mem_a[slot * head_stride..(slot + 1) * head_stride];
                sc.pred.fill(0.0);
                for i in 0..r {
                    let qq = aq_cur[i];
                    let row = &slot_mem[i * q..(i + 1) * q];
                    for (col, &r_val) in row.iter().enumerate().take(q) {
                        sc.pred[col] += qq * r_val;
                    }
                }
                for (col, y_val) in y_a.iter_mut().enumerate().take(q) {
                    *y_val += r_prob * sc.pred[col];
                }
            }

            prev_key[a * r..(a + 1) * r].copy_from_slice(ak_cur);
        }
        *count = count.saturating_add(1);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_row(
        cfg: OmegaConfigV2,
        layout: OmegaLayout,
        weights: &[f32],
        route_w_row: &[f32],
        inv_freqs: &[f32],
        x: &[f32],
        out: &mut [f32],
        write_weight: f32,
        mem: &mut [f32],
        prev_key: &mut [f32],
        conv_state: &mut [f32],
        count: &mut u64,
        sc: &mut OmegaScratch,
        allow_par: bool,
    ) {
        let c = cfg.base;
        let d = c.d_model;
        let hs = c.sem_heads;
        let ah = c.assoc_heads;
        let r = c.r_key;
        let q = c.d_value;

        let sq_w = &weights[layout.sq_off..layout.sk_off];
        let sk_w = &weights[layout.sk_off..layout.sv_off];
        let sv_w = &weights[layout.sv_off..layout.ak_off];
        let ak_w = &weights[layout.ak_off..layout.aqd_off];
        let aqd_w = &weights[layout.aqd_off..layout.av_off];
        let av_w = &weights[layout.av_off..layout.sa_w_off];
        let sa_w = &weights[layout.sa_w_off..layout.sa_b_off];
        let sa_b = &weights[layout.sa_b_off..layout.sb_w_off];
        let sb_w = &weights[layout.sb_w_off..layout.sb_b_off];
        let sb_b = &weights[layout.sb_b_off..layout.route_off];
        let rbias_w = &weights[layout.rbias_off..layout.ab_w_off];
        let ab_w = &weights[layout.ab_w_off..layout.ab_b_off];
        let ab_b = &weights[layout.ab_b_off..layout.surp_off];
        let surp_w = &weights[layout.surp_off..layout.ogate_w_off];
        let ogate_w = &weights[layout.ogate_w_off..layout.ogate_b_off];
        let ogate_b = &weights[layout.ogate_b_off..layout.conv_w_off];
        let conv_w = &weights[layout.conv_w_off..layout.conv_b_off];
        let conv_b = &weights[layout.conv_b_off..layout.onorm_off];
        let onorm_w = &weights[layout.onorm_off..layout.aa_w_off];
        let aa_w = &weights[layout.aa_w_off..layout.aa_b_off];
        let aa_b = &weights[layout.aa_b_off..layout.wo_off];
        let wo_w = &weights[layout.wo_off..];

        matvec_maybe_par(sq_w, hs * r, d, x, &mut sc.sq, allow_par);
        matvec_maybe_par(sk_w, hs * r, d, x, &mut sc.sk, allow_par);
        Self::apply_short_conv_inplace(cfg, conv_w, conv_b, conv_state, sc);
        matvec_maybe_par(sv_w, hs * q, d, x, &mut sc.sv, allow_par);
        matvec_maybe_par(sa_w, hs * r, d, x, &mut sc.sa, allow_par);
        matvec(sb_w, hs, d, x, &mut sc.sb);
        Self::step_semantic_branch(
            cfg,
            layout.head_stride,
            sa_b,
            sb_b,
            inv_freqs,
            write_weight,
            mem,
            *count,
            sc,
        );

        if ah > 0 {
            matvec_maybe_par(ak_w, ah * r, d, x, &mut sc.ak, allow_par);
            matvec_maybe_par(aqd_w, ah * r, d, x, &mut sc.aq, allow_par);
            matvec_maybe_par(av_w, ah * q, d, x, &mut sc.av, allow_par);
            matvec(ab_w, ah, d, x, &mut sc.ab_logits);
            if c.assoc_decay == 1 {
                matvec_maybe_par(aa_w, ah * r, d, x, &mut sc.aa, allow_par);
            }
        }
        Self::step_assoc_branch(
            cfg,
            layout.head_stride,
            ab_b,
            aa_b,
            route_w_row,
            rbias_w,
            surp_w,
            write_weight,
            mem,
            prev_key,
            count,
            sc,
        );
        Self::apply_output_norm_inplace(cfg, onorm_w, sc);

        if c.use_output_gate == 1 {
            let y_len = (hs + ah) * q;
            matvec_maybe_par(ogate_w, y_len, d, x, &mut sc.ogate, allow_par);
            for ((y_val, &g_val), &b_val) in sc
                .y_concat
                .iter_mut()
                .zip(sc.ogate.iter())
                .zip(ogate_b.iter())
            {
                *y_val *= sigmoid_f32(g_val + b_val);
            }
        }
        matvec_maybe_par(wo_w, d, (hs + ah) * q, &sc.y_concat, out, allow_par);
    }

    pub fn step_batch(
        &mut self,
        x: &[f32],
        out: &mut [f32],
        write_weight: Option<&[f32]>,
        valid_mask: Option<&[u8]>,
    ) -> bool {
        let d = self.cfg.base.d_model;
        let b = self.batch;
        if x.len() != b * d || out.len() != b * d {
            return false;
        }
        if write_weight.is_some_and(|w| {
            w.len() != b
                || w.iter()
                    .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        }) {
            return false;
        }
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        if (0..b).any(|idx| valid_mask.is_none_or(|m| m[idx] != 0) && self.count[idx] == u64::MAX) {
            return false;
        }
        let cfg = self.cfg;
        let layout = self.layout;
        let weights = &self.weights;
        let eff_routes = &self.eff_routes;
        let inv_freqs = &self.inv_freqs;
        let salted = cfg.uses_salted_routing();
        let base_routes = &weights[layout.route_off..layout.rbias_off];

        if b >= 2 && (b * layout.total_heads >= 4 || d >= 64) {
            let pool = MatvecPool::global();
            let threads = pool.max_threads.min(b).max(1);
            let out_ptr = out.as_mut_ptr() as usize;
            let mem_ptr = self.memory.as_mut_ptr() as usize;
            let prev_ptr = self.previous_key.as_mut_ptr() as usize;
            let conv_ptr = self.conv_state.as_mut_ptr() as usize;
            let cnt_ptr = self.count.as_mut_ptr() as usize;
            let sc_ptr = self.scratches.as_mut_ptr() as usize;
            pool.parallel_for(threads, |tid, n_threads| {
                let start = (b * tid) / n_threads;
                let end = (b * (tid + 1)) / n_threads;
                for idx in start..end {
                    let valid = valid_mask.is_none_or(|m| m[idx] != 0);
                    let oi =
                        unsafe { slice::from_raw_parts_mut((out_ptr as *mut f32).add(idx * d), d) };
                    if !valid {
                        oi.fill(0.0);
                        continue;
                    }
                    let ww = write_weight.map_or(1.0, |w| w[idx]);
                    let mi = unsafe {
                        slice::from_raw_parts_mut(
                            (mem_ptr as *mut f32).add(idx * layout.mem_per_batch),
                            layout.mem_per_batch,
                        )
                    };
                    let pi = unsafe {
                        slice::from_raw_parts_mut(
                            (prev_ptr as *mut f32).add(idx * layout.prev_per_batch),
                            layout.prev_per_batch,
                        )
                    };
                    let cvi = unsafe {
                        slice::from_raw_parts_mut(
                            (conv_ptr as *mut f32).add(idx * layout.conv_per_batch),
                            layout.conv_per_batch,
                        )
                    };
                    let ci = unsafe { &mut *(cnt_ptr as *mut u64).add(idx) };
                    let si = unsafe { &mut *(sc_ptr as *mut OmegaScratch).add(idx) };
                    let route_row = if salted {
                        &eff_routes[idx * layout.eff_route_per_batch
                            ..(idx + 1) * layout.eff_route_per_batch]
                    } else {
                        base_routes
                    };
                    Self::step_row(
                        cfg,
                        layout,
                        weights,
                        route_row,
                        inv_freqs,
                        &x[idx * d..(idx + 1) * d],
                        oi,
                        ww,
                        mi,
                        pi,
                        cvi,
                        ci,
                        si,
                        false,
                    );
                }
            });
        } else {
            for idx in 0..b {
                let valid = valid_mask.is_none_or(|m| m[idx] != 0);
                let oi = &mut out[idx * d..(idx + 1) * d];
                if !valid {
                    oi.fill(0.0);
                    continue;
                }
                let ww = write_weight.map_or(1.0, |w| w[idx]);
                let route_row = if salted {
                    &eff_routes
                        [idx * layout.eff_route_per_batch..(idx + 1) * layout.eff_route_per_batch]
                } else {
                    base_routes
                };
                Self::step_row(
                    cfg,
                    layout,
                    weights,
                    route_row,
                    inv_freqs,
                    &x[idx * d..(idx + 1) * d],
                    oi,
                    ww,
                    &mut self.memory[idx * layout.mem_per_batch..(idx + 1) * layout.mem_per_batch],
                    &mut self.previous_key
                        [idx * layout.prev_per_batch..(idx + 1) * layout.prev_per_batch],
                    &mut self.conv_state
                        [idx * layout.conv_per_batch..(idx + 1) * layout.conv_per_batch],
                    &mut self.count[idx],
                    &mut self.scratches[idx],
                    b == 1,
                );
            }
        }
        true
    }
}

fn alloc_omega(state: OmegaState) -> *mut OmegaState {
    let mem = unsafe { alloc(AllocLayout::new::<OmegaState>()).cast::<OmegaState>() };
    if mem.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        mem.write(state);
    }
    mem
}

#[no_mangle]
pub extern "C" fn shrf_omega_new(cfg: OmegaConfig, batch: usize) -> *mut OmegaState {
    crate::ffi::ffi_guard!(std::ptr::null_mut(), {
        let Some(state) = OmegaState::new_v2(cfg.into_v2(), batch) else {
            return std::ptr::null_mut();
        };
        alloc_omega(state)
    })
}

#[no_mangle]
pub extern "C" fn shrf_omega_new_v2(cfg: OmegaConfigV2, batch: usize) -> *mut OmegaState {
    crate::ffi::ffi_guard!(std::ptr::null_mut(), {
        let Some(state) = OmegaState::new_v2(cfg, batch) else {
            return std::ptr::null_mut();
        };
        alloc_omega(state)
    })
}

/// # Safety
/// `state` must be null or a valid pointer returned once by `shrf_omega_new` / `shrf_omega_new_v2`.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_free(state: *mut OmegaState) {
    crate::ffi::ffi_guard!((), {
        if !state.is_null() && state.is_aligned() {
            state.drop_in_place();
            dealloc(state.cast::<u8>(), AllocLayout::new::<OmegaState>());
        }
    })
}

/// # Safety
/// `state` must be null or a valid handle from `shrf_omega_new` / `shrf_omega_new_v2`.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_reset(state: *mut OmegaState) {
    crate::ffi::ffi_guard!((), {
        if state.is_null() || !state.is_aligned() {
            return;
        }
        let s = &mut *state;
        s.memory.fill(0.0);
        s.previous_key.fill(0.0);
        s.conv_state.fill(0.0);
        s.count.fill(0);
    })
}

/// Set per-batch 64-bit route salts and recompute SORF effective routes.
///
/// # Safety
/// `state` must be valid and `salts` must point to `len == batch` readable `u64` values.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_set_route_salts(
    state: *mut OmegaState,
    salts: *const u64,
    len: usize,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) || !crate::ffi::valid_span(salts, len) {
            return false;
        }
        let s = &mut *state;
        if len != s.batch
            || !crate::ffi::disjoint_slices(salts, len, state as *const OmegaState, 1)
            || !crate::ffi::disjoint_slices(salts, len, s.route_salts.as_ptr(), len)
        {
            return false;
        }
        let Some(src) = crate::ffi::slice_from_raw(salts, len) else {
            return false;
        };
        s.route_salts.copy_from_slice(src);
        s.recompute_eff_routes();
        true
    })
}

/// Read per-batch 64-bit route salts.
///
/// # Safety
/// `state` must be valid and `out` must point to `len == batch` writable `u64` values.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_get_route_salts(
    state: *const OmegaState,
    out: *mut u64,
    len: usize,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) || !crate::ffi::valid_span(out, len) {
            return false;
        }
        let s = &*state;
        if len != s.batch
            || !crate::ffi::disjoint_slices(out, len, state, 1)
            || !crate::ffi::disjoint_slices(out, len, s.route_salts.as_ptr(), len)
        {
            return false;
        }
        let Some(dst) = crate::ffi::slice_from_raw_mut(out, len) else {
            return false;
        };
        dst.copy_from_slice(&s.route_salts);
        true
    })
}

/// # Safety
/// `state` must be a valid handle and `weights` must point to `len` readable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_set_weights(
    state: *mut OmegaState,
    weights: *const f32,
    len: usize,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) || !crate::ffi::valid_span(weights, len) {
            return false;
        }
        let s = &mut *state;
        if len != s.weights.len()
            || !crate::ffi::disjoint_slices(weights, len, state as *const OmegaState, 1)
            || !crate::ffi::disjoint_slices(weights, len, s.weights.as_ptr(), len)
        {
            return false;
        }
        let Some(src) = crate::ffi::slice_from_raw(weights, len) else {
            return false;
        };
        if !src.iter().all(|v| v.is_finite()) {
            return false;
        }
        s.weights.copy_from_slice(src);
        // Match PyTorch SHRFDeltaLayer: normalize a_route rows with eps=1e-6.
        normalize_routes_inplace(
            &mut s.weights[s.layout.route_off..s.layout.rbias_off],
            s.cfg.base.r_key,
        );
        s.recompute_eff_routes();
        true
    })
}

pub(crate) fn buffers_disjoint(a: usize, a_bytes: usize, b: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return true;
    }
    a.checked_add(a_bytes).is_some_and(|a_end| a_end <= b)
        || b.checked_add(b_bytes).is_some_and(|b_end| b_end <= a)
}

fn regions_pairwise_disjoint(regions: &[(usize, usize)]) -> bool {
    for i in 0..regions.len() {
        for j in (i + 1)..regions.len() {
            if !buffers_disjoint(regions[i].0, regions[i].1, regions[j].0, regions[j].1) {
                return false;
            }
        }
    }
    true
}

/// # Safety
/// `state` must be valid; `x` and `out` must be disjoint `[batch, d_model]` buffers.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_step(
    state: *mut OmegaState,
    x: *const f32,
    out: *mut f32,
    write_weight: *const f32,
    valid_mask: *const u8,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) {
            return false;
        }
        let s = &mut *state;
        let Some(total) = s.batch.checked_mul(s.cfg.base.d_model) else {
            return false;
        };
        if !crate::ffi::valid_span(x, total)
            || !crate::ffi::valid_span(out, total)
            || !crate::ffi::disjoint_slices(x, total, out, total)
            || !crate::ffi::disjoint_slices(out, total, state as *const OmegaState, 1)
            || !crate::ffi::disjoint_slices(out, total, s.memory.as_ptr(), s.memory.len())
            || !crate::ffi::disjoint_slices(out, total, s.weights.as_ptr(), s.weights.len())
        {
            return false;
        }
        let ww = if write_weight.is_null() {
            None
        } else {
            if !crate::ffi::valid_span(write_weight, s.batch)
                || !crate::ffi::disjoint_slices(write_weight, s.batch, out, total)
            {
                return false;
            }
            crate::ffi::slice_from_raw(write_weight, s.batch)
        };
        let vm = if valid_mask.is_null() {
            None
        } else {
            if !crate::ffi::valid_span(valid_mask, s.batch)
                || !crate::ffi::disjoint_slices(valid_mask, s.batch, out, total)
            {
                return false;
            }
            crate::ffi::slice_from_raw(valid_mask, s.batch)
        };
        let (Some(x_s), Some(out_s)) = (
            crate::ffi::slice_from_raw(x, total),
            crate::ffi::slice_from_raw_mut(out, total),
        ) else {
            return false;
        };
        s.step_batch(x_s, out_s, ww, vm)
    })
}

/// Stream `[batch, len, d_model]` contiguous tensor through the Omega layer.
///
/// # Safety
/// `state` must be valid; `x` and `out` must be disjoint `[batch, len, d_model]` buffers.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_prefill(
    state: *mut OmegaState,
    x: *const f32,
    out: *mut f32,
    len: usize,
    write_weight: *const f32,
    valid_mask: *const u8,
) -> usize {
    crate::ffi::ffi_guard!(0, {
        if len == 0 || !crate::ffi::valid_ptr(state) {
            return 0;
        }
        let s = &mut *state;
        let b = s.batch;
        let d = s.cfg.base.d_model;
        let Some(bt) = b.checked_mul(len) else {
            return 0;
        };
        let Some(total) = bt.checked_mul(d) else {
            return 0;
        };
        // Validate ALL spans and disjointness BEFORE creating any &mut [f32] slice!
        if !crate::ffi::valid_span(x, total)
            || !crate::ffi::valid_span(out, total)
            || !crate::ffi::disjoint_slices(x, total, out, total)
            || !crate::ffi::disjoint_slices(out, total, state as *const OmegaState, 1)
            || !crate::ffi::disjoint_slices(out, total, s.memory.as_ptr(), s.memory.len())
            || !crate::ffi::disjoint_slices(out, total, s.weights.as_ptr(), s.weights.len())
            || !crate::ffi::disjoint_slices(
                out,
                total,
                s.previous_key.as_ptr(),
                s.previous_key.len(),
            )
            || !crate::ffi::disjoint_slices(out, total, s.conv_state.as_ptr(), s.conv_state.len())
        {
            return 0;
        }
        let ww_all = if write_weight.is_null() {
            None
        } else {
            if !crate::ffi::valid_span(write_weight, bt)
                || !crate::ffi::disjoint_slices(write_weight, bt, out, total)
            {
                return 0;
            }
            let Some(ww) = crate::ffi::slice_from_raw(write_weight, bt) else {
                return 0;
            };
            if ww
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                return 0;
            }
            Some(ww)
        };
        let vm_all = if valid_mask.is_null() {
            None
        } else {
            if !crate::ffi::valid_span(valid_mask, bt)
                || !crate::ffi::disjoint_slices(valid_mask, bt, out, total)
            {
                return 0;
            }
            crate::ffi::slice_from_raw(valid_mask, bt)
        };
        let (Some(x_s), Some(out_s)) = (
            crate::ffi::slice_from_raw(x, total),
            crate::ffi::slice_from_raw_mut(out, total),
        ) else {
            return 0;
        };
        if !x_s.iter().all(|v| v.is_finite()) {
            return 0;
        }
        // Reject count overflow before mutating any state.
        for bi in 0..b {
            let valid_steps: u64 = match vm_all {
                Some(m) => m[bi * len..(bi + 1) * len]
                    .iter()
                    .filter(|&&v| v != 0)
                    .count() as u64,
                None => len as u64,
            };
            if s.count[bi].checked_add(valid_steps).is_none() {
                return 0;
            }
        }

        let cfg = s.cfg;
        let layout = s.layout;
        let weights = &s.weights;
        let eff_routes = &s.eff_routes;
        let inv_freqs = &s.inv_freqs;
        let salted = cfg.uses_salted_routing();
        let base_routes = &weights[layout.route_off..layout.rbias_off];

        if b >= 2 {
            let pool = MatvecPool::global();
            let threads = pool.max_threads.min(b).max(1);
            let stride_x = len * d;
            let out_ptr = out_s.as_mut_ptr() as usize;
            let mem_ptr = s.memory.as_mut_ptr() as usize;
            let prev_ptr = s.previous_key.as_mut_ptr() as usize;
            let conv_ptr = s.conv_state.as_mut_ptr() as usize;
            let cnt_ptr = s.count.as_mut_ptr() as usize;
            let sc_ptr = s.scratches.as_mut_ptr() as usize;
            pool.parallel_for(threads, |tid, n_threads| {
                let start = (b * tid) / n_threads;
                let end = (b * (tid + 1)) / n_threads;
                for bi in start..end {
                    let xb = &x_s[bi * stride_x..(bi + 1) * stride_x];
                    let ob = unsafe {
                        slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(bi * stride_x),
                            stride_x,
                        )
                    };
                    let mb = unsafe {
                        slice::from_raw_parts_mut(
                            (mem_ptr as *mut f32).add(bi * layout.mem_per_batch),
                            layout.mem_per_batch,
                        )
                    };
                    let pb = unsafe {
                        slice::from_raw_parts_mut(
                            (prev_ptr as *mut f32).add(bi * layout.prev_per_batch),
                            layout.prev_per_batch,
                        )
                    };
                    let cvb = unsafe {
                        slice::from_raw_parts_mut(
                            (conv_ptr as *mut f32).add(bi * layout.conv_per_batch),
                            layout.conv_per_batch,
                        )
                    };
                    let cb = unsafe { &mut *(cnt_ptr as *mut u64).add(bi) };
                    let sb = unsafe { &mut *(sc_ptr as *mut OmegaScratch).add(bi) };
                    let w_row = ww_all.map(|w| &w[bi * len..(bi + 1) * len]);
                    let m_row = vm_all.map(|m| &m[bi * len..(bi + 1) * len]);
                    let route_row = if salted {
                        &eff_routes
                            [bi * layout.eff_route_per_batch..(bi + 1) * layout.eff_route_per_batch]
                    } else {
                        base_routes
                    };
                    for t in 0..len {
                        let ok = m_row.is_none_or(|m| m[t] != 0);
                        let dst = &mut ob[t * d..(t + 1) * d];
                        if !ok {
                            dst.fill(0.0);
                            continue;
                        }
                        let ww = w_row.map_or(1.0, |w| w[t]);
                        OmegaState::step_row(
                            cfg,
                            layout,
                            weights,
                            route_row,
                            inv_freqs,
                            &xb[t * d..(t + 1) * d],
                            dst,
                            ww,
                            mb,
                            pb,
                            cvb,
                            cb,
                            sb,
                            false,
                        );
                    }
                }
            });
        } else {
            let route_row = if salted {
                &eff_routes[..layout.eff_route_per_batch]
            } else {
                base_routes
            };
            for t in 0..len {
                let ok = vm_all.is_none_or(|m| m[t] != 0);
                let dst = &mut out_s[t * d..(t + 1) * d];
                if !ok {
                    dst.fill(0.0);
                    continue;
                }
                let ww = ww_all.map_or(1.0, |w| w[t]);
                OmegaState::step_row(
                    cfg,
                    layout,
                    weights,
                    route_row,
                    inv_freqs,
                    &x_s[t * d..(t + 1) * d],
                    dst,
                    ww,
                    &mut s.memory,
                    &mut s.previous_key,
                    &mut s.conv_state,
                    &mut s.count[0],
                    &mut s.scratches[0],
                    true,
                );
            }
        }
        len
    })
}

/// # Safety
/// `state` must be valid and output pointers must hold the state tensor capacities.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_export_state(
    state: *const OmegaState,
    mem_out: *mut f32,
    prev_out: *mut f32,
    count_out: *mut u64,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) {
            return false;
        }
        let s = &*state;
        let mem_len = s.memory.len();
        let prev_len = s.previous_key.len();
        let cnt_len = s.count.len();
        if !crate::ffi::valid_span(mem_out, mem_len)
            || !crate::ffi::valid_span(prev_out, prev_len)
            || !crate::ffi::valid_span(count_out, cnt_len)
        {
            return false;
        }
        let Some(mem_bytes) = mem_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(prev_bytes) = prev_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(cnt_bytes) = cnt_len.checked_mul(std::mem::size_of::<u64>()) else {
            return false;
        };
        let outs = [
            (mem_out as usize, mem_bytes),
            (prev_out as usize, prev_bytes),
            (count_out as usize, cnt_bytes),
        ];
        let internals = [
            (s.memory.as_ptr() as usize, mem_bytes),
            (s.previous_key.as_ptr() as usize, prev_bytes),
            (s.count.as_ptr() as usize, cnt_bytes),
            (state as usize, std::mem::size_of::<OmegaState>()),
        ];
        if !regions_pairwise_disjoint(&outs) {
            return false;
        }
        for &(oa, ob) in &outs {
            for &(ia, ib) in &internals {
                if !buffers_disjoint(oa, ob, ia, ib) {
                    return false;
                }
            }
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(mem_out, mem_len) {
            dst.copy_from_slice(&s.memory);
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(prev_out, prev_len) {
            dst.copy_from_slice(&s.previous_key);
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(count_out, cnt_len) {
            dst.copy_from_slice(&s.count);
        }
        true
    })
}

/// # Safety
/// `state` must be valid and input pointers must hold the state tensor capacities.
#[no_mangle]
pub unsafe extern "C" fn shrf_omega_import_state(
    state: *mut OmegaState,
    mem_in: *const f32,
    prev_in: *const f32,
    count_in: *const u64,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) {
            return false;
        }
        let s = &mut *state;
        let mem_len = s.memory.len();
        let prev_len = s.previous_key.len();
        let count_len = s.count.len();
        if !crate::ffi::valid_span(mem_in, mem_len)
            || !crate::ffi::valid_span(prev_in, prev_len)
            || !crate::ffi::valid_span(count_in, count_len)
        {
            return false;
        }
        let Some(mem_bytes) = mem_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(prev_bytes) = prev_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(cnt_bytes) = count_len.checked_mul(std::mem::size_of::<u64>()) else {
            return false;
        };
        let ins = [
            (mem_in as usize, mem_bytes),
            (prev_in as usize, prev_bytes),
            (count_in as usize, cnt_bytes),
        ];
        let internals = [
            (s.memory.as_ptr() as usize, mem_bytes),
            (s.previous_key.as_ptr() as usize, prev_bytes),
            (s.count.as_ptr() as usize, cnt_bytes),
            (state as usize, std::mem::size_of::<OmegaState>()),
        ];
        for &(ia, ib) in &ins {
            for &(sa, sb) in &internals {
                if !buffers_disjoint(ia, ib, sa, sb) {
                    return false;
                }
            }
        }
        let (Some(mem_s), Some(prev_s), Some(cnt_s)) = (
            crate::ffi::slice_from_raw(mem_in, mem_len),
            crate::ffi::slice_from_raw(prev_in, prev_len),
            crate::ffi::slice_from_raw(count_in, count_len),
        ) else {
            return false;
        };
        if !mem_s.iter().all(|v| v.is_finite()) || !prev_s.iter().all(|v| v.is_finite()) {
            return false;
        }
        s.memory.copy_from_slice(mem_s);
        if prev_len > 0 {
            s.previous_key.copy_from_slice(prev_s);
        }
        s.count.copy_from_slice(cnt_s);
        true
    })
}

/// Export full Omega state including `conv_state` with explicit lengths, alignment, and overlap checks.
///
/// # Safety
/// `state` must be valid; each non-empty output pointer must be aligned, disjoint, and sized to its length.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_omega_export_state_v2(
    state: *const OmegaState,
    mem_out: *mut f32,
    mem_len: usize,
    prev_out: *mut f32,
    prev_len: usize,
    conv_out: *mut f32,
    conv_len: usize,
    count_out: *mut u64,
    count_len: usize,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) {
            return false;
        }
        let s = &*state;
        if mem_len != s.memory.len()
            || prev_len != s.previous_key.len()
            || conv_len != s.conv_state.len()
            || count_len != s.count.len()
        {
            return false;
        }
        if !crate::ffi::valid_span(mem_out, mem_len)
            || !crate::ffi::valid_span(prev_out, prev_len)
            || !crate::ffi::valid_span(conv_out, conv_len)
            || !crate::ffi::valid_span(count_out, count_len)
        {
            return false;
        }
        let Some(mem_bytes) = mem_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(prev_bytes) = prev_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(conv_bytes) = conv_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(cnt_bytes) = count_len.checked_mul(std::mem::size_of::<u64>()) else {
            return false;
        };
        let outs = [
            (mem_out as usize, mem_bytes),
            (prev_out as usize, prev_bytes),
            (conv_out as usize, conv_bytes),
            (count_out as usize, cnt_bytes),
        ];
        let internals = [
            (s.memory.as_ptr() as usize, mem_bytes),
            (s.previous_key.as_ptr() as usize, prev_bytes),
            (s.conv_state.as_ptr() as usize, conv_bytes),
            (s.count.as_ptr() as usize, cnt_bytes),
            (state as usize, std::mem::size_of::<OmegaState>()),
        ];
        if !regions_pairwise_disjoint(&outs) {
            return false;
        }
        for &(oa, ob) in &outs {
            for &(ia, ib) in &internals {
                if !buffers_disjoint(oa, ob, ia, ib) {
                    return false;
                }
            }
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(mem_out, mem_len) {
            dst.copy_from_slice(&s.memory);
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(prev_out, prev_len) {
            dst.copy_from_slice(&s.previous_key);
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(conv_out, conv_len) {
            dst.copy_from_slice(&s.conv_state);
        }
        if let Some(dst) = crate::ffi::slice_from_raw_mut(count_out, count_len) {
            dst.copy_from_slice(&s.count);
        }
        true
    })
}

/// Import full Omega state including `conv_state` with explicit lengths, alignment, overlap, and finiteness checks.
///
/// # Safety
/// `state` must be valid; each non-empty input pointer must be aligned, disjoint from internal state,
/// and sized to its length.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_omega_import_state_v2(
    state: *mut OmegaState,
    mem_in: *const f32,
    mem_len: usize,
    prev_in: *const f32,
    prev_len: usize,
    conv_in: *const f32,
    conv_len: usize,
    count_in: *const u64,
    count_len: usize,
) -> bool {
    crate::ffi::ffi_guard!(false, {
        if !crate::ffi::valid_ptr(state) {
            return false;
        }
        let s = &mut *state;
        if mem_len != s.memory.len()
            || prev_len != s.previous_key.len()
            || conv_len != s.conv_state.len()
            || count_len != s.count.len()
        {
            return false;
        }
        if !crate::ffi::valid_span(mem_in, mem_len)
            || !crate::ffi::valid_span(prev_in, prev_len)
            || !crate::ffi::valid_span(conv_in, conv_len)
            || !crate::ffi::valid_span(count_in, count_len)
        {
            return false;
        }
        let Some(mem_bytes) = mem_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(prev_bytes) = prev_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(conv_bytes) = conv_len.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(cnt_bytes) = count_len.checked_mul(std::mem::size_of::<u64>()) else {
            return false;
        };
        let ins = [
            (mem_in as usize, mem_bytes),
            (prev_in as usize, prev_bytes),
            (conv_in as usize, conv_bytes),
            (count_in as usize, cnt_bytes),
        ];
        let internals = [
            (s.memory.as_ptr() as usize, mem_bytes),
            (s.previous_key.as_ptr() as usize, prev_bytes),
            (s.conv_state.as_ptr() as usize, conv_bytes),
            (s.count.as_ptr() as usize, cnt_bytes),
            (state as usize, std::mem::size_of::<OmegaState>()),
        ];
        for &(ia, ib) in &ins {
            for &(sa, sb) in &internals {
                if !buffers_disjoint(ia, ib, sa, sb) {
                    return false;
                }
            }
        }
        let (Some(mem_s), Some(prev_s), Some(conv_s), Some(cnt_s)) = (
            crate::ffi::slice_from_raw(mem_in, mem_len),
            crate::ffi::slice_from_raw(prev_in, prev_len),
            crate::ffi::slice_from_raw(conv_in, conv_len),
            crate::ffi::slice_from_raw(count_in, count_len),
        ) else {
            return false;
        };
        if !mem_s.iter().all(|v| v.is_finite())
            || !prev_s.iter().all(|v| v.is_finite())
            || !conv_s.iter().all(|v| v.is_finite())
        {
            return false;
        }
        if mem_len > 0 {
            s.memory.copy_from_slice(mem_s);
        }
        if prev_len > 0 {
            s.previous_key.copy_from_slice(prev_s);
        }
        if conv_len > 0 {
            s.conv_state.copy_from_slice(conv_s);
        }
        if count_len > 0 {
            s.count.copy_from_slice(cnt_s);
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(use_short_conv: usize) -> OmegaConfig {
        OmegaConfig {
            d_model: 16,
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
            route_tau: 0.15,
            gate_power: 1.0,
            rope_theta: 10000.0,
            use_short_conv,
            short_conv_size: 4,
            use_output_norm: 1,
            assoc_decay: 1,
        }
    }

    fn det_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0xA24B_AED4_963E_E407;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn attacker_omega_configs_return_null_without_panicking() {
        let mut huge = test_cfg(1);
        huge.d_model = 1_000_000;
        assert!(shrf_omega_new(huge, 1).is_null());

        assert!(shrf_omega_new(test_cfg(1), usize::MAX / 2).is_null());
        assert!(shrf_omega_new(test_cfg(1), 10_000_000).is_null());
        assert!(shrf_omega_new(test_cfg(1), 0).is_null());

        let mut bad_tau = test_cfg(0);
        bad_tau.route_tau = f64::NAN;
        assert!(shrf_omega_new(bad_tau, 1).is_null());

        let mut bad_rope = test_cfg(0);
        bad_rope.r_key = 5;
        assert!(shrf_omega_new(bad_rope, 1).is_null());

        let mut bad_conv = test_cfg(1);
        bad_conv.short_conv_size = 0;
        assert!(shrf_omega_new(bad_conv, 1).is_null());

        // V2 invalid beta_scale or invalid dual-hash top_k
        let mut bad_beta = test_cfg(0).into_v2();
        bad_beta.beta_scale = 2.5;
        assert!(shrf_omega_new_v2(bad_beta, 1).is_null());
        bad_beta.beta_scale = 0.0;
        assert!(shrf_omega_new_v2(bad_beta, 1).is_null());

        let mut bad_dual = test_cfg(0).into_v2();
        bad_dual.dual_hash_routing = 1;
        bad_dual.base.assoc_top_k = 1;
        assert!(shrf_omega_new_v2(bad_dual, 1).is_null());
    }

    #[test]
    fn omega_export_import_v2_roundtrips_conv_state_exactly() {
        let cfg = test_cfg(1);
        let layout = cfg.layout().unwrap();
        let batch = 2usize;
        let w = det_vec(layout.weights_len, 0.15, 11);
        let x_all = det_vec(batch * 6 * cfg.d_model, 0.7, 22);

        let st_a = shrf_omega_new(cfg, batch);
        let st_b = shrf_omega_new(cfg, batch);
        assert!(!st_a.is_null() && !st_b.is_null());
        unsafe {
            assert!(shrf_omega_set_weights(st_a, w.as_ptr(), w.len()));
            assert!(shrf_omega_set_weights(st_b, w.as_ptr(), w.len()));

            let mut out_a = vec![0.0f32; batch * cfg.d_model];
            for t in 0..3 {
                let mut xt = vec![0.0f32; batch * cfg.d_model];
                for bi in 0..batch {
                    let src_off = (bi * 6 + t) * cfg.d_model;
                    xt[bi * cfg.d_model..(bi + 1) * cfg.d_model]
                        .copy_from_slice(&x_all[src_off..src_off + cfg.d_model]);
                }
                assert!(shrf_omega_step(
                    st_a,
                    xt.as_ptr(),
                    out_a.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null()
                ));
            }

            let mut mem = vec![0.0f32; batch * layout.mem_per_batch];
            let mut prev = vec![0.0f32; batch * layout.prev_per_batch];
            let mut conv = vec![0.0f32; batch * layout.conv_per_batch];
            let mut cnt = vec![0u64; batch];
            assert!(!conv.is_empty());
            assert!(shrf_omega_export_state_v2(
                st_a,
                mem.as_mut_ptr(),
                mem.len(),
                prev.as_mut_ptr(),
                prev.len(),
                conv.as_mut_ptr(),
                conv.len(),
                cnt.as_mut_ptr(),
                cnt.len(),
            ));
            assert!(conv.iter().any(|&v| v != 0.0));
            assert!(shrf_omega_import_state_v2(
                st_b,
                mem.as_ptr(),
                mem.len(),
                prev.as_ptr(),
                prev.len(),
                conv.as_ptr(),
                conv.len(),
                cnt.as_ptr(),
                cnt.len(),
            ));

            let mut out_b = vec![0.0f32; batch * cfg.d_model];
            for t in 3..6 {
                let mut xt = vec![0.0f32; batch * cfg.d_model];
                for bi in 0..batch {
                    let src_off = (bi * 6 + t) * cfg.d_model;
                    xt[bi * cfg.d_model..(bi + 1) * cfg.d_model]
                        .copy_from_slice(&x_all[src_off..src_off + cfg.d_model]);
                }
                assert!(shrf_omega_step(
                    st_a,
                    xt.as_ptr(),
                    out_a.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null()
                ));
                assert!(shrf_omega_step(
                    st_b,
                    xt.as_ptr(),
                    out_b.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null()
                ));
                assert_eq!(out_a, out_b);
            }

            assert!(!shrf_omega_export_state_v2(
                st_a,
                mem.as_mut_ptr(),
                mem.len() - 1,
                prev.as_mut_ptr(),
                prev.len(),
                conv.as_mut_ptr(),
                conv.len(),
                cnt.as_mut_ptr(),
                cnt.len(),
            ));
            let mut overlap = vec![0.0f32; mem.len().max(prev.len()) + 4];
            assert!(!shrf_omega_export_state_v2(
                st_a,
                overlap.as_mut_ptr(),
                mem.len(),
                overlap.as_mut_ptr(),
                prev.len(),
                conv.as_mut_ptr(),
                conv.len(),
                cnt.as_mut_ptr(),
                cnt.len(),
            ));
            let unaligned_ptr = (overlap.as_mut_ptr() as *mut u8).add(1) as *mut f32;
            assert!(!shrf_omega_export_state_v2(
                st_a,
                unaligned_ptr,
                mem.len(),
                prev.as_mut_ptr(),
                prev.len(),
                conv.as_mut_ptr(),
                conv.len(),
                cnt.as_mut_ptr(),
                cnt.len(),
            ));
            let orig_mem = (*st_b).memory.clone();
            let mut bad_conv = conv.clone();
            bad_conv[0] = f32::NAN;
            let mut zero_mem = vec![0.0f32; mem.len()];
            zero_mem[0] = 999.0;
            assert!(!shrf_omega_import_state_v2(
                st_b,
                zero_mem.as_ptr(),
                zero_mem.len(),
                prev.as_ptr(),
                prev.len(),
                bad_conv.as_ptr(),
                bad_conv.len(),
                cnt.as_ptr(),
                cnt.len(),
            ));
            assert_eq!((*st_b).memory, orig_mem);

            assert!(shrf_omega_export_state(
                st_a,
                mem.as_mut_ptr(),
                prev.as_mut_ptr(),
                cnt.as_mut_ptr(),
            ));
            assert!(shrf_omega_import_state(
                st_b,
                mem.as_ptr(),
                prev.as_ptr(),
                cnt.as_ptr(),
            ));

            shrf_omega_free(st_a);
            shrf_omega_free(st_b);
        }
    }

    #[test]
    fn omega_route_normalization_invariant_to_weight_scale() {
        let cfg = test_cfg(0);
        let layout = cfg.layout().unwrap();
        let w1 = det_vec(layout.weights_len, 0.2, 55);
        let mut w2 = w1.clone();
        for v in &mut w2[layout.route_off..layout.rbias_off] {
            *v *= 37.5;
        }
        let x = det_vec(4 * cfg.d_model, 0.5, 66);
        let mut y1 = vec![0.0f32; x.len()];
        let mut y2 = vec![0.0f32; x.len()];
        let s1 = shrf_omega_new(cfg, 1);
        let s2 = shrf_omega_new(cfg, 1);
        unsafe {
            assert!(shrf_omega_set_weights(s1, w1.as_ptr(), w1.len()));
            assert!(shrf_omega_set_weights(s2, w2.as_ptr(), w2.len()));
            assert_eq!(
                shrf_omega_prefill(
                    s1,
                    x.as_ptr(),
                    y1.as_mut_ptr(),
                    4,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                4
            );
            assert_eq!(
                shrf_omega_prefill(
                    s2,
                    x.as_ptr(),
                    y2.as_mut_ptr(),
                    4,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                4
            );
            shrf_omega_free(s1);
            shrf_omega_free(s2);
        }
        for (a, b) in y1.iter().zip(&y2) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn omega_v3_sorf_preserves_unit_norm_and_supports_semantic_only_and_dual_hash() {
        // 1. SORF orthogonality across both power-of-2 (r=8) and non-power-of-2 (r=12)
        for &r in &[4usize, 8, 12, 16, 20] {
            let ah = 2;
            let j = 6;
            let mut base = det_vec(ah * j * r, 1.0, 999 + r as u64);
            normalize_routes_inplace(&mut base, r);
            let mut eff = vec![0.0f32; base.len()];
            compute_effective_routes(&base, ah, j, r, 0xDEAD_BEEF_CAFE_1234, true, &mut eff);
            for slot in 0..(ah * j) {
                let row = &eff[slot * r..(slot + 1) * r];
                let norm = dot_f32(row, row).sqrt();
                assert!(
                    (norm - 1.0).abs() < 1e-5,
                    "SORF broke unit norm for r={r}: {norm}"
                );
            }
            // Pairwise inner products within the same table must be preserved (orthogonal transform!)
            let j0 = j / 2;
            let d_orig = dot_f32(&base[0..r], &base[r..2 * r]);
            let d_eff = dot_f32(&eff[0..r], &eff[r..2 * r]);
            assert!(
                (d_orig - d_eff).abs() < 1e-5,
                "SORF broke inner product for r={r}"
            );
            // Different tables (slot 0 vs slot j0) use independent transforms so inner product changes
            let d_cross_orig = dot_f32(&base[0..r], &base[j0 * r..(j0 + 1) * r]);
            let d_cross_eff = dot_f32(&eff[0..r], &eff[j0 * r..(j0 + 1) * r]);
            assert!((d_cross_orig - d_cross_eff).abs() > 1e-3);
        }

        // 2. Semantic-only (assoc_heads == 0) + beta_scale = 2.0
        let mut sem_only = test_cfg(1).into_v2();
        sem_only.base.assoc_heads = 0;
        sem_only.base.assoc_slots = 0;
        sem_only.base.assoc_top_k = 0;
        sem_only.beta_scale = 2.0;
        sem_only.prior_surprise = 1;
        let layout = sem_only.layout().unwrap();
        assert_eq!(layout.prev_per_batch, 0);
        let st = shrf_omega_new_v2(sem_only, 2);
        assert!(!st.is_null());
        let w = det_vec(layout.weights_len, 0.1, 77);
        let x = det_vec(2 * 4 * sem_only.base.d_model, 0.5, 88);
        let mut y = vec![0.0f32; x.len()];
        unsafe {
            assert!(shrf_omega_set_weights(st, w.as_ptr(), w.len()));
            assert_eq!(
                shrf_omega_prefill(
                    st,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    4,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                4
            );
            shrf_omega_free(st);
        }
        assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|&v| v != 0.0));

        // 3. Dual-hash randomized routing + per-batch salt changes output deterministically
        let mut v3 = test_cfg(1).into_v2();
        v3.base.write_lag = 0;
        v3.beta_scale = 2.0;
        v3.prior_surprise = 1;
        v3.randomized_routing = 1;
        v3.dual_hash_routing = 1;
        v3.route_salt = 42;
        let v3_layout = v3.layout().unwrap();
        let w3 = det_vec(v3_layout.weights_len, 0.12, 333);
        let x3 = det_vec(2 * 3 * v3.base.d_model, 0.6, 444);
        let mut y_same = vec![0.0f32; x3.len()];
        let mut y_diff = vec![0.0f32; x3.len()];
        let st3 = shrf_omega_new_v2(v3, 2);
        assert!(!st3.is_null());
        unsafe {
            assert!(shrf_omega_set_weights(st3, w3.as_ptr(), w3.len()));
            let salts_same = [12345u64, 12345u64];
            assert!(shrf_omega_set_route_salts(st3, salts_same.as_ptr(), 2));
            let mut got = [0u64; 2];
            assert!(shrf_omega_get_route_salts(st3, got.as_mut_ptr(), 2));
            assert_eq!(got, salts_same);
            assert_eq!(
                shrf_omega_prefill(
                    st3,
                    x3.as_ptr(),
                    y_same.as_mut_ptr(),
                    3,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                3
            );
            shrf_omega_reset(st3);
            let salts_diff = [12345u64, 99999u64];
            assert!(shrf_omega_set_route_salts(st3, salts_diff.as_ptr(), 2));
            assert_eq!(
                shrf_omega_prefill(
                    st3,
                    x3.as_ptr(),
                    y_diff.as_mut_ptr(),
                    3,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                3
            );
            shrf_omega_free(st3);
        }
        let stride = 3 * v3.base.d_model;
        // Batch 0 kept salt 12345 -> identical output; batch 1 changed salt -> different output
        assert_eq!(&y_same[..stride], &y_diff[..stride]);
        assert_ne!(&y_same[stride..], &y_diff[stride..]);
    }
}
