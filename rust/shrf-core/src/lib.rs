//! Native zero-dependency SHRF Rust Core: Tree-SHRF, SHRF-Omega (v1/v2/v3),
//! Quantized CPU DecoderEngine (FP32/Q8_0/Q4_0), Keyed SipHash-1-3 EpisodicStore,
//! and Native ByteLevel BPE Tokenizer.
pub mod engine;
pub mod episodic;
pub(crate) mod ffi;
pub mod json;
pub mod loader;
pub mod omega;
pub(crate) mod pool;
pub mod quant;
pub mod search;
pub mod tokenizer;

use std::alloc::{alloc, dealloc, Layout as AllocationLayout};
use std::slice;

#[no_mangle]
pub extern "C" fn shrf_abi_version() -> u32 {
    5
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Config {
    d: usize,
    trees: usize,
    depth: usize,
    r: usize,
    q: usize,
    m: usize,
    beam: usize,
    lag: usize,
    shrinkage: usize,
    context_lags: usize,
    rho: f64,
    sketch_rho: f64,
    tau: f64,
    kappa_min: f64,
    kappa_max: f64,
    gate_power: f64,
    decay: f64,
}

#[derive(Clone, Copy)]
struct Visit {
    node: usize,
    mass: f64,
    parent: usize,
}

struct Fit {
    pred: Vec<f64>,
    mean: Vec<f64>,
    variance: f64,
    n: f64,
}

#[derive(Clone, Copy)]
struct Layout {
    nodes: usize,
    leaves: usize,
    stat_width: usize,
    sketch_width: usize,
    key_width: usize,
    weights_width: usize,
    key_projection_width: usize,
    value_projection_width: usize,
    output_projection_width: usize,
    gate_width: usize,
    directions_width: usize,
    thresholds_width: usize,
    omega_width: usize,
    beta_width: usize,
    heap_width: usize,
    sketch_len: usize,
    key_history_width: usize,
    times_width: usize,
    path_width: usize,
    candidates_capacity: usize,
    p: usize,
    gram_width: usize,
    cross_width: usize,
}

pub struct State {
    c: Config,
    layout: Layout,
    weights: Vec<f64>,
    heap: Vec<f64>,
    sketch: Vec<f64>,
    previous: Vec<f64>,
    key_origin: Vec<f64>,
    value_origin: Vec<f64>,
    feature_origin: Vec<f64>,
    origin_set: bool,
    key_history: Vec<f64>,
    count: u64,
    times: Vec<u64>,
    scratch: Scratch,
}

// This is a total allocation budget, including scratch and Vec<Fit> internals.
// Dimension checks alone are insufficient: even a shallow tree can request huge matrices.
const MAX_STATE_BYTES: usize = 512 * 1024 * 1024;

fn account_allocation(total: &mut usize, len: usize, element_size: usize) -> Option<()> {
    *total = total.checked_add(len.checked_mul(element_size)?)?;
    Some(())
}

fn zeroed<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(len).ok()?;
    result.resize(len, value);
    Some(result)
}

fn reserved<T>(capacity: usize) -> Option<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(capacity).ok()?;
    Some(result)
}

impl Config {
    fn layout(self) -> Option<Layout> {
        if self.d == 0
            || self.trees == 0
            || self.r == 0
            || self.q == 0
            || self.beam == 0
            || self.depth > 20
            || self.lag > 1
            || self.context_lags > 16
            || !(1.0..=16.0).contains(&self.gate_power)
            || !(self.decay > 0. && self.decay <= 1.)
            || ![
                self.rho,
                self.sketch_rho,
                self.tau,
                self.kappa_min,
                self.kappa_max,
            ]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0)
            || self.kappa_min > self.kappa_max
        {
            return None;
        }

        let nodes = 1usize.checked_shl(u32::try_from(self.depth.checked_add(1)?).ok()?)?;
        let leaves = 1usize.checked_shl(u32::try_from(self.depth).ok()?)?;
        let stat_width = 2usize
            .checked_add(self.r)?
            .checked_add(self.q)?
            .checked_add(self.r.checked_mul(self.r)?)?
            .checked_add(self.r.checked_mul(self.q)?)?;
        let sketch_row = 1usize
            .checked_add(self.r)?
            .checked_add(self.m)?
            .checked_add(self.q)?;
        let sketch_width = self.m.checked_mul(sketch_row)?;

        let key_width = self.trees.checked_mul(self.r)?;
        let beta_width = self.trees.checked_mul(self.m)?;
        let tree_leaves = self.trees.checked_mul(leaves)?;
        let key_projection_width = key_width.checked_mul(self.d)?;
        let value_projection_width = self.q.checked_mul(self.d)?;
        let output_projection_width = self.d.checked_mul(self.q)?;
        let gate_width = self.d.checked_add(1)?;
        let directions_width = tree_leaves.checked_mul(self.r)?;
        let thresholds_width = tree_leaves;
        let omega_width = key_width.checked_mul(self.m)?;
        let mix_width = self.trees.checked_mul(self.context_lags)?;
        let weights_width = key_projection_width
            .checked_add(value_projection_width)?
            .checked_add(output_projection_width)?
            .checked_add(gate_width)?
            .checked_add(directions_width)?
            .checked_add(thresholds_width)?
            .checked_add(omega_width)?
            .checked_add(beta_width)?
            .checked_add(mix_width)?;
        let heap_width = self.trees.checked_mul(nodes)?.checked_mul(stat_width)?;
        let sketch_len = tree_leaves.checked_mul(sketch_width)?;
        let key_history_width = key_width.checked_mul(self.context_lags)?;
        let times_width = if self.decay < 1. {
            self.trees.checked_mul(nodes)?
        } else {
            0
        };

        let mut path_width = 0usize;
        for depth in 0..=self.depth {
            let width = 1usize.checked_shl(u32::try_from(depth).ok()?)?;
            path_width = path_width.checked_add(width.min(self.beam))?;
        }
        let candidates_capacity = 2usize.checked_mul(self.beam.min(leaves))?;
        let p = self.r.checked_add(self.m)?;
        let gram_width = p.checked_mul(p)?;
        let cross_width = p.checked_mul(self.q)?;

        let mut bytes = std::mem::size_of::<State>();
        let f64_size = std::mem::size_of::<f64>();
        for len in [
            weights_width,
            heap_width,
            sketch_len,
            key_width,  // previous
            key_width,  // key_origin
            self.q,     // value_origin
            beta_width, // feature_origin
            key_history_width,
            key_width,              // raw
            key_width,              // keys
            self.r.checked_mul(2)?, // query_key + write_key
            self.q,                 // value
            self.q,                 // avg
            self.q.checked_mul(2)?, // leaf_fit pred + mean
            gram_width,
            cross_width.checked_mul(2)?, // cross + coef
            p,                           // mean_key
            self.m.checked_mul(2)?,      // read_phi + write_phi
            stat_width,                  // affine capacity
            sketch_width,                // nonlinear capacity
            path_width.checked_mul(self.q)?.checked_mul(2)?, // fits pred + mean
        ] {
            account_allocation(&mut bytes, len, f64_size)?;
        }
        account_allocation(&mut bytes, times_width, std::mem::size_of::<u64>())?;
        account_allocation(&mut bytes, path_width, std::mem::size_of::<Fit>())?;
        account_allocation(
            &mut bytes,
            path_width
                .checked_mul(2)?
                .checked_add(candidates_capacity)?,
            std::mem::size_of::<Visit>(),
        )?;
        if bytes > MAX_STATE_BYTES {
            return None;
        }

        Some(Layout {
            nodes,
            leaves,
            stat_width,
            sketch_width,
            key_width,
            weights_width,
            key_projection_width,
            value_projection_width,
            output_projection_width,
            gate_width,
            directions_width,
            thresholds_width,
            omega_width,
            beta_width,
            heap_width,
            sketch_len,
            key_history_width,
            times_width,
            path_width,
            candidates_capacity,
            p,
            gram_width,
            cross_width,
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Independent accumulators let LLVM vectorize the wide projection dot products.
    let (mut left, mut right) = (a.chunks_exact(8), b.chunks_exact(8));
    let mut sums = [0.; 8];
    for (u, v) in left.by_ref().zip(right.by_ref()) {
        for i in 0..8 {
            sums[i] += u[i] * v[i];
        }
    }
    sums.iter().sum::<f64>()
        + left
            .remainder()
            .iter()
            .zip(right.remainder())
            .map(|(x, y)| x * y)
            .sum::<f64>()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn route(
    c: Config,
    key: &[f64],
    dirs: &[f64],
    theta: &[f64],
    path: &mut Vec<Visit>,
    candidates: &mut Vec<Visit>,
) {
    path.clear();
    path.push(Visit {
        node: 1,
        mass: 1.,
        parent: 0,
    });
    let (mut start, mut end) = (0, 1);
    for _ in 0..c.depth {
        candidates.clear();
        for (offset, visit) in path[start..end].iter().enumerate() {
            let parent = start + offset;
            let direction = &dirs[visit.node * c.r..(visit.node + 1) * c.r];
            let right = sigmoid((dot(key, direction) - theta[visit.node]) / c.tau);
            candidates.push(Visit {
                node: 2 * visit.node,
                mass: visit.mass * (1. - right),
                parent,
            });
            candidates.push(Visit {
                node: 2 * visit.node + 1,
                mass: visit.mass * right,
                parent,
            });
        }
        candidates.sort_unstable_by(|a, b| {
            b.mass
                .total_cmp(&a.mass)
                .then(a.parent.cmp(&b.parent))
                .then(a.node.cmp(&b.node))
        });
        path.extend_from_slice(&candidates[..c.beam.min(candidates.len())]);
        start = end;
        end = path.len();
    }
}

// Factor in place. Failed pivots return before sqrt or division.
fn solve_spd(a: &mut [f64], rhs: &mut [f64], p: usize, q: usize) -> bool {
    for i in 0..p {
        for j in 0..=i {
            let mut value = a[i * p + j];
            for k in 0..j {
                value -= a[i * p + k] * a[j * p + k];
            }
            if i == j && (!value.is_finite() || value <= 0.) {
                return false;
            }
            a[i * p + j] = if i == j {
                value.sqrt()
            } else {
                value / a[j * p + j]
            };
        }
        for j in 0..i {
            let value = a[i * p + j];
            for col in 0..q {
                rhs[i * q + col] -= value * rhs[j * q + col];
            }
        }
        for col in 0..q {
            rhs[i * q + col] /= a[i * p + i];
        }
    }
    for i in (0..p).rev() {
        for j in i + 1..p {
            let value = a[j * p + i];
            for col in 0..q {
                rhs[i * q + col] -= value * rhs[j * q + col];
            }
        }
        for col in 0..q {
            rhs[i * q + col] /= a[i * p + i];
        }
    }
    rhs.iter().all(|value| value.is_finite())
}

struct FitWork {
    c: Config,
    gram: Vec<f64>,
    cross: Vec<f64>,
    coef: Vec<f64>,
    mean_key: Vec<f64>,
}

impl Fit {
    fn new(q: usize) -> Option<Self> {
        Some(Self {
            pred: zeroed(q, 0.)?,
            mean: zeroed(q, 0.)?,
            variance: 0.,
            n: 0.,
        })
    }
}

impl FitWork {
    fn new(c: Config, layout: Layout) -> Option<Self> {
        Some(Self {
            c,
            gram: zeroed(layout.gram_width, 0.)?,
            cross: zeroed(layout.cross_width, 0.)?,
            coef: zeroed(layout.cross_width, 0.)?,
            mean_key: zeroed(layout.p, 0.)?,
        })
    }

    fn predict(
        &mut self,
        s: &[f64],
        scale: f64,
        key: &[f64],
        extra: &[f64],
        phi: &[f64],
        out: &mut Fit,
    ) {
        let c = self.c;
        let (r, q, m) = (c.r, c.q, phi.len());
        let n = s[0] * scale;
        let safe_n = n.max(1e-8);
        out.n = n;
        out.variance = 0.;
        let p = r + m;
        let b = &s[1 + r..1 + r + q];
        let g = &s[1 + r + q..1 + r + q + r * r];
        let u = &s[1 + r + q + r * r..s.len() - 1];
        let means_k = &mut self.mean_key[..p];
        for (mean, sum) in means_k
            .iter_mut()
            .zip(s[1..1 + r].iter().chain(&extra[..m]))
        {
            *mean = sum * scale / safe_n;
        }
        for (mean, sum) in out.mean.iter_mut().zip(b) {
            *mean = sum * scale / safe_n;
        }
        out.pred.copy_from_slice(&out.mean);
        let mut rss = (s[s.len() - 1] * scale - dot(b, &out.mean) * scale).max(0.);
        out.variance = rss / (safe_n * q as f64);
        let regularizer = |i| if i < r { c.rho } else { c.sketch_rho };
        let gram = &mut self.gram[..p * p];
        let cross = &mut self.cross[..p * q];
        let coef = &mut self.coef[..p * q];
        for i in 0..p {
            // PyTorch centers with sum * mean (not n * mean^2); these differ
            // precisely when n is below the safe denominator threshold.
            let sum_i = if i < r { s[1 + i] } else { extra[i - r] } * scale;
            for j in 0..p {
                let moment = match (i < r, j < r) {
                    (true, true) => g[i * r + j],
                    (true, false) => extra[m + i * m + j - r],
                    (false, true) => extra[m + j * m + i - r],
                    (false, false) => extra[m + r * m + (i - r) * m + j - r],
                };
                gram[i * p + j] = moment * scale - sum_i * means_k[j];
            }
            for j in 0..q {
                let moment = if i < r {
                    u[i * q + j]
                } else {
                    extra[m + r * m + m * m + (i - r) * q + j]
                };
                cross[i * q + j] = moment * scale - sum_i * out.mean[j];
            }
        }
        // Symmetrize centered_gram = 0.5 * (G + G^T) before adding ridge diagonal (matches shrf/stats.py).
        for i in 0..p {
            for j in (i + 1)..p {
                let sym = 0.5 * (gram[i * p + j] + gram[j * p + i]);
                gram[i * p + j] = sym;
                gram[j * p + i] = sym;
            }
            gram[i * p + i] += regularizer(i);
        }
        coef.copy_from_slice(cross);
        if !solve_spd(gram, coef, p, q) {
            if n <= 1e-8 {
                out.pred.fill(0.);
            }
            return; // Intercept-only prediction, with variance from the centered values.
        }
        let mut penalty = 0.;
        for (i, query) in key.iter().chain(phi).enumerate() {
            for j in 0..q {
                let slope = coef[i * q + j];
                out.pred[j] += (query - means_k[i]) * slope;
                penalty += regularizer(i) * slope * slope;
            }
        }
        rss = (rss - dot(cross, coef) - penalty).max(0.);
        if out.pred.iter().all(|value| value.is_finite()) && rss.is_finite() {
            out.variance = rss / (safe_n * q as f64);
        } else {
            out.pred.copy_from_slice(&out.mean);
        }
        // stats.fit masks only predictions: means and variance still drive
        // hierarchical shrinkage even for an empty or nearly empty node.
        if n <= 1e-8 {
            out.pred.fill(0.);
        }
    }
}

fn affine_row(key: &[f64], value: &[f64], row: &mut Vec<f64>) {
    row.clear();
    row.push(1.);
    row.extend_from_slice(key);
    row.extend_from_slice(value);
    for a in key {
        row.extend(key.iter().map(|b| a * b));
    }
    for a in key {
        row.extend(value.iter().map(|b| a * b));
    }
    row.push(dot(value, value));
}

fn features(key: &[f64], omega: &[f64], beta: &[f64], phi: &mut [f64]) {
    if phi.is_empty() {
        return;
    }
    let m = phi.len();
    let norm = (2. / m as f64).sqrt();
    for (j, feature) in phi.iter_mut().enumerate() {
        let angle = beta[j]
            + key
                .iter()
                .enumerate()
                .map(|(i, x)| x * omega[i * m + j])
                .sum::<f64>();
        *feature = norm * angle.cos();
    }
}

fn extra_row(key: &[f64], phi: &[f64], value: &[f64], row: &mut Vec<f64>) {
    row.clear();
    row.extend_from_slice(phi);
    for a in key {
        row.extend(phi.iter().map(|b| a * b));
    }
    for a in phi {
        row.extend(phi.iter().map(|b| a * b));
    }
    for a in phi {
        row.extend(value.iter().map(|b| a * b));
    }
}

struct Scratch {
    raw: Vec<f64>,
    keys: Vec<f64>,
    query_key: Vec<f64>,
    write_key: Vec<f64>,
    value: Vec<f64>,
    avg: Vec<f64>,
    read: Vec<Visit>,
    write: Vec<Visit>,
    candidates: Vec<Visit>,
    fits: Vec<Fit>,
    leaf_fit: Fit,
    fit: FitWork,
    read_phi: Vec<f64>,
    write_phi: Vec<f64>,
    affine: Vec<f64>,
    nonlinear: Vec<f64>,
}

impl Scratch {
    fn new(c: Config, layout: Layout) -> Option<Self> {
        let mut fits = reserved(layout.path_width)?;
        for _ in 0..layout.path_width {
            fits.push(Fit::new(c.q)?);
        }
        Some(Self {
            raw: zeroed(layout.key_width, 0.)?,
            keys: zeroed(layout.key_width, 0.)?,
            query_key: zeroed(c.r, 0.)?,
            write_key: zeroed(c.r, 0.)?,
            value: zeroed(c.q, 0.)?,
            avg: zeroed(c.q, 0.)?,
            read: reserved(layout.path_width)?,
            write: reserved(layout.path_width)?,
            candidates: reserved(layout.candidates_capacity)?,
            fits,
            leaf_fit: Fit::new(c.q)?,
            fit: FitWork::new(c, layout)?,
            read_phi: zeroed(c.m, 0.)?,
            write_phi: zeroed(c.m, 0.)?,
            affine: reserved(layout.stat_width)?,
            nonlinear: reserved(layout.sketch_width)?,
        })
    }
}

fn discount(decay: f64, elapsed: u64) -> f64 {
    if elapsed == 0 {
        1.
    } else {
        decay.powf(elapsed as f64)
    }
}

impl State {
    fn new(c: Config) -> Option<Self> {
        let layout = c.layout()?;
        Some(Self {
            c,
            layout,
            weights: zeroed(layout.weights_width, 0.0)?,
            heap: zeroed(layout.heap_width, 0.0)?,
            sketch: zeroed(layout.sketch_len, 0.0)?,
            previous: zeroed(layout.key_width, 0.0)?,
            key_origin: zeroed(layout.key_width, 0.0)?,
            value_origin: zeroed(c.q, 0.0)?,
            feature_origin: zeroed(layout.beta_width, 0.0)?,
            origin_set: false,
            key_history: zeroed(layout.key_history_width, 0.0)?,
            count: 0,
            times: zeroed(layout.times_width, 0)?,
            scratch: Scratch::new(c, layout)?,
        })
    }

    fn step(&mut self, x: &[f64], output: &mut [f64], write_weight: f64) -> bool {
        let c = self.c;
        let layout = self.layout;
        if !(0.0..=1.0).contains(&write_weight) || self.count == u64::MAX {
            return false;
        }
        let w = &mut self.scratch;
        let (wk, rest) = self.weights.split_at(layout.key_projection_width);
        let (wv, rest) = rest.split_at(layout.value_projection_width);
        let (wo, rest) = rest.split_at(layout.output_projection_width);
        let (wg, rest) = rest.split_at(layout.gate_width);
        let (dirs, rest) = rest.split_at(layout.directions_width);
        let (theta, rest) = rest.split_at(layout.thresholds_width);
        let (omega, rest) = rest.split_at(layout.omega_width);
        let (beta, mix) = rest.split_at(layout.beta_width);
        let logit = dot(&wg[..c.d], x) + wg[c.d];
        if !logit.is_finite() {
            return false;
        }
        let er = layout.key_width;
        let cap = (f64::MAX / (c.q as f64 * 2f64.powi(66))).sqrt();
        for (j, row) in wk.chunks_exact(c.d).enumerate() {
            let raw = dot(row, x);
            if !raw.is_finite() || raw.abs() > cap {
                return false;
            }
            w.raw[j] = raw;
            let e = j / c.r;
            let mut key = raw;
            for lag in 1..=c.context_lags {
                key += self.key_history[(c.context_lags - lag) * er + j]
                    * mix[e * c.context_lags + lag - 1];
            }
            if !key.is_finite() {
                return false;
            }
            w.keys[j] = key.tanh();
        }
        for (dst, row) in w.value.iter_mut().zip(wv.chunks_exact(c.d)) {
            *dst = dot(row, x);
            if !dst.is_finite() || dst.abs() > cap {
                return false;
            }
        }
        let raw_gate = sigmoid(logit).powf(c.gate_power) * write_weight;
        let gate = if c.lag == 1 && self.count == 0 {
            0.
        } else {
            raw_gate
        };
        let empty_heap = self.heap[layout.stat_width] == 0.0;
        let needs_origin = if !self.origin_set {
            true
        } else if c.lag == 1 {
            let zero_origin = self.key_origin.iter().all(|&v| v == 0.0)
                && self.value_origin.iter().all(|&v| v == 0.0);
            self.count == 0 || (empty_heap && zero_origin)
        } else {
            self.count == 0 || empty_heap
        };
        if needs_origin && raw_gate > 0.0 {
            self.key_origin.copy_from_slice(&w.keys);
            self.value_origin.copy_from_slice(&w.value);
            if c.m > 0 {
                for e in 0..c.trees {
                    let k = &w.keys[e * c.r..(e + 1) * c.r];
                    let om = &omega[e * c.r * c.m..(e + 1) * c.r * c.m];
                    let phase = &beta[e * c.m..(e + 1) * c.m];
                    features(
                        k,
                        om,
                        phase,
                        &mut self.feature_origin[e * c.m..(e + 1) * c.m],
                    );
                }
            }
            self.origin_set = true;
        }
        if self.origin_set {
            for (value, origin) in w.value.iter_mut().zip(&self.value_origin) {
                *value -= origin;
            }
        }
        let write_keys = if c.lag == 1 { &self.previous } else { &w.keys };
        w.avg.fill(0.);
        for e in 0..c.trees {
            let k = &w.keys[e * c.r..(e + 1) * c.r];
            let kw = &write_keys[e * c.r..(e + 1) * c.r];
            let ko = &self.key_origin[e * c.r..(e + 1) * c.r];
            let fo = &self.feature_origin[e * c.m..(e + 1) * c.m];
            if self.origin_set {
                for ((dst, &val), &orig) in w.query_key.iter_mut().zip(k).zip(ko) {
                    *dst = val - orig;
                }
                for ((dst, &val), &orig) in w.write_key.iter_mut().zip(kw).zip(ko) {
                    *dst = val - orig;
                }
            } else {
                w.query_key.copy_from_slice(k);
                w.write_key.copy_from_slice(kw);
            }
            let edges = &dirs[e * layout.leaves * c.r..(e + 1) * layout.leaves * c.r];
            let thresholds = &theta[e * layout.leaves..(e + 1) * layout.leaves];
            let om = &omega[e * c.r * c.m..(e + 1) * c.r * c.m];
            let phase = &beta[e * c.m..(e + 1) * c.m];
            features(k, om, phase, &mut w.read_phi);
            if self.origin_set && c.m > 0 {
                for (p, &orig) in w.read_phi.iter_mut().zip(fo) {
                    *p -= orig;
                }
            }
            route(c, k, edges, thresholds, &mut w.read, &mut w.candidates);
            for (vi, visit) in w.read.iter().enumerate() {
                let node = e * layout.nodes + visit.node;
                let i = node * layout.stat_width;
                let stats = &self.heap[i..i + layout.stat_width];
                let factor = if c.decay == 1. {
                    1.
                } else {
                    discount(c.decay, self.count - self.times[node])
                };
                let (prior, current) = w.fits.split_at_mut(vi);
                let fit = &mut current[0];
                w.fit.predict(stats, factor, &w.query_key, &[], &[], fit);
                if visit.node >= layout.leaves && c.m > 0 {
                    let i = (e * layout.leaves + visit.node - layout.leaves) * layout.sketch_width;
                    let extra = &self.sketch[i..i + layout.sketch_width];
                    w.fit.predict(
                        stats,
                        factor,
                        &w.query_key,
                        extra,
                        &w.read_phi,
                        &mut w.leaf_fit,
                    );
                    fit.pred.copy_from_slice(&w.leaf_fit.pred);
                }
                if vi == 0 {
                    for (a, p) in w.avg.iter_mut().zip(&fit.pred) {
                        *a += *p;
                    }
                    if self.origin_set && fit.n > 1e-8 {
                        for (a, origin) in w.avg.iter_mut().zip(&self.value_origin) {
                            *a += origin;
                        }
                    }
                } else {
                    let parent = &prior[visit.parent];
                    let between = fit
                        .mean
                        .iter()
                        .zip(&parent.mean)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        / c.q as f64
                        + 0.001 * parent.variance
                        + 1e-5;
                    let lam = if fit.n <= 1e-8 {
                        0.
                    } else if c.shrinkage == 0 {
                        1.
                    } else {
                        let kappa =
                            (fit.variance / between.max(1e-8)).clamp(c.kappa_min, c.kappa_max);
                        fit.n / (fit.n + kappa)
                    };
                    for ((a, p), prev) in w.avg.iter_mut().zip(&mut fit.pred).zip(&parent.pred) {
                        let correction = lam * (*p - prev);
                        *p = prev + correction;
                        *a += visit.mass * correction;
                    }
                }
            }
            if gate > 0. {
                affine_row(&w.write_key, &w.value, &mut w.affine);
                features(kw, om, phase, &mut w.write_phi);
                if self.origin_set && c.m > 0 {
                    for (p, &orig) in w.write_phi.iter_mut().zip(fo) {
                        *p -= orig;
                    }
                }
                extra_row(&w.write_key, &w.write_phi, &w.value, &mut w.nonlinear);
                if c.lag == 1 {
                    route(c, kw, edges, thresholds, &mut w.write, &mut w.candidates);
                }
                let route = if c.lag == 1 { &w.write } else { &w.read };
                for visit in route {
                    let influence = gate * visit.mass;
                    let node = e * layout.nodes + visit.node;
                    let mut factor = 1.;
                    if c.decay < 1. {
                        factor = discount(c.decay, self.count + 1 - self.times[node]);
                        self.times[node] = self.count + 1;
                    }
                    let i = node * layout.stat_width;
                    update(
                        &mut self.heap[i..i + layout.stat_width],
                        &w.affine,
                        factor,
                        influence,
                    );
                    if visit.node >= layout.leaves && c.m > 0 {
                        let i =
                            (e * layout.leaves + visit.node - layout.leaves) * layout.sketch_width;
                        update(
                            &mut self.sketch[i..i + layout.sketch_width],
                            &w.nonlinear,
                            factor,
                            influence,
                        );
                    }
                }
            }
        }
        for (dst, row) in output.iter_mut().zip(wo.chunks_exact(c.q)) {
            *dst = dot(row, &w.avg) / c.trees as f64;
        }
        self.previous.copy_from_slice(&w.keys);
        if c.context_lags != 0 {
            self.key_history.copy_within(er.., 0);
            self.key_history[(c.context_lags - 1) * er..].copy_from_slice(&w.raw);
        }
        self.count += 1;
        true
    }
}

fn update(target: &mut [f64], row: &[f64], decay: f64, weight: f64) {
    for (slot, value) in target.iter_mut().zip(row) {
        *slot = *slot * decay + weight * value;
    }
}

/// Allocates a decoder, returning null for invalid configurations, excessive
/// resource requests (512 MiB total), arithmetic overflow, or allocation failure.
/// On success, the returned pointer must be released exactly once by `shrf_free`.
#[no_mangle]
pub extern "C" fn shrf_new(c: Config) -> *mut State {
    ffi::ffi_guard!(std::ptr::null_mut(), {
        let Some(state) = State::new(c) else {
            return std::ptr::null_mut();
        };
        // Stable Rust has no fallible Box constructor. Allocate the final State
        // explicitly so every constructor allocation can report failure as null.
        let memory = unsafe { alloc(AllocationLayout::new::<State>()).cast::<State>() };
        if memory.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            memory.write(state);
        }
        memory
    })
}

type ByteRange = (usize, usize);

fn buffer_range<T>(pointer: *const T, len: usize) -> Option<ByteRange> {
    let bytes = len.checked_mul(std::mem::size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    let start = pointer as usize;
    Some((start, start.checked_add(bytes)?))
}

fn overlaps(a: ByteRange, b: ByteRange) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn separate_objects<T, U>(a: *const T, a_len: usize, b: *const U, b_len: usize) -> bool {
    match (buffer_range(a, a_len), buffer_range(b, b_len)) {
        (Some(a), Some(b)) => !overlaps(a, b),
        _ => false,
    }
}

/// # Safety
/// `state` must be a live handle from `shrf_new`, exclusively borrowed for this
/// call (no concurrent FFI calls or aliases into it or its allocations). `weights`
/// must point to `len` readable contiguous `f64` values and be disjoint from the
/// destination weights. Overlap with the State object or destination is rejected.
#[no_mangle]
pub unsafe extern "C" fn shrf_set_weights(
    state: *mut State,
    weights: *const f64,
    len: usize,
) -> bool {
    ffi::ffi_guard!(false, {
        if state.is_null() || !state.is_aligned() || weights.is_null() || !weights.is_aligned() {
            return false;
        }
        let Some(source_range) = buffer_range(weights, len) else {
            return false;
        };
        let Some(state_range) = buffer_range(state, 1) else {
            return false;
        };
        if overlaps(source_range, state_range) {
            return false;
        }
        let s = &mut *state;
        if len != s.weights.len() || s.count != 0 {
            return false;
        }
        let Some(destination_range) = buffer_range(s.weights.as_ptr(), len) else {
            return false;
        };
        if overlaps(source_range, destination_range) {
            return false;
        }
        let weights = slice::from_raw_parts(weights, len);
        if !weights.iter().all(|w| w.abs() <= 1e100) {
            return false;
        }
        s.weights.copy_from_slice(weights);
        true
    })
}

/// # Safety
/// `state` must be a live handle from `shrf_new`, exclusively borrowed for this
/// call (no concurrent FFI calls or aliases into it or its allocations). `x` and
/// `out` must be valid, disjoint `d`-element read/write buffers; overlap with each
/// other or the State object is rejected. Aliasing state-owned allocations remains
/// forbidden by this contract and cannot generally be detected through the C ABI.
#[no_mangle]
pub unsafe extern "C" fn shrf_step(
    state: *mut State,
    x: *const f64,
    out: *mut f64,
    weight: f64,
) -> bool {
    ffi::ffi_guard!(false, {
        if state.is_null()
            || !state.is_aligned()
            || x.is_null()
            || out.is_null()
            || !x.is_aligned()
            || !out.is_aligned()
        {
            return false;
        }
        let d = (*state).c.d;
        if !separate_objects(x, d, out, d)
            || !separate_objects(x, d, state, 1)
            || !separate_objects(out, d, state, 1)
        {
            return false;
        }
        let s = &mut *state;
        s.step(
            slice::from_raw_parts(x, d),
            slice::from_raw_parts_mut(out, d),
            weight,
        )
    })
}

/// # Safety
/// `state` must be a live handle from `shrf_new`, exclusively borrowed for this
/// call (no concurrent FFI calls or aliases into it or its allocations). `x` must
/// be readable and `out` writable for `len*d` elements, and they must be disjoint.
/// `weight` is null for unit weights or points to `len` readable `f64` values and
/// must not overlap `out`. Checked overlap with each other or the State object is
/// rejected; aliasing state-owned allocations remains forbidden by this contract.
#[no_mangle]
pub unsafe extern "C" fn shrf_decode(
    state: *mut State,
    x: *const f64,
    out: *mut f64,
    len: usize,
    weight: *const f64,
) -> usize {
    ffi::ffi_guard!(0, {
        if len == 0
            || state.is_null()
            || !state.is_aligned()
            || x.is_null()
            || out.is_null()
            || !x.is_aligned()
            || !out.is_aligned()
            || (!weight.is_null() && !weight.is_aligned())
        {
            return 0;
        }
        let d = (*state).c.d;
        let Some(items) = len.checked_mul(d) else {
            return 0;
        };
        if !separate_objects(x, items, out, items)
            || !separate_objects(x, items, state, 1)
            || !separate_objects(out, items, state, 1)
        {
            return 0;
        }
        if !weight.is_null()
            && (buffer_range(weight, len).is_none()
                || !separate_objects(weight, len, out, items)
                || !separate_objects(weight, len, state, 1))
        {
            return 0;
        }
        let s = &mut *state;
        let input = slice::from_raw_parts(x, items);
        let output = slice::from_raw_parts_mut(out, items);
        let weights = if weight.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(weight, len))
        };
        if !input.iter().all(|x| x.is_finite())
            || weights.is_some_and(|w| !w.iter().all(|x| (0. ..=1.).contains(x)))
        {
            return 0;
        }
        for (i, (row, dst)) in input
            .chunks_exact(d)
            .zip(output.chunks_exact_mut(d))
            .enumerate()
        {
            if !s.step(row, dst, weights.map_or(1.0, |w| w[i])) {
                return i;
            }
        }
        len
    })
}

/// # Safety
/// `state` must be null or a live handle from `shrf_new`, exclusively borrowed for
/// this call with no concurrent access or aliases into it or its allocations.
#[no_mangle]
pub unsafe extern "C" fn shrf_reset(state: *mut State) {
    ffi::ffi_guard!((), {
        if state.is_null() || !state.is_aligned() {
            return;
        }
        let s = &mut *state;
        s.heap.fill(0.0);
        s.sketch.fill(0.0);
        s.previous.fill(0.0);
        s.key_origin.fill(0.0);
        s.value_origin.fill(0.0);
        s.feature_origin.fill(0.0);
        s.origin_set = false;
        s.key_history.fill(0.0);
        s.times.fill(0);
        s.count = 0;
    })
}

/// # Safety
/// `state` must be null or a live pointer returned exactly once by `shrf_new`.
/// It must be exclusively owned, must not have been freed, and must never be used
/// again after this call. No aliases into the State or its allocations may survive.
#[no_mangle]
pub unsafe extern "C" fn shrf_free(state: *mut State) {
    ffi::ffi_guard!((), {
        if !state.is_null() && state.is_aligned() {
            state.drop_in_place();
            dealloc(state.cast::<u8>(), AllocationLayout::new::<State>());
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static TRACK: Cell<Option<usize>> = const { Cell::new(None) };
        static FAIL_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    }
    struct TestAllocator;
    #[global_allocator]
    static ALLOCATOR: TestAllocator = TestAllocator;
    unsafe impl GlobalAlloc for TestAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if FAIL_ALLOCATIONS.try_with(Cell::get).unwrap_or(false) {
                return std::ptr::null_mut();
            }
            let _ = TRACK.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
                }
            });
            System.alloc(layout)
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let _ = TRACK.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
                }
            });
            System.dealloc(ptr, layout)
        }
    }

    #[test]
    fn cholesky_solves_two_right_hand_sides() {
        let mut x = [6., 4., 5., 2.];
        assert!(solve_spd(&mut [4., 2., 2., 3.], &mut x, 2, 2));
        for (actual, expected) in x.iter().zip([1., 1., 1., 0.]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn cholesky_rejects_indefinite_nonfinite_and_singular_inputs() {
        for diagonal in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(!solve_spd(&mut [diagonal], &mut [1.], 1, 1));
        }
    }

    #[test]
    fn invalid_gram_uses_intercept_only() {
        let c = test_config();
        let mut fit = Fit::new(c.q).unwrap();
        FitWork::new(c, c.layout().unwrap()).unwrap().predict(
            &[1., 1., 2., 0., 2., 4.],
            1.,
            &[0.],
            &[],
            &[],
            &mut fit,
        );
        assert_eq!(fit.pred, [2.]);
        assert_eq!(fit.variance, 0.);
    }

    #[test]
    fn tiny_count_masks_only_prediction_and_preserves_fit_for_shrinkage() {
        let c = test_config();
        // The unmasked ridge prediction would be finite and nonzero. Small-n
        // centering must use a*mu, not n*mu^2, exactly as stats.fit does.
        let stats = [1e-12, 0., 2e-8, 1., 1., 1.];
        let mut fit = Fit::new(c.q).unwrap();
        FitWork::new(c, c.layout().unwrap()).unwrap().predict(
            &stats,
            1.,
            &[1.],
            &[],
            &[],
            &mut fit,
        );
        let coefficient = 1. / 1.1;
        let expected_rss = (1. - 4e-8 - coefficient - c.rho * coefficient * coefficient).max(0.);
        assert_eq!(fit.n, 1e-12);
        assert_eq!(fit.pred, [0.]);
        assert_eq!(fit.mean, [2.]);
        assert!(
            (fit.variance - expected_rss / 1e-8).abs() < 1e-6,
            "variance {}, expected {}",
            fit.variance,
            expected_rss / 1e-8
        );
        assert!(fit.variance > 0.);
    }

    #[test]
    fn tiny_count_keeps_fallback_mean_and_variance() {
        let c = test_config();
        let stats = [1e-12, 0., 2e-8, -1., 0., 1.];
        let mut fit = Fit::new(c.q).unwrap();
        FitWork::new(c, c.layout().unwrap()).unwrap().predict(
            &stats,
            1.,
            &[1.],
            &[],
            &[],
            &mut fit,
        );
        assert_eq!(fit.n, 1e-12);
        assert_eq!(fit.pred, [0.]);
        assert_eq!(fit.mean, [2.]);
        assert!((fit.variance - (1. - 4e-8) / 1e-8).abs() < 1e-6);
    }

    #[test]
    fn ffi_rejects_null_and_overflowing_inputs() {
        let state = shrf_new(test_config());
        let x = [0.];
        let mut out = [0.];
        unsafe {
            use std::ptr::{null, null_mut};
            assert!(!shrf_set_weights(null_mut(), x.as_ptr(), 1));
            assert!(!shrf_set_weights(state, null(), 1));
            assert!(!shrf_step(state, null(), out.as_mut_ptr(), 1.));
            assert!(!shrf_step(null_mut(), x.as_ptr(), out.as_mut_ptr(), 1.));
            assert_eq!(shrf_decode(state, x.as_ptr(), null_mut(), 1, null()), 0);
            assert_eq!(
                shrf_decode(state, x.as_ptr(), out.as_mut_ptr(), usize::MAX, null()),
                0
            );
            shrf_reset(null_mut());
            shrf_free(state);
        }
    }

    #[test]
    fn attacker_configs_return_null_without_overflow_or_huge_allocation() {
        for config in [
            Config {
                d: usize::MAX,
                ..test_config()
            },
            Config {
                trees: usize::MAX,
                ..test_config()
            },
            Config {
                depth: usize::MAX,
                ..test_config()
            },
            Config {
                r: usize::MAX,
                ..test_config()
            },
            Config {
                q: usize::MAX,
                ..test_config()
            },
            Config {
                m: usize::MAX,
                ..test_config()
            },
            Config {
                d: 1usize << 40,
                ..test_config()
            },
        ] {
            assert!(shrf_new(config).is_null());
        }
    }

    #[test]
    fn constructor_reports_allocation_failure_as_null() {
        FAIL_ALLOCATIONS.with(|fail| fail.set(true));
        let state = shrf_new(test_config());
        FAIL_ALLOCATIONS.with(|fail| fail.set(false));
        assert!(state.is_null());
    }

    #[test]
    fn ffi_rejects_overlapping_buffers_before_creating_slices() {
        let state = shrf_new(test_config());
        assert!(!state.is_null());
        let mut buffer = [0.; 2];
        let weights = unsafe { (*state).weights.as_ptr() };
        let weights_len = unsafe { (*state).weights.len() };
        unsafe {
            assert!(!shrf_set_weights(state, weights, weights_len));
            assert!(!shrf_step(state, buffer.as_ptr(), buffer.as_mut_ptr(), 1.));
            assert_eq!(
                shrf_decode(
                    state,
                    buffer.as_ptr(),
                    buffer.as_mut_ptr(),
                    1,
                    std::ptr::null()
                ),
                0
            );
            assert_eq!(
                shrf_decode(
                    state,
                    buffer.as_ptr(),
                    buffer.as_mut_ptr().add(1),
                    1,
                    buffer.as_ptr().add(1),
                ),
                0
            );
            assert!(!shrf_step(
                state,
                state.cast::<f64>(),
                buffer.as_mut_ptr(),
                1.
            ));
            shrf_free(state);
        }
    }

    #[test]
    fn tied_children_keep_stable_beam_order() {
        let config = test_config();
        let mut path = Vec::new();
        route(
            config,
            &[0.],
            &[0.; 4],
            &[0.; 4],
            &mut path,
            &mut Vec::new(),
        );
        assert_eq!(path[3..].iter().map(|v| v.node).collect::<Vec<_>>(), [4, 5]);
        assert_eq!(path[3..].iter().map(|v| v.mass).sum::<f64>(), 0.5);
    }

    fn test_config() -> Config {
        Config {
            d: 1,
            trees: 1,
            depth: 2,
            r: 1,
            q: 1,
            m: 0,
            beam: 2,
            lag: 1,
            shrinkage: 1,
            context_lags: 0,
            rho: 0.1,
            sketch_rho: 0.1,
            tau: 0.2,
            kappa_min: 0.25,
            kappa_max: 100.0,
            gate_power: 1.0,
            decay: 1.0,
        }
    }

    #[test]
    fn decoder_step_never_allocates_after_state_creation() {
        let c = Config {
            d: 64,
            trees: 4,
            depth: 6,
            r: 8,
            q: 32,
            m: 8,
            context_lags: 2,
            beam: 4,
            decay: 0.99,
            ..test_config()
        };
        let state = shrf_new(c);
        let state = unsafe { &mut *state };
        state.weights.fill(0.01);
        let mut out = [0.; 64];
        TRACK.with(|count| count.set(Some(0)));
        for _ in 0..16 {
            assert!(state.step(&[0.5; 64], &mut out, 1.));
        }
        let count = TRACK.with(|count| count.replace(None));
        assert_eq!(count, Some(0));
        assert!(out.iter().all(|x| x.is_finite()));
        unsafe { shrf_free(state) };
    }

    #[test]
    fn centered_gram_is_symmetrized_before_cholesky() {
        let c = Config {
            r: 2,
            q: 1,
            rho: 0.5,
            ..test_config()
        };
        let mut fit = Fit::new(c.q).unwrap();
        let mut work = FitWork::new(c, c.layout().unwrap()).unwrap();
        // stats = [n, a0, a1, b0, G00, G01, G10, G11, C00, C10, e]
        // Asymmetric G01 = 1.0, G10 = 0.2 -> symmetrized off-diagonal = 0.6.
        let stats = [2.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.2, 2.0, 1.0, 0.0, 1.0];
        work.predict(&stats, 1.0, &[1.0, 0.0], &[], &[], &mut fit);
        // Expected solve of [[2.5, 0.6], [0.6, 2.5]] * coef = [1.0, 0.0]:
        // det = 6.25 - 0.36 = 5.89, coef[0] = 2.5 / 5.89.
        let expected = 2.5 / (2.5 * 2.5 - 0.6 * 0.6);
        assert!(
            (fit.pred[0] - expected).abs() < 1e-12,
            "pred={}, expected={expected}",
            fit.pred[0]
        );
    }

    #[test]
    fn origin_centering_captures_on_first_positive_gate_and_resets() {
        let c = Config {
            d: 2,
            trees: 1,
            depth: 1,
            r: 2,
            q: 2,
            m: 2,
            beam: 2,
            lag: 0,
            shrinkage: 1,
            ..test_config()
        };
        let ptr = shrf_new(c);
        assert!(!ptr.is_null());
        let st = unsafe { &mut *ptr };
        for (i, w) in st.weights.iter_mut().enumerate() {
            *w = ((i % 7) as f64 - 3.0) * 0.05;
        }
        let mut out = [0.0; 2];
        // Token 0 with write_weight=0 must NOT lock origins yet.
        assert!(st.step(&[100.0, -50.0], &mut out, 0.0));
        assert!(!st.origin_set);
        // Token 1 with write_weight=1 captures key_origin, value_origin, and feature_origin.
        assert!(st.step(&[1.0, 2.0], &mut out, 1.0));
        assert!(st.origin_set);
        assert!(st.key_origin.iter().any(|&v| v != 0.0));
        assert!(st.value_origin.iter().any(|&v| v != 0.0));
        assert!(st.feature_origin.iter().any(|&v| v != 0.0));

        // Reset clears all three origin buffers and origin_set flag.
        unsafe { shrf_reset(ptr) };
        assert!(!st.origin_set);
        assert!(st.key_origin.iter().all(|&v| v == 0.0));
        assert!(st.value_origin.iter().all(|&v| v == 0.0));
        assert!(st.feature_origin.iter().all(|&v| v == 0.0));
        unsafe { shrf_free(ptr) };
    }
}
