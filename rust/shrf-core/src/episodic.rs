//! Keyed randomized dynamic dictionary (SipHash-1-3 + Robin-Hood open addressing)
//! and AVX2+FMA SIMD approximate episodic memory store.
//!
//! Directly operationalizes Yingchareonthawornchai & Zuzic (arXiv:2612.15100, Dec 2026),
//! "Constant-Time Dynamic Dictionaries Need Randomness": every `EpisodicStore` seeds
//! a per-instance secret 128-bit SipHash-1-3 key from OS entropy so no adaptive adversary
//! can force O(N) probe-length degradation, while exact `(dtype_tag, shape, raw_bytes)`
//! equality guarantees zero false positives under hash collisions.
use std::alloc::{alloc, dealloc, Layout as AllocLayout};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ffi::{
    disjoint_slices, ffi_guard, slice_from_raw, slice_from_raw_mut, valid_ptr, valid_span,
};
use crate::pool::MatvecPool;
use crate::search::{dot_f32, l2_sq_f32};

pub const DTYPE_F32: u8 = 0;

#[no_mangle]
pub extern "C" fn shrf_episodic_abi_version() -> u32 {
    1
}

// ---------- Zero-Dep Keyed SipHash-1-3 & Deterministic FNV-1a (for ablation/bench) ----------

#[inline]
fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);

    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;

    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;

    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

pub struct SipHash13 {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    tail: u64,
    ntail: usize,
    total_len: usize,
}

impl SipHash13 {
    #[inline]
    pub fn new(k0: u64, k1: u64) -> Self {
        Self {
            v0: k0 ^ 0x736f_6d65_7073_6575,
            v1: k1 ^ 0x646f_7261_6e64_6f6d,
            v2: k0 ^ 0x6c79_6765_6e65_7261,
            v3: k1 ^ 0x7465_6462_7974_6573,
            tail: 0,
            ntail: 0,
            total_len: 0,
        }
    }

    #[inline]
    fn compress(&mut self, m: u64) {
        self.v3 ^= m;
        sipround(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        self.v0 ^= m;
    }

    pub fn write(&mut self, mut bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len());
        if self.ntail > 0 {
            let need = 8 - self.ntail;
            let take = bytes.len().min(need);
            for (i, &b) in bytes[..take].iter().enumerate() {
                self.tail |= u64::from(b) << ((self.ntail + i) * 8);
            }
            self.ntail += take;
            bytes = &bytes[take..];
            if self.ntail == 8 {
                let m = self.tail;
                self.tail = 0;
                self.ntail = 0;
                self.compress(m);
            }
        }
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let m = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.compress(m);
        }
        let rem = chunks.remainder();
        for (i, &b) in rem.iter().enumerate() {
            self.tail |= u64::from(b) << (i * 8);
        }
        self.ntail = rem.len();
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.write(&[v]);
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    #[inline]
    pub fn finish(mut self) -> u64 {
        let b = ((self.total_len as u64) << 56) | self.tail;
        self.compress(b);
        self.v2 ^= 0xff;
        sipround(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        sipround(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        sipround(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        self.v0 ^ self.v1 ^ self.v2 ^ self.v3
    }
}

/// Draw a fresh 128-bit unpredictable SipHash key from OS CSPRNG via `RandomState`
/// (backed by `BCryptGenRandom`/`ProcessPrng` on Windows, `getrandom`/`/dev/urandom` on Unix).
pub fn os_random_sip_keys() -> (u64, u64) {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let r0 = RandomState::new();
    let r1 = RandomState::new();
    let mut h0 = r0.build_hasher();
    h0.write_u64(0x9E37_79B9_7F4A_7C15 ^ seq);
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut k0 = h0.finish();
    let mut h1 = r1.build_hasher();
    h1.write_u64(0xBF58_476D_1CE4_E5B9 ^ seq.rotate_left(17));
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut k1 = h1.finish();

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 16];
            if f.read_exact(&mut buf).is_ok() {
                k0 ^= u64::from_le_bytes(buf[..8].try_into().unwrap());
                k1 ^= u64::from_le_bytes(buf[8..].try_into().unwrap());
            }
        }
    }
    (k0, k1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashMode {
    KeyedSipHash13 {
        k0: u64,
        k1: u64,
    },
    /// Public deterministic FNV-1a 64-bit hash — vulnerable to adaptive collision attacks.
    DeterministicFnv1a,
}

impl HashMode {
    #[inline]
    pub fn hash_key(self, dtype_tag: u8, shape: &[usize], bytes: &[u8]) -> u64 {
        match self {
            Self::KeyedSipHash13 { k0, k1 } => {
                let mut h = SipHash13::new(k0, k1);
                h.write_u8(dtype_tag);
                h.write_u64(shape.len() as u64);
                for &dim in shape {
                    h.write_u64(dim as u64);
                }
                h.write_u64(bytes.len() as u64);
                h.write(bytes);
                h.finish()
            }
            Self::DeterministicFnv1a => {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                const PRIME: u64 = 0x0100_0000_01b3;
                let mix = |acc: &mut u64, b: u8| {
                    *acc ^= u64::from(b);
                    *acc = acc.wrapping_mul(PRIME);
                };
                mix(&mut h, dtype_tag);
                for b in (shape.len() as u64).to_le_bytes() {
                    mix(&mut h, b);
                }
                for &dim in shape {
                    for b in (dim as u64).to_le_bytes() {
                        mix(&mut h, b);
                    }
                }
                for b in (bytes.len() as u64).to_le_bytes() {
                    mix(&mut h, b);
                }
                for &b in bytes {
                    mix(&mut h, b);
                }
                h
            }
        }
    }
}

// ---------- Exact Key, Revision, Robin-Hood Table, and Dense SIMD Index ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactKey {
    pub dtype_tag: u8,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl ExactKey {
    #[inline]
    fn matches(&self, dtype_tag: u8, shape: &[usize], bytes: &[u8]) -> bool {
        self.dtype_tag == dtype_tag
            && self.shape.as_slice() == shape
            && self.bytes.as_slice() == bytes
    }

    fn as_finite_f32_1d(&self) -> Option<(Vec<f32>, f32)> {
        if self.dtype_tag != DTYPE_F32 || self.shape.len() != 1 {
            return None;
        }
        let dim = self.shape[0];
        if dim == 0 || dim.checked_mul(4) != Some(self.bytes.len()) {
            return None;
        }
        let mut vec = Vec::with_capacity(dim);
        let mut amax = 0.0f32;
        for chunk in self.bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return None;
            }
            amax = amax.max(v.abs());
            vec.push(v);
        }
        if amax >= 1e12 || (amax > 0.0 && amax < 1e-12) {
            return None;
        }
        let norm = dot_f32(&vec, &vec).sqrt();
        Some((vec, norm))
    }
}

#[derive(Clone, Debug)]
pub struct Revision {
    pub val_dtype_tag: u8,
    pub val_shape: Vec<usize>,
    pub val_bytes: Vec<u8>,
    pub timestamp: i64,
    pub version: u64,
    pub occurrence: u64,
    pub sequence: u64,
}

#[derive(Clone, Debug)]
struct FactEntry {
    key: ExactKey,
    hash: u64,
    insertion: u64,
    occurrence_count: u64,
    revisions: Vec<Revision>,
    prev: Option<usize>,
    next: Option<usize>,
    dense_pos: Option<usize>,
    f32_fallback: Option<(Vec<f32>, f32)>,
}

#[derive(Clone, Copy, Default)]
struct Bucket {
    occupied: bool,
    hash: u64,
    psl: u32,
    entry_id: usize,
}

#[derive(Clone, Debug)]
pub struct EvictedRecord {
    pub key: ExactKey,
    pub insertion: u64,
    pub revisions: Vec<Revision>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodicStats {
    pub total_lookups: u64,
    pub total_probes: u64,
    pub total_inserts: u64,
    pub total_insert_probes: u64,
    pub max_probe_len: u64,
    pub table_capacity: usize,
    pub len: usize,
    pub revision_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodicWriteMeta {
    pub written_timestamp: i64,
    pub written_version: u64,
    pub written_occurrence: u64,
    pub written_sequence: u64,
    pub did_evict: u8,
    pub did_prune: u8,
    pub evicted_insertion: u64,
    pub evicted_revisions: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodicRevisionMeta {
    pub timestamp: i64,
    pub version: u64,
    pub occurrence: u64,
    pub sequence: u64,
    pub insertion: u64,
    pub entry_id: usize,
}

pub struct EpisodicStore {
    capacity: usize,
    revisions_per_key: Option<usize>,
    hash_mode: HashMode,
    buckets: Vec<Bucket>,
    entries: Vec<Option<FactEntry>>,
    free_list: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
    revision_count: usize,
    next_sequence: u64,
    // Dense contiguous FP32 index for AVX2+FMA cosine/L2 recall
    dense_dim: usize,
    dense_vecs: Vec<f32>,
    dense_norms: Vec<f32>,
    dense_entry_ids: Vec<usize>,
    fallback_count: usize,
    // Probe telemetry for arXiv:2612.15100 verification
    total_lookups: u64,
    total_probes: u64,
    total_inserts: u64,
    total_insert_probes: u64,
    max_probe_len: u64,
    // Last eviction / prune / erase payloads for zero-loss FFI handoff
    last_evicted: Option<EvictedRecord>,
    last_pruned: Option<Revision>,
    last_erased: Vec<Revision>,
}

fn initial_table_size(capacity: usize) -> usize {
    let cap_hint = capacity.min(1 << 20);
    let target = (cap_hint.saturating_mul(10) / 7).saturating_add(1);
    target.max(16).next_power_of_two()
}

impl EpisodicStore {
    pub fn new(capacity: usize, revisions_per_key: Option<usize>) -> Option<Self> {
        let (k0, k1) = os_random_sip_keys();
        Self::with_hash_mode(
            capacity,
            revisions_per_key,
            HashMode::KeyedSipHash13 { k0, k1 },
        )
    }

    pub fn with_seed(
        capacity: usize,
        revisions_per_key: Option<usize>,
        k0: u64,
        k1: u64,
    ) -> Option<Self> {
        Self::with_hash_mode(
            capacity,
            revisions_per_key,
            HashMode::KeyedSipHash13 { k0, k1 },
        )
    }

    pub fn with_hash_mode(
        capacity: usize,
        revisions_per_key: Option<usize>,
        hash_mode: HashMode,
    ) -> Option<Self> {
        if capacity == 0 || revisions_per_key == Some(0) {
            return None;
        }
        let table_sz = initial_table_size(capacity);
        let mut buckets = Vec::new();
        buckets.try_reserve_exact(table_sz).ok()?;
        buckets.resize(table_sz, Bucket::default());
        Some(Self {
            capacity,
            revisions_per_key,
            hash_mode,
            buckets,
            entries: Vec::new(),
            free_list: Vec::new(),
            head: None,
            tail: None,
            len: 0,
            revision_count: 0,
            next_sequence: 0,
            dense_dim: 0,
            dense_vecs: Vec::new(),
            dense_norms: Vec::new(),
            dense_entry_ids: Vec::new(),
            fallback_count: 0,
            total_lookups: 0,
            total_probes: 0,
            total_inserts: 0,
            total_insert_probes: 0,
            max_probe_len: 0,
            last_evicted: None,
            last_pruned: None,
            last_erased: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn revision_count(&self) -> usize {
        self.revision_count
    }

    pub fn next_sequence(&self) -> u64 {
        self.next_sequence
    }

    pub fn table_capacity(&self) -> usize {
        self.buckets.len()
    }

    pub fn hash_mode(&self) -> HashMode {
        self.hash_mode
    }

    pub fn stats(&self) -> EpisodicStats {
        EpisodicStats {
            total_lookups: self.total_lookups,
            total_probes: self.total_probes,
            total_inserts: self.total_inserts,
            total_insert_probes: self.total_insert_probes,
            max_probe_len: self.max_probe_len,
            table_capacity: self.buckets.len(),
            len: self.len,
            revision_count: self.revision_count,
        }
    }

    fn maybe_grow_table(&mut self) {
        if (self.len + 1) * 10 <= self.buckets.len() * 7 {
            return;
        }
        let new_sz = self.buckets.len().saturating_mul(2);
        let old = std::mem::replace(&mut self.buckets, vec![Bucket::default(); new_sz]);
        for b in old {
            if b.occupied {
                self.table_insert_raw(b.hash, b.entry_id);
            }
        }
    }

    fn table_insert_raw(&mut self, hash: u64, entry_id: usize) -> u64 {
        let mask = self.buckets.len() - 1;
        let mut slot = (hash as usize) & mask;
        let mut cur = Bucket {
            occupied: true,
            hash,
            psl: 0,
            entry_id,
        };
        let mut probes = 0u64;
        loop {
            probes += 1;
            let b = &mut self.buckets[slot];
            if !b.occupied {
                *b = cur;
                return probes;
            }
            if cur.psl > b.psl {
                std::mem::swap(b, &mut cur);
            }
            slot = (slot + 1) & mask;
            cur.psl += 1;
        }
    }

    fn table_find(
        &mut self,
        hash: u64,
        dtype_tag: u8,
        shape: &[usize],
        bytes: &[u8],
    ) -> Option<usize> {
        let mask = self.buckets.len() - 1;
        let mut slot = (hash as usize) & mask;
        let mut psl = 0u32;
        let mut probes = 0u64;
        let mut found = None;
        loop {
            probes += 1;
            let b = self.buckets[slot];
            if !b.occupied || b.psl < psl {
                break;
            }
            if b.hash == hash {
                if let Some(entry) = self.entries[b.entry_id].as_ref() {
                    if entry.key.matches(dtype_tag, shape, bytes) {
                        found = Some(b.entry_id);
                        break;
                    }
                }
            }
            slot = (slot + 1) & mask;
            psl += 1;
        }
        self.total_lookups += 1;
        self.total_probes += probes;
        if probes > self.max_probe_len {
            self.max_probe_len = probes;
        }
        found
    }

    fn table_remove(&mut self, hash: u64, entry_id: usize) {
        let mask = self.buckets.len() - 1;
        let mut slot = (hash as usize) & mask;
        let mut psl = 0u32;
        loop {
            let b = self.buckets[slot];
            if !b.occupied || b.psl < psl {
                return;
            }
            if b.hash == hash && b.entry_id == entry_id {
                break;
            }
            slot = (slot + 1) & mask;
            psl += 1;
        }
        // Backward-shift deletion: zero tombstones ever!
        loop {
            let next_slot = (slot + 1) & mask;
            let nb = self.buckets[next_slot];
            if !nb.occupied || nb.psl == 0 {
                self.buckets[slot] = Bucket::default();
                return;
            }
            self.buckets[slot] = Bucket {
                occupied: true,
                hash: nb.hash,
                psl: nb.psl - 1,
                entry_id: nb.entry_id,
            };
            slot = next_slot;
        }
    }

    fn dense_attach(&mut self, entry_id: usize, vec: Vec<f32>, norm: f32) {
        let dim = vec.len();
        if self.dense_dim == 0 {
            self.dense_dim = dim;
        }
        if dim == self.dense_dim {
            let pos = self.dense_entry_ids.len();
            self.dense_vecs.extend_from_slice(&vec);
            self.dense_norms.push(norm);
            self.dense_entry_ids.push(entry_id);
            if let Some(e) = self.entries[entry_id].as_mut() {
                e.dense_pos = Some(pos);
            }
        } else if let Some(e) = self.entries[entry_id].as_mut() {
            e.f32_fallback = Some((vec, norm));
            self.fallback_count += 1;
        }
    }

    fn dense_detach(&mut self, pos: usize) {
        let dim = self.dense_dim;
        let last = self.dense_entry_ids.len() - 1;
        if pos != last {
            let moved_id = self.dense_entry_ids[last];
            self.dense_entry_ids[pos] = moved_id;
            self.dense_norms[pos] = self.dense_norms[last];
            let src = last * dim;
            let dst = pos * dim;
            self.dense_vecs.copy_within(src..src + dim, dst);
            if let Some(e) = self.entries[moved_id].as_mut() {
                e.dense_pos = Some(pos);
            }
        }
        self.dense_entry_ids.pop();
        self.dense_norms.pop();
        self.dense_vecs.truncate(self.dense_entry_ids.len() * dim);
        if self.dense_entry_ids.is_empty() {
            self.dense_dim = 0;
        }
    }

    fn unlink_and_remove_entry(&mut self, entry_id: usize) -> FactEntry {
        let entry = self.entries[entry_id].take().expect("valid entry_id");
        self.table_remove(entry.hash, entry_id);
        if let Some(pos) = entry.dense_pos {
            self.dense_detach(pos);
        }
        if entry.f32_fallback.is_some() {
            self.fallback_count = self.fallback_count.saturating_sub(1);
        }
        match entry.prev {
            Some(p) => {
                if let Some(pe) = self.entries[p].as_mut() {
                    pe.next = entry.next;
                }
            }
            None => self.head = entry.next,
        }
        match entry.next {
            Some(n) => {
                if let Some(ne) = self.entries[n].as_mut() {
                    ne.prev = entry.prev;
                }
            }
            None => self.tail = entry.prev,
        }
        self.len -= 1;
        self.revision_count -= entry.revisions.len();
        self.free_list.push(entry_id);
        entry
    }

    fn alloc_entry(&mut self, entry: FactEntry) -> usize {
        let id = if let Some(slot) = self.free_list.pop() {
            self.entries[slot] = Some(entry);
            slot
        } else {
            let slot = self.entries.len();
            self.entries.push(Some(entry));
            slot
        };
        match self.tail {
            Some(t) => {
                if let Some(te) = self.entries[t].as_mut() {
                    te.next = Some(id);
                }
                if let Some(ne) = self.entries[id].as_mut() {
                    ne.prev = Some(t);
                }
                self.tail = Some(id);
            }
            None => {
                self.head = Some(id);
                self.tail = Some(id);
            }
        }
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &mut self,
        key: ExactKey,
        val_dtype_tag: u8,
        val_shape: Vec<usize>,
        val_bytes: Vec<u8>,
        timestamp: Option<i64>,
        version: Option<u64>,
    ) -> EpisodicWriteMeta {
        self.try_write(key, val_dtype_tag, val_shape, val_bytes, timestamp, version)
            .unwrap_or_default()
    }

    pub fn try_write(
        &mut self,
        key: ExactKey,
        val_dtype_tag: u8,
        val_shape: Vec<usize>,
        val_bytes: Vec<u8>,
        timestamp: Option<i64>,
        version: Option<u64>,
    ) -> Option<EpisodicWriteMeta> {
        self.last_evicted = None;
        self.last_pruned = None;

        let hash = self
            .hash_mode
            .hash_key(key.dtype_tag, &key.shape, &key.bytes);
        let existing = self.table_find(hash, key.dtype_tag, &key.shape, &key.bytes);
        if self.next_sequence == u64::MAX
            || existing.is_some_and(|id| {
                self.entries[id]
                    .as_ref()
                    .is_some_and(|e| e.occurrence_count == u64::MAX)
            })
        {
            return None;
        }

        let mut meta = EpisodicWriteMeta::default();
        if existing.is_none() && self.len == self.capacity {
            if let Some(oldest_id) = self.head {
                let ev = self.unlink_and_remove_entry(oldest_id);
                meta.did_evict = 1;
                meta.evicted_insertion = ev.insertion;
                meta.evicted_revisions = ev.revisions.len();
                self.last_evicted = Some(EvictedRecord {
                    key: ev.key,
                    insertion: ev.insertion,
                    revisions: ev.revisions,
                });
            }
        }

        let seq = self.next_sequence;
        self.next_sequence += 1;

        let entry_id = if let Some(id) = existing {
            id
        } else {
            self.maybe_grow_table();
            let f32_info = key.as_finite_f32_1d();
            let entry = FactEntry {
                key,
                hash,
                insertion: seq,
                occurrence_count: 0,
                revisions: Vec::with_capacity(1),
                prev: None,
                next: None,
                dense_pos: None,
                f32_fallback: None,
            };
            let id = self.alloc_entry(entry);
            let probes = self.table_insert_raw(hash, id);
            self.total_inserts += 1;
            self.total_insert_probes += probes;
            if probes > self.max_probe_len {
                self.max_probe_len = probes;
            }
            self.len += 1;
            if let Some((vec, norm)) = f32_info {
                self.dense_attach(id, vec, norm);
            }
            id
        };

        let entry = self.entries[entry_id].as_mut().unwrap();
        entry.occurrence_count += 1;
        let occ = entry.occurrence_count;
        let ts = timestamp.unwrap_or(seq as i64);
        let ver = version.unwrap_or(occ);
        entry.revisions.push(Revision {
            val_dtype_tag,
            val_shape,
            val_bytes,
            timestamp: ts,
            version: ver,
            occurrence: occ,
            sequence: seq,
        });
        self.revision_count += 1;

        if let Some(max_revs) = self.revisions_per_key {
            if entry.revisions.len() > max_revs {
                let pruned = entry.revisions.remove(0);
                self.revision_count -= 1;
                meta.did_prune = 1;
                self.last_pruned = Some(pruned);
            }
        }

        meta.written_timestamp = ts;
        meta.written_version = ver;
        meta.written_occurrence = occ;
        meta.written_sequence = seq;
        Some(meta)
    }

    pub fn recall_exact(
        &mut self,
        dtype_tag: u8,
        shape: &[usize],
        bytes: &[u8],
        occurrence: i64,
    ) -> Option<(usize, u64, &Revision)> {
        if occurrence == 0 || occurrence < -1 {
            return None;
        }
        let hash = self.hash_mode.hash_key(dtype_tag, shape, bytes);
        let id = self.table_find(hash, dtype_tag, shape, bytes)?;
        let entry = self.entries[id].as_ref()?;
        let rev = if occurrence == -1 {
            entry.revisions.last()?
        } else {
            let target = occurrence as u64;
            entry.revisions.iter().find(|r| r.occurrence == target)?
        };
        Some((id, entry.insertion, rev))
    }

    pub fn erase(
        &mut self,
        dtype_tag: u8,
        shape: &[usize],
        bytes: &[u8],
        occurrence: Option<i64>,
    ) -> usize {
        self.last_erased.clear();
        let hash = self.hash_mode.hash_key(dtype_tag, shape, bytes);
        let Some(id) = self.table_find(hash, dtype_tag, shape, bytes) else {
            return 0;
        };
        match occurrence {
            None => {
                let removed = self.unlink_and_remove_entry(id);
                let n = removed.revisions.len();
                self.last_erased = removed.revisions;
                n
            }
            Some(occ) => {
                if occ == 0 || occ < -1 {
                    return 0;
                }
                let idx_opt = {
                    let entry = self.entries[id].as_ref().unwrap();
                    if occ == -1 {
                        entry.revisions.len().checked_sub(1)
                    } else {
                        let target = occ as u64;
                        entry.revisions.iter().position(|r| r.occurrence == target)
                    }
                };
                let Some(idx) = idx_opt else {
                    return 0;
                };
                let became_empty = {
                    let entry = self.entries[id].as_mut().unwrap();
                    let rev = entry.revisions.remove(idx);
                    self.revision_count -= 1;
                    self.last_erased.push(rev);
                    entry.revisions.is_empty()
                };
                if became_empty {
                    let _ = self.unlink_and_remove_entry(id);
                }
                1
            }
        }
    }

    pub fn clear(&mut self) -> usize {
        let count = self.len;
        for b in &mut self.buckets {
            *b = Bucket::default();
        }
        self.entries.clear();
        self.free_list.clear();
        self.head = None;
        self.tail = None;
        self.len = 0;
        self.revision_count = 0;
        self.next_sequence = 0;
        self.dense_dim = 0;
        self.dense_vecs.clear();
        self.dense_norms.clear();
        self.dense_entry_ids.clear();
        self.fallback_count = 0;
        self.last_evicted = None;
        self.last_pruned = None;
        self.last_erased.clear();
        count
    }

    /// AVX2+FMA SIMD cosine or L2 approximate recall over retained FP32 1D keys.
    /// Returns `(entry_id, distance)` sorted by `(distance, insertion_order)` up to `top_k`.
    pub fn recall_approx(
        &self,
        query: &[f32],
        top_k: usize,
        tolerance: Option<f32>,
        cosine: bool,
    ) -> Vec<(usize, f32)> {
        if top_k == 0 || query.is_empty() || !query.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }
        if let Some(tol) = tolerance {
            if !tol.is_finite() || tol < 0.0 {
                return Vec::new();
            }
        }
        let dim = query.len();
        let q_norm = if cosine {
            dot_f32(query, query).sqrt()
        } else {
            0.0
        };

        let mut ranked: Vec<(f32, u64, usize)> = Vec::new();

        // Fast contiguous AVX2+FMA scan over dense_vecs when dimension matches
        if self.dense_dim == dim && !self.dense_entry_ids.is_empty() {
            let n = self.dense_entry_ids.len();
            let mut dists = vec![0.0f32; n];
            let total = n * dim;
            if total >= 32_768 && n >= 64 {
                let pool = MatvecPool::global();
                let threads = pool.max_threads.min(n / 16).max(1);
                let vecs = self.dense_vecs.as_slice();
                let norms = self.dense_norms.as_slice();
                let out_ptr = dists.as_mut_ptr() as usize;
                pool.parallel_for(threads, |tid, n_threads| {
                    let start = (n * tid) / n_threads;
                    let end = (n * (tid + 1)) / n_threads;
                    if start < end {
                        let out_part = unsafe {
                            slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start)
                        };
                        for (local_i, dst) in out_part.iter_mut().enumerate() {
                            let row_i = start + local_i;
                            let row = &vecs[row_i * dim..(row_i + 1) * dim];
                            *dst = if cosine {
                                let rn = norms[row_i];
                                if q_norm == 0.0 || rn == 0.0 {
                                    1.0
                                } else {
                                    (1.0 - (dot_f32(row, query) / (rn * q_norm)).clamp(-1.0, 1.0))
                                        .clamp(0.0, 2.0)
                                }
                            } else {
                                l2_sq_f32(row, query).sqrt()
                            };
                        }
                    }
                });
            } else {
                for (row_i, dst) in dists.iter_mut().enumerate() {
                    let row = &self.dense_vecs[row_i * dim..(row_i + 1) * dim];
                    *dst = if cosine {
                        let rn = self.dense_norms[row_i];
                        if q_norm == 0.0 || rn == 0.0 {
                            1.0
                        } else {
                            (1.0 - (dot_f32(row, query) / (rn * q_norm)).clamp(-1.0, 1.0))
                                .clamp(0.0, 2.0)
                        }
                    } else {
                        l2_sq_f32(row, query).sqrt()
                    };
                }
            }
            ranked.reserve(n.min(top_k * 2));
            for (row_i, &dist) in dists.iter().enumerate() {
                if tolerance.is_none_or(|t| dist <= t) {
                    let eid = self.dense_entry_ids[row_i];
                    let ins = self.entries[eid].as_ref().unwrap().insertion;
                    ranked.push((dist, ins, eid));
                }
            }
        }
        if self.fallback_count > 0 {
            // Also scan any mixed-dimension fallback entries matching `dim`
            let mut cur = self.head;
            while let Some(eid) = cur {
                let entry = self.entries[eid].as_ref().unwrap();
                cur = entry.next;
                if let Some((ref row, rn)) = entry.f32_fallback {
                    if row.len() == dim {
                        let dist = if cosine {
                            if q_norm == 0.0 || rn == 0.0 {
                                1.0
                            } else {
                                (1.0 - (dot_f32(row, query) / (rn * q_norm)).clamp(-1.0, 1.0))
                                    .clamp(0.0, 2.0)
                            }
                        } else {
                            l2_sq_f32(row, query).sqrt()
                        };
                        if tolerance.is_none_or(|t| dist <= t) {
                            ranked.push((dist, entry.insertion, eid));
                        }
                    }
                }
            }
        }

        let cmp =
            |a: &(f32, u64, usize), b: &(f32, u64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if ranked.len() > top_k {
            ranked.select_nth_unstable_by(top_k - 1, cmp);
            ranked.truncate(top_k);
        }
        ranked.sort_unstable_by(cmp);
        ranked
            .into_iter()
            .map(|(dist, _, eid)| (eid, dist))
            .collect()
    }

    /// Return `true` iff every currently retained key is a non-empty finite 1D `f32` vector
    /// whose `max_abs` lies inside the safe FP32 SIMD norm range (`0.0` or `[1e-12, 1e12)`).
    pub fn all_keys_in_range_f32(&self) -> bool {
        if self.dense_entry_ids.len() + self.fallback_count != self.len {
            return false;
        }
        let in_range = |slice: &[f32]| -> bool {
            if slice.is_empty() {
                return false;
            }
            let mut amax = 0.0f32;
            for &v in slice {
                if !v.is_finite() {
                    return false;
                }
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            amax < 1e12 && (amax == 0.0 || amax >= 1e-12)
        };
        if self.dense_dim > 0 {
            for row in self.dense_vecs.chunks_exact(self.dense_dim) {
                if !in_range(row) {
                    return false;
                }
            }
        }
        if self.fallback_count > 0 {
            let mut cur = self.head;
            while let Some(eid) = cur {
                let entry = self.entries[eid].as_ref().unwrap();
                cur = entry.next;
                if let Some((ref row, _)) = entry.f32_fallback {
                    if !in_range(row) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn fifo_entry_ids(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.len);
        let mut cur = self.head;
        while let Some(id) = cur {
            out.push(id);
            cur = self.entries[id].as_ref().unwrap().next;
        }
        out
    }

    pub fn restore_fact(
        &mut self,
        key: ExactKey,
        insertion: u64,
        occurrence_count: u64,
        revisions: Vec<Revision>,
    ) -> bool {
        if revisions.is_empty() || self.len >= self.capacity {
            return false;
        }
        if let Some(max_revs) = self.revisions_per_key {
            if revisions.len() > max_revs {
                return false;
            }
        }
        let hash = self
            .hash_mode
            .hash_key(key.dtype_tag, &key.shape, &key.bytes);
        if self
            .table_find(hash, key.dtype_tag, &key.shape, &key.bytes)
            .is_some()
        {
            return false;
        }
        self.maybe_grow_table();
        let f32_info = key.as_finite_f32_1d();
        let n_revs = revisions.len();
        let entry = FactEntry {
            key,
            hash,
            insertion,
            occurrence_count,
            revisions,
            prev: None,
            next: None,
            dense_pos: None,
            f32_fallback: None,
        };
        let id = self.alloc_entry(entry);
        let probes = self.table_insert_raw(hash, id);
        self.total_inserts += 1;
        self.total_insert_probes += probes;
        if probes > self.max_probe_len {
            self.max_probe_len = probes;
        }
        self.len += 1;
        self.revision_count += n_revs;
        if let Some((vec, norm)) = f32_info {
            self.dense_attach(id, vec, norm);
        }
        true
    }

    pub fn set_next_sequence(&mut self, next_seq: u64) {
        self.next_sequence = next_seq;
    }
}

// ---------- C ABI Exports ----------

#[no_mangle]
pub extern "C" fn shrf_episodic_create(
    capacity: usize,
    revisions_per_key: usize,
    seed_k0: u64,
    seed_k1: u64,
    use_os_seed: bool,
) -> *mut EpisodicStore {
    ffi_guard!(std::ptr::null_mut(), {
        let rev_cap = if revisions_per_key == 0 {
            None
        } else {
            Some(revisions_per_key)
        };
        let store_opt = if use_os_seed {
            EpisodicStore::new(capacity, rev_cap)
        } else {
            EpisodicStore::with_seed(capacity, rev_cap, seed_k0, seed_k1)
        };
        let Some(store) = store_opt else {
            return std::ptr::null_mut();
        };
        let mem = unsafe { alloc(AllocLayout::new::<EpisodicStore>()).cast::<EpisodicStore>() };
        if mem.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            mem.write(store);
        }
        mem
    })
}

/// # Safety
/// `store` must be null or returned once by `shrf_episodic_create`.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_destroy(store: *mut EpisodicStore) {
    ffi_guard!((), {
        if !store.is_null() && store.is_aligned() {
            store.drop_in_place();
            dealloc(store.cast::<u8>(), AllocLayout::new::<EpisodicStore>());
        }
    })
}

/// # Safety
/// `store` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_len(store: *const EpisodicStore) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store) {
            return 0;
        }
        (&*store).len()
    })
}

/// # Safety
/// `store` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_revision_count(store: *const EpisodicStore) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store) {
            return 0;
        }
        (&*store).revision_count()
    })
}

/// # Safety
/// `store` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_next_sequence(store: *const EpisodicStore) -> u64 {
    ffi_guard!(0, {
        if !valid_ptr(store) {
            return 0;
        }
        (&*store).next_sequence()
    })
}

/// # Safety
/// `store` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_clear(store: *mut EpisodicStore) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store) {
            return 0;
        }
        (&mut *store).clear()
    })
}

/// # Safety
/// `store` and `out` must be valid aligned pointers.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_stats(
    store: *const EpisodicStore,
    out: *mut EpisodicStats,
) -> bool {
    ffi_guard!(false, {
        if !valid_ptr(store) || !valid_ptr(out) || !disjoint_slices(store, 1, out, 1) {
            return false;
        }
        *out = (&*store).stats();
        true
    })
}

/// # Safety
/// All non-empty input buffers must be valid and properly sized.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_write(
    store: *mut EpisodicStore,
    key_dtype_tag: u8,
    key_shape: *const usize,
    key_ndim: usize,
    key_bytes: *const u8,
    key_nbytes: usize,
    val_dtype_tag: u8,
    val_shape: *const usize,
    val_ndim: usize,
    val_bytes: *const u8,
    val_nbytes: usize,
    has_timestamp: bool,
    timestamp: i64,
    has_version: bool,
    version: u64,
    out_meta: *mut EpisodicWriteMeta,
) -> bool {
    ffi_guard!(false, {
        if !valid_ptr(store)
            || (!out_meta.is_null() && !valid_ptr(out_meta))
            || !valid_span(key_shape, key_ndim)
            || !valid_span(key_bytes, key_nbytes)
            || !valid_span(val_shape, val_ndim)
            || !valid_span(val_bytes, val_nbytes)
        {
            return false;
        }
        let (Some(ks), Some(kb), Some(vs), Some(vb)) = (
            slice_from_raw(key_shape, key_ndim),
            slice_from_raw(key_bytes, key_nbytes),
            slice_from_raw(val_shape, val_ndim),
            slice_from_raw(val_bytes, val_nbytes),
        ) else {
            return false;
        };
        let Some(meta) = (&mut *store).try_write(
            ExactKey {
                dtype_tag: key_dtype_tag,
                shape: ks.to_vec(),
                bytes: kb.to_vec(),
            },
            val_dtype_tag,
            vs.to_vec(),
            vb.to_vec(),
            if has_timestamp { Some(timestamp) } else { None },
            if has_version { Some(version) } else { None },
        ) else {
            return false;
        };
        if !out_meta.is_null() {
            *out_meta = meta;
        }
        true
    })
}

/// Exact key lookup. Returns:
/// - `1` on hit (copies value bytes into `out_val_bytes` if `val_cap >= val_nbytes`, else returns `-2`
///   after writing the required byte count to `*out_val_nbytes` and `*out_val_ndim`).
/// - `0` on miss.
/// - `-1` on invalid pointers/arguments.
///
/// # Safety
/// All non-null pointers must be valid and aligned for their types.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_recall_exact(
    store: *mut EpisodicStore,
    key_dtype_tag: u8,
    key_shape: *const usize,
    key_ndim: usize,
    key_bytes: *const u8,
    key_nbytes: usize,
    occurrence: i64,
    out_val_dtype_tag: *mut u8,
    out_val_shape: *mut usize,
    val_shape_cap: usize,
    out_val_ndim: *mut usize,
    out_val_bytes: *mut u8,
    val_bytes_cap: usize,
    out_val_nbytes: *mut usize,
    out_meta: *mut EpisodicRevisionMeta,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store)
            || !valid_span(key_shape, key_ndim)
            || !valid_span(key_bytes, key_nbytes)
            || !valid_ptr(out_val_dtype_tag)
            || !valid_ptr(out_val_ndim)
            || !valid_ptr(out_val_nbytes)
            || !valid_ptr(out_meta)
        {
            return -1;
        }
        let (Some(ks), Some(kb)) = (
            slice_from_raw(key_shape, key_ndim),
            slice_from_raw(key_bytes, key_nbytes),
        ) else {
            return -1;
        };
        let Some((entry_id, insertion, rev)) =
            (&mut *store).recall_exact(key_dtype_tag, ks, kb, occurrence)
        else {
            return 0;
        };
        *out_val_dtype_tag = rev.val_dtype_tag;
        *out_val_ndim = rev.val_shape.len();
        *out_val_nbytes = rev.val_bytes.len();
        *out_meta = EpisodicRevisionMeta {
            timestamp: rev.timestamp,
            version: rev.version,
            occurrence: rev.occurrence,
            sequence: rev.sequence,
            insertion,
            entry_id,
        };
        if rev.val_shape.len() > val_shape_cap || rev.val_bytes.len() > val_bytes_cap {
            return -2;
        }
        if !rev.val_shape.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_shape, rev.val_shape.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_shape);
        }
        if !rev.val_bytes.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_bytes, rev.val_bytes.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_bytes);
        }
        1
    })
}

/// AVX2+FMA SIMD cosine or L2 top-k recall. Writes up to `top_k` `(entry_id, distance)` pairs.
///
/// # Safety
/// `store`, `query`, `out_entry_ids`, and `out_distances` must be valid aligned buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_recall_approx(
    store: *const EpisodicStore,
    query: *const f32,
    dim: usize,
    top_k: usize,
    has_tolerance: bool,
    tolerance: f32,
    cosine: bool,
    out_entry_ids: *mut usize,
    out_distances: *mut f32,
) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store)
            || dim == 0
            || top_k == 0
            || !valid_span(query, dim)
            || !valid_span(out_entry_ids, top_k)
            || !valid_span(out_distances, top_k)
            || !disjoint_slices(out_entry_ids, top_k, out_distances, top_k)
            || !disjoint_slices(query, dim, out_entry_ids, top_k)
            || !disjoint_slices(query, dim, out_distances, top_k)
        {
            return 0;
        }
        let Some(q) = slice_from_raw(query, dim) else {
            return 0;
        };
        let tol = if has_tolerance { Some(tolerance) } else { None };
        let hits = (&*store).recall_approx(q, top_k, tol, cosine);
        let n = hits.len().min(top_k);
        let (Some(ids_out), Some(dist_out)) = (
            slice_from_raw_mut(out_entry_ids, n),
            slice_from_raw_mut(out_distances, n),
        ) else {
            return 0;
        };
        for (i, &(eid, dist)) in hits.iter().take(n).enumerate() {
            ids_out[i] = eid;
            dist_out[i] = dist;
        }
        n
    })
}

/// Return `true` iff every active key in `store` is a finite in-range 1D `f32` vector.
///
/// # Safety
/// `store` must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_all_keys_in_range_f32(store: *const EpisodicStore) -> bool {
    ffi_guard!(false, {
        if !valid_ptr(store) {
            return false;
        }
        (&*store).all_keys_in_range_f32()
    })
}

/// Bulk-export all active entries with 1D `f32` key of shape `(key_dim,)` and latest 1D `f32`
/// value of shape `(val_dim,)` into contiguous `[cap_rows, key_dim]` / `[cap_rows, val_dim]`
/// output buffers in a single FFI call.
/// Returns:
/// - `1` on success (`*out_written` holds exported row count)
/// - `-2` if any matching `(key_dim,)` / `(val_dim,)` entry is non-`f32` or exceeds `cap_rows`
/// - `-1` on invalid pointers/overflow
///
/// # Safety
/// All pointers must be valid, aligned, and disjoint.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_export_bank_f32(
    store: *const EpisodicStore,
    key_dim: usize,
    val_dim: usize,
    out_keys: *mut f32,
    out_vals: *mut f32,
    cap_rows: usize,
    out_written: *mut usize,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store) || !valid_ptr(out_written) {
            return -1;
        }
        let (Some(k_total), Some(v_total)) =
            (cap_rows.checked_mul(key_dim), cap_rows.checked_mul(val_dim))
        else {
            return -1;
        };
        if !valid_span(out_keys, k_total)
            || !valid_span(out_vals, v_total)
            || !disjoint_slices(out_keys, k_total, out_vals, v_total)
            || !disjoint_slices(out_keys, k_total, out_written, 1)
            || !disjoint_slices(out_vals, v_total, out_written, 1)
        {
            return -1;
        }
        let (Some(k_dst), Some(v_dst)) = (
            slice_from_raw_mut(out_keys, k_total),
            slice_from_raw_mut(out_vals, v_total),
        ) else {
            return -1;
        };
        let s = &*store;
        let k_bytes_need = match key_dim.checked_mul(4) {
            Some(b) => b,
            None => return -1,
        };
        let v_bytes_need = match val_dim.checked_mul(4) {
            Some(b) => b,
            None => return -1,
        };
        let mut written = 0usize;
        let mut cur = s.head;
        while let Some(eid) = cur {
            let entry = s.entries[eid].as_ref().unwrap();
            cur = entry.next;
            if entry.key.shape.len() == 1 && entry.key.shape[0] == key_dim {
                let Some(rev) = entry.revisions.last() else {
                    continue;
                };
                if rev.val_shape.len() == 1 && rev.val_shape[0] == val_dim {
                    if entry.key.dtype_tag != DTYPE_F32
                        || rev.val_dtype_tag != DTYPE_F32
                        || entry.key.bytes.len() != k_bytes_need
                        || rev.val_bytes.len() != v_bytes_need
                        || written >= cap_rows
                    {
                        *out_written = 0;
                        return -2;
                    }
                    let k_off = written * key_dim;
                    for (j, ch) in entry.key.bytes.chunks_exact(4).enumerate() {
                        k_dst[k_off + j] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                    let v_off = written * val_dim;
                    for (j, ch) in rev.val_bytes.chunks_exact(4).enumerate() {
                        v_dst[v_off + j] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                    written += 1;
                }
            }
        }
        *out_written = written;
        1
    })
}

/// Bulk-fetch latest revision metadata + 1D `f32` keys/values for a list of `entry_ids`
/// (e.g. from `shrf_episodic_recall_approx`) in a single FFI call.
/// Returns `1` on success, `0` if any entry is missing or has non-`f32` / non-matching shape,
/// `-1` on invalid pointers.
///
/// # Safety
/// All buffers must be valid, aligned, and disjoint.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_get_latest_f32_batch(
    store: *const EpisodicStore,
    entry_ids: *const usize,
    count: usize,
    key_dim: usize,
    val_dim: usize,
    out_keys: *mut f32,
    out_vals: *mut f32,
    out_metas: *mut EpisodicRevisionMeta,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store) {
            return -1;
        }
        if count == 0 {
            return 1;
        }
        let (Some(k_total), Some(v_total)) =
            (count.checked_mul(key_dim), count.checked_mul(val_dim))
        else {
            return -1;
        };
        if !valid_span(entry_ids, count)
            || !valid_span(out_keys, k_total)
            || !valid_span(out_vals, v_total)
            || !valid_span(out_metas, count)
            || !disjoint_slices(out_keys, k_total, out_vals, v_total)
            || !disjoint_slices(out_keys, k_total, out_metas, count)
            || !disjoint_slices(out_vals, v_total, out_metas, count)
            || !disjoint_slices(entry_ids, count, out_keys, k_total)
            || !disjoint_slices(entry_ids, count, out_vals, v_total)
            || !disjoint_slices(entry_ids, count, out_metas, count)
        {
            return -1;
        }
        let (Some(ids), Some(k_dst), Some(v_dst), Some(m_dst)) = (
            slice_from_raw(entry_ids, count),
            slice_from_raw_mut(out_keys, k_total),
            slice_from_raw_mut(out_vals, v_total),
            slice_from_raw_mut(out_metas, count),
        ) else {
            return -1;
        };
        let (Some(k_bytes_need), Some(v_bytes_need)) =
            (key_dim.checked_mul(4), val_dim.checked_mul(4))
        else {
            return -1;
        };
        let s = &*store;
        for (i, &eid) in ids.iter().enumerate() {
            let Some(Some(entry)) = s.entries.get(eid) else {
                return 0;
            };
            let Some(rev) = entry.revisions.last() else {
                return 0;
            };
            if entry.key.dtype_tag != DTYPE_F32
                || entry.key.shape.len() != 1
                || entry.key.shape[0] != key_dim
                || entry.key.bytes.len() != k_bytes_need
                || rev.val_dtype_tag != DTYPE_F32
                || rev.val_shape.len() != 1
                || rev.val_shape[0] != val_dim
                || rev.val_bytes.len() != v_bytes_need
            {
                return 0;
            }
            let k_off = i * key_dim;
            for (j, ch) in entry.key.bytes.chunks_exact(4).enumerate() {
                k_dst[k_off + j] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            let v_off = i * val_dim;
            for (j, ch) in rev.val_bytes.chunks_exact(4).enumerate() {
                v_dst[v_off + j] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            m_dst[i] = EpisodicRevisionMeta {
                timestamp: rev.timestamp,
                version: rev.version,
                occurrence: rev.occurrence,
                sequence: rev.sequence,
                insertion: entry.insertion,
                entry_id: eid,
            };
        }
        1
    })
}

/// Erase a key or a single occurrence. Returns count of removed revisions.
///
/// # Safety
/// `store` and non-empty key buffers must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_erase(
    store: *mut EpisodicStore,
    key_dtype_tag: u8,
    key_shape: *const usize,
    key_ndim: usize,
    key_bytes: *const u8,
    key_nbytes: usize,
    has_occurrence: bool,
    occurrence: i64,
) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store)
            || !valid_span(key_shape, key_ndim)
            || !valid_span(key_bytes, key_nbytes)
        {
            return 0;
        }
        let (Some(ks), Some(kb)) = (
            slice_from_raw(key_shape, key_ndim),
            slice_from_raw(key_bytes, key_nbytes),
        ) else {
            return 0;
        };
        (&mut *store).erase(
            key_dtype_tag,
            ks,
            kb,
            if has_occurrence {
                Some(occurrence)
            } else {
                None
            },
        )
    })
}

/// Write FIFO-ordered active `entry_id`s into `out_ids` (capacity `cap`). Returns total active count.
///
/// # Safety
/// `store` must be valid; `out_ids` must be aligned and sized to `cap` when `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_fifo_ids(
    store: *const EpisodicStore,
    out_ids: *mut usize,
    cap: usize,
) -> usize {
    ffi_guard!(0, {
        if !valid_ptr(store) {
            return 0;
        }
        let ids = (&*store).fifo_entry_ids();
        if cap > 0 && valid_span(out_ids, cap) && disjoint_slices(out_ids, cap, store, 1) {
            let n = ids.len().min(cap);
            if let Some(dst) = slice_from_raw_mut(out_ids, n) {
                dst.copy_from_slice(&ids[..n]);
            }
        }
        ids.len()
    })
}

/// Inspect an active entry's key, insertion order, occurrence_count, and revision count.
/// Returns `1` on success, `-2` if buffer too small (writing required sizes), `0` if invalid entry,
/// `-1` on invalid pointers/alignment.
///
/// # Safety
/// All non-null output pointers must be aligned.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_get_entry_info(
    store: *const EpisodicStore,
    entry_id: usize,
    out_key_dtype: *mut u8,
    out_key_shape: *mut usize,
    key_shape_cap: usize,
    out_key_ndim: *mut usize,
    out_key_bytes: *mut u8,
    key_bytes_cap: usize,
    out_key_nbytes: *mut usize,
    out_insertion: *mut u64,
    out_occ_count: *mut u64,
    out_rev_count: *mut usize,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store)
            || !valid_ptr(out_key_dtype)
            || !valid_ptr(out_key_ndim)
            || !valid_ptr(out_key_nbytes)
            || !valid_ptr(out_insertion)
            || !valid_ptr(out_occ_count)
            || !valid_ptr(out_rev_count)
            || (key_shape_cap > 0 && !valid_span(out_key_shape, key_shape_cap))
            || (key_bytes_cap > 0 && !valid_span(out_key_bytes, key_bytes_cap))
        {
            return -1;
        }
        let s = &*store;
        let Some(Some(entry)) = s.entries.get(entry_id) else {
            return 0;
        };
        *out_key_dtype = entry.key.dtype_tag;
        *out_key_ndim = entry.key.shape.len();
        *out_key_nbytes = entry.key.bytes.len();
        *out_insertion = entry.insertion;
        *out_occ_count = entry.occurrence_count;
        *out_rev_count = entry.revisions.len();
        if entry.key.shape.len() > key_shape_cap || entry.key.bytes.len() > key_bytes_cap {
            return -2;
        }
        if !entry.key.shape.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_key_shape, entry.key.shape.len()) else {
                return -1;
            };
            dst.copy_from_slice(&entry.key.shape);
        }
        if !entry.key.bytes.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_key_bytes, entry.key.bytes.len()) else {
                return -1;
            };
            dst.copy_from_slice(&entry.key.bytes);
        }
        1
    })
}

/// Inspect revision `rev_idx` (or latest when `rev_idx == usize::MAX`) of active `entry_id`.
///
/// # Safety
/// All non-null output pointers must be aligned.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_get_entry_rev(
    store: *const EpisodicStore,
    entry_id: usize,
    rev_idx: usize,
    out_val_dtype: *mut u8,
    out_val_shape: *mut usize,
    val_shape_cap: usize,
    out_val_ndim: *mut usize,
    out_val_bytes: *mut u8,
    val_bytes_cap: usize,
    out_val_nbytes: *mut usize,
    out_meta: *mut EpisodicRevisionMeta,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store)
            || !valid_ptr(out_val_dtype)
            || !valid_ptr(out_val_ndim)
            || !valid_ptr(out_val_nbytes)
            || !valid_ptr(out_meta)
            || (val_shape_cap > 0 && !valid_span(out_val_shape, val_shape_cap))
            || (val_bytes_cap > 0 && !valid_span(out_val_bytes, val_bytes_cap))
        {
            return -1;
        }
        let s = &*store;
        let Some(Some(entry)) = s.entries.get(entry_id) else {
            return 0;
        };
        let rev = if rev_idx == usize::MAX {
            entry.revisions.last()
        } else {
            entry.revisions.get(rev_idx)
        };
        let Some(rev) = rev else {
            return 0;
        };
        *out_val_dtype = rev.val_dtype_tag;
        *out_val_ndim = rev.val_shape.len();
        *out_val_nbytes = rev.val_bytes.len();
        *out_meta = EpisodicRevisionMeta {
            timestamp: rev.timestamp,
            version: rev.version,
            occurrence: rev.occurrence,
            sequence: rev.sequence,
            insertion: entry.insertion,
            entry_id,
        };
        if rev.val_shape.len() > val_shape_cap || rev.val_bytes.len() > val_bytes_cap {
            return -2;
        }
        if !rev.val_shape.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_shape, rev.val_shape.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_shape);
        }
        if !rev.val_bytes.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_bytes, rev.val_bytes.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_bytes);
        }
        1
    })
}

/// Read the key of the most recently evicted fact (from the last `shrf_episodic_write`).
///
/// # Safety
/// Output pointers must be valid.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_last_evicted_key(
    store: *const EpisodicStore,
    out_key_dtype: *mut u8,
    out_key_shape: *mut usize,
    key_shape_cap: usize,
    out_key_ndim: *mut usize,
    out_key_bytes: *mut u8,
    key_bytes_cap: usize,
    out_key_nbytes: *mut usize,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store)
            || !valid_ptr(out_key_dtype)
            || !valid_ptr(out_key_ndim)
            || !valid_ptr(out_key_nbytes)
            || (key_shape_cap > 0 && !valid_span(out_key_shape, key_shape_cap))
            || (key_bytes_cap > 0 && !valid_span(out_key_bytes, key_bytes_cap))
        {
            return -1;
        }
        let Some(ev) = (&*store).last_evicted.as_ref() else {
            return 0;
        };
        *out_key_dtype = ev.key.dtype_tag;
        *out_key_ndim = ev.key.shape.len();
        *out_key_nbytes = ev.key.bytes.len();
        if ev.key.shape.len() > key_shape_cap || ev.key.bytes.len() > key_bytes_cap {
            return -2;
        }
        if !ev.key.shape.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_key_shape, ev.key.shape.len()) else {
                return -1;
            };
            dst.copy_from_slice(&ev.key.shape);
        }
        if !ev.key.bytes.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_key_bytes, ev.key.bytes.len()) else {
                return -1;
            };
            dst.copy_from_slice(&ev.key.bytes);
        }
        1
    })
}

/// Read revision `rev_idx` from the last evicted (`source == 0`), pruned (`source == 1`), or erased (`source == 2`) buffer.
///
/// # Safety
/// Output pointers must be valid.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_last_removed_rev(
    store: *const EpisodicStore,
    source: u8,
    rev_idx: usize,
    out_val_dtype: *mut u8,
    out_val_shape: *mut usize,
    val_shape_cap: usize,
    out_val_ndim: *mut usize,
    out_val_bytes: *mut u8,
    val_bytes_cap: usize,
    out_val_nbytes: *mut usize,
    out_meta: *mut EpisodicRevisionMeta,
) -> i32 {
    ffi_guard!(-1, {
        if !valid_ptr(store)
            || !valid_ptr(out_val_dtype)
            || !valid_ptr(out_val_ndim)
            || !valid_ptr(out_val_nbytes)
            || !valid_ptr(out_meta)
            || (val_shape_cap > 0 && !valid_span(out_val_shape, val_shape_cap))
            || (val_bytes_cap > 0 && !valid_span(out_val_bytes, val_bytes_cap))
        {
            return -1;
        }
        let s = &*store;
        let (ins, rev_opt) = match source {
            0 => match s.last_evicted.as_ref() {
                Some(ev) => (ev.insertion, ev.revisions.get(rev_idx)),
                None => return 0,
            },
            1 => (
                0,
                if rev_idx == 0 {
                    s.last_pruned.as_ref()
                } else {
                    None
                },
            ),
            2 => (0, s.last_erased.get(rev_idx)),
            _ => return -1,
        };
        let Some(rev) = rev_opt else {
            return 0;
        };
        *out_val_dtype = rev.val_dtype_tag;
        *out_val_ndim = rev.val_shape.len();
        *out_val_nbytes = rev.val_bytes.len();
        *out_meta = EpisodicRevisionMeta {
            timestamp: rev.timestamp,
            version: rev.version,
            occurrence: rev.occurrence,
            sequence: rev.sequence,
            insertion: ins,
            entry_id: 0,
        };
        if rev.val_shape.len() > val_shape_cap || rev.val_bytes.len() > val_bytes_cap {
            return -2;
        }
        if !rev.val_shape.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_shape, rev.val_shape.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_shape);
        }
        if !rev.val_bytes.is_empty() {
            let Some(dst) = slice_from_raw_mut(out_val_bytes, rev.val_bytes.len()) else {
                return -1;
            };
            dst.copy_from_slice(&rev.val_bytes);
        }
        1
    })
}

/// Restore a single fact with its initial revision (additional revisions appended via `shrf_episodic_restore_rev`).
/// Returns `entry_id` on success, or `usize::MAX` on error.
///
/// # Safety
/// Buffers must be valid.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_restore_fact_begin(
    store: *mut EpisodicStore,
    key_dtype_tag: u8,
    key_shape: *const usize,
    key_ndim: usize,
    key_bytes: *const u8,
    key_nbytes: usize,
    insertion: u64,
    occurrence_count: u64,
    val_dtype_tag: u8,
    val_shape: *const usize,
    val_ndim: usize,
    val_bytes: *const u8,
    val_nbytes: usize,
    timestamp: i64,
    version: u64,
    occurrence: u64,
    sequence: u64,
) -> usize {
    ffi_guard!(usize::MAX, {
        if !valid_ptr(store)
            || !valid_span(key_shape, key_ndim)
            || !valid_span(key_bytes, key_nbytes)
            || !valid_span(val_shape, val_ndim)
            || !valid_span(val_bytes, val_nbytes)
        {
            return usize::MAX;
        }
        let (Some(ks), Some(kb), Some(vs), Some(vb)) = (
            slice_from_raw(key_shape, key_ndim),
            slice_from_raw(key_bytes, key_nbytes),
            slice_from_raw(val_shape, val_ndim),
            slice_from_raw(val_bytes, val_nbytes),
        ) else {
            return usize::MAX;
        };
        let s = &mut *store;
        let rev = Revision {
            val_dtype_tag,
            val_shape: vs.to_vec(),
            val_bytes: vb.to_vec(),
            timestamp,
            version,
            occurrence,
            sequence,
        };
        if !s.restore_fact(
            ExactKey {
                dtype_tag: key_dtype_tag,
                shape: ks.to_vec(),
                bytes: kb.to_vec(),
            },
            insertion,
            occurrence_count,
            vec![rev],
        ) {
            return usize::MAX;
        }
        s.tail.unwrap_or(usize::MAX)
    })
}

/// Append a subsequent revision to an entry created by `shrf_episodic_restore_fact_begin`.
///
/// # Safety
/// Buffers must be valid.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shrf_episodic_restore_fact_rev(
    store: *mut EpisodicStore,
    entry_id: usize,
    val_dtype_tag: u8,
    val_shape: *const usize,
    val_ndim: usize,
    val_bytes: *const u8,
    val_nbytes: usize,
    timestamp: i64,
    version: u64,
    occurrence: u64,
    sequence: u64,
) -> bool {
    ffi_guard!(false, {
        if !valid_ptr(store)
            || !valid_span(val_shape, val_ndim)
            || !valid_span(val_bytes, val_nbytes)
        {
            return false;
        }
        let s = &mut *store;
        let Some(Some(entry)) = s.entries.get_mut(entry_id) else {
            return false;
        };
        if let Some(max_revs) = s.revisions_per_key {
            if entry.revisions.len() >= max_revs {
                return false;
            }
        }
        let (Some(vs), Some(vb)) = (
            slice_from_raw(val_shape, val_ndim),
            slice_from_raw(val_bytes, val_nbytes),
        ) else {
            return false;
        };
        entry.revisions.push(Revision {
            val_dtype_tag,
            val_shape: vs.to_vec(),
            val_bytes: vb.to_vec(),
            timestamp,
            version,
            occurrence,
            sequence,
        });
        s.revision_count += 1;
        true
    })
}

/// Set `next_sequence` after restoring facts from a snapshot.
///
/// # Safety
/// `store` must be valid.
#[no_mangle]
pub unsafe extern "C" fn shrf_episodic_set_next_sequence(
    store: *mut EpisodicStore,
    next_sequence: u64,
) {
    ffi_guard!((), {
        if valid_ptr(store) {
            (&mut *store).set_next_sequence(next_sequence);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_key(vals: &[f32]) -> ExactKey {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        ExactKey {
            dtype_tag: DTYPE_F32,
            shape: vec![vals.len()],
            bytes,
        }
    }

    #[test]
    fn siphash13_keyed_independence_and_exact_signed_zero_identity() {
        let mut store = EpisodicStore::with_seed(16, None, 0x1111_2222, 0x3333_4444).unwrap();
        let pos_zero = f32_key(&[0.0f32]);
        let neg_zero = f32_key(&[-0.0f32]);
        assert_ne!(pos_zero.bytes, neg_zero.bytes);

        store.write(
            pos_zero.clone(),
            4,
            vec![1],
            1i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        store.write(
            neg_zero.clone(),
            4,
            vec![1],
            2i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        assert_eq!(store.len(), 2);

        let r1_bytes = store
            .recall_exact(pos_zero.dtype_tag, &pos_zero.shape, &pos_zero.bytes, -1)
            .unwrap()
            .2
            .val_bytes
            .clone();
        let r2_bytes = store
            .recall_exact(neg_zero.dtype_tag, &neg_zero.shape, &neg_zero.bytes, -1)
            .unwrap()
            .2
            .val_bytes
            .clone();
        assert_eq!(r1_bytes, 1i64.to_le_bytes());
        assert_eq!(r2_bytes, 2i64.to_le_bytes());

        // Different OS-seeded stores produce different hashes for the same key
        let s_a = EpisodicStore::new(16, None).unwrap();
        let s_b = EpisodicStore::new(16, None).unwrap();
        let h_a = s_a
            .hash_mode()
            .hash_key(pos_zero.dtype_tag, &pos_zero.shape, &pos_zero.bytes);
        let h_b = s_b
            .hash_mode()
            .hash_key(pos_zero.dtype_tag, &pos_zero.shape, &pos_zero.bytes);
        assert_ne!(h_a, h_b);
    }

    #[test]
    fn fifo_eviction_revisions_backward_shift_delete_and_simd_approx() {
        let mut store = EpisodicStore::with_seed(3, Some(2), 7, 13).unwrap();
        let k0 = f32_key(&[1.0, 0.0, 0.0, 0.0]);
        let k1 = f32_key(&[0.0, 1.0, 0.0, 0.0]);
        let k2 = f32_key(&[0.0, 0.0, 1.0, 0.0]);
        let k3 = f32_key(&[0.95, 0.05, 0.0, 0.0]);

        store.write(
            k0.clone(),
            4,
            vec![1],
            10i64.to_le_bytes().to_vec(),
            Some(100),
            None,
        );
        store.write(
            k0.clone(),
            4,
            vec![1],
            11i64.to_le_bytes().to_vec(),
            Some(101),
            None,
        );
        // 3rd write prunes occurrence 1 (revisions_per_key = 2)
        let m_prune = store.write(
            k0.clone(),
            4,
            vec![1],
            12i64.to_le_bytes().to_vec(),
            Some(102),
            None,
        );
        assert_eq!(m_prune.did_prune, 1);
        assert!(store
            .recall_exact(k0.dtype_tag, &k0.shape, &k0.bytes, 1)
            .is_none());
        assert!(store
            .recall_exact(k0.dtype_tag, &k0.shape, &k0.bytes, 2)
            .is_some());

        store.write(
            k1.clone(),
            4,
            vec![1],
            20i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        store.write(
            k2.clone(),
            4,
            vec![1],
            30i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        assert_eq!(store.len(), 3);

        // Inserting k3 evicts k0 (oldest FIFO key, even though k0 was revised!)
        let m_ev = store.write(
            k3.clone(),
            4,
            vec![1],
            40i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        assert_eq!(m_ev.did_evict, 1);
        assert_eq!(m_ev.evicted_revisions, 2);
        assert!(store
            .recall_exact(k0.dtype_tag, &k0.shape, &k0.bytes, -1)
            .is_none());
        assert_eq!(store.len(), 3);

        // SIMD cosine recall finds k3 as nearest to [1, 0, 0, 0]
        let hits = store.recall_approx(&[1.0, 0.0, 0.0, 0.0], 2, None, true);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].1 < 0.01);
        let (_, _, r) = store
            .recall_exact(k3.dtype_tag, &k3.shape, &k3.bytes, -1)
            .unwrap();
        assert_eq!(r.val_bytes, 40i64.to_le_bytes());

        // Erase k1 and verify k2 and k3 remain reachable after backward-shift deletion
        assert_eq!(store.erase(k1.dtype_tag, &k1.shape, &k1.bytes, None), 1);
        assert_eq!(store.len(), 2);
        assert!(store
            .recall_exact(k2.dtype_tag, &k2.shape, &k2.bytes, -1)
            .is_some());
        assert!(store
            .recall_exact(k3.dtype_tag, &k3.shape, &k3.bytes, -1)
            .is_some());
    }

    #[test]
    fn keyed_siphash_defeats_adversarial_deterministic_fnv_collisions() {
        // Craft 256 distinct keys that ALL collide into bucket 0 of a 512-slot FNV-1a table!
        let cap = 256usize;
        let mut det =
            EpisodicStore::with_hash_mode(cap, None, HashMode::DeterministicFnv1a).unwrap();
        let mut rand_store = EpisodicStore::new(cap, None).unwrap();
        let mask = (det.table_capacity() - 1) as u64;

        let mut adv_keys = Vec::with_capacity(cap);
        let mut nonce = 0u64;
        while adv_keys.len() < cap {
            let bytes = nonce.to_le_bytes().to_vec();
            let h = HashMode::DeterministicFnv1a.hash_key(4, &[1], &bytes);
            if (h & mask) == 0 {
                adv_keys.push(ExactKey {
                    dtype_tag: 4,
                    shape: vec![1],
                    bytes,
                });
            }
            nonce += 1;
        }

        for (i, k) in adv_keys.iter().enumerate() {
            det.write(
                k.clone(),
                4,
                vec![1],
                (i as u64).to_le_bytes().to_vec(),
                None,
                None,
            );
            rand_store.write(
                k.clone(),
                4,
                vec![1],
                (i as u64).to_le_bytes().to_vec(),
                None,
                None,
            );
        }
        for k in &adv_keys {
            assert!(det
                .recall_exact(k.dtype_tag, &k.shape, &k.bytes, -1)
                .is_some());
            assert!(rand_store
                .recall_exact(k.dtype_tag, &k.shape, &k.bytes, -1)
                .is_some());
        }

        let st_det = det.stats();
        let st_rand = rand_store.stats();
        let avg_det = st_det.total_probes as f64 / st_det.total_lookups as f64;
        let avg_rand = st_rand.total_probes as f64 / st_rand.total_lookups as f64;
        // Deterministic FNV collapses to O(N) probes (~65+ mean, 256 max); keyed SipHash stays O(1) (~1.3)!
        assert!(
            avg_det > 50.0,
            "expected adversarial collapse on FNV: {avg_det}"
        );
        assert!(
            avg_rand < 4.0,
            "expected O(1) probes on keyed SipHash: {avg_rand}"
        );
        assert!(st_det.max_probe_len >= 200);
        assert!(st_rand.max_probe_len < 20);
    }

    #[test]
    fn mixed_dim_eviction_and_reinsertion_preserves_fallback_recall() {
        let mut store = EpisodicStore::with_seed(8, None, 101, 202).unwrap();
        let k_dim4 = f32_key(&[1.0, 0.0, 0.0, 0.0]);
        let k_dim6_a = f32_key(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let k_dim6_b = f32_key(&[0.8, 0.6, 0.0, 0.0, 0.0, 0.0]);

        // k_dim4 sets dense_dim = 4; k_dim6_a lands in f32_fallback
        store.write(
            k_dim4.clone(),
            4,
            vec![1],
            1i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        store.write(
            k_dim6_a.clone(),
            4,
            vec![1],
            2i64.to_le_bytes().to_vec(),
            None,
            None,
        );
        // Erasing k_dim4 empties dense index (dense_dim -> 0) while k_dim6_a remains in fallback
        assert_eq!(
            store.erase(k_dim4.dtype_tag, &k_dim4.shape, &k_dim4.bytes, None),
            1
        );
        // Inserting k_dim6_b sets dense_dim = 6; recall_approx must still scan both dense AND fallback!
        store.write(
            k_dim6_b.clone(),
            4,
            vec![1],
            3i64.to_le_bytes().to_vec(),
            None,
            None,
        );

        let hits = store.recall_approx(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, None, true);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].1 < 1e-6); // exact match k_dim6_a from fallback!
        assert!((hits[1].1 - 0.2).abs() < 1e-5); // k_dim6_b from dense index!
    }
}
