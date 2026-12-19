//! Shared persistent worker thread pool for CPU SIMD matvec/batch execution.
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

const STATE_IDLE: u8 = 0;
const STATE_READY: u8 = 1;
const STATE_SLEEPING: u8 = 2;
const STATE_SHUTDOWN: u8 = 3;

#[derive(Clone, Copy)]
struct PoolTask {
    fn_ptr: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    active_threads: usize,
}

impl Default for PoolTask {
    fn default() -> Self {
        unsafe fn noop(_: *const (), _: usize, _: usize) {}
        Self {
            fn_ptr: noop,
            ctx: std::ptr::null(),
            active_threads: 0,
        }
    }
}

/// Per-worker cache-line-isolated dispatch slot.
///
/// Ownership protocol (single dispatcher serialized by `MatvecPool::dispatch_mu`,
/// single dedicated worker thread):
/// - While `state` is `STATE_IDLE` or `STATE_SLEEPING`, the worker never accesses `task`,
///   giving the dispatcher exclusive access to write `task`.
/// - The dispatcher writes `task` and transitions `state` to `STATE_READY` via `AcqRel` swap,
///   waking the worker's condvar only if the previous state was `STATE_SLEEPING`.
/// - The worker observes `STATE_READY` via `Acquire`, copies and executes `task`, and
///   publishes `STATE_IDLE` via `Release`.
/// - `JoinGuard` waits until every dispatched slot leaves `STATE_READY` via `Acquire`
///   (even if `f(0, n_threads)` unwinds), establishing a strict happens-before edge before
///   `parallel_for` returns or destroys stack state.
/// - Inactive workers (`wid >= n_threads`) are never touched or awakened.
#[repr(align(64))]
struct WorkerSlot {
    task: UnsafeCell<PoolTask>,
    state: AtomicU8,
    panicked: AtomicBool,
    sleep_mu: Mutex<()>,
    sleep_cv: Condvar,
}

unsafe impl Sync for WorkerSlot {}
unsafe impl Send for WorkerSlot {}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            task: UnsafeCell::new(PoolTask::default()),
            state: AtomicU8::new(STATE_IDLE),
            panicked: AtomicBool::new(false),
            sleep_mu: Mutex::new(()),
            sleep_cv: Condvar::new(),
        }
    }
}

struct PoolShared {
    slots: Box<[WorkerSlot]>,
}

struct JoinGuard<'a> {
    slots: &'a [WorkerSlot],
}

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        for slot in self.slots {
            let mut spins = 0u32;
            while slot.state.load(Ordering::Acquire) == STATE_READY {
                if spins < 2048 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

pub(crate) struct MatvecPool {
    pub(crate) max_threads: usize,
    dispatch_mu: Mutex<()>,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl MatvecPool {
    pub(crate) fn new(max_threads: usize) -> Self {
        let max_threads = max_threads.clamp(1, 64);
        let worker_count = max_threads - 1;
        let slots: Box<[WorkerSlot]> = (0..worker_count).map(|_| WorkerSlot::new()).collect();
        let shared = Arc::new(PoolShared { slots });
        let mut handles = Vec::with_capacity(worker_count);

        for slot_idx in 0..worker_count {
            let wid = slot_idx + 1;
            let s = Arc::clone(&shared);
            let handle = std::thread::spawn(move || {
                let slot = &s.slots[slot_idx];
                loop {
                    let mut st = slot.state.load(Ordering::Acquire);
                    if st == STATE_IDLE {
                        for _ in 0..2000 {
                            std::hint::spin_loop();
                            st = slot.state.load(Ordering::Acquire);
                            if st != STATE_IDLE {
                                break;
                            }
                        }
                    }
                    if st == STATE_IDLE {
                        let mut guard = slot.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                        match slot.state.compare_exchange(
                            STATE_IDLE,
                            STATE_SLEEPING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => loop {
                                st = slot.state.load(Ordering::Acquire);
                                if st != STATE_SLEEPING {
                                    break;
                                }
                                guard =
                                    slot.sleep_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            },
                            Err(cur) => {
                                st = cur;
                            }
                        }
                        drop(guard);
                    }
                    if st == STATE_SHUTDOWN {
                        break;
                    }
                    debug_assert_eq!(st, STATE_READY);
                    let task = unsafe { *slot.task.get() };
                    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                        (task.fn_ptr)(task.ctx, wid, task.active_threads);
                    }));
                    if res.is_err() {
                        slot.panicked.store(true, Ordering::Relaxed);
                    }
                    slot.state.store(STATE_IDLE, Ordering::Release);
                }
            });
            handles.push(handle);
        }

        Self {
            max_threads,
            dispatch_mu: Mutex::new(()),
            shared,
            handles,
        }
    }

    fn resolve_threads(env_override: Option<&str>, available: usize) -> usize {
        let requested = env_override
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(available);
        requested.clamp(1, 64)
    }

    pub(crate) fn global() -> &'static Self {
        static POOL: OnceLock<MatvecPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let env_val = std::env::var("SHRF_NUM_THREADS").ok();
            let available = std::thread::available_parallelism().map_or(2, |p| p.get());
            let max_threads = Self::resolve_threads(env_val.as_deref(), available);
            Self::new(max_threads)
        })
    }

    pub(crate) fn parallel_for<F: Fn(usize, usize) + Sync>(&self, n_threads: usize, f: F) {
        let n_threads = n_threads.min(self.max_threads).max(1);
        if n_threads == 1 {
            f(0, 1);
            return;
        }
        unsafe fn call<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, total: usize) {
            unsafe { (*(ctx as *const F))(tid, total) };
        }
        let _guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let active = n_threads - 1;
        let active_slots = &self.shared.slots[..active];
        let task = PoolTask {
            fn_ptr: call::<F>,
            ctx: (&f as *const F).cast(),
            active_threads: n_threads,
        };

        {
            let _join = JoinGuard {
                slots: active_slots,
            };
            let mut wake_mask = 0u64;
            for (idx, slot) in active_slots.iter().enumerate() {
                slot.panicked.store(false, Ordering::Relaxed);
                unsafe {
                    *slot.task.get() = task;
                }
                if slot.state.swap(STATE_READY, Ordering::AcqRel) == STATE_SLEEPING {
                    wake_mask |= 1u64 << idx;
                }
            }
            if wake_mask != 0 {
                for (idx, slot) in active_slots.iter().enumerate() {
                    if (wake_mask & (1u64 << idx)) != 0 {
                        let _sl = slot.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                        slot.sleep_cv.notify_one();
                    }
                }
            }
            f(0, n_threads);
            // `_join` waits for every active worker to leave `STATE_READY` with `Acquire`.
        }

        let mut worker_panicked = false;
        for slot in active_slots {
            if slot.panicked.swap(false, Ordering::Relaxed) {
                worker_panicked = true;
            }
        }
        if worker_panicked {
            panic!("MatvecPool worker panicked during parallel_for");
        }
    }
}

impl Drop for MatvecPool {
    fn drop(&mut self) {
        let _guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        for slot in self.shared.slots.iter() {
            if slot.state.swap(STATE_SHUTDOWN, Ordering::AcqRel) == STATE_SLEEPING {
                let _sl = slot.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.sleep_cv.notify_one();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    #[test]
    fn parallel_for_stress_alternating_threads() {
        let max_t = std::thread::available_parallelism()
            .map_or(4, |p| p.get())
            .clamp(4, 8);
        let pool = MatvecPool::new(max_t);
        let patterns = [2usize, 3, 4, max_t, 1, max_t, 2, 4, 3];
        const DISPATCHES: usize = 60_000;

        for iter in 0..DISPATCHES {
            let n = patterns[iter % patterns.len()];
            let sum = AtomicU64::new(0);
            let mut per_thread = [0u64; 8];
            let ptr = per_thread.as_mut_ptr() as usize;
            let salt = (iter as u64).wrapping_mul(17).wrapping_add(3);
            pool.parallel_for(n, |tid, total| {
                assert_eq!(total, n);
                assert!(tid < total);
                let val = (tid as u64 + 1).wrapping_mul(salt);
                unsafe {
                    *(ptr as *mut u64).add(tid) = val;
                }
                sum.fetch_add(val, Ordering::Relaxed);
            });
            let expected: u64 = (0..n as u64).map(|t| (t + 1).wrapping_mul(salt)).sum();
            assert_eq!(sum.load(Ordering::Relaxed), expected, "iter={iter} n={n}");
            let slot_sum: u64 = per_thread[..n].iter().sum();
            assert_eq!(slot_sum, expected, "slot mismatch iter={iter} n={n}");
            for &unused in &per_thread[n..max_t] {
                assert_eq!(unused, 0, "inactive worker wrote slot at iter={iter} n={n}");
            }
        }
    }

    #[test]
    fn parallel_for_concurrent_callers_and_sleep_wake() {
        let pool = Arc::new(MatvecPool::new(6));
        let mut callers = Vec::new();
        for cid in 0..4usize {
            let p = Arc::clone(&pool);
            callers.push(std::thread::spawn(move || {
                let schedule = [2, 6, 3, 1, 4, 5, 2, 6];
                for step in 0..3_000usize {
                    if step % 600 == 0 {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    let n = schedule[(step + cid) % schedule.len()];
                    let acc = AtomicU64::new(0);
                    let base = (cid as u64 + 1) * 1000 + step as u64;
                    p.parallel_for(n, |tid, total| {
                        assert_eq!(total, n);
                        acc.fetch_add(base + tid as u64, Ordering::Relaxed);
                    });
                    let expected: u64 = (0..n as u64).map(|t| base + t).sum();
                    assert_eq!(acc.load(Ordering::Relaxed), expected);
                }
            }));
        }
        for c in callers {
            c.join().unwrap();
        }
    }

    #[test]
    fn parallel_for_recovers_from_worker_panic() {
        let pool = MatvecPool::new(4);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(4, |tid, _| {
                if tid == 2 {
                    panic!("intentional test panic");
                }
            });
        }));
        assert!(res.is_err());

        // Pool must still be completely usable after a worker panic (no deadlock or stale flag).
        let sum = AtomicU64::new(0);
        pool.parallel_for(4, |tid, total| {
            assert_eq!(total, 4);
            sum.fetch_add((tid + 1) as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn resolve_threads_scales_above_8_and_respects_env_override() {
        assert_eq!(MatvecPool::resolve_threads(None, 12), 12);
        assert_eq!(MatvecPool::resolve_threads(None, 32), 32);
        assert_eq!(MatvecPool::resolve_threads(None, 128), 64);
        assert_eq!(MatvecPool::resolve_threads(None, 0), 1);
        assert_eq!(MatvecPool::resolve_threads(Some("16"), 12), 16);
        assert_eq!(MatvecPool::resolve_threads(Some(" 4 "), 12), 4);
        assert_eq!(MatvecPool::resolve_threads(Some("0"), 12), 12);
        assert_eq!(MatvecPool::resolve_threads(Some("invalid"), 12), 12);
        assert_eq!(MatvecPool::resolve_threads(Some("999"), 12), 64);

        let pool = MatvecPool::new(12);
        assert_eq!(pool.max_threads, 12);
        let sum = AtomicU64::new(0);
        pool.parallel_for(12, |tid, total| {
            assert_eq!(total, 12);
            sum.fetch_add((tid + 1) as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 78);
    }
}
