//! Shared persistent worker thread pool for CPU SIMD matvec/batch execution.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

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

struct PoolShared {
    task: UnsafeCell<PoolTask>,
    gen: AtomicUsize,
    remaining: AtomicUsize,
    sleeping: AtomicUsize,
    sleep_mu: Mutex<()>,
    sleep_cv: Condvar,
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

pub(crate) struct MatvecPool {
    pub(crate) max_threads: usize,
    dispatch_mu: Mutex<()>,
    shared: Arc<PoolShared>,
}

impl MatvecPool {
    pub(crate) fn global() -> &'static Self {
        static POOL: OnceLock<MatvecPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let max_threads = std::thread::available_parallelism()
                .map_or(2, |p| p.get())
                .clamp(1, 8);
            let shared = Arc::new(PoolShared {
                task: UnsafeCell::new(PoolTask::default()),
                gen: AtomicUsize::new(0),
                remaining: AtomicUsize::new(0),
                sleeping: AtomicUsize::new(0),
                sleep_mu: Mutex::new(()),
                sleep_cv: Condvar::new(),
            });
            for wid in 1..max_threads {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let mut seen_gen = 0usize;
                    loop {
                        let mut next_gen = s.gen.load(Ordering::Acquire);
                        if next_gen == seen_gen {
                            for _ in 0..2000 {
                                std::hint::spin_loop();
                                next_gen = s.gen.load(Ordering::Acquire);
                                if next_gen != seen_gen {
                                    break;
                                }
                            }
                        }
                        if next_gen == seen_gen {
                            s.sleeping.fetch_add(1, Ordering::SeqCst);
                            let mut guard = s.sleep_mu.lock().unwrap();
                            loop {
                                next_gen = s.gen.load(Ordering::SeqCst);
                                if next_gen != seen_gen {
                                    break;
                                }
                                guard = s.sleep_cv.wait(guard).unwrap();
                            }
                            drop(guard);
                            s.sleeping.fetch_sub(1, Ordering::SeqCst);
                        }
                        seen_gen = next_gen;
                        let task = unsafe { *s.task.get() };
                        if wid < task.active_threads {
                            unsafe { (task.fn_ptr)(task.ctx, wid, task.active_threads) };
                            s.remaining.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                });
            }
            MatvecPool {
                max_threads,
                dispatch_mu: Mutex::new(()),
                shared,
            }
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
        let _guard = self.dispatch_mu.lock().unwrap();
        let s = &self.shared;
        unsafe {
            *s.task.get() = PoolTask {
                fn_ptr: call::<F>,
                ctx: (&f as *const F).cast(),
                active_threads: n_threads,
            };
        }
        s.remaining.store(n_threads - 1, Ordering::Release);
        let next_gen = s.gen.load(Ordering::Relaxed).wrapping_add(1);
        s.gen.store(next_gen, Ordering::SeqCst);
        if s.sleeping.load(Ordering::SeqCst) > 0 {
            let _sl = s.sleep_mu.lock().unwrap();
            s.sleep_cv.notify_all();
        }
        f(0, n_threads);
        while s.remaining.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}
