//! Shared C-ABI safety helpers: panic boundary guards, slice/pointer validation,
//! buffer disjointness checks, and fallible allocations.
use std::mem::size_of;
use std::slice;

/// Wrap an `extern "C"` function body so a Rust panic can never unwind across FFI.
macro_rules! ffi_guard {
    ($fallback:expr, $body:block) => {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)).unwrap_or($fallback)
    };
}
pub(crate) use ffi_guard;

/// Check that `(ptr, len)` satisfies Rust's `slice::from_raw_parts` preconditions
/// (non-null, properly aligned, byte size `<= isize::MAX`, no address wraparound).
#[inline]
pub fn valid_span<T>(ptr: *const T, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return false;
    }
    let Some(bytes) = len.checked_mul(size_of::<T>()) else {
        return false;
    };
    if bytes > isize::MAX as usize {
        return false;
    }
    (ptr as usize).checked_add(bytes).is_some()
}

/// Check that a single pointer is non-null, aligned, and does not wrap the address space.
#[inline]
pub fn valid_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && ptr.is_aligned() && (ptr as usize).checked_add(size_of::<T>()).is_some()
}

/// Construct a validated shared slice from raw C-ABI pointer and element count.
///
/// # Safety
/// Caller must ensure that if `len > 0`, `ptr` points to `len` initialized readable `T`
/// values for `'a` and is not concurrently mutated.
#[inline]
pub unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if !valid_span(ptr, len) {
        return None;
    }
    Some(slice::from_raw_parts(ptr, len))
}

/// Construct a validated exclusive mutable slice from raw C-ABI pointer and element count.
///
/// # Safety
/// Caller must ensure that if `len > 0`, `ptr` points to `len` writable, non-aliased `T`
/// values for `'a`.
#[inline]
pub unsafe fn slice_from_raw_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        return Some(&mut []);
    }
    if !valid_span(ptr as *const T, len) {
        return None;
    }
    Some(slice::from_raw_parts_mut(ptr, len))
}

/// Return `true` iff `[a, a + a_bytes)` and `[b, b + b_bytes)` do not overlap.
#[inline]
pub fn disjoint_bytes(a: *const u8, a_bytes: usize, b: *const u8, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return true;
    }
    let a0 = a as usize;
    let b0 = b as usize;
    let (Some(a1), Some(b1)) = (a0.checked_add(a_bytes), b0.checked_add(b_bytes)) else {
        return false;
    };
    a1 <= b0 || b1 <= a0
}

/// Typed disjointness check between two C-ABI buffers `(a, a_len)` and `(b, b_len)`.
#[inline]
pub fn disjoint_slices<T, U>(a: *const T, a_len: usize, b: *const U, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return true;
    }
    let (Some(ab), Some(bb)) = (
        a_len.checked_mul(size_of::<T>()),
        b_len.checked_mul(size_of::<U>()),
    ) else {
        return false;
    };
    disjoint_bytes(a as *const u8, ab, b as *const u8, bb)
}

/// Fallible allocation of a `Vec<T>` filled with `val`, returning `None` on OOM or overflow.
pub fn try_vec_filled<T: Copy>(len: usize, val: T) -> Option<Vec<T>> {
    let bytes = len.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, val);
    Some(v)
}

/// Fallible reservation of an empty `Vec<T>` with capacity `cap`.
pub fn try_vec_with_capacity<T>(cap: usize) -> Option<Vec<T>> {
    let bytes = cap.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(cap).ok()?;
    Some(v)
}
