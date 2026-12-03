//! Zero-dependency C ABI (`cdylib`) for calling `anotheropencc` from Python (`ctypes`), C, Go, etc.

#[cfg(unix)]
use crate::MmapFile;
use crate::{Converter, Direction, Scratch};
use std::slice;
use std::sync::Mutex;

/// Opaque handle owning the `mmap`'d model, a borrowed `Converter`, and a thread-safe reusable scratch.
///
/// Field drop order matters: `converter` borrows from `mmap`, so `converter` MUST be declared first.
pub struct AoccHandle {
    converter: Converter<'static>,
    state: Mutex<(Scratch, String)>,
    #[cfg(unix)]
    _mmap: MmapFile,
    #[cfg(not(unix))]
    _bytes: Vec<u8>,
}

#[inline]
fn parse_dir(direction: u32) -> Option<Direction> {
    match direction {
        0 => Some(Direction::S2Hk),
        1 => Some(Direction::Hk2S),
        _ => None,
    }
}

/// Open and `mmap` an `.aocc` model file. Returns null on error.
///
/// # Safety
/// The path pointer must address path_len readable bytes and identify a trusted AOCC model.
#[no_mangle]
pub unsafe extern "C" fn aocc_open(path_ptr: *const u8, path_len: usize) -> *mut AoccHandle {
    if path_ptr.is_null() || path_len == 0 {
        return std::ptr::null_mut();
    }
    let path_bytes = slice::from_raw_parts(path_ptr, path_len);
    let Ok(path_str) = std::str::from_utf8(path_bytes) else {
        return std::ptr::null_mut();
    };
    #[cfg(unix)]
    let Ok(mmap) = MmapFile::open(path_str) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `mmap.as_bytes()` points to a POSIX mmap mapping whose address never moves,
    // and `_mmap` outlives `converter` (declared after `converter` in `AoccHandle`).
    #[cfg(not(unix))]
    let Ok(storage) = std::fs::read(path_str) else {
        return std::ptr::null_mut();
    };
    #[cfg(not(unix))]
    let bytes: &'static [u8] = std::mem::transmute(storage.as_slice());
    #[cfg(unix)]
    let bytes: &'static [u8] = std::mem::transmute(mmap.as_bytes());
    let Ok(converter) = Converter::from_bytes(bytes) else {
        return std::ptr::null_mut();
    };
    let handle = Box::new(AoccHandle {
        converter,
        state: Mutex::new((Scratch::default(), String::with_capacity(4096))),
        #[cfg(unix)]
        _mmap: mmap,
        #[cfg(not(unix))]
        _bytes: storage,
    });
    Box::into_raw(handle)
}

/// Close and free an `AoccHandle`. Safe to call with null.
///
/// # Safety
/// Pass null or a live handle returned by aocc_open. Finish all calls before closing it once.
#[no_mangle]
pub unsafe extern "C" fn aocc_close(handle: *mut AoccHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Convert a single UTF-8 string into a caller-provided buffer.
///
/// Returns:
/// - `0`: success (`*out_len` bytes written to `out_buf`)
/// - `1`: `out_cap` too small (`*out_len` set to required byte length)
/// - `-1`: invalid argument or UTF-8 error
///
/// # Safety
/// The handle must be live. Input must be readable and outputs writable for their specified sizes, with no overlapping buffers.
#[no_mangle]
pub unsafe extern "C" fn aocc_convert(
    handle: *mut AoccHandle,
    direction: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if handle.is_null() || out_len.is_null() || (in_len > 0 && in_ptr.is_null()) {
        return -1;
    }
    let Some(dir) = parse_dir(direction) else {
        return -1;
    };
    let input = if in_len == 0 {
        ""
    } else {
        match std::str::from_utf8(slice::from_raw_parts(in_ptr, in_len)) {
            Ok(s) => s,
            Err(_) => return -1,
        }
    };

    let h = &*handle;
    let Ok(mut guard) = h.state.lock() else {
        return -1;
    };
    let (ref mut scratch, ref mut out) = *guard;
    h.converter.convert_into(input, dir, scratch, out);

    let req = out.len();
    *out_len = req;
    if req > out_cap {
        return 1;
    }
    if req > 0 && !out_buf.is_null() {
        std::ptr::copy_nonoverlapping(out.as_ptr(), out_buf, req);
    }
    0
}

/// Convert a batch of UTF-8 strings delimited by `sep` (e.g. `0` for NUL or `b'\n'`) in a single FFI call.
///
/// Each segment is converted independently so sentence boundaries (`BOS`/`EOS`) are preserved.
/// Allocates the output buffer in Rust; caller MUST free it with `aocc_free_buf(out_ptr, out_len)`.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// The handle must be live, the input readable for in_len bytes and both output pointers writable and distinct.
#[no_mangle]
pub unsafe extern "C" fn aocc_convert_delimited(
    handle: *mut AoccHandle,
    direction: u32,
    sep: u8,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if handle.is_null()
        || out_ptr.is_null()
        || out_len.is_null()
        || (in_len > 0 && in_ptr.is_null())
    {
        return -1;
    }
    let Some(dir) = parse_dir(direction) else {
        return -1;
    };
    let input = if in_len == 0 {
        ""
    } else {
        match std::str::from_utf8(slice::from_raw_parts(in_ptr, in_len)) {
            Ok(s) => s,
            Err(_) => return -1,
        }
    };

    let h = &*handle;
    let Ok(mut guard) = h.state.lock() else {
        return -1;
    };
    let (ref mut scratch, ref mut tmp) = *guard;

    let mut result = Vec::<u8>::with_capacity(in_len + 64);
    let sep_char = sep as char;
    let mut first = true;
    for seg in input.split(sep_char) {
        if !first {
            result.push(sep);
        }
        first = false;
        h.converter.convert_into(seg, dir, scratch, tmp);
        result.extend_from_slice(tmp.as_bytes());
    }

    let mut boxed = result.into_boxed_slice();
    *out_len = boxed.len();
    *out_ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    0
}

/// Free a buffer returned by `aocc_convert_delimited`.
///
/// # Safety
/// Pass the exact pointer and length returned by aocc_convert_delimited once, or a null pointer.
#[no_mangle]
pub unsafe extern "C" fn aocc_free_buf(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
    }
}
