//! anotheropencc: Ultra-lightweight, zero-dependency, mmap-friendly bidirectional
//! Simplified <-> Hong Kong Traditional Chinese (Cantonese) converter.
//!
//! - Zero external crates (no tflite, no onnxruntime, no torch).
//! - Supports unified bidirectional `AOCC04` (shared embeddings + `s2hk` + `hk2s`).
//! - Zero-copy borrowed slices directly over an `mmap`'d `.aocc` file.
//! - O(1) flat LUT for 1:1 CJK chars; NEON INT8 2-layer ReLU MLP + hashed n-gram residual on ambiguous chars.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;

const CJK_START: u32 = 0x4E00;
const CJK_END: u32 = 0x9FFF;
const CJK_LEN: usize = (CJK_END - CJK_START + 1) as usize;

const PAD_ID: u16 = 0;
const BOS_ID: u16 = 1;
const EOS_ID: u16 = 2;
const UNK_ID: u16 = 3;
const ENG_ID: u16 = 4;
const NUM_ID: u16 = 5;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Direction {
    S2Hk = 0,
    Hk2S = 1,
}

/// Minimal zero-dependency read-only POSIX mmap wrapper.
pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

extern "C" {
    fn mmap(
        addr: *mut u8,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut u8 = !0usize as *mut u8;

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 256 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file too small"));
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr, self.len);
        }
    }
}

struct DirHead<'a> {
    prepass_1to1: bool,
    early_exit_i32: i32,
    h1: usize,
    h2: usize,
    ngram_buckets: usize,
    ngram_arity: usize,
    ngram_scale: f32,

    cjk_conv_lut: &'a [u32],
    extra_conv: &'a [[u32; 2]],
    amb_meta: &'a [[u16; 2]],
    amb_def_emb: &'a [u16],
    cand_chars: &'a [u32],

    fc1_q: &'a [i8],
    fc1_s: &'a [f32],
    fc1_b: &'a [f32],
    fc2_q: &'a [i8],
    fc2_s: &'a [f32],
    fc2_b: &'a [f32],
    out_q: &'a [i8],
    out_s: &'a [f32],
    out_b: &'a [f32],
    ngram_q: &'a [i8],
}

/// Zero-copy borrowed converter view over an `AOCC04` (or legacy `AOCC03`) byte buffer.
pub struct Converter<'a> {
    vocab_size: usize,
    embed_dim: usize,
    window: usize,

    cjk_emb_lut: &'a [u16],
    extra_emb: &'a [[u32; 2]],
    embed_q: &'a [i8],
    embed_s: &'a [f32],

    s2hk: DirHead<'a>,
    hk2s: Option<DirHead<'a>>,
}

#[inline]
fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn cast_slice<'a, T>(bytes: &'a [u8], offset: usize, count: usize) -> Result<&'a [T], &'static str> {
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("size overflow")?;
    let end = offset.checked_add(byte_len).ok_or("offset overflow")?;
    if end > bytes.len() {
        return Err("truncated AOCC file");
    }
    let ptr = unsafe { bytes.as_ptr().add(offset) };
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err("unaligned slice in AOCC file");
    }
    Ok(unsafe { slice::from_raw_parts(ptr as *const T, count) })
}

#[inline(always)]
fn mix_hash(mut x: u64, mask: u64) -> usize {
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    x ^= x >> 30;
    x = x.wrapping_mul(M2);
    x ^= x >> 27;
    (x & mask) as usize
}

#[inline(always)]
fn compute_ngram_hashes(amb_idx: usize, win: &[u16; 8], mask: u64) -> [usize; 7] {
    const M1: u64 = 0x9E37_79B9_7F4A_7C15;
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    const M3: u64 = 0x94D0_49BB_1331_11EB;
    const M4: u64 = 0x517C_C1B7_2722_0A95;
    let a = amb_idx as u64;
    let l3 = win[1] as u64;
    let l2 = win[2] as u64;
    let l1 = win[3] as u64;
    let r1 = win[4] as u64;
    let r2 = win[5] as u64;
    let r3 = win[6] as u64;
    let am1 = a.wrapping_mul(M1);
    [
        mix_hash(am1 ^ l1.wrapping_mul(M2) ^ 1, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M3) ^ 2, mask),
        mix_hash(am1 ^ l1.wrapping_mul(M2) ^ r1.wrapping_mul(M3) ^ 3, mask),
        mix_hash(am1 ^ l2.wrapping_mul(M4) ^ l1.wrapping_mul(M2) ^ 4, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M3) ^ r2.wrapping_mul(M4) ^ 5, mask),
        mix_hash(am1 ^ l3.wrapping_mul(M3) ^ l2.wrapping_mul(M4) ^ l1.wrapping_mul(M2) ^ 6, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M2) ^ r2.wrapping_mul(M4) ^ r3.wrapping_mul(M3) ^ 7, mask),
    ]
}

#[inline(always)]
fn quantize_f32_to_i8(x: &[f32], q: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-8 {
        for v in q.iter_mut() {
            *v = 0;
        }
        return 0.0;
    }
    let inv = 127.0 / max_abs;
    for (dst, &src) in q.iter_mut().zip(x.iter()) {
        *dst = (src * inv).round() as i8;
    }
    max_abs / 127.0
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 64 <= n {
            acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
            acc1 = vdotq_s32(acc1, vld1q_s8(ap.add(i + 16)), vld1q_s8(bp.add(i + 16)));
            acc2 = vdotq_s32(acc2, vld1q_s8(ap.add(i + 32)), vld1q_s8(bp.add(i + 32)));
            acc3 = vdotq_s32(acc3, vld1q_s8(ap.add(i + 48)), vld1q_s8(bp.add(i + 48)));
            i += 64;
        }
        while i + 16 <= n {
            acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
            i += 16;
        }
        let sum_vec = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
        let mut sum = vaddvq_s32(sum_vec);
        while i < n {
            sum += (*ap.add(i) as i32) * (*bp.add(i) as i32);
            i += 1;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as i32) * (y as i32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot4_i8_i8(a: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], b3: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let ap = a.as_ptr();
        let p0 = b0.as_ptr();
        let p1 = b1.as_ptr();
        let p2 = b2.as_ptr();
        let p3 = b3.as_ptr();
        while i + 16 <= n {
            let va = vld1q_s8(ap.add(i));
            acc0 = vdotq_s32(acc0, va, vld1q_s8(p0.add(i)));
            acc1 = vdotq_s32(acc1, va, vld1q_s8(p1.add(i)));
            acc2 = vdotq_s32(acc2, va, vld1q_s8(p2.add(i)));
            acc3 = vdotq_s32(acc3, va, vld1q_s8(p3.add(i)));
            i += 16;
        }
        let mut s0 = vaddvq_s32(acc0);
        let mut s1 = vaddvq_s32(acc1);
        let mut s2 = vaddvq_s32(acc2);
        let mut s3 = vaddvq_s32(acc3);
        while i < n {
            let x = *ap.add(i) as i32;
            s0 += x * (*p0.add(i) as i32);
            s1 += x * (*p1.add(i) as i32);
            s2 += x * (*p2.add(i) as i32);
            s3 += x * (*p3.add(i) as i32);
            i += 1;
        }
        [s0, s1, s2, s3]
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot4_i8_i8(a: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], b3: &[i8]) -> [i32; 4] {
    [dot_i8_i8(a, b0), dot_i8_i8(a, b1), dot_i8_i8(a, b2), dot_i8_i8(a, b3)]
}

/// Reusable scratch buffers to avoid per-sentence heap allocations.
#[derive(Default)]
pub struct Scratch {
    tok_ids: Vec<u16>,
    out_chars: Vec<char>,
    amb_positions: Vec<(usize, usize, usize)>,
}

fn parse_dir_head<'a>(bytes: &'a [u8], hdr_off: usize, in_dim: usize) -> Result<DirHead<'a>, &'static str> {
    let h = |idx: usize| read_u32(bytes, hdr_off + idx * 4) as usize;
    let flags = h(0);
    let prepass_1to1 = (flags & 1) != 0;
    let early_exit_i32 = (flags >> 16) as i32;
    let h1 = h(1);
    let h2 = h(2);
    let num_amb = h(3);
    let total_slots = h(4);
    let num_extra_conv = h(5);
    let ngram_buckets = h(6);
    let ngram_arity = h(7);
    let ngram_scale = read_f32(bytes, hdr_off + 23 * 4);

    Ok(DirHead {
        prepass_1to1,
        early_exit_i32,
        h1,
        h2,
        ngram_buckets,
        ngram_arity,
        ngram_scale,
        cjk_conv_lut: cast_slice(bytes, h(8), CJK_LEN)?,
        extra_conv: cast_slice(bytes, h(9), num_extra_conv)?,
        amb_meta: cast_slice(bytes, h(10), num_amb)?,
        amb_def_emb: cast_slice(bytes, h(11), num_amb)?,
        cand_chars: cast_slice(bytes, h(12), total_slots)?,
        fc1_q: cast_slice(bytes, h(13), h1 * in_dim)?,
        fc1_s: cast_slice(bytes, h(14), h1)?,
        fc1_b: cast_slice(bytes, h(15), h1)?,
        fc2_q: cast_slice(bytes, h(16), h2 * h1)?,
        fc2_s: cast_slice(bytes, h(17), h2)?,
        fc2_b: cast_slice(bytes, h(18), h2)?,
        out_q: cast_slice(bytes, h(19), total_slots * h2)?,
        out_s: cast_slice(bytes, h(20), total_slots)?,
        out_b: cast_slice(bytes, h(21), total_slots)?,
        ngram_q: cast_slice(bytes, h(22), ngram_buckets * ngram_arity)?,
    })
}

impl<'a> Converter<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, &'static str> {
        if bytes.len() < 256 || &bytes[0..8] != b"AOCC04\0\0" {
            return Err("invalid AOCC04 magic");
        }
        let h = |idx: usize| read_u32(bytes, 8 + idx * 4) as usize;
        let vocab_size = h(0);
        let embed_dim = h(1);
        let window = h(2);
        let num_dirs = h(3);
        let num_extra_emb = h(4);
        let in_dim = 2 * window * embed_dim;

        let s2hk = parse_dir_head(bytes, 64, in_dim)?;
        let hk2s = if num_dirs >= 2 {
            Some(parse_dir_head(bytes, 160, in_dim)?)
        } else {
            None
        };

        Ok(Self {
            vocab_size,
            embed_dim,
            window,
            cjk_emb_lut: cast_slice(bytes, h(5), CJK_LEN)?,
            extra_emb: cast_slice(bytes, h(6), num_extra_emb)?,
            embed_q: cast_slice(bytes, h(7), vocab_size * embed_dim)?,
            embed_s: cast_slice(bytes, h(8), vocab_size)?,
            s2hk,
            hk2s,
        })
    }

    #[inline(always)]
    fn lookup_conv(dir: &DirHead<'a>, cp: u32) -> u32 {
        if cp >= CJK_START && cp <= CJK_END {
            unsafe { *dir.cjk_conv_lut.get_unchecked((cp - CJK_START) as usize) }
        } else if !dir.extra_conv.is_empty() {
            match dir.extra_conv.binary_search_by_key(&cp, |pair| pair[0]) {
                Ok(idx) => dir.extra_conv[idx][1],
                Err(_) => 0,
            }
        } else {
            0
        }
    }

    #[inline(always)]
    fn lookup_emb(&self, cp: u32) -> u16 {
        if cp >= CJK_START && cp <= CJK_END {
            unsafe { *self.cjk_emb_lut.get_unchecked((cp - CJK_START) as usize) }
        } else if !self.extra_emb.is_empty() {
            match self.extra_emb.binary_search_by_key(&cp, |pair| pair[0]) {
                Ok(idx) => self.extra_emb[idx][1] as u16,
                Err(_) => UNK_ID,
            }
        } else {
            UNK_ID
        }
    }

    #[inline]
    fn disambiguate(&self, dir: &DirHead<'a>, tok_ids: &[u16], tok_pos: usize, amb_idx: usize) -> char {
        let w = self.window;
        let l = tok_ids.len();
        let mut win_ids = [0u16; 8];

        // 1. Gather ±window token IDs only (8 loads)
        let mut slot = 0usize;
        for off in -(w as isize)..=(w as isize) {
            if off == 0 {
                continue;
            }
            let pos = tok_pos as isize + off;
            win_ids[slot] = if pos < 0 {
                if pos == -1 { BOS_ID } else { PAD_ID }
            } else if (pos as usize) >= l {
                if (pos as usize) == l { EOS_ID } else { PAD_ID }
            } else {
                unsafe { *tok_ids.get_unchecked(pos as usize) }
            };
            slot += 1;
        }

        let [cand_off, cand_cnt] = dir.amb_meta[amb_idx];
        let cand_off = cand_off as usize;
        let cand_cnt = cand_cnt as usize;

        // 2. Stage 1 Fast-Path: Pure-integer Hashed N-gram Cascade (~15 ns!)
        let mut ng_i32 = [0i32; 8];
        if dir.ngram_buckets > 0 {
            let hashes = compute_ngram_hashes(amb_idx, &win_ids, (dir.ngram_buckets - 1) as u64);
            let na = dir.ngram_arity;
            for &h_idx in &hashes {
                let base = h_idx * na;
                for k in 0..cand_cnt {
                    ng_i32[k] += unsafe { *dir.ngram_q.get_unchecked(base + k) } as i32;
                }
            }
            if dir.early_exit_i32 > 0 {
                let mut best_k = 0usize;
                let mut best_v = i32::MIN;
                let mut second_v = i32::MIN;
                for k in 0..cand_cnt {
                    let v = ng_i32[k];
                    if v > best_v {
                        second_v = best_v;
                        best_v = v;
                        best_k = k;
                    } else if v > second_v {
                        second_v = v;
                    }
                }
                if best_v - second_v >= dir.early_exit_i32 {
                    return unsafe { char::from_u32_unchecked(*dir.cand_chars.get_unchecked(cand_off + best_k)) };
                }
            }
        }

        // 3. Stage 2 Slow-Path (only ~8-15% uncertain ambiguous chars): NEON INT8 MLP
        let d = self.embed_dim;
        let in_dim = 2 * w * d;
        let mut x = [0.0f32; 512];
        let mut x_q = [0i8; 512];
        let mut h1_buf = [0.0f32; 256];
        let mut h1_q = [0i8; 256];
        let mut h2_buf = [0.0f32; 128];
        let mut h2_q = [0i8; 128];

        for s_i in 0..(2 * w) {
            let tid = win_ids[s_i] as usize;
            let dst = &mut x[s_i * d..(s_i + 1) * d];
            if tid == PAD_ID as usize || tid >= self.vocab_size {
                for v in dst.iter_mut() {
                    *v = 0.0;
                }
            } else {
                let scale = unsafe { *self.embed_s.get_unchecked(tid) };
                let row = &self.embed_q[tid * d..(tid + 1) * d];
                for j in 0..d {
                    dst[j] = (row[j] as f32) * scale;
                }
            }
        }

        let x_scale = quantize_f32_to_i8(&x[..in_dim], &mut x_q[..in_dim]);
        let xq_slice = &x_q[..in_dim];
        let mut r = 0usize;
        while r + 4 <= dir.h1 {
            let d4 = dot4_i8_i8(
                xq_slice,
                &dir.fc1_q[r * in_dim..(r + 1) * in_dim],
                &dir.fc1_q[(r + 1) * in_dim..(r + 2) * in_dim],
                &dir.fc1_q[(r + 2) * in_dim..(r + 3) * in_dim],
                &dir.fc1_q[(r + 3) * in_dim..(r + 4) * in_dim],
            );
            for k in 0..4 {
                let acc = (d4[k] as f32) * (x_scale * dir.fc1_s[r + k]) + dir.fc1_b[r + k];
                h1_buf[r + k] = if acc > 0.0 { acc } else { 0.0 };
            }
            r += 4;
        }
        while r < dir.h1 {
            let row = &dir.fc1_q[r * in_dim..(r + 1) * in_dim];
            let acc = (dot_i8_i8(xq_slice, row) as f32) * (x_scale * dir.fc1_s[r]) + dir.fc1_b[r];
            h1_buf[r] = if acc > 0.0 { acc } else { 0.0 };
            r += 1;
        }

        let h1_scale = quantize_f32_to_i8(&h1_buf[..dir.h1], &mut h1_q[..dir.h1]);
        let h1q_slice = &h1_q[..dir.h1];
        let mut r = 0usize;
        while r + 4 <= dir.h2 {
            let d4 = dot4_i8_i8(
                h1q_slice,
                &dir.fc2_q[r * dir.h1..(r + 1) * dir.h1],
                &dir.fc2_q[(r + 1) * dir.h1..(r + 2) * dir.h1],
                &dir.fc2_q[(r + 2) * dir.h1..(r + 3) * dir.h1],
                &dir.fc2_q[(r + 3) * dir.h1..(r + 4) * dir.h1],
            );
            for k in 0..4 {
                let acc = (d4[k] as f32) * (h1_scale * dir.fc2_s[r + k]) + dir.fc2_b[r + k];
                h2_buf[r + k] = if acc > 0.0 { acc } else { 0.0 };
            }
            r += 4;
        }
        while r < dir.h2 {
            let row = &dir.fc2_q[r * dir.h1..(r + 1) * dir.h1];
            let acc = (dot_i8_i8(h1q_slice, row) as f32) * (h1_scale * dir.fc2_s[r]) + dir.fc2_b[r];
            h2_buf[r] = if acc > 0.0 { acc } else { 0.0 };
            r += 1;
        }

        let h2_scale = quantize_f32_to_i8(&h2_buf[..dir.h2], &mut h2_q[..dir.h2]);
        let h2q_slice = &h2_q[..dir.h2];

        let mut best_k = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for k in 0..cand_cnt {
            let s_idx = cand_off + k;
            let row = &dir.out_q[s_idx * dir.h2..(s_idx + 1) * dir.h2];
            let score = (dot_i8_i8(h2q_slice, row) as f32) * (h2_scale * dir.out_s[s_idx])
                + dir.out_b[s_idx]
                + (ng_i32[k] as f32) * dir.ngram_scale;
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }

        unsafe { char::from_u32_unchecked(*dir.cand_chars.get_unchecked(cand_off + best_k)) }
    }

    /// Convert `input` in the chosen direction into `out` using reusable `scratch` (zero per-call heap allocs).
    pub fn convert_into(&self, input: &str, direction: Direction, scratch: &mut Scratch, out: &mut String) {
        let dir = match direction {
            Direction::S2Hk => &self.s2hk,
            Direction::Hk2S => self.hk2s.as_ref().expect("model does not contain hk2s head"),
        };

        out.clear();
        scratch.tok_ids.clear();
        scratch.out_chars.clear();
        scratch.amb_positions.clear();

        // Single-pass UTF-8 decode + 1:1 LUT + token IDs (zero second pass!)
        let bytes = input.as_bytes();
        let mut i = 0;
        let n = bytes.len();
        while i < n {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 {
                if b.is_ascii_alphabetic() {
                    scratch.tok_ids.push(ENG_ID);
                    while i < n && unsafe { *bytes.get_unchecked(i) }.is_ascii_alphabetic() {
                        scratch.out_chars.push(unsafe { *bytes.get_unchecked(i) } as char);
                        i += 1;
                    }
                } else if b.is_ascii_digit() {
                    scratch.tok_ids.push(NUM_ID);
                    while i < n && unsafe { *bytes.get_unchecked(i) }.is_ascii_digit() {
                        scratch.out_chars.push(unsafe { *bytes.get_unchecked(i) } as char);
                        i += 1;
                    }
                } else {
                    scratch.tok_ids.push(self.lookup_emb(b as u32));
                    scratch.out_chars.push(b as char);
                    i += 1;
                }
            } else {
                let ch = unsafe { input.get_unchecked(i..).chars().next().unwrap_unchecked() };
                let cp = ch as u32;
                let v = Self::lookup_conv(dir, cp);
                let tok_idx = scratch.tok_ids.len();
                let out_idx = scratch.out_chars.len();
                if (v & 0x8000_0000) != 0 {
                    let amb_idx = (v & 0x7FFF_FFFF) as usize;
                    scratch.tok_ids.push(unsafe { *dir.amb_def_emb.get_unchecked(amb_idx) });
                    scratch.out_chars.push(ch);
                    scratch.amb_positions.push((out_idx, tok_idx, amb_idx));
                } else if v != 0 {
                    let mapped_ch = unsafe { char::from_u32_unchecked(v) };
                    let emb_cp = if dir.prepass_1to1 { v } else { cp };
                    let tid = self.lookup_emb(emb_cp);
                    scratch.tok_ids.push(if tid != UNK_ID { tid } else { self.lookup_emb(cp) });
                    scratch.out_chars.push(mapped_ch);
                } else {
                    scratch.tok_ids.push(self.lookup_emb(cp));
                    scratch.out_chars.push(ch);
                }
                i += ch.len_utf8();
            }
        }

        for &(out_idx, tok_idx, amb_idx) in &scratch.amb_positions {
            scratch.out_chars[out_idx] = self.disambiguate(dir, &scratch.tok_ids, tok_idx, amb_idx);
        }

        out.reserve(input.len());
        for &c in &scratch.out_chars {
            out.push(c);
        }
    }

    pub fn s2hk(&self, input: &str) -> String {
        let mut scratch = Scratch::default();
        let mut out = String::with_capacity(input.len());
        self.convert_into(input, Direction::S2Hk, &mut scratch, &mut out);
        out
    }

    pub fn hk2s(&self, input: &str) -> String {
        let mut scratch = Scratch::default();
        let mut out = String::with_capacity(input.len());
        self.convert_into(input, Direction::Hk2S, &mut scratch, &mut out);
        out
    }

    pub fn convert(&self, input: &str) -> String {
        self.s2hk(input)
    }
}
