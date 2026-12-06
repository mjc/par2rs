//! AVX-512BW + GFNI split-byte GF(2^16) kernel for x86-64 CPUs.
//!
//! Uses `VGF2P8AFFINEQB` (`_mm512_gf2p8affine_epi64_epi8`) to evaluate each
//! 16-bit finite-field multiply as four 8x8 GF(2) affine maps over 64-byte
//! `(lo, hi)` planes packed via `VPACKUSWB`, with zero nibble extraction and
//! 3-input `VPTERNLOGD` (`0x96`) accumulation across 256-byte L1d-resident tiles.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::reed_solomon::galois::Galois16;

/// L1-resident GFNI tile size in bytes (`2 * 128 = 256`).
pub const GFNI_TILE_BYTES: usize = 256;
/// Byte width of one 64-element `(lo_64B, hi_64B)` GFNI vector pair.
pub const GFNI_PAIR_BYTES: usize = 128;
/// Maximum source slices staged per GFNI tile batch (`64 * 256 = 16 KiB` L1d slab).
///
/// Batching 64 inputs cuts `output_tiles` DRAM traffic 4x on large multi-GB inputs
/// where `output_count * chunk_size` exceeds L3 cache.
pub const GFNI_BATCH_CAP: usize = 64;

const GFNI_TILE_VECTORS: usize = GFNI_TILE_BYTES / GFNI_PAIR_BYTES;

/// Check whether the current x86-64 CPU supports GFNI and AVX-512F/BW/VL.
#[inline]
pub fn is_gfni_avx512_supported() -> bool {
    is_x86_feature_detected!("gfni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
}

/// Four 8x8 GF(2) bit matrices representing multiplication by `c in GF(2^16)`
/// on split `(lo, hi)` byte lanes:
/// `out_lo = ll(in_lo) ^ lh(in_hi)` and `out_hi = hl(in_lo) ^ hh(in_hi)`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfniTable {
    pub ll: u64,
    pub lh: u64,
    pub hl: u64,
    pub hh: u64,
}

#[inline]
fn gf2_bit_matrix(col_fn: impl Fn(usize) -> u8) -> u64 {
    let mut rows = [0u8; 8];
    for out_bit in 0..8usize {
        let mut row = 0u8;
        for in_bit in 0..8usize {
            row |= ((col_fn(in_bit) >> out_bit) & 1) << in_bit;
        }
        // `VGF2P8AFFINEQB` indexes output bit `b` via byte `[7 - b]`.
        rows[7 - out_bit] = row;
    }
    u64::from_le_bytes(rows)
}

impl GfniTable {
    /// Return a zeroed `GfniTable` placeholder for fixed-size batch buffers.
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            ll: 0,
            lh: 0,
            hl: 0,
            hh: 0,
        }
    }

    /// Build the 4x8x8 GF(2) affine matrices for multiplying by `coeff` in GF(2^16).
    #[inline]
    #[must_use]
    pub fn from_coeff(coeff: u16) -> Self {
        if coeff == 0 {
            return Self::zeroed();
        }
        let c = Galois16::new(coeff);
        let mut p_lo = [0u8; 8];
        let mut p_hi = [0u8; 8];
        let mut q_lo = [0u8; 8];
        let mut q_hi = [0u8; 8];
        for bit in 0..8usize {
            let prod_lo = (c * Galois16::new(1u16 << bit)).value();
            p_lo[bit] = prod_lo as u8;
            p_hi[bit] = (prod_lo >> 8) as u8;
            let prod_hi = (c * Galois16::new(1u16 << (bit + 8))).value();
            q_lo[bit] = prod_hi as u8;
            q_hi[bit] = (prod_hi >> 8) as u8;
        }
        Self {
            ll: gf2_bit_matrix(|b| p_lo[b]),
            lh: gf2_bit_matrix(|b| q_lo[b]),
            hl: gf2_bit_matrix(|b| p_hi[b]),
            hh: gf2_bit_matrix(|b| q_hi[b]),
        }
    }
}

/// Padded byte length (multiple of `GFNI_PAIR_BYTES`) for GFNI split-byte buffers.
#[inline]
#[must_use]
pub const fn gfni_padded_bytes(byte_len: usize) -> usize {
    byte_len.next_multiple_of(GFNI_PAIR_BYTES)
}

/// Split interleaved `u16` `[lo0, hi0, lo1, hi1, ...]` source bytes into packed
/// `[lo_half][hi_half]` planes of `dst.len()` bytes (must be a multiple of 128).
///
/// Uses `_mm512_packus_epi16` without cross-lane permutation because `finish_gfni_avx512`
/// applies the exact inverse `_mm512_unpack{lo,hi}_epi8` inside every 128-bit lane.
///
/// # Safety
/// Requires AVX-512F and AVX-512BW CPU support. `dst.len()` must be a
/// multiple of `GFNI_PAIR_BYTES` and `>= src.len()`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn prepare_gfni_avx512(src: &[u8], dst: &mut [u8]) {
    let total_bytes = dst.len();
    assert!(
        total_bytes.is_multiple_of(GFNI_PAIR_BYTES),
        "dst.len() ({total_bytes}) must be a multiple of GFNI_PAIR_BYTES ({GFNI_PAIR_BYTES})"
    );
    assert!(
        src.len() <= total_bytes,
        "src.len() ({}) exceeds dst.len() ({total_bytes})",
        src.len()
    );
    if total_bytes == 0 {
        return;
    }

    let half = total_bytes / 2;
    let vecs = total_bytes / GFNI_PAIR_BYTES;
    let full_vecs = (src.len() / GFNI_PAIR_BYTES).min(vecs);
    let lo_ptr = dst.as_mut_ptr();
    let hi_ptr = lo_ptr.add(half);
    let mask_lo = _mm512_set1_epi16(0x00FF);

    for i in 0..full_vecs {
        let s = src.as_ptr().add(i * GFNI_PAIR_BYTES);
        let v0 = _mm512_loadu_si512(s as *const __m512i);
        let v1 = _mm512_loadu_si512(s.add(64) as *const __m512i);
        let lo0 = _mm512_and_si512(v0, mask_lo);
        let lo1 = _mm512_and_si512(v1, mask_lo);
        let hi0 = _mm512_srli_epi16::<8>(v0);
        let hi1 = _mm512_srli_epi16::<8>(v1);
        _mm512_storeu_si512(
            lo_ptr.add(i * 64) as *mut __m512i,
            _mm512_packus_epi16(lo0, lo1),
        );
        _mm512_storeu_si512(
            hi_ptr.add(i * 64) as *mut __m512i,
            _mm512_packus_epi16(hi0, hi1),
        );
    }

    let processed = full_vecs * GFNI_PAIR_BYTES;
    let mut vec_idx = full_vecs;
    if processed < src.len() {
        let rem = src.len() - processed;
        let mut tail = [0u8; GFNI_PAIR_BYTES];
        std::ptr::copy_nonoverlapping(src.as_ptr().add(processed), tail.as_mut_ptr(), rem);
        let v0 = _mm512_loadu_si512(tail.as_ptr() as *const __m512i);
        let v1 = _mm512_loadu_si512(tail.as_ptr().add(64) as *const __m512i);
        let lo0 = _mm512_and_si512(v0, mask_lo);
        let lo1 = _mm512_and_si512(v1, mask_lo);
        let hi0 = _mm512_srli_epi16::<8>(v0);
        let hi1 = _mm512_srli_epi16::<8>(v1);
        _mm512_storeu_si512(
            lo_ptr.add(vec_idx * 64) as *mut __m512i,
            _mm512_packus_epi16(lo0, lo1),
        );
        _mm512_storeu_si512(
            hi_ptr.add(vec_idx * 64) as *mut __m512i,
            _mm512_packus_epi16(hi0, hi1),
        );
        vec_idx += 1;
    }

    if vec_idx < vecs {
        let zero = _mm512_setzero_si512();
        while vec_idx < vecs {
            _mm512_storeu_si512(lo_ptr.add(vec_idx * 64) as *mut __m512i, zero);
            _mm512_storeu_si512(hi_ptr.add(vec_idx * 64) as *mut __m512i, zero);
            vec_idx += 1;
        }
    }
}

/// Re-interleave packed `[lo_half][hi_half]` planes back into raw `u16` output bytes.
///
/// # Safety
/// Requires AVX-512F and AVX-512BW CPU support. `src.len()` must be a multiple of
/// `GFNI_PAIR_BYTES` and `>= dst.len()`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn finish_gfni_avx512(src: &[u8], dst: &mut [u8]) {
    let total_bytes = src.len();
    assert!(
        total_bytes.is_multiple_of(GFNI_PAIR_BYTES),
        "src.len() ({total_bytes}) must be a multiple of GFNI_PAIR_BYTES ({GFNI_PAIR_BYTES})"
    );
    assert!(
        dst.len() <= total_bytes,
        "dst.len() ({}) exceeds src.len() ({total_bytes})",
        dst.len()
    );
    if dst.is_empty() {
        return;
    }

    let half = total_bytes / 2;
    let lo_ptr = src.as_ptr();
    let hi_ptr = lo_ptr.add(half);
    let full_vecs = dst.len() / GFNI_PAIR_BYTES;

    for i in 0..full_vecs {
        let lo = _mm512_loadu_si512(lo_ptr.add(i * 64) as *const __m512i);
        let hi = _mm512_loadu_si512(hi_ptr.add(i * 64) as *const __m512i);
        let v0 = _mm512_unpacklo_epi8(lo, hi);
        let v1 = _mm512_unpackhi_epi8(lo, hi);
        let d = dst.as_mut_ptr().add(i * GFNI_PAIR_BYTES);
        _mm512_storeu_si512(d as *mut __m512i, v0);
        _mm512_storeu_si512(d.add(64) as *mut __m512i, v1);
    }

    let written = full_vecs * GFNI_PAIR_BYTES;
    if written < dst.len() {
        let rem = dst.len() - written;
        let lo = _mm512_loadu_si512(lo_ptr.add(full_vecs * 64) as *const __m512i);
        let hi = _mm512_loadu_si512(hi_ptr.add(full_vecs * 64) as *const __m512i);
        let mut tail = [0u8; GFNI_PAIR_BYTES];
        _mm512_storeu_si512(
            tail.as_mut_ptr() as *mut __m512i,
            _mm512_unpacklo_epi8(lo, hi),
        );
        _mm512_storeu_si512(
            tail.as_mut_ptr().add(64) as *mut __m512i,
            _mm512_unpackhi_epi8(lo, hi),
        );
        std::ptr::copy_nonoverlapping(tail.as_ptr(), dst.as_mut_ptr().add(written), rem);
    }
}

/// Sweep all recovery outputs for one 256-byte tile (`GFNI_TILE_VECTORS = 2` vector pairs),
/// register-blocking 4 outputs x 2 pairs (`16` accumulator ZMMs) branchlessly across the batch.
///
/// # Safety
/// Requires AVX-512F, AVX-512BW, and GFNI CPU support. `out_tile.len()` must be a
/// multiple of `GFNI_TILE_BYTES`, `slab_tile.len() >= batch_len * GFNI_TILE_BYTES`,
/// and when `output_count > 0 && batch_len > 0`,
/// `batch_tables.len() >= (output_count - 1) * slab_stride + batch_len` with
/// `batch_len <= slab_stride`.
#[inline]
#[doc(hidden)]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
pub unsafe fn mul_add_gfni_full_tile_all_outputs_avx512(
    slab_tile: &[u8],
    batch_len: usize,
    slab_stride: usize,
    batch_tables: &[GfniTable],
    out_tile: &mut [u8],
) {
    let output_count = out_tile.len() / GFNI_TILE_BYTES;
    debug_assert_eq!(out_tile.len(), output_count * GFNI_TILE_BYTES);
    debug_assert!(batch_len <= slab_stride);
    debug_assert!(slab_tile.len() >= batch_len * GFNI_TILE_BYTES);
    let min_tables_len = if output_count == 0 || batch_len == 0 {
        0
    } else {
        (output_count - 1) * slab_stride + batch_len
    };
    debug_assert!(batch_tables.len() >= min_tables_len);
    if output_count == 0 || batch_len == 0 {
        return;
    }

    let half = GFNI_TILE_BYTES / 2;
    let slab_ptr = slab_tile.as_ptr();
    let out_base = out_tile.as_mut_ptr();
    let tables_ptr = batch_tables.as_ptr();

    let mut out_idx = 0usize;
    while out_idx + 4 <= output_count {
        let mut acc_lo = [[_mm512_setzero_si512(); GFNI_TILE_VECTORS]; 4];
        let mut acc_hi = [[_mm512_setzero_si512(); GFNI_TILE_VECTORS]; 4];
        for o in 0..4 {
            let lo_p = out_base.add((out_idx + o) * GFNI_TILE_BYTES);
            let hi_p = lo_p.add(half);
            for k in 0..GFNI_TILE_VECTORS {
                acc_lo[o][k] = _mm512_loadu_si512(lo_p.add(k * 64) as *const __m512i);
                acc_hi[o][k] = _mm512_loadu_si512(hi_p.add(k * 64) as *const __m512i);
            }
        }

        for slot in 0..batch_len {
            let in_lo_p = slab_ptr.add(slot * GFNI_TILE_BYTES);
            let in_hi_p = in_lo_p.add(half);
            let in_lo0 = _mm512_loadu_si512(in_lo_p as *const __m512i);
            let in_lo1 = _mm512_loadu_si512(in_lo_p.add(64) as *const __m512i);
            let in_hi0 = _mm512_loadu_si512(in_hi_p as *const __m512i);
            let in_hi1 = _mm512_loadu_si512(in_hi_p.add(64) as *const __m512i);

            for o in 0..4 {
                let t = &*tables_ptr.add((out_idx + o) * slab_stride + slot);
                let m_ll = _mm512_set1_epi64(t.ll as i64);
                let m_lh = _mm512_set1_epi64(t.lh as i64);
                let m_hl = _mm512_set1_epi64(t.hl as i64);
                let m_hh = _mm512_set1_epi64(t.hh as i64);

                let t0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo0, m_ll);
                let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi0, m_lh);
                acc_lo[o][0] = _mm512_ternarylogic_epi32::<0x96>(acc_lo[o][0], t0, u0);
                let t1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo0, m_hl);
                let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi0, m_hh);
                acc_hi[o][0] = _mm512_ternarylogic_epi32::<0x96>(acc_hi[o][0], t1, u1);

                let t2 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo1, m_ll);
                let u2 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi1, m_lh);
                acc_lo[o][1] = _mm512_ternarylogic_epi32::<0x96>(acc_lo[o][1], t2, u2);
                let t3 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo1, m_hl);
                let u3 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi1, m_hh);
                acc_hi[o][1] = _mm512_ternarylogic_epi32::<0x96>(acc_hi[o][1], t3, u3);
            }
        }

        for o in 0..4 {
            let lo_p = out_base.add((out_idx + o) * GFNI_TILE_BYTES);
            let hi_p = lo_p.add(half);
            for k in 0..GFNI_TILE_VECTORS {
                _mm512_storeu_si512(lo_p.add(k * 64) as *mut __m512i, acc_lo[o][k]);
                _mm512_storeu_si512(hi_p.add(k * 64) as *mut __m512i, acc_hi[o][k]);
            }
        }
        out_idx += 4;
    }

    while out_idx < output_count {
        let out_lo_ptr = out_base.add(out_idx * GFNI_TILE_BYTES);
        let out_hi_ptr = out_lo_ptr.add(half);
        let mut acc_lo0 = _mm512_loadu_si512(out_lo_ptr as *const __m512i);
        let mut acc_lo1 = _mm512_loadu_si512(out_lo_ptr.add(64) as *const __m512i);
        let mut acc_hi0 = _mm512_loadu_si512(out_hi_ptr as *const __m512i);
        let mut acc_hi1 = _mm512_loadu_si512(out_hi_ptr.add(64) as *const __m512i);

        let table_row = tables_ptr.add(out_idx * slab_stride);
        for slot in 0..batch_len {
            let t = &*table_row.add(slot);
            let m_ll = _mm512_set1_epi64(t.ll as i64);
            let m_lh = _mm512_set1_epi64(t.lh as i64);
            let m_hl = _mm512_set1_epi64(t.hl as i64);
            let m_hh = _mm512_set1_epi64(t.hh as i64);

            let in_lo_ptr = slab_ptr.add(slot * GFNI_TILE_BYTES);
            let in_hi_ptr = in_lo_ptr.add(half);
            let in_lo0 = _mm512_loadu_si512(in_lo_ptr as *const __m512i);
            let in_lo1 = _mm512_loadu_si512(in_lo_ptr.add(64) as *const __m512i);
            let in_hi0 = _mm512_loadu_si512(in_hi_ptr as *const __m512i);
            let in_hi1 = _mm512_loadu_si512(in_hi_ptr.add(64) as *const __m512i);

            let t0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo0, m_ll);
            let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi0, m_lh);
            acc_lo0 = _mm512_ternarylogic_epi32::<0x96>(acc_lo0, t0, u0);
            let t1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo0, m_hl);
            let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi0, m_hh);
            acc_hi0 = _mm512_ternarylogic_epi32::<0x96>(acc_hi0, t1, u1);

            let t2 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo1, m_ll);
            let u2 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi1, m_lh);
            acc_lo1 = _mm512_ternarylogic_epi32::<0x96>(acc_lo1, t2, u2);
            let t3 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo1, m_hl);
            let u3 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi1, m_hh);
            acc_hi1 = _mm512_ternarylogic_epi32::<0x96>(acc_hi1, t3, u3);
        }

        _mm512_storeu_si512(out_lo_ptr as *mut __m512i, acc_lo0);
        _mm512_storeu_si512(out_lo_ptr.add(64) as *mut __m512i, acc_lo1);
        _mm512_storeu_si512(out_hi_ptr as *mut __m512i, acc_hi0);
        _mm512_storeu_si512(out_hi_ptr.add(64) as *mut __m512i, acc_hi1);
        out_idx += 1;
    }
}

/// Tail-tile path for chunks whose trailing remainder is one 128-byte vector pair (`< GFNI_TILE_BYTES`).
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn mul_add_gfni_tail_tile_all_outputs_avx512(
    slab_tile: &[u8],
    tile_bytes: usize,
    batch_len: usize,
    slab_stride: usize,
    batch_tables: &[GfniTable],
    out_tile: &mut [u8],
) {
    debug_assert_eq!(tile_bytes, GFNI_PAIR_BYTES);
    let output_count = out_tile.len() / tile_bytes;
    let half = tile_bytes / 2;
    let slab_ptr = slab_tile.as_ptr();
    let out_base = out_tile.as_mut_ptr();
    let tables_ptr = batch_tables.as_ptr();

    for out_idx in 0..output_count {
        let out_lo_ptr = out_base.add(out_idx * tile_bytes);
        let out_hi_ptr = out_lo_ptr.add(half);
        let table_row = tables_ptr.add(out_idx * slab_stride);

        let mut acc_lo = _mm512_loadu_si512(out_lo_ptr as *const __m512i);
        let mut acc_hi = _mm512_loadu_si512(out_hi_ptr as *const __m512i);

        for slot in 0..batch_len {
            let t = &*table_row.add(slot);
            let in_lo = _mm512_loadu_si512(slab_ptr.add(slot * tile_bytes) as *const __m512i);
            let in_hi =
                _mm512_loadu_si512(slab_ptr.add(slot * tile_bytes + half) as *const __m512i);
            let m_ll = _mm512_set1_epi64(t.ll as i64);
            let m_lh = _mm512_set1_epi64(t.lh as i64);
            let m_hl = _mm512_set1_epi64(t.hl as i64);
            let m_hh = _mm512_set1_epi64(t.hh as i64);
            let t0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo, m_ll);
            let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi, m_lh);
            acc_lo = _mm512_ternarylogic_epi32::<0x96>(acc_lo, t0, u0);
            let t1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_lo, m_hl);
            let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(in_hi, m_hh);
            acc_hi = _mm512_ternarylogic_epi32::<0x96>(acc_hi, t1, u1);
        }

        _mm512_storeu_si512(out_lo_ptr as *mut __m512i, acc_lo);
        _mm512_storeu_si512(out_hi_ptr as *mut __m512i, acc_hi);
    }
}

/// Stage one input chunk into a pre-allocated tile-major GFNI slab slot.
///
/// # Safety
/// Requires AVX-512F and AVX-512BW CPU support. `padded_bytes` must equal
/// `gfni_padded_bytes(src.len())` (or a `GFNI_PAIR_BYTES` multiple `>= src.len()`),
/// `slot < GFNI_BATCH_CAP`, and `input_slab.len() >= GFNI_BATCH_CAP * padded_bytes`.
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn prepare_gfni_slot_avx512(
    src: &[u8],
    padded_bytes: usize,
    input_slab: &mut [u8],
    slot: usize,
) {
    assert!(
        slot < GFNI_BATCH_CAP,
        "GFNI slot {slot} exceeds batch capacity {GFNI_BATCH_CAP}"
    );
    assert!(
        padded_bytes.is_multiple_of(GFNI_PAIR_BYTES),
        "padded_bytes ({padded_bytes}) must be a multiple of GFNI_PAIR_BYTES ({GFNI_PAIR_BYTES})"
    );
    assert!(
        src.len() <= padded_bytes,
        "src.len() ({}) exceeds padded_bytes ({padded_bytes})",
        src.len()
    );
    assert!(
        input_slab.len() >= GFNI_BATCH_CAP * padded_bytes,
        "input_slab too small: {} < {}",
        input_slab.len(),
        GFNI_BATCH_CAP * padded_bytes
    );

    let full_tiles = padded_bytes / GFNI_TILE_BYTES;
    let tail_bytes = padded_bytes % GFNI_TILE_BYTES;

    for tile_idx in 0..full_tiles {
        let byte_start = (tile_idx * GFNI_TILE_BYTES).min(src.len());
        let byte_end = (byte_start + GFNI_TILE_BYTES).min(src.len());
        let dst_start = tile_idx * GFNI_BATCH_CAP * GFNI_TILE_BYTES + slot * GFNI_TILE_BYTES;
        prepare_gfni_avx512(
            &src[byte_start..byte_end],
            &mut input_slab[dst_start..dst_start + GFNI_TILE_BYTES],
        );
    }

    if tail_bytes > 0 {
        let byte_start = (full_tiles * GFNI_TILE_BYTES).min(src.len());
        let byte_end = src.len();
        let dst_start = full_tiles * GFNI_BATCH_CAP * GFNI_TILE_BYTES + slot * tail_bytes;
        prepare_gfni_avx512(
            &src[byte_start..byte_end],
            &mut input_slab[dst_start..dst_start + tail_bytes],
        );
    }
}

/// Re-interleave all tiles of one GFNI output slice into linear `out_dst`.
///
/// # Safety
/// Requires AVX-512F and AVX-512BW CPU support. `output_tiles.len()` must be at least
/// `output_count * gfni_padded_bytes(chunk_len)`, `output_idx < output_count`, and
/// `out_dst.len() >= chunk_len`.
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn finish_gfni_output_tiles_avx512(
    output_tiles: &[u8],
    output_count: usize,
    chunk_len: usize,
    output_idx: usize,
    out_dst: &mut [u8],
) {
    let padded_bytes = gfni_padded_bytes(chunk_len);
    let full_tiles = padded_bytes / GFNI_TILE_BYTES;
    let tail_bytes = padded_bytes % GFNI_TILE_BYTES;
    let full_tile_out_stride = output_count * GFNI_TILE_BYTES;

    for tile_idx in 0..full_tiles {
        let src_start = tile_idx * full_tile_out_stride + output_idx * GFNI_TILE_BYTES;
        let byte_start = tile_idx * GFNI_TILE_BYTES;
        let byte_end = (byte_start + GFNI_TILE_BYTES).min(chunk_len);
        finish_gfni_avx512(
            &output_tiles[src_start..src_start + GFNI_TILE_BYTES],
            &mut out_dst[byte_start..byte_end],
        );
    }

    if tail_bytes > 0 {
        let src_start = full_tiles * full_tile_out_stride + output_idx * tail_bytes;
        let byte_start = full_tiles * GFNI_TILE_BYTES;
        finish_gfni_avx512(
            &output_tiles[src_start..src_start + tail_bytes],
            &mut out_dst[byte_start..chunk_len],
        );
    }
}

/// Build `GfniTable` rows and accumulate one batch into tiled outputs.
///
/// When `direct_slots` is `Some(slots)`, transforms each 256-byte tile lazily into a
/// 16 KiB L1d-resident slab inside the parallel tile loop.
///
/// # Safety
/// Requires GFNI, AVX-512F, AVX-512BW, and AVX-512VL CPU support.
/// `source_indices.len()` must not exceed `GFNI_BATCH_CAP`, every `source_idx` in
/// `source_indices` must be `< source_count`, `batch_tables.len() >= output_count * GFNI_BATCH_CAP`,
/// `coeffs.len() >= output_count * source_count`, `output_tiles.len() >= output_count * gfni_padded_bytes(chunk_len)`,
/// and either `direct_slots` provides `source_indices.len()` slices of length `>= chunk_len`
/// or `pre_staged_slab.len() >= GFNI_BATCH_CAP * gfni_padded_bytes(chunk_len)`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flush_gfni_tile_slots(
    batch_tables: &mut [GfniTable],
    coeffs: &[u16],
    source_count: usize,
    output_count: usize,
    source_indices: &[usize],
    chunk_len: usize,
    output_tiles: &mut [u8],
    direct_slots: Option<&[&[u8]]>,
    pre_staged_slab: &[u8],
) {
    use rayon::prelude::*;

    let batch_len = source_indices.len();
    if output_count == 0 || batch_len == 0 || chunk_len == 0 {
        return;
    }
    assert!(
        batch_len <= GFNI_BATCH_CAP,
        "batch_len ({batch_len}) exceeds GFNI_BATCH_CAP ({GFNI_BATCH_CAP})"
    );
    let padded_bytes = gfni_padded_bytes(chunk_len);
    assert!(
        batch_tables.len() >= output_count * GFNI_BATCH_CAP,
        "batch_tables too small: {} < {}",
        batch_tables.len(),
        output_count * GFNI_BATCH_CAP
    );
    assert!(
        coeffs.len() >= output_count * source_count,
        "coeffs too small: {} < {}",
        coeffs.len(),
        output_count * source_count
    );
    assert!(
        output_tiles.len() >= output_count * padded_bytes,
        "output_tiles too small: {} < {}",
        output_tiles.len(),
        output_count * padded_bytes
    );
    if let Some(slots) = direct_slots {
        assert_eq!(slots.len(), batch_len);
        for slot in slots {
            assert!(slot.len() >= chunk_len);
        }
    } else {
        assert!(
            pre_staged_slab.len() >= GFNI_BATCH_CAP * padded_bytes,
            "pre_staged_slab too small: {} < {}",
            pre_staged_slab.len(),
            GFNI_BATCH_CAP * padded_bytes
        );
    }

    let use_parallel = rayon::current_num_threads() > 1;
    if use_parallel && output_count >= 16 {
        batch_tables[..output_count * GFNI_BATCH_CAP]
            .par_chunks_exact_mut(GFNI_BATCH_CAP)
            .enumerate()
            .for_each(|(out_idx, table_row)| {
                let coeff_row = &coeffs[out_idx * source_count..(out_idx + 1) * source_count];
                for (slot, &source_idx) in source_indices.iter().enumerate() {
                    table_row[slot] = GfniTable::from_coeff(coeff_row[source_idx]);
                }
            });
    } else {
        for (out_idx, table_row) in batch_tables[..output_count * GFNI_BATCH_CAP]
            .chunks_exact_mut(GFNI_BATCH_CAP)
            .enumerate()
        {
            let coeff_row = &coeffs[out_idx * source_count..(out_idx + 1) * source_count];
            for (slot, &source_idx) in source_indices.iter().enumerate() {
                table_row[slot] = GfniTable::from_coeff(coeff_row[source_idx]);
            }
        }
    }

    let batch_tables_ref = &*batch_tables;
    let full_tiles = padded_bytes / GFNI_TILE_BYTES;
    let tail_bytes = padded_bytes % GFNI_TILE_BYTES;
    let full_out_tile_bytes = output_count * GFNI_TILE_BYTES;
    let full_slab_tile_bytes = GFNI_BATCH_CAP * GFNI_TILE_BYTES;
    let full_out_total = full_tiles * full_out_tile_bytes;
    let full_slab_total = full_tiles * full_slab_tile_bytes;

    let (full_outputs, tail_outputs) =
        output_tiles[..output_count * padded_bytes].split_at_mut(full_out_total);

    #[repr(C, align(64))]
    struct AlignedGfniTileSlab([std::mem::MaybeUninit<u8>; GFNI_BATCH_CAP * GFNI_TILE_BYTES]);

    #[target_feature(enable = "avx512f,avx512bw,gfni")]
    unsafe fn prepare_and_mul_add_full_tile(
        slots: &[&[u8]],
        tile_idx: usize,
        chunk_len: usize,
        batch_tables: &[GfniTable],
        out_tile: &mut [u8],
    ) {
        let batch_len = slots.len();
        let byte_start = tile_idx * GFNI_TILE_BYTES;
        let byte_end = (byte_start + GFNI_TILE_BYTES).min(chunk_len);
        let mut local_slab = AlignedGfniTileSlab(
            [const { std::mem::MaybeUninit::uninit() }; GFNI_BATCH_CAP * GFNI_TILE_BYTES],
        );
        let slab_base = local_slab.0.as_mut_ptr() as *mut u8;
        let mask_lo = _mm512_set1_epi16(0x00FF);

        if byte_end - byte_start == GFNI_TILE_BYTES {
            for (slot_idx, slot_data) in slots.iter().enumerate() {
                let s = slot_data.as_ptr().add(byte_start);
                let lo_ptr = slab_base.add(slot_idx * GFNI_TILE_BYTES);
                let hi_ptr = lo_ptr.add(GFNI_TILE_BYTES / 2);

                let v0 = _mm512_loadu_si512(s as *const __m512i);
                let v1 = _mm512_loadu_si512(s.add(64) as *const __m512i);
                let v2 = _mm512_loadu_si512(s.add(128) as *const __m512i);
                let v3 = _mm512_loadu_si512(s.add(192) as *const __m512i);

                let lo0 = _mm512_and_si512(v0, mask_lo);
                let lo1 = _mm512_and_si512(v1, mask_lo);
                let lo2 = _mm512_and_si512(v2, mask_lo);
                let lo3 = _mm512_and_si512(v3, mask_lo);

                let hi0 = _mm512_srli_epi16::<8>(v0);
                let hi1 = _mm512_srli_epi16::<8>(v1);
                let hi2 = _mm512_srli_epi16::<8>(v2);
                let hi3 = _mm512_srli_epi16::<8>(v3);

                _mm512_storeu_si512(lo_ptr as *mut __m512i, _mm512_packus_epi16(lo0, lo1));
                _mm512_storeu_si512(
                    lo_ptr.add(64) as *mut __m512i,
                    _mm512_packus_epi16(lo2, lo3),
                );
                _mm512_storeu_si512(hi_ptr as *mut __m512i, _mm512_packus_epi16(hi0, hi1));
                _mm512_storeu_si512(
                    hi_ptr.add(64) as *mut __m512i,
                    _mm512_packus_epi16(hi2, hi3),
                );
            }
        } else {
            let mut tmp_tile = [0u8; GFNI_TILE_BYTES];
            for (slot_idx, slot_data) in slots.iter().enumerate() {
                prepare_gfni_avx512(&slot_data[byte_start..byte_end], &mut tmp_tile);
                std::ptr::copy_nonoverlapping(
                    tmp_tile.as_ptr(),
                    slab_base.add(slot_idx * GFNI_TILE_BYTES),
                    GFNI_TILE_BYTES,
                );
            }
        }

        let initialized_slab = std::slice::from_raw_parts(slab_base, batch_len * GFNI_TILE_BYTES);
        mul_add_gfni_full_tile_all_outputs_avx512(
            initialized_slab,
            batch_len,
            GFNI_BATCH_CAP,
            batch_tables,
            out_tile,
        );
    }

    let mut run_full = || {
        if full_tiles == 0 {
            return;
        }
        if let Some(slots) = direct_slots {
            if use_parallel {
                full_outputs
                    .par_chunks_exact_mut(full_out_tile_bytes)
                    .enumerate()
                    .for_each(|(tile_idx, out_tile)| unsafe {
                        prepare_and_mul_add_full_tile(
                            slots,
                            tile_idx,
                            chunk_len,
                            batch_tables_ref,
                            out_tile,
                        );
                    });
            } else {
                for (tile_idx, out_tile) in full_outputs
                    .chunks_exact_mut(full_out_tile_bytes)
                    .enumerate()
                {
                    unsafe {
                        prepare_and_mul_add_full_tile(
                            slots,
                            tile_idx,
                            chunk_len,
                            batch_tables_ref,
                            out_tile,
                        );
                    }
                }
            }
        } else {
            let full_slabs = &pre_staged_slab[..full_slab_total];
            if use_parallel {
                full_outputs
                    .par_chunks_exact_mut(full_out_tile_bytes)
                    .zip(full_slabs.par_chunks_exact(full_slab_tile_bytes))
                    .for_each(|(out_tile, slab_tile)| unsafe {
                        mul_add_gfni_full_tile_all_outputs_avx512(
                            slab_tile,
                            batch_len,
                            GFNI_BATCH_CAP,
                            batch_tables_ref,
                            out_tile,
                        );
                    });
            } else {
                for (out_tile, slab_tile) in full_outputs
                    .chunks_exact_mut(full_out_tile_bytes)
                    .zip(full_slabs.chunks_exact(full_slab_tile_bytes))
                {
                    unsafe {
                        mul_add_gfni_full_tile_all_outputs_avx512(
                            slab_tile,
                            batch_len,
                            GFNI_BATCH_CAP,
                            batch_tables_ref,
                            out_tile,
                        );
                    }
                }
            }
        }
    };

    if tail_bytes > 0 {
        if let Some(slots) = direct_slots {
            let mut run_tail = || unsafe {
                let tail_byte_start = full_tiles * GFNI_TILE_BYTES;
                let mut tail_slab = AlignedGfniTileSlab(
                    [const { std::mem::MaybeUninit::uninit() }; GFNI_BATCH_CAP * GFNI_TILE_BYTES],
                );
                let tail_base = tail_slab.0.as_mut_ptr().cast::<u8>();
                let mut tmp_tail = [0u8; GFNI_TILE_BYTES];
                for (slot_idx, slot_data) in slots.iter().enumerate() {
                    prepare_gfni_avx512(
                        &slot_data[tail_byte_start..chunk_len],
                        &mut tmp_tail[..tail_bytes],
                    );
                    std::ptr::copy_nonoverlapping(
                        tmp_tail.as_ptr(),
                        tail_base.add(slot_idx * tail_bytes),
                        tail_bytes,
                    );
                }
                let active_tail = std::slice::from_raw_parts(tail_base, batch_len * tail_bytes);
                mul_add_gfni_tail_tile_all_outputs_avx512(
                    active_tail,
                    tail_bytes,
                    batch_len,
                    GFNI_BATCH_CAP,
                    batch_tables_ref,
                    tail_outputs,
                );
            };
            if use_parallel {
                rayon::join(run_full, run_tail);
            } else {
                run_full();
                run_tail();
            }
        } else {
            let tail_slab = &pre_staged_slab[full_slab_total..GFNI_BATCH_CAP * padded_bytes];
            let mut run_tail = || unsafe {
                mul_add_gfni_tail_tile_all_outputs_avx512(
                    tail_slab,
                    tail_bytes,
                    batch_len,
                    GFNI_BATCH_CAP,
                    batch_tables_ref,
                    tail_outputs,
                );
            };
            if use_parallel {
                rayon::join(run_full, run_tail);
            } else {
                run_full();
                run_tail();
            }
        }
    } else {
        run_full();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::{build_split_mul_table, process_slice_multiply_add};

    #[test]
    fn gfni_table_matches_galois_all_coeffs_and_basis() {
        for &coeff in &[0u16, 1, 2, 7, 0x0101, 0x1234, 0x8001, 0xDEAD, 0xFFFF] {
            let t = GfniTable::from_coeff(coeff);
            let c = Galois16::new(coeff);
            for &x in &[0u16, 1, 0x00FF, 0xFF00, 0xA55A, 0x5AA5, 0xCAFE, 0xFFFF] {
                let lo = x as u8;
                let hi = (x >> 8) as u8;
                let mut out_lo = 0u8;
                let mut out_hi = 0u8;
                for out_bit in 0..8usize {
                    let ll_row = t.ll.to_le_bytes()[7 - out_bit];
                    let lh_row = t.lh.to_le_bytes()[7 - out_bit];
                    let hl_row = t.hl.to_le_bytes()[7 - out_bit];
                    let hh_row = t.hh.to_le_bytes()[7 - out_bit];
                    let bit_lo = ((ll_row & lo).count_ones() ^ (lh_row & hi).count_ones()) & 1;
                    let bit_hi = ((hl_row & lo).count_ones() ^ (hh_row & hi).count_ones()) & 1;
                    out_lo |= (bit_lo as u8) << out_bit;
                    out_hi |= (bit_hi as u8) << out_bit;
                }
                let got = (out_lo as u16) | ((out_hi as u16) << 8);
                let exp = (c * Galois16::new(x)).value();
                assert_eq!(got, exp, "mismatch for coeff={coeff:#x}, x={x:#x}");
            }
        }
    }

    #[test]
    fn gfni_tile_flush_matches_scalar_reference() {
        if !is_gfni_avx512_supported() {
            return;
        }

        let source_count = 132usize;
        let output_count = 9usize;
        for &chunk_len in &[
            0usize, 2, 16, 128, 130, 256, 258, 384, 512, 1024, 1026, 1540,
        ] {
            let padded_bytes = gfni_padded_bytes(chunk_len);
            let inputs: Vec<Vec<u8>> = (0..source_count)
                .map(|s| {
                    (0..chunk_len)
                        .map(|i| ((s * 53 + i * 17 + 11) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let coeffs: Vec<u16> = (0..output_count)
                .flat_map(|o| {
                    (0..source_count).map(move |s| match (o, s) {
                        (0, _) => 1,
                        (1, s) if s % 5 == 0 => 0,
                        // Exercise reusing `batch_tables` slots across `> 1` -> `<= 1` -> `> 1`.
                        (2, s) if (GFNI_BATCH_CAP..GFNI_BATCH_CAP * 2).contains(&s) => {
                            (s % 2) as u16
                        }
                        _ => (((o * 131 + s * 97 + 3) % 65534) + 1) as u16,
                    })
                })
                .collect();

            let mut expected = vec![vec![0u8; chunk_len]; output_count];
            for o in 0..output_count {
                for s in 0..source_count {
                    let c = coeffs[o * source_count + s];
                    if c != 0 {
                        let table = build_split_mul_table(Galois16::new(c));
                        process_slice_multiply_add(&inputs[s], &mut expected[o], &table);
                    }
                }
            }

            // Direct-slots path (batch 0: 64 slots, batch 1: 64 slots, batch 2: 4 slots).
            let mut output_tiles = vec![0u8; output_count * padded_bytes];
            let mut batch_tables = vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP];
            for start in (0..source_count).step_by(GFNI_BATCH_CAP) {
                let end = (start + GFNI_BATCH_CAP).min(source_count);
                let indices: Vec<usize> = (start..end).collect();
                let slots: Vec<&[u8]> = indices.iter().map(|&idx| inputs[idx].as_slice()).collect();
                unsafe {
                    flush_gfni_tile_slots(
                        &mut batch_tables,
                        &coeffs,
                        source_count,
                        output_count,
                        &indices,
                        chunk_len,
                        &mut output_tiles,
                        Some(&slots),
                        &[],
                    );
                }
            }

            for o in 0..output_count {
                let mut got = vec![0u8; chunk_len];
                unsafe {
                    finish_gfni_output_tiles_avx512(
                        &output_tiles,
                        output_count,
                        chunk_len,
                        o,
                        &mut got,
                    );
                }
                assert_eq!(
                    got, expected[o],
                    "direct mismatch chunk_len={chunk_len} o={o}"
                );
            }

            // Pre-staged slab path.
            output_tiles.fill(0);
            let mut pre_slab = vec![0u8; GFNI_BATCH_CAP * padded_bytes];
            for start in (0..source_count).step_by(GFNI_BATCH_CAP) {
                let end = (start + GFNI_BATCH_CAP).min(source_count);
                let indices: Vec<usize> = (start..end).collect();
                for (slot, &s) in indices.iter().enumerate() {
                    unsafe {
                        prepare_gfni_slot_avx512(&inputs[s], padded_bytes, &mut pre_slab, slot);
                    }
                }
                unsafe {
                    flush_gfni_tile_slots(
                        &mut batch_tables,
                        &coeffs,
                        source_count,
                        output_count,
                        &indices,
                        chunk_len,
                        &mut output_tiles,
                        None,
                        &pre_slab,
                    );
                }
            }

            for o in 0..output_count {
                let mut got = vec![0u8; chunk_len];
                unsafe {
                    finish_gfni_output_tiles_avx512(
                        &output_tiles,
                        output_count,
                        chunk_len,
                        o,
                        &mut got,
                    );
                }
                assert_eq!(
                    got, expected[o],
                    "slab mismatch chunk_len={chunk_len} o={o}"
                );
            }
        }
    }

    #[test]
    fn gfni_overpadded_slot_zero_fills_trailing_tiles() {
        if !is_gfni_avx512_supported() {
            return;
        }
        let src: Vec<u8> = (0..128).map(|i| (i * 7 + 3) as u8).collect();
        for &padded_bytes in &[1152usize, 2048] {
            let mut slab = vec![0xAAu8; GFNI_BATCH_CAP * padded_bytes];
            unsafe {
                prepare_gfni_slot_avx512(&src, padded_bytes, &mut slab, 0);
            }
            let mut roundtrip = vec![0u8; padded_bytes];
            let full_tiles = padded_bytes / GFNI_TILE_BYTES;
            let tail_bytes = padded_bytes % GFNI_TILE_BYTES;
            for tile_idx in 0..full_tiles {
                let s = tile_idx * GFNI_BATCH_CAP * GFNI_TILE_BYTES;
                let d = tile_idx * GFNI_TILE_BYTES;
                unsafe {
                    finish_gfni_avx512(
                        &slab[s..s + GFNI_TILE_BYTES],
                        &mut roundtrip[d..d + GFNI_TILE_BYTES],
                    );
                }
            }
            if tail_bytes > 0 {
                let s = full_tiles * GFNI_BATCH_CAP * GFNI_TILE_BYTES;
                let d = full_tiles * GFNI_TILE_BYTES;
                unsafe {
                    finish_gfni_avx512(&slab[s..s + tail_bytes], &mut roundtrip[d..d + tail_bytes]);
                }
            }
            assert_eq!(&roundtrip[..src.len()], src.as_slice());
            assert!(roundtrip[src.len()..].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn gfni_partial_129_and_tail_chunks_match_scalar() {
        if !is_gfni_avx512_supported() {
            return;
        }
        let source_count = 6usize;
        let output_count = 5usize;
        let coeffs: Vec<u16> = (0..source_count * output_count)
            .map(|i| ((i * 73 + 1) & 0xFFFF) as u16)
            .collect();
        let source_indices: Vec<usize> = (0..source_count).collect();

        // 129 -> 1 partial full tile (padded 256); 33 -> 1 tail pair (128); 385 -> 1 full + 1 tail (128).
        for &chunk_len in &[33usize, 129, 257, 385] {
            let padded_bytes = gfni_padded_bytes(chunk_len);
            let inputs: Vec<Vec<u8>> = (0..source_count)
                .map(|s| {
                    (0..chunk_len)
                        .map(|i| ((i * 19 + s * 23 + 5) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let slot_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();

            let mut output_tiles = vec![0u8; output_count * padded_bytes];
            let mut batch_tables = vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP];
            unsafe {
                flush_gfni_tile_slots(
                    &mut batch_tables,
                    &coeffs,
                    source_count,
                    output_count,
                    &source_indices,
                    chunk_len,
                    &mut output_tiles,
                    Some(&slot_refs),
                    &[],
                );
            }

            for o in 0..output_count {
                let mut expected = vec![0u8; chunk_len];
                for s in 0..source_count {
                    let tbl = build_split_mul_table(Galois16::new(coeffs[o * source_count + s]));
                    process_slice_multiply_add(&inputs[s], &mut expected, &tbl);
                }
                let mut got = vec![0u8; chunk_len];
                unsafe {
                    finish_gfni_output_tiles_avx512(
                        &output_tiles,
                        output_count,
                        chunk_len,
                        o,
                        &mut got,
                    );
                }
                assert_eq!(
                    got, expected,
                    "GFNI partial/tail mismatch chunk_len={chunk_len} o={o}"
                );
            }
        }
    }
}
