//! PSHUFB-based GF(2^16) multiplication for Reed-Solomon error correction
//!
//! ## Performance
//!
//! Parallel reconstruction with PSHUFB SIMD optimizations achieves significant speedups
//! over par2cmdline on x86_64 systems with AVX2/SSSE3 support.
//!
//! See `docs/SIMD_OPTIMIZATION.md` for detailed performance analysis and benchmarks.
//!
//! ## Vandermonde Polynomial
//!
//! PAR2 uses the primitive irreducible polynomial **0x1100B** (x¹⁶ + x¹² + x³ + x + 1)
//! as the generator for GF(2^16) to construct the Vandermonde matrix for Reed-Solomon codes.
//! This specific polynomial is mandated by the PAR2 specification and cannot be changed.
//!
//! ## PSHUFB Technique
//!
//! This implements the "Screaming Fast Galois Field Arithmetic" technique from
//! James Plank's paper: "Screaming Fast Galois Field Arithmetic Using Intel SIMD Instructions"
//! (http://web.eecs.utk.edu/~plank/plank/papers/FAST-2013-GF.html)
//!
//! Implementation inspired by the galois_2p8 crate (https://github.com/djsweet/galois_2p8)
//! which is MIT licensed. This implementation has been adapted for GF(2^16) with AVX2.
//!
//! ### Algorithm Overview
//!
//! **Key insight**: PSHUFB can handle 16-entry (4-bit) lookups. We have 256-entry (8-bit) tables.
//! **Solution**: Split each byte into two nibbles and do two lookups.
//!
//! For GF(2^16) multiplication with 16-bit words:
//! - Input: 16-bit word = [high_byte:low_byte]
//! - tables.low[low_byte] ^ tables.high[high_byte] = result (16 bits)
//!
//! PSHUFB approach:
//! 1. Build 8 nibble tables (each 16 bytes) from 256-entry tables:
//!    - For tables.low[0-255] (produces u16):
//!      - low_input_lo_nibble -> [result_lo_byte, result_hi_byte]
//!      - low_input_hi_nibble -> [result_lo_byte, result_hi_byte]
//!    - For tables.high[0-255] (produces u16):
//!      - high_input_lo_nibble -> [result_lo_byte, result_hi_byte]
//!      - high_input_hi_nibble -> [result_lo_byte, result_hi_byte]
//!
//! 2. Process 32 bytes (16 words) at a time with AVX2:
//!    - Separate even/odd bytes
//!    - Extract nibbles with masks and shifts
//!    - PSHUFB lookups for each nibble
//!    - XOR results together
//!
//! **Memory savings**: 8 tables × 16 bytes = 128 bytes (vs 2 tables × 256 × 2 bytes = 1024 bytes)

#[cfg(target_arch = "x86_64")]
use super::super::codec::SplitMulTable;
#[cfg(target_arch = "x86_64")]
use super::common::{
    build_nibble_tables, build_nibble_tables_from_coeff, process_slice_multiply_add_nibbles,
    process_slice_xor, NibbleTables,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Prepared AVX2 PSHUFB tables for one GF(2^16) coefficient.
///
/// Building these tables is pure setup work. Create hot paths keep one prepared
/// value per `(recovery output, source input)` coefficient and reuse it for all
/// chunks.
#[derive(Debug, Clone)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2PreparedCoeff {
    low: NibbleTables,
    high: NibbleTables,
}

#[cfg(target_arch = "x86_64")]
impl Avx2PreparedCoeff {
    /// Synthesize AVX2 PSHUFB nibble tables directly from a `u16` coefficient.
    #[inline]
    pub fn from_coeff(coeff: u16) -> Self {
        let (low, high) = build_nibble_tables_from_coeff(coeff);
        Self { low, high }
    }
}

/// Prepare AVX2 PSHUFB tables for a split multiplication table.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn prepare_avx2_coeff(tables: &SplitMulTable) -> Avx2PreparedCoeff {
    Avx2PreparedCoeff {
        low: build_nibble_tables(&tables.low),
        high: build_nibble_tables(&tables.high),
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2CoeffVectors {
    low_lo_nib_lo: __m256i,
    low_lo_nib_hi: __m256i,
    low_hi_nib_lo: __m256i,
    low_hi_nib_hi: __m256i,
    high_lo_nib_lo: __m256i,
    high_lo_nib_hi: __m256i,
    high_hi_nib_lo: __m256i,
    high_hi_nib_hi: __m256i,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
unsafe fn load_coeff_vectors(prepared: &Avx2PreparedCoeff) -> Avx2CoeffVectors {
    Avx2CoeffVectors {
        low_lo_nib_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.low.lo_nib_lo_byte.as_ptr() as *const __m128i,
        )),
        low_lo_nib_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.low.lo_nib_hi_byte.as_ptr() as *const __m128i,
        )),
        low_hi_nib_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.low.hi_nib_lo_byte.as_ptr() as *const __m128i,
        )),
        low_hi_nib_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.low.hi_nib_hi_byte.as_ptr() as *const __m128i,
        )),
        high_lo_nib_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.high.lo_nib_lo_byte.as_ptr() as *const __m128i,
        )),
        high_lo_nib_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.high.lo_nib_hi_byte.as_ptr() as *const __m128i,
        )),
        high_hi_nib_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.high.hi_nib_lo_byte.as_ptr() as *const __m128i,
        )),
        high_hi_nib_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(
            prepared.high.hi_nib_hi_byte.as_ptr() as *const __m128i,
        )),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
unsafe fn multiply_vec_pshufb(
    in_vec: __m256i,
    tables: &Avx2CoeffVectors,
    mask_0x0f: __m256i,
) -> __m256i {
    let low_bytes = _mm256_and_si256(in_vec, _mm256_set1_epi16(0x00FF));
    let high_bytes = _mm256_srli_epi16(in_vec, 8);

    let low_lo_nib = _mm256_and_si256(low_bytes, mask_0x0f);
    let low_hi_nib = _mm256_and_si256(_mm256_srli_epi16(low_bytes, 4), mask_0x0f);

    let low_lo_nib_result_lo = _mm256_shuffle_epi8(tables.low_lo_nib_lo, low_lo_nib);
    let low_lo_nib_result_hi = _mm256_shuffle_epi8(tables.low_lo_nib_hi, low_lo_nib);
    let low_hi_nib_result_lo = _mm256_shuffle_epi8(tables.low_hi_nib_lo, low_hi_nib);
    let low_hi_nib_result_hi = _mm256_shuffle_epi8(tables.low_hi_nib_hi, low_hi_nib);

    let low_byte_result_lo = _mm256_xor_si256(low_lo_nib_result_lo, low_hi_nib_result_lo);
    let low_byte_result_hi = _mm256_xor_si256(low_lo_nib_result_hi, low_hi_nib_result_hi);

    let high_lo_nib = _mm256_and_si256(high_bytes, mask_0x0f);
    let high_hi_nib = _mm256_and_si256(_mm256_srli_epi16(high_bytes, 4), mask_0x0f);

    let high_lo_nib_result_lo = _mm256_shuffle_epi8(tables.high_lo_nib_lo, high_lo_nib);
    let high_lo_nib_result_hi = _mm256_shuffle_epi8(tables.high_lo_nib_hi, high_lo_nib);
    let high_hi_nib_result_lo = _mm256_shuffle_epi8(tables.high_hi_nib_lo, high_hi_nib);
    let high_hi_nib_result_hi = _mm256_shuffle_epi8(tables.high_hi_nib_hi, high_hi_nib);

    let high_byte_result_lo = _mm256_xor_si256(high_lo_nib_result_lo, high_hi_nib_result_lo);
    let high_byte_result_hi = _mm256_xor_si256(high_lo_nib_result_hi, high_hi_nib_result_hi);

    let result_lo = _mm256_xor_si256(low_byte_result_lo, high_byte_result_lo);
    let result_hi = _mm256_xor_si256(low_byte_result_hi, high_byte_result_hi);

    _mm256_or_si256(result_lo, _mm256_slli_epi16(result_hi, 8))
}

/// Build nibble lookup tables for PSHUFB
///
/// Wrapper around common build_nibble_tables() for backwards compatibility.
/// Returns tables as a tuple for use with PSHUFB implementation.
#[cfg(target_arch = "x86_64")]
#[cfg(test)]
fn build_pshufb_tables(table: &[u16; 256]) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    let nibbles = build_nibble_tables(table);
    (
        nibbles.lo_nib_lo_byte,
        nibbles.lo_nib_hi_byte,
        nibbles.hi_nib_lo_byte,
        nibbles.hi_nib_hi_byte,
    )
}

/// PSHUFB-accelerated GF(2^16) multiply-add using AVX2
///
/// Processes 32 bytes (16 x 16-bit words) per iteration using parallel nibble lookups.
///
/// # Safety
/// - Requires AVX2 and SSSE3 CPU support. Caller must ensure CPU has these features before calling.
/// - `input` and `output` slices must each be at least 32 bytes long for full processing.
/// - Only the first `min(input.len(), output.len())` bytes are processed; if less than 32, the function returns immediately.
/// - The memory pointed to by `input` and `output` must be valid for reads and writes of the required length.
/// - The function uses unaligned loads/stores, so alignment is not strictly required, but for best performance, 16- or 32-byte alignment is recommended.
/// - `input` and `output` must not alias (i.e., must not overlap in memory).
/// - The `tables` argument must point to valid lookup tables as expected by the function.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn process_slice_multiply_add_pshufb(
    input: &[u8],
    output: &mut [u8],
    tables: &SplitMulTable,
) {
    let prepared = prepare_avx2_coeff(tables);
    process_slice_multiply_add_prepared_avx2(input, output, &prepared, tables);
}

/// PSHUFB-accelerated GF(2^16) multiply-add using precomputed nibble tables.
///
/// # Safety
/// Requires AVX2 and SSSE3 CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn process_slice_multiply_add_prepared_avx2(
    input: &[u8],
    output: &mut [u8],
    prepared: &Avx2PreparedCoeff,
    _scalar_tables: &SplitMulTable,
) {
    process_slice_multiply_add_prepared_avx2_inner(input, output, prepared);
}

/// PSHUFB-accelerated GF(2^16) multiply-add synthesizing tables from `coeff` on the stack.
///
/// # Safety
/// Requires AVX2 and SSSE3 CPU support. `input` and `output` must not alias.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn process_slice_multiply_add_coeff_avx2(input: &[u8], output: &mut [u8], coeff: u16) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        process_slice_xor_avx2(input, output);
        return;
    }
    let prepared = Avx2PreparedCoeff::from_coeff(coeff);
    process_slice_multiply_add_prepared_avx2_inner(input, output, &prepared);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
unsafe fn process_slice_xor_avx2(input: &[u8], output: &mut [u8]) {
    let len = input.len().min(output.len());
    let mut pos = 0;
    let avx_end = (len / 32) * 32;
    let input_ptr = input.as_ptr();
    let output_ptr = output.as_mut_ptr();

    while pos < avx_end {
        let in_vec = _mm256_loadu_si256(input_ptr.add(pos) as *const __m256i);
        let out_vec = _mm256_loadu_si256(output_ptr.add(pos) as *const __m256i);
        _mm256_storeu_si256(
            output_ptr.add(pos) as *mut __m256i,
            _mm256_xor_si256(out_vec, in_vec),
        );
        pos += 32;
    }

    if pos < len {
        process_slice_xor(&input[pos..len], &mut output[pos..len]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
unsafe fn process_slice_multiply_add_prepared_avx2_inner(
    input: &[u8],
    output: &mut [u8],
    prepared: &Avx2PreparedCoeff,
) {
    let len = input.len().min(output.len());

    // Need at least 32 bytes for AVX2 processing
    if len < 32 {
        process_slice_multiply_add_nibbles(input, output, &prepared.low, &prepared.high);
        return;
    }

    let table_vectors = load_coeff_vectors(prepared);
    let mask_0x0f = _mm256_set1_epi8(0x0F);

    // Process 32 bytes at a time
    let mut pos = 0;
    let avx_end = (len / 32) * 32;

    let input_ptr = input.as_ptr();
    let output_ptr = output.as_ptr();
    let both_aligned =
        (input_ptr as usize).is_multiple_of(32) && (output_ptr as usize).is_multiple_of(32);

    while pos < avx_end {
        let in_vec = if both_aligned {
            _mm256_load_si256(input_ptr.add(pos) as *const __m256i)
        } else {
            _mm256_loadu_si256(input_ptr.add(pos) as *const __m256i)
        };
        let out_vec = if both_aligned {
            _mm256_load_si256(output_ptr.add(pos) as *const __m256i)
        } else {
            _mm256_loadu_si256(output_ptr.add(pos) as *const __m256i)
        };

        let result = multiply_vec_pshufb(in_vec, &table_vectors, mask_0x0f);
        let final_result = _mm256_xor_si256(out_vec, result);

        if both_aligned {
            _mm256_store_si256(output.as_mut_ptr().add(pos) as *mut __m256i, final_result);
        } else {
            _mm256_storeu_si256(output.as_mut_ptr().add(pos) as *mut __m256i, final_result);
        }

        pos += 32;
    }

    if pos < len {
        process_slice_multiply_add_nibbles(
            &input[pos..len],
            &mut output[pos..len],
            &prepared.low,
            &prepared.high,
        );
    }
}

/// PSHUFB-accelerated multiply-add for two inputs into one output.
///
/// This is the first packed create kernel: it loads/stores the output once for
/// two staged source inputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn process_slices_multiply_add_prepared_avx2_x2(
    input_a: &[u8],
    prepared_a: &Avx2PreparedCoeff,
    _scalar_a: &SplitMulTable,
    input_b: &[u8],
    prepared_b: &Avx2PreparedCoeff,
    _scalar_b: &SplitMulTable,
    output: &mut [u8],
) {
    process_slices_multiply_add_prepared_avx2_x2_inner(
        input_a, prepared_a, input_b, prepared_b, output,
    );
}

/// PSHUFB-accelerated multiply-add for two inputs synthesizing tables from raw `u16` coefficients.
///
/// # Safety
/// Requires AVX2 and SSSE3 CPU support. Neither input may alias `output`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn process_slices_multiply_add_coeff_avx2_x2(
    input_a: &[u8],
    coeff_a: u16,
    input_b: &[u8],
    coeff_b: u16,
    output: &mut [u8],
) {
    if coeff_a <= 1 || coeff_b <= 1 {
        process_slice_multiply_add_coeff_avx2(input_a, output, coeff_a);
        process_slice_multiply_add_coeff_avx2(input_b, output, coeff_b);
        return;
    }

    let prepared_a = Avx2PreparedCoeff::from_coeff(coeff_a);
    let prepared_b = Avx2PreparedCoeff::from_coeff(coeff_b);
    process_slices_multiply_add_prepared_avx2_x2_inner(
        input_a,
        &prepared_a,
        input_b,
        &prepared_b,
        output,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "ssse3")]
unsafe fn process_slices_multiply_add_prepared_avx2_x2_inner(
    input_a: &[u8],
    prepared_a: &Avx2PreparedCoeff,
    input_b: &[u8],
    prepared_b: &Avx2PreparedCoeff,
    output: &mut [u8],
) {
    let len = input_a.len().min(input_b.len()).min(output.len());
    if len < 32 {
        process_slice_multiply_add_nibbles(input_a, output, &prepared_a.low, &prepared_a.high);
        process_slice_multiply_add_nibbles(input_b, output, &prepared_b.low, &prepared_b.high);
        return;
    }

    let table_a = load_coeff_vectors(prepared_a);
    let table_b = load_coeff_vectors(prepared_b);
    let mask_0x0f = _mm256_set1_epi8(0x0F);

    let mut pos = 0;
    let avx_end = (len / 32) * 32;
    let input_a_ptr = input_a.as_ptr();
    let input_b_ptr = input_b.as_ptr();
    let output_ptr = output.as_mut_ptr();
    let all_aligned = (input_a_ptr as usize).is_multiple_of(32)
        && (input_b_ptr as usize).is_multiple_of(32)
        && (output_ptr as usize).is_multiple_of(32);

    while pos < avx_end {
        let in_a = if all_aligned {
            _mm256_load_si256(input_a_ptr.add(pos) as *const __m256i)
        } else {
            _mm256_loadu_si256(input_a_ptr.add(pos) as *const __m256i)
        };
        let in_b = if all_aligned {
            _mm256_load_si256(input_b_ptr.add(pos) as *const __m256i)
        } else {
            _mm256_loadu_si256(input_b_ptr.add(pos) as *const __m256i)
        };
        let out_vec = if all_aligned {
            _mm256_load_si256(output_ptr.add(pos) as *const __m256i)
        } else {
            _mm256_loadu_si256(output_ptr.add(pos) as *const __m256i)
        };

        let result_a = multiply_vec_pshufb(in_a, &table_a, mask_0x0f);
        let result_b = multiply_vec_pshufb(in_b, &table_b, mask_0x0f);
        let final_result = _mm256_xor_si256(out_vec, _mm256_xor_si256(result_a, result_b));

        if all_aligned {
            _mm256_store_si256(output_ptr.add(pos) as *mut __m256i, final_result);
        } else {
            _mm256_storeu_si256(output_ptr.add(pos) as *mut __m256i, final_result);
        }

        pos += 32;
    }

    if pos < len {
        process_slice_multiply_add_nibbles(
            &input_a[pos..len],
            &mut output[pos..len],
            &prepared_a.low,
            &prepared_a.high,
        );
        process_slice_multiply_add_nibbles(
            &input_b[pos..len],
            &mut output[pos..len],
            &prepared_b.low,
            &prepared_b.high,
        );
    }
}

/// Tile size in bytes for the split-byte AVX2 `shuffle2x` engine (1 KiB).
///
/// With 12 inputs per batch, one tile slab is `12 * 1 KiB = 12 KiB` per worker
/// (`24 KiB` across two SMT siblings sharing a 32 KiB L1d cache), and 200
/// outputs occupy `200 KiB` per worker (`400 KiB` per SMT pair, fitting inside
/// Zen 3's 512 KiB L2 as well as Zen 4's 1 MiB L2).
#[cfg(target_arch = "x86_64")]
pub const SHUFFLE2X_TILE_BYTES: usize = 1024;

/// Batch capacity for the split-byte AVX2 `shuffle2x` engine.
#[cfg(target_arch = "x86_64")]
pub const SHUFFLE2X_BATCH_CAP: usize = 12;

/// Precomputed 4-vector AVX2 `vpshufb` lookup tables for one GF(2^16)
/// coefficient in split-byte `shuffle2x` layout.
///
/// Stored once per `(recovery_idx, batch_slot)` per batch so every tile worker
/// loads 4 aligned YMM vectors instead of rebuilding nibble tables per tile.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Shuffle2xTable {
    pub norm_lo: [u8; 32],
    pub swap_lo: [u8; 32],
    pub norm_hi: [u8; 32],
    pub swap_hi: [u8; 32],
}

#[cfg(target_arch = "x86_64")]
impl Shuffle2xTable {
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            norm_lo: [0; 32],
            swap_lo: [0; 32],
            norm_hi: [0; 32],
            swap_hi: [0; 32],
        }
    }

    #[inline]
    #[must_use]
    pub fn from_coeff(coeff: u16) -> Self {
        let (low, high) = build_nibble_tables_from_coeff(coeff);
        let mut norm_lo = [0u8; 32];
        let mut swap_lo = [0u8; 32];
        let mut norm_hi = [0u8; 32];
        let mut swap_hi = [0u8; 32];

        norm_lo[..16].copy_from_slice(&low.lo_nib_lo_byte);
        norm_lo[16..].copy_from_slice(&high.lo_nib_hi_byte);
        swap_lo[..16].copy_from_slice(&low.lo_nib_hi_byte);
        swap_lo[16..].copy_from_slice(&high.lo_nib_lo_byte);
        norm_hi[..16].copy_from_slice(&low.hi_nib_lo_byte);
        norm_hi[16..].copy_from_slice(&high.hi_nib_hi_byte);
        swap_hi[..16].copy_from_slice(&low.hi_nib_hi_byte);
        swap_hi[16..].copy_from_slice(&high.hi_nib_lo_byte);

        Self {
            norm_lo,
            swap_lo,
            norm_hi,
            swap_hi,
        }
    }
}

/// Prepared byte length for a slice of `byte_len` bytes (rounded up to 32-byte AVX2 stride).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub const fn shuffle2x_padded_bytes(byte_len: usize) -> usize {
    byte_len.div_ceil(32) * 32
}

/// Convert interleaved PAR2 bytes into split-byte AVX2 `shuffle2x` layout:
/// each 32-byte vector stores 16 low bytes in lane 0 and 16 high bytes in lane 1.
/// Trailing partial bytes (< 32) are zero-padded.
///
/// # Safety
/// Requires AVX2 + SSSE3 support. `dst.len()` must be `shuffle2x_padded_bytes(src.len())`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn prepare_shuffle2x_avx2(src: &[u8], dst: &mut [u8]) {
    let padded = shuffle2x_padded_bytes(src.len());
    debug_assert!(dst.len() >= padded);

    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, // lane 0
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, // lane 1
    );

    let full = (src.len() / 32) * 32;
    let mut off = 0;
    while off < full {
        let v = _mm256_loadu_si256(src.as_ptr().add(off) as *const __m256i);
        let t = _mm256_shuffle_epi8(v, shuf);
        let split = _mm256_permute4x64_epi64(t, 0xD8);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut __m256i, split);
        off += 32;
    }

    if full < src.len() {
        let mut pad = [0u8; 32];
        pad[..src.len() - full].copy_from_slice(&src[full..]);
        let v = _mm256_loadu_si256(pad.as_ptr() as *const __m256i);
        let t = _mm256_shuffle_epi8(v, shuf);
        let split = _mm256_permute4x64_epi64(t, 0xD8);
        _mm256_storeu_si256(dst.as_mut_ptr().add(full) as *mut __m256i, split);
    }
}

/// Convert split-byte AVX2 `shuffle2x` layout back into interleaved PAR2 bytes.
///
/// # Safety
/// Requires AVX2 + SSSE3 support. `src.len()` must be at least `shuffle2x_padded_bytes(dst.len())`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn finish_shuffle2x_avx2(src: &[u8], dst: &mut [u8]) {
    let padded = shuffle2x_padded_bytes(dst.len());
    debug_assert!(src.len() >= padded);

    let shuf = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, // lane 0
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, // lane 1
    );

    let full = (dst.len() / 32) * 32;
    let mut off = 0;
    while off < full {
        let v = _mm256_loadu_si256(src.as_ptr().add(off) as *const __m256i);
        let t = _mm256_permute4x64_epi64(v, 0xD8);
        let interleaved = _mm256_shuffle_epi8(t, shuf);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut __m256i, interleaved);
        off += 32;
    }

    if full < dst.len() {
        let v = _mm256_loadu_si256(src.as_ptr().add(full) as *const __m256i);
        let t = _mm256_permute4x64_epi64(v, 0xD8);
        let interleaved = _mm256_shuffle_epi8(t, shuf);
        let mut pad = [0u8; 32];
        _mm256_storeu_si256(pad.as_mut_ptr() as *mut __m256i, interleaved);
        let rem = dst.len() - full;
        dst[full..].copy_from_slice(&pad[..rem]);
    }
}

/// Zero-spill 2-input split-byte `shuffle2x` multiply-accumulate on AVX2 using
/// precomputed `Shuffle2xTable`s.
///
/// Uses 8 YMM table registers + 5 working registers = 13 YMM registers total
/// (zero stack spills), 4 `vpshufb` per 32 bytes per input, and 1 shared
/// `vperm2i128` across both inputs.
///
/// # Safety
/// Requires AVX2 + SSSE3 support. All slice lengths must be equal and a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn mul_add_shuffle2x_avx2_x2(
    src_a: &[u8],
    table_a: &Shuffle2xTable,
    src_b: &[u8],
    table_b: &Shuffle2xTable,
    dst: &mut [u8],
) {
    let len = dst.len();
    debug_assert_eq!(src_a.len(), len);
    debug_assert_eq!(src_b.len(), len);
    debug_assert_eq!(len % 32, 0);

    let norm_lo_a = _mm256_load_si256(table_a.norm_lo.as_ptr() as *const __m256i);
    let swap_lo_a = _mm256_load_si256(table_a.swap_lo.as_ptr() as *const __m256i);
    let norm_hi_a = _mm256_load_si256(table_a.norm_hi.as_ptr() as *const __m256i);
    let swap_hi_a = _mm256_load_si256(table_a.swap_hi.as_ptr() as *const __m256i);
    let norm_lo_b = _mm256_load_si256(table_b.norm_lo.as_ptr() as *const __m256i);
    let swap_lo_b = _mm256_load_si256(table_b.swap_lo.as_ptr() as *const __m256i);
    let norm_hi_b = _mm256_load_si256(table_b.norm_hi.as_ptr() as *const __m256i);
    let swap_hi_b = _mm256_load_si256(table_b.swap_hi.as_ptr() as *const __m256i);
    let mask_0f = _mm256_set1_epi8(0x0F);

    let a_ptr = src_a.as_ptr();
    let b_ptr = src_b.as_ptr();
    let d_ptr = dst.as_mut_ptr();

    let mut off = 0;
    while off < len {
        let data_a = _mm256_loadu_si256(a_ptr.add(off) as *const __m256i);
        let lo_a = _mm256_and_si256(data_a, mask_0f);
        let mut result = _mm256_shuffle_epi8(norm_lo_a, lo_a);
        let mut swapped = _mm256_shuffle_epi8(swap_lo_a, lo_a);
        let hi_a = _mm256_and_si256(_mm256_srli_epi16(data_a, 4), mask_0f);
        result = _mm256_xor_si256(result, _mm256_shuffle_epi8(norm_hi_a, hi_a));
        swapped = _mm256_xor_si256(swapped, _mm256_shuffle_epi8(swap_hi_a, hi_a));

        result = _mm256_xor_si256(result, _mm256_loadu_si256(d_ptr.add(off) as *const __m256i));

        let data_b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let lo_b = _mm256_and_si256(data_b, mask_0f);
        result = _mm256_xor_si256(result, _mm256_shuffle_epi8(norm_lo_b, lo_b));
        swapped = _mm256_xor_si256(swapped, _mm256_shuffle_epi8(swap_lo_b, lo_b));
        let hi_b = _mm256_and_si256(_mm256_srli_epi16(data_b, 4), mask_0f);
        result = _mm256_xor_si256(result, _mm256_shuffle_epi8(norm_hi_b, hi_b));
        swapped = _mm256_xor_si256(swapped, _mm256_shuffle_epi8(swap_hi_b, hi_b));

        swapped = _mm256_permute2x128_si256(swapped, swapped, 0x01);
        result = _mm256_xor_si256(result, swapped);
        _mm256_storeu_si256(d_ptr.add(off) as *mut __m256i, result);

        off += 32;
    }
}

/// Zero-spill single-input split-byte `shuffle2x` multiply-accumulate on AVX2.
///
/// # Safety
/// Requires AVX2 + SSSE3 support. Slice lengths must be equal and a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "ssse3")]
pub unsafe fn mul_add_shuffle2x_avx2_x1(src: &[u8], table: &Shuffle2xTable, dst: &mut [u8]) {
    let len = dst.len();
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(len % 32, 0);

    let norm_lo = _mm256_load_si256(table.norm_lo.as_ptr() as *const __m256i);
    let swap_lo = _mm256_load_si256(table.swap_lo.as_ptr() as *const __m256i);
    let norm_hi = _mm256_load_si256(table.norm_hi.as_ptr() as *const __m256i);
    let swap_hi = _mm256_load_si256(table.swap_hi.as_ptr() as *const __m256i);
    let mask_0f = _mm256_set1_epi8(0x0F);

    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut off = 0;
    while off < len {
        let data = _mm256_loadu_si256(s_ptr.add(off) as *const __m256i);
        let lo = _mm256_and_si256(data, mask_0f);
        let mut result = _mm256_shuffle_epi8(norm_lo, lo);
        let mut swapped = _mm256_shuffle_epi8(swap_lo, lo);
        let hi = _mm256_and_si256(_mm256_srli_epi16(data, 4), mask_0f);
        result = _mm256_xor_si256(result, _mm256_shuffle_epi8(norm_hi, hi));
        swapped = _mm256_xor_si256(swapped, _mm256_shuffle_epi8(swap_hi, hi));

        result = _mm256_xor_si256(result, _mm256_loadu_si256(d_ptr.add(off) as *const __m256i));
        swapped = _mm256_permute2x128_si256(swapped, swapped, 0x01);
        result = _mm256_xor_si256(result, swapped);
        _mm256_storeu_si256(d_ptr.add(off) as *mut __m256i, result);

        off += 32;
    }
}

/// XOR one split-byte tile directly into `dst` (used for `coeff == 1`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn xor_shuffle2x_avx2(src: &[u8], dst: &mut [u8]) {
    let len = dst.len();
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(len % 32, 0);
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut off = 0;
    while off < len {
        let a = _mm256_loadu_si256(s_ptr.add(off) as *const __m256i);
        let b = _mm256_loadu_si256(d_ptr.add(off) as *const __m256i);
        _mm256_storeu_si256(d_ptr.add(off) as *mut __m256i, _mm256_xor_si256(a, b));
        off += 32;
    }
}

/// Sweep a single L1-resident split-byte input tile slab across all recovery outputs on AVX2.
///
/// # Safety
/// Requires AVX2 + SSSE3 support.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mul_add_shuffle2x_tile_all_outputs_avx2(
    slab_tile: &[u8],
    tile_bytes: usize,
    batch_len: usize,
    batch_stride: usize,
    source_indices: &[usize],
    source_count: usize,
    coeffs: &[u16],
    batch_tables: &[Shuffle2xTable],
    outputs_tile: &mut [u8],
) {
    debug_assert_eq!(tile_bytes % 32, 0);

    for (recovery_idx, out_tile) in outputs_tile.chunks_exact_mut(tile_bytes).enumerate() {
        let coeff_row = &coeffs[recovery_idx * source_count..(recovery_idx + 1) * source_count];
        let table_row =
            &batch_tables[recovery_idx * batch_stride..recovery_idx * batch_stride + batch_len];

        let mut pending: Option<usize> = None;
        for slot in 0..batch_len {
            let coeff = coeff_row[source_indices[slot]];
            if coeff == 0 {
                continue;
            }
            if coeff == 1 {
                let src = &slab_tile[slot * tile_bytes..(slot + 1) * tile_bytes];
                xor_shuffle2x_avx2(src, out_tile);
                continue;
            }

            if let Some(slot_a) = pending.take() {
                let src_a = &slab_tile[slot_a * tile_bytes..(slot_a + 1) * tile_bytes];
                let src_b = &slab_tile[slot * tile_bytes..(slot + 1) * tile_bytes];
                mul_add_shuffle2x_avx2_x2(
                    src_a,
                    &table_row[slot_a],
                    src_b,
                    &table_row[slot],
                    out_tile,
                );
            } else {
                pending = Some(slot);
            }
        }

        if let Some(slot_a) = pending {
            let src_a = &slab_tile[slot_a * tile_bytes..(slot_a + 1) * tile_bytes];
            mul_add_shuffle2x_avx2_x1(src_a, &table_row[slot_a], out_tile);
        }
    }
}

/// Build `Shuffle2xTable` rows and accumulate one batch into split-byte tiled outputs.
///
/// When `direct_slots` is `Some(slots)`, transposes each 1 KiB tile lazily into a 12 KiB
/// L1d-resident slab inside the parallel tile loop instead of pre-staging `pre_staged_slab`.
///
/// # Safety
/// Requires AVX2 and SSSE3 CPU support.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flush_shuffle2x_tile_slots(
    batch_tables: &mut [Shuffle2xTable],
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
        batch_len <= SHUFFLE2X_BATCH_CAP,
        "batch_len ({batch_len}) exceeds SHUFFLE2X_BATCH_CAP ({SHUFFLE2X_BATCH_CAP})"
    );
    let padded_bytes = shuffle2x_padded_bytes(chunk_len);
    assert!(
        batch_tables.len() >= output_count * SHUFFLE2X_BATCH_CAP,
        "batch_tables too small: {} < {}",
        batch_tables.len(),
        output_count * SHUFFLE2X_BATCH_CAP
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
            pre_staged_slab.len() >= SHUFFLE2X_BATCH_CAP * padded_bytes,
            "pre_staged_slab too small: {} < {}",
            pre_staged_slab.len(),
            SHUFFLE2X_BATCH_CAP * padded_bytes
        );
    }

    // Encode each output's active slot schedule once per batch so tiles skip zero
    // coefficients and avoid repeating `coeff_row[source_indices[slot]]` gathers.
    // Tag values: 0 = done, 1 = xor(slot), 2 = x1(slot), 3 = x2(slot_a, slot_b).
    #[derive(Clone, Copy, Default)]
    struct RowOp {
        kind: u8,
        slot_a: u8,
        slot_b: u8,
    }
    let schedule_stride = SHUFFLE2X_BATCH_CAP;
    let mut row_ops = vec![RowOp::default(); output_count * schedule_stride];

    let build_row_schedule =
        |out_idx: usize, table_row: &mut [Shuffle2xTable], ops_row: &mut [RowOp]| {
            let coeff_row = &coeffs[out_idx * source_count..(out_idx + 1) * source_count];
            let mut op_len = 0usize;
            let mut pending: Option<u8> = None;
            for (slot, &source_idx) in source_indices.iter().enumerate() {
                let coeff = coeff_row[source_idx];
                if coeff == 0 {
                    continue;
                }
                if coeff == 1 {
                    ops_row[op_len] = RowOp {
                        kind: 1,
                        slot_a: slot as u8,
                        slot_b: 0,
                    };
                    op_len += 1;
                    continue;
                }
                table_row[slot] = Shuffle2xTable::from_coeff(coeff);
                if let Some(slot_a) = pending.take() {
                    ops_row[op_len] = RowOp {
                        kind: 3,
                        slot_a,
                        slot_b: slot as u8,
                    };
                    op_len += 1;
                } else {
                    pending = Some(slot as u8);
                }
            }
            if let Some(slot_a) = pending {
                ops_row[op_len] = RowOp {
                    kind: 2,
                    slot_a,
                    slot_b: 0,
                };
                op_len += 1;
            }
            if op_len < ops_row.len() {
                ops_row[op_len].kind = 0;
            }
        };

    let use_parallel = rayon::current_num_threads() > 1;
    if use_parallel && output_count >= 16 {
        batch_tables[..output_count * SHUFFLE2X_BATCH_CAP]
            .par_chunks_exact_mut(SHUFFLE2X_BATCH_CAP)
            .zip(row_ops.par_chunks_exact_mut(schedule_stride))
            .enumerate()
            .for_each(|(out_idx, (table_row, ops_row))| {
                build_row_schedule(out_idx, table_row, ops_row);
            });
    } else {
        for (out_idx, (table_row, ops_row)) in batch_tables[..output_count * SHUFFLE2X_BATCH_CAP]
            .chunks_exact_mut(SHUFFLE2X_BATCH_CAP)
            .zip(row_ops.chunks_exact_mut(schedule_stride))
            .enumerate()
        {
            build_row_schedule(out_idx, table_row, ops_row);
        }
    }

    let batch_tables_ref = &*batch_tables;
    let row_ops_ref = &*row_ops;
    let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
    let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
    let full_out_tile_bytes = output_count * SHUFFLE2X_TILE_BYTES;
    let full_slab_tile_bytes = SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES;
    let full_out_total = full_tiles * full_out_tile_bytes;
    let full_slab_total = full_tiles * full_slab_tile_bytes;

    let (full_outputs, tail_outputs) =
        output_tiles[..output_count * padded_bytes].split_at_mut(full_out_total);

    #[repr(C, align(32))]
    struct AlignedShuffleTileSlab(
        [std::mem::MaybeUninit<u8>; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES],
    );

    #[target_feature(enable = "avx2", enable = "ssse3")]
    #[inline]
    unsafe fn apply_scheduled_tile(
        slab_tile: &[u8],
        tile_bytes: usize,
        schedule_stride: usize,
        row_ops: &[RowOp],
        batch_tables: &[Shuffle2xTable],
        outputs_tile: &mut [u8],
    ) {
        debug_assert_eq!(tile_bytes % 32, 0);
        for (recovery_idx, out_tile) in outputs_tile.chunks_exact_mut(tile_bytes).enumerate() {
            let table_row = &batch_tables
                [recovery_idx * SHUFFLE2X_BATCH_CAP..(recovery_idx + 1) * SHUFFLE2X_BATCH_CAP];
            let ops_row =
                &row_ops[recovery_idx * schedule_stride..(recovery_idx + 1) * schedule_stride];
            for &op in ops_row {
                match op.kind {
                    0 => break,
                    1 => {
                        let s = op.slot_a as usize;
                        xor_shuffle2x_avx2(
                            &slab_tile[s * tile_bytes..(s + 1) * tile_bytes],
                            out_tile,
                        );
                    }
                    2 => {
                        let s = op.slot_a as usize;
                        mul_add_shuffle2x_avx2_x1(
                            &slab_tile[s * tile_bytes..(s + 1) * tile_bytes],
                            &table_row[s],
                            out_tile,
                        );
                    }
                    3 => {
                        let sa = op.slot_a as usize;
                        let sb = op.slot_b as usize;
                        mul_add_shuffle2x_avx2_x2(
                            &slab_tile[sa * tile_bytes..(sa + 1) * tile_bytes],
                            &table_row[sa],
                            &slab_tile[sb * tile_bytes..(sb + 1) * tile_bytes],
                            &table_row[sb],
                            out_tile,
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "ssse3")]
    unsafe fn prepare_and_mul_add_full_tile(
        slots: &[&[u8]],
        tile_idx: usize,
        chunk_len: usize,
        schedule_stride: usize,
        row_ops: &[RowOp],
        batch_tables: &[Shuffle2xTable],
        out_tile: &mut [u8],
    ) {
        let batch_len = slots.len();
        let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
        let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(chunk_len);
        let mut local_slab = AlignedShuffleTileSlab(
            [const { std::mem::MaybeUninit::uninit() }; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES],
        );
        let slab_base = local_slab.0.as_mut_ptr() as *mut u8;

        if byte_end - byte_start == SHUFFLE2X_TILE_BYTES {
            let shuf = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, // lane 0
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, // lane 1
            );
            for (slot_idx, slot_data) in slots.iter().enumerate() {
                let s = slot_data.as_ptr().add(byte_start);
                let d = slab_base.add(slot_idx * SHUFFLE2X_TILE_BYTES);
                let mut off = 0usize;
                while off < SHUFFLE2X_TILE_BYTES {
                    let v = _mm256_loadu_si256(s.add(off) as *const __m256i);
                    let t = _mm256_shuffle_epi8(v, shuf);
                    let split = _mm256_permute4x64_epi64(t, 0xD8);
                    _mm256_storeu_si256(d.add(off) as *mut __m256i, split);
                    off += 32;
                }
            }
        } else {
            let valid_len = byte_end - byte_start;
            let written = shuffle2x_padded_bytes(valid_len);
            let mut tmp_tile = [0u8; SHUFFLE2X_TILE_BYTES];
            for (slot_idx, slot_data) in slots.iter().enumerate() {
                prepare_shuffle2x_avx2(&slot_data[byte_start..byte_end], &mut tmp_tile);
                if written < SHUFFLE2X_TILE_BYTES {
                    tmp_tile[written..].fill(0);
                }
                std::ptr::copy_nonoverlapping(
                    tmp_tile.as_ptr(),
                    slab_base.add(slot_idx * SHUFFLE2X_TILE_BYTES),
                    SHUFFLE2X_TILE_BYTES,
                );
            }
        }

        let initialized_slab =
            std::slice::from_raw_parts(slab_base, batch_len * SHUFFLE2X_TILE_BYTES);
        apply_scheduled_tile(
            initialized_slab,
            SHUFFLE2X_TILE_BYTES,
            schedule_stride,
            row_ops,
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
                            schedule_stride,
                            row_ops_ref,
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
                            schedule_stride,
                            row_ops_ref,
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
                        apply_scheduled_tile(
                            slab_tile,
                            SHUFFLE2X_TILE_BYTES,
                            schedule_stride,
                            row_ops_ref,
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
                        apply_scheduled_tile(
                            slab_tile,
                            SHUFFLE2X_TILE_BYTES,
                            schedule_stride,
                            row_ops_ref,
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
                let tail_byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                let mut tail_slab = AlignedShuffleTileSlab(
                    [const { std::mem::MaybeUninit::uninit() };
                        SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES],
                );
                let tail_base = tail_slab.0.as_mut_ptr().cast::<u8>();
                let mut tmp_tail = [0u8; SHUFFLE2X_TILE_BYTES];
                for (slot_idx, slot_data) in slots.iter().enumerate() {
                    prepare_shuffle2x_avx2(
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
                apply_scheduled_tile(
                    active_tail,
                    tail_bytes,
                    schedule_stride,
                    row_ops_ref,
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
            let tail_slab = &pre_staged_slab[full_slab_total..SHUFFLE2X_BATCH_CAP * padded_bytes];
            let mut run_tail = || unsafe {
                apply_scheduled_tile(
                    tail_slab,
                    tail_bytes,
                    schedule_stride,
                    row_ops_ref,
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
    #[cfg(target_arch = "x86_64")]
    use super::{
        build_pshufb_tables, prepare_avx2_coeff, process_slice_multiply_add_coeff_avx2,
        process_slice_multiply_add_pshufb, process_slices_multiply_add_coeff_avx2_x2,
        process_slices_multiply_add_prepared_avx2_x2,
    };

    // These are only used in x86_64 tests
    #[cfg(target_arch = "x86_64")]
    use crate::reed_solomon::codec::{build_split_mul_table, process_slice_multiply_add};
    #[cfg(target_arch = "x86_64")]
    use crate::reed_solomon::galois::Galois16;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn build_pshufb_tables_basic() {
        // Create a simple identity-like table for testing
        let mut table = [0u16; 256];
        for (i, item) in table.iter_mut().enumerate() {
            *item = i as u16;
        }

        let (lo_nib_lo, lo_nib_hi, hi_nib_lo, hi_nib_hi) = build_pshufb_tables(&table);

        // Low nibble 0: table[0] = 0 -> lo=0, hi=0
        assert_eq!(lo_nib_lo[0], 0);
        assert_eq!(lo_nib_hi[0], 0);

        // Low nibble 1: table[1] = 1 -> lo=1, hi=0
        assert_eq!(lo_nib_lo[1], 1);
        assert_eq!(lo_nib_hi[1], 0);

        // High nibble 0: table[0x00] = 0 -> lo=0, hi=0
        assert_eq!(hi_nib_lo[0], 0);
        assert_eq!(hi_nib_hi[0], 0);

        // High nibble 1: table[0x10] = 16 -> lo=16, hi=0
        assert_eq!(hi_nib_lo[1], 16);
        assert_eq!(hi_nib_hi[1], 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn process_slice_multiply_add_pshufb_requires_avx2() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("ssse3") {
            eprintln!("Skipping PSHUFB test - AVX2/SSSE3 not supported");
            return;
        }

        let input = vec![0x5Au8; 64];
        let mut output = vec![0xA5u8; 64];
        let tables = build_split_mul_table(Galois16::new(7));
        let original_output = output.clone();

        unsafe {
            process_slice_multiply_add_pshufb(&input, &mut output, &tables);
        }

        // Output should be modified
        assert_ne!(output, original_output);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn process_slice_multiply_add_pshufb_small_buffer() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("ssse3") {
            eprintln!("Skipping PSHUFB small buffer test - AVX2/SSSE3 not supported");
            return;
        }

        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![0u8; 4];
        let tables = build_split_mul_table(Galois16::new(2));
        let original_output = output.clone();

        unsafe {
            // Should return immediately for buffers < 32 bytes
            process_slice_multiply_add_pshufb(&input, &mut output, &tables);
        }

        // Output should be modified by scalar fallback
        assert_ne!(output, original_output);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn process_slices_multiply_add_prepared_avx2_x2_matches_separate_adds() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("ssse3") {
            eprintln!("Skipping PSHUFB x2 test - AVX2/SSSE3 not supported");
            return;
        }

        let input_a = (0..257).map(|idx| (idx * 3) as u8).collect::<Vec<_>>();
        let input_b = (0..257).map(|idx| (idx * 5 + 11) as u8).collect::<Vec<_>>();
        let table_a = build_split_mul_table(Galois16::new(7));
        let table_b = build_split_mul_table(Galois16::new(29));
        let prepared_a = prepare_avx2_coeff(&table_a);
        let prepared_b = prepare_avx2_coeff(&table_b);

        let mut expected = vec![0xA5; input_a.len()];
        process_slice_multiply_add(&input_a, &mut expected, &table_a);
        process_slice_multiply_add(&input_b, &mut expected, &table_b);

        let mut actual = vec![0xA5; input_a.len()];
        unsafe {
            process_slices_multiply_add_prepared_avx2_x2(
                &input_a,
                &prepared_a,
                &table_a,
                &input_b,
                &prepared_b,
                &table_b,
                &mut actual,
            );
        }

        assert_eq!(actual, expected);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn process_slices_multiply_add_coeff_avx2_matches_split_tables() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("ssse3") {
            eprintln!("Skipping PSHUFB coeff test - AVX2/SSSE3 not supported");
            return;
        }

        let input_a = (0..257).map(|idx| (idx * 3) as u8).collect::<Vec<_>>();
        let input_b = (0..257).map(|idx| (idx * 5 + 11) as u8).collect::<Vec<_>>();

        for (ca, cb) in [(0u16, 7u16), (1, 29), (7, 1), (0x8001, 0xFFFF)] {
            let table_a = build_split_mul_table(Galois16::new(ca));
            let table_b = build_split_mul_table(Galois16::new(cb));

            let mut expected = vec![0xA5; input_a.len()];
            process_slice_multiply_add(&input_a, &mut expected, &table_a);
            process_slice_multiply_add(&input_b, &mut expected, &table_b);

            let mut actual_x2 = vec![0xA5; input_a.len()];
            unsafe {
                process_slices_multiply_add_coeff_avx2_x2(
                    &input_a,
                    ca,
                    &input_b,
                    cb,
                    &mut actual_x2,
                );
            }
            assert_eq!(actual_x2, expected, "x2 mismatch for ({ca}, {cb})");

            let mut actual_x1 = vec![0xA5; input_a.len()];
            unsafe {
                process_slice_multiply_add_coeff_avx2(&input_a, &mut actual_x1, ca);
                process_slice_multiply_add_coeff_avx2(&input_b, &mut actual_x1, cb);
            }
            assert_eq!(actual_x1, expected, "x1 mismatch for ({ca}, {cb})");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn shuffle2x_avx2_matches_reference_across_sizes_and_coeffs() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3")) {
            return;
        }
        let coeffs = [0u16, 1, 2, 7, 42, 0x100B, 0x8001, 0xBEEF, 0xFFFF, 12345];
        for len in [1usize, 17, 31, 32, 33, 64, 131, 528, 2048, 4111] {
            let padded = super::shuffle2x_padded_bytes(len);
            let inputs: Vec<Vec<u8>> = (0..coeffs.len())
                .map(|slot| {
                    (0..len)
                        .map(|i| ((i * 29 + slot * 41 + 7) & 0xFF) as u8)
                        .collect()
                })
                .collect();

            let mut expected = vec![0u8; len];
            for (input, &coeff) in inputs.iter().zip(&coeffs) {
                let tbl = build_split_mul_table(Galois16::new(coeff));
                process_slice_multiply_add(input, &mut expected, &tbl);
            }

            let mut slab = vec![0u8; padded * coeffs.len()];
            let mut out_prep = vec![0u8; padded];
            let source_indices: Vec<usize> = (0..coeffs.len()).collect();
            let batch_tables: Vec<super::Shuffle2xTable> = coeffs
                .iter()
                .map(|&c| super::Shuffle2xTable::from_coeff(c))
                .collect();
            unsafe {
                for (slot, input) in inputs.iter().enumerate() {
                    super::prepare_shuffle2x_avx2(
                        input,
                        &mut slab[slot * padded..(slot + 1) * padded],
                    );
                }
                super::mul_add_shuffle2x_tile_all_outputs_avx2(
                    &slab,
                    padded,
                    coeffs.len(),
                    coeffs.len(),
                    &source_indices,
                    coeffs.len(),
                    &coeffs,
                    &batch_tables,
                    &mut out_prep,
                );
                let mut actual = vec![0u8; len];
                super::finish_shuffle2x_avx2(&out_prep, &mut actual);
                assert_eq!(actual, expected, "shuffle2x mismatch for len={len}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn shuffle2x_tile_flush_matches_scalar_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3")) {
            return;
        }
        let source_count = 7usize;
        let output_count = 3usize;
        let coeffs: Vec<u16> = vec![
            0, 1, 2, 0x0101, 0x8001, 0xDEAD, 0xFFFF, // row 0 (has 0 & 1)
            1, 1, 1, 1, 1, 1, 1, // row 1 (all ones)
            0x4321, 0, 0x1234, 7, 0xBEEF, 0, 42, // row 2 (mix with zeros)
        ];
        let source_indices: Vec<usize> = vec![0, 1, 3, 5, 6];

        for len in [17usize, 33, 65, 993, 1000, 1024, 1057, 2111] {
            let padded = super::shuffle2x_padded_bytes(len);
            let inputs: Vec<Vec<u8>> = source_indices
                .iter()
                .map(|&s| {
                    (0..len)
                        .map(|i| ((i * 31 + s * 17 + 3) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let slot_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();

            let mut output_tiles = vec![0u8; output_count * padded];
            let mut batch_tables =
                vec![super::Shuffle2xTable::zeroed(); output_count * super::SHUFFLE2X_BATCH_CAP];

            unsafe {
                super::flush_shuffle2x_tile_slots(
                    &mut batch_tables,
                    &coeffs,
                    source_count,
                    output_count,
                    &source_indices,
                    len,
                    &mut output_tiles,
                    Some(&slot_refs),
                    &[],
                );
            }

            let full_tiles = padded / super::SHUFFLE2X_TILE_BYTES;
            let tail_bytes = padded % super::SHUFFLE2X_TILE_BYTES;
            for out_idx in 0..output_count {
                let mut expected = vec![0u8; len];
                for (&src_idx, &slot) in source_indices.iter().zip(slot_refs.iter()) {
                    let tbl = build_split_mul_table(Galois16::new(
                        coeffs[out_idx * source_count + src_idx],
                    ));
                    process_slice_multiply_add(slot, &mut expected, &tbl);
                }

                let mut actual = vec![0u8; len];
                for tile_idx in 0..full_tiles {
                    let src_start = tile_idx * output_count * super::SHUFFLE2X_TILE_BYTES
                        + out_idx * super::SHUFFLE2X_TILE_BYTES;
                    let byte_start = tile_idx * super::SHUFFLE2X_TILE_BYTES;
                    let byte_end = (byte_start + super::SHUFFLE2X_TILE_BYTES).min(len);
                    unsafe {
                        super::finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + super::SHUFFLE2X_TILE_BYTES],
                            &mut actual[byte_start..byte_end],
                        );
                    }
                }
                if tail_bytes > 0 {
                    let src_start = full_tiles * output_count * super::SHUFFLE2X_TILE_BYTES
                        + out_idx * tail_bytes;
                    let byte_start = full_tiles * super::SHUFFLE2X_TILE_BYTES;
                    unsafe {
                        super::finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + tail_bytes],
                            &mut actual[byte_start..len],
                        );
                    }
                }
                assert_eq!(actual, expected, "flush mismatch len={len}, out={out_idx}");
            }
        }
    }
}
