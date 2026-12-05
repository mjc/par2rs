//! Portable SIMD implementation using `std::simd` for cross-platform support
//!
//! Uses the same nibble-based table lookup strategy as PSHUFB and NEON,
//! but with portable_simd swizzle operations for platform independence.
//!
//! # Performance Note
//! On x86_64, this implementation is typically slower than the scalar fallback.
//! On ARM64, it achieves performance comparable to NEON.

use super::super::codec::SplitMulTable;
use super::common::{
    build_nibble_tables, build_nibble_tables_from_coeff, process_slice_multiply_add_nibbles,
    process_slice_xor, NibbleTables,
};

/// Portable SIMD implementation using nibble-based table lookups
///
/// Uses the same nibble lookup strategy as PSHUFB/NEON but with portable_simd swizzle operations.
/// The key insight is using swizzle_dyn() for parallel table lookups instead of scalar loops.
///
/// See docs/SIMD_OPTIMIZATION.md for performance benchmarks.
///
/// # Safety
/// - `input` and `output` slices must not alias
/// - Lengths must be compatible (processes min(input.len(), output.len()) bytes)
pub unsafe fn process_slice_multiply_add_portable_simd(
    input: &[u8],
    output: &mut [u8],
    tables: &SplitMulTable,
) {
    let nibbles_low = build_nibble_tables(&tables.low);
    let nibbles_high = build_nibble_tables(&tables.high);
    process_slice_multiply_add_nibbles_portable_simd(input, output, &nibbles_low, &nibbles_high);
}

/// Portable SIMD GF(2^16) multiply-add synthesizing nibble tables directly from `coeff`.
///
/// # Safety
/// - `input` and `output` slices must not alias
pub unsafe fn process_slice_multiply_add_coeff_portable_simd(
    input: &[u8],
    output: &mut [u8],
    coeff: u16,
) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        process_slice_xor_portable_simd(input, output);
        return;
    }
    let (nibbles_low, nibbles_high) = build_nibble_tables_from_coeff(coeff);
    process_slice_multiply_add_nibbles_portable_simd(input, output, &nibbles_low, &nibbles_high);
}

#[inline]
fn process_slice_xor_portable_simd(input: &[u8], output: &mut [u8]) {
    use std::simd::u8x16;

    let len = input.len().min(output.len());
    let simd_bytes = (len / 16) * 16;

    for (in_chunk, out_chunk) in input[..simd_bytes]
        .chunks_exact(16)
        .zip(output[..simd_bytes].chunks_exact_mut(16))
    {
        let in_vec = u8x16::from_slice(in_chunk);
        let out_vec = u8x16::from_slice(out_chunk);
        (out_vec ^ in_vec).copy_to_slice(out_chunk);
    }

    if simd_bytes < len {
        process_slice_xor(&input[simd_bytes..len], &mut output[simd_bytes..len]);
    }
}

#[inline]
fn process_slice_multiply_add_nibbles_portable_simd(
    input: &[u8],
    output: &mut [u8],
    nibbles_low: &NibbleTables,
    nibbles_high: &NibbleTables,
) {
    use std::simd::{prelude::*, simd_swizzle, u8x16};

    let len = input.len().min(output.len());

    // Load into SIMD vectors
    let tbl_lo_nib_lo = u8x16::from_array(nibbles_low.lo_nib_lo_byte);
    let tbl_lo_nib_hi = u8x16::from_array(nibbles_low.lo_nib_hi_byte);
    let tbl_hi_nib_lo = u8x16::from_array(nibbles_low.hi_nib_lo_byte);
    let tbl_hi_nib_hi = u8x16::from_array(nibbles_low.hi_nib_hi_byte);

    let tbl_lo_nib_lo_h = u8x16::from_array(nibbles_high.lo_nib_lo_byte);
    let tbl_lo_nib_hi_h = u8x16::from_array(nibbles_high.lo_nib_hi_byte);
    let tbl_hi_nib_lo_h = u8x16::from_array(nibbles_high.hi_nib_lo_byte);
    let tbl_hi_nib_hi_h = u8x16::from_array(nibbles_high.hi_nib_hi_byte);

    let mask_0f = u8x16::splat(0x0F);

    // Process 16 bytes at a time
    let simd_bytes = (len / 16) * 16;

    for (in_chunk, out_chunk) in input[..simd_bytes]
        .chunks_exact(16)
        .zip(output[..simd_bytes].chunks_exact_mut(16))
    {
        // Load 16 input bytes
        let in_vec = u8x16::from_slice(in_chunk);
        let out_vec = u8x16::from_slice(out_chunk);

        // De-interleave into even and odd bytes (same approach as NEON)
        // even_bytes: bytes at positions 0,2,4,6,8,10,12,14 (low bytes of u16 words)
        // odd_bytes: bytes at positions 1,3,5,7,9,11,13,15 (high bytes of u16 words)
        let even_bytes = simd_swizzle!(in_vec, [0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0]);
        let odd_bytes = simd_swizzle!(in_vec, [1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0]);

        // Process even bytes with tables.low
        let even_lo_nibbles = even_bytes & mask_0f;
        let even_hi_nibbles = even_bytes >> Simd::splat(4);

        let even_result_low =
            tbl_lo_nib_lo.swizzle_dyn(even_lo_nibbles) ^ tbl_hi_nib_lo.swizzle_dyn(even_hi_nibbles);
        let even_result_high =
            tbl_lo_nib_hi.swizzle_dyn(even_lo_nibbles) ^ tbl_hi_nib_hi.swizzle_dyn(even_hi_nibbles);

        // Process odd bytes with tables.high
        let odd_lo_nibbles = odd_bytes & mask_0f;
        let odd_hi_nibbles = odd_bytes >> Simd::splat(4);

        let odd_result_low = tbl_lo_nib_lo_h.swizzle_dyn(odd_lo_nibbles)
            ^ tbl_hi_nib_lo_h.swizzle_dyn(odd_hi_nibbles);
        let odd_result_high = tbl_lo_nib_hi_h.swizzle_dyn(odd_lo_nibbles)
            ^ tbl_hi_nib_hi_h.swizzle_dyn(odd_hi_nibbles);

        // XOR even and odd results together (combine contributions from low/high bytes)
        let combined_low = even_result_low ^ odd_result_low;
        let combined_high = even_result_high ^ odd_result_high;

        // Interleave low and high bytes back together
        // This matches NEON's vzipq_u8(combined_low, combined_high).0
        // Result should be: [low0, high0, low1, high1, low2, high2, ...]
        let result = simd_swizzle!(
            combined_low,
            combined_high,
            [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]
        );

        // XOR with output (accumulate)
        let final_result = out_vec ^ result;

        // Store back
        final_result.copy_to_slice(out_chunk);
    }

    // Handle remaining bytes with zero-allocation nibble scalar fallback
    if simd_bytes < len {
        process_slice_multiply_add_nibbles(
            &input[simd_bytes..len],
            &mut output[simd_bytes..len],
            nibbles_low,
            nibbles_high,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::build_split_mul_table;
    use crate::reed_solomon::galois::Galois16;
    use crate::reed_solomon::simd::common::process_slice_multiply_add_scalar;

    #[test]
    fn portable_simd_coeff_matches_split_table() {
        let input = (0..131).map(|i| (i * 11 + 5) as u8).collect::<Vec<_>>();
        for coeff in [0u16, 1, 2, 7, 0x8001, 0xFFFF] {
            let split = build_split_mul_table(Galois16::new(coeff));
            let mut expected = vec![0x3Cu8; input.len()];
            process_slice_multiply_add_scalar(&input, &mut expected, &split);

            let mut actual = vec![0x3Cu8; input.len()];
            unsafe {
                process_slice_multiply_add_coeff_portable_simd(&input, &mut actual, coeff);
            }
            assert_eq!(actual, expected, "mismatch for coeff={coeff}");
        }
    }
}
