//! ARM64 NEON implementation of GF(2^16) nibble-lookup multiply-accumulate.
//!
//! Uses stable `std::arch::aarch64` intrinsics (`vqtbl1q_u8`, `vuzp1q_u8`/`vuzp2q_u8`,
//! `vzip1q_u8`/`vzip2q_u8`) to process 32 bytes (16 GF(2^16) words) per iteration,
//! with a 16-byte NEON tail and scalar nibble remainder fallback.

use super::super::codec::SplitMulTable;
use super::common::{
    build_nibble_tables, build_nibble_tables_from_coeff, process_slice_multiply_add_nibbles,
    process_slice_xor, NibbleTables,
};
use std::arch::aarch64::*;

/// ARM64 NEON GF(2^16) multiply-add using nibble-based `vqtbl1q_u8` table lookups.
///
/// Accumulates `output[i] ^= coeff * input[i]` over `min(input.len(), output.len())` bytes.
pub fn process_slice_multiply_add_neon(input: &[u8], output: &mut [u8], tables: &SplitMulTable) {
    let nibbles_low = build_nibble_tables(&tables.low);
    let nibbles_high = build_nibble_tables(&tables.high);
    process_slice_multiply_add_nibbles_neon_dispatch(input, output, &nibbles_low, &nibbles_high);
}

/// ARM64 NEON GF(2^16) multiply-add synthesizing nibble tables directly from `coeff`.
///
/// Accumulates `output[i] ^= coeff * input[i]` over `min(input.len(), output.len())` bytes
/// without heap allocation.
pub fn process_slice_multiply_add_coeff_neon(input: &[u8], output: &mut [u8], coeff: u16) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        process_slice_xor(input, output);
        return;
    }
    let (nibbles_low, nibbles_high) = build_nibble_tables_from_coeff(coeff);
    process_slice_multiply_add_nibbles_neon_dispatch(input, output, &nibbles_low, &nibbles_high);
}

#[inline]
fn process_slice_multiply_add_nibbles_neon_dispatch(
    input: &[u8],
    output: &mut [u8],
    nibbles_low: &NibbleTables,
    nibbles_high: &NibbleTables,
) {
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: Runtime check verified NEON availability (constant-folded on standard aarch64
        // targets). `&[u8]` and `&mut [u8]` guarantee non-aliasing and valid slice bounds.
        unsafe {
            process_slice_multiply_add_nibbles_neon(input, output, nibbles_low, nibbles_high);
        }
    } else {
        process_slice_multiply_add_nibbles(input, output, nibbles_low, nibbles_high);
    }
}

/// SAFETY: Caller must ensure the `neon` target feature is available on the current CPU.
#[target_feature(enable = "neon")]
unsafe fn process_slice_multiply_add_nibbles_neon(
    input: &[u8],
    output: &mut [u8],
    nibbles_low: &NibbleTables,
    nibbles_high: &NibbleTables,
) {
    let len = input.len().min(output.len());
    if len < 16 {
        process_slice_multiply_add_nibbles(
            &input[..len],
            &mut output[..len],
            nibbles_low,
            nibbles_high,
        );
        return;
    }

    // SAFETY: Each table field is `[u8; 16]`, valid for a 16-byte unaligned NEON load.
    let tbl_low_lo_lo = vld1q_u8(nibbles_low.lo_nib_lo_byte.as_ptr());
    let tbl_low_lo_hi = vld1q_u8(nibbles_low.lo_nib_hi_byte.as_ptr());
    let tbl_low_hi_lo = vld1q_u8(nibbles_low.hi_nib_lo_byte.as_ptr());
    let tbl_low_hi_hi = vld1q_u8(nibbles_low.hi_nib_hi_byte.as_ptr());

    let tbl_high_lo_lo = vld1q_u8(nibbles_high.lo_nib_lo_byte.as_ptr());
    let tbl_high_lo_hi = vld1q_u8(nibbles_high.lo_nib_hi_byte.as_ptr());
    let tbl_high_hi_lo = vld1q_u8(nibbles_high.hi_nib_lo_byte.as_ptr());
    let tbl_high_hi_hi = vld1q_u8(nibbles_high.hi_nib_hi_byte.as_ptr());

    let mask_0f = vdupq_n_u8(0x0F);

    // Main loop: process 32 bytes (16 u16 words) per iteration so all 16 lanes of
    // vqtbl1q_u8 perform useful lookups.
    let (in_chunks, in_rem) = input[..len].as_chunks::<32>();
    let (out_chunks, out_rem) = output[..len].as_chunks_mut::<32>();
    for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        // SAFETY: `in_chunk: &[u8; 32]` and `out_chunk: &mut [u8; 32]` guarantee 32
        // readable/writable bytes for both 16-byte unaligned NEON loads and stores.
        let in0 = vld1q_u8(in_chunk.as_ptr());
        let in1 = vld1q_u8(in_chunk.as_ptr().add(16));
        let out0 = vld1q_u8(out_chunk.as_ptr());
        let out1 = vld1q_u8(out_chunk.as_ptr().add(16));

        // De-interleave 16 little-endian u16 words into 16 low bytes (even) and 16 high bytes (odd).
        let even_bytes = vuzp1q_u8(in0, in1);
        let odd_bytes = vuzp2q_u8(in0, in1);

        let even_lo = vandq_u8(even_bytes, mask_0f);
        let even_hi = vshrq_n_u8::<4>(even_bytes);
        let odd_lo = vandq_u8(odd_bytes, mask_0f);
        let odd_hi = vshrq_n_u8::<4>(odd_bytes);

        let even_res_lo = veorq_u8(
            vqtbl1q_u8(tbl_low_lo_lo, even_lo),
            vqtbl1q_u8(tbl_low_hi_lo, even_hi),
        );
        let even_res_hi = veorq_u8(
            vqtbl1q_u8(tbl_low_lo_hi, even_lo),
            vqtbl1q_u8(tbl_low_hi_hi, even_hi),
        );

        let odd_res_lo = veorq_u8(
            vqtbl1q_u8(tbl_high_lo_lo, odd_lo),
            vqtbl1q_u8(tbl_high_hi_lo, odd_hi),
        );
        let odd_res_hi = veorq_u8(
            vqtbl1q_u8(tbl_high_lo_hi, odd_lo),
            vqtbl1q_u8(tbl_high_hi_hi, odd_hi),
        );

        let combined_lo = veorq_u8(even_res_lo, odd_res_lo);
        let combined_hi = veorq_u8(even_res_hi, odd_res_hi);

        let result0 = vzip1q_u8(combined_lo, combined_hi);
        let result1 = vzip2q_u8(combined_lo, combined_hi);

        vst1q_u8(out_chunk.as_mut_ptr(), veorq_u8(out0, result0));
        vst1q_u8(out_chunk.as_mut_ptr().add(16), veorq_u8(out1, result1));
    }

    // 16-byte tail (8 u16 words)
    let (in_tail16, in_tail) = in_rem.as_chunks::<16>();
    let (out_tail16, out_tail) = out_rem.as_chunks_mut::<16>();
    for (in_chunk, out_chunk) in in_tail16.iter().zip(out_tail16.iter_mut()) {
        // SAFETY: `in_chunk: &[u8; 16]` and `out_chunk: &mut [u8; 16]` are valid for
        // 16-byte unaligned NEON load/store.
        let in0 = vld1q_u8(in_chunk.as_ptr());
        let out0 = vld1q_u8(out_chunk.as_ptr());

        let even_bytes = vuzp1q_u8(in0, in0);
        let odd_bytes = vuzp2q_u8(in0, in0);

        let even_lo = vandq_u8(even_bytes, mask_0f);
        let even_hi = vshrq_n_u8::<4>(even_bytes);
        let odd_lo = vandq_u8(odd_bytes, mask_0f);
        let odd_hi = vshrq_n_u8::<4>(odd_bytes);

        let even_res_lo = veorq_u8(
            vqtbl1q_u8(tbl_low_lo_lo, even_lo),
            vqtbl1q_u8(tbl_low_hi_lo, even_hi),
        );
        let even_res_hi = veorq_u8(
            vqtbl1q_u8(tbl_low_lo_hi, even_lo),
            vqtbl1q_u8(tbl_low_hi_hi, even_hi),
        );

        let odd_res_lo = veorq_u8(
            vqtbl1q_u8(tbl_high_lo_lo, odd_lo),
            vqtbl1q_u8(tbl_high_hi_lo, odd_hi),
        );
        let odd_res_hi = veorq_u8(
            vqtbl1q_u8(tbl_high_lo_hi, odd_lo),
            vqtbl1q_u8(tbl_high_hi_hi, odd_hi),
        );

        let combined_lo = veorq_u8(even_res_lo, odd_res_lo);
        let combined_hi = veorq_u8(even_res_hi, odd_res_hi);

        let result0 = vzip1q_u8(combined_lo, combined_hi);
        vst1q_u8(out_chunk.as_mut_ptr(), veorq_u8(out0, result0));
    }

    // Handle remaining <16 bytes with zero-allocation nibble scalar fallback
    if !in_tail.is_empty() {
        process_slice_multiply_add_nibbles(in_tail, out_tail, nibbles_low, nibbles_high);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::build_split_mul_table;
    use crate::reed_solomon::galois::Galois16;
    use crate::reed_solomon::simd::common::process_slice_multiply_add_scalar;

    #[test]
    fn neon_multiply_add_matches_scalar_across_edge_lengths() {
        let coeffs = [0u16, 1, 2, 7, 0x1234, 0x8001, 0xFFFF];
        let lengths = [
            0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 131, 528,
        ];

        for &len in &lengths {
            let input: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(11).wrapping_add(5)) as u8)
                .collect();
            let init: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(29).wrapping_add(0x3C)) as u8)
                .collect();

            for &coeff in &coeffs {
                let split = build_split_mul_table(Galois16::new(coeff));

                let mut expected = init.clone();
                process_slice_multiply_add_scalar(&input, &mut expected, &split);

                let mut actual_table = init.clone();
                process_slice_multiply_add_neon(&input, &mut actual_table, &split);
                assert_eq!(
                    actual_table, expected,
                    "table neon mismatch for len={len}, coeff={coeff:#06x}"
                );

                let mut actual_coeff = init.clone();
                process_slice_multiply_add_coeff_neon(&input, &mut actual_coeff, coeff);
                assert_eq!(
                    actual_coeff, expected,
                    "coeff neon mismatch for len={len}, coeff={coeff:#06x}"
                );
            }
        }
    }

    #[test]
    fn neon_multiply_add_handles_unaligned_and_mismatched_lengths() {
        let raw_in: Vec<u8> = (0..100).map(|i| (i * 17 + 9) as u8).collect();
        let raw_out: Vec<u8> = (0..100).map(|i| (i * 31 + 3) as u8).collect();
        let coeff = 0xBEEFu16;
        let split = build_split_mul_table(Galois16::new(coeff));

        // Unaligned input & output with input shorter than output
        let in_slice = &raw_in[1..50]; // 49 bytes (32 + 16 + 1), odd address
        let aligned_in = in_slice.to_vec();
        let mut expected = raw_out[3..70].to_vec(); // 67 bytes
        process_slice_multiply_add_scalar(&aligned_in, &mut expected, &split);

        let mut actual_table_buf = raw_out.clone();
        process_slice_multiply_add_neon(in_slice, &mut actual_table_buf[3..70], &split);
        assert_eq!(&actual_table_buf[3..70], &expected[..]);
        assert_eq!(&actual_table_buf[..3], &raw_out[..3]);
        assert_eq!(&actual_table_buf[70..], &raw_out[70..]);

        let mut actual_coeff_buf = raw_out.clone();
        process_slice_multiply_add_coeff_neon(in_slice, &mut actual_coeff_buf[3..70], coeff);
        assert_eq!(&actual_coeff_buf[3..70], &expected[..]);
        assert_eq!(&actual_coeff_buf[..3], &raw_out[..3]);
        assert_eq!(&actual_coeff_buf[70..], &raw_out[70..]);

        // Unaligned input longer than unaligned output
        let mut expected_short = raw_out[5..40].to_vec(); // 35 bytes
        process_slice_multiply_add_scalar(&aligned_in, &mut expected_short, &split);

        let mut actual_short_buf = raw_out.clone();
        process_slice_multiply_add_coeff_neon(in_slice, &mut actual_short_buf[5..40], coeff);
        assert_eq!(&actual_short_buf[5..40], &expected_short[..]);
        assert_eq!(&actual_short_buf[..5], &raw_out[..5]);
        assert_eq!(&actual_short_buf[40..], &raw_out[40..]);
    }
}
