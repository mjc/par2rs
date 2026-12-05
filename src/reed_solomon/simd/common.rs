//! Common SIMD utilities shared across all implementations
//!
//! Provides shared data structures and fallback implementations used by all SIMD variants.

use super::super::codec::SplitMulTable;

/// Nibble lookup tables for SIMD operations
///
/// Stores the 4 16-byte tables needed for nibble-based GF(2^16) multiplication.
/// This is the core data structure for PSHUFB, NEON vtbl, and portable_simd table lookups.
///
/// # Memory Layout
/// Each table maps a 4-bit nibble (0-15) to the result bytes of GF(2^16) multiplication.
///
/// # Performance
/// Total size: 64 bytes (vs 512 bytes for full byte tables)
/// This 8x reduction fits in L1 cache and enables fast SIMD lookups.
#[derive(Debug, Clone)]
pub struct NibbleTables {
    /// Low nibble (0x0N) → result low byte
    pub lo_nib_lo_byte: [u8; 16],
    /// Low nibble (0x0N) → result high byte
    pub lo_nib_hi_byte: [u8; 16],
    /// High nibble (0xN0) → result low byte
    pub hi_nib_lo_byte: [u8; 16],
    /// High nibble (0xN0) → result high byte
    pub hi_nib_hi_byte: [u8; 16],
}

/// Build nibble lookup tables from a 256-entry GF(2^16) multiplication table
///
/// Splits each byte into low/high nibbles (4 bits each) for SIMD table lookups.
/// This reduces table size from 512 bytes to 64 bytes (8x reduction).
///
/// # Algorithm
/// For each nibble value (0-15):
/// - Low nibble: Look up table[nibble] (e.g., 0x05 → table[0x05])
/// - High nibble: Look up table[nibble << 4] (e.g., 0x05 → table[0x50])
/// - Split each 16-bit result into low/high bytes
///
/// # Usage
/// Used by all SIMD implementations:
/// - PSHUFB (x86_64): Load into __m128i/_m256i registers
/// - NEON (ARM64): Load into uint8x16_t registers  
/// - portable_simd: Load into u8x16 vectors
///
/// # Example
/// ```rust
/// # use par2rs::reed_solomon::galois::Galois16;
/// # use par2rs::reed_solomon::codec::build_split_mul_table;
/// # use par2rs::reed_solomon::simd::common::build_nibble_tables;
/// let coeff = Galois16::new(42);
/// let tables = build_split_mul_table(coeff);
/// let nibbles_low = build_nibble_tables(&tables.low);
/// ```
pub fn build_nibble_tables(table: &[u16; 256]) -> NibbleTables {
    let mut lo_nib_lo_byte = [0u8; 16];
    let mut lo_nib_hi_byte = [0u8; 16];
    let mut hi_nib_lo_byte = [0u8; 16];
    let mut hi_nib_hi_byte = [0u8; 16];

    // For each nibble value (0-15)
    for nib in 0..16 {
        // Low nibble: input byte = nib (0x0N)
        let result_lo = table[nib];
        lo_nib_lo_byte[nib] = (result_lo & 0xFF) as u8;
        lo_nib_hi_byte[nib] = (result_lo >> 8) as u8;

        // High nibble: input byte = nib << 4 (0xN0)
        let result_hi = table[nib << 4];
        hi_nib_lo_byte[nib] = (result_hi & 0xFF) as u8;
        hi_nib_hi_byte[nib] = (result_hi >> 8) as u8;
    }

    NibbleTables {
        lo_nib_lo_byte,
        lo_nib_hi_byte,
        hi_nib_lo_byte,
        hi_nib_hi_byte,
    }
}

/// Multiply a GF(2^16) value by `2` under the PAR2 generator polynomial `0x1100B`.
#[inline(always)]
pub const fn gf16_mul2(v: u16) -> u16 {
    let mask = ((v as i16) >> 15) as u16;
    (v << 1) ^ (mask & 0x100B)
}

#[inline(always)]
fn build_nibble_pair_from_basis(b0: u16, b1: u16, b2: u16, b3: u16) -> ([u8; 16], [u8; 16]) {
    let b01 = b0 ^ b1;
    let b20 = b2 ^ b0;
    let b21 = b2 ^ b1;
    let b201 = b2 ^ b01;
    let vals = [
        0,
        b0,
        b1,
        b01,
        b2,
        b20,
        b21,
        b201,
        b3,
        b3 ^ b0,
        b3 ^ b1,
        b3 ^ b01,
        b3 ^ b2,
        b3 ^ b20,
        b3 ^ b21,
        b3 ^ b201,
    ];
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        lo[i] = vals[i] as u8;
        hi[i] = (vals[i] >> 8) as u8;
        i += 1;
    }
    (lo, hi)
}

/// Synthesize `(low_byte, high_byte)` nibble lookup tables directly from a GF(2^16)
/// coefficient on the stack with zero heap allocations.
#[inline]
pub fn build_nibble_tables_from_coeff(coeff: u16) -> (NibbleTables, NibbleTables) {
    let b0 = coeff;
    let b1 = gf16_mul2(b0);
    let b2 = gf16_mul2(b1);
    let b3 = gf16_mul2(b2);
    let b4 = gf16_mul2(b3);
    let b5 = gf16_mul2(b4);
    let b6 = gf16_mul2(b5);
    let b7 = gf16_mul2(b6);
    let b8 = gf16_mul2(b7);
    let b9 = gf16_mul2(b8);
    let b10 = gf16_mul2(b9);
    let b11 = gf16_mul2(b10);
    let b12 = gf16_mul2(b11);
    let b13 = gf16_mul2(b12);
    let b14 = gf16_mul2(b13);
    let b15 = gf16_mul2(b14);

    let (low_lo_nib_lo, low_lo_nib_hi) = build_nibble_pair_from_basis(b0, b1, b2, b3);
    let (low_hi_nib_lo, low_hi_nib_hi) = build_nibble_pair_from_basis(b4, b5, b6, b7);
    let (high_lo_nib_lo, high_lo_nib_hi) = build_nibble_pair_from_basis(b8, b9, b10, b11);
    let (high_hi_nib_lo, high_hi_nib_hi) = build_nibble_pair_from_basis(b12, b13, b14, b15);

    (
        NibbleTables {
            lo_nib_lo_byte: low_lo_nib_lo,
            lo_nib_hi_byte: low_lo_nib_hi,
            hi_nib_lo_byte: low_hi_nib_lo,
            hi_nib_hi_byte: low_hi_nib_hi,
        },
        NibbleTables {
            lo_nib_lo_byte: high_lo_nib_lo,
            lo_nib_hi_byte: high_lo_nib_hi,
            hi_nib_lo_byte: high_hi_nib_lo,
            hi_nib_hi_byte: high_hi_nib_hi,
        },
    )
}

/// Scalar XOR-accumulate over a slice: `output ^= input`.
#[inline]
pub fn process_slice_xor(input: &[u8], output: &mut [u8]) {
    let len = input.len().min(output.len());
    let mut in_chunks = input[..len].chunks_exact(16);
    let mut out_chunks = output[..len].chunks_exact_mut(16);

    for (in_chunk, out_chunk) in (&mut in_chunks).zip(&mut out_chunks) {
        let a = u128::from_ne_bytes(in_chunk.try_into().unwrap());
        let b = u128::from_ne_bytes(out_chunk.try_into().unwrap());
        out_chunk.copy_from_slice(&(a ^ b).to_ne_bytes());
    }

    for (in_byte, out_byte) in in_chunks
        .remainder()
        .iter()
        .zip(out_chunks.into_remainder())
    {
        *out_byte ^= *in_byte;
    }
}

/// Scalar GF(2^16) multiply-accumulate using prebuilt nibble tables (zero heap allocation).
#[inline]
pub fn process_slice_multiply_add_nibbles(
    input: &[u8],
    output: &mut [u8],
    low: &NibbleTables,
    high: &NibbleTables,
) {
    let min_len = input.len().min(output.len());
    let num_words = min_len / 2;

    for idx in 0..num_words {
        let byte_idx = idx * 2;
        let b_lo = input[byte_idx];
        let b_hi = input[byte_idx + 1];

        let lo0 = (b_lo & 0x0F) as usize;
        let hi0 = (b_lo >> 4) as usize;
        let lo1 = (b_hi & 0x0F) as usize;
        let hi1 = (b_hi >> 4) as usize;

        output[byte_idx] ^= low.lo_nib_lo_byte[lo0]
            ^ low.hi_nib_lo_byte[hi0]
            ^ high.lo_nib_lo_byte[lo1]
            ^ high.hi_nib_lo_byte[hi1];
        output[byte_idx + 1] ^= low.lo_nib_hi_byte[lo0]
            ^ low.hi_nib_hi_byte[hi0]
            ^ high.lo_nib_hi_byte[lo1]
            ^ high.hi_nib_hi_byte[hi1];
    }

    if min_len % 2 == 1 {
        let last_idx = num_words * 2;
        let b_lo = input[last_idx];
        let lo0 = (b_lo & 0x0F) as usize;
        let hi0 = (b_lo >> 4) as usize;
        output[last_idx] ^= low.lo_nib_lo_byte[lo0] ^ low.hi_nib_lo_byte[hi0];
    }
}

/// Scalar GF(2^16) multiply-add fallback
///
/// Processes input word-by-word (16 bits at a time) using lookup tables.
/// Used as fallback for:
/// - Small buffers (< minimum SIMD size)
/// - Remainder bytes after SIMD processing
/// - Platforms without SIMD support
///
/// Specifies how to combine the multiplication result with the output buffer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteOp {
    /// Direct write: output = coefficient * input (replaces contents)
    Direct,
    /// Accumulate: output = output XOR (coefficient * input)
    Add,
}

/// Scalar implementation of Galois Field multiply-accumulate
///
/// Processes input bytes, multiplies by coefficient (via lookup tables), and either:
/// - Directly writes result (WriteOp::Direct)
/// - XOR-accumulates into existing output (WriteOp::Add)
///
/// # Compiler Auto-Optimization
///
/// This simple loop allows the compiler to auto-unroll optimally for each architecture:
/// - ARM64: 4-way unrolling (6.2x smaller code than manual 16x unrolling)
/// - x86-64: 2-way unrolling (10.3x smaller code than manual 16x unrolling)
///
/// # Performance
/// This is the baseline implementation. SIMD implementations aim to be 2-3x faster.
///
/// # Safety
/// - Uses unsafe pointer casts to reinterpret bytes as u16 words
/// - Safe on x86_64/ARM64 which support unaligned loads
/// - Correctly handles odd trailing bytes
#[inline]
pub fn process_slice_multiply_mode(
    input: &[u8],
    output: &mut [u8],
    tables: &SplitMulTable,
    mode: WriteOp,
) {
    process_slice_multiply_words_mode(input, output, &tables.low, &tables.high, mode);
}

#[inline]
fn process_slice_multiply_words_mode(
    input: &[u8],
    output: &mut [u8],
    low: &[u16; 256],
    high: &[u16; 256],
    mode: WriteOp,
) {
    let min_len = input.len().min(output.len());
    let num_words = min_len / 2;

    // SAFETY: We're reinterpreting bytes as u16 words. This is safe because:
    // - x86_64/ARM64 support unaligned loads/stores
    // - We've validated we have num_words complete words
    // - Odd trailing byte is handled separately below
    if num_words > 0 {
        unsafe {
            let in_words = std::slice::from_raw_parts(input.as_ptr() as *const u16, num_words);
            let out_words =
                std::slice::from_raw_parts_mut(output.as_mut_ptr() as *mut u16, num_words);
            let low = &low[..];
            let high = &high[..];

            // Simple loop - compiler auto-unrolls optimally for each architecture
            for idx in 0..num_words {
                let in_word = in_words[idx];
                let result = low[(in_word & 0xFF) as usize] ^ high[(in_word >> 8) as usize];
                match mode {
                    WriteOp::Direct => {
                        out_words[idx] = result;
                    }
                    WriteOp::Add => {
                        out_words[idx] ^= result;
                    }
                }
            }
        }
    }

    // Handle odd trailing byte
    if min_len % 2 == 1 {
        let last_idx = num_words * 2;
        let in_byte = input[last_idx];
        let low_byte = low[in_byte as usize].to_le_bytes()[0];
        match mode {
            WriteOp::Direct => {
                output[last_idx] = low_byte;
            }
            WriteOp::Add => {
                output[last_idx] ^= low_byte;
            }
        }
    }
}

/// Scalar GF(2^16) multiply-accumulate from a raw `u16` coefficient without heap allocation.
#[inline]
pub fn process_slice_multiply_add_coeff_scalar(input: &[u8], output: &mut [u8], coeff: u16) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        process_slice_xor(input, output);
        return;
    }

    let min_len = input.len().min(output.len());
    if min_len < 128 {
        let (low, high) = build_nibble_tables_from_coeff(coeff);
        process_slice_multiply_add_nibbles(input, output, &low, &high);
        return;
    }

    let mut low = [0u16; 256];
    let mut high = [0u16; 256];
    let mut bit = coeff;
    for k in 0..8 {
        let step = 1usize << k;
        for j in 0..step {
            low[step + j] = low[j] ^ bit;
        }
        bit = gf16_mul2(bit);
    }
    for k in 0..8 {
        let step = 1usize << k;
        for j in 0..step {
            high[step + j] = high[j] ^ bit;
        }
        bit = gf16_mul2(bit);
    }

    process_slice_multiply_words_mode(input, output, &low, &high, WriteOp::Add);
}

/// Convenience wrapper for XOR-accumulate mode
///
/// This is the most common operation in Reed-Solomon reconstruction.
#[inline]
pub fn process_slice_multiply_add_scalar(input: &[u8], output: &mut [u8], tables: &SplitMulTable) {
    process_slice_multiply_mode(input, output, tables, WriteOp::Add);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::build_split_mul_table;
    use crate::reed_solomon::galois::Galois16;

    #[test]
    fn build_nibble_tables_from_coeff_matches_split_table_for_all_gf16() {
        for coeff in 0u16..=u16::MAX {
            let (low, high) = build_nibble_tables_from_coeff(coeff);
            let split = build_split_mul_table(Galois16::new(coeff));
            let expected_low = build_nibble_tables(&split.low);
            let expected_high = build_nibble_tables(&split.high);

            assert_eq!(low.lo_nib_lo_byte, expected_low.lo_nib_lo_byte);
            assert_eq!(low.lo_nib_hi_byte, expected_low.lo_nib_hi_byte);
            assert_eq!(low.hi_nib_lo_byte, expected_low.hi_nib_lo_byte);
            assert_eq!(low.hi_nib_hi_byte, expected_low.hi_nib_hi_byte);
            assert_eq!(high.lo_nib_lo_byte, expected_high.lo_nib_lo_byte);
            assert_eq!(high.lo_nib_hi_byte, expected_high.lo_nib_hi_byte);
            assert_eq!(high.hi_nib_lo_byte, expected_high.hi_nib_lo_byte);
            assert_eq!(high.hi_nib_hi_byte, expected_high.hi_nib_hi_byte);
        }
    }

    #[test]
    fn process_slice_multiply_add_coeff_scalar_matches_split_table() {
        let input = (0..259).map(|i| (i * 19 + 3) as u8).collect::<Vec<_>>();
        for coeff in [0u16, 1, 2, 7, 0x8001, 0xFFFF] {
            let split = build_split_mul_table(Galois16::new(coeff));
            let mut expected = vec![0x5Au8; input.len()];
            process_slice_multiply_add_scalar(&input, &mut expected, &split);

            let mut actual = vec![0x5Au8; input.len()];
            process_slice_multiply_add_coeff_scalar(&input, &mut actual, coeff);
            assert_eq!(actual, expected, "mismatch for coeff={coeff}");

            let mut short_expected = vec![0x5Au8; 31];
            process_slice_multiply_add_scalar(&input[..31], &mut short_expected, &split);
            let mut short_actual = vec![0x5Au8; 31];
            process_slice_multiply_add_coeff_scalar(&input[..31], &mut short_actual, coeff);
            assert_eq!(
                short_actual, short_expected,
                "short mismatch for coeff={coeff}"
            );
        }
    }
}
