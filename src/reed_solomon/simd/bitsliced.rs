//! Pure auto-vectorized bit-sliced GF(2^16) Reed-Solomon tile engine.
//!
//! Represents each GF(2^16) slice as 16 bitplanes tiled into L1-cache-sized
//! chunks (`TILE_BYTES = 1024`), packed contiguously across a batch of up to
//! 16 inputs (`[tile][slot * 16 + in_bit][word]`).
//!
//! Key properties:
//! - Tile-major parallelism: each worker thread owns a disjoint range of tiles
//!   and sweeps all recovery outputs for one 16 KiB input tile slab while that
//!   slab stays 100% resident in L1d cache.
//! - 64-byte planes stored as `[u128; 4]` prevent LLVM from emitting slow
//!   AVX-512 `vpgatherqq` outer-loop vectorization, forcing SLP vectorization
//!   into straight-line 512-bit `vpternlogq $0x96`, 256-bit `vpxor`, and
//!   AArch64 `eor3.16b` with zero register spills and zero inner-loop bounds checks.

use super::common::gf16_mul2;

/// Number of bitplanes in GF(2^16).
pub const GF16_BITS: usize = 16;

/// Bytes per single bit-sliced unit: 16 planes × 1 `u64` = 64 `u16` symbols = 128 bytes.
pub const BITSLICE_UNIT_BYTES: usize = GF16_BITS * std::mem::size_of::<u64>();

/// Number of `u64` words per bitplane in a full L1 cache tile (8 × 8 = 64 bytes = 1 cache line).
///
/// With `BATCH_CAP = 16` inputs per batch, one full tile slab is `16 * 16 * 64 = 16 KiB`,
/// staying completely inside the 32 KiB L1d cache on Zen 3/4 and 128 KiB L1d on Apple M1,
/// while 256-plane slabs indexed by `u8` eliminate inner-loop bounds checks in safe Rust.
pub const TILE_PLANE_WORDS: usize = 8;

/// Number of `u64` words in one slice's full tile across all 16 bitplanes (128 `u64`s = 1024 bytes).
pub const TILE_TOTAL_WORDS: usize = GF16_BITS * TILE_PLANE_WORDS;

/// Bytes represented by one full bit-sliced tile (1 KiB).
pub const TILE_BYTES: usize = TILE_PLANE_WORDS * BITSLICE_UNIT_BYTES;

/// Fixed batch capacity (`16` inputs × `16` planes = `256` planes, indexed directly by `u8`).
pub const BATCH_CAP: usize = 16;

/// Total planes per tile slab (`BATCH_CAP * GF16_BITS = 256`, matching `u8::MIN..=u8::MAX`).
pub const SLAB_PLANES: usize = BATCH_CAP * GF16_BITS;

/// Runtime-selected auto-vectorization tier for bit-sliced XOR kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitSliceIsa {
    Baseline,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512f,
    #[cfg(target_arch = "aarch64")]
    NeonSha3,
}

impl BitSliceIsa {
    /// Detect the best supported auto-vectorized XOR tier on the current CPU.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            // Prefer AVX2 auto-vectorization over AVX-512F here: LLVM's AVX-512F
            // loop vectorizer lowers the outer active-plane loop into slow
            // `vpgatherqq` gathers, whereas AVX2 emits clean zero-spill `vpxor`.
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
            Self::Baseline
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sha3") {
                return Self::NeonSha3;
            }
            Self::Baseline
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Baseline
        }
    }
}

/// Number of `u64` words per bitplane required to hold `byte_len` bytes.
#[inline]
#[must_use]
pub const fn plane_words_for_bytes(byte_len: usize) -> usize {
    byte_len.div_ceil(BITSLICE_UNIT_BYTES)
}

/// Total `u64` words required to store one bit-sliced output slice covering `byte_len` bytes.
#[inline]
#[must_use]
pub const fn total_words_for_bytes(byte_len: usize) -> usize {
    plane_words_for_bytes(byte_len) * GF16_BITS
}

/// Total `u64` words required for a tile-major batch slab holding `BATCH_CAP` prepared inputs.
#[inline]
#[must_use]
pub const fn batch_slab_words_for_bytes(byte_len: usize) -> usize {
    plane_words_for_bytes(byte_len) * SLAB_PLANES
}

/// Number of tiles covering `byte_len` bytes.
#[inline]
#[must_use]
pub const fn tile_count_for_bytes(byte_len: usize) -> usize {
    plane_words_for_bytes(byte_len).div_ceil(TILE_PLANE_WORDS)
}

/// Return `(output_tile_word_off, slab_tile_word_off, plane_words)` for `tile_idx`.
#[inline]
#[must_use]
pub const fn tile_layout(total_plane_words: usize, tile_idx: usize) -> (usize, usize, usize) {
    let start_plane_word = tile_idx * TILE_PLANE_WORDS;
    let remaining = total_plane_words - start_plane_word;
    let plane_words = if remaining >= TILE_PLANE_WORDS {
        TILE_PLANE_WORDS
    } else {
        remaining
    };
    (
        start_plane_word * GF16_BITS,
        start_plane_word * SLAB_PLANES,
        plane_words,
    )
}

/// Transpose a 16×16 bit matrix stored as 16 rows of `u16`.
/// Self-inverse: `transpose16_u16(transpose16_u16(m)) == m`.
#[inline(always)]
fn transpose16_u16(a: &mut [u16; 16]) {
    let mut i = 0;
    while i < 8 {
        let t = ((a[i] >> 8) ^ a[i + 8]) & 0x00FF;
        a[i + 8] ^= t;
        a[i] ^= t << 8;
        i += 1;
    }
    for base in [0usize, 8] {
        let mut j = 0;
        while j < 4 {
            let idx = base + j;
            let t = ((a[idx] >> 4) ^ a[idx + 4]) & 0x0F0F;
            a[idx + 4] ^= t;
            a[idx] ^= t << 4;
            j += 1;
        }
    }
    for base in [0usize, 4, 8, 12] {
        let mut j = 0;
        while j < 2 {
            let idx = base + j;
            let t = ((a[idx] >> 2) ^ a[idx + 2]) & 0x3333;
            a[idx + 2] ^= t;
            a[idx] ^= t << 2;
            j += 1;
        }
    }
    let mut i = 0;
    while i < 16 {
        let t = ((a[i] >> 1) ^ a[i + 1]) & 0x5555;
        a[i + 1] ^= t;
        a[i] ^= t << 1;
        i += 2;
    }
}

/// Transpose 4 independent 16×16 bit matrices packed into the 4 `u16` lanes of `[u64; 16]`.
/// Self-inverse: `transpose16_u64(transpose16_u64(m)) == m`.
#[inline(always)]
fn transpose16_u64(a: &mut [u64; 16]) {
    const M8: u64 = 0x00FF_00FF_00FF_00FF;
    const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const M2: u64 = 0x3333_3333_3333_3333;
    const M1: u64 = 0x5555_5555_5555_5555;

    let mut i = 0;
    while i < 8 {
        let t = ((a[i] >> 8) ^ a[i + 8]) & M8;
        a[i + 8] ^= t;
        a[i] ^= t << 8;
        i += 1;
    }
    for base in [0usize, 8] {
        let mut j = 0;
        while j < 4 {
            let idx = base + j;
            let t = ((a[idx] >> 4) ^ a[idx + 4]) & M4;
            a[idx + 4] ^= t;
            a[idx] ^= t << 4;
            j += 1;
        }
    }
    for base in [0usize, 4, 8, 12] {
        let mut j = 0;
        while j < 2 {
            let idx = base + j;
            let t = ((a[idx] >> 2) ^ a[idx + 2]) & M2;
            a[idx + 2] ^= t;
            a[idx] ^= t << 2;
            j += 1;
        }
    }
    let mut i = 0;
    while i < 16 {
        let t = ((a[i] >> 1) ^ a[i + 1]) & M1;
        a[i + 1] ^= t;
        a[i] ^= t << 1;
        i += 2;
    }
}

/// Vectorized 4-unit transpose: transposes 4 consecutive 128-byte units (512 bytes)
/// simultaneously so LLVM auto-vectorizes across the 4 `u64` lanes (AVX2/AVX-512/NEON).
#[inline(always)]
fn transpose16_u64x4(a: &mut [[u64; 4]; 16]) {
    const M8: u64 = 0x00FF_00FF_00FF_00FF;
    const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const M2: u64 = 0x3333_3333_3333_3333;
    const M1: u64 = 0x5555_5555_5555_5555;

    for i in 0..8 {
        for lane in 0..4 {
            let t = ((a[i][lane] >> 8) ^ a[i + 8][lane]) & M8;
            a[i + 8][lane] ^= t;
            a[i][lane] ^= t << 8;
        }
    }
    for base in [0usize, 8] {
        for j in 0..4 {
            let idx = base + j;
            for lane in 0..4 {
                let t = ((a[idx][lane] >> 4) ^ a[idx + 4][lane]) & M4;
                a[idx + 4][lane] ^= t;
                a[idx][lane] ^= t << 4;
            }
        }
    }
    for base in [0usize, 4, 8, 12] {
        for j in 0..2 {
            let idx = base + j;
            for lane in 0..4 {
                let t = ((a[idx][lane] >> 2) ^ a[idx + 2][lane]) & M2;
                a[idx + 2][lane] ^= t;
                a[idx][lane] ^= t << 2;
            }
        }
    }
    for i in (0..16).step_by(2) {
        for lane in 0..4 {
            let t = ((a[i][lane] >> 1) ^ a[i + 1][lane]) & M1;
            a[i + 1][lane] ^= t;
            a[i][lane] ^= t << 1;
        }
    }
}

/// Convert a GF(2^16) coefficient into 16 output-bit row masks.
#[inline]
#[must_use]
pub fn coeff_to_row_masks(coeff: u16) -> [u16; 16] {
    if coeff == 0 {
        return [0u16; 16];
    }
    if coeff == 1 {
        let mut id = [0u16; 16];
        let mut b = 0;
        while b < 16 {
            id[b] = 1u16 << b;
            b += 1;
        }
        return id;
    }

    let mut cols = [0u16; 16];
    let mut v = coeff;
    cols[0] = v;
    let mut b = 1;
    while b < 16 {
        v = gf16_mul2(v);
        cols[b] = v;
        b += 1;
    }
    transpose16_u16(&mut cols);
    cols
}

/// Number of full 6-plane Method-of-Four-Russians groups per 128-plane half (`21 * 6 = 126`).
const M4RI_HALF_GROUPS: usize = 21;
/// Entries per 6-plane M4RI lookup table (`2^6 = 64`).
const M4RI_TABLE_LEN: usize = 64;
/// Total group slots per 128-plane half (`21` 6-plane groups + `1` 2-plane tail = `128` planes).
const M4RI_HALF_SLOTS: usize = M4RI_HALF_GROUPS + 1;
/// Minimum recovery output count to amortize building the M4RI combo tables.
const M4RI_MIN_OUTPUTS: usize = 8;

const M4RI_PAIR_SLOTS: usize = M4RI_HALF_GROUPS.div_ceil(2);
type M4riHalfTable<const W: usize> = [[[[u64; W]; 2]; M4RI_TABLE_LEN]; M4RI_PAIR_SLOTS];

#[repr(C, align(64))]
struct AlignedM4riScratch {
    data: [u64; M4RI_PAIR_SLOTS * M4RI_TABLE_LEN * 2 * TILE_PLANE_WORDS],
}

impl AlignedM4riScratch {
    #[inline(always)]
    fn as_table<const W: usize>(&mut self) -> &mut M4riHalfTable<W> {
        debug_assert!(W <= TILE_PLANE_WORDS);
        let needed = M4RI_PAIR_SLOTS * M4RI_TABLE_LEN * 2 * W;
        let (words, _) = self.data[..needed].as_chunks_mut::<W>();
        let (pairs, _) = words.as_chunks_mut::<2>();
        let (entries, _) = pairs.as_chunks_mut::<M4RI_TABLE_LEN>();
        entries.try_into().unwrap()
    }
}

thread_local! {
    /// Per-thread reusable cache-line-aligned M4RI scratch buffer (interleaved pairs so both pair halves stay within ARM64 `ldp` offset range).
    static M4RI_SCRATCH: std::cell::RefCell<Box<AlignedM4riScratch>> =
        std::cell::RefCell::new(Box::new(AlignedM4riScratch {
            data: [0u64; M4RI_PAIR_SLOTS * M4RI_TABLE_LEN * 2 * TILE_PLANE_WORDS],
        }));
}

/// Precomputed Method-of-Four-Russians XOR schedule for one output across a
/// batch of `<= BATCH_CAP` inputs (`256` input bitplanes split into two 128-plane
/// halves of `21` 6-plane groups + `1` 2-plane tail).
#[derive(Clone)]
pub struct BatchXorSchedule {
    /// 6-bit (indices `0..21`) and 2-bit (index `21`) table indices for planes `0..128`.
    half0: [[u8; M4RI_HALF_SLOTS]; GF16_BITS],
    /// 6-bit (indices `0..21`) and 2-bit (index `21`) table indices for planes `128..256`.
    half1: [[u8; M4RI_HALF_SLOTS]; GF16_BITS],
    /// Raw 128-bit active-plane masks for planes `0..128` (used for tiny output counts / tail tiles).
    half0_bits: [u128; GF16_BITS],
    /// Raw 128-bit active-plane masks for planes `128..256`.
    half1_bits: [u128; GF16_BITS],
    /// Number of inputs populated in this batch (`0..=BATCH_CAP`).
    batch_len: u8,
}

impl Default for BatchXorSchedule {
    fn default() -> Self {
        Self {
            half0: [[0u8; M4RI_HALF_SLOTS]; GF16_BITS],
            half1: [[0u8; M4RI_HALF_SLOTS]; GF16_BITS],
            half0_bits: [0u128; GF16_BITS],
            half1_bits: [0u128; GF16_BITS],
            batch_len: 0,
        }
    }
}

impl BatchXorSchedule {
    /// Build a zero-allocation bitplane XOR schedule from a slice of batch coefficients.
    #[inline]
    #[must_use]
    pub fn from_coeffs(coeffs: &[u16]) -> Self {
        let mut schedule = Self::default();
        schedule.fill_from_coeffs(coeffs);
        schedule
    }

    /// Populate this schedule in place without heap allocations.
    #[inline]
    pub fn fill_from_coeffs(&mut self, coeffs: &[u16]) {
        debug_assert!(coeffs.len() <= BATCH_CAP);
        self.batch_len = coeffs.len() as u8;
        self.half0_bits = [0u128; GF16_BITS];
        self.half1_bits = [0u128; GF16_BITS];

        for (slot, &coeff) in coeffs.iter().enumerate() {
            if coeff == 0 {
                continue;
            }
            if coeff == 1 {
                if slot < 8 {
                    let shift = slot * GF16_BITS;
                    for out_bit in 0..GF16_BITS {
                        self.half0_bits[out_bit] |= 1u128 << (shift + out_bit);
                    }
                } else {
                    let shift = (slot - 8) * GF16_BITS;
                    for out_bit in 0..GF16_BITS {
                        self.half1_bits[out_bit] |= 1u128 << (shift + out_bit);
                    }
                }
                continue;
            }

            let row_masks = coeff_to_row_masks(coeff);
            if slot < 8 {
                let shift = slot * GF16_BITS;
                for (out_bit, &mask_val) in row_masks.iter().enumerate() {
                    self.half0_bits[out_bit] |= (mask_val as u128) << shift;
                }
            } else {
                let shift = (slot - 8) * GF16_BITS;
                for (out_bit, &mask_val) in row_masks.iter().enumerate() {
                    self.half1_bits[out_bit] |= (mask_val as u128) << shift;
                }
            }
        }

        for out_bit in 0..GF16_BITS {
            let h0 = self.half0_bits[out_bit];
            for g in 0..M4RI_HALF_GROUPS {
                self.half0[out_bit][g] = ((h0 >> (g * 6)) & 0x3F) as u8;
            }
            self.half0[out_bit][M4RI_HALF_GROUPS] = ((h0 >> 126) & 0x03) as u8;

            if coeffs.len() > 8 {
                let h1 = self.half1_bits[out_bit];
                for g in 0..M4RI_HALF_GROUPS {
                    self.half1[out_bit][g] = ((h1 >> (g * 6)) & 0x3F) as u8;
                }
                self.half1[out_bit][M4RI_HALF_GROUPS] = ((h1 >> 126) & 0x03) as u8;
            }
        }
    }
}

/// Prepare one interleaved byte slice directly into `slot` (`0..BATCH_CAP`) of a
/// tile-major batch slab `slab` covering `src.len()` bytes.
pub fn prepare_input_slot(src: &[u8], slab: &mut [u64], slot: usize, isa: BitSliceIsa) {
    debug_assert!(slot < BATCH_CAP);
    match isa {
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx512f => unsafe { prepare_input_slot_avx512f(src, slab, slot) },
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx2 => unsafe { prepare_input_slot_avx2(src, slab, slot) },
        #[cfg(target_arch = "aarch64")]
        BitSliceIsa::NeonSha3 => prepare_input_slot_impl(src, slab, slot),
        BitSliceIsa::Baseline => prepare_input_slot_impl(src, slab, slot),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn prepare_input_slot_avx512f(src: &[u8], slab: &mut [u64], slot: usize) {
    prepare_input_slot_impl(src, slab, slot);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prepare_input_slot_avx2(src: &[u8], slab: &mut [u64], slot: usize) {
    prepare_input_slot_impl(src, slab, slot);
}

#[inline(always)]
fn prepare_input_slot_impl(src: &[u8], slab: &mut [u64], slot: usize) {
    let total_plane_words = plane_words_for_bytes(src.len());
    debug_assert!(slab.len() >= total_plane_words * SLAB_PLANES);

    let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
    for tile_idx in 0..tiles {
        let (_, slab_tile_off, plane_words) = tile_layout(total_plane_words, tile_idx);
        let tile_byte_start = tile_idx * TILE_BYTES;
        let tile_byte_end = (tile_byte_start + plane_words * BITSLICE_UNIT_BYTES).min(src.len());
        let tile_src = &src[tile_byte_start..tile_byte_end];
        let slot_off = slab_tile_off + slot * GF16_BITS * plane_words;
        let tile_dst = &mut slab[slot_off..slot_off + GF16_BITS * plane_words];
        prepare_tile_impl(tile_src, tile_dst, plane_words);
    }
}

#[inline(always)]
fn prepare_tile_impl(src: &[u8], dst: &mut [u64], plane_words: usize) {
    let full_units = src.len() / BITSLICE_UNIT_BYTES;
    let mut u = 0;

    while u + 4 <= full_units {
        let mut block = [[0u64; 4]; 16];
        for lane in 0..4 {
            let base = (u + lane) * BITSLICE_UNIT_BYTES;
            for r in 0..16 {
                let off = base + r * 8;
                block[r][lane] = u64::from_le_bytes(src[off..off + 8].try_into().unwrap());
            }
        }
        transpose16_u64x4(&mut block);
        for b in 0..GF16_BITS {
            let p_off = b * plane_words + u;
            dst[p_off] = block[b][0];
            dst[p_off + 1] = block[b][1];
            dst[p_off + 2] = block[b][2];
            dst[p_off + 3] = block[b][3];
        }
        u += 4;
    }

    while u < full_units {
        let base = u * BITSLICE_UNIT_BYTES;
        let mut block = [0u64; 16];
        for r in 0..16 {
            let off = base + r * 8;
            block[r] = u64::from_le_bytes(src[off..off + 8].try_into().unwrap());
        }
        transpose16_u64(&mut block);
        for b in 0..GF16_BITS {
            dst[b * plane_words + u] = block[b];
        }
        u += 1;
    }

    if u < plane_words {
        let base = u * BITSLICE_UNIT_BYTES;
        let mut pad = [0u8; BITSLICE_UNIT_BYTES];
        let rem = src.len().saturating_sub(base);
        pad[..rem].copy_from_slice(&src[base..base + rem]);
        let mut block = [0u64; 16];
        for r in 0..16 {
            let off = r * 8;
            block[r] = u64::from_le_bytes(pad[off..off + 8].try_into().unwrap());
        }
        transpose16_u64(&mut block);
        for b in 0..GF16_BITS {
            dst[b * plane_words + u] = block[b];
        }
    }
}

/// Convert a single bit-sliced tile back into normal interleaved PAR2 byte order.
pub fn finish_tile_bitsliced(src: &[u64], dst: &mut [u8], plane_words: usize, isa: BitSliceIsa) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx512f => unsafe { finish_tile_bitsliced_avx512f(src, dst, plane_words) },
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx2 => unsafe { finish_tile_bitsliced_avx2(src, dst, plane_words) },
        #[cfg(target_arch = "aarch64")]
        BitSliceIsa::NeonSha3 => finish_tile_impl(src, dst, plane_words),
        BitSliceIsa::Baseline => finish_tile_impl(src, dst, plane_words),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn finish_tile_bitsliced_avx512f(src: &[u64], dst: &mut [u8], plane_words: usize) {
    finish_tile_impl(src, dst, plane_words);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finish_tile_bitsliced_avx2(src: &[u64], dst: &mut [u8], plane_words: usize) {
    finish_tile_impl(src, dst, plane_words);
}

/// Convert a tiled bit-sliced output buffer back to normal interleaved PAR2 byte order.
pub fn finish_slice_bitsliced(src: &[u64], dst: &mut [u8], isa: BitSliceIsa) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx512f => unsafe { finish_slice_bitsliced_avx512f(src, dst) },
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx2 => unsafe { finish_slice_bitsliced_avx2(src, dst) },
        #[cfg(target_arch = "aarch64")]
        BitSliceIsa::NeonSha3 => finish_slice_bitsliced_impl(src, dst),
        BitSliceIsa::Baseline => finish_slice_bitsliced_impl(src, dst),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn finish_slice_bitsliced_avx512f(src: &[u64], dst: &mut [u8]) {
    finish_slice_bitsliced_impl(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finish_slice_bitsliced_avx2(src: &[u64], dst: &mut [u8]) {
    finish_slice_bitsliced_impl(src, dst);
}

#[inline(always)]
fn finish_slice_bitsliced_impl(src: &[u64], dst: &mut [u8]) {
    let total_plane_words = plane_words_for_bytes(dst.len());
    debug_assert!(src.len() >= total_plane_words * GF16_BITS);

    let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
    for tile_idx in 0..tiles {
        let (out_tile_off, _, plane_words) = tile_layout(total_plane_words, tile_idx);
        let tile_byte_start = tile_idx * TILE_BYTES;
        let tile_byte_end = (tile_byte_start + plane_words * BITSLICE_UNIT_BYTES).min(dst.len());
        let tile_src = &src[out_tile_off..out_tile_off + plane_words * GF16_BITS];
        let tile_dst = &mut dst[tile_byte_start..tile_byte_end];
        finish_tile_impl(tile_src, tile_dst, plane_words);
    }
}

#[inline(always)]
fn finish_tile_impl(src: &[u64], dst: &mut [u8], plane_words: usize) {
    let full_units = dst.len() / BITSLICE_UNIT_BYTES;
    let mut u = 0;

    while u + 4 <= full_units {
        let mut block = [[0u64; 4]; 16];
        for b in 0..GF16_BITS {
            let p_off = b * plane_words + u;
            block[b][0] = src[p_off];
            block[b][1] = src[p_off + 1];
            block[b][2] = src[p_off + 2];
            block[b][3] = src[p_off + 3];
        }
        transpose16_u64x4(&mut block);
        for lane in 0..4 {
            let base = (u + lane) * BITSLICE_UNIT_BYTES;
            for r in 0..16 {
                let off = base + r * 8;
                dst[off..off + 8].copy_from_slice(&block[r][lane].to_le_bytes());
            }
        }
        u += 4;
    }

    while u < full_units {
        let mut block = [0u64; 16];
        for b in 0..GF16_BITS {
            block[b] = src[b * plane_words + u];
        }
        transpose16_u64(&mut block);
        let base = u * BITSLICE_UNIT_BYTES;
        for r in 0..16 {
            let off = base + r * 8;
            dst[off..off + 8].copy_from_slice(&block[r].to_le_bytes());
        }
        u += 1;
    }

    if u < plane_words {
        let mut block = [0u64; 16];
        for b in 0..GF16_BITS {
            block[b] = src[b * plane_words + u];
        }
        transpose16_u64(&mut block);
        let mut pad = [0u8; BITSLICE_UNIT_BYTES];
        for r in 0..16 {
            let off = r * 8;
            pad[off..off + 8].copy_from_slice(&block[r].to_le_bytes());
        }
        let base = u * BITSLICE_UNIT_BYTES;
        let rem = dst.len() - base;
        dst[base..base + rem].copy_from_slice(&pad[..rem]);
    }
}

/// Sweep ALL recovery outputs for a single L1-resident input tile slab.
///
/// `slab_tile` has length `plane_words * SLAB_PLANES` (`16 KiB` for a full tile).
/// `outputs_tile` has length `schedules.len() * plane_words * GF16_BITS` laid out as
/// `[recovery_idx][out_bit][word]`.
#[inline]
pub fn mul_add_tile_all_outputs(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
    isa: BitSliceIsa,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx512f => unsafe {
            mul_add_tile_all_outputs_avx512f(schedules, slab_tile, plane_words, outputs_tile);
        },
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx2 => unsafe {
            mul_add_tile_all_outputs_avx2(schedules, slab_tile, plane_words, outputs_tile);
        },
        #[cfg(target_arch = "aarch64")]
        BitSliceIsa::NeonSha3 => unsafe {
            mul_add_tile_all_outputs_neon_sha3(schedules, slab_tile, plane_words, outputs_tile);
        },
        BitSliceIsa::Baseline => {
            mul_add_tile_all_outputs_impl(schedules, slab_tile, plane_words, outputs_tile);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mul_add_tile_all_outputs_avx512f(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    if let Some((planes, batch_len)) =
        m4ri_eligible_tile(schedules, slab_tile, plane_words, outputs_tile)
    {
        M4RI_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            unsafe {
                run_m4ri_tile_avx512f(
                    planes,
                    batch_len,
                    schedules,
                    outputs_tile,
                    scratch.as_table::<8>(),
                );
            }
        });
        return;
    }
    mul_add_tile_all_outputs_fallback(schedules, slab_tile, plane_words, outputs_tile);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_add_tile_all_outputs_avx2(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    if let Some((planes, batch_len)) =
        m4ri_eligible_tile(schedules, slab_tile, plane_words, outputs_tile)
    {
        M4RI_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            unsafe {
                run_m4ri_tile_avx2(
                    planes,
                    batch_len,
                    schedules,
                    outputs_tile,
                    scratch.as_table::<4>(),
                );
            }
        });
        return;
    }
    mul_add_tile_all_outputs_fallback(schedules, slab_tile, plane_words, outputs_tile);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha3")]
unsafe fn mul_add_tile_all_outputs_neon_sha3(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    const NEON_M4RI_W: usize = 8;
    if let Some((planes, batch_len)) =
        m4ri_eligible_tile(schedules, slab_tile, plane_words, outputs_tile)
    {
        M4RI_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            unsafe {
                run_m4ri_tile_neon_sha3::<NEON_M4RI_W>(
                    planes,
                    batch_len,
                    schedules,
                    outputs_tile,
                    scratch.as_table::<NEON_M4RI_W>(),
                );
            }
        });
        return;
    }
    mul_add_tile_all_outputs_fallback(schedules, slab_tile, plane_words, outputs_tile);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_m4ri_tile_avx512f(
    planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES],
    batch_len: usize,
    schedules: &[BatchXorSchedule],
    outputs_tile: &mut [u64],
    table: &mut M4riHalfTable<8>,
) {
    run_m4ri_tile_generic::<8>(planes, batch_len, schedules, outputs_tile, table);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_m4ri_tile_avx2(
    planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES],
    batch_len: usize,
    schedules: &[BatchXorSchedule],
    outputs_tile: &mut [u64],
    table: &mut M4riHalfTable<4>,
) {
    run_m4ri_tile_generic::<4>(planes, batch_len, schedules, outputs_tile, table);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha3")]
unsafe fn run_m4ri_tile_neon_sha3<const W: usize>(
    planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES],
    batch_len: usize,
    schedules: &[BatchXorSchedule],
    outputs_tile: &mut [u64],
    table: &mut M4riHalfTable<W>,
) {
    run_m4ri_tile_generic::<W>(planes, batch_len, schedules, outputs_tile, table);
}

#[inline(always)]
fn run_m4ri_tile_generic<const W: usize>(
    planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES],
    batch_len: usize,
    schedules: &[BatchXorSchedule],
    outputs_tile: &mut [u64],
    table: &mut M4riHalfTable<W>,
) {
    let planes0 = (batch_len * GF16_BITS).min(128);
    let mut strip = 0usize;
    while strip < TILE_PLANE_WORDS {
        accumulate_m4ri_half::<W>(
            planes,
            0,
            planes0,
            strip,
            schedules,
            false,
            outputs_tile,
            table,
        );
        strip += W;
    }
    if batch_len > 8 {
        let planes1 = (batch_len - 8) * GF16_BITS;
        let mut strip = 0usize;
        while strip < TILE_PLANE_WORDS {
            accumulate_m4ri_half::<W>(
                planes,
                128,
                planes1,
                strip,
                schedules,
                true,
                outputs_tile,
                table,
            );
            strip += W;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_m4ri_half<const W: usize>(
    planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES],
    base_plane: usize,
    active_planes: usize,
    strip: usize,
    schedules: &[BatchXorSchedule],
    use_half1: bool,
    outputs_tile: &mut [u64],
    table: &mut M4riHalfTable<W>,
) {
    let strip_idx = strip / W;
    let num_groups = active_planes.min(M4RI_HALF_GROUPS * 6).div_ceil(6);
    let tail2_bits = active_planes.saturating_sub(M4RI_HALF_GROUPS * 6);

    for g in 0..num_groups {
        let pair_idx = g >> 1;
        let side = g & 1;
        let t = &mut table[pair_idx];
        t[0][side] = [0u64; W];
        let bits = (active_planes - g * 6).min(6);
        for bit in 0..bits {
            let (in_strips, _) = planes[base_plane + g * 6 + bit].as_chunks::<W>();
            let p = in_strips[strip_idx];
            let stride = 1usize << bit;
            for j in 0..stride {
                let prev = t[j][side];
                let mut next = [0u64; W];
                for k in 0..W {
                    next[k] = prev[k] ^ p[k];
                }
                t[stride + j][side] = next;
            }
        }
    }

    let mut tail2 = [[0u64; W]; 4];
    for bit in 0..tail2_bits {
        let (in_strips, _) = planes[base_plane + M4RI_HALF_GROUPS * 6 + bit].as_chunks::<W>();
        let p = in_strips[strip_idx];
        let stride = 1usize << bit;
        for j in 0..stride {
            let prev = tail2[j];
            let mut next = [0u64; W];
            for k in 0..W {
                next[k] = prev[k] ^ p[k];
            }
            tail2[stride + j] = next;
        }
    }

    let full_pairs = num_groups / 2;
    let has_odd = (num_groups & 1) != 0;

    for (schedule, out_tile) in schedules
        .iter()
        .zip(outputs_tile.chunks_exact_mut(TILE_TOTAL_WORDS))
    {
        let (out_planes_slice, _) = out_tile.as_chunks_mut::<TILE_PLANE_WORDS>();
        let out_planes: &mut [[u64; TILE_PLANE_WORDS]; GF16_BITS] =
            out_planes_slice.try_into().unwrap();
        let half_masks = if use_half1 {
            &schedule.half1
        } else {
            &schedule.half0
        };
        let half_bits = if use_half1 {
            &schedule.half1_bits
        } else {
            &schedule.half0_bits
        };

        for out_bit in 0..GF16_BITS {
            if half_bits[out_bit] == 0 {
                continue;
            }
            let m = &half_masks[out_bit];
            let (out_strips, _) = out_planes[out_bit].as_chunks_mut::<W>();
            let out_w = &mut out_strips[strip_idx];
            let mut acc = *out_w;

            if active_planes == 128 {
                for pair_idx in 0..10 {
                    let t = &table[pair_idx];
                    let a = t[(m[pair_idx * 2] & 63) as usize][0];
                    let b = t[(m[pair_idx * 2 + 1] & 63) as usize][1];
                    for k in 0..W {
                        acc[k] ^= a[k] ^ b[k];
                    }
                }
                let a = table[10][(m[20] & 63) as usize][0];
                let b = tail2[(m[M4RI_HALF_GROUPS] & 3) as usize];
                for k in 0..W {
                    acc[k] ^= a[k] ^ b[k];
                }
            } else {
                for pair_idx in 0..full_pairs {
                    let t = &table[pair_idx];
                    let a = t[(m[pair_idx * 2] & 63) as usize][0];
                    let b = t[(m[pair_idx * 2 + 1] & 63) as usize][1];
                    for k in 0..W {
                        acc[k] ^= a[k] ^ b[k];
                    }
                }
                if has_odd {
                    let a = table[full_pairs][(m[num_groups - 1] & 63) as usize][0];
                    if tail2_bits > 0 {
                        let b = tail2[(m[M4RI_HALF_GROUPS] & 3) as usize];
                        for k in 0..W {
                            acc[k] ^= a[k] ^ b[k];
                        }
                    } else {
                        for k in 0..W {
                            acc[k] ^= a[k];
                        }
                    }
                } else if tail2_bits > 0 {
                    let b = tail2[(m[M4RI_HALF_GROUPS] & 3) as usize];
                    for k in 0..W {
                        acc[k] ^= b[k];
                    }
                }
            }

            *out_w = acc;
        }
    }
}

#[inline(always)]
fn m4ri_eligible_tile<'a>(
    schedules: &[BatchXorSchedule],
    slab_tile: &'a [u64],
    plane_words: usize,
    outputs_tile: &[u64],
) -> Option<(&'a [[u64; TILE_PLANE_WORDS]; SLAB_PLANES], usize)> {
    let out_stride = plane_words * GF16_BITS;
    debug_assert_eq!(outputs_tile.len(), schedules.len() * out_stride);
    if schedules.is_empty() || plane_words != TILE_PLANE_WORDS || schedules.len() < M4RI_MIN_OUTPUTS
    {
        return None;
    }
    let batch_len = schedules
        .iter()
        .map(|s| s.batch_len as usize)
        .max()
        .unwrap_or(0);
    if batch_len == 0 {
        return None;
    }
    let (planes_slice, _) = slab_tile.as_chunks::<TILE_PLANE_WORDS>();
    let planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES] = planes_slice.try_into().unwrap();
    Some((planes, batch_len))
}

#[inline(always)]
fn mul_add_tile_all_outputs_impl(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    if let Some((planes, batch_len)) =
        m4ri_eligible_tile(schedules, slab_tile, plane_words, outputs_tile)
    {
        M4RI_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            run_m4ri_tile_generic::<4>(
                planes,
                batch_len,
                schedules,
                outputs_tile,
                scratch.as_table::<4>(),
            );
        });
        return;
    }
    mul_add_tile_all_outputs_fallback(schedules, slab_tile, plane_words, outputs_tile);
}

#[inline(always)]
fn mul_add_tile_all_outputs_fallback(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    let out_stride = plane_words * GF16_BITS;
    debug_assert_eq!(outputs_tile.len(), schedules.len() * out_stride);
    if schedules.is_empty() {
        return;
    }

    // Direct XOR fallback for tail tiles (< TILE_PLANE_WORDS) or tiny output counts (< M4RI_MIN_OUTPUTS)
    for (schedule, out_tile) in schedules
        .iter()
        .zip(outputs_tile.chunks_exact_mut(out_stride))
    {
        for out_bit in 0..GF16_BITS {
            let mut h0 = schedule.half0_bits[out_bit];
            let mut h1 = schedule.half1_bits[out_bit];
            if (h0 | h1) == 0 {
                continue;
            }
            let dst = &mut out_tile[out_bit * plane_words..(out_bit + 1) * plane_words];
            let mut acc = [0u64; TILE_PLANE_WORDS];
            acc[..plane_words].copy_from_slice(dst);

            while h0 != 0 {
                let plane_idx = h0.trailing_zeros() as usize;
                let off = plane_idx * plane_words;
                let src = &slab_tile[off..off + plane_words];
                for w in 0..plane_words {
                    acc[w] ^= src[w];
                }
                h0 &= h0 - 1;
            }
            while h1 != 0 {
                let plane_idx = 128 + h1.trailing_zeros() as usize;
                let off = plane_idx * plane_words;
                let src = &slab_tile[off..off + plane_words];
                for w in 0..plane_words {
                    acc[w] ^= src[w];
                }
                h1 &= h1 - 1;
            }
            dst.copy_from_slice(&acc[..plane_words]);
        }
    }
}

/// Accumulate a tile-major batch slab across all tiles of one prepared output buffer.
#[inline]
pub fn mul_add_batch_slab(
    schedule: &BatchXorSchedule,
    slab: &[u64],
    total_plane_words: usize,
    output_slice: &mut [u64],
    isa: BitSliceIsa,
) {
    let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
    let single = std::slice::from_ref(schedule);
    for tile_idx in 0..tiles {
        let (out_tile_off, slab_tile_off, plane_words) = tile_layout(total_plane_words, tile_idx);
        let out_tile = &mut output_slice[out_tile_off..out_tile_off + plane_words * GF16_BITS];
        let slab_tile = &slab[slab_tile_off..slab_tile_off + plane_words * SLAB_PLANES];
        mul_add_tile_all_outputs(single, slab_tile, plane_words, out_tile, isa);
    }
}

/// Build M4RI schedules and accumulate one batch of source chunks into tiled bit-sliced outputs.
///
/// When `direct_slots` is `Some(slots)`, transposes each 1 KiB tile lazily into a 16 KiB
/// L1d-resident slab inside the parallel tile loop instead of pre-staging `pre_staged_slab`.
#[allow(clippy::too_many_arguments)]
pub fn flush_bitsliced_tile_slots(
    isa: BitSliceIsa,
    schedules: &mut [BatchXorSchedule],
    coeffs: &[u16],
    source_count: usize,
    output_count: usize,
    source_indices: &[usize],
    chunk_len: usize,
    total_plane_words: usize,
    output_tiles: &mut [u64],
    direct_slots: Option<&[&[u8]]>,
    pre_staged_slab: &[u64],
) {
    use rayon::prelude::*;

    let batch_len = source_indices.len();
    if output_count == 0 || batch_len == 0 || chunk_len == 0 {
        return;
    }
    if let Some(slots) = direct_slots {
        debug_assert_eq!(slots.len(), batch_len);
    }

    schedules
        .par_iter_mut()
        .enumerate()
        .for_each(|(out_idx, schedule)| {
            let mut batch_coeffs = [0u16; BATCH_CAP];
            let coeff_row = &coeffs[out_idx * source_count..(out_idx + 1) * source_count];
            for (slot, &source_idx) in source_indices.iter().enumerate() {
                batch_coeffs[slot] = coeff_row[source_idx];
            }
            schedule.fill_from_coeffs(&batch_coeffs[..batch_len]);
        });

    let schedules_ref = &*schedules;
    let full_tiles = total_plane_words / TILE_PLANE_WORDS;
    let tail_words = total_plane_words % TILE_PLANE_WORDS;
    let full_out_tile_words = output_count * TILE_PLANE_WORDS * GF16_BITS;
    let full_slab_tile_words = TILE_PLANE_WORDS * SLAB_PLANES;
    let full_out_total = full_tiles * full_out_tile_words;
    let full_slab_total = full_tiles * full_slab_tile_words;

    let (full_outputs, tail_outputs) =
        output_tiles[..output_count * total_plane_words * GF16_BITS].split_at_mut(full_out_total);

    #[repr(C, align(64))]
    struct AlignedBitTileSlab([u64; TILE_PLANE_WORDS * SLAB_PLANES]);

    let mut run_full = || {
        if full_tiles == 0 {
            return;
        }
        if let Some(slots) = direct_slots {
            full_outputs
                .par_chunks_exact_mut(full_out_tile_words)
                .enumerate()
                .for_each(|(tile_idx, out_tile)| {
                    let byte_start = tile_idx * TILE_BYTES;
                    let byte_end = (byte_start + TILE_BYTES).min(chunk_len);
                    let mut local_slab = AlignedBitTileSlab([0u64; TILE_PLANE_WORDS * SLAB_PLANES]);
                    for (slot_idx, slot_data) in slots.iter().enumerate() {
                        prepare_input_slot(
                            &slot_data[byte_start..byte_end],
                            &mut local_slab.0,
                            slot_idx,
                            isa,
                        );
                    }
                    mul_add_tile_all_outputs(
                        schedules_ref,
                        &local_slab.0,
                        TILE_PLANE_WORDS,
                        out_tile,
                        isa,
                    );
                });
        } else {
            let full_slabs = &pre_staged_slab[..full_slab_total];
            full_outputs
                .par_chunks_exact_mut(full_out_tile_words)
                .zip(full_slabs.par_chunks_exact(full_slab_tile_words))
                .for_each(|(out_tile, slab_tile)| {
                    mul_add_tile_all_outputs(
                        schedules_ref,
                        slab_tile,
                        TILE_PLANE_WORDS,
                        out_tile,
                        isa,
                    );
                });
        }
    };

    if tail_words > 0 {
        if let Some(slots) = direct_slots {
            rayon::join(run_full, || {
                let tail_byte_start = full_tiles * TILE_BYTES;
                let mut tail_slab = AlignedBitTileSlab([0u64; TILE_PLANE_WORDS * SLAB_PLANES]);
                let active_tail = &mut tail_slab.0[..tail_words * SLAB_PLANES];
                for (slot_idx, slot_data) in slots.iter().enumerate() {
                    prepare_input_slot(
                        &slot_data[tail_byte_start..chunk_len],
                        active_tail,
                        slot_idx,
                        isa,
                    );
                }
                mul_add_tile_all_outputs(schedules_ref, active_tail, tail_words, tail_outputs, isa);
            });
        } else {
            let tail_slab = &pre_staged_slab[full_slab_total..total_plane_words * SLAB_PLANES];
            rayon::join(run_full, || {
                mul_add_tile_all_outputs(schedules_ref, tail_slab, tail_words, tail_outputs, isa);
            });
        }
    } else {
        run_full();
    }
}

/// Auto-vectorized `dst ^= src` with runtime `#[target_feature]` multiversioning.
#[inline]
pub fn xor_slices_autovec(src: &[u8], dst: &mut [u8], isa: BitSliceIsa) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx512f => unsafe { xor_slices_avx512f(src, dst) },
        #[cfg(target_arch = "x86_64")]
        BitSliceIsa::Avx2 => unsafe { xor_slices_avx2(src, dst) },
        #[cfg(target_arch = "aarch64")]
        BitSliceIsa::NeonSha3 => xor_slices_impl(src, dst),
        BitSliceIsa::Baseline => xor_slices_impl(src, dst),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn xor_slices_avx512f(src: &[u8], dst: &mut [u8]) {
    xor_slices_impl(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_slices_avx2(src: &[u8], dst: &mut [u8]) {
    xor_slices_impl(src, dst);
}

#[inline(always)]
fn xor_slices_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let mut s_chunks = src[..len].chunks_exact(64);
    let mut d_chunks = dst[..len].chunks_exact_mut(64);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..64 {
            dc[i] ^= sc[i];
        }
    }
    for (sb, db) in s_chunks
        .remainder()
        .iter()
        .zip(d_chunks.into_remainder().iter_mut())
    {
        *db ^= *sb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::{build_split_mul_table, process_slice_multiply_add};
    use crate::reed_solomon::galois::Galois16;

    #[test]
    fn transpose16_u16_is_self_inverse_and_exact() {
        let mut orig = [0u16; 16];
        for (i, slot) in orig.iter_mut().enumerate() {
            *slot = ((i as u16).wrapping_mul(0x1357)) ^ 0xA55A;
        }
        let mut t = orig;
        transpose16_u16(&mut t);
        for r in 0..16 {
            for c in 0..16 {
                assert_eq!((t[c] >> r) & 1, (orig[r] >> c) & 1);
            }
        }
        transpose16_u16(&mut t);
        assert_eq!(t, orig);
    }

    #[test]
    fn prepare_finish_roundtrip_arbitrary_lengths() {
        let isa = BitSliceIsa::detect();
        for len in [
            0usize, 1, 2, 17, 64, 127, 128, 129, 512, 1023, 1024, 1025, 8193, 17003,
        ] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let mut slab = vec![0u64; batch_slab_words_for_bytes(len)];
            prepare_input_slot(&src, &mut slab, 0, isa);
            let schedule = BatchXorSchedule::from_coeffs(&[1]);
            let mut out_prepared = vec![0u64; total_words_for_bytes(len)];
            mul_add_batch_slab(
                &schedule,
                &slab,
                plane_words_for_bytes(len),
                &mut out_prepared,
                isa,
            );
            let mut out = vec![0u8; len];
            finish_slice_bitsliced(&out_prepared, &mut out, isa);
            assert_eq!(out, src, "roundtrip mismatch for len={len}");
        }
    }

    #[test]
    fn coeff_to_row_masks_matches_gf16_mul_exhaustively() {
        let test_words = [
            0u16, 1, 2, 3, 0x00FF, 0x0100, 0x5A5A, 0x8000, 0xBEEF, 0xFFFF,
        ];
        for coeff in 0u16..=u16::MAX {
            let masks = coeff_to_row_masks(coeff);
            let c = Galois16::new(coeff);
            for &x in &test_words {
                let mut got = 0u16;
                for (out_bit, &mask) in masks.iter().enumerate() {
                    if (x & mask).count_ones() & 1 == 1 {
                        got |= 1u16 << out_bit;
                    }
                }
                let expected = (c * Galois16::new(x)).value();
                assert_eq!(got, expected, "coeff={coeff:#06x} x={x:#06x}");
            }
        }
    }

    #[test]
    fn bitsliced_batch_mul_add_matches_reference_across_sizes_and_batches() {
        let isa = BitSliceIsa::detect();
        let coeffs = [
            0u16, 1, 2, 7, 42, 0x100B, 0x8001, 0xBEEF, 0xFFFF, 12345, 54321, 3, 99, 0x1234, 0xABCD,
            5,
        ];
        let schedule = BatchXorSchedule::from_coeffs(&coeffs);

        for len in [1usize, 31, 64, 128, 129, 528, 1024, 2049, 8192, 16501] {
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

            let total_plane_words = plane_words_for_bytes(len);
            let mut slab = vec![0u64; batch_slab_words_for_bytes(len)];
            for (slot, src) in inputs.iter().enumerate() {
                prepare_input_slot(src, &mut slab, slot, isa);
            }
            let mut out_prepared = vec![0u64; total_words_for_bytes(len)];
            mul_add_batch_slab(&schedule, &slab, total_plane_words, &mut out_prepared, isa);

            let mut actual = vec![0u8; len];
            finish_slice_bitsliced(&out_prepared, &mut actual, isa);
            assert_eq!(actual, expected, "batch mul_add mismatch for len={len}");
        }
    }

    #[test]
    fn bitsliced_m4ri_mul_add_matches_reference_across_batch_lens() {
        let detected = BitSliceIsa::detect();
        let mut isas = vec![BitSliceIsa::Baseline];
        if detected != BitSliceIsa::Baseline {
            isas.push(detected);
        }
        let output_count = M4RI_MIN_OUTPUTS + 4; // 12 outputs -> exercises M4RI fast path
        let tile_len = TILE_BYTES;

        for isa in isas {
            for batch_len in [1usize, 2, 6, 7, 8, 9, 12, 15, 16] {
                let inputs: Vec<Vec<u8>> = (0..batch_len)
                    .map(|slot| {
                        (0..tile_len)
                            .map(|i| ((i * 31 + slot * 53 + 11) & 0xFF) as u8)
                            .collect()
                    })
                    .collect();

                let mut slab = vec![0u64; TILE_PLANE_WORDS * SLAB_PLANES];
                for (slot, src) in inputs.iter().enumerate() {
                    prepare_input_slot(src, &mut slab, slot, isa);
                }

                let mut schedules = Vec::with_capacity(output_count);
                let mut expected_outputs = Vec::with_capacity(output_count);
                for out_idx in 0..output_count {
                    let coeffs: Vec<u16> = (0..batch_len)
                        .map(|slot| match (out_idx + slot) % 7 {
                            0 => 0,
                            1 => 1,
                            _ => (((out_idx * 97 + slot * 251 + 17) & 0xFFFF) as u16).max(2),
                        })
                        .collect();
                    schedules.push(BatchXorSchedule::from_coeffs(&coeffs));

                    let mut expected = vec![0u8; tile_len];
                    for (input, &coeff) in inputs.iter().zip(&coeffs) {
                        let tbl = build_split_mul_table(Galois16::new(coeff));
                        process_slice_multiply_add(input, &mut expected, &tbl);
                    }
                    expected_outputs.push(expected);
                }

                let mut out_tiles = vec![0u64; output_count * TILE_TOTAL_WORDS];
                mul_add_tile_all_outputs(&schedules, &slab, TILE_PLANE_WORDS, &mut out_tiles, isa);

                for (out_idx, expected) in expected_outputs.iter().enumerate() {
                    let start = out_idx * TILE_TOTAL_WORDS;
                    let mut actual = vec![0u8; tile_len];
                    finish_tile_bitsliced(
                        &out_tiles[start..start + TILE_TOTAL_WORDS],
                        &mut actual,
                        TILE_PLANE_WORDS,
                        isa,
                    );
                    assert_eq!(
                        actual, *expected,
                        "M4RI mismatch for isa={isa:?}, batch_len={batch_len}, out_idx={out_idx}"
                    );
                }
            }
        }
    }
}
