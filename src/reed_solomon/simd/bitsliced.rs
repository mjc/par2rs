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

/// Precomputed XOR schedule for one output across a batch of `<= BATCH_CAP` inputs.
#[derive(Clone)]
pub struct BatchXorSchedule {
    /// For each `out_bit`, compact direct indices `slot * 16 + in_bit` into a 256-plane tile slab.
    entries: [[u8; SLAB_PLANES]; GF16_BITS],
    /// Number of valid entries in `entries[out_bit]`.
    counts: [u16; GF16_BITS],
}

impl Default for BatchXorSchedule {
    fn default() -> Self {
        Self {
            entries: [[0u8; SLAB_PLANES]; GF16_BITS],
            counts: [0u16; GF16_BITS],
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

    /// Populate this schedule in place without zeroing unused tail entries.
    #[inline]
    pub fn fill_from_coeffs(&mut self, coeffs: &[u16]) {
        debug_assert!(coeffs.len() <= BATCH_CAP);
        self.counts = [0u16; GF16_BITS];

        for (slot, &coeff) in coeffs.iter().enumerate() {
            if coeff == 0 {
                continue;
            }
            let slot_hi = (slot as u8) << 4;
            if coeff == 1 {
                for out_bit in 0..GF16_BITS {
                    let pos = self.counts[out_bit] as usize;
                    self.entries[out_bit][pos] = slot_hi | (out_bit as u8);
                    self.counts[out_bit] = (pos + 1) as u16;
                }
                continue;
            }

            let row_masks = coeff_to_row_masks(coeff);
            for (out_bit, &mask_val) in row_masks.iter().enumerate() {
                let mut mask = mask_val;
                let mut pos = self.counts[out_bit] as usize;
                while mask != 0 {
                    let in_bit = mask.trailing_zeros() as u8;
                    self.entries[out_bit][pos] = slot_hi | in_bit;
                    pos += 1;
                    mask &= mask - 1;
                }
                self.counts[out_bit] = pos as u16;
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
    mul_add_tile_all_outputs_impl(schedules, slab_tile, plane_words, outputs_tile);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_add_tile_all_outputs_avx2(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    mul_add_tile_all_outputs_impl(schedules, slab_tile, plane_words, outputs_tile);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha3")]
unsafe fn mul_add_tile_all_outputs_neon_sha3(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    mul_add_tile_all_outputs_impl(schedules, slab_tile, plane_words, outputs_tile);
}

#[inline(always)]
fn mul_add_tile_all_outputs_impl(
    schedules: &[BatchXorSchedule],
    slab_tile: &[u64],
    plane_words: usize,
    outputs_tile: &mut [u64],
) {
    let out_stride = plane_words * GF16_BITS;
    debug_assert_eq!(outputs_tile.len(), schedules.len() * out_stride);

    if plane_words == TILE_PLANE_WORDS {
        let (planes_slice, _) = slab_tile.as_chunks::<TILE_PLANE_WORDS>();
        let planes: &[[u64; TILE_PLANE_WORDS]; SLAB_PLANES] = planes_slice.try_into().unwrap();

        for (schedule, out_tile) in schedules
            .iter()
            .zip(outputs_tile.chunks_exact_mut(TILE_TOTAL_WORDS))
        {
            let (out_planes_slice, _) = out_tile.as_chunks_mut::<TILE_PLANE_WORDS>();
            let out_planes: &mut [[u64; TILE_PLANE_WORDS]; GF16_BITS] =
                out_planes_slice.try_into().unwrap();

            for out_bit in 0..GF16_BITS {
                let count = schedule.counts[out_bit] as usize;
                if count == 0 {
                    continue;
                }
                let active = &schedule.entries[out_bit][..count];
                let mut acc = out_planes[out_bit];

                let (active_chunks, rem) = active.as_chunks::<4>();
                for &[a0, a1, a2, a3] in active_chunks {
                    let p0 = &planes[a0 as usize];
                    let p1 = &planes[a1 as usize];
                    let p2 = &planes[a2 as usize];
                    let p3 = &planes[a3 as usize];
                    for w in 0..TILE_PLANE_WORDS {
                        let t = (p0[w] ^ p1[w]) ^ p2[w];
                        acc[w] ^= t ^ p3[w];
                    }
                }
                match *rem {
                    [a0, a1, a2] => {
                        let p0 = &planes[a0 as usize];
                        let p1 = &planes[a1 as usize];
                        let p2 = &planes[a2 as usize];
                        for w in 0..TILE_PLANE_WORDS {
                            let t = (p0[w] ^ p1[w]) ^ p2[w];
                            acc[w] ^= t;
                        }
                    }
                    [a0, a1] => {
                        let p0 = &planes[a0 as usize];
                        let p1 = &planes[a1 as usize];
                        for w in 0..TILE_PLANE_WORDS {
                            acc[w] ^= p0[w] ^ p1[w];
                        }
                    }
                    [a0] => {
                        let p0 = &planes[a0 as usize];
                        for w in 0..TILE_PLANE_WORDS {
                            acc[w] ^= p0[w];
                        }
                    }
                    _ => {}
                }

                out_planes[out_bit] = acc;
            }
        }
        return;
    }

    // Tail tile (< TILE_PLANE_WORDS words per plane)
    for (schedule, out_tile) in schedules
        .iter()
        .zip(outputs_tile.chunks_exact_mut(out_stride))
    {
        for out_bit in 0..GF16_BITS {
            let count = schedule.counts[out_bit] as usize;
            if count == 0 {
                continue;
            }
            let active = &schedule.entries[out_bit][..count];
            let dst = &mut out_tile[out_bit * plane_words..(out_bit + 1) * plane_words];
            let mut acc = [0u64; TILE_PLANE_WORDS];
            acc[..plane_words].copy_from_slice(dst);

            for &plane_idx in active {
                let off = (plane_idx as usize) * plane_words;
                let src = &slab_tile[off..off + plane_words];
                for w in 0..plane_words {
                    acc[w] ^= src[w];
                }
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
}
