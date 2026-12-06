//! Two-way interleaved pure-Rust MD5 compression (`md5x2`).
//!
//! MD5's compression function is a 64-round serial dependency chain: each round
//! depends on the previous round's output `b`, which stalls wide out-of-order
//! CPUs (Apple M1, AMD Zen 3/4) well below their integer execution width.
//! Running two independent MD5 streams interleaved round-by-round inside the
//! same loop exposes instruction-level parallelism so both chains execute in
//! parallel using safe Rust.

use super::md5_asm;
use crate::domain::Md5Hash;

const INIT_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
const ZERO_BLOCKS: [[u8; 64]; 64] = [[0u8; 64]; 64];
const HASH_16K_THRESHOLD: u64 = 16 * 1024;

#[inline(always)]
fn load_word(block: &[u8; 64], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
}

#[inline(always)]
fn load_block_words(block: &[u8; 64]) -> [u32; 16] {
    [
        u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
        u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
        u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
        u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
        u32::from_le_bytes([block[16], block[17], block[18], block[19]]),
        u32::from_le_bytes([block[20], block[21], block[22], block[23]]),
        u32::from_le_bytes([block[24], block[25], block[26], block[27]]),
        u32::from_le_bytes([block[28], block[29], block[30], block[31]]),
        u32::from_le_bytes([block[32], block[33], block[34], block[35]]),
        u32::from_le_bytes([block[36], block[37], block[38], block[39]]),
        u32::from_le_bytes([block[40], block[41], block[42], block[43]]),
        u32::from_le_bytes([block[44], block[45], block[46], block[47]]),
        u32::from_le_bytes([block[48], block[49], block[50], block[51]]),
        u32::from_le_bytes([block[52], block[53], block[54], block[55]]),
        u32::from_le_bytes([block[56], block[57], block[58], block[59]]),
        u32::from_le_bytes([block[60], block[61], block[62], block[63]]),
    ]
}

// Round macros schedule `a + m + k` and subexpressions of `(c, d)` off the
// critical path of `b` (the previous round's output), and use `wrapping_add`
// throughout so release builds with `overflow-checks = true` never emit traps.

macro_rules! round_f1 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $m:expr, $k:expr, $s:expr) => {
        $a = $a.wrapping_add($m).wrapping_add($k);
        $a = $a
            .wrapping_add((($c ^ $d) & $b) ^ $d)
            .rotate_left($s)
            .wrapping_add($b);
    };
}

macro_rules! round_g1 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $m:expr, $k:expr, $s:expr) => {
        // (b & d) and (c & !d) are bit-disjoint, so OR equals wrapping_add;
        // folding (c & !d) into `a` removes one cycle from the chain on `b`.
        $a = $a.wrapping_add($m).wrapping_add($k).wrapping_add($c & !$d);
        $a = $a.wrapping_add($b & $d).rotate_left($s).wrapping_add($b);
    };
}

macro_rules! round_h1 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $m:expr, $k:expr, $s:expr) => {
        $a = $a.wrapping_add($m).wrapping_add($k);
        $a = $a
            .wrapping_add($b ^ ($c ^ $d))
            .rotate_left($s)
            .wrapping_add($b);
    };
}

macro_rules! round_i1 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $m:expr, $k:expr, $s:expr) => {
        $a = $a.wrapping_add($m).wrapping_add($k);
        $a = $a
            .wrapping_add($c ^ ($b | !$d))
            .rotate_left($s)
            .wrapping_add($b);
    };
}

/// Compress a single 64-byte MD5 block into `state`.
#[inline]
pub fn compress_1x(state: &mut [u32; 4], block: &[u8; 64]) {
    compress_1x_blocks(state, std::slice::from_ref(block));
}

/// Compress a slice of 64-byte MD5 blocks into `state`.
#[inline]
pub(super) fn compress_1x_blocks(state: &mut [u32; 4], blocks: &[[u8; 64]]) {
    if !md5_asm::dispatch_compress_1x_blocks(state, blocks) {
        compress_1x_blocks_scalar(state, blocks);
    }
}

#[cfg_attr(
    any(
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little"
        )
    ),
    allow(dead_code)
)]
#[inline(never)]
pub(super) fn compress_1x_blocks_scalar(state: &mut [u32; 4], blocks: &[[u8; 64]]) {
    let [mut sa, mut sb, mut sc, mut sd] = *state;

    for block in blocks {
        let m = load_block_words(block);
        let (mut a, mut b, mut c, mut d) = (sa, sb, sc, sd);

        // Rounds 0..15 (F)
        round_f1!(a, b, c, d, m[0], 0xd76a_a478, 7);
        round_f1!(d, a, b, c, m[1], 0xe8c7_b756, 12);
        round_f1!(c, d, a, b, m[2], 0x2420_70db, 17);
        round_f1!(b, c, d, a, m[3], 0xc1bd_ceee, 22);
        round_f1!(a, b, c, d, m[4], 0xf57c_0faf, 7);
        round_f1!(d, a, b, c, m[5], 0x4787_c62a, 12);
        round_f1!(c, d, a, b, m[6], 0xa830_4613, 17);
        round_f1!(b, c, d, a, m[7], 0xfd46_9501, 22);
        round_f1!(a, b, c, d, m[8], 0x6980_98d8, 7);
        round_f1!(d, a, b, c, m[9], 0x8b44_f7af, 12);
        round_f1!(c, d, a, b, m[10], 0xffff_5bb1, 17);
        round_f1!(b, c, d, a, m[11], 0x895c_d7be, 22);
        round_f1!(a, b, c, d, m[12], 0x6b90_1122, 7);
        round_f1!(d, a, b, c, m[13], 0xfd98_7193, 12);
        round_f1!(c, d, a, b, m[14], 0xa679_438e, 17);
        round_f1!(b, c, d, a, m[15], 0x49b4_0821, 22);

        // Rounds 16..31 (G)
        round_g1!(a, b, c, d, m[1], 0xf61e_2562, 5);
        round_g1!(d, a, b, c, m[6], 0xc040_b340, 9);
        round_g1!(c, d, a, b, m[11], 0x265e_5a51, 14);
        round_g1!(b, c, d, a, m[0], 0xe9b6_c7aa, 20);
        round_g1!(a, b, c, d, m[5], 0xd62f_105d, 5);
        round_g1!(d, a, b, c, m[10], 0x0244_1453, 9);
        round_g1!(c, d, a, b, m[15], 0xd8a1_e681, 14);
        round_g1!(b, c, d, a, m[4], 0xe7d3_fbc8, 20);
        round_g1!(a, b, c, d, m[9], 0x21e1_cde6, 5);
        round_g1!(d, a, b, c, m[14], 0xc337_07d6, 9);
        round_g1!(c, d, a, b, m[3], 0xf4d5_0d87, 14);
        round_g1!(b, c, d, a, m[8], 0x455a_14ed, 20);
        round_g1!(a, b, c, d, m[13], 0xa9e3_e905, 5);
        round_g1!(d, a, b, c, m[2], 0xfcef_a3f8, 9);
        round_g1!(c, d, a, b, m[7], 0x676f_02d9, 14);
        round_g1!(b, c, d, a, m[12], 0x8d2a_4c8a, 20);

        // Rounds 32..47 (H)
        round_h1!(a, b, c, d, m[5], 0xfffa_3942, 4);
        round_h1!(d, a, b, c, m[8], 0x8771_f681, 11);
        round_h1!(c, d, a, b, m[11], 0x6d9d_6122, 16);
        round_h1!(b, c, d, a, m[14], 0xfde5_380c, 23);
        round_h1!(a, b, c, d, m[1], 0xa4be_ea44, 4);
        round_h1!(d, a, b, c, m[4], 0x4bde_cfa9, 11);
        round_h1!(c, d, a, b, m[7], 0xf6bb_4b60, 16);
        round_h1!(b, c, d, a, m[10], 0xbebf_bc70, 23);
        round_h1!(a, b, c, d, m[13], 0x289b_7ec6, 4);
        round_h1!(d, a, b, c, m[0], 0xeaa1_27fa, 11);
        round_h1!(c, d, a, b, m[3], 0xd4ef_3085, 16);
        round_h1!(b, c, d, a, m[6], 0x0488_1d05, 23);
        round_h1!(a, b, c, d, m[9], 0xd9d4_d039, 4);
        round_h1!(d, a, b, c, m[12], 0xe6db_99e5, 11);
        round_h1!(c, d, a, b, m[15], 0x1fa2_7cf8, 16);
        round_h1!(b, c, d, a, m[2], 0xc4ac_5665, 23);

        // Rounds 48..63 (I)
        round_i1!(a, b, c, d, m[0], 0xf429_2244, 6);
        round_i1!(d, a, b, c, m[7], 0x432a_ff97, 10);
        round_i1!(c, d, a, b, m[14], 0xab94_23a7, 15);
        round_i1!(b, c, d, a, m[5], 0xfc93_a039, 21);
        round_i1!(a, b, c, d, m[12], 0x655b_59c3, 6);
        round_i1!(d, a, b, c, m[3], 0x8f0c_cc92, 10);
        round_i1!(c, d, a, b, m[10], 0xffef_f47d, 15);
        round_i1!(b, c, d, a, m[1], 0x8584_5dd1, 21);
        round_i1!(a, b, c, d, m[8], 0x6fa8_7e4f, 6);
        round_i1!(d, a, b, c, m[15], 0xfe2c_e6e0, 10);
        round_i1!(c, d, a, b, m[6], 0xa301_4314, 15);
        round_i1!(b, c, d, a, m[13], 0x4e08_11a1, 21);
        round_i1!(a, b, c, d, m[4], 0xf753_7e82, 6);
        round_i1!(d, a, b, c, m[11], 0xbd3a_f235, 10);
        round_i1!(c, d, a, b, m[2], 0x2ad7_d2bb, 15);
        round_i1!(b, c, d, a, m[9], 0xeb86_d391, 21);

        sa = sa.wrapping_add(a);
        sb = sb.wrapping_add(b);
        sc = sc.wrapping_add(c);
        sd = sd.wrapping_add(d);
    }

    *state = [sa, sb, sc, sd];
}

/// Compress two independent 64-byte MD5 blocks concurrently via 2-way ILP.
#[inline]
pub fn compress_2x(
    state0: &mut [u32; 4],
    block0: &[u8; 64],
    state1: &mut [u32; 4],
    block1: &[u8; 64],
) {
    compress_2x_pairs(
        state0,
        std::slice::from_ref(block0),
        state1,
        std::slice::from_ref(block1),
    );
}

#[inline]
fn compress_2x_pairs(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    if !md5_asm::dispatch_compress_2x_pairs(state0, blocks0, state1, blocks1) {
        compress_2x_pairs_scalar(state0, blocks0, state1, blocks1);
    }
}

#[cfg_attr(
    any(
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little"
        )
    ),
    allow(dead_code)
)]
#[inline(never)]
pub(super) fn compress_2x_pairs_scalar(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    let [mut sa0, mut sb0, mut sc0, mut sd0] = *state0;
    let [mut sa1, mut sb1, mut sc1, mut sd1] = *state1;

    for (block0, block1) in blocks0.iter().zip(blocks1.iter()) {
        let (mut a0, mut b0, mut c0, mut d0) = (sa0, sb0, sc0, sd0);
        let (mut a1, mut b1, mut c1, mut d1) = (sa1, sb1, sc1, sd1);

        // Load message words on demand from `block0` / `block1` instead of
        // unpacking all 32 words up front, avoiding register spills across
        // the 64 rounds while both 64-byte blocks stay resident in L1 cache.

        macro_rules! rf {
            ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $g:expr, $k:expr, $s:expr) => {
                $a0 = $a0.wrapping_add(load_word(block0, $g)).wrapping_add($k);
                $a1 = $a1.wrapping_add(load_word(block1, $g)).wrapping_add($k);
                $a0 = $a0
                    .wrapping_add((($c0 ^ $d0) & $b0) ^ $d0)
                    .rotate_left($s)
                    .wrapping_add($b0);
                $a1 = $a1
                    .wrapping_add((($c1 ^ $d1) & $b1) ^ $d1)
                    .rotate_left($s)
                    .wrapping_add($b1);
            };
        }
        macro_rules! rg {
            ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $g:expr, $k:expr, $s:expr) => {
                $a0 = $a0
                    .wrapping_add(load_word(block0, $g))
                    .wrapping_add($k)
                    .wrapping_add($c0 & !$d0);
                $a1 = $a1
                    .wrapping_add(load_word(block1, $g))
                    .wrapping_add($k)
                    .wrapping_add($c1 & !$d1);
                $a0 = $a0
                    .wrapping_add($b0 & $d0)
                    .rotate_left($s)
                    .wrapping_add($b0);
                $a1 = $a1
                    .wrapping_add($b1 & $d1)
                    .rotate_left($s)
                    .wrapping_add($b1);
            };
        }
        macro_rules! rh {
            ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $g:expr, $k:expr, $s:expr) => {
                $a0 = $a0.wrapping_add(load_word(block0, $g)).wrapping_add($k);
                $a1 = $a1.wrapping_add(load_word(block1, $g)).wrapping_add($k);
                $a0 = $a0
                    .wrapping_add($b0 ^ ($c0 ^ $d0))
                    .rotate_left($s)
                    .wrapping_add($b0);
                $a1 = $a1
                    .wrapping_add($b1 ^ ($c1 ^ $d1))
                    .rotate_left($s)
                    .wrapping_add($b1);
            };
        }
        macro_rules! ri {
            ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $g:expr, $k:expr, $s:expr) => {
                $a0 = $a0.wrapping_add(load_word(block0, $g)).wrapping_add($k);
                $a1 = $a1.wrapping_add(load_word(block1, $g)).wrapping_add($k);
                $a0 = $a0
                    .wrapping_add($c0 ^ ($b0 | !$d0))
                    .rotate_left($s)
                    .wrapping_add($b0);
                $a1 = $a1
                    .wrapping_add($c1 ^ ($b1 | !$d1))
                    .rotate_left($s)
                    .wrapping_add($b1);
            };
        }

        // Rounds 0..15 (F)
        rf!(a0, b0, c0, d0, a1, b1, c1, d1, 0, 0xd76a_a478, 7);
        rf!(d0, a0, b0, c0, d1, a1, b1, c1, 1, 0xe8c7_b756, 12);
        rf!(c0, d0, a0, b0, c1, d1, a1, b1, 2, 0x2420_70db, 17);
        rf!(b0, c0, d0, a0, b1, c1, d1, a1, 3, 0xc1bd_ceee, 22);
        rf!(a0, b0, c0, d0, a1, b1, c1, d1, 4, 0xf57c_0faf, 7);
        rf!(d0, a0, b0, c0, d1, a1, b1, c1, 5, 0x4787_c62a, 12);
        rf!(c0, d0, a0, b0, c1, d1, a1, b1, 6, 0xa830_4613, 17);
        rf!(b0, c0, d0, a0, b1, c1, d1, a1, 7, 0xfd46_9501, 22);
        rf!(a0, b0, c0, d0, a1, b1, c1, d1, 8, 0x6980_98d8, 7);
        rf!(d0, a0, b0, c0, d1, a1, b1, c1, 9, 0x8b44_f7af, 12);
        rf!(c0, d0, a0, b0, c1, d1, a1, b1, 10, 0xffff_5bb1, 17);
        rf!(b0, c0, d0, a0, b1, c1, d1, a1, 11, 0x895c_d7be, 22);
        rf!(a0, b0, c0, d0, a1, b1, c1, d1, 12, 0x6b90_1122, 7);
        rf!(d0, a0, b0, c0, d1, a1, b1, c1, 13, 0xfd98_7193, 12);
        rf!(c0, d0, a0, b0, c1, d1, a1, b1, 14, 0xa679_438e, 17);
        rf!(b0, c0, d0, a0, b1, c1, d1, a1, 15, 0x49b4_0821, 22);

        // Rounds 16..31 (G)
        rg!(a0, b0, c0, d0, a1, b1, c1, d1, 1, 0xf61e_2562, 5);
        rg!(d0, a0, b0, c0, d1, a1, b1, c1, 6, 0xc040_b340, 9);
        rg!(c0, d0, a0, b0, c1, d1, a1, b1, 11, 0x265e_5a51, 14);
        rg!(b0, c0, d0, a0, b1, c1, d1, a1, 0, 0xe9b6_c7aa, 20);
        rg!(a0, b0, c0, d0, a1, b1, c1, d1, 5, 0xd62f_105d, 5);
        rg!(d0, a0, b0, c0, d1, a1, b1, c1, 10, 0x0244_1453, 9);
        rg!(c0, d0, a0, b0, c1, d1, a1, b1, 15, 0xd8a1_e681, 14);
        rg!(b0, c0, d0, a0, b1, c1, d1, a1, 4, 0xe7d3_fbc8, 20);
        rg!(a0, b0, c0, d0, a1, b1, c1, d1, 9, 0x21e1_cde6, 5);
        rg!(d0, a0, b0, c0, d1, a1, b1, c1, 14, 0xc337_07d6, 9);
        rg!(c0, d0, a0, b0, c1, d1, a1, b1, 3, 0xf4d5_0d87, 14);
        rg!(b0, c0, d0, a0, b1, c1, d1, a1, 8, 0x455a_14ed, 20);
        rg!(a0, b0, c0, d0, a1, b1, c1, d1, 13, 0xa9e3_e905, 5);
        rg!(d0, a0, b0, c0, d1, a1, b1, c1, 2, 0xfcef_a3f8, 9);
        rg!(c0, d0, a0, b0, c1, d1, a1, b1, 7, 0x676f_02d9, 14);
        rg!(b0, c0, d0, a0, b1, c1, d1, a1, 12, 0x8d2a_4c8a, 20);

        // Rounds 32..47 (H)
        rh!(a0, b0, c0, d0, a1, b1, c1, d1, 5, 0xfffa_3942, 4);
        rh!(d0, a0, b0, c0, d1, a1, b1, c1, 8, 0x8771_f681, 11);
        rh!(c0, d0, a0, b0, c1, d1, a1, b1, 11, 0x6d9d_6122, 16);
        rh!(b0, c0, d0, a0, b1, c1, d1, a1, 14, 0xfde5_380c, 23);
        rh!(a0, b0, c0, d0, a1, b1, c1, d1, 1, 0xa4be_ea44, 4);
        rh!(d0, a0, b0, c0, d1, a1, b1, c1, 4, 0x4bde_cfa9, 11);
        rh!(c0, d0, a0, b0, c1, d1, a1, b1, 7, 0xf6bb_4b60, 16);
        rh!(b0, c0, d0, a0, b1, c1, d1, a1, 10, 0xbebf_bc70, 23);
        rh!(a0, b0, c0, d0, a1, b1, c1, d1, 13, 0x289b_7ec6, 4);
        rh!(d0, a0, b0, c0, d1, a1, b1, c1, 0, 0xeaa1_27fa, 11);
        rh!(c0, d0, a0, b0, c1, d1, a1, b1, 3, 0xd4ef_3085, 16);
        rh!(b0, c0, d0, a0, b1, c1, d1, a1, 6, 0x0488_1d05, 23);
        rh!(a0, b0, c0, d0, a1, b1, c1, d1, 9, 0xd9d4_d039, 4);
        rh!(d0, a0, b0, c0, d1, a1, b1, c1, 12, 0xe6db_99e5, 11);
        rh!(c0, d0, a0, b0, c1, d1, a1, b1, 15, 0x1fa2_7cf8, 16);
        rh!(b0, c0, d0, a0, b1, c1, d1, a1, 2, 0xc4ac_5665, 23);

        // Rounds 48..63 (I)
        ri!(a0, b0, c0, d0, a1, b1, c1, d1, 0, 0xf429_2244, 6);
        ri!(d0, a0, b0, c0, d1, a1, b1, c1, 7, 0x432a_ff97, 10);
        ri!(c0, d0, a0, b0, c1, d1, a1, b1, 14, 0xab94_23a7, 15);
        ri!(b0, c0, d0, a0, b1, c1, d1, a1, 5, 0xfc93_a039, 21);
        ri!(a0, b0, c0, d0, a1, b1, c1, d1, 12, 0x655b_59c3, 6);
        ri!(d0, a0, b0, c0, d1, a1, b1, c1, 3, 0x8f0c_cc92, 10);
        ri!(c0, d0, a0, b0, c1, d1, a1, b1, 10, 0xffef_f47d, 15);
        ri!(b0, c0, d0, a0, b1, c1, d1, a1, 1, 0x8584_5dd1, 21);
        ri!(a0, b0, c0, d0, a1, b1, c1, d1, 8, 0x6fa8_7e4f, 6);
        ri!(d0, a0, b0, c0, d1, a1, b1, c1, 15, 0xfe2c_e6e0, 10);
        ri!(c0, d0, a0, b0, c1, d1, a1, b1, 6, 0xa301_4314, 15);
        ri!(b0, c0, d0, a0, b1, c1, d1, a1, 13, 0x4e08_11a1, 21);
        ri!(a0, b0, c0, d0, a1, b1, c1, d1, 4, 0xf753_7e82, 6);
        ri!(d0, a0, b0, c0, d1, a1, b1, c1, 11, 0xbd3a_f235, 10);
        ri!(c0, d0, a0, b0, c1, d1, a1, b1, 2, 0x2ad7_d2bb, 15);
        ri!(b0, c0, d0, a0, b1, c1, d1, a1, 9, 0xeb86_d391, 21);
        sa0 = sa0.wrapping_add(a0);
        sb0 = sb0.wrapping_add(b0);
        sc0 = sc0.wrapping_add(c0);
        sd0 = sd0.wrapping_add(d0);

        sa1 = sa1.wrapping_add(a1);
        sb1 = sb1.wrapping_add(b1);
        sc1 = sc1.wrapping_add(c1);
        sd1 = sd1.wrapping_add(d1);
    }

    *state0 = [sa0, sb0, sc0, sd0];
    *state1 = [sa1, sb1, sc1, sd1];
}

/// Standalone single-stream MD5 state compatible with 2-way interleaved updates.
#[derive(Clone, Debug)]
pub struct Md5State {
    pub(super) state: [u32; 4],
    pub(super) buf: [u8; 64],
    pub(super) buf_len: usize,
    pub(super) total_len: u64,
}

impl Default for Md5State {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5State {
    /// Create a fresh MD5 state initialized to the standard IV.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: INIT_STATE,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    /// Reset this state back to the initial MD5 IV.
    #[inline]
    pub fn reset(&mut self) {
        self.state = INIT_STATE;
        self.buf_len = 0;
        self.total_len = 0;
    }

    /// Total number of bytes absorbed so far.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.total_len
    }

    /// Absorb `data` into this MD5 stream.
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            compress_1x(&mut self.state, &self.buf);
            self.buf_len = 0;
            data = &data[need..];
        }

        let (blocks, rem) = data.as_chunks::<64>();
        if !blocks.is_empty() {
            compress_1x_blocks(&mut self.state, blocks);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Absorb `zero_bytes` of zero-padding without heap allocation.
    pub fn update_zero_pad(&mut self, mut zero_bytes: usize) {
        if zero_bytes == 0 {
            return;
        }
        self.total_len = self.total_len.wrapping_add(zero_bytes as u64);

        if self.buf_len > 0 {
            let fill = (64 - self.buf_len).min(zero_bytes);
            self.buf[self.buf_len..self.buf_len + fill].fill(0);
            self.buf_len += fill;
            zero_bytes -= fill;
            if self.buf_len == 64 {
                compress_1x(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }

        while zero_bytes >= 64 {
            let nblocks = (zero_bytes / 64).min(ZERO_BLOCKS.len());
            compress_1x_blocks(&mut self.state, &ZERO_BLOCKS[..nblocks]);
            zero_bytes -= nblocks * 64;
        }

        if zero_bytes > 0 {
            self.buf[..zero_bytes].fill(0);
            self.buf_len = zero_bytes;
        }
    }

    /// Absorb `data0` into `lane0` and `data1` into `lane1` concurrently,
    /// using 2-way interleaved compression for their shared 64-byte blocks.
    pub fn update_pair_distinct(lane0: &mut Self, data0: &[u8], lane1: &mut Self, data1: &[u8]) {
        if (lane0.buf_len + data0.len()) < 64 || (lane1.buf_len + data1.len()) < 64 {
            lane0.update(data0);
            lane1.update(data1);
            return;
        }

        lane0.total_len = lane0.total_len.wrapping_add(data0.len() as u64);
        lane1.total_len = lane1.total_len.wrapping_add(data1.len() as u64);

        let mut rest0 = data0;
        let mut rest1 = data1;
        if lane0.buf_len > 0 || lane1.buf_len > 0 {
            let buffered0 = if lane0.buf_len > 0 {
                let need = 64 - lane0.buf_len;
                lane0.buf[lane0.buf_len..64].copy_from_slice(&data0[..need]);
                rest0 = &data0[need..];
                lane0.buf_len = 0;
                true
            } else {
                rest0 = &data0[64..];
                false
            };
            let buffered1 = if lane1.buf_len > 0 {
                let need = 64 - lane1.buf_len;
                lane1.buf[lane1.buf_len..64].copy_from_slice(&data1[..need]);
                rest1 = &data1[need..];
                lane1.buf_len = 0;
                true
            } else {
                rest1 = &data1[64..];
                false
            };
            let first0: &[u8; 64] = if buffered0 {
                &lane0.buf
            } else {
                data0[..64].try_into().unwrap()
            };
            let first1: &[u8; 64] = if buffered1 {
                &lane1.buf
            } else {
                data1[..64].try_into().unwrap()
            };
            compress_2x(&mut lane0.state, first0, &mut lane1.state, first1);
        }

        let (chunks0, rem0) = rest0.as_chunks::<64>();
        let (chunks1, rem1) = rest1.as_chunks::<64>();
        Self::compress_pair_blocks(&mut lane0.state, chunks0, &mut lane1.state, chunks1);
        if !rem0.is_empty() {
            lane0.buf[..rem0.len()].copy_from_slice(rem0);
            lane0.buf_len = rem0.len();
        }
        if !rem1.is_empty() {
            lane1.buf[..rem1.len()].copy_from_slice(rem1);
            lane1.buf_len = rem1.len();
        }
    }

    /// Compress matched slices of 64-byte blocks across two independent MD5 states.
    #[inline]
    pub fn compress_pair_blocks(
        state0: &mut [u32; 4],
        blocks0: &[[u8; 64]],
        state1: &mut [u32; 4],
        blocks1: &[[u8; 64]],
    ) {
        let common = blocks0.len().min(blocks1.len());
        if common > 0 {
            compress_2x_pairs(state0, &blocks0[..common], state1, &blocks1[..common]);
        }
        if blocks0.len() > common {
            compress_1x_blocks(state0, &blocks0[common..]);
        }
        if blocks1.len() > common {
            compress_1x_blocks(state1, &blocks1[common..]);
        }
    }

    /// Absorb the same byte slice `data` into two independent `Md5State` streams
    /// concurrently, using 2-way interleaved compression even when their 64-byte
    /// buffer phases differ.
    pub fn update_pair(lane0: &mut Self, lane1: &mut Self, data: &[u8]) {
        let n = data.len();
        if n == 0 {
            return;
        }

        let blocks0 = (lane0.buf_len + n) / 64;
        let blocks1 = (lane1.buf_len + n) / 64;
        if blocks0 == 0 || blocks1 == 0 {
            lane0.update(data);
            lane1.update(data);
            return;
        }

        lane0.total_len = lane0.total_len.wrapping_add(n as u64);
        lane1.total_len = lane1.total_len.wrapping_add(n as u64);

        // Fast path: both lanes share the same 64-byte alignment phase.
        if lane0.buf_len == lane1.buf_len {
            let mut rest = data;
            if lane0.buf_len > 0 {
                let need = 64 - lane0.buf_len;
                lane0.buf[lane0.buf_len..64].copy_from_slice(&rest[..need]);
                lane1.buf[lane1.buf_len..64].copy_from_slice(&rest[..need]);
                compress_2x(&mut lane0.state, &lane0.buf, &mut lane1.state, &lane1.buf);
                lane0.buf_len = 0;
                lane1.buf_len = 0;
                rest = &rest[need..];
            }
            let (blocks, rem) = rest.as_chunks::<64>();
            if !blocks.is_empty() {
                compress_2x_pairs(&mut lane0.state, blocks, &mut lane1.state, blocks);
            }
            if !rem.is_empty() {
                lane0.buf[..rem.len()].copy_from_slice(rem);
                lane1.buf[..rem.len()].copy_from_slice(rem);
                lane0.buf_len = rem.len();
                lane1.buf_len = rem.len();
            }
            return;
        }

        // General phase-shifted path: complete each lane's first block, then
        // stream all remaining full 64-byte blocks directly from `data` with
        // zero intermediate copies.
        let off0 = if lane0.buf_len > 0 {
            let need0 = 64 - lane0.buf_len;
            lane0.buf[lane0.buf_len..64].copy_from_slice(&data[..need0]);
            need0
        } else {
            64
        };
        let off1 = if lane1.buf_len > 0 {
            let need1 = 64 - lane1.buf_len;
            lane1.buf[lane1.buf_len..64].copy_from_slice(&data[..need1]);
            need1
        } else {
            64
        };

        let first0: &[u8; 64] = if lane0.buf_len > 0 {
            &lane0.buf
        } else {
            data[..64].try_into().unwrap()
        };
        let first1: &[u8; 64] = if lane1.buf_len > 0 {
            &lane1.buf
        } else {
            data[..64].try_into().unwrap()
        };
        compress_2x(&mut lane0.state, first0, &mut lane1.state, first1);
        lane0.buf_len = 0;
        lane1.buf_len = 0;

        let (chunks0, rem0) = data[off0..].as_chunks::<64>();
        let (chunks1, rem1) = data[off1..].as_chunks::<64>();
        let common = chunks0.len().min(chunks1.len());

        if common > 0 {
            compress_2x_pairs(
                &mut lane0.state,
                &chunks0[..common],
                &mut lane1.state,
                &chunks1[..common],
            );
        }
        // Because |buf_len0 - buf_len1| < 64, at most one lane has one extra block.
        for extra in &chunks0[common..] {
            compress_1x(&mut lane0.state, extra);
        }
        for extra in &chunks1[common..] {
            compress_1x(&mut lane1.state, extra);
        }

        if !rem0.is_empty() {
            lane0.buf[..rem0.len()].copy_from_slice(rem0);
            lane0.buf_len = rem0.len();
        }
        if !rem1.is_empty() {
            lane1.buf[..rem1.len()].copy_from_slice(rem1);
            lane1.buf_len = rem1.len();
        }
    }

    /// Finalize into a raw 16-byte digest, consuming `self`.
    pub fn finalize_bytes(mut self) -> [u8; 16] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            compress_1x(&mut self.state, &self.buf);
            self.buf[..56].fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }

        self.buf[56..64].copy_from_slice(&bit_len.to_le_bytes());
        compress_1x(&mut self.state, &self.buf);

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.state[0].to_le_bytes());
        out[4..8].copy_from_slice(&self.state[1].to_le_bytes());
        out[8..12].copy_from_slice(&self.state[2].to_le_bytes());
        out[12..16].copy_from_slice(&self.state[3].to_le_bytes());
        out
    }

    /// Finalize into an `Md5Hash`, consuming `self`.
    #[inline]
    pub fn finalize(self) -> Md5Hash {
        Md5Hash::new(self.finalize_bytes())
    }

    /// Finalize a clone of the current state without mutating `self`.
    #[inline]
    pub fn finalize_clone(&self) -> Md5Hash {
        self.clone().finalize()
    }

    /// Finalize the current digest and reset `self` for the next message.
    #[inline]
    pub fn finalize_and_reset(&mut self) -> Md5Hash {
        let mut state = self.state;
        let bit_len = self.total_len.wrapping_mul(8);
        let mut tail = [0u8; 128];
        tail[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        tail[self.buf_len] = 0x80;
        let pad_len = if self.buf_len < 56 { 64 } else { 128 };
        tail[pad_len - 8..pad_len].copy_from_slice(&bit_len.to_le_bytes());
        compress_1x_blocks(&mut state, tail[..pad_len].as_chunks::<64>().0);

        self.reset();

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&state[0].to_le_bytes());
        out[4..8].copy_from_slice(&state[1].to_le_bytes());
        out[8..12].copy_from_slice(&state[2].to_le_bytes());
        out[12..16].copy_from_slice(&state[3].to_le_bytes());
        Md5Hash::new(out)
    }

    /// Append `zero_pad` zero bytes, finalize the digest, and reset `self`.
    #[inline]
    pub fn finalize_padded_and_reset(&mut self, zero_pad: usize) -> Md5Hash {
        if zero_pad > 0 {
            self.update_zero_pad(zero_pad);
        }
        self.finalize_and_reset()
    }
}

/// Dual-stream MD5 hasher for hashing a continuous file stream (lane 0)
/// alongside per-block streams (lane 1), with automatic 16 KiB prefix capture
/// on lane 0.
#[derive(Clone, Debug)]
pub struct DualMd5 {
    lane0: Md5State,
    lane1: Md5State,
    hash_16k: Option<Md5Hash>,
}

impl Default for DualMd5 {
    fn default() -> Self {
        Self::new()
    }
}

impl DualMd5 {
    /// Create a new dual hasher with both lanes initialized to the standard IV.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lane0: Md5State::new(),
            lane1: Md5State::new(),
            hash_16k: None,
        }
    }

    /// Construct a `DualMd5` from two existing `Md5State` instances.
    ///
    /// If `lane0` has absorbed exactly 16 KiB, its 16 KiB prefix digest is
    /// captured immediately. If `lane0` has already absorbed more than 16 KiB,
    /// the prefix digest is unavailable unless provided via
    /// [`DualMd5::from_states_with_16k`].
    #[inline]
    pub fn from_states(lane0: Md5State, lane1: Md5State) -> Self {
        let hash_16k = if lane0.total_bytes() == HASH_16K_THRESHOLD {
            Some(lane0.finalize_clone())
        } else {
            None
        };
        Self {
            lane0,
            lane1,
            hash_16k,
        }
    }

    /// Construct a `DualMd5` from two existing `Md5State` instances and an
    /// already-captured 16 KiB prefix digest for lane 0.
    #[inline]
    pub fn from_states_with_16k(
        lane0: Md5State,
        lane1: Md5State,
        hash_16k: Option<Md5Hash>,
    ) -> Self {
        let hash_16k = hash_16k.or_else(|| {
            (lane0.total_bytes() == HASH_16K_THRESHOLD).then(|| lane0.finalize_clone())
        });
        Self {
            lane0,
            lane1,
            hash_16k,
        }
    }

    /// Feed `data` into both lane 0 (file) and lane 1 (current block)
    /// simultaneously, capturing the 16 KiB prefix digest on lane 0 when
    /// lane 0 reaches 16,384 bytes.
    #[inline]
    pub fn update_both(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.hash_16k.is_none() && self.lane0.total_bytes() < HASH_16K_THRESHOLD {
            let remaining = (HASH_16K_THRESHOLD - self.lane0.total_bytes()) as usize;
            if data.len() >= remaining {
                let (head, tail) = data.split_at(remaining);
                Md5State::update_pair(&mut self.lane0, &mut self.lane1, head);
                self.hash_16k = Some(self.lane0.finalize_clone());
                if !tail.is_empty() {
                    Md5State::update_pair(&mut self.lane0, &mut self.lane1, tail);
                }
                return;
            }
        }
        Md5State::update_pair(&mut self.lane0, &mut self.lane1, data);
    }

    /// Feed `data` into lane 0 only (e.g., when lane 1 is not active),
    /// preserving automatic 16 KiB prefix capture.
    #[inline]
    pub fn update_lane0(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.hash_16k.is_none() && self.lane0.total_bytes() < HASH_16K_THRESHOLD {
            let remaining = (HASH_16K_THRESHOLD - self.lane0.total_bytes()) as usize;
            if data.len() >= remaining {
                let (head, tail) = data.split_at(remaining);
                self.lane0.update(head);
                self.hash_16k = Some(self.lane0.finalize_clone());
                if !tail.is_empty() {
                    self.lane0.update(tail);
                }
                return;
            }
        }
        self.lane0.update(data);
    }

    /// Feed `data` into lane 1 only.
    #[inline]
    pub fn update_lane1(&mut self, data: &[u8]) {
        self.lane1.update(data);
    }

    /// Feed `zero_bytes` of zero-padding into lane 1 only, without allocation.
    #[inline]
    pub fn update_lane1_zero_pad(&mut self, zero_bytes: usize) {
        self.lane1.update_zero_pad(zero_bytes);
    }

    /// Finalize lane 1 (current block MD5) and reset lane 1 for the next block,
    /// leaving lane 0 (file MD5) untouched.
    #[inline]
    pub fn finalize_lane1_and_reset(&mut self) -> Md5Hash {
        self.lane1.finalize_and_reset()
    }

    /// Zero-pad lane 1 by `zero_pad` bytes, finalize lane 1, and reset lane 1
    /// for the next block, leaving lane 0 untouched.
    #[inline]
    pub fn finalize_lane1_padded_and_reset(&mut self, zero_pad: usize) -> Md5Hash {
        self.lane1.finalize_padded_and_reset(zero_pad)
    }

    /// Reset lane 1 without finalizing it.
    #[inline]
    pub fn reset_lane1(&mut self) {
        self.lane1.reset();
    }

    /// Borrow lane 0's `Md5State`.
    #[inline]
    pub const fn lane0(&self) -> &Md5State {
        &self.lane0
    }

    /// Borrow lane 1's `Md5State`.
    #[inline]
    pub const fn lane1(&self) -> &Md5State {
        &self.lane1
    }

    /// Captured 16 KiB prefix hash of lane 0, if lane 0 has absorbed at least
    /// 16,384 bytes.
    #[inline]
    pub const fn hash_16k(&self) -> Option<Md5Hash> {
        self.hash_16k
    }

    /// Extract lane 0 as a standalone single-stream `Md5State` (for example,
    /// when falling back from aligned Phase 1 scanning to Phase 2).
    #[inline]
    pub fn into_lane0(self) -> Md5State {
        self.lane0
    }

    /// Extract lane 0 together with any already-captured 16 KiB prefix digest.
    #[inline]
    pub fn into_lane0_with_16k(self) -> (Md5State, Option<Md5Hash>) {
        (self.lane0, self.hash_16k)
    }

    /// Decompose into both underlying `Md5State` instances.
    #[inline]
    pub fn into_states(self) -> (Md5State, Md5State) {
        (self.lane0, self.lane1)
    }

    /// Finalize both lanes and return `(lane0_hash, lane1_hash)`.
    #[inline]
    pub fn finalize(self) -> (Md5Hash, Md5Hash) {
        (self.lane0.finalize(), self.lane1.finalize())
    }

    /// Finalize lane 0 and return `(hash_16k, hash_full, total_bytes)`.
    ///
    /// For inputs shorter than or equal to 16 KiB, `hash_16k` equals `hash_full`.
    ///
    /// # Panics
    /// Panics if lane 0 absorbed more than 16 KiB without a captured 16 KiB
    /// prefix digest (for example, when constructed via `from_states` from a
    /// state already past 16 KiB).
    #[inline]
    pub fn finalize_lane0_with_16k(self) -> (Md5Hash, Md5Hash, u64) {
        let total = self.lane0.total_bytes();
        let hash_full = self.lane0.finalize();
        let hash_16k = match self.hash_16k {
            Some(h) => h,
            None => {
                assert!(
                    total <= HASH_16K_THRESHOLD,
                    "16 KiB prefix digest unavailable for lane0 state constructed past 16 KiB"
                );
                hash_full
            }
        };
        (hash_16k, hash_full, total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use md5::{Digest, Md5};

    fn ref_md5(data: &[u8]) -> Md5Hash {
        Md5Hash::new(Md5::digest(data).into())
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| {
                ((i.wrapping_mul(31))
                    .wrapping_add(i >> 7)
                    .wrapping_add(seed as usize)) as u8
            })
            .collect()
    }

    #[test]
    fn test_md5_state_matches_reference_all_short_lengths() {
        for len in 0..=256 {
            let data = pattern_bytes(len, 0x13);
            let expected = ref_md5(&data);

            // One-shot update
            let mut state = Md5State::new();
            state.update(&data);
            assert_eq!(state.total_bytes(), len as u64);
            assert_eq!(state.finalize(), expected, "one-shot mismatch at len={len}");

            // Incremental odd-sized chunks (7, 13, 31)
            let mut inc = Md5State::new();
            let mut off = 0;
            let steps = [7usize, 13, 31, 1, 64, 55];
            let mut si = 0;
            while off < data.len() {
                let step = steps[si % steps.len()].min(data.len() - off);
                inc.update(&data[off..off + step]);
                off += step;
                si += 1;
            }
            assert_eq!(
                inc.finalize(),
                expected,
                "incremental mismatch at len={len}"
            );
        }
    }

    #[test]
    fn test_md5_state_boundary_lengths_and_zero_pad() {
        for &len in &[0usize, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129] {
            let data = pattern_bytes(len, 0x5a);
            for &pad in &[0usize, 1, 7, 55, 56, 63, 64, 65, 128, 4097, 134_220] {
                let mut padded = data.clone();
                padded.resize(len + pad, 0);
                let expected = ref_md5(&padded);

                let mut state = Md5State::new();
                state.update(&data);
                state.update_zero_pad(pad);
                assert_eq!(state.total_bytes(), (len + pad) as u64);
                assert_eq!(
                    state.finalize(),
                    expected,
                    "zero-pad mismatch for len={len}, pad={pad}"
                );
            }
        }
    }

    #[test]
    fn test_dual_md5_empty_and_short_lengths() {
        for len in 0..=256 {
            let data = pattern_bytes(len, 0x77);
            let expected = ref_md5(&data);

            let mut dual = DualMd5::new();
            dual.update_both(&data);
            let (h0, h1) = dual.finalize();
            assert_eq!(h0, expected, "lane0 mismatch at len={len}");
            assert_eq!(h1, expected, "lane1 mismatch at len={len}");
        }
    }

    #[test]
    fn test_dual_md5_unaligned_slices_with_phase_drift() {
        // Test realistic PAR2 slice sizes (including 134,220 and 134,216 where
        // slice_size % 64 != 0) plus awkward small sizes across multiple blocks.
        for &slice_size in &[
            55usize, 56, 63, 64, 65, 127, 128, 1000, 16_384, 134_216, 134_220,
        ] {
            let num_full_blocks = if slice_size > 16_384 { 6 } else { 12 };
            let tail = (slice_size / 3).min(4099);
            let total_len = slice_size * num_full_blocks + tail;
            let file_data = pattern_bytes(total_len, 0x29);

            let mut dual = DualMd5::new();

            for blk_idx in 0..num_full_blocks {
                let start = blk_idx * slice_size;
                let block = &file_data[start..start + slice_size];

                // Feed in 16 KiB chunks just like verify's L1 loop, plus a small split
                for chunk in block.chunks(16 * 1024) {
                    dual.update_both(chunk);
                }

                let block_hash = dual.finalize_lane1_and_reset();
                assert_eq!(
                    block_hash,
                    ref_md5(block),
                    "block {blk_idx} mismatch for slice_size={slice_size}"
                );
            }

            // Trailing partial block with zero-padding on lane 1 only
            if tail > 0 {
                let partial = &file_data[num_full_blocks * slice_size..];
                for chunk in partial.chunks(16 * 1024) {
                    dual.update_both(chunk);
                }
                let zero_pad = slice_size - partial.len();
                let partial_hash = dual.finalize_lane1_padded_and_reset(zero_pad);

                let mut expected_padded = partial.to_vec();
                expected_padded.resize(slice_size, 0);
                assert_eq!(
                    partial_hash,
                    ref_md5(&expected_padded),
                    "partial block mismatch for slice_size={slice_size}"
                );
            }

            let (hash_16k, hash_full, hashed_len) = dual.finalize_lane0_with_16k();
            assert_eq!(hashed_len, total_len as u64);
            assert_eq!(
                hash_full,
                ref_md5(&file_data),
                "full file MD5 mismatch for slice_size={slice_size}"
            );
            let expected_16k = ref_md5(&file_data[..total_len.min(16 * 1024)]);
            assert_eq!(
                hash_16k, expected_16k,
                "16 KiB MD5 mismatch for slice_size={slice_size}"
            );
        }
    }

    #[test]
    fn test_dual_md5_midstream_extraction_to_single_stream() {
        // Simulate Phase 1 matching 3 blocks of an unaligned slice size, then
        // extracting lane 0 into a standalone Md5State for Phase 2 scanning.
        let slice_size = 134_220usize;
        let file_data = pattern_bytes(slice_size * 5 + 321, 0xa1);

        let mut dual = DualMd5::new();
        for blk_idx in 0..3 {
            let start = blk_idx * slice_size;
            let block = &file_data[start..start + slice_size];
            dual.update_both(block);
            assert_eq!(dual.finalize_lane1_and_reset(), ref_md5(block));
        }

        // Feed one more mismatched block, then extract lane 0 mid-file.
        let mismatch_start = 3 * slice_size;
        let mismatch_end = 4 * slice_size;
        dual.update_both(&file_data[mismatch_start..mismatch_end]);
        let (mut single, captured_16k) = dual.into_lane0_with_16k();

        assert_eq!(
            captured_16k,
            Some(ref_md5(&file_data[..16 * 1024])),
            "16 KiB hash should have been captured before extraction"
        );

        // Continue feeding remaining bytes via single-stream Md5State in irregular chunks.
        for chunk in file_data[mismatch_end..].chunks(777) {
            single.update(chunk);
        }
        assert_eq!(single.total_bytes(), file_data.len() as u64);
        assert_eq!(single.finalize(), ref_md5(&file_data));
    }

    #[test]
    fn test_dual_md5_16k_prefix_capture_edge_cases() {
        for &len in &[0usize, 1, 16_383, 16_384, 16_385, 20_000, 32_768, 50_000] {
            let data = pattern_bytes(len, 0x44);
            let expected_16k = ref_md5(&data[..len.min(16 * 1024)]);
            let expected_full = ref_md5(&data);

            // Feed in chunks that split directly across 16,384 in awkward places.
            for &chunk_size in &[137usize, 5000, 16_384, 65_536] {
                let mut dual = DualMd5::new();
                for chunk in data.chunks(chunk_size) {
                    dual.update_both(chunk);
                }
                let (h16k, hfull, total) = dual.finalize_lane0_with_16k();
                assert_eq!(total, len as u64);
                assert_eq!(
                    h16k, expected_16k,
                    "16k mismatch len={len} chunk={chunk_size}"
                );
                assert_eq!(
                    hfull, expected_full,
                    "full mismatch len={len} chunk={chunk_size}"
                );

                // Also test update_lane0 path
                let mut dual0 = DualMd5::new();
                for chunk in data.chunks(chunk_size) {
                    dual0.update_lane0(chunk);
                }
                let (h16k0, hfull0, total0) = dual0.finalize_lane0_with_16k();
                assert_eq!(total0, len as u64);
                assert_eq!(h16k0, expected_16k);
                assert_eq!(hfull0, expected_full);
            }
        }
    }

    #[test]
    fn test_md5_state_update_pair_all_relative_phases() {
        // Exercise every possible (buf_len0, buf_len1) phase offset pair across
        // small, boundary, and multi-block updates.
        let payload = pattern_bytes(512, 0x99);
        for &pre0 in &[0usize, 1, 12, 31, 55, 63] {
            for &pre1 in &[0usize, 1, 12, 31, 55, 63] {
                let prefix0 = pattern_bytes(pre0, 0x11);
                let prefix1 = pattern_bytes(pre1, 0x22);

                for &body_len in &[0usize, 1, 2, 63, 64, 65, 127, 128, 129, 255, 512] {
                    let body = &payload[..body_len];

                    let mut s0 = Md5State::new();
                    let mut s1 = Md5State::new();
                    s0.update(&prefix0);
                    s1.update(&prefix1);
                    Md5State::update_pair(&mut s0, &mut s1, body);

                    let mut exp0 = prefix0.clone();
                    exp0.extend_from_slice(body);
                    let mut exp1 = prefix1.clone();
                    exp1.extend_from_slice(body);

                    assert_eq!(
                        s0.finalize(),
                        ref_md5(&exp0),
                        "lane0 mismatch pre0={pre0} pre1={pre1} body_len={body_len}"
                    );
                    assert_eq!(
                        s1.finalize(),
                        ref_md5(&exp1),
                        "lane1 mismatch pre0={pre0} pre1={pre1} body_len={body_len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_compress_2x_matches_two_compress_1x() {
        let block0: [u8; 64] = pattern_bytes(64, 0x31).try_into().unwrap();
        let block1: [u8; 64] = pattern_bytes(64, 0x87).try_into().unwrap();

        let mut s0_a = INIT_STATE;
        let mut s1_a = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
        let mut s0_b = s0_a;
        let mut s1_b = s1_a;

        compress_1x(&mut s0_a, &block0);
        compress_1x(&mut s1_a, &block1);
        compress_2x(&mut s0_b, &block0, &mut s1_b, &block1);

        assert_eq!(s0_a, s0_b);
        assert_eq!(s1_a, s1_b);
    }

    #[test]
    fn test_dual_md5_from_states_past_16k_no_underflow() {
        let prefix = pattern_bytes(20_000, 0x55);
        let tail = pattern_bytes(4_096, 0xaa);

        let mut lane0 = Md5State::new();
        lane0.update(&prefix);
        let lane1 = Md5State::new();

        let mut dual = DualMd5::from_states(lane0, lane1);
        dual.update_both(&tail);
        let (h0, h1) = dual.finalize();

        let mut full0 = prefix;
        full0.extend_from_slice(&tail);
        assert_eq!(h0, ref_md5(&full0));
        assert_eq!(h1, ref_md5(&tail));
    }

    #[test]
    fn test_dual_md5_from_states_exact_16k_captures_prefix() {
        let prefix = pattern_bytes(16 * 1024, 0x63);
        let tail = pattern_bytes(1, 0x99);

        let mut lane0 = Md5State::new();
        lane0.update(&prefix);
        let lane1 = Md5State::new();

        let mut dual = DualMd5::from_states(lane0, lane1);
        assert_eq!(dual.hash_16k(), Some(ref_md5(&prefix)));

        dual.update_both(&tail);
        let (h16k, hfull, total) = dual.finalize_lane0_with_16k();

        let mut full = prefix.clone();
        full.extend_from_slice(&tail);
        assert_eq!(total, (16 * 1024 + 1) as u64);
        assert_eq!(h16k, ref_md5(&prefix));
        assert_eq!(hfull, ref_md5(&full));
    }

    #[test]
    fn test_update_pair_distinct_all_phases_and_mismatched_lengths() {
        for phase0 in [0usize, 1, 31, 63] {
            for phase1 in [0usize, 7, 32, 63] {
                for len1_delta in [0usize, 37, 128] {
                    let p0 = pattern_bytes(phase0, 0x11);
                    let p1 = pattern_bytes(phase1, 0x22);
                    let body0 = pattern_bytes(500, 0x33);
                    let body1 = pattern_bytes(500 + len1_delta, 0x44);

                    let mut s0 = Md5State::new();
                    let mut s1 = Md5State::new();
                    s0.update(&p0);
                    s1.update(&p1);
                    Md5State::update_pair_distinct(&mut s0, &body0, &mut s1, &body1);

                    let mut full0 = p0;
                    full0.extend_from_slice(&body0);
                    let mut full1 = p1;
                    full1.extend_from_slice(&body1);

                    assert_eq!(s0.finalize(), ref_md5(&full0));
                    assert_eq!(s1.finalize(), ref_md5(&full1));
                }
            }
        }
    }

    #[test]
    fn test_compress_pair_blocks_matches_single_stream() {
        let blocks0: Vec<[u8; 64]> = (0..5).map(|i| [0x10 + i as u8; 64]).collect();
        let blocks1: Vec<[u8; 64]> = (0..3).map(|i| [0x80 + i as u8; 64]).collect();

        let mut s0_a = INIT_STATE;
        let mut s1_a = INIT_STATE;
        compress_1x_blocks(&mut s0_a, &blocks0);
        compress_1x_blocks(&mut s1_a, &blocks1);

        let mut s0_b = INIT_STATE;
        let mut s1_b = INIT_STATE;
        Md5State::compress_pair_blocks(&mut s0_b, &blocks0, &mut s1_b, &blocks1);

        assert_eq!(s0_a, s0_b);
        assert_eq!(s1_a, s1_b);
    }

    #[test]
    fn test_compress_1x_and_2x_dispatched_match_scalar() {
        let init_a = [0x1234_5678u32, 0x9abc_def0, 0x0fed_cba9, 0x7654_3210];
        let init_b = [0xaaaa_5555u32, 0x0102_0304, 0xfedc_ba98, 0x1357_2468];

        for &blk_count in &[0usize, 1, 2, 7, 64, 257] {
            let blocks0: Vec<[u8; 64]> = (0..blk_count)
                .map(|b| std::array::from_fn(|j| ((b * 29 + j * 13 + 5) & 0xFF) as u8))
                .collect();
            let blocks1: Vec<[u8; 64]> = (0..blk_count)
                .map(|b| std::array::from_fn(|j| ((b * 41 + j * 19 + 97) & 0xFF) as u8))
                .collect();

            let mut s1_scalar = init_a;
            let mut s1_fast = init_a;
            compress_1x_blocks_scalar(&mut s1_scalar, &blocks0);
            compress_1x_blocks(&mut s1_fast, &blocks0);
            assert_eq!(s1_fast, s1_scalar, "1x mismatch at blk_count={blk_count}");

            let mut p0_scalar = init_a;
            let mut p1_scalar = init_b;
            let mut p0_fast = init_a;
            let mut p1_fast = init_b;
            compress_2x_pairs_scalar(&mut p0_scalar, &blocks0, &mut p1_scalar, &blocks1);
            compress_2x_pairs(&mut p0_fast, &blocks0, &mut p1_fast, &blocks1);
            assert_eq!(
                p0_fast, p0_scalar,
                "2x lane0 mismatch blk_count={blk_count}"
            );
            assert_eq!(
                p1_fast, p1_scalar,
                "2x lane1 mismatch blk_count={blk_count}"
            );
        }
    }

    #[test]
    fn test_md5_state_multimegabyte_zero_pad_tail() {
        let data_len = 2 * 1024 * 1024 + 137;
        let pad_len = 512 * 1024 + 41;
        let data = pattern_bytes(data_len, 0x4d);

        let mut st = Md5State::new();
        st.update(&data);
        st.update_zero_pad(pad_len);
        let got = st.finalize_and_reset();

        let mut hasher = Md5::new();
        hasher.update(&data);
        hasher.update(vec![0u8; pad_len]);
        let expected = Md5Hash::new(hasher.finalize().into());

        assert_eq!(got, expected);
        assert_eq!(st.total_bytes(), 0);
        assert_eq!(st.finalize(), Md5Hash::new(Md5::digest([]).into()));
    }
}
