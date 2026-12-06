//! SIMD multi-buffer MD5 hashing for independent equal-length PAR2 blocks.
//!
//! Dispatches at runtime to the widest available SIMD engine:
//! - `x86_64` AVX-512F: 16-way parallel MD5 using `vpternlogd` + `vprold`
//! - `x86_64` AVX2: 8-way parallel MD5
//! - `aarch64` NEON: 8-way (2x4 interleaved) and 4-way parallel MD5
//! - Fallback: 2-way interleaved scalar `md5x2`

use super::md5x2::{compress_1x_blocks, Md5State};
use crate::domain::{Crc32Value, Md5Hash};

const INIT_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

/// Per-stream chunk size when interleaving multi-buffer MD5 with CRC32 so all
/// active streams stay hot in L1/L2 cache across both passes.
const MB_CRC_CHUNK_BLOCKS: usize = 32; // 2 KiB per stream (32 KiB across 16 streams)

/// Optimal SIMD lane width selected on the current CPU.
#[inline]
pub fn active_md5_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return 16;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return 8;
        }
        2
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        8
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    {
        2
    }
}

/// Compress `count` 64-byte blocks across `states.len()` independent MD5 streams.
///
/// Every slice in `blocks` must have length `>= count`.
pub fn compress_many_blocks(states: &mut [[u32; 4]], blocks: &[&[[u8; 64]]], count: usize) {
    assert_eq!(states.len(), blocks.len());
    if count == 0 || states.is_empty() {
        return;
    }
    for b in blocks {
        assert!(b.len() >= count);
    }

    let mut offset = 0usize;
    let total = states.len();

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            while offset + 16 <= total {
                let s_arr: &mut [[u32; 4]; 16] =
                    (&mut states[offset..offset + 16]).try_into().unwrap();
                let b_arr: [&[[u8; 64]]; 16] = blocks[offset..offset + 16].try_into().unwrap();
                unsafe { compress_16x_blocks_avx512(s_arr, b_arr, count) };
                offset += 16;
            }
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            while offset + 8 <= total {
                let s_arr: &mut [[u32; 4]; 8] =
                    (&mut states[offset..offset + 8]).try_into().unwrap();
                let b_arr: [&[[u8; 64]]; 8] = blocks[offset..offset + 8].try_into().unwrap();
                unsafe { compress_8x_blocks_avx2(s_arr, b_arr, count) };
                offset += 8;
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let has_sha3 = std::arch::is_aarch64_feature_detected!("sha3");
        while offset + 8 <= total {
            let s_arr: &mut [[u32; 4]; 8] = (&mut states[offset..offset + 8]).try_into().unwrap();
            let b_arr: [&[[u8; 64]]; 8] = blocks[offset..offset + 8].try_into().unwrap();
            if has_sha3 {
                unsafe { compress_8x_blocks_neon_sha3(s_arr, b_arr, count) };
            } else {
                unsafe { compress_8x_blocks_neon(s_arr, b_arr, count) };
            }
            offset += 8;
        }
        while offset + 4 <= total {
            let s_arr: &mut [[u32; 4]; 4] = (&mut states[offset..offset + 4]).try_into().unwrap();
            let b_arr: [&[[u8; 64]]; 4] = blocks[offset..offset + 4].try_into().unwrap();
            if has_sha3 {
                unsafe { compress_4x_blocks_neon_sha3(s_arr, b_arr, count) };
            } else {
                unsafe { compress_4x_blocks_neon(s_arr, b_arr, count) };
            }
            offset += 4;
        }
    }

    while offset + 2 <= total {
        let (left, right) = states[offset..offset + 2].split_at_mut(1);
        Md5State::compress_pair_blocks(
            &mut left[0],
            &blocks[offset][..count],
            &mut right[0],
            &blocks[offset + 1][..count],
        );
        offset += 2;
    }

    if offset < total {
        compress_1x_blocks(&mut states[offset], &blocks[offset][..count]);
    }
}

/// Update `states` with equal-length byte slices using SIMD multi-buffer MD5.
///
/// Falls back cleanly to pairwise/single updates if `slices` differ in length
/// or `states` have heterogeneous buffered tail lengths.
pub fn update_many_equal_len(states: &mut [Md5State], slices: &[&[u8]]) {
    assert_eq!(states.len(), slices.len());
    let n = states.len();
    if n == 0 {
        return;
    }

    let len = slices[0].len();
    let all_same_len = slices.iter().all(|s| s.len() == len);
    if all_same_len && len == 0 {
        return;
    }

    let buf_len = states[0].buf_len;
    let uniform = all_same_len
        && states.iter().all(|st| st.buf_len == buf_len)
        && n >= 4
        && (buf_len + len) >= 64;

    if !uniform {
        let mut i = 0;
        while i + 2 <= n {
            let (left, right) = states[i..i + 2].split_at_mut(1);
            Md5State::update_pair_distinct(&mut left[0], slices[i], &mut right[0], slices[i + 1]);
            i += 2;
        }
        if i < n {
            states[i].update(slices[i]);
        }
        return;
    }

    // Process up to 16 streams at a time on stack with zero heap allocations.
    let mut base = 0usize;
    while base < n {
        let chunk = (n - base).min(16);
        let st_chunk = &mut states[base..base + chunk];
        let sl_chunk = &slices[base..base + chunk];

        let mut raw_states = [[0u32; 4]; 16];
        for (i, st) in st_chunk.iter_mut().enumerate() {
            st.total_len = st.total_len.wrapping_add(len as u64);
            raw_states[i] = st.state;
        }

        let mut data_off = 0usize;
        if buf_len > 0 {
            let need = 64 - buf_len;
            let mut first_blocks = [[[0u8; 64]; 1]; 16];
            for (i, st) in st_chunk.iter_mut().enumerate() {
                first_blocks[i][0][..buf_len].copy_from_slice(&st.buf[..buf_len]);
                first_blocks[i][0][buf_len..64].copy_from_slice(&sl_chunk[i][..need]);
                st.buf_len = 0;
            }
            let first_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| first_blocks[i].as_slice());
            compress_many_blocks(&mut raw_states[..chunk], &first_refs[..chunk], 1);
            data_off = need;
        }

        let rem_len = len - data_off;
        let full_blocks = rem_len / 64;
        let tail_off = data_off + full_blocks * 64;
        let tail_len = len - tail_off;

        if full_blocks > 0 {
            let block_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| {
                if i < chunk {
                    sl_chunk[i][data_off..tail_off].as_chunks::<64>().0
                } else {
                    &[]
                }
            });
            compress_many_blocks(&mut raw_states[..chunk], &block_refs[..chunk], full_blocks);
        }

        for (i, st) in st_chunk.iter_mut().enumerate() {
            st.state = raw_states[i];
            if tail_len > 0 {
                st.buf[..tail_len].copy_from_slice(&sl_chunk[i][tail_off..]);
                st.buf_len = tail_len;
            }
        }

        base += chunk;
    }
}

/// Compute MD5 digests for `slices` (all of equal length) in SIMD batches with
/// zero heap allocations.
pub fn hash_many_equal_len(slices: &[&[u8]], out: &mut [[u8; 16]]) {
    assert_eq!(slices.len(), out.len());
    let n = slices.len();
    if n == 0 {
        return;
    }

    let len = slices[0].len();
    assert!(
        slices.iter().all(|s| s.len() == len),
        "hash_many_equal_len requires all input slices to have equal length"
    );

    let full_blocks = len / 64;
    let tail_off = full_blocks * 64;
    let tail_len = len - tail_off;
    let bit_len = (len as u64).wrapping_mul(8);
    let bit_len_bytes = bit_len.to_le_bytes();

    let mut base = 0usize;
    while base < n {
        let chunk = (n - base).min(16);
        let sl_chunk = &slices[base..base + chunk];
        let mut raw_states = [INIT_STATE; 16];

        if full_blocks > 0 {
            let block_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| {
                if i < chunk {
                    sl_chunk[i][..tail_off].as_chunks::<64>().0
                } else {
                    &[]
                }
            });
            compress_many_blocks(&mut raw_states[..chunk], &block_refs[..chunk], full_blocks);
        }

        let mut pad = [[[0u8; 64]; 2]; 16];
        let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
        for i in 0..chunk {
            pad[i][0][..tail_len].copy_from_slice(&sl_chunk[i][tail_off..]);
            pad[i][0][tail_len] = 0x80;
            pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
        }
        let pad_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| &pad[i][..pad_blocks]);
        compress_many_blocks(&mut raw_states[..chunk], &pad_refs[..chunk], pad_blocks);

        for i in 0..chunk {
            out[base + i] = state_to_bytes(&raw_states[i]);
        }

        base += chunk;
    }
}

/// Compute `(MD5, CRC32)` for equal-length `slices` using L1-chunked multi-buffer
/// SIMD MD5 paired with `crc32fast`.
pub fn hash_many_equal_len_md5_and_crc(slices: &[&[u8]], out: &mut [(Md5Hash, Crc32Value)]) {
    assert_eq!(slices.len(), out.len());
    let n = slices.len();
    if n == 0 {
        return;
    }

    let len = slices[0].len();
    assert!(
        slices.iter().all(|s| s.len() == len),
        "hash_many_equal_len_md5_and_crc requires all input slices to have equal length"
    );

    let full_blocks = len / 64;
    let tail_off = full_blocks * 64;
    let tail_len = len - tail_off;
    let bit_len = (len as u64).wrapping_mul(8);
    let bit_len_bytes = bit_len.to_le_bytes();

    let mut base = 0usize;
    while base < n {
        let chunk = (n - base).min(16);
        let sl_chunk = &slices[base..base + chunk];
        let mut raw_states = [INIT_STATE; 16];
        let mut crcs: [crc32fast::Hasher; 16] = std::array::from_fn(|_| crc32fast::Hasher::new());

        let mut blk = 0usize;
        while blk < full_blocks {
            let step = (full_blocks - blk).min(MB_CRC_CHUNK_BLOCKS);
            let byte_start = blk * 64;
            let byte_end = (blk + step) * 64;
            let block_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| {
                if i < chunk {
                    sl_chunk[i][byte_start..byte_end].as_chunks::<64>().0
                } else {
                    &[]
                }
            });
            compress_many_blocks(&mut raw_states[..chunk], &block_refs[..chunk], step);
            for i in 0..chunk {
                crcs[i].update(&sl_chunk[i][byte_start..byte_end]);
            }
            blk += step;
        }

        let mut pad = [[[0u8; 64]; 2]; 16];
        let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
        for i in 0..chunk {
            if tail_len > 0 {
                let tail = &sl_chunk[i][tail_off..];
                crcs[i].update(tail);
                pad[i][0][..tail_len].copy_from_slice(tail);
            }
            pad[i][0][tail_len] = 0x80;
            pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
        }
        let pad_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| &pad[i][..pad_blocks]);
        compress_many_blocks(&mut raw_states[..chunk], &pad_refs[..chunk], pad_blocks);

        for i in 0..chunk {
            out[base + i] = (
                Md5Hash::new(state_to_bytes(&raw_states[i])),
                Crc32Value::new(crcs[i].clone().finalize()),
            );
        }

        base += chunk;
    }
}

#[inline(always)]
fn state_to_bytes(state: &[u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&state[0].to_le_bytes());
    out[4..8].copy_from_slice(&state[1].to_le_bytes());
    out[8..12].copy_from_slice(&state[2].to_le_bytes());
    out[12..16].copy_from_slice(&state[3].to_le_bytes());
    out
}

// ============================================================================
// x86_64 AVX-512F 16-way MD5
// ============================================================================

/// Compress `count` 64-byte MD5 blocks across 16 streams using AVX-512F.
///
/// # Safety
/// Requires AVX-512F CPU support. Every slice in `blocks` must contain at least `count` blocks.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[target_feature(enable = "avx512f")]
pub unsafe fn compress_16x_blocks_avx512(
    states: &mut [[u32; 4]; 16],
    blocks: [&[[u8; 64]]; 16],
    count: usize,
) {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load_state_lanes(states: &[[u32; 4]; 16]) -> (__m512i, __m512i, __m512i, __m512i) {
        let mut a = [0i32; 16];
        let mut b = [0i32; 16];
        let mut c = [0i32; 16];
        let mut d = [0i32; 16];
        for i in 0..16 {
            a[i] = states[i][0] as i32;
            b[i] = states[i][1] as i32;
            c[i] = states[i][2] as i32;
            d[i] = states[i][3] as i32;
        }
        (
            _mm512_loadu_si512(a.as_ptr() as *const __m512i),
            _mm512_loadu_si512(b.as_ptr() as *const __m512i),
            _mm512_loadu_si512(c.as_ptr() as *const __m512i),
            _mm512_loadu_si512(d.as_ptr() as *const __m512i),
        )
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn store_state_lanes(
        states: &mut [[u32; 4]; 16],
        va: __m512i,
        vb: __m512i,
        vc: __m512i,
        vd: __m512i,
    ) {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        let mut c = [0u32; 16];
        let mut d = [0u32; 16];
        _mm512_storeu_si512(a.as_mut_ptr() as *mut __m512i, va);
        _mm512_storeu_si512(b.as_mut_ptr() as *mut __m512i, vb);
        _mm512_storeu_si512(c.as_mut_ptr() as *mut __m512i, vc);
        _mm512_storeu_si512(d.as_mut_ptr() as *mut __m512i, vd);
        for i in 0..16 {
            states[i] = [a[i], b[i], c[i], d[i]];
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose_16x16_u32(r: [__m512i; 16]) -> [__m512i; 16] {
        // Stage 1: interleave 32-bit pairs within 128-bit lanes
        let t0 = _mm512_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm512_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm512_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm512_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm512_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm512_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm512_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm512_unpackhi_epi32(r[6], r[7]);
        let t8 = _mm512_unpacklo_epi32(r[8], r[9]);
        let t9 = _mm512_unpackhi_epi32(r[8], r[9]);
        let t10 = _mm512_unpacklo_epi32(r[10], r[11]);
        let t11 = _mm512_unpackhi_epi32(r[10], r[11]);
        let t12 = _mm512_unpacklo_epi32(r[12], r[13]);
        let t13 = _mm512_unpackhi_epi32(r[12], r[13]);
        let t14 = _mm512_unpacklo_epi32(r[14], r[15]);
        let t15 = _mm512_unpackhi_epi32(r[14], r[15]);

        // Stage 2: interleave 64-bit pairs within 128-bit lanes (4-row groups)
        let g = [
            [
                _mm512_unpacklo_epi64(t0, t2),
                _mm512_unpackhi_epi64(t0, t2),
                _mm512_unpacklo_epi64(t1, t3),
                _mm512_unpackhi_epi64(t1, t3),
            ],
            [
                _mm512_unpacklo_epi64(t4, t6),
                _mm512_unpackhi_epi64(t4, t6),
                _mm512_unpacklo_epi64(t5, t7),
                _mm512_unpackhi_epi64(t5, t7),
            ],
            [
                _mm512_unpacklo_epi64(t8, t10),
                _mm512_unpackhi_epi64(t8, t10),
                _mm512_unpacklo_epi64(t9, t11),
                _mm512_unpackhi_epi64(t9, t11),
            ],
            [
                _mm512_unpacklo_epi64(t12, t14),
                _mm512_unpackhi_epi64(t12, t14),
                _mm512_unpacklo_epi64(t13, t15),
                _mm512_unpackhi_epi64(t13, t15),
            ],
        ];

        // Stages 3 & 4: transpose 4x4 grid of 128-bit lanes for each word-mod-4
        let mut w = [_mm512_setzero_si512(); 16];
        for m in 0..4 {
            let p0 = _mm512_shuffle_i32x4::<0x44>(g[0][m], g[1][m]);
            let p1 = _mm512_shuffle_i32x4::<0xEE>(g[0][m], g[1][m]);
            let p2 = _mm512_shuffle_i32x4::<0x44>(g[2][m], g[3][m]);
            let p3 = _mm512_shuffle_i32x4::<0xEE>(g[2][m], g[3][m]);
            w[m] = _mm512_shuffle_i32x4::<0x88>(p0, p2);
            w[m + 4] = _mm512_shuffle_i32x4::<0xDD>(p0, p2);
            w[m + 8] = _mm512_shuffle_i32x4::<0x88>(p1, p3);
            w[m + 12] = _mm512_shuffle_i32x4::<0xDD>(p1, p3);
        }
        w
    }

    macro_rules! step512 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $imm:literal) => {
            let f = _mm512_ternarylogic_epi32::<$imm>($b, $c, $d);
            let wk = _mm512_add_epi32($w, _mm512_set1_epi32($k as i32));
            $a = _mm512_add_epi32($a, wk);
            $a = _mm512_add_epi32($a, f);
            $a = _mm512_rol_epi32::<$s>($a);
            $a = _mm512_add_epi32($a, $b);
        };
    }

    let (mut ha, mut hb, mut hc, mut hd) = load_state_lanes(states);

    for blk_idx in 0..count {
        let rows: [__m512i; 16] = [
            _mm512_loadu_si512(blocks[0].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[1].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[2].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[3].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[4].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[5].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[6].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[7].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[8].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[9].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[10].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[11].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[12].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[13].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[14].get_unchecked(blk_idx).as_ptr() as *const __m512i),
            _mm512_loadu_si512(blocks[15].get_unchecked(blk_idx).as_ptr() as *const __m512i),
        ];
        let w = transpose_16x16_u32(rows);

        let mut a = ha;
        let mut b = hb;
        let mut c = hc;
        let mut d = hd;

        // Round 1: F(b, c, d) = (b & c) | (!b & d) => vpternlogd imm 0xCA
        step512!(a, b, c, d, w[0], 0xd76a_a478u32, 7, 0xCA);
        step512!(d, a, b, c, w[1], 0xe8c7_b756u32, 12, 0xCA);
        step512!(c, d, a, b, w[2], 0x2420_70dbu32, 17, 0xCA);
        step512!(b, c, d, a, w[3], 0xc1bd_ceeeu32, 22, 0xCA);
        step512!(a, b, c, d, w[4], 0xf57c_0fafu32, 7, 0xCA);
        step512!(d, a, b, c, w[5], 0x4787_c62au32, 12, 0xCA);
        step512!(c, d, a, b, w[6], 0xa830_4613u32, 17, 0xCA);
        step512!(b, c, d, a, w[7], 0xfd46_9501u32, 22, 0xCA);
        step512!(a, b, c, d, w[8], 0x6980_98d8u32, 7, 0xCA);
        step512!(d, a, b, c, w[9], 0x8b44_f7afu32, 12, 0xCA);
        step512!(c, d, a, b, w[10], 0xffff_5bb1u32, 17, 0xCA);
        step512!(b, c, d, a, w[11], 0x895c_d7beu32, 22, 0xCA);
        step512!(a, b, c, d, w[12], 0x6b90_1122u32, 7, 0xCA);
        step512!(d, a, b, c, w[13], 0xfd98_7193u32, 12, 0xCA);
        step512!(c, d, a, b, w[14], 0xa679_438eu32, 17, 0xCA);
        step512!(b, c, d, a, w[15], 0x49b4_0821u32, 22, 0xCA);

        // Round 2: G(b, c, d) = (d & b) | (!d & c) => vpternlogd imm 0xE4
        step512!(a, b, c, d, w[1], 0xf61e_2562u32, 5, 0xE4);
        step512!(d, a, b, c, w[6], 0xc040_b340u32, 9, 0xE4);
        step512!(c, d, a, b, w[11], 0x265e_5a51u32, 14, 0xE4);
        step512!(b, c, d, a, w[0], 0xe9b6_c7aau32, 20, 0xE4);
        step512!(a, b, c, d, w[5], 0xd62f_105du32, 5, 0xE4);
        step512!(d, a, b, c, w[10], 0x0244_1453u32, 9, 0xE4);
        step512!(c, d, a, b, w[15], 0xd8a1_e681u32, 14, 0xE4);
        step512!(b, c, d, a, w[4], 0xe7d3_fbc8u32, 20, 0xE4);
        step512!(a, b, c, d, w[9], 0x21e1_cde6u32, 5, 0xE4);
        step512!(d, a, b, c, w[14], 0xc337_07d6u32, 9, 0xE4);
        step512!(c, d, a, b, w[3], 0xf4d5_0d87u32, 14, 0xE4);
        step512!(b, c, d, a, w[8], 0x455a_14edu32, 20, 0xE4);
        step512!(a, b, c, d, w[13], 0xa9e3_e905u32, 5, 0xE4);
        step512!(d, a, b, c, w[2], 0xfcef_a3f8u32, 9, 0xE4);
        step512!(c, d, a, b, w[7], 0x676f_02d9u32, 14, 0xE4);
        step512!(b, c, d, a, w[12], 0x8d2a_4c8au32, 20, 0xE4);

        // Round 3: H(b, c, d) = b ^ c ^ d => vpternlogd imm 0x96
        step512!(a, b, c, d, w[5], 0xfffa_3942u32, 4, 0x96);
        step512!(d, a, b, c, w[8], 0x8771_f681u32, 11, 0x96);
        step512!(c, d, a, b, w[11], 0x6d9d_6122u32, 16, 0x96);
        step512!(b, c, d, a, w[14], 0xfde5_380cu32, 23, 0x96);
        step512!(a, b, c, d, w[1], 0xa4be_ea44u32, 4, 0x96);
        step512!(d, a, b, c, w[4], 0x4bde_cfa9u32, 11, 0x96);
        step512!(c, d, a, b, w[7], 0xf6bb_4b60u32, 16, 0x96);
        step512!(b, c, d, a, w[10], 0xbebf_bc70u32, 23, 0x96);
        step512!(a, b, c, d, w[13], 0x289b_7ec6u32, 4, 0x96);
        step512!(d, a, b, c, w[0], 0xeaa1_27fau32, 11, 0x96);
        step512!(c, d, a, b, w[3], 0xd4ef_3085u32, 16, 0x96);
        step512!(b, c, d, a, w[6], 0x0488_1d05u32, 23, 0x96);
        step512!(a, b, c, d, w[9], 0xd9d4_d039u32, 4, 0x96);
        step512!(d, a, b, c, w[12], 0xe6db_99e5u32, 11, 0x96);
        step512!(c, d, a, b, w[15], 0x1fa2_7cf8u32, 16, 0x96);
        step512!(b, c, d, a, w[2], 0xc4ac_5665u32, 23, 0x96);

        // Round 4: I(b, c, d) = c ^ (b | !d) => vpternlogd imm 0x39
        step512!(a, b, c, d, w[0], 0xf429_2244u32, 6, 0x39);
        step512!(d, a, b, c, w[7], 0x432a_ff97u32, 10, 0x39);
        step512!(c, d, a, b, w[14], 0xab94_23a7u32, 15, 0x39);
        step512!(b, c, d, a, w[5], 0xfc93_a039u32, 21, 0x39);
        step512!(a, b, c, d, w[12], 0x655b_59c3u32, 6, 0x39);
        step512!(d, a, b, c, w[3], 0x8f0c_cc92u32, 10, 0x39);
        step512!(c, d, a, b, w[10], 0xffef_f47du32, 15, 0x39);
        step512!(b, c, d, a, w[1], 0x8584_5dd1u32, 21, 0x39);
        step512!(a, b, c, d, w[8], 0x6fa8_7e4fu32, 6, 0x39);
        step512!(d, a, b, c, w[15], 0xfe2c_e6e0u32, 10, 0x39);
        step512!(c, d, a, b, w[6], 0xa301_4314u32, 15, 0x39);
        step512!(b, c, d, a, w[13], 0x4e08_11a1u32, 21, 0x39);
        step512!(a, b, c, d, w[4], 0xf753_7e82u32, 6, 0x39);
        step512!(d, a, b, c, w[11], 0xbd3a_f235u32, 10, 0x39);
        step512!(c, d, a, b, w[2], 0x2ad7_d2bbu32, 15, 0x39);
        step512!(b, c, d, a, w[9], 0xeb86_d391u32, 21, 0x39);

        ha = _mm512_add_epi32(ha, a);
        hb = _mm512_add_epi32(hb, b);
        hc = _mm512_add_epi32(hc, c);
        hd = _mm512_add_epi32(hd, d);
    }

    store_state_lanes(states, ha, hb, hc, hd);
}

// ============================================================================
// x86_64 AVX2 8-way MD5
// ============================================================================

/// Compress `count` 64-byte MD5 blocks across 8 streams using AVX2.
///
/// # Safety
/// Requires AVX2 CPU support. Every slice in `blocks` must contain at least `count` blocks.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[target_feature(enable = "avx2")]
pub unsafe fn compress_8x_blocks_avx2(
    states: &mut [[u32; 4]; 8],
    blocks: [&[[u8; 64]]; 8],
    count: usize,
) {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_state_lanes(states: &[[u32; 4]; 8]) -> (__m256i, __m256i, __m256i, __m256i) {
        let mut a = [0i32; 8];
        let mut b = [0i32; 8];
        let mut c = [0i32; 8];
        let mut d = [0i32; 8];
        for i in 0..8 {
            a[i] = states[i][0] as i32;
            b[i] = states[i][1] as i32;
            c[i] = states[i][2] as i32;
            d[i] = states[i][3] as i32;
        }
        (
            _mm256_loadu_si256(a.as_ptr() as *const __m256i),
            _mm256_loadu_si256(b.as_ptr() as *const __m256i),
            _mm256_loadu_si256(c.as_ptr() as *const __m256i),
            _mm256_loadu_si256(d.as_ptr() as *const __m256i),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_state_lanes(
        states: &mut [[u32; 4]; 8],
        va: __m256i,
        vb: __m256i,
        vc: __m256i,
        vd: __m256i,
    ) {
        let mut a = [0u32; 8];
        let mut b = [0u32; 8];
        let mut c = [0u32; 8];
        let mut d = [0u32; 8];
        _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, va);
        _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, vb);
        _mm256_storeu_si256(c.as_mut_ptr() as *mut __m256i, vc);
        _mm256_storeu_si256(d.as_mut_ptr() as *mut __m256i, vd);
        for i in 0..8 {
            states[i] = [a[i], b[i], c[i], d[i]];
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_u32(r: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);

        [
            _mm256_permute2x128_si256::<0x20>(u0, u4),
            _mm256_permute2x128_si256::<0x20>(u1, u5),
            _mm256_permute2x128_si256::<0x20>(u2, u6),
            _mm256_permute2x128_si256::<0x20>(u3, u7),
            _mm256_permute2x128_si256::<0x31>(u0, u4),
            _mm256_permute2x128_si256::<0x31>(u1, u5),
            _mm256_permute2x128_si256::<0x31>(u2, u6),
            _mm256_permute2x128_si256::<0x31>(u3, u7),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn rotl256<const S: i32, const RS: i32>(x: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi32::<S>(x), _mm256_srli_epi32::<RS>(x))
    }

    macro_rules! f256 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
            let wk = _mm256_add_epi32($w, _mm256_set1_epi32($k as i32));
            let cd = _mm256_xor_si256($c, $d);
            $a = _mm256_add_epi32($a, wk);
            let f = _mm256_xor_si256($d, _mm256_and_si256($b, cd));
            $a = _mm256_add_epi32($a, f);
            $a = rotl256::<$s, $rs>($a);
            $a = _mm256_add_epi32($a, $b);
        };
    }

    macro_rules! g256 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
            let wk = _mm256_add_epi32($w, _mm256_set1_epi32($k as i32));
            let ndc = _mm256_andnot_si256($d, $c);
            $a = _mm256_add_epi32($a, wk);
            let f = _mm256_or_si256(_mm256_and_si256($b, $d), ndc);
            $a = _mm256_add_epi32($a, f);
            $a = rotl256::<$s, $rs>($a);
            $a = _mm256_add_epi32($a, $b);
        };
    }

    macro_rules! h256 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
            let wk = _mm256_add_epi32($w, _mm256_set1_epi32($k as i32));
            let cd = _mm256_xor_si256($c, $d);
            $a = _mm256_add_epi32($a, wk);
            let f = _mm256_xor_si256($b, cd);
            $a = _mm256_add_epi32($a, f);
            $a = rotl256::<$s, $rs>($a);
            $a = _mm256_add_epi32($a, $b);
        };
    }

    macro_rules! i256 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal, $ones:ident) => {
            let wk = _mm256_add_epi32($w, _mm256_set1_epi32($k as i32));
            let nd = _mm256_xor_si256($d, $ones);
            $a = _mm256_add_epi32($a, wk);
            let f = _mm256_xor_si256($c, _mm256_or_si256($b, nd));
            $a = _mm256_add_epi32($a, f);
            $a = rotl256::<$s, $rs>($a);
            $a = _mm256_add_epi32($a, $b);
        };
    }

    let ones = _mm256_set1_epi32(-1);
    let (mut ha, mut hb, mut hc, mut hd) = load_state_lanes(states);

    for blk_idx in 0..count {
        let lo_rows: [__m256i; 8] = [
            _mm256_loadu_si256(blocks[0].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[1].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[2].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[3].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[4].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[5].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[6].get_unchecked(blk_idx).as_ptr() as *const __m256i),
            _mm256_loadu_si256(blocks[7].get_unchecked(blk_idx).as_ptr() as *const __m256i),
        ];
        let hi_rows: [__m256i; 8] = [
            _mm256_loadu_si256(blocks[0].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[1].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[2].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[3].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[4].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[5].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[6].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(blocks[7].get_unchecked(blk_idx).as_ptr().add(32) as *const __m256i),
        ];
        let w_lo = transpose_8x8_u32(lo_rows);
        let w_hi = transpose_8x8_u32(hi_rows);
        let w = [
            w_lo[0], w_lo[1], w_lo[2], w_lo[3], w_lo[4], w_lo[5], w_lo[6], w_lo[7], w_hi[0],
            w_hi[1], w_hi[2], w_hi[3], w_hi[4], w_hi[5], w_hi[6], w_hi[7],
        ];

        let mut a = ha;
        let mut b = hb;
        let mut c = hc;
        let mut d = hd;

        f256!(a, b, c, d, w[0], 0xd76a_a478u32, 7, 25);
        f256!(d, a, b, c, w[1], 0xe8c7_b756u32, 12, 20);
        f256!(c, d, a, b, w[2], 0x2420_70dbu32, 17, 15);
        f256!(b, c, d, a, w[3], 0xc1bd_ceeeu32, 22, 10);
        f256!(a, b, c, d, w[4], 0xf57c_0fafu32, 7, 25);
        f256!(d, a, b, c, w[5], 0x4787_c62au32, 12, 20);
        f256!(c, d, a, b, w[6], 0xa830_4613u32, 17, 15);
        f256!(b, c, d, a, w[7], 0xfd46_9501u32, 22, 10);
        f256!(a, b, c, d, w[8], 0x6980_98d8u32, 7, 25);
        f256!(d, a, b, c, w[9], 0x8b44_f7afu32, 12, 20);
        f256!(c, d, a, b, w[10], 0xffff_5bb1u32, 17, 15);
        f256!(b, c, d, a, w[11], 0x895c_d7beu32, 22, 10);
        f256!(a, b, c, d, w[12], 0x6b90_1122u32, 7, 25);
        f256!(d, a, b, c, w[13], 0xfd98_7193u32, 12, 20);
        f256!(c, d, a, b, w[14], 0xa679_438eu32, 17, 15);
        f256!(b, c, d, a, w[15], 0x49b4_0821u32, 22, 10);

        g256!(a, b, c, d, w[1], 0xf61e_2562u32, 5, 27);
        g256!(d, a, b, c, w[6], 0xc040_b340u32, 9, 23);
        g256!(c, d, a, b, w[11], 0x265e_5a51u32, 14, 18);
        g256!(b, c, d, a, w[0], 0xe9b6_c7aau32, 20, 12);
        g256!(a, b, c, d, w[5], 0xd62f_105du32, 5, 27);
        g256!(d, a, b, c, w[10], 0x0244_1453u32, 9, 23);
        g256!(c, d, a, b, w[15], 0xd8a1_e681u32, 14, 18);
        g256!(b, c, d, a, w[4], 0xe7d3_fbc8u32, 20, 12);
        g256!(a, b, c, d, w[9], 0x21e1_cde6u32, 5, 27);
        g256!(d, a, b, c, w[14], 0xc337_07d6u32, 9, 23);
        g256!(c, d, a, b, w[3], 0xf4d5_0d87u32, 14, 18);
        g256!(b, c, d, a, w[8], 0x455a_14edu32, 20, 12);
        g256!(a, b, c, d, w[13], 0xa9e3_e905u32, 5, 27);
        g256!(d, a, b, c, w[2], 0xfcef_a3f8u32, 9, 23);
        g256!(c, d, a, b, w[7], 0x676f_02d9u32, 14, 18);
        g256!(b, c, d, a, w[12], 0x8d2a_4c8au32, 20, 12);

        h256!(a, b, c, d, w[5], 0xfffa_3942u32, 4, 28);
        h256!(d, a, b, c, w[8], 0x8771_f681u32, 11, 21);
        h256!(c, d, a, b, w[11], 0x6d9d_6122u32, 16, 16);
        h256!(b, c, d, a, w[14], 0xfde5_380cu32, 23, 9);
        h256!(a, b, c, d, w[1], 0xa4be_ea44u32, 4, 28);
        h256!(d, a, b, c, w[4], 0x4bde_cfa9u32, 11, 21);
        h256!(c, d, a, b, w[7], 0xf6bb_4b60u32, 16, 16);
        h256!(b, c, d, a, w[10], 0xbebf_bc70u32, 23, 9);
        h256!(a, b, c, d, w[13], 0x289b_7ec6u32, 4, 28);
        h256!(d, a, b, c, w[0], 0xeaa1_27fau32, 11, 21);
        h256!(c, d, a, b, w[3], 0xd4ef_3085u32, 16, 16);
        h256!(b, c, d, a, w[6], 0x0488_1d05u32, 23, 9);
        h256!(a, b, c, d, w[9], 0xd9d4_d039u32, 4, 28);
        h256!(d, a, b, c, w[12], 0xe6db_99e5u32, 11, 21);
        h256!(c, d, a, b, w[15], 0x1fa2_7cf8u32, 16, 16);
        h256!(b, c, d, a, w[2], 0xc4ac_5665u32, 23, 9);

        i256!(a, b, c, d, w[0], 0xf429_2244u32, 6, 26, ones);
        i256!(d, a, b, c, w[7], 0x432a_ff97u32, 10, 22, ones);
        i256!(c, d, a, b, w[14], 0xab94_23a7u32, 15, 17, ones);
        i256!(b, c, d, a, w[5], 0xfc93_a039u32, 21, 11, ones);
        i256!(a, b, c, d, w[12], 0x655b_59c3u32, 6, 26, ones);
        i256!(d, a, b, c, w[3], 0x8f0c_cc92u32, 10, 22, ones);
        i256!(c, d, a, b, w[10], 0xffef_f47du32, 15, 17, ones);
        i256!(b, c, d, a, w[1], 0x8584_5dd1u32, 21, 11, ones);
        i256!(a, b, c, d, w[8], 0x6fa8_7e4fu32, 6, 26, ones);
        i256!(d, a, b, c, w[15], 0xfe2c_e6e0u32, 10, 22, ones);
        i256!(c, d, a, b, w[6], 0xa301_4314u32, 15, 17, ones);
        i256!(b, c, d, a, w[13], 0x4e08_11a1u32, 21, 11, ones);
        i256!(a, b, c, d, w[4], 0xf753_7e82u32, 6, 26, ones);
        i256!(d, a, b, c, w[11], 0xbd3a_f235u32, 10, 22, ones);
        i256!(c, d, a, b, w[2], 0x2ad7_d2bbu32, 15, 17, ones);
        i256!(b, c, d, a, w[9], 0xeb86_d391u32, 21, 11, ones);

        ha = _mm256_add_epi32(ha, a);
        hb = _mm256_add_epi32(hb, b);
        hc = _mm256_add_epi32(hc, c);
        hd = _mm256_add_epi32(hd, d);
    }

    store_state_lanes(states, ha, hb, hc, hd);
}

// ============================================================================
// aarch64 NEON 4-way and 2x4 (8-way interleaved) MD5
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn load_state_4(
        states: &[[u32; 4]; 4],
    ) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
        let a = [states[0][0], states[1][0], states[2][0], states[3][0]];
        let b = [states[0][1], states[1][1], states[2][1], states[3][1]];
        let c = [states[0][2], states[1][2], states[2][2], states[3][2]];
        let d = [states[0][3], states[1][3], states[2][3], states[3][3]];
        (
            vld1q_u32(a.as_ptr()),
            vld1q_u32(b.as_ptr()),
            vld1q_u32(c.as_ptr()),
            vld1q_u32(d.as_ptr()),
        )
    }

    #[inline(always)]
    unsafe fn store_state_4(
        states: &mut [[u32; 4]; 4],
        va: uint32x4_t,
        vb: uint32x4_t,
        vc: uint32x4_t,
        vd: uint32x4_t,
    ) {
        let mut a = [0u32; 4];
        let mut b = [0u32; 4];
        let mut c = [0u32; 4];
        let mut d = [0u32; 4];
        vst1q_u32(a.as_mut_ptr(), va);
        vst1q_u32(b.as_mut_ptr(), vb);
        vst1q_u32(c.as_mut_ptr(), vc);
        vst1q_u32(d.as_mut_ptr(), vd);
        for i in 0..4 {
            states[i] = [a[i], b[i], c[i], d[i]];
        }
    }

    #[inline(always)]
    unsafe fn load_transposed_4x16(blocks: [&[[u8; 64]]; 4], blk_idx: usize) -> [uint32x4_t; 16] {
        let p0 = blocks[0].get_unchecked(blk_idx).as_ptr();
        let p1 = blocks[1].get_unchecked(blk_idx).as_ptr();
        let p2 = blocks[2].get_unchecked(blk_idx).as_ptr();
        let p3 = blocks[3].get_unchecked(blk_idx).as_ptr();

        let mut w = [vdupq_n_u32(0); 16];
        for q in 0..4 {
            let off = q * 16;
            let r0 = vreinterpretq_u32_u8(vld1q_u8(p0.add(off)));
            let r1 = vreinterpretq_u32_u8(vld1q_u8(p1.add(off)));
            let r2 = vreinterpretq_u32_u8(vld1q_u8(p2.add(off)));
            let r3 = vreinterpretq_u32_u8(vld1q_u8(p3.add(off)));

            let t0 = vreinterpretq_u64_u32(vtrn1q_u32(r0, r1));
            let t1 = vreinterpretq_u64_u32(vtrn2q_u32(r0, r1));
            let t2 = vreinterpretq_u64_u32(vtrn1q_u32(r2, r3));
            let t3 = vreinterpretq_u64_u32(vtrn2q_u32(r2, r3));

            w[q * 4] = vreinterpretq_u32_u64(vtrn1q_u64(t0, t2));
            w[q * 4 + 1] = vreinterpretq_u32_u64(vtrn1q_u64(t1, t3));
            w[q * 4 + 2] = vreinterpretq_u32_u64(vtrn2q_u64(t0, t2));
            w[q * 4 + 3] = vreinterpretq_u32_u64(vtrn2q_u64(t1, t3));
        }
        w
    }

    #[inline(always)]
    unsafe fn rotl_u32x4<const S: i32, const RS: i32>(x: uint32x4_t) -> uint32x4_t {
        vsriq_n_u32::<RS>(vshlq_n_u32::<S>(x), x)
    }

    macro_rules! define_neon_4x {
        ($fn_name:ident, $h_expr:ident $(, #[$attr:meta])?) => {
            $(#[$attr])?
            pub unsafe fn $fn_name(
                states: &mut [[u32; 4]; 4],
                blocks: [&[[u8; 64]]; 4],
                count: usize,
            ) {
                macro_rules! f4 {
                    ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
                        let wk = vaddq_u32($w, vdupq_n_u32($k));
                        $a = vaddq_u32($a, wk);
                        $a = vaddq_u32($a, vbslq_u32($b, $c, $d));
                        $a = rotl_u32x4::<$s, $rs>($a);
                        $a = vaddq_u32($a, $b);
                    };
                }
                macro_rules! g4 {
                    ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
                        let wk = vaddq_u32($w, vdupq_n_u32($k));
                        $a = vaddq_u32($a, wk);
                        $a = vaddq_u32($a, vbslq_u32($d, $b, $c));
                        $a = rotl_u32x4::<$s, $rs>($a);
                        $a = vaddq_u32($a, $b);
                    };
                }
                macro_rules! h4 {
                    ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
                        let wk = vaddq_u32($w, vdupq_n_u32($k));
                        $a = vaddq_u32($a, wk);
                        $a = vaddq_u32($a, $h_expr($b, $c, $d));
                        $a = rotl_u32x4::<$s, $rs>($a);
                        $a = vaddq_u32($a, $b);
                    };
                }
                macro_rules! i4 {
                    ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $k:expr, $s:literal, $rs:literal) => {
                        let wk = vaddq_u32($w, vdupq_n_u32($k));
                        $a = vaddq_u32($a, wk);
                        $a = vaddq_u32($a, veorq_u32($c, vornq_u32($b, $d)));
                        $a = rotl_u32x4::<$s, $rs>($a);
                        $a = vaddq_u32($a, $b);
                    };
                }

                let (mut ha, mut hb, mut hc, mut hd) = load_state_4(states);
                for blk_idx in 0..count {
                    let w = load_transposed_4x16(blocks, blk_idx);
                    let (mut a, mut b, mut c, mut d) = (ha, hb, hc, hd);

                    f4!(a, b, c, d, w[0], 0xd76a_a478, 7, 25);
                    f4!(d, a, b, c, w[1], 0xe8c7_b756, 12, 20);
                    f4!(c, d, a, b, w[2], 0x2420_70db, 17, 15);
                    f4!(b, c, d, a, w[3], 0xc1bd_ceee, 22, 10);
                    f4!(a, b, c, d, w[4], 0xf57c_0faf, 7, 25);
                    f4!(d, a, b, c, w[5], 0x4787_c62a, 12, 20);
                    f4!(c, d, a, b, w[6], 0xa830_4613, 17, 15);
                    f4!(b, c, d, a, w[7], 0xfd46_9501, 22, 10);
                    f4!(a, b, c, d, w[8], 0x6980_98d8, 7, 25);
                    f4!(d, a, b, c, w[9], 0x8b44_f7af, 12, 20);
                    f4!(c, d, a, b, w[10], 0xffff_5bb1, 17, 15);
                    f4!(b, c, d, a, w[11], 0x895c_d7be, 22, 10);
                    f4!(a, b, c, d, w[12], 0x6b90_1122, 7, 25);
                    f4!(d, a, b, c, w[13], 0xfd98_7193, 12, 20);
                    f4!(c, d, a, b, w[14], 0xa679_438e, 17, 15);
                    f4!(b, c, d, a, w[15], 0x49b4_0821, 22, 10);

                    g4!(a, b, c, d, w[1], 0xf61e_2562, 5, 27);
                    g4!(d, a, b, c, w[6], 0xc040_b340, 9, 23);
                    g4!(c, d, a, b, w[11], 0x265e_5a51, 14, 18);
                    g4!(b, c, d, a, w[0], 0xe9b6_c7aa, 20, 12);
                    g4!(a, b, c, d, w[5], 0xd62f_105d, 5, 27);
                    g4!(d, a, b, c, w[10], 0x0244_1453, 9, 23);
                    g4!(c, d, a, b, w[15], 0xd8a1_e681, 14, 18);
                    g4!(b, c, d, a, w[4], 0xe7d3_fbc8, 20, 12);
                    g4!(a, b, c, d, w[9], 0x21e1_cde6, 5, 27);
                    g4!(d, a, b, c, w[14], 0xc337_07d6, 9, 23);
                    g4!(c, d, a, b, w[3], 0xf4d5_0d87, 14, 18);
                    g4!(b, c, d, a, w[8], 0x455a_14ed, 20, 12);
                    g4!(a, b, c, d, w[13], 0xa9e3_e905, 5, 27);
                    g4!(d, a, b, c, w[2], 0xfcef_a3f8, 9, 23);
                    g4!(c, d, a, b, w[7], 0x676f_02d9, 14, 18);
                    g4!(b, c, d, a, w[12], 0x8d2a_4c8a, 20, 12);

                    h4!(a, b, c, d, w[5], 0xfffa_3942, 4, 28);
                    h4!(d, a, b, c, w[8], 0x8771_f681, 11, 21);
                    h4!(c, d, a, b, w[11], 0x6d9d_6122, 16, 16);
                    h4!(b, c, d, a, w[14], 0xfde5_380c, 23, 9);
                    h4!(a, b, c, d, w[1], 0xa4be_ea44, 4, 28);
                    h4!(d, a, b, c, w[4], 0x4bde_cfa9, 11, 21);
                    h4!(c, d, a, b, w[7], 0xf6bb_4b60, 16, 16);
                    h4!(b, c, d, a, w[10], 0xbebf_bc70, 23, 9);
                    h4!(a, b, c, d, w[13], 0x289b_7ec6, 4, 28);
                    h4!(d, a, b, c, w[0], 0xeaa1_27fa, 11, 21);
                    h4!(c, d, a, b, w[3], 0xd4ef_3085, 16, 16);
                    h4!(b, c, d, a, w[6], 0x0488_1d05, 23, 9);
                    h4!(a, b, c, d, w[9], 0xd9d4_d039, 4, 28);
                    h4!(d, a, b, c, w[12], 0xe6db_99e5, 11, 21);
                    h4!(c, d, a, b, w[15], 0x1fa2_7cf8, 16, 16);
                    h4!(b, c, d, a, w[2], 0xc4ac_5665, 23, 9);

                    i4!(a, b, c, d, w[0], 0xf429_2244, 6, 26);
                    i4!(d, a, b, c, w[7], 0x432a_ff97, 10, 22);
                    i4!(c, d, a, b, w[14], 0xab94_23a7, 15, 17);
                    i4!(b, c, d, a, w[5], 0xfc93_a039, 21, 11);
                    i4!(a, b, c, d, w[12], 0x655b_59c3, 6, 26);
                    i4!(d, a, b, c, w[3], 0x8f0c_cc92, 10, 22);
                    i4!(c, d, a, b, w[10], 0xffef_f47d, 15, 17);
                    i4!(b, c, d, a, w[1], 0x8584_5dd1, 21, 11);
                    i4!(a, b, c, d, w[8], 0x6fa8_7e4f, 6, 26);
                    i4!(d, a, b, c, w[15], 0xfe2c_e6e0, 10, 22);
                    i4!(c, d, a, b, w[6], 0xa301_4314, 15, 17);
                    i4!(b, c, d, a, w[13], 0x4e08_11a1, 21, 11);
                    i4!(a, b, c, d, w[4], 0xf753_7e82, 6, 26);
                    i4!(d, a, b, c, w[11], 0xbd3a_f235, 10, 22);
                    i4!(c, d, a, b, w[2], 0x2ad7_d2bb, 15, 17);
                    i4!(b, c, d, a, w[9], 0xeb86_d391, 21, 11);

                    ha = vaddq_u32(ha, a);
                    hb = vaddq_u32(hb, b);
                    hc = vaddq_u32(hc, c);
                    hd = vaddq_u32(hd, d);
                }
                store_state_4(states, ha, hb, hc, hd);
            }
        };
    }

    macro_rules! define_neon_8x {
        ($fn_name:ident, $h_expr:ident $(, #[$attr:meta])?) => {
            $(#[$attr])?
            pub unsafe fn $fn_name(
                states: &mut [[u32; 4]; 8],
                blocks: [&[[u8; 64]]; 8],
                count: usize,
            ) {
                macro_rules! f8 {
                    ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $w0:expr, $w1:expr, $k:expr, $s:literal, $rs:literal) => {
                        let kv = vdupq_n_u32($k);
                        $a0 = vaddq_u32($a0, vaddq_u32($w0, kv));
                        $a1 = vaddq_u32($a1, vaddq_u32($w1, kv));
                        $a0 = vaddq_u32($a0, vbslq_u32($b0, $c0, $d0));
                        $a1 = vaddq_u32($a1, vbslq_u32($b1, $c1, $d1));
                        $a0 = rotl_u32x4::<$s, $rs>($a0);
                        $a1 = rotl_u32x4::<$s, $rs>($a1);
                        $a0 = vaddq_u32($a0, $b0);
                        $a1 = vaddq_u32($a1, $b1);
                    };
                }
                macro_rules! g8 {
                    ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $w0:expr, $w1:expr, $k:expr, $s:literal, $rs:literal) => {
                        let kv = vdupq_n_u32($k);
                        $a0 = vaddq_u32($a0, vaddq_u32($w0, kv));
                        $a1 = vaddq_u32($a1, vaddq_u32($w1, kv));
                        $a0 = vaddq_u32($a0, vbslq_u32($d0, $b0, $c0));
                        $a1 = vaddq_u32($a1, vbslq_u32($d1, $b1, $c1));
                        $a0 = rotl_u32x4::<$s, $rs>($a0);
                        $a1 = rotl_u32x4::<$s, $rs>($a1);
                        $a0 = vaddq_u32($a0, $b0);
                        $a1 = vaddq_u32($a1, $b1);
                    };
                }
                macro_rules! h8 {
                    ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $w0:expr, $w1:expr, $k:expr, $s:literal, $rs:literal) => {
                        let kv = vdupq_n_u32($k);
                        $a0 = vaddq_u32($a0, vaddq_u32($w0, kv));
                        $a1 = vaddq_u32($a1, vaddq_u32($w1, kv));
                        $a0 = vaddq_u32($a0, $h_expr($b0, $c0, $d0));
                        $a1 = vaddq_u32($a1, $h_expr($b1, $c1, $d1));
                        $a0 = rotl_u32x4::<$s, $rs>($a0);
                        $a1 = rotl_u32x4::<$s, $rs>($a1);
                        $a0 = vaddq_u32($a0, $b0);
                        $a1 = vaddq_u32($a1, $b1);
                    };
                }
                macro_rules! i8 {
                    ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $w0:expr, $w1:expr, $k:expr, $s:literal, $rs:literal) => {
                        let kv = vdupq_n_u32($k);
                        $a0 = vaddq_u32($a0, vaddq_u32($w0, kv));
                        $a1 = vaddq_u32($a1, vaddq_u32($w1, kv));
                        $a0 = vaddq_u32($a0, veorq_u32($c0, vornq_u32($b0, $d0)));
                        $a1 = vaddq_u32($a1, veorq_u32($c1, vornq_u32($b1, $d1)));
                        $a0 = rotl_u32x4::<$s, $rs>($a0);
                        $a1 = rotl_u32x4::<$s, $rs>($a1);
                        $a0 = vaddq_u32($a0, $b0);
                        $a1 = vaddq_u32($a1, $b1);
                    };
                }

                let (s0, s1) = states.split_at_mut(4);
                let s0: &mut [[u32; 4]; 4] = s0.try_into().unwrap();
                let s1: &mut [[u32; 4]; 4] = s1.try_into().unwrap();
                let b0: [&[[u8; 64]]; 4] = [blocks[0], blocks[1], blocks[2], blocks[3]];
                let b1: [&[[u8; 64]]; 4] = [blocks[4], blocks[5], blocks[6], blocks[7]];

                let (mut ha0, mut hb0, mut hc0, mut hd0) = load_state_4(s0);
                let (mut ha1, mut hb1, mut hc1, mut hd1) = load_state_4(s1);

                for blk_idx in 0..count {
                    let w0 = load_transposed_4x16(b0, blk_idx);
                    let w1 = load_transposed_4x16(b1, blk_idx);
                    let (mut a0, mut b0v, mut c0, mut d0) = (ha0, hb0, hc0, hd0);
                    let (mut a1, mut b1v, mut c1, mut d1) = (ha1, hb1, hc1, hd1);

                    f8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[0], w1[0], 0xd76a_a478, 7, 25);
                    f8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[1], w1[1], 0xe8c7_b756, 12, 20);
                    f8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[2], w1[2], 0x2420_70db, 17, 15);
                    f8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[3], w1[3], 0xc1bd_ceee, 22, 10);
                    f8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[4], w1[4], 0xf57c_0faf, 7, 25);
                    f8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[5], w1[5], 0x4787_c62a, 12, 20);
                    f8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[6], w1[6], 0xa830_4613, 17, 15);
                    f8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[7], w1[7], 0xfd46_9501, 22, 10);
                    f8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[8], w1[8], 0x6980_98d8, 7, 25);
                    f8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[9], w1[9], 0x8b44_f7af, 12, 20);
                    f8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[10], w1[10], 0xffff_5bb1, 17, 15);
                    f8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[11], w1[11], 0x895c_d7be, 22, 10);
                    f8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[12], w1[12], 0x6b90_1122, 7, 25);
                    f8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[13], w1[13], 0xfd98_7193, 12, 20);
                    f8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[14], w1[14], 0xa679_438e, 17, 15);
                    f8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[15], w1[15], 0x49b4_0821, 22, 10);

                    g8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[1], w1[1], 0xf61e_2562, 5, 27);
                    g8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[6], w1[6], 0xc040_b340, 9, 23);
                    g8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[11], w1[11], 0x265e_5a51, 14, 18);
                    g8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[0], w1[0], 0xe9b6_c7aa, 20, 12);
                    g8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[5], w1[5], 0xd62f_105d, 5, 27);
                    g8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[10], w1[10], 0x0244_1453, 9, 23);
                    g8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[15], w1[15], 0xd8a1_e681, 14, 18);
                    g8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[4], w1[4], 0xe7d3_fbc8, 20, 12);
                    g8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[9], w1[9], 0x21e1_cde6, 5, 27);
                    g8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[14], w1[14], 0xc337_07d6, 9, 23);
                    g8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[3], w1[3], 0xf4d5_0d87, 14, 18);
                    g8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[8], w1[8], 0x455a_14ed, 20, 12);
                    g8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[13], w1[13], 0xa9e3_e905, 5, 27);
                    g8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[2], w1[2], 0xfcef_a3f8, 9, 23);
                    g8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[7], w1[7], 0x676f_02d9, 14, 18);
                    g8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[12], w1[12], 0x8d2a_4c8a, 20, 12);

                    h8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[5], w1[5], 0xfffa_3942, 4, 28);
                    h8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[8], w1[8], 0x8771_f681, 11, 21);
                    h8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[11], w1[11], 0x6d9d_6122, 16, 16);
                    h8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[14], w1[14], 0xfde5_380c, 23, 9);
                    h8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[1], w1[1], 0xa4be_ea44, 4, 28);
                    h8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[4], w1[4], 0x4bde_cfa9, 11, 21);
                    h8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[7], w1[7], 0xf6bb_4b60, 16, 16);
                    h8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[10], w1[10], 0xbebf_bc70, 23, 9);
                    h8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[13], w1[13], 0x289b_7ec6, 4, 28);
                    h8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[0], w1[0], 0xeaa1_27fa, 11, 21);
                    h8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[3], w1[3], 0xd4ef_3085, 16, 16);
                    h8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[6], w1[6], 0x0488_1d05, 23, 9);
                    h8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[9], w1[9], 0xd9d4_d039, 4, 28);
                    h8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[12], w1[12], 0xe6db_99e5, 11, 21);
                    h8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[15], w1[15], 0x1fa2_7cf8, 16, 16);
                    h8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[2], w1[2], 0xc4ac_5665, 23, 9);

                    i8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[0], w1[0], 0xf429_2244, 6, 26);
                    i8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[7], w1[7], 0x432a_ff97, 10, 22);
                    i8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[14], w1[14], 0xab94_23a7, 15, 17);
                    i8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[5], w1[5], 0xfc93_a039, 21, 11);
                    i8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[12], w1[12], 0x655b_59c3, 6, 26);
                    i8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[3], w1[3], 0x8f0c_cc92, 10, 22);
                    i8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[10], w1[10], 0xffef_f47d, 15, 17);
                    i8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[1], w1[1], 0x8584_5dd1, 21, 11);
                    i8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[8], w1[8], 0x6fa8_7e4f, 6, 26);
                    i8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[15], w1[15], 0xfe2c_e6e0, 10, 22);
                    i8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[6], w1[6], 0xa301_4314, 15, 17);
                    i8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[13], w1[13], 0x4e08_11a1, 21, 11);
                    i8!(a0, b0v, c0, d0, a1, b1v, c1, d1, w0[4], w1[4], 0xf753_7e82, 6, 26);
                    i8!(d0, a0, b0v, c0, d1, a1, b1v, c1, w0[11], w1[11], 0xbd3a_f235, 10, 22);
                    i8!(c0, d0, a0, b0v, c1, d1, a1, b1v, w0[2], w1[2], 0x2ad7_d2bb, 15, 17);
                    i8!(b0v, c0, d0, a0, b1v, c1, d1, a1, w0[9], w1[9], 0xeb86_d391, 21, 11);

                    ha0 = vaddq_u32(ha0, a0);
                    hb0 = vaddq_u32(hb0, b0v);
                    hc0 = vaddq_u32(hc0, c0);
                    hd0 = vaddq_u32(hd0, d0);
                    ha1 = vaddq_u32(ha1, a1);
                    hb1 = vaddq_u32(hb1, b1v);
                    hc1 = vaddq_u32(hc1, c1);
                    hd1 = vaddq_u32(hd1, d1);
                }

                store_state_4(s0, ha0, hb0, hc0, hd0);
                store_state_4(s1, ha1, hb1, hc1, hd1);
            }
        };
    }

    #[inline(always)]
    unsafe fn h_neon(b: uint32x4_t, c: uint32x4_t, d: uint32x4_t) -> uint32x4_t {
        veorq_u32(b, veorq_u32(c, d))
    }

    #[inline]
    #[target_feature(enable = "sha3")]
    unsafe fn h_neon_sha3(b: uint32x4_t, c: uint32x4_t, d: uint32x4_t) -> uint32x4_t {
        veor3q_u32(b, c, d)
    }

    define_neon_4x!(compress_4x_blocks_neon, h_neon);
    define_neon_4x!(compress_4x_blocks_neon_sha3, h_neon_sha3, #[target_feature(enable = "sha3")]);
    define_neon_8x!(compress_8x_blocks_neon, h_neon);
    define_neon_8x!(compress_8x_blocks_neon_sha3, h_neon_sha3, #[target_feature(enable = "sha3")]);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon::{
    compress_4x_blocks_neon, compress_4x_blocks_neon_sha3, compress_8x_blocks_neon,
    compress_8x_blocks_neon_sha3,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checksum::{compute_crc32, compute_md5, compute_md5_bytes};

    fn sample_payload(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| {
                ((i.wrapping_mul(37)
                    .wrapping_add(seed.wrapping_mul(73))
                    .wrapping_add(19))
                    & 0xFF) as u8
            })
            .collect()
    }

    #[test]
    fn hash_many_equal_len_matches_reference_across_counts_and_lengths() {
        for &count in &[1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 33] {
            for &len in &[0usize, 1, 55, 56, 57, 63, 64, 65, 127, 128, 129, 4096, 5000] {
                let bufs: Vec<Vec<u8>> = (0..count).map(|s| sample_payload(len, s + 1)).collect();
                let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                let mut got = vec![[0u8; 16]; count];
                hash_many_equal_len(&refs, &mut got);
                for (i, b) in bufs.iter().enumerate() {
                    assert_eq!(
                        got[i],
                        compute_md5_bytes(b),
                        "hash_many mismatch count={count} len={len} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn hash_many_equal_len_md5_and_crc_matches_reference() {
        for &count in &[1usize, 4, 8, 16, 19] {
            for &len in &[0usize, 55, 56, 64, 129, 4096, 16_384, 20_000] {
                let bufs: Vec<Vec<u8>> = (0..count).map(|s| sample_payload(len, s + 11)).collect();
                let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                let mut got = vec![(Md5Hash::new([0u8; 16]), Crc32Value::new(0)); count];
                hash_many_equal_len_md5_and_crc(&refs, &mut got);
                for (i, b) in bufs.iter().enumerate() {
                    assert_eq!(
                        got[i].0,
                        compute_md5(b),
                        "md5 mismatch count={count} len={len} idx={i}"
                    );
                    assert_eq!(
                        got[i].1,
                        compute_crc32(b),
                        "crc mismatch count={count} len={len} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn update_many_equal_len_streaming_matches_reference() {
        for &count in &[1usize, 4, 8, 16, 21] {
            let total_len = 5000usize;
            let bufs: Vec<Vec<u8>> = (0..count)
                .map(|s| sample_payload(total_len, s + 3))
                .collect();
            let mut states = vec![Md5State::new(); count];

            let mut off = 0usize;
            for &step in &[17usize, 47, 1, 64, 191, 1024, 3656] {
                let end = (off + step).min(total_len);
                let chunk_refs: Vec<&[u8]> = bufs.iter().map(|b| &b[off..end]).collect();
                update_many_equal_len(&mut states, &chunk_refs);
                off = end;
            }
            assert_eq!(off, total_len);

            for (i, st) in states.into_iter().enumerate() {
                assert_eq!(
                    st.finalize_bytes(),
                    compute_md5_bytes(&bufs[i]),
                    "streaming mismatch count={count} idx={i}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_avx2_and_avx512_kernels_match_scalar() {
        let blocks_owned: Vec<Vec<[u8; 64]>> = (0..16)
            .map(|lane| {
                (0..5)
                    .map(|blk| {
                        std::array::from_fn(|j| ((lane * 17 + blk * 53 + j * 13 + 7) & 0xFF) as u8)
                    })
                    .collect()
            })
            .collect();

        let mut expected = [INIT_STATE; 16];
        for i in 0..16 {
            compress_1x_blocks(&mut expected[i], &blocks_owned[i]);
        }

        if std::arch::is_x86_feature_detected!("avx2") {
            let mut got8 = [INIT_STATE; 8];
            let refs8: [&[[u8; 64]]; 8] = std::array::from_fn(|i| blocks_owned[i].as_slice());
            unsafe { compress_8x_blocks_avx2(&mut got8, refs8, 5) };
            assert_eq!(got8, expected[..8]);
        }

        if std::arch::is_x86_feature_detected!("avx512f") {
            let mut got16 = [INIT_STATE; 16];
            let refs16: [&[[u8; 64]]; 16] = std::array::from_fn(|i| blocks_owned[i].as_slice());
            unsafe { compress_16x_blocks_avx512(&mut got16, refs16, 5) };
            assert_eq!(got16, expected);
        }
    }

    #[test]
    fn update_many_equal_len_handles_leading_empty_slice_with_non_empty_peers() {
        let mut states = [Md5State::new(), Md5State::new(), Md5State::new()];
        let slices: [&[u8]; 3] = [&[], b"hello world", b"par2rs multi-buffer"];
        update_many_equal_len(&mut states, &slices);
        for (st, &sl) in states.into_iter().zip(slices.iter()) {
            assert_eq!(st.finalize_bytes(), compute_md5_bytes(sl));
        }
    }
}
