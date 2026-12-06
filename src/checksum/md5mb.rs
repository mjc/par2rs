//! SIMD multi-buffer MD5 hashing for independent equal-length PAR2 blocks.
//!
//! Dispatches at runtime to the widest available SIMD engine:
//! - `x86_64` AVX-512F: 32-way (2x16 interleaved) & 16-way parallel MD5 using `vpternlogd` + `vprold`
//! - `x86_64` AVX-512VL: 8-way (`__m256i`) & 4-way (`__m128i`) parallel MD5
//! - `x86_64` AVX2: 8-way parallel MD5
//! - `aarch64` NEON: 8-way (2x4 interleaved) and 4-way parallel MD5
//! - Fallback: 2-way paired & 1-way `md5x2` assembly kernels

#[cfg(target_arch = "x86_64")]
use super::md5_asm::avx512vl_supported;
use super::md5x2::{compress_1x_blocks, Md5State};
use super::{compute_md5_bytes, compute_md5_crc32_simultaneous};
use crate::domain::{Crc32Value, Md5Hash};

const INIT_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

/// Per-stream chunk size when interleaving multi-buffer MD5 with CRC32 so all
/// active streams stay within L1D cache across both passes (1 KiB/stream = 16 KiB
/// for 16 streams, 8 KiB for 8 streams).
const MB_CRC_CHUNK_BLOCKS: usize = 16;

/// Pairwise MD5+CRC32 L1 chunk size when hashing 2-stream remainders.
const PAIR_CRC_CHUNK_BYTES: usize = 8 * 1024;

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
            while offset + 32 <= total {
                let s_arr: &mut [[u32; 4]; 32] =
                    (&mut states[offset..offset + 32]).try_into().unwrap();
                let b_arr: [&[[u8; 64]]; 32] = blocks[offset..offset + 32].try_into().unwrap();
                unsafe { compress_32x_blocks_avx512(s_arr, b_arr, count) };
                offset += 32;
            }
            while offset + 16 <= total {
                let s_arr: &mut [[u32; 4]; 16] =
                    (&mut states[offset..offset + 16]).try_into().unwrap();
                let b_arr: [&[[u8; 64]]; 16] = blocks[offset..offset + 16].try_into().unwrap();
                unsafe { compress_16x_blocks_avx512(s_arr, b_arr, count) };
                offset += 16;
            }
            if avx512vl_supported() {
                while offset + 8 <= total {
                    let s_arr: &mut [[u32; 4]; 8] =
                        (&mut states[offset..offset + 8]).try_into().unwrap();
                    let b_arr: [&[[u8; 64]]; 8] = blocks[offset..offset + 8].try_into().unwrap();
                    unsafe { compress_8x_blocks_avx512vl(s_arr, b_arr, count) };
                    offset += 8;
                }
                while offset + 4 <= total {
                    let s_arr: &mut [[u32; 4]; 4] =
                        (&mut states[offset..offset + 4]).try_into().unwrap();
                    let b_arr: [&[[u8; 64]]; 4] = blocks[offset..offset + 4].try_into().unwrap();
                    unsafe { compress_4x_blocks_avx512vl(s_arr, b_arr, count) };
                    offset += 4;
                }
            }
        }
        if offset + 8 <= total && std::arch::is_x86_feature_detected!("avx2") {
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

/// Generates register-resident `hash_batch`, `hash_batch_and_crc`, and `update_batch`
/// drivers for a fixed SIMD lane width on `x86_64`, keeping accumulators in vector
/// registers across every L1 chunk and final padding block.
#[cfg(target_arch = "x86_64")]
macro_rules! define_x86_batch_drivers {
    (
        $mod_name:ident,
        $feat:literal,
        $lanes:literal,
        $chunk_blocks:expr,
        $init:path,
        $load:path,
        $store:path,
        $compress:path,
        $write_digests:path,
        $write_digests_crc:path
    ) => {
        mod $mod_name {
            #[allow(unused_imports)]
            use super::*;

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn hash_batch(
                slices: &[&[u8]],
                out: &mut [[u8; 16]],
                full_blocks: usize,
                tail_off: usize,
                tail_len: usize,
                bit_len_bytes: [u8; 8],
            ) {
                let active = slices.len();
                debug_assert!(active > 0 && active <= $lanes);
                let (mut ha, mut hb, mut hc, mut hd) = $init();
                if full_blocks > 0 {
                    let ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                        if i < active {
                            slices[i].as_ptr()
                        } else {
                            slices[0].as_ptr()
                        }
                    });
                    $compress(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, full_blocks);
                }

                let mut pad = [[[0u8; 64]; 2]; $lanes];
                let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
                for i in 0..active {
                    if tail_len > 0 {
                        pad[i][0][..tail_len].copy_from_slice(&slices[i][tail_off..]);
                    }
                    pad[i][0][tail_len] = 0x80;
                    pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
                }
                let pad_ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                    if i < active {
                        pad[i].as_ptr() as *const u8
                    } else {
                        pad[0].as_ptr() as *const u8
                    }
                });
                $compress(&mut ha, &mut hb, &mut hc, &mut hd, pad_ptrs, pad_blocks);
                $write_digests(out, active, ha, hb, hc, hd);
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn hash_batch_and_crc(
                slices: &[&[u8]],
                out: &mut [(Md5Hash, Crc32Value)],
                full_blocks: usize,
                tail_off: usize,
                tail_len: usize,
                bit_len_bytes: [u8; 8],
            ) {
                let active = slices.len();
                debug_assert!(active > 0 && active <= $lanes);
                let template_crc = crc32fast::Hasher::new();
                let mut crcs: [crc32fast::Hasher; $lanes] =
                    std::array::from_fn(|_| template_crc.clone());
                let ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                    if i < active {
                        slices[i].as_ptr()
                    } else {
                        slices[0].as_ptr()
                    }
                });

                let (mut ha, mut hb, mut hc, mut hd) = $init();
                let mut blk = 0usize;
                while blk < full_blocks {
                    let step = (full_blocks - blk).min($chunk_blocks);
                    let byte_start = blk * 64;
                    let byte_end = (blk + step) * 64;
                    let step_ptrs: [*const u8; $lanes] =
                        std::array::from_fn(|i| ptrs[i].add(byte_start));
                    $compress(&mut ha, &mut hb, &mut hc, &mut hd, step_ptrs, step);
                    for i in 0..active {
                        crcs[i].update(&slices[i][byte_start..byte_end]);
                    }
                    blk += step;
                }

                let mut pad = [[[0u8; 64]; 2]; $lanes];
                let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
                for i in 0..active {
                    if tail_len > 0 {
                        let tail = &slices[i][tail_off..];
                        crcs[i].update(tail);
                        pad[i][0][..tail_len].copy_from_slice(tail);
                    }
                    pad[i][0][tail_len] = 0x80;
                    pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
                }
                let pad_ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                    if i < active {
                        pad[i].as_ptr() as *const u8
                    } else {
                        pad[0].as_ptr() as *const u8
                    }
                });
                $compress(&mut ha, &mut hb, &mut hc, &mut hd, pad_ptrs, pad_blocks);
                $write_digests_crc(out, active, ha, hb, hc, hd, crcs);
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn update_batch(
                states: &mut [Md5State],
                slices: &[&[u8]],
                buf_len: usize,
                len: usize,
            ) {
                let active = states.len();
                debug_assert_eq!(active, slices.len());
                debug_assert!(active > 0 && active <= $lanes);

                let mut raw_states = [INIT_STATE; $lanes];
                for (i, st) in states.iter_mut().enumerate() {
                    st.total_len = st.total_len.wrapping_add(len as u64);
                    raw_states[i] = st.state;
                }

                let (mut ha, mut hb, mut hc, mut hd) = $load(&raw_states);
                let mut data_off = 0usize;
                if buf_len > 0 {
                    let need = 64 - buf_len;
                    let mut first_blocks = [[0u8; 64]; $lanes];
                    for (i, st) in states.iter_mut().enumerate() {
                        first_blocks[i][..buf_len].copy_from_slice(&st.buf[..buf_len]);
                        first_blocks[i][buf_len..64].copy_from_slice(&slices[i][..need]);
                        st.buf_len = 0;
                    }
                    let first_ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                        if i < active {
                            first_blocks[i].as_ptr()
                        } else {
                            first_blocks[0].as_ptr()
                        }
                    });
                    $compress(&mut ha, &mut hb, &mut hc, &mut hd, first_ptrs, 1);
                    data_off = need;
                }

                let rem_len = len - data_off;
                let full_blocks = rem_len / 64;
                let tail_off = data_off + full_blocks * 64;
                let tail_len = len - tail_off;

                if full_blocks > 0 {
                    let ptrs: [*const u8; $lanes] = std::array::from_fn(|i| {
                        if i < active {
                            slices[i][data_off..].as_ptr()
                        } else {
                            slices[0][data_off..].as_ptr()
                        }
                    });
                    $compress(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, full_blocks);
                }

                $store(&mut raw_states, ha, hb, hc, hd);
                for (i, st) in states.iter_mut().enumerate() {
                    st.state = raw_states[i];
                    if tail_len > 0 {
                        st.buf[..tail_len].copy_from_slice(&slices[i][tail_off..]);
                        st.buf_len = tail_len;
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_x86_batch_drivers!(
    batch_avx512f_16,
    "avx512f",
    16,
    MB_CRC_CHUNK_BLOCKS,
    x86_avx512::init_states_16,
    x86_avx512::load_state_16,
    x86_avx512::store_state_16,
    x86_avx512::compress_ptrs_16,
    x86_avx512::write_digests_16,
    x86_avx512::write_digests_and_crc_16
);

#[cfg(target_arch = "x86_64")]
define_x86_batch_drivers!(
    batch_avx512vl_8,
    "avx512f,avx512vl",
    8,
    MB_CRC_CHUNK_BLOCKS * 2,
    x86_avx512::init_states_8,
    x86_avx512::load_state_8,
    x86_avx512::store_state_8,
    x86_avx512::compress_ptrs_8_vl,
    x86_avx512::write_digests_8,
    x86_avx512::write_digests_and_crc_8
);

#[cfg(target_arch = "x86_64")]
define_x86_batch_drivers!(
    batch_avx512vl_4,
    "avx512f,avx512vl",
    4,
    MB_CRC_CHUNK_BLOCKS * 2,
    x86_avx512::init_states_4_vl,
    x86_avx512::load_state_4_vl,
    x86_avx512::store_state_4_vl,
    x86_avx512::compress_ptrs_4_vl,
    x86_avx512::write_digests_4_vl,
    x86_avx512::write_digests_and_crc_4_vl
);

#[cfg(target_arch = "x86_64")]
define_x86_batch_drivers!(
    batch_avx2_8,
    "avx2",
    8,
    MB_CRC_CHUNK_BLOCKS * 2,
    x86_avx2::init_states,
    x86_avx2::load_state_lanes,
    x86_avx2::store_state_lanes,
    x86_avx2::compress_ptrs,
    x86_avx2::write_digests,
    x86_avx2::write_digests_and_crc
);

#[cfg(target_arch = "x86_64")]
mod batch_avx512f_32 {
    use super::x86_avx512::{
        compress_ptrs_32, init_states_16, load_state_16, store_state_16, write_digests_16,
        write_digests_and_crc_16,
    };
    use super::{INIT_STATE, MB_CRC_CHUNK_BLOCKS};
    use crate::checksum::md5x2::Md5State;
    use crate::domain::{Crc32Value, Md5Hash};

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn hash_batch_32(
        slices: &[&[u8]],
        out: &mut [[u8; 16]],
        full_blocks: usize,
        tail_off: usize,
        tail_len: usize,
        bit_len_bytes: [u8; 8],
    ) {
        debug_assert_eq!(slices.len(), 32);
        let (mut ha0, mut hb0, mut hc0, mut hd0) = init_states_16();
        let (mut ha1, mut hb1, mut hc1, mut hd1) = init_states_16();
        if full_blocks > 0 {
            let ptrs0: [*const u8; 16] = std::array::from_fn(|i| slices[i].as_ptr());
            let ptrs1: [*const u8; 16] = std::array::from_fn(|i| slices[16 + i].as_ptr());
            compress_ptrs_32(
                &mut ha0,
                &mut hb0,
                &mut hc0,
                &mut hd0,
                &mut ha1,
                &mut hb1,
                &mut hc1,
                &mut hd1,
                ptrs0,
                ptrs1,
                full_blocks,
            );
        }

        let mut pad = [[[0u8; 64]; 2]; 32];
        let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
        for i in 0..32 {
            if tail_len > 0 {
                pad[i][0][..tail_len].copy_from_slice(&slices[i][tail_off..]);
            }
            pad[i][0][tail_len] = 0x80;
            pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
        }
        let pad_ptrs0: [*const u8; 16] = std::array::from_fn(|i| pad[i].as_ptr() as *const u8);
        let pad_ptrs1: [*const u8; 16] = std::array::from_fn(|i| pad[16 + i].as_ptr() as *const u8);
        compress_ptrs_32(
            &mut ha0, &mut hb0, &mut hc0, &mut hd0, &mut ha1, &mut hb1, &mut hc1, &mut hd1,
            pad_ptrs0, pad_ptrs1, pad_blocks,
        );
        write_digests_16(&mut out[..16], 16, ha0, hb0, hc0, hd0);
        write_digests_16(&mut out[16..32], 16, ha1, hb1, hc1, hd1);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn hash_batch_and_crc_32(
        slices: &[&[u8]],
        out: &mut [(Md5Hash, Crc32Value)],
        full_blocks: usize,
        tail_off: usize,
        tail_len: usize,
        bit_len_bytes: [u8; 8],
    ) {
        debug_assert_eq!(slices.len(), 32);
        let template_crc = crc32fast::Hasher::new();
        let mut crcs0: [crc32fast::Hasher; 16] = std::array::from_fn(|_| template_crc.clone());
        let mut crcs1: [crc32fast::Hasher; 16] = std::array::from_fn(|_| template_crc.clone());
        let ptrs0: [*const u8; 16] = std::array::from_fn(|i| slices[i].as_ptr());
        let ptrs1: [*const u8; 16] = std::array::from_fn(|i| slices[16 + i].as_ptr());

        let (mut ha0, mut hb0, mut hc0, mut hd0) = init_states_16();
        let (mut ha1, mut hb1, mut hc1, mut hd1) = init_states_16();
        let chunk_blocks = (MB_CRC_CHUNK_BLOCKS / 2).max(1);
        let mut blk = 0usize;
        while blk < full_blocks {
            let step = (full_blocks - blk).min(chunk_blocks);
            let byte_start = blk * 64;
            let byte_end = (blk + step) * 64;
            let sp0: [*const u8; 16] = std::array::from_fn(|i| ptrs0[i].add(byte_start));
            let sp1: [*const u8; 16] = std::array::from_fn(|i| ptrs1[i].add(byte_start));
            compress_ptrs_32(
                &mut ha0, &mut hb0, &mut hc0, &mut hd0, &mut ha1, &mut hb1, &mut hc1, &mut hd1,
                sp0, sp1, step,
            );
            for i in 0..16 {
                crcs0[i].update(&slices[i][byte_start..byte_end]);
                crcs1[i].update(&slices[16 + i][byte_start..byte_end]);
            }
            blk += step;
        }

        let mut pad = [[[0u8; 64]; 2]; 32];
        let pad_blocks = if tail_len + 1 > 56 { 2 } else { 1 };
        for i in 0..16 {
            if tail_len > 0 {
                let t0 = &slices[i][tail_off..];
                crcs0[i].update(t0);
                pad[i][0][..tail_len].copy_from_slice(t0);
                let t1 = &slices[16 + i][tail_off..];
                crcs1[i].update(t1);
                pad[16 + i][0][..tail_len].copy_from_slice(t1);
            }
            pad[i][0][tail_len] = 0x80;
            pad[i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
            pad[16 + i][0][tail_len] = 0x80;
            pad[16 + i][pad_blocks - 1][56..64].copy_from_slice(&bit_len_bytes);
        }
        let pad_ptrs0: [*const u8; 16] = std::array::from_fn(|i| pad[i].as_ptr() as *const u8);
        let pad_ptrs1: [*const u8; 16] = std::array::from_fn(|i| pad[16 + i].as_ptr() as *const u8);
        compress_ptrs_32(
            &mut ha0, &mut hb0, &mut hc0, &mut hd0, &mut ha1, &mut hb1, &mut hc1, &mut hd1,
            pad_ptrs0, pad_ptrs1, pad_blocks,
        );
        write_digests_and_crc_16(&mut out[..16], 16, ha0, hb0, hc0, hd0, crcs0);
        write_digests_and_crc_16(&mut out[16..32], 16, ha1, hb1, hc1, hd1, crcs1);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn update_batch_32(
        states: &mut [Md5State],
        slices: &[&[u8]],
        buf_len: usize,
        len: usize,
    ) {
        debug_assert_eq!(states.len(), 32);
        debug_assert_eq!(slices.len(), 32);
        let mut raw0 = [INIT_STATE; 16];
        let mut raw1 = [INIT_STATE; 16];
        for i in 0..16 {
            states[i].total_len = states[i].total_len.wrapping_add(len as u64);
            raw0[i] = states[i].state;
            states[16 + i].total_len = states[16 + i].total_len.wrapping_add(len as u64);
            raw1[i] = states[16 + i].state;
        }

        let (mut ha0, mut hb0, mut hc0, mut hd0) = load_state_16(&raw0);
        let (mut ha1, mut hb1, mut hc1, mut hd1) = load_state_16(&raw1);
        let mut data_off = 0usize;
        if buf_len > 0 {
            let need = 64 - buf_len;
            let mut first = [[0u8; 64]; 32];
            for i in 0..32 {
                first[i][..buf_len].copy_from_slice(&states[i].buf[..buf_len]);
                first[i][buf_len..64].copy_from_slice(&slices[i][..need]);
                states[i].buf_len = 0;
            }
            let fp0: [*const u8; 16] = std::array::from_fn(|i| first[i].as_ptr());
            let fp1: [*const u8; 16] = std::array::from_fn(|i| first[16 + i].as_ptr());
            compress_ptrs_32(
                &mut ha0, &mut hb0, &mut hc0, &mut hd0, &mut ha1, &mut hb1, &mut hc1, &mut hd1,
                fp0, fp1, 1,
            );
            data_off = need;
        }

        let rem_len = len - data_off;
        let full_blocks = rem_len / 64;
        let tail_off = data_off + full_blocks * 64;
        let tail_len = len - tail_off;

        if full_blocks > 0 {
            let p0: [*const u8; 16] = std::array::from_fn(|i| slices[i][data_off..].as_ptr());
            let p1: [*const u8; 16] = std::array::from_fn(|i| slices[16 + i][data_off..].as_ptr());
            compress_ptrs_32(
                &mut ha0,
                &mut hb0,
                &mut hc0,
                &mut hd0,
                &mut ha1,
                &mut hb1,
                &mut hc1,
                &mut hd1,
                p0,
                p1,
                full_blocks,
            );
        }

        store_state_16(&mut raw0, ha0, hb0, hc0, hd0);
        store_state_16(&mut raw1, ha1, hb1, hc1, hd1);
        for i in 0..16 {
            states[i].state = raw0[i];
            states[16 + i].state = raw1[i];
            if tail_len > 0 {
                states[i].buf[..tail_len].copy_from_slice(&slices[i][tail_off..]);
                states[i].buf_len = tail_len;
                states[16 + i].buf[..tail_len].copy_from_slice(&slices[16 + i][tail_off..]);
                states[16 + i].buf_len = tail_len;
            }
        }
    }
}

/// Fallback pairwise/single update helper for unequal lengths, buffered tails, or small tail counts.
fn update_tail_pairwise(states: &mut [Md5State], slices: &[&[u8]]) {
    let n = states.len();
    let mut i = 0;
    while i + 2 <= n {
        let (left, right) = states[i..i + 2].split_at_mut(1);
        Md5State::update_pair_distinct(&mut left[0], slices[i], &mut right[0], slices[i + 1]);
        i += 2;
    }
    if i < n {
        states[i].update(slices[i]);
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
        && n >= 3
        && (buf_len + len) >= 64;

    if !uniform {
        update_tail_pairwise(states, slices);
        return;
    }

    let mut base = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let has_vl = avx512vl_supported();
            while base + 32 <= n {
                unsafe {
                    batch_avx512f_32::update_batch_32(
                        &mut states[base..base + 32],
                        &slices[base..base + 32],
                        buf_len,
                        len,
                    );
                }
                base += 32;
            }
            while base + 16 <= n {
                unsafe {
                    batch_avx512f_16::update_batch(
                        &mut states[base..base + 16],
                        &slices[base..base + 16],
                        buf_len,
                        len,
                    );
                }
                base += 16;
            }
            let rem = n - base;
            if rem >= 12 {
                unsafe {
                    batch_avx512f_16::update_batch(
                        &mut states[base..n],
                        &slices[base..n],
                        buf_len,
                        len,
                    );
                }
                base = n;
            } else if has_vl {
                if rem >= 8 {
                    unsafe {
                        batch_avx512vl_8::update_batch(
                            &mut states[base..base + 8],
                            &slices[base..base + 8],
                            buf_len,
                            len,
                        );
                    }
                    base += 8;
                }
                let rem = n - base;
                if rem >= 5 {
                    unsafe {
                        batch_avx512vl_8::update_batch(
                            &mut states[base..n],
                            &slices[base..n],
                            buf_len,
                            len,
                        );
                    }
                    base = n;
                } else if rem >= 3 {
                    unsafe {
                        batch_avx512vl_4::update_batch(
                            &mut states[base..n],
                            &slices[base..n],
                            buf_len,
                            len,
                        );
                    }
                    base = n;
                }
            }
        }
        if n - base >= 5 && std::arch::is_x86_feature_detected!("avx2") {
            while base + 8 <= n {
                unsafe {
                    batch_avx2_8::update_batch(
                        &mut states[base..base + 8],
                        &slices[base..base + 8],
                        buf_len,
                        len,
                    );
                }
                base += 8;
            }
            if n - base >= 5 {
                unsafe {
                    batch_avx2_8::update_batch(
                        &mut states[base..n],
                        &slices[base..n],
                        buf_len,
                        len,
                    );
                }
                base = n;
            }
        }
        if base < n {
            update_tail_pairwise(&mut states[base..], &slices[base..]);
        }
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        if n - base < 4 {
            update_tail_pairwise(&mut states[base..], &slices[base..]);
            return;
        }
        // Process up to 16 streams at a time on stack with zero heap allocations.
        while base < n {
            let chunk = (n - base).min(16);
            if chunk < 4 {
                update_tail_pairwise(&mut states[base..], &slices[base..]);
                break;
            }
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
                let first_refs: [&[[u8; 64]]; 16] =
                    std::array::from_fn(|i| first_blocks[i].as_slice());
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
}

fn hash_tail_pairwise(slices: &[&[u8]], out: &mut [[u8; 16]]) {
    let mut i = 0usize;
    let n = slices.len();
    while i + 2 <= n {
        let mut s0 = Md5State::new();
        let mut s1 = Md5State::new();
        Md5State::update_pair_distinct(&mut s0, slices[i], &mut s1, slices[i + 1]);
        out[i] = *s0.finalize().as_bytes();
        out[i + 1] = *s1.finalize().as_bytes();
        i += 2;
    }
    if i < n {
        out[i] = compute_md5_bytes(slices[i]);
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

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let has_vl = avx512vl_supported();
            while base + 32 <= n {
                unsafe {
                    batch_avx512f_32::hash_batch_32(
                        &slices[base..base + 32],
                        &mut out[base..base + 32],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 32;
            }
            while base + 16 <= n {
                unsafe {
                    batch_avx512f_16::hash_batch(
                        &slices[base..base + 16],
                        &mut out[base..base + 16],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 16;
            }
            let rem = n - base;
            if rem >= 12 {
                unsafe {
                    batch_avx512f_16::hash_batch(
                        &slices[base..n],
                        &mut out[base..n],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base = n;
            } else if has_vl {
                if rem >= 8 {
                    unsafe {
                        batch_avx512vl_8::hash_batch(
                            &slices[base..base + 8],
                            &mut out[base..base + 8],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base += 8;
                }
                let rem = n - base;
                if rem >= 5 {
                    unsafe {
                        batch_avx512vl_8::hash_batch(
                            &slices[base..n],
                            &mut out[base..n],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base = n;
                } else if rem >= 3 {
                    unsafe {
                        batch_avx512vl_4::hash_batch(
                            &slices[base..n],
                            &mut out[base..n],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base = n;
                }
            }
        }
        if n - base >= 5 && std::arch::is_x86_feature_detected!("avx2") {
            while base + 8 <= n {
                unsafe {
                    batch_avx2_8::hash_batch(
                        &slices[base..base + 8],
                        &mut out[base..base + 8],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 8;
            }
            if n - base >= 5 {
                unsafe {
                    batch_avx2_8::hash_batch(
                        &slices[base..n],
                        &mut out[base..n],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base = n;
            }
        }
        if base < n {
            hash_tail_pairwise(&slices[base..], &mut out[base..]);
        }
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        if n - base < 4 {
            hash_tail_pairwise(&slices[base..], &mut out[base..]);
            return;
        }
        while base < n {
            let chunk = (n - base).min(16);
            if chunk < 4 {
                hash_tail_pairwise(&slices[base..], &mut out[base..]);
                break;
            }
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
}

fn hash_tail_pairwise_and_crc(slices: &[&[u8]], out: &mut [(Md5Hash, Crc32Value)]) {
    let mut i = 0usize;
    let n = slices.len();
    while i + 2 <= n {
        let a = slices[i];
        let b = slices[i + 1];
        let mut s0 = Md5State::new();
        let mut s1 = Md5State::new();
        let mut crc_a = crc32fast::Hasher::new();
        let mut crc_b = crc32fast::Hasher::new();
        let mut off = 0usize;
        while off < a.len() {
            let end = (off + PAIR_CRC_CHUNK_BYTES).min(a.len());
            crc_a.update(&a[off..end]);
            crc_b.update(&b[off..end]);
            Md5State::update_pair_distinct(&mut s0, &a[off..end], &mut s1, &b[off..end]);
            off = end;
        }
        out[i] = (s0.finalize(), Crc32Value::new(crc_a.finalize()));
        out[i + 1] = (s1.finalize(), Crc32Value::new(crc_b.finalize()));
        i += 2;
    }
    if i < n {
        out[i] = compute_md5_crc32_simultaneous(slices[i]);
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

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let has_vl = avx512vl_supported();
            while base + 32 <= n {
                unsafe {
                    batch_avx512f_32::hash_batch_and_crc_32(
                        &slices[base..base + 32],
                        &mut out[base..base + 32],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 32;
            }
            while base + 16 <= n {
                unsafe {
                    batch_avx512f_16::hash_batch_and_crc(
                        &slices[base..base + 16],
                        &mut out[base..base + 16],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 16;
            }
            let rem = n - base;
            if rem >= 12 {
                unsafe {
                    batch_avx512f_16::hash_batch_and_crc(
                        &slices[base..n],
                        &mut out[base..n],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base = n;
            } else if has_vl {
                if rem >= 8 {
                    unsafe {
                        batch_avx512vl_8::hash_batch_and_crc(
                            &slices[base..base + 8],
                            &mut out[base..base + 8],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base += 8;
                }
                let rem = n - base;
                if rem >= 5 {
                    unsafe {
                        batch_avx512vl_8::hash_batch_and_crc(
                            &slices[base..n],
                            &mut out[base..n],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base = n;
                } else if rem >= 3 {
                    unsafe {
                        batch_avx512vl_4::hash_batch_and_crc(
                            &slices[base..n],
                            &mut out[base..n],
                            full_blocks,
                            tail_off,
                            tail_len,
                            bit_len_bytes,
                        );
                    }
                    base = n;
                }
            }
        }
        if n - base >= 5 && std::arch::is_x86_feature_detected!("avx2") {
            while base + 8 <= n {
                unsafe {
                    batch_avx2_8::hash_batch_and_crc(
                        &slices[base..base + 8],
                        &mut out[base..base + 8],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base += 8;
            }
            if n - base >= 5 {
                unsafe {
                    batch_avx2_8::hash_batch_and_crc(
                        &slices[base..n],
                        &mut out[base..n],
                        full_blocks,
                        tail_off,
                        tail_len,
                        bit_len_bytes,
                    );
                }
                base = n;
            }
        }
        if base < n {
            hash_tail_pairwise_and_crc(&slices[base..], &mut out[base..]);
        }
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        if n - base < 4 {
            hash_tail_pairwise_and_crc(&slices[base..], &mut out[base..]);
            return;
        }
        while base < n {
            let chunk = (n - base).min(16);
            if chunk < 4 {
                hash_tail_pairwise_and_crc(&slices[base..], &mut out[base..]);
                break;
            }
            let sl_chunk = &slices[base..base + chunk];
            let mut raw_states = [INIT_STATE; 16];
            let mut crcs: [crc32fast::Hasher; 16] =
                std::array::from_fn(|_| crc32fast::Hasher::new());

            let mut blk = 0usize;
            while blk < full_blocks {
                let step = (full_blocks - blk).min(MB_CRC_CHUNK_BLOCKS);
                let byte_start = blk * 64;
                let byte_end = (blk + step) * 64;
                for i in 0..chunk {
                    crcs[i].update(&sl_chunk[i][byte_start..byte_end]);
                }
                let block_refs: [&[[u8; 64]]; 16] = std::array::from_fn(|i| {
                    if i < chunk {
                        sl_chunk[i][byte_start..byte_end].as_chunks::<64>().0
                    } else {
                        &[]
                    }
                });
                compress_many_blocks(&mut raw_states[..chunk], &block_refs[..chunk], step);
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

            for (i, crc) in crcs.into_iter().enumerate().take(chunk) {
                out[base + i] = (
                    Md5Hash::new(state_to_bytes(&raw_states[i])),
                    Crc32Value::new(crc.finalize()),
                );
            }

            base += chunk;
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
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
// x86_64 AVX-512F (16-way / 32-way) & AVX-512VL (8-way / 4-way) MD5
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_avx512 {
    use super::x86_avx2;
    use super::INIT_STATE;
    use crate::domain::{Crc32Value, Md5Hash};
    use std::arch::x86_64::*;

    /// Single 64-round MD5 schedule parameterized over the per-step macro `step_fn`.
    macro_rules! md5_schedule {
        ($step_fn:ident, $a:ident, $b:ident, $c:ident, $d:ident) => {
            // Round 1: F(b, c, d) = (b & c) | (!b & d) => vpternlogd imm 0xCA
            $step_fn!($a, $b, $c, $d, 0, 0xd76a_a478u32, 7, 0xCA);
            $step_fn!($d, $a, $b, $c, 1, 0xe8c7_b756u32, 12, 0xCA);
            $step_fn!($c, $d, $a, $b, 2, 0x2420_70dbu32, 17, 0xCA);
            $step_fn!($b, $c, $d, $a, 3, 0xc1bd_ceeeu32, 22, 0xCA);
            $step_fn!($a, $b, $c, $d, 4, 0xf57c_0fafu32, 7, 0xCA);
            $step_fn!($d, $a, $b, $c, 5, 0x4787_c62au32, 12, 0xCA);
            $step_fn!($c, $d, $a, $b, 6, 0xa830_4613u32, 17, 0xCA);
            $step_fn!($b, $c, $d, $a, 7, 0xfd46_9501u32, 22, 0xCA);
            $step_fn!($a, $b, $c, $d, 8, 0x6980_98d8u32, 7, 0xCA);
            $step_fn!($d, $a, $b, $c, 9, 0x8b44_f7afu32, 12, 0xCA);
            $step_fn!($c, $d, $a, $b, 10, 0xffff_5bb1u32, 17, 0xCA);
            $step_fn!($b, $c, $d, $a, 11, 0x895c_d7beu32, 22, 0xCA);
            $step_fn!($a, $b, $c, $d, 12, 0x6b90_1122u32, 7, 0xCA);
            $step_fn!($d, $a, $b, $c, 13, 0xfd98_7193u32, 12, 0xCA);
            $step_fn!($c, $d, $a, $b, 14, 0xa679_438eu32, 17, 0xCA);
            $step_fn!($b, $c, $d, $a, 15, 0x49b4_0821u32, 22, 0xCA);

            // Round 2: G(b, c, d) = (d & b) | (!d & c) => vpternlogd imm 0xE4
            $step_fn!($a, $b, $c, $d, 1, 0xf61e_2562u32, 5, 0xE4);
            $step_fn!($d, $a, $b, $c, 6, 0xc040_b340u32, 9, 0xE4);
            $step_fn!($c, $d, $a, $b, 11, 0x265e_5a51u32, 14, 0xE4);
            $step_fn!($b, $c, $d, $a, 0, 0xe9b6_c7aau32, 20, 0xE4);
            $step_fn!($a, $b, $c, $d, 5, 0xd62f_105du32, 5, 0xE4);
            $step_fn!($d, $a, $b, $c, 10, 0x0244_1453u32, 9, 0xE4);
            $step_fn!($c, $d, $a, $b, 15, 0xd8a1_e681u32, 14, 0xE4);
            $step_fn!($b, $c, $d, $a, 4, 0xe7d3_fbc8u32, 20, 0xE4);
            $step_fn!($a, $b, $c, $d, 9, 0x21e1_cde6u32, 5, 0xE4);
            $step_fn!($d, $a, $b, $c, 14, 0xc337_07d6u32, 9, 0xE4);
            $step_fn!($c, $d, $a, $b, 3, 0xf4d5_0d87u32, 14, 0xE4);
            $step_fn!($b, $c, $d, $a, 8, 0x455a_14edu32, 20, 0xE4);
            $step_fn!($a, $b, $c, $d, 13, 0xa9e3_e905u32, 5, 0xE4);
            $step_fn!($d, $a, $b, $c, 2, 0xfcef_a3f8u32, 9, 0xE4);
            $step_fn!($c, $d, $a, $b, 7, 0x676f_02d9u32, 14, 0xE4);
            $step_fn!($b, $c, $d, $a, 12, 0x8d2a_4c8au32, 20, 0xE4);

            // Round 3: H(b, c, d) = b ^ c ^ d => vpternlogd imm 0x96
            $step_fn!($a, $b, $c, $d, 5, 0xfffa_3942u32, 4, 0x96);
            $step_fn!($d, $a, $b, $c, 8, 0x8771_f681u32, 11, 0x96);
            $step_fn!($c, $d, $a, $b, 11, 0x6d9d_6122u32, 16, 0x96);
            $step_fn!($b, $c, $d, $a, 14, 0xfde5_380cu32, 23, 0x96);
            $step_fn!($a, $b, $c, $d, 1, 0xa4be_ea44u32, 4, 0x96);
            $step_fn!($d, $a, $b, $c, 4, 0x4bde_cfa9u32, 11, 0x96);
            $step_fn!($c, $d, $a, $b, 7, 0xf6bb_4b60u32, 16, 0x96);
            $step_fn!($b, $c, $d, $a, 10, 0xbebf_bc70u32, 23, 0x96);
            $step_fn!($a, $b, $c, $d, 13, 0x289b_7ec6u32, 4, 0x96);
            $step_fn!($d, $a, $b, $c, 0, 0xeaa1_27fau32, 11, 0x96);
            $step_fn!($c, $d, $a, $b, 3, 0xd4ef_3085u32, 16, 0x96);
            $step_fn!($b, $c, $d, $a, 6, 0x0488_1d05u32, 23, 0x96);
            $step_fn!($a, $b, $c, $d, 9, 0xd9d4_d039u32, 4, 0x96);
            $step_fn!($d, $a, $b, $c, 12, 0xe6db_99e5u32, 11, 0x96);
            $step_fn!($c, $d, $a, $b, 15, 0x1fa2_7cf8u32, 16, 0x96);
            $step_fn!($b, $c, $d, $a, 2, 0xc4ac_5665u32, 23, 0x96);

            // Round 4: I(b, c, d) = c ^ (b | !d) => vpternlogd imm 0x39
            $step_fn!($a, $b, $c, $d, 0, 0xf429_2244u32, 6, 0x39);
            $step_fn!($d, $a, $b, $c, 7, 0x432a_ff97u32, 10, 0x39);
            $step_fn!($c, $d, $a, $b, 14, 0xab94_23a7u32, 15, 0x39);
            $step_fn!($b, $c, $d, $a, 5, 0xfc93_a039u32, 21, 0x39);
            $step_fn!($a, $b, $c, $d, 12, 0x655b_59c3u32, 6, 0x39);
            $step_fn!($d, $a, $b, $c, 3, 0x8f0c_cc92u32, 10, 0x39);
            $step_fn!($c, $d, $a, $b, 10, 0xffef_f47du32, 15, 0x39);
            $step_fn!($b, $c, $d, $a, 1, 0x8584_5dd1u32, 21, 0x39);
            $step_fn!($a, $b, $c, $d, 8, 0x6fa8_7e4fu32, 6, 0x39);
            $step_fn!($d, $a, $b, $c, 15, 0xfe2c_e6e0u32, 10, 0x39);
            $step_fn!($c, $d, $a, $b, 6, 0xa301_4314u32, 15, 0x39);
            $step_fn!($b, $c, $d, $a, 13, 0x4e08_11a1u32, 21, 0x39);
            $step_fn!($a, $b, $c, $d, 4, 0xf753_7e82u32, 6, 0x39);
            $step_fn!($d, $a, $b, $c, 11, 0xbd3a_f235u32, 10, 0x39);
            $step_fn!($c, $d, $a, $b, 2, 0x2ad7_d2bbu32, 15, 0x39);
            $step_fn!($b, $c, $d, $a, 9, 0xeb86_d391u32, 21, 0x39);
        };
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn load_state_16(
        states: &[[u32; 4]; 16],
    ) -> (__m512i, __m512i, __m512i, __m512i) {
        let p = states.as_ptr() as *const __m512i;
        let r0 = _mm512_loadu_si512(p);
        let r1 = _mm512_loadu_si512(p.add(1));
        let r2 = _mm512_loadu_si512(p.add(2));
        let r3 = _mm512_loadu_si512(p.add(3));

        let t0 = _mm512_unpacklo_epi32(r0, r1);
        let t1 = _mm512_unpackhi_epi32(r0, r1);
        let t2 = _mm512_unpacklo_epi32(r2, r3);
        let t3 = _mm512_unpackhi_epi32(r2, r3);

        let perm = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
        (
            _mm512_permutexvar_epi32(perm, _mm512_unpacklo_epi64(t0, t2)),
            _mm512_permutexvar_epi32(perm, _mm512_unpackhi_epi64(t0, t2)),
            _mm512_permutexvar_epi32(perm, _mm512_unpacklo_epi64(t1, t3)),
            _mm512_permutexvar_epi32(perm, _mm512_unpackhi_epi64(t1, t3)),
        )
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose_states_16_aos(
        va: __m512i,
        vb: __m512i,
        vc: __m512i,
        vd: __m512i,
    ) -> [__m512i; 4] {
        let perm = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
        let pa = _mm512_permutexvar_epi32(perm, va);
        let pb = _mm512_permutexvar_epi32(perm, vb);
        let pc = _mm512_permutexvar_epi32(perm, vc);
        let pd = _mm512_permutexvar_epi32(perm, vd);

        let t0 = _mm512_unpacklo_epi32(pa, pb);
        let t1 = _mm512_unpackhi_epi32(pa, pb);
        let t2 = _mm512_unpacklo_epi32(pc, pd);
        let t3 = _mm512_unpackhi_epi32(pc, pd);

        [
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
        ]
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn store_state_16(
        states: &mut [[u32; 4]; 16],
        va: __m512i,
        vb: __m512i,
        vc: __m512i,
        vd: __m512i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_16_aos(va, vb, vc, vd);
        let p = states.as_mut_ptr() as *mut __m512i;
        _mm512_storeu_si512(p, r0);
        _mm512_storeu_si512(p.add(1), r1);
        _mm512_storeu_si512(p.add(2), r2);
        _mm512_storeu_si512(p.add(3), r3);
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose_16x16_u32(r: [__m512i; 16]) -> [__m512i; 16] {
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

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load_transposed_16(ptrs: &[*const u8; 16], byte_off: usize) -> [__m512i; 16] {
        let rows: [__m512i; 16] = [
            _mm512_loadu_si512(ptrs[0].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[1].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[2].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[3].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[4].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[5].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[6].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[7].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[8].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[9].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[10].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[11].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[12].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[13].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[14].add(byte_off) as *const __m512i),
            _mm512_loadu_si512(ptrs[15].add(byte_off) as *const __m512i),
        ];
        transpose_16x16_u32(rows)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn compress_ptrs_16(
        ha: &mut __m512i,
        hb: &mut __m512i,
        hc: &mut __m512i,
        hd: &mut __m512i,
        ptrs: [*const u8; 16],
        count: usize,
    ) {
        let mut ha_v = *ha;
        let mut hb_v = *hb;
        let mut hc_v = *hc;
        let mut hd_v = *hd;

        let total_bytes = count * 64;
        let mut byte_off = 0usize;
        while byte_off < total_bytes {
            let w = load_transposed_16(&ptrs, byte_off);
            let mut a = ha_v;
            let mut b = hb_v;
            let mut c = hc_v;
            let mut d = hd_v;

            macro_rules! step512 {
                ($aa:ident, $bb:ident, $cc:ident, $dd:ident, $wi:expr, $k:expr, $s:literal, $imm:literal) => {
                    let ak = _mm512_add_epi32($aa, _mm512_set1_epi32($k as i32));
                    let akw = _mm512_add_epi32(ak, w[$wi]);
                    let f = _mm512_ternarylogic_epi32::<$imm>($bb, $cc, $dd);
                    $aa = _mm512_add_epi32(akw, f);
                    $aa = _mm512_rol_epi32::<$s>($aa);
                    $aa = _mm512_add_epi32($aa, $bb);
                };
            }
            md5_schedule!(step512, a, b, c, d);

            ha_v = _mm512_add_epi32(ha_v, a);
            hb_v = _mm512_add_epi32(hb_v, b);
            hc_v = _mm512_add_epi32(hc_v, c);
            hd_v = _mm512_add_epi32(hd_v, d);
            byte_off += 64;
        }

        *ha = ha_v;
        *hb = hb_v;
        *hc = hc_v;
        *hd = hd_v;
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn compress_ptrs_32(
        ha0: &mut __m512i,
        hb0: &mut __m512i,
        hc0: &mut __m512i,
        hd0: &mut __m512i,
        ha1: &mut __m512i,
        hb1: &mut __m512i,
        hc1: &mut __m512i,
        hd1: &mut __m512i,
        ptrs0: [*const u8; 16],
        ptrs1: [*const u8; 16],
        count: usize,
    ) {
        let (mut h0a, mut h0b, mut h0c, mut h0d) = (*ha0, *hb0, *hc0, *hd0);
        let (mut h1a, mut h1b, mut h1c, mut h1d) = (*ha1, *hb1, *hc1, *hd1);

        let total_bytes = count * 64;
        let mut byte_off = 0usize;
        while byte_off < total_bytes {
            let w0 = load_transposed_16(&ptrs0, byte_off);
            let w1 = load_transposed_16(&ptrs1, byte_off);
            let (mut a0, mut b0, mut c0, mut d0) = (h0a, h0b, h0c, h0d);
            let (mut a1, mut b1, mut c1, mut d1) = (h1a, h1b, h1c, h1d);

            macro_rules! step512_2x {
                ($aa0:ident, $bb0:ident, $cc0:ident, $dd0:ident, $wi:expr, $k:expr, $s:literal, $imm:literal) => {
                    // Pair up lane groups from matching arguments:
                    // `a/b/c/d` rotate in lockstep via identifiers below.
                    step_pair!(($aa0, $bb0, $cc0, $dd0), w0[$wi], w1[$wi], $k, $s, $imm);
                };
            }
            macro_rules! step_pair {
                ((a, b, c, d), $wv0:expr, $wv1:expr, $k:expr, $s:literal, $imm:literal) => {
                    step_pair_impl!(a0, b0, c0, d0, a1, b1, c1, d1, $wv0, $wv1, $k, $s, $imm);
                };
                ((d, a, b, c), $wv0:expr, $wv1:expr, $k:expr, $s:literal, $imm:literal) => {
                    step_pair_impl!(d0, a0, b0, c0, d1, a1, b1, c1, $wv0, $wv1, $k, $s, $imm);
                };
                ((c, d, a, b), $wv0:expr, $wv1:expr, $k:expr, $s:literal, $imm:literal) => {
                    step_pair_impl!(c0, d0, a0, b0, c1, d1, a1, b1, $wv0, $wv1, $k, $s, $imm);
                };
                ((b, c, d, a), $wv0:expr, $wv1:expr, $k:expr, $s:literal, $imm:literal) => {
                    step_pair_impl!(b0, c0, d0, a0, b1, c1, d1, a1, $wv0, $wv1, $k, $s, $imm);
                };
            }
            macro_rules! step_pair_impl {
                (
                    $x0:ident, $y0:ident, $z0:ident, $w_0:ident,
                    $x1:ident, $y1:ident, $z1:ident, $w_1:ident,
                    $wv0:expr, $wv1:expr, $k:expr, $s:literal, $imm:literal
                ) => {
                    let kv = _mm512_set1_epi32($k as i32);
                    let ak0 = _mm512_add_epi32($x0, kv);
                    let ak1 = _mm512_add_epi32($x1, kv);
                    let akw0 = _mm512_add_epi32(ak0, $wv0);
                    let akw1 = _mm512_add_epi32(ak1, $wv1);
                    let f0 = _mm512_ternarylogic_epi32::<$imm>($y0, $z0, $w_0);
                    let f1 = _mm512_ternarylogic_epi32::<$imm>($y1, $z1, $w_1);
                    $x0 = _mm512_rol_epi32::<$s>(_mm512_add_epi32(akw0, f0));
                    $x1 = _mm512_rol_epi32::<$s>(_mm512_add_epi32(akw1, f1));
                    $x0 = _mm512_add_epi32($x0, $y0);
                    $x1 = _mm512_add_epi32($x1, $y1);
                };
            }
            md5_schedule!(step512_2x, a, b, c, d);

            h0a = _mm512_add_epi32(h0a, a0);
            h0b = _mm512_add_epi32(h0b, b0);
            h0c = _mm512_add_epi32(h0c, c0);
            h0d = _mm512_add_epi32(h0d, d0);
            h1a = _mm512_add_epi32(h1a, a1);
            h1b = _mm512_add_epi32(h1b, b1);
            h1c = _mm512_add_epi32(h1c, c1);
            h1d = _mm512_add_epi32(h1d, d1);
            byte_off += 64;
        }

        (*ha0, *hb0, *hc0, *hd0) = (h0a, h0b, h0c, h0d);
        (*ha1, *hb1, *hc1, *hd1) = (h1a, h1b, h1c, h1d);
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn compress_ptrs_8_vl(
        ha: &mut __m256i,
        hb: &mut __m256i,
        hc: &mut __m256i,
        hd: &mut __m256i,
        ptrs: [*const u8; 8],
        count: usize,
    ) {
        let mut ha_v = *ha;
        let mut hb_v = *hb;
        let mut hc_v = *hc;
        let mut hd_v = *hd;

        let total_bytes = count * 64;
        let mut byte_off = 0usize;
        while byte_off < total_bytes {
            let lo_rows: [__m256i; 8] = [
                _mm256_loadu_si256(ptrs[0].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[1].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[2].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[3].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[4].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[5].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[6].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[7].add(byte_off) as *const __m256i),
            ];
            let hi_off = byte_off + 32;
            let hi_rows: [__m256i; 8] = [
                _mm256_loadu_si256(ptrs[0].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[1].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[2].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[3].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[4].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[5].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[6].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[7].add(hi_off) as *const __m256i),
            ];

            let t0 = _mm256_unpacklo_epi32(lo_rows[0], lo_rows[1]);
            let t1 = _mm256_unpackhi_epi32(lo_rows[0], lo_rows[1]);
            let t2 = _mm256_unpacklo_epi32(lo_rows[2], lo_rows[3]);
            let t3 = _mm256_unpackhi_epi32(lo_rows[2], lo_rows[3]);
            let t4 = _mm256_unpacklo_epi32(lo_rows[4], lo_rows[5]);
            let t5 = _mm256_unpackhi_epi32(lo_rows[4], lo_rows[5]);
            let t6 = _mm256_unpacklo_epi32(lo_rows[6], lo_rows[7]);
            let t7 = _mm256_unpackhi_epi32(lo_rows[6], lo_rows[7]);
            let u0 = _mm256_unpacklo_epi64(t0, t2);
            let u1 = _mm256_unpackhi_epi64(t0, t2);
            let u2 = _mm256_unpacklo_epi64(t1, t3);
            let u3 = _mm256_unpackhi_epi64(t1, t3);
            let u4 = _mm256_unpacklo_epi64(t4, t6);
            let u5 = _mm256_unpackhi_epi64(t4, t6);
            let u6 = _mm256_unpacklo_epi64(t5, t7);
            let u7 = _mm256_unpackhi_epi64(t5, t7);

            let ht0 = _mm256_unpacklo_epi32(hi_rows[0], hi_rows[1]);
            let ht1 = _mm256_unpackhi_epi32(hi_rows[0], hi_rows[1]);
            let ht2 = _mm256_unpacklo_epi32(hi_rows[2], hi_rows[3]);
            let ht3 = _mm256_unpackhi_epi32(hi_rows[2], hi_rows[3]);
            let ht4 = _mm256_unpacklo_epi32(hi_rows[4], hi_rows[5]);
            let ht5 = _mm256_unpackhi_epi32(hi_rows[4], hi_rows[5]);
            let ht6 = _mm256_unpacklo_epi32(hi_rows[6], hi_rows[7]);
            let ht7 = _mm256_unpackhi_epi32(hi_rows[6], hi_rows[7]);
            let hu0 = _mm256_unpacklo_epi64(ht0, ht2);
            let hu1 = _mm256_unpackhi_epi64(ht0, ht2);
            let hu2 = _mm256_unpacklo_epi64(ht1, ht3);
            let hu3 = _mm256_unpackhi_epi64(ht1, ht3);
            let hu4 = _mm256_unpacklo_epi64(ht4, ht6);
            let hu5 = _mm256_unpackhi_epi64(ht4, ht6);
            let hu6 = _mm256_unpacklo_epi64(ht5, ht7);
            let hu7 = _mm256_unpackhi_epi64(ht5, ht7);

            let w = [
                _mm256_permute2x128_si256::<0x20>(u0, u4),
                _mm256_permute2x128_si256::<0x20>(u1, u5),
                _mm256_permute2x128_si256::<0x20>(u2, u6),
                _mm256_permute2x128_si256::<0x20>(u3, u7),
                _mm256_permute2x128_si256::<0x31>(u0, u4),
                _mm256_permute2x128_si256::<0x31>(u1, u5),
                _mm256_permute2x128_si256::<0x31>(u2, u6),
                _mm256_permute2x128_si256::<0x31>(u3, u7),
                _mm256_permute2x128_si256::<0x20>(hu0, hu4),
                _mm256_permute2x128_si256::<0x20>(hu1, hu5),
                _mm256_permute2x128_si256::<0x20>(hu2, hu6),
                _mm256_permute2x128_si256::<0x20>(hu3, hu7),
                _mm256_permute2x128_si256::<0x31>(hu0, hu4),
                _mm256_permute2x128_si256::<0x31>(hu1, hu5),
                _mm256_permute2x128_si256::<0x31>(hu2, hu6),
                _mm256_permute2x128_si256::<0x31>(hu3, hu7),
            ];

            let mut a = ha_v;
            let mut b = hb_v;
            let mut c = hc_v;
            let mut d = hd_v;

            macro_rules! step256_vl {
                ($aa:ident, $bb:ident, $cc:ident, $dd:ident, $wi:expr, $k:expr, $s:literal, $imm:literal) => {
                    let ak = _mm256_add_epi32($aa, _mm256_set1_epi32($k as i32));
                    let akw = _mm256_add_epi32(ak, w[$wi]);
                    let f = _mm256_ternarylogic_epi32::<$imm>($bb, $cc, $dd);
                    $aa = _mm256_add_epi32(akw, f);
                    $aa = _mm256_rol_epi32::<$s>($aa);
                    $aa = _mm256_add_epi32($aa, $bb);
                };
            }
            md5_schedule!(step256_vl, a, b, c, d);

            ha_v = _mm256_add_epi32(ha_v, a);
            hb_v = _mm256_add_epi32(hb_v, b);
            hc_v = _mm256_add_epi32(hc_v, c);
            hd_v = _mm256_add_epi32(hd_v, d);
            byte_off += 64;
        }

        *ha = ha_v;
        *hb = hb_v;
        *hc = hc_v;
        *hd = hd_v;
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn load_state_4_vl(
        states: &[[u32; 4]; 4],
    ) -> (__m128i, __m128i, __m128i, __m128i) {
        let p = states.as_ptr() as *const __m128i;
        let r0 = _mm_loadu_si128(p);
        let r1 = _mm_loadu_si128(p.add(1));
        let r2 = _mm_loadu_si128(p.add(2));
        let r3 = _mm_loadu_si128(p.add(3));
        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);
        (
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        )
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    unsafe fn transpose_states_4_aos(
        va: __m128i,
        vb: __m128i,
        vc: __m128i,
        vd: __m128i,
    ) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(va, vb);
        let t1 = _mm_unpackhi_epi32(va, vb);
        let t2 = _mm_unpacklo_epi32(vc, vd);
        let t3 = _mm_unpackhi_epi32(vc, vd);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn store_state_4_vl(
        states: &mut [[u32; 4]; 4],
        va: __m128i,
        vb: __m128i,
        vc: __m128i,
        vd: __m128i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_4_aos(va, vb, vc, vd);
        let p = states.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, r0);
        _mm_storeu_si128(p.add(1), r1);
        _mm_storeu_si128(p.add(2), r2);
        _mm_storeu_si128(p.add(3), r3);
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn compress_ptrs_4_vl(
        ha: &mut __m128i,
        hb: &mut __m128i,
        hc: &mut __m128i,
        hd: &mut __m128i,
        ptrs: [*const u8; 4],
        count: usize,
    ) {
        let mut ha_v = *ha;
        let mut hb_v = *hb;
        let mut hc_v = *hc;
        let mut hd_v = *hd;

        let total_bytes = count * 64;
        let mut byte_off = 0usize;
        while byte_off < total_bytes {
            let mut w = [_mm_setzero_si128(); 16];
            for q in 0..4 {
                let q_off = byte_off + q * 16;
                let r0 = _mm_loadu_si128(ptrs[0].add(q_off) as *const __m128i);
                let r1 = _mm_loadu_si128(ptrs[1].add(q_off) as *const __m128i);
                let r2 = _mm_loadu_si128(ptrs[2].add(q_off) as *const __m128i);
                let r3 = _mm_loadu_si128(ptrs[3].add(q_off) as *const __m128i);
                let t0 = _mm_unpacklo_epi32(r0, r1);
                let t1 = _mm_unpackhi_epi32(r0, r1);
                let t2 = _mm_unpacklo_epi32(r2, r3);
                let t3 = _mm_unpackhi_epi32(r2, r3);
                w[q * 4] = _mm_unpacklo_epi64(t0, t2);
                w[q * 4 + 1] = _mm_unpackhi_epi64(t0, t2);
                w[q * 4 + 2] = _mm_unpacklo_epi64(t1, t3);
                w[q * 4 + 3] = _mm_unpackhi_epi64(t1, t3);
            }

            let mut a = ha_v;
            let mut b = hb_v;
            let mut c = hc_v;
            let mut d = hd_v;

            macro_rules! step128_vl {
                ($aa:ident, $bb:ident, $cc:ident, $dd:ident, $wi:expr, $k:expr, $s:literal, $imm:literal) => {
                    let ak = _mm_add_epi32($aa, _mm_set1_epi32($k as i32));
                    let akw = _mm_add_epi32(ak, w[$wi]);
                    let f = _mm_ternarylogic_epi32::<$imm>($bb, $cc, $dd);
                    $aa = _mm_add_epi32(akw, f);
                    $aa = _mm_rol_epi32::<$s>($aa);
                    $aa = _mm_add_epi32($aa, $bb);
                };
            }
            md5_schedule!(step128_vl, a, b, c, d);

            ha_v = _mm_add_epi32(ha_v, a);
            hb_v = _mm_add_epi32(hb_v, b);
            hc_v = _mm_add_epi32(hc_v, c);
            hd_v = _mm_add_epi32(hd_v, d);
            byte_off += 64;
        }

        *ha = ha_v;
        *hb = hb_v;
        *hc = hc_v;
        *hd = hd_v;
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn init_states_16() -> (__m512i, __m512i, __m512i, __m512i) {
        (
            _mm512_set1_epi32(INIT_STATE[0] as i32),
            _mm512_set1_epi32(INIT_STATE[1] as i32),
            _mm512_set1_epi32(INIT_STATE[2] as i32),
            _mm512_set1_epi32(INIT_STATE[3] as i32),
        )
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn write_digests_16(
        out: &mut [[u8; 16]],
        active: usize,
        va: __m512i,
        vb: __m512i,
        vc: __m512i,
        vd: __m512i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_16_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 16];
        let p = tmp.as_mut_ptr() as *mut __m512i;
        _mm512_storeu_si512(p, r0);
        _mm512_storeu_si512(p.add(1), r1);
        _mm512_storeu_si512(p.add(2), r2);
        _mm512_storeu_si512(p.add(3), r3);
        out[..active].copy_from_slice(&tmp[..active]);
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn write_digests_and_crc_16(
        out: &mut [(Md5Hash, Crc32Value)],
        active: usize,
        va: __m512i,
        vb: __m512i,
        vc: __m512i,
        vd: __m512i,
        crcs: [crc32fast::Hasher; 16],
    ) {
        let [r0, r1, r2, r3] = transpose_states_16_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 16];
        let p = tmp.as_mut_ptr() as *mut __m512i;
        _mm512_storeu_si512(p, r0);
        _mm512_storeu_si512(p.add(1), r1);
        _mm512_storeu_si512(p.add(2), r2);
        _mm512_storeu_si512(p.add(3), r3);
        for (i, crc) in crcs.into_iter().enumerate().take(active) {
            out[i] = (Md5Hash::new(tmp[i]), Crc32Value::new(crc.finalize()));
        }
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn init_states_4_vl() -> (__m128i, __m128i, __m128i, __m128i) {
        (
            _mm_set1_epi32(INIT_STATE[0] as i32),
            _mm_set1_epi32(INIT_STATE[1] as i32),
            _mm_set1_epi32(INIT_STATE[2] as i32),
            _mm_set1_epi32(INIT_STATE[3] as i32),
        )
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn write_digests_4_vl(
        out: &mut [[u8; 16]],
        active: usize,
        va: __m128i,
        vb: __m128i,
        vc: __m128i,
        vd: __m128i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_4_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 4];
        let p = tmp.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, r0);
        _mm_storeu_si128(p.add(1), r1);
        _mm_storeu_si128(p.add(2), r2);
        _mm_storeu_si128(p.add(3), r3);
        out[..active].copy_from_slice(&tmp[..active]);
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    pub(super) unsafe fn write_digests_and_crc_4_vl(
        out: &mut [(Md5Hash, Crc32Value)],
        active: usize,
        va: __m128i,
        vb: __m128i,
        vc: __m128i,
        vd: __m128i,
        crcs: [crc32fast::Hasher; 4],
    ) {
        let [r0, r1, r2, r3] = transpose_states_4_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 4];
        let p = tmp.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, r0);
        _mm_storeu_si128(p.add(1), r1);
        _mm_storeu_si128(p.add(2), r2);
        _mm_storeu_si128(p.add(3), r3);
        for (i, crc) in crcs.into_iter().enumerate().take(active) {
            out[i] = (Md5Hash::new(tmp[i]), Crc32Value::new(crc.finalize()));
        }
    }

    pub(super) use x86_avx2::{
        init_states as init_states_8, load_state_lanes as load_state_8,
        store_state_lanes as store_state_8, write_digests as write_digests_8,
        write_digests_and_crc as write_digests_and_crc_8,
    };
}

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
    if count == 0 {
        return;
    }
    let ptrs = std::array::from_fn(|i| blocks[i].as_ptr() as *const u8);
    let (mut ha, mut hb, mut hc, mut hd) = x86_avx512::load_state_16(states);
    x86_avx512::compress_ptrs_16(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, count);
    x86_avx512::store_state_16(states, ha, hb, hc, hd);
}

/// Compress `count` 64-byte MD5 blocks across 32 streams using interleaved 2x16 AVX-512F.
///
/// # Safety
/// Requires AVX-512F CPU support. Every slice in `blocks` must contain at least `count` blocks.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[target_feature(enable = "avx512f")]
pub unsafe fn compress_32x_blocks_avx512(
    states: &mut [[u32; 4]; 32],
    blocks: [&[[u8; 64]]; 32],
    count: usize,
) {
    if count == 0 {
        return;
    }
    let (s0, s1) = states.split_at_mut(16);
    let s0: &mut [[u32; 4]; 16] = s0.try_into().unwrap();
    let s1: &mut [[u32; 4]; 16] = s1.try_into().unwrap();
    let ptrs0 = std::array::from_fn(|i| blocks[i].as_ptr() as *const u8);
    let ptrs1 = std::array::from_fn(|i| blocks[16 + i].as_ptr() as *const u8);
    let (mut ha0, mut hb0, mut hc0, mut hd0) = x86_avx512::load_state_16(s0);
    let (mut ha1, mut hb1, mut hc1, mut hd1) = x86_avx512::load_state_16(s1);
    x86_avx512::compress_ptrs_32(
        &mut ha0, &mut hb0, &mut hc0, &mut hd0, &mut ha1, &mut hb1, &mut hc1, &mut hd1, ptrs0,
        ptrs1, count,
    );
    x86_avx512::store_state_16(s0, ha0, hb0, hc0, hd0);
    x86_avx512::store_state_16(s1, ha1, hb1, hc1, hd1);
}

/// Compress `count` 64-byte MD5 blocks across 8 streams using AVX-512VL (`__m256i`).
///
/// # Safety
/// Requires AVX-512F + AVX-512VL CPU support. Every slice in `blocks` must contain at least `count` blocks.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn compress_8x_blocks_avx512vl(
    states: &mut [[u32; 4]; 8],
    blocks: [&[[u8; 64]]; 8],
    count: usize,
) {
    if count == 0 {
        return;
    }
    let ptrs = std::array::from_fn(|i| blocks[i].as_ptr() as *const u8);
    let (mut ha, mut hb, mut hc, mut hd) = x86_avx512::load_state_8(states);
    x86_avx512::compress_ptrs_8_vl(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, count);
    x86_avx512::store_state_8(states, ha, hb, hc, hd);
}

/// Compress `count` 64-byte MD5 blocks across 4 streams using AVX-512VL (`__m128i`).
///
/// # Safety
/// Requires AVX-512F + AVX-512VL CPU support. Every slice in `blocks` must contain at least `count` blocks.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn compress_4x_blocks_avx512vl(
    states: &mut [[u32; 4]; 4],
    blocks: [&[[u8; 64]]; 4],
    count: usize,
) {
    if count == 0 {
        return;
    }
    let ptrs = std::array::from_fn(|i| blocks[i].as_ptr() as *const u8);
    let (mut ha, mut hb, mut hc, mut hd) = x86_avx512::load_state_4_vl(states);
    x86_avx512::compress_ptrs_4_vl(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, count);
    x86_avx512::store_state_4_vl(states, ha, hb, hc, hd);
}

// ============================================================================
// x86_64 AVX2 8-way MD5
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_avx2 {
    use super::INIT_STATE;
    use crate::domain::{Crc32Value, Md5Hash};
    use std::arch::x86_64::*;

    #[repr(C, align(32))]
    struct Align32U32([u32; 8]);

    const fn splat8(v: u32) -> Align32U32 {
        Align32U32([v; 8])
    }

    /// Pre-splatted MD5 round constants aligned to 32 bytes for indexed memory
    /// operands (`vpaddd disp(%reg), %ymmW, %ymmT`) without spilling 64
    /// broadcasts onto the stack. Indices `48..64` store `K[t].wrapping_sub(1)`
    /// for `I(b, c, d) = -(c ^ (~b & d)) - 1`, and index `64` holds the
    /// `rotl 16` byte-shuffle mask for `vpshufb`.
    static MD5_K_AVX2: [Align32U32; 65] = [
        // Round 1
        splat8(0xd76a_a478),
        splat8(0xe8c7_b756),
        splat8(0x2420_70db),
        splat8(0xc1bd_ceee),
        splat8(0xf57c_0faf),
        splat8(0x4787_c62a),
        splat8(0xa830_4613),
        splat8(0xfd46_9501),
        splat8(0x6980_98d8),
        splat8(0x8b44_f7af),
        splat8(0xffff_5bb1),
        splat8(0x895c_d7be),
        splat8(0x6b90_1122),
        splat8(0xfd98_7193),
        splat8(0xa679_438e),
        splat8(0x49b4_0821),
        // Round 2
        splat8(0xf61e_2562),
        splat8(0xc040_b340),
        splat8(0x265e_5a51),
        splat8(0xe9b6_c7aa),
        splat8(0xd62f_105d),
        splat8(0x0244_1453),
        splat8(0xd8a1_e681),
        splat8(0xe7d3_fbc8),
        splat8(0x21e1_cde6),
        splat8(0xc337_07d6),
        splat8(0xf4d5_0d87),
        splat8(0x455a_14ed),
        splat8(0xa9e3_e905),
        splat8(0xfcef_a3f8),
        splat8(0x676f_02d9),
        splat8(0x8d2a_4c8a),
        // Round 3
        splat8(0xfffa_3942),
        splat8(0x8771_f681),
        splat8(0x6d9d_6122),
        splat8(0xfde5_380c),
        splat8(0xa4be_ea44),
        splat8(0x4bde_cfa9),
        splat8(0xf6bb_4b60),
        splat8(0xbebf_bc70),
        splat8(0x289b_7ec6),
        splat8(0xeaa1_27fa),
        splat8(0xd4ef_3085),
        splat8(0x0488_1d05),
        splat8(0xd9d4_d039),
        splat8(0xe6db_99e5),
        splat8(0x1fa2_7cf8),
        splat8(0xc4ac_5665),
        // Round 4: K[t] - 1 mod 2^32
        splat8(0xf429_2244u32.wrapping_sub(1)),
        splat8(0x432a_ff97u32.wrapping_sub(1)),
        splat8(0xab94_23a7u32.wrapping_sub(1)),
        splat8(0xfc93_a039u32.wrapping_sub(1)),
        splat8(0x655b_59c3u32.wrapping_sub(1)),
        splat8(0x8f0c_cc92u32.wrapping_sub(1)),
        splat8(0xffef_f47du32.wrapping_sub(1)),
        splat8(0x8584_5dd1u32.wrapping_sub(1)),
        splat8(0x6fa8_7e4fu32.wrapping_sub(1)),
        splat8(0xfe2c_e6e0u32.wrapping_sub(1)),
        splat8(0xa301_4314u32.wrapping_sub(1)),
        splat8(0x4e08_11a1u32.wrapping_sub(1)),
        splat8(0xf753_7e82u32.wrapping_sub(1)),
        splat8(0xbd3a_f235u32.wrapping_sub(1)),
        splat8(0x2ad7_d2bbu32.wrapping_sub(1)),
        splat8(0xeb86_d391u32.wrapping_sub(1)),
        Align32U32([
            u32::from_le_bytes([2, 3, 0, 1]),
            u32::from_le_bytes([6, 7, 4, 5]),
            u32::from_le_bytes([10, 11, 8, 9]),
            u32::from_le_bytes([14, 15, 12, 13]),
            u32::from_le_bytes([2, 3, 0, 1]),
            u32::from_le_bytes([6, 7, 4, 5]),
            u32::from_le_bytes([10, 11, 8, 9]),
            u32::from_le_bytes([14, 15, 12, 13]),
        ]),
    ];

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn load_state_lanes(
        states: &[[u32; 4]; 8],
    ) -> (__m256i, __m256i, __m256i, __m256i) {
        let p = states.as_ptr() as *const __m128i;
        let r0 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p)),
            _mm_loadu_si128(p.add(4)),
        );
        let r1 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(1))),
            _mm_loadu_si128(p.add(5)),
        );
        let r2 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(2))),
            _mm_loadu_si128(p.add(6)),
        );
        let r3 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(3))),
            _mm_loadu_si128(p.add(7)),
        );

        let t0 = _mm256_unpacklo_epi32(r0, r1);
        let t1 = _mm256_unpackhi_epi32(r0, r1);
        let t2 = _mm256_unpacklo_epi32(r2, r3);
        let t3 = _mm256_unpackhi_epi32(r2, r3);

        (
            _mm256_unpacklo_epi64(t0, t2),
            _mm256_unpackhi_epi64(t0, t2),
            _mm256_unpacklo_epi64(t1, t3),
            _mm256_unpackhi_epi64(t1, t3),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn transpose_states_aos(
        va: __m256i,
        vb: __m256i,
        vc: __m256i,
        vd: __m256i,
    ) -> [__m256i; 4] {
        let t0 = _mm256_unpacklo_epi32(va, vb);
        let t1 = _mm256_unpackhi_epi32(va, vb);
        let t2 = _mm256_unpacklo_epi32(vc, vd);
        let t3 = _mm256_unpackhi_epi32(vc, vd);

        [
            _mm256_unpacklo_epi64(t0, t2),
            _mm256_unpackhi_epi64(t0, t2),
            _mm256_unpacklo_epi64(t1, t3),
            _mm256_unpackhi_epi64(t1, t3),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn store_state_lanes(
        states: &mut [[u32; 4]; 8],
        va: __m256i,
        vb: __m256i,
        vc: __m256i,
        vd: __m256i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_aos(va, vb, vc, vd);
        let p = states.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, _mm256_castsi256_si128(r0));
        _mm_storeu_si128(p.add(4), _mm256_extracti128_si256::<1>(r0));
        _mm_storeu_si128(p.add(1), _mm256_castsi256_si128(r1));
        _mm_storeu_si128(p.add(5), _mm256_extracti128_si256::<1>(r1));
        _mm_storeu_si128(p.add(2), _mm256_castsi256_si128(r2));
        _mm_storeu_si128(p.add(6), _mm256_extracti128_si256::<1>(r2));
        _mm_storeu_si128(p.add(3), _mm256_castsi256_si128(r3));
        _mm_storeu_si128(p.add(7), _mm256_extracti128_si256::<1>(r3));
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
    pub(super) unsafe fn compress_ptrs(
        ha: &mut __m256i,
        hb: &mut __m256i,
        hc: &mut __m256i,
        hd: &mut __m256i,
        ptrs: [*const u8; 8],
        count: usize,
    ) {
        macro_rules! k256 {
            ($idx:literal) => {
                _mm256_load_si256(MD5_K_AVX2[$idx].0.as_ptr() as *const __m256i)
            };
        }
        macro_rules! rotl256 {
            (16, 16, $x:expr) => {
                _mm256_shuffle_epi8($x, k256!(64))
            };
            ($s:literal, $rs:literal, $x:expr) => {{
                let v = $x;
                _mm256_or_si256(_mm256_slli_epi32::<$s>(v), _mm256_srli_epi32::<$rs>(v))
            }};
        }
        macro_rules! f256 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $round:literal, $s:literal, $rs:literal) => {
                $a = _mm256_add_epi32($a, k256!($round));
                let cd = _mm256_xor_si256($c, $d);
                $a = _mm256_add_epi32($a, $w);
                let f = _mm256_xor_si256($d, _mm256_and_si256($b, cd));
                $a = _mm256_add_epi32($a, f);
                $a = rotl256!($s, $rs, $a);
                $a = _mm256_add_epi32($a, $b);
            };
        }
        macro_rules! g256 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $round:literal, $s:literal, $rs:literal) => {
                // Split ADD on mutually exclusive bitmasks (~d & c) and (b & d):
                // `(~d & c)` is independent of `b`, leaving only `and` + `add`
                // on the critical chain after `b`.
                $a = _mm256_add_epi32($a, k256!($round));
                let ndc = _mm256_andnot_si256($d, $c);
                $a = _mm256_add_epi32($a, $w);
                $a = _mm256_add_epi32($a, ndc);
                let bd = _mm256_and_si256($b, $d);
                $a = _mm256_add_epi32($a, bd);
                $a = rotl256!($s, $rs, $a);
                $a = _mm256_add_epi32($a, $b);
            };
        }
        macro_rules! h256 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $round:literal, $s:literal, $rs:literal) => {
                $a = _mm256_add_epi32($a, k256!($round));
                let cd = _mm256_xor_si256($c, $d);
                $a = _mm256_add_epi32($a, $w);
                let f = _mm256_xor_si256($b, cd);
                $a = _mm256_add_epi32($a, f);
                $a = rotl256!($s, $rs, $a);
                $a = _mm256_add_epi32($a, $b);
            };
        }
        macro_rules! i256 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $w:expr, $round:literal, $s:literal, $rs:literal) => {
                // I(b, c, d) = c ^ (b | ~d) = -(c ^ (~b & d)) - 1 (MD5_K_AVX2[$round] = K - 1).
                $a = _mm256_add_epi32($a, k256!($round));
                let nbd = _mm256_andnot_si256($b, $d);
                $a = _mm256_add_epi32($a, $w);
                let f = _mm256_xor_si256($c, nbd);
                $a = _mm256_sub_epi32($a, f);
                $a = rotl256!($s, $rs, $a);
                $a = _mm256_add_epi32($a, $b);
            };
        }

        let mut ha_v = *ha;
        let mut hb_v = *hb;
        let mut hc_v = *hc;
        let mut hd_v = *hd;

        let total_bytes = count * 64;
        let mut byte_off = 0usize;
        while byte_off < total_bytes {
            let lo_rows: [__m256i; 8] = [
                _mm256_loadu_si256(ptrs[0].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[1].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[2].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[3].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[4].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[5].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[6].add(byte_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[7].add(byte_off) as *const __m256i),
            ];
            let hi_off = byte_off + 32;
            let hi_rows: [__m256i; 8] = [
                _mm256_loadu_si256(ptrs[0].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[1].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[2].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[3].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[4].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[5].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[6].add(hi_off) as *const __m256i),
                _mm256_loadu_si256(ptrs[7].add(hi_off) as *const __m256i),
            ];
            let w_lo = transpose_8x8_u32(lo_rows);
            let w_hi = transpose_8x8_u32(hi_rows);
            let w = [
                w_lo[0], w_lo[1], w_lo[2], w_lo[3], w_lo[4], w_lo[5], w_lo[6], w_lo[7], w_hi[0],
                w_hi[1], w_hi[2], w_hi[3], w_hi[4], w_hi[5], w_hi[6], w_hi[7],
            ];

            let mut a = ha_v;
            let mut b = hb_v;
            let mut c = hc_v;
            let mut d = hd_v;

            f256!(a, b, c, d, w[0], 0, 7, 25);
            f256!(d, a, b, c, w[1], 1, 12, 20);
            f256!(c, d, a, b, w[2], 2, 17, 15);
            f256!(b, c, d, a, w[3], 3, 22, 10);
            f256!(a, b, c, d, w[4], 4, 7, 25);
            f256!(d, a, b, c, w[5], 5, 12, 20);
            f256!(c, d, a, b, w[6], 6, 17, 15);
            f256!(b, c, d, a, w[7], 7, 22, 10);
            f256!(a, b, c, d, w[8], 8, 7, 25);
            f256!(d, a, b, c, w[9], 9, 12, 20);
            f256!(c, d, a, b, w[10], 10, 17, 15);
            f256!(b, c, d, a, w[11], 11, 22, 10);
            f256!(a, b, c, d, w[12], 12, 7, 25);
            f256!(d, a, b, c, w[13], 13, 12, 20);
            f256!(c, d, a, b, w[14], 14, 17, 15);
            f256!(b, c, d, a, w[15], 15, 22, 10);

            g256!(a, b, c, d, w[1], 16, 5, 27);
            g256!(d, a, b, c, w[6], 17, 9, 23);
            g256!(c, d, a, b, w[11], 18, 14, 18);
            g256!(b, c, d, a, w[0], 19, 20, 12);
            g256!(a, b, c, d, w[5], 20, 5, 27);
            g256!(d, a, b, c, w[10], 21, 9, 23);
            g256!(c, d, a, b, w[15], 22, 14, 18);
            g256!(b, c, d, a, w[4], 23, 20, 12);
            g256!(a, b, c, d, w[9], 24, 5, 27);
            g256!(d, a, b, c, w[14], 25, 9, 23);
            g256!(c, d, a, b, w[3], 26, 14, 18);
            g256!(b, c, d, a, w[8], 27, 20, 12);
            g256!(a, b, c, d, w[13], 28, 5, 27);
            g256!(d, a, b, c, w[2], 29, 9, 23);
            g256!(c, d, a, b, w[7], 30, 14, 18);
            g256!(b, c, d, a, w[12], 31, 20, 12);

            h256!(a, b, c, d, w[5], 32, 4, 28);
            h256!(d, a, b, c, w[8], 33, 11, 21);
            h256!(c, d, a, b, w[11], 34, 16, 16);
            h256!(b, c, d, a, w[14], 35, 23, 9);
            h256!(a, b, c, d, w[1], 36, 4, 28);
            h256!(d, a, b, c, w[4], 37, 11, 21);
            h256!(c, d, a, b, w[7], 38, 16, 16);
            h256!(b, c, d, a, w[10], 39, 23, 9);
            h256!(a, b, c, d, w[13], 40, 4, 28);
            h256!(d, a, b, c, w[0], 41, 11, 21);
            h256!(c, d, a, b, w[3], 42, 16, 16);
            h256!(b, c, d, a, w[6], 43, 23, 9);
            h256!(a, b, c, d, w[9], 44, 4, 28);
            h256!(d, a, b, c, w[12], 45, 11, 21);
            h256!(c, d, a, b, w[15], 46, 16, 16);
            h256!(b, c, d, a, w[2], 47, 23, 9);

            i256!(a, b, c, d, w[0], 48, 6, 26);
            i256!(d, a, b, c, w[7], 49, 10, 22);
            i256!(c, d, a, b, w[14], 50, 15, 17);
            i256!(b, c, d, a, w[5], 51, 21, 11);
            i256!(a, b, c, d, w[12], 52, 6, 26);
            i256!(d, a, b, c, w[3], 53, 10, 22);
            i256!(c, d, a, b, w[10], 54, 15, 17);
            i256!(b, c, d, a, w[1], 55, 21, 11);
            i256!(a, b, c, d, w[8], 56, 6, 26);
            i256!(d, a, b, c, w[15], 57, 10, 22);
            i256!(c, d, a, b, w[6], 58, 15, 17);
            i256!(b, c, d, a, w[13], 59, 21, 11);
            i256!(a, b, c, d, w[4], 60, 6, 26);
            i256!(d, a, b, c, w[11], 61, 10, 22);
            i256!(c, d, a, b, w[2], 62, 15, 17);
            i256!(b, c, d, a, w[9], 63, 21, 11);

            ha_v = _mm256_add_epi32(ha_v, a);
            hb_v = _mm256_add_epi32(hb_v, b);
            hc_v = _mm256_add_epi32(hc_v, c);
            hd_v = _mm256_add_epi32(hd_v, d);
            byte_off += 64;
        }

        *ha = ha_v;
        *hb = hb_v;
        *hc = hc_v;
        *hd = hd_v;
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn init_states() -> (__m256i, __m256i, __m256i, __m256i) {
        (
            _mm256_set1_epi32(INIT_STATE[0] as i32),
            _mm256_set1_epi32(INIT_STATE[1] as i32),
            _mm256_set1_epi32(INIT_STATE[2] as i32),
            _mm256_set1_epi32(INIT_STATE[3] as i32),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn write_digests(
        out: &mut [[u8; 16]],
        active: usize,
        va: __m256i,
        vb: __m256i,
        vc: __m256i,
        vd: __m256i,
    ) {
        let [r0, r1, r2, r3] = transpose_states_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 8];
        let p = tmp.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, _mm256_castsi256_si128(r0));
        _mm_storeu_si128(p.add(4), _mm256_extracti128_si256::<1>(r0));
        _mm_storeu_si128(p.add(1), _mm256_castsi256_si128(r1));
        _mm_storeu_si128(p.add(5), _mm256_extracti128_si256::<1>(r1));
        _mm_storeu_si128(p.add(2), _mm256_castsi256_si128(r2));
        _mm_storeu_si128(p.add(6), _mm256_extracti128_si256::<1>(r2));
        _mm_storeu_si128(p.add(3), _mm256_castsi256_si128(r3));
        _mm_storeu_si128(p.add(7), _mm256_extracti128_si256::<1>(r3));
        out[..active].copy_from_slice(&tmp[..active]);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn write_digests_and_crc(
        out: &mut [(Md5Hash, Crc32Value)],
        active: usize,
        va: __m256i,
        vb: __m256i,
        vc: __m256i,
        vd: __m256i,
        crcs: [crc32fast::Hasher; 8],
    ) {
        let [r0, r1, r2, r3] = transpose_states_aos(va, vb, vc, vd);
        let mut tmp = [[0u8; 16]; 8];
        let p = tmp.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(p, _mm256_castsi256_si128(r0));
        _mm_storeu_si128(p.add(4), _mm256_extracti128_si256::<1>(r0));
        _mm_storeu_si128(p.add(1), _mm256_castsi256_si128(r1));
        _mm_storeu_si128(p.add(5), _mm256_extracti128_si256::<1>(r1));
        _mm_storeu_si128(p.add(2), _mm256_castsi256_si128(r2));
        _mm_storeu_si128(p.add(6), _mm256_extracti128_si256::<1>(r2));
        _mm_storeu_si128(p.add(3), _mm256_castsi256_si128(r3));
        _mm_storeu_si128(p.add(7), _mm256_extracti128_si256::<1>(r3));
        for (i, crc) in crcs.into_iter().enumerate().take(active) {
            out[i] = (Md5Hash::new(tmp[i]), Crc32Value::new(crc.finalize()));
        }
    }
}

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
    if count == 0 {
        return;
    }
    let ptrs = std::array::from_fn(|i| blocks[i].as_ptr() as *const u8);
    let (mut ha, mut hb, mut hc, mut hd) = x86_avx2::load_state_lanes(states);
    x86_avx2::compress_ptrs(&mut ha, &mut hb, &mut hc, &mut hd, ptrs, count);
    x86_avx2::store_state_lanes(states, ha, hb, hc, hd);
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
        let v = vld4q_u32(states.as_ptr() as *const u32);
        (v.0, v.1, v.2, v.3)
    }

    #[inline(always)]
    unsafe fn store_state_4(
        states: &mut [[u32; 4]; 4],
        va: uint32x4_t,
        vb: uint32x4_t,
        vc: uint32x4_t,
        vd: uint32x4_t,
    ) {
        vst4q_u32(
            states.as_mut_ptr() as *mut u32,
            uint32x4x4_t(va, vb, vc, vd),
        );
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
        if S == 16 {
            vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)))
        } else {
            vsriq_n_u32::<RS>(vshlq_n_u32::<S>(x), x)
        }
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
        for &count in &[1usize, 4, 8, 16, 21, 32, 35] {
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
        let blocks_owned: Vec<Vec<[u8; 64]>> = (0..32)
            .map(|lane| {
                (0..33)
                    .map(|blk| {
                        std::array::from_fn(|j| ((lane * 17 + blk * 53 + j * 13 + 7) & 0xFF) as u8)
                    })
                    .collect()
            })
            .collect();

        let non_iv: [[u32; 4]; 32] = std::array::from_fn(|lane| {
            [
                INIT_STATE[0].wrapping_add((lane as u32).wrapping_mul(0x1111_1111)),
                INIT_STATE[1].wrapping_add((lane as u32).wrapping_mul(0x2222_2222)),
                INIT_STATE[2].wrapping_add((lane as u32).wrapping_mul(0x3333_3333)),
                INIT_STATE[3].wrapping_add((lane as u32).wrapping_mul(0x4444_4444)),
            ]
        });

        for &blk_count in &[0usize, 1, 5, 33] {
            let mut expected = non_iv;
            for i in 0..32 {
                compress_1x_blocks(&mut expected[i], &blocks_owned[i][..blk_count]);
            }

            if std::arch::is_x86_feature_detected!("avx2") {
                let mut got8: [[u32; 4]; 8] = non_iv[..8].try_into().unwrap();
                let refs8: [&[[u8; 64]]; 8] =
                    std::array::from_fn(|i| &blocks_owned[i][..blk_count]);
                unsafe { compress_8x_blocks_avx2(&mut got8, refs8, blk_count) };
                assert_eq!(got8, expected[..8], "avx2 8x mismatch count={blk_count}");
            }

            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut got16: [[u32; 4]; 16] = non_iv[..16].try_into().unwrap();
                let refs16: [&[[u8; 64]]; 16] =
                    std::array::from_fn(|i| &blocks_owned[i][..blk_count]);
                unsafe { compress_16x_blocks_avx512(&mut got16, refs16, blk_count) };
                assert_eq!(
                    got16,
                    expected[..16],
                    "avx512f 16x mismatch count={blk_count}"
                );

                let mut got32 = non_iv;
                let refs32: [&[[u8; 64]]; 32] =
                    std::array::from_fn(|i| &blocks_owned[i][..blk_count]);
                unsafe { compress_32x_blocks_avx512(&mut got32, refs32, blk_count) };
                assert_eq!(got32, expected, "avx512f 32x mismatch count={blk_count}");
            }

            if avx512vl_supported() {
                let mut got8_vl: [[u32; 4]; 8] = non_iv[..8].try_into().unwrap();
                let refs8_vl: [&[[u8; 64]]; 8] =
                    std::array::from_fn(|i| &blocks_owned[i][..blk_count]);
                unsafe { compress_8x_blocks_avx512vl(&mut got8_vl, refs8_vl, blk_count) };
                assert_eq!(
                    got8_vl,
                    expected[..8],
                    "avx512vl 8x mismatch count={blk_count}"
                );

                let mut got4_vl: [[u32; 4]; 4] = non_iv[..4].try_into().unwrap();
                let refs4_vl: [&[[u8; 64]]; 4] =
                    std::array::from_fn(|i| &blocks_owned[i][..blk_count]);
                unsafe { compress_4x_blocks_avx512vl(&mut got4_vl, refs4_vl, blk_count) };
                assert_eq!(
                    got4_vl,
                    expected[..4],
                    "avx512vl 4x mismatch count={blk_count}"
                );
            }
        }
    }

    #[test]
    fn hash_many_covers_tail_thresholds_unaligned_and_multimegabyte() {
        use md5::{Digest, Md5};

        for &count in &[3usize, 5, 6, 7, 11, 12, 13, 15, 21, 31, 32, 35] {
            for &len in &[0usize, 1, 55, 56, 63, 64, 65, 128, 129, 2111] {
                // Deliberately unalign each slice by 1..=7 bytes.
                let backing: Vec<Vec<u8>> = (0..count)
                    .map(|s| sample_payload(len + (s % 7) + 1, s + 23))
                    .collect();
                let refs: Vec<&[u8]> = backing
                    .iter()
                    .enumerate()
                    .map(|(s, b)| {
                        let off = (s % 7) + 1;
                        &b[off..off + len]
                    })
                    .collect();
                let mut got_md5 = vec![[0u8; 16]; count];
                hash_many_equal_len(&refs, &mut got_md5);
                let mut got_both = vec![(Md5Hash::new([0u8; 16]), Crc32Value::new(0)); count];
                hash_many_equal_len_md5_and_crc(&refs, &mut got_both);

                for (i, &sl) in refs.iter().enumerate() {
                    let expected_md5: [u8; 16] = Md5::digest(sl).into();
                    let expected_crc = crc32fast::hash(sl);
                    assert_eq!(got_md5[i], expected_md5, "count={count} len={len} i={i}");
                    assert_eq!(
                        *got_both[i].0.as_bytes(),
                        expected_md5,
                        "both md5 count={count} len={len} i={i}"
                    );
                    assert_eq!(
                        got_both[i].1.as_u32(),
                        expected_crc,
                        "both crc count={count} len={len} i={i}"
                    );
                }
            }
        }

        // Multi-megabyte equal-length verification (covering 3-way and 17-way paths).
        let big_len = 1_048_641usize;
        for &count in &[3usize, 17] {
            let backing: Vec<Vec<u8>> = (0..count)
                .map(|s| sample_payload(big_len + s + 1, s + 99))
                .collect();
            let refs: Vec<&[u8]> = backing
                .iter()
                .enumerate()
                .map(|(s, b)| &b[s + 1..s + 1 + big_len])
                .collect();
            let mut got_both = vec![(Md5Hash::new([0u8; 16]), Crc32Value::new(0)); count];
            hash_many_equal_len_md5_and_crc(&refs, &mut got_both);
            for (i, &sl) in refs.iter().enumerate() {
                let expected_md5: [u8; 16] = Md5::digest(sl).into();
                let expected_crc = crc32fast::hash(sl);
                assert_eq!(*got_both[i].0.as_bytes(), expected_md5);
                assert_eq!(got_both[i].1.as_u32(), expected_crc);
            }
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
