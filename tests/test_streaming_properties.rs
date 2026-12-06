//! Property-based integration tests for streaming create, verify, repair,
//! batched `ChunkedSliceProvider::read_chunks_into`, and batched recovery packet validation.

use par2rs::checksum::compute_md5;
use par2rs::create::{CreateContextBuilder, RecoveryFileScheme};
use par2rs::domain::RecoverySetId;
use par2rs::packets::parse_packets_from_file_with_options;
use par2rs::par2_files::load_par2_packets;
use par2rs::repair::{
    repair_files, ActualDataSize, ChunkedSliceProvider, LogicalSliceSize,
    SilentReporter as SilentRepairReporter, SliceLocation, SliceProvider,
};
use par2rs::reporters::SilentVerificationReporter;
use par2rs::verify::{comprehensive_verify_packet_set, VerificationConfig};
use proptest::prelude::*;
use std::io::Write;
use tempfile::{NamedTempFile, TempDir};

fn prng_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    if s == 0 {
        s = 0xD1B5_4A32_D192_ED03;
    }
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s & 0xFF) as u8
        })
        .collect()
}

fn build_valid_recovery_packet(set_id: RecoverySetId, exponent: u32, payload: &[u8]) -> Vec<u8> {
    let total_len = 68u64 + payload.len() as u64;
    let mut body = Vec::with_capacity(36 + payload.len());
    body.extend_from_slice(set_id.as_bytes());
    body.extend_from_slice(b"PAR 2.0\0RecvSlic");
    body.extend_from_slice(&exponent.to_le_bytes());
    body.extend_from_slice(payload);
    let md5 = compute_md5(&body);

    let mut pkt = Vec::with_capacity(total_len as usize);
    pkt.extend_from_slice(b"PAR2\0PKT");
    pkt.extend_from_slice(&total_len.to_le_bytes());
    pkt.extend_from_slice(md5.as_bytes());
    pkt.extend_from_slice(&body);
    pkt
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Property: Parallel batched `ChunkedSliceProvider::read_chunks_into` produces the
    /// exact same byte counts and contents (including zero-padded tails and cached chunks)
    /// as sequential `read_chunk_into` calls across arbitrary slice layouts and thread counts.
    #[test]
    fn prop_chunked_slice_provider_batch_matches_single_reads(
        slice_words in 64usize..=512,
        file_count in 1usize..=3,
        slices_per_file in 1usize..=3,
        tail_actual_mod in 1usize..=512,
        chunk_words in 16usize..=256,
        req_specs in prop::collection::vec((0usize..32, 0usize..32), 1..=12),
        precache_first in any::<bool>(),
        threads in 1usize..=4,
        seed in any::<u64>(),
    ) {
        let slice_size = slice_words * 4;
        let chunk_len = (chunk_words * 4).min(slice_size);
        let mut backing_files = Vec::with_capacity(file_count);
        let mut provider = ChunkedSliceProvider::new(slice_size);
        let mut slice_idx = 0usize;

        for f in 0..file_count {
            let tail_actual = (tail_actual_mod % slice_size).max(1);
            let total_len = (slices_per_file - 1) * slice_size + tail_actual;
            let bytes = prng_bytes(total_len, seed.wrapping_add(f as u64 * 101));
            let mut tmp = NamedTempFile::new().unwrap();
            tmp.write_all(&bytes).unwrap();
            tmp.flush().unwrap();

            for s in 0..slices_per_file {
                let actual = if s + 1 == slices_per_file {
                    tail_actual
                } else {
                    slice_size
                };
                provider.add_slice(
                    slice_idx,
                    SliceLocation {
                        file_path: tmp.path().to_path_buf(),
                        offset: (s * slice_size) as u64,
                        actual_size: ActualDataSize::new(actual),
                        logical_size: LogicalSliceSize::new(slice_size),
                        expected_crc: None,
                    },
                );
                slice_idx += 1;
            }
            backing_files.push(tmp);
        }

        let total_slices = slice_idx;
        let max_chunks = slice_size.div_ceil(chunk_len);
        let requests: Vec<(usize, usize)> = req_specs
            .into_iter()
            .map(|(s, c)| {
                let s_idx = s % total_slices;
                let off = (c % max_chunks) * chunk_len;
                (s_idx, off.min(slice_size - 1))
            })
            .collect();

        if precache_first {
            let (s0, o0) = requests[0];
            let _ = provider.read_chunk(s0, o0, chunk_len).unwrap();
        }

        let mut batch_bufs: Vec<Vec<u8>> = (0..requests.len())
            .map(|_| vec![0xAAu8; chunk_len])
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let valid_counts = pool.install(|| {
            let mut dst_refs: Vec<&mut [u8]> =
                batch_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            provider.read_chunks_into(&requests, &mut dst_refs).unwrap()
        });

        for (i, &(s_idx, off)) in requests.iter().enumerate() {
            let mut single_buf = vec![0x55u8; chunk_len];
            let single_valid = provider.read_chunk_into(s_idx, off, &mut single_buf).unwrap();
            prop_assert_eq!(valid_counts[i], single_valid);
            prop_assert_eq!(&batch_bufs[i][..single_valid], &single_buf[..single_valid]);
        }
        drop(backing_files);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Property: Multi-chunk PAR2 creation, verification, corruption (up to recovery count),
    /// and multi-chunk repair roundtrip restores every source file byte-for-byte.
    #[test]
    fn prop_create_corrupt_verify_repair_roundtrip(
        file_sizes in prop::collection::vec(64usize..=6144, 1..=3),
        block_words in 64usize..=512,
        recovery_blocks in 1u32..=6,
        scheme_idx in 0u8..3,
        corrupt_positions in prop::collection::vec(0usize..1000, 1..=6),
        create_threads in 1u32..=3,
        repair_threads in 1usize..=3,
        repair_parallel in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let block_size = (block_words * 4) as u64;
        let scheme = match scheme_idx {
            0 => RecoveryFileScheme::Uniform,
            1 => RecoveryFileScheme::Variable,
            _ => RecoveryFileScheme::Limited,
        };

        let tmp = TempDir::new().unwrap();
        let par2_path = tmp.path().join("prop_roundtrip.par2");
        let mut src_paths = Vec::with_capacity(file_sizes.len());
        let mut originals = Vec::with_capacity(file_sizes.len());
        let mut block_map: Vec<(usize, usize)> = Vec::new(); // (file_idx, local_block_idx)

        for (f_idx, &len) in file_sizes.iter().enumerate() {
            let path = tmp.path().join(format!("data_{f_idx}.bin"));
            let data = prng_bytes(len, seed.wrapping_add((f_idx as u64 + 1) * 7919));
            std::fs::write(&path, &data).unwrap();
            let blk_cnt = len.div_ceil(block_size as usize);
            for b in 0..blk_cnt {
                block_map.push((f_idx, b));
            }
            src_paths.push(path);
            originals.push(data);
        }

        let mut ctx = CreateContextBuilder::new()
            .output_name(par2_path.to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths.clone())
            .block_size(block_size)
            .recovery_block_count(recovery_blocks)
            .recovery_file_scheme(scheme)
            .memory_limit(8 * 1024)
            .thread_count(create_threads)
            .quiet(true)
            .build()
            .unwrap();
        ctx.create().unwrap();

        // 1. Intact set verifies cleanly under both parallel and sequential configs.
        let par2_files: Vec<_> = ctx.output_files().iter().map(std::path::PathBuf::from).collect();
        let packet_set = load_par2_packets(&par2_files, true, false);
        let v_reporter = SilentVerificationReporter;
        for cfg in [
            VerificationConfig::new(0, true),
            VerificationConfig::new(1, false),
        ] {
            let res = comprehensive_verify_packet_set(&packet_set, &cfg, &v_reporter, tmp.path(), &[]);
            prop_assert_eq!(res.present_file_count, src_paths.len());
            prop_assert_eq!(res.missing_block_count, 0);
        }

        // 2. Corrupt distinct source blocks within recovery capacity.
        // Note: corrupting the full block immediately before a trailing partial block
        // also prevents Phase 2 from matching the partial tail (costing 2 recovery blocks).
        let mut corrupted_blocks = std::collections::BTreeSet::new();
        let mut lost_blocks = std::collections::BTreeSet::new();
        for pos in corrupt_positions {
            let global_b = pos % block_map.len();
            if corrupted_blocks.contains(&global_b) {
                continue;
            }
            let (f_idx, local_b) = block_map[global_b];
            let file_len = originals[f_idx].len();
            let file_blocks = file_len.div_ceil(block_size as usize);
            let has_partial_tail = file_len % block_size as usize != 0;
            let mut candidate_lost = lost_blocks.clone();
            candidate_lost.insert(global_b);
            if has_partial_tail && local_b + 2 == file_blocks {
                candidate_lost.insert(global_b + 1);
            }
            if candidate_lost.len() <= recovery_blocks as usize {
                corrupted_blocks.insert(global_b);
                lost_blocks = candidate_lost;
            }
        }
        if corrupted_blocks.is_empty() {
            // Fallback: corrupt the final block of file 0 (always costs exactly 1).
            let last_b = originals[0].len().div_ceil(block_size as usize) - 1;
            corrupted_blocks.insert(last_b);
        }

        let mut damaged = originals.clone();
        for &global_b in &corrupted_blocks {
            let (f_idx, local_b) = block_map[global_b];
            let byte_off = local_b * block_size as usize;
            let end = (byte_off + 16).min(damaged[f_idx].len());
            for b in &mut damaged[f_idx][byte_off..end] {
                *b ^= 0xA5;
            }
        }
        for (path, bytes) in src_paths.iter().zip(damaged.iter()) {
            std::fs::write(path, bytes).unwrap();
        }

        // 3. Repair with bounded memory and randomized threading restores exact bytes.
        let mut r_cfg = VerificationConfig::for_repair(repair_threads, repair_parallel);
        r_cfg.memory_limit = Some(4096);
        let (_repair_ctx, repair_res) = repair_files(
            par2_path.to_str().unwrap(),
            Box::new(SilentRepairReporter),
            &r_cfg,
        )
        .unwrap();
        prop_assert!(!repair_res.repaired_files().is_empty());

        for (path, orig) in src_paths.iter().zip(originals.iter()) {
            let restored = std::fs::read(path).unwrap();
            prop_assert_eq!(&restored, orig);
        }
    }

    /// Property: Batched recovery packet validation (`md5mb` + tail + fallback) accepts
    /// exactly the uncorrupted packets regardless of packet count, payload size, or corruption mask.
    #[test]
    fn prop_recovery_packet_batch_validation_matches_expected_valid_count(
        pkt_count in 1usize..=18,
        large_payload in any::<bool>(),
        corrupt_mask in any::<u32>(),
        threads in 1usize..=3,
        seed in any::<u64>(),
    ) {
        let payload_len = if large_payload { 68 * 1024 } else { 512 };
        let set_id = RecoverySetId::new([0x3C; 16]);
        let mut file_bytes = Vec::new();
        let mut expected_valid = 0usize;

        for exp in 0..pkt_count {
            let payload = prng_bytes(payload_len, seed.wrapping_add(exp as u64 * 997));
            let mut pkt = build_valid_recovery_packet(set_id, exp as u32, &payload);
            let corrupt = ((corrupt_mask >> (exp % 32)) & 1) == 1;
            if corrupt {
                let last = pkt.len() - 1;
                pkt[last] ^= 0xFF;
            } else {
                expected_valid += 1;
            }
            file_bytes.extend_from_slice(&pkt);
        }

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();
        tmp.flush().unwrap();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (_packets, got_valid) = pool
            .install(|| parse_packets_from_file_with_options(tmp.path(), false))
            .unwrap();
        prop_assert_eq!(got_valid, expected_valid);
    }
}
