//! Regression tests for parallel cache-tiled Reed-Solomon repair across
//! single-chunk, multi-chunk, varying slice sizes, and varying missing counts.

use par2rs::create::CreateContextBuilder;
use par2rs::domain::{Md5Hash, RecoverySetId};
use par2rs::reed_solomon::codec::ReconstructionEngine;
use par2rs::reed_solomon::RecoveryBlockEncoder;
use par2rs::repair::{
    repair_files, ActualDataSize, ChunkedSliceProvider, LogicalSliceSize, RecoverySliceProvider,
    RepairResult, SilentReporter, SliceLocation,
};
use par2rs::verify::VerificationConfig;
use par2rs::{RecoverySliceMetadata, RecoverySlicePacket};
use rustc_hash::FxHashMap as HashMap;
use std::fs;
use std::io::{Cursor, Write};
use std::path::Path;
use tempfile::TempDir;

fn deterministic_bytes(seed: usize, len: usize) -> Vec<u8> {
    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
    (0..len)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ i as u64);
            (state >> 24) as u8
        })
        .collect()
}

fn verify_tiled_reconstruction_case(
    slice_size: usize,
    total_slices: usize,
    missing_indices: &[usize],
    chunk_sizes: &[usize],
) {
    let dir = TempDir::new().unwrap();
    let num_missing = missing_indices.len();

    // Generate deterministic original slices; make the final slice partial (actual < logical)
    // when slice_size >= 16 to exercise zero-padding alongside full slices.
    let last_actual = if slice_size >= 16 {
        slice_size - 7
    } else {
        slice_size
    };
    let mut original_slices: Vec<Vec<u8>> = (0..total_slices)
        .map(|idx| {
            if idx == total_slices - 1 && !missing_indices.contains(&idx) {
                let mut slice = deterministic_bytes(idx + 1, last_actual);
                slice.resize(slice_size, 0);
                slice
            } else {
                deterministic_bytes(idx + 1, slice_size)
            }
        })
        .collect();

    let slice_refs: Vec<&[u8]> = original_slices.iter().map(Vec::as_slice).collect();
    let encoder = RecoveryBlockEncoder::new(slice_size, total_slices);

    // Use non-zero starting exponent for one of the recovery blocks to test non-trivial matrices.
    let exponents: Vec<u32> = (0..num_missing as u32).map(|i| i + 1).collect();
    let mut recovery_packets = Vec::with_capacity(num_missing);
    let mut recovery_provider = RecoverySliceProvider::new(slice_size);

    for (pos, &exp) in exponents.iter().enumerate() {
        let rec_data = encoder
            .encode_recovery_block(exp as u16, &slice_refs)
            .unwrap();
        let rec_path = dir.path().join(format!("rec_{pos}.bin"));
        fs::write(&rec_path, &rec_data).unwrap();

        let metadata = RecoverySliceMetadata::from_file(
            exp,
            RecoverySetId::new([0u8; 16]),
            rec_path,
            0,
            slice_size,
        );
        recovery_provider.add_recovery_metadata(exp as usize, metadata);

        recovery_packets.push(RecoverySlicePacket {
            length: 68 + slice_size as u64,
            md5: Md5Hash::new([0u8; 16]),
            set_id: RecoverySetId::new([0u8; 16]),
            type_of_packet: *b"PAR 2.0\0RecvSlic",
            exponent: exp,
            recovery_data: rec_data,
        });
    }

    let engine = ReconstructionEngine::new(slice_size, total_slices, recovery_packets);

    // Verify reconstruct_missing_slices_global matches exact original bytes.
    let present_map: HashMap<usize, Vec<u8>> = (0..total_slices)
        .filter(|idx| !missing_indices.contains(idx))
        .map(|idx| (idx, original_slices[idx].clone()))
        .collect();
    let global_res =
        engine.reconstruct_missing_slices_global(&present_map, missing_indices, total_slices);
    assert!(
        global_res.success,
        "global reconstruction failed for slice_size={slice_size}, missing={missing_indices:?}: {:?}",
        global_res.error_message
    );
    for &missing_idx in missing_indices {
        assert_eq!(
            global_res.reconstructed_slices.get(&missing_idx).unwrap(),
            &original_slices[missing_idx],
            "global mismatch at slice_size={slice_size}, slice={missing_idx}"
        );
    }

    // Verify reconstruct_missing_slices_chunked across single-chunk and multi-chunk sizes.
    let data_path = dir.path().join("present_slices.bin");
    {
        let mut data_file = fs::File::create(&data_path).unwrap();
        for (idx, slice) in original_slices.iter().enumerate() {
            if idx == total_slices - 1 && !missing_indices.contains(&idx) {
                data_file.write_all(&slice[..last_actual]).unwrap();
            } else {
                data_file.write_all(slice).unwrap();
            }
        }
    }

    for &chunk_size in chunk_sizes {
        let mut input_provider = ChunkedSliceProvider::new(slice_size);
        let mut file_offset = 0u64;
        for idx in 0..total_slices {
            let actual_len = if idx == total_slices - 1 && !missing_indices.contains(&idx) {
                last_actual
            } else {
                slice_size
            };
            if !missing_indices.contains(&idx) {
                input_provider.add_slice(
                    idx,
                    SliceLocation {
                        file_path: data_path.clone(),
                        offset: file_offset,
                        actual_size: ActualDataSize::new(actual_len),
                        logical_size: LogicalSliceSize::new(slice_size),
                        expected_crc: None,
                    },
                );
            }
            file_offset += actual_len as u64;
        }

        let mut output_writers: HashMap<usize, Cursor<Vec<u8>>> = missing_indices
            .iter()
            .map(|&idx| (idx, Cursor::new(Vec::with_capacity(slice_size))))
            .collect();

        let res = engine.reconstruct_missing_slices_chunked(
            &mut input_provider,
            &recovery_provider,
            missing_indices,
            &mut output_writers,
            chunk_size,
        );
        assert!(
            res.success,
            "chunked reconstruction failed (slice_size={slice_size}, chunk_size={chunk_size}, missing={missing_indices:?}): {:?}",
            res.error_message
        );

        for &missing_idx in missing_indices {
            let actual = output_writers.remove(&missing_idx).unwrap().into_inner();
            assert_eq!(
                actual, original_slices[missing_idx],
                "chunked mismatch (slice_size={slice_size}, chunk_size={chunk_size}, slice={missing_idx})"
            );
        }
    }

    // Silence unused mut warning if we ever adjust slices.
    original_slices.clear();
}

#[test]
fn tiled_chunked_reconstruction_matches_original_across_sizes_and_missing_counts() {
    let total_slices = 35;
    let missing_sets: &[&[usize]] = &[
        &[0],
        &[3, 19],
        &[1, 14, 34],
        &[
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
        ],
    ];

    let slice_cases: &[(usize, &[usize])] = &[
        (128, &[128, 64]),
        (516, &[516, 256]),
        (1024, &[1024, 512]),
        (1028, &[1028, 512]),
        (2052, &[2052, 1028, 512]),
        (4096, &[4096, 1024]),
        (16388, &[16388, 4096, 1500]),
    ];

    for &(slice_size, chunk_sizes) in slice_cases {
        for &missing in missing_sets {
            verify_tiled_reconstruction_case(slice_size, total_slices, missing, chunk_sizes);
        }
    }
}

fn create_par2_set(dir: &Path, block_size: u64, recovery_blocks: u32, files: &[(&str, Vec<u8>)]) {
    let mut paths = Vec::with_capacity(files.len());
    for (name, data) in files {
        let path = dir.join(name);
        fs::write(&path, data).unwrap();
        paths.push(path);
    }

    let par2_path = dir.join("dataset.par2");
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().unwrap())
        .source_files(paths)
        .block_size(block_size)
        .recovery_block_count(recovery_blocks)
        .reporter(reporter)
        .build()
        .unwrap();
    ctx.create().unwrap();
}

#[test]
fn end_to_end_multifile_repair_single_and_multi_chunk_matches_exact_bytes() {
    let file_specs: [(&str, usize); 5] = [
        ("alpha.bin", 4096),
        ("beta.bin", 10240),
        ("gamma.bin", 7777),
        ("delta.bin", 16384),
        ("epsilon.bin", 5555),
    ];

    let originals: Vec<(&str, Vec<u8>)> = file_specs
        .iter()
        .enumerate()
        .map(|(idx, &(name, size))| (name, deterministic_bytes(idx + 100, size)))
        .collect();

    let configs: &[(u64, Option<usize>, usize, bool)] = &[
        // (block_size, memory_limit, threads, parallel)
        (1024, None, 0, true),        // single-chunk, auto threads
        (1024, Some(512), 2, true),   // multi-chunk (2 chunks/slice), 2 threads
        (2048, Some(1024), 1, false), // multi-chunk, single-threaded
        (4096, None, 4, true),        // single-chunk, 4 threads
    ];

    for &(block_size, memory_limit, threads, parallel) in configs {
        let dir = TempDir::new().unwrap();
        create_par2_set(dir.path(), block_size, 12, &originals);

        // Delete one complete file and corrupt slices in two others.
        fs::remove_file(dir.path().join("gamma.bin")).unwrap();

        let beta_path = dir.path().join("beta.bin");
        let mut beta_corrupt = fs::read(&beta_path).unwrap();
        beta_corrupt[block_size as usize..block_size as usize + 64].fill(0xAA);
        fs::write(&beta_path, &beta_corrupt).unwrap();

        let eps_path = dir.path().join("epsilon.bin");
        let mut eps_corrupt = fs::read(&eps_path).unwrap();
        let tail_start = eps_corrupt.len().saturating_sub(128);
        eps_corrupt[tail_start..].fill(0x55);
        fs::write(&eps_path, &eps_corrupt).unwrap();

        let par2_path = dir.path().join("dataset.par2");
        let mut verify_config = VerificationConfig::new(threads, parallel);
        verify_config.memory_limit = memory_limit;

        let (_ctx, result) = repair_files(
            par2_path.to_str().unwrap(),
            Box::new(SilentReporter),
            &verify_config,
        )
        .unwrap();

        match result {
            RepairResult::Success { files_repaired, .. } => {
                assert_eq!(files_repaired, 3);
            }
            other => panic!(
                "expected RepairResult::Success for block_size={block_size}, memory_limit={memory_limit:?}, got {other:?}"
            ),
        }

        for (name, expected_bytes) in &originals {
            let actual_bytes = fs::read(dir.path().join(name)).unwrap();
            assert_eq!(
                &actual_bytes, expected_bytes,
                "byte mismatch in {name} (block_size={block_size}, memory_limit={memory_limit:?})"
            );
        }
    }
}
