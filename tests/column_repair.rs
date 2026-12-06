//! Integration and property tests for sub-slice column repair.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use par2rs::checksum::{
    compute_block_checksums, compute_block_checksums_padded, compute_md5, compute_md5_bytes,
};
use par2rs::create::{CreateContextBuilder, RecoveryFileScheme, SilentCreateReporter};
use par2rs::domain::{
    BlockCount, BlockSize, FileId, FileSize, GlobalSliceIndex, Md5Hash, RecoverySetId,
};
use par2rs::packets::InputFileSliceChecksumPacket;
use par2rs::par2_files::{collect_par2_files, load_par2_packets, parse_recovery_slice_metadata};
use par2rs::reed_solomon::RecoveryBlockEncoder;
use par2rs::repair::{
    column_repair_need, execute_column_repair, plan_column_repair, ColumnFileAccess,
    ColumnRepairOptions, DamageMap, DiskFileAccess, FileInfo, MemoryFileAccess, RecoveryDataLoader,
    RecoverySetInfo, RepairContext, RepairError,
};
use par2rs::reporters::SilentVerificationReporter;
use par2rs::verify::{
    comprehensive_verify_packet_set, FileStatus as VerifyFileStatus, VerificationConfig,
};
use par2rs::RecoverySliceMetadata;
use proptest::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Helpers for building in-memory and on-disk recovery sets
// ---------------------------------------------------------------------------

struct MemoryRecoveryLoader {
    data: Vec<u8>,
}

impl RecoveryDataLoader for MemoryRecoveryLoader {
    fn load_data(&self) -> io::Result<Vec<u8>> {
        Ok(self.data.clone())
    }

    fn load_chunk(&self, chunk_offset: usize, chunk_size: usize) -> io::Result<Vec<u8>> {
        if chunk_offset >= self.data.len() {
            return Ok(Vec::new());
        }
        let end = (chunk_offset + chunk_size).min(self.data.len());
        Ok(self.data[chunk_offset..end].to_vec())
    }

    fn load_chunk_into(&self, chunk_offset: usize, dst: &mut [u8]) -> io::Result<usize> {
        if chunk_offset >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - chunk_offset).min(dst.len());
        dst[..n].copy_from_slice(&self.data[chunk_offset..chunk_offset + n]);
        Ok(n)
    }

    fn data_size(&self) -> usize {
        self.data.len()
    }
}

fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u8
        })
        .collect()
}

fn build_in_memory_set(
    slice_size: u64,
    files: &[(&str, Vec<u8>)],
    exponents: &[u32],
) -> (RecoverySetInfo, Vec<(FileId, Vec<u8>)>, MemoryFileAccess) {
    let set_id = RecoverySetId::new([0x42; 16]);
    let mut file_infos = Vec::with_capacity(files.len());
    let mut file_slice_checksums = HashMap::default();
    let mut padded_slices: Vec<Vec<u8>> = Vec::new();
    let mut originals = Vec::with_capacity(files.len());
    let mut access = MemoryFileAccess::new();

    let mut global_offset = 0usize;
    for (idx, (name, bytes)) in files.iter().enumerate() {
        let mut id_bytes = compute_md5_bytes(name.as_bytes());
        id_bytes[0] ^= idx as u8;
        let file_id = FileId::new(id_bytes);
        let len = bytes.len() as u64;
        let slice_count = len.div_ceil(slice_size) as usize;
        let md5_hash = compute_md5(bytes);
        let md5_16k = compute_md5(&bytes[..bytes.len().min(16 * 1024)]);

        let mut checksums = Vec::with_capacity(slice_count);
        for local in 0..slice_count {
            let start = local * slice_size as usize;
            let end = (start + slice_size as usize).min(bytes.len());
            let slice_bytes = &bytes[start..end];
            let pair = if slice_bytes.len() == slice_size as usize {
                compute_block_checksums(slice_bytes)
            } else {
                compute_block_checksums_padded(slice_bytes, slice_size as usize)
            };
            checksums.push(pair);

            let mut padded = vec![0u8; slice_size as usize];
            padded[..slice_bytes.len()].copy_from_slice(slice_bytes);
            padded_slices.push(padded);
        }

        file_infos.push(FileInfo {
            file_id,
            file_name: (*name).to_string(),
            file_length: FileSize::new(len),
            md5_hash,
            md5_16k,
            slice_count: BlockCount::new(slice_count as u32),
            global_slice_offset: GlobalSliceIndex::new(global_offset),
        });

        file_slice_checksums.insert(
            file_id,
            InputFileSliceChecksumPacket {
                length: 64 + 16 + (slice_count as u64) * 20,
                md5: Md5Hash::new([0; 16]),
                set_id,
                file_id,
                slice_checksums: checksums,
            },
        );

        access.insert(file_id, bytes.clone());
        originals.push((file_id, bytes.clone()));
        global_offset += slice_count;
    }

    let encoder = RecoveryBlockEncoder::new(slice_size as usize, padded_slices.len());
    let slice_refs: Vec<&[u8]> = padded_slices.iter().map(Vec::as_slice).collect();
    let recovery_slices_metadata = exponents
        .iter()
        .map(|&exp| {
            let data = encoder
                .encode_recovery_block(exp as u16, &slice_refs)
                .expect("encode recovery block");
            RecoverySliceMetadata::new(exp, set_id, Arc::new(MemoryRecoveryLoader { data }))
        })
        .collect();

    let set = RecoverySetInfo {
        set_id,
        slice_size: BlockSize::new(slice_size),
        files: file_infos,
        recovery_slices_metadata,
        file_slice_checksums,
    };

    (set, originals, access)
}

fn corrupt_range(access: &mut MemoryFileAccess, file_id: FileId, range: Range<u64>, xor_mask: u8) {
    let mut data = access.get(file_id).expect("file exists").to_vec();
    let end = (range.end as usize).min(data.len());
    for b in &mut data[range.start as usize..end] {
        *b ^= xor_mask;
    }
    access.insert(file_id, data);
}

// ---------------------------------------------------------------------------
// Core sub-slice column repair tests
// ---------------------------------------------------------------------------

#[test]
fn four_disjoint_damaged_slices_repaired_with_one_recovery_block() {
    let slice = 1024u64;
    let file_len = (4 * slice + 500) as usize;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("payload.bin", deterministic_bytes(1, file_len))],
        &[0],
    );
    let (file_id, orig) = &originals[0];

    let mut damage = DamageMap::new();
    // 4 distinct slices corrupted at disjoint column ranges.
    let ranges = [
        0..200u64,
        slice + 200..slice + 500,
        2 * slice + 500..2 * slice + 850,
        3 * slice + 850..3 * slice + 1024,
    ];
    for r in &ranges {
        corrupt_range(&mut access, *file_id, r.clone(), 0x5A);
        damage.add_range(*file_id, r.clone());
    }

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(need.recovery_blocks, 1);
    assert_eq!(need.damaged_slices, 4);
    assert_eq!(need.rebuilt_bytes, 1024);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    assert_eq!(plan.recovery_exponents(), &[0]);
    assert_eq!(plan.damaged_slices().len(), 4);
    assert_eq!(plan.column_groups(), 4);

    let cost = plan.cost_estimate(None);
    assert!(cost.column_cost.is_some());
    assert_eq!(cost.standard_cost, None);
    assert!(!cost.prefer_standard_repair);

    let outcome = execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default())
        .expect("column repair succeeds with 1 recovery block for 4 disjoint damaged slices");

    assert_eq!(outcome.slices_rebuilt, 4);
    assert_eq!(outcome.recovery_blocks_read, 1);
    assert_eq!(outcome.bytes_written, 1024);
    assert_eq!(access.get(*file_id).unwrap(), orig.as_slice());
}

#[test]
fn overlapping_damage_across_multiple_files_exceeding_recovery_blocks() {
    let slice = 2048u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[
            ("alpha.dat", deterministic_bytes(10, 5000)),
            ("beta.dat", deterministic_bytes(20, 4096)),
            ("gamma.dat", deterministic_bytes(30, 3100)),
        ],
        &[0, 1], // Only 2 recovery blocks total!
    );

    let mut damage = DamageMap::new();
    // 6 damaged slices across 3 files, with at most 2 overlapping at any column:
    // alpha slice 0: [0..600)
    // alpha slice 1: [400..900)  (overlaps alpha slice 0 on [400..600))
    // beta slice 0:  [900..1500)
    // beta slice 1:  [1200..1800) (overlaps beta slice 0 on [1200..1500))
    // gamma slice 0: [1800..2048)
    // gamma slice 1: [0..350)    (overlaps alpha slice 0 on [0..350))
    let corruptions = [
        (originals[0].0, 0..600),
        (originals[0].0, slice + 400..slice + 900),
        (originals[1].0, 900..1500),
        (originals[1].0, slice + 1200..slice + 1800),
        (originals[2].0, 1800..2048),
        (originals[2].0, slice..slice + 350),
    ];
    for (fid, r) in corruptions {
        corrupt_range(&mut access, fid, r.clone(), 0xA3);
        damage.add_range(fid, r);
    }

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(need.recovery_blocks, 2);
    assert_eq!(need.damaged_slices, 6);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let outcome =
        execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();

    assert_eq!(outcome.slices_rebuilt, 6);
    assert_eq!(outcome.recovery_blocks_read, 2);
    for (fid, orig) in &originals {
        assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
    }
}

#[test]
fn odd_byte_offsets_lengths_coalescing_and_cross_slice_boundary() {
    let slice = 512u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[(
            "odd.bin",
            deterministic_bytes(77, (3 * slice + 123) as usize),
        )],
        &[0, 2],
    );
    let (file_id, orig) = &originals[0];

    let mut damage = DamageMap::new();
    // Single odd byte at offset 17..18 -> expands to [16..18).
    // Two ranges adjacent in word space: 100..103 (100..104) + 103..111 (102..112) -> [100..112).
    // Cross-slice odd range: (slice - 1)..(slice + 3) -> slice 0 [slice-2..slice) and slice 1 [0..4).
    // Final partial slice odd trailing byte: (orig.len() - 1)..orig.len() -> [122..124) in slice 3,
    // written back as 1 byte without growing the file past orig.len().
    let ranges = [
        17..18u64,
        100..103,
        103..111,
        slice - 1..slice + 3,
        (orig.len() as u64 - 1)..(orig.len() as u64),
    ];
    for r in &ranges {
        corrupt_range(&mut access, *file_id, r.clone(), 0xFF);
        damage.add_range(*file_id, r.clone());
    }

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let normalized = plan.normalized_ranges(*file_id);
    assert_eq!(
        normalized,
        vec![
            16..18,
            100..112,
            (slice - 2)..(slice + 4),
            (orig.len() as u64 - 1)..(orig.len() as u64),
        ]
    );

    let outcome =
        execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();
    assert_eq!(outcome.slices_rebuilt, 3);
    assert_eq!(access.get(*file_id).unwrap().len(), orig.len());
    assert_eq!(access.get(*file_id).unwrap(), orig.as_slice());
}

#[test]
fn missing_short_file_and_disjoint_partial_slice_with_one_recovery_block() {
    let slice = 1024u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[
            ("short_missing.bin", deterministic_bytes(11, 300)),
            ("second.bin", deterministic_bytes(22, 2048)),
        ],
        &[0], // Only 1 recovery block!
    );

    // Delete first file completely. Its width is 300 bytes ([0..300) of slice 0).
    access.remove(originals[0].0);
    // Corrupt second file at [300..650) in slice 0 and [650..1024) in slice 1 (all disjoint!).
    corrupt_range(&mut access, originals[1].0, 300..650, 0x3C);
    corrupt_range(&mut access, originals[1].0, slice + 650..slice + 1024, 0x3C);

    let mut damage = DamageMap::new();
    damage
        .add_missing_file(originals[0].0)
        .add_range(originals[1].0, 300..650)
        .add_range(originals[1].0, slice + 650..slice + 1024);

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(need.recovery_blocks, 1);
    assert_eq!(need.damaged_slices, 3);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();

    for (fid, orig) in &originals {
        assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
    }
}

#[test]
fn large_multi_unit_tiled_simd_and_sparse_exponents() {
    // Exercise > UNIT_BYTES (64 KiB) units, > READ_GAP coalescing, and > 16 slices
    // across tiled SIMD batch boundaries with non-zero sparse recovery exponents.
    let slice = 256 * 1024u64;
    let total_len = (18 * slice + 777) as usize;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("large.bin", deterministic_bytes(99, total_len))],
        &[1, 4, 7],
    );
    let (fid, orig) = &originals[0];

    let mut damage = DamageMap::new();
    // Slice 0: [0..140_000) (spans > 2 64 KiB units)
    // Slice 5: [100_000..220_000) (overlaps slice 0 on [100_000..140_000))
    // Slice 10: [220_000..260_000)
    // Slice 18 (partial tail, 777 bytes): [10..700) (overlaps slice 0 -> max 2 at any col)
    let ranges = [
        0..140_000u64,
        5 * slice + 100_000..5 * slice + 220_000,
        10 * slice + 220_000..10 * slice + 260_000,
        18 * slice + 10..18 * slice + 700,
    ];
    for r in &ranges {
        corrupt_range(&mut access, *fid, r.clone(), 0x7E);
        damage.add_range(*fid, r.clone());
    }

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(need.recovery_blocks, 2);
    assert_eq!(need.damaged_slices, 4);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    assert_eq!(plan.recovery_exponents(), &[1, 4]);

    execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}

#[test]
fn zero_damage_is_clean_noop() {
    let slice = 1024u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("clean.bin", deterministic_bytes(5, 2048))],
        &[], // Even with 0 recovery blocks!
    );
    let (fid, orig) = &originals[0];

    let mut damage = DamageMap::new();
    damage.add_range(*fid, 100..100); // empty range
    damage.add_range(*fid, 5000..6000); // past EOF
    damage.add_slice(*fid, 99); // past slice_count
    assert!(!damage.is_empty());

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(
        need,
        par2rs::ColumnRepairNeed {
            recovery_blocks: 0,
            damaged_slices: 0,
            rebuilt_bytes: 0,
        }
    );

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    assert!(plan.is_empty());

    let outcome =
        execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();
    assert_eq!(outcome.slices_rebuilt, 0);
    assert_eq!(outcome.bytes_written, 0);
    assert_eq!(outcome.writes, 0);
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}

#[test]
fn insufficient_recovery_at_overlapping_column_returns_error() {
    let slice = 1024u64;
    let (set, originals, _access) = build_in_memory_set(
        slice,
        &[("a.bin", deterministic_bytes(3, 3072))],
        &[0], // 1 recovery block
    );
    let fid = originals[0].0;

    let mut damage = DamageMap::new();
    // Overlapping on [100..200) -> needs 2 recovery blocks.
    damage.add_range(fid, 0..200);
    damage.add_range(fid, slice + 100..slice + 300);

    let err = plan_column_repair(&set, &damage, None).unwrap_err();
    assert!(
        matches!(
            err,
            RepairError::InsufficientRecovery {
                missing: 2,
                available: 1
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn under_reported_damage_fails_ifsc_and_commits_zero_writes() {
    let slice = 1024u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("unreported.bin", deterministic_bytes(44, 3072))],
        &[0],
    );
    let fid = originals[0].0;

    // Corrupt slice 0 [0..100) AND slice 1 [0..100), but only report slice 0!
    corrupt_range(&mut access, fid, 0..100, 0x11);
    corrupt_range(&mut access, fid, slice..slice + 100, 0x22);
    let before_repair = access.get(fid).unwrap().to_vec();

    let mut damage = DamageMap::new();
    damage.add_range(fid, 0..100);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let err = execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, RepairError::ReconstructionFailed(_)),
        "expected IFSC verification failure, got {err:?}"
    );
    // File must remain untouched!
    assert_eq!(access.get(fid).unwrap(), before_repair.as_slice());
}

#[test]
fn cost_estimate_prefers_standard_repair_for_whole_slice_damage() {
    let slice = 1024u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("whole.bin", deterministic_bytes(88, 4096))],
        &[0, 1],
    );
    let fid = originals[0].0;

    let mut damage = DamageMap::new();
    damage.add_slice(fid, 0).add_slice(fid, 2);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let est = plan.cost_estimate(None);
    assert!(est.column_cost.is_some());
    assert!(est.standard_cost.is_some());
    assert!(est.prefer_standard_repair);

    let err = execute_column_repair(
        &plan,
        &set,
        &mut access,
        &ColumnRepairOptions {
            fail_if_standard_cheaper: true,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, RepairError::ContextCreation(_)));
}

#[test]
fn tight_memory_limit_rereads_partial_slices_and_rejects_under_minimum() {
    let slice = 4096u64;
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("mem.bin", deterministic_bytes(55, (6 * slice) as usize))],
        &[0],
    );
    let fid = originals[0].0;

    let mut damage = DamageMap::new();
    let r0 = 0..128u64;
    let r1 = slice + 128..slice + 256;
    corrupt_range(&mut access, fid, r0.clone(), 0x81);
    corrupt_range(&mut access, fid, r1.clone(), 0x81);
    damage.add_range(fid, r0).add_range(fid, r1);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let min_mem = plan.memory_bytes();

    // Limit just above minimum: fits execution, but cannot retain both 4 KiB
    // partially damaged slices in RAM, so IFSC verification re-reads them.
    let tight_limit = min_mem as usize;
    let outcome = execute_column_repair(
        &plan,
        &set,
        &mut access,
        &ColumnRepairOptions {
            memory_limit: Some(tight_limit),
            threads: Some(2),
            fail_if_standard_cheaper: false,
        },
    )
    .unwrap();
    assert_eq!(outcome.damaged_slices_reread, 2);
    assert_eq!(access.get(fid).unwrap(), originals[0].1.as_slice());

    // Limit below minimum fails cleanly.
    let err = plan_column_repair(&set, &damage, Some(tight_limit.saturating_sub(1))).unwrap_err();
    assert!(matches!(err, RepairError::ContextCreation(_)));
}

#[test]
fn unknown_file_id_returns_missing_file_description() {
    let slice = 1024u64;
    let (set, _originals, _access) =
        build_in_memory_set(slice, &[("a.bin", deterministic_bytes(1, 1024))], &[0]);
    let mut damage = DamageMap::new();
    damage.add_range(FileId::new([0xAA; 16]), 0..10);

    let err = column_repair_need(&set, &damage).unwrap_err();
    assert!(matches!(err, RepairError::MissingFileDescription(_)));
}

#[test]
fn end_to_end_on_disk_par2_create_corrupt_column_repair_and_verify() {
    let dir = TempDir::new().unwrap();
    let file_a = dir.path().join("track_a.bin");
    let file_b = dir.path().join("track_b.bin");
    let orig_a = deterministic_bytes(101, 10_000);
    let orig_b = deterministic_bytes(202, 7_555);
    fs::write(&file_a, &orig_a).unwrap();
    fs::write(&file_b, &orig_b).unwrap();

    let par2_path = dir.path().join("archive.par2");
    let mut create_ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().unwrap())
        .source_files(vec![file_a.clone(), file_b.clone()])
        .block_size(2048)
        .recovery_block_count(2)
        .recovery_file_scheme(RecoveryFileScheme::Uniform)
        .reporter(Box::new(SilentCreateReporter))
        .build()
        .unwrap();
    create_ctx.create().unwrap();

    let par2_files = collect_par2_files(&par2_path);
    let packet_set = load_par2_packets(&par2_files, false, false);
    let metadata = parse_recovery_slice_metadata(&par2_files, false);
    let repair_ctx =
        RepairContext::new_with_metadata(packet_set.packets, metadata, dir.path().to_path_buf())
            .unwrap();
    let set = &repair_ctx.recovery_set;
    assert_eq!(set.recovery_slices_metadata.len(), 2);

    // Corrupt 5 slices across both files at <= 2 overlapping columns per position.
    let info_a = set
        .files
        .iter()
        .find(|f| f.file_name == "track_a.bin")
        .unwrap();
    let info_b = set
        .files
        .iter()
        .find(|f| f.file_name == "track_b.bin")
        .unwrap();

    let corrupt_on_disk = |path: &std::path::Path, ranges: &[Range<usize>]| {
        let mut bytes = fs::read(path).unwrap();
        for r in ranges {
            for b in &mut bytes[r.clone()] {
                *b ^= 0xD5;
            }
        }
        fs::write(path, bytes).unwrap();
    };
    corrupt_on_disk(
        &file_a,
        &[11..300, 2048 + 250..2048 + 600, 4096 + 600..4096 + 1100],
    );
    corrupt_on_disk(&file_b, &[1100..1800, 6144 + 600..6144 + 900]);

    let mut damage = DamageMap::new();
    damage
        .add_range(info_a.file_id, 11..300)
        .add_range(info_a.file_id, 2048 + 250..2048 + 600)
        .add_range(info_a.file_id, 4096 + 600..4096 + 1100)
        .add_range(info_b.file_id, 1100..1800)
        .add_range(info_b.file_id, 6144 + 600..6144 + 900);

    let need = column_repair_need(set, &damage).unwrap();
    assert_eq!(need.recovery_blocks, 2);
    assert_eq!(need.damaged_slices, 5);

    let plan = plan_column_repair(set, &damage, None).unwrap();
    let mut disk = DiskFileAccess::new(dir.path(), set);
    let outcome =
        execute_column_repair(&plan, set, &mut disk, &ColumnRepairOptions::default()).unwrap();
    drop(disk);

    assert_eq!(outcome.slices_rebuilt, 5);
    assert_eq!(fs::read(&file_a).unwrap(), orig_a);
    assert_eq!(fs::read(&file_b).unwrap(), orig_b);

    // Confirm full PAR2 verification now passes cleanly.
    let verify_packet_set = load_par2_packets(&par2_files, false, false);
    let verify_res = comprehensive_verify_packet_set(
        &verify_packet_set,
        &VerificationConfig::default(),
        &SilentVerificationReporter,
        dir.path(),
        &[],
    );
    assert!(
        verify_res
            .files
            .iter()
            .all(|f| f.status == VerifyFileStatus::Present),
        "expected all files Present after column repair: {:?}",
        verify_res.files
    );
}

// ---------------------------------------------------------------------------
// Property-based randomized tests
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_random_subslice_damage_recovers_byte_exact(
        slice_words in 16u64..=256,
        file_specs in prop::collection::vec(1usize..=4096, 1..=4),
        seed in any::<u64>(),
        corrupt_ops in prop::collection::vec((0usize..4, 0u64..4096, 1u64..512), 1..=12),
    ) {
        let slice_size = slice_words * 2;
        let files: Vec<(String, Vec<u8>)> = file_specs
            .iter()
            .enumerate()
            .map(|(i, &len)| (format!("f{i}.bin"), deterministic_bytes(seed.wrapping_add(i as u64), len)))
            .collect();
        let file_refs: Vec<(&str, Vec<u8>)> = files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();

        // Build layout first without recovery blocks to discover exact column need.
        let (probe_set, originals, mut access) = build_in_memory_set(slice_size, &file_refs, &[]);

        let mut damage = DamageMap::new();
        let mut any_corrupted = false;
        for (idx, start, len) in corrupt_ops {
            let (fid, orig) = &originals[idx % originals.len()];
            let file_len = orig.len() as u64;
            if file_len == 0 {
                continue;
            }
            let s = start % file_len;
            let e = (s + len).min(file_len);
            if s < e {
                corrupt_range(&mut access, *fid, s..e, ((seed >> 8) as u8) | 1);
                damage.add_range(*fid, s..e);
                any_corrupted = true;
            }
        }
        if !any_corrupted {
            return Ok(());
        }

        let need = column_repair_need(&probe_set, &damage).unwrap();
        let exps: Vec<u32> = (0..need.recovery_blocks).collect();

        // Rebuild set with exactly `need.recovery_blocks` recovery blocks.
        let (set, _, _) = build_in_memory_set(slice_size, &file_refs, &exps);
        let plan = plan_column_repair(&set, &damage, None).unwrap();
        let outcome = execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();

        prop_assert_eq!(outcome.slices_rebuilt, need.damaged_slices);
        for (fid, orig) in &originals {
            prop_assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
        }
    }

    #[test]
    fn prop_normalized_intervals_are_even_coalesced_and_ordered(
        slice_words in 8u64..=128,
        file_len in 1usize..=2048,
        ranges in prop::collection::vec((0u64..2200, 0u64..2200), 0..=16),
    ) {
        let slice_size = slice_words * 2;
        let (probe_set, originals, _) = build_in_memory_set(
            slice_size,
            &[("n.bin", vec![0xAA; file_len])],
            &[],
        );
        let fid = originals[0].0;
        let mut damage = DamageMap::new();
        let mut expected_bytes: BTreeMap<u64, ()> = BTreeMap::new();
        for (a, b) in ranges {
            let r = a.min(b)..a.max(b);
            damage.add_range(fid, r.clone());
            let clipped_end = r.end.min(file_len as u64);
            for pos in r.start..clipped_end {
                expected_bytes.insert(pos, ());
            }
        }

        let need = column_repair_need(&probe_set, &damage).unwrap();
        let exps: Vec<u32> = (0..need.recovery_blocks).collect();
        let (set, _, _) = build_in_memory_set(
            slice_size,
            &[("n.bin", vec![0xAA; file_len])],
            &exps,
        );
        let plan = plan_column_repair(&set, &damage, None).unwrap();
        let norm = plan.normalized_ranges(fid);
        // Check strictly increasing, non-touching ranges, even starts, and coverage of all reported bytes.
        for w in norm.windows(2) {
            prop_assert!(w[0].end < w[1].start);
        }
        for r in &norm {
            prop_assert!(r.start < r.end);
            prop_assert!(r.end <= file_len as u64);
            prop_assert_eq!((r.start % slice_size) % 2, 0);
        }
        for &pos in expected_bytes.keys() {
            prop_assert!(norm.iter().any(|r| r.contains(&pos)));
        }
    }
}

#[test]
fn corrupted_recovery_block_fails_ifsc_without_writing() {
    let slice = 1024u64;
    let (mut set, originals, mut access) = build_in_memory_set(
        slice,
        &[("rec_bad.bin", deterministic_bytes(33, 2048))],
        &[0],
    );
    let fid = originals[0].0;

    // Replace recovery block 0 with corrupted data.
    let bad_recovery = vec![0xFFu8; slice as usize];
    set.recovery_slices_metadata[0] = RecoverySliceMetadata::new(
        0,
        set.set_id,
        Arc::new(MemoryRecoveryLoader { data: bad_recovery }),
    );

    corrupt_range(&mut access, fid, 0..100, 0x55);
    let before = access.get(fid).unwrap().to_vec();

    let mut damage = DamageMap::new();
    damage.add_range(fid, 0..100);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let err = execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default())
        .unwrap_err();
    assert!(matches!(err, RepairError::ReconstructionFailed(_)));
    assert_eq!(access.get(fid).unwrap(), before.as_slice());
}

#[test]
fn singular_lowest_exponents_retry_selects_invertible_subset() {
    let slice = 512u64;
    // Slice 0 has logbase 1, slice 2 has logbase 4 (difference 3).
    // Exponents 0 and 21845 (= 65535 / 3) give (base_2 / base_0)^21845 == 1 in GF(2^16),
    // making the lowest pair [0, 21845] singular for erased slices {0, 2}. Exponent 21846
    // breaks the singularity.
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[(
            "singular.bin",
            deterministic_bytes(71, (3 * slice) as usize),
        )],
        &[0, 21_845, 21_846],
    );
    let (fid, orig) = &originals[0];

    corrupt_range(&mut access, *fid, 10..150, 0x77);
    corrupt_range(&mut access, *fid, 2 * slice + 50..2 * slice + 200, 0x77);

    let mut damage = DamageMap::new();
    damage
        .add_range(*fid, 10..150)
        .add_range(*fid, 2 * slice + 50..2 * slice + 200);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    assert_eq!(plan.singular_retries(), 1);
    assert_eq!(plan.recovery_exponents(), &[0, 21_846]);

    execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}

#[test]
fn disk_file_access_rejects_traversal_absolute_and_symlink_escapes() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("work");
    let outside = dir.path().join("outside");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let secret_path = outside.join("secret.bin");
    fs::write(&secret_path, b"secret_outside_data").unwrap();

    let file_id_trav = FileId::new([1; 16]);
    let file_id_abs = FileId::new([2; 16]);
    let file_id_link_file = FileId::new([3; 16]);
    let file_id_link_dir = FileId::new([4; 16]);
    let file_id_nested_ok = FileId::new([5; 16]);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&secret_path, base.join("link_file.bin")).unwrap();
        std::os::unix::fs::symlink(&outside, base.join("link_dir")).unwrap();
    }

    let make_info = |id: FileId, name: String| FileInfo {
        file_id: id,
        file_name: name,
        file_length: FileSize::new(19),
        md5_hash: compute_md5(b"secret_outside_data"),
        md5_16k: compute_md5(b"secret_outside_data"),
        slice_count: BlockCount::new(1),
        global_slice_offset: GlobalSliceIndex::new(0),
    };

    let set = RecoverySetInfo {
        set_id: RecoverySetId::new([9; 16]),
        slice_size: BlockSize::new(64),
        files: vec![
            make_info(file_id_trav, "../outside/secret.bin".to_string()),
            make_info(file_id_abs, secret_path.to_string_lossy().into_owned()),
            make_info(file_id_link_file, "link_file.bin".to_string()),
            make_info(file_id_link_dir, "link_dir/secret.bin".to_string()),
            make_info(file_id_nested_ok, "nested/sub/ok.bin".to_string()),
        ],
        recovery_slices_metadata: Vec::new(),
        file_slice_checksums: HashMap::default(),
    };

    let mut access = DiskFileAccess::new(&base, &set);
    let mut buf = [0u8; 19];

    access
        .write_file_range(file_id_nested_ok, 0, b"inside_confined_dir")
        .unwrap();
    let ok_n = access
        .read_file_range(file_id_nested_ok, 0, &mut buf)
        .unwrap();
    assert_eq!(&buf[..ok_n], b"inside_confined_dir");
    assert_eq!(
        fs::read(base.join("nested/sub/ok.bin")).unwrap(),
        b"inside_confined_dir"
    );

    for bad_id in [file_id_trav, file_id_abs] {
        let err = access.read_file_range(bad_id, 0, &mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        let werr = access.write_file_range(bad_id, 0, b"xxxx").unwrap_err();
        assert_eq!(werr.kind(), io::ErrorKind::PermissionDenied);
    }

    #[cfg(unix)]
    {
        let err = access
            .read_file_range(file_id_link_file, 0, &mut buf)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        let werr = access
            .write_file_range(file_id_link_file, 0, b"xxxx")
            .unwrap_err();
        assert_eq!(werr.kind(), io::ErrorKind::PermissionDenied);

        // `openat(..., O_DIRECTORY | O_NOFOLLOW)` yields `ENOTDIR` on Linux and `ELOOP` on BSD/macOS.
        let derr = access
            .read_file_range(file_id_link_dir, 0, &mut buf)
            .unwrap_err();
        assert!(matches!(
            derr.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::NotADirectory
        ));
        let dwerr = access
            .write_file_range(file_id_link_dir, 0, b"xxxx")
            .unwrap_err();
        assert!(matches!(
            dwerr.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::NotADirectory
        ));
    }

    assert_eq!(fs::read(&secret_path).unwrap(), b"secret_outside_data");

    // Explicit `from_paths` mapping allows caller-selected paths outside `base_path`.
    let mut explicit_paths = HashMap::default();
    explicit_paths.insert(file_id_trav, secret_path);
    let mut explicit = DiskFileAccess::from_paths(explicit_paths);
    let n = explicit.read_file_range(file_id_trav, 0, &mut buf).unwrap();
    assert_eq!(&buf[..n], b"secret_outside_data");
}

#[test]
fn plan_rejects_oversized_matrix_under_tight_memory_limit() {
    let slice = 64u64;
    let count = 32usize;
    let data = deterministic_bytes(501, count * slice as usize);
    let exps: Vec<u32> = (0..count as u32).collect();
    let (set, originals, _access) = build_in_memory_set(slice, &[("matrix.bin", data)], &exps);
    let fid = originals[0].0;

    // Erase bytes [0, 2) in all 32 slices -> one 32x32 matrix (2048 B inv + ~6400 B scratch).
    let mut damage = DamageMap::new();
    for s in 0..count {
        let start = s as u64 * slice;
        damage.add_range(fid, start..start + 2);
    }

    // Limit smaller than the dense matrix inversion footprint must be rejected cleanly.
    let err = plan_column_repair(&set, &damage, Some(1024)).unwrap_err();
    assert!(matches!(err, RepairError::ContextCreation(_)));
}

#[test]
fn execute_respects_tight_memory_limit_with_zero_heap_fallback() {
    let slice = 65_536u64;
    let exps = [0u32, 1, 2];
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[("tight.bin", deterministic_bytes(77, (4 * slice) as usize))],
        &exps,
    );
    let (fid, orig) = &originals[0];

    // Corrupt a range >= TILED_SIMD_MIN_BYTES across two slices so both Accumulation
    // and Solve would normally allocate tiled SIMD buffers and scratch tables.
    corrupt_range(&mut access, *fid, 0..4096, 0x33);
    corrupt_range(&mut access, *fid, slice..slice + 4096, 0x55);

    let mut damage = DamageMap::new();
    damage
        .add_range(*fid, 0..4096)
        .add_range(*fid, slice..slice + 4096);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let tight_limit = plan.memory_bytes() as usize;

    let outcome = execute_column_repair(
        &plan,
        &set,
        &mut access,
        &ColumnRepairOptions {
            memory_limit: Some(tight_limit),
            threads: Some(4),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(outcome.slices_rebuilt, 2);
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}

#[test]
fn singular_standard_system_does_not_veto_viable_column_repair() {
    let slice = 1024u64;
    // Slices 0 and 2 form a singular 2x2 whole-slice system under exponents [0, 21845],
    // while disjoint column damage gives two independent 1x1 systems both solvable with exp 0.
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[(
            "disjoint_singular_std.bin",
            deterministic_bytes(88, (3 * slice) as usize),
        )],
        &[0, 21_845],
    );
    let (fid, orig) = &originals[0];

    corrupt_range(&mut access, *fid, 0..128, 0xAA);
    corrupt_range(&mut access, *fid, 2 * slice + 256..2 * slice + 384, 0xBB);

    let mut damage = DamageMap::new();
    damage
        .add_range(*fid, 0..128)
        .add_range(*fid, 2 * slice + 256..2 * slice + 384);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    let est = plan.cost_estimate(None);
    assert_eq!(est.standard_cost, None);
    assert!(!est.prefer_standard_repair);

    let outcome = execute_column_repair(
        &plan,
        &set,
        &mut access,
        &ColumnRepairOptions {
            fail_if_standard_cheaper: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(outcome.slices_rebuilt, 2);
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}

#[test]
fn zero_length_file_followed_by_non_empty_file_does_not_alias() {
    let slice = 1024u64;
    let non_empty = deterministic_bytes(105, 2048);
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[
            ("empty.bin", Vec::new()),
            ("nonempty.bin", non_empty.clone()),
        ],
        &[0],
    );
    let empty_id = originals[0].0;
    let nonempty_id = originals[1].0;

    let mut damage = DamageMap::new();
    damage
        .add_missing_file(empty_id)
        .add_slice(empty_id, 0)
        .add_range(empty_id, 0..16);

    let need = column_repair_need(&set, &damage).unwrap();
    assert_eq!(need.damaged_slices, 0);
    assert_eq!(need.recovery_blocks, 0);

    let plan = plan_column_repair(&set, &damage, None).unwrap();
    assert!(plan.is_empty());

    let outcome =
        execute_column_repair(&plan, &set, &mut access, &ColumnRepairOptions::default()).unwrap();
    assert_eq!(outcome.slices_rebuilt, 0);
    assert_eq!(access.get(empty_id).unwrap(), &[][..]);
    assert_eq!(access.get(nonempty_id).unwrap(), non_empty.as_slice());
}

#[test]
fn unverified_standard_rank_does_not_veto_column_repair() {
    let slice = 1024u64;
    let count = 32usize;
    let exps: Vec<u32> = (0..count as u32).collect();
    let (set, originals, mut access) = build_in_memory_set(
        slice,
        &[(
            "unverified_std.bin",
            deterministic_bytes(211, count * slice as usize),
        )],
        &exps,
    );
    let (fid, orig) = &originals[0];

    let mut damage = DamageMap::new();
    for s in 0..count {
        let off = s as u64 * slice + (s as u64) * 2;
        corrupt_range(&mut access, *fid, off..off + 2, 0x5C);
        damage.add_range(*fid, off..off + 2);
    }

    // Limit allows column planning and execution (k=1 per class), but is smaller
    // than the 32x32 standard rank matrix check.
    let tight_limit = 2048usize;
    let plan = plan_column_repair(&set, &damage, Some(tight_limit)).unwrap();
    let est = plan.cost_estimate(Some(tight_limit));
    assert_eq!(est.standard_cost, None);
    assert!(!est.prefer_standard_repair);

    let outcome = execute_column_repair(
        &plan,
        &set,
        &mut access,
        &ColumnRepairOptions {
            memory_limit: Some(tight_limit),
            fail_if_standard_cheaper: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(outcome.slices_rebuilt, count as u32);
    assert_eq!(access.get(*fid).unwrap(), orig.as_slice());
}
