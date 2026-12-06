//! Integration tests for large-block (>8 MiB) streaming verification,
//! multi-MiB overlapped repair writes, zero-recovery index creation,
//! and batched `ChunkedSliceProvider::read_chunks_into`.

use par2rs::checksum::compute_md5;
use par2rs::create::CreateContextBuilder;
use par2rs::par2_files::load_par2_packets;
use par2rs::repair::{
    repair_files, ActualDataSize, ChunkedSliceProvider, LogicalSliceSize,
    SilentReporter as SilentRepairReporter, SliceLocation, SliceProvider, SliceProviderError,
};
use par2rs::reporters::SilentVerificationReporter;
use par2rs::verify::{comprehensive_verify_packet_set, FileStatus, VerificationConfig};
use par2rs::Packet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use tempfile::TempDir;

/// Fast deterministic file generator (~15 ms for 48 MiB even in debug builds).
/// Stamps every 64 KiB chunk with its chunk index and `seed` so every block has
/// unique CRC32/MD5 checksums.
fn write_deterministic_file(path: &Path, total_bytes: usize, seed: u64) {
    let mut base = vec![0u8; 64 * 1024];
    for (i, b) in base.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31).wrapping_add(17)) ^ (i >> 8)) as u8;
    }
    let mut file = File::create(path).expect("create test file");
    let mut written = 0usize;
    let mut chunk_idx = 0u64;
    while written < total_bytes {
        let len = (total_bytes - written).min(base.len());
        let tag = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ chunk_idx;
        let tag_bytes = tag.to_le_bytes();
        let copy_len = len.min(tag_bytes.len());
        base[..copy_len].copy_from_slice(&tag_bytes[..copy_len]);
        file.write_all(&base[..len]).expect("write test chunk");
        written += len;
        chunk_idx += 1;
    }
    file.flush().expect("flush test file");
}

fn flip_bytes_at(path: &Path, offset: u64, count: usize) -> Vec<u8> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open file to flip bytes");
    let mut orig = vec![0u8; count];
    file.seek(SeekFrom::Start(offset)).expect("seek to offset");
    file.read_exact(&mut orig).expect("read original bytes");
    let flipped: Vec<u8> = orig.iter().map(|b| b ^ 0xA5).collect();
    file.seek(SeekFrom::Start(offset)).expect("seek back");
    file.write_all(&flipped).expect("write flipped bytes");
    file.flush().expect("flush flipped bytes");
    orig
}

fn restore_bytes_at(path: &Path, offset: u64, orig: &[u8]) {
    let mut file = OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open file to restore bytes");
    file.seek(SeekFrom::Start(offset)).expect("seek to offset");
    file.write_all(orig).expect("restore original bytes");
    file.flush().expect("flush restored bytes");
}

#[test]
fn large_block_streaming_verify_all_paths_intact_damaged_and_reentry() {
    // Strictly above the 8 MiB LARGE_BLOCK_STREAMING_THRESHOLD so the real
    // production streaming paths (A, B, and C) execute end-to-end.
    const BLOCK_SIZE: usize = 8 * 1024 * 1024 + 4096;
    const TAIL_LEN: usize = 12_345;
    const FULL_BLOCKS: usize = 6;
    const FILE_LEN: usize = FULL_BLOCKS * BLOCK_SIZE + TAIL_LEN;

    let tmp = TempDir::new().expect("create tempdir");
    let data_path = tmp.path().join("single_large.bin");
    let par2_path = tmp.path().join("single_large.par2");
    write_deterministic_file(&data_path, FILE_LEN, 1);

    // Index-only creation (recovery_block_count = 0) computes real MD5/CRC32
    // checksums for all 7 blocks without needing Reed-Solomon math in debug mode.
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().unwrap())
        .source_files(vec![data_path.clone()])
        .block_size(BLOCK_SIZE as u64)
        .recovery_block_count(0)
        .quiet(true)
        .build()
        .expect("build zero-recovery CreateContext");
    ctx.create().expect("create index-only PAR2");
    assert_eq!(ctx.output_files().len(), 1);

    let packet_set = load_par2_packets(&[par2_path], true, false);
    let fd = packet_set
        .packets
        .iter()
        .find_map(|p| match p {
            Packet::FileDescription(fd) => Some(fd),
            _ => None,
        })
        .expect("FileDescription packet present");
    let ifsc = packet_set
        .packets
        .iter()
        .find_map(|p| match p {
            Packet::InputFileSliceChecksum(p) => Some(p),
            _ => None,
        })
        .expect("IFSC packet present");
    assert_eq!(fd.file_length, FILE_LEN as u64);
    assert_eq!(ifsc.slice_checksums.len(), FULL_BLOCKS + 1);

    let reporter = SilentVerificationReporter;

    // Path B (single file, parallel, compute_file_hashes = true): intact
    let cfg_path_b = VerificationConfig::new(0, true);
    let res_b_intact =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_b, &reporter, tmp.path(), &[]);
    assert_eq!(res_b_intact.present_file_count, 1);
    assert_eq!(res_b_intact.corrupted_file_count, 0);
    assert_eq!(res_b_intact.available_block_count, FULL_BLOCKS + 1);
    assert_eq!(res_b_intact.missing_block_count, 0);
    assert_eq!(res_b_intact.files[0].status, FileStatus::Present);

    // Path A (single file, parallel, skip_full_file_md5 = true / pread waves): intact
    // Note: when full-file MD5 is skipped for pre-repair scanning, block availability
    // is authoritative (all blocks present, 0 missing).
    let cfg_path_a = VerificationConfig::for_repair(0, true);
    let res_a_intact =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_a, &reporter, tmp.path(), &[]);
    assert_eq!(res_a_intact.available_block_count, FULL_BLOCKS + 1);
    assert_eq!(res_a_intact.missing_block_count, 0);

    // Corrupt block 1 and block 4:
    // - Block 0 matches in Phase 1
    // - Block 1 mismatches -> handoff_large_block_mismatch -> Phase 2 rolling CRC
    // - Blocks 2 & 3 match consecutively -> Phase 2 re-enters run_large_block_aligned_segment
    // - Block 4 mismatches inside re-entered segment -> returns to Phase 2 (Mismatch arm)
    // - Block 5 matches in Phase 2 -> jumps cleanly to partial tail block 6, which matches
    let orig_b1 = flip_bytes_at(&data_path, (BLOCK_SIZE + 1024) as u64, 64);
    let orig_b4 = flip_bytes_at(&data_path, (4 * BLOCK_SIZE + 1024) as u64, 64);

    let res_b_damaged =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_b, &reporter, tmp.path(), &[]);
    assert_eq!(res_b_damaged.corrupted_file_count, 1);
    assert_eq!(res_b_damaged.available_block_count, FULL_BLOCKS - 1);
    assert_eq!(res_b_damaged.missing_block_count, 2);

    // Restore block 4 (leaving only block 1 corrupted) so Path A re-entry matches
    // blocks 4, 5, and partial tail 6 and exits via `CompletedEof`.
    restore_bytes_at(&data_path, (4 * BLOCK_SIZE + 1024) as u64, &orig_b4);
    let res_a_damaged =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_a, &reporter, tmp.path(), &[]);
    assert_eq!(res_a_damaged.corrupted_file_count, 1);
    assert_eq!(res_a_damaged.available_block_count, FULL_BLOCKS);
    assert_eq!(res_a_damaged.missing_block_count, 1);

    // Restore block 1
    restore_bytes_at(&data_path, (BLOCK_SIZE + 1024) as u64, &orig_b1);

    // Path C (single-threaded / outer-parallel per-file DualMd5 & BlockOnly):
    // reuse `single_large.bin` + `single_large.par2` with `parallel = false` so
    // `use_parallel_batch_tasks` is guaranteed false regardless of host core count.
    let cfg_path_c_dual = VerificationConfig::new(1, false);
    let cfg_path_c_skip = VerificationConfig::for_repair(1, false);

    // Path C DualMd5 intact (full blocks + zero-padded partial tail)
    let res_c_intact =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_c_dual, &reporter, tmp.path(), &[]);
    assert_eq!(res_c_intact.present_file_count, 1);
    assert_eq!(res_c_intact.available_block_count, FULL_BLOCKS + 1);
    assert_eq!(res_c_intact.missing_block_count, 0);

    // Path C BlockOnly intact (skip_full_file_md5 = true)
    let res_c_skip =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_c_skip, &reporter, tmp.path(), &[]);
    assert_eq!(res_c_skip.available_block_count, FULL_BLOCKS + 1);
    assert_eq!(res_c_skip.missing_block_count, 0);

    // Path C DualMd5 mismatch handoff + Phase 2 re-entry (covers split > 0 in DualMd5)
    let orig_c_b1 = flip_bytes_at(&data_path, (BLOCK_SIZE + 1024) as u64, 64);
    let res_c_damaged =
        comprehensive_verify_packet_set(&packet_set, &cfg_path_c_dual, &reporter, tmp.path(), &[]);
    assert_eq!(res_c_damaged.corrupted_file_count, 1);
    assert_eq!(res_c_damaged.available_block_count, FULL_BLOCKS);
    assert_eq!(res_c_damaged.missing_block_count, 1);
    restore_bytes_at(&data_path, (BLOCK_SIZE + 1024) as u64, &orig_c_b1);
}

#[test]
fn large_slice_repair_overlapped_write_and_single_thread_fallback() {
    // 2 MiB slice exceeds both REPAIR_WRITE_CHUNK_BYTES (1 MiB) and
    // PARALLEL_HASH_WRITE_THRESHOLD (64 KiB) to exercise double-buffered
    // overlapped read/write/MD5 in `write_repaired_file` and multi-chunk repair.
    const BLOCK_SIZE: usize = 2 * 1024 * 1024;
    const FILE_LEN: usize = 2 * BLOCK_SIZE + 123_456;

    let tmp = TempDir::new().expect("create tempdir");
    let data_path = tmp.path().join("repair_large_slice.bin");
    let par2_path = tmp.path().join("repair_large_slice.par2");
    write_deterministic_file(&data_path, FILE_LEN, 42);
    let expected_md5 = compute_md5(&std::fs::read(&data_path).expect("read original"));

    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().unwrap())
        .source_files(vec![data_path.clone()])
        .block_size(BLOCK_SIZE as u64)
        .recovery_block_count(1)
        .memory_limit(1024 * 1024)
        .quiet(true)
        .build()
        .expect("build CreateContext");
    ctx.create().expect("create PAR2");

    // 1. Multi-threaded overlapped write path + multi-chunk repair (512 KiB memory limit)
    flip_bytes_at(&data_path, 4096, 128);
    let mut cfg = VerificationConfig::for_repair(0, true);
    cfg.memory_limit = Some(512 * 1024);
    let (_repair_ctx, result) = repair_files(
        par2_path.to_str().unwrap(),
        Box::new(SilentRepairReporter),
        &cfg,
    )
    .expect("parallel repair should succeed");
    assert_eq!(result.repaired_files().len(), 1);
    assert_eq!(
        compute_md5(&std::fs::read(&data_path).expect("read repaired")),
        expected_md5
    );

    // 2. Sequential config (`VerificationConfig::for_repair(1, false)`) must honor
    // single-thread writing inline even inside an ambient multi-thread Rayon pool.
    flip_bytes_at(&data_path, 8192, 128);
    let mut st_cfg = VerificationConfig::for_repair(1, false);
    st_cfg.memory_limit = Some(512 * 1024);
    let (_repair_ctx, st_result) = repair_files(
        par2_path.to_str().unwrap(),
        Box::new(SilentRepairReporter),
        &st_cfg,
    )
    .expect("single-thread repair should succeed");
    assert_eq!(st_result.repaired_files().len(), 1);
    assert_eq!(
        compute_md5(&std::fs::read(&data_path).expect("read st repaired")),
        expected_md5
    );

    // 3. Explicit thread count != ambient pool exercises dedicated writer pool dispatch.
    flip_bytes_at(&data_path, 12_288, 128);
    let mut two_cfg = VerificationConfig::for_repair(2, true);
    two_cfg.memory_limit = Some(512 * 1024);
    let (_repair_ctx, two_result) = repair_files(
        par2_path.to_str().unwrap(),
        Box::new(SilentRepairReporter),
        &two_cfg,
    )
    .expect("2-thread repair should succeed");
    assert_eq!(two_result.repaired_files().len(), 1);
    assert_eq!(
        compute_md5(&std::fs::read(&data_path).expect("read 2-thread repaired")),
        expected_md5
    );
}

#[test]
fn staged_create_bounded_volume_pool_limited_fallback_and_overwrite() {
    use par2rs::create::RecoveryFileScheme;

    let tmp = TempDir::new().expect("create tempdir");
    let short_src = tmp.path().join("short_one_block.bin");
    let par2 = tmp.path().join("bounded_vols.par2");
    write_deterministic_file(&short_src, 256, 99);

    // 1-block source file + 70 recovery blocks with default Limited naming creates
    // 70 one-block volumes (> MAX_OPEN_VOLUME_WRITERS = 64), exercising
    // VolumeWriterPool::Cached and atomic non-overwrite publish.
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2.to_str().unwrap())
        .source_files(vec![short_src])
        .block_size(256)
        .recovery_block_count(70)
        .recovery_file_scheme(RecoveryFileScheme::Limited)
        .thread_count(2)
        .quiet(true)
        .build()
        .expect("build 70-volume CreateContext");
    ctx.create().expect("create 70 volumes");
    assert_eq!(ctx.output_files().len(), 71);
    let set = load_par2_packets(
        &ctx.output_files()
            .iter()
            .map(std::path::PathBuf::from)
            .collect::<Vec<_>>(),
        true,
        false,
    );
    let rec_count = set
        .packets
        .iter()
        .filter(|p| matches!(p, Packet::RecoverySlice(_)))
        .count();
    assert_eq!(rec_count, 70);

    // Limited scheme with 1 volume and 3 recovery blocks for a 2-block file falls back
    // to Uniform so all 3 exponents are written validly; overwrite_existing replaces cleanly.
    let src = tmp.path().join("bounded_vols.bin");
    write_deterministic_file(&src, 4096 * 2, 100);
    let lim_par2 = tmp.path().join("limited_fallback.par2");

    // Zero memory_limit must be rejected during builder validation.
    assert!(CreateContextBuilder::new()
        .output_name(lim_par2.to_str().unwrap())
        .source_files(vec![src.clone()])
        .block_size(4096)
        .recovery_block_count(1)
        .memory_limit(0)
        .build()
        .is_err());
    let mut lim_ctx = CreateContextBuilder::new()
        .output_name(lim_par2.to_str().unwrap())
        .source_files(vec![src.clone()])
        .block_size(4096)
        .recovery_block_count(3)
        .recovery_file_count(1)
        .recovery_file_scheme(RecoveryFileScheme::Limited)
        .thread_count(1)
        .quiet(true)
        .build()
        .expect("build limited fallback CreateContext");
    lim_ctx.create().expect("create limited fallback");

    // Re-create with overwrite_existing = true to verify atomic staged overwrite.
    let mut overwrite_ctx = CreateContextBuilder::new()
        .output_name(lim_par2.to_str().unwrap())
        .source_files(vec![src])
        .block_size(4096)
        .recovery_block_count(3)
        .recovery_file_count(1)
        .recovery_file_scheme(RecoveryFileScheme::Limited)
        .overwrite_existing(true)
        .memory_limit(16 * 1024)
        .thread_count(2)
        .quiet(true)
        .build()
        .expect("build overwrite CreateContext");
    overwrite_ctx.create().expect("overwrite existing PAR2 set");
    let lim_set = load_par2_packets(
        &overwrite_ctx
            .output_files()
            .iter()
            .map(std::path::PathBuf::from)
            .collect::<Vec<_>>(),
        true,
        false,
    );
    let mut exps: Vec<u32> = lim_set
        .packets
        .iter()
        .filter_map(|p| match p {
            Packet::RecoverySlice(rs) => Some(rs.exponent),
            _ => None,
        })
        .collect();
    exps.sort_unstable();
    assert_eq!(exps, vec![0, 1, 2]);
}

#[test]
fn slice_provider_read_chunks_into_covers_cache_zero_tail_errors_and_default_trait() {
    let tmp = TempDir::new().expect("create tempdir");
    let data_path = tmp.path().join("slices.bin");
    // 1024-byte logical slice; slice 0 is full (1024 B), slice 1 has 300 B actual data.
    let mut raw = vec![0u8; 1024 + 300];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 13 + 5) % 251) as u8;
    }
    std::fs::write(&data_path, &raw).expect("write slice fixture");

    let mut provider = ChunkedSliceProvider::new(1024);
    provider.add_slice(
        0,
        SliceLocation {
            file_path: data_path.clone(),
            offset: 0,
            actual_size: ActualDataSize::new(1024),
            logical_size: LogicalSliceSize::new(1024),
            expected_crc: None,
        },
    );
    provider.add_slice(
        1,
        SliceLocation {
            file_path: data_path.clone(),
            offset: 1024,
            actual_size: ActualDataSize::new(300),
            logical_size: LogicalSliceSize::new(1024),
            expected_crc: None,
        },
    );

    // Populate chunk cache for (0, 0) via read_chunk
    let cached = provider.read_chunk(0, 0, 256).expect("populate cache");
    assert_eq!(cached.valid_bytes, 256);

    // Parallel batch covering:
    // - (0, 0): chunk cache hit
    // - (0, 256): disk pread
    // - (1, 512): chunk_offset >= actual_data_end (zero-padded tail)
    let mut b0 = vec![0xFFu8; 256];
    let mut b1 = vec![0xFFu8; 256];
    let mut b2 = vec![0xFFu8; 256];
    let lens = provider
        .read_chunks_into(
            &[(0, 0), (0, 256), (1, 512)],
            &mut [&mut b0[..], &mut b1[..], &mut b2[..]],
        )
        .expect("batch read_chunks_into");
    assert_eq!(lens, vec![256, 256, 256]);
    assert_eq!(&b0[..], &raw[0..256]);
    assert_eq!(&b1[..], &raw[256..512]);
    assert!(b2.iter().all(|&x| x == 0));

    // InvalidChunkOffset error path
    let mut b_err = vec![0u8; 256];
    let err = provider
        .read_chunks_into(&[(0, 0), (0, 1024)], &mut [&mut b0[..], &mut b_err[..]])
        .expect_err("offset == logical_size must error");
    assert!(matches!(
        err,
        SliceProviderError::InvalidChunkOffset {
            offset: 1024,
            slice_size: 1024
        }
    ));
}
