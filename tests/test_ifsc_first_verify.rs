//! Integration tests for IFSC-first parallel slice verification,
//! strict whole-file MD5 fallback, and boundary/length validation.

use par2rs::checksum::compute_md5;
use par2rs::create::CreateContextBuilder;
use par2rs::domain::Md5Hash;
use par2rs::par2_files::{load_par2_packets, PacketSet};
use par2rs::reporters::SilentVerificationReporter;
use par2rs::verify::{comprehensive_verify_packet_set, FileStatus, VerificationConfig};
use par2rs::Packet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn write_deterministic_file(path: &Path, len: usize, seed: u64) {
    let mut prng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut data = vec![0u8; len];
    for b in &mut data {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        *b = (prng & 0xFF) as u8;
    }
    File::create(path)
        .expect("create data file")
        .write_all(&data)
        .expect("write data file");
}

fn create_par2_for_file(
    dir: &Path,
    data_path: &Path,
    par2_name: &str,
    block_size: u64,
    recovery_blocks: u32,
) -> PacketSet {
    let par2_path = dir.join(par2_name);
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().expect("utf8 path"))
        .source_files(vec![data_path.to_path_buf()])
        .block_size(block_size)
        .recovery_block_count(recovery_blocks)
        .quiet(true)
        .build()
        .expect("build create context");
    ctx.create().expect("create par2 files");
    let files: Vec<_> = ctx.output_files().iter().map(Into::into).collect();
    load_par2_packets(&files, true, false)
}

fn flip_byte_at(path: &Path, offset: u64) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open data file");
    let mut byte = [0u8; 1];
    file.seek(SeekFrom::Start(offset)).expect("seek");
    file.read_exact(&mut byte).expect("read");
    byte[0] ^= 0xFF;
    file.seek(SeekFrom::Start(offset)).expect("seek back");
    file.write_all(&byte).expect("write");
    file.flush().expect("flush");
}

#[test]
fn single_file_parallel_ifsc_verification_resident_and_striped() {
    let tmp = TempDir::new().expect("tempdir");
    // 24 full 32 KiB slices + 1,777-byte partial tail (~770 KiB total)
    let block_size = 32 * 1024usize;
    let total_len = 24 * block_size + 1_777;
    let data_path = tmp.path().join("single_parallel.bin");
    write_deterministic_file(&data_path, total_len, 101);

    let packet_set =
        create_par2_for_file(tmp.path(), &data_path, "single.par2", block_size as u64, 2);
    let reporter = SilentVerificationReporter;

    // 1. Default parallel IFSC-first (resident slices)
    let cfg_default = VerificationConfig::new(4, true);
    let res =
        comprehensive_verify_packet_set(&packet_set, &cfg_default, &reporter, tmp.path(), &[]);
    assert_eq!(res.present_file_count, 1);
    assert_eq!(res.corrupted_file_count, 0);
    assert_eq!(res.missing_file_count, 0);
    assert_eq!(res.available_block_count, 25);
    assert_eq!(res.missing_block_count, 0);
    assert_eq!(res.files[0].status, FileStatus::Present);
    assert_eq!(res.files[0].block_positions.len(), 25);
    for blk in 0..25u32 {
        assert_eq!(
            res.files[0].block_positions.get(&blk).copied(),
            Some(blk as usize * block_size)
        );
    }

    // 2. Bounded memory limit forcing striped streaming IFSC verification
    let cfg_striped = VerificationConfig {
        memory_limit: Some(64 * 1024),
        ..VerificationConfig::new(4, true)
    };
    let res_striped =
        comprehensive_verify_packet_set(&packet_set, &cfg_striped, &reporter, tmp.path(), &[]);
    assert_eq!(res_striped.present_file_count, 1);
    assert_eq!(res_striped.available_block_count, 25);
    assert_eq!(res_striped.missing_block_count, 0);
    assert_eq!(res_striped.files[0].status, FileStatus::Present);

    // 3. Sequential IFSC-first produces identical result
    let cfg_seq = VerificationConfig::new(1, false);
    let res_seq =
        comprehensive_verify_packet_set(&packet_set, &cfg_seq, &reporter, tmp.path(), &[]);
    assert_eq!(res_seq.present_file_count, 1);
    assert_eq!(res_seq.available_block_count, 25);
    assert_eq!(
        res_seq.files[0].block_positions,
        res.files[0].block_positions
    );
}

#[test]
fn strict_full_file_md5_fallback_detects_mismatched_whole_file_hash() {
    let tmp = TempDir::new().expect("tempdir");
    let block_size = 4096usize;
    let total_len = 16 * block_size + 512;
    let data_path = tmp.path().join("strict_check.bin");
    write_deterministic_file(&data_path, total_len, 202);

    let mut packet_set =
        create_par2_for_file(tmp.path(), &data_path, "strict.par2", block_size as u64, 1);

    // Tamper only with FileDescriptionPacket::md5_hash while keeping length,
    // md5_16k, and all IFSC per-slice checksums valid.
    for pkt in &mut packet_set.packets {
        if let Packet::FileDescription(fd) = pkt {
            let mut tampered = *fd.md5_hash.as_bytes();
            tampered[0] ^= 0xFF;
            fd.md5_hash = Md5Hash::new(tampered);
        }
    }

    let reporter = SilentVerificationReporter;

    // IFSC-first (default) relies on exact length + md5_16k + every slice's IFSC (MD5, CRC32)
    let default_cfg = VerificationConfig::default();
    let default_res =
        comprehensive_verify_packet_set(&packet_set, &default_cfg, &reporter, tmp.path(), &[]);
    assert_eq!(default_res.present_file_count, 1);
    assert_eq!(default_res.corrupted_file_count, 0);

    // strict_full_file_md5 forces whole-file MD5 computation and catches the mismatch
    let strict_cfg = VerificationConfig {
        strict_full_file_md5: true,
        ..Default::default()
    };
    let strict_res =
        comprehensive_verify_packet_set(&packet_set, &strict_cfg, &reporter, tmp.path(), &[]);
    assert_eq!(strict_res.present_file_count, 0);
    assert_eq!(strict_res.corrupted_file_count, 1);
    assert_eq!(strict_res.files[0].status, FileStatus::Corrupted);
}

#[test]
fn truncated_and_extended_file_detection() {
    let tmp = TempDir::new().expect("tempdir");
    let block_size = 4096usize;
    let total_len = 8 * block_size + 300;
    let data_path = tmp.path().join("length_check.bin");
    write_deterministic_file(&data_path, total_len, 303);
    let original = std::fs::read(&data_path).expect("read original");

    let packet_set =
        create_par2_for_file(tmp.path(), &data_path, "length.par2", block_size as u64, 2);
    let reporter = SilentVerificationReporter;

    // 1. Extended file: append trailing bytes beyond expected file_length
    let mut extended = original.clone();
    extended.extend_from_slice(b"EXTRA_TRAILING_BYTES");
    std::fs::write(&data_path, &extended).expect("write extended");

    for strict in [false, true] {
        let cfg = VerificationConfig {
            strict_full_file_md5: strict,
            ..Default::default()
        };
        let res = comprehensive_verify_packet_set(&packet_set, &cfg, &reporter, tmp.path(), &[]);
        assert_eq!(res.present_file_count, 0);
        assert_eq!(res.corrupted_file_count, 1);
        assert_eq!(res.files[0].status, FileStatus::Corrupted);
    }

    // 2. Truncated partial tail: remove last 50 bytes from final slice
    std::fs::write(&data_path, &original[..total_len - 50]).expect("write short tail");
    for strict in [false, true] {
        let cfg = VerificationConfig {
            strict_full_file_md5: strict,
            ..Default::default()
        };
        let res = comprehensive_verify_packet_set(&packet_set, &cfg, &reporter, tmp.path(), &[]);
        assert_eq!(res.present_file_count, 0);
        assert_eq!(res.corrupted_file_count, 1);
        assert_eq!(res.missing_block_count, 1);
        assert_eq!(res.files[0].damaged_blocks, vec![8]);
    }

    // 3. Truncated by a full block
    std::fs::write(&data_path, &original[..7 * block_size]).expect("write missing tail");
    let res = comprehensive_verify_packet_set(
        &packet_set,
        &VerificationConfig::default(),
        &reporter,
        tmp.path(),
        &[],
    );
    assert_eq!(res.corrupted_file_count, 1);
    assert_eq!(res.available_block_count, 7);
    assert_eq!(res.missing_block_count, 2);
}

#[test]
fn missing_and_incomplete_ifsc_falls_back_to_full_file_md5() {
    let tmp = TempDir::new().expect("tempdir");
    let block_size = 4096usize;
    let total_len = 8 * block_size;
    let data_path = tmp.path().join("incomplete_ifsc.bin");
    write_deterministic_file(&data_path, total_len, 404);

    let mut packet_set = create_par2_for_file(
        tmp.path(),
        &data_path,
        "incomplete.par2",
        block_size as u64,
        2,
    );

    // Truncate IFSC packet so it covers only the first 4 of 8 blocks
    for pkt in &mut packet_set.packets {
        if let Packet::InputFileSliceChecksum(ifsc) = pkt {
            ifsc.slice_checksums.truncate(4);
        }
    }

    // Corrupt byte in block 6 (past 16 KiB head and past the 4 covered IFSC slices).
    // Only full-file MD5 covers blocks 4..8; IFSC-first must fall back and catch it.
    flip_byte_at(&data_path, (6 * block_size + 12) as u64);

    let reporter = SilentVerificationReporter;
    let res = comprehensive_verify_packet_set(
        &packet_set,
        &VerificationConfig::default(),
        &reporter,
        tmp.path(),
        &[],
    );
    assert_eq!(res.present_file_count, 0);
    assert_eq!(res.corrupted_file_count, 1);
    assert_eq!(res.files[0].status, FileStatus::Corrupted);
}

#[test]
fn corrupted_slice_beyond_16k_falls_back_and_reports_exact_damaged_block() {
    let tmp = TempDir::new().expect("tempdir");
    let block_size = 4096usize;
    let total_len = 12 * block_size + 250;
    let data_path = tmp.path().join("damaged_slice.bin");
    write_deterministic_file(&data_path, total_len, 505);

    let packet_set =
        create_par2_for_file(tmp.path(), &data_path, "damaged.par2", block_size as u64, 2);

    // Corrupt slice 7 (> 16 KiB so md5_16k still matches!)
    flip_byte_at(&data_path, (7 * block_size + 123) as u64);

    let reporter = SilentVerificationReporter;
    let res = comprehensive_verify_packet_set(
        &packet_set,
        &VerificationConfig::new(4, true),
        &reporter,
        tmp.path(),
        &[],
    );
    assert_eq!(res.present_file_count, 0);
    assert_eq!(res.corrupted_file_count, 1);
    assert_eq!(res.available_block_count, 12);
    assert_eq!(res.missing_block_count, 1);
    assert_eq!(res.files[0].status, FileStatus::Corrupted);
    assert_eq!(res.files[0].damaged_blocks, vec![7]);
}

#[test]
fn obfuscated_extra_file_identified_under_ifsc_first() {
    let tmp = TempDir::new().expect("tempdir");
    let block_size = 4096usize;
    let total_len = 6 * block_size + 99;
    let orig_path = tmp.path().join("target_name.bin");
    write_deterministic_file(&orig_path, total_len, 606);

    let packet_set = create_par2_for_file(
        tmp.path(),
        &orig_path,
        "obfuscated.par2",
        block_size as u64,
        2,
    );

    let obf_path = tmp.path().join("obfuscated_12345.dat");
    std::fs::rename(&orig_path, &obf_path).expect("rename to obfuscated");

    let reporter = SilentVerificationReporter;
    let res = comprehensive_verify_packet_set(
        &packet_set,
        &VerificationConfig::default(),
        &reporter,
        tmp.path(),
        std::slice::from_ref(&obf_path),
    );
    assert_eq!(res.renamed_file_count, 1);
    assert_eq!(res.missing_file_count, 0);
    assert_eq!(res.corrupted_file_count, 0);
    assert_eq!(res.files[0].status, FileStatus::Renamed);
    assert_eq!(
        res.files[0].matched_path.as_deref(),
        Some(obf_path.as_path())
    );
}

#[test]
fn cli_verify_accepts_strict_md5_flag() {
    let tmp = TempDir::new().expect("tempdir");
    let data_path = tmp.path().join("cli_test.bin");
    write_deterministic_file(&data_path, 32 * 1024 + 17, 707);

    let par2_path = tmp.path().join("cli_test.par2");
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().expect("utf8 path"))
        .source_files(vec![data_path.clone()])
        .block_size(4096)
        .recovery_block_count(1)
        .quiet(true)
        .build()
        .expect("build create context");
    ctx.create().expect("create par2");

    // Verify intact set via `par2 verify --strict-md5`
    if let Some(par2_bin) = option_env!("CARGO_BIN_EXE_par2") {
        let out = Command::new(par2_bin)
            .args(["verify", "-q", "--strict-md5", par2_path.to_str().unwrap()])
            .output()
            .expect("run par2 verify --strict-md5");
        assert!(
            out.status.success(),
            "par2 verify --strict-md5 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Verify intact set via `par2verify --strict-md5`
    if let Some(par2verify_bin) = option_env!("CARGO_BIN_EXE_par2verify") {
        let out = Command::new(par2verify_bin)
            .args(["-q", "--strict-md5", par2_path.to_str().unwrap()])
            .output()
            .expect("run par2verify --strict-md5");
        assert!(
            out.status.success(),
            "par2verify --strict-md5 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Confirm md5 sanity check passes on original file
    assert_ne!(
        compute_md5(&std::fs::read(&data_path).unwrap()),
        Md5Hash::new([0; 16])
    );
}

#[test]
fn cli_repair_rejects_strict_md5_flag() {
    let tmp = TempDir::new().expect("tempdir");
    let data_path = tmp.path().join("cli_repair_test.bin");
    write_deterministic_file(&data_path, 32 * 1024 + 17, 808);

    let par2_path = tmp.path().join("cli_repair_test.par2");
    let mut ctx = CreateContextBuilder::new()
        .output_name(par2_path.to_str().expect("utf8 path"))
        .source_files(vec![data_path])
        .block_size(4096)
        .recovery_block_count(1)
        .quiet(true)
        .build()
        .expect("build create context");
    ctx.create().expect("create par2");

    if let Some(par2_bin) = option_env!("CARGO_BIN_EXE_par2") {
        let out = Command::new(par2_bin)
            .args(["repair", "-q", "--strict-md5", par2_path.to_str().unwrap()])
            .output()
            .expect("run par2 repair --strict-md5");
        assert!(
            !out.status.success(),
            "par2 repair --strict-md5 must reject unsupported flag"
        );
    }

    if let Some(par2repair_bin) = option_env!("CARGO_BIN_EXE_par2repair") {
        let out = Command::new(par2repair_bin)
            .args(["-q", "--strict-md5", par2_path.to_str().unwrap()])
            .output()
            .expect("run par2repair --strict-md5");
        assert!(
            !out.status.success(),
            "par2repair --strict-md5 must reject unsupported flag"
        );
    }
}
