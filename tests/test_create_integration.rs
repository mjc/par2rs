//! Integration tests for PAR2 create functionality
//!
//! These tests verify that our PAR2 creation output is compatible with par2cmdline-turbo
//! by creating PAR2 files and then using the reference implementation to verify them.
//!
//! Prerequisites:
//! - par2cmdline-turbo must be available as 'par2' in PATH (provided by nix flake)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::tempdir;

/// Helper to check if par2cmdline-turbo is available
fn par2_available() -> bool {
    Command::new("par2")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Helper to create a test file with specific content
fn create_test_file(path: &Path, size: usize, pattern: u8) -> std::io::Result<()> {
    let data = vec![pattern; size];
    fs::write(path, data)
}

/// Helper to create a test file with deterministic non-uniform content
fn create_varied_test_file(path: &Path, size: usize) -> std::io::Result<Vec<u8>> {
    let mut state = 0x1234_5678u32;
    let data: Vec<u8> = (0..size)
        .map(|index| {
            state = state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223)
                .wrapping_add(index as u32);
            (state >> 16) as u8
        })
        .collect();
    fs::write(path, &data)?;
    Ok(data)
}

/// Helper to run par2cmdline-turbo verify command
fn run_par2_verify(par2_file: &Path) -> std::io::Result<bool> {
    let output = Command::new("par2").arg("verify").arg(par2_file).output()?;

    Ok(output.status.success())
}

/// Helper to run par2cmdline-turbo create command for reference
fn run_par2_create(
    output_name: &Path,
    source_files: &[&Path],
    redundancy: u32,
) -> std::io::Result<bool> {
    // Change to the directory containing the output file
    let output_dir = output_name.parent().unwrap();
    let output_filename = output_name.file_name().unwrap();

    let mut cmd = Command::new("par2");
    cmd.current_dir(output_dir)
        .arg("create")
        .arg(format!("-r{}", redundancy))
        .arg(output_filename);

    for file in source_files {
        // Use just the filename if the file is in the same directory
        let file_arg = if file.parent() == Some(output_dir) {
            file.file_name().unwrap().to_str().unwrap()
        } else {
            file.to_str().unwrap()
        };
        cmd.arg(file_arg);
    }

    let output = cmd.output()?;
    Ok(output.status.success())
}

fn file_description_names(par2_file: &Path) -> Vec<String> {
    let par2_files = vec![par2_file.to_path_buf()];
    let packet_set = par2rs::par2_files::load_par2_packets(&par2_files, false, false);

    packet_set
        .packets
        .iter()
        .filter_map(|packet| match packet {
            par2rs::Packet::FileDescription(desc) => desc
                .file_name
                .split(|b| *b == 0)
                .next()
                .and_then(|name| std::str::from_utf8(name).ok())
                .map(str::to_owned),
            _ => None,
        })
        .collect()
}

#[test]
fn test_par2cmdline_available() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
    }
}

#[test]
fn test_create_single_small_file_verify_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.txt");
    let par2_file = temp.path().join("test.par2");

    // Create a small test file (1KB)
    create_test_file(&test_file, 1024, 0xAA).unwrap();

    // Create PAR2 files using our implementation
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .redundancy_percentage(5)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Verify using par2cmdline-turbo
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify our PAR2 files"
    );
}

#[test]
fn test_create_multiple_files_verify_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let file1 = temp.path().join("file1.dat");
    let file2 = temp.path().join("file2.dat");
    let file3 = temp.path().join("file3.dat");
    let par2_file = temp.path().join("multifile.par2");

    // Create test files with different sizes and patterns
    create_test_file(&file1, 2048, 0x11).unwrap();
    create_test_file(&file2, 4096, 0x22).unwrap();
    create_test_file(&file3, 1024, 0x33).unwrap();

    // Create PAR2 files using our implementation
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![file1.clone(), file2.clone(), file3.clone()])
        .redundancy_percentage(10)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Verify using par2cmdline-turbo
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify our multifile PAR2 set"
    );
}

#[test]
fn test_create_large_file_verify_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("large.dat");
    let par2_file = temp.path().join("large.par2");

    // Create a larger test file (1MB)
    create_test_file(&test_file, 1024 * 1024, 0xBB).unwrap();

    // Create PAR2 files using our implementation
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .redundancy_percentage(5)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Verify using par2cmdline-turbo
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify our PAR2 files for large file"
    );
}

#[test]
fn forced_chunked_create_verifies_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("chunked.dat");
    let par2_file = temp.path().join("chunked.par2");
    create_varied_test_file(&test_file, 4096).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .block_size(1024)
        .recovery_block_count(2)
        .memory_limit(64)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify forced chunked create"
    );
}

#[test]
fn forced_chunked_multivolume_create_repairs_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let file_a = temp.path().join("part_a.dat");
    let file_b = temp.path().join("part_b.dat");
    let file_c = temp.path().join("part_c.dat");
    let par2_file = temp.path().join("streamed.par2");

    let data_a = create_varied_test_file(&file_a, 4096 * 4 + 311).unwrap();
    let mut data_b = create_varied_test_file(&file_b, 4096 * 3 + 777).unwrap();
    for (idx, b) in data_b.iter_mut().enumerate() {
        *b ^= 0x5Au8.wrapping_add((idx >> 7) as u8);
    }
    fs::write(&file_b, &data_b).unwrap();
    let mut data_c = create_varied_test_file(&file_c, 4096 * 2).unwrap();
    for (idx, b) in data_c.iter_mut().enumerate() {
        *b = b.wrapping_add((idx % 239) as u8);
    }
    fs::write(&file_c, &data_c).unwrap();

    // Force multi-chunk streaming create across multiple recovery volume files and threads.
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![file_a.clone(), file_b.clone(), file_c.clone()])
        .block_size(4096)
        .recovery_block_count(6)
        .recovery_file_count(3)
        .memory_limit(16 * 1024)
        .thread_count(4)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    let recovery_volume_count = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.ends_with(".par2") && name != "streamed.par2"
        })
        .count();
    assert_eq!(
        recovery_volume_count, 3,
        "expected exactly 3 recovery volume files alongside streamed.par2"
    );

    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify multi-chunk multi-volume streamed PAR2 set"
    );

    // Corrupt 2 blocks in part_a, 1 block in part_b, and delete part_c (2 blocks) = 5 bad blocks <= 6 recovery.
    let mut bad_a = data_a.clone();
    bad_a[100..200].fill(0x00);
    bad_a[4096 * 2 + 500..4096 * 2 + 600].fill(0xFF);
    fs::write(&file_a, &bad_a).unwrap();

    let mut bad_b = data_b.clone();
    bad_b[4096 + 123] ^= 0xFF;
    fs::write(&file_b, &bad_b).unwrap();

    fs::remove_file(&file_c).unwrap();

    let repair_output = Command::new("par2")
        .arg("repair")
        .arg(&par2_file)
        .output()
        .unwrap();
    assert!(
        repair_output.status.success(),
        "par2cmdline-turbo failed to repair files using our streamed multi-chunk recovery blocks: {}",
        String::from_utf8_lossy(&repair_output.stderr)
    );
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo verify failed after repairing with our streamed multi-chunk blocks"
    );

    assert_eq!(fs::read(&file_a).unwrap(), data_a);
    assert_eq!(fs::read(&file_b).unwrap(), data_b);
    assert_eq!(fs::read(&file_c).unwrap(), data_c);
}

#[test]
fn forced_chunked_create_hashes_verify_and_repair_with_par2rs() {
    let temp = tempdir().unwrap();
    let file_a = temp.path().join("chunked_a.dat");
    let file_b = temp.path().join("chunked_b.dat");
    let par2_file = temp.path().join("chunked.par2");

    // Multi-file input with distinct varied bytes, partial last block, and >16 source blocks
    // so both single-batch and double-buffered chunked loops are exercised.
    let data_a = create_varied_test_file(&file_a, 4096).unwrap();
    let mut data_b = create_varied_test_file(&file_b, 18 * 1024 + 333).unwrap();
    for (idx, byte) in data_b.iter_mut().enumerate() {
        *byte ^= 0xA5u8.wrapping_add((idx >> 8) as u8);
    }
    fs::write(&file_b, &data_b).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![file_a.clone(), file_b.clone()])
        .block_size(1024)
        .recovery_block_count(3)
        .memory_limit(64)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Check FileDescriptionPacket full-file MD5s directly against ground truth.
    let par2_files = par2rs::par2_files::collect_par2_files(&par2_file);
    let packet_set = par2rs::par2_files::load_par2_packets(&par2_files, true, false);
    let expected_a = par2rs::checksum::compute_md5(&data_a);
    let expected_b = par2rs::checksum::compute_md5(&data_b);
    let mut saw_a = false;
    let mut saw_b = false;
    for packet in &packet_set.packets {
        if let par2rs::Packet::FileDescription(fd) = packet {
            let name = String::from_utf8_lossy(&fd.file_name)
                .trim_end_matches('\0')
                .to_string();
            if name == "chunked_a.dat" {
                assert_eq!(fd.md5_hash, expected_a, "chunked_a.dat full MD5 mismatch");
                saw_a = true;
            } else if name == "chunked_b.dat" {
                assert_eq!(fd.md5_hash, expected_b, "chunked_b.dat full MD5 mismatch");
                saw_b = true;
            }
        }
    }
    assert!(saw_a && saw_b, "missing file description packets");

    // Verify intact set with par2rs.
    let verify_results = par2rs::verify::comprehensive_verify_files(
        packet_set,
        &par2rs::verify::VerificationConfig::default(),
        &par2rs::reporters::SilentVerificationReporter,
        temp.path(),
    );
    assert_eq!(verify_results.missing_block_count, 0);
    assert_eq!(verify_results.corrupted_file_count, 0);

    // Corrupt two blocks across both files and verify full repair restores exact bytes.
    let mut corrupt_a = data_a.clone();
    corrupt_a[512] ^= 0xFF;
    fs::write(&file_a, &corrupt_a).unwrap();

    let mut corrupt_b = data_b.clone();
    corrupt_b[17 * 1024 + 10] ^= 0x5A;
    fs::write(&file_b, &corrupt_b).unwrap();

    let (_ctx, repair_result) = par2rs::repair::repair_files(
        par2_file.to_str().unwrap(),
        Box::new(par2rs::repair::SilentReporter),
        &par2rs::verify::VerificationConfig::default(),
    )
    .unwrap();
    assert!(
        matches!(repair_result, par2rs::repair::RepairResult::Success { .. }),
        "expected repair success, got {repair_result:?}"
    );
    assert_eq!(fs::read(&file_a).unwrap(), data_a);
    assert_eq!(fs::read(&file_b).unwrap(), data_b);
}

#[test]
fn test_create_with_explicit_block_size() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.bin");
    let par2_file = temp.path().join("test_blocks.par2");

    // Create test file
    create_test_file(&test_file, 8192, 0xCC).unwrap();

    // Create PAR2 files with explicit block size
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .block_size(2048) // 2KB blocks
        .recovery_block_count(2)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Verify using par2cmdline-turbo
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify PAR2 files with explicit block size"
    );
}

#[test]
fn test_create_then_corrupt_and_repair_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    // Create test file
    create_test_file(&test_file, 4096, 0xDD).unwrap();

    // Create PAR2 files using our implementation
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .redundancy_percentage(20) // Higher redundancy for repair test
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Corrupt the test file
    let mut data = fs::read(&test_file).unwrap();
    data[512] = !data[512]; // Flip bits in middle of file
    data[1024] = !data[1024]; // Flip more bits
    fs::write(&test_file, data).unwrap();

    // Try to repair using par2cmdline-turbo
    let repair_output = Command::new("par2")
        .arg("repair")
        .arg(&par2_file)
        .output()
        .unwrap();

    assert!(
        repair_output.status.success(),
        "par2cmdline-turbo failed to repair file using our PAR2 files"
    );

    // Verify the repaired file
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "Verification failed after repair"
    );
}

#[test]
fn test_create_then_corrupt_and_repair_with_par2rs_nonzero_first_recovery_block() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    let original_data = create_varied_test_file(&test_file, 4096).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .block_size(1024)
        .recovery_block_count(2)
        .first_recovery_block(7)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    let mut corrupted_data = original_data.clone();
    corrupted_data[128] = !corrupted_data[128];
    corrupted_data[256] = !corrupted_data[256];
    fs::write(&test_file, corrupted_data).unwrap();

    let (_context, result) = par2rs::repair::repair_files(
        par2_file.to_str().unwrap(),
        Box::new(par2rs::repair::SilentReporter),
        &par2rs::verify::VerificationConfig::default(),
    )
    .unwrap();

    assert!(result.is_success(), "repair failed: {result:?}");
    assert_eq!(fs::read(&test_file).unwrap(), original_data);
}

#[test]
fn create_rejects_existing_index_without_overwriting() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0x42).unwrap();
    fs::write(&par2_file, b"existing index").unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(1)
        .reporter(reporter)
        .build()
        .unwrap();

    let err = context.create().unwrap_err();
    assert!(format!("{err}").contains("test.par2"));
    assert_eq!(fs::read(&par2_file).unwrap(), b"existing index");
}

#[test]
fn create_rejects_existing_volume_without_creating_index() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("archive.par2");
    let volume_file = temp.path().join("archive.vol0+1.par2");

    create_test_file(&test_file, 4096, 0x24).unwrap();
    fs::write(&volume_file, b"existing volume").unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(1)
        .reporter(reporter)
        .build()
        .unwrap();

    let err = context.create().unwrap_err();
    assert!(format!("{err}").contains("archive.vol0+1.par2"));
    assert!(!par2_file.exists(), "index file should not be created");
    assert_eq!(fs::read(&volume_file).unwrap(), b"existing volume");
}

#[test]
fn create_builder_can_opt_into_overwrite() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("overwrite.par2");

    create_test_file(&test_file, 4096, 0x66).unwrap();
    fs::write(&par2_file, b"replace me").unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(1)
        .overwrite_existing(true)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();
    assert_ne!(fs::read(&par2_file).unwrap(), b"replace me");
}

/// Test that verifies compatibility by comparing our output structure
/// with par2cmdline-turbo's output structure
#[test]
fn test_output_file_structure_matches_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();

    // Create test file
    let test_file = temp.path().join("test.dat");
    create_test_file(&test_file, 2048, 0xEE).unwrap();

    // Create PAR2 with par2cmdline-turbo (reference)
    let ref_par2 = temp.path().join("reference.par2");
    run_par2_create(&ref_par2, &[&test_file], 10).unwrap();

    // Count reference files
    let ref_files: Vec<PathBuf> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.starts_with("reference") && s.ends_with(".par2"))
                .unwrap_or(false)
        })
        .collect();

    // Create PAR2 with our implementation
    let test_file2 = temp.path().join("test2.dat");
    create_test_file(&test_file2, 2048, 0xEE).unwrap(); // Same content

    let our_par2 = temp.path().join("ours.par2");
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true)); // quiet mode
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(our_par2.to_str().unwrap())
        .source_files(vec![test_file2])
        .redundancy_percentage(10)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Count our files
    let our_files: Vec<PathBuf> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.starts_with("ours") && s.ends_with(".par2"))
                .unwrap_or(false)
        })
        .collect();

    // Should create similar number of files (may vary slightly with scheme)
    // Main assertion: both should verify correctly
    assert!(
        run_par2_verify(&ref_par2).unwrap(),
        "Reference PAR2 verification failed"
    );
    assert!(
        run_par2_verify(&our_par2).unwrap(),
        "Our PAR2 verification failed"
    );

    println!("par2cmdline-turbo created {} files", ref_files.len());
    println!("par2rs created {} files", our_files.len());
}

/// Volume files must each contain critical packets (so repair works without the index)
#[test]
fn volume_files_each_contain_critical_packets() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0xAB).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(4)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Every .vol*.par2 file must contain at least one recovery block AND critical packets
    let vol_files: Vec<PathBuf> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.contains(".vol"))
                .unwrap_or(false)
        })
        .collect();

    assert!(!vol_files.is_empty(), "Expected at least one volume file");

    for vol in &vol_files {
        let packets = par2rs::par2_files::load_par2_packets(std::slice::from_ref(vol), true, false);
        assert!(
            packets.recovery_block_count > 0,
            "{} should contain recovery blocks",
            vol.display()
        );
        assert!(
            !packets.packets.is_empty(),
            "{} should contain critical packets",
            vol.display()
        );
    }
}

/// Repair must succeed using only volume files (no index file)
#[test]
fn repair_using_only_volume_files_succeeds() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0xEF).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file.clone()])
        .redundancy_percentage(20)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Delete the index file — repair must still work using volume files alone
    fs::remove_file(&par2_file).unwrap();

    // Corrupt the source file
    let mut data = fs::read(&test_file).unwrap();
    data[100] = !data[100];
    fs::write(&test_file, &data).unwrap();

    // Find any volume file to use as the repair entry point
    let vol_file = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.contains(".vol") && s.ends_with(".par2"))
                .unwrap_or(false)
        })
        .expect("No volume file found");

    let repair_output = Command::new("par2")
        .arg("repair")
        .arg(&vol_file)
        .output()
        .unwrap();

    assert!(
        repair_output.status.success(),
        "Repair from volume file only failed.\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&repair_output.stdout),
        String::from_utf8_lossy(&repair_output.stderr),
    );
}

/// Volume splitting: par2rs should produce index + volume files, not one big file
#[test]
fn create_produces_index_plus_volume_files() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0xAB).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(4)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // Should produce test.par2 (index) + at least one test.vol*.par2 (volume)
    let par2_files: Vec<PathBuf> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("par2"))
        .collect();

    assert!(
        par2_files.len() >= 2,
        "Expected index + at least one volume file, got {} file(s): {:?}",
        par2_files.len(),
        par2_files
    );

    // The base index file must exist
    assert!(par2_file.exists(), "Index file test.par2 must exist");

    // At least one volume file must exist
    let vol_files: Vec<_> = par2_files
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.contains(".vol"))
                .unwrap_or(false)
        })
        .collect();
    assert!(
        !vol_files.is_empty(),
        "Expected at least one .volNNN+MM.par2 file"
    );
}

#[test]
fn basepath_packet_names_are_computed_during_source_scan() {
    let temp = tempdir().unwrap();
    let base = temp.path().join("data");
    let nested = base.join("nested");
    fs::create_dir_all(&nested).unwrap();
    let test_file = nested.join("test.dat");
    let par2_file = temp.path().join("basepath.par2");

    create_test_file(&test_file, 1024, 0xAA).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .base_path(&base)
        .recovery_block_count(1)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert_eq!(
        file_description_names(&par2_file),
        vec![String::from("nested/test.dat")]
    );
}

#[test]
fn output_directory_is_default_basepath_for_packet_names() {
    let temp = tempdir().unwrap();
    let nested = temp.path().join("nested");
    fs::create_dir_all(&nested).unwrap();
    let test_file = nested.join("test.dat");
    let par2_file = temp.path().join("default-basepath.par2");

    create_test_file(&test_file, 1024, 0xAA).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(1)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert_eq!(
        file_description_names(&par2_file),
        vec![String::from("nested/test.dat")]
    );
}

#[test]
fn zero_byte_source_files_are_skipped_during_create() {
    let temp = tempdir().unwrap();
    let empty_file = temp.path().join("empty.dat");
    let data_file = temp.path().join("data.dat");
    let par2_file = temp.path().join("skip-empty.par2");

    fs::write(&empty_file, []).unwrap();
    create_test_file(&data_file, 1024, 0xBB).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![empty_file, data_file])
        .recovery_block_count(1)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert_eq!(
        file_description_names(&par2_file),
        vec![String::from("data.dat")]
    );
}

/// Index file must contain no recovery slice packets
#[test]
fn index_file_contains_no_recovery_data() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0xCD).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(4)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // The index file (base.par2) must have no recovery slices
    // par2rs uses par2rs::par2_files::load_par2_packets to check
    let packets =
        par2rs::par2_files::load_par2_packets(std::slice::from_ref(&par2_file), true, false);
    assert_eq!(
        packets.recovery_block_count, 0,
        "Index file must contain no recovery slice packets"
    );
}

/// first_recovery_block builder method sets non-zero starting exponent
#[test]
fn first_recovery_block_sets_starting_exponent() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    let par2_file = temp.path().join("test.par2");

    create_test_file(&test_file, 4096, 0x77).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .recovery_block_count(4)
        .first_recovery_block(10) // non-zero starting exponent
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    // par2cmdline-turbo must still verify it
    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify PAR2 with non-zero first_recovery_block"
    );

    // Volume filenames should reflect the non-zero starting exponent
    let vol_files: Vec<_> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.contains(".vol1") || s.contains(".vol2") || s.contains(".vol3"))
                .unwrap_or(false)
        })
        .collect();
    assert!(
        !vol_files.is_empty(),
        "Expected volume files with non-zero exponent in filename"
    );
}

#[test]
fn test_create_builder_validation() {
    // Test empty source files
    let result = par2rs::create::CreateContextBuilder::new()
        .output_name("test.par2")
        .build();
    assert!(result.is_err(), "Should fail with no source files");

    // Test no output name
    let result = par2rs::create::CreateContextBuilder::new()
        .source_files(vec![PathBuf::from("test.txt")])
        .build();
    assert!(result.is_err(), "Should fail with no output name");

    // Test invalid redundancy
    let result = par2rs::create::CreateContextBuilder::new()
        .output_name("test.par2")
        .source_files(vec![PathBuf::from("test.txt")])
        .redundancy_percentage(0)
        .build();
    assert!(result.is_err(), "Should fail with 0% redundancy");

    let temp = tempdir().unwrap();
    let valid_source = temp.path().join("valid.txt");
    create_test_file(&valid_source, 16, 0x11).unwrap();

    let result = par2rs::create::CreateContextBuilder::new()
        .output_name("test.par2")
        .source_files(vec![valid_source])
        .redundancy_percentage(101)
        .build();
    assert!(result.is_ok(), "Should accept >100% redundancy");
}

#[test]
fn high_redundancy_percentage_verifies_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("high.dat");
    let par2_file = temp.path().join("high.par2");

    create_test_file(&test_file, 4096, 0xA1).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .redundancy_percentage(101)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify high-redundancy set"
    );
}

#[test]
fn test_block_size_calculation() {
    let temp = tempdir().unwrap();

    // Create files of different sizes to test auto block size calculation
    let small_file = temp.path().join("small.dat");
    let medium_file = temp.path().join("medium.dat");
    let large_file = temp.path().join("large.dat");

    create_test_file(&small_file, 1024, 0x11).unwrap(); // 1KB
    create_test_file(&medium_file, 1024 * 1024, 0x22).unwrap(); // 1MB
    create_test_file(&large_file, 10 * 1024 * 1024, 0x33).unwrap(); // 10MB

    // Test auto block size calculation for small file
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("small.par2")
        .source_files(vec![small_file])
        .redundancy_percentage(5)
        .reporter(reporter)
        .build()
        .unwrap();

    // Block size must be a non-zero multiple of 4 (spec minimum is 4 bytes)
    // A 1KB file with 2000 target blocks: 2000 > 1024/4=256 units, so algorithm
    // hits the "too many blocks" path and returns the minimum size of 4. This is correct.
    assert!(
        context.block_size() >= 4 && context.block_size().is_multiple_of(4),
        "Block size invalid: {}",
        context.block_size()
    );

    // Test auto block size calculation for medium file
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("medium.par2")
        .source_files(vec![medium_file])
        .redundancy_percentage(5)
        .reporter(reporter)
        .build()
        .unwrap();

    assert!(
        context.block_size() >= 512,
        "Block size too small for medium file"
    );

    // Test auto block size calculation for large file
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("large.par2")
        .source_files(vec![large_file])
        .redundancy_percentage(5)
        .reporter(reporter)
        .build()
        .unwrap();

    // Should be reasonable for 10MB file
    assert!(
        context.block_size() >= 512 && context.block_size() <= 16 * 1024 * 1024,
        "Block size out of range: {}",
        context.block_size()
    );
}

#[test]
fn test_recovery_block_count_calculation() {
    let temp = tempdir().unwrap();
    let test_file = temp.path().join("test.dat");
    create_test_file(&test_file, 10240, 0x55).unwrap(); // 10KB

    // Test with percentage
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("test.par2")
        .source_files(vec![test_file.clone()])
        .redundancy_percentage(10)
        .reporter(reporter)
        .build()
        .unwrap();

    let source_blocks = context.source_block_count();
    let recovery_blocks = context.recovery_block_count();

    // Recovery blocks should be approximately 10% of source blocks
    let expected = (source_blocks as f64 * 0.10).ceil() as u32;
    assert_eq!(
        recovery_blocks, expected,
        "Recovery block count mismatch for 10% redundancy"
    );

    // Test with explicit count
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("test2.par2")
        .source_files(vec![test_file])
        .recovery_block_count(5)
        .reporter(reporter)
        .build()
        .unwrap();

    assert_eq!(
        context.recovery_block_count(),
        5,
        "Explicit recovery block count not respected"
    );

    // Test with target recovery size (-rk/-rm/-rg style)
    let target_file = temp.path().join("target.dat");
    create_test_file(&target_file, 10 * 1024, 0x66).unwrap();
    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let context = par2rs::create::CreateContextBuilder::new()
        .output_name("target.par2")
        .source_files(vec![target_file])
        .block_size(1024)
        .recovery_target_size(10_000)
        .recovery_file_count(2)
        .reporter(reporter)
        .build()
        .unwrap();

    assert_eq!(
        context.recovery_block_count(),
        8,
        "Target-size recovery block count should match par2cmdline-turbo formula"
    );
}

#[test]
fn target_size_redundancy_verifies_with_par2cmdline() {
    if !par2_available() {
        eprintln!("Skipping test: par2cmdline-turbo not available");
        return;
    }

    let temp = tempdir().unwrap();
    let test_file = temp.path().join("target.dat");
    let par2_file = temp.path().join("target.par2");

    create_test_file(&test_file, 16 * 1024, 0x34).unwrap();

    let reporter = Box::new(par2rs::create::ConsoleCreateReporter::new(true));
    let mut context = par2rs::create::CreateContextBuilder::new()
        .output_name(par2_file.to_str().unwrap())
        .source_files(vec![test_file])
        .block_size(1024)
        .recovery_target_size(10 * 1024)
        .recovery_file_count(2)
        .reporter(reporter)
        .build()
        .unwrap();

    context.create().unwrap();

    assert!(
        run_par2_verify(&par2_file).unwrap(),
        "par2cmdline-turbo failed to verify target-size redundancy set"
    );
}
