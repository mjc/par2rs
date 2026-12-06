use par2rs::repair::{
    repair_files_with_base_path, repair_files_with_base_path_and_extra_files, RepairResult,
    SilentReporter,
};
use par2rs::verify::VerificationConfig;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn create_par2_set(
    dir: &Path,
    files: &[(&str, Vec<u8>)],
    slice_size: u64,
    recovery_count: usize,
) -> PathBuf {
    let mut paths = Vec::with_capacity(files.len());
    for (name, data) in files {
        let p = dir.join(name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, data).expect("write source file");
        paths.push(p);
    }
    let out_base = dir.join("archive.par2");
    let output_stem = dir.join("archive");
    let mut ctx = par2rs::create::CreateContextBuilder::new()
        .block_size(slice_size)
        .recovery_block_count(recovery_count as u32)
        .base_path(dir.to_path_buf())
        .source_files(paths)
        .output_name(output_stem.to_string_lossy().into_owned())
        .quiet(true)
        .build()
        .expect("build create context");
    ctx.create().expect("create par2 files");
    out_base
}

fn synthetic_bytes(seed: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517c_c1b7_2722_0a95;
    for b in &mut out {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state >> 24) as u8;
    }
    out
}

#[test]
fn heavy_multifile_repair_succeeds_across_threads_and_tight_memory_limits() {
    let slice_size = 65_536u64;
    let file_specs: Vec<(String, Vec<u8>)> = (0..18)
        .map(|i| {
            // Mix aligned 2-slice files and partial-tail files.
            let len = if i % 4 == 0 {
                131_072 + 1234 + i * 71
            } else {
                131_072
            };
            (format!("file_{i:02}.bin"), synthetic_bytes(i + 1, len))
        })
        .collect();
    let refs: Vec<(&str, Vec<u8>)> = file_specs
        .iter()
        .map(|(n, d)| (n.as_str(), d.clone()))
        .collect();

    for &(threads, memory_limit) in &[
        (1usize, None),
        (4usize, None),
        (4usize, Some(512 * 1024)),
        (2usize, Some(128 * 1024)),
    ] {
        let temp = TempDir::new().expect("temp dir");
        let par2_path = create_par2_set(temp.path(), &refs, slice_size, 14);

        // Delete one entire partial-tail file (3 slices) and corrupt 8 other slices across 6 files.
        fs::remove_file(temp.path().join("file_00.bin")).expect("remove file_00");
        for &file_idx in &[1usize, 3, 5, 7, 11, 15] {
            let p = temp.path().join(format!("file_{file_idx:02}.bin"));
            let mut data = fs::read(&p).expect("read damaged");
            for i in 0..16 {
                data[1024 + i] ^= 0xA5;
            }
            if file_idx < 5 {
                let off = slice_size as usize + 500;
                for i in 0..16 {
                    data[off + i] ^= 0x5A;
                }
            }
            fs::write(&p, &data).expect("write damaged");
        }

        let mut cfg = VerificationConfig::for_repair(threads, threads > 1);
        cfg.memory_limit = memory_limit;
        let (_ctx, res) = repair_files_with_base_path(
            par2_path.to_str().expect("utf8 path"),
            Box::new(SilentReporter::new()),
            &cfg,
            None,
        )
        .expect("repair");

        match res {
            RepairResult::Success { files_repaired, .. } => {
                assert!(files_repaired >= 1, "expected at least one repaired file");
            }
            other => panic!("expected RepairResult::Success, got {other:?}"),
        }

        for (name, expected) in &file_specs {
            let actual = fs::read(temp.path().join(name)).expect("read repaired");
            assert_eq!(&actual, expected, "content mismatch for {name}");
        }
    }
}

#[test]
fn truncation_only_and_readonly_target_repair_succeed() {
    let temp = TempDir::new().expect("temp dir");
    let orig_a = synthetic_bytes(11, 70_000);
    let orig_b = synthetic_bytes(22, 65_536);
    let par2_path = create_par2_set(
        temp.path(),
        &[("a.bin", orig_a.clone()), ("b.bin", orig_b.clone())],
        32_768,
        3,
    );

    // Append trailing garbage to a.bin (all valid slices remain intact, missing_slices is empty).
    let a_path = temp.path().join("a.bin");
    let mut extended = orig_a.clone();
    extended.extend_from_slice(&[0xDE; 512]);
    fs::write(&a_path, &extended).expect("extend a.bin");

    // Corrupt slice 0 of b.bin and make b.bin read-only so in-place open falls back to atomic temp rename.
    let b_path = temp.path().join("b.bin");
    let mut b_corrupt = orig_b.clone();
    b_corrupt[100..132].fill(0x00);
    fs::write(&b_path, &b_corrupt).expect("corrupt b.bin");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&b_path).expect("meta").permissions();
        perms.set_mode(0o444);
        fs::set_permissions(&b_path, perms).expect("chmod 444");
    }

    let cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
    )
    .expect("repair");
    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(&a_path).expect("read a"), orig_a);
    assert_eq!(fs::read(&b_path).expect("read b"), orig_b);
}

#[cfg(unix)]
#[test]
fn symlink_target_repair_replaces_link_without_mutating_pointee() {
    let temp = TempDir::new().expect("temp dir");
    let orig = synthetic_bytes(33, 65_536);
    let par2_path = create_par2_set(temp.path(), &[("link.bin", orig.clone())], 32_768, 2);

    let external_path = temp.path().join("external_pointee.bin");
    let mut external_data = orig.clone();
    external_data[0..32].fill(0x55);
    fs::write(&external_path, &external_data).expect("write external");

    let link_path = temp.path().join("link.bin");
    fs::remove_file(&link_path).expect("remove orig link.bin");
    std::os::unix::fs::symlink(&external_path, &link_path).expect("create symlink");

    let cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
    )
    .expect("repair");
    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(&link_path).expect("read repaired"), orig);
    assert_eq!(
        fs::read(&external_path).expect("read external"),
        external_data,
        "symlink target file must remain untouched"
    );
}

#[test]
fn extra_files_containing_target_and_par2_paths_still_repair_and_restore_renamed() {
    let temp = TempDir::new().expect("temp dir");
    let orig_a = synthetic_bytes(41, 65_536);
    let orig_b = synthetic_bytes(42, 65_536);
    let par2_path = create_par2_set(
        temp.path(),
        &[("a.bin", orig_a.clone()), ("b.bin", orig_b.clone())],
        32_768,
        2,
    );

    // Passing target and .par2 paths in extra_files simulates `par2 r archive.par2 *`.
    let extra = vec![
        par2_path.clone(),
        temp.path().join("a.bin"),
        temp.path().join("b.bin"),
    ];
    let mut cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path_and_extra_files(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
        &extra,
    )
    .expect("repair");
    assert!(matches!(res, RepairResult::NoRepairNeeded { .. }));

    // Now test genuine renamed file recovery when passed via extra_files.
    let renamed = temp.path().join("misnamed_b.bin");
    fs::rename(temp.path().join("b.bin"), &renamed).expect("rename b");
    cfg.threads = 2;
    let extra_with_renamed = vec![
        par2_path.clone(),
        temp.path().join("a.bin"),
        renamed.clone(),
    ];
    let (_ctx, res) = repair_files_with_base_path_and_extra_files(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
        &extra_with_renamed,
    )
    .expect("repair renamed");
    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(temp.path().join("b.bin")).expect("read b"), orig_b);
    assert!(
        renamed.with_extension("bin.1").exists()
            || temp.path().join("b.bin.1").exists()
            || !renamed.exists()
    );
}

#[test]
fn displaced_blocks_reassembly_repairs_exact_bytes() {
    let temp = TempDir::new().expect("temp dir");
    let orig = synthetic_bytes(55, 131_072);
    let par2_path = create_par2_set(temp.path(), &[("disp.bin", orig.clone())], 32_768, 2);

    // Prepend 777 bytes so valid blocks sit at displaced offsets and corrupt slice 0.
    let disp_path = temp.path().join("disp.bin");
    let mut displaced = vec![0xABu8; 777];
    displaced.extend_from_slice(&orig);
    displaced[777 + 100..777 + 132].fill(0x00);
    fs::write(&disp_path, &displaced).expect("write displaced");

    let cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
    )
    .expect("repair");
    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(&disp_path).expect("read repaired"), orig);
}

#[test]
fn multipass_odd_remainder_stripe_with_two_threads_does_not_panic() {
    // Reproduces first-stripe < slice_size with 2 missing slices, 2 threads, and odd
    // remainder slice size (46,336 B) across both 1 MiB and 256 KiB memory budgets.
    let slice_size = 46_336u64;
    let orig = synthetic_bytes(66, (slice_size * 4) as usize);
    for &budget in &[1024 * 1024usize, 256 * 1024usize] {
        let temp = TempDir::new().expect("temp dir");
        let par2_path = create_par2_set(temp.path(), &[("odd.bin", orig.clone())], slice_size, 3);
        let target_path = temp.path().join("odd.bin");
        let mut damaged = orig.clone();
        damaged[500..532].fill(0x11);
        damaged[slice_size as usize + 500..slice_size as usize + 532].fill(0x22);
        fs::write(&target_path, &damaged).expect("write damaged");

        let mut cfg = VerificationConfig::for_repair(2, true);
        cfg.memory_limit = Some(budget);
        let (_ctx, res) = repair_files_with_base_path(
            par2_path.to_str().expect("utf8 path"),
            Box::new(SilentReporter::new()),
            &cfg,
            None,
        )
        .expect("repair");
        assert!(matches!(res, RepairResult::Success { .. }));
        assert_eq!(fs::read(&target_path).expect("read repaired"), orig);
    }
}

#[test]
fn extra_file_supplying_damaged_slice_repairs_corrupt_target() {
    let slice_size = 32_768usize;
    let orig = synthetic_bytes(77, slice_size * 3);

    // Case 1: Only slice 0 is damaged on disk while extra_donor supplies valid slice 0
    // (0 damaged blocks reported globally, yet target file on disk is still corrupt!).
    {
        let temp = TempDir::new().expect("temp dir");
        let par2_path = create_par2_set(
            temp.path(),
            &[("target.bin", orig.clone())],
            slice_size as u64,
            1,
        );
        let target_path = temp.path().join("target.bin");
        let mut corrupt = orig.clone();
        corrupt[200..264].fill(0xFF);
        fs::write(&target_path, &corrupt).expect("write corrupt target");

        let extra_path = temp.path().join("donor.bin");
        let mut donor = orig[0..slice_size].to_vec();
        donor.extend_from_slice(b"trailing_extra_bytes_so_not_renamed");
        fs::write(&extra_path, &donor).expect("write donor");

        let cfg = VerificationConfig::for_repair(2, true);
        let (_ctx, res) = repair_files_with_base_path_and_extra_files(
            par2_path.to_str().expect("utf8 path"),
            Box::new(SilentReporter::new()),
            &cfg,
            None,
            &[extra_path],
        )
        .expect("repair");
        assert!(
            matches!(res, RepairResult::Success { .. }),
            "must repair corrupt target rather than returning NoRepairNeeded, got {res:?}"
        );
        assert_eq!(fs::read(&target_path).expect("read repaired"), orig);
    }

    // Case 2: Both slice 0 and slice 1 are damaged on disk, donor supplies slice 0,
    // and RS must use slice 0 from donor (not corrupt target.bin) to rebuild slice 1.
    {
        let temp = TempDir::new().expect("temp dir");
        let par2_path = create_par2_set(
            temp.path(),
            &[("target.bin", orig.clone())],
            slice_size as u64,
            1,
        );
        let target_path = temp.path().join("target.bin");
        let mut corrupt = orig.clone();
        corrupt[200..264].fill(0xFF);
        corrupt[slice_size + 200..slice_size + 264].fill(0xAA);
        fs::write(&target_path, &corrupt).expect("write corrupt target");

        let extra_path = temp.path().join("donor.bin");
        let mut donor = vec![0x99u8; 123];
        donor.extend_from_slice(&orig[0..slice_size]);
        fs::write(&extra_path, &donor).expect("write donor");

        let cfg = VerificationConfig::for_repair(2, true);
        let (_ctx, res) = repair_files_with_base_path_and_extra_files(
            par2_path.to_str().expect("utf8 path"),
            Box::new(SilentReporter::new()),
            &cfg,
            None,
            &[extra_path],
        )
        .expect("repair");
        assert!(matches!(res, RepairResult::Success { .. }));
        assert_eq!(fs::read(&target_path).expect("read repaired"), orig);
    }
}

#[cfg(unix)]
#[test]
fn hardlinked_backup_retains_original_bytes_and_preexisting_par2_tmp_stays_intact() {
    let temp = TempDir::new().expect("temp dir");
    let slice_size = 32_768u64;
    let orig = synthetic_bytes(88, 131_072);
    let par2_path = create_par2_set(temp.path(), &[("linked.bin", orig.clone())], slice_size, 2);

    let target_path = temp.path().join("linked.bin");
    let mut corrupt = orig.clone();
    corrupt[1024..1088].fill(0x00);
    fs::write(&target_path, &corrupt).expect("write corrupt");

    // Hard-linked backup shares the corrupt inode before repair.
    let hardlink_backup = temp.path().join("linked_backup.bin");
    fs::hard_link(&target_path, &hardlink_backup).expect("create hard link");

    // Pre-existing `.par2_tmp` symlink pointing to an external sentinel file.
    let legacy_tmp = temp.path().join("linked.bin.par2_tmp");
    let external = temp.path().join("sentinel.bin");
    fs::write(&external, b"untouched sentinel").expect("write sentinel");
    std::os::unix::fs::symlink(&external, &legacy_tmp).expect("create legacy_tmp symlink");

    // Pre-existing regular `.par2_tmp` for another missing target case won't be overwritten either.
    let cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
    )
    .expect("repair");

    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(&target_path).expect("read repaired"), orig);
    assert_eq!(
        fs::read(&hardlink_backup).expect("read hardlink backup"),
        corrupt,
        "hard-linked alias must retain pre-repair bytes when target is repaired"
    );
    assert_eq!(
        fs::read(&external).expect("read sentinel"),
        b"untouched sentinel",
        "pre-existing .par2_tmp symlink must not be followed"
    );
    assert!(fs::symlink_metadata(&legacy_tmp).is_ok());
}

#[test]
fn healthy_present_file_ignores_displaced_extra_file_match_during_repair() {
    let slice_size = 32_768usize;
    let healthy_orig = synthetic_bytes(91, slice_size * 2);
    let broken_orig = synthetic_bytes(92, slice_size * 2);
    let temp = TempDir::new().expect("temp dir");
    let par2_path = create_par2_set(
        temp.path(),
        &[
            ("healthy.bin", healthy_orig.clone()),
            ("broken.bin", broken_orig.clone()),
        ],
        slice_size as u64,
        2,
    );

    // Corrupt slice 0 of broken.bin while leaving healthy.bin intact (`Present`).
    let broken_path = temp.path().join("broken.bin");
    let mut broken_damaged = broken_orig.clone();
    broken_damaged[128..192].fill(0xAA);
    fs::write(&broken_path, &broken_damaged).expect("corrupt broken.bin");

    // Provide an extra file containing slice 0 of healthy.bin at a displaced non-zero offset
    // with garbage elsewhere so GlobalVerificationEngine overwrites healthy.bin's merged
    // block_positions[0] with the displaced offset inside extra.bin.
    let extra_path = temp.path().join("displaced_healthy_copy.bin");
    let mut extra_data = vec![0xDEu8; 777];
    extra_data.extend_from_slice(&healthy_orig[..slice_size]);
    extra_data.extend_from_slice(&[0xADu8; 4096]);
    fs::write(&extra_path, &extra_data).expect("write extra");

    // If repair used the displaced extra-file offset against healthy.bin, slice 0 read from
    // healthy.bin would be shifted by 777 bytes and corrupt RS reconstruction of broken.bin!
    let cfg = VerificationConfig::for_repair(2, true);
    let (_ctx, res) = repair_files_with_base_path_and_extra_files(
        par2_path.to_str().expect("utf8 path"),
        Box::new(SilentReporter::new()),
        &cfg,
        None,
        &[extra_path],
    )
    .expect("repair");

    assert!(matches!(res, RepairResult::Success { .. }));
    assert_eq!(fs::read(&broken_path).expect("read broken"), broken_orig);
    assert_eq!(
        fs::read(temp.path().join("healthy.bin")).expect("read healthy"),
        healthy_orig
    );
}
