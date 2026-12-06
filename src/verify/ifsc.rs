//! IFSC-first parallel intra-file slice verification with bounded staging buffers.

use super::global_table::{FileBlockRef, GlobalBlockTable};
use super::utils::extract_file_name;
use crate::checksum::{
    compute_block_checksums, compute_block_checksums_padded, compute_md5, crc_zero_pad,
    FileMd5Hasher, Md5State,
};
use crate::domain::{Crc32Value, FileId, Md5Hash};
use crate::packets::FileDescriptionPacket;
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(unix))]
use std::sync::Mutex;
use std::time::SystemTime;

/// Default total staging buffer budget across verify workers (32 MiB).
pub(super) const DEFAULT_VERIFY_STAGING_BUDGET: usize = 32 * 1024 * 1024;
/// Upper bound on a single worker's staging buffer (2 MiB).
pub(super) const MAX_WORKER_STAGING_BYTES: usize = 2 * 1024 * 1024;
/// Minimum per-worker staging buffer (64 KiB).
pub(super) const MIN_WORKER_STAGING_BYTES: usize = 64 * 1024;
/// Maximum simultaneously open target files during IFSC-first verification.
pub(super) const MAX_OPEN_IFSC_FILES: usize = 64;
/// PAR2 16 KiB file prefix MD5 length.
const HASH_16K_LEN: usize = 16 * 1024;

/// Open a regular file without blocking on FIFOs or special device nodes.
///
/// Rejects non-regular files (directories, FIFOs, sockets, device nodes) with
/// `ErrorKind::InvalidInput` before reading any bytes.
pub(super) fn open_regular_file_nonblocking(path: &Path) -> std::io::Result<File> {
    let pre_meta = std::fs::metadata(path)?;
    if !pre_meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "target path is not a regular file",
        ));
    }

    let file = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;

            let mut opts = OpenOptions::new();
            opts.read(true);
            if let Some(o_nonblock) = unix_o_nonblock_flag() {
                opts.custom_flags(o_nonblock);
            }
            opts.open(path)?
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;

            // FILE_SHARE_READ only: prevents concurrent writers, deletes, or renames
            // while the IFSC handle is open.
            OpenOptions::new()
                .read(true)
                .share_mode(0x0000_0001)
                .open(path)?
        }
        #[cfg(not(any(unix, windows)))]
        {
            OpenOptions::new().read(true).open(path)?
        }
    };

    let post_meta = file.metadata()?;
    if !post_meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "opened descriptor is not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(unix)]
const fn unix_o_nonblock_flag() -> Option<i32> {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "loongarch64",
            target_arch = "powerpc64",
            target_arch = "powerpc",
            target_arch = "s390x",
        )
    ))]
    {
        return Some(0o4000);
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        return Some(0x0004);
    }
    #[allow(unreachable_code)]
    None
}

/// Verified metadata for a target file that passed IFSC-first verification.
pub(super) struct IfscVerifiedFile<'a> {
    pub index: usize,
    pub file_id: FileId,
    pub file_name: String,
    pub file_length: u64,
    pub actual_16k: Md5Hash,
    pub slots: &'a [Option<FileBlockRef>],
}

/// Snapshot of handle/path metadata taken when opening an IFSC candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentitySnapshot {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileIdentitySnapshot {
    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev: meta.dev(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

/// Prepared IFSC-first candidate before slice verification.
struct IfscCandidate<'a> {
    index: usize,
    file_id: FileId,
    file_name: String,
    file_path: PathBuf,
    file_length: u64,
    actual_16k: Md5Hash,
    slots: &'a [Option<FileBlockRef>],
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    initial_identity: FileIdentitySnapshot,
    already_verified: bool,
    mismatch: AtomicBool,
}

/// One bounded unit of slice verification work.
struct IfscWorkUnit {
    candidate_idx: usize,
    start_slice: usize,
    count: usize,
    is_tail: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadOutcome {
    bytes_read: usize,
    hit_error: bool,
}

#[cfg(not(unix))]
fn read_full_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> ReadOutcome {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => {
                return ReadOutcome {
                    bytes_read: total,
                    hit_error: false,
                };
            }
            Ok(n) => total += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return ReadOutcome {
                    bytes_read: total,
                    hit_error: true,
                };
            }
        }
    }
    ReadOutcome {
        bytes_read: total,
        hit_error: false,
    }
}

#[cfg(unix)]
fn read_exact_at_or_eof(file: &File, mut offset: u64, buf: &mut [u8]) -> ReadOutcome {
    use std::os::unix::fs::FileExt;

    let mut total = 0usize;
    while total < buf.len() {
        match file.read_at(&mut buf[total..], offset) {
            Ok(0) => {
                return ReadOutcome {
                    bytes_read: total,
                    hit_error: false,
                };
            }
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return ReadOutcome {
                    bytes_read: total,
                    hit_error: true,
                };
            }
        }
    }
    ReadOutcome {
        bytes_read: total,
        hit_error: false,
    }
}

#[cfg(not(unix))]
fn read_exact_at_or_eof_locked(
    file_lock: &Mutex<File>,
    offset: u64,
    buf: &mut [u8],
) -> ReadOutcome {
    let Ok(mut file) = file_lock.lock() else {
        return ReadOutcome {
            bytes_read: 0,
            hit_error: true,
        };
    };
    if file.seek(SeekFrom::Start(offset)).is_err() {
        return ReadOutcome {
            bytes_read: 0,
            hit_error: true,
        };
    }
    read_full_or_eof(&mut *file, buf)
}

struct WorkerIo<'a> {
    buf: Vec<u8>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> WorkerIo<'a> {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    fn ensure_buf(&mut self, len: usize) {
        if self.buf.len() < len {
            // Allocate demand-zero via `vec!` rather than growing/touching old pages.
            self.buf = vec![0u8; len];
        }
    }

    fn read_at(&mut self, candidate: &IfscCandidate<'_>, offset: u64, len: usize) -> Option<&[u8]> {
        self.ensure_buf(len);
        let outcome = {
            #[cfg(unix)]
            {
                read_exact_at_or_eof(&candidate.file, offset, &mut self.buf[..len])
            }
            #[cfg(not(unix))]
            {
                read_exact_at_or_eof_locked(&candidate.file, offset, &mut self.buf[..len])
            }
        };
        if outcome.hit_error || outcome.bytes_read < len {
            None
        } else {
            Some(&self.buf[..len])
        }
    }

    fn read_at_into_offset(
        &mut self,
        candidate: &IfscCandidate<'_>,
        offset: u64,
        buf_offset: usize,
        len: usize,
    ) -> bool {
        let outcome = {
            #[cfg(unix)]
            {
                read_exact_at_or_eof(
                    &candidate.file,
                    offset,
                    &mut self.buf[buf_offset..buf_offset + len],
                )
            }
            #[cfg(not(unix))]
            {
                read_exact_at_or_eof_locked(
                    &candidate.file,
                    offset,
                    &mut self.buf[buf_offset..buf_offset + len],
                )
            }
        };
        !outcome.hit_error && outcome.bytes_read == len
    }
}

/// Compute bounded per-worker staging buffer budget in bytes.
pub(super) fn worker_staging_budget(num_workers: usize, memory_limit: Option<usize>) -> usize {
    let total_budget = memory_limit.unwrap_or(DEFAULT_VERIFY_STAGING_BUDGET);
    (total_budget / num_workers.max(1)).clamp(MIN_WORKER_STAGING_BYTES, MAX_WORKER_STAGING_BYTES)
}

/// Check if `file_id` has complete IFSC checksums covering every slice of `file_length`.
fn complete_ifsc_slots(
    block_table: &GlobalBlockTable,
    file_id: FileId,
    file_length: u64,
) -> Option<&[Option<FileBlockRef>]> {
    let block_size = block_table.block_size();
    if block_size == 0 || file_length == 0 {
        return None;
    }
    let expected_blocks = file_length.div_ceil(block_size) as usize;
    let slots = block_table.file_block_slots(file_id)?;
    if slots.len() != expected_blocks || slots.iter().any(Option::is_none) {
        return None;
    }
    Some(slots)
}

/// Prepare a single target file for IFSC-first verification.
///
/// Returns `None` whenever IFSC coverage is absent/incomplete, file size does
/// not match `file_description.file_length`, the file is not a regular file,
/// or the 16 KiB head MD5 mismatches.
fn prepare_candidate<'a>(
    index: usize,
    desc: &FileDescriptionPacket,
    base_dir: &Path,
    block_table: &'a GlobalBlockTable,
) -> Option<IfscCandidate<'a>> {
    // Only enable the IFSC-first shortcut on platforms where we can either
    // verify kernel file identity across open/revalidate (Unix dev/ino/ctime)
    // or prevent concurrent modification/replacement while the handle is open
    // (Windows FILE_SHARE_READ).
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (index, desc, base_dir, block_table);
        return None;
    }

    let slots = complete_ifsc_slots(block_table, desc.file_id, desc.file_length)?;
    let block_size = block_table.block_size() as usize;
    let file_name = extract_file_name(desc);
    let file_path = base_dir.join(&file_name);
    let file = open_regular_file_nonblocking(&file_path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != desc.file_length {
        return None;
    }
    let initial_identity = FileIdentitySnapshot::from_metadata(&meta);

    let head_len = desc.file_length.min(HASH_16K_LEN as u64) as usize;
    let mut head_buf = [0u8; HASH_16K_LEN];
    let head_outcome = {
        #[cfg(unix)]
        {
            read_exact_at_or_eof(&file, 0, &mut head_buf[..head_len])
        }
        #[cfg(not(unix))]
        {
            let mut handle = &file;
            read_full_or_eof(&mut handle, &mut head_buf[..head_len])
        }
    };
    if head_outcome.hit_error || head_outcome.bytes_read != head_len {
        return None;
    }

    let actual_16k = compute_md5(&head_buf[..head_len]);
    if actual_16k != desc.md5_16k {
        return None;
    }

    // Small single-slice files (<= 16 KiB) are already completely resident in `head_buf`.
    let mut already_verified = false;
    if desc.file_length <= HASH_16K_LEN as u64 && slots.len() == 1 {
        let expected = slots[0]?.checksums;
        let (md5, crc) = if head_len == block_size {
            compute_block_checksums(&head_buf[..head_len])
        } else {
            compute_block_checksums_padded(&head_buf[..head_len], block_size)
        };
        if md5 != expected.md5_hash || crc != expected.crc32 {
            return None;
        }
        already_verified = true;
    }

    Some(IfscCandidate {
        index,
        file_id: desc.file_id,
        file_name,
        file_path,
        file_length: desc.file_length,
        actual_16k,
        slots,
        #[cfg(unix)]
        file,
        #[cfg(not(unix))]
        file: Mutex::new(file),
        initial_identity,
        already_verified,
        mismatch: AtomicBool::new(false),
    })
}

fn revalidate_candidate(candidate: &IfscCandidate<'_>) -> bool {
    let handle_meta = {
        #[cfg(unix)]
        {
            candidate.file.metadata().ok()
        }
        #[cfg(not(unix))]
        {
            candidate
                .file
                .lock()
                .ok()
                .and_then(|file| file.metadata().ok())
        }
    };
    let Some(handle_meta) = handle_meta else {
        return false;
    };
    if !handle_meta.is_file() || handle_meta.len() != candidate.file_length {
        return false;
    }
    if FileIdentitySnapshot::from_metadata(&handle_meta) != candidate.initial_identity {
        return false;
    }

    let Ok(path_meta) = std::fs::metadata(&candidate.file_path) else {
        return false;
    };
    if !path_meta.is_file() || path_meta.len() != candidate.file_length {
        return false;
    }
    FileIdentitySnapshot::from_metadata(&path_meta) == candidate.initial_identity
}

fn choose_simd_width(total_full_slices: usize, num_workers: usize, use_parallel: bool) -> usize {
    let max_lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
    if !use_parallel || num_workers <= 1 {
        return max_lanes;
    }
    if max_lanes >= 16
        && (total_full_slices >= num_workers * 32
            || (total_full_slices >= num_workers * 16
                && total_full_slices.is_multiple_of(num_workers * 16)))
    {
        16
    } else if max_lanes >= 8 && total_full_slices >= num_workers * 8 {
        8
    } else if max_lanes >= 4 && total_full_slices >= num_workers * 4 {
        4
    } else if max_lanes >= 2 && total_full_slices >= num_workers * 2 {
        2
    } else {
        1
    }
}

fn build_work_units(
    candidates: &[IfscCandidate<'_>],
    block_size: usize,
    per_worker_budget: usize,
    num_workers: usize,
    use_parallel: bool,
) -> Vec<IfscWorkUnit> {
    let total_full_slices: usize = candidates
        .iter()
        .filter(|c| !c.already_verified)
        .map(|c| (c.file_length / block_size as u64) as usize)
        .sum();

    let simd_width = choose_simd_width(total_full_slices, num_workers, use_parallel);
    let unit_slices = if block_size <= per_worker_budget / simd_width.max(1) {
        let max_fit = (per_worker_budget / block_size).max(1);
        let target_unit = (max_fit / simd_width).max(1) * simd_width;
        if use_parallel && num_workers > 1 {
            let desired_tasks = num_workers * 3;
            let balanced_max = (total_full_slices / desired_tasks.max(1)).max(simd_width);
            target_unit.min((balanced_max / simd_width).max(1) * simd_width)
        } else {
            target_unit
        }
    } else {
        simd_width
    };

    let mut units = Vec::new();
    for (candidate_idx, candidate) in candidates.iter().enumerate() {
        if candidate.already_verified {
            continue;
        }
        let full_slices = (candidate.file_length / block_size as u64) as usize;
        let has_tail = !(candidate.file_length).is_multiple_of(block_size as u64);

        let mut start = 0usize;
        while start < full_slices {
            let count = (full_slices - start).min(unit_slices);
            units.push(IfscWorkUnit {
                candidate_idx,
                start_slice: start,
                count,
                is_tail: false,
            });
            start += count;
        }

        if has_tail {
            units.push(IfscWorkUnit {
                candidate_idx,
                start_slice: full_slices,
                count: 1,
                is_tail: true,
            });
        }
    }
    units
}

#[inline]
fn check_slice_pair(
    candidate: &IfscCandidate<'_>,
    slice_idx: usize,
    md5: Md5Hash,
    crc: Crc32Value,
) -> bool {
    let expected = candidate.slots[slice_idx]
        .expect("complete IFSC coverage checked")
        .checksums;
    crc == expected.crc32 && md5 == expected.md5_hash
}

fn verify_single_slice_streaming(
    io: &mut WorkerIo<'_>,
    candidate: &IfscCandidate<'_>,
    slice_idx: usize,
    slice_len: usize,
    block_size: usize,
    per_worker_budget: usize,
) -> bool {
    let base_offset = (slice_idx as u64).saturating_mul(block_size as u64);
    if slice_len <= per_worker_budget {
        let Some(data) = io.read_at(candidate, base_offset, slice_len) else {
            return false;
        };
        let (md5, crc) = if slice_len == block_size {
            compute_block_checksums(data)
        } else {
            compute_block_checksums_padded(data, block_size)
        };
        return check_slice_pair(candidate, slice_idx, md5, crc);
    }

    let chunk_cap = per_worker_budget.min(slice_len);
    io.ensure_buf(chunk_cap);
    let mut md5 = FileMd5Hasher::new();
    let mut crc = crc32fast::Hasher::new();
    let mut pos = 0usize;
    while pos < slice_len {
        if candidate.mismatch.load(Ordering::Relaxed) {
            return false;
        }
        let want = (slice_len - pos).min(chunk_cap);
        if !io.read_at_into_offset(candidate, base_offset + pos as u64, 0, want) {
            return false;
        }
        let chunk = &io.buf[..want];
        md5.update(chunk);
        crc.update(chunk);
        pos += want;
    }

    let zero_pad = block_size - slice_len;
    if zero_pad > 0 {
        md5.update_zero_pad(zero_pad);
    }
    let md5_hash = Md5Hash::new(md5.finalize_bytes());
    let crc_val = if zero_pad > 0 {
        Crc32Value::new(crc_zero_pad(crc.finalize(), zero_pad))
    } else {
        Crc32Value::new(crc.finalize())
    };
    check_slice_pair(candidate, slice_idx, md5_hash, crc_val)
}

fn verify_work_unit(
    io: &mut WorkerIo<'_>,
    candidates: &[IfscCandidate<'_>],
    unit: &IfscWorkUnit,
    block_size: usize,
    per_worker_budget: usize,
) {
    let candidate = &candidates[unit.candidate_idx];
    if candidate.mismatch.load(Ordering::Relaxed) {
        return;
    }

    if unit.is_tail {
        let tail_len = (candidate.file_length % block_size as u64) as usize;
        if !verify_single_slice_streaming(
            io,
            candidate,
            unit.start_slice,
            tail_len,
            block_size,
            per_worker_budget,
        ) {
            candidate.mismatch.store(true, Ordering::Relaxed);
        }
        return;
    }

    if unit.count == 1 {
        if !verify_single_slice_streaming(
            io,
            candidate,
            unit.start_slice,
            block_size,
            block_size,
            per_worker_budget,
        ) {
            candidate.mismatch.store(true, Ordering::Relaxed);
        }
        return;
    }

    let total_bytes = unit.count.saturating_mul(block_size);
    if total_bytes <= per_worker_budget {
        // Resident path: one contiguous positional read, then multi-buffer SIMD waves.
        let base_offset = (unit.start_slice as u64).saturating_mul(block_size as u64);
        let Some(data) = io.read_at(candidate, base_offset, total_bytes) else {
            candidate.mismatch.store(true, Ordering::Relaxed);
            return;
        };

        let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
        let mut processed = 0usize;
        while processed < unit.count {
            let chunk = (unit.count - processed).min(lanes);
            let mut refs = [&[][..]; 16];
            let mut out = [(Md5Hash::new([0u8; 16]), Crc32Value::new(0)); 16];
            for (i, slot) in refs[..chunk].iter_mut().enumerate() {
                let start = (processed + i) * block_size;
                *slot = &data[start..start + block_size];
            }
            crate::checksum::md5mb::hash_many_equal_len_md5_and_crc(
                &refs[..chunk],
                &mut out[..chunk],
            );
            for (i, &(md5, crc)) in out[..chunk].iter().enumerate() {
                if !check_slice_pair(candidate, unit.start_slice + processed + i, md5, crc) {
                    candidate.mismatch.store(true, Ordering::Relaxed);
                    return;
                }
            }
            processed += chunk;
        }
        return;
    }

    // Striped streaming path: keep `unit.count <= 16` slices in flight inside `per_worker_budget`.
    debug_assert!(unit.count <= 16);
    let stripe_len = ((per_worker_budget / unit.count) & !63)
        .max(64)
        .min(block_size);
    io.ensure_buf(unit.count * stripe_len);

    let mut md5_states: [Md5State; 16] = std::array::from_fn(|_| Md5State::new());
    let mut crcs: [crc32fast::Hasher; 16] = std::array::from_fn(|_| crc32fast::Hasher::new());

    let mut pos = 0usize;
    while pos < block_size {
        if candidate.mismatch.load(Ordering::Relaxed) {
            return;
        }
        let chunk_len = (block_size - pos).min(stripe_len);
        for (i, crc_hasher) in crcs[..unit.count].iter_mut().enumerate() {
            let slice_off = (unit.start_slice + i) as u64 * block_size as u64 + pos as u64;
            let buf_off = i * stripe_len;
            if !io.read_at_into_offset(candidate, slice_off, buf_off, chunk_len) {
                candidate.mismatch.store(true, Ordering::Relaxed);
                return;
            }
            crc_hasher.update(&io.buf[buf_off..buf_off + chunk_len]);
        }
        let mut refs = [&[][..]; 16];
        for (i, slot) in refs[..unit.count].iter_mut().enumerate() {
            let buf_off = i * stripe_len;
            *slot = &io.buf[buf_off..buf_off + chunk_len];
        }
        crate::checksum::md5mb::update_many_equal_len(
            &mut md5_states[..unit.count],
            &refs[..unit.count],
        );
        pos += chunk_len;
    }

    for (i, (state, crc_hasher)) in md5_states[..unit.count]
        .iter()
        .zip(crcs[..unit.count].iter())
        .enumerate()
    {
        let md5 = Md5Hash::new(state.clone().finalize_bytes());
        let crc = Crc32Value::new(crc_hasher.clone().finalize());
        if !check_slice_pair(candidate, unit.start_slice + i, md5, crc) {
            candidate.mismatch.store(true, Ordering::Relaxed);
            return;
        }
    }
}

/// Attempt IFSC-first verification across `target_files`.
///
/// Each entry in `target_files` is `(original_index, file_description)`.
/// Returns the verified subset (`IfscVerifiedFile`); any file that is ineligible
/// or fails any IFSC/16k/length check is omitted so the caller falls back to
/// full-file MD5 + rolling-CRC scanning.
pub(super) fn verify_ifsc_candidates<'a>(
    target_files: &[(usize, &FileDescriptionPacket)],
    base_dir: &Path,
    block_table: &'a GlobalBlockTable,
    use_parallel: bool,
    memory_limit: Option<usize>,
) -> Vec<IfscVerifiedFile<'a>> {
    let block_size = block_table.block_size() as usize;
    if block_size == 0 || target_files.is_empty() {
        return Vec::new();
    }

    let num_workers = if use_parallel {
        rayon::current_num_threads().max(1)
    } else {
        1
    };
    let per_worker_budget = worker_staging_budget(num_workers, memory_limit);
    let mut verified = Vec::new();

    for file_chunk in target_files.chunks(MAX_OPEN_IFSC_FILES) {
        let candidates: Vec<IfscCandidate<'a>> = if use_parallel && file_chunk.len() > 1 {
            file_chunk
                .par_iter()
                .filter_map(|&(index, desc)| prepare_candidate(index, desc, base_dir, block_table))
                .collect()
        } else {
            file_chunk
                .iter()
                .filter_map(|&(index, desc)| prepare_candidate(index, desc, base_dir, block_table))
                .collect()
        };

        if candidates.is_empty() {
            continue;
        }

        let units = build_work_units(
            &candidates,
            block_size,
            per_worker_budget,
            num_workers,
            use_parallel,
        );

        if use_parallel && !units.is_empty() {
            units.par_iter().for_each_init(WorkerIo::new, |io, unit| {
                verify_work_unit(io, &candidates, unit, block_size, per_worker_budget);
            });
        } else if !units.is_empty() {
            let mut io = WorkerIo::new();
            for unit in &units {
                verify_work_unit(&mut io, &candidates, unit, block_size, per_worker_budget);
            }
        }

        #[cfg(test)]
        run_post_verify_hook();

        for candidate in candidates {
            if !candidate.mismatch.load(Ordering::Relaxed) && revalidate_candidate(&candidate) {
                verified.push(IfscVerifiedFile {
                    index: candidate.index,
                    file_id: candidate.file_id,
                    file_name: candidate.file_name,
                    file_length: candidate.file_length,
                    actual_16k: candidate.actual_16k,
                    slots: candidate.slots,
                });
            }
        }
    }

    verified
}

#[cfg(test)]
std::thread_local! {
    static POST_IFSC_VERIFY_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn run_post_verify_hook() {
    POST_IFSC_VERIFY_HOOK.with(|hook| {
        if let Some(callback) = hook.borrow_mut().as_mut() {
            callback();
        }
    });
}

#[cfg(test)]
struct PostVerifyHookGuard;

#[cfg(test)]
impl Drop for PostVerifyHookGuard {
    fn drop(&mut self) {
        POST_IFSC_VERIFY_HOOK.with(|hook| {
            *hook.borrow_mut() = None;
        });
    }
}

#[cfg(test)]
fn set_post_verify_hook<F>(hook: F) -> PostVerifyHookGuard
where
    F: FnMut() + 'static,
{
    POST_IFSC_VERIFY_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(hook));
    });
    PostVerifyHookGuard
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checksum::{compute_block_checksums, compute_block_checksums_padded, compute_md5};
    use crate::domain::RecoverySetId;
    use crate::packets::FileDescriptionPacket;
    use crate::verify::global_table::GlobalBlockTableBuilder;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_desc(file_id: FileId, name: &str, data: &[u8]) -> FileDescriptionPacket {
        FileDescriptionPacket {
            length: 120 + name.len() as u64,
            md5: Md5Hash::new([0; 16]),
            set_id: RecoverySetId::new([1; 16]),
            packet_type: *b"PAR 2.0\0FileDesc",
            file_id,
            md5_hash: compute_md5(data),
            md5_16k: compute_md5(&data[..data.len().min(HASH_16K_LEN)]),
            file_length: data.len() as u64,
            file_name: name.as_bytes().to_vec(),
        }
    }

    fn build_ifsc_table(
        file_id: FileId,
        data: &[u8],
        block_size: usize,
        truncate_slices: usize,
    ) -> GlobalBlockTable {
        let mut checksums: Vec<(Md5Hash, Crc32Value)> = data
            .chunks(block_size)
            .map(|chunk| {
                if chunk.len() == block_size {
                    compute_block_checksums(chunk)
                } else {
                    compute_block_checksums_padded(chunk, block_size)
                }
            })
            .collect();
        if truncate_slices > 0 && checksums.len() > truncate_slices {
            checksums.truncate(checksums.len() - truncate_slices);
        }
        let mut builder = GlobalBlockTableBuilder::new(block_size as u64);
        builder.add_file_blocks(file_id, &checksums);
        builder.build()
    }

    #[test]
    fn worker_staging_budget_bounds_total_memory() {
        for workers in [1usize, 4, 12, 16, 32, 64] {
            let per_worker = worker_staging_budget(workers, None);
            assert!(per_worker >= MIN_WORKER_STAGING_BYTES);
            assert!(per_worker <= MAX_WORKER_STAGING_BYTES);
            assert!(
                workers * per_worker <= DEFAULT_VERIFY_STAGING_BUDGET,
                "workers={workers} per_worker={per_worker} exceeded budget"
            );
        }

        assert_eq!(
            worker_staging_budget(16, Some(16 * 1024 * 1024)),
            1024 * 1024
        );
        assert_eq!(
            worker_staging_budget(16, Some(256 * 1024)),
            MIN_WORKER_STAGING_BYTES
        );
    }

    #[test]
    fn verify_ifsc_candidates_resident_and_striped_paths() {
        let tmp = TempDir::new().unwrap();
        let block_size = 32 * 1024;
        // 20 full slices + partial tail (> 640 KiB, > 16 KiB head)
        let data: Vec<u8> = (0..(20 * block_size + 1234))
            .map(|i: usize| ((i.wrapping_mul(37).wrapping_add(i / block_size)) & 0xFF) as u8)
            .collect();
        let file_id = FileId::new([7; 16]);
        let path = tmp.path().join("sample.bin");
        File::create(&path).unwrap().write_all(&data).unwrap();

        let desc = make_desc(file_id, "sample.bin", &data);
        let table = build_ifsc_table(file_id, &data, block_size, 0);

        // Resident path (default budget: 20 * 32 KiB = 640 KiB <= 2 MiB)
        let res = verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, None);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].slots.len(), 21);

        // Striped streaming path (budget clamped to 64 KiB, 16 * 32 KiB > 64 KiB)
        let striped =
            verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, Some(64 * 1024));
        assert_eq!(striped.len(), 1);
        assert_eq!(striped[0].slots.len(), 21);

        // Incomplete IFSC packet must be declined cleanly
        let incomplete_table = build_ifsc_table(file_id, &data, block_size, 1);
        let declined =
            verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &incomplete_table, true, None);
        assert!(declined.is_empty());

        // Single-byte corruption after 16 KiB head must be declined cleanly
        let mut damaged = data.clone();
        damaged[5 * block_size + 99] ^= 0xFF;
        File::create(&path).unwrap().write_all(&damaged).unwrap();
        let damaged_res = verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, None);
        assert!(damaged_res.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn open_regular_file_nonblocking_rejects_fifo_without_blocking() {
        let tmp = TempDir::new().unwrap();
        let fifo_path = tmp.path().join("pipe.bin");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success(), "mkfifo failed");

        let link_path = tmp.path().join("pipe_link.bin");
        std::os::unix::fs::symlink(&fifo_path, &link_path).expect("symlink to fifo");

        let direct_err = open_regular_file_nonblocking(&fifo_path).unwrap_err();
        assert_eq!(direct_err.kind(), std::io::ErrorKind::InvalidInput);

        let link_err = open_regular_file_nonblocking(&link_path).unwrap_err();
        assert_eq!(link_err.kind(), std::io::ErrorKind::InvalidInput);

        let block_size = 4096usize;
        let data = vec![0xA5u8; block_size * 4];
        let file_id = FileId::new([11; 16]);
        let desc = make_desc(file_id, "pipe.bin", &data);
        let table = build_ifsc_table(file_id, &data, block_size, 0);

        let verified = verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, None);
        assert!(verified.is_empty());
    }

    #[test]
    fn verify_ifsc_candidates_rejects_file_appended_before_revalidation() {
        let tmp = TempDir::new().unwrap();
        let block_size = 4096usize;
        let data: Vec<u8> = (0..(8 * block_size + 55))
            .map(|i| ((i.wrapping_mul(19)) & 0xFF) as u8)
            .collect();
        let file_id = FileId::new([12; 16]);
        let path = tmp.path().join("appended.bin");
        File::create(&path).unwrap().write_all(&data).unwrap();

        let desc = make_desc(file_id, "appended.bin", &data);
        let table = build_ifsc_table(file_id, &data, block_size, 0);

        let hook_path = path.clone();
        let _guard = set_post_verify_hook(move || {
            let mut f = OpenOptions::new().append(true).open(&hook_path).unwrap();
            f.write_all(b"TRAILING").unwrap();
            f.sync_all().unwrap();
        });

        let verified = verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, None);
        assert!(
            verified.is_empty(),
            "appended file must fail IFSC handle/path revalidation"
        );
    }

    #[test]
    fn verify_ifsc_candidates_rejects_atomically_replaced_file() {
        let tmp = TempDir::new().unwrap();
        let block_size = 4096usize;
        let data: Vec<u8> = (0..(8 * block_size + 55))
            .map(|i| ((i.wrapping_mul(29)) & 0xFF) as u8)
            .collect();
        let file_id = FileId::new([13; 16]);
        let path = tmp.path().join("replaced.bin");
        File::create(&path).unwrap().write_all(&data).unwrap();

        let desc = make_desc(file_id, "replaced.bin", &data);
        let table = build_ifsc_table(file_id, &data, block_size, 0);

        let orig_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let staging_path = tmp.path().join("replaced.staging");
        let mut replacement = data.clone();
        replacement[5 * block_size + 10] ^= 0xFF;
        {
            let mut staging = File::create(&staging_path).unwrap();
            staging.write_all(&replacement).unwrap();
            staging.set_modified(orig_mtime).unwrap();
        }

        let hook_path = path.clone();
        let _guard = set_post_verify_hook(move || {
            std::fs::rename(&staging_path, &hook_path).unwrap();
        });

        let verified = verify_ifsc_candidates(&[(0, &desc)], tmp.path(), &table, true, None);
        assert!(
            verified.is_empty(),
            "atomically replaced file must fail IFSC path identity revalidation"
        );
    }
}
