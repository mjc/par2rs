//! Bounded-memory striped parallel Reed-Solomon reconstruction and writeback.
//!
//! Each pass processes a stripe `[c0, c0 + stripe_len)` across all missing slices,
//! partitioning the stripe into disjoint byte ranges owned by worker threads.
//! Workers read recovery and intact input slices independently via positional I/O,
//! run cache-tiled GF(2^16) multiply-add kernels (`GFNI+AVX512`, `Shuffle2x AVX2`,
//! or `BitSliced`), verify reconstructed slices in memory against IFSC checksums
//! before mutating files on disk, and patch intact-aligned files in place (falling
//! back to sibling `.par2_tmp` atomic replacement when needed).

use crate::checksum::{
    compute_block_checksums, compute_block_checksums_padded, compute_crc32, crc_zero_pad,
    rolling_crc::RollingCrcTable, Md5State,
};
use crate::domain::{Crc32Value, LocalSliceIndex, Md5Hash};
use crate::packets::RecoverySliceMetadata;
use crate::reed_solomon::galois::{gcd, Galois16};
use crate::reed_solomon::simd::bitsliced::{
    finish_tile_bitsliced, mul_add_tile_all_outputs, plane_words_for_bytes, prepare_input_slot,
    tile_layout, BatchXorSchedule, BitSliceIsa, BATCH_CAP, BITSLICE_UNIT_BYTES, GF16_BITS,
    SLAB_PLANES, TILE_BYTES, TILE_PLANE_WORDS,
};
use crate::reed_solomon::simd::common::{
    process_slice_multiply_add_coeff_scalar, process_slice_xor,
};
#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::gfni::{
    finish_gfni_avx512, is_gfni_avx512_supported, mul_add_gfni_full_tile_all_outputs_avx512,
    prepare_gfni_avx512, GfniTable, GFNI_BATCH_CAP, GFNI_TILE_BYTES,
};
#[cfg(target_arch = "aarch64")]
use crate::reed_solomon::simd::neon::process_slice_multiply_add_coeff_neon;
#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::pshufb::{
    finish_shuffle2x_avx2, mul_add_shuffle2x_tile_all_outputs_avx2, prepare_shuffle2x_avx2,
    process_slice_multiply_add_coeff_avx2, process_slices_multiply_add_coeff_avx2_x2,
    shuffle2x_padded_bytes, Shuffle2xTable, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
};
use crate::reed_solomon::simd::{detect_simd_support, SimdLevel};
use crate::repair::error::{RepairError, Result};
use crate::repair::error_helpers::{open_for_reading, rename_file};
use crate::repair::progress::ProgressReporter;
use crate::repair::types::{FileInfo, RecoverySetInfo, ValidationCache};
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Default working-memory budget for repair when no `-m` limit is specified.
const DEFAULT_REPAIR_MEMORY_BUDGET: usize = 128 * 1024 * 1024;
/// Minimum byte width assigned to a single worker thread in a stripe.
const MIN_THREAD_BYTES: usize = 16 * 1024;
/// Maximum number of pre-opened read-only files shared directly across threads.
const MAX_SHARED_OPEN_FILES: usize = 64;
/// Maximum number of open temporary output file descriptors held simultaneously.
const OUTPUT_HANDLE_CACHE_CAP: usize = 32;
/// Maximum precomputed kernel table count (~2 MiB for GFNI at 32 bytes/entry).
const MAX_PRECOMPUTED_TABLES: usize = 65_536;
/// Chunk size for bounded-memory streaming verification/copying.
const STREAM_CHUNK_BYTES: usize = 256 * 1024;
/// Global counter guaranteeing unique exclusive temp-file names across concurrent repairs.
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
enum KernelKind {
    #[cfg(target_arch = "x86_64")]
    GfniAvx512,
    #[cfg(target_arch = "x86_64")]
    Shuffle2xAvx2,
    BitSliced(BitSliceIsa),
}

impl KernelKind {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_gfni_avx512_supported() {
                return Self::GfniAvx512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
                return Self::Shuffle2xAvx2;
            }
        }
        Self::BitSliced(BitSliceIsa::detect())
    }

    fn max_batch_cap(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 => GFNI_BATCH_CAP,
            #[cfg(target_arch = "x86_64")]
            Self::Shuffle2xAvx2 => SHUFFLE2X_BATCH_CAP,
            Self::BitSliced(_) => BATCH_CAP,
        }
    }

    fn tile_align(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 => GFNI_TILE_BYTES,
            #[cfg(target_arch = "x86_64")]
            Self::Shuffle2xAvx2 => SHUFFLE2X_TILE_BYTES,
            Self::BitSliced(_) => TILE_BYTES,
        }
    }
}

/// A target file queued for repair (may have zero missing slices when only
/// length truncation, extra-file reassembly, or displaced-block reassembly is required).
pub(crate) struct RepairTarget<'a> {
    pub file_info: &'a FileInfo,
    pub missing_local_slices: Vec<usize>,
    pub valid_slice_indices: &'a HashSet<usize>,
    pub block_positions: Option<&'a HashMap<u32, usize>>,
    pub override_slice_sources: HashMap<usize, (PathBuf, u64)>,
    pub allow_in_place: bool,
}

/// Verified per-slice provenance resolved for a file when extra files were scanned.
pub(crate) struct ResolvedFileProvenance {
    pub valid_on_target: HashSet<usize>,
    pub target_block_positions: HashMap<u32, usize>,
    pub override_slice_sources: HashMap<usize, (PathBuf, u64)>,
    pub missing_local_slices: Vec<usize>,
}

/// Resolve exact `(path, offset)` provenance for every slice of `file_info` when
/// verification scanned `extra_files`, ensuring corrupt target files never masquerade
/// as valid and extra-file slices are copied/read from the actual verified source file.
pub(crate) fn resolve_extra_file_provenance(
    target_path: &Path,
    file_info: &FileInfo,
    reported_valid: &HashSet<usize>,
    reported_positions: Option<&HashMap<u32, usize>>,
    recovery_set: &RecoverySetInfo,
    extra_files: &[PathBuf],
) -> Result<ResolvedFileProvenance> {
    let slice_size = recovery_set.slice_size.as_usize();
    let slice_count = file_info.slice_count.as_usize();
    let mut valid_on_target = HashSet::default();
    let mut target_block_positions = HashMap::default();
    let mut override_slice_sources = HashMap::default();
    let mut missing_local_slices = Vec::new();

    let Some(ifsc) = recovery_set.file_slice_checksums.get(&file_info.file_id) else {
        // Without IFSC checksums, extra-file per-slice provenance cannot be established;
        // missing slices stay whatever verification flagged as damaged.
        for idx in 0..slice_count {
            if !reported_valid.contains(&idx) {
                missing_local_slices.push(idx);
            }
        }
        return Ok(ResolvedFileProvenance {
            valid_on_target,
            target_block_positions,
            override_slice_sources,
            missing_local_slices,
        });
    };

    let target_len = fs::metadata(target_path).map(|m| m.len()).unwrap_or(0);
    let mut target_file = open_for_reading(target_path).ok();
    let mut chunk_buf = vec![0u8; slice_size.clamp(1, STREAM_CHUNK_BYTES)];
    let mut unresolved: Vec<usize> = Vec::new();

    for idx in 0..slice_count {
        if !reported_valid.contains(&idx) {
            missing_local_slices.push(idx);
            continue;
        }
        let Some(&(expected_md5, expected_crc)) = ifsc.slice_checksums.get(idx) else {
            missing_local_slices.push(idx);
            continue;
        };
        let actual_len = expected_slice_len(file_info, idx, slice_size);
        let aligned_off = (idx * slice_size) as u64;
        let hinted_off = reported_positions
            .and_then(|pos| pos.get(&(idx as u32)))
            .map(|&p| p as u64);

        let mut verified_on_target = None;
        if let Some(ref mut f) = target_file {
            if aligned_off + actual_len as u64 <= target_len
                && streamed_slice_matches(
                    f,
                    aligned_off,
                    actual_len,
                    slice_size,
                    expected_md5,
                    expected_crc,
                    &mut chunk_buf,
                )?
            {
                verified_on_target = Some(aligned_off);
            } else if let Some(hoff) = hinted_off.filter(|&h| h != aligned_off) {
                if hoff + actual_len as u64 <= target_len
                    && streamed_slice_matches(
                        f,
                        hoff,
                        actual_len,
                        slice_size,
                        expected_md5,
                        expected_crc,
                        &mut chunk_buf,
                    )?
                {
                    verified_on_target = Some(hoff);
                }
            }
        }

        if let Some(off) = verified_on_target {
            valid_on_target.insert(idx);
            target_block_positions.insert(idx as u32, off as usize);
        } else {
            unresolved.push(idx);
        }
    }

    // First try O(1) offset probes across each extra file at hinted and canonical offsets.
    let mut still_unresolved = Vec::new();
    for idx in unresolved {
        let (expected_md5, expected_crc) = ifsc.slice_checksums[idx];
        let actual_len = expected_slice_len(file_info, idx, slice_size);
        let aligned_off = (idx * slice_size) as u64;
        let hinted_off = reported_positions
            .and_then(|pos| pos.get(&(idx as u32)))
            .map(|&p| p as u64);
        let mut found = None;

        'probe: for extra_path in extra_files {
            let Ok(extra_len) = fs::metadata(extra_path).map(|m| m.len()) else {
                continue;
            };
            let Ok(mut extra_file) = open_for_reading(extra_path) else {
                continue;
            };
            let mut candidates = Vec::with_capacity(3);
            if let Some(hoff) = hinted_off {
                candidates.push(hoff);
            }
            if !candidates.contains(&aligned_off) {
                candidates.push(aligned_off);
            }
            if actual_len < slice_size && extra_len >= actual_len as u64 {
                let tail_off = extra_len - actual_len as u64;
                if !candidates.contains(&tail_off) {
                    candidates.push(tail_off);
                }
            }
            for cand_off in candidates {
                if cand_off + actual_len as u64 <= extra_len
                    && streamed_slice_matches(
                        &mut extra_file,
                        cand_off,
                        actual_len,
                        slice_size,
                        expected_md5,
                        expected_crc,
                        &mut chunk_buf,
                    )?
                {
                    found = Some((extra_path.clone(), cand_off));
                    break 'probe;
                }
            }
        }

        if let Some(src) = found {
            override_slice_sources.insert(idx, src);
        } else {
            still_unresolved.push(idx);
        }
    }

    // Fallback rolling scan in extra files for displaced slices whose offsets differed.
    if !still_unresolved.is_empty() && slice_size > 0 {
        let mut crc_lookup: HashMap<Crc32Value, Vec<(usize, Md5Hash, usize)>> = HashMap::default();
        for &idx in &still_unresolved {
            let (md5, crc) = ifsc.slice_checksums[idx];
            let actual_len = expected_slice_len(file_info, idx, slice_size);
            crc_lookup
                .entry(crc)
                .or_default()
                .push((idx, md5, actual_len));
        }

        for extra_path in extra_files {
            if still_unresolved
                .iter()
                .all(|idx| override_slice_sources.contains_key(idx))
            {
                break;
            }
            let Ok(mut f) = open_for_reading(extra_path) else {
                continue;
            };
            let chunk_step = STREAM_CHUNK_BYTES.max(slice_size);
            let mut window = vec![0u8; slice_size + chunk_step];
            let mut buffered = 0usize;
            let mut base_file_off = 0u64;
            let rolling = RollingCrcTable::new(slice_size);

            loop {
                while buffered < window.len() {
                    let n = f.read(&mut window[buffered..]).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buffered += n;
                }
                if buffered == 0 {
                    break;
                }

                if buffered >= slice_size {
                    let max_pos = buffered - slice_size;
                    let mut crc = compute_crc32(&window[..slice_size]).as_u32();
                    for pos in 0..=max_pos {
                        if let Some(cands) = crc_lookup.get(&Crc32Value::new(crc)) {
                            for &(idx, md5, actual_len) in cands {
                                if actual_len == slice_size
                                    && !override_slice_sources.contains_key(&idx)
                                    && compute_block_checksums(&window[pos..pos + slice_size]).0
                                        == md5
                                {
                                    override_slice_sources.insert(
                                        idx,
                                        (extra_path.clone(), base_file_off + pos as u64),
                                    );
                                }
                            }
                        }
                        if pos < max_pos {
                            crc = rolling.slide(crc, window[pos + slice_size], window[pos]);
                        }
                    }
                }

                // Also check partial tail slices within this window.
                let remaining_partial: Vec<usize> = still_unresolved
                    .iter()
                    .copied()
                    .filter(|idx| {
                        !override_slice_sources.contains_key(idx)
                            && expected_slice_len(file_info, *idx, slice_size) < slice_size
                    })
                    .collect();
                for idx in remaining_partial {
                    let (expected_md5, expected_crc) = ifsc.slice_checksums[idx];
                    let actual_len = expected_slice_len(file_info, idx, slice_size);
                    if actual_len > 0 && buffered >= actual_len {
                        for pos in 0..=buffered - actual_len {
                            let (md5, crc) = compute_block_checksums_padded(
                                &window[pos..pos + actual_len],
                                slice_size,
                            );
                            if crc == expected_crc && md5 == expected_md5 {
                                override_slice_sources
                                    .insert(idx, (extra_path.clone(), base_file_off + pos as u64));
                                break;
                            }
                        }
                    }
                }

                if buffered < window.len() {
                    break;
                }
                let keep = slice_size.saturating_sub(1).min(buffered);
                let advance = buffered - keep;
                window.copy_within(advance..buffered, 0);
                buffered = keep;
                base_file_off += advance as u64;
            }
        }

        for idx in still_unresolved {
            if !override_slice_sources.contains_key(&idx) {
                missing_local_slices.push(idx);
            }
        }
        missing_local_slices.sort_unstable();
    }

    Ok(ResolvedFileProvenance {
        valid_on_target,
        target_block_positions,
        override_slice_sources,
        missing_local_slices,
    })
}

/// Per-file outcome returned to `perform_reed_solomon_repair`.
pub(crate) struct FileRepairOutcome {
    pub file_name: String,
    pub result: Result<()>,
}

enum SourceBacking {
    File { file_idx: usize, file_offset: u64 },
    Loader { metadata: RecoverySliceMetadata },
}

struct InputSource {
    backing: SourceBacking,
    actual_len: usize,
}

struct MissingTarget {
    file_idx: usize,
    local_slice_idx: usize,
    slice_offset: u64,
    actual_len: usize,
    expected_ifsc: Option<(Md5Hash, Crc32Value)>,
}

enum PrecomputedTables {
    None,
    #[cfg(target_arch = "x86_64")]
    Gfni(Vec<GfniTable>),
    #[cfg(target_arch = "x86_64")]
    Shuffle2x(Vec<Shuffle2xTable>),
}

enum SharedFiles {
    #[cfg(unix)]
    Open(Vec<File>),
    Paths(Vec<PathBuf>),
}

struct ThreadFileCache {
    last: Option<(usize, File)>,
}

impl ThreadFileCache {
    fn new() -> Self {
        Self { last: None }
    }

    fn read_exact_at(
        &mut self,
        shared: &SharedFiles,
        file_idx: usize,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        match shared {
            #[cfg(unix)]
            SharedFiles::Open(files) => read_exact_at_file(&files[file_idx], offset, dst),
            SharedFiles::Paths(paths) => {
                if self.last.as_ref().is_none_or(|(idx, _)| *idx != file_idx) {
                    let f = File::open(&paths[file_idx])?;
                    self.last = Some((file_idx, f));
                }
                let file = &mut self.last.as_mut().expect("opened above").1;
                #[cfg(unix)]
                {
                    read_exact_at_file(file, offset, dst)
                }
                #[cfg(not(unix))]
                {
                    file.seek(SeekFrom::Start(offset))?;
                    file.read_exact(dst)
                }
            }
        }
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
    while !dst.is_empty() {
        match file.read_at(dst, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected end of file",
                ));
            }
            Ok(n) => {
                offset = offset.saturating_add(n as u64);
                dst = &mut dst[n..];
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at_file(file: &File, mut offset: u64, mut src: &[u8]) -> io::Result<()> {
    while !src.is_empty() {
        match file.write_at(src, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                offset = offset.saturating_add(n as u64);
                src = &src[n..];
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_all_at_file(file: &std::sync::Mutex<File>, offset: u64, src: &[u8]) -> io::Result<()> {
    let mut guard = file.lock().unwrap_or_else(|e| e.into_inner());
    guard.seek(SeekFrom::Start(offset))?;
    guard.write_all(src)
}

fn expected_slice_len(file_info: &FileInfo, local_slice_idx: usize, slice_size: usize) -> usize {
    if slice_size == 0 || local_slice_idx >= file_info.slice_count.as_usize() {
        return 0;
    }
    if local_slice_idx + 1 == file_info.slice_count.as_usize() {
        let rem = file_info.file_length.as_u64() % slice_size as u64;
        if rem == 0 {
            slice_size
        } else {
            rem as usize
        }
    } else {
        slice_size
    }
}

pub(crate) fn has_complete_ifsc(recovery_set: &RecoverySetInfo, file_info: &FileInfo) -> bool {
    let expected = file_info.slice_count.as_usize();
    if expected == 0 {
        return true;
    }
    recovery_set
        .file_slice_checksums
        .get(&file_info.file_id)
        .is_some_and(|pkt| pkt.slice_checksums.len() >= expected)
}

pub(crate) fn all_valid_blocks_aligned(
    valid_slice_indices: &HashSet<usize>,
    block_positions: Option<&HashMap<u32, usize>>,
    slice_size: usize,
) -> bool {
    if valid_slice_indices.is_empty() {
        return true;
    }
    let Some(positions) = block_positions else {
        return false;
    };
    valid_slice_indices.iter().all(|&idx| {
        positions
            .get(&(idx as u32))
            .is_some_and(|&pos| pos == idx * slice_size)
    })
}

fn create_unique_temp_file(target_path: &Path) -> Result<(PathBuf, File, TempFileGuard)> {
    let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
    let base_name = target_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "target".to_string());
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!("{base_name}.{pid}.{seq}.par2_tmp"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                // Arm cleanup only AFTER exclusive creation succeeds so a pre-existing
                // sibling `.par2_tmp` file or symlink is never followed or deleted.
                let guard = TempFileGuard::new(candidate.clone());
                return Ok((candidate, file, guard));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(RepairError::FileCreateError {
                    file: candidate,
                    source,
                });
            }
        }
    }

    Err(RepairError::FileCreateError {
        file: target_path.to_path_buf(),
        source: io::Error::new(
            io::ErrorKind::AlreadyExists,
            "exhausted unique temporary filename attempts",
        ),
    })
}

struct TempFileGuard {
    path: PathBuf,
    keep: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, keep: false }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.keep && self.path.exists() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Bounded open-file-descriptor pool for multipass temp-file writes.
/// Enforces a hard invariant `entries.len() + reserved <= cap` (evicting & closing
/// idle handles BEFORE opening a new file, and never evicting an in-flight handle).
struct OutputFileCache {
    cap: usize,
    inner: Mutex<OutputFileCacheInner>,
    cvar: Condvar,
}

#[cfg(unix)]
type SharedOutputHandle = Arc<File>;
#[cfg(not(unix))]
type SharedOutputHandle = Arc<Mutex<File>>;

struct CachedOutputSlot {
    file: SharedOutputHandle,
    stamp: u64,
    in_use: usize,
}

struct OutputFileCacheInner {
    stamp: u64,
    reserved: usize,
    entries: HashMap<usize, CachedOutputSlot>,
}

struct OutputHandleGuard<'a> {
    cache: &'a OutputFileCache,
    target_idx: usize,
    file: Option<SharedOutputHandle>,
}

impl<'a> std::ops::Deref for OutputHandleGuard<'a> {
    type Target = SharedOutputHandle;

    fn deref(&self) -> &Self::Target {
        self.file.as_ref().expect("guard active before drop")
    }
}

impl Drop for OutputHandleGuard<'_> {
    fn drop(&mut self) {
        self.file.take();
        let mut guard = self
            .cache
            .inner
            .lock()
            .expect("output cache mutex poisoned");
        if let Some(slot) = guard.entries.get_mut(&self.target_idx) {
            slot.in_use = slot.in_use.saturating_sub(1);
        }
        self.cache.cvar.notify_all();
    }
}

struct ReserveRollback<'a> {
    cache: &'a OutputFileCache,
    armed: bool,
}

impl Drop for ReserveRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut guard = self
                .cache
                .inner
                .lock()
                .expect("output cache mutex poisoned");
            guard.reserved = guard.reserved.saturating_sub(1);
            self.cache.cvar.notify_all();
        }
    }
}

impl OutputFileCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            inner: Mutex::new(OutputFileCacheInner {
                stamp: 0,
                reserved: 0,
                entries: HashMap::default(),
            }),
            cvar: Condvar::new(),
        }
    }

    fn get_or_open(&self, target_idx: usize, path: &Path) -> Result<OutputHandleGuard<'_>> {
        {
            let mut guard = self.inner.lock().expect("output cache mutex poisoned");
            loop {
                guard.stamp = guard.stamp.wrapping_add(1);
                let stamp = guard.stamp;
                if let Some(slot) = guard.entries.get_mut(&target_idx) {
                    slot.stamp = stamp;
                    slot.in_use += 1;
                    return Ok(OutputHandleGuard {
                        cache: self,
                        target_idx,
                        file: Some(Arc::clone(&slot.file)),
                    });
                }

                if guard.entries.len() + guard.reserved < self.cap {
                    guard.reserved += 1;
                    break;
                }

                // Evict an idle LRU entry BEFORE opening a new descriptor.
                if let Some(&evict_key) = guard
                    .entries
                    .iter()
                    .filter(|(_, slot)| slot.in_use == 0)
                    .min_by_key(|(_, slot)| slot.stamp)
                    .map(|(k, _)| k)
                {
                    let removed = guard.entries.remove(&evict_key);
                    drop(removed);
                    guard.reserved += 1;
                    break;
                }

                guard = self
                    .cvar
                    .wait(guard)
                    .expect("output cache condvar wait poisoned");
            }
        }

        let mut rollback = ReserveRollback {
            cache: self,
            armed: true,
        };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|source| RepairError::FileOpenError {
                file: path.to_path_buf(),
                source,
            })?;
        #[cfg(unix)]
        let shared = Arc::new(file);
        #[cfg(not(unix))]
        let shared = Arc::new(Mutex::new(file));

        let mut guard = self.inner.lock().expect("output cache mutex poisoned");
        rollback.armed = false;
        guard.stamp = guard.stamp.wrapping_add(1);
        let stamp = guard.stamp;

        if let Some(existing) = guard.entries.get_mut(&target_idx) {
            existing.stamp = stamp;
            existing.in_use += 1;
            let handle = Arc::clone(&existing.file);
            // Close the duplicate descriptor before releasing the reserved slot
            // so live open output handles never exceed `self.cap`.
            drop(shared);
            guard.reserved = guard.reserved.saturating_sub(1);
            self.cvar.notify_all();
            return Ok(OutputHandleGuard {
                cache: self,
                target_idx,
                file: Some(handle),
            });
        }

        guard.reserved = guard.reserved.saturating_sub(1);
        guard.entries.insert(
            target_idx,
            CachedOutputSlot {
                file: Arc::clone(&shared),
                stamp,
                in_use: 1,
            },
        );
        self.cvar.notify_all();
        Ok(OutputHandleGuard {
            cache: self,
            target_idx,
            file: Some(shared),
        })
    }

    fn clear(&self) {
        let mut guard = self.inner.lock().expect("output cache mutex poisoned");
        guard.entries.clear();
        self.cvar.notify_all();
    }

    #[cfg(test)]
    fn cached_len(&self) -> usize {
        self.inner
            .lock()
            .expect("output cache mutex poisoned")
            .entries
            .len()
    }
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// Open an existing regular non-symlink, single-link writable target for in-place patching.
/// Returns `Ok(None)` when we should fall back to sibling `.par2_tmp` replacement.
fn try_open_in_place(path: &Path) -> Result<Option<(File, u64)>> {
    let Ok(sym_meta) = fs::symlink_metadata(path) else {
        return Ok(None);
    };
    if !sym_meta.file_type().is_file() || sym_meta.permissions().readonly() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // Never mutate an inode with hard-linked aliases in place.
        if sym_meta.nlink() != 1 {
            return Ok(None);
        }
    }

    match OpenOptions::new()
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
    {
        Ok(file) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                // Fail closed if handle metadata cannot be inspected or does not match.
                let Ok(fd_meta) = file.metadata() else {
                    return Ok(None);
                };
                if fd_meta.dev() != sym_meta.dev()
                    || fd_meta.ino() != sym_meta.ino()
                    || fd_meta.nlink() != 1
                {
                    return Ok(None);
                }
            }
            Ok(Some((file, sym_meta.len())))
        }
        Err(e)
            if e.kind() == io::ErrorKind::PermissionDenied
                || e.kind() == io::ErrorKind::NotFound =>
        {
            Ok(None)
        }
        Err(e) => Err(RepairError::FileOpenError {
            file: path.to_path_buf(),
            source: e,
        }),
    }
}

/// Seed an exclusively created sibling temp file with surviving slices from `target_path`
/// and any `override_slice_sources`, then size it to `target_len`.
#[allow(clippy::too_many_arguments)]
fn seed_temp_file(
    target_path: &Path,
    dst: &mut File,
    file_info: &FileInfo,
    valid_slice_indices: &HashSet<usize>,
    block_positions: Option<&HashMap<u32, usize>>,
    override_slice_sources: &HashMap<usize, (PathBuf, u64)>,
    slice_size: usize,
    aligned_valid: bool,
) -> Result<()> {
    let target_len = file_info.file_length.as_u64();

    if valid_slice_indices.is_empty() && override_slice_sources.is_empty() {
        dst.set_len(target_len)?;
        return Ok(());
    }

    if aligned_valid
        && override_slice_sources.is_empty()
        && fs::symlink_metadata(target_path).is_ok_and(|m| m.file_type().is_file())
    {
        let mut src = open_for_reading(target_path)?;
        let src_len = src.metadata().map(|m| m.len()).unwrap_or(0);
        let to_copy = src_len.min(target_len);
        dst.set_len(target_len)?;
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(to_copy.max(1) as usize)];
        let mut remaining = to_copy;
        while remaining > 0 {
            let want = (remaining as usize).min(buf.len());
            src.read_exact(&mut buf[..want])?;
            dst.write_all(&buf[..want])?;
            remaining -= want as u64;
        }
        dst.flush()?;
        return Ok(());
    }

    dst.set_len(target_len)?;
    let buf_cap = slice_size.clamp(1, STREAM_CHUNK_BYTES);
    let mut buf = vec![0u8; buf_cap];

    let copy_range = |src: &mut File,
                      src_len: u64,
                      src_off: u64,
                      dst: &mut File,
                      dst_off: u64,
                      expected_len: usize,
                      buf: &mut [u8]|
     -> Result<()> {
        if src_off >= src_len || dst_off >= target_len {
            return Ok(());
        }
        let avail = ((src_len - src_off) as usize)
            .min(expected_len)
            .min((target_len - dst_off) as usize);
        if avail == 0 {
            return Ok(());
        }
        src.seek(SeekFrom::Start(src_off))?;
        dst.seek(SeekFrom::Start(dst_off))?;
        let mut remaining = avail;
        while remaining > 0 {
            let want = remaining.min(buf.len());
            src.read_exact(&mut buf[..want])?;
            dst.write_all(&buf[..want])?;
            remaining -= want;
        }
        Ok(())
    };

    if !valid_slice_indices.is_empty() && target_path.exists() {
        let mut src = open_for_reading(target_path)?;
        let src_len = src.metadata().map(|m| m.len()).unwrap_or(0);
        let mut valid_sorted: Vec<usize> = valid_slice_indices.iter().copied().collect();
        valid_sorted.sort_unstable();
        for slice_idx in valid_sorted {
            if override_slice_sources.contains_key(&slice_idx) {
                continue;
            }
            let dst_off = (slice_idx * slice_size) as u64;
            let expected_len = expected_slice_len(file_info, slice_idx, slice_size);
            let src_off = block_positions
                .and_then(|pos| pos.get(&(slice_idx as u32)))
                .map(|&p| p as u64)
                .unwrap_or(dst_off);
            copy_range(
                &mut src,
                src_len,
                src_off,
                dst,
                dst_off,
                expected_len,
                &mut buf,
            )?;
        }
    }

    if !override_slice_sources.is_empty() {
        let mut override_sorted: Vec<usize> = override_slice_sources.keys().copied().collect();
        override_sorted.sort_unstable();
        let mut cached_src: Option<(PathBuf, File, u64)> = None;
        for slice_idx in override_sorted {
            let (ref src_path, src_off) = override_slice_sources[&slice_idx];
            if cached_src.as_ref().is_none_or(|(p, _, _)| p != src_path) {
                let f = open_for_reading(src_path)?;
                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                cached_src = Some((src_path.clone(), f, len));
            }
            let (_, ref mut src, src_len) = cached_src.as_mut().expect("opened above");
            let dst_off = (slice_idx * slice_size) as u64;
            let expected_len = expected_slice_len(file_info, slice_idx, slice_size);
            copy_range(src, *src_len, src_off, dst, dst_off, expected_len, &mut buf)?;
        }
    }

    dst.flush()?;
    Ok(())
}

fn streamed_slice_checksum(
    file: &mut File,
    offset: u64,
    actual_len: usize,
    slice_size: usize,
    chunk_buf: &mut [u8],
) -> io::Result<(Md5Hash, Crc32Value)> {
    file.seek(SeekFrom::Start(offset))?;
    let mut md5 = Md5State::new();
    let mut crc = crc32fast::Hasher::new();
    let mut remaining = actual_len;
    while remaining > 0 {
        let want = remaining.min(chunk_buf.len());
        file.read_exact(&mut chunk_buf[..want])?;
        md5.update(&chunk_buf[..want]);
        crc.update(&chunk_buf[..want]);
        remaining -= want;
    }
    let zero_pad = slice_size.saturating_sub(actual_len);
    if zero_pad > 0 {
        md5.update_zero_pad(zero_pad);
    }
    let crc_val = crc_zero_pad(crc.finalize(), zero_pad);
    Ok((md5.finalize(), Crc32Value::new(crc_val)))
}

fn streamed_slice_matches(
    file: &mut File,
    offset: u64,
    actual_len: usize,
    slice_size: usize,
    expected_md5: Md5Hash,
    expected_crc: Crc32Value,
    chunk_buf: &mut [u8],
) -> Result<bool> {
    match streamed_slice_checksum(file, offset, actual_len, slice_size, chunk_buf) {
        Ok((md5, crc)) => Ok(md5 == expected_md5 && crc == expected_crc),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn preserve_permissions_if_regular(source: &Path, temp: &Path) {
    if is_symlink(source) {
        return;
    }
    if let Ok(md) = fs::metadata(source) {
        let _ = fs::set_permissions(temp, md.permissions());
    }
}

fn verify_file_ifsc_slices(
    path: &Path,
    file_info: &FileInfo,
    slice_indices: &[usize],
    recovery_set: &RecoverySetInfo,
    chunk_cap: usize,
) -> Result<()> {
    let Some(ifsc) = recovery_set.file_slice_checksums.get(&file_info.file_id) else {
        return verify_file_full_md5(path, file_info, chunk_cap);
    };
    let slice_size = recovery_set.slice_size.as_usize();
    let mut file = open_for_reading(path)?;
    let buf_len = slice_size.min(chunk_cap.max(1)).max(1);
    let mut buf = vec![0u8; buf_len];
    for &local_idx in slice_indices {
        let Some(&(expected_md5, expected_crc)) = ifsc.slice_checksums.get(local_idx) else {
            return verify_file_full_md5(path, file_info, chunk_cap);
        };
        let actual_len = expected_slice_len(file_info, local_idx, slice_size);
        let offset = (local_idx * slice_size) as u64;
        let (md5, crc) =
            streamed_slice_checksum(&mut file, offset, actual_len, slice_size, &mut buf)?;
        if md5 != expected_md5 || crc != expected_crc {
            return Err(RepairError::ReconstructionFailed(format!(
                "Reconstructed slice {} of {} failed IFSC checksum verification",
                local_idx, file_info.file_name
            )));
        }
    }
    Ok(())
}

fn verify_file_full_md5(path: &Path, file_info: &FileInfo, chunk_cap: usize) -> Result<()> {
    let mut file = open_for_reading(path)?;
    let actual_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if actual_len != file_info.file_length.as_u64() {
        return Err(RepairError::ByteCountMismatch {
            written: actual_len,
            expected: file_info.file_length.as_u64(),
        });
    }
    let buf_len = (actual_len as usize).min(chunk_cap.max(1)).max(1);
    let mut buf = vec![0u8; buf_len];
    let mut md5 = Md5State::new();
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        md5.update(&buf[..n]);
    }
    let computed = md5.finalize();
    let expected = file_info.md5_hash;
    if computed != expected {
        return Err(RepairError::Md5MismatchAfterRepair {
            file: path.to_path_buf(),
            expected: *expected.as_bytes(),
            computed: *computed.as_bytes(),
        });
    }
    Ok(())
}

fn compute_verify_budget_params(
    budget: usize,
    threads: usize,
    slice_size: usize,
) -> (usize, usize) {
    let max_chunk = if slice_size > 0 {
        slice_size.min(STREAM_CHUNK_BYTES)
    } else {
        STREAM_CHUNK_BYTES
    };
    let verify_chunk_cap = max_chunk
        .min((budget / threads.max(1)).max(4096))
        .min(budget.max(1))
        .max(1);
    let verify_threads = (budget / verify_chunk_cap).clamp(1, threads.max(1));
    (verify_chunk_cap, verify_threads)
}

/// Main entrypoint: reconstruct all missing slices and write back every target file.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_and_write_files(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    targets: &[RepairTarget<'_>],
    validation_cache: &ValidationCache,
    block_positions_map: &HashMap<crate::domain::FileId, HashMap<u32, usize>>,
    memory_limit: Option<usize>,
    threads: usize,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<FileRepairOutcome>> {
    let slice_size = recovery_set.slice_size.as_usize();
    let threads = threads.max(1);

    // Collect global missing slices paired with their owning target index.
    let mut missing_entries: Vec<(usize, usize, usize)> = Vec::new(); // (global_idx, target_idx, local_idx)
    for (target_idx, target) in targets.iter().enumerate() {
        for &local_idx in &target.missing_local_slices {
            let global_idx = target
                .file_info
                .local_to_global(LocalSliceIndex::new(local_idx))
                .as_usize();
            missing_entries.push((global_idx, target_idx, local_idx));
        }
    }
    missing_entries.sort_unstable_by_key(|&(g, _, _)| g);

    let k = missing_entries.len();
    if k > recovery_set.recovery_slices_metadata.len() {
        return Err(RepairError::InsufficientRecovery {
            missing: k,
            available: recovery_set.recovery_slices_metadata.len(),
        });
    }

    let budget = memory_limit.unwrap_or(DEFAULT_REPAIR_MEMORY_BUDGET);

    // Fast path: no missing slices, only truncation / extra-file / displaced-block reassembly needed.
    if k == 0 {
        let (verify_chunk_cap, verify_threads) =
            compute_verify_budget_params(budget, threads, slice_size);
        return Ok(run_in_pool(verify_threads, || {
            if verify_threads > 1 && targets.len() > 1 {
                targets
                    .par_iter()
                    .map(|target| {
                        let res = repair_no_missing_slices(
                            base_path,
                            recovery_set,
                            target,
                            verify_chunk_cap,
                        );
                        FileRepairOutcome {
                            file_name: target.file_info.file_name.clone(),
                            result: res,
                        }
                    })
                    .collect()
            } else {
                targets
                    .iter()
                    .map(|target| {
                        let res = repair_no_missing_slices(
                            base_path,
                            recovery_set,
                            target,
                            verify_chunk_cap,
                        );
                        FileRepairOutcome {
                            file_name: target.file_info.file_name.clone(),
                            result: res,
                        }
                    })
                    .collect()
            }
        }));
    }

    let missing_targets: Vec<MissingTarget> = missing_entries
        .iter()
        .map(|&(_, target_idx, local_idx)| {
            let file_info = targets[target_idx].file_info;
            let expected_ifsc = recovery_set
                .file_slice_checksums
                .get(&file_info.file_id)
                .and_then(|pkt| pkt.slice_checksums.get(local_idx).copied());
            MissingTarget {
                file_idx: target_idx,
                local_slice_idx: local_idx,
                slice_offset: (local_idx as u64) * (slice_size as u64),
                actual_len: expected_slice_len(file_info, local_idx, slice_size),
                expected_ifsc,
            }
        })
        .collect();
    let missing_global: Vec<usize> = missing_entries.iter().map(|&(g, _, _)| g).collect();

    // Prepare Galois base values, recovery matrix inverse, and combined active coefficients.
    let prepared = prepare_sources_and_coeffs(
        base_path,
        recovery_set,
        targets,
        &missing_global,
        validation_cache,
        block_positions_map,
        threads,
    )?;
    let chosen_recovery = prepared.chosen_recovery;
    let active_sources = prepared.active_sources;
    let active_coeffs = prepared.active_coeffs;
    let shared_files = prepared.shared_files;

    if slice_size == 0 {
        // Degenerate zero-byte slice case: nothing to compute, write empty targets.
        let empty_slices = vec![Vec::new(); k];
        return writeback_single_pass(
            base_path,
            recovery_set,
            targets,
            &missing_targets,
            &empty_slices,
            threads,
            budget,
        );
    }

    let kernel = KernelKind::detect();
    let min_single_pass_bytes =
        (2usize.saturating_mul(k).saturating_add(8)).saturating_mul(slice_size);

    if min_single_pass_bytes <= budget {
        // SINGLE-PASS MODE: reconstruct all missing slices into memory, verify IFSC
        // checksums in memory BEFORE touching disk, then patch aligned files in place.
        let max_batch_for_budget = ((budget / slice_size).saturating_sub(2 * k)).max(1);
        let batch_cap = kernel
            .max_batch_cap()
            .min(max_batch_for_budget)
            .clamp(1, 32);

        let reconstructed = run_in_pool(threads, || {
            reconstruct_single_pass(
                kernel,
                slice_size,
                k,
                batch_cap,
                threads,
                &active_sources,
                &active_coeffs,
                &shared_files,
                reporter,
            )
        })?;

        // Verify every reconstructed slice against IFSC in memory BEFORE any write!
        verify_reconstructed_slices_in_memory(
            slice_size,
            &missing_targets,
            &reconstructed,
            threads,
        )?;

        writeback_single_pass(
            base_path,
            recovery_set,
            targets,
            &missing_targets,
            &reconstructed,
            threads,
            budget,
        )
    } else {
        // MULTI-PASS STRIPED MODE: bounded strictly within `budget`, writing directly
        // to sibling `.par2_tmp` files and verifying before atomic rename.
        let batch_cap = choose_multipass_batch_cap(kernel, k, budget);
        let stripe_len = choose_stripe_len(slice_size, k, batch_cap, budget, kernel.tile_align());

        run_multipass_repair(
            base_path,
            recovery_set,
            targets,
            &missing_targets,
            &chosen_recovery,
            kernel,
            slice_size,
            stripe_len,
            k,
            batch_cap,
            threads,
            budget,
            &active_sources,
            &active_coeffs,
            &shared_files,
            reporter,
        )
    }
}

fn choose_multipass_batch_cap(kernel: KernelKind, k: usize, budget: usize) -> usize {
    let max_cap = kernel.max_batch_cap().min(32);
    for &candidate in &[32usize, 16, 8, 4, 2, 1] {
        if candidate > max_cap {
            continue;
        }
        let slots = k.saturating_add(candidate).saturating_add(1);
        if slots.saturating_mul(4096) <= budget {
            return candidate;
        }
    }
    1
}

fn choose_stripe_len(
    slice_size: usize,
    k: usize,
    batch_cap: usize,
    budget: usize,
    tile_align: usize,
) -> usize {
    let slots = k.saturating_add(batch_cap).saturating_add(1).max(1);
    let raw = (budget / slots).min(slice_size);
    let aligned = if raw >= tile_align {
        (raw / tile_align) * tile_align
    } else if raw >= 4 {
        raw & !3
    } else {
        raw & !1
    };
    aligned.max(2.min(slice_size)).max(1)
}

fn run_in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    let target_threads = threads.max(1);
    if target_threads == rayon::current_num_threads() {
        return f();
    }
    match rayon::ThreadPoolBuilder::new()
        .num_threads(target_threads)
        .build()
    {
        Ok(pool) => pool.install(f),
        Err(_) => f(),
    }
}

struct PreparedSources {
    chosen_recovery: Vec<RecoverySliceMetadata>,
    active_sources: Vec<InputSource>,
    active_coeffs: Vec<u16>,
    shared_files: SharedFiles,
}

fn prepare_sources_and_coeffs(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    targets: &[RepairTarget<'_>],
    missing_global: &[usize],
    validation_cache: &ValidationCache,
    block_positions_map: &HashMap<crate::domain::FileId, HashMap<u32, usize>>,
    threads: usize,
) -> Result<PreparedSources> {
    let k = missing_global.len();
    let total_input_slices = recovery_set.total_blocks();
    let slice_size = recovery_set.slice_size.as_usize();

    // Generate PAR2 Vandermonde base values.
    let mut base_values = Vec::with_capacity(total_input_slices);
    let mut logbase = 0u32;
    for _ in 0..total_input_slices {
        while gcd(65535, logbase) != 1 {
            logbase += 1;
        }
        base_values.push(Galois16::new(logbase as u16).alog());
        logbase += 1;
    }

    // Select k recovery slices whose Vandermonde submatrix is invertible.
    let mut recovery_pool = recovery_set.recovery_slices_metadata.clone();
    recovery_pool.sort_by_key(|m| m.exponent);
    let (chosen_recovery, matrix_inv) =
        select_and_invert(&recovery_pool, missing_global, &base_values)?;

    // Collect unique file paths and build available input slice descriptors.
    let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::default();
    let mut unique_paths: Vec<PathBuf> = Vec::new();
    let mut intern_path = |path: &Path| -> usize {
        if let Some(&idx) = path_to_idx.get(path) {
            return idx;
        }
        let idx = unique_paths.len();
        let owned = path.to_path_buf();
        path_to_idx.insert(owned.clone(), idx);
        unique_paths.push(owned);
        idx
    };

    let mut recovery_sources: Vec<InputSource> = Vec::with_capacity(k);
    for meta in &chosen_recovery {
        let actual_len = meta.data_size().min(slice_size);
        let backing = if let Some((path, data_offset)) = meta.file_source() {
            let file_idx = intern_path(path);
            SourceBacking::File {
                file_idx,
                file_offset: data_offset,
            }
        } else {
            SourceBacking::Loader {
                metadata: meta.clone(),
            }
        };
        recovery_sources.push(InputSource {
            backing,
            actual_len,
        });
    }

    let mut target_by_file_id: HashMap<crate::domain::FileId, &RepairTarget<'_>> =
        HashMap::default();
    for target in targets {
        target_by_file_id.insert(target.file_info.file_id, target);
    }

    let mut avail_global: Vec<usize> = Vec::new();
    let mut avail_sources: Vec<InputSource> = Vec::new();
    for file_info in &recovery_set.files {
        let target_opt = target_by_file_id.get(&file_info.file_id).copied();
        let valid_slices = match target_opt {
            Some(t) => t.valid_slice_indices,
            None => validation_cache
                .get(&file_info.file_id)
                .ok_or_else(|| RepairError::NoValidationCache(file_info.file_name.clone()))?,
        };
        let has_overrides = target_opt.is_some_and(|t| !t.override_slice_sources.is_empty());
        if valid_slices.is_empty() && !has_overrides {
            continue;
        }
        let file_path = base_path.join(&file_info.file_name);
        let actual_file_size = fs::metadata(&file_path).map(|m| m.len()).unwrap_or(0);
        let target_file_idx = (actual_file_size > 0).then(|| intern_path(&file_path));
        let file_block_positions = target_opt
            .and_then(|t| t.block_positions)
            .or_else(|| block_positions_map.get(&file_info.file_id));

        for slice_index in 0..file_info.slice_count.as_usize() {
            if let Some((src_path, src_off)) =
                target_opt.and_then(|t| t.override_slice_sources.get(&slice_index))
            {
                let src_len = fs::metadata(src_path).map(|m| m.len()).unwrap_or(0);
                if *src_off >= src_len {
                    continue;
                }
                let expected_len = expected_slice_len(file_info, slice_index, slice_size);
                let actual_len = ((src_len - *src_off) as usize).min(expected_len);
                if actual_len == 0 {
                    continue;
                }
                let global_index = file_info
                    .local_to_global(LocalSliceIndex::new(slice_index))
                    .as_usize();
                if global_index >= total_input_slices {
                    continue;
                }
                let src_file_idx = intern_path(src_path);
                avail_global.push(global_index);
                avail_sources.push(InputSource {
                    backing: SourceBacking::File {
                        file_idx: src_file_idx,
                        file_offset: *src_off,
                    },
                    actual_len,
                });
                continue;
            }

            if !valid_slices.contains(&slice_index) {
                continue;
            }
            let Some(file_idx) = target_file_idx else {
                continue;
            };
            let offset = file_block_positions
                .and_then(|pos| pos.get(&(slice_index as u32)))
                .map(|&p| p as u64)
                .unwrap_or_else(|| (slice_index * slice_size) as u64);
            if offset >= actual_file_size {
                continue;
            }
            let expected_len = expected_slice_len(file_info, slice_index, slice_size);
            let actual_len = ((actual_file_size - offset) as usize).min(expected_len);
            if actual_len == 0 {
                continue;
            }
            let global_index = file_info
                .local_to_global(LocalSliceIndex::new(slice_index))
                .as_usize();
            if global_index >= total_input_slices {
                continue;
            }
            avail_global.push(global_index);
            avail_sources.push(InputSource {
                backing: SourceBacking::File {
                    file_idx,
                    file_offset: offset,
                },
                actual_len,
            });
        }
    }

    // Compute combined coefficients matrix [k x (k + avail_global.len())].
    let num_present = avail_global.len();
    let total_sources = k + num_present;
    let coeffs = run_in_pool(threads, || {
        build_combined_coefficients(&chosen_recovery, &avail_global, &base_values, &matrix_inv)
    });

    // Filter out sources whose column is identically zero across all k outputs.
    let mut source_nonzero = vec![false; total_sources];
    for out_idx in 0..k {
        let row = &coeffs[out_idx * total_sources..(out_idx + 1) * total_sources];
        for (src_idx, &c) in row.iter().enumerate() {
            if c != 0 {
                source_nonzero[src_idx] = true;
            }
        }
    }

    let mut active_indices: Vec<usize> = Vec::with_capacity(total_sources);
    let mut active_sources: Vec<InputSource> = Vec::with_capacity(total_sources);
    for (src_idx, src) in recovery_sources
        .into_iter()
        .chain(avail_sources)
        .enumerate()
    {
        if source_nonzero[src_idx] {
            active_indices.push(src_idx);
            active_sources.push(src);
        }
    }

    let num_active = active_indices.len();
    let mut active_coeffs = vec![0u16; k * num_active];
    for out_idx in 0..k {
        let src_row = &coeffs[out_idx * total_sources..(out_idx + 1) * total_sources];
        let dst_row = &mut active_coeffs[out_idx * num_active..(out_idx + 1) * num_active];
        for (active_pos, &orig_idx) in active_indices.iter().enumerate() {
            dst_row[active_pos] = src_row[orig_idx];
        }
    }

    #[cfg(unix)]
    let shared_files = if unique_paths.len() <= MAX_SHARED_OPEN_FILES {
        let mut opened = Vec::with_capacity(unique_paths.len());
        for path in &unique_paths {
            opened.push(open_for_reading(path)?);
        }
        SharedFiles::Open(opened)
    } else {
        SharedFiles::Paths(unique_paths)
    };
    #[cfg(not(unix))]
    let shared_files = SharedFiles::Paths(unique_paths);

    Ok(PreparedSources {
        chosen_recovery,
        active_sources,
        active_coeffs,
        shared_files,
    })
}

fn select_and_invert(
    recovery_pool: &[RecoverySliceMetadata],
    missing_global: &[usize],
    base_values: &[u16],
) -> Result<(Vec<RecoverySliceMetadata>, Vec<Vec<Galois16>>)> {
    let k = missing_global.len();
    if recovery_pool.len() < k {
        return Err(RepairError::InsufficientRecovery {
            missing: k,
            available: recovery_pool.len(),
        });
    }

    let mut chosen: Vec<RecoverySliceMetadata> = recovery_pool[..k].to_vec();
    let mut next_candidate = k;
    loop {
        let mut matrix = vec![vec![Galois16::new(0); k]; k];
        for (eq_idx, meta) in chosen.iter().enumerate() {
            let exp = meta.exponent as u16;
            for (col_idx, &global_idx) in missing_global.iter().enumerate() {
                matrix[eq_idx][col_idx] = Galois16::new(base_values[global_idx]).pow(exp);
            }
        }
        match invert_gf_matrix(&matrix) {
            Ok(inv) => return Ok((chosen, inv)),
            Err(err) => {
                if next_candidate >= recovery_pool.len() {
                    return Err(RepairError::ReconstructionFailed(format!(
                        "Failed to invert matrix: {}",
                        err
                    )));
                }
                chosen.pop();
                chosen.push(recovery_pool[next_candidate].clone());
                next_candidate += 1;
            }
        }
    }
}

fn invert_gf_matrix(matrix: &[Vec<Galois16>]) -> std::result::Result<Vec<Vec<Galois16>>, String> {
    let n = matrix.len();
    if n == 0 || matrix[0].len() != n {
        return Err("Invalid matrix dimensions".to_string());
    }
    let mut aug = vec![vec![Galois16::new(0); n * 2]; n];
    for i in 0..n {
        aug[i][..n].copy_from_slice(&matrix[i]);
        aug[i][n + i] = Galois16::new(1);
    }

    for col in 0..n {
        let mut pivot_row = col;
        for (row, aug_row) in aug.iter().enumerate().skip(col) {
            if aug_row[col].value() != 0 {
                pivot_row = row;
                break;
            }
        }
        if aug[pivot_row][col].value() == 0 {
            return Err(format!("Singular matrix at column {}", col));
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let pivot = aug[col][col];
        let pivot_inv = Galois16::new(1)
            .checked_div(pivot)
            .ok_or_else(|| format!("Division by zero at column {}", col))?;
        for cell in &mut aug[col] {
            *cell *= pivot_inv;
        }
        for row in 0..n {
            if row != col {
                let factor = aug[row][col];
                if factor.value() != 0 {
                    let (src_row, dst_row) = if row < col {
                        let (top, bottom) = aug.split_at_mut(col);
                        (&bottom[0], &mut top[row])
                    } else {
                        let (top, bottom) = aug.split_at_mut(row);
                        (&top[col], &mut bottom[0])
                    };
                    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst -= factor * src;
                    }
                }
            }
        }
    }

    Ok(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}

fn build_combined_coefficients(
    chosen_recovery: &[RecoverySliceMetadata],
    avail_global: &[usize],
    base_values: &[u16],
    matrix_inv: &[Vec<Galois16>],
) -> Vec<u16> {
    let num_missing = chosen_recovery.len();
    let num_present = avail_global.len();
    let total_sources = num_missing + num_present;

    let slice_coefficients: Vec<Vec<u16>> = chosen_recovery
        .par_iter()
        .map(|meta| {
            let exp = meta.exponent as u16;
            avail_global
                .iter()
                .map(|&g| Galois16::new(base_values[g]).pow(exp).value())
                .collect()
        })
        .collect();

    let simd_level = detect_simd_support();
    let mut coeffs = vec![0u16; num_missing * total_sources];
    coeffs
        .par_chunks_exact_mut(total_sources)
        .enumerate()
        .for_each(|(out_idx, row)| {
            for eq_idx in 0..num_missing {
                row[eq_idx] = matrix_inv[out_idx][eq_idx].value();
            }
            if num_present == 0 {
                return;
            }
            #[cfg(target_endian = "little")]
            {
                let dst_bytes: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut row[num_missing..num_missing + num_present]);
                match simd_level {
                    #[cfg(target_arch = "x86_64")]
                    SimdLevel::Avx2 => {
                        let mut pending: Option<(usize, u16)> = None;
                        for eq_idx in 0..num_missing {
                            let factor = matrix_inv[out_idx][eq_idx].value();
                            if factor == 0 {
                                continue;
                            }
                            if factor == 1 {
                                let src_bytes: &[u8] =
                                    bytemuck::cast_slice(&slice_coefficients[eq_idx]);
                                process_slice_xor(src_bytes, dst_bytes);
                                continue;
                            }
                            if let Some((eq_a, factor_a)) = pending.take() {
                                unsafe {
                                    process_slices_multiply_add_coeff_avx2_x2(
                                        bytemuck::cast_slice(&slice_coefficients[eq_a]),
                                        factor_a,
                                        bytemuck::cast_slice(&slice_coefficients[eq_idx]),
                                        factor,
                                        dst_bytes,
                                    );
                                }
                            } else {
                                pending = Some((eq_idx, factor));
                            }
                        }
                        if let Some((eq_a, factor_a)) = pending {
                            unsafe {
                                process_slice_multiply_add_coeff_avx2(
                                    bytemuck::cast_slice(&slice_coefficients[eq_a]),
                                    dst_bytes,
                                    factor_a,
                                );
                            }
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    SimdLevel::Neon => {
                        for eq_idx in 0..num_missing {
                            let factor = matrix_inv[out_idx][eq_idx].value();
                            if factor != 0 {
                                process_slice_multiply_add_coeff_neon(
                                    bytemuck::cast_slice(&slice_coefficients[eq_idx]),
                                    dst_bytes,
                                    factor,
                                );
                            }
                        }
                    }
                    SimdLevel::Ssse3 | SimdLevel::None => {
                        for eq_idx in 0..num_missing {
                            let factor = matrix_inv[out_idx][eq_idx].value();
                            if factor != 0 {
                                process_slice_multiply_add_coeff_scalar(
                                    bytemuck::cast_slice(&slice_coefficients[eq_idx]),
                                    dst_bytes,
                                    factor,
                                );
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    SimdLevel::Avx2 => {}
                    #[cfg(not(target_arch = "aarch64"))]
                    SimdLevel::Neon => {}
                }
            }
            #[cfg(not(target_endian = "little"))]
            for avail_idx in 0..num_present {
                let mut combined = Galois16::new(0);
                for eq_idx in 0..num_missing {
                    combined += matrix_inv[out_idx][eq_idx]
                        * Galois16::new(slice_coefficients[eq_idx][avail_idx]);
                }
                row[num_missing + avail_idx] = combined.value();
            }
        });

    coeffs
}

fn build_precomputed_tables(
    kernel: KernelKind,
    k: usize,
    num_active: usize,
    active_coeffs: &[u16],
) -> PrecomputedTables {
    if k.saturating_mul(num_active) > MAX_PRECOMPUTED_TABLES {
        return PrecomputedTables::None;
    }
    match kernel {
        #[cfg(target_arch = "x86_64")]
        KernelKind::GfniAvx512 => {
            let mut tables = vec![GfniTable::zeroed(); k * num_active];
            tables
                .par_chunks_exact_mut(num_active)
                .zip(active_coeffs.par_chunks_exact(num_active))
                .for_each(|(dst_row, coeff_row)| {
                    for (dst, &coeff) in dst_row.iter_mut().zip(coeff_row.iter()) {
                        *dst = GfniTable::from_coeff(coeff);
                    }
                });
            PrecomputedTables::Gfni(tables)
        }
        #[cfg(target_arch = "x86_64")]
        KernelKind::Shuffle2xAvx2 => {
            let mut tables = vec![Shuffle2xTable::zeroed(); k * num_active];
            tables
                .par_chunks_exact_mut(num_active)
                .zip(active_coeffs.par_chunks_exact(num_active))
                .for_each(|(dst_row, coeff_row)| {
                    for (dst, &coeff) in dst_row.iter_mut().zip(coeff_row.iter()) {
                        if coeff > 1 {
                            *dst = Shuffle2xTable::from_coeff(coeff);
                        }
                    }
                });
            PrecomputedTables::Shuffle2x(tables)
        }
        KernelKind::BitSliced(_) => PrecomputedTables::None,
    }
}

fn split_stripe_for_workers(
    stripe_len: usize,
    threads: usize,
    tile_align: usize,
) -> Vec<(usize, usize)> {
    let active_threads = threads
        .min(stripe_len.div_ceil(MIN_THREAD_BYTES).max(1))
        .max(1);
    if active_threads == 1 {
        return vec![(0, stripe_len)];
    }
    let raw_part = stripe_len.div_ceil(active_threads);
    let align = if raw_part >= tile_align {
        tile_align
    } else if raw_part >= 4 {
        4
    } else {
        2
    };
    let part = raw_part.next_multiple_of(align).max(2);
    let mut ranges = Vec::with_capacity(active_threads);
    let mut r0 = 0usize;
    while r0 < stripe_len {
        let r1 = (r0 + part).min(stripe_len);
        ranges.push((r0, r1));
        r0 = r1;
    }
    ranges
}

/// Reusable per-worker scratch buffers across striped passes.
struct WorkerScratch {
    kernel: KernelKind,
    k: usize,
    max_rlen: usize,
    batch_cap: usize,
    batch_buf: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    gfni_output_tiles: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    gfni_batch_tables: Vec<GfniTable>,
    #[cfg(target_arch = "x86_64")]
    shuffle_output_tiles: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    shuffle_batch_tables: Vec<Shuffle2xTable>,
    #[cfg(target_arch = "x86_64")]
    shuffle_batch_indices: Vec<usize>,
    bitsliced_output_tiles: Vec<u64>,
    bitsliced_schedules: Vec<BatchXorSchedule>,
    file_cache: ThreadFileCache,
}

impl WorkerScratch {
    fn new(kernel: KernelKind, k: usize, max_rlen: usize, batch_cap: usize) -> Self {
        let batch_buf = vec![0u8; batch_cap * max_rlen];
        match kernel {
            #[cfg(target_arch = "x86_64")]
            KernelKind::GfniAvx512 => {
                let num_tiles = max_rlen.div_ceil(GFNI_TILE_BYTES);
                Self {
                    kernel,
                    k,
                    max_rlen,
                    batch_cap,
                    batch_buf,
                    gfni_output_tiles: vec![0u8; num_tiles * k * GFNI_TILE_BYTES],
                    gfni_batch_tables: vec![GfniTable::zeroed(); k * batch_cap],
                    shuffle_output_tiles: Vec::new(),
                    shuffle_batch_tables: Vec::new(),
                    shuffle_batch_indices: Vec::new(),
                    bitsliced_output_tiles: Vec::new(),
                    bitsliced_schedules: Vec::new(),
                    file_cache: ThreadFileCache::new(),
                }
            }
            #[cfg(target_arch = "x86_64")]
            KernelKind::Shuffle2xAvx2 => {
                let padded = shuffle2x_padded_bytes(max_rlen);
                let full_tiles = padded / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded % SHUFFLE2X_TILE_BYTES;
                let total_bytes = k * (full_tiles * SHUFFLE2X_TILE_BYTES + tail_bytes);
                Self {
                    kernel,
                    k,
                    max_rlen,
                    batch_cap,
                    batch_buf,
                    gfni_output_tiles: Vec::new(),
                    gfni_batch_tables: Vec::new(),
                    shuffle_output_tiles: vec![0u8; total_bytes],
                    shuffle_batch_tables: vec![Shuffle2xTable::zeroed(); k * batch_cap],
                    shuffle_batch_indices: vec![0usize; batch_cap],
                    bitsliced_output_tiles: Vec::new(),
                    bitsliced_schedules: Vec::new(),
                    file_cache: ThreadFileCache::new(),
                }
            }
            KernelKind::BitSliced(_) => {
                let total_plane_words = plane_words_for_bytes(max_rlen);
                Self {
                    kernel,
                    k,
                    max_rlen,
                    batch_cap,
                    batch_buf,
                    #[cfg(target_arch = "x86_64")]
                    gfni_output_tiles: Vec::new(),
                    #[cfg(target_arch = "x86_64")]
                    gfni_batch_tables: Vec::new(),
                    #[cfg(target_arch = "x86_64")]
                    shuffle_output_tiles: Vec::new(),
                    #[cfg(target_arch = "x86_64")]
                    shuffle_batch_tables: Vec::new(),
                    #[cfg(target_arch = "x86_64")]
                    shuffle_batch_indices: Vec::new(),
                    bitsliced_output_tiles: vec![0u64; k * total_plane_words * GF16_BITS],
                    bitsliced_schedules: vec![BatchXorSchedule::default(); k],
                    file_cache: ThreadFileCache::new(),
                }
            }
        }
    }

    fn reset_outputs(&mut self, rlen: usize) {
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            KernelKind::GfniAvx512 => {
                let num_tiles = rlen.div_ceil(GFNI_TILE_BYTES);
                self.gfni_output_tiles[..num_tiles * self.k * GFNI_TILE_BYTES].fill(0);
            }
            #[cfg(target_arch = "x86_64")]
            KernelKind::Shuffle2xAvx2 => {
                let padded = shuffle2x_padded_bytes(rlen);
                let full_tiles = padded / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded % SHUFFLE2X_TILE_BYTES;
                let active = self.k * (full_tiles * SHUFFLE2X_TILE_BYTES + tail_bytes);
                self.shuffle_output_tiles[..active].fill(0);
            }
            KernelKind::BitSliced(_) => {
                let total_plane_words = plane_words_for_bytes(rlen);
                let active = self.k * total_plane_words * GF16_BITS;
                self.bitsliced_output_tiles[..active].fill(0);
            }
        }
    }

    fn compute_range(
        &mut self,
        pos: usize,
        rlen: usize,
        active_sources: &[InputSource],
        active_coeffs: &[u16],
        precomputed: &PrecomputedTables,
        shared_files: &SharedFiles,
    ) -> Result<()> {
        if rlen == 0 || self.k == 0 {
            return Ok(());
        }
        debug_assert!(rlen <= self.max_rlen);

        let num_active = active_sources.len();
        let mut cursor = 0usize;
        while cursor < num_active {
            let batch_end = (cursor + self.batch_cap).min(num_active);
            let raw_len = batch_end - cursor;

            // Read all slices in this batch that have bytes at `pos`.
            let mut filled = 0usize;
            let mut contiguous_from_cursor = true;
            for (offset_in_batch, src) in active_sources[cursor..batch_end].iter().enumerate() {
                let have = src.actual_len.saturating_sub(pos).min(rlen);
                if have == 0 {
                    contiguous_from_cursor = false;
                    continue;
                }
                let dst = &mut self.batch_buf[filled * rlen..(filled + 1) * rlen];
                match &src.backing {
                    SourceBacking::File {
                        file_idx,
                        file_offset,
                    } => {
                        self.file_cache.read_exact_at(
                            shared_files,
                            *file_idx,
                            file_offset + pos as u64,
                            &mut dst[..have],
                        )?;
                    }
                    SourceBacking::Loader { metadata } => {
                        let read = metadata.load_chunk_into(pos, &mut dst[..have])?;
                        if read < have {
                            dst[read..have].fill(0);
                        }
                    }
                }
                if have < rlen {
                    dst[have..rlen].fill(0);
                }
                match self.kernel {
                    #[cfg(target_arch = "x86_64")]
                    KernelKind::Shuffle2xAvx2 => {
                        self.shuffle_batch_indices[filled] = cursor + offset_in_batch;
                    }
                    #[cfg(target_arch = "x86_64")]
                    KernelKind::GfniAvx512 => {}
                    KernelKind::BitSliced(_) => {}
                }
                // Record exact source index when non-contiguous.
                if filled != offset_in_batch {
                    contiguous_from_cursor = false;
                }
                filled += 1;
            }

            if filled == 0 {
                cursor = batch_end;
                continue;
            }

            let batch_start = cursor;
            let exact_contiguous = contiguous_from_cursor && filled == raw_len;
            match self.kernel {
                #[cfg(target_arch = "x86_64")]
                KernelKind::GfniAvx512 => {
                    self.flush_gfni_batch(
                        rlen,
                        filled,
                        batch_start,
                        exact_contiguous,
                        active_sources,
                        pos,
                        num_active,
                        active_coeffs,
                        precomputed,
                    );
                }
                #[cfg(target_arch = "x86_64")]
                KernelKind::Shuffle2xAvx2 => {
                    self.flush_shuffle2x_batch(
                        rlen,
                        filled,
                        batch_start,
                        exact_contiguous,
                        num_active,
                        active_coeffs,
                        precomputed,
                    );
                }
                KernelKind::BitSliced(isa) => {
                    self.flush_bitsliced_batch(
                        isa,
                        rlen,
                        filled,
                        batch_start,
                        active_sources,
                        pos,
                        num_active,
                        active_coeffs,
                    );
                }
            }

            cursor = batch_end;
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn flush_gfni_batch(
        &mut self,
        rlen: usize,
        batch_len: usize,
        batch_start: usize,
        exact_contiguous: bool,
        active_sources: &[InputSource],
        pos: usize,
        num_active: usize,
        active_coeffs: &[u16],
        precomputed: &PrecomputedTables,
    ) {
        let (tables_slice, stride) = match precomputed {
            PrecomputedTables::Gfni(all_tables) if exact_contiguous => {
                (&all_tables[batch_start..], num_active)
            }
            _ => {
                // Build tables for the active subset of this batch into `gfni_batch_tables`.
                let mut active_slots: [usize; GFNI_BATCH_CAP] = [0; GFNI_BATCH_CAP];
                let mut idx = 0usize;
                for (off, src) in active_sources
                    [batch_start..(batch_start + self.batch_cap).min(num_active)]
                    .iter()
                    .enumerate()
                {
                    if src.actual_len > pos {
                        active_slots[idx] = batch_start + off;
                        idx += 1;
                    }
                }
                debug_assert_eq!(idx, batch_len);
                for out_idx in 0..self.k {
                    let coeff_row =
                        &active_coeffs[out_idx * num_active..(out_idx + 1) * num_active];
                    let dst_row =
                        &mut self.gfni_batch_tables[out_idx * batch_len..(out_idx + 1) * batch_len];
                    for (slot, &src_idx) in active_slots[..batch_len].iter().enumerate() {
                        dst_row[slot] = match precomputed {
                            PrecomputedTables::Gfni(all_tables) => {
                                all_tables[out_idx * num_active + src_idx]
                            }
                            _ => GfniTable::from_coeff(coeff_row[src_idx]),
                        };
                    }
                }
                (&self.gfni_batch_tables[..self.k * batch_len], batch_len)
            }
        };

        #[repr(C, align(64))]
        struct AlignedGfniSlab([u8; GFNI_BATCH_CAP * GFNI_TILE_BYTES]);

        let num_tiles = rlen.div_ceil(GFNI_TILE_BYTES);
        let out_tile_bytes = self.k * GFNI_TILE_BYTES;
        let mut local_slab = AlignedGfniSlab([0u8; GFNI_BATCH_CAP * GFNI_TILE_BYTES]);

        for tile_idx in 0..num_tiles {
            let byte_start = tile_idx * GFNI_TILE_BYTES;
            let byte_end = (byte_start + GFNI_TILE_BYTES).min(rlen);
            for slot in 0..batch_len {
                let src = &self.batch_buf[slot * rlen + byte_start..slot * rlen + byte_end];
                let dst_start = slot * GFNI_TILE_BYTES;
                unsafe {
                    prepare_gfni_avx512(
                        src,
                        &mut local_slab.0[dst_start..dst_start + GFNI_TILE_BYTES],
                    );
                }
            }
            let out_tile = &mut self.gfni_output_tiles
                [tile_idx * out_tile_bytes..(tile_idx + 1) * out_tile_bytes];
            unsafe {
                mul_add_gfni_full_tile_all_outputs_avx512(
                    &local_slab.0[..batch_len * GFNI_TILE_BYTES],
                    batch_len,
                    stride,
                    tables_slice,
                    out_tile,
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn flush_shuffle2x_batch(
        &mut self,
        rlen: usize,
        batch_len: usize,
        batch_start: usize,
        exact_contiguous: bool,
        num_active: usize,
        active_coeffs: &[u16],
        precomputed: &PrecomputedTables,
    ) {
        let source_indices = &self.shuffle_batch_indices[..batch_len];
        let (tables_slice, stride) = match precomputed {
            PrecomputedTables::Shuffle2x(all_tables) if exact_contiguous => {
                (&all_tables[batch_start..], num_active)
            }
            _ => {
                for out_idx in 0..self.k {
                    let coeff_row =
                        &active_coeffs[out_idx * num_active..(out_idx + 1) * num_active];
                    let dst_row = &mut self.shuffle_batch_tables
                        [out_idx * batch_len..(out_idx + 1) * batch_len];
                    for (slot, &src_idx) in source_indices.iter().enumerate() {
                        let coeff = coeff_row[src_idx];
                        if coeff > 1 {
                            dst_row[slot] = match precomputed {
                                PrecomputedTables::Shuffle2x(all_tables) => {
                                    all_tables[out_idx * num_active + src_idx]
                                }
                                _ => Shuffle2xTable::from_coeff(coeff),
                            };
                        }
                    }
                }
                (&self.shuffle_batch_tables[..self.k * batch_len], batch_len)
            }
        };

        #[repr(C, align(32))]
        struct AlignedShuffleSlab([u8; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES]);

        let padded_bytes = shuffle2x_padded_bytes(rlen);
        let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
        let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
        let full_out_tile_bytes = self.k * SHUFFLE2X_TILE_BYTES;
        let mut local_slab = AlignedShuffleSlab([0u8; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES]);

        for tile_idx in 0..full_tiles {
            let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
            let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(rlen);
            for slot in 0..batch_len {
                let src = &self.batch_buf[slot * rlen + byte_start..slot * rlen + byte_end];
                let dst_start = slot * SHUFFLE2X_TILE_BYTES;
                unsafe {
                    prepare_shuffle2x_avx2(
                        src,
                        &mut local_slab.0[dst_start..dst_start + SHUFFLE2X_TILE_BYTES],
                    );
                }
            }
            let out_tile = &mut self.shuffle_output_tiles
                [tile_idx * full_out_tile_bytes..(tile_idx + 1) * full_out_tile_bytes];
            unsafe {
                mul_add_shuffle2x_tile_all_outputs_avx2(
                    &local_slab.0[..batch_len * SHUFFLE2X_TILE_BYTES],
                    SHUFFLE2X_TILE_BYTES,
                    batch_len,
                    stride,
                    source_indices,
                    num_active,
                    active_coeffs,
                    tables_slice,
                    out_tile,
                );
            }
        }

        if tail_bytes > 0 {
            let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
            for slot in 0..batch_len {
                let src = &self.batch_buf[slot * rlen + byte_start..slot * rlen + rlen];
                let dst_start = slot * tail_bytes;
                unsafe {
                    prepare_shuffle2x_avx2(
                        src,
                        &mut local_slab.0[dst_start..dst_start + tail_bytes],
                    );
                }
            }
            let tail_start = full_tiles * full_out_tile_bytes;
            let tail_end = tail_start + self.k * tail_bytes;
            let out_tile = &mut self.shuffle_output_tiles[tail_start..tail_end];
            unsafe {
                mul_add_shuffle2x_tile_all_outputs_avx2(
                    &local_slab.0[..batch_len * tail_bytes],
                    tail_bytes,
                    batch_len,
                    stride,
                    source_indices,
                    num_active,
                    active_coeffs,
                    tables_slice,
                    out_tile,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_bitsliced_batch(
        &mut self,
        isa: BitSliceIsa,
        rlen: usize,
        batch_len: usize,
        batch_start: usize,
        active_sources: &[InputSource],
        pos: usize,
        num_active: usize,
        active_coeffs: &[u16],
    ) {
        let mut active_slots = [0usize; BATCH_CAP];
        let mut idx = 0usize;
        for (off, src) in active_sources
            [batch_start..(batch_start + self.batch_cap).min(num_active)]
            .iter()
            .enumerate()
        {
            if src.actual_len > pos {
                active_slots[idx] = batch_start + off;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, batch_len);

        for out_idx in 0..self.k {
            let mut batch_coeffs = [0u16; BATCH_CAP];
            let coeff_row = &active_coeffs[out_idx * num_active..(out_idx + 1) * num_active];
            for (slot, &src_idx) in active_slots[..batch_len].iter().enumerate() {
                batch_coeffs[slot] = coeff_row[src_idx];
            }
            self.bitsliced_schedules[out_idx].fill_from_coeffs(&batch_coeffs[..batch_len]);
        }

        #[repr(C, align(64))]
        struct AlignedBitSlab([u64; TILE_PLANE_WORDS * SLAB_PLANES]);

        let total_plane_words = plane_words_for_bytes(rlen);
        let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
        let mut local_slab = AlignedBitSlab([0u64; TILE_PLANE_WORDS * SLAB_PLANES]);

        for tile_idx in 0..tiles {
            let (base_out_off, _, plane_words) = tile_layout(total_plane_words, tile_idx);
            let byte_start = tile_idx * TILE_BYTES;
            let byte_end = (byte_start + plane_words * BITSLICE_UNIT_BYTES).min(rlen);
            let slab_words = plane_words * SLAB_PLANES;
            local_slab.0[..slab_words].fill(0);
            for slot in 0..batch_len {
                let src = &self.batch_buf[slot * rlen + byte_start..slot * rlen + byte_end];
                prepare_input_slot(src, &mut local_slab.0[..slab_words], slot, isa);
            }
            let out_start = base_out_off * self.k;
            let out_len = self.k * plane_words * GF16_BITS;
            let out_tile = &mut self.bitsliced_output_tiles[out_start..out_start + out_len];
            mul_add_tile_all_outputs(
                &self.bitsliced_schedules,
                &local_slab.0[..slab_words],
                plane_words,
                out_tile,
                isa,
            );
        }
    }

    fn finish_output_row(&self, output_idx: usize, dst: &mut [u8]) {
        let rlen = dst.len();
        if rlen == 0 {
            return;
        }
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            KernelKind::GfniAvx512 => {
                let num_tiles = rlen.div_ceil(GFNI_TILE_BYTES);
                let out_tile_bytes = self.k * GFNI_TILE_BYTES;
                for tile_idx in 0..num_tiles {
                    let src_start = tile_idx * out_tile_bytes + output_idx * GFNI_TILE_BYTES;
                    let byte_start = tile_idx * GFNI_TILE_BYTES;
                    let byte_end = (byte_start + GFNI_TILE_BYTES).min(rlen);
                    unsafe {
                        finish_gfni_avx512(
                            &self.gfni_output_tiles[src_start..src_start + GFNI_TILE_BYTES],
                            &mut dst[byte_start..byte_end],
                        );
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            KernelKind::Shuffle2xAvx2 => {
                let padded_bytes = shuffle2x_padded_bytes(rlen);
                let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
                let full_tile_out_stride = self.k * SHUFFLE2X_TILE_BYTES;
                for tile_idx in 0..full_tiles {
                    let src_start =
                        tile_idx * full_tile_out_stride + output_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(rlen);
                    unsafe {
                        finish_shuffle2x_avx2(
                            &self.shuffle_output_tiles[src_start..src_start + SHUFFLE2X_TILE_BYTES],
                            &mut dst[byte_start..byte_end],
                        );
                    }
                }
                if tail_bytes > 0 {
                    let src_start = full_tiles * full_tile_out_stride + output_idx * tail_bytes;
                    let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                    unsafe {
                        finish_shuffle2x_avx2(
                            &self.shuffle_output_tiles[src_start..src_start + tail_bytes],
                            &mut dst[byte_start..rlen],
                        );
                    }
                }
            }
            KernelKind::BitSliced(isa) => {
                let total_plane_words = plane_words_for_bytes(rlen);
                let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
                for tile_idx in 0..tiles {
                    let (base_out_off, _, plane_words) = tile_layout(total_plane_words, tile_idx);
                    let tile_start = base_out_off * self.k + output_idx * plane_words * GF16_BITS;
                    let tile_src = &self.bitsliced_output_tiles
                        [tile_start..tile_start + plane_words * GF16_BITS];
                    let byte_start = tile_idx * TILE_BYTES;
                    let byte_end = (byte_start + plane_words * BITSLICE_UNIT_BYTES).min(rlen);
                    finish_tile_bitsliced(
                        tile_src,
                        &mut dst[byte_start..byte_end],
                        plane_words,
                        isa,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_single_pass(
    kernel: KernelKind,
    slice_size: usize,
    k: usize,
    batch_cap: usize,
    threads: usize,
    active_sources: &[InputSource],
    active_coeffs: &[u16],
    shared_files: &SharedFiles,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<Vec<u8>>> {
    reporter.report_computing_progress(0, k);
    let num_active = active_sources.len();
    let precomputed = build_precomputed_tables(kernel, k, num_active, active_coeffs);
    let ranges = split_stripe_for_workers(slice_size, threads, kernel.tile_align());
    let mut outputs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; slice_size]).collect();

    // Slice every output buffer by worker range so each worker owns disjoint `&mut [u8]`.
    let mut worker_out_slices: Vec<Vec<&mut [u8]>> =
        (0..ranges.len()).map(|_| Vec::with_capacity(k)).collect();
    for out_buf in &mut outputs {
        let mut rest = out_buf.as_mut_slice();
        let mut prev_end = 0usize;
        for (worker_idx, &(r0, r1)) in ranges.iter().enumerate() {
            debug_assert_eq!(r0, prev_end);
            let len = r1 - r0;
            let (head, tail) = rest.split_at_mut(len);
            worker_out_slices[worker_idx].push(head);
            rest = tail;
            prev_end = r1;
        }
        debug_assert!(rest.is_empty());
    }

    let results: Vec<Result<()>> = ranges
        .par_iter()
        .zip(worker_out_slices.into_par_iter())
        .map(|(&(r0, r1), mut out_slices)| {
            let rlen = r1 - r0;
            let mut scratch = WorkerScratch::new(kernel, k, rlen, batch_cap);
            scratch.compute_range(
                r0,
                rlen,
                active_sources,
                active_coeffs,
                &precomputed,
                shared_files,
            )?;
            for (out_idx, dst) in out_slices.iter_mut().enumerate() {
                scratch.finish_output_row(out_idx, dst);
            }
            Ok(())
        })
        .collect();

    for res in results {
        res?;
    }
    reporter.report_computing_progress(k, k);
    Ok(outputs)
}

fn verify_reconstructed_slices_in_memory(
    slice_size: usize,
    missing_targets: &[MissingTarget],
    reconstructed: &[Vec<u8>],
    threads: usize,
) -> Result<()> {
    let check_one = |(idx, target): (usize, &MissingTarget)| -> Result<()> {
        let data = &reconstructed[idx][..slice_size];
        if let Some((expected_md5, expected_crc)) = target.expected_ifsc {
            let (md5, crc) = compute_block_checksums(data);
            if md5 != expected_md5 || crc != expected_crc {
                return Err(RepairError::ReconstructionFailed(format!(
                    "Reconstructed slice {} failed IFSC checksum verification",
                    target.local_slice_idx
                )));
            }
        }
        // PAR2 spec requires padding bytes past `actual_len` in the final slice to be zero.
        if target.actual_len < slice_size
            && data[target.actual_len..slice_size].iter().any(|&b| b != 0)
        {
            return Err(RepairError::ReconstructionFailed(format!(
                "Reconstructed tail slice {} has non-zero padding bytes",
                target.local_slice_idx
            )));
        }
        Ok(())
    };

    run_in_pool(threads, || {
        missing_targets
            .par_iter()
            .enumerate()
            .try_for_each(check_one)
    })
}

fn writeback_single_pass(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    targets: &[RepairTarget<'_>],
    missing_targets: &[MissingTarget],
    reconstructed: &[Vec<u8>],
    threads: usize,
    budget: usize,
) -> Result<Vec<FileRepairOutcome>> {
    let slice_size = recovery_set.slice_size.as_usize();
    let (verify_chunk_cap, verify_threads) =
        compute_verify_budget_params(budget, threads, slice_size);

    // Group `missing_targets` indices by `target_idx`.
    let mut per_file_missing: Vec<Vec<usize>> = vec![Vec::new(); targets.len()];
    for (out_idx, mt) in missing_targets.iter().enumerate() {
        per_file_missing[mt.file_idx].push(out_idx);
    }

    let write_one = |(target_idx, target): (usize, &RepairTarget<'_>)| -> FileRepairOutcome {
        let missing_out_indices = &per_file_missing[target_idx];
        let res = write_single_target_file(
            base_path,
            recovery_set,
            target,
            missing_out_indices,
            missing_targets,
            reconstructed,
            slice_size,
            verify_threads,
            verify_chunk_cap,
        );
        FileRepairOutcome {
            file_name: target.file_info.file_name.clone(),
            result: res,
        }
    };

    let outcomes = run_in_pool(verify_threads, || {
        if targets.len() > 1 {
            targets
                .par_iter()
                .enumerate()
                .map(write_one)
                .collect::<Vec<_>>()
        } else {
            targets
                .iter()
                .enumerate()
                .map(write_one)
                .collect::<Vec<_>>()
        }
    });

    Ok(outcomes)
}

#[allow(clippy::too_many_arguments)]
fn write_single_target_file(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    target: &RepairTarget<'_>,
    missing_out_indices: &[usize],
    missing_targets: &[MissingTarget],
    reconstructed: &[Vec<u8>],
    slice_size: usize,
    threads: usize,
    verify_chunk_cap: usize,
) -> Result<()> {
    let file_info = target.file_info;
    let target_path = base_path.join(&file_info.file_name);
    let expected_len = file_info.file_length.as_u64();
    let complete_ifsc = has_complete_ifsc(recovery_set, file_info);
    let aligned_valid = all_valid_blocks_aligned(
        target.valid_slice_indices,
        target.block_positions,
        slice_size,
    );

    // Check if in-place patching is safe:
    // 1) complete IFSC coverage (all valid slices + all reconstructed slices verified by IFSC)
    // 2) all valid slices sit at canonical aligned offsets within the existing file
    // 3) target is an existing non-symlink writable regular file
    let can_try_in_place = target.allow_in_place
        && target.override_slice_sources.is_empty()
        && complete_ifsc
        && aligned_valid
        && expected_len > 0
        && {
            fs::symlink_metadata(&target_path).is_ok_and(|meta| {
                meta.file_type().is_file()
                    && target.valid_slice_indices.iter().all(|&idx| {
                        let off = (idx * slice_size) as u64;
                        let len = expected_slice_len(file_info, idx, slice_size) as u64;
                        off + len <= meta.len()
                    })
            })
        };

    if can_try_in_place {
        if let Some((file, existing_len)) = try_open_in_place(&target_path)? {
            write_reconstructed_slices_to_open_file(
                &file,
                missing_out_indices,
                missing_targets,
                reconstructed,
                threads,
                true,
            )?;
            if existing_len != expected_len {
                file.set_len(expected_len)?;
            }
            return Ok(());
        }
    }

    // Fallback: atomic exclusive sibling temp creation + rename.
    let (temp_path, mut temp_file, mut temp_guard) = create_unique_temp_file(&target_path)?;
    seed_temp_file(
        &target_path,
        &mut temp_file,
        file_info,
        target.valid_slice_indices,
        target.block_positions,
        &target.override_slice_sources,
        slice_size,
        aligned_valid,
    )?;

    write_reconstructed_slices_to_open_file(
        &temp_file,
        missing_out_indices,
        missing_targets,
        reconstructed,
        threads,
        true,
    )?;
    drop(temp_file);

    // Full-file MD5 verification when IFSC is incomplete, slices were displaced, or in-place was disallowed.
    if !complete_ifsc || !aligned_valid || !target.allow_in_place {
        verify_file_full_md5(&temp_path, file_info, verify_chunk_cap)?;
    }

    preserve_permissions_if_regular(&target_path, &temp_path);
    rename_file(&temp_path, &target_path)?;
    temp_guard.keep = true;
    Ok(())
}

fn write_reconstructed_slices_to_open_file(
    file: &File,
    missing_out_indices: &[usize],
    missing_targets: &[MissingTarget],
    reconstructed: &[Vec<u8>],
    threads: usize,
    allow_intra_file_parallel: bool,
) -> Result<()> {
    if missing_out_indices.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        if allow_intra_file_parallel && threads > 1 && missing_out_indices.len() > 1 {
            missing_out_indices.par_iter().try_for_each(|&out_idx| {
                let mt = &missing_targets[out_idx];
                if mt.actual_len > 0 {
                    write_all_at_file(
                        file,
                        mt.slice_offset,
                        &reconstructed[out_idx][..mt.actual_len],
                    )?;
                }
                Ok::<(), io::Error>(())
            })?;
            return Ok(());
        }
        for &out_idx in missing_out_indices {
            let mt = &missing_targets[out_idx];
            if mt.actual_len > 0 {
                write_all_at_file(
                    file,
                    mt.slice_offset,
                    &reconstructed[out_idx][..mt.actual_len],
                )?;
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (threads, allow_intra_file_parallel);
        let file_mutex = std::sync::Mutex::new(file.try_clone()?);
        for &out_idx in missing_out_indices {
            let mt = &missing_targets[out_idx];
            if mt.actual_len > 0 {
                write_all_at_file(
                    &file_mutex,
                    mt.slice_offset,
                    &reconstructed[out_idx][..mt.actual_len],
                )?;
            }
        }
        Ok(())
    }
}

fn repair_no_missing_slices(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    target: &RepairTarget<'_>,
    verify_chunk_cap: usize,
) -> Result<()> {
    let file_info = target.file_info;
    let target_path = base_path.join(&file_info.file_name);
    let expected_len = file_info.file_length.as_u64();
    let slice_size = recovery_set.slice_size.as_usize();
    let complete_ifsc = has_complete_ifsc(recovery_set, file_info);
    let aligned_valid = all_valid_blocks_aligned(
        target.valid_slice_indices,
        target.block_positions,
        slice_size,
    );

    if target.allow_in_place
        && target.override_slice_sources.is_empty()
        && complete_ifsc
        && aligned_valid
    {
        if let Some((file, existing_len)) = try_open_in_place(&target_path)? {
            if existing_len != expected_len {
                file.set_len(expected_len)?;
            }
            return Ok(());
        }
    }

    let (temp_path, mut temp_file, mut temp_guard) = create_unique_temp_file(&target_path)?;
    seed_temp_file(
        &target_path,
        &mut temp_file,
        file_info,
        target.valid_slice_indices,
        target.block_positions,
        &target.override_slice_sources,
        slice_size,
        aligned_valid,
    )?;
    drop(temp_file);
    verify_file_full_md5(&temp_path, file_info, verify_chunk_cap)?;
    preserve_permissions_if_regular(&target_path, &temp_path);
    rename_file(&temp_path, &target_path)?;
    temp_guard.keep = true;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_multipass_repair(
    base_path: &Path,
    recovery_set: &RecoverySetInfo,
    targets: &[RepairTarget<'_>],
    missing_targets: &[MissingTarget],
    _chosen_recovery: &[RecoverySliceMetadata],
    kernel: KernelKind,
    slice_size: usize,
    stripe_len: usize,
    k: usize,
    batch_cap: usize,
    threads: usize,
    budget: usize,
    active_sources: &[InputSource],
    active_coeffs: &[u16],
    shared_files: &SharedFiles,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<FileRepairOutcome>> {
    // Stage every target file into an exclusive sibling `.par2_tmp` before writing any reconstructed
    // bytes, so originals remain untouched if reconstruction or verification fails mid-way.
    struct TempTarget {
        target_path: PathBuf,
        temp_path: PathBuf,
        #[cfg(unix)]
        file: Option<File>,
        #[cfg(not(unix))]
        file: Option<std::sync::Mutex<File>>,
        _guard: TempFileGuard,
        complete_ifsc: bool,
        aligned_valid: bool,
        allow_in_place: bool,
    }

    let use_output_cache = targets.len() > OUTPUT_HANDLE_CACHE_CAP;
    let output_cache = use_output_cache.then(|| OutputFileCache::new(OUTPUT_HANDLE_CACHE_CAP));

    let mut temp_targets: Vec<TempTarget> = Vec::with_capacity(targets.len());
    for target in targets {
        let target_path = base_path.join(&target.file_info.file_name);
        let aligned_valid = all_valid_blocks_aligned(
            target.valid_slice_indices,
            target.block_positions,
            slice_size,
        );
        let complete_ifsc = has_complete_ifsc(recovery_set, target.file_info);
        let (temp_path, mut file, guard) = create_unique_temp_file(&target_path)?;
        seed_temp_file(
            &target_path,
            &mut file,
            target.file_info,
            target.valid_slice_indices,
            target.block_positions,
            &target.override_slice_sources,
            slice_size,
            aligned_valid,
        )?;
        let retained = if use_output_cache {
            drop(file);
            None
        } else {
            #[cfg(unix)]
            {
                Some(file)
            }
            #[cfg(not(unix))]
            {
                Some(std::sync::Mutex::new(file))
            }
        };
        temp_targets.push(TempTarget {
            target_path,
            temp_path,
            file: retained,
            _guard: guard,
            complete_ifsc,
            aligned_valid,
            allow_in_place: target.allow_in_place && target.override_slice_sources.is_empty(),
        });
    }

    {
        let num_active = active_sources.len();
        let precomputed = build_precomputed_tables(kernel, k, num_active, active_coeffs);
        let num_passes = slice_size.div_ceil(stripe_len);
        let first_pass_ranges = split_stripe_for_workers(stripe_len, threads, kernel.tile_align());
        let max_rlen = first_pass_ranges
            .iter()
            .map(|&(r0, r1)| r1 - r0)
            .max()
            .unwrap_or(stripe_len);

        // Allocate worker scratches ONCE across all passes.
        let mut workers: Vec<WorkerScratch> = (0..first_pass_ranges.len())
            .map(|_| WorkerScratch::new(kernel, k, max_rlen, batch_cap))
            .collect();
        let mut out_scratches: Vec<Vec<u8>> = (0..first_pass_ranges.len())
            .map(|_| vec![0u8; max_rlen])
            .collect();

        reporter.report_computing_progress(0, num_passes);
        run_in_pool(threads, || -> Result<()> {
            for pass in 0..num_passes {
                let c0 = pass * stripe_len;
                let len = stripe_len.min(slice_size - c0);
                // Clip first-pass worker bounds to the final stripe length so every worker range
                // remains strictly `<= max_rlen` and never overflows preallocated `WorkerScratch`.
                let ranges: Vec<(usize, usize)> = if len == stripe_len {
                    first_pass_ranges.clone()
                } else {
                    first_pass_ranges
                        .iter()
                        .filter_map(|&(r0, r1)| (r0 < len).then_some((r0, r1.min(len))))
                        .collect()
                };
                let active_workers = ranges.len();

                let pass_res: Vec<Result<()>> = workers[..active_workers]
                    .par_iter_mut()
                    .zip(out_scratches[..active_workers].par_iter_mut())
                    .zip(ranges.par_iter())
                    .map(|((scratch, out_buf), &(r0, r1))| {
                        let rlen = r1 - r0;
                        debug_assert!(rlen <= max_rlen);
                        if pass > 0 {
                            scratch.reset_outputs(rlen);
                        }
                        scratch.compute_range(
                            c0 + r0,
                            rlen,
                            active_sources,
                            active_coeffs,
                            &precomputed,
                            shared_files,
                        )?;
                        let slice_off_in_slice = (c0 + r0) as u64;
                        let out_slice = &mut out_buf[..rlen];
                        for (out_idx, mt) in missing_targets.iter().enumerate() {
                            scratch.finish_output_row(out_idx, out_slice);
                            let avail_in_slice = mt.actual_len.saturating_sub(c0 + r0).min(rlen);
                            if avail_in_slice > 0 {
                                let file_off = mt.slice_offset + slice_off_in_slice;
                                if let Some(ref cache) = output_cache {
                                    let handle = cache.get_or_open(
                                        mt.file_idx,
                                        &temp_targets[mt.file_idx].temp_path,
                                    )?;
                                    write_all_at_file(
                                        &handle,
                                        file_off,
                                        &out_slice[..avail_in_slice],
                                    )?;
                                } else if let Some(ref handle) = temp_targets[mt.file_idx].file {
                                    write_all_at_file(
                                        handle,
                                        file_off,
                                        &out_slice[..avail_in_slice],
                                    )?;
                                }
                            }
                            // Ensure padding bytes beyond actual_len in the final slice are zero.
                            if avail_in_slice < rlen
                                && out_slice[avail_in_slice..rlen].iter().any(|&b| b != 0)
                            {
                                return Err(RepairError::ReconstructionFailed(format!(
                                    "Reconstructed tail slice {} has non-zero padding bytes",
                                    mt.local_slice_idx
                                )));
                            }
                        }
                        Ok(())
                    })
                    .collect();
                for res in pass_res {
                    res?;
                }
                reporter.report_computing_progress(pass + 1, num_passes);
            }
            Ok(())
        })?;
    }

    // Release cached write file descriptors before verifying & renaming temp files; reconstruction
    // scratch and kernel tables have already been dropped above so verification stays within `-m`.
    if let Some(cache) = output_cache {
        cache.clear();
    }
    let (verify_chunk_cap, verify_threads) =
        compute_verify_budget_params(budget, threads, slice_size);

    let verify_and_land = |target: &RepairTarget<'_>, temp: &mut TempTarget| -> Result<()> {
        if let Some(handle) = temp.file.take() {
            #[cfg(unix)]
            let _ = handle.sync_data();
            drop(handle);
        }
        let verify_res = if temp.complete_ifsc && temp.aligned_valid && temp.allow_in_place {
            verify_file_ifsc_slices(
                &temp.temp_path,
                target.file_info,
                &target.missing_local_slices,
                recovery_set,
                verify_chunk_cap,
            )
        } else {
            verify_file_full_md5(&temp.temp_path, target.file_info, verify_chunk_cap)
        };
        verify_res?;
        preserve_permissions_if_regular(&temp.target_path, &temp.temp_path);
        rename_file(&temp.temp_path, &temp.target_path)?;
        temp._guard.keep = true;
        Ok(())
    };

    let outcomes: Vec<FileRepairOutcome> = run_in_pool(verify_threads, || {
        if verify_threads > 1 && temp_targets.len() > 1 {
            temp_targets
                .par_iter_mut()
                .enumerate()
                .map(|(idx, temp)| {
                    let res = verify_and_land(&targets[idx], temp);
                    FileRepairOutcome {
                        file_name: targets[idx].file_info.file_name.clone(),
                        result: res,
                    }
                })
                .collect()
        } else {
            temp_targets
                .iter_mut()
                .enumerate()
                .map(|(idx, temp)| {
                    let res = verify_and_land(&targets[idx], temp);
                    FileRepairOutcome {
                        file_name: targets[idx].file_info.file_name.clone(),
                        result: res,
                    }
                })
                .collect()
        }
    });

    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repair::progress::SilentReporter;
    use tempfile::TempDir;

    fn reference_gf16_mul_add(
        slice_size: usize,
        sources: &[Vec<u8>],
        coeffs: &[u16],
        k: usize,
    ) -> Vec<Vec<u8>> {
        let mut out = vec![vec![0u8; slice_size]; k];
        for row in 0..k {
            for (src_idx, src) in sources.iter().enumerate() {
                let coeff = coeffs[row * sources.len() + src_idx];
                if coeff == 0 || src.is_empty() {
                    continue;
                }
                let coeff_gf = Galois16::new(coeff);
                let limit = src.len().min(slice_size);
                let mut i = 0usize;
                while i < limit {
                    let b0 = src[i];
                    let b1 = if i + 1 < limit { src[i + 1] } else { 0 };
                    let s = u16::from_le_bytes([b0, b1]);
                    let cur0 = out[row][i];
                    let cur1 = if i + 1 < slice_size {
                        out[row][i + 1]
                    } else {
                        0
                    };
                    let cur = u16::from_le_bytes([cur0, cur1]);
                    let next = cur ^ (Galois16::new(s) * coeff_gf).value();
                    let bytes = next.to_le_bytes();
                    out[row][i] = bytes[0];
                    if i + 1 < slice_size {
                        out[row][i + 1] = bytes[1];
                    }
                    i += 2;
                }
            }
        }
        out
    }

    #[test]
    fn kernel_parity_across_detected_backends_and_tail_lengths() {
        let temp = TempDir::new().expect("temp dir");
        let num_sources = 19usize;
        let k = 5usize;
        // Exercise both tile-aligned and uneven multi-worker sizes with partial tail sources.
        for &slice_size in &[4098usize, 65_540usize] {
            let mut src_vecs = Vec::with_capacity(num_sources);
            let mut src_paths = Vec::with_capacity(num_sources);
            let mut active_sources = Vec::with_capacity(num_sources);
            for s in 0..num_sources {
                let actual_len = if s + 1 == num_sources {
                    slice_size - 137
                } else {
                    slice_size
                };
                let mut buf = vec![0u8; actual_len];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(31) ^ s.wrapping_mul(97)) & 0xff) as u8;
                }
                let path = temp.path().join(format!("src_{slice_size}_{s}.bin"));
                fs::write(&path, &buf).expect("write source");
                src_vecs.push(buf);
                src_paths.push(path);
                active_sources.push(InputSource {
                    backing: SourceBacking::File {
                        file_idx: s,
                        file_offset: 0,
                    },
                    actual_len,
                });
            }

            let mut active_coeffs = vec![0u16; k * num_sources];
            for row in 0..k {
                for col in 0..num_sources {
                    // Mix 0, 1, and general GF(2^16) coefficients across sources and outputs.
                    active_coeffs[row * num_sources + col] = match (row + col) % 7 {
                        0 => 0,
                        1 => 1,
                        _ => (((row + 3) * 4099 + (col + 1) * 257) & 0xffff).max(2) as u16,
                    };
                }
            }

            let expected = reference_gf16_mul_add(slice_size, &src_vecs, &active_coeffs, k);
            let shared = SharedFiles::Paths(src_paths);
            let reporter = SilentReporter::new();

            let mut kernels = vec![KernelKind::BitSliced(BitSliceIsa::detect())];
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
                    kernels.push(KernelKind::Shuffle2xAvx2);
                }
                if is_gfni_avx512_supported() {
                    kernels.push(KernelKind::GfniAvx512);
                }
            }

            for kernel in kernels {
                for &threads in &[1usize, 4usize] {
                    for &batch_cap in &[1usize, 8usize, kernel.max_batch_cap().min(32)] {
                        let actual = reconstruct_single_pass(
                            kernel,
                            slice_size,
                            k,
                            batch_cap,
                            threads,
                            &active_sources,
                            &active_coeffs,
                            &shared,
                            &reporter,
                        )
                        .expect("reconstruct_single_pass");
                        assert_eq!(
                            actual, expected,
                            "kernel parity mismatch for {kernel:?} slice_size={slice_size} threads={threads} batch_cap={batch_cap}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn multipass_stripe_sizing_respects_tight_memory_budget() {
        let kernel = KernelKind::BitSliced(BitSliceIsa::detect());
        for &budget in &[64 * 1024usize, 512 * 1024usize, 4 * 1024 * 1024usize] {
            let k = 12usize;
            let slice_size = 1024 * 1024usize;
            let batch_cap = choose_multipass_batch_cap(kernel, k, budget);
            let stripe_len =
                choose_stripe_len(slice_size, k, batch_cap, budget, kernel.tile_align());
            assert!(batch_cap >= 1);
            assert!(stripe_len >= 2 && stripe_len <= slice_size);
            assert_eq!(stripe_len % 2, 0);
            let slots = k + batch_cap + 1;
            assert!(
                slots * stripe_len <= budget.max(slots * 2),
                "stripe footprint {} exceeded budget {} (k={}, batch_cap={}, stripe_len={})",
                slots * stripe_len,
                budget,
                k,
                batch_cap,
                stripe_len
            );
        }
    }

    #[test]
    fn worker_ranges_cover_even_boundaries_without_gaps() {
        for &stripe_len in &[128usize, 4098usize, 100_000usize] {
            for &tile_align in &[128usize, 256usize] {
                let ranges = split_stripe_for_workers(stripe_len, 8, tile_align);
                assert!(!ranges.is_empty());
                assert_eq!(ranges.first().unwrap().0, 0);
                assert_eq!(ranges.last().unwrap().1, stripe_len);
                for w in ranges.windows(2) {
                    assert_eq!(w[0].1, w[1].0);
                    assert_eq!(w[0].1 % 2, 0);
                }
            }
        }
    }

    #[test]
    fn unique_temp_file_does_not_overwrite_or_follow_existing_par2_tmp() {
        let temp = TempDir::new().expect("temp dir");
        let target = temp.path().join("data.bin");
        fs::write(&target, b"target").expect("write target");

        let legacy_tmp = temp.path().join("data.bin.par2_tmp");
        let external = temp.path().join("external.bin");
        fs::write(&external, b"do not overwrite").expect("write external");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&external, &legacy_tmp).expect("symlink legacy_tmp");
        #[cfg(not(unix))]
        fs::write(&legacy_tmp, b"keep me").expect("write legacy_tmp");

        {
            let (tmp_path, mut tmp_file, guard) =
                create_unique_temp_file(&target).expect("create_unique_temp_file");
            assert_ne!(tmp_path, legacy_tmp);
            tmp_file.write_all(b"repaired").expect("write temp");
            drop(tmp_file);
            assert!(tmp_path.exists());
            drop(guard);
            assert!(!tmp_path.exists(), "guard must clean up created temp file");
        }

        // Dropping or failing must never touch pre-existing `.par2_tmp` entries or symlink targets.
        assert!(fs::symlink_metadata(&legacy_tmp).is_ok());
        assert_eq!(
            fs::read(&external).expect("read external"),
            b"do not overwrite"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hardlinked_file_falls_back_from_in_place_open() {
        let temp = TempDir::new().expect("temp dir");
        let target = temp.path().join("primary.bin");
        let backup = temp.path().join("backup_hardlink.bin");
        fs::write(&target, b"shared inode bytes").expect("write target");
        fs::hard_link(&target, &backup).expect("create hard link");

        assert!(
            try_open_in_place(&target)
                .expect("try_open_in_place")
                .is_none(),
            "hardlinked target must not open in place"
        );

        fs::remove_file(&backup).expect("unlink backup");
        assert!(
            try_open_in_place(&target)
                .expect("try_open_in_place after unlink")
                .is_some(),
            "single-link target should allow in-place open"
        );
    }

    #[test]
    fn streamed_ifsc_verification_matches_full_and_partial_slices() {
        use crate::domain::{BlockCount, FileId, FileSize, GlobalSliceIndex};

        let temp = TempDir::new().expect("temp dir");
        let file_path = temp.path().join("streamed.bin");
        let slice_size = 4096usize;
        let partial_len = 1337usize;
        let mut s0 = vec![0u8; slice_size];
        let mut s1 = vec![0u8; partial_len];
        for (i, b) in s0.iter_mut().enumerate() {
            *b = ((i * 17 + 3) & 0xff) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = ((i * 29 + 11) & 0xff) as u8;
        }
        let mut disk_bytes = s0.clone();
        disk_bytes.extend_from_slice(&s1);
        fs::write(&file_path, &disk_bytes).expect("write streamed");

        let c0 = compute_block_checksums(&s0);
        let c1 = compute_block_checksums_padded(&s1, slice_size);
        let file_id = FileId::new([9u8; 16]);
        let set_id = crate::domain::RecoverySetId::new([7u8; 16]);
        let file_info = FileInfo {
            file_id,
            file_name: "streamed.bin".to_string(),
            file_length: FileSize::new(disk_bytes.len() as u64),
            md5_hash: Md5Hash::new([0u8; 16]),
            md5_16k: Md5Hash::new([0u8; 16]),
            slice_count: BlockCount::new(2),
            global_slice_offset: GlobalSliceIndex::new(0),
        };
        let mut file_slice_checksums = HashMap::default();
        file_slice_checksums.insert(
            file_id,
            crate::packets::InputFileSliceChecksumPacket {
                length: 0,
                md5: Md5Hash::new([0u8; 16]),
                set_id,
                file_id,
                slice_checksums: vec![c0, c1],
            },
        );
        let recovery_set = RecoverySetInfo {
            set_id,
            slice_size: crate::domain::BlockSize::new(slice_size as u64),
            files: vec![file_info.clone()],
            recovery_slices_metadata: Vec::new(),
            file_slice_checksums,
        };

        // Tiny chunk cap forces multiple streaming chunks across both full and partial slices.
        verify_file_ifsc_slices(&file_path, &file_info, &[0, 1], &recovery_set, 512)
            .expect("streamed IFSC should match both full and zero-padded partial slices");

        // Corrupt a byte inside the partial slice and ensure verification catches it.
        disk_bytes[slice_size + 500] ^= 0xff;
        fs::write(&file_path, &disk_bytes).expect("corrupt streamed");
        assert!(
            verify_file_ifsc_slices(&file_path, &file_info, &[0, 1], &recovery_set, 512).is_err()
        );
    }

    #[test]
    fn output_file_cache_bounds_open_handles_below_target_count() {
        let temp = TempDir::new().expect("temp dir");
        let cache = OutputFileCache::new(2);
        let mut paths = Vec::new();
        for i in 0..8 {
            let p = temp.path().join(format!("out_{i}.tmp"));
            fs::write(&p, [0u8; 16]).expect("seed");
            paths.push(p);
        }

        for (i, p) in paths.iter().enumerate() {
            let handle = cache.get_or_open(i, p).expect("open via cache");
            let payload = [(i as u8) + 1; 4];
            #[cfg(unix)]
            write_all_at_file(&handle, 4, &payload).expect("write");
            #[cfg(not(unix))]
            write_all_at_file(&handle, 4, &payload).expect("write");
            assert!(cache.cached_len() <= 2);
        }

        // Concurrent multi-thread pressure with cap smaller than active writers/files.
        run_in_pool(6, || {
            (0..64usize).into_par_iter().for_each(|step| {
                let idx = step % paths.len();
                let handle = cache
                    .get_or_open(idx, &paths[idx])
                    .expect("concurrent open via cache");
                assert!(cache.cached_len() <= 2);
                let payload = [(idx as u8) + 10; 4];
                write_all_at_file(&handle, 8, &payload).expect("concurrent write");
            });
        });

        cache.clear();
        assert_eq!(cache.cached_len(), 0);

        for (i, p) in paths.iter().enumerate() {
            let content = fs::read(p).expect("read back");
            assert_eq!(&content[4..8], &[(i as u8) + 1; 4]);
            assert_eq!(&content[8..12], &[(i as u8) + 10; 4]);
        }
    }

    #[test]
    fn verify_file_full_md5_streams_with_tight_chunk_budget() {
        use crate::checksum::compute_md5;
        use crate::domain::{BlockCount, FileId, FileSize, GlobalSliceIndex};

        let temp = TempDir::new().expect("temp dir");
        let path = temp.path().join("full.bin");
        let mut data = vec![0u8; 300_000];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ 0x5A) & 0xff) as u8;
        }
        fs::write(&path, &data).expect("write");

        let file_info = FileInfo {
            file_id: FileId::new([1u8; 16]),
            file_name: "full.bin".to_string(),
            file_length: FileSize::new(data.len() as u64),
            md5_hash: compute_md5(&data),
            md5_16k: Md5Hash::new([0u8; 16]),
            slice_count: BlockCount::new(5),
            global_slice_offset: GlobalSliceIndex::new(0),
        };

        let (chunk_cap, verify_threads) = compute_verify_budget_params(256 * 1024, 16, 65_536);
        assert!(chunk_cap.saturating_mul(verify_threads) <= 256 * 1024);

        // Streamed full-file MD5 works cleanly even with tiny 4 KiB chunks.
        verify_file_full_md5(&path, &file_info, 4096).expect("bounded full md5 should pass");

        data[250_000] ^= 0xff;
        fs::write(&path, &data).expect("corrupt");
        assert!(verify_file_full_md5(&path, &file_info, 4096).is_err());
    }

    #[test]
    fn run_in_pool_one_forces_single_rayon_worker_thread() {
        let workers = run_in_pool(1, || {
            let mut tids: Vec<std::thread::ThreadId> = (0..32)
                .into_par_iter()
                .map(|_| std::thread::current().id())
                .collect();
            tids.sort_by_key(|id| format!("{id:?}"));
            tids.dedup();
            tids.len()
        });
        assert_eq!(workers, 1);
    }
}
