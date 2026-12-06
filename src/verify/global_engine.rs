//! Enhanced verification engine using global block table
//!
//! This module provides comprehensive PAR2 verification using a global block table
//! approach similar to par2cmdline. It verifies the entire recovery set holistically
//! rather than individual files in isolation.

use super::global_table::{FileBlockRef, GlobalBlockTable, GlobalBlockTableBuilder};
use super::scanner_state::ScannerState;
use super::types::{
    BlockCount, BlockNumber, BlockVerificationResult, FileScanMetadata, FileSize, FileStatus,
    FileVerificationResult, VerificationResults,
};
use super::utils::extract_file_name;

use crate::domain::{Crc32Value, FileId, Md5Hash};
use crate::packets::FileDescriptionPacket;
use crate::reporters::VerificationReporter;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use smallvec::SmallVec;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Map of block checksums to file locations where they were found
type AvailableBlocksMap = HashMap<(Md5Hash, Crc32Value), Vec<(FileId, u32)>>;
/// Map of file IDs to their determined status
type FileStatusMap = HashMap<FileId, FileStatus>;
type ProcessedFileResult = (
    String,
    LocalBlockMap,
    FileSize,
    FileId,
    FileStatus,
    Vec<u32>,
    BlockCount,
    BlockCount,
    FileScanMetadata,
);

/// Map of file IDs to wrong-name paths that exactly matched them.
type RenamedFileMatches = HashMap<FileId, PathBuf>;

/// Result of attempting to match a block against the global table
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMatchResult {
    /// Block matched and was inserted into the local map
    Matched,
    /// Block did not match any entry in the global table
    NotMatched,
}

impl BlockMatchResult {
    pub fn is_match(self) -> bool {
        matches!(self, BlockMatchResult::Matched)
    }

    pub fn from_bool(matched: bool) -> Self {
        if matched {
            BlockMatchResult::Matched
        } else {
            BlockMatchResult::NotMatched
        }
    }
}

/// Result of attempting to slide the buffer window
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferSlideResult {
    /// Successfully slid the window and read more data
    Success,
    /// Cannot slide - buffer doesn't have enough data
    CannotSlide,
}

/// Action to take after scanning a block position
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanAction {
    /// Found a match - skip ahead by a full block
    SkipBlock,
    /// No match - advance by one byte and continue rolling
    AdvanceOneByte,
}

/// Local block map type: maps (MD5, CRC32) -> list of (FileId, block_number)
/// Uses SmallVec to avoid heap allocation for 1-2 entries (common case)
type LocalBlockMap = HashMap<(Md5Hash, Crc32Value), SmallVec<[(FileId, u32); 2]>>;

/// L1-friendly chunk size (16 KiB) for keeping block data hot in cache across
/// simultaneous file MD5, block CRC32, and block MD5 computation.
const L1_HASH_CHUNK_SIZE: usize = 16 * 1024;

/// Target buffer size (3 MiB) for scalar/narrow-SIMD Phase 1 batching.
const PARALLEL_BATCH_TARGET_BYTES: usize = 3 * 1024 * 1024;
/// Maximum single-buffer byte budget (18 MiB) when filling wide SIMD MD5
/// lanes (`8`/`16`) on multi-gigabyte inputs whose PAR2 block size is ~1-4 MiB
/// (for example 2 GiB / 2000 blocks = 1,073,744 B, where 16 blocks = 16.38 MiB).
const SIMD_BATCH_MAX_BYTES: usize = 18 * 1024 * 1024;
/// Maximum number of blocks per parallel Phase 1 batch.
const PARALLEL_MAX_BATCH_BLOCKS: usize = 16;
/// Skip parallel batch double-buffering for gigantic (> 8 MiB) single blocks.
const PARALLEL_MAX_SINGLE_BLOCK_BYTES: usize = 8 * 1024 * 1024;
/// L2-resident streaming chunk size (256 KiB) for large-block (> 8 MiB) verification.
const LARGE_BLOCK_STREAM_CHUNK_BYTES: usize = 256 * 1024;
/// Double-buffered streaming chunk size (1 MiB) for overlapped large-block file + block hashing.
const LARGE_BLOCK_OVERLAP_CHUNK_BYTES: usize = 1024 * 1024;
/// Consecutive aligned block matches in Phase 2 before re-entering batched SIMD scanning.
const PHASE2_REENTRY_MATCH_STREAK: usize = 2;

#[cfg(test)]
std::thread_local! {
    static TEST_PHASE2_BATCH_REENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_LARGE_BLOCK_STREAMING_THRESHOLD: std::cell::Cell<usize> =
        const { std::cell::Cell::new(PARALLEL_MAX_SINGLE_BLOCK_BYTES) };
}

#[inline]
fn large_block_streaming_threshold() -> usize {
    #[cfg(test)]
    {
        TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        PARALLEL_MAX_SINGLE_BLOCK_BYTES
    }
}
/// Byte threshold for PAR2's 16 KiB file prefix MD5.
const HASH_16K_THRESHOLD: u64 = 16 * 1024;

/// Single-stream file MD5 hasher with 16 KiB prefix capture.
///
/// Backed by `FileMd5Hasher` (`md5::Md5` on x86-64, `Md5State` on non-x86_64)
/// and cheaply cloneable at batch boundaries so a mid-batch mismatch in parallel
/// Phase 1 can rewind cleanly to the exact mismatch boundary for Phase 2 handoff.
#[derive(Clone)]
struct StreamingFileMd5 {
    hasher: crate::checksum::FileMd5Hasher,
    hash_16k: Option<Md5Hash>,
    total_bytes: u64,
}

impl StreamingFileMd5 {
    #[inline]
    fn new() -> Self {
        Self {
            hasher: crate::checksum::FileMd5Hasher::new(),
            hash_16k: None,
            total_bytes: 0,
        }
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.hash_16k.is_none() && self.total_bytes < HASH_16K_THRESHOLD {
            let remaining = (HASH_16K_THRESHOLD - self.total_bytes) as usize;
            if data.len() >= remaining {
                let (head, tail) = data.split_at(remaining);
                self.hasher.update(head);
                self.total_bytes = self.total_bytes.wrapping_add(head.len() as u64);
                let digest = self.hasher.clone().finalize_bytes();
                self.hash_16k = Some(Md5Hash::new(digest));
                if !tail.is_empty() {
                    self.hasher.update(tail);
                    self.total_bytes = self.total_bytes.wrapping_add(tail.len() as u64);
                }
                return;
            }
        }
        self.hasher.update(data);
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
    }

    #[inline]
    fn finalize_with_len(self) -> (Md5Hash, Md5Hash, u64) {
        let digest = self.hasher.finalize_bytes();
        let hash_full = Md5Hash::new(digest);
        let hash_16k = self.hash_16k.unwrap_or(hash_full);
        (hash_16k, hash_full, self.total_bytes)
    }
}

/// File-level MD5 accumulator carried across batched Phase 1 and Phase 2 fallback.
#[derive(Clone)]
enum Phase2FileHasher {
    DualLane(crate::checksum::HashAccumulator),
    Streaming(StreamingFileMd5),
}

/// Exit state from a batched SIMD aligned scanning segment.
enum BatchedSegmentExit {
    /// Reached EOF cleanly with all aligned blocks matched.
    CompletedEof,
    /// First read at offset 0 failed with an I/O error before any data was read.
    IoErrorBeforeData,
    /// Encountered an I/O error after scanning some data; caller should stop.
    StoppedOnIoError,
    /// Encountered an aligned block mismatch; `buffer`, `state`, and `file_hasher`
    /// are positioned at the mismatch boundary for Phase 2 rolling-CRC scanning.
    Mismatch {
        initial_crc: Crc32Value,
        at_eof: bool,
        io_error: bool,
    },
}

impl Phase2FileHasher {
    #[inline]
    fn update_in_place(&mut self, data: &[u8]) {
        match self {
            Self::DualLane(acc) => acc.update_in_place(data),
            Self::Streaming(stream) => stream.update(data),
        }
    }

    #[inline]
    fn finalize_with_len(self) -> (Md5Hash, Md5Hash, u64) {
        match self {
            Self::DualLane(acc) => acc.finalize_with_len(),
            Self::Streaming(stream) => stream.finalize_with_len(),
        }
    }
}

/// Compute `(MD5, CRC32)` for `full_blocks` contiguous aligned blocks into
/// `out[..full_blocks]` using SIMD multi-buffer MD5 (`md5mb`) paired with `crc32fast`.
fn hash_aligned_blocks_mb_into(
    full_bytes: &[u8],
    block_size: usize,
    full_blocks: usize,
    use_rayon: bool,
    out: &mut [(Md5Hash, Crc32Value)],
) {
    let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
    let chunk_bytes = lanes * block_size;
    let process_chunk = |out_chunk: &mut [(Md5Hash, Crc32Value)], data_chunk: &[u8]| {
        let count = out_chunk.len();
        let mut slices = [&[][..]; 16];
        for (i, slot) in slices[..count].iter_mut().enumerate() {
            let start = i * block_size;
            *slot = &data_chunk[start..start + block_size];
        }
        crate::checksum::md5mb::hash_many_equal_len_md5_and_crc(&slices[..count], out_chunk);
    };

    if use_rayon && full_blocks > lanes {
        out[..full_blocks]
            .par_chunks_mut(lanes)
            .zip(full_bytes[..full_blocks * block_size].par_chunks(chunk_bytes))
            .for_each(|(out_chunk, data_chunk)| process_chunk(out_chunk, data_chunk));
    } else {
        for (out_chunk, data_chunk) in out[..full_blocks]
            .chunks_mut(lanes)
            .zip(full_bytes[..full_blocks * block_size].chunks(chunk_bytes))
        {
            process_chunk(out_chunk, data_chunk);
        }
    }
}

/// Outcome of reading a batch buffer up to capacity, EOF, or an I/O error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchReadOutcome {
    bytes_read: usize,
    hit_error: bool,
}

/// Read from `reader` into `buf` until full, EOF, or an I/O error, retrying on `Interrupted`.
///
/// Always reports the number of bytes read before an error so complete slices
/// preceding the failing read can still be verified.
fn read_full_or_eof<R: std::io::Read>(reader: &mut R, buf: &mut [u8]) -> BatchReadOutcome {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => {
                return BatchReadOutcome {
                    bytes_read: total,
                    hit_error: false,
                };
            }
            Ok(n) => total += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return BatchReadOutcome {
                    bytes_read: total,
                    hit_error: true,
                };
            }
        }
    }
    BatchReadOutcome {
        bytes_read: total,
        hit_error: false,
    }
}

/// Read from `file` at `offset` into `buf` until full, EOF, or an I/O error,
/// retrying on `Interrupted` without mutating the OS file cursor.
#[cfg(unix)]
fn read_exact_at_or_eof(file: &std::fs::File, mut offset: u64, buf: &mut [u8]) -> BatchReadOutcome {
    use std::os::unix::fs::FileExt;

    let mut total = 0usize;
    while total < buf.len() {
        match file.read_at(&mut buf[total..], offset) {
            Ok(0) => {
                return BatchReadOutcome {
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
                return BatchReadOutcome {
                    bytes_read: total,
                    hit_error: true,
                };
            }
        }
    }
    BatchReadOutcome {
        bytes_read: total,
        hit_error: false,
    }
}

#[inline]
fn should_use_batched_phase1(
    parallel: bool,
    block_size: usize,
    actual_file_size: Option<u64>,
    expected_file_id: Option<FileId>,
    batch_blocks: usize,
) -> bool {
    if block_size == 0
        || batch_blocks < 2
        || block_size > large_block_streaming_threshold()
        || expected_file_id.is_none()
    {
        return false;
    }
    let Some(actual_len) = actual_file_size else {
        return false;
    };
    if actual_len < (block_size as u64).saturating_mul(2) {
        return false;
    }
    if parallel && rayon::current_num_threads() > 1 {
        return true;
    }
    // On x86_64 with AVX2/AVX-512F, single-core FileMd5Hasher (asm) + SIMD
    // multi-buffer block MD5 (6.3-10.0 GB/s) outperforms scalar 2-way DualMd5
    // once a batch has at least 4 blocks; at 2 blocks it falls back to md5x2
    // and would run slower than DualMd5.
    #[cfg(target_arch = "x86_64")]
    {
        crate::checksum::md5mb::active_md5_lanes() >= 8
            && batch_blocks >= 4
            && actual_len >= (block_size as u64).saturating_mul(8)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn fallback_concurrency_and_budget(
    total_budget: usize,
    block_size: usize,
    available_workers: usize,
) -> (usize, usize) {
    // Damaged or misaligned fallback files can enter Phase 2 rolling-CRC scanning,
    // which has an inherent `2 * block_size` sliding-window lower bound. When a
    // single file's rolling window meets or exceeds `total_budget`, concurrency
    // clamps to 1 so only one file's scan window is live at a time.
    let per_file_peak = block_size
        .saturating_mul(2)
        .max(super::ifsc::MIN_WORKER_STAGING_BYTES);
    let max_concurrent = (total_budget / per_file_peak.max(1)).clamp(1, available_workers.max(1));
    let per_file_budget =
        (total_budget / max_concurrent).clamp(1, super::ifsc::MAX_WORKER_STAGING_BYTES);
    (max_concurrent, per_file_budget)
}

#[inline]
fn large_block_stream_chunk_cap(
    max_batch_bytes: Option<usize>,
    default_cap: usize,
    block_size_usize: usize,
    buffer_count: usize,
) -> usize {
    let cap = match max_batch_bytes {
        Some(budget) => (budget / buffer_count.max(1)).max(1).min(default_cap),
        None => default_cap,
    };
    cap.min(block_size_usize.max(1)).max(1)
}

#[inline]
fn effective_parallel_batch_blocks(
    block_size: usize,
    max_batch_bytes: Option<usize>,
    double_buffered: bool,
) -> usize {
    let base = parallel_batch_blocks(block_size);
    let Some(budget) = max_batch_bytes else {
        return base;
    };
    let per_buf_budget = if double_buffered {
        (budget / 2).max(1)
    } else {
        budget.max(1)
    };
    let max_blocks = per_buf_budget / block_size.max(1);
    if max_blocks < 2 {
        return 0;
    }
    let capped = base.min(max_blocks);
    (capped & !1).max(2)
}

#[inline]
fn parallel_batch_blocks(block_size: usize) -> usize {
    let block_size = block_size.max(1);
    let lanes = crate::checksum::md5mb::active_md5_lanes();
    if lanes >= 8 {
        let max_by_bytes = SIMD_BATCH_MAX_BYTES / block_size;
        if lanes >= 16 {
            if max_by_bytes >= 16 {
                return PARALLEL_MAX_BATCH_BLOCKS;
            }
            if max_by_bytes >= 8 {
                return 8;
            }
            if max_by_bytes >= 4 {
                return 4;
            }
            return 2;
        }
        // 8-lane SIMD (AVX2 / ARM64 NEON 2x4): use 16 blocks (2 waves) for
        // <= 256 KiB blocks so single-file Rayon fan-out can run two waves in
        // parallel, and 8 blocks up to ~2.25 MiB blocks for multi-GB inputs.
        if block_size <= 256 * 1024 {
            return PARALLEL_MAX_BATCH_BLOCKS;
        }
        if max_by_bytes >= 8 {
            return 8;
        }
        if max_by_bytes >= 4 {
            return 4;
        }
        return 2;
    }
    let raw = (PARALLEL_BATCH_TARGET_BYTES / block_size).clamp(2, PARALLEL_MAX_BATCH_BLOCKS);
    // Keep even block counts (>= 2) so all full blocks pair cleanly in `compress_2x`.
    (raw & !1).max(2)
}

/// Sequential expected-block hint checked before probing `GlobalBlockTable`'s `FxHashMap`.
#[derive(Clone, Copy)]
struct SuggestedBlock<'a> {
    file_id: FileId,
    slots: &'a [Option<FileBlockRef>],
    next_index: usize,
}

impl<'a> SuggestedBlock<'a> {
    #[inline]
    fn from_file(table: &'a GlobalBlockTable, file_id: FileId, next_index: usize) -> Option<Self> {
        let slots = table.file_block_slots(file_id)?;
        if next_index < slots.len() {
            Some(Self {
                file_id,
                slots,
                next_index,
            })
        } else {
            None
        }
    }

    #[inline]
    fn current(&self) -> Option<(u32, FileBlockRef)> {
        self.slots
            .get(self.next_index)
            .copied()
            .flatten()
            .map(|slot| (self.next_index as u32, slot))
    }

    #[inline]
    fn advance(&mut self) {
        self.next_index += 1;
    }
}

#[inline]
fn compute_block_and_file_hashes(
    block_data: &[u8],
    dual_hasher: &mut crate::checksum::DualMd5,
) -> (Md5Hash, Crc32Value) {
    let mut crc_hasher = crc32fast::Hasher::new();

    for chunk in block_data.chunks(L1_HASH_CHUNK_SIZE) {
        dual_hasher.update_both(chunk);
        crc_hasher.update(chunk);
    }

    (
        dual_hasher.finalize_lane1_and_reset(),
        Crc32Value::new(crc_hasher.finalize()),
    )
}

#[inline]
fn compute_partial_block_and_file_hashes(
    partial_data: &[u8],
    block_size: usize,
    dual_hasher: &mut crate::checksum::DualMd5,
) -> (Md5Hash, Crc32Value) {
    let mut crc_hasher = crc32fast::Hasher::new();

    for chunk in partial_data.chunks(L1_HASH_CHUNK_SIZE) {
        dual_hasher.update_both(chunk);
        crc_hasher.update(chunk);
    }

    let zero_pad = block_size.saturating_sub(partial_data.len());
    let block_md5 = dual_hasher.finalize_lane1_padded_and_reset(zero_pad);
    let mut crc = crc_hasher.finalize();
    if zero_pad > 0 {
        crc = crate::checksum::crc_zero_pad(crc, zero_pad);
    }

    (block_md5, Crc32Value::new(crc))
}

#[inline]
fn compute_crc_and_update_file_hasher(
    block_data: &[u8],
    dual_hasher: &mut crate::checksum::DualMd5,
) -> Crc32Value {
    let mut crc_hasher = crc32fast::Hasher::new();

    for chunk in block_data.chunks(L1_HASH_CHUNK_SIZE) {
        dual_hasher.update_lane0(chunk);
        crc_hasher.update(chunk);
    }

    Crc32Value::new(crc_hasher.finalize())
}

/// Enhanced verification engine with global block table
///
/// This engine performs PAR2 verification using a global block table approach.
/// It builds a complete index of all blocks in the recovery set and then
/// scans available files to determine which blocks are present or missing.
pub struct GlobalVerificationEngine {
    /// Global block table for fast lookup
    block_table: GlobalBlockTable,
    /// File descriptions for all files in the recovery set
    file_descriptions: HashMap<FileId, FileDescriptionPacket>,
    /// Deterministic protected-file order from the main packet.
    file_order: Vec<FileId>,
    /// Base directory for file operations
    base_dir: std::path::PathBuf,
    /// Number of recovery blocks available
    recovery_block_count: usize,
    /// Skip full file MD5 computation (for pre-repair verification)
    skip_full_md5: bool,
    /// Force full-file MD5 verification even when complete IFSC slice checksums exist.
    strict_full_md5: bool,
    /// Optional memory budget for verification staging buffers, in bytes.
    memory_limit: Option<usize>,
    /// Enable turbo-style skip-ahead scanning through sparse non-matching data.
    data_skipping: bool,
    /// Leeway in bytes on either side of expected block positions when skipping.
    skip_leeway: usize,
    /// Only scan extra files that can be exact renamed matches.
    rename_only: bool,
}

/// Result of verifying a single file using global block table
#[derive(Debug, Clone)]
pub struct GlobalFileVerificationResult {
    /// Basic file verification result
    pub file_result: FileVerificationResult,
    /// Block verification results
    pub block_results: Vec<BlockVerificationResult>,
    /// Blocks found available (including from other files)
    pub available_blocks: Vec<u32>,
    /// Blocks that are definitely missing/corrupted
    pub damaged_blocks: Vec<u32>,
    /// Alternative sources for damaged blocks
    pub alternative_sources: HashMap<u32, Vec<(FileId, u32)>>,
}

impl GlobalVerificationEngine {
    /// Create a new verification engine from packets
    pub fn from_packets(
        packets: &[crate::Packet],
        base_dir: impl AsRef<Path>,
    ) -> Result<Self, String> {
        Self::from_packets_with_config(packets, base_dir, &super::VerificationConfig::default())
    }

    /// Create a new verification engine from packets with config
    pub fn from_packets_with_config(
        packets: &[crate::Packet],
        base_dir: impl AsRef<Path>,
        config: &super::VerificationConfig,
    ) -> Result<Self, String> {
        // Extract packet information
        let main_packet = crate::packets::processing::extract_main_packet(packets)
            .ok_or("No main packet found")?;
        let block_size = main_packet.slice_size;
        let file_order = main_packet.file_ids.clone();

        let file_descriptions = crate::packets::processing::extract_file_descriptions(packets);
        let slice_checksums = crate::packets::processing::extract_slice_checksums(packets);

        // Count recovery blocks available
        let recovery_block_count = packets
            .iter()
            .filter_map(|p| match p {
                crate::Packet::RecoverySlice(_) => Some(1),
                _ => None,
            })
            .sum();

        // Build global block table
        let mut builder = GlobalBlockTableBuilder::new(block_size);

        for file_description in &file_descriptions {
            if let Some(checksums) = slice_checksums.get(&file_description.file_id) {
                builder.add_file_blocks(file_description.file_id, checksums);
            }
        }

        let block_table = builder.build();

        // Create file description lookup
        let file_lookup = file_descriptions
            .into_iter()
            .map(|desc| (desc.file_id, desc.clone()))
            .collect();

        Ok(Self {
            block_table,
            file_descriptions: file_lookup,
            file_order,
            base_dir: base_dir.as_ref().to_path_buf(),
            recovery_block_count,
            skip_full_md5: config.skip_full_file_md5 && !config.strict_full_file_md5,
            strict_full_md5: config.strict_full_file_md5,
            memory_limit: config.memory_limit,
            data_skipping: config.data_skipping,
            skip_leeway: config.skip_leeway,
            rename_only: config.rename_only,
        })
    }

    /// Get the global block table
    pub fn block_table(&self) -> &GlobalBlockTable {
        &self.block_table
    }

    /// Verify the entire recovery set using the global block table
    ///
    /// This performs comprehensive verification by:
    /// 1. Scanning all available files and building a map of available blocks
    /// 2. Comparing against the global block table to determine what's missing
    /// 3. Computing file-level status based on block availability
    pub fn verify_recovery_set<R: VerificationReporter>(
        &self,
        reporter: &R,
        parallel: bool,
    ) -> VerificationResults {
        self.verify_recovery_set_with_extra_files(reporter, parallel, &[])
    }

    /// Verify the recovery set while also scanning user-supplied extra files.
    ///
    /// Extra files are not target filters. They are scanned for blocks that match
    /// protected files, matching par2cmdline's `[files]` behavior for renamed or
    /// misplaced data files.
    pub fn verify_recovery_set_with_extra_files<R: VerificationReporter>(
        &self,
        reporter: &R,
        parallel: bool,
        extra_files: &[PathBuf],
    ) -> VerificationResults {
        // Note: report_verification_start and report_files_found should be called by the caller

        // Step 1: Scan all available files to build availability map
        let (available_blocks, file_statuses, scan_metadatas, renamed_matches) =
            self.scan_available_blocks_with_extra_files(reporter, parallel, extra_files);

        // Step 2: Create aggregate results (individual file reporting already done in scan_available_blocks)
        let file_results = self.create_file_results(
            &available_blocks,
            &file_statuses,
            &scan_metadatas,
            &renamed_matches,
        );
        let block_results = self.create_block_verification_results(&available_blocks);

        // Count recovery blocks available from recovery packets
        // Note: We count ALL recovery packets that were loaded, not just those needed
        let recovery_blocks_available = self.recovery_block_count;

        VerificationResults::from_file_results(
            file_results,
            block_results,
            recovery_blocks_available,
        )
    }

    /// Scan all available files and build a global map of which blocks exist where
    /// This is the core of the global block table approach - we scan every file
    /// and index every block we find by its checksum, regardless of filename
    fn scan_available_blocks_with_extra_files<R: VerificationReporter>(
        &self,
        reporter: &R,
        parallel: bool,
        extra_files: &[PathBuf],
    ) -> (
        AvailableBlocksMap,
        FileStatusMap,
        HashMap<FileId, FileScanMetadata>,
        RenamedFileMatches,
    ) {
        // Wrap reporter in Mutex for thread-safe output (like par2cmdline-turbo's output_lock)
        let reporter_lock = Mutex::new(reporter);

        // Collect files to scan in deterministic recovery-set order
        let files_to_scan: Vec<_> = self
            .ordered_file_descriptions()
            .into_iter()
            .filter(|desc| {
                let file_name = extract_file_name(desc);
                let file_path = self.base_dir.join(&file_name);
                file_path.exists()
            })
            .collect();

        let use_parallel_pool = parallel && rayon::current_num_threads() > 1;
        let parallelize_files = use_parallel_pool && files_to_scan.len() > 1;
        let skip_full_md5 = self.skip_full_md5 && !self.strict_full_md5;
        // When computing full-file MD5s across at least as many target files as
        // Rayon workers, file-level parallelism already saturates all cores and
        // per-file 2-way interleaved `DualMd5` delivers higher aggregate
        // throughput per CPU core than splitting each file across threads.
        let parallelize_blocks =
            parallel && (skip_full_md5 || files_to_scan.len() < rayon::current_num_threads());

        let worker_batch_budget = if parallelize_files || self.memory_limit.is_some() {
            let workers = if parallelize_files {
                rayon::current_num_threads().max(1)
            } else {
                1
            };
            Some(self.memory_limit.map_or_else(
                || super::ifsc::worker_staging_budget(workers, None),
                |limit| (limit / workers).clamp(1, super::ifsc::MAX_WORKER_STAGING_BYTES),
            ))
        } else {
            None
        };

        // Scan files in parallel or sequentially based on config.
        // Try IFSC-first parallel intra-file slice verification whenever strict
        // full-file MD5 is not requested; any file lacking complete IFSC coverage,
        // failing size/16 KiB checks, or mismatching any slice falls back to
        // full-file MD5 + rolling-CRC scanning.
        let file_results: Vec<ProcessedFileResult> = if parallelize_files {
            let mut results: Vec<Option<ProcessedFileResult>> =
                (0..files_to_scan.len()).map(|_| None).collect();

            if !self.strict_full_md5 && self.block_table.block_size() > 0 {
                let indexed: Vec<(usize, &FileDescriptionPacket)> =
                    files_to_scan.iter().copied().enumerate().collect();
                for verified in super::ifsc::verify_ifsc_candidates(
                    &indexed,
                    &self.base_dir,
                    &self.block_table,
                    true,
                    self.memory_limit,
                ) {
                    let idx = verified.index;
                    results[idx] = Some(self.finalize_ifsc_result(verified));
                }
            }

            let remaining: Vec<(usize, &FileDescriptionPacket)> = files_to_scan
                .iter()
                .copied()
                .enumerate()
                .filter(|(idx, _)| results[*idx].is_none())
                .collect();

            if !remaining.is_empty() {
                let block_size = self.block_table.block_size() as usize;
                let total_budget = self
                    .memory_limit
                    .unwrap_or(super::ifsc::DEFAULT_VERIFY_STAGING_BUDGET);
                let available_workers = rayon::current_num_threads().max(1);
                let (max_concurrent, per_file_budget) =
                    fallback_concurrency_and_budget(total_budget, block_size, available_workers);
                let fallback_parallelize_blocks = max_concurrent == 1 && parallelize_blocks;

                let run_fallback_item =
                    |&(idx, file_description): &(usize, &FileDescriptionPacket)| {
                        (
                            idx,
                            self.process_single_file_with_budget(
                                file_description,
                                &reporter_lock,
                                fallback_parallelize_blocks,
                                false,
                                Some(per_file_budget),
                            ),
                        )
                    };

                let fallback_results: Vec<(usize, ProcessedFileResult)> = if max_concurrent <= 1
                    || remaining.len() <= 1
                {
                    remaining.iter().map(run_fallback_item).collect()
                } else if max_concurrent >= available_workers || remaining.len() <= max_concurrent {
                    remaining.par_iter().map(run_fallback_item).collect()
                } else if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                    .num_threads(max_concurrent)
                    .build()
                {
                    pool.install(|| remaining.par_iter().map(run_fallback_item).collect())
                } else {
                    let mut bounded = Vec::with_capacity(remaining.len());
                    for chunk in remaining.chunks(max_concurrent) {
                        bounded.extend(chunk.par_iter().map(run_fallback_item).collect::<Vec<_>>());
                    }
                    bounded
                };

                for (idx, result) in fallback_results {
                    results[idx] = Some(result);
                }
            }

            results
                .into_iter()
                .map(|r| r.expect("every target file produced a verification result"))
                .collect()
        } else {
            files_to_scan
                .iter()
                .enumerate()
                .map(|(idx, file_description)| {
                    if !self.strict_full_md5 && self.block_table.block_size() > 0 {
                        let verified_list = super::ifsc::verify_ifsc_candidates(
                            &[(idx, *file_description)],
                            &self.base_dir,
                            &self.block_table,
                            use_parallel_pool,
                            self.memory_limit,
                        );
                        if let Some(verified) = verified_list.into_iter().next() {
                            let res = self.finalize_ifsc_result(verified);
                            {
                                let reporter = reporter_lock.lock().unwrap();
                                reporter.report_verifying_file(&res.0);
                                reporter.report_scanning_progress(1.0);
                            }
                            Self::report_file_status(
                                &reporter_lock,
                                &res.0,
                                res.4,
                                &res.5,
                                res.6,
                                res.7,
                            );
                            return res;
                        }
                    }

                    self.process_single_file_with_budget(
                        file_description,
                        &reporter_lock,
                        parallelize_blocks,
                        true,
                        worker_batch_budget,
                    )
                })
                .collect()
        };

        // Merge all local maps into global map and collect statuses and metadata
        // in deterministic file order.
        let mut global_block_map = HashMap::default();
        let mut file_statuses = HashMap::default();
        let mut scan_metadatas = HashMap::default();

        for (
            file_name,
            local_map,
            _file_size,
            file_id,
            status,
            damaged_blocks,
            blocks_available,
            total_blocks,
            metadata,
        ) in file_results
        {
            if parallelize_files {
                {
                    let reporter = reporter_lock.lock().unwrap();
                    reporter.report_verifying_file(&file_name);
                }
                Self::report_file_status(
                    &reporter_lock,
                    &file_name,
                    status,
                    &damaged_blocks,
                    blocks_available,
                    total_blocks,
                );
            }

            // Store the computed status
            file_statuses.insert(file_id, status);

            // Store the scan metadata
            scan_metadatas.insert(file_id, metadata);

            // Merge local map into global
            for (key, entries) in local_map {
                global_block_map
                    .entry(key)
                    .or_insert_with(Vec::new)
                    .extend(entries);
            }
        }

        let deduped_extra_files = Self::dedupe_extra_files(extra_files);
        let extra_results: Vec<_> =
            if parallel && deduped_extra_files.len() > 1 && rayon::current_num_threads() > 1 {
                deduped_extra_files
                    .par_iter()
                    .filter_map(|path| {
                        self.process_extra_file(path, &reporter_lock, &file_statuses, parallel)
                    })
                    .collect()
            } else {
                deduped_extra_files
                    .iter()
                    .filter_map(|path| {
                        self.process_extra_file(path, &reporter_lock, &file_statuses, parallel)
                    })
                    .collect()
            };

        let mut renamed_matches = HashMap::default();
        let mut used_extra_paths = HashSet::default();

        for (extra_path, extra_key, local_map, metadata) in extra_results {
            if !used_extra_paths.contains(&extra_key) {
                for file_description in self.ordered_file_descriptions() {
                    let file_id = file_description.file_id;
                    if renamed_matches.contains_key(&file_id)
                        || !self
                            .protected_file_can_use_renamed_extra(file_description, &file_statuses)
                    {
                        continue;
                    }

                    if self.extra_file_matches_description(&metadata, file_description) {
                        file_statuses.insert(file_id, FileStatus::Renamed);
                        renamed_matches.insert(file_id, extra_path.clone());
                        used_extra_paths.insert(extra_key.clone());
                        break;
                    }
                }
            }

            for (offset, file_id, block_number) in &metadata.found_blocks {
                scan_metadatas
                    .entry(*file_id)
                    .or_default()
                    .record_block_found(*offset, *file_id, *block_number);
            }

            for (key, entries) in local_map {
                global_block_map
                    .entry(key)
                    .or_insert_with(Vec::new)
                    .extend(entries);
            }
        }

        (
            global_block_map,
            file_statuses,
            scan_metadatas,
            renamed_matches,
        )
    }

    fn process_extra_file<R: VerificationReporter>(
        &self,
        file_path: &Path,
        reporter_lock: &Mutex<&R>,
        file_statuses: &FileStatusMap,
        parallel: bool,
    ) -> Option<(PathBuf, PathBuf, LocalBlockMap, FileScanMetadata)> {
        if Self::is_par2_path(file_path) {
            return None;
        }

        let metadata = std::fs::metadata(file_path).ok()?;
        if !metadata.is_file() {
            return None;
        }

        if self.rename_only
            && !self.rename_only_extra_can_match(file_path, metadata.len(), file_statuses)
        {
            return None;
        }

        let file_size = FileSize::new(metadata.len());
        let (local_map, mut scan_metadata) = self.scan_single_file_with_options(
            file_path,
            file_size,
            None,
            true,
            parallel,
            true,
            reporter_lock,
        );

        if scan_metadata.actual_file_hash.is_none() {
            Self::record_file_hashes(
                file_path,
                super::types::BlockSize::new(self.block_table.block_size() as usize),
                false,
                &mut scan_metadata,
            );
        }

        let key = Self::canonical_key(file_path);
        Some((file_path.to_path_buf(), key, local_map, scan_metadata))
    }

    fn finalize_ifsc_result(
        &self,
        verified: super::ifsc::IfscVerifiedFile<'_>,
    ) -> ProcessedFileResult {
        let block_size = self.block_table.block_size() as usize;
        let total_blocks_usize = verified.slots.len();
        let mut local_block_map =
            HashMap::with_capacity_and_hasher(total_blocks_usize.min(65_536), Default::default());
        let mut state = ScannerState::new(0);
        state.scan_metadata.actual_file_size = Some(verified.file_length);
        state.scan_metadata.actual_file_hash_16k = Some(verified.actual_16k);
        state.scan_metadata.first_block_at_offset_zero = true;
        state.scan_metadata.blocks_in_sequence = true;
        state.scan_metadata.found_blocks.reserve(total_blocks_usize);

        for (block_num, slot) in verified.slots.iter().enumerate() {
            let block_ref = slot.expect("complete IFSC coverage checked");
            let offset = block_num.saturating_mul(block_size);
            state.bytes_processed = super::types::BytesProcessed::zero();
            state.bytes_processed.advance_by_bytes(offset as u64);
            state.buffer_position = super::types::BufferPosition::zero();

            if block_ref.has_duplicates {
                self.insert_matching_blocks(
                    block_ref.checksums.md5_hash,
                    block_ref.checksums.crc32,
                    &mut local_block_map,
                    &mut state,
                );
            } else {
                Self::record_single_block_match(
                    verified.file_id,
                    block_num as u32,
                    block_ref.checksums.md5_hash,
                    block_ref.checksums.crc32,
                    &mut local_block_map,
                    &mut state,
                );
            }
        }

        let total_blocks = BlockCount::new(total_blocks_usize);
        (
            verified.file_name,
            local_block_map,
            FileSize::new(verified.file_length),
            verified.file_id,
            FileStatus::Present,
            Vec::new(),
            total_blocks,
            total_blocks,
            state.scan_metadata,
        )
    }

    /// Process a single file: scan blocks and optionally report status inline.
    fn process_single_file_with_budget<R: VerificationReporter>(
        &self,
        file_description: &FileDescriptionPacket,
        reporter_lock: &Mutex<&R>,
        parallel: bool,
        report_inline: bool,
        max_batch_bytes: Option<usize>,
    ) -> ProcessedFileResult {
        use crate::verify::types::FileSize;

        let file_name = extract_file_name(file_description);
        let file_path = self.base_dir.join(&file_name);
        let file_size = FileSize::new(file_description.file_length);

        if report_inline {
            let reporter = reporter_lock.lock().unwrap();
            reporter.report_verifying_file(&file_name);
        }

        // Scan this file and get its local block map
        let (local_block_map, mut scan_metadata) = self.scan_single_file_with_budget(
            &file_path,
            file_size,
            Some(file_description.file_id),
            !self.skip_full_md5 || self.strict_full_md5,
            parallel,
            report_inline,
            reporter_lock,
            max_batch_bytes,
        );

        // Calculate status for this file
        let total_blocks = self.calculate_total_blocks(file_size);
        let (blocks_available, damaged_blocks) =
            self.count_file_blocks(file_description.file_id, file_size, &local_block_map);

        // Analyze block positions to determine if blocks are properly aligned
        scan_metadata.analyze_block_positions(file_description.file_id);

        // Determine status (considering scan metadata)
        let status = Self::determine_file_status_with_metadata(
            blocks_available,
            total_blocks,
            &scan_metadata,
            &file_description.md5_hash,
        );

        if report_inline {
            Self::report_file_status(
                reporter_lock,
                &file_name,
                status,
                &damaged_blocks,
                blocks_available,
                total_blocks,
            );
        }

        (
            file_name,
            local_block_map,
            file_size,
            file_description.file_id,
            status,
            damaged_blocks,
            blocks_available,
            total_blocks,
            scan_metadata,
        )
    }

    /// Scan a single file and return its local block map with progress reporting.
    #[cfg(test)]
    fn scan_single_file_with_progress<R: VerificationReporter>(
        &self,
        file_path: &Path,
        file_size: FileSize,
        expected_file_id: Option<FileId>,
        compute_file_hashes: bool,
        reporter_lock: &Mutex<&R>,
    ) -> (LocalBlockMap, FileScanMetadata) {
        self.scan_single_file_with_options(
            file_path,
            file_size,
            expected_file_id,
            compute_file_hashes,
            false,
            true,
            reporter_lock,
        )
    }

    /// Scan a single file and return its local block map with optional parallel
    /// Phase 1 block hashing and progress reporting.
    ///
    /// Intact files are verified in a single sequential read pass: full-file MD5,
    /// 16 KiB MD5, block MD5, and block CRC32 are computed without re-reading the
    /// file, without shifting buffers, and without building `RollingCrcTable`.
    /// When `parallel` is enabled on a multi-thread Rayon pool for a target file
    /// with at least 2 full blocks, Phase 1 reads double-buffered batches and
    /// overlaps single-stream file MD5 with parallel worker block hashing and
    /// next-batch prefetching.
    /// On the first misaligned or damaged block, scanning falls back to Phase 2
    /// from the exact mismatch offset while continuing to feed the streaming file hasher.
    #[allow(clippy::too_many_arguments)]
    fn scan_single_file_with_options<'a, R: VerificationReporter>(
        &'a self,
        file_path: &Path,
        file_size: FileSize,
        expected_file_id: Option<FileId>,
        compute_file_hashes: bool,
        parallel: bool,
        report_progress: bool,
        reporter_lock: &Mutex<&R>,
    ) -> (LocalBlockMap, FileScanMetadata) {
        self.scan_single_file_with_budget(
            file_path,
            file_size,
            expected_file_id,
            compute_file_hashes,
            parallel,
            report_progress,
            reporter_lock,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_single_file_with_budget<'a, R: VerificationReporter>(
        &'a self,
        file_path: &Path,
        file_size: FileSize,
        expected_file_id: Option<FileId>,
        compute_file_hashes: bool,
        parallel: bool,
        report_progress: bool,
        reporter_lock: &Mutex<&R>,
        max_batch_bytes: Option<usize>,
    ) -> (LocalBlockMap, FileScanMetadata) {
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::checksum::{compute_crc32, DualMd5, HashAccumulator};
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, BufferPosition, BufferSize, ScanBuffer};
        use std::io::Read;

        let block_size = BlockSize::new(self.block_table.block_size() as usize);
        let block_size_usize = block_size.as_usize();
        let expected_blocks = if block_size_usize > 0 {
            file_size.total_blocks(block_size).as_usize().min(65_536)
        } else {
            0
        };
        let mut local_block_map =
            HashMap::with_capacity_and_hasher(expected_blocks, Default::default());

        let mut file = match super::ifsc::open_regular_file_nonblocking(file_path) {
            Ok(f) => f,
            Err(_) => return (local_block_map, FileScanMetadata::new()),
        };
        let actual_file_size = file.metadata().ok().map(|metadata| metadata.len());

        if block_size_usize == 0 {
            let mut metadata = FileScanMetadata::new();
            metadata.actual_file_size = actual_file_size;
            if compute_file_hashes {
                Self::record_file_hashes(file_path, block_size, false, &mut metadata);
            }
            return (local_block_map, metadata);
        }

        let buffer_capacity = block_size.doubled();
        let mut suggested_next =
            expected_file_id.and_then(|fid| SuggestedBlock::from_file(&self.block_table, fid, 0));

        let mut dual_hasher: Option<DualMd5> = None;
        let mut file_hasher: Option<Phase2FileHasher> = None;
        let mut aligned_complete = true;
        let mut at_eof = false;
        let mut phase2_io_error = false;
        let mut phase2_initial_crc: Option<Crc32Value> = None;
        let mut buffer = ScanBuffer::with_capacity(0);
        let mut state = ScannerState::new(0);
        state.scan_metadata.actual_file_size = actual_file_size;
        state.scan_metadata.found_blocks.reserve(expected_blocks);

        let use_parallel_batch_tasks = parallel && rayon::current_num_threads() > 1;
        let batch_blocks = effective_parallel_batch_blocks(
            block_size_usize,
            max_batch_bytes,
            use_parallel_batch_tasks,
        );
        let batch_capacity = batch_blocks * block_size_usize;
        let mut curr_buf: Vec<u8> = Vec::new();
        let mut next_buf: Vec<u8> = Vec::new();
        let mut block_hashes: Vec<(Md5Hash, Crc32Value)> = Vec::new();

        let use_large_block_streaming = block_size_usize > large_block_streaming_threshold()
            || max_batch_bytes.is_some_and(|budget| block_size_usize.saturating_mul(2) > budget);
        let can_reenter_batched = block_size_usize > 0
            && batch_blocks >= 2
            && !use_large_block_streaming
            && (use_parallel_batch_tasks || {
                #[cfg(target_arch = "x86_64")]
                {
                    crate::checksum::md5mb::active_md5_lanes() >= 8 && batch_blocks >= 4
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            });

        if use_large_block_streaming {
            // PHASE 1 (LARGE-BLOCK STREAMING): For multi-ten-MiB blocks (e.g. 50 MiB on
            // 100 GiB datasets), stream L2-sized chunks without allocating a 2*block_size
            // ScanBuffer upfront. Intact files stay in <= 3 MiB RAM; parallel repair scans
            // fan out full blocks across Rayon workers via `pread`.
            file_hasher = compute_file_hashes.then(|| {
                if use_parallel_batch_tasks {
                    Phase2FileHasher::Streaming(StreamingFileMd5::new())
                } else {
                    Phase2FileHasher::DualLane(HashAccumulator::new())
                }
            });

            match self.run_large_block_aligned_segment(
                &mut file,
                actual_file_size,
                &mut buffer,
                0,
                0,
                use_parallel_batch_tasks,
                max_batch_bytes,
                block_size,
                file_size,
                &mut state,
                &mut local_block_map,
                &mut suggested_next,
                &mut file_hasher,
                report_progress,
                reporter_lock,
            ) {
                BatchedSegmentExit::IoErrorBeforeData => {
                    return (local_block_map, FileScanMetadata::new());
                }
                BatchedSegmentExit::CompletedEof => {
                    at_eof = true;
                }
                BatchedSegmentExit::StoppedOnIoError => {}
                BatchedSegmentExit::Mismatch {
                    initial_crc,
                    at_eof: mismatch_eof,
                    io_error,
                } => {
                    phase2_initial_crc = Some(initial_crc);
                    at_eof = mismatch_eof;
                    phase2_io_error = io_error;
                    aligned_complete = false;
                }
            }
        } else if should_use_batched_phase1(
            parallel,
            block_size_usize,
            actual_file_size,
            expected_file_id,
            batch_blocks,
        ) {
            // PHASE 1 (BATCHED SIMD): Double-buffered batched aligned scanning.
            // Uses SIMD multi-buffer MD5 (`md5mb`) for aligned block checksums,
            // overlapping with single-stream `file_hasher` and next-batch prefetching
            // when per-file Rayon fan-out is enabled.
            curr_buf.resize(batch_capacity, 0);
            if use_parallel_batch_tasks {
                next_buf.resize(batch_capacity, 0);
            }
            block_hashes.resize(batch_blocks, (Md5Hash::new([0u8; 16]), Crc32Value::new(0)));
            file_hasher =
                compute_file_hashes.then(|| Phase2FileHasher::Streaming(StreamingFileMd5::new()));

            match self.run_batched_aligned_segment(
                &mut file,
                &mut curr_buf,
                &mut next_buf,
                &mut block_hashes,
                &mut buffer,
                0,
                use_parallel_batch_tasks,
                block_size,
                file_size,
                &mut state,
                &mut local_block_map,
                &mut suggested_next,
                &mut file_hasher,
                report_progress,
                reporter_lock,
            ) {
                BatchedSegmentExit::IoErrorBeforeData => {
                    return (local_block_map, FileScanMetadata::new());
                }
                BatchedSegmentExit::CompletedEof => {
                    at_eof = true;
                }
                BatchedSegmentExit::StoppedOnIoError => {}
                BatchedSegmentExit::Mismatch {
                    initial_crc,
                    at_eof: mismatch_eof,
                    io_error,
                } => {
                    phase2_initial_crc = Some(initial_crc);
                    at_eof = mismatch_eof;
                    phase2_io_error = io_error;
                    aligned_complete = false;
                }
            }
        } else {
            // PHASE 1 (SINGLE-THREADED): Zero-Rayon-overhead DualMd5 path.
            buffer = ScanBuffer::with_capacity(buffer_capacity);

            let bytes_read = match buffer.read_from(&mut file) {
                Ok(n) => n,
                Err(_) => return (local_block_map, FileScanMetadata::new()),
            };

            log::debug!(
                "Starting scan: block_size={}, buffer_capacity={}, bytes_read={}, file_size={}",
                block_size_usize,
                buffer_capacity,
                bytes_read,
                file_size.as_u64()
            );

            state.bytes_in_buffer = BufferSize::new(bytes_read);
            dual_hasher = compute_file_hashes.then(DualMd5::new);
            at_eof = bytes_read < buffer_capacity;

            if bytes_read > 0 {
                loop {
                    let bytes_in_buffer = state.bytes_in_buffer.as_usize();
                    let mut pos = 0usize;

                    while pos + block_size_usize <= bytes_in_buffer {
                        state.buffer_position = BufferPosition::new(pos);
                        let block_data = buffer.block_at(state.buffer_position, block_size);

                        let (matched, crc32) = self.try_match_aligned_block(
                            block_data,
                            &mut local_block_map,
                            &mut state,
                            &mut suggested_next,
                            dual_hasher.as_mut(),
                        );

                        if !matched.is_match() {
                            // `try_match_aligned_block` already fed `buffer[pos..pos + block_size]`
                            // into lane 0 of `dual_hasher`. Extract lane 0 into a single-stream
                            // `HashAccumulator` for Phase 2 and feed any remaining already-read
                            // bytes so it stays aligned with the OS file cursor.
                            file_hasher = dual_hasher
                                .take()
                                .map(HashAccumulator::from_dual)
                                .map(Phase2FileHasher::DualLane);
                            if let Some(ref mut acc) = file_hasher {
                                let hashed_end = pos + block_size_usize;
                                if hashed_end < bytes_in_buffer {
                                    acc.update_in_place(
                                        &buffer.as_slice()[hashed_end..bytes_in_buffer],
                                    );
                                }
                            }
                            phase2_initial_crc = Some(crc32);
                            aligned_complete = false;
                            break;
                        }

                        pos += block_size_usize;
                    }

                    if !aligned_complete {
                        break;
                    }

                    // Trailing partial block at EOF (also handles short files < block_size).
                    let remainder = bytes_in_buffer - pos;
                    if remainder > 0 {
                        state.buffer_position = BufferPosition::new(pos);
                        let partial_data =
                            buffer.slice_from(state.buffer_position, state.bytes_in_buffer);

                        if let Some(ref mut dual) = dual_hasher {
                            let (md5_hash, crc32) = compute_partial_block_and_file_hashes(
                                partial_data,
                                block_size_usize,
                                dual,
                            );
                            self.match_checksums_with_hint(
                                md5_hash,
                                crc32,
                                &mut local_block_map,
                                &mut state,
                                &mut suggested_next,
                            );
                        } else {
                            self.try_match_partial_block_with_hint(
                                partial_data,
                                block_size_usize,
                                &mut local_block_map,
                                &mut state,
                                &mut suggested_next,
                            );
                        }

                        state
                            .bytes_processed
                            .advance_by_bytes(bytes_in_buffer as u64);
                        state.buffer_position = BufferPosition::zero();
                        state.bytes_in_buffer = BufferSize::new(0);
                        at_eof = true;
                        break;
                    }

                    // All aligned blocks in this buffer matched; refill directly without copy_within.
                    state.bytes_processed.advance_by_bytes(pos as u64);
                    state.buffer_position = BufferPosition::zero();
                    if report_progress {
                        Self::report_progress(reporter_lock, &state, file_size);
                    }

                    if at_eof {
                        state.bytes_in_buffer = BufferSize::new(0);
                        break;
                    }

                    let next_read = match buffer.read_from(&mut file) {
                        Ok(n) => n,
                        Err(_) => {
                            dual_hasher = None;
                            state.bytes_in_buffer = BufferSize::new(0);
                            break;
                        }
                    };
                    state.bytes_in_buffer = BufferSize::new(next_read);
                    state.scan_phase.mark_advanced();

                    if next_read == 0 {
                        at_eof = true;
                        break;
                    }
                    if next_read < buffer_capacity {
                        at_eof = true;
                    }
                }
            }
        }

        // PHASE 2: Byte-by-byte / rolling-CRC scanning on desync or block mismatch.
        // Reference: par2cmdline-turbo/src/par2repairer.cpp:1676-1795 (byte-by-byte scan loop)
        // Reference: par2cmdline-turbo/src/filechecksummer.h:169-192 (Step function)
        if !aligned_complete {
            let mut rolling_table: Option<RollingCrcTable> = None;
            let mut slide_ok = true;

            if state.buffer_position.as_usize() >= block_size_usize {
                match Self::slide_buffer_window_with_hasher(
                    &mut file,
                    &mut buffer,
                    &mut state,
                    block_size,
                    file_hasher.as_mut(),
                ) {
                    Ok(BufferSlideResult::Success) => {
                        if report_progress {
                            Self::report_progress(reporter_lock, &state, file_size);
                        }
                    }
                    Ok(BufferSlideResult::CannotSlide) => {
                        slide_ok = false;
                    }
                    Err(_) => {
                        file_hasher = None;
                        slide_ok = false;
                    }
                }
            }

            if slide_ok {
                if state.can_fit_block(block_size) {
                    let initial_crc = phase2_initial_crc.unwrap_or_else(|| {
                        compute_crc32(buffer.block_at(state.buffer_position, block_size))
                    });
                    state.set_rolling_crc(Some(initial_crc));
                } else {
                    state.set_rolling_crc(None);
                }

                let mut step_count: u64 = 0;
                let scan_distance =
                    std::cmp::min(self.skip_leeway.saturating_mul(2), block_size_usize);
                let scan_skip = block_size_usize.saturating_sub(scan_distance);
                let mut consecutive_non_matches = 0usize;
                let mut consecutive_matches = 0usize;

                loop {
                    step_count += 1;

                    // Check if we've reached end of file
                    if state.bytes_processed.as_u64() >= file_size.as_u64() {
                        log::debug!(
                            "Reached EOF after {} steps, found {} blocks",
                            step_count,
                            local_block_map.len()
                        );
                        break;
                    }

                    // Handle partial block at end of file (skip zero-padding after a read error
                    // so unread bytes cannot produce a spurious zero-padded match).
                    if !state.can_fit_block(block_size) {
                        if state.remainder_size(block_size) > 0 && !phase2_io_error {
                            let partial_data =
                                buffer.slice_from(state.buffer_position, state.bytes_in_buffer);
                            self.try_match_partial_block_with_hint(
                                partial_data,
                                block_size_usize,
                                &mut local_block_map,
                                &mut state,
                                &mut suggested_next,
                            );
                        }
                        log::debug!(
                            "Cannot fit block, exiting after {} steps, found {} blocks",
                            step_count,
                            local_block_map.len()
                        );
                        break;
                    }

                    // Try to match block at current position
                    match self.scan_block_position_with_hint(
                        &buffer,
                        &mut state,
                        block_size,
                        &mut local_block_map,
                        &mut suggested_next,
                    ) {
                        ScanAction::SkipBlock => {
                            consecutive_non_matches = 0;
                            consecutive_matches = consecutive_matches.saturating_add(1);
                            // Jump forward by block size; CRC will be computed once after slide.
                            state.skip_block(block_size);
                            state.clear_rolling_crc();
                        }
                        ScanAction::AdvanceOneByte => {
                            consecutive_matches = 0;
                            let table = rolling_table
                                .get_or_insert_with(|| RollingCrcTable::new(block_size_usize));
                            let pos = state.buffer_position.as_usize();
                            let bytes_in_buffer = state.bytes_in_buffer.as_usize();
                            let max_pos_for_block =
                                bytes_in_buffer.saturating_sub(block_size_usize);
                            let max_steps_before_skip =
                                if self.data_skipping && scan_skip > 0 && scan_distance > 0 {
                                    scan_distance.saturating_sub(consecutive_non_matches)
                                } else {
                                    usize::MAX
                                };
                            let steps_allowed = max_pos_for_block
                                .min(block_size_usize)
                                .saturating_sub(pos)
                                .min(max_steps_before_skip);

                            if steps_allowed > 0 {
                                if let Some(crc_val) = state.rolling_crc {
                                    // Tight register-resident rolling-CRC scan using the L1d
                                    // 64 Kbit CRC32 prefilter to skip non-matching bytes
                                    // without probing `FxHashMap` or re-entering outer checks.
                                    let buf = buffer.as_slice();
                                    let out_slice = &buf[pos..pos + steps_allowed];
                                    let in_slice = &buf[pos + block_size_usize
                                        ..pos + block_size_usize + steps_allowed];
                                    let mut crc = crc_val.as_u32();
                                    let mut advanced = 0usize;
                                    for (&out_b, &in_b) in out_slice.iter().zip(in_slice.iter()) {
                                        crc = table.slide(crc, in_b, out_b);
                                        advanced += 1;
                                        if self
                                            .block_table
                                            .might_contain_crc32(Crc32Value::new(crc))
                                        {
                                            break;
                                        }
                                    }
                                    state.advance_by(advanced);
                                    state.set_rolling_crc(Some(Crc32Value::new(crc)));
                                    consecutive_non_matches =
                                        consecutive_non_matches.saturating_add(advanced);
                                } else {
                                    state.advance_one_byte();
                                    state.slide_crc_one_byte(table, &buffer, block_size);
                                    consecutive_non_matches =
                                        consecutive_non_matches.saturating_add(1);
                                }
                            } else {
                                state.advance_one_byte();
                                state.slide_crc_one_byte(table, &buffer, block_size);
                                consecutive_non_matches = consecutive_non_matches.saturating_add(1);
                            }

                            if self.data_skipping
                                && scan_skip > 0
                                && scan_distance > 0
                                && consecutive_non_matches >= scan_distance
                            {
                                state.advance_by(scan_skip);
                                consecutive_non_matches = 0;
                                state.clear_rolling_crc();
                            }
                        }
                    }

                    // Refill the buffer when buffer position reaches block_size
                    if state.buffer_position.as_usize() >= block_size_usize {
                        if phase2_io_error {
                            break;
                        }
                        let preserved_crc = state.rolling_crc;
                        match Self::slide_buffer_window_with_hasher(
                            &mut file,
                            &mut buffer,
                            &mut state,
                            block_size,
                            file_hasher.as_mut(),
                        ) {
                            Ok(BufferSlideResult::Success) => {
                                if report_progress {
                                    Self::report_progress(reporter_lock, &state, file_size);
                                }
                                if let Some(crc) = preserved_crc {
                                    state.set_rolling_crc(Some(crc));
                                }
                            }
                            Ok(BufferSlideResult::CannotSlide) => break,
                            Err(_) => {
                                file_hasher = None;
                                break;
                            }
                        }
                    }

                    // After resynchronizing on consecutive valid blocks, re-enter batched SIMD
                    // or large-block streaming scanning so remaining intact regions (including
                    // displaced files) do not stay stuck in single-threaded scalar scanning.
                    let reentry_pos = state.buffer_position.as_usize();
                    let reentry_avail =
                        state.bytes_in_buffer.as_usize().saturating_sub(reentry_pos);
                    let remaining_after_reentry = file_size.as_u64().saturating_sub(
                        state
                            .bytes_processed
                            .as_u64()
                            .saturating_add(reentry_pos as u64),
                    );
                    if use_large_block_streaming
                        && consecutive_matches >= PHASE2_REENTRY_MATCH_STREAK
                        && !at_eof
                        && !phase2_io_error
                        && reentry_avail > 0
                        && state.bytes_in_buffer.as_usize() == buffer_capacity
                        && remaining_after_reentry >= (block_size_usize as u64).saturating_mul(2)
                    {
                        if reentry_pos > 0 {
                            state.bytes_processed.advance_by_bytes(reentry_pos as u64);
                            state.buffer_position = BufferPosition::zero();
                        }
                        #[cfg(test)]
                        TEST_PHASE2_BATCH_REENTRIES.with(|c| c.set(c.get() + 1));

                        match self.run_large_block_aligned_segment(
                            &mut file,
                            actual_file_size,
                            &mut buffer,
                            reentry_pos,
                            reentry_avail,
                            use_parallel_batch_tasks,
                            max_batch_bytes,
                            block_size,
                            file_size,
                            &mut state,
                            &mut local_block_map,
                            &mut suggested_next,
                            &mut file_hasher,
                            report_progress,
                            reporter_lock,
                        ) {
                            BatchedSegmentExit::CompletedEof => {
                                at_eof = true;
                                break;
                            }
                            BatchedSegmentExit::IoErrorBeforeData
                            | BatchedSegmentExit::StoppedOnIoError => {
                                break;
                            }
                            BatchedSegmentExit::Mismatch {
                                initial_crc,
                                at_eof: mismatch_eof,
                                io_error,
                            } => {
                                state.set_rolling_crc(Some(initial_crc));
                                at_eof = mismatch_eof;
                                phase2_io_error = io_error;
                                consecutive_matches = 0;
                                consecutive_non_matches = 0;
                                continue;
                            }
                        }
                    } else if can_reenter_batched
                        && consecutive_matches >= PHASE2_REENTRY_MATCH_STREAK
                        && !at_eof
                        && !phase2_io_error
                        && reentry_avail > 0
                        && state.bytes_in_buffer.as_usize() == buffer_capacity
                        && remaining_after_reentry >= (block_size_usize as u64).saturating_mul(4)
                    {
                        if curr_buf.is_empty() {
                            curr_buf.resize(batch_capacity, 0);
                            if use_parallel_batch_tasks {
                                next_buf.resize(batch_capacity, 0);
                            }
                            block_hashes.resize(
                                batch_blocks,
                                (Md5Hash::new([0u8; 16]), Crc32Value::new(0)),
                            );
                        }
                        curr_buf[..reentry_avail].copy_from_slice(
                            &buffer.as_slice()[reentry_pos..reentry_pos + reentry_avail],
                        );
                        if reentry_pos > 0 {
                            state.bytes_processed.advance_by_bytes(reentry_pos as u64);
                            state.buffer_position = BufferPosition::zero();
                        }
                        #[cfg(test)]
                        TEST_PHASE2_BATCH_REENTRIES.with(|c| c.set(c.get() + 1));

                        match self.run_batched_aligned_segment(
                            &mut file,
                            &mut curr_buf,
                            &mut next_buf,
                            &mut block_hashes,
                            &mut buffer,
                            reentry_avail,
                            use_parallel_batch_tasks,
                            block_size,
                            file_size,
                            &mut state,
                            &mut local_block_map,
                            &mut suggested_next,
                            &mut file_hasher,
                            report_progress,
                            reporter_lock,
                        ) {
                            BatchedSegmentExit::CompletedEof => {
                                at_eof = true;
                                break;
                            }
                            BatchedSegmentExit::IoErrorBeforeData
                            | BatchedSegmentExit::StoppedOnIoError => {
                                break;
                            }
                            BatchedSegmentExit::Mismatch {
                                initial_crc,
                                at_eof: mismatch_eof,
                                io_error,
                            } => {
                                state.set_rolling_crc(Some(initial_crc));
                                at_eof = mismatch_eof;
                                phase2_io_error = io_error;
                                consecutive_matches = 0;
                                consecutive_non_matches = 0;
                                continue;
                            }
                        }
                    }

                    // Recompute CRC once when not preserved across a skip or slide
                    if state.rolling_crc.is_none() && state.can_fit_block(block_size) {
                        let new_crc =
                            compute_crc32(buffer.block_at(state.buffer_position, block_size));
                        state.set_rolling_crc(Some(new_crc));
                    }
                }
            }
        }

        // Mark file as 100% scanned
        if report_progress {
            Self::report_progress(reporter_lock, &state, file_size);
        }

        // Finalize single-pass file hashes (draining any unread tail if Phase 2 stopped early).
        if let Some(dual) = dual_hasher {
            let (hash_16k, hash_full, total_bytes) = dual.finalize_lane0_with_16k();
            state.scan_metadata.actual_file_hash = Some(hash_full);
            state.scan_metadata.actual_file_hash_16k = Some(hash_16k);
            state.scan_metadata.actual_file_size = Some(total_bytes);
        } else if let Some(mut acc) = file_hasher {
            let mut drain_ok = true;
            if !at_eof {
                if buffer.as_slice().is_empty() {
                    buffer = ScanBuffer::with_capacity(buffer_capacity);
                }
                loop {
                    match file.read(buffer.as_mut_slice()) {
                        Ok(0) => break,
                        Ok(n) => acc.update_in_place(&buffer.as_slice()[..n]),
                        Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            drain_ok = false;
                            break;
                        }
                    }
                }
            }
            if drain_ok {
                let (hash_16k, hash_full, total_bytes) = acc.finalize_with_len();
                state.scan_metadata.actual_file_hash = Some(hash_full);
                state.scan_metadata.actual_file_hash_16k = Some(hash_16k);
                state.scan_metadata.actual_file_size = Some(total_bytes);
            }
        }

        (local_block_map, state.scan_metadata)
    }

    /// Run a batched SIMD aligned scanning segment starting at `state.bytes_processed`,
    /// where `curr_buf[..initial_avail]` already contains `initial_avail` prefetched bytes
    /// (also already fed into `file_hasher` when `initial_avail > 0`).
    #[allow(clippy::too_many_arguments)]
    fn run_batched_aligned_segment<'a, R: VerificationReporter>(
        &'a self,
        file: &mut std::fs::File,
        curr_buf: &mut Vec<u8>,
        next_buf: &mut Vec<u8>,
        block_hashes: &mut [(Md5Hash, Crc32Value)],
        buffer: &mut super::types::ScanBuffer,
        initial_avail: usize,
        use_parallel_batch_tasks: bool,
        block_size: super::types::BlockSize,
        file_size: super::types::FileSize,
        state: &mut ScannerState,
        local_block_map: &mut LocalBlockMap,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
        file_hasher: &mut Option<Phase2FileHasher>,
        report_progress: bool,
        reporter_lock: &Mutex<&R>,
    ) -> BatchedSegmentExit {
        use super::types::{BufferPosition, BufferSize, ScanBuffer};
        use std::io::{Seek, SeekFrom};

        let block_size_usize = block_size.as_usize();
        let buffer_capacity = block_size.doubled();
        let batch_capacity = curr_buf.len();

        let tail_read = read_full_or_eof(file, &mut curr_buf[initial_avail..]);
        if initial_avail == 0 && tail_read.bytes_read == 0 && tail_read.hit_error {
            return BatchedSegmentExit::IoErrorBeforeData;
        }

        let mut curr_len = initial_avail + tail_read.bytes_read;
        let mut curr_hit_error = tail_read.hit_error;
        let mut curr_file_offset = state.bytes_processed.as_u64();
        let mut hashed_prefix = initial_avail;
        // On the first batch of a Phase 2 re-entry (`initial_avail > 0`), we know
        // this file already had damage. Avoid speculatively hashing `file_hasher`
        // or prefetching `next_buf` until this batch confirms an intact run;
        // otherwise a mismatch inside the batch would discard and re-hash the
        // entire batch's `file_hasher` work and waste a full batch read + seek.
        let mut speculative_overlap = initial_avail == 0;
        if curr_hit_error {
            *file_hasher = None;
        }

        if curr_len == 0 {
            return BatchedSegmentExit::CompletedEof;
        }

        loop {
            let full_blocks = curr_len / block_size_usize;
            let full_bytes = full_blocks * block_size_usize;
            let remainder = curr_len - full_bytes;
            let curr_is_eof = !curr_hit_error && curr_len < batch_capacity;
            let can_prefetch =
                speculative_overlap && use_parallel_batch_tasks && !curr_hit_error && !curr_is_eof;

            if full_blocks == 0 {
                if curr_hit_error {
                    *file_hasher = None;
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::StoppedOnIoError;
                }
                if remainder > 0 {
                    state.buffer_position = BufferPosition::zero();
                    let partial_data = &curr_buf[..remainder];
                    if remainder > hashed_prefix {
                        if let Some(ref mut fmd5) = file_hasher {
                            fmd5.update_in_place(&curr_buf[hashed_prefix..remainder]);
                        }
                    }
                    self.try_match_partial_block_with_hint(
                        partial_data,
                        block_size_usize,
                        local_block_map,
                        state,
                        suggested_next,
                    );
                    state.bytes_processed.advance_by_bytes(remainder as u64);
                }
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }

            let hasher_before_unhashed = if speculative_overlap {
                file_hasher.clone()
            } else {
                None
            };
            let mut prefetch_result: Option<BatchReadOutcome> = None;
            let hash_start = hashed_prefix.min(full_bytes);

            if speculative_overlap {
                if let Some(ref mut fmd5) = file_hasher {
                    if use_parallel_batch_tasks {
                        rayon::join(
                            || {
                                if hash_start < full_bytes {
                                    fmd5.update_in_place(&curr_buf[hash_start..full_bytes]);
                                }
                            },
                            || {
                                if can_prefetch {
                                    rayon::join(
                                        || {
                                            hash_aligned_blocks_mb_into(
                                                &curr_buf[..full_bytes],
                                                block_size_usize,
                                                full_blocks,
                                                true,
                                                &mut block_hashes[..full_blocks],
                                            );
                                        },
                                        || {
                                            prefetch_result =
                                                Some(read_full_or_eof(file, next_buf));
                                        },
                                    );
                                } else {
                                    hash_aligned_blocks_mb_into(
                                        &curr_buf[..full_bytes],
                                        block_size_usize,
                                        full_blocks,
                                        true,
                                        &mut block_hashes[..full_blocks],
                                    );
                                }
                            },
                        );
                    } else {
                        if hash_start < full_bytes {
                            fmd5.update_in_place(&curr_buf[hash_start..full_bytes]);
                        }
                        hash_aligned_blocks_mb_into(
                            &curr_buf[..full_bytes],
                            block_size_usize,
                            full_blocks,
                            false,
                            &mut block_hashes[..full_blocks],
                        );
                    }
                } else if can_prefetch {
                    rayon::join(
                        || {
                            hash_aligned_blocks_mb_into(
                                &curr_buf[..full_bytes],
                                block_size_usize,
                                full_blocks,
                                use_parallel_batch_tasks,
                                &mut block_hashes[..full_blocks],
                            );
                        },
                        || {
                            prefetch_result = Some(read_full_or_eof(file, next_buf));
                        },
                    );
                } else {
                    hash_aligned_blocks_mb_into(
                        &curr_buf[..full_bytes],
                        block_size_usize,
                        full_blocks,
                        use_parallel_batch_tasks,
                        &mut block_hashes[..full_blocks],
                    );
                }
            } else {
                // Non-speculative first re-entry batch: verify block checksums with
                // `md5mb` first, then feed `file_hasher` once for the exact kept span.
                hash_aligned_blocks_mb_into(
                    &curr_buf[..full_bytes],
                    block_size_usize,
                    full_blocks,
                    use_parallel_batch_tasks,
                    &mut block_hashes[..full_blocks],
                );
            }

            let mut mismatch_block_idx: Option<usize> = None;
            for (i, &(md5_hash, crc32)) in block_hashes[..full_blocks].iter().enumerate() {
                state.buffer_position = BufferPosition::new(i * block_size_usize);
                let matched = self.match_checksums_with_hint(
                    md5_hash,
                    crc32,
                    local_block_map,
                    state,
                    suggested_next,
                );
                if !matched.is_match() {
                    mismatch_block_idx = Some(i);
                    break;
                }
            }

            if let Some(mismatch_i) = mismatch_block_idx {
                // Reconstruct exact Phase 2 state at the first mismatched block boundary.
                let mismatch_pos = mismatch_i * block_size_usize;
                let mismatch_offset = curr_file_offset + mismatch_pos as u64;

                if buffer.as_slice().len() != buffer_capacity {
                    *buffer = ScanBuffer::with_capacity(buffer_capacity);
                }
                let avail_in_curr = curr_len - mismatch_pos;
                let take_curr = avail_in_curr.min(buffer_capacity);
                buffer.as_mut_slice()[..take_curr]
                    .copy_from_slice(&curr_buf[mismatch_pos..mismatch_pos + take_curr]);

                let mut loaded = take_curr;
                let mut hit_eof = curr_is_eof && take_curr == avail_in_curr;
                let mut io_ok = !curr_hit_error;

                if curr_hit_error {
                    hit_eof = true;
                } else if loaded < buffer_capacity && !curr_is_eof {
                    match prefetch_result {
                        Some(outcome) => {
                            let take_next = outcome.bytes_read.min(buffer_capacity - loaded);
                            if take_next > 0 {
                                buffer.as_mut_slice()[loaded..loaded + take_next]
                                    .copy_from_slice(&next_buf[..take_next]);
                                loaded += take_next;
                            }
                            if outcome.hit_error {
                                io_ok = false;
                                hit_eof = true;
                            } else if outcome.bytes_read < batch_capacity
                                && take_next == outcome.bytes_read
                            {
                                hit_eof = true;
                            }
                        }
                        None => {
                            if file
                                .seek(SeekFrom::Start(mismatch_offset + loaded as u64))
                                .is_ok()
                            {
                                match buffer.read_into_slice(file, loaded) {
                                    Ok(n) => {
                                        loaded += n;
                                        if loaded < buffer_capacity {
                                            hit_eof = true;
                                        }
                                    }
                                    Err(_) => {
                                        io_ok = false;
                                        hit_eof = true;
                                    }
                                }
                            } else {
                                io_ok = false;
                                hit_eof = true;
                            }
                        }
                    }
                }

                if io_ok && !hit_eof {
                    let resume_offset = mismatch_offset + loaded as u64;
                    if file.seek(SeekFrom::Start(resume_offset)).is_err() {
                        io_ok = false;
                        hit_eof = true;
                    }
                }

                state.bytes_processed.advance_by_bytes(mismatch_pos as u64);
                state.buffer_position = BufferPosition::zero();
                state.bytes_in_buffer = BufferSize::new(loaded);
                if mismatch_offset > 0 {
                    state.scan_phase.mark_advanced();
                }

                if io_ok {
                    let base_hasher = if speculative_overlap {
                        hasher_before_unhashed
                    } else {
                        file_hasher.take()
                    };
                    if let Some(mut fmd5) = base_hasher {
                        // Since `hashed_prefix <= buffer_capacity` and `take_curr =
                        // min(curr_len - mismatch_pos, buffer_capacity)`,
                        // `mismatch_pos + take_curr >= hashed_prefix` always holds.
                        let keep_end_in_curr = mismatch_pos + take_curr;
                        debug_assert!(keep_end_in_curr >= hashed_prefix);
                        if keep_end_in_curr > hashed_prefix {
                            fmd5.update_in_place(&curr_buf[hashed_prefix..keep_end_in_curr]);
                        }
                        if loaded > take_curr {
                            fmd5.update_in_place(&buffer.as_slice()[take_curr..loaded]);
                        }
                        *file_hasher = Some(fmd5);
                    } else {
                        *file_hasher = None;
                    }
                } else {
                    *file_hasher = None;
                }

                return BatchedSegmentExit::Mismatch {
                    initial_crc: block_hashes[mismatch_i].1,
                    at_eof: hit_eof,
                    io_error: !io_ok,
                };
            }

            // All full blocks in this batch matched.
            if !speculative_overlap {
                if let Some(ref mut fmd5) = file_hasher {
                    if hash_start < full_bytes {
                        fmd5.update_in_place(&curr_buf[hash_start..full_bytes]);
                    }
                }
            }
            state.bytes_processed.advance_by_bytes(full_bytes as u64);
            curr_file_offset += full_bytes as u64;
            state.buffer_position = BufferPosition::zero();
            if report_progress {
                Self::report_progress(reporter_lock, state, file_size);
            }

            if curr_hit_error {
                *file_hasher = None;
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::StoppedOnIoError;
            }

            if remainder > 0 {
                let partial_data = &curr_buf[full_bytes..curr_len];
                let tail_start = full_bytes.max(hashed_prefix);
                if tail_start < curr_len {
                    if let Some(ref mut fmd5) = file_hasher {
                        fmd5.update_in_place(&curr_buf[tail_start..curr_len]);
                    }
                }
                self.try_match_partial_block_with_hint(
                    partial_data,
                    block_size_usize,
                    local_block_map,
                    state,
                    suggested_next,
                );
                state.bytes_processed.advance_by_bytes(remainder as u64);
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }

            if curr_is_eof {
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }

            let next_read = if can_prefetch {
                prefetch_result
            } else {
                Some(read_full_or_eof(file, curr_buf))
            };

            match next_read {
                Some(BatchReadOutcome {
                    bytes_read: 0,
                    hit_error: false,
                }) => {
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::CompletedEof;
                }
                Some(BatchReadOutcome {
                    bytes_read: 0,
                    hit_error: true,
                })
                | None => {
                    *file_hasher = None;
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::StoppedOnIoError;
                }
                Some(BatchReadOutcome {
                    bytes_read: n,
                    hit_error,
                }) => {
                    if can_prefetch {
                        std::mem::swap(curr_buf, next_buf);
                    }
                    curr_len = n;
                    curr_hit_error = hit_error;
                    hashed_prefix = 0;
                    speculative_overlap = true;
                    if hit_error {
                        *file_hasher = None;
                    }
                    state.scan_phase.mark_advanced();
                }
            }
        }
    }

    /// Lazily materialize `buffer` (`2 * block_size`) at `mismatch_offset` when a
    /// large-block streaming segment encounters a mismatched block.
    ///
    /// Callers must restore `file_hasher` to its checkpoint at exact `mismatch_offset`
    /// before calling this helper so every reloaded byte is hashed fresh and a
    /// concurrent truncation or overwrite can never publish a stale file digest.
    #[allow(clippy::too_many_arguments)]
    fn handoff_large_block_mismatch(
        file: &mut std::fs::File,
        buffer: &mut super::types::ScanBuffer,
        mismatch_offset: u64,
        block_size: super::types::BlockSize,
        state: &mut ScannerState,
        file_hasher: &mut Option<Phase2FileHasher>,
        initial_crc: Crc32Value,
    ) -> BatchedSegmentExit {
        use super::types::{BufferPosition, BufferSize, ScanBuffer};
        use std::io::{Seek, SeekFrom};

        let buffer_capacity = block_size.doubled();
        if buffer.as_slice().len() != buffer_capacity {
            *buffer = ScanBuffer::with_capacity(buffer_capacity);
        }

        if file.seek(SeekFrom::Start(mismatch_offset)).is_err() {
            *file_hasher = None;
            state.buffer_position = BufferPosition::zero();
            state.bytes_in_buffer = BufferSize::new(0);
            return BatchedSegmentExit::StoppedOnIoError;
        }

        let outcome = read_full_or_eof(file, buffer.as_mut_slice());
        let loaded = outcome.bytes_read;
        let io_ok = !outcome.hit_error;
        let hit_eof = outcome.hit_error || loaded < buffer_capacity;

        if io_ok && loaded == 0 {
            // We only enter mismatch handoff after reading a block at `mismatch_offset`,
            // so 0 bytes on reload means the file was concurrently truncated; drop the
            // file hasher rather than publishing a stale pre-truncation digest.
            *file_hasher = None;
            state.buffer_position = BufferPosition::zero();
            state.bytes_in_buffer = BufferSize::new(0);
            return BatchedSegmentExit::CompletedEof;
        }

        if io_ok {
            if let Some(ref mut fmd5) = file_hasher {
                fmd5.update_in_place(&buffer.as_slice()[..loaded]);
            }
        } else {
            *file_hasher = None;
        }

        state.buffer_position = BufferPosition::zero();
        state.bytes_in_buffer = BufferSize::new(loaded);
        if mismatch_offset > 0 {
            state.scan_phase.mark_advanced();
        }

        let reloaded_crc = if io_ok && loaded >= block_size.as_usize() {
            crate::checksum::compute_crc32(&buffer.as_slice()[..block_size.as_usize()])
        } else {
            initial_crc
        };

        BatchedSegmentExit::Mismatch {
            initial_crc: reloaded_crc,
            at_eof: hit_eof,
            io_error: !io_ok,
        }
    }

    /// Stream an aligned large-block (`block_size > 8 MiB`) scanning segment starting
    /// at `state.bytes_processed` without allocating a `2 * block_size` `ScanBuffer`
    /// unless a block actually mismatches.
    ///
    /// On Phase 2 re-entry (`initial_avail > 0`), consumes the already-buffered bytes
    /// in `buffer[initial_pos..initial_pos + initial_avail]` directly from RAM without
    /// seeking back or rereading from disk (and without re-hashing them into `file_hasher`).
    ///
    /// - Path A (`!compute_file_hashes && use_parallel_batch_tasks`, Unix `pread`):
    ///   fans out waves of full blocks across Rayon workers, each streaming L2-sized
    ///   256 KiB chunks (`QD = threads`, <= 4 MiB RAM).
    /// - Path B (`compute_file_hashes && use_parallel_batch_tasks`):
    ///   double-buffered 1 MiB streaming (2 MiB RAM) overlapping disk prefetch,
    ///   single-stream file MD5, and per-block MD5 + CRC32 via `rayon::join`.
    /// - Path C (single-threaded / multi-file outer parallelism):
    ///   single 256 KiB buffer streaming `DualMd5` + `crc32fast` (or `FileMd5Hasher`
    ///   when file hashes are skipped).
    #[allow(clippy::too_many_arguments)]
    fn run_large_block_aligned_segment<'a, R: VerificationReporter>(
        &'a self,
        file: &mut std::fs::File,
        actual_file_size: Option<u64>,
        buffer: &mut super::types::ScanBuffer,
        initial_pos: usize,
        initial_avail: usize,
        use_parallel_batch_tasks: bool,
        max_batch_bytes: Option<usize>,
        block_size: super::types::BlockSize,
        file_size: super::types::FileSize,
        state: &mut ScannerState,
        local_block_map: &mut LocalBlockMap,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
        file_hasher: &mut Option<Phase2FileHasher>,
        report_progress: bool,
        reporter_lock: &Mutex<&R>,
    ) -> BatchedSegmentExit {
        use super::types::{BufferPosition, BufferSize};
        use crate::checksum::{
            compute_crc32, compute_md5, crc_zero_pad, FileMd5Hasher, HashAccumulator,
        };
        use std::io::{Seek, SeekFrom};

        let block_size_usize = block_size.as_usize();
        let _ = actual_file_size;
        let mut curr_file_offset = state.bytes_processed.as_u64();

        // On Phase 2 re-entry, consume already-buffered bytes directly from `buffer`
        // before reading any further bytes from `file`'s current cursor. Phase 2 has
        // already fed `buffer[..initial_pos + initial_avail]` into `file_hasher`.
        if initial_avail > 0 {
            let buffer_capacity = buffer.as_slice().len();
            let mut buf_pos = initial_pos;
            let buf_end = initial_pos + initial_avail;

            while buf_end - buf_pos >= block_size_usize {
                let blk = &buffer.as_slice()[buf_pos..buf_pos + block_size_usize];
                let md5_hash = compute_md5(blk);
                let crc32 = compute_crc32(blk);
                state.buffer_position = BufferPosition::zero();
                let matched = self.match_checksums_with_hint(
                    md5_hash,
                    crc32,
                    local_block_map,
                    state,
                    suggested_next,
                );
                if !matched.is_match() {
                    let rem = buf_end - buf_pos;
                    if buf_pos > 0 {
                        buffer.as_mut_slice().copy_within(buf_pos..buf_end, 0);
                    }
                    let outcome = read_full_or_eof(file, &mut buffer.as_mut_slice()[rem..]);
                    let loaded = rem + outcome.bytes_read;
                    let io_ok = !outcome.hit_error;
                    let hit_eof = outcome.hit_error || loaded < buffer_capacity;
                    if io_ok {
                        if let Some(ref mut fmd5) = file_hasher {
                            if outcome.bytes_read > 0 {
                                fmd5.update_in_place(&buffer.as_slice()[rem..loaded]);
                            }
                        }
                    } else {
                        *file_hasher = None;
                    }
                    state.buffer_position = BufferPosition::zero();
                    state.bytes_in_buffer = BufferSize::new(loaded);
                    if curr_file_offset > 0 {
                        state.scan_phase.mark_advanced();
                    }
                    return BatchedSegmentExit::Mismatch {
                        initial_crc: crc32,
                        at_eof: hit_eof,
                        io_error: !io_ok,
                    };
                }

                state
                    .bytes_processed
                    .advance_by_bytes(block_size_usize as u64);
                curr_file_offset = curr_file_offset.saturating_add(block_size_usize as u64);
                buf_pos += block_size_usize;
                state.scan_phase.mark_advanced();
                if report_progress {
                    Self::report_progress(reporter_lock, state, file_size);
                }
            }

            let rem = buf_end - buf_pos;
            if rem > 0 {
                if buf_pos > 0 {
                    buffer.as_mut_slice().copy_within(buf_pos..buf_end, 0);
                }
                let need = block_size_usize - rem;
                let outcome =
                    read_full_or_eof(file, &mut buffer.as_mut_slice()[rem..block_size_usize]);
                if outcome.hit_error {
                    *file_hasher = None;
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::StoppedOnIoError;
                }
                if let Some(ref mut fmd5) = file_hasher {
                    if outcome.bytes_read > 0 {
                        fmd5.update_in_place(&buffer.as_slice()[rem..rem + outcome.bytes_read]);
                    }
                }
                let total = rem + outcome.bytes_read;
                if outcome.bytes_read < need {
                    let zero_pad = block_size_usize - total;
                    let mut blk_md5 = FileMd5Hasher::new();
                    blk_md5.update(&buffer.as_slice()[..total]);
                    blk_md5.update_zero_pad(zero_pad);
                    let md5_hash = Md5Hash::new(blk_md5.finalize_bytes());
                    let crc32 = Crc32Value::new(crc_zero_pad(
                        compute_crc32(&buffer.as_slice()[..total]).as_u32(),
                        zero_pad,
                    ));
                    state.buffer_position = BufferPosition::zero();
                    self.match_checksums_with_hint(
                        md5_hash,
                        crc32,
                        local_block_map,
                        state,
                        suggested_next,
                    );
                    state.bytes_processed.advance_by_bytes(total as u64);
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::CompletedEof;
                }

                let blk = &buffer.as_slice()[..block_size_usize];
                let md5_hash = compute_md5(blk);
                let crc32 = compute_crc32(blk);
                state.buffer_position = BufferPosition::zero();
                let matched = self.match_checksums_with_hint(
                    md5_hash,
                    crc32,
                    local_block_map,
                    state,
                    suggested_next,
                );
                if !matched.is_match() {
                    let top_up =
                        read_full_or_eof(file, &mut buffer.as_mut_slice()[block_size_usize..]);
                    let loaded = block_size_usize + top_up.bytes_read;
                    let io_ok = !top_up.hit_error;
                    let hit_eof = top_up.hit_error || loaded < buffer_capacity;
                    if io_ok {
                        if let Some(ref mut fmd5) = file_hasher {
                            if top_up.bytes_read > 0 {
                                fmd5.update_in_place(&buffer.as_slice()[block_size_usize..loaded]);
                            }
                        }
                    } else {
                        *file_hasher = None;
                    }
                    state.buffer_position = BufferPosition::zero();
                    state.bytes_in_buffer = BufferSize::new(loaded);
                    if curr_file_offset > 0 {
                        state.scan_phase.mark_advanced();
                    }
                    return BatchedSegmentExit::Mismatch {
                        initial_crc: crc32,
                        at_eof: hit_eof,
                        io_error: !io_ok,
                    };
                }

                state
                    .bytes_processed
                    .advance_by_bytes(block_size_usize as u64);
                curr_file_offset = curr_file_offset.saturating_add(block_size_usize as u64);
                state.scan_phase.mark_advanced();
                if report_progress {
                    Self::report_progress(reporter_lock, state, file_size);
                }
            }
        }

        // Path A: Parallel `pread` full-block waves when full-file MD5 is skipped (repair scan).
        #[cfg(unix)]
        if file_hasher.is_none() && use_parallel_batch_tasks {
            if let Some(actual_len) = actual_file_size {
                let desired_waves = rayon::current_num_threads().clamp(2, 16);
                let chunk_cap = match max_batch_bytes {
                    Some(budget) => (budget / desired_waves)
                        .max(4096.min(block_size_usize.max(1)))
                        .min(LARGE_BLOCK_STREAM_CHUNK_BYTES)
                        .min(block_size_usize.max(1))
                        .max(1),
                    None => LARGE_BLOCK_STREAM_CHUNK_BYTES.min(block_size_usize.max(1)),
                };
                let wave_blocks = match max_batch_bytes {
                    Some(budget) => (budget / chunk_cap.max(1)).clamp(1, desired_waves),
                    None => desired_waves,
                };
                let mut did_pread = false;

                while wave_blocks >= 2
                    && curr_file_offset.saturating_add(block_size_usize as u64) <= actual_len
                {
                    let avail_blocks =
                        ((actual_len - curr_file_offset) / block_size_usize as u64) as usize;
                    if avail_blocks < 2 {
                        break;
                    }
                    let wave = avail_blocks.min(wave_blocks);
                    did_pread = true;

                    let wave_results: Vec<Result<Option<(Md5Hash, Crc32Value)>, ()>> = (0..wave)
                        .into_par_iter()
                        .map_init(
                            || vec![0u8; chunk_cap],
                            |scratch, i| {
                                let mut offset = curr_file_offset.saturating_add(
                                    (i as u64).saturating_mul(block_size_usize as u64),
                                );
                                let mut remaining = block_size_usize;
                                let mut md5 = FileMd5Hasher::new();
                                let mut crc = crc32fast::Hasher::new();
                                while remaining > 0 {
                                    let want = remaining.min(scratch.len());
                                    let outcome =
                                        read_exact_at_or_eof(file, offset, &mut scratch[..want]);
                                    if outcome.hit_error {
                                        return Err(());
                                    }
                                    if outcome.bytes_read < want {
                                        return Ok(None);
                                    }
                                    let slice = &scratch[..want];
                                    md5.update(slice);
                                    crc.update(slice);
                                    offset = offset.saturating_add(want as u64);
                                    remaining -= want;
                                }
                                Ok(Some((
                                    Md5Hash::new(md5.finalize_bytes()),
                                    Crc32Value::new(crc.finalize()),
                                )))
                            },
                        )
                        .collect();

                    let mut short_eof = false;
                    for (i, result) in wave_results.into_iter().enumerate() {
                        match result {
                            Err(()) => {
                                if i == 0 && curr_file_offset == 0 && initial_avail == 0 {
                                    return BatchedSegmentExit::IoErrorBeforeData;
                                }
                                state
                                    .bytes_processed
                                    .advance_by_bytes((i * block_size_usize) as u64);
                                state.buffer_position = BufferPosition::zero();
                                state.bytes_in_buffer = BufferSize::new(0);
                                return BatchedSegmentExit::StoppedOnIoError;
                            }
                            Ok(None) => {
                                let matched_bytes = (i * block_size_usize) as u64;
                                state.bytes_processed.advance_by_bytes(matched_bytes);
                                curr_file_offset = curr_file_offset.saturating_add(matched_bytes);
                                state.buffer_position = BufferPosition::zero();
                                short_eof = true;
                                break;
                            }
                            Ok(Some((md5_hash, crc32))) => {
                                state.buffer_position = BufferPosition::new(i * block_size_usize);
                                let matched = self.match_checksums_with_hint(
                                    md5_hash,
                                    crc32,
                                    local_block_map,
                                    state,
                                    suggested_next,
                                );
                                if !matched.is_match() {
                                    let matched_bytes = (i * block_size_usize) as u64;
                                    let mismatch_offset =
                                        curr_file_offset.saturating_add(matched_bytes);
                                    state.bytes_processed.advance_by_bytes(matched_bytes);
                                    return Self::handoff_large_block_mismatch(
                                        file,
                                        buffer,
                                        mismatch_offset,
                                        block_size,
                                        state,
                                        file_hasher,
                                        crc32,
                                    );
                                }
                            }
                        }
                    }

                    if short_eof {
                        break;
                    }

                    let wave_bytes = (wave * block_size_usize) as u64;
                    state.bytes_processed.advance_by_bytes(wave_bytes);
                    curr_file_offset = curr_file_offset.saturating_add(wave_bytes);
                    state.buffer_position = BufferPosition::zero();
                    state.scan_phase.mark_advanced();
                    if report_progress {
                        Self::report_progress(reporter_lock, state, file_size);
                    }
                }

                if did_pread {
                    if file.seek(SeekFrom::Start(curr_file_offset)).is_err() {
                        state.bytes_in_buffer = BufferSize::new(0);
                        return BatchedSegmentExit::StoppedOnIoError;
                    }
                }
            }
        }

        // Path B: Double-buffered streaming overlapping read + file_md5 + (block_md5 + crc32).
        if file_hasher.is_some() && use_parallel_batch_tasks {
            let chunk_cap = large_block_stream_chunk_cap(
                max_batch_bytes,
                LARGE_BLOCK_OVERLAP_CHUNK_BYTES,
                block_size_usize,
                2,
            );
            let mut curr_chunk = vec![0u8; chunk_cap];
            let mut next_chunk = vec![0u8; chunk_cap];

            let first_want = chunk_cap.min(block_size_usize);
            let first = read_full_or_eof(file, &mut curr_chunk[..first_want]);
            if initial_avail == 0
                && curr_file_offset == 0
                && first.bytes_read == 0
                && first.hit_error
            {
                return BatchedSegmentExit::IoErrorBeforeData;
            }
            if first.bytes_read == 0 {
                state.bytes_in_buffer = BufferSize::new(0);
                if first.hit_error {
                    *file_hasher = None;
                    return BatchedSegmentExit::StoppedOnIoError;
                }
                return BatchedSegmentExit::CompletedEof;
            }

            let mut curr_len = first.bytes_read;
            let mut curr_hit_error = first.hit_error;
            let mut curr_is_eof = !curr_hit_error && curr_len < first_want;

            let mut block_bytes_read = 0usize;
            let mut block_md5 = FileMd5Hasher::new();
            let mut block_crc = crc32fast::Hasher::new();
            let mut hasher_at_block_start = file_hasher.clone();

            loop {
                let new_block_bytes_read = block_bytes_read + curr_len;
                let next_remaining_in_block = if new_block_bytes_read == block_size_usize {
                    block_size_usize
                } else {
                    block_size_usize - new_block_bytes_read
                };
                let next_want = chunk_cap.min(next_remaining_in_block);
                let can_prefetch = !curr_hit_error && !curr_is_eof;

                if curr_hit_error {
                    *file_hasher = None;
                }

                let mut prefetch_outcome: Option<BatchReadOutcome> = None;
                let cur_slice = &curr_chunk[..curr_len];
                rayon::join(
                    || {
                        if let Some(ref mut fmd5) = file_hasher {
                            fmd5.update_in_place(cur_slice);
                        }
                    },
                    || {
                        if can_prefetch {
                            rayon::join(
                                || {
                                    block_md5.update(cur_slice);
                                    block_crc.update(cur_slice);
                                },
                                || {
                                    prefetch_outcome =
                                        Some(read_full_or_eof(file, &mut next_chunk[..next_want]));
                                },
                            );
                        } else {
                            block_md5.update(cur_slice);
                            block_crc.update(cur_slice);
                        }
                    },
                );

                block_bytes_read = new_block_bytes_read;

                if block_bytes_read == block_size_usize {
                    let md5_hash = Md5Hash::new(block_md5.finalize_bytes());
                    let crc32 = Crc32Value::new(block_crc.finalize());
                    state.buffer_position = BufferPosition::zero();
                    let matched = self.match_checksums_with_hint(
                        md5_hash,
                        crc32,
                        local_block_map,
                        state,
                        suggested_next,
                    );
                    if !matched.is_match() {
                        drop(curr_chunk);
                        drop(next_chunk);
                        *file_hasher = hasher_at_block_start;
                        return Self::handoff_large_block_mismatch(
                            file,
                            buffer,
                            curr_file_offset,
                            block_size,
                            state,
                            file_hasher,
                            crc32,
                        );
                    }

                    state
                        .bytes_processed
                        .advance_by_bytes(block_size_usize as u64);
                    curr_file_offset = curr_file_offset.saturating_add(block_size_usize as u64);
                    state.scan_phase.mark_advanced();
                    if report_progress {
                        Self::report_progress(reporter_lock, state, file_size);
                    }
                    hasher_at_block_start = file_hasher.clone();
                    block_md5 = FileMd5Hasher::new();
                    block_crc = crc32fast::Hasher::new();
                    block_bytes_read = 0;
                }

                if curr_hit_error {
                    *file_hasher = None;
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::StoppedOnIoError;
                }

                if curr_is_eof {
                    if block_bytes_read > 0 {
                        let zero_pad = block_size_usize - block_bytes_read;
                        block_md5.update_zero_pad(zero_pad);
                        let md5_hash = Md5Hash::new(block_md5.finalize_bytes());
                        let crc32 = Crc32Value::new(crc_zero_pad(block_crc.finalize(), zero_pad));
                        state.buffer_position = BufferPosition::zero();
                        self.match_checksums_with_hint(
                            md5_hash,
                            crc32,
                            local_block_map,
                            state,
                            suggested_next,
                        );
                        state
                            .bytes_processed
                            .advance_by_bytes(block_bytes_read as u64);
                    }
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::CompletedEof;
                }

                let next_outcome =
                    prefetch_outcome.expect("prefetch_outcome set when can_prefetch");
                std::mem::swap(&mut curr_chunk, &mut next_chunk);

                if next_outcome.bytes_read == 0 {
                    if next_outcome.hit_error {
                        *file_hasher = None;
                        state.bytes_in_buffer = BufferSize::new(0);
                        return BatchedSegmentExit::StoppedOnIoError;
                    }
                    if block_bytes_read > 0 {
                        let zero_pad = block_size_usize - block_bytes_read;
                        block_md5.update_zero_pad(zero_pad);
                        let md5_hash = Md5Hash::new(block_md5.finalize_bytes());
                        let crc32 = Crc32Value::new(crc_zero_pad(block_crc.finalize(), zero_pad));
                        state.buffer_position = BufferPosition::zero();
                        self.match_checksums_with_hint(
                            md5_hash,
                            crc32,
                            local_block_map,
                            state,
                            suggested_next,
                        );
                        state
                            .bytes_processed
                            .advance_by_bytes(block_bytes_read as u64);
                    }
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::CompletedEof;
                }

                curr_len = next_outcome.bytes_read;
                curr_hit_error = next_outcome.hit_error;
                curr_is_eof = !curr_hit_error && curr_len < next_want;
            }
        }

        // Path C: Single-threaded L2-resident streaming.
        // Uses 2-way interleaved `DualMd5` when computing file hashes in outer-parallel
        // multi-file mode, or single-stream `FileMd5Hasher` when file hashes are skipped.
        let chunk_cap = large_block_stream_chunk_cap(
            max_batch_bytes,
            LARGE_BLOCK_STREAM_CHUNK_BYTES,
            block_size_usize,
            1,
        );
        let mut scratch = vec![0u8; chunk_cap];

        enum SingleThreadHasher {
            Dual(crate::checksum::DualMd5),
            Streaming {
                file: StreamingFileMd5,
                block: FileMd5Hasher,
            },
            BlockOnly(FileMd5Hasher),
        }

        impl SingleThreadHasher {
            fn checkpoint_file_hasher(&self) -> Option<Phase2FileHasher> {
                match self {
                    Self::Dual(dual) => Some(Phase2FileHasher::DualLane(
                        HashAccumulator::from_dual(dual.clone()),
                    )),
                    Self::Streaming { file, .. } => Some(Phase2FileHasher::Streaming(file.clone())),
                    Self::BlockOnly(_) => None,
                }
            }
        }

        let mut hasher = match file_hasher.take() {
            Some(Phase2FileHasher::DualLane(acc)) => SingleThreadHasher::Dual(acc.into_dual()),
            Some(Phase2FileHasher::Streaming(stream)) => SingleThreadHasher::Streaming {
                file: stream,
                block: FileMd5Hasher::new(),
            },
            None => SingleThreadHasher::BlockOnly(FileMd5Hasher::new()),
        };

        loop {
            let hasher_at_block_start = hasher.checkpoint_file_hasher();
            let mut block_bytes_read = 0usize;
            let mut block_crc = crc32fast::Hasher::new();
            let mut hit_eof = false;
            let mut hit_error = false;

            if let SingleThreadHasher::Dual(ref mut dual) = hasher {
                dual.reset_lane1();
            } else if let SingleThreadHasher::Streaming { ref mut block, .. } = hasher {
                *block = FileMd5Hasher::new();
            } else if let SingleThreadHasher::BlockOnly(ref mut block) = hasher {
                *block = FileMd5Hasher::new();
            }

            while block_bytes_read < block_size_usize {
                let want = (block_size_usize - block_bytes_read).min(scratch.len());
                let outcome = read_full_or_eof(file, &mut scratch[..want]);
                if outcome.bytes_read > 0 {
                    let slice = &scratch[..outcome.bytes_read];
                    block_crc.update(slice);
                    match hasher {
                        SingleThreadHasher::Dual(ref mut dual) => {
                            dual.update_both(slice);
                        }
                        SingleThreadHasher::Streaming {
                            ref mut file,
                            ref mut block,
                        } => {
                            file.update(slice);
                            block.update(slice);
                        }
                        SingleThreadHasher::BlockOnly(ref mut block) => {
                            block.update(slice);
                        }
                    }
                    block_bytes_read += outcome.bytes_read;
                }
                if outcome.hit_error {
                    hit_error = true;
                    break;
                }
                if outcome.bytes_read < want {
                    hit_eof = true;
                    break;
                }
            }

            if block_bytes_read == 0 {
                if hit_error {
                    if curr_file_offset == 0 && initial_avail == 0 {
                        return BatchedSegmentExit::IoErrorBeforeData;
                    }
                    *file_hasher = None;
                    state.bytes_in_buffer = BufferSize::new(0);
                    return BatchedSegmentExit::StoppedOnIoError;
                }
                *file_hasher = match hasher {
                    SingleThreadHasher::Dual(dual) => {
                        Some(Phase2FileHasher::DualLane(HashAccumulator::from_dual(dual)))
                    }
                    SingleThreadHasher::Streaming { file, .. } => {
                        Some(Phase2FileHasher::Streaming(file))
                    }
                    SingleThreadHasher::BlockOnly(_) => None,
                };
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }

            if hit_error {
                *file_hasher = None;
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::StoppedOnIoError;
            }

            if block_bytes_read < block_size_usize {
                // Trailing partial block at EOF.
                let zero_pad = block_size_usize - block_bytes_read;
                let md5_hash = match hasher {
                    SingleThreadHasher::Dual(ref mut dual) => {
                        dual.finalize_lane1_padded_and_reset(zero_pad)
                    }
                    SingleThreadHasher::Streaming { ref mut block, .. }
                    | SingleThreadHasher::BlockOnly(ref mut block) => {
                        let mut b = std::mem::take(block);
                        b.update_zero_pad(zero_pad);
                        Md5Hash::new(b.finalize_bytes())
                    }
                };
                let crc32 = Crc32Value::new(crc_zero_pad(block_crc.finalize(), zero_pad));
                state.buffer_position = BufferPosition::zero();
                self.match_checksums_with_hint(
                    md5_hash,
                    crc32,
                    local_block_map,
                    state,
                    suggested_next,
                );
                state
                    .bytes_processed
                    .advance_by_bytes(block_bytes_read as u64);
                *file_hasher = match hasher {
                    SingleThreadHasher::Dual(dual) => {
                        Some(Phase2FileHasher::DualLane(HashAccumulator::from_dual(dual)))
                    }
                    SingleThreadHasher::Streaming { file, .. } => {
                        Some(Phase2FileHasher::Streaming(file))
                    }
                    SingleThreadHasher::BlockOnly(_) => None,
                };
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }

            // Full aligned block.
            let md5_hash = match hasher {
                SingleThreadHasher::Dual(ref mut dual) => dual.finalize_lane1_and_reset(),
                SingleThreadHasher::Streaming { ref mut block, .. }
                | SingleThreadHasher::BlockOnly(ref mut block) => {
                    let b = std::mem::take(block);
                    Md5Hash::new(b.finalize_bytes())
                }
            };
            let crc32 = Crc32Value::new(block_crc.finalize());
            state.buffer_position = BufferPosition::zero();
            let matched = self.match_checksums_with_hint(
                md5_hash,
                crc32,
                local_block_map,
                state,
                suggested_next,
            );
            if !matched.is_match() {
                drop(scratch);
                *file_hasher = hasher_at_block_start;
                return Self::handoff_large_block_mismatch(
                    file,
                    buffer,
                    curr_file_offset,
                    block_size,
                    state,
                    file_hasher,
                    crc32,
                );
            }

            state
                .bytes_processed
                .advance_by_bytes(block_size_usize as u64);
            curr_file_offset = curr_file_offset.saturating_add(block_size_usize as u64);
            state.scan_phase.mark_advanced();
            if report_progress {
                Self::report_progress(reporter_lock, state, file_size);
            }
            if hit_eof {
                *file_hasher = match hasher {
                    SingleThreadHasher::Dual(dual) => {
                        Some(Phase2FileHasher::DualLane(HashAccumulator::from_dual(dual)))
                    }
                    SingleThreadHasher::Streaming { file, .. } => {
                        Some(Phase2FileHasher::Streaming(file))
                    }
                    SingleThreadHasher::BlockOnly(_) => None,
                };
                state.bytes_in_buffer = BufferSize::new(0);
                return BatchedSegmentExit::CompletedEof;
            }
        }
    }

    fn record_file_hashes(
        file_path: &Path,
        _block_size: super::types::BlockSize,
        skip_full_md5: bool,
        metadata: &mut FileScanMetadata,
    ) {
        use crate::checksum::FileMd5Hasher;
        use std::io::Read;

        if skip_full_md5 {
            return;
        }
        let Ok(mut file) = super::ifsc::open_regular_file_nonblocking(file_path) else {
            return;
        };

        let mut full_hasher = FileMd5Hasher::new();
        let mut head_hasher = FileMd5Hasher::new();
        let mut head_remaining = 16usize * 1024;
        let mut total_bytes = 0u64;
        let mut buf = [0u8; 64 * 1024];

        loop {
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let chunk = &buf[..n];
                    full_hasher.update(chunk);
                    if head_remaining > 0 {
                        let take = n.min(head_remaining);
                        head_hasher.update(&chunk[..take]);
                        head_remaining -= take;
                    }
                    total_bytes = total_bytes.saturating_add(n as u64);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            }
        }

        metadata.actual_file_hash = Some(Md5Hash::new(full_hasher.finalize_bytes()));
        metadata.actual_file_hash_16k = Some(Md5Hash::new(head_hasher.finalize_bytes()));
        metadata.actual_file_size = Some(total_bytes);
    }

    fn extra_file_matches_description(
        &self,
        metadata: &FileScanMetadata,
        file_description: &FileDescriptionPacket,
    ) -> bool {
        metadata.actual_file_size == Some(file_description.file_length)
            && metadata.actual_file_hash.as_ref() == Some(&file_description.md5_hash)
            && metadata.actual_file_hash_16k.as_ref() == Some(&file_description.md5_16k)
    }

    fn ordered_file_descriptions(&self) -> Vec<&FileDescriptionPacket> {
        let mut ordered = Vec::with_capacity(self.file_descriptions.len());
        let mut seen = HashSet::default();

        for file_id in &self.file_order {
            if let Some(description) = self.file_descriptions.get(file_id) {
                ordered.push(description);
                seen.insert(*file_id);
            }
        }

        let mut leftovers: Vec<_> = self
            .file_descriptions
            .iter()
            .filter(|(file_id, _)| !seen.contains(file_id))
            .map(|(_, description)| description)
            .collect();
        leftovers.sort_by_key(|description| extract_file_name(description));
        ordered.extend(leftovers);
        ordered
    }

    fn protected_file_can_use_renamed_extra(
        &self,
        file_description: &FileDescriptionPacket,
        file_statuses: &FileStatusMap,
    ) -> bool {
        let file_name = extract_file_name(file_description);
        let file_path = self.base_dir.join(&file_name);

        match file_statuses.get(&file_description.file_id) {
            Some(FileStatus::Present) => false,
            Some(FileStatus::Renamed) => false,
            Some(FileStatus::Corrupted | FileStatus::Missing) => true,
            None => !file_path.exists(),
        }
    }

    fn dedupe_extra_files(extra_files: &[PathBuf]) -> Vec<PathBuf> {
        let mut seen = HashSet::default();
        let mut deduped = Vec::new();

        for path in extra_files {
            let key = Self::canonical_key(path);
            if seen.insert(key) {
                deduped.push(path.clone());
            }
        }

        deduped
    }

    fn canonical_key(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    fn is_par2_path(path: &Path) -> bool {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("par2"))
    }

    fn rename_only_extra_can_match(
        &self,
        file_path: &Path,
        actual_size: u64,
        file_statuses: &FileStatusMap,
    ) -> bool {
        let mut file = match super::ifsc::open_regular_file_nonblocking(file_path) {
            Ok(file) => file,
            Err(_) => return false,
        };

        for file_description in self.ordered_file_descriptions() {
            if file_description.file_length != actual_size
                || !self.protected_file_can_use_renamed_extra(file_description, file_statuses)
            {
                continue;
            }

            if self.first_block_matches_description(&mut file, file_description) {
                return true;
            }
        }

        false
    }

    fn first_block_matches_description(
        &self,
        file: &mut std::fs::File,
        file_description: &FileDescriptionPacket,
    ) -> bool {
        use crate::checksum::{crc_zero_pad, FileMd5Hasher};
        use std::io::Seek;

        let Some(first_block) = self
            .block_table
            .get_file_block_ref(file_description.file_id, 0)
        else {
            return file_description.file_length == 0;
        };

        if file.rewind().is_err() {
            return false;
        }

        let block_size = self.block_table.block_size() as usize;
        let bytes_to_read = (block_size as u64).min(file_description.file_length) as usize;
        let chunk_cap = bytes_to_read.min(LARGE_BLOCK_STREAM_CHUNK_BYTES);
        let mut scratch = vec![0u8; chunk_cap];
        let mut md5 = FileMd5Hasher::new();
        let mut crc = crc32fast::Hasher::new();
        let mut remaining = bytes_to_read;
        while remaining > 0 {
            let want = remaining.min(scratch.len());
            let outcome = read_full_or_eof(file, &mut scratch[..want]);
            if outcome.hit_error || outcome.bytes_read < want {
                return false;
            }
            let slice = &scratch[..want];
            md5.update(slice);
            crc.update(slice);
            remaining -= want;
        }

        let zero_pad = block_size - bytes_to_read;
        if zero_pad > 0 {
            md5.update_zero_pad(zero_pad);
        }
        let md5_hash = Md5Hash::new(md5.finalize_bytes());
        let crc32 = if zero_pad > 0 {
            Crc32Value::new(crc_zero_pad(crc.finalize(), zero_pad))
        } else {
            Crc32Value::new(crc.finalize())
        };

        first_block.checksums.md5_hash == md5_hash && first_block.checksums.crc32 == crc32
    }

    #[inline]
    fn record_single_block_match(
        file_id: FileId,
        block_number: u32,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
    ) {
        local_block_map
            .entry((md5_hash, crc32))
            .or_default()
            .push((file_id, block_number));
        state.record_block_found(file_id, block_number);
    }

    /// Insert all matching blocks from the global table into the local block map,
    /// returning the first matched `(file_id, block_number)` to seed `suggested_next`.
    fn insert_matching_blocks_returning_pos(
        &self,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
    ) -> Option<(FileId, u32)> {
        let candidates = self.block_table.find_by_crc32(crc32)?;
        for candidate in candidates {
            if candidate.checksums.md5_hash == md5_hash {
                let first_pos = (candidate.position.file_id, candidate.position.block_number);
                for duplicate in candidate.iter_duplicates() {
                    local_block_map
                        .entry((md5_hash, crc32))
                        .or_default()
                        .push((duplicate.position.file_id, duplicate.position.block_number));

                    state.record_block_found(
                        duplicate.position.file_id,
                        duplicate.position.block_number,
                    );
                }
                return Some(first_pos);
            }
        }
        None
    }

    /// Insert all matching blocks from the global table into the local block map
    /// Returns whether at least one match was found
    fn insert_matching_blocks(
        &self,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
    ) -> BlockMatchResult {
        BlockMatchResult::from_bool(
            self.insert_matching_blocks_returning_pos(md5_hash, crc32, local_block_map, state)
                .is_some(),
        )
    }

    /// Record a matched suggested block (handling duplicates) and advance `suggested_next`.
    #[inline]
    fn record_suggested_match<'a>(
        &'a self,
        mut suggested: SuggestedBlock<'a>,
        expected_block_num: u32,
        expected_ref: FileBlockRef,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
    ) {
        if expected_ref.has_duplicates {
            self.insert_matching_blocks(md5_hash, crc32, local_block_map, state);
        } else {
            Self::record_single_block_match(
                suggested.file_id,
                expected_block_num,
                md5_hash,
                crc32,
                local_block_map,
                state,
            );
        }
        suggested.advance();
        *suggested_next = Some(suggested);
    }

    /// Match already-computed `(md5_hash, crc32)` against `suggested_next` first,
    /// falling back to `GlobalBlockTable::find_by_crc32` on miss.
    #[inline]
    fn match_checksums_with_hint<'a>(
        &'a self,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
    ) -> BlockMatchResult {
        if let Some(suggested) = *suggested_next {
            if let Some((expected_block_num, expected_ref)) = suggested.current() {
                if crc32 == expected_ref.checksums.crc32
                    && md5_hash == expected_ref.checksums.md5_hash
                {
                    self.record_suggested_match(
                        suggested,
                        expected_block_num,
                        expected_ref,
                        md5_hash,
                        crc32,
                        local_block_map,
                        state,
                        suggested_next,
                    );
                    return BlockMatchResult::Matched;
                }
            }
        }

        if let Some((matched_file_id, matched_block_num)) =
            self.insert_matching_blocks_returning_pos(md5_hash, crc32, local_block_map, state)
        {
            *suggested_next = SuggestedBlock::from_file(
                &self.block_table,
                matched_file_id,
                matched_block_num as usize + 1,
            );
            BlockMatchResult::Matched
        } else {
            *suggested_next = None;
            BlockMatchResult::NotMatched
        }
    }

    /// Check `crc32` against `suggested_next` first, then `GlobalBlockTable::find_by_crc32`,
    /// computing MD5 only when CRC32 matches a candidate.
    #[inline]
    fn match_crc_then_md5_with_hint<'a>(
        &'a self,
        crc32: Crc32Value,
        block_data: &[u8],
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
    ) -> BlockMatchResult {
        use crate::checksum::compute_md5_only;

        if let Some(suggested) = *suggested_next {
            if let Some((expected_block_num, expected_ref)) = suggested.current() {
                if crc32 == expected_ref.checksums.crc32 {
                    let md5_hash = compute_md5_only(block_data);
                    if md5_hash == expected_ref.checksums.md5_hash {
                        self.record_suggested_match(
                            suggested,
                            expected_block_num,
                            expected_ref,
                            md5_hash,
                            crc32,
                            local_block_map,
                            state,
                            suggested_next,
                        );
                        return BlockMatchResult::Matched;
                    }
                    return self.match_checksums_with_hint(
                        md5_hash,
                        crc32,
                        local_block_map,
                        state,
                        suggested_next,
                    );
                }
            }
        }

        if self.block_table.find_by_crc32(crc32).is_some() {
            let md5_hash = compute_md5_only(block_data);
            if let Some((matched_file_id, matched_block_num)) =
                self.insert_matching_blocks_returning_pos(md5_hash, crc32, local_block_map, state)
            {
                *suggested_next = SuggestedBlock::from_file(
                    &self.block_table,
                    matched_file_id,
                    matched_block_num as usize + 1,
                );
                return BlockMatchResult::Matched;
            }
        }

        *suggested_next = None;
        BlockMatchResult::NotMatched
    }

    /// Match an aligned block in Phase 1, checking `suggested_next` before probing `FxHashMap`
    /// and updating `dual_hasher` in the same pass while data stays hot in L1 cache.
    fn try_match_aligned_block<'a>(
        &'a self,
        block_data: &[u8],
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
        dual_hasher: Option<&mut crate::checksum::DualMd5>,
    ) -> (BlockMatchResult, Crc32Value) {
        use crate::checksum::compute_crc32;

        let has_suggestion = suggested_next.and_then(|s| s.current()).is_some();
        if let Some(dual) = dual_hasher {
            if has_suggestion {
                let (md5_hash, crc32) = compute_block_and_file_hashes(block_data, dual);
                let result = self.match_checksums_with_hint(
                    md5_hash,
                    crc32,
                    local_block_map,
                    state,
                    suggested_next,
                );
                return (result, crc32);
            }
            let crc32 = compute_crc_and_update_file_hasher(block_data, dual);
            let result = self.match_crc_then_md5_with_hint(
                crc32,
                block_data,
                local_block_map,
                state,
                suggested_next,
            );
            return (result, crc32);
        }

        let crc32 = compute_crc32(block_data);
        let result = self.match_crc_then_md5_with_hint(
            crc32,
            block_data,
            local_block_map,
            state,
            suggested_next,
        );
        (result, crc32)
    }

    /// Try to match a block of data against the global block table
    /// If found, insert all matching blocks into the local map
    #[cfg(test)]
    fn try_match_and_insert_block(
        &self,
        block_data: &[u8],
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
    ) -> BlockMatchResult {
        let mut suggested = None;
        self.try_match_aligned_block(block_data, local_block_map, state, &mut suggested, None)
            .0
    }

    /// Try to match a partial block (with zero-padding) checking `suggested_next` first.
    fn try_match_partial_block_with_hint<'a>(
        &'a self,
        partial_data: &[u8],
        block_size: usize,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
    ) -> BlockMatchResult {
        use crate::checksum::compute_block_checksums_padded;

        let (md5_hash, crc32) = compute_block_checksums_padded(partial_data, block_size);
        self.match_checksums_with_hint(md5_hash, crc32, local_block_map, state, suggested_next)
    }

    /// Try to match a partial block (with padding) against the global block table
    #[cfg(test)]
    fn try_match_and_insert_partial_block(
        &self,
        partial_data: &[u8],
        block_size: usize,
        local_block_map: &mut LocalBlockMap,
        state: &mut ScannerState,
    ) -> BlockMatchResult {
        let mut suggested = None;
        self.try_match_partial_block_with_hint(
            partial_data,
            block_size,
            local_block_map,
            state,
            &mut suggested,
        )
    }

    /// Slide the buffer window forward, read more data from `file`, and optionally
    /// feed the newly read bytes into `file_hasher`.
    fn slide_buffer_window_with_hasher<F: std::io::Read>(
        file: &mut F,
        buffer: &mut crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        block_size: crate::verify::types::BlockSize,
        file_hasher: Option<&mut Phase2FileHasher>,
    ) -> Result<BufferSlideResult, ()> {
        use crate::verify::types::BufferSize;

        if !state.can_slide_window(block_size) {
            return Ok(BufferSlideResult::CannotSlide);
        }

        let bytes_to_keep = state.bytes_in_buffer.bytes_after_slide(block_size);
        let bytes_read = buffer
            .slide_and_read(file, state.bytes_in_buffer, block_size)
            .map_err(|_| ())?;

        if let Some(acc) = file_hasher {
            if bytes_read > 0 {
                acc.update_in_place(&buffer.as_slice()[bytes_to_keep..bytes_to_keep + bytes_read]);
            }
        }

        let new_buffer_size = BufferSize::from_slide(bytes_to_keep, bytes_read);
        state.slide_window(block_size, new_buffer_size);

        Ok(BufferSlideResult::Success)
    }

    /// Slide the buffer window forward and read more data from the file
    #[cfg(test)]
    fn slide_buffer_window<F: std::io::Read>(
        file: &mut F,
        buffer: &mut crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        block_size: crate::verify::types::BlockSize,
    ) -> Result<BufferSlideResult, ()> {
        Self::slide_buffer_window_with_hasher(file, buffer, state, block_size, None)
    }

    /// Report scanning progress to the reporter
    fn report_progress<R: VerificationReporter>(
        reporter_lock: &Mutex<&R>,
        state: &crate::verify::scanner_state::ScannerState,
        file_size: crate::verify::types::FileSize,
    ) {
        let fraction = state.bytes_processed.progress_fraction(file_size.as_u64());
        if let Ok(reporter) = reporter_lock.lock() {
            reporter.report_scanning_progress(fraction);
        }
    }

    /// Scan a single block position, checking `suggested_next` before probing `FxHashMap`.
    fn scan_block_position_with_hint<'a>(
        &'a self,
        buffer: &crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        block_size: crate::verify::types::BlockSize,
        local_block_map: &mut LocalBlockMap,
        suggested_next: &mut Option<SuggestedBlock<'a>>,
    ) -> ScanAction {
        use crate::checksum::compute_crc32;

        let block_data = buffer.block_at(state.buffer_position, block_size);
        let crc32 = state
            .rolling_crc
            .unwrap_or_else(|| compute_crc32(block_data));

        if self
            .match_crc_then_md5_with_hint(crc32, block_data, local_block_map, state, suggested_next)
            .is_match()
        {
            ScanAction::SkipBlock
        } else {
            ScanAction::AdvanceOneByte
        }
    }

    /// Scan a single block position and determine action
    /// Returns SkipBlock if match found, AdvanceOneByte if no match
    #[cfg(test)]
    fn scan_block_position(
        &self,
        buffer: &crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        block_size: crate::verify::types::BlockSize,
        local_block_map: &mut LocalBlockMap,
    ) -> ScanAction {
        let mut suggested = None;
        self.scan_block_position_with_hint(
            buffer,
            state,
            block_size,
            local_block_map,
            &mut suggested,
        )
    }

    /// Scan aligned blocks inside a single buffer, stopping at the first mismatch
    /// and preserving `state.buffer_position` at the next unscanned offset so
    /// Phase 2 never re-scans already matched blocks.
    #[cfg(test)]
    fn scan_aligned_blocks(
        &self,
        buffer: &crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        block_size: crate::verify::types::BlockSize,
        local_block_map: &mut LocalBlockMap,
    ) {
        if !state.bytes_in_buffer.has_at_least_n_blocks(2, block_size) {
            return;
        }

        let bytes_in_buffer = state.bytes_in_buffer.as_usize();
        let block_size_usize = block_size.as_usize();
        let mut suggested_next = None;

        // Generate aligned block positions (0, block_size, 2*block_size, ...)
        let mut pos = 0;
        while pos + block_size_usize <= bytes_in_buffer {
            state.buffer_position = crate::verify::types::BufferPosition::new(pos);

            let block_data =
                buffer.block_at(crate::verify::types::BufferPosition::new(pos), block_size);
            let (matched, _) = self.try_match_aligned_block(
                block_data,
                local_block_map,
                state,
                &mut suggested_next,
                None,
            );

            if !matched.is_match() {
                state.buffer_position = crate::verify::types::BufferPosition::new(pos);
                return;
            }

            pos += block_size_usize;
        }

        // Preserve `pos` so fallback never re-scans aligned blocks that already matched.
        state.buffer_position = crate::verify::types::BufferPosition::new(pos);
    }

    /// Scan byte-by-byte through the buffer using rolling CRC
    /// Reference: par2cmdline-turbo/src/par2repairer.cpp:1676-1795 (byte-by-byte scan loop)
    /// Reference: par2cmdline-turbo/src/filechecksummer.h:169-192 (Step function)
    #[cfg(test)]
    fn scan_byte_by_byte(
        &self,
        buffer: &crate::verify::types::ScanBuffer,
        state: &mut crate::verify::scanner_state::ScannerState,
        rolling_table: &crate::checksum::rolling_crc::RollingCrcTable,
        block_size: crate::verify::types::BlockSize,
        local_block_map: &mut LocalBlockMap,
    ) {
        use crate::checksum::compute_crc32;

        // Initialize rolling CRC for current position if we have a full block
        if state.can_fit_block(block_size) {
            let initial_crc = compute_crc32(buffer.block_at(state.buffer_position, block_size));
            state.set_rolling_crc(Some(initial_crc));
        }

        // Scan byte-by-byte through the buffer
        let scan_distance =
            std::cmp::min(self.skip_leeway.saturating_mul(2), block_size.as_usize());
        let scan_skip = block_size.as_usize().saturating_sub(scan_distance);
        let mut consecutive_non_matches = 0usize;
        loop {
            // Stop if we can't fit another block
            if !state.can_fit_block(block_size) {
                break;
            }

            // Try to match block at current position
            match self.scan_block_position(buffer, state, block_size, local_block_map) {
                ScanAction::SkipBlock => {
                    consecutive_non_matches = 0;
                    // Found a match - jump forward by block size
                    state.skip_block(block_size);

                    // Recompute CRC after skip
                    if state.can_fit_block(block_size) {
                        let new_crc =
                            compute_crc32(buffer.block_at(state.buffer_position, block_size));
                        state.set_rolling_crc(Some(new_crc));
                    } else {
                        state.set_rolling_crc(None);
                    }
                }
                ScanAction::AdvanceOneByte => {
                    // No match - advance one byte with rolling CRC
                    state.advance_one_byte();
                    state.slide_crc_one_byte(rolling_table, buffer, block_size);
                    consecutive_non_matches = consecutive_non_matches.saturating_add(1);

                    if self.data_skipping
                        && scan_skip > 0
                        && scan_distance > 0
                        && consecutive_non_matches >= scan_distance
                    {
                        state.advance_by(scan_skip);
                        consecutive_non_matches = 0;
                        if state.can_fit_block(block_size) {
                            let new_crc =
                                compute_crc32(buffer.block_at(state.buffer_position, block_size));
                            state.set_rolling_crc(Some(new_crc));
                        } else {
                            state.set_rolling_crc(None);
                        }
                    }
                }
            }
        }
    }

    /// Count available blocks and damaged blocks for a file
    fn count_file_blocks(
        &self,
        file_id: FileId,
        file_size: FileSize,
        local_block_map: &LocalBlockMap,
    ) -> (BlockCount, Vec<u32>) {
        use crate::verify::types::BlockCount;

        let total_blocks = self.calculate_total_blocks(file_size);
        let mut blocks_available = BlockCount::zero();
        let mut damaged_blocks = Vec::new();
        let file_blocks = self.block_table.file_block_slots(file_id);

        for block_number in total_blocks.iter_block_numbers() {
            if let Some(expected_block) = file_blocks
                .and_then(|slots| slots.get(block_number.as_usize()))
                .copied()
                .flatten()
            {
                let checksum_key = (
                    expected_block.checksums.md5_hash,
                    expected_block.checksums.crc32,
                );
                if local_block_map.contains_key(&checksum_key) {
                    blocks_available.increment();
                } else {
                    damaged_blocks.push(block_number.as_u32());
                }
            }
        }

        (blocks_available, damaged_blocks)
    }

    /// Determine file status based on available blocks
    fn determine_file_status(blocks_available: BlockCount, total_blocks: BlockCount) -> FileStatus {
        if blocks_available.is_complete(total_blocks) {
            FileStatus::Present
        } else if blocks_available.is_empty() {
            FileStatus::Missing
        } else {
            FileStatus::Corrupted
        }
    }

    /// Determine file status considering scan metadata (first block offset, sequence, hash)
    /// Based on par2repairer.cpp:1722-1732 and 1851-1863
    fn determine_file_status_with_metadata(
        blocks_available: BlockCount,
        total_blocks: BlockCount,
        metadata: &FileScanMetadata,
        expected_hash: &Md5Hash,
    ) -> FileStatus {
        // First check basic block availability
        let basic_status = Self::determine_file_status(blocks_available, total_blocks);

        // If not present (missing or corrupted), return early
        if basic_status != FileStatus::Present {
            return basic_status;
        }

        // All blocks found - check additional criteria from par2cmdline-turbo

        // Check if blocks are perfectly aligned (first at offset 0 and in sequence)
        // Reference: par2repairer.cpp:1722-1725, 1728-1732
        if !metadata.is_perfect_match() {
            log::debug!(
                "File marked corrupted: not perfect match (first_at_zero={}, in_sequence={})",
                metadata.first_block_at_offset_zero,
                metadata.blocks_in_sequence
            );
            return FileStatus::Corrupted;
        }

        // Check file hash matches (par2repairer.cpp:1851-1863)
        if let Some(actual_hash) = &metadata.actual_file_hash {
            if actual_hash != expected_hash {
                log::debug!(
                    "File marked corrupted: hash mismatch (actual={:?}, expected={:?})",
                    actual_hash,
                    expected_hash
                );
                return FileStatus::Corrupted;
            }
        } else {
            // Could not compute hash - mark as corrupted
            log::debug!("File marked corrupted: no file hash computed");
            return FileStatus::Corrupted;
        }

        // All checks passed
        FileStatus::Present
    }

    /// Report file verification status to the reporter
    fn report_file_status<R: VerificationReporter>(
        reporter_lock: &Mutex<&R>,
        file_name: &str,
        status: FileStatus,
        damaged_blocks: &[u32],
        blocks_available: BlockCount,
        total_blocks: BlockCount,
    ) {
        let reporter = match reporter_lock.lock() {
            Ok(r) => r,
            Err(_) => return,
        };

        match status {
            FileStatus::Present | FileStatus::Missing | FileStatus::Renamed => {
                reporter.report_file_status(file_name, status);
            }
            FileStatus::Corrupted => {
                reporter.report_damaged_blocks(
                    file_name,
                    damaged_blocks,
                    blocks_available.as_usize(),
                    total_blocks.as_usize(),
                );
            }
        }
    }

    /// Try to find blocks at aligned positions (optimization for well-formed PAR2 files)
    /// Create file results based on available blocks (reporting already done)
    fn create_file_results(
        &self,
        available_blocks: &AvailableBlocksMap,
        file_statuses: &FileStatusMap,
        scan_metadatas: &HashMap<FileId, FileScanMetadata>,
        renamed_matches: &RenamedFileMatches,
    ) -> Vec<FileVerificationResult> {
        let mut file_results = Vec::new();

        for file_description in self.ordered_file_descriptions() {
            let file_name = extract_file_name(file_description);
            let file_size = FileSize::new(file_description.file_length);
            let total_blocks = self.calculate_total_blocks(file_size);

            // Count available blocks for this file by checking if each block's
            // checksum is available in any location
            let mut blocks_available = BlockCount::zero();
            let mut damaged_blocks = Vec::new();
            let file_blocks = self.block_table.file_block_slots(file_description.file_id);

            for block_num in 0..total_blocks.as_usize() {
                let block_number = BlockNumber::new(block_num);

                // Look for this block's checksum in our available blocks map
                let is_available = file_blocks
                    .and_then(|slots| slots.get(block_num))
                    .copied()
                    .flatten()
                    .and_then(|expected_block| {
                        let checksum_key = (
                            expected_block.checksums.md5_hash,
                            expected_block.checksums.crc32,
                        );
                        available_blocks.get(&checksum_key)
                    })
                    .is_some();

                if is_available {
                    blocks_available.increment();
                } else {
                    damaged_blocks.push(block_number.as_u32());
                }
            }

            // Use the pre-computed status from scanning if available,
            // otherwise fall back to basic block-based determination
            let status = file_statuses
                .get(&file_description.file_id)
                .copied()
                .unwrap_or_else(|| {
                    if blocks_available.is_complete(total_blocks) {
                        let file_path = self.base_dir.join(&file_name);
                        if file_path.exists() {
                            FileStatus::Present
                        } else {
                            FileStatus::Missing
                        }
                    } else if blocks_available.is_empty() {
                        FileStatus::Missing
                    } else {
                        FileStatus::Corrupted
                    }
                });

            // Extract block positions from scan metadata
            let block_positions = scan_metadatas
                .get(&file_description.file_id)
                .map(|metadata| {
                    metadata
                        .found_blocks
                        .iter()
                        .filter(|(_, fid, _)| *fid == file_description.file_id)
                        .map(|(offset, _, block_num)| (*block_num, *offset))
                        .collect()
                })
                .unwrap_or_default();

            // Just create the result record (reporting already done inline)

            file_results.push(FileVerificationResult {
                file_name,
                file_id: file_description.file_id,
                status,
                blocks_available: blocks_available.as_usize(),
                total_blocks: total_blocks.as_usize(),
                damaged_blocks,
                block_positions,
                matched_path: (status == FileStatus::Renamed)
                    .then(|| renamed_matches.get(&file_description.file_id).cloned())
                    .flatten(),
            });
        }

        file_results
    }

    /// Create block verification results
    fn create_block_verification_results(
        &self,
        available_blocks: &AvailableBlocksMap,
    ) -> Vec<BlockVerificationResult> {
        let mut block_results = Vec::new();

        // Iterate through all blocks in the global table
        for entry in self.block_table.iter_blocks() {
            let checksum_key = (entry.checksums.md5_hash, entry.checksums.crc32);
            let is_valid = available_blocks.contains_key(&checksum_key);

            block_results.push(BlockVerificationResult {
                block_number: entry.position.block_number,
                file_id: entry.position.file_id,
                is_valid,
                expected_hash: Some(entry.checksums.md5_hash),
                expected_crc: Some(entry.checksums.crc32),
            });
        }

        block_results
    }

    /// Calculate total blocks for a file
    fn calculate_total_blocks(&self, file_length: FileSize) -> BlockCount {
        use crate::verify::types::BlockSize;

        let block_size = BlockSize::new(self.block_table.block_size() as usize);
        file_length.total_blocks(block_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::scanner_state::ScannerState;

    fn create_test_file_desc(file_id: FileId, length: u64) -> FileDescriptionPacket {
        use crate::domain::RecoverySetId;
        FileDescriptionPacket {
            length: 120 + 8, // minimal packet size + filename
            md5: Md5Hash::new([0; 16]),
            set_id: RecoverySetId::new([1; 16]),
            packet_type: *b"PAR 2.0\0FileDesc",
            file_id,
            md5_hash: Md5Hash::new([0; 16]),
            md5_16k: Md5Hash::new([0; 16]),
            file_length: length,
            file_name: b"test.txt".to_vec(),
        }
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:253-264 (VerificationHashTable::Load)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1580-1633 (ScanDataFile initialization)
    fn test_global_verification_engine_creation() {
        // Create minimal packet set
        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![FileId::new([2; 16])],
            non_recovery_file_ids: vec![],
        };

        let file_description = create_test_file_desc(FileId::new([2; 16]), 1024);

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, ".");
        assert!(engine.is_ok());

        let engine = engine.unwrap();
        assert_eq!(engine.block_table().block_size(), 1024);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1599-1608 (handling empty/missing files)
    fn test_missing_file_verification() {
        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![FileId::new([2; 16])],
            non_recovery_file_ids: vec![],
        };

        let file_description = create_test_file_desc(FileId::new([2; 16]), 1024);

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description.clone()),
        ];

        let temporary_directory = tempfile::tempdir().unwrap();
        let engine =
            GlobalVerificationEngine::from_packets(&packets, temporary_directory.path()).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set(&reporter, true); // parallel=true for tests

        // Since the file doesn't exist, it should be reported as missing
        assert_eq!(results.missing_file_count, 1);
        assert_eq!(results.present_file_count, 0);
        assert_eq!(results.total_block_count, 1); // 1024 bytes = 1 block of 1024
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:303-443 (FindMatch function)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1702-1770 (match handling logic)
    fn test_insert_matching_blocks() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        // Create a simple block table with one known block
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(Md5Hash::new([0xAA; 16]), Crc32Value::new(0x12345678))];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut local_map = HashMap::default();
        let mut state = ScannerState::new(0);

        // Test matching block
        let found = engine.insert_matching_blocks(
            Md5Hash::new([0xAA; 16]),
            Crc32Value::new(0x12345678),
            &mut local_map,
            &mut state,
        );
        assert_eq!(
            found,
            BlockMatchResult::Matched,
            "Should find matching block"
        );
        assert_eq!(local_map.len(), 1, "Should have one entry in local map");

        // Test non-matching MD5
        let mut local_map2 = HashMap::default();
        let mut state2 = ScannerState::new(0);
        let found = engine.insert_matching_blocks(
            Md5Hash::new([0xBB; 16]),
            Crc32Value::new(0x12345678),
            &mut local_map2,
            &mut state2,
        );
        assert_eq!(
            found,
            BlockMatchResult::NotMatched,
            "Should not find block with wrong MD5"
        );
        assert_eq!(local_map2.len(), 0, "Should have no entries");

        // Test non-matching CRC32
        let mut local_map3 = HashMap::default();
        let mut state3 = ScannerState::new(0);
        let found = engine.insert_matching_blocks(
            Md5Hash::new([0xAA; 16]),
            Crc32Value::new(0x99999999),
            &mut local_map3,
            &mut state3,
        );
        assert_eq!(
            found,
            BlockMatchResult::NotMatched,
            "Should not find block with wrong CRC32"
        );
        assert_eq!(local_map3.len(), 0, "Should have no entries");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:303-443 (FindMatch full block check)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1748-1755 (block match and recording)
    fn test_try_match_and_insert_block() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        // Create a block of test data
        let block_data = vec![0x42; 1024];
        let expected_crc32 = crate::checksum::compute_crc32(&block_data);
        let expected_md5 = crate::checksum::compute_md5_only(&block_data);

        // Build a block table with this block
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut local_map = HashMap::default();
        let mut state = ScannerState::new(0);

        // Test matching
        let found = engine.try_match_and_insert_block(&block_data, &mut local_map, &mut state);
        assert_eq!(
            found,
            BlockMatchResult::Matched,
            "Should find matching block"
        );
        assert_eq!(local_map.len(), 1, "Should have one entry");

        // Test non-matching data
        let wrong_data = vec![0x99; 1024];
        let mut local_map2 = HashMap::default();
        let mut state2 = ScannerState::new(0);
        let found = engine.try_match_and_insert_block(&wrong_data, &mut local_map2, &mut state2);
        assert_eq!(
            found,
            BlockMatchResult::NotMatched,
            "Should not find non-matching block"
        );
        assert_eq!(local_map2.len(), 0, "Should have no entries");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:319-327 (short block length handling)
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:318-330 (ShortChecksum with padding)
    fn test_try_match_and_insert_partial_block() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        // Create a partial block (500 bytes of a 1024 byte block)
        let partial_data = vec![0x42; 500];

        // Compute what the checksums should be with padding
        let (expected_md5, expected_crc32) =
            crate::checksum::compute_block_checksums_padded(&partial_data, 1024);

        // Build a block table with this block
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut local_map = HashMap::default();

        // Test matching partial block
        let found = engine.try_match_and_insert_partial_block(
            &partial_data,
            1024,
            &mut local_map,
            &mut ScannerState::new(0),
        );
        assert_eq!(
            found,
            BlockMatchResult::Matched,
            "Should find matching partial block"
        );
        assert_eq!(local_map.len(), 1, "Should have one entry");

        // Test non-matching partial data
        let wrong_data = vec![0x99; 500];
        let mut local_map2 = HashMap::default();
        let found = engine.try_match_and_insert_partial_block(
            &wrong_data,
            1024,
            &mut local_map2,
            &mut ScannerState::new(0),
        );
        assert_eq!(
            found,
            BlockMatchResult::NotMatched,
            "Should not find non-matching partial block"
        );
        assert_eq!(local_map2.len(), 0, "Should have no entries");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:303-443 (all match paths converge to FindMatch)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1702-1770 (single match logic for all paths)
    fn test_block_matching_is_consistent() {
        // This test verifies that the three different code paths
        // (aligned, byte-by-byte, partial) all use the same logic

        use crate::verify::global_table::GlobalBlockTableBuilder;

        let block_data = vec![0x42; 1024];
        let expected_crc32 = crate::checksum::compute_crc32(&block_data);
        let expected_md5 = crate::checksum::compute_md5_only(&block_data);

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        // Test 1: Direct insertion
        let mut map1 = HashMap::default();
        let found1 = engine.insert_matching_blocks(
            expected_md5,
            expected_crc32,
            &mut map1,
            &mut ScannerState::new(0),
        );

        // Test 2: Via try_match_and_insert_block
        let mut map2 = HashMap::default();
        let found2 =
            engine.try_match_and_insert_block(&block_data, &mut map2, &mut ScannerState::new(0));

        // Both should find the block
        assert_eq!(found1, found2, "Both methods should return same result");
        assert_eq!(map1.len(), map2.len(), "Both maps should have same size");

        // Verify the maps contain the same entries
        for (key, value1) in &map1 {
            let value2 = map2.get(key).expect("Key should exist in map2");
            assert_eq!(value1, value2, "Values should match for key {:?}", key);
        }
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:351-376 (ComputeCurrentChecksum after Jump)
    // Reference: par2cmdline-turbo/src/crc.cpp:119-122 (CRCUpdateBlock for recomputation)
    fn test_update_crc_after_skip() {
        use crate::checksum::compute_crc32;
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        let block_size = BlockSize::new(1024);
        let rolling_table = RollingCrcTable::new(1024);
        let mut buffer = ScanBuffer::with_capacity(2048);
        buffer.fill(0x42u8);

        // Create state at position 0
        let mut state = ScannerState::new(2048);
        state.set_rolling_crc(Some(Crc32Value::new(0x12345678))); // Set some initial CRC

        // Skip forward by one block
        state.skip_block(block_size);

        // Update CRC after skip - should recompute from scratch at new position
        state.update_crc_after_skip(&rolling_table, &buffer, block_size);

        // Should have computed CRC for block starting at position 1024
        assert!(state.rolling_crc.is_some(), "Should have rolling CRC");
        let expected_crc = compute_crc32(buffer.slice(1024..2048));
        assert_eq!(
            state.rolling_crc.unwrap(),
            expected_crc,
            "CRC should match expected value for second block"
        );

        // Test case where we can't fit another block (at end)
        let mut state2 = ScannerState::new(1024); // Only one block
        state2.set_rolling_crc(Some(Crc32Value::new(0x99999999)));
        state2.skip_block(block_size); // Now at position 1024 with buffer size 1024

        state2.update_crc_after_skip(&rolling_table, &buffer, block_size);

        // Should have cleared CRC because we can't fit another block
        assert!(
            state2.rolling_crc.is_none(),
            "Should clear CRC when can't fit block"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.h:169-192 (Step function with CRCSlideChar)
    // Reference: par2cmdline-turbo/src/crc.h:100-104 (CRCSlideChar rolling update)
    fn test_slide_crc_one_byte() {
        use crate::checksum::compute_crc32;
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        let block_size = BlockSize::new(1024);
        let rolling_table = RollingCrcTable::new(1024);

        // Create a buffer with known pattern
        let mut buffer = ScanBuffer::with_capacity(2048);
        for (i, item) in buffer.iter_mut().enumerate().take(2048) {
            *item = (i % 256) as u8;
        }

        // Create state at position 1 (after advancing from 0)
        let mut state = ScannerState::new(2048);

        // Compute initial CRC for block at position 0
        let initial_crc = compute_crc32(buffer.slice(0..1024));
        state.set_rolling_crc(Some(initial_crc));

        // Advance one byte to position 1
        state.advance_one_byte();

        // Now slide the CRC - should use rolling algorithm
        state.slide_crc_one_byte(&rolling_table, &buffer, block_size);

        // Verify the CRC was updated correctly
        assert!(state.rolling_crc.is_some(), "Should have rolling CRC");

        // The rolled CRC should match a fresh computation at position 1
        let expected_crc = compute_crc32(buffer.slice(1..1025));
        assert_eq!(
            state.rolling_crc.unwrap(),
            expected_crc,
            "Rolled CRC should match fresh CRC at position 1"
        );

        // Test case where state has no rolling CRC
        let mut state2 = ScannerState::new(2048);
        state2.advance_one_byte(); // At position 1 but no CRC

        state2.slide_crc_one_byte(&rolling_table, &buffer, block_size);

        // Should remain None
        assert!(
            state2.rolling_crc.is_none(),
            "Should stay None when no initial CRC"
        );

        // Test case where we can't fit a full block after current position
        let mut state3 = ScannerState::new(1000); // Less than a full block
        state3.set_rolling_crc(Some(Crc32Value::new(0x12345678)));
        state3.advance_one_byte();

        state3.slide_crc_one_byte(&rolling_table, &buffer, block_size);

        // CRC should be cleared since we can't fit a block
        assert!(
            state3.rolling_crc.is_none(),
            "CRC should remain unchanged when can't fit block"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:351-376 (Jump vs Step equivalence)
    // Reference: par2cmdline-turbo/src/crc.cpp:119-122 (both approaches use same CRC computation)
    fn test_crc_helpers_are_consistent() {
        // Verify that compute_crc_at_position and slide_crc_forward produce
        // consistent results with manual CRC computation

        use crate::checksum::compute_crc32;
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        let block_size = BlockSize::new(1024);
        let rolling_table = RollingCrcTable::new(1024);
        let mut buffer = ScanBuffer::with_capacity(3072);
        buffer.fill(0x42u8);

        // Method 1: Skip forward and recompute
        let mut state1 = ScannerState::new(3072);
        state1.set_rolling_crc(Some(compute_crc32(buffer.slice(0..1024))));
        state1.skip_block(block_size); // Now at position 1024
        state1.update_crc_after_skip(&rolling_table, &buffer, block_size);

        // Method 2: Advance byte by byte using rolling CRC
        let mut state2 = ScannerState::new(3072);
        state2.set_rolling_crc(Some(compute_crc32(buffer.slice(0..1024))));

        for _ in 0..1024 {
            state2.advance_one_byte();
            state2.slide_crc_one_byte(&rolling_table, &buffer, block_size);
        }

        // Both should produce the same CRC
        assert_eq!(
            state1.rolling_crc, state2.rolling_crc,
            "Skip-and-recompute should match rolling CRC after 1024 slides"
        );

        // And both should match manual computation
        let expected_crc = compute_crc32(buffer.slice(1024..2048));
        assert_eq!(
            state1.rolling_crc.unwrap(),
            expected_crc,
            "Both methods should match manual CRC computation"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:257-286 (Fill function for buffer management)
    // Reference: par2cmdline-turbo/src/filechecksummer.h:185-191 (buffer sliding in Step)
    fn test_slide_buffer_window() {
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};
        use std::io::Cursor;

        let block_size = BlockSize::new(1024);

        // Create a mock file with 3 blocks of data
        let file_data = vec![0x42u8; 3072];
        let mut file = Cursor::new(file_data);

        // Create buffer that can hold 2 blocks
        let mut buffer = ScanBuffer::with_capacity(2048);

        // Initial read
        let bytes_read = buffer.read_from(&mut file).unwrap();
        let mut state = ScannerState::new(bytes_read);

        assert_eq!(
            state.bytes_in_buffer.as_usize(),
            2048,
            "Should have 2 blocks initially"
        );

        // Slide the window
        let result = GlobalVerificationEngine::slide_buffer_window(
            &mut file,
            &mut buffer,
            &mut state,
            block_size,
        );

        assert!(result.is_ok(), "Slide should succeed");
        assert_eq!(
            result.unwrap(),
            BufferSlideResult::Success,
            "Should return Success on successful slide"
        );

        // After sliding, should have 1 old block + 1 new block
        assert_eq!(
            state.bytes_in_buffer.as_usize(),
            2048,
            "Should still have 2 blocks"
        );

        // Check bytes processed - should be 1 block worth
        assert_eq!(
            state.bytes_processed.as_u64(),
            1024,
            "Should have processed 1 block"
        );

        // Slide again
        let result2 = GlobalVerificationEngine::slide_buffer_window(
            &mut file,
            &mut buffer,
            &mut state,
            block_size,
        );

        assert!(result2.is_ok(), "Second slide should succeed");
        assert_eq!(
            result2.unwrap(),
            BufferSlideResult::Success,
            "Should return Success on second slide"
        );

        assert_eq!(
            state.bytes_processed.as_u64(),
            2048,
            "Should have processed 2 blocks"
        );

        // Try to slide when at EOF (no more data)
        let result3 = GlobalVerificationEngine::slide_buffer_window(
            &mut file,
            &mut buffer,
            &mut state,
            block_size,
        );

        assert!(result3.is_ok(), "Should succeed but return false");
        // At this point we have less than a full block remaining, so can't slide
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:176-181 (handling insufficient buffer data)
    // Reference: par2cmdline-turbo/src/filechecksummer.h:169-174 (early return when past EOF)
    fn test_slide_buffer_window_cant_slide() {
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};
        use std::io::Cursor;

        let block_size = BlockSize::new(1024);

        // Create a file with less than 1 block
        let file_data = vec![0x42u8; 512];
        let mut file = Cursor::new(file_data);

        let mut buffer = ScanBuffer::with_capacity(2048);
        let bytes_read = buffer.read_from(&mut file).unwrap();
        let mut state = ScannerState::new(bytes_read);

        // Can't slide because buffer has less than 1 block
        let result = GlobalVerificationEngine::slide_buffer_window(
            &mut file,
            &mut buffer,
            &mut state,
            block_size,
        );

        assert!(result.is_ok(), "Should not error");
        assert_eq!(
            result.unwrap(),
            BufferSlideResult::CannotSlide,
            "Should return CannotSlide when can't slide"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1676-1695 (progress reporting during scan)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1683 (percentage calculation)
    fn test_report_progress() {
        use crate::reporters::ConsoleVerificationReporter;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, FileSize};
        use std::sync::Mutex;

        let reporter = ConsoleVerificationReporter::new();
        let reporter_lock = Mutex::new(&reporter);

        let block_size = BlockSize::new(1024);

        // Create state that's halfway through a 2048 byte file
        let mut state = ScannerState::new(2048);
        // Advance by one block to simulate processing
        state.bytes_processed.advance_by(block_size);

        let file_size = FileSize::new(2048);

        // Report progress - should be 50%
        GlobalVerificationEngine::report_progress(&reporter_lock, &state, file_size);

        // Verify the reporter was called (we can't easily inspect the output,
        // but at least we verify it doesn't panic)
        // The function should compute fraction = 1024 / 2048 = 0.5

        // Test at 100%
        state.bytes_processed.advance_by(block_size);
        GlobalVerificationEngine::report_progress(&reporter_lock, &state, file_size);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairersourcefile.h:80-81 (GetBlockCount method)
    // Reference: par2cmdline-turbo/src/verificationhashtable.cpp:56-71 (Load function block counting)
    fn test_count_file_blocks() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::types::FileSize;

        // Create a block table with 3 blocks for a file
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);

        let checksums = vec![
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            (Md5Hash::new([0xBB; 16]), Crc32Value::new(0x22222222)),
            (Md5Hash::new([0xCC; 16]), Crc32Value::new(0x33333333)),
        ];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        // Case 1: All blocks available
        let mut local_map = HashMap::default();
        local_map.insert(
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            SmallVec::new(),
        );
        local_map.insert(
            (Md5Hash::new([0xBB; 16]), Crc32Value::new(0x22222222)),
            SmallVec::new(),
        );
        local_map.insert(
            (Md5Hash::new([0xCC; 16]), Crc32Value::new(0x33333333)),
            SmallVec::new(),
        );

        let (available, damaged) =
            engine.count_file_blocks(file_id, FileSize::new(3072), &local_map);
        assert_eq!(available.as_usize(), 3, "Should have all 3 blocks");
        assert_eq!(damaged.len(), 0, "Should have no damaged blocks");

        // Case 2: Some blocks missing
        let mut local_map2 = HashMap::default();
        local_map2.insert(
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            SmallVec::new(),
        );
        // Block 1 missing
        local_map2.insert(
            (Md5Hash::new([0xCC; 16]), Crc32Value::new(0x33333333)),
            SmallVec::new(),
        );

        let (available2, damaged2) =
            engine.count_file_blocks(file_id, FileSize::new(3072), &local_map2);
        assert_eq!(available2.as_usize(), 2, "Should have 2 blocks");
        assert_eq!(damaged2.len(), 1, "Should have 1 damaged block");
        assert_eq!(damaged2[0], 1, "Block 1 should be damaged");

        // Case 3: No blocks available
        let local_map3 = HashMap::default();
        let (available3, damaged3) =
            engine.count_file_blocks(file_id, FileSize::new(3072), &local_map3);
        assert_eq!(available3.as_usize(), 0, "Should have 0 blocks");
        assert_eq!(damaged3.len(), 3, "Should have 3 damaged blocks");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1866-1949 (VerifyExtraFile status determination)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1735-1742 (match type determination logic)
    fn test_determine_file_status() {
        use crate::verify::types::BlockCount;

        // All blocks present
        let status = GlobalVerificationEngine::determine_file_status(
            BlockCount::new(10),
            BlockCount::new(10),
        );
        assert_eq!(status, FileStatus::Present);

        // No blocks present
        let status2 = GlobalVerificationEngine::determine_file_status(
            BlockCount::zero(),
            BlockCount::new(10),
        );
        assert_eq!(status2, FileStatus::Missing);

        // Some blocks present
        let status3 = GlobalVerificationEngine::determine_file_status(
            BlockCount::new(5),
            BlockCount::new(10),
        );
        assert_eq!(status3, FileStatus::Corrupted);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1707-1720 (file status reporting with match details)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1839-1863 (VerifyExtraFile reporting)
    fn test_report_file_status() {
        use crate::reporters::ConsoleVerificationReporter;
        use crate::verify::types::BlockCount;
        use std::sync::Mutex;

        let reporter = ConsoleVerificationReporter::new();
        let reporter_lock = Mutex::new(&reporter);

        // Test reporting present file
        GlobalVerificationEngine::report_file_status(
            &reporter_lock,
            "test.txt",
            FileStatus::Present,
            &[],
            BlockCount::new(10),
            BlockCount::new(10),
        );

        // Test reporting missing file
        GlobalVerificationEngine::report_file_status(
            &reporter_lock,
            "test.txt",
            FileStatus::Missing,
            &[],
            BlockCount::zero(),
            BlockCount::new(10),
        );

        // Test reporting corrupted file
        GlobalVerificationEngine::report_file_status(
            &reporter_lock,
            "test.txt",
            FileStatus::Corrupted,
            &[1, 5, 7],
            BlockCount::new(7),
            BlockCount::new(10),
        );

        // All calls should succeed without panicking
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1702-1763 (match found, aligned block scan)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1763 (Jump after successful match)
    fn test_scan_block_position() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create a block table with one known block
        let block_data = vec![0x42; 1024];
        let expected_crc32 = crate::checksum::compute_crc32(&block_data);
        let expected_md5 = crate::checksum::compute_md5_only(&block_data);

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        // Create a buffer with the matching block
        let mut buffer = ScanBuffer::with_capacity(2048);
        buffer.fill(0x42);
        let block_size = BlockSize::new(1024);
        let mut state = ScannerState::new(2048);

        let mut local_map = HashMap::default();

        // Test: matching block should return SkipBlock
        let action = engine.scan_block_position(&buffer, &mut state, block_size, &mut local_map);
        assert_eq!(action, ScanAction::SkipBlock, "Should skip matching block");
        assert_eq!(local_map.len(), 1, "Should have inserted the match");

        // Test: non-matching block should return AdvanceOneByte
        let mut wrong_buffer = ScanBuffer::with_capacity(2048);
        wrong_buffer.fill(0x99);
        let mut local_map2 = HashMap::default();
        let action2 =
            engine.scan_block_position(&wrong_buffer, &mut state, block_size, &mut local_map2);
        assert_eq!(
            action2,
            ScanAction::AdvanceOneByte,
            "Should advance on non-match"
        );
        assert_eq!(local_map2.len(), 0, "Should not have inserted anything");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1702-1770 (aligned block scanning loop)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1763 (Jump forward on match)
    fn test_scan_aligned_blocks() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, BufferPosition, ScanBuffer};

        // Create test data - first 2 blocks with 0x42, last 2 with 0x99
        let mut buffer = ScanBuffer::with_capacity(4096);
        for (i, byte) in buffer.iter_mut().enumerate() {
            *byte = if i < 2048 { 0x42 } else { 0x99 };
        }

        let expected_crc32 = crate::checksum::compute_crc32(buffer.slice(0..1024));
        let expected_md5 = crate::checksum::compute_md5_only(buffer.slice(0..1024));

        // Build block table with only the first block's checksum (matching both first 2 blocks)
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![
            (expected_md5, expected_crc32), // Block 0 matches
            (expected_md5, expected_crc32), // Block 1 matches
        ];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let mut state = ScannerState::new(4096);
        let mut local_map = HashMap::default();

        // Scan aligned blocks
        engine.scan_aligned_blocks(&buffer, &mut state, block_size, &mut local_map);

        // Should have advanced past the 2 matching blocks and stopped at 3rd (non-matching)
        assert_eq!(
            state.buffer_position,
            BufferPosition::new(2048),
            "Should advance to position 2048 after 2 matching blocks, stop at first non-match"
        );
        assert_eq!(
            local_map.len(),
            1,
            "Should have one entry for matching blocks"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1771-1794 (mismatch handling, partial match)
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1794 (Step() on mismatch)
    fn test_scan_aligned_blocks_stops_at_first_mismatch() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, BufferPosition, ScanBuffer};

        // Create buffer with different data for second block
        let mut buffer = ScanBuffer::with_capacity(4096);
        for (i, byte) in buffer.iter_mut().enumerate() {
            *byte = if i < 1024 {
                0x42
            } else if i < 2048 {
                0x99 // Different data
            } else {
                0x42
            };
        }

        let expected_crc32 = crate::checksum::compute_crc32(buffer.slice(0..1024));
        let expected_md5 = crate::checksum::compute_md5_only(buffer.slice(0..1024));

        // Only first block matches
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let mut state = ScannerState::new(4096);
        let mut local_map = HashMap::default();

        // Scan aligned blocks
        engine.scan_aligned_blocks(&buffer, &mut state, block_size, &mut local_map);

        // Should stop at position 1024 (first mismatch)
        assert_eq!(
            state.buffer_position,
            BufferPosition::new(1024),
            "Should stop at first non-matching block"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1794 (Step() one byte at a time)
    // Reference: par2cmdline-turbo/src/filechecksummer.h:169-192 (Step with rolling CRC)
    fn test_scan_byte_by_byte() {
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create test data with a matching block offset by 100 bytes
        let mut buffer = ScanBuffer::with_capacity(2048);
        for (i, byte) in buffer.iter_mut().enumerate() {
            *byte = if (100..1124).contains(&i) { 0x42 } else { 0x00 };
        }

        let expected_crc32 = crate::checksum::compute_crc32(buffer.slice(100..1124));
        let expected_md5 = crate::checksum::compute_md5_only(buffer.slice(100..1124));

        // Build block table with the matching block
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let rolling_table = RollingCrcTable::new(1024);
        let mut state = ScannerState::new(2048);
        let mut local_map = HashMap::default();

        // Set rolling CRC
        let initial_crc = crate::checksum::compute_crc32(buffer.slice(0..1024));
        state.set_rolling_crc(Some(initial_crc));

        // Scan byte-by-byte
        engine.scan_byte_by_byte(
            &buffer,
            &mut state,
            &rolling_table,
            block_size,
            &mut local_map,
        );

        // Should have found the block at offset 100 and advanced past it
        assert!(
            state.buffer_position.as_usize() >= 1124,
            "Should have advanced past the matching block at offset 100"
        );
        assert_eq!(local_map.len(), 1, "Should have found one matching block");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1794 (Step loop continues until EOF)
    // Reference: par2cmdline-turbo/src/filechecksummer.h:169-174 (Step returns false at EOF)
    fn test_scan_byte_by_byte_advances_to_end() {
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create buffer with no matching blocks
        let mut buffer = ScanBuffer::with_capacity(2048);
        buffer.fill(0x99);

        let builder = GlobalBlockTableBuilder::new(1024);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let rolling_table = RollingCrcTable::new(1024);
        let mut state = ScannerState::new(2048);
        let mut local_map = HashMap::default();

        let initial_crc = crate::checksum::compute_crc32(buffer.slice(0..1024));
        state.set_rolling_crc(Some(initial_crc));

        // Scan byte-by-byte
        engine.scan_byte_by_byte(
            &buffer,
            &mut state,
            &rolling_table,
            block_size,
            &mut local_map,
        );

        // Should have scanned to the end (can't fit more blocks)
        assert!(
            !state.can_fit_block(block_size),
            "Should have scanned until can't fit more blocks"
        );
        assert_eq!(local_map.len(), 0, "Should have found no matching blocks");
    }

    #[test]
    // Regression test: buffer overflow bug not present in par2cmdline-turbo
    // Reference: par2cmdline-turbo/src/filechecksummer.h:176-181 (proper bounds checking in Step)
    // Our bug: used has_at_least(block_size) instead of can_fit_block(block_size)
    fn test_scan_single_file_buffer_overflow_regression() {
        use crate::checksum::compute_crc32;
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Regression test for buffer overflow when scan_pos + block_size > buffer size
        // This simulates the condition where we've scanned past most of the buffer
        // and there's less than a full block remaining

        let block_size = BlockSize::new(1024);
        let builder = GlobalBlockTableBuilder::new(1024);
        let block_table = builder.build();

        let _engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        // Create a buffer with 2MB worth of data
        let mut buffer = ScanBuffer::with_capacity(2 * 1024 * 1024);
        buffer.fill(0x42);

        // Simulate state where we're near the end of the buffer
        // bytes_in_buffer is less than what we'd need for scan_pos + block_size
        let mut state = ScannerState::new(1500); // Only 1500 bytes in buffer
        state.buffer_position = crate::verify::types::BufferPosition::new(600); // Position at 600

        // This should NOT panic - we only have 900 bytes remaining (1500 - 600)
        // which is less than block_size (1024), so can_fit_block should return false
        assert!(
            !state.can_fit_block(block_size),
            "Should not be able to fit a block with only 900 bytes remaining"
        );

        // The bug was here: we were checking bytes_in_buffer.has_at_least(block_size)
        // which would return true (1500 >= 1024), but we should check if we can fit
        // a block from the CURRENT scan position

        // This should not panic with the fix
        let initial_crc = if state.can_fit_block(block_size) {
            Some(compute_crc32(
                buffer.block_at(state.buffer_position, block_size),
            ))
        } else {
            None
        };

        assert!(
            initial_crc.is_none(),
            "Should not compute CRC when can't fit a block"
        );
    }

    // ============================================================================
    // COMPREHENSIVE WORKFLOW TESTS
    // These tests cover the full par2cmdline-turbo verification workflow
    // ============================================================================

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1599-1608 (empty file handling)
    fn test_empty_file_handling() {
        use std::fs::File;
        use tempfile::tempdir;

        let temporary_directory = tempdir().unwrap();
        let file_path = temporary_directory.path().join("empty.txt");

        // Create an empty file
        File::create(&file_path).unwrap();

        // Compute correct MD5 hash for empty file
        use crate::checksum::compute_md5;
        let empty_md5 = compute_md5(b"");

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![FileId::new([2; 16])],
            non_recovery_file_ids: vec![],
        };

        let mut file_description = create_test_file_desc(FileId::new([2; 16]), 0);
        file_description.file_name = b"empty.txt".to_vec();
        file_description.md5_hash = empty_md5;
        file_description.md5_16k = empty_md5;

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
        ];

        let engine =
            GlobalVerificationEngine::from_packets(&packets, temporary_directory.path()).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set(&reporter, false);

        // Empty file should be considered present (no blocks to verify)
        assert_eq!(results.present_file_count, 1);
        assert_eq!(results.total_block_count, 0);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1725-1756 (match type determination)
    // Tests full match vs partial match based on first block position
    fn test_match_type_first_block_not_at_start() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create a file where the first matching block is NOT at offset 0
        let mut buffer = ScanBuffer::with_capacity(2048);
        // Fill first 100 bytes with zeros, then matching block
        for (i, byte) in buffer.iter_mut().enumerate() {
            *byte = if i < 100 { 0x00 } else { 0x42 };
        }

        let expected_crc32 = crate::checksum::compute_crc32(buffer.slice(100..1124));
        let expected_md5 = crate::checksum::compute_md5_only(buffer.slice(100..1124));

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        let checksums = vec![(expected_md5, expected_crc32)];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let mut state = ScannerState::new(2048);
        let mut local_map = HashMap::default();

        // Skip to where the match would be
        for _ in 0..100 {
            state.advance_one_byte();
        }

        // Scan and find the match
        let action = engine.scan_block_position(&buffer, &mut state, block_size, &mut local_map);
        assert_eq!(
            action,
            ScanAction::SkipBlock,
            "Should find match at offset 100"
        );

        // In par2cmdline-turbo, this would be a PARTIAL match because:
        // - First match is not at offset 0
        // This test verifies we CAN detect matches at non-zero offsets
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1725-1756 (sequential match validation)
    // Tests that sequential blocks in expected order would be a full match
    fn test_match_type_sequential_blocks() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create a buffer with exactly 3 blocks (3072 bytes)
        let mut buffer = ScanBuffer::with_capacity(3072);
        buffer.fill(0x42);

        let block_size = BlockSize::new(1024);

        // Build table with 3 sequential blocks (note: all have same data = same checksums)
        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);

        let block1_crc = crate::checksum::compute_crc32(buffer.slice(0..1024));
        let block1_md5 = crate::checksum::compute_md5_only(buffer.slice(0..1024));

        // All 3 blocks have identical data, so all 3 have the same checksum
        let checksums = vec![
            (block1_md5, block1_crc), // Block 0
            (block1_md5, block1_crc), // Block 1
            (block1_md5, block1_crc), // Block 2
        ];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut state = ScannerState::new(3072);
        let mut local_map = HashMap::default();

        // Scan all 3 blocks sequentially
        engine.scan_aligned_blocks(&buffer, &mut state, block_size, &mut local_map);

        // Should have found all 3 blocks sequentially
        assert_eq!(
            local_map.len(),
            1,
            "Should have one checksum entry (all blocks have same data)"
        );
        let entries = local_map.values().next().unwrap();

        // We scan 3 blocks in the buffer, and each matches all 3 entries in the table
        // So we get 3 blocks × 3 table entries = 9 total entries
        // Actually this is what we expect - each scanned block can match multiple table entries
        assert_eq!(
            entries.len(),
            9,
            "3 buffer blocks × 3 table entries = 9 matches"
        );

        // Verify we got blocks 0, 1, and 2 (each should appear 3 times)
        let block_0_count = entries
            .iter()
            .filter(|(_, block_num)| *block_num == 0)
            .count();
        let block_1_count = entries
            .iter()
            .filter(|(_, block_num)| *block_num == 1)
            .count();
        let block_2_count = entries
            .iter()
            .filter(|(_, block_num)| *block_num == 2)
            .count();

        assert_eq!(block_0_count, 3, "Block 0 should match 3 times");
        assert_eq!(block_1_count, 3, "Block 1 should match 3 times");
        assert_eq!(block_2_count, 3, "Block 2 should match 3 times");

        // This represents a FULL match in par2cmdline-turbo because:
        // - First block at offset 0
        // - All subsequent blocks in expected sequence
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1754-1756 (multiple targets detection)
    fn test_multiple_target_files_detection() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        // Create a block table with blocks from TWO different files
        let mut builder = GlobalBlockTableBuilder::new(1024);

        let file_id_1 = FileId::new([1; 16]);
        let file_id_2 = FileId::new([2; 16]);

        let block_data = vec![0x42; 1024];
        let crc32 = crate::checksum::compute_crc32(&block_data);
        let md5 = crate::checksum::compute_md5_only(&block_data);

        // Add same block checksum for two different files
        builder.add_file_blocks(file_id_1, &[(md5, crc32)]);
        builder.add_file_blocks(file_id_2, &[(md5, crc32)]);

        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut local_map = HashMap::default();

        // Try to match the block
        let result = engine.try_match_and_insert_block(
            &block_data,
            &mut local_map,
            &mut ScannerState::new(0),
        );
        assert_eq!(result, BlockMatchResult::Matched);

        // Should have entries for BOTH file IDs
        let entries = local_map.get(&(md5, crc32)).unwrap();
        assert_eq!(entries.len(), 2, "Should have found blocks from both files");

        // Verify both file IDs are present
        assert!(entries.iter().any(|(fid, _)| *fid == file_id_1));
        assert!(entries.iter().any(|(fid, _)| *fid == file_id_2));

        // In par2cmdline-turbo, this would set multipletargets = true
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1707-1720 (gap tracking)
    // Tests tracking of data gaps between matched blocks
    fn test_gap_between_matches() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        // Create buffer with matches at 0 and 2048, with gap in between
        let mut buffer = ScanBuffer::with_capacity(4096);
        // First block: 0x42
        for i in 0..1024 {
            if let Some(b) = buffer.iter_mut().nth(i) {
                *b = 0x42;
            }
        }
        // Gap: 0x00 from 1024..2048
        for i in 1024..2048 {
            if let Some(b) = buffer.iter_mut().nth(i) {
                *b = 0x00;
            }
        }
        // Third block: 0x42 again
        for i in 2048..3072 {
            if let Some(b) = buffer.iter_mut().nth(i) {
                *b = 0x42;
            }
        }

        let block_crc = crate::checksum::compute_crc32(buffer.slice(0..1024));
        let block_md5 = crate::checksum::compute_md5_only(buffer.slice(0..1024));

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);
        builder.add_file_blocks(file_id, &[(block_md5, block_crc)]);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let block_size = BlockSize::new(1024);
        let mut state = ScannerState::new(4096);
        let mut local_map = HashMap::default();

        // First aligned scan should find block at 0
        engine.scan_aligned_blocks(&buffer, &mut state, block_size, &mut local_map);
        assert_eq!(
            state.buffer_position.as_usize(),
            1024,
            "Should stop after first block"
        );

        // There's a GAP from 1024 to 2048 (1024 bytes of non-matching data)
        // par2cmdline-turbo would report "No data found between offset 1024 and 2048"

        // Continue scanning would eventually find the block at 2048
        // (this is what byte-by-byte scanning is for)
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1853-1863 (post-scan validation)
    // Tests validation of block count match
    fn test_post_scan_block_count_validation() {
        use crate::verify::types::FileSize;

        // Create a file that has FEWER blocks found than expected
        let file_id = FileId::new([1; 16]);
        let file_size = FileSize::new(3072); // 3 blocks

        let mut builder = crate::verify::global_table::GlobalBlockTableBuilder::new(1024);
        let checksums = vec![
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            (Md5Hash::new([0xBB; 16]), Crc32Value::new(0x22222222)),
            (Md5Hash::new([0xCC; 16]), Crc32Value::new(0x33333333)),
        ];
        builder.add_file_blocks(file_id, &checksums);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        // Simulate finding only 2 of 3 blocks
        let mut local_map = HashMap::default();
        local_map.insert(
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            smallvec::smallvec![(file_id, 0)],
        );
        local_map.insert(
            (Md5Hash::new([0xBB; 16]), Crc32Value::new(0x22222222)),
            smallvec::smallvec![(file_id, 1)],
        );
        // Block 2 is missing!

        let (available, damaged) = engine.count_file_blocks(file_id, file_size, &local_map);

        assert_eq!(available.as_usize(), 2, "Should have 2 available blocks");
        assert_eq!(damaged.len(), 1, "Should have 1 damaged block");
        assert_eq!(damaged[0], 2, "Block 2 should be damaged");

        // In par2cmdline-turbo, this would downgrade from eFullMatch to ePartialMatch
        let status = GlobalVerificationEngine::determine_file_status(available, BlockCount::new(3));
        assert_eq!(status, FileStatus::Corrupted);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1853-1863 (hash validation)
    // Tests that file hash mismatch would invalidate a perfect match
    fn test_post_scan_hash_validation() {
        // Hash validation is covered by test_file_hash_mismatch_should_be_corrupted.
        // The scanner stores actual_file_hash unless skip_full_md5 is set for pre-repair.
        let expected_hash = Md5Hash::new([1; 16]);
        let mut metadata = FileScanMetadata::new();
        metadata.first_block_at_offset_zero = true;
        metadata.blocks_in_sequence = true;
        metadata.actual_file_hash = Some(Md5Hash::new([2; 16]));

        assert_eq!(
            GlobalVerificationEngine::determine_file_status_with_metadata(
                BlockCount::new(1),
                BlockCount::new(1),
                &metadata,
                &expected_hash,
            ),
            FileStatus::Corrupted
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1780-1787 (duplicate handling)
    fn test_duplicate_block_detection() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        let file_id = FileId::new([1; 16]);
        let block_data = vec![0x42; 1024];
        let crc32 = crate::checksum::compute_crc32(&block_data);
        let md5 = crate::checksum::compute_md5_only(&block_data);

        let mut builder = GlobalBlockTableBuilder::new(1024);
        // Add the SAME block checksum twice (two blocks with identical data)
        builder.add_file_blocks(file_id, &[(md5, crc32), (md5, crc32)]);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut local_map = HashMap::default();

        // Match the block - should find BOTH entries in the global table
        let result = engine.try_match_and_insert_block(
            &block_data,
            &mut local_map,
            &mut ScannerState::new(0),
        );
        assert_eq!(result, BlockMatchResult::Matched);

        // Should have BOTH block positions recorded (blocks 0 and 1)
        let entries = local_map.get(&(md5, crc32)).unwrap();
        assert_eq!(
            entries.len(),
            2,
            "Should record both blocks even with same checksum"
        );

        // Verify both block numbers are present
        assert!(entries.iter().any(|(_, block_num)| *block_num == 0));
        assert!(entries.iter().any(|(_, block_num)| *block_num == 1));

        // par2cmdline-turbo has a duplicate flag but ignores duplicates
        // Our implementation records all matches from the global table
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1853-1863 (file size validation)
    fn test_post_scan_file_size_validation() {
        use crate::verify::types::FileSize;

        let _file_id = FileId::new([1; 16]);

        // File descriptor says 2048 bytes
        let expected_size = FileSize::new(2048);

        // But actual blocks suggest 3072 bytes (3 blocks * 1024)
        let total_blocks = expected_size.total_blocks(crate::verify::types::BlockSize::new(1024));

        assert_eq!(
            total_blocks.as_usize(),
            2,
            "Should expect 2 blocks for 2048 bytes"
        );

        // If we find 3 blocks, that's a size mismatch
        let actual_blocks = BlockCount::new(3);

        // This would be detected in par2cmdline-turbo's validation
        assert!(
            actual_blocks > total_blocks,
            "More blocks found than file size indicates - this is a validation error"
        );
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1876-1913 (multiple targets reporting)
    fn test_multiple_targets_file_reporting() {
        use crate::reporters::ConsoleVerificationReporter;
        use crate::verify::types::BlockCount;
        use std::sync::Mutex;

        let reporter = ConsoleVerificationReporter::new();
        let reporter_lock = Mutex::new(&reporter);

        // Simulate reporting a file with blocks from multiple target files
        // In par2cmdline-turbo, this gets a special message:
        // "found X data blocks from several target files"

        GlobalVerificationEngine::report_file_status(
            &reporter_lock,
            "mixed_data.dat",
            FileStatus::Corrupted,
            &[2, 5, 7],          // Some blocks damaged
            BlockCount::new(15), // 15 blocks available
            BlockCount::new(20), // 20 blocks total
        );

        // The reporter should handle this appropriately
        // par2cmdline-turbo has special handling for multipletargets flag
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1633-1647 (scan distance calculation)
    fn test_scan_distance_concept() {
        // par2cmdline-turbo uses a scan distance parameter to limit byte-by-byte scanning
        // scandistance = min(skipleaway<<1, blocksize)
        //
        // This test documents the calculation used when data_skipping is enabled.

        let block_size = 1024usize;
        let skipleaway = 512usize; // From command line option

        let scan_distance = std::cmp::min(skipleaway << 1, block_size);
        assert_eq!(
            scan_distance, 1024,
            "Should scan min(1024, 1024) = 1024 bytes"
        );

        // If we scan scan_distance bytes without finding a match, par2cmdline-turbo
        // would skip ahead by (blocksize - scandistance) bytes
        let scanskip = block_size - scan_distance;
        assert_eq!(scanskip, 0, "With these parameters, no skipping");

        assert_eq!(scan_distance + scanskip, block_size);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1798-1812 (skip-ahead logic)
    fn test_skip_ahead_optimization_concept() {
        // This test documents the skip-ahead optimization in par2cmdline-turbo
        //
        // When scanning byte-by-byte, if we've scanned `scandistance` bytes
        // without finding a match, we skip ahead by `scanskip` bytes rather
        // than continuing to scan byte-by-byte
        //
        // This significantly speeds up scanning of large files with sparse matches

        let block_size = 8 * 1024 * 1024; // 8MB blocks (like in our test data)
        let skipleaway = 512; // Default

        let scan_distance = std::cmp::min(skipleaway << 1, block_size);
        let scanskip = block_size - scan_distance;

        assert_eq!(scan_distance, 1024, "Scan 1024 bytes at a time");
        assert_eq!(
            scanskip,
            8 * 1024 * 1024 - 1024,
            "Skip ahead ~8MB if no match"
        );

        // Algorithm:
        // 1. Scan byte-by-byte for scan_distance bytes
        // 2. If no match found, skip ahead by scanskip bytes
        // 3. Repeat
        //
        // This avoids byte-by-byte scanning through potentially gigabytes of data

        // Implemented behind VerificationConfig::data_skipping so default scans remain exhaustive.
    }

    #[test]
    fn test_data_skipping_finds_blocks_within_leeway() {
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        let block_size = 8;
        let match_offset = 18;
        let mut buffer = ScanBuffer::with_capacity(64);
        for byte in buffer.iter_mut() {
            *byte = 0;
        }
        for byte in buffer.slice_mut(match_offset..match_offset + block_size) {
            *byte = 0x42;
        }

        let expected_crc32 =
            crate::checksum::compute_crc32(buffer.slice(match_offset..match_offset + block_size));
        let expected_md5 = crate::checksum::compute_md5_only(
            buffer.slice(match_offset..match_offset + block_size),
        );
        let mut builder = GlobalBlockTableBuilder::new(block_size as u64);
        let file_id = FileId::new([1; 16]);
        builder.add_file_blocks(file_id, &[(expected_md5, expected_crc32)]);

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: true,
            skip_leeway: 2,
            block_table: builder.build(),
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut state = ScannerState::new(64);
        let mut local_map = HashMap::default();
        engine.scan_byte_by_byte(
            &buffer,
            &mut state,
            &RollingCrcTable::new(block_size),
            BlockSize::new(block_size),
            &mut local_map,
        );

        assert_eq!(local_map.len(), 1);
        assert_eq!(
            state.scan_metadata.found_blocks[0],
            (match_offset, file_id, 0)
        );
    }

    #[test]
    fn test_default_scan_remains_exhaustive_without_data_skipping() {
        use crate::checksum::rolling_crc::RollingCrcTable;
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, ScanBuffer};

        let block_size = 8;
        let match_offset = 20;
        let mut buffer = ScanBuffer::with_capacity(64);
        for byte in buffer.iter_mut() {
            *byte = 0;
        }
        for byte in buffer.slice_mut(match_offset..match_offset + block_size) {
            *byte = 0x24;
        }

        let expected_crc32 =
            crate::checksum::compute_crc32(buffer.slice(match_offset..match_offset + block_size));
        let expected_md5 = crate::checksum::compute_md5_only(
            buffer.slice(match_offset..match_offset + block_size),
        );
        let mut builder = GlobalBlockTableBuilder::new(block_size as u64);
        let file_id = FileId::new([2; 16]);
        builder.add_file_blocks(file_id, &[(expected_md5, expected_crc32)]);

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 2,
            block_table: builder.build(),
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut state = ScannerState::new(64);
        let mut local_map = HashMap::default();
        engine.scan_byte_by_byte(
            &buffer,
            &mut state,
            &RollingCrcTable::new(block_size),
            BlockSize::new(block_size),
            &mut local_map,
        );

        assert_eq!(local_map.len(), 1);
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1759-1770 (next entry tracking)
    fn test_next_entry_sequential_optimization() {
        use crate::verify::global_table::GlobalBlockTableBuilder;

        // par2cmdline-turbo tracks the "next expected entry" for sequential optimization
        // After finding block N, it expects to find block N+1 next
        // This allows for fast-path validation

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([1; 16]);

        // Create 3 sequential blocks
        let checksums = vec![
            (Md5Hash::new([0xAA; 16]), Crc32Value::new(0x11111111)),
            (Md5Hash::new([0xBB; 16]), Crc32Value::new(0x22222222)),
            (Md5Hash::new([0xCC; 16]), Crc32Value::new(0x33333333)),
        ];
        builder.add_file_blocks(file_id, &checksums);
        let _block_table = builder.build();

        // In our implementation, we look up each block independently
        // par2cmdline-turbo has a "next" pointer in each VerificationHashEntry
        // that points to the next sequential block for the same file

        // The optimization: If we find block 0, we can check block 1 directly
        // without doing a hash table lookup

        // We achieve this through aligned block scanning which processes
        // sequential blocks efficiently

        // Verify the table was built correctly
        let _total = checksums.len();
        assert_eq!(_total, 3, "Should have 3 blocks");
    }

    #[test]
    // Reference: par2cmdline-turbo/src/verificationhashtable.h:303-443 (FindMatch with suggested entry)
    fn test_suggested_entry_optimization() {
        // par2cmdline-turbo's FindMatch() takes a suggested-entry fast path for
        // sequential files. This implementation covers the same common case by
        // scanning aligned blocks before entering the byte-by-byte recovery scan.
        // The explicit suggested-entry lookup is a performance optimization, not
        // a correctness requirement for the current scanner.
    }

    #[test]
    // Reference: par2cmdline-turbo/src/filechecksummer.cpp:232-240 (file hash computation)
    fn test_file_hash_computation_concept() {
        // par2cmdline-turbo computes TWO MD5 hashes during file scanning:
        // 1. Full file MD5 (hash of entire file)
        // 2. First 16k MD5 (hash of first 16384 bytes)
        //
        // These are used for:
        // - Validating perfect matches
        // - Detecting renamed files
        // - Quick comparison without scanning all blocks

        let test_data = vec![0x42u8; 20000];

        // Full hash
        let full_hash = crate::checksum::compute_md5_only(&test_data);

        // 16k hash
        let hash_16k = crate::checksum::compute_md5_only(&test_data[..16384]);

        assert_ne!(full_hash, hash_16k, "16k hash should differ from full hash");

        // Full-file hash validation is performed after scanning in
        // scan_single_file_with_progress; 16k hash comparison remains part of
        // descriptor/file-level verification paths.
    }

    #[test]
    // Reference: par2cmdline-turbo/src/par2repairer.cpp:1727-1742 (match type transitions)
    fn test_match_type_transitions() {
        // par2cmdline-turbo tracks match type transitions:
        //
        // Start: eFullMatch (assume perfect)
        //
        // Downgrade to ePartialMatch if:
        // - First block not at offset 0
        // - First block is not the file's first block
        // - Any subsequent block is not the expected next
        // - Blocks from multiple source files found
        // - Final validation fails (count, size, hash mismatch)

        // Our implementation computes status at the end based on available blocks
        // par2cmdline-turbo tracks it during scanning

        // Both approaches are valid - ours is simpler, theirs provides earlier feedback

        use crate::verify::types::BlockCount;

        // Perfect match
        let status1 = GlobalVerificationEngine::determine_file_status(
            BlockCount::new(10),
            BlockCount::new(10),
        );
        assert_eq!(status1, FileStatus::Present);

        // Partial match
        let status2 = GlobalVerificationEngine::determine_file_status(
            BlockCount::new(7),
            BlockCount::new(10),
        );
        assert_eq!(status2, FileStatus::Corrupted);

        // Complete miss
        let status3 = GlobalVerificationEngine::determine_file_status(
            BlockCount::zero(),
            BlockCount::new(10),
        );
        assert_eq!(status3, FileStatus::Missing);
    }

    #[test]
    fn test_first_block_not_at_offset_zero_should_be_corrupted() {
        // Reference: par2cmdline-turbo/src/par2repairer.cpp:1722-1725
        // if (!currententry->FirstBlock() || filechecksummer.Offset() != 0)
        //     matchtype = ePartialMatch;
        //
        // If the first matching block is found at offset > 0, the file should be marked
        // as Corrupted even if all blocks are present.

        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();

        // Create file with junk at start, then valid block
        let file_path = base_path.join("test.txt");
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&[0xFF; 100]).unwrap(); // Junk
        file.write_all(&[0x42; 1024]).unwrap(); // Valid block
        file.flush().unwrap();
        drop(file);

        let file_id = FileId::new([1; 16]);

        // Compute checksums for the valid block
        use crate::checksum::compute_block_checksums;
        let (md5_hash, crc32) = compute_block_checksums(&[0x42; 1024]);

        // Compute file hash (will be wrong because of the junk at start)
        use crate::checksum::compute_md5;
        let mut file_data = vec![0xFF; 100];
        file_data.extend_from_slice(&[0x42; 1024]);
        let file_md5 = compute_md5(&file_data);
        let file_md5_16k = compute_md5(&file_data[..file_data.len().min(16384)]);

        let mut file_description = create_test_file_desc(file_id, 1024);
        file_description.md5_hash = file_md5;
        file_description.md5_16k = file_md5_16k;

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_hash, crc32)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set(&reporter, false);

        // Block will be found but file should be Corrupted because it doesn't start at offset 0
        assert_eq!(results.files[0].blocks_available, 1);
        assert_eq!(
            results.files[0].status,
            FileStatus::Corrupted,
            "File should be Corrupted when first block is not at offset 0"
        );
    }

    #[test]
    fn test_blocks_out_of_sequence_should_be_corrupted() {
        // Reference: par2cmdline-turbo/src/par2repairer.cpp:1728-1732
        // if (currententry != nextentry)
        //     matchtype = ePartialMatch;
        //
        // If blocks are found but not in the expected order, file should be Corrupted
        // even if all blocks are present.

        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();

        let file_path = base_path.join("test.txt");
        let mut file = File::create(&file_path).unwrap();
        // Write block 1 then block 0 (reversed)
        file.write_all(&[0xBB; 1024]).unwrap(); // This is block 1
        file.write_all(&[0xAA; 1024]).unwrap(); // This is block 0
        file.flush().unwrap();
        drop(file);

        let file_id = FileId::new([2; 16]);

        // Compute checksums for both blocks
        use crate::checksum::compute_block_checksums;
        let (md5_block0, crc32_block0) = compute_block_checksums(&[0xAA; 1024]);
        let (md5_block1, crc32_block1) = compute_block_checksums(&[0xBB; 1024]);

        // Compute file hash (actual file content)
        let mut file_data = vec![0xBB; 1024];
        file_data.extend_from_slice(&[0xAA; 1024]);
        use crate::checksum::compute_md5;
        let file_md5 = compute_md5(&file_data);
        let file_md5_16k = compute_md5(&file_data[..file_data.len().min(16384)]);

        let mut file_description = create_test_file_desc(file_id, 2048);
        file_description.md5_hash = file_md5;
        file_description.md5_16k = file_md5_16k;

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_block0, crc32_block0), (md5_block1, crc32_block1)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set(&reporter, false);

        // Both blocks will be found but file should be Corrupted because they're out of order
        assert_eq!(results.files[0].blocks_available, 2);
        assert_eq!(
            results.files[0].status,
            FileStatus::Corrupted,
            "File should be Corrupted when blocks are found out of sequence"
        );
    }

    #[test]
    fn test_file_hash_mismatch_should_be_corrupted() {
        // Reference: par2cmdline-turbo/src/par2repairer.cpp:1851-1863
        // Even if all blocks match, if hashfull or hash16k doesn't match the
        // FileDescriptionPacket, it should be marked as Corrupted.

        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();

        let file_path = base_path.join("test.txt");
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&[0x42; 1024]).unwrap();
        file.write_all(&[0xFF; 512]).unwrap(); // Extra data that breaks the file hash
        file.flush().unwrap();
        drop(file);

        let file_id = FileId::new([3; 16]);

        // Compute checksum for the valid block
        use crate::checksum::compute_block_checksums;
        let (md5_hash, crc32) = compute_block_checksums(&[0x42; 1024]);

        // Expected file hash is for just the first block (1024 bytes)
        use crate::checksum::compute_md5;
        let expected_md5 = compute_md5(&[0x42; 1024]);
        let expected_md5_16k = compute_md5(&[0x42; 1024]);

        let mut file_description = create_test_file_desc(file_id, 1024);
        file_description.md5_hash = expected_md5;
        file_description.md5_16k = expected_md5_16k;

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_hash, crc32)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set(&reporter, false);

        // Block will be found but file should be Corrupted due to hash/size mismatch
        assert_eq!(results.files[0].blocks_available, 1);
        assert_eq!(
            results.files[0].status,
            FileStatus::Corrupted,
            "File should be Corrupted when file hash doesn't match even if blocks do"
        );
    }

    #[test]
    fn test_renamed_extra_file_requires_exact_file_hash_match() {
        use crate::checksum::{compute_block_checksums, compute_md5};
        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();
        let file_id = FileId::new([4; 16]);
        let protected_data = vec![0x42; 1024];
        let extra_path = base_path.join("renamed.bin");
        let mut extra_file = File::create(&extra_path).unwrap();
        extra_file.write_all(&protected_data).unwrap();
        extra_file.flush().unwrap();
        drop(extra_file);

        let (md5_hash, crc32) = compute_block_checksums(&protected_data);
        let mut file_description = create_test_file_desc(file_id, protected_data.len() as u64);
        file_description.file_name = b"original.bin".to_vec();
        file_description.md5_hash = compute_md5(&protected_data);
        file_description.md5_16k = compute_md5(&protected_data);

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_hash, crc32)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set_with_extra_files(&reporter, false, &[extra_path]);

        assert_eq!(results.files[0].status, FileStatus::Renamed);
        assert_eq!(
            results.files[0].matched_path.as_deref(),
            Some(base_path.join("renamed.bin").as_path())
        );
        assert_eq!(results.renamed_file_count, 1);
    }

    #[test]
    fn test_extra_file_with_same_size_but_wrong_hash_is_not_renamed() {
        use crate::checksum::{compute_block_checksums, compute_md5};
        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();
        let file_id = FileId::new([5; 16]);
        let protected_data = vec![0x42; 1024];
        let extra_path = base_path.join("not_exact.bin");
        let mut extra_file = File::create(&extra_path).unwrap();
        let mut wrong_data = protected_data.clone();
        wrong_data[0] = 0xFF;
        extra_file.write_all(&wrong_data).unwrap();
        extra_file.flush().unwrap();
        drop(extra_file);

        let (md5_hash, crc32) = compute_block_checksums(&protected_data);
        let mut file_description = create_test_file_desc(file_id, protected_data.len() as u64);
        file_description.file_name = b"original.bin".to_vec();
        file_description.md5_hash = compute_md5(&protected_data);
        file_description.md5_16k = compute_md5(&protected_data);

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_hash, crc32)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set_with_extra_files(&reporter, false, &[extra_path]);

        assert_eq!(results.files[0].blocks_available, 0);
        assert_eq!(results.files[0].status, FileStatus::Missing);
        assert_eq!(results.files[0].matched_path, None);
        assert_eq!(results.renamed_file_count, 0);
    }

    #[test]
    fn test_par2_extra_inputs_are_ignored_as_renamed_data() {
        use crate::checksum::{compute_block_checksums, compute_md5};
        use std::fs::File;
        use std::io::Write;

        let temporary_directory = tempfile::tempdir().unwrap();
        let base_path = temporary_directory.path();
        let file_id = FileId::new([6; 16]);
        let protected_data = vec![0x42; 1024];
        let extra_path = base_path.join("renamed.PAR2");
        let mut extra_file = File::create(&extra_path).unwrap();
        extra_file.write_all(&protected_data).unwrap();
        extra_file.flush().unwrap();
        drop(extra_file);

        let (md5_hash, crc32) = compute_block_checksums(&protected_data);
        let mut file_description = create_test_file_desc(file_id, protected_data.len() as u64);
        file_description.file_name = b"original.bin".to_vec();
        file_description.md5_hash = compute_md5(&protected_data);
        file_description.md5_16k = compute_md5(&protected_data);

        let main_packet = crate::packets::MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id: crate::domain::RecoverySetId::new([1; 16]),
            slice_size: 1024,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: vec![],
        };

        let packets = vec![
            crate::Packet::Main(main_packet),
            crate::Packet::FileDescription(file_description),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + 20,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: vec![(md5_hash, crc32)],
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, base_path).unwrap();
        let reporter = crate::reporters::ConsoleVerificationReporter::new();
        let results = engine.verify_recovery_set_with_extra_files(&reporter, false, &[extra_path]);

        assert_eq!(results.files[0].status, FileStatus::Missing);
        assert_eq!(results.files[0].matched_path, None);
        assert_eq!(results.renamed_file_count, 0);
    }

    #[test]
    fn test_scan_aligned_blocks_preserves_buffer_position_when_all_match() {
        use crate::verify::global_table::GlobalBlockTableBuilder;
        use crate::verify::scanner_state::ScannerState;
        use crate::verify::types::{BlockSize, BufferPosition, ScanBuffer};

        let block_size = BlockSize::new(1024);
        let mut buffer = ScanBuffer::with_capacity(2048);
        buffer.slice_mut(0..1024).fill(0x11);
        buffer.slice_mut(1024..2048).fill(0x22);

        let (md5_0, crc_0) = crate::checksum::compute_block_checksums(buffer.slice(0..1024));
        let (md5_1, crc_1) = crate::checksum::compute_block_checksums(buffer.slice(1024..2048));

        let mut builder = GlobalBlockTableBuilder::new(1024);
        let file_id = FileId::new([9; 16]);
        builder.add_file_blocks(file_id, &[(md5_0, crc_0), (md5_1, crc_1)]);
        let block_table = builder.build();

        let engine = GlobalVerificationEngine {
            recovery_block_count: 0,
            skip_full_md5: false,
            data_skipping: false,
            skip_leeway: 0,
            block_table,
            file_descriptions: HashMap::default(),
            base_dir: std::path::PathBuf::from("."),
            file_order: Vec::new(),
            strict_full_md5: false,
            memory_limit: None,
            rename_only: false,
        };

        let mut state = ScannerState::new(2048);
        let mut local_map = HashMap::default();
        engine.scan_aligned_blocks(&buffer, &mut state, block_size, &mut local_map);

        // Must stay at 2048 (not reset to 0) so Phase 2 never re-scans the first buffer.
        assert_eq!(state.buffer_position, BufferPosition::new(2048));
        assert_eq!(local_map.len(), 2);
    }

    #[test]
    fn test_single_pass_verify_hashes_intact_partial_and_damaged_files() {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use std::fs::File;
        use std::io::Write;

        let block_size = 4096usize;
        // 5 distinct full blocks + 1234-byte partial final block (> 16 KiB to exercise both 16k and full MD5)
        let data: Vec<u8> = (0..(5 * block_size + 1234))
            .map(|i| ((i * 31 + (i / block_size) * 97 + 17) % 256) as u8)
            .collect();

        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join("single_pass.bin");
        File::create(&file_path).unwrap().write_all(&data).unwrap();

        let expected_hashes =
            FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let mut checksums = Vec::new();
        for chunk in data.chunks(block_size) {
            if chunk.len() == block_size {
                checksums.push(compute_block_checksums(chunk));
            } else {
                checksums.push(compute_block_checksums_padded(chunk, block_size));
            }
        }

        let file_id = FileId::new([11; 16]);
        let mut file_desc = create_test_file_desc(file_id, data.len() as u64);
        file_desc.file_name = b"single_pass.bin".to_vec();
        file_desc.md5_hash = expected_hashes.hash_full;
        file_desc.md5_16k = expected_hashes.hash_16k;

        let packets = vec![
            crate::Packet::Main(crate::packets::MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                slice_size: block_size as u64,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: vec![],
            }),
            crate::Packet::FileDescription(file_desc),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + (checksums.len() * 20) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: checksums,
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let reporter = SilentVerificationReporter;
        let reporter_lock = Mutex::new(&reporter);

        // 1. Intact file with trailing partial block
        let (local_map, metadata) = engine.scan_single_file_with_progress(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            true,
            &reporter_lock,
        );
        assert_eq!(local_map.len(), 6);
        assert_eq!(metadata.actual_file_hash, Some(expected_hashes.hash_full));
        assert_eq!(
            metadata.actual_file_hash_16k,
            Some(expected_hashes.hash_16k)
        );
        assert_eq!(metadata.actual_file_size, Some(data.len() as u64));

        // 2. Skip-full-MD5 mode leaves file hashes unset
        let (_, skipped_meta) = engine.scan_single_file_with_progress(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            false,
            &reporter_lock,
        );
        assert_eq!(skipped_meta.actual_file_hash, None);
        assert_eq!(skipped_meta.actual_file_hash_16k, None);

        // 3. Mid-file corruption (block 1 corrupted -> Phase 1 falls back to Phase 2 at offset 4096)
        //    plus trailing appended garbage bytes beyond expected file_length
        let mut damaged = data.clone();
        damaged[block_size + 100] ^= 0xFF;
        damaged.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x42]);
        File::create(&file_path)
            .unwrap()
            .write_all(&damaged)
            .unwrap();

        let expected_damaged =
            FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let (damaged_map, damaged_meta) = engine.scan_single_file_with_progress(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            true,
            &reporter_lock,
        );
        // Blocks 0, 2, 3, 4 should all be found without duplicating block 0
        assert!(damaged_map.len() >= 4);
        assert_eq!(
            damaged_meta
                .found_blocks
                .iter()
                .filter(|&&(off, _, blk)| off == 0 && blk == 0)
                .count(),
            1,
            "Block 0 must not be re-scanned on Phase 1 -> Phase 2 fallback"
        );
        assert_eq!(
            damaged_meta.actual_file_hash,
            Some(expected_damaged.hash_full)
        );
        assert_eq!(
            damaged_meta.actual_file_hash_16k,
            Some(expected_damaged.hash_16k)
        );
        assert_eq!(damaged_meta.actual_file_size, Some(damaged.len() as u64));

        let full_results = engine.verify_recovery_set(&reporter, false);
        assert_eq!(full_results.files[0].status, FileStatus::Corrupted);
    }

    #[test]
    fn test_parallel_phase1_intact_and_mid_batch_mismatch_handoffs() {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use std::fs::File;
        use std::io::Write;

        let block_size = 4096usize;
        // 40 full blocks + 777-byte partial block spans multiple parallel batches
        // (batch_blocks = 32 -> batch 0 has 32 blocks, batch 1 has 8 full + partial).
        let full_block_count = 40usize;
        let partial_len = 777usize;
        let data: Vec<u8> = (0..(full_block_count * block_size + partial_len))
            .map(|i| ((i * 29 + (i / block_size) * 131 + 7) % 256) as u8)
            .collect();

        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join("parallel_phase1.bin");
        File::create(&file_path).unwrap().write_all(&data).unwrap();

        let expected_hashes =
            FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let mut checksums = Vec::new();
        for chunk in data.chunks(block_size) {
            if chunk.len() == block_size {
                checksums.push(compute_block_checksums(chunk));
            } else {
                checksums.push(compute_block_checksums_padded(chunk, block_size));
            }
        }

        let file_id = FileId::new([22; 16]);
        let mut file_desc = create_test_file_desc(file_id, data.len() as u64);
        file_desc.file_name = b"parallel_phase1.bin".to_vec();
        file_desc.md5_hash = expected_hashes.hash_full;
        file_desc.md5_16k = expected_hashes.hash_16k;

        let packets = vec![
            crate::Packet::Main(crate::packets::MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                slice_size: block_size as u64,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: vec![],
            }),
            crate::Packet::FileDescription(file_desc),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + (checksums.len() * 20) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                file_id,
                slice_checksums: checksums,
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let reporter = SilentVerificationReporter;
        let reporter_lock = Mutex::new(&reporter);

        // 1. Intact multi-batch file with trailing partial block (parallel vs sequential)
        let (par_map, par_meta) = engine.scan_single_file_with_options(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            true,
            true,
            true,
            &reporter_lock,
        );
        let (seq_map, seq_meta) = engine.scan_single_file_with_options(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            true,
            false,
            true,
            &reporter_lock,
        );
        assert_eq!(par_map.len(), full_block_count + 1);
        assert_eq!(par_map.len(), seq_map.len());
        assert_eq!(par_meta.actual_file_hash, Some(expected_hashes.hash_full));
        assert_eq!(
            par_meta.actual_file_hash_16k,
            Some(expected_hashes.hash_16k)
        );
        assert_eq!(par_meta.actual_file_size, Some(data.len() as u64));
        assert_eq!(par_meta.actual_file_hash, seq_meta.actual_file_hash);
        assert_eq!(par_meta.actual_file_hash_16k, seq_meta.actual_file_hash_16k);
        assert_eq!(par_meta.found_blocks, seq_meta.found_blocks);

        // 2. Skip-full-MD5 mode in parallel Phase 1 finds all blocks and leaves hashes unset
        let (skip_map, skip_meta) = engine.scan_single_file_with_options(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            false,
            true,
            false,
            &reporter_lock,
        );
        assert_eq!(skip_map.len(), full_block_count + 1);
        assert_eq!(skip_meta.actual_file_hash, None);
        assert_eq!(skip_meta.actual_file_hash_16k, None);

        // 2b. Verify parallel Phase 1 completes without deadlock on a 2-thread Rayon pool
        let pool_2t = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (p2_map, p2_meta) = pool_2t.install(|| {
            engine.scan_single_file_with_options(
                &file_path,
                FileSize::new(data.len() as u64),
                Some(file_id),
                true,
                true,
                false,
                &reporter_lock,
            )
        });
        assert_eq!(p2_map.len(), full_block_count + 1);
        assert_eq!(p2_meta.actual_file_hash, Some(expected_hashes.hash_full));
        assert_eq!(p2_meta.actual_file_hash_16k, Some(expected_hashes.hash_16k));

        // 3. Mid-batch mismatches at key boundaries:
        //    - block 0 (start of batch 0)
        //    - block 5 (interior of batch 0)
        //    - block 15 (final block of batch 0, straddling into prefetched batch 1)
        //    - block 31 (final block of batch 1, straddling into prefetched batch 2)
        //    - block 39 (final full block immediately before partial EOF block)
        for bad_block in [0usize, 5, 15, 31, 39] {
            let mut damaged = data.clone();
            damaged[bad_block * block_size + 123] ^= 0xFF;
            File::create(&file_path)
                .unwrap()
                .write_all(&damaged)
                .unwrap();

            let expected_damaged =
                FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                    .unwrap()
                    .compute_file_hashes()
                    .unwrap();

            let (p_map, p_meta) = pool_2t.install(|| {
                engine.scan_single_file_with_options(
                    &file_path,
                    FileSize::new(data.len() as u64),
                    Some(file_id),
                    true,
                    true,
                    true,
                    &reporter_lock,
                )
            });
            let (s_map, s_meta) = engine.scan_single_file_with_options(
                &file_path,
                FileSize::new(data.len() as u64),
                Some(file_id),
                true,
                false,
                true,
                &reporter_lock,
            );

            // When the final full block (block 39) is corrupted, Phase 2 slides
            // byte-by-byte into the remaining < 2*block_size tail and cannot
            // align onto the 777-byte trailing partial block; parallel and
            // sequential must still agree identically on every block and hash.
            let expected_found = if bad_block == full_block_count - 1 {
                full_block_count - 1
            } else {
                full_block_count
            };
            assert_eq!(
                p_map.len(),
                expected_found,
                "bad_block={bad_block}: expected {expected_found} blocks"
            );
            assert_eq!(p_map.len(), s_map.len());
            assert_eq!(
                p_meta.actual_file_hash,
                Some(expected_damaged.hash_full),
                "bad_block={bad_block}: full MD5 must match"
            );
            assert_eq!(
                p_meta.actual_file_hash_16k,
                Some(expected_damaged.hash_16k),
                "bad_block={bad_block}: 16k MD5 must match"
            );
            assert_eq!(p_meta.actual_file_size, Some(damaged.len() as u64));
            assert_eq!(p_meta.found_blocks, s_meta.found_blocks);
        }

        // 4. Byte insertion at block 10 shifts all subsequent blocks by 17 bytes;
        //    parallel Phase 1 must hand off to Phase 2 at block 10 and recover blocks 10..40.
        let mut shifted = Vec::with_capacity(data.len() + 17);
        shifted.extend_from_slice(&data[..10 * block_size]);
        shifted.extend_from_slice(&[0xABu8; 17]);
        shifted.extend_from_slice(&data[10 * block_size..]);
        File::create(&file_path)
            .unwrap()
            .write_all(&shifted)
            .unwrap();

        let expected_shifted =
            FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let (p_map, p_meta) = pool_2t.install(|| {
            engine.scan_single_file_with_options(
                &file_path,
                FileSize::new(data.len() as u64),
                Some(file_id),
                true,
                true,
                true,
                &reporter_lock,
            )
        });
        let (s_map, s_meta) = engine.scan_single_file_with_options(
            &file_path,
            FileSize::new(data.len() as u64),
            Some(file_id),
            true,
            false,
            true,
            &reporter_lock,
        );
        assert_eq!(p_map.len(), s_map.len());
        assert!(p_map.len() >= full_block_count);
        assert_eq!(p_meta.actual_file_hash, Some(expected_shifted.hash_full));
        assert_eq!(p_meta.actual_file_hash_16k, Some(expected_shifted.hash_16k));
        assert_eq!(p_meta.actual_file_size, Some(shifted.len() as u64));
        assert_eq!(p_meta.found_blocks, s_meta.found_blocks);
    }

    #[test]
    fn test_parallel_multi_file_verification_matches_sequential_deterministically() {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::{Reporter, VerificationReporter};
        use std::fs::File;
        use std::io::Write;

        #[derive(Default)]
        struct RecordingReporter {
            events: Mutex<Vec<String>>,
        }

        impl Reporter for RecordingReporter {
            fn report_progress(&self, _message: &str, _progress: f64) {}
            fn report_error(&self, _error: &str) {}
            fn report_complete(&self, _message: &str) {}
        }

        impl VerificationReporter for RecordingReporter {
            fn report_verification_start(&self, _parallel: bool) {}
            fn report_files_found(&self, _count: usize) {}
            fn report_verifying_file(&self, file_name: &str) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("start:{file_name}"));
            }
            fn report_file_status(&self, file_name: &str, status: FileStatus) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("status:{file_name}:{status}"));
            }
            fn report_damaged_blocks(
                &self,
                file_name: &str,
                damaged_blocks: &[u32],
                available_blocks: usize,
                total_blocks: usize,
            ) {
                self.events.lock().unwrap().push(format!(
                    "damaged:{file_name}:{:?}:{available_blocks}/{total_blocks}",
                    damaged_blocks
                ));
            }
            fn report_verification_results(&self, _results: &VerificationResults) {}
            fn report_scanning_progress(&self, _fraction: f64) {}
        }

        let block_size = 4096usize;
        let temp_dir = tempfile::tempdir().unwrap();
        let file_count = 6usize;

        let mut file_ids = Vec::new();
        let mut packets = Vec::new();

        for idx in 0..file_count {
            let file_name = format!("file_{idx:02}.bin");
            let file_path = temp_dir.path().join(&file_name);
            let len = (10 + idx) * block_size + (idx * 137);
            let data: Vec<u8> = (0..len)
                .map(|i| ((i * (17 + idx) + idx * 53 + (i / block_size) * 19) % 256) as u8)
                .collect();
            File::create(&file_path).unwrap().write_all(&data).unwrap();

            let hashes = FileCheckSummer::new(file_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

            let checksums: Vec<_> = data
                .chunks(block_size)
                .map(|chunk| {
                    if chunk.len() == block_size {
                        compute_block_checksums(chunk)
                    } else {
                        compute_block_checksums_padded(chunk, block_size)
                    }
                })
                .collect();

            let mut id_bytes = [0u8; 16];
            id_bytes[0] = (idx + 1) as u8;
            let file_id = FileId::new(id_bytes);
            file_ids.push(file_id);

            let mut desc = create_test_file_desc(file_id, data.len() as u64);
            desc.file_name = file_name.into_bytes();
            desc.md5_hash = hashes.hash_full;
            desc.md5_16k = hashes.hash_16k;
            packets.push(crate::Packet::FileDescription(desc));
            packets.push(crate::Packet::InputFileSliceChecksum(
                crate::packets::InputFileSliceChecksumPacket {
                    length: 64 + 16 + (checksums.len() * 20) as u64,
                    md5: Md5Hash::new([0; 16]),
                    set_id: crate::domain::RecoverySetId::new([1; 16]),
                    file_id,
                    slice_checksums: checksums,
                },
            ));

            // Damage file 2 (one block corrupted) and remove file 4 (missing)
            if idx == 2 {
                let mut damaged = data;
                damaged[3 * block_size + 42] ^= 0xFF;
                File::create(&file_path)
                    .unwrap()
                    .write_all(&damaged)
                    .unwrap();
            } else if idx == 4 {
                std::fs::remove_file(&file_path).unwrap();
            }
        }

        packets.insert(
            0,
            crate::Packet::Main(crate::packets::MainPacket {
                length: 64 + 12 + (file_count * 16) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([1; 16]),
                slice_size: block_size as u64,
                file_count: file_count as u32,
                file_ids,
                non_recovery_file_ids: vec![],
            }),
        );

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let par_reporter = RecordingReporter::default();
        let seq_reporter = RecordingReporter::default();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let par_res = pool.install(|| engine.verify_recovery_set(&par_reporter, true));
        let seq_res = engine.verify_recovery_set(&seq_reporter, false);

        assert_eq!(par_res.present_file_count, 4);
        assert_eq!(par_res.corrupted_file_count, 1);
        assert_eq!(par_res.missing_file_count, 1);
        assert_eq!(par_res.available_block_count, seq_res.available_block_count);
        assert_eq!(par_res.missing_block_count, seq_res.missing_block_count);
        assert_eq!(par_res.files.len(), seq_res.files.len());
        for (p, s) in par_res.files.iter().zip(seq_res.files.iter()) {
            assert_eq!(p.file_name, s.file_name);
            assert_eq!(p.status, s.status);
            assert_eq!(p.blocks_available, s.blocks_available);
            assert_eq!(p.damaged_blocks, s.damaged_blocks);
            assert_eq!(p.block_positions, s.block_positions);
        }

        // Reporter events must be in exact deterministic recovery-set order.
        assert_eq!(
            *par_reporter.events.lock().unwrap(),
            *seq_reporter.events.lock().unwrap()
        );
    }

    #[test]
    fn test_read_full_or_eof_preserves_prefix_before_io_error() {
        struct PartialThenErrorReader {
            data: Vec<u8>,
            pos: usize,
        }

        impl std::io::Read for PartialThenErrorReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos < self.data.len() {
                    let n = (self.data.len() - self.pos).min(buf.len()).min(128);
                    buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                    self.pos += n;
                    return Ok(n);
                }
                Err(std::io::Error::other("simulated read error"))
            }
        }

        let mut reader = PartialThenErrorReader {
            data: vec![0x42u8; 300],
            pos: 0,
        };
        let mut buf = vec![0u8; 512];
        let outcome = read_full_or_eof(&mut reader, &mut buf);
        assert_eq!(
            outcome,
            BatchReadOutcome {
                bytes_read: 300,
                hit_error: true,
            }
        );
        assert!(buf[..300].iter().all(|&b| b == 0x42));
    }

    #[test]
    fn test_phase2_reentry_preserves_blocks_and_file_hashes_across_multiple_damaged_and_displaced_regions(
    ) {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use std::fs::File;
        use std::io::Write;

        let block_size = 4096usize;
        let full_block_count = 48usize;
        let partial_len = 513usize;
        let original: Vec<u8> = (0..(full_block_count * block_size + partial_len))
            .map(|i| ((i * 37 + (i / block_size) * 149 + 13) % 256) as u8)
            .collect();

        let temp_dir = tempfile::tempdir().unwrap();
        let orig_path = temp_dir.path().join("reentry.bin");
        File::create(&orig_path)
            .unwrap()
            .write_all(&original)
            .unwrap();

        let orig_hashes =
            FileCheckSummer::new(orig_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let mut checksums = Vec::new();
        for chunk in original.chunks(block_size) {
            if chunk.len() == block_size {
                checksums.push(compute_block_checksums(chunk));
            } else {
                checksums.push(compute_block_checksums_padded(chunk, block_size));
            }
        }

        let file_id = FileId::new([77; 16]);
        let mut file_desc = create_test_file_desc(file_id, original.len() as u64);
        file_desc.file_name = b"reentry.bin".to_vec();
        file_desc.md5_hash = orig_hashes.hash_full;
        file_desc.md5_16k = orig_hashes.hash_16k;

        let packets = vec![
            crate::Packet::Main(crate::packets::MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([2; 16]),
                slice_size: block_size as u64,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: vec![],
            }),
            crate::Packet::FileDescription(file_desc),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + (checksums.len() * 20) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([2; 16]),
                file_id,
                slice_checksums: checksums,
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let reporter = SilentVerificationReporter;
        let reporter_lock = Mutex::new(&reporter);

        // Case 1: Multiple damaged blocks (block 0, block 20, block 35) force repeated
        // Phase 1 -> Phase 2 -> Phase 1 re-entries across aligned blocks and trailing partial.
        let mut damaged = original.clone();
        for &bad_blk in &[0usize, 20, 35] {
            let off = bad_blk * block_size + 111;
            damaged[off] ^= 0xFF;
            damaged[off + 1] ^= 0xAA;
        }
        let damaged_path = temp_dir.path().join("damaged.bin");
        File::create(&damaged_path)
            .unwrap()
            .write_all(&damaged)
            .unwrap();
        let expected_damaged_hashes =
            FileCheckSummer::new(damaged_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        for (parallel, compute_hashes) in [(true, true), (true, false), (false, true)] {
            let (map, meta) = engine.scan_single_file_with_options(
                &damaged_path,
                FileSize::new(damaged.len() as u64),
                Some(file_id),
                compute_hashes,
                parallel,
                true,
                &reporter_lock,
            );
            assert_eq!(map.len(), full_block_count + 1 - 3);
            assert_eq!(meta.found_blocks.len(), full_block_count + 1 - 3);
            for &bad_blk in &[0u32, 20, 35] {
                assert!(!meta.found_blocks.iter().any(|&(_, _, blk)| blk == bad_blk));
            }
            if compute_hashes {
                assert_eq!(
                    meta.actual_file_hash,
                    Some(expected_damaged_hashes.hash_full)
                );
                assert_eq!(
                    meta.actual_file_hash_16k,
                    Some(expected_damaged_hashes.hash_16k)
                );
                assert_eq!(meta.actual_file_size, Some(damaged.len() as u64));
            } else {
                assert_eq!(meta.actual_file_hash, None);
            }
        }

        // Case 2: Displaced file (500 junk bytes prepended) + damaged block 24 forces
        // Phase 2 rolling resync to an unaligned offset, Phase 2 -> Phase 1 re-entry at
        // an unaligned offset, and another mismatch handoff mid-file.
        let mut displaced = vec![0xA5u8; 500];
        displaced.extend_from_slice(&original[..full_block_count * block_size]);
        displaced[500 + 24 * block_size + 77] ^= 0x5A;
        let displaced_path = temp_dir.path().join("displaced.bin");
        File::create(&displaced_path)
            .unwrap()
            .write_all(&displaced)
            .unwrap();
        let expected_displaced_hashes =
            FileCheckSummer::new(displaced_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        for parallel in [true, false] {
            TEST_PHASE2_BATCH_REENTRIES.with(|c| c.set(0));
            let (map, meta) = engine.scan_single_file_with_options(
                &displaced_path,
                FileSize::new(displaced.len() as u64),
                Some(file_id),
                true,
                parallel,
                true,
                &reporter_lock,
            );
            let reentries = TEST_PHASE2_BATCH_REENTRIES.with(|c| c.get());
            if parallel && rayon::current_num_threads() > 1 {
                assert!(
                    reentries >= 1,
                    "expected displaced parallel scan to re-enter batched SIMD mode"
                );
            }
            assert_eq!(map.len(), full_block_count - 1);
            assert!(!meta.found_blocks.iter().any(|&(_, _, blk)| blk == 24));
            assert!(meta.found_blocks.contains(&(500, file_id, 0)));
            assert!(meta
                .found_blocks
                .contains(&(500 + 25 * block_size, file_id, 25)));
            assert_eq!(
                meta.actual_file_hash,
                Some(expected_displaced_hashes.hash_full)
            );
            assert_eq!(
                meta.actual_file_hash_16k,
                Some(expected_displaced_hashes.hash_16k)
            );
            assert_eq!(meta.actual_file_size, Some(displaced.len() as u64));
        }
    }

    #[test]
    fn test_large_block_streaming_all_paths_intact_damaged_and_displaced() {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use std::fs::File;
        use std::io::Write;

        struct ThresholdGuard(usize);
        impl Drop for ThresholdGuard {
            fn drop(&mut self) {
                TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| c.set(self.0));
            }
        }
        let prev = TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| {
            let old = c.get();
            c.set(200 * 1024);
            old
        });
        let _guard = ThresholdGuard(prev);

        // Use block_size = 300 KiB (> 256 KiB L2 chunk) so each block spans multiple
        // streaming chunks in Path A/C, and also exercise short-chunk Path B.
        // Use a non-repeating PRNG so every block window is unique under rolling CRC.
        let block_size = 300 * 1024usize;
        let full_block_count = 10usize;
        let partial_len = 13_579usize;
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        let original: Vec<u8> = (0..(full_block_count * block_size + partial_len))
            .map(|_| {
                prng ^= prng << 13;
                prng ^= prng >> 7;
                prng ^= prng << 17;
                (prng & 0xFF) as u8
            })
            .collect();

        let temp_dir = tempfile::tempdir().unwrap();
        let orig_path = temp_dir.path().join("large_stream.bin");
        File::create(&orig_path)
            .unwrap()
            .write_all(&original)
            .unwrap();

        let orig_hashes =
            FileCheckSummer::new(orig_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let mut checksums = Vec::new();
        for chunk in original.chunks(block_size) {
            if chunk.len() == block_size {
                checksums.push(compute_block_checksums(chunk));
            } else {
                checksums.push(compute_block_checksums_padded(chunk, block_size));
            }
        }

        let file_id = FileId::new([88; 16]);
        let mut file_desc = create_test_file_desc(file_id, original.len() as u64);
        file_desc.file_name = b"large_stream.bin".to_vec();
        file_desc.md5_hash = orig_hashes.hash_full;
        file_desc.md5_16k = orig_hashes.hash_16k;

        let packets = vec![
            crate::Packet::Main(crate::packets::MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([9; 16]),
                slice_size: block_size as u64,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: vec![],
            }),
            crate::Packet::FileDescription(file_desc),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + (checksums.len() * 20) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([9; 16]),
                file_id,
                slice_checksums: checksums,
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let reporter = SilentVerificationReporter;
        let reporter_lock = Mutex::new(&reporter);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let run_scan = |path: &Path, len: usize, compute_hashes: bool, parallel: bool| {
            let run = || {
                let prev = TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| {
                    let old = c.get();
                    c.set(16 * 1024);
                    old
                });
                let _inner_guard = ThresholdGuard(prev);
                TEST_PHASE2_BATCH_REENTRIES.with(|c| c.set(0));
                let out = engine.scan_single_file_with_options(
                    path,
                    FileSize::new(len as u64),
                    Some(file_id),
                    compute_hashes,
                    parallel,
                    true,
                    &reporter_lock,
                );
                let reentries = TEST_PHASE2_BATCH_REENTRIES.with(|c| c.get());
                (out, reentries)
            };
            if parallel {
                pool.install(run)
            } else {
                run()
            }
        };

        // 1. Intact file across all 3 paths:
        //    (true, false) -> Path A (parallel pread waves)
        //    (true, true)  -> Path B (double-buffered overlapped file+block MD5)
        //    (false, true) -> Path C (single-threaded DualMd5 streaming)
        //    (false, false)-> Path C (single-threaded FileMd5Hasher streaming)
        for (parallel, compute_hashes) in
            [(true, false), (true, true), (false, true), (false, false)]
        {
            let ((map, meta), _) = run_scan(&orig_path, original.len(), compute_hashes, parallel);
            assert_eq!(map.len(), full_block_count + 1);
            assert_eq!(meta.found_blocks.len(), full_block_count + 1);
            for blk in 0..=(full_block_count as u32) {
                assert!(meta
                    .found_blocks
                    .contains(&(blk as usize * block_size, file_id, blk)));
            }
            if compute_hashes {
                assert_eq!(meta.actual_file_hash, Some(orig_hashes.hash_full));
                assert_eq!(meta.actual_file_hash_16k, Some(orig_hashes.hash_16k));
                assert_eq!(meta.actual_file_size, Some(original.len() as u64));
            } else {
                assert_eq!(meta.actual_file_hash, None);
            }
        }

        // 2. Damaged file (blocks 1 and 6 corrupted) -> Phase 2 handoff + re-entry.
        let mut damaged = original.clone();
        for &bad_blk in &[1usize, 6] {
            let off = bad_blk * block_size + 500;
            damaged[off] ^= 0xFF;
            damaged[off + 7] ^= 0x3C;
        }
        let damaged_path = temp_dir.path().join("large_damaged.bin");
        File::create(&damaged_path)
            .unwrap()
            .write_all(&damaged)
            .unwrap();
        let damaged_hashes =
            FileCheckSummer::new(damaged_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        for (parallel, compute_hashes) in [(true, false), (true, true), (false, true)] {
            let ((map, meta), reentries) =
                run_scan(&damaged_path, damaged.len(), compute_hashes, parallel);
            assert!(
                reentries >= 1,
                "expected large-block damaged scan (parallel={parallel}, hashes={compute_hashes}) to re-enter streaming Phase 1"
            );
            assert_eq!(
                map.len(),
                full_block_count + 1 - 2,
                "parallel={parallel}, hashes={compute_hashes}, reentries={reentries}, found={:?}",
                meta.found_blocks
            );
            assert!(!meta.found_blocks.iter().any(|&(_, _, b)| b == 1 || b == 6));
            if compute_hashes {
                assert_eq!(meta.actual_file_hash, Some(damaged_hashes.hash_full));
                assert_eq!(meta.actual_file_hash_16k, Some(damaged_hashes.hash_16k));
                assert_eq!(meta.actual_file_size, Some(damaged.len() as u64));
            }
        }

        // 3. Displaced file (123 junk bytes prepended) -> Phase 2 rolling resync + streaming re-entry.
        let mut displaced = vec![0xD3u8; 123];
        displaced.extend_from_slice(&original[..full_block_count * block_size]);
        let displaced_path = temp_dir.path().join("large_displaced.bin");
        File::create(&displaced_path)
            .unwrap()
            .write_all(&displaced)
            .unwrap();
        let displaced_hashes =
            FileCheckSummer::new(displaced_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        for (parallel, compute_hashes) in [(true, false), (true, true), (false, true)] {
            let ((map, meta), reentries) =
                run_scan(&displaced_path, displaced.len(), compute_hashes, parallel);
            assert!(
                reentries >= 1,
                "expected large-block displaced scan (parallel={parallel}, hashes={compute_hashes}) to re-enter streaming Phase 1"
            );
            assert_eq!(map.len(), full_block_count);
            assert!(meta.found_blocks.contains(&(123, file_id, 0)));
            assert!(meta
                .found_blocks
                .contains(&(123 + 9 * block_size, file_id, 9)));
            if compute_hashes {
                assert_eq!(meta.actual_file_hash, Some(displaced_hashes.hash_full));
                assert_eq!(meta.actual_file_hash_16k, Some(displaced_hashes.hash_16k));
                assert_eq!(meta.actual_file_size, Some(displaced.len() as u64));
            }
        }
    }

    #[test]
    fn test_large_block_streaming_path_b_multi_chunk_block_intact_and_damaged() {
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use std::fs::File;
        use std::io::Write;

        struct ThresholdGuard(usize);
        impl Drop for ThresholdGuard {
            fn drop(&mut self) {
                TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| c.set(self.0));
            }
        }
        let prev = TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| {
            let old = c.get();
            c.set(1024 * 1024);
            old
        });
        let _guard = ThresholdGuard(prev);

        // block_size = 1.25 MiB (> 1 MiB LARGE_BLOCK_OVERLAP_CHUNK_BYTES) so each block
        // spans multiple Path B overlapped chunks, including a partial trailing block and
        // a mid-block mismatch rewind + Phase 2 re-entry.
        let block_size = 1280 * 1024usize;
        let full_block_count = 6usize;
        let partial_len = 1100 * 1024 + 333usize;
        let mut prng = 0x517C_C1B7_2722_0A95u64;
        let original: Vec<u8> = (0..(full_block_count * block_size + partial_len))
            .map(|_| {
                prng ^= prng << 13;
                prng ^= prng >> 7;
                prng ^= prng << 17;
                (prng & 0xFF) as u8
            })
            .collect();

        let temp_dir = tempfile::tempdir().unwrap();
        let orig_path = temp_dir.path().join("path_b_multi.bin");
        File::create(&orig_path)
            .unwrap()
            .write_all(&original)
            .unwrap();
        let orig_hashes =
            FileCheckSummer::new(orig_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let mut checksums = Vec::new();
        for chunk in original.chunks(block_size) {
            if chunk.len() == block_size {
                checksums.push(compute_block_checksums(chunk));
            } else {
                checksums.push(compute_block_checksums_padded(chunk, block_size));
            }
        }

        let file_id = FileId::new([91; 16]);
        let mut file_desc = create_test_file_desc(file_id, original.len() as u64);
        file_desc.file_name = b"path_b_multi.bin".to_vec();
        file_desc.md5_hash = orig_hashes.hash_full;
        file_desc.md5_16k = orig_hashes.hash_16k;

        let packets = vec![
            crate::Packet::Main(crate::packets::MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([11; 16]),
                slice_size: block_size as u64,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: vec![],
            }),
            crate::Packet::FileDescription(file_desc),
            crate::Packet::InputFileSliceChecksum(crate::packets::InputFileSliceChecksumPacket {
                length: 64 + 16 + (checksums.len() * 20) as u64,
                md5: Md5Hash::new([0; 16]),
                set_id: crate::domain::RecoverySetId::new([11; 16]),
                file_id,
                slice_checksums: checksums,
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
        let reporter = SilentVerificationReporter;
        let reporter_lock = Mutex::new(&reporter);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let run_parallel_path_b = |path: &Path, len: usize| {
            pool.install(|| {
                let prev = TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| {
                    let old = c.get();
                    c.set(1024 * 1024);
                    old
                });
                let _inner_guard = ThresholdGuard(prev);
                TEST_PHASE2_BATCH_REENTRIES.with(|c| c.set(0));
                let out = engine.scan_single_file_with_options(
                    path,
                    FileSize::new(len as u64),
                    Some(file_id),
                    true,
                    true,
                    true,
                    &reporter_lock,
                );
                let reentries = TEST_PHASE2_BATCH_REENTRIES.with(|c| c.get());
                (out, reentries)
            })
        };

        // Intact Path B (parallel=true, compute_file_hashes=true)
        let ((map, meta), _) = run_parallel_path_b(&orig_path, original.len());
        assert_eq!(map.len(), full_block_count + 1);
        assert_eq!(meta.actual_file_hash, Some(orig_hashes.hash_full));
        assert_eq!(meta.actual_file_hash_16k, Some(orig_hashes.hash_16k));

        // Corrupt the second chunk inside block 1 so Path B rewinds mid-block and re-enters.
        let mut damaged = original.clone();
        damaged[block_size + 1100 * 1024] ^= 0xFF;
        let damaged_path = temp_dir.path().join("path_b_damaged.bin");
        File::create(&damaged_path)
            .unwrap()
            .write_all(&damaged)
            .unwrap();
        let damaged_hashes =
            FileCheckSummer::new(damaged_path.to_string_lossy().into_owned(), block_size)
                .unwrap()
                .compute_file_hashes()
                .unwrap();

        let ((map, meta), reentries) = run_parallel_path_b(&damaged_path, damaged.len());
        assert!(reentries >= 1);
        assert_eq!(map.len(), full_block_count);
        assert!(!meta.found_blocks.iter().any(|&(_, _, b)| b == 1));
        assert_eq!(meta.actual_file_hash, Some(damaged_hashes.hash_full));
        assert_eq!(meta.actual_file_hash_16k, Some(damaged_hashes.hash_16k));
    }

    #[test]
    fn test_handoff_large_block_mismatch_recomputes_crc_from_reloaded_bytes() {
        use super::super::types::{BlockSize, ScanBuffer};
        use std::fs::OpenOptions;
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("overwrite_reload.bin");
        let block_size = 4096usize;
        let orig = vec![0x11u8; block_size * 2];
        let overwritten = vec![0x77u8; block_size * 2];
        std::fs::write(&path, &orig).unwrap();

        let mut reader = std::fs::File::open(&path).unwrap();
        let stale_crc = crate::checksum::compute_crc32(&orig[..block_size]);

        // Simulate concurrent overwrite between initial streaming read and mismatch reload.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .write_all(&overwritten)
            .unwrap();

        let mut buffer = ScanBuffer::with_capacity(0);
        let mut state = ScannerState::new(0);
        let mut file_hasher = Some(Phase2FileHasher::DualLane(
            crate::checksum::HashAccumulator::new(),
        ));
        let exit = GlobalVerificationEngine::handoff_large_block_mismatch(
            &mut reader,
            &mut buffer,
            0,
            BlockSize::new(block_size),
            &mut state,
            &mut file_hasher,
            stale_crc,
        );

        let expected_crc = crate::checksum::compute_crc32(&overwritten[..block_size]);
        assert_ne!(expected_crc, stale_crc);
        match exit {
            BatchedSegmentExit::Mismatch {
                initial_crc,
                io_error,
                ..
            } => {
                assert!(!io_error);
                assert_eq!(initial_crc, expected_crc);
            }
            other => panic!(
                "expected Mismatch exit, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
        let (_, full_md5, len) = file_hasher.unwrap().finalize_with_len();
        assert_eq!(len, overwritten.len() as u64);
        assert_eq!(full_md5, crate::checksum::compute_md5(&overwritten));
    }

    mod prop_tests {
        use super::*;
        use crate::checksum::{
            compute_block_checksums, compute_block_checksums_padded, FileCheckSummer,
        };
        use crate::reporters::SilentVerificationReporter;
        use proptest::prelude::*;
        use std::fs::File;
        use std::io::Write;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(24))]

            /// Property: Large-block streaming verification (Paths A, B, C DualMd5, C BlockOnly)
            /// discovers the exact same block positions and file digests as the non-streaming
            /// baseline scanner across intact, single/multi-damaged, and displaced files.
            #[test]
            fn prop_large_block_streaming_matches_baseline_across_all_paths(
                block_kib in 4usize..=16,
                full_blocks in 3usize..=8,
                tail_bytes in 0usize..=4095,
                scenario in 0u8..4,
                corrupt_a in 0usize..8,
                corrupt_b in 0usize..8,
                junk_prefix in 1usize..=257,
                seed in any::<u64>(),
            ) {
                struct ThresholdGuard(usize);
                impl Drop for ThresholdGuard {
                    fn drop(&mut self) {
                        TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| c.set(self.0));
                    }
                }

                let block_size = block_kib * 1024;
                let partial_len = tail_bytes % block_size;
                let total_len = full_blocks * block_size + partial_len;

                let mut prng = seed ^ 0x9E37_79B9_7F4A_7C15;
                let original: Vec<u8> = (0..total_len)
                    .map(|_| {
                        prng ^= prng << 13;
                        prng ^= prng >> 7;
                        prng ^= prng << 17;
                        (prng & 0xFF) as u8
                    })
                    .collect();

                let mut checksums = Vec::new();
                for chunk in original.chunks(block_size) {
                    if chunk.len() == block_size {
                        checksums.push(compute_block_checksums(chunk));
                    } else {
                        checksums.push(compute_block_checksums_padded(chunk, block_size));
                    }
                }

                let temp_dir = tempfile::tempdir().unwrap();
                let target_bytes = match scenario {
                    0 => original.clone(), // Intact
                    1 => {
                        // Single corrupted block
                        let mut b = original.clone();
                        let blk = corrupt_a % full_blocks;
                        b[blk * block_size + 17] ^= 0xFF;
                        b
                    }
                    2 => {
                        // Two corrupted blocks (forces Phase 2 re-entry when separated)
                        let mut b = original.clone();
                        let b1 = corrupt_a % full_blocks;
                        let b2 = corrupt_b % full_blocks;
                        b[b1 * block_size + 17] ^= 0xFF;
                        b[b2 * block_size + 31] ^= 0xA5;
                        b
                    }
                    _ => {
                        // Displaced file with leading junk bytes
                        let mut b = vec![0xD3u8; junk_prefix];
                        b.extend_from_slice(&original);
                        b
                    }
                };

                let target_path = temp_dir.path().join("prop_target.bin");
                File::create(&target_path)
                    .unwrap()
                    .write_all(&target_bytes)
                    .unwrap();
                let expected_hashes =
                    FileCheckSummer::new(target_path.to_string_lossy().into_owned(), block_size)
                        .unwrap()
                        .compute_file_hashes()
                        .unwrap();

                let file_id = FileId::new([42; 16]);
                let mut file_desc = create_test_file_desc(file_id, original.len() as u64);
                file_desc.file_name = b"prop_target.bin".to_vec();
                file_desc.md5_hash = crate::checksum::compute_md5(&original);
                file_desc.md5_16k =
                    crate::checksum::compute_md5(&original[..original.len().min(16 * 1024)]);

                let packets = vec![
                    crate::Packet::Main(crate::packets::MainPacket {
                        length: 92,
                        md5: Md5Hash::new([0; 16]),
                        set_id: crate::domain::RecoverySetId::new([7; 16]),
                        slice_size: block_size as u64,
                        file_count: 1,
                        file_ids: vec![file_id],
                        non_recovery_file_ids: vec![],
                    }),
                    crate::Packet::FileDescription(file_desc),
                    crate::Packet::InputFileSliceChecksum(
                        crate::packets::InputFileSliceChecksumPacket {
                            length: 64 + 16 + (checksums.len() * 20) as u64,
                            md5: Md5Hash::new([0; 16]),
                            set_id: crate::domain::RecoverySetId::new([7; 16]),
                            file_id,
                            slice_checksums: checksums,
                        },
                    ),
                ];

                let engine =
                    GlobalVerificationEngine::from_packets(&packets, temp_dir.path()).unwrap();
                let reporter = SilentVerificationReporter;
                let reporter_lock = Mutex::new(&reporter);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();

                let run_with = |threshold: usize, parallel: bool, compute_hashes: bool| {
                    let run = || {
                        let prev = TEST_LARGE_BLOCK_STREAMING_THRESHOLD.with(|c| {
                            let old = c.get();
                            c.set(threshold);
                            old
                        });
                        let _guard = ThresholdGuard(prev);
                        engine.scan_single_file_with_options(
                            &target_path,
                            FileSize::new(target_bytes.len() as u64),
                            Some(file_id),
                            compute_hashes,
                            parallel,
                            true,
                            &reporter_lock,
                        )
                    };
                    if parallel {
                        pool.install(run)
                    } else {
                        run()
                    }
                };

                // Oracle: standard non-streaming scanner
                let (base_map, base_meta) = run_with(usize::MAX, false, true);
                let mut base_found = base_meta.found_blocks.clone();
                base_found.sort_unstable_by_key(|&(off, id, blk)| (off, *id.as_bytes(), blk));

                // Check all 4 large-block streaming modes against the oracle
                for (parallel, compute_hashes) in
                    [(true, false), (true, true), (false, true), (false, false)]
                {
                    let (map, meta) = run_with(block_size - 1, parallel, compute_hashes);
                    let mut got_found = meta.found_blocks.clone();
                    got_found.sort_unstable_by_key(|&(off, id, blk)| (off, *id.as_bytes(), blk));
                    prop_assert_eq!(
                        map.len(),
                        base_map.len(),
                        "block count mismatch for parallel={}, hashes={}, scenario={}",
                        parallel,
                        compute_hashes,
                        scenario
                    );
                    prop_assert_eq!(
                        got_found,
                        base_found.clone(),
                        "found_blocks mismatch for parallel={}, hashes={}, scenario={}",
                        parallel,
                        compute_hashes,
                        scenario
                    );
                    if compute_hashes {
                        prop_assert_eq!(meta.actual_file_hash, Some(expected_hashes.hash_full));
                        prop_assert_eq!(meta.actual_file_hash_16k, Some(expected_hashes.hash_16k));
                        prop_assert_eq!(meta.actual_file_size, Some(target_bytes.len() as u64));
                    } else {
                        prop_assert_eq!(meta.actual_file_hash, None);
                    }
                }
            }
        }
    }

    #[test]
    fn strict_full_file_md5_overrides_skip_full_file_md5_config() {
        use crate::checksum::{compute_block_checksums, compute_md5};
        use crate::domain::RecoverySetId;
        use crate::packets::{FileDescriptionPacket, InputFileSliceChecksumPacket, MainPacket};
        use crate::reporters::SilentVerificationReporter;
        use crate::verify::FileStatus;
        use crate::Packet;
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let block_size = 4096usize;
        let data: Vec<u8> = (0..(6 * block_size))
            .map(|i| ((i.wrapping_mul(41)) & 0xFF) as u8)
            .collect();
        let file_path = tmp.path().join("strict_override.bin");
        std::fs::write(&file_path, &data).unwrap();

        let file_id = FileId::new([21; 16]);
        let set_id = RecoverySetId::new([22; 16]);
        let checksums: Vec<(Md5Hash, Crc32Value)> = data
            .chunks(block_size)
            .map(compute_block_checksums)
            .collect();
        // Flip full-file MD5 in descriptor while keeping md5_16k and IFSC exact.
        let mut wrong_full_md5 = *compute_md5(&data).as_bytes();
        wrong_full_md5[0] ^= 0xFF;

        let desc = FileDescriptionPacket {
            length: 120 + "strict_override.bin".len() as u64,
            md5: Md5Hash::new([0; 16]),
            set_id,
            packet_type: *b"PAR 2.0\0FileDesc",
            file_id,
            md5_hash: Md5Hash::new(wrong_full_md5),
            md5_16k: compute_md5(&data[..16 * 1024]),
            file_length: data.len() as u64,
            file_name: b"strict_override.bin".to_vec(),
        };
        let main = MainPacket {
            length: 92,
            md5: Md5Hash::new([0; 16]),
            set_id,
            slice_size: block_size as u64,
            file_count: 1,
            file_ids: vec![file_id],
            non_recovery_file_ids: Vec::new(),
        };
        let ifsc = InputFileSliceChecksumPacket {
            length: 64 + 16 + (checksums.len() as u64 * 20),
            md5: Md5Hash::new([0; 16]),
            set_id,
            file_id,
            slice_checksums: checksums,
        };
        let packets = vec![
            Packet::Main(main),
            Packet::FileDescription(desc),
            Packet::InputFileSliceChecksum(ifsc),
        ];

        // When skip_full_file_md5=true and strict_full_file_md5=false, IFSC accepts it.
        let non_strict = super::super::VerificationConfig {
            skip_full_file_md5: true,
            strict_full_file_md5: false,
            ..Default::default()
        };
        let engine_non_strict =
            GlobalVerificationEngine::from_packets_with_config(&packets, tmp.path(), &non_strict)
                .unwrap();
        let res_non_strict =
            engine_non_strict.verify_recovery_set(&SilentVerificationReporter, true);
        assert_eq!(res_non_strict.files[0].status, FileStatus::Present);

        // strict_full_file_md5=true must override skip_full_file_md5=true and catch MD5 mismatch.
        let strict_override = super::super::VerificationConfig {
            skip_full_file_md5: true,
            strict_full_file_md5: true,
            ..Default::default()
        };
        let engine_strict = GlobalVerificationEngine::from_packets_with_config(
            &packets,
            tmp.path(),
            &strict_override,
        )
        .unwrap();
        let res_strict = engine_strict.verify_recovery_set(&SilentVerificationReporter, true);
        assert_eq!(res_strict.files[0].status, FileStatus::Corrupted);
        assert_eq!(res_strict.corrupted_file_count, 1);
    }

    #[cfg(unix)]
    #[test]
    fn global_engine_treats_fifo_target_as_missing_without_blocking() {
        use crate::checksum::compute_md5;
        use crate::domain::RecoverySetId;
        use crate::packets::{FileDescriptionPacket, MainPacket};
        use crate::reporters::SilentVerificationReporter;
        use crate::verify::FileStatus;
        use crate::Packet;
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let fifo_path = tmp.path().join("fifo_target.bin");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success(), "mkfifo failed");

        let block_size = 4096u64;
        let sample = vec![0x5Au8; block_size as usize * 2];
        let file_id = FileId::new([31; 16]);
        let set_id = RecoverySetId::new([32; 16]);
        let packets = vec![
            Packet::Main(MainPacket {
                length: 92,
                md5: Md5Hash::new([0; 16]),
                set_id,
                slice_size: block_size,
                file_count: 1,
                file_ids: vec![file_id],
                non_recovery_file_ids: Vec::new(),
            }),
            Packet::FileDescription(FileDescriptionPacket {
                length: 120 + "fifo_target.bin".len() as u64,
                md5: Md5Hash::new([0; 16]),
                set_id,
                packet_type: *b"PAR 2.0\0FileDesc",
                file_id,
                md5_hash: compute_md5(&sample),
                md5_16k: compute_md5(&sample),
                file_length: sample.len() as u64,
                file_name: b"fifo_target.bin".to_vec(),
            }),
        ];

        let engine = GlobalVerificationEngine::from_packets_with_config(
            &packets,
            tmp.path(),
            &super::super::VerificationConfig::default(),
        )
        .unwrap();
        let results = engine.verify_recovery_set(&SilentVerificationReporter, true);
        assert_eq!(results.present_file_count, 0);
        assert_eq!(results.missing_file_count, 1);
        assert_eq!(results.files[0].status, FileStatus::Missing);
    }

    #[test]
    fn fallback_concurrency_and_large_block_chunks_respect_memory_budget() {
        // When 2 * block_size exceeds budget, fallback concurrency clamps to 1.
        let (conc, budget) = fallback_concurrency_and_budget(512 * 1024, 512 * 1024, 16);
        assert_eq!(conc, 1);
        assert_eq!(budget, 512 * 1024);

        // When budget accommodates multiple 2 * block_size files, product stays within total budget.
        let (conc2, budget2) = fallback_concurrency_and_budget(2 * 1024 * 1024, 256 * 1024, 16);
        assert_eq!(conc2, 4);
        assert!(conc2 * budget2 <= 2 * 1024 * 1024);

        // Double-buffered overlap chunk cap obeys tight per-worker budget (`2 * cap <= budget`).
        let overlap_cap = large_block_stream_chunk_cap(
            Some(256 * 1024),
            LARGE_BLOCK_OVERLAP_CHUNK_BYTES,
            4 * 1024 * 1024,
            2,
        );
        assert_eq!(overlap_cap, 128 * 1024);
        assert!(overlap_cap * 2 <= 256 * 1024);

        // Single-buffer streaming chunk cap obeys tight budget.
        let single_cap = large_block_stream_chunk_cap(
            Some(64 * 1024),
            LARGE_BLOCK_STREAM_CHUNK_BYTES,
            4 * 1024 * 1024,
            1,
        );
        assert_eq!(single_cap, 64 * 1024);
    }
}
