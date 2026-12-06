//! PAR2 File Repair Module
//!
//! This module provides functionality for repairing files using PAR2 recovery data.
//! It implements Reed-Solomon error correction to reconstruct missing or corrupted files
//! using the Vandermonde polynomial 0x1100B for GF(2^16) operations.
//!
//! ## Performance
//!
//! Parallel Reed-Solomon reconstruction with SIMD optimizations (GFNI/AVX2 on x86_64, NEON on
//! ARM64, with scalar fallback on other architectures) achieves significant speedups over
//! par2cmdline.
//!
//! See `docs/SIMD_OPTIMIZATION.md` and `docs/BENCHMARK_RESULTS.md` for detailed analysis.

mod builder;
pub mod column;
mod context;
mod error;
pub mod error_helpers;
mod md5_writer;
mod progress;
mod recovery_loader;
pub(crate) mod slice_provider;
mod striped;
mod types;
pub mod validate;

// Re-export public API
pub use builder::RepairContextBuilder;
pub use context::RepairContext;
pub use error::{RepairError, Result};
pub use md5_writer::Md5Writer;
pub use progress::{ConsoleReporter, ProgressReporter, SilentReporter};
pub use recovery_loader::{FileSystemLoader, RecoveryDataLoader};
pub use slice_provider::{
    ActualDataSize, ChunkedSliceProvider, LogicalSliceSize, RecoverySliceProvider,
    Result as SliceProviderResult, SliceLocation, SliceProvider, SliceProviderError,
    DEFAULT_CHUNK_SIZE,
};
pub use types::{
    FileInfo, FileStatus, ReconstructedSlices, RecoverySetInfo, RepairResult, ValidationCache,
    VerificationResult,
};

// Expose validation helper moved here
pub use validate::validate_blocks_md5_crc32;

// Re-export column repair API
pub use column::{
    column_repair_need, execute_column_repair, plan_column_repair, ColumnFileAccess,
    ColumnRepairNeed, ColumnRepairOptions, ColumnRepairOutcome, ColumnRepairPlan, DamageMap,
    DiskFileAccess, MemoryFileAccess, RepairCostEstimate,
};

use crate::domain::FileId;
use error_helpers::rename_file;
use log::debug;
use rayon::prelude::*;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn calculate_repair_chunk_size(
    slice_size: usize,
    memory_limit: Option<usize>,
) -> Result<usize> {
    let Some(limit) = memory_limit else {
        return Ok(slice_size);
    };
    if limit == 0 {
        return Err(RepairError::ContextCreation(
            "Memory limit must be greater than 0".to_string(),
        ));
    }

    let capped = limit.min(slice_size);
    if capped < 4 {
        if slice_size <= 4 {
            return Ok(capped);
        }
        return Err(RepairError::ContextCreation(format!(
            "Memory limit {} bytes is too small; repair requires at least 4 bytes",
            limit
        )));
    }
    if capped == 4 {
        return Ok(capped);
    }

    Ok(capped & !3)
}

impl RepairContext {
    /// Check the status of all files in the recovery set (in parallel)
    pub fn check_file_status(&self) -> HashMap<String, FileStatus> {
        self.recovery_set
            .files
            .par_iter()
            .map(|file_info| {
                let file_path = self.base_path.join(&file_info.file_name);

                // Report file opening (thread-safe)
                self.reporter().report_file_opening(&file_info.file_name);

                let status = self.determine_file_status(&file_path, file_info);

                // Report determined status (thread-safe)
                self.reporter()
                    .report_file_status(&file_info.file_name, status);

                (file_info.file_name.clone(), status)
            })
            .collect()
    }

    /// Determine the status of a single file
    fn determine_file_status(&self, file_path: &Path, file_info: &FileInfo) -> FileStatus {
        if !file_path.exists() {
            return FileStatus::Missing;
        }

        // Check file size
        if let Ok(metadata) = fs::metadata(file_path) {
            if metadata.len() != file_info.file_length.as_u64() {
                return FileStatus::Corrupted;
            }
        } else {
            return FileStatus::Corrupted;
        }

        // ULTRA-FAST filter: Check 16KB MD5 first (0.016GB vs 38GB = 2375x faster!)
        // For large datasets, this avoids hashing 38GB when files are intact
        use crate::checksum::{calculate_file_md5, calculate_file_md5_16k};
        if let Ok(md5_16k) = calculate_file_md5_16k(file_path) {
            if md5_16k != file_info.md5_16k {
                // 16KB doesn't match - file is definitely corrupted
                return FileStatus::Corrupted;
            }
            // 16KB matches - very likely valid, but verify full hash to be certain
        }

        // Full MD5 check (only if 16KB hash matched or couldn't be read)
        if let Ok(file_md5) = calculate_file_md5(file_path) {
            if file_md5 == file_info.md5_hash {
                return FileStatus::Present;
            }
        }

        FileStatus::Corrupted
    }

    /// Move exact wrong-name extra files back to their protected target paths.
    pub(crate) fn restore_renamed_files(
        &self,
        verification_results: &crate::verify::VerificationResults,
    ) -> Result<Vec<String>> {
        let mut restored = Vec::new();

        for file_result in &verification_results.files {
            if file_result.status != crate::verify::FileStatus::Renamed {
                continue;
            }

            let Some(matched_path) = &file_result.matched_path else {
                continue;
            };

            let Some(file_info) = self
                .recovery_set
                .files
                .iter()
                .find(|file_info| file_info.file_name == file_result.file_name)
            else {
                continue;
            };

            let target_path = self.base_path.join(&file_info.file_name);
            if target_path.exists() {
                let backup_path = Self::next_backup_path(&target_path);
                rename_file(&target_path, &backup_path)?;
                self.record_repair_created_backup(backup_path);
            }

            rename_file(matched_path, &target_path)?;

            restored.push(file_info.file_name.clone());
        }

        Ok(restored)
    }

    fn next_backup_path(target_path: &Path) -> PathBuf {
        let parent = target_path.parent().unwrap_or_else(|| Path::new(""));
        let file_name = target_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| target_path.to_string_lossy().into_owned());

        for suffix in 1usize.. {
            let candidate = parent.join(format!("{file_name}.{suffix}"));
            if !candidate.exists() {
                return candidate;
            }
        }

        unreachable!("usize suffix space exhausted")
    }

    /// Perform repair using pre-computed verification results
    ///
    /// This method uses the comprehensive verification results (from byte-by-byte
    /// sliding window scanning) to determine which blocks are available, instead of
    /// using aligned CRC32 validation which fails for displaced blocks.
    ///
    /// # Arguments
    /// * `verification_results` - Results from comprehensive_verify_files_with_config_and_reporter
    pub fn repair(
        &self,
        verification_results: crate::verify::VerificationResults,
    ) -> Result<RepairResult> {
        debug!("repair");

        // Build validation cache from verification results
        // Convert FileVerificationResult to ValidationCache
        let mut validation_cache = ValidationCache::new();
        let mut file_status = HashMap::default();
        let mut block_positions_map: HashMap<FileId, HashMap<u32, usize>> = HashMap::default();

        for file_result in verification_results.files {
            // Build set of valid block indices
            // damaged_blocks contains the indices of DAMAGED blocks, so we need to invert
            let damaged_set: HashSet<usize> = file_result
                .damaged_blocks
                .iter()
                .map(|&idx| idx as usize)
                .collect();

            let valid_slices: HashSet<usize> = (0..file_result.total_blocks)
                .filter(|idx| !damaged_set.contains(idx))
                .collect();

            validation_cache.insert(file_result.file_id, valid_slices);

            // Convert verify::FileStatus to repair::FileStatus
            let status = match file_result.status {
                crate::verify::FileStatus::Present => FileStatus::Present,
                crate::verify::FileStatus::Renamed => FileStatus::Corrupted, // Treat renamed as corrupted for repair
                crate::verify::FileStatus::Corrupted => FileStatus::Corrupted,
                crate::verify::FileStatus::Missing => FileStatus::Missing,
            };
            // `Present` files verified their full-file MD5 on disk so all slices reside at
            // canonical offsets; omit merged verifier offsets so extra-file matches cannot
            // redirect reads away from the healthy target file.
            if status != FileStatus::Present {
                block_positions_map.insert(file_result.file_id, file_result.block_positions);
            }
            debug!(
                "  File {}: {} valid blocks out of {} (status: {:?})",
                file_result.file_name,
                file_result.blocks_available,
                file_result.total_blocks,
                status
            );
            file_status.insert(file_result.file_name, status);
        }

        // Recalculate total damaged blocks and whether any file still needs length/alignment repair.
        let mut total_damaged_blocks = 0;
        let mut all_files_verified_on_disk = true;
        for file_info in &self.recovery_set.files {
            let valid_count = validation_cache.valid_count(&file_info.file_id);
            let damaged_count = file_info.slice_count.as_usize() - valid_count;
            total_damaged_blocks += damaged_count;
            if damaged_count == 0 {
                let status = file_status
                    .get(&file_info.file_name)
                    .copied()
                    .unwrap_or(FileStatus::Missing);
                if status != FileStatus::Present {
                    let valid_slice_indices = validation_cache.get(&file_info.file_id);
                    let block_positions = block_positions_map.get(&file_info.file_id);
                    if !self.is_file_verified_without_full_md5(
                        file_info,
                        valid_slice_indices,
                        block_positions,
                    ) {
                        all_files_verified_on_disk = false;
                    }
                }
            } else {
                all_files_verified_on_disk = false;
            }
        }

        debug!(
            "  total_damaged_blocks: {}, recovery_blocks: {}",
            total_damaged_blocks,
            self.recovery_set.recovery_slices_metadata.len()
        );

        // Check if repair is needed
        if total_damaged_blocks == 0 && all_files_verified_on_disk {
            let verified_files: Vec<String> = file_status.keys().cloned().collect();
            let files_verified = verified_files.len();
            return Ok(RepairResult::NoRepairNeeded {
                files_verified,
                verified_files,
                message: "All files are already present and valid.".to_string(),
            });
        }

        // Report recovery block information
        if total_damaged_blocks > 0 {
            self.reporter().report_recovery_info(
                self.recovery_set.recovery_slices_metadata.len(),
                total_damaged_blocks,
            );

            if total_damaged_blocks > self.recovery_set.recovery_slices_metadata.len() {
                return Ok(RepairResult::Failed {
                    files_failed: file_status.keys().cloned().collect(),
                    files_verified: 0,
                    verified_files: Vec::new(),
                    message: format!(
                        "Insufficient recovery data: need {} blocks but only have {}",
                        total_damaged_blocks,
                        self.recovery_set.recovery_slices_metadata.len()
                    ),
                });
            }
        }

        // Perform the actual repair with validation cache from comprehensive verification
        self.perform_reed_solomon_repair(&file_status, &validation_cache, &block_positions_map)
    }

    fn is_file_verified_without_full_md5(
        &self,
        file_info: &FileInfo,
        valid_slice_indices: Option<&HashSet<usize>>,
        block_positions: Option<&HashMap<u32, usize>>,
    ) -> bool {
        let file_path = self.base_path.join(&file_info.file_name);
        let Ok(meta) = fs::symlink_metadata(&file_path) else {
            return false;
        };
        if !meta.file_type().is_file() || meta.len() != file_info.file_length.as_u64() {
            return false;
        }
        if self.extra_files.is_empty() && striped::has_complete_ifsc(&self.recovery_set, file_info)
        {
            let Some(valid) = valid_slice_indices else {
                return false;
            };
            return valid.len() == file_info.slice_count.as_usize()
                && striped::all_valid_blocks_aligned(
                    valid,
                    block_positions,
                    self.recovery_set.slice_size.as_usize(),
                );
        }
        crate::checksum::calculate_file_md5(&file_path)
            .is_ok_and(|computed| computed == file_info.md5_hash)
    }

    /// Perform Reed-Solomon repair
    ///
    /// Uses unified striped reconstruction across ALL files and missing slices so
    /// PAR2 recovery equations remain coupled across the entire recovery set.
    fn perform_reed_solomon_repair(
        &self,
        file_status: &HashMap<String, FileStatus>,
        validation_cache: &ValidationCache,
        block_positions_map: &HashMap<FileId, HashMap<u32, usize>>,
    ) -> Result<RepairResult> {
        debug!(
            "perform_reed_solomon_repair: processing {} files",
            self.recovery_set.files.len()
        );

        // Report repair header
        self.reporter().report_repair_header();

        // STEP 1: Identify all files needing repair and collect their missing slices.
        // When extra files were scanned, resolve true per-slice source provenance first so
        // corrupt target bytes are never read or left in place when a valid slice came from
        // an extra file.
        let mut resolved_provenance: HashMap<FileId, striped::ResolvedFileProvenance> =
            HashMap::default();
        let mut effective_validation_cache = ValidationCache::new();
        let mut effective_block_positions = HashMap::default();
        if !self.extra_files.is_empty() {
            for file_info in &self.recovery_set.files {
                let status = file_status
                    .get(&file_info.file_name)
                    .unwrap_or(&FileStatus::Missing);
                let valid_slice_indices = validation_cache
                    .get(&file_info.file_id)
                    .ok_or_else(|| RepairError::NoValidationCache(file_info.file_name.clone()))?;
                let block_positions = block_positions_map.get(&file_info.file_id);
                if *status == FileStatus::Present {
                    let canonical_valid: HashSet<usize> =
                        (0..file_info.slice_count.as_usize()).collect();
                    effective_validation_cache.insert(file_info.file_id, canonical_valid);
                    continue;
                }
                let target_path = self.base_path.join(&file_info.file_name);
                let resolved = striped::resolve_extra_file_provenance(
                    &target_path,
                    file_info,
                    valid_slice_indices,
                    block_positions,
                    &self.recovery_set,
                    &self.extra_files,
                )?;
                effective_validation_cache
                    .insert(file_info.file_id, resolved.valid_on_target.clone());
                effective_block_positions
                    .insert(file_info.file_id, resolved.target_block_positions.clone());
                resolved_provenance.insert(file_info.file_id, resolved);
            }
        }

        let mut repair_targets: Vec<striped::RepairTarget<'_>> = Vec::new();
        let mut verified_files = Vec::new();
        let slice_size = self.recovery_set.slice_size.as_usize();

        for file_info in &self.recovery_set.files {
            let status = file_status
                .get(&file_info.file_name)
                .unwrap_or(&FileStatus::Missing);

            if *status == FileStatus::Present {
                verified_files.push(file_info.file_name.clone());
                continue;
            }

            if let Some(resolved) = resolved_provenance.get(&file_info.file_id) {
                let target_valid = effective_validation_cache
                    .get(&file_info.file_id)
                    .expect("inserted above");
                let target_positions = effective_block_positions.get(&file_info.file_id);
                if resolved.missing_local_slices.is_empty()
                    && resolved.override_slice_sources.is_empty()
                    && self.is_file_verified_without_full_md5(
                        file_info,
                        Some(target_valid),
                        target_positions,
                    )
                {
                    verified_files.push(file_info.file_name.clone());
                    continue;
                }

                repair_targets.push(striped::RepairTarget {
                    file_info,
                    missing_local_slices: resolved.missing_local_slices.clone(),
                    valid_slice_indices: target_valid,
                    block_positions: target_positions,
                    override_slice_sources: resolved.override_slice_sources.clone(),
                    allow_in_place: false,
                });
                continue;
            }

            let valid_slice_indices = validation_cache
                .get(&file_info.file_id)
                .ok_or_else(|| RepairError::NoValidationCache(file_info.file_name.clone()))?;
            let block_positions = block_positions_map.get(&file_info.file_id);

            let missing_slices: Vec<usize> = (0..file_info.slice_count.as_usize())
                .filter(|idx| !valid_slice_indices.contains(idx))
                .collect();

            if missing_slices.is_empty()
                && self.is_file_verified_without_full_md5(
                    file_info,
                    Some(valid_slice_indices),
                    block_positions,
                )
            {
                verified_files.push(file_info.file_name.clone());
                continue;
            }

            debug!(
                "File {} needs {} missing slices repaired",
                file_info.file_name,
                missing_slices.len()
            );
            let aligned_valid =
                striped::all_valid_blocks_aligned(valid_slice_indices, block_positions, slice_size);
            repair_targets.push(striped::RepairTarget {
                file_info,
                missing_local_slices: missing_slices,
                valid_slice_indices,
                block_positions,
                override_slice_sources: HashMap::default(),
                allow_in_place: self.extra_files.is_empty() && aligned_valid,
            });
        }

        if repair_targets.is_empty() {
            return Ok(RepairResult::NoRepairNeeded {
                files_verified: verified_files.len(),
                verified_files,
                message: "All files are already intact".to_string(),
            });
        }

        let active_validation_cache = if self.extra_files.is_empty() {
            validation_cache
        } else {
            &effective_validation_cache
        };
        let active_block_positions = if self.extra_files.is_empty() {
            block_positions_map
        } else {
            &effective_block_positions
        };

        // STEP 2 & 3: Reconstruct missing slices in bounded-memory striped passes,
        // verify reconstructed slices in memory against IFSC, and write back.
        let threads = self
            .threads
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);
        let outcomes = striped::reconstruct_and_write_files(
            &self.base_path,
            &self.recovery_set,
            &repair_targets,
            active_validation_cache,
            active_block_positions,
            self.memory_limit,
            threads,
            self.reporter(),
        )?;

        let mut repaired_files = Vec::new();
        let mut files_failed = Vec::new();

        for outcome in outcomes {
            self.reporter().report_repair_start(&outcome.file_name);
            match outcome.result {
                Ok(()) => {
                    self.reporter()
                        .report_repair_complete(&outcome.file_name, true);
                    repaired_files.push(outcome.file_name);
                }
                Err(e) => {
                    self.reporter()
                        .report_repair_failed(&outcome.file_name, &e.to_string());
                    files_failed.push(outcome.file_name);
                }
            }
        }

        let files_repaired_count = repaired_files.len();
        let files_verified_count = verified_files.len();

        if !files_failed.is_empty() {
            let message = format!(
                "Repaired {} file(s), verified {} file(s), failed to repair {} file(s)",
                files_repaired_count,
                files_verified_count,
                files_failed.len()
            );
            return Ok(RepairResult::Failed {
                files_failed,
                files_verified: files_verified_count,
                verified_files,
                message,
            });
        }

        if files_repaired_count > 0 {
            self.reporter().report_verification_header();

            for repaired_file in &repaired_files {
                let file_info = self
                    .recovery_set
                    .files
                    .iter()
                    .find(|f| &f.file_name == repaired_file)
                    .ok_or_else(|| {
                        RepairError::ContextCreation(format!(
                            "Repaired file '{}' not found in recovery set file list",
                            repaired_file
                        ))
                    })?;

                self.reporter()
                    .report_verification(&file_info.file_name, VerificationResult::Verified);
            }

            let total_verified = verified_files.len() + repaired_files.len();
            let result = RepairResult::Success {
                files_repaired: files_repaired_count,
                files_verified: total_verified,
                repaired_files: repaired_files.clone(),
                verified_files: [verified_files, repaired_files].concat(),
                message: format!("Successfully repaired {} file(s)", files_repaired_count),
            };
            self.reporter().report_final_result(&result);
            return Ok(result);
        }

        Ok(RepairResult::NoRepairNeeded {
            files_verified: files_verified_count,
            verified_files,
            message: format!("All {} file(s) verified as intact", files_verified_count),
        })
    }

    /// Validate slices from an existing file
    /// Returns only the indices of valid slices, not the slice data itself
    pub fn validate_file_slices(&self, file_info: &FileInfo) -> Result<HashSet<usize>> {
        let file_path = self.base_path.join(&file_info.file_name);

        if !file_path.exists() {
            return Ok(HashSet::default()); // No valid slices for missing file
        }

        // CRITICAL: If no checksums available, we CANNOT validate slices
        // Return empty set - treat all slices as corrupted (conservative approach)
        // This is correct behavior: without checksums, we must repair
        let checksums = match self
            .recovery_set
            .file_slice_checksums
            .get(&file_info.file_id)
        {
            Some(checksums) => checksums,
            None => {
                debug!(
                    "No slice checksums available for file {} - treating all slices as corrupted",
                    file_info.file_name
                );
                return Ok(HashSet::default()); // Empty set = all slices need repair
            }
        };

        // Extract just the CRC32 values for validation
        let crc_checksums: Vec<_> = checksums
            .slice_checksums
            .iter()
            .map(|(_, crc)| *crc)
            .collect();

        // Use shared validation module for efficient sequential I/O
        let valid_slices = crate::verify::validation::validate_slices_crc32(
            &file_path,
            &crc_checksums,
            self.recovery_set.slice_size.as_usize(),
            file_info.file_length.as_u64(),
        )?;

        debug!(
            "Validated {} valid slices out of {} total slices",
            valid_slices.len(),
            file_info.slice_count
        );

        Ok(valid_slices)
    }
}

/// High-level repair function - loads PAR2 files and performs repair
///
/// This is the main entry point for repair operations. It loads the PAR2 file,
/// creates a repair context, and performs the repair operation.
///
/// # Arguments
/// * `par2_file` - Path to the PAR2 file
/// * `reporter` - Progress reporter implementation (use ConsoleReporter, SilentReporter, or custom)
/// * `verify_config` - Verification configuration (threading, parallel/sequential)
///
/// # Returns
/// * `Ok((RepairContext, RepairResult))` - Repair operation completed with context and result
/// * `Err(...)` - Failed to load PAR2 files or create repair context
pub fn repair_files(
    par2_file: &str,
    reporter: Box<dyn ProgressReporter>,
    verify_config: &crate::verify::VerificationConfig,
) -> Result<(RepairContext, RepairResult)> {
    repair_files_with_base_path(par2_file, reporter, verify_config, None)
}

/// Repair files with an optional base path override for resolving protected
/// file names stored in the PAR2 set.
pub fn repair_files_with_base_path(
    par2_file: &str,
    reporter: Box<dyn ProgressReporter>,
    verify_config: &crate::verify::VerificationConfig,
    base_path_override: Option<&Path>,
) -> Result<(RepairContext, RepairResult)> {
    repair_files_with_base_path_and_extra_files(
        par2_file,
        reporter,
        verify_config,
        base_path_override,
        &[],
    )
}

/// Repair files with optional base path and extra file scan inputs.
pub fn repair_files_with_base_path_and_extra_files(
    par2_file: &str,
    reporter: Box<dyn ProgressReporter>,
    verify_config: &crate::verify::VerificationConfig,
    base_path_override: Option<&Path>,
    extra_files: &[PathBuf],
) -> Result<(RepairContext, RepairResult)> {
    let par2_path = Path::new(par2_file);

    // Validate file exists
    if !par2_path.exists() {
        return Err(RepairError::FileNotFound(par2_file.to_string()));
    }

    // Collect all PAR2 files in the set
    let par2_files = crate::par2_files::collect_par2_files(par2_path);

    // Load metadata for memory-efficient recovery slice loading
    let metadata = crate::par2_files::parse_recovery_slice_metadata(&par2_files, false);

    // Load packets WITHOUT recovery slices (use metadata for lazy loading instead)
    // This saves ~1.5GB of memory for large PAR2 sets since recovery data is
    // loaded on-demand during reconstruction via RecoverySliceProvider
    let initial_packet_set = crate::par2_files::load_par2_packets(&par2_files, false, false);
    if initial_packet_set.packets.is_empty() {
        return Err(RepairError::NoValidPackets);
    }

    // Get the base directory for file resolution
    let base_path = base_path_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| par2_path.parent().unwrap_or(Path::new(".")).to_path_buf());

    // CRITICAL FIX: Run comprehensive verification to get accurate block availability
    // Reference: par2cmdline-turbo uses byte-by-byte sliding window scanning (FileCheckSummer)
    // to find blocks at ANY position (displaced blocks), not just aligned positions.
    // The old aligned CRC32 validation only checked blocks at (0, block_size, 2*block_size...)
    // which FAILS when blocks are displaced (e.g., prepended data, non-aligned corruption).
    //
    // This ensures repair uses the SAME verification logic as the verify command,
    // preventing cases where verify says "487 blocks available" but repair only finds 121.
    //
    // OPTIMIZATION: Skip full file MD5 computation during pre-repair verification.
    // We only need block-level validation here - the full file MD5 will be computed
    // during the streaming write in write_repaired_file(), avoiding redundant I/O.
    let filtered_extra_files =
        filter_extra_files_for_repair(&initial_packet_set, &base_path, extra_files);
    let complete_ifsc = packet_set_has_complete_ifsc(&initial_packet_set);

    let mut repair_verify_config = crate::verify::VerificationConfig::for_repair(
        verify_config.threads,
        verify_config.parallel,
    );
    repair_verify_config.memory_limit = verify_config.memory_limit;
    repair_verify_config.file_threads = verify_config.file_threads;
    repair_verify_config.data_skipping = verify_config.data_skipping;
    repair_verify_config.skip_leeway = verify_config.skip_leeway;
    repair_verify_config.rename_only = verify_config.rename_only;
    if !filtered_extra_files.is_empty() || verify_config.rename_only || !complete_ifsc {
        repair_verify_config.skip_full_file_md5 = false;
    }
    let verification_extra = if verify_config.rename_only {
        extra_files
    } else {
        &filtered_extra_files
    };
    let mut verification_results = run_repair_verification(
        &initial_packet_set,
        &repair_verify_config,
        &base_path,
        verification_extra,
    );

    // Create repair context using builder, reusing the already-validated packet set.
    let mut repair_builder = RepairContextBuilder::new()
        .packets(initial_packet_set.packets)
        .metadata(metadata)
        .base_path(base_path.clone())
        .reporter(reporter)
        .threads(verify_config.effective_threads());
    if let Some(memory_limit) = verify_config.memory_limit {
        repair_builder = repair_builder.memory_limit(memory_limit);
    }
    let mut repair_context = repair_builder.build()?;
    repair_context.set_extra_files(filtered_extra_files.clone());

    // Report statistics before starting
    repair_context
        .reporter()
        .report_statistics(&repair_context.recovery_set);

    let renamed_files = repair_context.restore_renamed_files(&verification_results)?;
    if !renamed_files.is_empty() {
        let reloaded_packets = crate::par2_files::load_par2_packets(&par2_files, false, false);
        verification_results = run_repair_verification(
            &reloaded_packets,
            &repair_verify_config,
            &base_path,
            verification_extra,
        );

        if repair_verification_is_complete(&verification_results) {
            return Ok((
                repair_context,
                RepairResult::Success {
                    files_repaired: renamed_files.len(),
                    files_verified: verification_results.present_file_count,
                    repaired_files: renamed_files.clone(),
                    verified_files: verification_results
                        .files
                        .iter()
                        .map(|file| file.file_name.clone())
                        .collect(),
                    message: format!(
                        "Successfully restored {} renamed file(s)",
                        renamed_files.len()
                    ),
                },
            ));
        }
    }

    if verify_config.rename_only {
        return Ok((
            repair_context,
            rename_only_repair_result(&verification_results, renamed_files),
        ));
    }

    let result = repair_context.repair(verification_results)?;

    Ok((repair_context, result))
}

fn packet_set_has_complete_ifsc(packet_set: &crate::par2_files::PacketSet) -> bool {
    let Some(main) = crate::packets::processing::extract_main_packet(&packet_set.packets) else {
        return false;
    };
    if main.slice_size == 0 {
        return false;
    }
    let fds = crate::packets::processing::extract_file_descriptions(&packet_set.packets);
    let ifscs = crate::packets::processing::extract_slice_checksums(&packet_set.packets);
    let fd_map: HashMap<FileId, &crate::packets::FileDescriptionPacket> =
        fds.into_iter().map(|fd| (fd.file_id, fd)).collect();

    for file_id in &main.file_ids {
        let Some(fd) = fd_map.get(file_id) else {
            return false;
        };
        let slice_count = fd.file_length.div_ceil(main.slice_size) as usize;
        if slice_count == 0 {
            continue;
        }
        let Some(ifsc) = ifscs.get(file_id) else {
            return false;
        };
        if ifsc.len() < slice_count {
            return false;
        }
    }
    true
}

fn filter_extra_files_for_repair(
    packet_set: &crate::par2_files::PacketSet,
    base_path: &Path,
    extra_files: &[PathBuf],
) -> Vec<PathBuf> {
    if extra_files.is_empty() {
        return Vec::new();
    }
    let fds = crate::packets::processing::extract_file_descriptions(&packet_set.packets);
    let mut protected_keys = HashSet::default();
    for fd in fds {
        let name = String::from_utf8_lossy(&fd.file_name)
            .trim_end_matches('\0')
            .to_string();
        let target = base_path.join(name);
        if let Ok(canon) = fs::canonicalize(&target) {
            protected_keys.insert(canon);
        }
    }

    extra_files
        .iter()
        .filter(|path| {
            let is_par2 = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("par2"));
            if is_par2 {
                return false;
            }
            match fs::canonicalize(path) {
                Ok(canon) => !protected_keys.contains(&canon),
                Err(_) => true,
            }
        })
        .cloned()
        .collect()
}

fn run_repair_verification(
    packet_set: &crate::par2_files::PacketSet,
    repair_verify_config: &crate::verify::VerificationConfig,
    base_path: &Path,
    extra_files: &[PathBuf],
) -> crate::verify::VerificationResults {
    let silent_reporter = crate::reporters::SilentVerificationReporter;
    crate::verify::comprehensive_verify_packet_set(
        packet_set,
        repair_verify_config,
        &silent_reporter,
        base_path,
        extra_files,
    )
}

fn repair_verification_is_complete(results: &crate::verify::VerificationResults) -> bool {
    results.renamed_file_count == 0
        && results.corrupted_file_count == 0
        && results.missing_file_count == 0
}

fn rename_only_repair_result(
    results: &crate::verify::VerificationResults,
    renamed_files: Vec<String>,
) -> RepairResult {
    let verified_files: Vec<_> = results
        .files
        .iter()
        .filter(|file| file.status == crate::verify::FileStatus::Present)
        .map(|file| file.file_name.clone())
        .collect();

    if repair_verification_is_complete(results) {
        if renamed_files.is_empty() {
            RepairResult::NoRepairNeeded {
                files_verified: verified_files.len(),
                verified_files,
                message: "All files are already present and valid.".to_string(),
            }
        } else {
            RepairResult::Success {
                files_repaired: renamed_files.len(),
                files_verified: verified_files.len(),
                repaired_files: renamed_files.clone(),
                verified_files,
                message: format!(
                    "Successfully restored {} renamed file(s)",
                    renamed_files.len()
                ),
            }
        }
    } else {
        RepairResult::Failed {
            files_failed: results
                .files
                .iter()
                .filter(|file| file.status != crate::verify::FileStatus::Present)
                .map(|file| file.file_name.clone())
                .collect(),
            files_verified: verified_files.len(),
            verified_files,
            message: "Rename-only repair could not restore all files.".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_chunk_size_respects_memory_limit() {
        assert_eq!(
            calculate_repair_chunk_size(1024 * 1024, None).unwrap(),
            1024 * 1024
        );
        assert_eq!(
            calculate_repair_chunk_size(1024 * 1024, Some(128 * 1024)).unwrap(),
            128 * 1024
        );
        assert!(calculate_repair_chunk_size(1024, Some(0)).is_err());
        assert!(calculate_repair_chunk_size(1024, Some(1)).is_err());
        assert_eq!(calculate_repair_chunk_size(1024, Some(7)).unwrap(), 4);
        assert_eq!(
            calculate_repair_chunk_size(1024 * 1024, Some(32 * 1024)).unwrap(),
            32 * 1024
        );
    }

    #[test]
    fn repair_chunk_size_never_exceeds_small_slice_limit() {
        assert_eq!(calculate_repair_chunk_size(1024, Some(1023)).unwrap(), 1020);
        assert_eq!(calculate_repair_chunk_size(3, Some(3)).unwrap(), 3);
    }

    #[test]
    fn filter_extra_files_drops_targets_and_par2_volumes() {
        use crate::domain::{Crc32Value, FileId, Md5Hash, RecoverySetId};
        use crate::packets::{
            FileDescriptionPacket, InputFileSliceChecksumPacket, MainPacket, Packet,
        };
        use tempfile::TempDir;

        let temp = TempDir::new().expect("temp dir");
        let target_path = temp.path().join("data.bin");
        let par2_path = temp.path().join("data.par2");
        let extra_path = temp.path().join("renamed_extra.bin");
        std::fs::write(&target_path, b"abc").expect("write target");
        std::fs::write(&par2_path, b"par2").expect("write par2");
        std::fs::write(&extra_path, b"xyz").expect("write extra");

        let file_id = FileId::new([1u8; 16]);
        let set_id = RecoverySetId::new([2u8; 16]);
        let packet_set = crate::par2_files::PacketSet {
            packets: vec![
                Packet::Main(MainPacket {
                    length: 88,
                    md5: Md5Hash::new([0u8; 16]),
                    set_id,
                    slice_size: 4,
                    file_count: 1,
                    file_ids: vec![file_id],
                    non_recovery_file_ids: Vec::new(),
                }),
                Packet::FileDescription(FileDescriptionPacket {
                    length: 128,
                    md5: Md5Hash::new([0u8; 16]),
                    set_id,
                    packet_type: *b"PAR 2.0\0FileDesc",
                    file_id,
                    md5_hash: Md5Hash::new([0u8; 16]),
                    md5_16k: Md5Hash::new([0u8; 16]),
                    file_length: 3,
                    file_name: b"data.bin".to_vec(),
                }),
                Packet::InputFileSliceChecksum(InputFileSliceChecksumPacket {
                    length: 100,
                    md5: Md5Hash::new([0u8; 16]),
                    set_id,
                    file_id,
                    slice_checksums: vec![(Md5Hash::new([0u8; 16]), Crc32Value::new(0))],
                }),
            ],
            recovery_block_count: 0,
            base_dir: temp.path().to_path_buf(),
        };

        assert!(packet_set_has_complete_ifsc(&packet_set));

        let filtered = filter_extra_files_for_repair(
            &packet_set,
            temp.path(),
            &[target_path, par2_path, extra_path.clone()],
        );
        assert_eq!(filtered, vec![extra_path]);
    }
}
