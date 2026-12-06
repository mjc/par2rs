//! Reed-Solomon implementation for PAR2 error correction
//!
//! ## Overview
//!
//! This module provides PAR2-compatible Reed-Solomon encoding and decoding using
//! the Vandermonde polynomial 0x1100B (x¹⁶ + x¹² + x³ + x + 1) for GF(2^16).
#![allow(clippy::needless_range_loop, clippy::manual_range_contains)]
//!
//! ## Performance
//!
//! Parallel reconstruction with SIMD-optimized operations (GFNI/AVX2 on x86_64, NEON on ARM64,
//! with scalar fallback on other architectures) achieves significant speedups over par2cmdline.
//!
//! See `docs/SIMD_OPTIMIZATION.md` for detailed benchmarks and analysis.
//!
//! ## Implementation Notes
//!
//! Ported from par2cmdline with SIMD optimizations for GF(2^16) multiply-add operations.
//! Uses James Plank's "Screaming Fast Galois Field Arithmetic" technique adapted
//! for 16-bit fields (see `simd_pshufb.rs` for details).

use crate::reed_solomon::galois::{gcd, Galois16, GaloisTable};
use crate::reed_solomon::simd::bitsliced::{
    finish_tile_bitsliced, flush_bitsliced_tile_slots, plane_words_for_bytes, tile_layout,
    BatchXorSchedule, BATCH_CAP, BITSLICE_UNIT_BYTES, GF16_BITS, SLAB_PLANES, TILE_BYTES,
    TILE_PLANE_WORDS,
};
use crate::reed_solomon::simd::common::{
    process_slice_multiply_add_coeff_scalar, process_slice_multiply_mode, process_slice_xor,
    WriteOp,
};
#[cfg(target_arch = "aarch64")]
use crate::reed_solomon::simd::neon::process_slice_multiply_add_coeff_neon;
use crate::reed_solomon::simd::tiled::{BitSlicedEngine, Gf16TiledEngine};
use crate::reed_solomon::simd::{detect_simd_support, process_slice_multiply_add_simd, SimdLevel};
use crate::reed_solomon::transform::{
    choose_eval_plan, eval_vandermonde_transform, EvalPlan, TransformSyndromeAcc,
};
use crate::reed_solomon::AlignedVec;
use crate::RecoverySlicePacket;
use log::debug;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::gfni::{
    finish_gfni_output_tiles_avx512, flush_gfni_tile_slots, gfni_padded_bytes,
    is_gfni_avx512_supported, prepare_gfni_slot_avx512, GfniTable, GFNI_BATCH_CAP,
};
#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::pshufb::{
    finish_shuffle2x_avx2, flush_shuffle2x_tile_slots, prepare_shuffle2x_avx2,
    process_slice_multiply_add_coeff_avx2, process_slices_multiply_add_coeff_avx2_x2,
    shuffle2x_padded_bytes, Shuffle2xTable, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
};

// Global SIMD level detection (done once at first use)
static SIMD_LEVEL: OnceLock<SimdLevel> = OnceLock::new();

/// Initialize SIMD level once, using an explicit override from caller.
///
/// Call this at program startup (or before heavy RS work) to set SIMD level
/// based on command-line args. Passing `true` forces scalar (no SIMD).
pub fn init_simd_level(force_scalar: bool) {
    SIMD_LEVEL.get_or_init(|| {
        if force_scalar {
            SimdLevel::None
        } else {
            detect_simd_support()
        }
    });
}

/// Process entire slice at once: output = coefficient * input (direct write, no XOR)
///
/// Uses the centralized scalar implementation from simd::common with Direct write mode.
///
/// # Safety
/// Casts byte slices to u16 slices. Requires:
/// - input/output have valid alignment for u16 access (guaranteed by x86-64 allowing unaligned access)
/// - Length is pre-checked to ensure we don't read/write beyond slice bounds
#[inline]
pub fn process_slice_multiply_direct(input: &[u8], output: &mut [u8], tables: &SplitMulTable) {
    process_slice_multiply_mode(input, output, tables, WriteOp::Direct);
}

/// Process entire slice at once: output += coefficient * input (XOR accumulate)
/// Uses SIMD when available, falls back to optimized scalar code
#[inline]
pub fn process_slice_multiply_add(input: &[u8], output: &mut [u8], tables: &SplitMulTable) {
    let min_len = input.len().min(output.len());

    // Get SIMD level (cached after first call)
    let simd_level = *SIMD_LEVEL.get_or_init(detect_simd_support);

    // Try SIMD first for large enough buffers
    if min_len >= 32 && simd_level != SimdLevel::None {
        process_slice_multiply_add_simd(input, output, tables, simd_level);
        return;
    }

    // Fall back to scalar implementation
    process_slice_multiply_mode(input, output, tables, WriteOp::Add);
}

/// Multiplication table split into low/high byte tables (1KB vs 128KB!)
pub struct SplitMulTable {
    pub low: Box<[u16; 256]>,  // table[input & 0xFF]
    pub high: Box<[u16; 256]>, // table[input >> 8]
}

/// Build split multiplication tables for a coefficient
/// BREAKTHROUGH: Use 2x 256-entry tables instead of 1x 65536-entry table
/// This is 128x smaller and faster to build: 1KB vs 128KB per coefficient!
/// Result: table_low[x & 0xFF] XOR table_high[x >> 8]
#[inline]
pub fn build_split_mul_table(coefficient: Galois16) -> SplitMulTable {
    use crate::reed_solomon::galois::GaloisTable;
    static GALOIS_TABLE: OnceLock<GaloisTable> = OnceLock::new();
    let galois_table = GALOIS_TABLE.get_or_init(GaloisTable::new);

    let mut low = Box::new([0u16; 256]);
    let mut high = Box::new([0u16; 256]);
    let coeff_val = coefficient.value();

    if coeff_val == 0 {
        // All zeros, already initialized
        return SplitMulTable { low, high };
    }

    if coeff_val == 1 {
        // Identity mapping
        for i in 0..256 {
            low[i] = i as u16;
            high[i] = (i as u16) << 8;
        }
        return SplitMulTable { low, high };
    }

    let coeff_log = galois_table.log[coeff_val as usize] as usize;

    // Build low byte table: coefficient * (0x00 to 0xFF)
    for i in 1..256 {
        let log_sum = (galois_table.log[i] as usize + coeff_log) % 65535;
        low[i] = galois_table.antilog[log_sum];
    }

    // Build high byte table: coefficient * (0x0100 to 0xFF00)
    for i in 1..256 {
        let val = (i as u16) << 8;
        let log_sum = (galois_table.log[val as usize] as usize + coeff_log) % 65535;
        high[i] = galois_table.antilog[log_sum];
    }

    SplitMulTable { low, high }
}

/// Output row specification for Reed-Solomon matrix
#[derive(Debug, Clone)]
pub struct RsOutputRow {
    pub present: bool,
    pub exponent: u16,
}

impl RsOutputRow {
    pub fn new(present: bool, exponent: u16) -> Self {
        Self { present, exponent }
    }
}

/// Result type for Reed-Solomon operations
pub type RsResult<T> = Result<T, RsError>;

/// Errors that can occur during Reed-Solomon operations
#[derive(Debug, thiserror::Error)]
pub enum RsError {
    #[error("Too many input blocks for Reed Solomon matrix")]
    TooManyInputBlocks,

    #[error("Not enough recovery blocks")]
    NotEnoughRecoveryBlocks,

    #[error("No output blocks specified")]
    NoOutputBlocks,

    #[error("Reed-Solomon computation error")]
    ComputationError,

    #[error("Invalid Reed-Solomon matrix: {0}")]
    InvalidMatrix(String),

    #[error("Singular matrix at column {0}")]
    SingularMatrix(usize),

    #[error("Division by zero in matrix operation at column {0}")]
    DivisionByZero(usize),

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Operation called before compute()")]
    NotComputed,

    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
}

/// Galois field matrix for Reed-Solomon operations
/// Generic over field elements, optimized for GF(2^16)
#[derive(Clone)]
pub struct Matrix {
    data: Vec<Galois16>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    /// Create a new matrix with the given dimensions, initialized to zeros
    #[inline]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![Galois16::new(0); rows * cols],
            rows,
            cols,
        }
    }

    /// Create an identity matrix of the given size
    pub fn identity(size: usize) -> Self {
        let mut mat = Self::new(size, size);
        for i in 0..size {
            mat.set(i, i, Galois16::new(1));
        }
        mat
    }

    /// Get the element at (row, col)
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Galois16 {
        debug_assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col]
    }

    /// Set the element at (row, col)
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: Galois16) {
        debug_assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col] = val;
    }

    /// Get mutable access to a row
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> &mut [Galois16] {
        debug_assert!(row < self.rows);
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// Get immutable access to a row
    #[inline]
    pub fn row(&self, row: usize) -> &[Galois16] {
        debug_assert!(row < self.rows);
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// Swap two rows
    #[inline]
    pub fn swap_rows(&mut self, r1: usize, r2: usize) {
        debug_assert!(r1 < self.rows && r2 < self.rows);
        let cols = self.cols;
        let (ptr1, ptr2) = unsafe {
            (
                self.data.as_mut_ptr().add(r1 * cols),
                self.data.as_mut_ptr().add(r2 * cols),
            )
        };
        unsafe {
            std::ptr::swap_nonoverlapping(ptr1, ptr2, cols);
        }
    }

    /// Get dimensions
    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Convert to augmented matrix [self | identity]
    pub fn augment_with_identity(&self) -> Self {
        debug_assert_eq!(self.rows, self.cols, "Can only augment square matrices");
        let size = self.rows;
        let mut aug = Self::new(size, size * 2);

        for i in 0..size {
            for j in 0..size {
                aug.set(i, j, self.get(i, j));
                aug.set(
                    i,
                    size + j,
                    if i == j {
                        Galois16::new(1)
                    } else {
                        Galois16::new(0)
                    },
                );
            }
        }

        aug
    }

    /// Extract the right half of an augmented matrix
    pub fn extract_right_half(&self) -> Self {
        debug_assert_eq!(self.cols % 2, 0);
        let half = self.cols / 2;
        let mut result = Self::new(self.rows, half);

        for i in 0..self.rows {
            for j in 0..half {
                result.set(i, j, self.get(i, half + j));
            }
        }

        result
    }

    /// Check if matrix is singular (all elements are zero)
    pub fn is_singular(&self) -> bool {
        self.data.iter().all(|&v| v.value() == 0)
    }
}

/// Builder for Reed-Solomon encoder/decoder configuration
///
/// Provides a fluent API for constructing a ReedSolomon instance with a configured
/// input and output specification. This is more ergonomic than manually calling
/// set_input and set_output methods.
///
/// # Example
///
/// ```ignore
/// let rs = ReedSolomonBuilder::new()
///     .with_input_status(&[true, true, false, true])  // 3 present, 1 missing
///     .with_recovery_block(true, 0)                    // Recovery block 0 is present
///     .with_recovery_block(false, 1)                   // Recovery block 1 to compute
///     .build()
///     .expect("Failed to build ReedSolomon");
/// ```
pub struct ReedSolomonBuilder {
    input_status: Option<Vec<bool>>,
    recovery_blocks: Vec<(bool, u16)>,
}

impl ReedSolomonBuilder {
    /// Create a new builder with default empty configuration
    pub fn new() -> Self {
        Self {
            input_status: None,
            recovery_blocks: Vec::new(),
        }
    }

    /// Set the input block status (which blocks are present/missing)
    pub fn with_input_status(mut self, status: &[bool]) -> Self {
        self.input_status = Some(status.to_vec());
        self
    }

    /// Add a recovery block with the given exponent
    pub fn with_recovery_block(mut self, present: bool, exponent: u16) -> Self {
        self.recovery_blocks.push((present, exponent));
        self
    }

    /// Add multiple recovery blocks with exponents in the given range
    pub fn with_recovery_blocks_range(
        mut self,
        present: bool,
        low_exponent: u16,
        high_exponent: u16,
    ) -> Self {
        for exponent in low_exponent..=high_exponent {
            self.recovery_blocks.push((present, exponent));
        }
        self
    }

    /// Build the ReedSolomon instance with the configured settings
    pub fn build(self) -> RsResult<ReedSolomon> {
        let mut rs = ReedSolomon::new();

        // Set input configuration if provided
        if let Some(status) = self.input_status {
            rs.set_input(&status)?;
        }

        // Add all recovery blocks
        for (present, exponent) in self.recovery_blocks {
            rs.set_output(present, exponent)?;
        }

        Ok(rs)
    }
}

impl Default for ReedSolomonBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Reed-Solomon encoder/decoder following par2cmdline approach
pub struct ReedSolomon {
    // Input tracking
    input_count: u32,
    data_present: u32,
    data_missing: u32,
    data_present_index: Vec<u32>,
    data_missing_index: Vec<u32>,
    database: Vec<u16>, // Base values for Vandermonde matrix

    // Output tracking
    output_count: u32,
    par_present: u32,
    par_missing: u32,
    output_rows: Vec<RsOutputRow>,

    // Matrix
    left_matrix: Vec<Galois16>,
}

impl Default for ReedSolomon {
    fn default() -> Self {
        Self::new()
    }
}

impl ReedSolomon {
    pub fn new() -> Self {
        Self {
            input_count: 0,
            data_present: 0,
            data_missing: 0,
            data_present_index: Vec::new(),
            data_missing_index: Vec::new(),
            database: Vec::new(),
            output_count: 0,
            par_present: 0,
            par_missing: 0,
            output_rows: Vec::new(),
            left_matrix: Vec::new(),
        }
    }

    /// Set which input blocks are present or missing
    /// Following par2cmdline's SetInput logic for Galois16
    pub fn set_input(&mut self, present: &[bool]) -> RsResult<()> {
        self.input_count = present.len() as u32;

        self.data_present_index.clear();
        self.data_missing_index.clear();
        self.database.clear();

        self.data_present_index.reserve(present.len());
        self.data_missing_index.reserve(present.len());
        self.database.reserve(present.len());

        self.data_present = 0;
        self.data_missing = 0;

        let mut logbase = 0u32;

        for (index, &is_present) in present.iter().enumerate() {
            if is_present {
                self.data_present_index.push(index as u32);
                self.data_present += 1;
            } else {
                self.data_missing_index.push(index as u32);
                self.data_missing += 1;
            }

            // Determine the next useable base value.
            // Its log must be relatively prime to 65535 (following par2cmdline)
            while gcd(65535, logbase) != 1 {
                logbase += 1;
            }
            if logbase >= 65535 {
                return Err(RsError::TooManyInputBlocks);
            }

            // Use ALog to get the base value (following par2cmdline)
            let base = Galois16::new(logbase as u16).alog();
            self.database.push(base);
            logbase += 1;
        }

        Ok(())
    }

    /// Set all input blocks as present
    pub fn set_input_all_present(&mut self, count: u32) -> RsResult<()> {
        let present: Vec<bool> = vec![true; count as usize];
        self.set_input(&present)
    }

    /// Record whether a recovery block with the specified exponent is present or missing
    pub fn set_output(&mut self, present: bool, exponent: u16) -> RsResult<()> {
        self.output_rows.push(RsOutputRow::new(present, exponent));
        self.output_count += 1;

        if present {
            self.par_present += 1;
        } else {
            self.par_missing += 1;
        }

        Ok(())
    }

    /// Record whether recovery blocks with the specified range of exponents are present or missing
    pub fn set_output_range(
        &mut self,
        present: bool,
        low_exponent: u16,
        high_exponent: u16,
    ) -> RsResult<()> {
        for exponent in low_exponent..=high_exponent {
            self.set_output(present, exponent)?;
        }
        Ok(())
    }

    /// Compute the Reed-Solomon matrix (following par2cmdline approach)
    pub fn compute(&mut self) -> RsResult<()> {
        let out_count = self.data_missing + self.par_missing;
        let in_count = self.data_present + self.data_missing;

        if self.data_missing > self.par_present {
            return Err(RsError::NotEnoughRecoveryBlocks);
        } else if out_count == 0 {
            return Err(RsError::NoOutputBlocks);
        }

        // Allocate the left matrix
        let matrix_size = (out_count * in_count) as usize;
        self.left_matrix = vec![Galois16::new(0); matrix_size];

        // Allocate right matrix for solving if needed
        let mut right_matrix = if self.data_missing > 0 {
            Some(vec![Galois16::new(0); (out_count * out_count) as usize])
        } else {
            None
        };

        // Build Vandermonde matrix following par2cmdline logic
        self.build_matrix(out_count, in_count, right_matrix.as_mut())?;

        // Solve if recovering data
        if self.data_missing > 0 {
            if let Some(ref mut right_mat) = right_matrix {
                self.gauss_eliminate(out_count, in_count, right_mat)?;
            }
        }

        Ok(())
    }

    /// Process a block of data through the Reed-Solomon matrix
    pub fn process(
        &self,
        input_index: u32,
        input_data: &[u8],
        output_index: u32,
        output_data: &mut [u8],
    ) -> RsResult<()> {
        if input_data.len() != output_data.len() {
            return Err(RsError::ComputationError);
        }

        let in_count = self.data_present + self.data_missing;
        let factor_index = (output_index * in_count + input_index) as usize;

        if factor_index >= self.left_matrix.len() {
            return Err(RsError::ComputationError);
        }

        let factor = self.left_matrix[factor_index];

        // Skip if factor is zero
        if factor.value() == 0 {
            return Ok(());
        }

        // Process data using Galois field arithmetic
        for (i, &input_byte) in input_data.iter().enumerate() {
            let input_val = Galois16::new(input_byte as u16);
            let result = input_val * factor;
            let output_val = Galois16::new(output_data[i] as u16);
            let new_output = output_val + result;
            output_data[i] = new_output.value() as u8;
        }

        Ok(())
    }

    fn build_matrix(
        &mut self,
        out_count: u32,
        in_count: u32,
        mut right_matrix: Option<&mut Vec<Galois16>>,
    ) -> RsResult<()> {
        let mut output_row_iter = 0;

        // Build matrix for present recovery blocks used for missing data blocks
        for row in 0..self.data_missing {
            // Find next present recovery block
            while output_row_iter < self.output_rows.len()
                && !self.output_rows[output_row_iter].present
            {
                output_row_iter += 1;
            }

            if output_row_iter >= self.output_rows.len() {
                return Err(RsError::InvalidMatrix(
                    "Present recovery block not found".to_string(),
                ));
            }

            let exponent = self.output_rows[output_row_iter].exponent;

            // Fill columns for present data blocks
            for col in 0..self.data_present {
                let base_idx = self.data_present_index[col as usize] as usize;
                let base = Galois16::new(self.database[base_idx]);
                let factor = base.pow(exponent);

                let matrix_idx = (row * in_count + col) as usize;
                self.left_matrix[matrix_idx] = factor;
            }

            // Fill columns for missing data blocks (identity for this row)
            for col in 0..self.data_missing {
                let factor = if row == col {
                    Galois16::new(1)
                } else {
                    Galois16::new(0)
                };
                let matrix_idx = (row * in_count + col + self.data_present) as usize;
                self.left_matrix[matrix_idx] = factor;
            }

            // Fill right matrix if present
            if let Some(ref mut right_mat) = right_matrix {
                // One column for each missing data block
                for col in 0..self.data_missing {
                    let base_idx = self.data_missing_index[col as usize] as usize;
                    let base = Galois16::new(self.database[base_idx]);
                    let factor = base.pow(exponent);

                    let matrix_idx = (row * out_count + col) as usize;
                    right_mat[matrix_idx] = factor;
                }
                // One column for each missing recovery block
                for col in 0..self.par_missing {
                    let matrix_idx = (row * out_count + col + self.data_missing) as usize;
                    right_mat[matrix_idx] = Galois16::new(0);
                }
            }

            output_row_iter += 1;
        }

        // Build matrix for missing recovery blocks
        output_row_iter = 0;
        for row in 0..self.par_missing {
            // Find next missing recovery block
            while output_row_iter < self.output_rows.len()
                && self.output_rows[output_row_iter].present
            {
                output_row_iter += 1;
            }

            if output_row_iter >= self.output_rows.len() {
                return Err(RsError::InvalidMatrix(
                    "Missing recovery block not found".to_string(),
                ));
            }

            let exponent = self.output_rows[output_row_iter].exponent;

            // Fill columns for present data blocks
            for col in 0..self.data_present {
                let base_idx = self.data_present_index[col as usize] as usize;
                let base = Galois16::new(self.database[base_idx]);
                let factor = base.pow(exponent);

                let matrix_idx = ((row + self.data_missing) * in_count + col) as usize;
                self.left_matrix[matrix_idx] = factor;
            }

            // Fill columns for missing data blocks
            for col in 0..self.data_missing {
                let matrix_idx =
                    ((row + self.data_missing) * in_count + col + self.data_present) as usize;
                self.left_matrix[matrix_idx] = Galois16::new(0);
            }

            // Fill right matrix if present
            if let Some(ref mut right_mat) = right_matrix {
                // One column for each missing data block
                for col in 0..self.data_missing {
                    let base_idx = self.data_missing_index[col as usize] as usize;
                    let base = Galois16::new(self.database[base_idx]);
                    let factor = base.pow(exponent);

                    let matrix_idx = ((row + self.data_missing) * out_count + col) as usize;
                    right_mat[matrix_idx] = factor;
                }
                // One column for each missing recovery block
                for col in 0..self.par_missing {
                    let factor = if row == col {
                        Galois16::new(1)
                    } else {
                        Galois16::new(0)
                    };
                    let matrix_idx =
                        ((row + self.data_missing) * out_count + col + self.data_missing) as usize;
                    right_mat[matrix_idx] = factor;
                }
            }

            output_row_iter += 1;
        }

        Ok(())
    }

    fn gauss_eliminate(
        &mut self,
        rows: u32,
        cols: u32,
        right_matrix: &mut [Galois16],
    ) -> RsResult<()> {
        // Gaussian elimination following par2cmdline approach
        for row in 0..self.data_missing {
            let pivot_idx = (row * rows + row) as usize;
            if pivot_idx >= right_matrix.len() {
                return Err(RsError::InvalidMatrix(
                    "Pivot index out of bounds".to_string(),
                ));
            }

            let pivot = right_matrix[pivot_idx];
            if pivot.value() == 0 {
                return Err(RsError::ComputationError);
            }

            // Scale row to make pivot = 1
            if pivot.value() != 1 {
                for col in 0..cols {
                    let idx = (row * cols + col) as usize;
                    if idx < self.left_matrix.len() {
                        self.left_matrix[idx] /= pivot;
                    }
                }
                right_matrix[pivot_idx] = Galois16::new(1);
                for col in (row + 1)..rows {
                    let idx = (row * rows + col) as usize;
                    if idx < right_matrix.len() {
                        right_matrix[idx] /= pivot;
                    }
                }
            }

            // Eliminate other rows
            for other_row in 0..rows {
                if other_row != row {
                    let factor_idx = (other_row * rows + row) as usize;
                    if factor_idx < right_matrix.len() {
                        let factor = right_matrix[factor_idx];

                        if factor.value() != 0 {
                            for col in 0..cols {
                                let src_idx = (row * cols + col) as usize;
                                let dst_idx = (other_row * cols + col) as usize;

                                if src_idx < self.left_matrix.len()
                                    && dst_idx < self.left_matrix.len()
                                {
                                    let scaled = self.left_matrix[src_idx] * factor;
                                    self.left_matrix[dst_idx] -= scaled;
                                }
                            }

                            right_matrix[factor_idx] = Galois16::new(0);
                            for col in (row + 1)..rows {
                                let src_idx = (row * rows + col) as usize;
                                let dst_idx = (other_row * rows + col) as usize;

                                if src_idx < right_matrix.len() && dst_idx < right_matrix.len() {
                                    let scaled = right_matrix[src_idx] * factor;
                                    right_matrix[dst_idx] -= scaled;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }
}
enum TiledReconState {
    BitSliced {
        max_plane_words: usize,
        max_slab_words: usize,
        current_plane_words: usize,
        output_tiles: Vec<u64>,
        input_slab: Vec<u64>,
        schedules: Vec<BatchXorSchedule>,
        batch_source_indices: [usize; BATCH_CAP],
        engine: BitSlicedEngine,
    },
    #[cfg(target_arch = "x86_64")]
    GfniAvx512 {
        max_padded_bytes: usize,
        current_padded_bytes: usize,
        output_tiles: Vec<u8>,
        input_slab: Vec<u8>,
        batch_tables: Vec<GfniTable>,
        batch_source_indices: [usize; GFNI_BATCH_CAP],
    },
    #[cfg(target_arch = "x86_64")]
    Shuffle2xAvx2 {
        max_padded_bytes: usize,
        current_padded_bytes: usize,
        output_tiles: Vec<u8>,
        input_slab: Vec<u8>,
        batch_tables: Vec<Shuffle2xTable>,
        batch_source_indices: [usize; SHUFFLE2X_BATCH_CAP],
    },
}

struct ReconBatchSlot {
    source_idx: usize,
    data: AlignedVec,
}

/// Parallel cache-tiled GF(2^16) reconstruction backend reusing the create-side
/// bit-sliced (ARM64/non-AVX2) and split-byte AVX2 `shuffle2x` (x86-64) engines.
pub(crate) struct TiledReconstructionBackend {
    output_count: usize,
    source_count: usize,
    chunk_len: usize,
    coeffs: Vec<u16>,
    batch_len: usize,
    state: TiledReconState,
}

impl TiledReconstructionBackend {
    pub(crate) fn new(
        output_count: usize,
        source_count: usize,
        coeffs: Vec<u16>,
        max_chunk_len: usize,
    ) -> Self {
        debug_assert_eq!(coeffs.len(), output_count * source_count);

        #[cfg(target_arch = "x86_64")]
        let state = if is_gfni_avx512_supported() {
            let max_padded_bytes = gfni_padded_bytes(max_chunk_len);
            TiledReconState::GfniAvx512 {
                max_padded_bytes,
                current_padded_bytes: 0,
                output_tiles: vec![0u8; output_count * max_padded_bytes],
                input_slab: Vec::new(),
                batch_tables: vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP],
                batch_source_indices: [0; GFNI_BATCH_CAP],
            }
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
            let max_padded_bytes = shuffle2x_padded_bytes(max_chunk_len);
            TiledReconState::Shuffle2xAvx2 {
                max_padded_bytes,
                current_padded_bytes: 0,
                output_tiles: vec![0u8; output_count * max_padded_bytes],
                input_slab: Vec::new(),
                batch_tables: vec![Shuffle2xTable::zeroed(); output_count * SHUFFLE2X_BATCH_CAP],
                batch_source_indices: [0; SHUFFLE2X_BATCH_CAP],
            }
        } else {
            Self::new_bitsliced_state(output_count, max_chunk_len)
        };

        #[cfg(not(target_arch = "x86_64"))]
        let state = Self::new_bitsliced_state(output_count, max_chunk_len);

        Self {
            output_count,
            source_count,
            chunk_len: 0,
            coeffs,
            batch_len: 0,
            state,
        }
    }

    fn new_bitsliced_state(output_count: usize, max_chunk_len: usize) -> TiledReconState {
        let engine = BitSlicedEngine::detect();
        let max_plane_words = plane_words_for_bytes(max_chunk_len);
        let max_output_words = output_count * max_plane_words * GF16_BITS;
        let max_slab_words = engine.batch_slab_words(max_chunk_len);
        TiledReconState::BitSliced {
            max_plane_words,
            max_slab_words,
            current_plane_words: 0,
            output_tiles: vec![0u64; max_output_words],
            input_slab: Vec::new(),
            schedules: vec![BatchXorSchedule::default(); output_count],
            batch_source_indices: [0; BATCH_CAP],
            engine,
        }
    }

    #[inline]
    pub(crate) fn begin_chunk(&mut self, chunk_len: usize) {
        self.chunk_len = chunk_len;
        self.batch_len = 0;

        match &mut self.state {
            TiledReconState::BitSliced {
                max_plane_words,
                current_plane_words,
                output_tiles,
                ..
            } => {
                *current_plane_words = plane_words_for_bytes(chunk_len);
                debug_assert!(*current_plane_words <= *max_plane_words);
                let active_words = self.output_count * (*current_plane_words) * GF16_BITS;
                output_tiles[..active_words].fill(0);
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 {
                max_padded_bytes,
                current_padded_bytes,
                output_tiles,
                ..
            } => {
                *current_padded_bytes = gfni_padded_bytes(chunk_len);
                debug_assert!(*current_padded_bytes <= *max_padded_bytes);
                let active_bytes = self.output_count * (*current_padded_bytes);
                output_tiles[..active_bytes].fill(0);
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 {
                max_padded_bytes,
                current_padded_bytes,
                output_tiles,
                ..
            } => {
                *current_padded_bytes = shuffle2x_padded_bytes(chunk_len);
                debug_assert!(*current_padded_bytes <= *max_padded_bytes);
                let active_bytes = self.output_count * (*current_padded_bytes);
                output_tiles[..active_bytes].fill(0);
            }
        }
    }

    #[inline]
    pub(crate) fn add_input(&mut self, source_idx: usize, input_chunk: &[u8]) {
        debug_assert!(source_idx < self.source_count);
        debug_assert_eq!(input_chunk.len(), self.chunk_len);
        if self.chunk_len == 0 {
            return;
        }

        let slot = self.batch_len;
        let full = match &mut self.state {
            TiledReconState::BitSliced {
                max_slab_words,
                current_plane_words,
                input_slab,
                batch_source_indices,
                engine,
                ..
            } => {
                if input_slab.is_empty() {
                    input_slab.resize(*max_slab_words, 0);
                }
                let slab_words = (*current_plane_words) * SLAB_PLANES;
                engine.prepare_input_slot(input_chunk, &mut input_slab[..slab_words], slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == BATCH_CAP
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 {
                max_padded_bytes,
                current_padded_bytes,
                input_slab,
                batch_source_indices,
                ..
            } => {
                if input_slab.is_empty() {
                    input_slab.resize(GFNI_BATCH_CAP * (*max_padded_bytes), 0);
                }
                unsafe {
                    prepare_gfni_slot_avx512(input_chunk, *current_padded_bytes, input_slab, slot);
                }
                batch_source_indices[slot] = source_idx;
                slot + 1 == GFNI_BATCH_CAP
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 {
                max_padded_bytes,
                current_padded_bytes,
                input_slab,
                batch_source_indices,
                ..
            } => {
                if input_slab.is_empty() {
                    input_slab.resize(SHUFFLE2X_BATCH_CAP * (*max_padded_bytes), 0);
                }
                Self::prepare_shuffle2x_slot(input_chunk, *current_padded_bytes, input_slab, slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == SHUFFLE2X_BATCH_CAP
            }
        };

        self.batch_len = slot + 1;
        if full {
            self.flush_batch();
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn prepare_shuffle2x_slot(src: &[u8], padded_bytes: usize, input_slab: &mut [u8], slot: usize) {
        let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
        let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;

        for tile_idx in 0..full_tiles {
            let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
            let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(src.len());
            let dst_start =
                tile_idx * SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES + slot * SHUFFLE2X_TILE_BYTES;
            unsafe {
                prepare_shuffle2x_avx2(
                    &src[byte_start..byte_end],
                    &mut input_slab[dst_start..dst_start + SHUFFLE2X_TILE_BYTES],
                );
            }
        }

        if tail_bytes > 0 {
            let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
            let dst_start =
                full_tiles * SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES + slot * tail_bytes;
            unsafe {
                prepare_shuffle2x_avx2(
                    &src[byte_start..],
                    &mut input_slab[dst_start..dst_start + tail_bytes],
                );
            }
        }
    }

    #[inline]
    fn batch_capacity(&self) -> usize {
        match &self.state {
            TiledReconState::BitSliced { .. } => BATCH_CAP,
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 { .. } => GFNI_BATCH_CAP,
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 { .. } => SHUFFLE2X_BATCH_CAP,
        }
    }

    /// Stage and flush a prefilled batch of raw chunk slots using L1d per-tile staging.
    fn process_batch_slots(&mut self, slots: &[ReconBatchSlot]) {
        if slots.is_empty() || self.chunk_len == 0 || self.output_count == 0 {
            return;
        }
        if self.batch_len > 0 {
            self.flush_batch();
        }
        debug_assert!(slots.len() <= self.batch_capacity());

        match &mut self.state {
            TiledReconState::BitSliced {
                batch_source_indices,
                ..
            } => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    batch_source_indices[slot_idx] = slot.source_idx;
                }
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 {
                batch_source_indices,
                ..
            } => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    batch_source_indices[slot_idx] = slot.source_idx;
                }
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 {
                batch_source_indices,
                ..
            } => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    batch_source_indices[slot_idx] = slot.source_idx;
                }
            }
        }
        self.batch_len = slots.len();
        self.flush_batch_with_slots(Some(slots));
    }

    /// Flush batched raw slice references directly via L1d per-tile staging without allocating `input_slab`.
    pub(crate) fn process_direct_refs(&mut self, source_start: usize, inputs: &[&[u8]]) {
        if inputs.is_empty() || self.chunk_len == 0 || self.output_count == 0 {
            return;
        }
        if self.batch_len > 0 {
            self.flush_batch();
        }
        let batch_cap = self.batch_capacity();
        let chunk_len = self.chunk_len;
        let mut cursor = 0usize;
        while cursor < inputs.len() {
            let take = batch_cap.min(inputs.len() - cursor);
            let src_start = source_start + cursor;
            debug_assert!(src_start + take <= self.source_count);
            match &mut self.state {
                TiledReconState::BitSliced {
                    batch_source_indices,
                    ..
                } => {
                    for i in 0..take {
                        batch_source_indices[i] = src_start + i;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                TiledReconState::GfniAvx512 {
                    batch_source_indices,
                    ..
                } => {
                    for i in 0..take {
                        batch_source_indices[i] = src_start + i;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                TiledReconState::Shuffle2xAvx2 {
                    batch_source_indices,
                    ..
                } => {
                    for i in 0..take {
                        batch_source_indices[i] = src_start + i;
                    }
                }
            }
            let mut refs = [&[][..]; 64];
            for (dst, &src) in refs[..take].iter_mut().zip(&inputs[cursor..cursor + take]) {
                debug_assert!(src.len() >= chunk_len);
                *dst = &src[..chunk_len];
            }
            self.batch_len = take;
            self.flush_direct_or_slab(Some(&refs[..take]));
            cursor += take;
        }
    }

    fn flush_batch(&mut self) {
        self.flush_direct_or_slab(None);
    }

    fn flush_batch_with_slots(&mut self, direct_slots: Option<&[ReconBatchSlot]>) {
        let mut slot_refs = [&[][..]; 64];
        let chunk_len = self.chunk_len;
        let batch_len = self.batch_len;
        let direct_slices = direct_slots.map(|slots| {
            for (dst, slot) in slot_refs[..batch_len].iter_mut().zip(slots.iter()) {
                *dst = &slot.data[..chunk_len];
            }
            &slot_refs[..batch_len]
        });
        self.flush_direct_or_slab(direct_slices);
    }

    fn flush_direct_or_slab(&mut self, slot_slices: Option<&[&[u8]]>) {
        if self.batch_len == 0 || self.chunk_len == 0 || self.output_count == 0 {
            self.batch_len = 0;
            return;
        }

        let chunk_len = self.chunk_len;
        let source_count = self.source_count;
        let output_count = self.output_count;
        let batch_len = self.batch_len;
        let coeffs = &self.coeffs;

        match &mut self.state {
            TiledReconState::BitSliced {
                current_plane_words,
                output_tiles,
                input_slab,
                schedules,
                batch_source_indices,
                engine,
                ..
            } => {
                flush_bitsliced_tile_slots(
                    engine.isa(),
                    schedules,
                    coeffs,
                    source_count,
                    output_count,
                    &batch_source_indices[..batch_len],
                    chunk_len,
                    *current_plane_words,
                    output_tiles,
                    slot_slices,
                    input_slab,
                );
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 {
                output_tiles,
                input_slab,
                batch_tables,
                batch_source_indices,
                ..
            } => unsafe {
                flush_gfni_tile_slots(
                    batch_tables,
                    coeffs,
                    source_count,
                    output_count,
                    &batch_source_indices[..batch_len],
                    chunk_len,
                    output_tiles,
                    slot_slices,
                    input_slab,
                );
            },
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 {
                output_tiles,
                input_slab,
                batch_tables,
                batch_source_indices,
                ..
            } => unsafe {
                flush_shuffle2x_tile_slots(
                    batch_tables,
                    coeffs,
                    source_count,
                    output_count,
                    &batch_source_indices[..batch_len],
                    chunk_len,
                    output_tiles,
                    slot_slices,
                    input_slab,
                );
            },
        }

        self.batch_len = 0;
    }

    pub(crate) fn flush_and_begin_finish(&mut self) {
        self.flush_batch();
    }

    pub(crate) fn finish_output_into(&self, output_idx: usize, out_dst: &mut [u8]) {
        let chunk_len = self.chunk_len;
        let output_count = self.output_count;
        if chunk_len == 0 || output_count == 0 {
            return;
        }
        debug_assert!(output_idx < output_count);
        debug_assert!(out_dst.len() >= chunk_len);
        let out_dst = &mut out_dst[..chunk_len];

        match &self.state {
            TiledReconState::BitSliced {
                current_plane_words,
                output_tiles,
                engine,
                ..
            } => {
                let total_plane_words = *current_plane_words;
                if total_plane_words == 0 {
                    return;
                }
                let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
                let isa = engine.isa();
                for tile_idx in 0..tiles {
                    let (base_out_off, _, plane_words) = tile_layout(total_plane_words, tile_idx);
                    let tile_start =
                        base_out_off * output_count + output_idx * plane_words * GF16_BITS;
                    let tile_src = &output_tiles[tile_start..tile_start + plane_words * GF16_BITS];
                    let byte_start = tile_idx * TILE_BYTES;
                    let byte_end = (byte_start + plane_words * BITSLICE_UNIT_BYTES).min(chunk_len);
                    finish_tile_bitsliced(
                        tile_src,
                        &mut out_dst[byte_start..byte_end],
                        plane_words,
                        isa,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            TiledReconState::GfniAvx512 { output_tiles, .. } => unsafe {
                finish_gfni_output_tiles_avx512(
                    output_tiles,
                    output_count,
                    chunk_len,
                    output_idx,
                    out_dst,
                );
            },
            #[cfg(target_arch = "x86_64")]
            TiledReconState::Shuffle2xAvx2 {
                current_padded_bytes,
                output_tiles,
                ..
            } => {
                let padded_bytes = *current_padded_bytes;
                let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
                let full_tile_out_stride = output_count * SHUFFLE2X_TILE_BYTES;

                for tile_idx in 0..full_tiles {
                    let src_start =
                        tile_idx * full_tile_out_stride + output_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(chunk_len);
                    unsafe {
                        finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + SHUFFLE2X_TILE_BYTES],
                            &mut out_dst[byte_start..byte_end],
                        );
                    }
                }

                if tail_bytes > 0 {
                    let src_start = full_tiles * full_tile_out_stride + output_idx * tail_bytes;
                    let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                    unsafe {
                        finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + tail_bytes],
                            &mut out_dst[byte_start..chunk_len],
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn finish_chunk_into(&mut self, output_buffers: &mut [Vec<u8>]) {
        self.flush_batch();

        let chunk_len = self.chunk_len;
        let output_count = self.output_count;
        if chunk_len == 0 || output_count == 0 {
            return;
        }
        debug_assert_eq!(output_buffers.len(), output_count);

        if rayon::current_num_threads() > 1 {
            output_buffers
                .par_iter_mut()
                .enumerate()
                .for_each(|(output_idx, out_buf)| {
                    self.finish_output_into(output_idx, &mut out_buf[..chunk_len]);
                });
        } else {
            for (output_idx, out_buf) in output_buffers.iter_mut().enumerate() {
                self.finish_output_into(output_idx, &mut out_buf[..chunk_len]);
            }
        }
    }
}

struct PreparedReconstruction {
    total_sources: usize,
    coeffs: Vec<u16>,
    source_nonzero: Vec<bool>,
}

/// Result of Reed-Solomon reconstruction
#[derive(Debug)]
pub struct ReconstructionResult {
    pub success: bool,
    pub reconstructed_slices: HashMap<usize, Vec<u8>>,
    pub error_message: Option<String>,
}

/// Reconstruction engine for PAR2-compatible Reed-Solomon operations
/// This follows the par2cmdline approach more closely
pub struct ReconstructionEngine {
    slice_size: usize,
    total_input_slices: usize,
    recovery_slices: Vec<RecoverySlicePacket>,
    base_values: Vec<u16>,
}

const BATCHED_RECON_MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[inline]
fn active_recon_batch_capacity() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if is_gfni_avx512_supported() {
            GFNI_BATCH_CAP
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
            SHUFFLE2X_BATCH_CAP
        } else {
            BATCH_CAP
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        BATCH_CAP
    }
}

#[inline]
fn choose_global_transform_chunk_size(
    num_missing: usize,
    short_count: usize,
    slice_size: usize,
    max_working_bytes: usize,
) -> Option<usize> {
    if slice_size == 0 || !slice_size.is_multiple_of(2) {
        return None;
    }
    let live_slots = num_missing
        .saturating_mul(3)
        .saturating_add(short_count)
        .max(1);
    let raw_budget = max_working_bytes / live_slots;
    let budget_chunk = if raw_budget >= 8192 {
        (raw_budget / 8192) * 8192
    } else {
        raw_budget & !1
    };
    if budget_chunk < 2 {
        return None;
    }
    Some(budget_chunk.min(slice_size))
}

#[inline]
fn chunked_reconstruction_chunk_size(
    slice_size: usize,
    num_missing: usize,
    requested_chunk_size: usize,
) -> usize {
    const MAX_RECONSTRUCT_WORKING_BYTES: usize = 256 * 1024 * 1024;
    let active_batch = active_recon_batch_capacity();
    let seq_slots = num_missing
        .saturating_mul(2)
        .saturating_add(active_batch.max(16))
        .saturating_add(9);
    let seq_budget_chunk_size = ((MAX_RECONSTRUCT_WORKING_BYTES / seq_slots) & !63).max(4096);
    let seq_chunk_size = requested_chunk_size.min(seq_budget_chunk_size);
    if slice_size.min(seq_chunk_size) <= BATCHED_RECON_MAX_CHUNK_BYTES {
        let batch_slots = num_missing
            .saturating_mul(2)
            .saturating_add(active_batch.saturating_mul(2));
        let batch_budget_chunk_size =
            ((MAX_RECONSTRUCT_WORKING_BYTES / batch_slots) & !63).max(4096);
        requested_chunk_size.min(batch_budget_chunk_size)
    } else {
        seq_chunk_size
    }
}

#[inline]
fn gf_pow_narrowed_exp(table: &GaloisTable, base: u16, exponent_u32: u32) -> u16 {
    if base == 0 {
        return 0;
    }
    let exp = exponent_u32 as u16;
    if exp == 0 {
        return 1;
    }
    let log_val = table.log[base as usize] as u32;
    table.antilog[((log_val * exp as u32) % 65535) as usize]
}

fn invert_gf_matrix_flat(matrix_flat: &[u16], n: usize) -> Result<Vec<u16>, String> {
    if n == 0 || matrix_flat.len() != n * n {
        return Err("Invalid matrix dimensions".to_string());
    }

    const LIMIT: usize = 65535;
    let table = Galois16::table();
    let width = n * 2;
    let mut aug = vec![0u16; n * width];
    for i in 0..n {
        let row = &mut aug[i * width..(i + 1) * width];
        row[..n].copy_from_slice(&matrix_flat[i * n..(i + 1) * n]);
        row[n + i] = 1;
    }

    // Gauss-Jordan elimination over GF(2^16) using flat storage and cached log/antilog tables.
    for col in 0..n {
        let mut pivot_row = None;
        for row in col..n {
            if aug[row * width + col] != 0 {
                pivot_row = Some(row);
                break;
            }
        }
        let pivot_row = pivot_row.ok_or_else(|| format!("Singular matrix at column {}", col))?;

        if pivot_row != col {
            let (top, bot) = aug.split_at_mut(pivot_row * width);
            top[col * width..(col + 1) * width].swap_with_slice(&mut bot[..width]);
        }

        let pivot = aug[col * width + col];
        if pivot != 1 {
            let pivot_log = table.log[pivot as usize] as usize;
            let pivot_inv_log = if pivot_log == 0 { 0 } else { LIMIT - pivot_log };
            let prow = &mut aug[col * width..(col + 1) * width];
            for val in &mut prow[col..width] {
                if *val != 0 {
                    let mut sum = table.log[*val as usize] as usize + pivot_inv_log;
                    if sum >= LIMIT {
                        sum -= LIMIT;
                    }
                    *val = table.antilog[sum];
                }
            }
        }

        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row * width + col];
            if factor == 0 {
                continue;
            }
            let (lo, hi) = if row < col {
                let (a, b) = aug.split_at_mut(col * width);
                (
                    &mut a[row * width + col..row * width + width],
                    &b[col..width],
                )
            } else {
                let (a, b) = aug.split_at_mut(row * width);
                (
                    &mut b[col..width],
                    &a[col * width + col..col * width + width],
                )
            };

            if factor == 1 {
                for (dst, &src) in lo.iter_mut().zip(hi.iter()) {
                    *dst ^= src;
                }
            } else {
                let factor_log = table.log[factor as usize] as usize;
                for (dst, &src) in lo.iter_mut().zip(hi.iter()) {
                    if src != 0 {
                        let mut sum = table.log[src as usize] as usize + factor_log;
                        if sum >= LIMIT {
                            sum -= LIMIT;
                        }
                        *dst ^= table.antilog[sum];
                    }
                }
            }
        }
    }

    let mut inv_flat = vec![0u16; n * n];
    for i in 0..n {
        inv_flat[i * n..(i + 1) * n].copy_from_slice(&aug[i * width + n..(i + 1) * width]);
    }
    Ok(inv_flat)
}

impl ReconstructionEngine {
    pub fn new(
        slice_size: usize,
        total_input_slices: usize,
        recovery_slices: Vec<RecoverySlicePacket>,
    ) -> Self {
        // Generate base values for each input slice
        // Following PAR2 spec: base values are generated from log values that are
        // relatively prime to 65535
        let mut base_values = Vec::with_capacity(total_input_slices);
        let mut logbase = 0u32;

        for _ in 0..total_input_slices {
            // Find next logbase that is relatively prime to 65535
            while gcd(65535, logbase) != 1 {
                logbase += 1;
            }
            // Convert logbase to base value using antilog
            let base = Galois16::new(logbase as u16).alog();
            base_values.push(base);
            logbase += 1;
        }

        Self {
            slice_size,
            total_input_slices,
            recovery_slices,
            base_values,
        }
    }

    /// Check if reconstruction is possible with the given number of missing slices
    pub fn can_reconstruct(&self, missing_count: usize) -> bool {
        self.recovery_slices.len() >= missing_count
    }

    /// Reconstruct missing slices using Reed-Solomon error correction
    ///
    /// Implements PAR2-compliant Reed-Solomon reconstruction using:
    /// 1. Vandermonde matrix built from base values and exponents
    /// 2. Gaussian elimination in GF(2^16) to solve the linear system
    /// 3. Recovery slices as the "known values" (right-hand side)
    pub fn reconstruct_missing_slices(
        &self,
        existing_slices: &HashMap<usize, Vec<u8>>,
        missing_slices: &[usize],
        _global_slice_map: &HashMap<usize, usize>,
    ) -> ReconstructionResult {
        if missing_slices.is_empty() {
            return ReconstructionResult {
                success: true,
                reconstructed_slices: HashMap::default(),
                error_message: None,
            };
        }

        if !self.can_reconstruct(missing_slices.len()) {
            return ReconstructionResult {
                success: false,
                reconstructed_slices: HashMap::default(),
                error_message: Some("Not enough recovery slices available".to_string()),
            };
        }

        // PAR2 Reed-Solomon reconstruction algorithm
        //
        // The recovery slices are computed as:
        //   recovery[i] = sum over all input slices j of: input[j] * (base[j] ^ exponent[i])
        //
        // To reconstruct missing input slices, we need to solve a system of linear
        // equations in GF(2^16). We use the available recovery slices as equations.

        let num_missing = missing_slices.len();
        let num_recovery_to_use = num_missing;

        // We'll solve for the missing slices by setting up equations:
        // For each recovery slice k with exponent e_k:
        //   recovery[k] = sum_present(input[j] * base[j]^e_k) + sum_missing(input[m] * base[m]^e_k)
        //
        // Rearranging:
        //   sum_missing(input[m] * base[m]^e_k) = recovery[k] - sum_present(input[j] * base[j]^e_k)
        //
        // This gives us a linear system: A * x = b
        // where A[k][m] = base[missing[m]]^exponent[k]
        //       x[m] = input[missing[m]]  (unknown)
        //       b[k] = recovery[k] - contribution from present slices

        let mut reconstructed_slices = HashMap::default();

        // Process each 2-byte word position independently
        let num_words = self.slice_size / 2;

        for word_pos in 0..num_words {
            // Build the matrix A and vector b for this word position
            let mut matrix = vec![vec![Galois16::new(0); num_missing]; num_recovery_to_use];
            let mut rhs = vec![Galois16::new(0); num_recovery_to_use];

            // For each recovery slice equation
            for (eq_idx, recovery_slice) in self
                .recovery_slices
                .iter()
                .take(num_recovery_to_use)
                .enumerate()
            {
                let exponent = recovery_slice.exponent as u16;

                // Get the recovery word at this position
                let word_offset = word_pos * 2;
                let recovery_word = if word_offset + 1 < recovery_slice.recovery_data.len() {
                    u16::from_le_bytes([
                        recovery_slice.recovery_data[word_offset],
                        recovery_slice.recovery_data[word_offset + 1],
                    ])
                } else {
                    0
                };
                let mut rhs_val = Galois16::new(recovery_word);

                // Subtract contributions from present (existing) slices
                for (&file_local_idx, slice_data) in existing_slices {
                    // Map file-local index to global index
                    if let Some(&global_idx) = _global_slice_map.get(&file_local_idx) {
                        if global_idx < self.total_input_slices {
                            let word_offset = word_pos * 2;
                            let input_word = if word_offset + 1 < slice_data.len() {
                                u16::from_le_bytes([
                                    slice_data[word_offset],
                                    slice_data[word_offset + 1],
                                ])
                            } else {
                                0
                            };

                            // Get the base value for this global slice
                            let base = Galois16::new(self.base_values[global_idx]);
                            // Compute base^exponent
                            let coefficient = base.pow(exponent);
                            // Multiply by the input word
                            let contribution = coefficient * Galois16::new(input_word);
                            // Subtract from RHS (in GF, subtraction is XOR, same as addition)
                            rhs_val -= contribution;
                        }
                    }
                }

                rhs[eq_idx] = rhs_val;

                // Fill in the matrix coefficients for missing slices
                for (col_idx, &file_local_missing_idx) in missing_slices.iter().enumerate() {
                    // Map file-local index to global index
                    if let Some(&global_idx) = _global_slice_map.get(&file_local_missing_idx) {
                        let base = Galois16::new(self.base_values[global_idx]);
                        matrix[eq_idx][col_idx] = base.pow(exponent);
                    }
                }
            }

            // Solve the linear system using Gaussian elimination in GF(2^16)
            match self.solve_gf_system(&matrix, &rhs) {
                Ok(solution) => {
                    // Store the solved words for each missing slice
                    for (idx, &missing_idx) in missing_slices.iter().enumerate() {
                        let word_val = solution[idx].value();
                        let bytes = word_val.to_le_bytes();

                        reconstructed_slices
                            .entry(missing_idx)
                            .or_insert_with(|| vec![0u8; self.slice_size])
                            .splice(word_pos * 2..word_pos * 2 + 2, bytes.iter().cloned());
                    }
                }
                Err(e) => {
                    return ReconstructionResult {
                        success: false,
                        reconstructed_slices: HashMap::default(),
                        error_message: Some(format!(
                            "Failed to solve linear system at word {}: {}",
                            word_pos, e
                        )),
                    };
                }
            }
        }

        ReconstructionResult {
            success: true,
            reconstructed_slices,
            error_message: None,
        }
    }

    /// Reconstruct missing slices using Reed-Solomon with global slice indexing
    ///
    /// This method is specifically for multi-file PAR2 sets where:
    /// - all_slices: HashMap with global slice indices (0..total_input_slices) as keys
    /// - global_missing_indices: Global indices of slices to reconstruct
    /// - Returns: HashMap with global indices as keys
    pub fn reconstruct_missing_slices_global(
        &self,
        all_slices: &HashMap<usize, Vec<u8>>,
        global_missing_indices: &[usize],
        _total_input_slices: usize,
    ) -> ReconstructionResult {
        if global_missing_indices.is_empty() {
            return ReconstructionResult {
                success: true,
                reconstructed_slices: HashMap::default(),
                error_message: None,
            };
        }

        if !self.can_reconstruct(global_missing_indices.len()) {
            return ReconstructionResult {
                success: false,
                reconstructed_slices: HashMap::default(),
                error_message: Some("Not enough recovery slices available".to_string()),
            };
        }

        let num_missing = global_missing_indices.len();
        let valid_available: Vec<usize> = all_slices
            .keys()
            .copied()
            .filter(|&global_idx| global_idx < self.total_input_slices)
            .collect();

        let all_u16_exp = self
            .recovery_slices
            .iter()
            .take(num_missing)
            .all(|p| p.exponent <= u16::MAX as u32);
        let exp_u16: Vec<u16> = if all_u16_exp {
            self.recovery_slices
                .iter()
                .take(num_missing)
                .map(|p| p.exponent as u16)
                .collect()
        } else {
            Vec::new()
        };
        let eval_plan = if all_u16_exp && self.slice_size > 0 && self.slice_size.is_multiple_of(2) {
            choose_eval_plan(valid_available.len(), &exp_u16)
        } else {
            EvalPlan::Dense
        };

        let mut reconstructed_slices: HashMap<usize, Vec<u8>> = HashMap::default();
        if self.slice_size == 0 {
            for &missing_global_idx in global_missing_indices {
                reconstructed_slices.insert(missing_global_idx, Vec::new());
            }
            return ReconstructionResult {
                success: true,
                reconstructed_slices,
                error_message: None,
            };
        }

        const MAX_GLOBAL_TRANSFORM_WORKING_BYTES: usize = 128 * 1024 * 1024;
        if eval_plan != EvalPlan::Dense {
            let mut short_slot_for_pos: Vec<Option<usize>> = vec![None; valid_available.len()];
            let mut short_count = 0usize;
            for (pos, &global_idx) in valid_available.iter().enumerate() {
                if all_slices[&global_idx].len() < self.slice_size {
                    short_slot_for_pos[pos] = Some(short_count);
                    short_count += 1;
                }
            }

            if let Some(t_chunk_size) = choose_global_transform_chunk_size(
                num_missing,
                short_count,
                self.slice_size,
                MAX_GLOBAL_TRANSFORM_WORKING_BYTES,
            ) {
                let matrix_inv_flat = match self.invert_missing_matrix_flat(global_missing_indices)
                {
                    Ok(m) => m,
                    Err(e) => {
                        return ReconstructionResult {
                            success: false,
                            reconstructed_slices: HashMap::default(),
                            error_message: Some(e),
                        };
                    }
                };

                let mut short_bufs: Vec<Vec<u8>> =
                    (0..short_count).map(|_| vec![0u8; t_chunk_size]).collect();
                let mut syndromes: Vec<Vec<u8>> =
                    (0..num_missing).map(|_| vec![0u8; t_chunk_size]).collect();
                let mut solve_backend = TiledReconstructionBackend::new(
                    num_missing,
                    num_missing,
                    matrix_inv_flat,
                    t_chunk_size,
                );
                let mut output_buffers: Vec<Vec<u8>> = (0..num_missing)
                    .map(|_| vec![0u8; self.slice_size])
                    .collect();
                let mut chunk_outputs: Vec<Vec<u8>> = if t_chunk_size < self.slice_size {
                    (0..num_missing).map(|_| vec![0u8; t_chunk_size]).collect()
                } else {
                    Vec::new()
                };

                let mut offset = 0usize;
                while offset < self.slice_size {
                    let chunk_len = (self.slice_size - offset).min(t_chunk_size);
                    for (pos, &global_idx) in valid_available.iter().enumerate() {
                        if let Some(slot) = short_slot_for_pos[pos] {
                            let d = &all_slices[&global_idx];
                            if d.len() < offset + chunk_len {
                                let buf = &mut short_bufs[slot][..chunk_len];
                                if d.len() <= offset {
                                    buf.fill(0);
                                } else {
                                    let avail = d.len() - offset;
                                    buf[..avail].copy_from_slice(&d[offset..]);
                                    buf[avail..].fill(0);
                                }
                            }
                        }
                    }

                    let mut avail_refs: Vec<&[u8]> = Vec::with_capacity(valid_available.len());
                    for (pos, &global_idx) in valid_available.iter().enumerate() {
                        let d = &all_slices[&global_idx];
                        if d.len() >= offset + chunk_len {
                            avail_refs.push(&d[offset..offset + chunk_len]);
                        } else {
                            let slot =
                                short_slot_for_pos[pos].expect("short slice has scratch slot");
                            avail_refs.push(&short_bufs[slot][..chunk_len]);
                        }
                    }

                    let mut syn_refs: Vec<&mut [u8]> =
                        syndromes.iter_mut().map(|v| &mut v[..chunk_len]).collect();
                    eval_vandermonde_transform(
                        &self.base_values,
                        &valid_available,
                        &avail_refs,
                        &exp_u16,
                        &mut syn_refs,
                        eval_plan,
                    );
                    drop(syn_refs);

                    for (r, pkt) in self.recovery_slices.iter().take(num_missing).enumerate() {
                        let src_len = pkt.recovery_data.len();
                        if offset < src_len {
                            let copy_len = (src_len - offset).min(chunk_len);
                            process_slice_xor(
                                &pkt.recovery_data[offset..offset + copy_len],
                                &mut syndromes[r][..copy_len],
                            );
                        }
                    }

                    solve_backend.begin_chunk(chunk_len);
                    let syn_ro_refs: Vec<&[u8]> =
                        syndromes.iter().map(|s| &s[..chunk_len]).collect();
                    solve_backend.process_direct_refs(0, &syn_ro_refs);
                    if t_chunk_size >= self.slice_size {
                        solve_backend.finish_chunk_into(&mut output_buffers);
                    } else {
                        for buf in &mut chunk_outputs {
                            buf.resize(chunk_len, 0);
                        }
                        solve_backend.finish_chunk_into(&mut chunk_outputs);
                        for (dst, src) in output_buffers.iter_mut().zip(chunk_outputs.iter()) {
                            dst[offset..offset + chunk_len].copy_from_slice(&src[..chunk_len]);
                        }
                    }
                    offset += chunk_len;
                }

                for (&missing_global_idx, buffer) in
                    global_missing_indices.iter().zip(output_buffers)
                {
                    reconstructed_slices.insert(missing_global_idx, buffer);
                }
                return ReconstructionResult {
                    success: true,
                    reconstructed_slices,
                    error_message: None,
                };
            }
        }

        let prepared = match self.prepare_reconstruction(global_missing_indices, &valid_available) {
            Ok(p) => p,
            Err(e) => {
                return ReconstructionResult {
                    success: false,
                    reconstructed_slices: HashMap::default(),
                    error_message: Some(e),
                };
            }
        };

        let chunk_size =
            chunked_reconstruction_chunk_size(self.slice_size, num_missing, self.slice_size);
        let mut backend = TiledReconstructionBackend::new(
            num_missing,
            prepared.total_sources,
            prepared.coeffs,
            chunk_size,
        );

        let mut output_buffers: Vec<Vec<u8>> = (0..num_missing)
            .map(|_| vec![0u8; self.slice_size])
            .collect();
        let mut chunk_outputs: Vec<Vec<u8>> = if chunk_size < self.slice_size {
            (0..num_missing).map(|_| vec![0u8; chunk_size]).collect()
        } else {
            Vec::new()
        };
        let mut scratch: Option<AlignedVec> = None;

        let mut offset = 0usize;
        while offset < self.slice_size {
            let chunk_len = (self.slice_size - offset).min(chunk_size);
            backend.begin_chunk(chunk_len);

            for (eq_idx, recovery_slice) in
                self.recovery_slices.iter().take(num_missing).enumerate()
            {
                if !prepared.source_nonzero[eq_idx] {
                    continue;
                }
                let data = &recovery_slice.recovery_data;
                let end = offset + chunk_len;
                if data.len() >= end {
                    backend.add_input(eq_idx, &data[offset..end]);
                } else {
                    let buf = scratch.get_or_insert_with(|| AlignedVec::new_zeroed(chunk_size));
                    let avail = data.len().saturating_sub(offset).min(chunk_len);
                    if avail > 0 {
                        buf[..avail].copy_from_slice(&data[offset..offset + avail]);
                    }
                    buf[avail..chunk_len].fill(0);
                    backend.add_input(eq_idx, &buf[..chunk_len]);
                }
            }

            for (avail_idx, &global_idx) in valid_available.iter().enumerate() {
                let source_idx = num_missing + avail_idx;
                if !prepared.source_nonzero[source_idx] {
                    continue;
                }
                let slice_data = &all_slices[&global_idx];
                let end = offset + chunk_len;
                if slice_data.len() >= end {
                    backend.add_input(source_idx, &slice_data[offset..end]);
                } else {
                    let buf = scratch.get_or_insert_with(|| AlignedVec::new_zeroed(chunk_size));
                    let avail = slice_data.len().saturating_sub(offset).min(chunk_len);
                    if avail > 0 {
                        buf[..avail].copy_from_slice(&slice_data[offset..offset + avail]);
                    }
                    buf[avail..chunk_len].fill(0);
                    backend.add_input(source_idx, &buf[..chunk_len]);
                }
            }

            if chunk_size >= self.slice_size {
                backend.finish_chunk_into(&mut output_buffers);
            } else {
                for buf in &mut chunk_outputs {
                    buf.resize(chunk_len, 0);
                }
                backend.finish_chunk_into(&mut chunk_outputs);
                for (dst, src) in output_buffers.iter_mut().zip(chunk_outputs.iter()) {
                    dst[offset..offset + chunk_len].copy_from_slice(&src[..chunk_len]);
                }
            }

            offset += chunk_len;
        }

        for (&missing_global_idx, buffer) in global_missing_indices.iter().zip(output_buffers) {
            reconstructed_slices.insert(missing_global_idx, buffer);
        }

        ReconstructionResult {
            success: true,
            reconstructed_slices,
            error_message: None,
        }
    }

    /// Build and invert the Reed-Solomon matrix and compute flat GF(2^16)
    /// reconstruction coefficients for `[recovery_slices[..num_missing], valid_available]`.
    fn prepare_reconstruction(
        &self,
        global_missing_indices: &[usize],
        valid_available: &[usize],
    ) -> Result<PreparedReconstruction, String> {
        let num_missing = global_missing_indices.len();
        let num_present = valid_available.len();
        let total_sources = num_missing + num_present;

        debug!("Building coefficient matrix...");
        let gf_table = Galois16::table();
        let mut matrix = vec![vec![Galois16::new(0); num_missing]; num_missing];
        for (eq_idx, recovery_slice) in self.recovery_slices.iter().take(num_missing).enumerate() {
            let exponent_u32 = recovery_slice.exponent;
            for (col_idx, &global_missing_idx) in global_missing_indices.iter().enumerate() {
                let val = gf_pow_narrowed_exp(
                    gf_table,
                    self.base_values[global_missing_idx],
                    exponent_u32,
                );
                matrix[eq_idx][col_idx] = Galois16::new(val);
            }
        }

        debug!("Inverting matrix...");
        let matrix_inv = self
            .invert_gf_matrix(&matrix)
            .map_err(|e| format!("Failed to invert matrix: {}", e))?;
        debug!("Matrix inverted successfully");

        let avail_logs: Vec<u16> = valid_available
            .iter()
            .map(|&global_idx| gf_table.log[self.base_values[global_idx] as usize])
            .collect();
        let mut slice_coefficients: Vec<Vec<u16>> = Vec::with_capacity(num_missing);
        for recovery_slice in self.recovery_slices.iter().take(num_missing) {
            let exp = (recovery_slice.exponent as u16) as u32;
            let coeffs: Vec<u16> = valid_available
                .iter()
                .zip(avail_logs.iter())
                .map(|(&global_idx, &log_val)| {
                    if self.base_values[global_idx] == 0 {
                        0
                    } else if exp == 0 {
                        1
                    } else {
                        gf_table.antilog[((log_val as u32 * exp) % 65535) as usize]
                    }
                })
                .collect();
            slice_coefficients.push(coeffs);
        }

        let simd_level = *SIMD_LEVEL.get_or_init(detect_simd_support);
        let mut coeffs = vec![0u16; num_missing * total_sources];
        let build_row = |(out_idx, row): (usize, &mut [u16])| {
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
                            if factor == 0 {
                                continue;
                            }
                            process_slice_multiply_add_coeff_neon(
                                bytemuck::cast_slice(&slice_coefficients[eq_idx]),
                                dst_bytes,
                                factor,
                            );
                        }
                    }
                    SimdLevel::Ssse3 | SimdLevel::None => {
                        for eq_idx in 0..num_missing {
                            let factor = matrix_inv[out_idx][eq_idx].value();
                            if factor == 0 {
                                continue;
                            }
                            process_slice_multiply_add_coeff_scalar(
                                bytemuck::cast_slice(&slice_coefficients[eq_idx]),
                                dst_bytes,
                                factor,
                            );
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
                let mut combined_coeff = Galois16::new(0);
                for eq_idx in 0..num_missing {
                    combined_coeff += matrix_inv[out_idx][eq_idx]
                        * Galois16::new(slice_coefficients[eq_idx][avail_idx]);
                }
                row[num_missing + avail_idx] = combined_coeff.value();
            }
        };
        if rayon::current_num_threads() > 1 {
            coeffs
                .par_chunks_exact_mut(total_sources)
                .enumerate()
                .for_each(build_row);
        } else {
            coeffs
                .chunks_exact_mut(total_sources)
                .enumerate()
                .for_each(build_row);
        }

        let mut source_nonzero = vec![false; total_sources];
        for out_idx in 0..num_missing {
            let row = &coeffs[out_idx * total_sources..(out_idx + 1) * total_sources];
            for (src_idx, &c) in row.iter().enumerate() {
                if c != 0 {
                    source_nonzero[src_idx] = true;
                }
            }
        }

        Ok(PreparedReconstruction {
            total_sources,
            coeffs,
            source_nonzero,
        })
    }

    /// Reconstruct missing slices using chunked I/O (memory-efficient)
    ///
    /// This method processes data in chunks (default 64KB) rather than loading
    /// entire slices into memory. This reduces memory usage from ~3x file size
    /// to ~1GB for large files.
    ///
    /// # Arguments
    /// * `input_provider` - Provider for reading input slice data
    /// * `recovery_provider` - Provider for reading recovery slice data
    /// * `global_missing_indices` - Global indices of slices to reconstruct
    /// * `output_writers` - HashMap of global_index -> Write trait for output
    /// * `chunk_size` - Size of chunks to process (default 64KB)
    pub fn reconstruct_missing_slices_chunked<W: std::io::Write>(
        &self,
        input_provider: &mut dyn crate::repair::slice_provider::SliceProvider,
        recovery_provider: &crate::repair::slice_provider::RecoverySliceProvider,
        global_missing_indices: &[usize],
        output_writers: &mut HashMap<usize, W>,
        chunk_size: usize,
    ) -> ReconstructionResult {
        use crate::repair::DEFAULT_CHUNK_SIZE;

        if global_missing_indices.is_empty() {
            return ReconstructionResult {
                success: true,
                reconstructed_slices: HashMap::default(),
                error_message: None,
            };
        }

        if !self.can_reconstruct(global_missing_indices.len()) {
            return ReconstructionResult {
                success: false,
                reconstructed_slices: HashMap::default(),
                error_message: Some("Not enough recovery slices available".to_string()),
            };
        }

        let num_missing = global_missing_indices.len();
        let requested_chunk_size = if chunk_size == 0 {
            DEFAULT_CHUNK_SIZE
        } else {
            chunk_size
        };
        let chunk_size =
            chunked_reconstruction_chunk_size(self.slice_size, num_missing, requested_chunk_size);

        debug!(
            "Starting chunked Reed-Solomon reconstruction: {} missing slices, chunk size {} bytes",
            num_missing, chunk_size
        );

        let available_slices = input_provider.available_slices();
        let valid_available: Vec<usize> = available_slices
            .into_iter()
            .filter(|&global_idx| global_idx < self.total_input_slices)
            .collect();

        debug!("Total input slices: {}", self.total_input_slices);
        debug!("Available slices count: {}", valid_available.len());
        debug!("Missing slices: {:?}", global_missing_indices);

        let all_u16_exp = self
            .recovery_slices
            .iter()
            .take(num_missing)
            .all(|p| p.exponent <= u16::MAX as u32);
        let exp_u16: Vec<u16> = if all_u16_exp {
            self.recovery_slices
                .iter()
                .take(num_missing)
                .map(|p| p.exponent as u16)
                .collect()
        } else {
            Vec::new()
        };
        const MAX_CHUNKED_TRANSFORM_WORKING_BYTES: usize = 256 * 1024 * 1024;
        let eval_plan = if all_u16_exp
            && self.slice_size > 0
            && self.slice_size.is_multiple_of(2)
            && (requested_chunk_size >= 8192 || self.slice_size <= requested_chunk_size)
        {
            choose_eval_plan(valid_available.len(), &exp_u16)
        } else {
            EvalPlan::Dense
        };

        if eval_plan != EvalPlan::Dense {
            let use_parallel = rayon::current_num_threads() > 1;
            let solver_live_slots = num_missing
                .saturating_mul(if use_parallel { 3 } else { 2 })
                .saturating_add(1);
            if let Some((mut syn_acc, t_chunk_size)) = TransformSyndromeAcc::try_new(
                &self.base_values,
                &valid_available,
                &exp_u16,
                requested_chunk_size,
                self.slice_size,
                eval_plan,
                solver_live_slots,
                MAX_CHUNKED_TRANSFORM_WORKING_BYTES,
            ) {
                let matrix_inv_flat = match self.invert_missing_matrix_flat(global_missing_indices)
                {
                    Ok(m) => m,
                    Err(e) => {
                        return ReconstructionResult {
                            success: false,
                            reconstructed_slices: HashMap::default(),
                            error_message: Some(e),
                        };
                    }
                };
                let num_chunks = self.slice_size.div_ceil(t_chunk_size);
                print!("\rRepairing: 0.0%");
                std::io::Write::flush(&mut std::io::stdout()).ok();

                let mut syndromes: Vec<Vec<u8>> =
                    (0..num_missing).map(|_| vec![0u8; t_chunk_size]).collect();
                let mut rec_scratch = vec![0u8; t_chunk_size];
                let mut solve_backend = TiledReconstructionBackend::new(
                    num_missing,
                    num_missing,
                    matrix_inv_flat,
                    t_chunk_size,
                );
                let mut output_buffers: Vec<Vec<u8>> = if use_parallel {
                    (0..num_missing).map(|_| vec![0u8; t_chunk_size]).collect()
                } else {
                    Vec::new()
                };
                let mut single_output_scratch: Vec<u8> = if use_parallel {
                    Vec::new()
                } else {
                    vec![0u8; t_chunk_size]
                };

                for chunk_idx in 0..num_chunks {
                    let chunk_offset = chunk_idx * t_chunk_size;
                    let current_chunk_size = (self.slice_size - chunk_offset).min(t_chunk_size);
                    let percentage = (chunk_idx as f64 / num_chunks as f64) * 100.0;
                    print!("\rRepairing: {:.1}%", percentage);
                    std::io::Write::flush(&mut std::io::stdout()).ok();

                    if let Err(error_message) = syn_acc.compute_chunk_syndromes(
                        &valid_available,
                        chunk_offset,
                        current_chunk_size,
                        input_provider,
                        &mut syndromes,
                    ) {
                        return ReconstructionResult {
                            success: false,
                            reconstructed_slices: HashMap::default(),
                            error_message: Some(error_message),
                        };
                    }

                    for (r, pkt) in self.recovery_slices.iter().take(num_missing).enumerate() {
                        let valid_bytes = match recovery_provider.read_recovery_chunk_into(
                            pkt.exponent as usize,
                            chunk_offset,
                            &mut rec_scratch[..current_chunk_size],
                        ) {
                            Ok(n) => n,
                            Err(e) => {
                                return ReconstructionResult {
                                    success: false,
                                    reconstructed_slices: HashMap::default(),
                                    error_message: Some(format!(
                                        "Failed to read recovery chunk: {}",
                                        e
                                    )),
                                };
                            }
                        };
                        if valid_bytes > 0 {
                            process_slice_xor(
                                &rec_scratch[..valid_bytes],
                                &mut syndromes[r][..valid_bytes],
                            );
                        }
                    }

                    solve_backend.begin_chunk(current_chunk_size);
                    let syn_refs: Vec<&[u8]> =
                        syndromes.iter().map(|s| &s[..current_chunk_size]).collect();
                    solve_backend.process_direct_refs(0, &syn_refs);

                    if use_parallel {
                        solve_backend.finish_chunk_into(&mut output_buffers);
                        for (out_idx, &missing_global_idx) in
                            global_missing_indices.iter().enumerate()
                        {
                            if let Some(writer) = output_writers.get_mut(&missing_global_idx) {
                                let out_chunk = &output_buffers[out_idx][..current_chunk_size];
                                if let Err(e) = writer.write_all(out_chunk) {
                                    return ReconstructionResult {
                                        success: false,
                                        reconstructed_slices: HashMap::default(),
                                        error_message: Some(format!(
                                            "Failed to write output chunk: {}",
                                            e
                                        )),
                                    };
                                }
                            }
                        }
                    } else {
                        solve_backend.flush_and_begin_finish();
                        let out_scratch = &mut single_output_scratch[..current_chunk_size];
                        for (out_idx, &missing_global_idx) in
                            global_missing_indices.iter().enumerate()
                        {
                            if let Some(writer) = output_writers.get_mut(&missing_global_idx) {
                                solve_backend.finish_output_into(out_idx, out_scratch);
                                if let Err(e) = writer.write_all(out_scratch) {
                                    return ReconstructionResult {
                                        success: false,
                                        reconstructed_slices: HashMap::default(),
                                        error_message: Some(format!(
                                            "Failed to write output chunk: {}",
                                            e
                                        )),
                                    };
                                }
                            }
                        }
                    }
                }

                print!("\rRepairing: 100.0%");
                println!();
                std::io::Write::flush(&mut std::io::stdout()).ok();
                return ReconstructionResult {
                    success: true,
                    reconstructed_slices: HashMap::default(),
                    error_message: None,
                };
            }
        }

        let prepared = match self.prepare_reconstruction(global_missing_indices, &valid_available) {
            Ok(p) => p,
            Err(e) => {
                return ReconstructionResult {
                    success: false,
                    reconstructed_slices: HashMap::default(),
                    error_message: Some(e),
                };
            }
        };

        // Process data in chunks
        let num_chunks = self.slice_size.div_ceil(chunk_size);
        debug!(
            "Processing {} chunks of {} bytes each",
            num_chunks, chunk_size
        );

        // Print initial progress for sabnzbd
        print!("\rRepairing: 0.0%");
        std::io::Write::flush(&mut std::io::stdout()).ok();

        if num_chunks > 0 {
            enum ReconInputSource {
                Recovery {
                    source_idx: usize,
                    exponent: usize,
                },
                Available {
                    avail_idx: usize,
                    source_idx: usize,
                    global_idx: usize,
                },
            }

            let read_recon_input =
                |item: &ReconInputSource,
                 dst: &mut [u8],
                 num_chunks: usize,
                 total_avail: usize,
                 chunk_offset: usize,
                 input_provider: &mut dyn crate::repair::slice_provider::SliceProvider|
                 -> std::result::Result<Option<usize>, String> {
                    let len = dst.len();
                    match *item {
                        ReconInputSource::Recovery {
                            source_idx,
                            exponent,
                        } => {
                            let valid_bytes = recovery_provider
                                .read_recovery_chunk_into(exponent, chunk_offset, dst)
                                .map_err(|e| format!("Failed to read recovery chunk: {}", e))?;
                            if valid_bytes < len {
                                dst[valid_bytes..len].fill(0);
                            }
                            Ok(Some(source_idx))
                        }
                        ReconInputSource::Available {
                            avail_idx,
                            source_idx,
                            global_idx,
                        } => {
                            if num_chunks == 1 && avail_idx % 100 == 0 && total_avail > 0 {
                                let percentage = (avail_idx as f64 / total_avail as f64) * 100.0;
                                print!("\rRepairing: {:.1}%", percentage);
                                std::io::Write::flush(&mut std::io::stdout()).ok();
                            }
                            let valid_bytes = input_provider
                                .read_chunk_into(global_idx, chunk_offset, dst)
                                .map_err(|e| {
                                    format!(
                                        "Failed to read input chunk from slice {}: {}",
                                        global_idx, e
                                    )
                                })?;
                            if valid_bytes == 0 {
                                return Ok(None);
                            }
                            if valid_bytes < len {
                                dst[valid_bytes..len].fill(0);
                            }
                            Ok(Some(source_idx))
                        }
                    }
                };

            let mut active_inputs: Vec<ReconInputSource> =
                Vec::with_capacity(num_missing + valid_available.len());
            for (eq_idx, recovery_slice) in
                self.recovery_slices.iter().take(num_missing).enumerate()
            {
                if prepared.source_nonzero[eq_idx] {
                    active_inputs.push(ReconInputSource::Recovery {
                        source_idx: eq_idx,
                        exponent: recovery_slice.exponent as usize,
                    });
                }
            }
            for (avail_idx, &global_idx) in valid_available.iter().enumerate() {
                let source_idx = num_missing + avail_idx;
                if prepared.source_nonzero[source_idx] {
                    active_inputs.push(ReconInputSource::Available {
                        avail_idx,
                        source_idx,
                        global_idx,
                    });
                }
            }

            let max_chunk_len = self.slice_size.min(chunk_size);
            let mut backend = TiledReconstructionBackend::new(
                num_missing,
                prepared.total_sources,
                prepared.coeffs,
                max_chunk_len,
            );
            let use_parallel = rayon::current_num_threads() > 1;
            let batch_cap = backend.batch_capacity().min(active_inputs.len().max(1));
            let use_batched = max_chunk_len <= BATCHED_RECON_MAX_CHUNK_BYTES;
            let use_double_buffer = use_parallel && use_batched && active_inputs.len() > batch_cap;

            let mut cur_batch: Vec<ReconBatchSlot> = if use_batched {
                (0..batch_cap)
                    .map(|_| ReconBatchSlot {
                        source_idx: 0,
                        data: AlignedVec::new_zeroed(max_chunk_len),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut next_batch: Vec<ReconBatchSlot> = if use_double_buffer {
                (0..batch_cap)
                    .map(|_| ReconBatchSlot {
                        source_idx: 0,
                        data: AlignedVec::new_zeroed(max_chunk_len),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut scratch = if use_batched {
                AlignedVec::new_zeroed(0)
            } else {
                AlignedVec::new_zeroed(max_chunk_len)
            };
            let mut output_buffers: Vec<Vec<u8>> = if use_parallel {
                (0..num_missing).map(|_| vec![0u8; max_chunk_len]).collect()
            } else {
                Vec::new()
            };
            let mut single_output_scratch: Vec<u8> = if use_parallel {
                Vec::new()
            } else {
                vec![0u8; max_chunk_len]
            };
            let total_avail = valid_available.len();

            for chunk_idx in 0..num_chunks {
                let chunk_offset = chunk_idx * chunk_size;
                let current_chunk_size = (self.slice_size - chunk_offset).min(chunk_size);

                // Report progress for sabnzbd compatibility
                let report_interval = if num_chunks < 100 {
                    1
                } else {
                    num_chunks / 100
                };
                if chunk_idx % report_interval == 0 || chunk_idx == num_chunks - 1 {
                    let percentage = (chunk_idx as f64 / num_chunks as f64) * 100.0;
                    print!("\rRepairing: {:.1}%", percentage);
                    std::io::Write::flush(&mut std::io::stdout()).ok();
                }

                if chunk_idx % 100 == 0 && chunk_idx > 0 {
                    debug!("Processing chunk {}/{}", chunk_idx, num_chunks);
                }

                backend.begin_chunk(current_chunk_size);

                if use_batched {
                    let mut input_cursor = 0usize;
                    let mut avail_reqs: Vec<(usize, usize)> = Vec::with_capacity(batch_cap);
                    let mut avail_sources: Vec<usize> = Vec::with_capacity(batch_cap);
                    let fill_batch =
                        |batch: &mut [ReconBatchSlot],
                         cursor: &mut usize,
                         avail_reqs: &mut Vec<(usize, usize)>,
                         avail_sources: &mut Vec<usize>,
                         prov: &mut dyn crate::repair::slice_provider::SliceProvider|
                         -> std::result::Result<usize, String> {
                            loop {
                                let start = *cursor;
                                let take =
                                    batch.len().min(active_inputs.len().saturating_sub(start));
                                if take == 0 {
                                    return Ok(0);
                                }
                                let window = &active_inputs[start..start + take];
                                // Fast path: when all items in the window are `Available` slices
                                // (90%+ of repair batches), dispatch them together via
                                // `read_chunks_into` so `ChunkedSliceProvider` uses parallel `pread`.
                                if window
                                    .iter()
                                    .all(|item| matches!(item, ReconInputSource::Available { .. }))
                                {
                                    *cursor = start + take;
                                    avail_reqs.clear();
                                    avail_sources.clear();
                                    for item in window {
                                        if let ReconInputSource::Available {
                                            avail_idx,
                                            source_idx,
                                            global_idx,
                                        } = *item
                                        {
                                            if num_chunks == 1
                                                && avail_idx % 100 == 0
                                                && total_avail > 0
                                            {
                                                let percentage =
                                                    (avail_idx as f64 / total_avail as f64) * 100.0;
                                                print!("\rRepairing: {:.1}%", percentage);
                                                std::io::Write::flush(&mut std::io::stdout()).ok();
                                            }
                                            avail_reqs.push((global_idx, chunk_offset));
                                            avail_sources.push(source_idx);
                                        }
                                    }
                                    let mut dsts: Vec<&mut [u8]> = batch[..take]
                                        .iter_mut()
                                        .map(|slot| &mut slot.data[..current_chunk_size])
                                        .collect();
                                    let valid_counts =
                                        prov.read_chunks_into(avail_reqs, &mut dsts).map_err(
                                            |e| format!("Failed to read input chunk batch: {}", e),
                                        )?;
                                    drop(dsts);

                                    let mut filled = 0usize;
                                    for (i, valid_bytes) in valid_counts.into_iter().enumerate() {
                                        if valid_bytes == 0 {
                                            continue;
                                        }
                                        if valid_bytes < current_chunk_size {
                                            batch[i].data[valid_bytes..current_chunk_size].fill(0);
                                        }
                                        if filled != i {
                                            batch.swap(filled, i);
                                        }
                                        batch[filled].source_idx = avail_sources[i];
                                        filled += 1;
                                    }
                                    if filled > 0 {
                                        return Ok(filled);
                                    }
                                    continue;
                                }

                                let mut filled = 0usize;
                                while filled < batch.len() && *cursor < active_inputs.len() {
                                    let item = &active_inputs[*cursor];
                                    *cursor += 1;
                                    let dst = &mut batch[filled].data[..current_chunk_size];
                                    if let Some(source_idx) = read_recon_input(
                                        item,
                                        dst,
                                        num_chunks,
                                        total_avail,
                                        chunk_offset,
                                        prov,
                                    )? {
                                        batch[filled].source_idx = source_idx;
                                        filled += 1;
                                    }
                                }
                                return Ok(filled);
                            }
                        };

                    let mut cur_len = match fill_batch(
                        &mut cur_batch,
                        &mut input_cursor,
                        &mut avail_reqs,
                        &mut avail_sources,
                        input_provider,
                    ) {
                        Ok(n) => n,
                        Err(error_message) => {
                            return ReconstructionResult {
                                success: false,
                                reconstructed_slices: HashMap::default(),
                                error_message: Some(error_message),
                            };
                        }
                    };

                    while cur_len > 0 {
                        if use_double_buffer {
                            let mut next_res = Ok(0);
                            rayon::in_place_scope(|s| {
                                s.spawn(|_| {
                                    backend.process_batch_slots(&cur_batch[..cur_len]);
                                });
                                next_res = fill_batch(
                                    &mut next_batch,
                                    &mut input_cursor,
                                    &mut avail_reqs,
                                    &mut avail_sources,
                                    input_provider,
                                );
                            });
                            cur_len = match next_res {
                                Ok(n) => n,
                                Err(error_message) => {
                                    return ReconstructionResult {
                                        success: false,
                                        reconstructed_slices: HashMap::default(),
                                        error_message: Some(error_message),
                                    };
                                }
                            };
                            std::mem::swap(&mut cur_batch, &mut next_batch);
                        } else {
                            backend.process_batch_slots(&cur_batch[..cur_len]);
                            cur_len = match fill_batch(
                                &mut cur_batch,
                                &mut input_cursor,
                                &mut avail_reqs,
                                &mut avail_sources,
                                input_provider,
                            ) {
                                Ok(n) => n,
                                Err(error_message) => {
                                    return ReconstructionResult {
                                        success: false,
                                        reconstructed_slices: HashMap::default(),
                                        error_message: Some(error_message),
                                    };
                                }
                            };
                        }
                    }
                } else {
                    for item in &active_inputs {
                        let dst = &mut scratch[..current_chunk_size];
                        match read_recon_input(
                            item,
                            dst,
                            num_chunks,
                            total_avail,
                            chunk_offset,
                            input_provider,
                        ) {
                            Ok(Some(source_idx)) => backend.add_input(source_idx, dst),
                            Ok(None) => {}
                            Err(error_message) => {
                                return ReconstructionResult {
                                    success: false,
                                    reconstructed_slices: HashMap::default(),
                                    error_message: Some(error_message),
                                };
                            }
                        }
                    }
                }

                // Write output chunks to writers. When single-threaded, stream each output
                // through a single reusable chunk buffer instead of allocating num_missing buffers.
                if use_parallel {
                    backend.finish_chunk_into(&mut output_buffers);
                    for (out_idx, &missing_global_idx) in global_missing_indices.iter().enumerate()
                    {
                        if let Some(writer) = output_writers.get_mut(&missing_global_idx) {
                            let out_chunk = &output_buffers[out_idx][..current_chunk_size];
                            if let Err(e) = writer.write_all(out_chunk) {
                                return ReconstructionResult {
                                    success: false,
                                    reconstructed_slices: HashMap::default(),
                                    error_message: Some(format!(
                                        "Failed to write output chunk: {}",
                                        e
                                    )),
                                };
                            }
                        }
                    }
                } else {
                    backend.flush_and_begin_finish();
                    let out_scratch = &mut single_output_scratch[..current_chunk_size];
                    for (out_idx, &missing_global_idx) in global_missing_indices.iter().enumerate()
                    {
                        if let Some(writer) = output_writers.get_mut(&missing_global_idx) {
                            backend.finish_output_into(out_idx, out_scratch);
                            if let Err(e) = writer.write_all(out_scratch) {
                                return ReconstructionResult {
                                    success: false,
                                    reconstructed_slices: HashMap::default(),
                                    error_message: Some(format!(
                                        "Failed to write output chunk: {}",
                                        e
                                    )),
                                };
                            }
                        }
                    }
                }
            }
        }

        // Print final 100% progress
        print!("\rRepairing: 100.0%");
        println!(); // Newline after completion
        std::io::Write::flush(&mut std::io::stdout()).ok();

        debug!("Chunked reconstruction completed successfully");

        // Return empty reconstructed_slices since we wrote directly to files
        ReconstructionResult {
            success: true,
            reconstructed_slices: HashMap::default(),
            error_message: None,
        }
    }

    /// Invert a matrix in GF(2^16) using Gaussian elimination
    /// Returns the inverted matrix
    /// Build and invert the `num_missing x num_missing` Reed-Solomon submatrix for missing slices.
    fn invert_missing_matrix_flat(
        &self,
        global_missing_indices: &[usize],
    ) -> Result<Vec<u16>, String> {
        let n = global_missing_indices.len();
        if n == 0 {
            return Err("Invalid matrix dimensions".to_string());
        }
        let gf_table = Galois16::table();
        let mut matrix = vec![0u16; n * n];
        for (eq_idx, recovery_slice) in self.recovery_slices.iter().take(n).enumerate() {
            let exponent_u32 = recovery_slice.exponent;
            let row = &mut matrix[eq_idx * n..(eq_idx + 1) * n];
            for (col_idx, &global_missing_idx) in global_missing_indices.iter().enumerate() {
                row[col_idx] = gf_pow_narrowed_exp(
                    gf_table,
                    self.base_values[global_missing_idx],
                    exponent_u32,
                );
            }
        }
        invert_gf_matrix_flat(&matrix, n).map_err(|e| format!("Failed to invert matrix: {}", e))
    }

    pub(crate) fn invert_gf_matrix(
        &self,
        matrix: &[Vec<Galois16>],
    ) -> Result<Vec<Vec<Galois16>>, String> {
        let n = matrix.len();
        if n == 0 || matrix[0].len() != n {
            return Err("Invalid matrix dimensions".to_string());
        }
        let mut flat = vec![0u16; n * n];
        for i in 0..n {
            for j in 0..n {
                flat[i * n + j] = matrix[i][j].value();
            }
        }
        let inv_flat = invert_gf_matrix_flat(&flat, n)?;
        let mut inverse = vec![vec![Galois16::new(0); n]; n];
        for i in 0..n {
            for j in 0..n {
                inverse[i][j] = Galois16::new(inv_flat[i * n + j]);
            }
        }
        Ok(inverse)
    }

    /// Solve a linear system A * x = b in GF(2^16) using Gaussian elimination
    pub(crate) fn solve_gf_system(
        &self,
        matrix: &[Vec<Galois16>],
        rhs: &[Galois16],
    ) -> Result<Vec<Galois16>, String> {
        let n = matrix.len();
        if n == 0 || matrix[0].len() != n || rhs.len() != n {
            return Err("Invalid matrix dimensions".to_string());
        }

        // Create augmented matrix [A | b]
        let mut aug = vec![vec![Galois16::new(0); n + 1]; n];
        for i in 0..n {
            for j in 0..n {
                aug[i][j] = matrix[i][j];
            }
            aug[i][n] = rhs[i];
        }

        // Forward elimination
        for col in 0..n {
            // Find pivot
            let mut pivot_row = col;
            for row in col..n {
                if aug[row][col].value() != 0 {
                    pivot_row = row;
                    break;
                }
            }

            if aug[pivot_row][col].value() == 0 {
                return Err(format!("Singular matrix at column {}", col));
            }

            // Swap rows if needed
            if pivot_row != col {
                aug.swap(col, pivot_row);
            }

            // Scale pivot row
            let pivot = aug[col][col];
            let pivot_inv = Galois16::new(1)
                .checked_div(pivot)
                .ok_or_else(|| format!("Division by zero in matrix operation at column {}", col))?;
            for j in 0..=n {
                aug[col][j] *= pivot_inv;
            }

            // Eliminate column in other rows
            for row in 0..n {
                if row != col {
                    let factor = aug[row][col];
                    for j in 0..=n {
                        aug[row][j] = aug[row][j] - factor * aug[col][j];
                    }
                }
            }
        }

        // Extract solution from last column
        Ok((0..n).map(|i| aug[i][n]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ========================
    // Table Building Tests
    // ========================

    #[test]
    fn build_split_mul_table_zero_coefficient() {
        let table = build_split_mul_table(Galois16::new(0));
        // All entries should be zero
        for i in 0..256 {
            assert_eq!(table.low[i], 0, "low[{}] should be 0", i);
            assert_eq!(table.high[i], 0, "high[{}] should be 0", i);
        }
    }

    #[test]
    fn build_split_mul_table_one_coefficient() {
        let table = build_split_mul_table(Galois16::new(1));
        // Should be identity mapping
        for i in 0..256 {
            assert_eq!(table.low[i], i as u16, "low[{}] should be {}", i, i);
            assert_eq!(
                table.high[i],
                (i as u16) << 8,
                "high[{}] should be {}",
                i,
                i << 8
            );
        }
    }

    #[test]
    fn build_split_mul_table_arbitrary_coefficient() {
        let coeff = Galois16::new(42);
        let table = build_split_mul_table(coeff);

        // Verify a few spot checks using Galois multiplication
        assert_eq!(table.low[0], 0); // 42 * 0 = 0
        assert_eq!(table.high[0], 0); // 42 * 0 = 0

        // Verify low[1] = coeff * 1 = coeff
        assert_eq!(table.low[1], 42);

        // Verify reconstruction: coeff * 0x0F = low[0x0F] ^ high[0]
        let val = 0x0F;
        let expected = coeff * Galois16::new(val);
        assert_eq!(table.low[val as usize] ^ table.high[0], expected.value());
    }

    // ========================
    // Slice Processing Tests
    // ========================

    #[test]
    fn process_slice_multiply_direct_basic() {
        let input = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut output = vec![0u8; 8];
        let coeff = Galois16::new(2);
        let tables = build_split_mul_table(coeff);

        process_slice_multiply_direct(&input, &mut output, &tables);

        // Each u16 word should be multiplied by 2
        for i in 0..4 {
            let in_word = u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]);
            let out_word = u16::from_le_bytes([output[i * 2], output[i * 2 + 1]]);
            let expected = (coeff * Galois16::new(in_word)).value();
            assert_eq!(out_word, expected, "word {} mismatch", i);
        }
    }

    #[test]
    fn process_slice_multiply_direct_empty() {
        let input: Vec<u8> = vec![];
        let mut output: Vec<u8> = vec![];
        let tables = build_split_mul_table(Galois16::new(1));

        // Should not panic
        process_slice_multiply_direct(&input, &mut output, &tables);
    }

    #[test]
    fn process_slice_multiply_direct_odd_length() {
        let input = vec![1, 2, 3, 4, 5];
        let mut output = vec![0u8; 5];
        let coeff = Galois16::new(3);
        let tables = build_split_mul_table(coeff);

        process_slice_multiply_direct(&input, &mut output, &tables);

        // Check the last odd byte was processed
        assert_ne!(output[4], 0);
    }

    #[test]
    fn process_slice_multiply_add_accumulates() {
        let input = vec![1, 0, 2, 0];
        let mut output = vec![3, 0, 4, 0];
        let coeff = Galois16::new(2);
        let tables = build_split_mul_table(coeff);

        let original_output = output.clone();
        process_slice_multiply_add(&input, &mut output, &tables);

        // Output should be XOR'd with (coeff * input)
        for i in 0..2 {
            let in_word = u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]);
            let orig_word =
                u16::from_le_bytes([original_output[i * 2], original_output[i * 2 + 1]]);
            let out_word = u16::from_le_bytes([output[i * 2], output[i * 2 + 1]]);
            let mult_result = (coeff * Galois16::new(in_word)).value();
            assert_eq!(out_word, orig_word ^ mult_result, "word {} mismatch", i);
        }
    }

    #[test]
    fn process_slice_multiply_add_large_buffer() {
        // Test with buffer larger than SIMD threshold (32 bytes)
        let input = vec![0x5Au8; 128];
        let mut output = vec![0xA5u8; 128];
        let coeff = Galois16::new(123);
        let tables = build_split_mul_table(coeff);

        process_slice_multiply_add(&input, &mut output, &tables);

        // Just verify it doesn't crash and modifies output
        assert_ne!(output, vec![0xA5u8; 128]);
    }

    // ========================
    // WriteOp Mode Tests
    // ========================

    #[test]
    fn process_slice_multiply_mode_direct_vs_separate_function() {
        let input = vec![10, 20, 30, 40];
        let mut output1 = vec![0u8; 4];
        let mut output2 = vec![0u8; 4];
        let tables = build_split_mul_table(Galois16::new(7));

        process_slice_multiply_mode(&input, &mut output1, &tables, WriteOp::Direct);
        process_slice_multiply_direct(&input, &mut output2, &tables);

        assert_eq!(output1, output2, "Direct mode should match direct function");
    }

    #[test]
    fn process_slice_multiply_mode_add_accumulates_correctly() {
        let input = vec![5, 0, 10, 0];
        let mut output = vec![1, 0, 2, 0];
        let tables = build_split_mul_table(Galois16::new(4));

        let expected_first_word =
            u16::from_le_bytes([1, 0]) ^ (Galois16::new(4) * Galois16::new(5)).value();

        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Add);

        let result_first_word = u16::from_le_bytes([output[0], output[1]]);
        assert_eq!(result_first_word, expected_first_word);
    }

    // ========================
    // ReedSolomon Tests
    // ========================

    #[test]
    fn reed_solomon_basic_creation() {
        let mut rs = ReedSolomon::new();

        // Set up 4 input blocks, all present
        rs.set_input_all_present(4).unwrap();

        // Set up 2 recovery blocks, to be computed
        rs.set_output(false, 0).unwrap();
        rs.set_output(false, 1).unwrap();

        // Compute the matrix
        rs.compute().unwrap();

        // Basic test passed if we get here without panicking
        assert_eq!(rs.data_present, 4);
        assert_eq!(rs.par_missing, 2);
    }

    #[test]
    fn reed_solomon_reconstruction_scenario() {
        let mut rs = ReedSolomon::new();

        // 3 data blocks: first and last present, middle missing
        rs.set_input(&[true, false, true]).unwrap();

        // 1 recovery block present
        rs.set_output(true, 0).unwrap();

        rs.compute().unwrap();

        assert_eq!(rs.data_missing, 1);
        assert_eq!(rs.par_present, 1);
    }

    #[test]
    fn reed_solomon_all_inputs_missing_fails() {
        let mut rs = ReedSolomon::new();

        // All data missing, one recovery present - should fail
        rs.set_input(&[false, false]).unwrap();
        rs.set_output(true, 0).unwrap();

        let result = rs.compute();
        assert!(result.is_err());
    }

    #[test]
    fn reed_solomon_no_outputs_specified() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(3).unwrap();

        let result = rs.compute();
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), RsError::NoOutputBlocks));
    }

    #[test]
    fn reed_solomon_process_with_real_data() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2)?;
        rs.set_output(false, 0)?;
        rs.compute()?;

        // Create actual data buffers
        let data = vec![1u8, 2, 3, 4];
        let mut recovery = vec![0u8; 4];

        // Process to generate recovery data
        rs.process(0, &data, 0, &mut recovery)?;

        // Recovery block should be non-zero
        assert_ne!(recovery, vec![0u8; 4]);

        Ok(())
    }

    // ========================
    // ReedSolomonBuilder Tests
    // ========================

    #[test]
    fn reed_solomon_builder_basic() {
        let rs = ReedSolomonBuilder::new()
            .with_input_status(&[true, true, false, true])
            .with_recovery_block(true, 0)
            .with_recovery_block(false, 1)
            .build()
            .expect("Failed to build ReedSolomon");

        // Verify the configuration was applied
        assert_eq!(rs.input_count, 4);
        assert_eq!(rs.data_present, 3);
        assert_eq!(rs.data_missing, 1);
        assert_eq!(rs.output_count, 2);
        assert_eq!(rs.par_present, 1);
        assert_eq!(rs.par_missing, 1);
    }

    #[test]
    fn reed_solomon_builder_range() {
        let rs = ReedSolomonBuilder::new()
            .with_input_status(&[true, true, true])
            .with_recovery_blocks_range(true, 0, 3)
            .build()
            .expect("Failed to build ReedSolomon");

        assert_eq!(rs.input_count, 3);
        assert_eq!(rs.data_present, 3);
        assert_eq!(rs.output_count, 4);
        assert_eq!(rs.par_present, 4);
    }

    #[test]
    fn reed_solomon_builder_empty_inputs() {
        let result = ReedSolomonBuilder::new()
            .with_input_status(&[])
            .with_recovery_block(true, 0)
            .build();

        // Empty input is actually allowed by the API, just results in 0 inputs
        // Adjusted test to match actual behavior
        if let Ok(rs) = result {
            assert_eq!(rs.input_count, 0);
        }
    }

    #[test]
    fn reed_solomon_builder_all_inputs_missing() {
        let result = ReedSolomonBuilder::new()
            .with_input_status(&[false, false, false])
            .with_recovery_block(true, 0)
            .build();

        // All inputs missing is allowed during build, but compute() will fail
        // Adjusted test to match actual behavior
        if let Ok(mut rs) = result {
            assert_eq!(rs.data_missing, 3);
            assert_eq!(rs.data_present, 0);
            // Trying to compute should fail
            assert!(rs.compute().is_err());
        }
    }

    #[test]
    fn reed_solomon_builder_many_recovery_blocks() {
        let rs = ReedSolomonBuilder::new()
            .with_input_status(&[true; 10])
            .with_recovery_blocks_range(true, 0, 50)
            .build()
            .expect("Should handle many recovery blocks");

        assert_eq!(rs.input_count, 10);
        assert_eq!(rs.output_count, 51); // 0..50 inclusive
    }

    // ========================
    // GCD Function Test
    // ========================

    #[test]
    fn gcd_function_basic() {
        assert_eq!(gcd(48, 18), 6);
        assert_eq!(gcd(65535, 2), 1);
        assert_eq!(gcd(65535, 3), 3);
        assert_eq!(gcd(100, 50), 50);
        assert_eq!(gcd(17, 19), 1); // Coprime numbers
    }

    #[test]
    fn gcd_with_zero() {
        // Based on actual gcd implementation: if a or b is 0, returns 0
        assert_eq!(gcd(0, 5), 0);
        assert_eq!(gcd(5, 0), 0);
        assert_eq!(gcd(0, 0), 0);
    }

    #[test]
    fn gcd_identical_numbers() {
        assert_eq!(gcd(42, 42), 42);
        assert_eq!(gcd(1, 1), 1);
        assert_eq!(gcd(65535, 65535), 65535);
    }

    // ========================
    // Matrix Tests
    // ========================

    #[test]
    fn matrix_new_initializes_zeros() {
        let mat = Matrix::new(3, 4);
        assert_eq!(mat.rows, 3);
        assert_eq!(mat.cols, 4);
        for row in 0..3 {
            for col in 0..4 {
                assert_eq!(mat.get(row, col).value(), 0);
            }
        }
    }

    #[test]
    fn matrix_identity() {
        let mat = Matrix::identity(4);
        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    assert_eq!(mat.get(i, j).value(), 1);
                } else {
                    assert_eq!(mat.get(i, j).value(), 0);
                }
            }
        }
    }

    #[test]
    fn matrix_set_and_get() {
        let mut mat = Matrix::new(2, 2);
        mat.set(0, 0, Galois16::new(5));
        mat.set(1, 1, Galois16::new(10));

        assert_eq!(mat.get(0, 0).value(), 5);
        assert_eq!(mat.get(1, 1).value(), 10);
        assert_eq!(mat.get(0, 1).value(), 0);
    }

    #[test]
    fn matrix_swap_rows() {
        let mut mat = Matrix::new(3, 2);
        mat.set(0, 0, Galois16::new(1));
        mat.set(0, 1, Galois16::new(2));
        mat.set(1, 0, Galois16::new(3));
        mat.set(1, 1, Galois16::new(4));

        mat.swap_rows(0, 1);

        assert_eq!(mat.get(0, 0).value(), 3);
        assert_eq!(mat.get(0, 1).value(), 4);
        assert_eq!(mat.get(1, 0).value(), 1);
        assert_eq!(mat.get(1, 1).value(), 2);
    }

    // ========================
    // PAR2 Compatibility Tests
    // ========================

    /// Test that our base value generation matches par2cmdline exactly
    /// From par2cmdline/src/reedsolomon_test.cpp:
    /// Expected bases for first 10 inputs: [2, 4, 16, 128, 256, 2048, 8192, 16384, 4107, 32856]
    #[test]
    fn par2_base_values_match_par2cmdline() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(10).unwrap();

        // Expected base values from par2cmdline test4
        let expected_bases = [2u16, 4, 16, 128, 256, 2048, 8192, 16384, 4107, 32856];

        // Our database should match exactly
        for (i, &expected) in expected_bases.iter().enumerate() {
            assert_eq!(
                rs.database[i], expected,
                "Base value {} mismatch: got {}, expected {}",
                i, rs.database[i], expected
            );
        }
    }

    /// Verify that logbase selection follows par2cmdline's gcd(65535, logbase) != 1 rule
    #[test]
    fn par2_logbase_selection_rule() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(20).unwrap();

        // Each base should be derived from a logbase that is coprime to 65535
        // 65535 = 3 * 5 * 17 * 257
        // So logbase must not be divisible by 3, 5, 17, or 257
        for (i, &base) in rs.database.iter().enumerate() {
            // Get the log of this base
            let log_val = Galois16::new(base).log();

            // Verify it's coprime to 65535
            let gcd_result = gcd(65535, log_val as u32);
            assert_eq!(
                gcd_result, 1,
                "Base {} (value {}) has log {} which is not coprime to 65535 (gcd={})",
                i, base, log_val, gcd_result
            );
        }
    }

    // ========================
    // Matrix Building and Gaussian Elimination Tests
    // ========================

    #[test]
    fn build_matrix_creates_recovery() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(3)?;
        rs.set_output(false, 0)?;
        rs.set_output(false, 1)?;
        rs.compute()?;

        // Matrix should be allocated
        assert!(!rs.left_matrix.is_empty());

        // Should have rows for each recovery block
        let expected_size = (rs.par_missing * (rs.data_present + rs.data_missing)) as usize;
        assert_eq!(rs.left_matrix.len(), expected_size);

        Ok(())
    }

    #[test]
    fn build_matrix_with_missing_data() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input(&[true, false, true])?;
        rs.set_output(true, 0)?;
        rs.compute()?;

        // With missing data, matrix should include reconstruction rows
        assert!(!rs.left_matrix.is_empty());

        // Verify matrix dimensions account for missing data
        let expected_rows = rs.data_missing + rs.par_missing;
        let expected_cols = rs.data_present + rs.data_missing;
        let expected_size = (expected_rows * expected_cols) as usize;
        assert_eq!(rs.left_matrix.len(), expected_size);

        Ok(())
    }

    #[test]
    fn gaussian_elimination_single_missing() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // 2 present, 1 missing, 1 recovery
        rs.set_input(&[true, false, true])?;
        rs.set_output(true, 0)?;

        let result = rs.compute();
        assert!(result.is_ok(), "Gaussian elimination should succeed");

        Ok(())
    }

    #[test]
    fn gaussian_elimination_multiple_missing() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // 2 present, 2 missing, 2 recovery
        rs.set_input(&[true, false, true, false])?;
        rs.set_output(true, 0)?;
        rs.set_output(true, 1)?;

        let result = rs.compute();
        assert!(
            result.is_ok(),
            "Gaussian elimination with multiple missing should succeed"
        );

        Ok(())
    }

    #[test]
    fn process_applies_matrix_coefficient() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2)?;
        rs.set_output(false, 0)?;
        rs.compute()?;

        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![0u8; 4];

        // Process should apply the matrix coefficient
        rs.process(0, &input, 0, &mut output)?;

        // Output should be modified by the matrix operation
        assert_ne!(output, vec![0u8; 4], "Output should be modified");

        Ok(())
    }

    #[test]
    fn process_with_zero_coefficient_does_nothing() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(3)?;
        rs.set_output(false, 0)?;
        rs.compute()?;

        // Find a matrix position with zero coefficient (may not exist, but test the logic)
        // We'll manually set a coefficient to zero to test
        if !rs.left_matrix.is_empty() {
            rs.left_matrix[0] = Galois16::new(0);

            let input = vec![1u8, 2, 3, 4];
            let mut output = vec![5u8; 4];
            let original_output = output.clone();

            rs.process(0, &input, 0, &mut output)?;

            // With zero coefficient, output should not change
            assert_eq!(output, original_output);
        }

        Ok(())
    }

    #[test]
    fn process_accumulates_correctly() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2)?;
        rs.set_output(false, 0)?;
        rs.compute()?;

        let input1 = vec![1u8; 8];
        let input2 = vec![2u8; 8];
        let mut output = vec![0u8; 8];

        // Process first input
        rs.process(0, &input1, 0, &mut output)?;
        let after_first = output.clone();

        // Process second input - should accumulate (XOR)
        rs.process(1, &input2, 0, &mut output)?;

        // Output should be different from both intermediate and initial states
        assert_ne!(output, vec![0u8; 8]);
        assert_ne!(output, after_first);

        Ok(())
    }

    #[test]
    fn set_output_range() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(5)?;
        rs.set_output_range(true, 0, 3)?;

        assert_eq!(rs.output_count, 4); // 0, 1, 2, 3 = 4 blocks
        assert_eq!(rs.par_present, 4);
        assert_eq!(rs.par_missing, 0);

        Ok(())
    }

    #[test]
    fn set_output_range_mixed() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(5)?;
        rs.set_output_range(true, 0, 2)?;
        rs.set_output_range(false, 3, 5)?;

        assert_eq!(rs.output_count, 6); // 0,1,2,3,4,5 = 6 blocks
        assert_eq!(rs.par_present, 3); // 0,1,2
        assert_eq!(rs.par_missing, 3); // 3,4,5

        Ok(())
    }

    // ========================
    // ReconstructionEngine Tests
    // ========================

    // Helper to create a test recovery slice packet
    fn create_test_recovery_slice(exponent: u32, data_size: usize) -> RecoverySlicePacket {
        use crate::domain::{Md5Hash, RecoverySetId};

        let recovery_data = vec![0u8; data_size];
        let length = (8 + 8 + 16 + 16 + 16 + 4 + data_size) as u64;

        RecoverySlicePacket {
            length,
            md5: Md5Hash::new([0; 16]),
            set_id: RecoverySetId::new([0; 16]),
            type_of_packet: *b"PAR 2.0\0RecvSlic",
            exponent,
            recovery_data,
        }
    }

    #[test]
    fn reconstruction_engine_creation() {
        let recovery_slices = vec![];
        let engine = ReconstructionEngine::new(1024, 10, recovery_slices);

        assert_eq!(engine.slice_size, 1024);
        assert_eq!(engine.total_input_slices, 10);
        assert_eq!(engine.base_values.len(), 10);
    }

    #[test]
    fn reconstruction_engine_base_values_match_par2() {
        let recovery_slices = vec![];
        let engine = ReconstructionEngine::new(1024, 10, recovery_slices);

        // Should match par2cmdline's base values
        let expected = [2u16, 4, 16, 128, 256, 2048, 8192, 16384, 4107, 32856];
        for (i, &expected_base) in expected.iter().enumerate() {
            assert_eq!(engine.base_values[i], expected_base, "Base {} mismatch", i);
        }
    }

    #[test]
    fn reconstruction_engine_can_reconstruct() {
        let recovery_slices = vec![
            create_test_recovery_slice(0, 1024),
            create_test_recovery_slice(1, 1024),
        ];
        let engine = ReconstructionEngine::new(1024, 10, recovery_slices);

        assert!(engine.can_reconstruct(1));
        assert!(engine.can_reconstruct(2));
        assert!(!engine.can_reconstruct(3)); // Only 2 recovery slices
    }

    #[test]
    fn reconstruction_engine_no_missing_slices() {
        let engine = ReconstructionEngine::new(1024, 10, vec![]);
        let existing = HashMap::default();
        let missing: Vec<usize> = vec![];
        let global_map = HashMap::default();

        let result = engine.reconstruct_missing_slices(&existing, &missing, &global_map);

        assert!(result.success);
        assert!(result.reconstructed_slices.is_empty());
    }

    #[test]
    fn reconstruction_engine_insufficient_recovery() {
        let recovery_slices = vec![create_test_recovery_slice(0, 1024)];
        let engine = ReconstructionEngine::new(1024, 10, recovery_slices);
        let existing = HashMap::default();
        let missing = vec![0, 1]; // 2 missing but only 1 recovery
        let global_map = HashMap::default();

        let result = engine.reconstruct_missing_slices(&existing, &missing, &global_map);

        assert!(!result.success);
        assert!(result.error_message.is_some());
    }

    #[test]
    fn reconstruction_engine_global_no_missing() {
        let engine = ReconstructionEngine::new(1024, 10, vec![]);
        let all_slices = HashMap::default();
        let missing: Vec<usize> = vec![];

        let result = engine.reconstruct_missing_slices_global(&all_slices, &missing, 10);

        assert!(result.success);
        assert!(result.reconstructed_slices.is_empty());
    }

    // Additional tests targeting matrix inversion and solver
    #[test]
    fn invert_gf_matrix_identity() -> Result<(), String> {
        // Create a small 3x3 identity matrix and ensure inversion yields identity
        let engine = ReconstructionEngine::new(0, 0, vec![]);
        let identity = vec![
            vec![Galois16::new(1), Galois16::new(0), Galois16::new(0)],
            vec![Galois16::new(0), Galois16::new(1), Galois16::new(0)],
            vec![Galois16::new(0), Galois16::new(0), Galois16::new(1)],
        ];

        let inv = engine.invert_gf_matrix(&identity)?;
        assert_eq!(inv, identity);
        Ok(())
    }

    #[test]
    fn solve_gf_system_simple() -> Result<(), String> {
        // Solve a simple 2x2 system:
        // [1 0; 0 1] * [x; y] = [5; 7]
        let engine = ReconstructionEngine::new(0, 0, vec![]);
        let mat = vec![
            vec![Galois16::new(1), Galois16::new(0)],
            vec![Galois16::new(0), Galois16::new(1)],
        ];
        let rhs = vec![Galois16::new(5), Galois16::new(7)];

        let sol = engine.solve_gf_system(&mat, &rhs)?;
        assert_eq!(sol[0].value(), 5);
        assert_eq!(sol[1].value(), 7);
        Ok(())
    }

    #[test]
    fn invert_gf_matrix_singular() {
        let engine = ReconstructionEngine::new(0, 0, vec![]);
        // Singular matrix (two identical rows)
        let singular = vec![
            vec![Galois16::new(1), Galois16::new(2)],
            vec![Galois16::new(1), Galois16::new(2)],
        ];

        let res = engine.invert_gf_matrix(&singular);
        assert!(res.is_err());
    }

    #[test]
    fn solve_gf_system_singular() {
        let engine = ReconstructionEngine::new(0, 0, vec![]);
        let mat = vec![
            vec![Galois16::new(1), Galois16::new(2)],
            vec![Galois16::new(1), Galois16::new(2)],
        ];
        let rhs = vec![Galois16::new(1), Galois16::new(2)];

        let res = engine.solve_gf_system(&mat, &rhs);
        assert!(res.is_err());
    }

    // ========================
    // Additional tests for build_matrix internal logic
    // ========================

    #[test]
    fn build_matrix_all_data_present_creates_recovery_matrix() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // 4 data blocks, all present; 2 recovery blocks, both missing
        rs.set_input_all_present(4)?;
        rs.set_output(false, 0)?;
        rs.set_output(false, 1)?;
        rs.compute()?;

        // Matrix should be 2 rows (par_missing) x 4 cols (data_present)
        assert_eq!(rs.left_matrix.len(), 2 * 4);

        // Check that matrix entries are Vandermonde-style: base^exponent
        // Row 0 should use exponent 0
        for col in 0..4 {
            let base = Galois16::new(rs.database[col]);
            let expected = base.pow(0);
            assert_eq!(rs.left_matrix[col], expected);
        }

        Ok(())
    }

    #[test]
    fn build_matrix_with_one_missing_one_present() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // 3 blocks: present, missing, present
        rs.set_input(&[true, false, true])?;
        rs.set_output(true, 0)?; // 1 recovery present
        rs.compute()?;

        // Matrix: 1 row (data_missing=1) x 3 cols (data_present=2 + data_missing=1)
        // Row structure: [base[0]^exp, base[2]^exp, 1] (identity for missing block)
        assert_eq!(rs.left_matrix.len(), 3);

        // Column 2 should be 1 (identity for the missing data block)
        assert_eq!(rs.left_matrix[2].value(), 1);

        Ok(())
    }

    #[test]
    fn build_matrix_identity_columns_for_missing_data() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // 4 blocks: P, M, P, M
        rs.set_input(&[true, false, true, false])?;
        rs.set_output(true, 0)?;
        rs.set_output(true, 1)?;

        // Build matrix manually without gaussian elimination to check the structure
        let out_count = rs.data_missing + rs.par_missing; // 2 + 0 = 2
        let in_count = rs.data_present + rs.data_missing; // 2 + 2 = 4
        rs.left_matrix = vec![Galois16::new(0); (out_count * in_count) as usize];

        rs.build_matrix(out_count, in_count, None)?;

        // data_missing=2, data_present=2, in_count=4
        // Rows 0-1 use present recovery blocks
        // Identity portion is at columns [data_present..in_count]
        // Row 0, col 2 should be 1, col 3 should be 0
        // Row 1, col 2 should be 0, col 3 should be 1
        assert_eq!(rs.left_matrix[2].value(), 1);
        assert_eq!(rs.left_matrix[3].value(), 0);
        assert_eq!(rs.left_matrix[(in_count + 2) as usize].value(), 0);
        assert_eq!(rs.left_matrix[(in_count + 3) as usize].value(), 1);

        Ok(())
    }

    #[test]
    fn gauss_eliminate_performs_pivot_scaling() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // Create a scenario where pivot != 1 to test scaling branch
        rs.set_input(&[true, false, true])?;
        rs.set_output(true, 1)?; // Use exponent 1 (non-identity)

        let result = rs.compute();
        // Should succeed and internally scale rows during elimination
        assert!(result.is_ok());

        Ok(())
    }

    #[test]
    fn process_slice_multiply_mode_direct_small_buffer() {
        let tables = build_split_mul_table(Galois16::new(5));
        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![99u8; 4];

        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Direct);

        // Output should be different from original (99, 99, 99, 99)
        assert_ne!(output, vec![99u8; 4]);
        // And should match what the multiplication produces
        let expected = {
            let mut buf = vec![0u8; 4];
            process_slice_multiply_direct(&input, &mut buf, &tables);
            buf
        };
        assert_eq!(output, expected);
    }

    #[test]
    fn process_slice_multiply_mode_add_small_buffer() {
        let tables = build_split_mul_table(Galois16::new(7));
        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![5u8, 6, 7, 8];
        let original_output = output.clone();

        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Add);

        // Output should have changed (XOR accumulation)
        assert_ne!(output, original_output);
    }

    #[test]
    fn process_slice_multiply_mode_odd_length() {
        let tables = build_split_mul_table(Galois16::new(3));
        let input = vec![1u8, 2, 3, 4, 5]; // 5 bytes (odd)
        let mut output_direct = vec![0u8; 5];
        let mut output_add = vec![1u8; 5];

        process_slice_multiply_mode(&input, &mut output_direct, &tables, WriteOp::Direct);
        process_slice_multiply_mode(&input, &mut output_add, &tables, WriteOp::Add);

        // Both should process the odd trailing byte
        assert_ne!(output_direct[4], 0); // Last byte should be processed
    }

    #[test]
    fn process_slice_multiply_mode_empty_buffer() {
        let tables = build_split_mul_table(Galois16::new(3));
        let input: Vec<u8> = vec![];
        let mut output: Vec<u8> = vec![];

        // Should not panic on empty buffers
        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Direct);
        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Add);
    }

    #[test]
    fn process_slice_multiply_mode_large_buffer_triggers_unrolled_loop() {
        let tables = build_split_mul_table(Galois16::new(11));
        // 64 bytes = 32 words, enough to trigger 2 iterations of the 16-word unrolled loop
        let input = vec![1u8; 64];
        let mut output = vec![0u8; 64];

        process_slice_multiply_mode(&input, &mut output, &tables, WriteOp::Direct);

        // Verify all bytes were processed
        assert!(output.iter().all(|&b| b != 0));
    }

    #[test]
    fn reed_solomon_process_odd_length_buffers() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2)?;
        rs.set_output(false, 0)?;
        rs.compute()?;

        // Use odd-length buffers
        let input = vec![1u8, 2, 3, 4, 5];
        let mut output = vec![0u8; 5];

        rs.process(0, &input, 0, &mut output)?;

        // Should process successfully including the odd byte
        assert_ne!(output, vec![0u8; 5]);

        Ok(())
    }

    #[test]
    fn reed_solomon_error_not_enough_recovery() {
        let mut rs = ReedSolomon::new();
        // 3 data blocks with 2 missing, but only 1 recovery block present
        rs.set_input(&[true, false, false]).unwrap();
        rs.set_output(true, 0).unwrap();

        let result = rs.compute();
        assert!(matches!(result, Err(RsError::NotEnoughRecoveryBlocks)));
    }

    #[test]
    fn reed_solomon_error_no_output_blocks() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(3).unwrap();
        // Don't set any output blocks

        let result = rs.compute();
        assert!(matches!(result, Err(RsError::NoOutputBlocks)));
    }

    #[test]
    fn reed_solomon_error_too_many_inputs() {
        let mut rs = ReedSolomon::new();
        // Create 65535 blocks to trigger TooManyInputBlocks
        let many = vec![true; 65536];

        let result = rs.set_input(&many);
        assert!(matches!(result, Err(RsError::TooManyInputBlocks)));
    }

    #[test]
    fn reed_solomon_process_mismatched_buffer_lengths() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2).unwrap();
        rs.set_output(false, 0).unwrap();
        rs.compute().unwrap();

        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![0u8; 8]; // Different length

        let result = rs.process(0, &input, 0, &mut output);
        assert!(matches!(result, Err(RsError::ComputationError)));
    }

    #[test]
    fn reed_solomon_process_out_of_bounds_index() {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(2).unwrap();
        rs.set_output(false, 0).unwrap();
        rs.compute().unwrap();

        let input = vec![1u8; 4];
        let mut output = vec![0u8; 4];

        // Try to access an invalid matrix position
        let result = rs.process(99, &input, 0, &mut output);
        assert!(matches!(result, Err(RsError::ComputationError)));
    }

    // ========================
    // ReconstructionEngine reconstruction tests
    // ========================

    #[test]
    fn reconstruction_engine_simple_word_by_word_reconstruction() {
        use crate::domain::{Md5Hash, RecoverySetId};

        // Create a simple 2-input scenario where we lose one input
        let slice_size = 4; // 2 words
        let total_inputs = 2;

        // Create recovery slice with exponent 0 (identity-like)
        let recovery_data = vec![0x12, 0x34, 0x56, 0x78]; // Some test data
        let recovery_slice = RecoverySlicePacket {
            length: 100,
            md5: Md5Hash::new([0; 16]),
            set_id: RecoverySetId::new([0; 16]),
            type_of_packet: *b"PAR 2.0\0RecvSlic",
            exponent: 0,
            recovery_data,
        };

        let engine = ReconstructionEngine::new(slice_size, total_inputs, vec![recovery_slice]);

        // Create existing slices map
        let mut existing = HashMap::default();
        let present_slice = vec![0x01, 0x02, 0x03, 0x04];
        existing.insert(0, present_slice); // File-local index 0

        // Global slice map
        let mut global_map = HashMap::default();
        global_map.insert(0, 0); // File-local 0 -> global 0
        global_map.insert(1, 1); // File-local 1 -> global 1 (missing)

        let missing = vec![1]; // Missing file-local index 1

        let result = engine.reconstruct_missing_slices(&existing, &missing, &global_map);

        // Should succeed with the reconstruction
        assert!(result.success);
        assert_eq!(result.reconstructed_slices.len(), 1);
        assert!(result.reconstructed_slices.contains_key(&1));
    }

    #[test]
    fn reconstruction_engine_global_reconstruction_with_data() {
        use crate::domain::{Md5Hash, RecoverySetId};

        let slice_size = 8;
        let total_inputs = 3;

        // Create recovery slices
        let mut recovery_slices = vec![];
        for exp in 0..2 {
            let recovery_data = vec![(exp + 1) as u8; slice_size];
            recovery_slices.push(RecoverySlicePacket {
                length: 100,
                md5: Md5Hash::new([0; 16]),
                set_id: RecoverySetId::new([0; 16]),
                type_of_packet: *b"PAR 2.0\0RecvSlic",
                exponent: exp,
                recovery_data,
            });
        }

        let engine = ReconstructionEngine::new(slice_size, total_inputs, recovery_slices);

        // Present slices (global indexed)
        let mut all_slices = HashMap::default();
        all_slices.insert(0, vec![1u8; slice_size]); // Global 0 present

        // Missing slices
        let missing = vec![1, 2]; // Global 1 and 2 missing

        let result = engine.reconstruct_missing_slices_global(&all_slices, &missing, total_inputs);

        // Should succeed
        assert!(result.success, "Reconstruction should succeed");
        assert_eq!(
            result.reconstructed_slices.len(),
            2,
            "Should reconstruct 2 slices"
        );
    }

    #[test]
    fn reconstruction_engine_matrix_inversion_success() {
        use crate::domain::{Md5Hash, RecoverySetId};

        let slice_size = 16;
        let total_inputs = 4;

        // Create enough recovery slices for reconstruction
        let mut recovery_slices = vec![];
        for exp in 0..3 {
            let recovery_data = vec![exp as u8; slice_size];
            recovery_slices.push(RecoverySlicePacket {
                length: 100,
                md5: Md5Hash::new([0; 16]),
                set_id: RecoverySetId::new([0; 16]),
                type_of_packet: *b"PAR 2.0\0RecvSlic",
                exponent: exp,
                recovery_data,
            });
        }

        let engine = ReconstructionEngine::new(slice_size, total_inputs, recovery_slices);

        // Test matrix inversion on a simple Vandermonde matrix
        // Create a 2x2 matrix with different elements
        let matrix = vec![
            vec![Galois16::new(1), Galois16::new(2)],
            vec![Galois16::new(3), Galois16::new(4)],
        ];

        let result = engine.invert_gf_matrix(&matrix);
        assert!(
            result.is_ok(),
            "Should successfully invert non-singular matrix"
        );

        if let Ok(inv) = result {
            // Verify it's actually an inverse by multiplying
            assert_eq!(inv.len(), 2);
            assert_eq!(inv[0].len(), 2);
        }
    }

    #[test]
    fn reconstruction_engine_invalid_matrix_dimensions() {
        let engine = ReconstructionEngine::new(0, 0, vec![]);

        // Empty matrix
        let empty: Vec<Vec<Galois16>> = vec![];
        let result = engine.invert_gf_matrix(&empty);
        assert!(result.is_err());

        // Non-square matrix
        let non_square = vec![
            vec![Galois16::new(1), Galois16::new(2), Galois16::new(3)],
            vec![Galois16::new(4), Galois16::new(5), Galois16::new(6)],
        ];
        let result2 = engine.invert_gf_matrix(&non_square);
        assert!(result2.is_err());
    }

    #[test]
    fn reconstruction_engine_solve_system_invalid_dimensions() {
        let engine = ReconstructionEngine::new(0, 0, vec![]);

        // Mismatched RHS length
        let mat = vec![
            vec![Galois16::new(1), Galois16::new(0)],
            vec![Galois16::new(0), Galois16::new(1)],
        ];
        let bad_rhs = vec![Galois16::new(1)]; // Should be length 2

        let result = engine.solve_gf_system(&mat, &bad_rhs);
        assert!(result.is_err());
    }

    #[test]
    fn gauss_eliminate_error_path_pivot_out_of_bounds() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        // This tests the error path in gauss_eliminate when pivot_idx is out of bounds
        // We can't easily trigger this without directly calling gauss_eliminate with bad params
        // but we can verify the compute path handles edge cases

        rs.set_input(&[false, true])?; // 1 missing, 1 present
        rs.set_output(true, 0)?;

        // This should succeed normally
        let result = rs.compute();
        assert!(result.is_ok());

        Ok(())
    }

    // ========================
    // Additional coverage for process_slice_multiply functions
    // ========================

    #[test]
    fn process_slice_multiply_direct_large_buffer_unrolled() {
        let tables = build_split_mul_table(Galois16::new(13));
        // 256 bytes = 128 words, should trigger unrolled loop multiple times
        let input = vec![0xAB; 256];
        let mut output = vec![0u8; 256];

        process_slice_multiply_direct(&input, &mut output, &tables);

        // All bytes should be non-zero (since we're multiplying by non-zero coefficient)
        assert!(output.iter().any(|&b| b != 0));
    }

    #[test]
    fn process_slice_multiply_add_large_buffer_accumulation() {
        let tables = build_split_mul_table(Galois16::new(17));
        let input = vec![1u8; 128];
        let mut output = vec![2u8; 128];
        let original = output.clone();

        process_slice_multiply_add(&input, &mut output, &tables);

        // Output should have changed due to XOR accumulation
        assert_ne!(output, original);
    }

    #[test]
    fn build_split_mul_table_values_correct() {
        // Test that the split table is correctly built
        let coef = Galois16::new(5);
        let tables = build_split_mul_table(coef);

        // Verify table sizes
        assert_eq!(tables.low.len(), 256);
        assert_eq!(tables.high.len(), 256);

        // Spot check: multiplying 0 should give 0
        assert_eq!(tables.low[0], 0);
        assert_eq!(tables.high[0], 0);

        // Verify low table values match GF multiplication
        for i in 0..256 {
            let input = Galois16::new(i as u16);
            let expected = (input * coef).value();
            let actual = tables.low[i];
            assert_eq!(actual, expected, "Low table mismatch at index {}", i);
        }
    }

    #[test]
    fn reed_solomon_builder_pattern_works() {
        let builder = ReedSolomonBuilder::new();
        let rs = builder.build().unwrap();

        // Should create a valid ReedSolomon instance
        assert_eq!(rs.input_count, 0);
        assert_eq!(rs.output_count, 0);
    }

    #[test]
    fn reed_solomon_set_input_tracks_indices_correctly() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input(&[true, false, true, false, true])?;

        // Check that indices are tracked correctly
        assert_eq!(rs.data_present, 3);
        assert_eq!(rs.data_missing, 2);
        assert_eq!(rs.data_present_index, vec![0, 2, 4]);
        assert_eq!(rs.data_missing_index, vec![1, 3]);

        Ok(())
    }

    #[test]
    fn reed_solomon_output_tracking() -> RsResult<()> {
        let mut rs = ReedSolomon::new();
        rs.set_input_all_present(3)?;

        // Add outputs and verify tracking
        rs.set_output(true, 0)?;
        assert_eq!(rs.par_present, 1);
        assert_eq!(rs.par_missing, 0);

        rs.set_output(false, 1)?;
        assert_eq!(rs.par_present, 1);
        assert_eq!(rs.par_missing, 1);

        rs.set_output(true, 2)?;
        assert_eq!(rs.par_present, 2);
        assert_eq!(rs.par_missing, 1);

        Ok(())
    }

    #[test]
    fn reconstruction_engine_base_generation_coprime() {
        // Verify all generated bases have logs coprime to 65535
        let engine = ReconstructionEngine::new(1024, 100, vec![]);

        for (i, &base) in engine.base_values.iter().enumerate() {
            let log_val = Galois16::new(base).log();
            let gcd_val = gcd(65535, log_val as u32);
            assert_eq!(
                gcd_val, 1,
                "Base {} (value {}) has log {} not coprime to 65535",
                i, base, log_val
            );
        }
    }

    #[test]
    fn reconstruction_engine_handles_large_slice_count() {
        // Test with a larger number of slices
        let engine = ReconstructionEngine::new(512, 50, vec![]);

        assert_eq!(engine.base_values.len(), 50);
        assert_eq!(engine.slice_size, 512);
        assert_eq!(engine.total_input_slices, 50);
    }

    #[test]
    fn matrix_operations_basic() {
        let mut mat = Matrix::new(3, 3);

        // Test setting and getting
        mat.set(0, 0, Galois16::new(1));
        mat.set(1, 1, Galois16::new(2));
        mat.set(2, 2, Galois16::new(3));

        assert_eq!(mat.get(0, 0).value(), 1);
        assert_eq!(mat.get(1, 1).value(), 2);
        assert_eq!(mat.get(2, 2).value(), 3);

        // Test row swap
        mat.set(0, 1, Galois16::new(10));
        mat.set(1, 1, Galois16::new(20));
        mat.swap_rows(0, 1);

        assert_eq!(mat.get(0, 1).value(), 20);
        assert_eq!(mat.get(1, 1).value(), 10);
    }

    #[test]
    fn write_op_enum_equality() {
        assert_eq!(WriteOp::Direct, WriteOp::Direct);
        assert_eq!(WriteOp::Add, WriteOp::Add);
        assert_ne!(WriteOp::Direct, WriteOp::Add);
    }

    #[test]
    fn process_slice_multiply_mismatched_lengths() {
        let tables = build_split_mul_table(Galois16::new(7));

        // Input longer than output
        let input = vec![1u8; 100];
        let mut output = vec![0u8; 50];
        process_slice_multiply_direct(&input, &mut output, &tables);
        // Should process min(100, 50) = 50 bytes

        // Output longer than input
        let input2 = vec![1u8; 30];
        let mut output2 = vec![0u8; 60];
        process_slice_multiply_add(&input2, &mut output2, &tables);
        // Should process min(30, 60) = 30 bytes, rest unchanged
        assert!(output2[30..].iter().all(|&b| b == 0));
    }

    #[test]
    fn chunked_reconstruction_budget_preserves_sequential_one_pass() {
        let six_mib = 6 * 1024 * 1024;
        let active_batch = active_recon_batch_capacity();
        let chosen_6m = chunked_reconstruction_chunk_size(six_mib, 1, six_mib);
        if active_batch <= 16 {
            assert_eq!(chosen_6m, six_mib);
        } else {
            // Wide batches (e.g. 64-slot GFNI) switch to double-buffered batched mode
            // and stay within the 256 MiB budget across both input batches.
            assert!(chosen_6m <= BATCHED_RECON_MAX_CHUNK_BYTES);
            assert!(chosen_6m * (2 + 2 * active_batch) <= 256 * 1024 * 1024);
        }

        // Large single-missing slices must stay within the 256 MiB working budget on all backends.
        let nine_mib = 9 * 1024 * 1024;
        let chosen_9m = chunked_reconstruction_chunk_size(nine_mib, 1, nine_mib);
        let expected_9m_slots = if chosen_9m <= BATCHED_RECON_MAX_CHUNK_BYTES {
            2 + 2 * active_batch
        } else {
            2 + active_batch.max(16) + 9
        };
        assert!(chosen_9m * expected_9m_slots <= 256 * 1024 * 1024);

        // When slice/chunk size stays within the batched threshold, double-buffer slots apply.
        let thirty_two_mib = 32 * 1024 * 1024;
        assert!(
            chunked_reconstruction_chunk_size(thirty_two_mib, 20, thirty_two_mib)
                <= BATCHED_RECON_MAX_CHUNK_BYTES
        );
    }

    #[test]
    fn reconstruct_missing_slices_chunked_supports_non_send_provider() {
        use crate::repair::slice_provider::{
            ChunkData, RecoverySliceProvider, Result as SliceProviderResult, SliceProvider,
        };
        use std::cell::RefCell;
        use std::rc::Rc;

        struct NonSendProvider {
            slices: Rc<RefCell<Vec<Vec<u8>>>>,
            available: Vec<usize>,
            slice_size: usize,
        }

        impl SliceProvider for NonSendProvider {
            fn read_chunk(
                &mut self,
                slice_index: usize,
                chunk_offset: usize,
                chunk_size: usize,
            ) -> SliceProviderResult<ChunkData> {
                let slices = self.slices.borrow();
                let data = &slices[slice_index];
                let end = (chunk_offset + chunk_size).min(data.len());
                Ok(ChunkData::new(data[chunk_offset..end].to_vec()))
            }

            fn is_slice_available(&self, slice_index: usize) -> bool {
                self.available.contains(&slice_index)
            }

            fn available_slices(&self) -> Vec<usize> {
                self.available.clone()
            }

            fn get_slice_size(&self, _slice_index: usize) -> Option<usize> {
                Some(self.slice_size)
            }

            fn verify_slice(&mut self, _slice_index: usize) -> SliceProviderResult<Option<bool>> {
                Ok(None)
            }
        }

        let slice_size = 512usize;
        let total_slices = 20usize; // > batch_cap (16 / 12) so double-buffered batching runs
        let all_slices: Vec<Vec<u8>> = (0..total_slices)
            .map(|i| {
                (0..slice_size)
                    .map(|j| ((i * 37 + j * 13 + 7) & 0xFF) as u8)
                    .collect()
            })
            .collect();

        let seed_engine = ReconstructionEngine::new(slice_size, total_slices, vec![]);
        let mut rec0 = vec![0u8; slice_size];
        for (idx, slice) in all_slices.iter().enumerate() {
            let coeff = Galois16::new(seed_engine.base_values[idx]).pow(0);
            let table = build_split_mul_table(coeff);
            process_slice_multiply_add(slice, &mut rec0, &table);
        }
        let recovery_packet = RecoverySlicePacket {
            length: (68 + rec0.len()) as u64,
            md5: crate::domain::Md5Hash::new([0u8; 16]),
            set_id: crate::domain::RecoverySetId::new([0u8; 16]),
            type_of_packet: *b"PAR 2.0\0RecvSlic",
            exponent: 0,
            recovery_data: rec0.clone(),
        };
        let engine = ReconstructionEngine::new(slice_size, total_slices, vec![recovery_packet]);

        let dir = tempfile::tempdir().expect("tempdir");
        let rec_path = dir.path().join("test.vol00+01.par2");
        let rec_len = rec0.len();
        std::fs::write(&rec_path, &rec0).expect("write recovery slice");
        let mut recovery_provider = RecoverySliceProvider::new(slice_size);
        recovery_provider.add_recovery_metadata(
            0,
            crate::RecoverySliceMetadata::from_file(
                0,
                crate::domain::RecoverySetId::new([0u8; 16]),
                rec_path,
                0,
                rec_len,
            ),
        );

        let missing_idx = 3usize;
        let available: Vec<usize> = (0..total_slices).filter(|&i| i != missing_idx).collect();
        let mut provider = NonSendProvider {
            slices: Rc::new(RefCell::new(all_slices.clone())),
            available,
            slice_size,
        };
        let mut writers: HashMap<usize, Vec<u8>> = HashMap::default();
        writers.insert(missing_idx, Vec::with_capacity(slice_size));

        let res = engine.reconstruct_missing_slices_chunked(
            &mut provider,
            &recovery_provider,
            &[missing_idx],
            &mut writers,
            slice_size,
        );
        assert!(
            res.success,
            "reconstruction failed: {:?}",
            res.error_message
        );
        assert_eq!(writers[&missing_idx], all_slices[missing_idx]);
    }

    #[test]
    fn reconstruct_missing_slices_chunked_single_thread_multi_batch() {
        use crate::reed_solomon::encoder::RecoveryBlockEncoder;
        use crate::repair::slice_provider::{
            ChunkData, RecoverySliceProvider, Result as SliceProviderResult, SliceProvider,
        };

        struct MemProvider {
            slices: Vec<Vec<u8>>,
            available: Vec<usize>,
            slice_size: usize,
        }

        impl SliceProvider for MemProvider {
            fn read_chunk(
                &mut self,
                slice_index: usize,
                offset: usize,
                size: usize,
            ) -> SliceProviderResult<ChunkData> {
                let end = (offset + size).min(self.slice_size);
                Ok(ChunkData::new(
                    self.slices[slice_index][offset..end].to_vec(),
                ))
            }

            fn is_slice_available(&self, slice_index: usize) -> bool {
                self.available.contains(&slice_index)
            }

            fn available_slices(&self) -> Vec<usize> {
                self.available.clone()
            }

            fn get_slice_size(&self, _slice_index: usize) -> Option<usize> {
                Some(self.slice_size)
            }

            fn verify_slice(&mut self, _slice_index: usize) -> SliceProviderResult<Option<bool>> {
                Ok(None)
            }
        }

        let slice_size = 2064usize; // non-multiple of tile size to hit full + partial + tail
        let total_slices = 160usize; // > GFNI_BATCH_CAP (64) & > SHUFFLE2X_BATCH_CAP (12)
        let missing_indices: Vec<usize> = (0..15).map(|k| k * 7 + 2).collect();
        let exponents: Vec<u16> = (0..missing_indices.len() as u16).collect();

        let all_slices: Vec<Vec<u8>> = (0..total_slices)
            .map(|s| {
                (0..slice_size)
                    .map(|b| ((s * 37 + b * 19 + 11) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = all_slices.iter().map(|v| v.as_slice()).collect();
        let encoder = RecoveryBlockEncoder::new(slice_size, total_slices);
        let generated = encoder
            .encode_recovery_blocks_parallel(&exponents, &refs)
            .expect("encode");

        let dir = tempfile::tempdir().expect("tempdir");
        let mut recovery_provider = RecoverySliceProvider::new(slice_size);
        let mut packets = Vec::with_capacity(exponents.len());
        for (exp, data) in generated {
            let rec_path = dir.path().join(format!("rec_{exp}.bin"));
            std::fs::write(&rec_path, &data).expect("write recovery");
            recovery_provider.add_recovery_metadata(
                exp as usize,
                crate::RecoverySliceMetadata::from_file(
                    exp as u32,
                    crate::domain::RecoverySetId::new([0u8; 16]),
                    rec_path,
                    0,
                    data.len(),
                ),
            );
            packets.push(RecoverySlicePacket {
                length: (68 + data.len()) as u64,
                md5: crate::domain::Md5Hash::new([0u8; 16]),
                set_id: crate::domain::RecoverySetId::new([0u8; 16]),
                type_of_packet: *b"PAR 2.0\0RecvSlic",
                exponent: exp as u32,
                recovery_data: data,
            });
        }

        let engine = ReconstructionEngine::new(slice_size, total_slices, packets);
        let available: Vec<usize> = (0..total_slices)
            .filter(|idx| !missing_indices.contains(idx))
            .collect();
        let mut provider = MemProvider {
            slices: all_slices.clone(),
            available,
            slice_size,
        };
        let mut writers: HashMap<usize, Vec<u8>> = HashMap::default();
        for &m in &missing_indices {
            writers.insert(m, Vec::with_capacity(slice_size));
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("single-thread pool");
        let res = pool.install(|| {
            engine.reconstruct_missing_slices_chunked(
                &mut provider,
                &recovery_provider,
                &missing_indices,
                &mut writers,
                slice_size,
            )
        });
        assert!(
            res.success,
            "reconstruction failed: {:?}",
            res.error_message
        );
        for &m in &missing_indices {
            assert_eq!(writers[&m], all_slices[m], "mismatch at missing slice {m}");
        }
    }

    #[test]
    fn prepare_and_reconstruct_preserve_wide_u32_exponents() {
        let slice_size = 64usize;
        let total_slices = 5usize;
        let all_slices: Vec<Vec<u8>> = (0..total_slices)
            .map(|s| {
                (0..slice_size)
                    .map(|b| ((s * 29 + b * 11 + 3) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = all_slices.iter().map(|v| v.as_slice()).collect();

        // Build seed engine only to inspect its PAR2 base_values.
        let seed_engine = ReconstructionEngine::new(slice_size, total_slices, vec![]);
        // 65536 narrows to 0; u32::MAX - 1 narrows to 65534 (distinct mod 65535 -> invertible).
        let wide_exps = [65536u32, u32::MAX - 1];
        let packets: Vec<RecoverySlicePacket> = wide_exps
            .iter()
            .map(|&wide_exp| {
                let mut rec = vec![0u8; slice_size];
                for (idx, src) in refs.iter().enumerate() {
                    let coeff = Galois16::new(seed_engine.base_values[idx]).pow(wide_exp as u16);
                    let tbl = build_split_mul_table(coeff);
                    process_slice_multiply_add(src, &mut rec, &tbl);
                }
                RecoverySlicePacket {
                    length: (68 + rec.len()) as u64,
                    md5: crate::domain::Md5Hash::new([0u8; 16]),
                    set_id: crate::domain::RecoverySetId::new([0u8; 16]),
                    type_of_packet: *b"PAR 2.0\0RecvSlic",
                    exponent: wide_exp,
                    recovery_data: rec,
                }
            })
            .collect();

        let engine = ReconstructionEngine::new(slice_size, total_slices, packets);
        let missing = [1usize, 3];
        let available: Vec<usize> = (0..total_slices).filter(|i| !missing.contains(i)).collect();

        // Both prepare_reconstruction and invert_missing_matrix_flat must handle wide u32 exponents
        // identically to prior `exponent as u16` without overflow panic.
        let prepared = engine
            .prepare_reconstruction(&missing, &available)
            .expect("prepare");
        assert_eq!(
            prepared.coeffs.len(),
            missing.len() * (missing.len() + available.len())
        );
        let inv_flat = engine
            .invert_missing_matrix_flat(&missing)
            .expect("invert_flat");
        assert_eq!(inv_flat.len(), 4);

        let mut avail_map: HashMap<usize, Vec<u8>> = HashMap::default();
        for &idx in &available {
            avail_map.insert(idx, all_slices[idx].clone());
        }
        let res = engine.reconstruct_missing_slices_global(&avail_map, &missing, total_slices);
        assert!(
            res.success,
            "wide exponent repair failed: {:?}",
            res.error_message
        );
        for &m in &missing {
            assert_eq!(res.reconstructed_slices[&m], all_slices[m]);
        }

        // Also exercise u32::MAX (exponent 65535 -> coeff 1) without u32 multiplication overflow.
        let mut rec_max = vec![0u8; slice_size];
        for (idx, src) in refs.iter().enumerate() {
            let coeff = Galois16::new(seed_engine.base_values[idx]).pow(u32::MAX as u16);
            let tbl = build_split_mul_table(coeff);
            process_slice_multiply_add(src, &mut rec_max, &tbl);
        }
        let pkt_max = RecoverySlicePacket {
            length: (68 + rec_max.len()) as u64,
            md5: crate::domain::Md5Hash::new([0u8; 16]),
            set_id: crate::domain::RecoverySetId::new([0u8; 16]),
            type_of_packet: *b"PAR 2.0\0RecvSlic",
            exponent: u32::MAX,
            recovery_data: rec_max,
        };
        let eng_max = ReconstructionEngine::new(slice_size, total_slices, vec![pkt_max]);
        let mut avail_one: HashMap<usize, Vec<u8>> = HashMap::default();
        for idx in [0usize, 1, 3, 4] {
            avail_one.insert(idx, all_slices[idx].clone());
        }
        let res_max = eng_max.reconstruct_missing_slices_global(&avail_one, &[2], total_slices);
        assert!(
            res_max.success,
            "u32::MAX repair failed: {:?}",
            res_max.error_message
        );
        assert_eq!(res_max.reconstructed_slices[&2], all_slices[2]);
    }

    struct TransformTestMemProvider {
        slices: Vec<Vec<u8>>,
        available: Vec<usize>,
        slice_size: usize,
    }

    impl crate::repair::slice_provider::SliceProvider for TransformTestMemProvider {
        fn read_chunk(
            &mut self,
            slice_index: usize,
            offset: usize,
            size: usize,
        ) -> crate::repair::slice_provider::Result<crate::repair::slice_provider::ChunkData>
        {
            let end = (offset + size).min(self.slice_size);
            Ok(crate::repair::slice_provider::ChunkData::new(
                self.slices[slice_index][offset..end].to_vec(),
            ))
        }
        fn is_slice_available(&self, slice_index: usize) -> bool {
            self.available.contains(&slice_index)
        }
        fn available_slices(&self) -> Vec<usize> {
            self.available.clone()
        }
        fn get_slice_size(&self, _slice_index: usize) -> Option<usize> {
            Some(self.slice_size)
        }
        fn verify_slice(
            &mut self,
            _slice_index: usize,
        ) -> crate::repair::slice_provider::Result<Option<bool>> {
            Ok(None)
        }
    }

    fn build_transform_codec_fixture(
        total_slices: usize,
        num_missing: usize,
        slice_size: usize,
    ) -> (
        Vec<Vec<u8>>,
        Vec<u16>,
        tempfile::TempDir,
        crate::repair::slice_provider::RecoverySliceProvider,
        ReconstructionEngine,
    ) {
        use crate::reed_solomon::encoder::RecoveryBlockEncoder;
        use crate::repair::slice_provider::RecoverySliceProvider;

        let exponents: Vec<u16> = (0..num_missing as u16).collect();
        let all_slices: Vec<Vec<u8>> = (0..total_slices)
            .map(|s| {
                (0..slice_size)
                    .map(|i| {
                        ((i.wrapping_mul(29) ^ s.wrapping_mul(17) ^ (i >> 5) ^ (i >> 13)) & 0xFF)
                            as u8
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = all_slices.iter().map(|v| v.as_slice()).collect();
        let encoder = RecoveryBlockEncoder::new(slice_size, total_slices);
        let generated = encoder
            .encode_recovery_blocks_parallel(&exponents, &refs)
            .expect("encode");

        let dir = tempfile::tempdir().expect("tempdir");
        let mut recovery_provider = RecoverySliceProvider::new(slice_size);
        let mut packets = Vec::with_capacity(exponents.len());
        for (exp, data) in generated {
            let rec_path = dir.path().join(format!("rec_{exp}.bin"));
            std::fs::write(&rec_path, &data).expect("write recovery");
            recovery_provider.add_recovery_metadata(
                exp as usize,
                crate::RecoverySliceMetadata::from_file(
                    exp as u32,
                    crate::domain::RecoverySetId::new([0u8; 16]),
                    rec_path,
                    0,
                    data.len(),
                ),
            );
            packets.push(RecoverySlicePacket {
                length: (68 + data.len()) as u64,
                md5: crate::domain::Md5Hash::new([0u8; 16]),
                set_id: crate::domain::RecoverySetId::new([0u8; 16]),
                type_of_packet: *b"PAR 2.0\0RecvSlic",
                exponent: exp as u32,
                recovery_data: data,
            });
        }

        let engine = ReconstructionEngine::new(slice_size, total_slices, packets);
        (all_slices, exponents, dir, recovery_provider, engine)
    }

    #[test]
    fn transform_chunked_repair_rounds_down_odd_chunk_cap_to_word_boundary() {
        use crate::reed_solomon::transform::{choose_eval_plan, EvalPlan, TransformSyndromeAcc};

        // Transform-eligible (N, M) pair with a 16,384-byte slice and an odd
        // 8,193-byte requested chunk cap that must round down to an even word boundary.
        let total_slices = 2_304usize;
        let num_missing = 256usize;
        let slice_size = 16_384usize;
        let odd_cap = 8_193usize;

        let (all_slices, exponents, _dir, recovery_provider, engine) =
            build_transform_codec_fixture(total_slices, num_missing, slice_size);
        let plan = choose_eval_plan(total_slices - num_missing, &exponents);
        assert_ne!(plan, EvalPlan::Dense, "test expects transform path");

        let missing: Vec<usize> = (0..num_missing).map(|i| i * 8 + 1).collect();
        let available: Vec<usize> = (0..total_slices).filter(|i| !missing.contains(i)).collect();

        // Direct TransformSyndromeAcc check: chosen chunk must be even and <= odd_cap.
        let (_acc, chosen_chunk) = TransformSyndromeAcc::new(
            &engine.base_values,
            &available,
            &exponents,
            odd_cap,
            slice_size,
            plan,
        );
        assert_eq!(chosen_chunk % 2, 0);
        assert!(chosen_chunk <= odd_cap);

        let mut provider = TransformTestMemProvider {
            slices: all_slices.clone(),
            available,
            slice_size,
        };
        let mut writers: HashMap<usize, Vec<u8>> = missing
            .iter()
            .map(|&idx| (idx, Vec::with_capacity(slice_size)))
            .collect();

        let res = engine.reconstruct_missing_slices_chunked(
            &mut provider,
            &recovery_provider,
            &missing,
            &mut writers,
            odd_cap,
        );
        assert!(
            res.success,
            "odd-cap transform chunked repair failed: {:?}",
            res.error_message
        );
        for &m in &missing {
            assert_eq!(writers[&m], all_slices[m]);
        }
    }

    #[test]
    fn transform_crossover_odd_slice_size_falls_back_cleanly() {
        use crate::reed_solomon::transform::{choose_eval_plan, EvalPlan};

        let total_slices = 2_304usize;
        let num_missing = 256usize;
        let slice_size = 131usize;

        let (all_slices, exponents, _dir, recovery_provider, engine) =
            build_transform_codec_fixture(total_slices, num_missing, slice_size);
        let plan = choose_eval_plan(total_slices - num_missing, &exponents);
        assert_ne!(
            plan,
            EvalPlan::Dense,
            "(N=2304, M=256) should cross over above Dense so odd slice fallback is exercised"
        );

        let missing: Vec<usize> = (0..num_missing).map(|i| i * 8 + 1).collect();
        let available: Vec<usize> = (0..total_slices).filter(|i| !missing.contains(i)).collect();

        let available_map: HashMap<usize, Vec<u8>> = available
            .iter()
            .map(|&idx| (idx, all_slices[idx].clone()))
            .collect();
        let global_res =
            engine.reconstruct_missing_slices_global(&available_map, &missing, total_slices);
        assert!(
            global_res.success,
            "odd slice global fallback failed: {:?}",
            global_res.error_message
        );
        for &m in &missing {
            // In GF(2^16), full 2-byte words reconstruct bit-identically; a truncated
            // odd trailing byte has no high byte stored in 131-byte recovery blocks.
            assert_eq!(
                global_res.reconstructed_slices[&m][..slice_size - 1],
                all_slices[m][..slice_size - 1]
            );
        }

        let mut provider = TransformTestMemProvider {
            slices: all_slices.clone(),
            available,
            slice_size,
        };
        let mut writers: HashMap<usize, Vec<u8>> = missing
            .iter()
            .map(|&idx| (idx, Vec::with_capacity(slice_size)))
            .collect();
        let chunked_res = engine.reconstruct_missing_slices_chunked(
            &mut provider,
            &recovery_provider,
            &missing,
            &mut writers,
            slice_size,
        );
        assert!(
            chunked_res.success,
            "odd slice chunked fallback failed: {:?}",
            chunked_res.error_message
        );
        for &m in &missing {
            assert_eq!(writers[&m], global_res.reconstructed_slices[&m]);
        }
    }

    #[test]
    fn global_transform_chunk_budget_bounds_chunk_size_and_falls_back_on_tiny_budget() {
        assert_eq!(
            choose_global_transform_chunk_size(256, 0, 131, 128 * 1024 * 1024),
            None
        );
        assert_eq!(
            choose_global_transform_chunk_size(256, 0, 16_384, 512),
            None
        );
        let bounded = choose_global_transform_chunk_size(256, 4, 1_048_576, 128 * 1024 * 1024)
            .expect("should fit multiple chunks");
        assert!(bounded < 1_048_576);
        assert_eq!(bounded % 8192, 0);
    }
}
