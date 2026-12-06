//! par2rs - High-performance PAR2 file repair and verification
//!
//! This library provides the core functionality for PAR2 (Parity Archive) operations.
//! It is primarily used by the `par2verify` and `par2repair` command-line tools.
//!
//! ## Performance
//!
//! Parallel Reed-Solomon reconstruction and SIMD-optimized operations (GFNI/AVX2 on x86_64,
//! NEON on ARM64, with scalar fallback on other architectures) achieve significant speedups over
//! par2cmdline.
//!
//! See `docs/BENCHMARK_RESULTS.md` and `docs/SIMD_OPTIMIZATION.md` for details.

#![allow(clippy::double_parens)] // binrw macro generates double parens

// Core modules used by binaries
pub mod analysis;
pub mod args;
pub mod cli;
pub mod create;
pub mod par1;
pub mod par2_files;
pub mod repair;
pub mod verify;

// Internal modules (exposed but not typically used directly by binaries)
pub mod checksum;
pub mod domain;
pub mod packets;
pub mod reporters;

// Reed-Solomon is internal implementation detail, but exposed for advanced use
pub mod reed_solomon;

// Re-export commonly used types for convenience (used internally and by binaries)
pub use args::parse_args;
pub use packets::{
    parse_packets, parse_packets_with_options, InputFileSliceChecksumPacket, Packet,
    RecoverySliceMetadata, RecoverySlicePacket,
};
pub use repair::{
    column_repair_need, execute_column_repair, plan_column_repair, ColumnFileAccess,
    ColumnRepairNeed, ColumnRepairOptions, ColumnRepairOutcome, ColumnRepairPlan, DamageMap,
    DiskFileAccess, MemoryFileAccess, RepairCostEstimate,
};

pub fn print_long_version() {
    println!(
        "par2rs version {}\nA Rust implementation of PAR2 verification, repair, and creation.\n\npar2rs comes with ABSOLUTELY NO WARRANTY.",
        env!("CARGO_PKG_VERSION")
    );
}
