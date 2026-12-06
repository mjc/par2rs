//! Sub-slice column repair exploiting PAR2's 16-bit word-column independence.
//!
//! PAR2 Reed-Solomon arithmetic operates independently on each 16-bit little-endian
//! word position (a *column*) across all input slices: word `w` of every recovery
//! block depends solely on word `w` of every source slice. When a caller already
//! knows which byte ranges of which files are damaged, each column requires only
//! as many recovery blocks as there are slices damaged at that column—not the
//! total count of damaged slices across the recovery set—and only the damaged
//! columns require GF(2^16) reconstruction and I/O.
//!
//! # Workflow
//!
//! 1. Record known byte-range, whole-slice, or whole-file damage in a [`DamageMap`].
//! 2. Call [`column_repair_need`] to inspect minimum recovery blocks and byte volume
//!    from set layout alone (without reading recovery blocks).
//! 3. Call [`plan_column_repair`] to segment damaged columns, select invertible
//!    recovery exponents per column class, and compare cost against standard
//!    full-slice repair via [`ColumnRepairPlan::cost_estimate`].
//! 4. Call [`execute_column_repair`] to reconstruct only damaged columns using
//!    `par2rs`'s GF(2^16) SIMD kernels, verify every rebuilt slice against its IFSC
//!    MD5 + CRC32 checksum, and only then commit in-place writes.
//!
//! # Damage Coverage & Write Atomicity
//!
//! Reported ranges may over-report damage (at the cost of extra repair work), but
//! must never under-report it. Unreported damage in a column read as intact will
//! corrupt the computed syndromes; every rebuilt slice is checked against its IFSC
//! MD5 and CRC32 before any write is committed, failing cleanly with zero writes
//! if any slice fails verification.
//!
//! Once all rebuilt slices pass verification, repaired byte ranges are written
//! in-place via [`ColumnFileAccess::write_file_range`]. An I/O error or crash
//! mid-write can leave earlier ranges partially committed; callers must keep
//! target files stable during execution or supply a transactional
//! [`ColumnFileAccess`] implementation.
//!
//! Byte ranges are automatically expanded outward to 16-bit word-column
//! boundaries, clipped to each file's described length, and coalesced.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

use rayon::prelude::*;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::checksum::{compute_block_checksums, compute_block_checksums_padded};
use crate::domain::{Crc32Value, FileId, LocalSliceIndex, Md5Hash, RecoverySetId};
use crate::packets::RecoverySliceMetadata;
use crate::reed_solomon::codec::{build_split_mul_table, process_slice_multiply_add};
use crate::reed_solomon::encoder::RecoveryBlockEncoder;
use crate::reed_solomon::galois::Galois16;
use crate::reed_solomon::simd::bitsliced::{
    finish_tile_bitsliced, flush_bitsliced_tile_slots, plane_words_for_bytes, tile_layout,
    total_words_for_bytes, BatchXorSchedule, BitSliceIsa, BATCH_CAP, BITSLICE_UNIT_BYTES,
    GF16_BITS, TILE_BYTES, TILE_PLANE_WORDS,
};
use crate::reed_solomon::simd::common::{
    process_slice_multiply_add_coeff_scalar, process_slice_xor,
};
#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::gfni::{
    finish_gfni_output_tiles_avx512, flush_gfni_tile_slots, gfni_padded_bytes,
    is_gfni_avx512_supported, GfniTable, GFNI_BATCH_CAP,
};
#[cfg(target_arch = "aarch64")]
use crate::reed_solomon::simd::neon::process_slice_multiply_add_coeff_neon;
#[cfg(target_arch = "x86_64")]
use crate::reed_solomon::simd::pshufb::{
    finish_shuffle2x_avx2, flush_shuffle2x_tile_slots, process_slice_multiply_add_coeff_avx2,
    shuffle2x_padded_bytes, Shuffle2xTable, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
};
use crate::repair::error::{RepairError, Result};
use crate::repair::slice_provider::RecoverySliceProvider;
use crate::repair::types::RecoverySetInfo;

/// Maximum input slices permitted by the PAR2 specification.
const MAX_TOTAL_INPUT_SLICES: usize = 32_768;

/// Default working memory limit (1 GiB) when `memory_limit` is `None`.
const DEFAULT_COLUMN_MEMORY_LIMIT: usize = 1024 * 1024 * 1024;

/// Maximum column span of one work unit (64 KiB).
const UNIT_BYTES: u64 = 64 * 1024;

/// Gaps between read windows shorter than this threshold are coalesced into a
/// single read to avoid small-seek syscall overhead.
const READ_GAP: u64 = 64 * 1024;

/// Minimum unit byte width to use tiled L1-cache SIMD engines instead of direct
/// per-slice SIMD/scalar multiply-add.
const TILED_SIMD_MIN_BYTES: usize = 128;

/// Maximum rebuilt slices verified together in one IFSC check batch.
const VERIFY_BATCH: usize = 32;

/// Maximum bytes written in a single `write_file_range` call (16 MiB).
const WRITE_PIECE: u64 = 16 * 1024 * 1024;

/// Estimated cost penalty (in byte-multiply folds) per extra source read call.
const READ_CALL_PENALTY: u64 = 65_536;

// ---------------------------------------------------------------------------
// Public damage description & I/O traits
// ---------------------------------------------------------------------------

/// Known damaged byte ranges, whole slices, or missing files in a recovery set.
///
/// Files are identified by [`FileId`]. Ranges are normalized to 2-byte
/// word-column boundaries, clipped to file lengths, and coalesced during
/// planning.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DamageMap {
    files: BTreeMap<[u8; 16], FileDamage>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct FileDamage {
    missing: bool,
    ranges: Vec<Range<u64>>,
    slices: Vec<u32>,
}

impl DamageMap {
    /// Create an empty [`DamageMap`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark byte range `range` of `file` as damaged.
    ///
    /// During planning, `range` is expanded outward to 16-bit word boundaries
    /// within each affected slice, clipped to the file's length, and coalesced
    /// with overlapping or adjacent intervals. Empty ranges are ignored.
    pub fn add_range(&mut self, file: FileId, range: Range<u64>) -> &mut Self {
        if range.start < range.end {
            self.files
                .entry(*file.as_bytes())
                .or_default()
                .ranges
                .push(range);
        }
        self
    }

    /// Mark an entire local `slice` of `file` as damaged (whole-slice erasure).
    ///
    /// Indices at or beyond the file's slice count are ignored during planning.
    pub fn add_slice(&mut self, file: FileId, slice: u32) -> &mut Self {
        self.files
            .entry(*file.as_bytes())
            .or_default()
            .slices
            .push(slice);
        self
    }

    /// Mark all slices of `file` as missing/unusable; none of `file` will be read.
    pub fn add_missing_file(&mut self, file: FileId) -> &mut Self {
        self.files.entry(*file.as_bytes()).or_default().missing = true;
        self
    }

    /// Return `true` if no damage has been recorded.
    pub fn is_empty(&self) -> bool {
        self.files
            .values()
            .all(|d| !d.missing && d.ranges.is_empty() && d.slices.is_empty())
    }
}

/// Summary of recovery requirements derived solely from set layout and [`DamageMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnRepairNeed {
    /// Minimum recovery blocks needed: maximum damaged slices overlapping at any
    /// single 16-bit word column.
    pub recovery_blocks: u32,
    /// Total number of slices containing any damage (what whole-slice repair needs).
    pub damaged_slices: u32,
    /// Total word-aligned damaged bytes across all damaged slices.
    pub rebuilt_bytes: u64,
}

/// Plan-time cost comparison between column repair and standard whole-slice repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairCostEstimate {
    /// Estimated cost (multiply-accumulate folds + read-call penalties) for
    /// column repair under the memory limit, or `None` if it does not fit.
    pub column_cost: Option<u64>,
    /// Estimated source read operations for column repair.
    pub column_reads: Option<u64>,
    /// Estimated cost for standard whole-slice repair, or `None` if standard
    /// repair cannot solve the damage (e.g., `damaged_slices > available_recovery`)
    /// or if there is zero damage.
    pub standard_cost: Option<u64>,
    /// Estimated source read operations for standard whole-slice repair.
    pub standard_reads: Option<u64>,
    /// `true` when standard whole-slice repair is feasible and either expected
    /// to cost no more than column repair or column repair does not fit the
    /// memory limit.
    pub prefer_standard_repair: bool,
}

/// Options controlling [`execute_column_repair`].
#[derive(Debug, Clone, Default)]
pub struct ColumnRepairOptions {
    /// Working memory budget in bytes (`None` uses the 1 GiB default).
    pub memory_limit: Option<usize>,
    /// Optional Rayon thread count override (`None` uses the current pool).
    pub threads: Option<usize>,
    /// If `true`, return an error instead of executing when
    /// [`ColumnRepairPlan::cost_estimate`] indicates standard repair is cheaper.
    pub fail_if_standard_cheaper: bool,
}

/// Execution statistics returned by [`execute_column_repair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnRepairOutcome {
    /// Number of slices whose rebuilt columns were verified against IFSC MD5+CRC32.
    pub slices_rebuilt: u32,
    /// Total bytes written back across all repaired ranges.
    pub bytes_written: u64,
    /// Number of `write_file_range` calls issued.
    pub writes: u32,
    /// Number of non-wholly-damaged source slices read as Reed-Solomon inputs.
    pub source_slices_read: u32,
    /// Number of partially damaged slices re-read during IFSC verification
    /// because retaining intact bytes exceeded the memory budget.
    pub damaged_slices_reread: u32,
    /// Number of recovery blocks read.
    pub recovery_blocks_read: u32,
}

/// Pluggable byte-range file I/O used by [`execute_column_repair`].
///
/// [`execute_column_repair`] verifies every rebuilt slice against IFSC
/// MD5 + CRC32 before issuing any [`write_file_range`](Self::write_file_range)
/// call. Writes themselves are applied sequentially in-place; if an I/O error
/// or process interruption occurs mid-write, earlier ranges or files may remain
/// partially updated unless the implementation buffers writes transactionally.
/// Callers must keep target files unmodified by external writers while repair
/// executes.
pub trait ColumnFileAccess: Send {
    /// Read up to `dst.len()` bytes from `file_id` starting at `offset`.
    ///
    /// Returning `Ok(0)` indicates EOF. Returning `Err(ErrorKind::NotFound)`
    /// indicates the file does not exist.
    fn read_file_range(
        &mut self,
        file_id: FileId,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<usize>;

    /// Write `data` to `file_id` starting at `offset`, creating the file if
    /// missing without truncating existing bytes outside `[offset..offset + data.len())`.
    ///
    /// Note that an error returned from a later call does not automatically roll
    /// back earlier completed writes unless the implementation is transactional.
    fn write_file_range(&mut self, file_id: FileId, offset: u64, data: &[u8]) -> io::Result<()>;
}

#[derive(Debug, Clone)]
enum DiskTarget {
    Confined(Vec<OsString>),
    Invalid(String),
    Explicit(PathBuf),
}

/// Filesystem-backed [`ColumnFileAccess`] mapping [`FileId`]s to files.
///
/// When constructed with [`DiskFileAccess::new`], filenames from PAR2 metadata
/// are confined to `base_path`: absolute paths, root/prefix components, `..`
/// traversal, and symlinks inside `base_path` are rejected. Use
/// [`DiskFileAccess::from_paths`] when explicit caller-chosen destinations are
/// required.
#[derive(Debug)]
pub struct DiskFileAccess {
    base_dir: Option<PathBuf>,
    targets: HashMap<FileId, DiskTarget>,
    read_handles: HashMap<FileId, File>,
}

fn validate_confined_segments(raw: &str) -> std::result::Result<Vec<OsString>, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("empty or NUL-containing path in recovery metadata".to_string());
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(format!(
            "absolute path rejected under base directory: {raw}"
        ));
    }
    let mut segments = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => segments.push(seg.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "path traversal or non-relative component rejected: {raw}"
                ));
            }
        }
    }
    if segments.is_empty() {
        return Err(format!("path has no filename component: {raw}"));
    }
    Ok(segments)
}

#[cfg(unix)]
mod unix_confined {
    use std::ffi::{CString, OsStr, OsString};
    use std::fs::File;
    use std::io;
    use std::os::raw::{c_char, c_int};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
    use std::path::Path;

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    type RawMode = u16;
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    type RawMode = u32;

    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const O_CREAT: c_int = 0o100;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const O_CLOEXEC: c_int = 0o2000000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )
    ))]
    const O_DIRECTORY: c_int = 0o40000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )
    ))]
    const O_NOFOLLOW: c_int = 0o100000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    const O_DIRECTORY: c_int = 0o200000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    const O_NOFOLLOW: c_int = 0o400000;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_CREAT: c_int = 0x0200;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_DIRECTORY: c_int = 0x0010_0000;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_CLOEXEC: c_int = 0x0100_0000;

    #[cfg(target_os = "freebsd")]
    const O_CREAT: c_int = 0x0200;
    #[cfg(target_os = "freebsd")]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(target_os = "freebsd")]
    const O_DIRECTORY: c_int = 0x0002_0000;
    #[cfg(target_os = "freebsd")]
    const O_CLOEXEC: c_int = 0x0010_0000;

    #[cfg(target_os = "openbsd")]
    const O_CREAT: c_int = 0x0200;
    #[cfg(target_os = "openbsd")]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(target_os = "openbsd")]
    const O_DIRECTORY: c_int = 0x0002_0000;
    #[cfg(target_os = "openbsd")]
    const O_CLOEXEC: c_int = 0x0001_0000;

    #[cfg(target_os = "netbsd")]
    const O_CREAT: c_int = 0x0200;
    #[cfg(target_os = "netbsd")]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(target_os = "netbsd")]
    const O_DIRECTORY: c_int = 0x0020_0000;
    #[cfg(target_os = "netbsd")]
    const O_CLOEXEC: c_int = 0x0040_0000;

    #[cfg(target_os = "dragonfly")]
    const O_CREAT: c_int = 0x0200;
    #[cfg(target_os = "dragonfly")]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(target_os = "dragonfly")]
    const O_DIRECTORY: c_int = 0x0800_0000;
    #[cfg(target_os = "dragonfly")]
    const O_CLOEXEC: c_int = 0x0002_0000;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const ELOOP_RAW: i32 = 40;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    const ELOOP_RAW: i32 = 62;

    extern "C" {
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn openat(dirfd: c_int, path: *const c_char, oflag: c_int, ...) -> c_int;
        fn mkdirat(dirfd: c_int, path: *const c_char, mode: RawMode) -> c_int;
    }

    fn to_cstring(s: &OsStr) -> io::Result<CString> {
        CString::new(s.as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "path component contains interior NUL byte",
            )
        })
    }

    fn retry_raw_fd(mut f: impl FnMut() -> c_int) -> io::Result<OwnedFd> {
        loop {
            let fd = f();
            if fd >= 0 {
                // SAFETY: `fd` is a newly opened descriptor owned exclusively by this caller.
                return Ok(unsafe { OwnedFd::from_raw_fd(fd) });
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }

    fn map_open_err(err: io::Error, component: &OsStr) -> io::Error {
        if err.raw_os_error() == Some(ELOOP_RAW) {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "symlink component rejected under base directory: {}",
                    component.to_string_lossy()
                ),
            )
        } else {
            err
        }
    }

    pub(super) fn open_confined(
        base_dir: &Path,
        segments: &[OsString],
        write: bool,
    ) -> io::Result<File> {
        let c_base = to_cstring(base_dir.as_os_str())?;
        let mut dir_fd =
            retry_raw_fd(|| unsafe { open(c_base.as_ptr(), O_RDONLY | O_DIRECTORY | O_CLOEXEC) })?;

        let (dir_parts, file_name) = segments.split_at(segments.len() - 1);
        for seg in dir_parts {
            let c_seg = to_cstring(seg.as_os_str())?;
            let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
            let next_fd = match retry_raw_fd(|| unsafe {
                openat(dir_fd.as_raw_fd(), c_seg.as_ptr(), dir_flags)
            }) {
                Ok(fd) => fd,
                Err(err) if err.kind() == io::ErrorKind::NotFound && write => {
                    loop {
                        let rc = unsafe {
                            mkdirat(dir_fd.as_raw_fd(), c_seg.as_ptr(), 0o777 as RawMode)
                        };
                        if rc == 0 {
                            break;
                        }
                        let merr = io::Error::last_os_error();
                        if merr.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        if merr.kind() == io::ErrorKind::AlreadyExists {
                            break;
                        }
                        return Err(merr);
                    }
                    retry_raw_fd(|| unsafe {
                        openat(dir_fd.as_raw_fd(), c_seg.as_ptr(), dir_flags)
                    })
                    .map_err(|e| map_open_err(e, seg.as_os_str()))?
                }
                Err(err) => return Err(map_open_err(err, seg.as_os_str())),
            };
            dir_fd = next_fd;
        }

        let leaf = &file_name[0];
        let c_leaf = to_cstring(leaf.as_os_str())?;
        let leaf_flags = if write {
            O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC
        } else {
            O_RDONLY | O_NOFOLLOW | O_CLOEXEC
        };
        let leaf_fd = retry_raw_fd(|| unsafe {
            if write {
                openat(
                    dir_fd.as_raw_fd(),
                    c_leaf.as_ptr(),
                    leaf_flags,
                    0o666 as c_int,
                )
            } else {
                openat(dir_fd.as_raw_fd(), c_leaf.as_ptr(), leaf_flags)
            }
        })
        .map_err(|e| map_open_err(e, leaf.as_os_str()))?;

        let file = File::from(leaf_fd);
        if file.metadata()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("target path is a directory: {}", leaf.to_string_lossy()),
            ));
        }
        Ok(file)
    }
}

#[cfg(windows)]
mod windows_confined {
    use std::ffi::OsString;
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::path::Path;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    fn reject_if_reparse(meta: &fs::Metadata, path: &Path) -> io::Result<()> {
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || meta.file_type().is_symlink()
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("reparse point or symlink rejected: {}", path.display()),
            ));
        }
        Ok(())
    }

    pub(super) fn open_confined(
        base_dir: &Path,
        segments: &[OsString],
        write: bool,
    ) -> io::Result<File> {
        let canon_base = fs::canonicalize(base_dir)?;
        let mut cur = canon_base.clone();

        let (dir_parts, file_name) = segments.split_at(segments.len() - 1);
        for seg in dir_parts {
            cur.push(seg);
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    reject_if_reparse(&meta, &cur)?;
                    if !meta.file_type().is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("non-directory parent component: {}", cur.display()),
                        ));
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound && write => {
                    match fs::create_dir(&cur) {
                        Ok(()) => {}
                        Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {
                            let meta = fs::symlink_metadata(&cur)?;
                            reject_if_reparse(&meta, &cur)?;
                            if !meta.file_type().is_dir() {
                                return Err(io::Error::new(
                                    io::ErrorKind::PermissionDenied,
                                    format!("invalid parent component: {}", cur.display()),
                                ));
                            }
                        }
                        Err(create_err) => return Err(create_err),
                    }
                }
                Err(err) => return Err(err),
            }
            if !fs::canonicalize(&cur)?.starts_with(&canon_base) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("directory escapes base directory: {}", cur.display()),
                ));
            }
        }

        cur.push(&file_name[0]);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => reject_if_reparse(&meta, &cur)?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }

        let mut opts = OpenOptions::new();
        if write {
            opts.write(true).create(true).truncate(false);
        } else {
            opts.read(true);
        }
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);

        let file = opts.open(&cur)?;
        let fmeta = file.metadata()?;
        reject_if_reparse(&fmeta, &cur)?;
        if fmeta.file_type().is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("target path is a directory: {}", cur.display()),
            ));
        }
        let parent = cur.parent().unwrap_or(&canon_base);
        if !fs::canonicalize(parent)?.starts_with(&canon_base) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("target escapes base directory: {}", cur.display()),
            ));
        }
        Ok(file)
    }
}

fn open_confined_file(base_dir: &Path, segments: &[OsString], write: bool) -> io::Result<File> {
    #[cfg(unix)]
    {
        unix_confined::open_confined(base_dir, segments, write)
    }
    #[cfg(windows)]
    {
        windows_confined::open_confined(base_dir, segments, write)
    }
}

impl DiskFileAccess {
    /// Create a [`DiskFileAccess`] resolving recovery files confined under `base_path`.
    ///
    /// Metadata paths containing absolute paths, `..` parent components, root/prefix
    /// components, or symlinks escaping `base_path` are rejected on I/O.
    pub fn new(base_path: impl Into<PathBuf>, set: &RecoverySetInfo) -> Self {
        let base = base_path.into();
        let targets = set
            .files
            .iter()
            .map(|f| {
                let target = match validate_confined_segments(&f.file_name) {
                    Ok(segs) => DiskTarget::Confined(segs),
                    Err(msg) => DiskTarget::Invalid(msg),
                };
                (f.file_id, target)
            })
            .collect();
        Self {
            base_dir: Some(base),
            targets,
            read_handles: HashMap::default(),
        }
    }

    /// Create a [`DiskFileAccess`] from an explicit `(FileId, PathBuf)` mapping.
    pub fn from_paths(paths: impl IntoIterator<Item = (FileId, PathBuf)>) -> Self {
        Self {
            base_dir: None,
            targets: paths
                .into_iter()
                .map(|(id, p)| (id, DiskTarget::Explicit(p)))
                .collect(),
            read_handles: HashMap::default(),
        }
    }

    fn open_target(&self, file_id: FileId, write: bool) -> io::Result<File> {
        let target = self.targets.get(&file_id).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("no path registered for {file_id:?}"),
            )
        })?;
        match target {
            DiskTarget::Invalid(reason) => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                reason.clone(),
            )),
            DiskTarget::Confined(segments) => {
                let base = self.base_dir.as_deref().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing base directory")
                })?;
                open_confined_file(base, segments, write)
            }
            DiskTarget::Explicit(path) => {
                if write {
                    if let Some(parent) = path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)?;
                        }
                    }
                    OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(path)
                } else {
                    File::open(path)
                }
            }
        }
    }
}

impl ColumnFileAccess for DiskFileAccess {
    fn read_file_range(
        &mut self,
        file_id: FileId,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if !self.read_handles.contains_key(&file_id) {
            let opened = self.open_target(file_id, false)?;
            self.read_handles.insert(file_id, opened);
        }
        let file = self
            .read_handles
            .get_mut(&file_id)
            .expect("read handle just opened");
        file.seek(SeekFrom::Start(offset))?;
        let mut got = 0usize;
        while got < dst.len() {
            match file.read(&mut dst[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(got)
    }

    fn write_file_range(&mut self, file_id: FileId, offset: u64, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.read_handles.remove(&file_id);
        let mut file = self.open_target(file_id, true)?;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(data)?;
        Ok(())
    }
}

/// In-memory [`ColumnFileAccess`] useful for tests and buffered pipelines.
#[derive(Debug, Default, Clone)]
pub struct MemoryFileAccess {
    files: HashMap<FileId, Vec<u8>>,
}

impl MemoryFileAccess {
    /// Create an empty in-memory file store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace the contents of `file_id`.
    pub fn insert(&mut self, file_id: FileId, data: Vec<u8>) {
        self.files.insert(file_id, data);
    }

    /// Borrow the contents of `file_id`, if present.
    pub fn get(&self, file_id: FileId) -> Option<&[u8]> {
        self.files.get(&file_id).map(Vec::as_slice)
    }

    /// Remove `file_id` (simulating a missing file on disk).
    pub fn remove(&mut self, file_id: FileId) -> Option<Vec<u8>> {
        self.files.remove(&file_id)
    }
}

impl ColumnFileAccess for MemoryFileAccess {
    fn read_file_range(
        &mut self,
        file_id: FileId,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<usize> {
        let Some(data) = self.files.get(&file_id) else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing in-memory file {file_id:?}"),
            ));
        };
        if offset >= data.len() as u64 {
            return Ok(0);
        }
        let start = offset as usize;
        let avail = (data.len() - start).min(dst.len());
        dst[..avail].copy_from_slice(&data[start..start + avail]);
        Ok(avail)
    }

    fn write_file_range(&mut self, file_id: FileId, offset: u64, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "write offset overflow"))?;
        let entry = self.files.entry(file_id).or_default();
        if entry.len() < end {
            entry.resize(end, 0);
        }
        entry[offset as usize..end].copy_from_slice(data);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal layout, segmentation, and matrix inversion
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Span {
    file_idx: usize,
    local: u32,
    start: u64,
    len: u64,
}

impl Span {
    /// Word-aligned byte width of this slice (`len` rounded up to a 2-byte word).
    fn width(&self) -> u64 {
        self.len.next_multiple_of(2)
    }
}

#[derive(Debug, Clone)]
struct LayoutFile {
    id: FileId,
    name: String,
    length: u64,
    first_slice: usize,
    slice_count: usize,
}

#[derive(Debug, Clone)]
struct Layout {
    slice_size: u64,
    spans: Vec<Span>,
    file_index_by_id: HashMap<FileId, usize>,
    files: Vec<LayoutFile>,
}

fn build_layout(set: &RecoverySetInfo) -> Result<Layout> {
    let slice_size = set.slice_size.as_u64();
    if slice_size == 0 || !slice_size.is_multiple_of(2) {
        return Err(RepairError::ContextCreation(format!(
            "slice size {slice_size} must be a positive multiple of 2"
        )));
    }

    let mut spans = Vec::new();
    let mut file_index_by_id = HashMap::default();
    let mut files = Vec::with_capacity(set.files.len());

    for (file_idx, info) in set.files.iter().enumerate() {
        let length = info.file_length.as_u64();
        let count = length.div_ceil(slice_size);
        if spans.len() as u64 + count > MAX_TOTAL_INPUT_SLICES as u64 {
            return Err(RepairError::ContextCreation(format!(
                "recovery set exceeds PAR2 limit of {MAX_TOTAL_INPUT_SLICES} input slices"
            )));
        }
        let first_slice = spans.len();
        file_index_by_id.insert(info.file_id, file_idx);
        files.push(LayoutFile {
            id: info.file_id,
            name: info.file_name.clone(),
            length,
            first_slice,
            slice_count: count as usize,
        });
        for local in 0..count {
            let start = local * slice_size;
            spans.push(Span {
                file_idx,
                local: local as u32,
                start,
                len: (length - start).min(slice_size),
            });
        }
    }

    Ok(Layout {
        slice_size,
        spans,
        file_index_by_id,
        files,
    })
}

#[derive(Debug, Clone)]
struct DamagedSlice {
    global: usize,
    /// Word-aligned, sorted, non-overlapping, coalesced column ranges `(from, to)`
    /// within `[0, span.width()]`.
    cols: Vec<(u64, u64)>,
}

impl DamagedSlice {
    fn whole(&self, span: &Span) -> bool {
        self.cols.len() == 1 && self.cols[0] == (0, span.width())
    }
}

fn resolve_damage(layout: &Layout, damage: &DamageMap) -> Result<Vec<DamagedSlice>> {
    let slice_size = layout.slice_size;
    let mut per_slice: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();

    for (&id_bytes, file_dmg) in &damage.files {
        let file_id = FileId::new(id_bytes);
        let Some(&file_idx) = layout.file_index_by_id.get(&file_id) else {
            return Err(RepairError::MissingFileDescription(format!("{file_id:?}")));
        };
        let file = &layout.files[file_idx];
        if file.slice_count == 0 {
            // Zero-length file has no slices.
            continue;
        }
        let base = file.first_slice;
        let file_len = file.length;
        let slice_count = file.slice_count;
        let span_idx_for = |local: usize| base + local;

        let mark_whole = |local: usize, map: &mut BTreeMap<usize, Vec<(u64, u64)>>| {
            let global = span_idx_for(local);
            let width = layout.spans[global].width();
            if width > 0 {
                map.entry(global).or_default().push((0, width));
            }
        };

        if file_dmg.missing {
            for local in 0..slice_count {
                mark_whole(local, &mut per_slice);
            }
            continue;
        }

        for &local in &file_dmg.slices {
            if (local as usize) < slice_count {
                mark_whole(local as usize, &mut per_slice);
            }
        }

        for range in &file_dmg.ranges {
            let end = range.end.min(file_len);
            let mut pos = range.start;
            while pos < end {
                let local = (pos / slice_size) as usize;
                let global = span_idx_for(local);
                let span = layout.spans[global];
                let to = end.min(span.start + span.len);
                let from_col = (pos - span.start) & !1;
                let to_col = (to - span.start).next_multiple_of(2);
                if from_col < to_col {
                    per_slice
                        .entry(global)
                        .or_default()
                        .push((from_col, to_col));
                }
                pos = span.start + slice_size;
            }
        }
    }

    Ok(per_slice
        .into_iter()
        .map(|(global, mut intervals)| {
            intervals.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
            for (a, b) in intervals {
                match merged.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => merged.push((a, b)),
                }
            }
            DamagedSlice {
                global,
                cols: merged,
            }
        })
        .collect())
}

#[derive(Debug, Clone)]
struct Segment {
    from: u64,
    to: u64,
    erased: Vec<usize>,
}

fn segment_columns(damaged: &[DamagedSlice]) -> Vec<Segment> {
    let mut events: Vec<(u64, bool, usize)> = Vec::new();
    for d in damaged {
        for &(a, b) in &d.cols {
            events.push((a, true, d.global));
            events.push((b, false, d.global));
        }
    }
    events.sort_unstable();

    let mut active: BTreeSet<usize> = BTreeSet::new();
    let mut segments: Vec<Segment> = Vec::new();
    let mut i = 0usize;

    while i < events.len() {
        let col = events[i].0;
        while i < events.len() && events[i].0 == col {
            let (_, is_start, global) = events[i];
            if is_start {
                active.insert(global);
            } else {
                active.remove(&global);
            }
            i += 1;
        }
        if active.is_empty() || i == events.len() {
            continue;
        }
        let next = events[i].0;
        if col == next {
            continue;
        }
        let erased: Vec<usize> = active.iter().copied().collect();
        match segments.last_mut() {
            Some(last) if last.to == col && last.erased == erased => last.to = next,
            _ => segments.push(Segment {
                from: col,
                to: next,
                erased,
            }),
        }
    }

    segments
}

struct Analysis {
    layout: Layout,
    damaged: Vec<DamagedSlice>,
    segments: Vec<Segment>,
    need: ColumnRepairNeed,
}

fn analyse(set: &RecoverySetInfo, damage: &DamageMap) -> Result<Analysis> {
    let layout = build_layout(set)?;
    let damaged = resolve_damage(&layout, damage)?;
    let segments = segment_columns(&damaged);
    let need = ColumnRepairNeed {
        recovery_blocks: segments.iter().map(|s| s.erased.len()).max().unwrap_or(0) as u32,
        damaged_slices: damaged.len() as u32,
        rebuilt_bytes: segments
            .iter()
            .map(|s| (s.to - s.from) * s.erased.len() as u64)
            .sum(),
    };
    Ok(Analysis {
        layout,
        damaged,
        segments,
        need,
    })
}

/// Compute minimum recovery blocks and byte volume required for `damage` from
/// set layout alone, without reading any recovery block payloads.
pub fn column_repair_need(set: &RecoverySetInfo, damage: &DamageMap) -> Result<ColumnRepairNeed> {
    Ok(analyse(set, damage)?.need)
}

#[inline]
fn gf_pow_u32(base: u16, exponent: u32) -> Galois16 {
    Galois16::new(base).pow((exponent % 65_535) as u16)
}

fn decode_matrix(columns: &[u16], exponents: &[u32]) -> Vec<Galois16> {
    let k = columns.len();
    let mut mat = Vec::with_capacity(k * k);
    for &exp in exponents {
        for &col in columns {
            mat.push(gf_pow_u32(col, exp));
        }
    }
    mat
}

fn invert_gf_matrix(matrix: &[Galois16], k: usize) -> Option<Vec<u16>> {
    if k == 0 || matrix.len() != k * k {
        return None;
    }
    let stride = k * 2;
    let mut aug = vec![Galois16::ZERO; k * stride];
    for r in 0..k {
        aug[r * stride..r * stride + k].copy_from_slice(&matrix[r * k..(r + 1) * k]);
        aug[r * stride + k + r] = Galois16::ONE;
    }

    for col in 0..k {
        let pivot_row = (col..k).find(|&r| !aug[r * stride + col].is_zero())?;
        if pivot_row != col {
            for c in 0..stride {
                aug.swap(col * stride + c, pivot_row * stride + c);
            }
        }
        let pivot = aug[col * stride + col];
        let pivot_inv = Galois16::ONE.checked_div(pivot)?;
        for c in col..stride {
            aug[col * stride + c] *= pivot_inv;
        }
        for row in 0..k {
            if row == col {
                continue;
            }
            let factor = aug[row * stride + col];
            if factor.is_zero() {
                continue;
            }
            for c in col..stride {
                let rhs = aug[col * stride + c];
                aug[row * stride + c] += factor * rhs;
            }
        }
    }

    let mut inv = Vec::with_capacity(k * k);
    for r in 0..k {
        for c in 0..k {
            inv.push(aug[r * stride + k + c].value());
        }
    }
    Some(inv)
}

/// Greedily pick the earliest `k = columns.len()` linearly independent recovery
/// exponents from `candidates`.
fn select_independent_rows(columns: &[u16], candidates: &[u32]) -> Vec<u32> {
    let k = columns.len();
    let mut basis: Vec<(usize, Vec<Galois16>)> = Vec::with_capacity(k);
    let mut chosen = Vec::with_capacity(k);

    for &exp in candidates {
        if chosen.len() == k {
            break;
        }
        let mut row: Vec<Galois16> = columns.iter().map(|&c| gf_pow_u32(c, exp)).collect();
        for (pivot, b_row) in &basis {
            let factor = row[*pivot];
            if !factor.is_zero() {
                for (val, &b_val) in row.iter_mut().zip(b_row.iter()) {
                    *val += factor * b_val;
                }
            }
        }
        let Some(pivot) = row.iter().position(|v| !v.is_zero()) else {
            continue;
        };
        let Some(scale) = Galois16::ONE.checked_div(row[pivot]) else {
            continue;
        };
        for val in &mut row {
            *val *= scale;
        }
        basis.push((pivot, row));
        chosen.push(exp);
    }

    chosen
}

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Class {
    erased: Vec<usize>,
    rows: Vec<u32>,
    slots: Vec<usize>,
    inverse: Vec<u16>,
}

#[derive(Debug, Clone, Copy)]
struct Unit {
    class: usize,
    from: u64,
    to: u64,
    /// Offset of `[from, to)` inside a packed source buffer covering `reads`.
    pack_offset: usize,
}

impl Unit {
    fn len(&self) -> usize {
        (self.to - self.from) as usize
    }
}

#[derive(Debug, Clone, Copy)]
struct Run {
    lo: u64,
    hi: u64,
    offset: usize,
}

/// A planned column repair ready to execute via [`execute_column_repair`].
#[derive(Debug, Clone)]
pub struct ColumnRepairPlan {
    recovery_set_id: RecoverySetId,
    layout: Layout,
    damaged: Vec<DamagedSlice>,
    classes: Vec<Class>,
    units: Vec<Unit>,
    rows_used: Vec<u32>,
    runs: Vec<Vec<Run>>,
    /// Per `(unit_idx, row_in_class)`: byte offset in `syndromes[slot]`.
    unit_syndrome_offsets: Vec<Vec<usize>>,
    /// Merged read windows across all units (coalescing gaps < `READ_GAP`).
    reads: Vec<(u64, u64)>,
    /// Starting byte offset of each read window inside a packed source buffer.
    read_pack_offsets: Vec<usize>,
    /// Total byte length of one packed source buffer.
    packed_read_bytes: usize,
    /// Global indices of non-wholly-damaged source slices.
    inputs: Vec<usize>,
    /// Count of valid recovery blocks available in the set when planned.
    available_recovery_blocks: usize,
    /// Whether standard whole-slice repair over all damaged slices has a full-rank
    /// recovery matrix among `available_recovery_blocks`.
    standard_repair_solvable: bool,
    need: ColumnRepairNeed,
    singular_retries: u32,
    syndrome_bytes: u64,
    column_groups: usize,
}

impl ColumnRepairPlan {
    /// Minimum recovery blocks, damaged slice count, and rebuilt bytes for this plan.
    pub fn need(&self) -> ColumnRepairNeed {
        self.need
    }

    /// Return `true` when there is no damage to repair (execution is a no-op).
    pub fn is_empty(&self) -> bool {
        self.damaged.is_empty()
    }

    /// Recovery block exponents that will be read, in ascending order.
    pub fn recovery_exponents(&self) -> &[u32] {
        &self.rows_used
    }

    /// Damaged slices in global slice order as `(FileId, LocalSliceIndex)`.
    pub fn damaged_slices(&self) -> Vec<(FileId, LocalSliceIndex)> {
        self.damaged
            .iter()
            .map(|d| {
                let span = self.layout.spans[d.global];
                (
                    self.layout.files[span.file_idx].id,
                    LocalSliceIndex::new(span.local as usize),
                )
            })
            .collect()
    }

    /// Number of contiguous column segments with distinct erased-slice sets.
    pub fn column_groups(&self) -> usize {
        self.column_groups
    }

    /// Number of column classes whose lowest-exponent recovery choice was
    /// singular and required selecting an alternate invertible exponent set.
    pub fn singular_retries(&self) -> u32 {
        self.singular_retries
    }

    /// Normalized, word-aligned, coalesced damaged byte ranges in `file_id`,
    /// clipped to the file's described length.
    pub fn normalized_ranges(&self, file_id: FileId) -> Vec<Range<u64>> {
        let mut ranges: Vec<Range<u64>> = Vec::new();
        for d in &self.damaged {
            let span = self.layout.spans[d.global];
            if self.layout.files[span.file_idx].id != file_id {
                continue;
            }
            for &(a, b) in &d.cols {
                let start = span.start + a;
                let end = span.start + b.min(span.len);
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some(last) if start <= last.end => last.end = last.end.max(end),
                    _ => ranges.push(start..end),
                }
            }
        }
        ranges
    }

    fn matrix_bytes(&self) -> u64 {
        self.classes.iter().fold(0u64, |acc, c| {
            acc.saturating_add(
                (c.inverse.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64),
            )
        })
    }

    fn base_values_bytes(&self) -> u64 {
        (self.layout.spans.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64)
    }

    fn min_phase_memory_with_retain(&self, retain_bytes: u64) -> u64 {
        if self.is_empty() {
            return 0;
        }
        let matrix_bytes = self.matrix_bytes();
        let base_bytes = self.base_values_bytes();
        let batch_bytes = self.packed_read_bytes as u64;
        let check_bytes = self.layout.slice_size;
        let write_buf_min = self
            .layout
            .slice_size
            .min(self.need.rebuilt_bytes)
            .clamp(1, WRITE_PIECE);

        // Minimum memory per phase when using zero-heap direct SIMD/scalar fallback:
        // - Accumulation: syndromes + 1 packed batch + inverse matrices + base values + retained
        // - Solve: syndromes + rebuilt + inverse matrices + retained
        // - Verification: rebuilt + 1 slice check buffer + inverse matrices + retained
        // - Write: rebuilt + 1 write buffer + inverse matrices
        let accum_min = self
            .syndrome_bytes
            .saturating_add(batch_bytes)
            .saturating_add(matrix_bytes)
            .saturating_add(base_bytes)
            .saturating_add(retain_bytes);
        let solve_min = self
            .syndrome_bytes
            .saturating_add(self.need.rebuilt_bytes)
            .saturating_add(matrix_bytes)
            .saturating_add(retain_bytes);
        let verify_min = self
            .need
            .rebuilt_bytes
            .saturating_add(check_bytes)
            .saturating_add(matrix_bytes)
            .saturating_add(retain_bytes);
        let write_min = self
            .need
            .rebuilt_bytes
            .saturating_add(write_buf_min)
            .saturating_add(matrix_bytes);

        accum_min.max(solve_min).max(verify_min).max(write_min)
    }

    /// Minimum working memory (in bytes) required to execute this plan.
    pub fn memory_bytes(&self) -> u64 {
        self.min_phase_memory_with_retain(0)
    }

    /// Estimate CPU + read-call cost for column repair vs standard whole-slice repair.
    pub fn cost_estimate(&self, memory_limit: Option<usize>) -> RepairCostEstimate {
        if self.is_empty() {
            return RepairCostEstimate {
                column_cost: Some(0),
                column_reads: Some(0),
                standard_cost: None,
                standard_reads: None,
                prefer_standard_repair: false,
            };
        }

        let limit = memory_limit.unwrap_or(DEFAULT_COLUMN_MEMORY_LIMIT) as u64;
        let min_mem = self.memory_bytes();

        let (column_cost, column_reads) = if min_mem > limit {
            (None, None)
        } else {
            let accum_folds = self.runs.iter().flatten().map(|r| r.hi - r.lo).sum::<u64>()
                * self.inputs.len() as u64;
            let solve_folds: u64 = self
                .units
                .iter()
                .map(|u| {
                    let k = self.classes[u.class].rows.len() as u64;
                    k * k * (u.to - u.from)
                })
                .sum();
            let base_reads = self.inputs.len() as u64 * self.reads.len() as u64;
            let partial_count = self
                .damaged
                .iter()
                .filter(|d| !d.whole(&self.layout.spans[d.global]))
                .count() as u64;
            let retain_bytes = partial_count.saturating_mul(self.layout.slice_size);
            let extra_rereads =
                if partial_count == 0 || self.min_phase_memory_with_retain(retain_bytes) <= limit {
                    0
                } else {
                    partial_count
                };
            let reads = base_reads + extra_rereads;
            let cost = accum_folds + solve_folds + reads * READ_CALL_PENALTY;
            (Some(cost), Some(reads))
        };

        let damaged_count = self.need.damaged_slices as u64;
        let (standard_cost, standard_reads) = if self.standard_repair_solvable
            && (damaged_count as usize) <= self.available_recovery_blocks
        {
            let total_slices = self.layout.spans.len() as u64;
            let present = total_slices - damaged_count;
            let slice = self.layout.slice_size;
            let folds = (damaged_count * present + damaged_count * damaged_count) * slice;
            let reads = present;
            (Some(folds + reads * READ_CALL_PENALTY), Some(reads))
        } else {
            (None, None)
        };

        let prefer_standard_repair = match (column_cost, standard_cost) {
            (Some(col), Some(std)) => std <= col,
            (None, Some(_)) => true,
            _ => false,
        };

        RepairCostEstimate {
            column_cost,
            column_reads,
            standard_cost,
            standard_reads,
            prefer_standard_repair,
        }
    }
}

fn merge_windows(mut windows: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    windows.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(windows.len());
    for (lo, hi) in windows {
        match merged.last_mut() {
            Some(last) if lo <= last.1.saturating_add(gap) => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    merged
}

/// Build a [`ColumnRepairPlan`] for `damage` against `set` within `memory_limit`.
pub fn plan_column_repair(
    set: &RecoverySetInfo,
    damage: &DamageMap,
    memory_limit: Option<usize>,
) -> Result<ColumnRepairPlan> {
    if memory_limit == Some(0) {
        return Err(RepairError::ContextCreation(
            "memory limit must be greater than 0".to_string(),
        ));
    }

    let Analysis {
        layout,
        damaged,
        segments,
        need,
    } = analyse(set, damage)?;

    let recovery_by_exp: BTreeMap<u32, &RecoverySliceMetadata> = set
        .recovery_slices_metadata
        .iter()
        .filter(|m| m.data_size() as u64 >= layout.slice_size)
        .map(|m| (m.exponent, m))
        .collect();

    if damaged.is_empty() {
        return Ok(ColumnRepairPlan {
            recovery_set_id: set.set_id,
            layout,
            damaged,
            classes: Vec::new(),
            units: Vec::new(),
            rows_used: Vec::new(),
            runs: Vec::new(),
            unit_syndrome_offsets: Vec::new(),
            reads: Vec::new(),
            read_pack_offsets: Vec::new(),
            packed_read_bytes: 0,
            inputs: Vec::new(),
            available_recovery_blocks: recovery_by_exp.len(),
            need,
            singular_retries: 0,
            syndrome_bytes: 0,
            column_groups: 0,
            standard_repair_solvable: false,
        });
    }

    let needed = need.recovery_blocks as usize;
    let available_exps: Vec<u32> = recovery_by_exp.keys().copied().collect();
    if available_exps.len() < needed {
        return Err(RepairError::InsufficientRecovery {
            missing: needed,
            available: available_exps.len(),
        });
    }

    let overflow_err = || {
        RepairError::ContextCreation(
            "column repair plan size overflows addressable memory".to_string(),
        )
    };

    // Group segments sharing identical erased-slice sets into classes.
    let mut class_of: HashMap<Vec<usize>, usize> = HashMap::default();
    let mut erased_sets: Vec<Vec<usize>> = Vec::new();
    let mut segment_class = Vec::with_capacity(segments.len());
    for seg in &segments {
        let next = erased_sets.len();
        let class_idx = *class_of.entry(seg.erased.clone()).or_insert(next);
        if class_idx == next {
            erased_sets.push(seg.erased.clone());
        }
        segment_class.push(class_idx);
    }

    // Split segments into work units <= UNIT_BYTES and build coalesced read
    // windows before allocating any dense GF(2^16) matrices.
    let mut raw_units: Vec<(usize, u64, u64)> = Vec::new();
    for (seg, &class_idx) in segments.iter().zip(&segment_class) {
        let mut from = seg.from;
        while from < seg.to {
            let to = seg.to.min(from + UNIT_BYTES);
            raw_units.push((class_idx, from, to));
            from = to;
        }
    }

    let reads = merge_windows(
        raw_units.iter().map(|&(_, from, to)| (from, to)).collect(),
        READ_GAP,
    );
    let mut read_pack_offsets = Vec::with_capacity(reads.len());
    let mut packed_read_bytes_u64 = 0u64;
    for &(lo, hi) in &reads {
        let pack_off = usize::try_from(packed_read_bytes_u64).map_err(|_| overflow_err())?;
        read_pack_offsets.push(pack_off);
        packed_read_bytes_u64 = packed_read_bytes_u64
            .checked_add(hi - lo)
            .ok_or_else(overflow_err)?;
    }
    let packed_read_bytes = usize::try_from(packed_read_bytes_u64).map_err(|_| overflow_err())?;

    let basis_entry_bytes = std::mem::size_of::<(usize, Vec<Galois16>)>() as u64;
    let base_values_bytes = (layout.spans.len() as u64)
        .checked_mul(2)
        .ok_or_else(overflow_err)?;
    let mut matrix_bytes = 0u64;
    let mut per_class_scratch: Vec<u64> = Vec::with_capacity(erased_sets.len());
    let mut max_class_scratch = 0u64;
    for erased in &erased_sets {
        let k = erased.len() as u64;
        let k_sq = k.checked_mul(k).ok_or_else(overflow_err)?;
        let inv_bytes = k_sq.checked_mul(2).ok_or_else(overflow_err)?;
        matrix_bytes = matrix_bytes
            .checked_add(inv_bytes)
            .ok_or_else(overflow_err)?;
        let mat_and_aug = k_sq.checked_mul(6).ok_or_else(overflow_err)?;
        let meta = k
            .checked_mul(basis_entry_bytes.saturating_add(16))
            .ok_or_else(overflow_err)?;
        let scratch = mat_and_aug.checked_add(meta).ok_or_else(overflow_err)?;
        max_class_scratch = max_class_scratch.max(scratch);
        per_class_scratch.push(scratch);
    }

    let min_exec_mem = need
        .rebuilt_bytes
        .checked_add(matrix_bytes)
        .and_then(|base| {
            let phase1 = base.checked_add(packed_read_bytes_u64)?;
            let phase2 = base.checked_add(need.rebuilt_bytes)?;
            Some(phase1.max(phase2))
        })
        .ok_or_else(overflow_err)?;
    let min_plan_peak = base_values_bytes
        .checked_add(matrix_bytes)
        .and_then(|base| base.checked_add(max_class_scratch))
        .ok_or_else(overflow_err)?;

    if let Some(limit) = memory_limit {
        let required = min_exec_mem.max(min_plan_peak);
        if required > limit as u64 {
            return Err(RepairError::ContextCreation(format!(
                "column repair needs at least {required} bytes of working memory, exceeding memory limit {limit} bytes"
            )));
        }
    }

    let budget_limit = memory_limit.unwrap_or(DEFAULT_COLUMN_MEMORY_LIMIT) as u64;
    let inv_budget = budget_limit
        .saturating_sub(base_values_bytes.saturating_add(matrix_bytes))
        .max(max_class_scratch);

    let base_values = RecoveryBlockEncoder::new(0, layout.spans.len())
        .base_values()
        .to_vec();

    let mut solved: Vec<Option<(Vec<u32>, Vec<u16>)>> = Vec::with_capacity(erased_sets.len());
    let mut start = 0usize;
    while start < erased_sets.len() {
        let mut end = start + 1;
        let mut chunk_scratch = per_class_scratch[start];
        while end < erased_sets.len() {
            let next_scratch = chunk_scratch.saturating_add(per_class_scratch[end]);
            if next_scratch > inv_budget {
                break;
            }
            chunk_scratch = next_scratch;
            end += 1;
        }
        if end - start == 1 {
            let erased = &erased_sets[start];
            let k = erased.len();
            let rows = available_exps[..k].to_vec();
            let cols: Vec<u16> = erased.iter().map(|&g| base_values[g]).collect();
            let mat = decode_matrix(&cols, &rows);
            solved.push(invert_gf_matrix(&mat, k).map(|inv| (rows, inv)));
        } else {
            let chunk_solved: Vec<Option<(Vec<u32>, Vec<u16>)>> = erased_sets[start..end]
                .par_iter()
                .map(|erased| {
                    let k = erased.len();
                    let rows = available_exps[..k].to_vec();
                    let cols: Vec<u16> = erased.iter().map(|&g| base_values[g]).collect();
                    let mat = decode_matrix(&cols, &rows);
                    invert_gf_matrix(&mat, k).map(|inv| (rows, inv))
                })
                .collect();
            solved.extend(chunk_solved);
        }
        start = end;
    }

    let whole_count = damaged.len();
    let standard_repair_solvable = if whole_count == 0 || whole_count > available_exps.len() {
        false
    } else {
        let std_basis_bytes = (whole_count as u64)
            .checked_mul(whole_count as u64)
            .and_then(|v| v.checked_mul(std::mem::size_of::<Galois16>() as u64))
            .and_then(|v| {
                let headers = (whole_count as u64).checked_mul(basis_entry_bytes)?;
                let meta = (whole_count as u64).checked_mul(8)?;
                v.checked_add(headers)?.checked_add(meta)
            });
        let within_budget = match std_basis_bytes {
            Some(bytes) => {
                base_values_bytes
                    .saturating_add(matrix_bytes)
                    .saturating_add(bytes)
                    <= budget_limit
            }
            None => false,
        };
        if within_budget {
            let std_cols: Vec<u16> = damaged.iter().map(|d| base_values[d.global]).collect();
            select_independent_rows(&std_cols, &available_exps).len() == whole_count
        } else {
            false
        }
    };

    let mut singular_retries = 0u32;
    let mut chosen: Vec<(Vec<u32>, Vec<u16>)> = Vec::with_capacity(solved.len());
    for (class_idx, sol) in solved.into_iter().enumerate() {
        if let Some(sol) = sol {
            chosen.push(sol);
            continue;
        }
        singular_retries += 1;
        let erased = &erased_sets[class_idx];
        let cols: Vec<u16> = erased.iter().map(|&g| base_values[g]).collect();
        let rows = select_independent_rows(&cols, &available_exps);
        if rows.len() < erased.len() {
            let seg = segments
                .iter()
                .zip(&segment_class)
                .find(|(_, &c)| c == class_idx)
                .map(|(s, _)| s)
                .expect("every class comes from a segment");
            return Err(RepairError::ReconstructionFailed(format!(
                "columns {}..{} erase {} slices and no invertible subset exists among {} recovery blocks",
                seg.from,
                seg.to,
                erased.len(),
                available_exps.len()
            )));
        }
        let mat = decode_matrix(&cols, &rows);
        let inv = invert_gf_matrix(&mat, erased.len()).ok_or_else(|| {
            RepairError::ReconstructionFailed("selected recovery matrix is singular".to_string())
        })?;
        chosen.push((rows, inv));
    }

    let rows_used: Vec<u32> = chosen
        .iter()
        .flat_map(|(rows, _)| rows.iter().copied())
        .collect::<BTreeSet<u32>>()
        .into_iter()
        .collect();

    let classes: Vec<Class> = erased_sets
        .into_iter()
        .zip(chosen)
        .map(|(erased, (rows, inverse))| {
            let slots = rows
                .iter()
                .map(|r| rows_used.binary_search(r).expect("row in rows_used"))
                .collect();
            Class {
                erased,
                rows,
                slots,
                inverse,
            }
        })
        .collect();

    // Build contiguous per-row syndrome runs.
    let mut slot_windows: Vec<Vec<(u64, u64)>> = vec![Vec::new(); rows_used.len()];
    for &(class_idx, from, to) in &raw_units {
        for &slot in &classes[class_idx].slots {
            slot_windows[slot].push((from, to));
        }
    }

    let mut syndrome_bytes = 0u64;
    let mut runs = Vec::with_capacity(rows_used.len());
    for windows in slot_windows {
        let mut offset = 0usize;
        let mut row_runs = Vec::new();
        for (lo, hi) in merge_windows(windows, 0) {
            row_runs.push(Run { lo, hi, offset });
            offset += (hi - lo) as usize;
        }
        syndrome_bytes += offset as u64;
        runs.push(row_runs);
    }

    let mut units = Vec::with_capacity(raw_units.len());
    let mut unit_syndrome_offsets = Vec::with_capacity(raw_units.len());
    for (class_idx, from, to) in raw_units {
        let win_idx = reads.partition_point(|&(_, hi)| hi <= from);
        let (r_lo, r_hi) = reads[win_idx];
        debug_assert!(r_lo <= from && to <= r_hi);
        let pack_offset = read_pack_offsets[win_idx] + (from - r_lo) as usize;

        let syn_offs = classes[class_idx]
            .slots
            .iter()
            .map(|&slot| {
                let row_runs = &runs[slot];
                let run_idx = row_runs.partition_point(|r| r.hi <= from);
                let run = &row_runs[run_idx];
                debug_assert!(run.lo <= from && to <= run.hi);
                run.offset + (from - run.lo) as usize
            })
            .collect();

        units.push(Unit {
            class: class_idx,
            from,
            to,
            pack_offset,
        });
        unit_syndrome_offsets.push(syn_offs);
    }

    let whole: HashSet<usize> = damaged
        .iter()
        .filter(|d| d.whole(&layout.spans[d.global]))
        .map(|d| d.global)
        .collect();
    let inputs: Vec<usize> = (0..layout.spans.len())
        .filter(|g| !whole.contains(g))
        .collect();

    let plan = ColumnRepairPlan {
        recovery_set_id: set.set_id,
        layout,
        damaged,
        classes,
        units,
        rows_used,
        runs,
        unit_syndrome_offsets,
        reads,
        read_pack_offsets,
        packed_read_bytes,
        inputs,
        available_recovery_blocks: available_exps.len(),
        need,
        singular_retries,
        syndrome_bytes,
        column_groups: segments.len(),
        standard_repair_solvable,
    };

    if let Some(limit) = memory_limit {
        let required = plan.memory_bytes();
        if required > limit as u64 {
            return Err(RepairError::ContextCreation(format!(
                "column repair needs at least {required} bytes of working memory, exceeding memory limit {limit} bytes"
            )));
        }
    }

    Ok(plan)
}

// ---------------------------------------------------------------------------
// GF(2^16) SIMD engines & batch accumulation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum SimdBackend {
    #[cfg(target_arch = "x86_64")]
    GfniAvx512,
    #[cfg(target_arch = "x86_64")]
    Shuffle2xAvx2,
    BitSliced(BitSliceIsa),
}

impl SimdBackend {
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

    fn batch_capacity(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 => GFNI_BATCH_CAP,
            #[cfg(target_arch = "x86_64")]
            Self::Shuffle2xAvx2 => SHUFFLE2X_BATCH_CAP,
            Self::BitSliced(_) => BATCH_CAP,
        }
    }
}

enum TiledBatchScratch {
    #[cfg(target_arch = "x86_64")]
    GfniAvx512(Vec<GfniTable>),
    #[cfg(target_arch = "x86_64")]
    Shuffle2xAvx2(Vec<Shuffle2xTable>),
    BitSliced(Vec<BatchXorSchedule>),
}

impl TiledBatchScratch {
    fn new(backend: SimdBackend, output_count: usize) -> Self {
        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::GfniAvx512 => {
                Self::GfniAvx512(vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP])
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Shuffle2xAvx2 => Self::Shuffle2xAvx2(vec![
                Shuffle2xTable::zeroed();
                output_count
                    * SHUFFLE2X_BATCH_CAP
            ]),
            SimdBackend::BitSliced(_) => {
                Self::BitSliced(vec![BatchXorSchedule::default(); output_count])
            }
        }
    }

    fn byte_size(backend: SimdBackend, output_count: usize) -> u64 {
        let output_count = output_count as u64;
        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::GfniAvx512 => output_count
                .saturating_mul(GFNI_BATCH_CAP as u64)
                .saturating_mul(std::mem::size_of::<GfniTable>() as u64),
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Shuffle2xAvx2 => output_count
                .saturating_mul(SHUFFLE2X_BATCH_CAP as u64)
                .saturating_mul(std::mem::size_of::<Shuffle2xTable>() as u64),
            SimdBackend::BitSliced(_) => {
                output_count.saturating_mul(std::mem::size_of::<BatchXorSchedule>() as u64)
            }
        }
    }
}

enum TiledOutputAccumulator {
    #[cfg(target_arch = "x86_64")]
    GfniAvx512 {
        output_count: usize,
        chunk_len: usize,
        output_tiles: Vec<u8>,
    },
    #[cfg(target_arch = "x86_64")]
    Shuffle2xAvx2 {
        output_count: usize,
        chunk_len: usize,
        output_tiles: Vec<u8>,
    },
    BitSliced {
        isa: BitSliceIsa,
        output_count: usize,
        chunk_len: usize,
        plane_words: usize,
        output_tiles: Vec<u64>,
    },
}

impl TiledOutputAccumulator {
    fn tile_bytes(backend: SimdBackend, output_count: usize, chunk_len: usize) -> u64 {
        let output_count = output_count as u64;
        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::GfniAvx512 => {
                output_count.saturating_mul(gfni_padded_bytes(chunk_len) as u64)
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Shuffle2xAvx2 => {
                output_count.saturating_mul(shuffle2x_padded_bytes(chunk_len) as u64)
            }
            SimdBackend::BitSliced(_) => output_count
                .saturating_mul(total_words_for_bytes(chunk_len) as u64)
                .saturating_mul(std::mem::size_of::<u64>() as u64),
        }
    }

    fn new(backend: SimdBackend, output_count: usize, chunk_len: usize) -> Self {
        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::GfniAvx512 => {
                let padded = gfni_padded_bytes(chunk_len);
                Self::GfniAvx512 {
                    output_count,
                    chunk_len,
                    output_tiles: vec![0u8; output_count * padded],
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Shuffle2xAvx2 => {
                let padded = shuffle2x_padded_bytes(chunk_len);
                Self::Shuffle2xAvx2 {
                    output_count,
                    chunk_len,
                    output_tiles: vec![0u8; output_count * padded],
                }
            }
            SimdBackend::BitSliced(isa) => {
                let plane_words = plane_words_for_bytes(chunk_len);
                let words = output_count * total_words_for_bytes(chunk_len);
                Self::BitSliced {
                    isa,
                    output_count,
                    chunk_len,
                    plane_words,
                    output_tiles: vec![0u64; words],
                }
            }
        }
    }

    fn flush_batch(
        &mut self,
        scratch: &mut TiledBatchScratch,
        coeffs: &[u16],
        source_count: usize,
        source_indices: &[usize],
        direct_slots: &[&[u8]],
    ) {
        if source_indices.is_empty() || self.output_count() == 0 || self.chunk_len() == 0 {
            return;
        }
        match (self, scratch) {
            #[cfg(target_arch = "x86_64")]
            (
                Self::GfniAvx512 {
                    output_count,
                    chunk_len,
                    output_tiles,
                },
                TiledBatchScratch::GfniAvx512(batch_tables),
            ) => unsafe {
                let need = *output_count * GFNI_BATCH_CAP;
                flush_gfni_tile_slots(
                    &mut batch_tables[..need],
                    coeffs,
                    source_count,
                    *output_count,
                    source_indices,
                    *chunk_len,
                    output_tiles,
                    Some(direct_slots),
                    &[],
                );
            },
            #[cfg(target_arch = "x86_64")]
            (
                Self::Shuffle2xAvx2 {
                    output_count,
                    chunk_len,
                    output_tiles,
                },
                TiledBatchScratch::Shuffle2xAvx2(batch_tables),
            ) => unsafe {
                let need = *output_count * SHUFFLE2X_BATCH_CAP;
                flush_shuffle2x_tile_slots(
                    &mut batch_tables[..need],
                    coeffs,
                    source_count,
                    *output_count,
                    source_indices,
                    *chunk_len,
                    output_tiles,
                    Some(direct_slots),
                    &[],
                );
            },
            (
                Self::BitSliced {
                    isa,
                    output_count,
                    chunk_len,
                    plane_words,
                    output_tiles,
                },
                TiledBatchScratch::BitSliced(schedules),
            ) => {
                flush_bitsliced_tile_slots(
                    *isa,
                    &mut schedules[..*output_count],
                    coeffs,
                    source_count,
                    *output_count,
                    source_indices,
                    *chunk_len,
                    *plane_words,
                    output_tiles,
                    Some(direct_slots),
                    &[],
                );
            }
            _ => unreachable!("tiled batch scratch backend must match accumulator backend"),
        }
    }

    fn finish_output_into(&self, output_idx: usize, dst: &mut [u8]) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 {
                output_count,
                chunk_len,
                output_tiles,
                ..
            } => {
                debug_assert!(dst.len() >= *chunk_len);
                unsafe {
                    finish_gfni_output_tiles_avx512(
                        output_tiles,
                        *output_count,
                        *chunk_len,
                        output_idx,
                        &mut dst[..*chunk_len],
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Shuffle2xAvx2 {
                output_count,
                chunk_len,
                output_tiles,
                ..
            } => {
                debug_assert!(dst.len() >= *chunk_len);
                let padded = shuffle2x_padded_bytes(*chunk_len);
                let full_tiles = padded / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded % SHUFFLE2X_TILE_BYTES;
                let full_stride = *output_count * SHUFFLE2X_TILE_BYTES;
                for tile_idx in 0..full_tiles {
                    let src_start = tile_idx * full_stride + output_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
                    let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(*chunk_len);
                    unsafe {
                        finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + SHUFFLE2X_TILE_BYTES],
                            &mut dst[byte_start..byte_end],
                        );
                    }
                }
                if tail_bytes > 0 {
                    let src_start = full_tiles * full_stride + output_idx * tail_bytes;
                    let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                    unsafe {
                        finish_shuffle2x_avx2(
                            &output_tiles[src_start..src_start + tail_bytes],
                            &mut dst[byte_start..*chunk_len],
                        );
                    }
                }
            }
            Self::BitSliced {
                isa,
                output_count,
                chunk_len,
                plane_words,
                output_tiles,
                ..
            } => {
                debug_assert!(dst.len() >= *chunk_len);
                let total_plane_words = *plane_words;
                let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
                for tile_idx in 0..tiles {
                    let (base_out_off, _, tile_plane_words) =
                        tile_layout(total_plane_words, tile_idx);
                    let tile_start =
                        base_out_off * *output_count + output_idx * tile_plane_words * GF16_BITS;
                    let tile_src =
                        &output_tiles[tile_start..tile_start + tile_plane_words * GF16_BITS];
                    let byte_start = tile_idx * TILE_BYTES;
                    let byte_end =
                        (byte_start + tile_plane_words * BITSLICE_UNIT_BYTES).min(*chunk_len);
                    finish_tile_bitsliced(
                        tile_src,
                        &mut dst[byte_start..byte_end],
                        tile_plane_words,
                        *isa,
                    );
                }
            }
        }
    }

    fn output_count(&self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 { output_count, .. } | Self::Shuffle2xAvx2 { output_count, .. } => {
                *output_count
            }
            Self::BitSliced { output_count, .. } => *output_count,
        }
    }

    fn chunk_len(&self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::GfniAvx512 { chunk_len, .. } | Self::Shuffle2xAvx2 { chunk_len, .. } => {
                *chunk_len
            }
            Self::BitSliced { chunk_len, .. } => *chunk_len,
        }
    }
}

/// Accumulate `output ^= coeff * input` using `par2rs` SIMD/scalar kernels.
#[inline]
fn gf16_mul_add_direct(input: &[u8], output: &mut [u8], coeff: u16) {
    if coeff == 0 || input.is_empty() || output.is_empty() {
        return;
    }
    if coeff == 1 {
        process_slice_xor(input, output);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if input.len().min(output.len()) >= 32
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("ssse3")
        {
            unsafe {
                process_slice_multiply_add_coeff_avx2(input, output, coeff);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if input.len().min(output.len()) >= 16 {
            process_slice_multiply_add_coeff_neon(input, output, coeff);
            return;
        }
    }
    if input.len().min(output.len()) >= 32 {
        let tables = build_split_mul_table(Galois16::new(coeff));
        process_slice_multiply_add(input, output, &tables);
    } else {
        process_slice_multiply_add_coeff_scalar(input, output, coeff);
    }
}

#[inline]
fn xor_in_place(dst: &mut [u8], src: &[u8]) {
    process_slice_xor(src, dst);
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// Execute a planned [`ColumnRepairPlan`].
///
/// Reconstructs only the damaged columns and verifies every rebuilt slice
/// against its IFSC MD5 + CRC32 checksum before issuing any writes through
/// `file_access`. If verification fails (for example because actual corruption
/// extends outside the reported `DamageMap` ranges), an error is returned with
/// zero destination writes performed.
///
/// Writes are applied in-place across the repaired byte ranges and are not
/// atomic or transactional as a multi-file batch: an I/O failure or process
/// interruption mid-write leaves earlier ranges committed on disk. Callers must
/// also keep destination files unmodified between `plan_column_repair` and
/// completion of `execute_column_repair`.
pub fn execute_column_repair(
    plan: &ColumnRepairPlan,
    set: &RecoverySetInfo,
    file_access: &mut dyn ColumnFileAccess,
    options: &ColumnRepairOptions,
) -> Result<ColumnRepairOutcome> {
    if options.memory_limit == Some(0) {
        return Err(RepairError::ContextCreation(
            "memory limit must be greater than 0".to_string(),
        ));
    }

    validate_plan_against_set(plan, set)?;

    if plan.is_empty() {
        return Ok(ColumnRepairOutcome {
            slices_rebuilt: 0,
            bytes_written: 0,
            writes: 0,
            source_slices_read: 0,
            damaged_slices_reread: 0,
            recovery_blocks_read: 0,
        });
    }

    if options.fail_if_standard_cheaper
        && plan
            .cost_estimate(options.memory_limit)
            .prefer_standard_repair
    {
        return Err(RepairError::ContextCreation(
            "standard full-slice repair is estimated to be cheaper than column repair".to_string(),
        ));
    }

    let limit = options.memory_limit.unwrap_or(DEFAULT_COLUMN_MEMORY_LIMIT) as u64;
    let min_mem = plan.memory_bytes();
    if min_mem > limit {
        return Err(RepairError::ContextCreation(format!(
            "column repair needs at least {min_mem} bytes of working memory, exceeding memory limit {limit} bytes"
        )));
    }

    match options.threads {
        Some(t) => {
            let t = t.max(1);
            if t == rayon::current_num_threads() {
                execute_inner(plan, set, file_access, limit)
            } else {
                match rayon::ThreadPoolBuilder::new().num_threads(t).build() {
                    Ok(pool) => pool.install(|| execute_inner(plan, set, file_access, limit)),
                    Err(_) => execute_inner(plan, set, file_access, limit),
                }
            }
        }
        None => execute_inner(plan, set, file_access, limit),
    }
}

fn validate_plan_against_set(plan: &ColumnRepairPlan, set: &RecoverySetInfo) -> Result<()> {
    if set.set_id != plan.recovery_set_id
        || set.slice_size.as_u64() != plan.layout.slice_size
        || set.files.len() != plan.layout.files.len()
        || !set
            .files
            .iter()
            .zip(&plan.layout.files)
            .all(|(a, b)| a.file_id == b.id && a.file_length.as_u64() == b.length)
    {
        return Err(RepairError::ContextCreation(
            "column repair plan does not match the provided recovery set".to_string(),
        ));
    }
    Ok(())
}

fn execute_inner(
    plan: &ColumnRepairPlan,
    set: &RecoverySetInfo,
    file_access: &mut dyn ColumnFileAccess,
    limit: u64,
) -> Result<ColumnRepairOutcome> {
    let slice_size = plan.layout.slice_size as usize;
    let backend = SimdBackend::detect();

    // 1. Pre-check IFSC availability for every damaged slice before reading/solving.
    let expected_checksums: Vec<(Md5Hash, Crc32Value)> = plan
        .damaged
        .iter()
        .map(|d| {
            let span = plan.layout.spans[d.global];
            let file_id = plan.layout.files[span.file_idx].id;
            let file_name = &plan.layout.files[span.file_idx].name;
            set.file_slice_checksums
                .get(&file_id)
                .and_then(|ifsc| ifsc.slice_checksums.get(span.local as usize))
                .copied()
                .ok_or_else(|| {
                    RepairError::ReconstructionFailed(format!(
                        "missing IFSC checksum for file '{}' slice {}",
                        file_name, span.local
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;

    // 2. Initialize syndromes with the needed column runs from each selected recovery block.
    let mut recovery_provider = RecoverySliceProvider::new(slice_size);
    let needed_exps: HashSet<u32> = plan.rows_used.iter().copied().collect();
    for meta in &set.recovery_slices_metadata {
        if needed_exps.contains(&meta.exponent) && meta.data_size() >= slice_size {
            recovery_provider.add_recovery_metadata(meta.exponent as usize, meta.clone());
        }
    }

    let mut syndromes: Vec<Vec<u8>> = plan
        .runs
        .iter()
        .map(|row_runs| {
            let total = row_runs
                .last()
                .map_or(0, |r| r.offset + (r.hi - r.lo) as usize);
            vec![0u8; total]
        })
        .collect();

    for (slot, &exponent) in plan.rows_used.iter().enumerate() {
        for run in &plan.runs[slot] {
            let len = (run.hi - run.lo) as usize;
            let dst = &mut syndromes[slot][run.offset..run.offset + len];
            let read = recovery_provider
                .read_recovery_chunk_into(exponent as usize, run.lo as usize, dst)
                .map_err(|e| {
                    RepairError::ReconstructionFailed(format!(
                        "failed to read recovery block {exponent}: {e}"
                    ))
                })?;
            if read < len {
                return Err(RepairError::ReconstructionFailed(format!(
                    "recovery block {exponent} truncated (expected {len} bytes at offset {}, got {read})",
                    run.lo
                )));
            }
        }
    }
    drop(recovery_provider);

    // 3. Account for Phase 1 (accumulation) memory within `limit`, falling back
    // to zero-heap direct kernels if tiled accumulators or scratch exceed `limit`.
    let partial_map: HashMap<usize, usize> = plan
        .damaged
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.whole(&plan.layout.spans[d.global]))
        .map(|(idx, d)| (d.global, idx))
        .collect();

    let retain_bytes = (partial_map.len() as u64).saturating_mul(slice_size as u64);
    let retain_partial =
        !partial_map.is_empty() && plan.min_phase_memory_with_retain(retain_bytes) <= limit;
    let retained_budget = if retain_partial { retain_bytes } else { 0 };

    let matrix_bytes: u64 = plan
        .classes
        .iter()
        .map(|c| (c.inverse.len() * std::mem::size_of::<u16>()) as u64)
        .sum();
    let max_k = plan
        .classes
        .iter()
        .map(|c| c.slots.len())
        .max()
        .unwrap_or(0);
    let max_tiled_unit_len = plan
        .units
        .iter()
        .map(Unit::len)
        .filter(|&len| len >= TILED_SIMD_MIN_BYTES)
        .max()
        .unwrap_or(0);
    let tiled_tiles_bytes: u64 = plan
        .units
        .iter()
        .filter(|u| u.len() >= TILED_SIMD_MIN_BYTES)
        .map(|u| {
            TiledOutputAccumulator::tile_bytes(backend, plan.classes[u.class].slots.len(), u.len())
        })
        .fold(0u64, u64::saturating_add);
    let one_accum_scratch = TiledBatchScratch::byte_size(backend, max_k);

    let packed_len = plan.packed_read_bytes.max(1);
    let batch_cap = backend.batch_capacity().min(plan.inputs.len().max(1));
    let accum_base = plan
        .syndrome_bytes
        .saturating_add(matrix_bytes)
        .saturating_add(plan.base_values_bytes())
        .saturating_add(retained_budget);
    let accum_extra_for_tiled = tiled_tiles_bytes.saturating_add(
        one_accum_scratch
            .saturating_add(packed_len as u64)
            .max(max_tiled_unit_len as u64),
    );
    let use_tiled_accum = max_tiled_unit_len >= TILED_SIMD_MIN_BYTES
        && accum_base.saturating_add(accum_extra_for_tiled) <= limit;

    let mut accumulators: Vec<Option<TiledOutputAccumulator>> = if use_tiled_accum {
        plan.units
            .iter()
            .map(|u| {
                let len = u.len();
                (len >= TILED_SIMD_MIN_BYTES).then(|| {
                    TiledOutputAccumulator::new(backend, plan.classes[u.class].slots.len(), len)
                })
            })
            .collect()
    } else {
        (0..plan.units.len()).map(|_| None).collect()
    };

    // 4. Determine batch sizing and bounded accumulator worker scratch within `limit`.
    let accum_fixed = accum_base.saturating_add(if use_tiled_accum {
        tiled_tiles_bytes
    } else {
        0
    });
    let accum_avail = limit.saturating_sub(accum_fixed);
    let accum_scratch_reserve = if use_tiled_accum {
        one_accum_scratch
    } else {
        0
    };
    let rem_for_batches = accum_avail.saturating_sub(accum_scratch_reserve);
    let single_batch_fit = ((rem_for_batches / packed_len as u64) as usize).clamp(1, batch_cap);
    let batch_width = single_batch_fit;
    let single_batch_mem = (batch_width as u64).saturating_mul(packed_len as u64);
    let double_buf = plan.inputs.len() > batch_width
        && accum_avail.saturating_sub(accum_scratch_reserve) >= single_batch_mem.saturating_mul(2);
    let batch_mem = if double_buf {
        single_batch_mem.saturating_mul(2)
    } else {
        single_batch_mem
    };
    let scratch_budget = accum_avail
        .saturating_sub(batch_mem)
        .max(accum_scratch_reserve);
    let max_threads = rayon::current_num_threads().max(1);
    let accum_scratch_workers = if !use_tiled_accum || one_accum_scratch == 0 {
        max_threads
    } else {
        (scratch_budget / one_accum_scratch).clamp(1, max_threads as u64) as usize
    };

    let mut retained: HashMap<usize, Vec<u8>> = HashMap::default();
    let mut uncovered: BTreeSet<usize> = BTreeSet::new();

    // 5. Read non-wholly-damaged source slices in batches and accumulate syndromes.
    let base_values = RecoveryBlockEncoder::new(0, plan.layout.spans.len())
        .base_values()
        .to_vec();
    let batches: Vec<&[usize]> = plan.inputs.chunks(batch_width).collect();
    let mut cur_bufs: Vec<Vec<u8>> = (0..batch_width)
        .map(|_| vec![0u8; plan.packed_read_bytes])
        .collect();
    let mut next_bufs: Vec<Vec<u8>> = if double_buf {
        (0..batch_width)
            .map(|_| vec![0u8; plan.packed_read_bytes])
            .collect()
    } else {
        Vec::new()
    };

    let mut source_slices_read = 0u32;
    if let Some(&first_batch) = batches.first() {
        read_source_batch(
            plan,
            first_batch,
            &partial_map,
            retain_partial,
            file_access,
            &mut cur_bufs,
            &mut retained,
            &mut uncovered,
        )?;
        source_slices_read += first_batch.len() as u32;
    }

    for (batch_idx, &cur_globals) in batches.iter().enumerate() {
        let row_coeffs = precompute_batch_row_coeffs(&plan.rows_used, &base_values, cur_globals);
        let following = batches.get(batch_idx + 1).copied();

        let read_res = if let Some(next_globals) = following {
            if double_buf {
                let mut res = Ok(());
                rayon::in_place_scope(|scope| {
                    let accum_ref = &mut accumulators;
                    let syn_ref = &mut syndromes;
                    let cur_ref = &cur_bufs;
                    let coeffs_ref = &row_coeffs;
                    scope.spawn(|_| {
                        accumulate_batch(
                            plan,
                            backend,
                            max_k,
                            accum_scratch_workers,
                            cur_globals,
                            coeffs_ref,
                            cur_ref,
                            accum_ref,
                            syn_ref,
                        );
                    });
                    res = read_source_batch(
                        plan,
                        next_globals,
                        &partial_map,
                        retain_partial,
                        file_access,
                        &mut next_bufs,
                        &mut retained,
                        &mut uncovered,
                    );
                });
                res
            } else {
                accumulate_batch(
                    plan,
                    backend,
                    max_k,
                    accum_scratch_workers,
                    cur_globals,
                    &row_coeffs,
                    &cur_bufs,
                    &mut accumulators,
                    &mut syndromes,
                );
                read_source_batch(
                    plan,
                    next_globals,
                    &partial_map,
                    retain_partial,
                    file_access,
                    &mut cur_bufs,
                    &mut retained,
                    &mut uncovered,
                )
            }
        } else {
            accumulate_batch(
                plan,
                backend,
                max_k,
                accum_scratch_workers,
                cur_globals,
                &row_coeffs,
                &cur_bufs,
                &mut accumulators,
                &mut syndromes,
            );
            Ok(())
        };

        read_res?;
        if double_buf && following.is_some() {
            std::mem::swap(&mut cur_bufs, &mut next_bufs);
        }
        if let Some(next_globals) = following {
            source_slices_read += next_globals.len() as u32;
        }
    }
    drop(cur_bufs);
    drop(next_bufs);
    drop(base_values);

    // 6. Fold tiled accumulator outputs into `syndromes` and free tiled buffers.
    if use_tiled_accum {
        let mut tmp = vec![0u8; max_tiled_unit_len];
        for (u_idx, acc_opt) in accumulators.iter_mut().enumerate() {
            let Some(acc) = acc_opt.take() else {
                continue;
            };
            let unit = &plan.units[u_idx];
            let len = unit.len();
            let slots = &plan.classes[unit.class].slots;
            let syn_offs = &plan.unit_syndrome_offsets[u_idx];
            for (out_idx, (&slot, &syn_off)) in slots.iter().zip(syn_offs.iter()).enumerate() {
                acc.finish_output_into(out_idx, &mut tmp[..len]);
                xor_in_place(&mut syndromes[slot][syn_off..syn_off + len], &tmp[..len]);
            }
        }
    }
    drop(accumulators);

    // 7. Solve linear systems for every unit's rebuilt columns within `limit`.
    let mut rebuilt: Vec<Vec<u8>> = plan
        .units
        .iter()
        .map(|u| vec![0u8; u.len() * plan.classes[u.class].rows.len()])
        .collect();

    let max_solve_tile_mem = plan
        .units
        .iter()
        .filter_map(|u| {
            let k = plan.classes[u.class].rows.len();
            let len = u.len();
            (k >= 2 && len >= TILED_SIMD_MIN_BYTES)
                .then(|| TiledOutputAccumulator::tile_bytes(backend, k, len))
        })
        .max()
        .unwrap_or(0);
    let max_solve_k = plan
        .units
        .iter()
        .filter_map(|u| {
            let k = plan.classes[u.class].rows.len();
            (k >= 2 && u.len() >= TILED_SIMD_MIN_BYTES).then_some(k)
        })
        .max()
        .unwrap_or(0);
    let one_solve_scratch = TiledBatchScratch::byte_size(backend, max_solve_k)
        .saturating_add((max_solve_k as u64).saturating_mul(std::mem::size_of::<&[u8]>() as u64));
    let one_unit_solve_mem = max_solve_tile_mem.saturating_add(one_solve_scratch);
    let solve_base = plan
        .syndrome_bytes
        .saturating_add(plan.need.rebuilt_bytes)
        .saturating_add(matrix_bytes)
        .saturating_add(retained_budget);
    let solve_rem = limit.saturating_sub(solve_base);

    if one_unit_solve_mem == 0 || solve_rem < one_unit_solve_mem {
        rebuilt
            .par_iter_mut()
            .zip(plan.units.par_iter())
            .zip(plan.unit_syndrome_offsets.par_iter())
            .for_each(|((out_buf, unit), syn_offs)| {
                solve_unit(
                    backend,
                    out_buf,
                    unit,
                    syn_offs,
                    &plan.classes,
                    &syndromes,
                    None,
                );
            });
    } else {
        let solve_workers = (solve_rem / one_unit_solve_mem).clamp(1, max_threads as u64) as usize;
        if solve_workers == 1 {
            let mut scratch = TiledBatchScratch::new(backend, max_solve_k);
            let mut syn_buf = Vec::with_capacity(max_solve_k);
            for ((out_buf, unit), syn_offs) in rebuilt
                .iter_mut()
                .zip(plan.units.iter())
                .zip(plan.unit_syndrome_offsets.iter())
            {
                solve_unit(
                    backend,
                    out_buf,
                    unit,
                    syn_offs,
                    &plan.classes,
                    &syndromes,
                    Some((&mut scratch, &mut syn_buf)),
                );
            }
        } else if solve_workers >= max_threads {
            rebuilt
                .par_iter_mut()
                .zip(plan.units.par_iter())
                .zip(plan.unit_syndrome_offsets.par_iter())
                .for_each_init(
                    || {
                        (
                            TiledBatchScratch::new(backend, max_solve_k),
                            Vec::with_capacity(max_solve_k),
                        )
                    },
                    |(scratch, syn_buf), ((out_buf, unit), syn_offs)| {
                        solve_unit(
                            backend,
                            out_buf,
                            unit,
                            syn_offs,
                            &plan.classes,
                            &syndromes,
                            Some((scratch, syn_buf)),
                        );
                    },
                );
        } else {
            let chunk_size = rebuilt.len().div_ceil(solve_workers).max(1);
            let actual_workers = rebuilt.len().div_ceil(chunk_size);
            let mut worker_state: Vec<(TiledBatchScratch, Vec<&[u8]>)> = (0..actual_workers)
                .map(|_| {
                    (
                        TiledBatchScratch::new(backend, max_solve_k),
                        Vec::with_capacity(max_solve_k),
                    )
                })
                .collect();
            rebuilt
                .par_chunks_mut(chunk_size)
                .zip(plan.units.par_chunks(chunk_size))
                .zip(plan.unit_syndrome_offsets.par_chunks(chunk_size))
                .zip(worker_state.par_iter_mut())
                .for_each(
                    |(((out_chunk, unit_chunk), syn_chunk), (scratch, syn_buf))| {
                        for ((out_buf, unit), syn_offs) in out_chunk
                            .iter_mut()
                            .zip(unit_chunk.iter())
                            .zip(syn_chunk.iter())
                        {
                            solve_unit(
                                backend,
                                out_buf,
                                unit,
                                syn_offs,
                                &plan.classes,
                                &syndromes,
                                Some((scratch, syn_buf)),
                            );
                        }
                    },
                );
        }
    }
    drop(syndromes);

    // 8. Map each damaged slice to its `(unit_idx, row_in_class)` pieces and verify IFSC.
    let mut pieces: Vec<Vec<(usize, usize)>> = vec![Vec::new(); plan.damaged.len()];
    let damaged_pos: HashMap<usize, usize> = plan
        .damaged
        .iter()
        .enumerate()
        .map(|(i, d)| (d.global, i))
        .collect();
    for (u_idx, unit) in plan.units.iter().enumerate() {
        for (row, &g) in plan.classes[unit.class].erased.iter().enumerate() {
            pieces[damaged_pos[&g]].push((u_idx, row));
        }
    }
    for list in &mut pieces {
        list.sort_unstable_by_key(|&(u_idx, _)| plan.units[u_idx].from);
    }

    let whole: HashSet<usize> = plan
        .damaged
        .iter()
        .filter(|d| d.whole(&plan.layout.spans[d.global]))
        .map(|d| d.global)
        .collect();

    let verify_rem = limit.saturating_sub(
        plan.need
            .rebuilt_bytes
            .saturating_add(matrix_bytes)
            .saturating_add(retained_budget),
    );
    let per_check = (verify_rem / slice_size.max(1) as u64)
        .clamp(1, plan.damaged.len().clamp(1, VERIFY_BATCH) as u64) as usize;
    let mut check_bufs: Vec<Vec<u8>> = (0..per_check).map(|_| vec![0u8; slice_size]).collect();
    let mut damaged_slices_reread = 0u32;
    let order: Vec<usize> = (0..plan.damaged.len()).collect();

    for chunk in order.chunks(per_check) {
        for (&d_idx, buf) in chunk.iter().zip(check_bufs.iter_mut()) {
            let g = plan.damaged[d_idx].global;
            let span = plan.layout.spans[g];
            if let Some(kept) = retained.remove(&g) {
                buf.copy_from_slice(&kept);
            } else if whole.contains(&g) {
                buf.fill(0);
            } else {
                let file_id = plan.layout.files[span.file_idx].id;
                let span_len = span.len as usize;
                let got =
                    read_exact_or_eof(file_access, file_id, span.start, &mut buf[..span_len])?;
                buf[got..].fill(0);
                if (got as u64) < span.len {
                    let short_from = (got as u64) & !1;
                    let covered = plan.damaged[d_idx]
                        .cols
                        .iter()
                        .any(|&(a, b)| a <= short_from && span.width() <= b);
                    if !covered {
                        uncovered.insert(g);
                    }
                }
                damaged_slices_reread += 1;
            }
        }

        let padding_bad: Vec<bool> = check_bufs[..chunk.len()]
            .par_iter_mut()
            .zip(chunk.par_iter())
            .map(|(buf, &d_idx)| {
                let span = plan.layout.spans[plan.damaged[d_idx].global];
                let span_len = span.len as usize;
                let span_width = span.width() as usize;
                let mut bad_pad = false;
                for &(u_idx, row) in &pieces[d_idx] {
                    let unit = &plan.units[u_idx];
                    let len = unit.len();
                    let src = &rebuilt[u_idx][row * len..(row + 1) * len];
                    let from = unit.from as usize;
                    let to = unit.to as usize;
                    buf[from..to].copy_from_slice(src);
                    if to > span_len {
                        let pad_start = from.max(span_len);
                        let pad_end = to.min(span_width);
                        if buf[pad_start..pad_end].iter().any(|&b| b != 0) {
                            bad_pad = true;
                        }
                        buf[pad_start..pad_end].fill(0);
                    }
                }
                bad_pad
            })
            .collect();

        let verdicts: Vec<bool> = check_bufs[..chunk.len()]
            .par_iter()
            .zip(chunk.par_iter())
            .zip(padding_bad.par_iter())
            .map(|((buf, &d_idx), &bad_pad)| {
                if bad_pad {
                    return false;
                }
                let span = plan.layout.spans[plan.damaged[d_idx].global];
                let span_len = span.len as usize;
                let (expected_md5, expected_crc) = expected_checksums[d_idx];
                let (actual_md5, actual_crc) = if span_len == slice_size {
                    compute_block_checksums(&buf[..slice_size])
                } else {
                    compute_block_checksums_padded(&buf[..span_len], slice_size)
                };
                actual_crc == expected_crc && actual_md5 == expected_md5
            })
            .collect();

        for (&d_idx, ok) in chunk.iter().zip(verdicts) {
            if !ok {
                uncovered.insert(plan.damaged[d_idx].global);
            }
        }
    }

    drop(check_bufs);
    drop(retained);

    if !uncovered.is_empty() {
        let failed_desc: Vec<String> = uncovered
            .iter()
            .map(|&g| {
                let span = plan.layout.spans[g];
                format!("{}#{}", plan.layout.files[span.file_idx].name, span.local)
            })
            .collect();
        return Err(RepairError::ReconstructionFailed(format!(
            "IFSC verification failed for rebuilt slice(s) [{}] before committing writes (damage may extend outside reported ranges)",
            failed_desc.join(", ")
        )));
    }

    // 9. Merge repaired byte ranges per file and commit writes.
    let mut write_runs: Vec<(usize, u64, u64)> = Vec::new();
    for d in &plan.damaged {
        let span = plan.layout.spans[d.global];
        for &(a, b) in &d.cols {
            let start = span.start + a;
            let end = span.start + b.min(span.len);
            if start >= end {
                continue;
            }
            match write_runs.last_mut() {
                Some(last) if last.0 == span.file_idx && last.2 == start => last.2 = end,
                _ => write_runs.push((span.file_idx, start, end)),
            }
        }
    }

    let write_rem = limit.saturating_sub(plan.need.rebuilt_bytes.saturating_add(matrix_bytes));
    let write_cap = plan.need.rebuilt_bytes.min(write_rem).clamp(1, WRITE_PIECE) as usize;
    let mut write_buf = vec![0u8; write_cap];
    let mut writes = 0u32;
    let mut bytes_written = 0u64;

    for (file_idx, start, end) in write_runs {
        let file_id = plan.layout.files[file_idx].id;
        let file_base = plan.layout.files[file_idx].first_slice;
        let mut at = start;
        while at < end {
            let stop = end.min(at + write_buf.len() as u64);
            let piece_len = (stop - at) as usize;
            let piece = &mut write_buf[..piece_len];
            fill_write_piece(
                plan,
                file_base,
                &damaged_pos,
                &pieces,
                &rebuilt,
                at,
                stop,
                piece,
            );
            file_access.write_file_range(file_id, at, piece)?;
            writes += 1;
            bytes_written += piece_len as u64;
            at = stop;
        }
    }

    Ok(ColumnRepairOutcome {
        slices_rebuilt: plan.damaged.len() as u32,
        bytes_written,
        writes,
        source_slices_read,
        damaged_slices_reread,
        recovery_blocks_read: plan.rows_used.len() as u32,
    })
}

fn read_exact_or_eof(
    file_access: &mut dyn ColumnFileAccess,
    file_id: FileId,
    offset: u64,
    dst: &mut [u8],
) -> Result<usize> {
    let mut got = 0usize;
    while got < dst.len() {
        let n = file_access.read_file_range(file_id, offset + got as u64, &mut dst[got..])?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}

#[allow(clippy::too_many_arguments)]
fn read_source_batch(
    plan: &ColumnRepairPlan,
    globals: &[usize],
    partial_map: &HashMap<usize, usize>,
    retain_partial: bool,
    file_access: &mut dyn ColumnFileAccess,
    bufs: &mut [Vec<u8>],
    retained: &mut HashMap<usize, Vec<u8>>,
    uncovered: &mut BTreeSet<usize>,
) -> Result<()> {
    let slice_size = plan.layout.slice_size as usize;

    for (b, &g) in globals.iter().enumerate() {
        let span = plan.layout.spans[g];
        let file_id = plan.layout.files[span.file_idx].id;
        let dst = &mut bufs[b];
        let damaged = partial_map.get(&g).map(|&idx| &plan.damaged[idx]);

        if retain_partial && damaged.is_some() {
            let mut full = vec![0u8; slice_size];
            let span_len = span.len as usize;
            let got = read_exact_or_eof(file_access, file_id, span.start, &mut full[..span_len])?;
            if (got as u64) < span.len {
                let short_from = (got as u64) & !1;
                let covered = damaged.is_some_and(|d| {
                    d.cols
                        .iter()
                        .any(|&(a, b)| a <= short_from && span.width() <= b)
                });
                if !covered {
                    uncovered.insert(g);
                }
            }
            for (&(w_lo, w_hi), &pack_off) in plan.reads.iter().zip(plan.read_pack_offsets.iter()) {
                let w_len = (w_hi - w_lo) as usize;
                dst[pack_off..pack_off + w_len]
                    .copy_from_slice(&full[w_lo as usize..w_hi as usize]);
            }
            retained.insert(g, full);
        } else {
            for (&(w_lo, w_hi), &pack_off) in plan.reads.iter().zip(plan.read_pack_offsets.iter()) {
                let w_len = (w_hi - w_lo) as usize;
                let end = w_hi.min(span.len);
                if w_lo < end {
                    let want = (end - w_lo) as usize;
                    let got = read_exact_or_eof(
                        file_access,
                        file_id,
                        span.start + w_lo,
                        &mut dst[pack_off..pack_off + want],
                    )?;
                    if got < want {
                        let short_from = (w_lo + got as u64) & !1;
                        let covered = damaged.is_some_and(|d| {
                            d.cols
                                .iter()
                                .any(|&(a, b)| a <= short_from && span.width() <= b)
                        });
                        if !covered {
                            uncovered.insert(g);
                        }
                    }
                    dst[pack_off + got..pack_off + w_len].fill(0);
                } else {
                    dst[pack_off..pack_off + w_len].fill(0);
                }
            }
        }

        // Zero out reported damaged columns in the packed input buffer so they
        // contribute nothing to the syndromes.
        if let Some(d) = damaged {
            for (&(w_lo, w_hi), &pack_off) in plan.reads.iter().zip(plan.read_pack_offsets.iter()) {
                for &(a, b) in &d.cols {
                    let lo = a.max(w_lo);
                    let hi = b.min(w_hi);
                    if lo < hi {
                        let rel_lo = pack_off + (lo - w_lo) as usize;
                        let rel_hi = pack_off + (hi - w_lo) as usize;
                        dst[rel_lo..rel_hi].fill(0);
                    }
                }
            }
        }
    }

    Ok(())
}

fn precompute_batch_row_coeffs(
    rows_used: &[u32],
    base_values: &[u16],
    globals: &[usize],
) -> Vec<u16> {
    let batch_len = globals.len();
    let mut coeffs = vec![0u16; rows_used.len() * batch_len];
    for (slot, &exp) in rows_used.iter().enumerate() {
        let row = &mut coeffs[slot * batch_len..(slot + 1) * batch_len];
        for (b, &g) in globals.iter().enumerate() {
            row[b] = gf_pow_u32(base_values[g], exp).value();
        }
    }
    coeffs
}

fn solve_unit<'a>(
    backend: SimdBackend,
    out_buf: &mut [u8],
    unit: &Unit,
    syn_offs: &[usize],
    classes: &[Class],
    syndromes: &'a [Vec<u8>],
    tiled: Option<(&mut TiledBatchScratch, &mut Vec<&'a [u8]>)>,
) {
    let class = &classes[unit.class];
    let k = class.rows.len();
    let len = unit.len();

    if k == 1 {
        let c = class.inverse[0];
        let syn = &syndromes[class.slots[0]][syn_offs[0]..syn_offs[0] + len];
        if c == 1 {
            out_buf[..len].copy_from_slice(syn);
        } else {
            gf16_mul_add_direct(syn, &mut out_buf[..len], c);
        }
    } else if let Some((scratch, syn_slices)) = tiled.filter(|_| len >= TILED_SIMD_MIN_BYTES) {
        syn_slices.clear();
        for (&slot, &off) in class.slots.iter().zip(syn_offs.iter()) {
            syn_slices.push(&syndromes[slot][off..off + len]);
        }
        let mut acc = TiledOutputAccumulator::new(backend, k, len);
        let step = backend.batch_capacity().min(k).max(1);
        let mut step_indices = [0usize; 64];
        debug_assert!(step <= step_indices.len());
        let mut start = 0usize;
        while start < k {
            let end = (start + step).min(k);
            let count = end - start;
            for (j, slot) in step_indices[..count].iter_mut().enumerate() {
                *slot = start + j;
            }
            acc.flush_batch(
                scratch,
                &class.inverse,
                k,
                &step_indices[..count],
                &syn_slices[start..end],
            );
            start = end;
        }
        for (i, dst) in out_buf.chunks_exact_mut(len).enumerate() {
            acc.finish_output_into(i, dst);
        }
    } else {
        for (i, dst) in out_buf.chunks_exact_mut(len).enumerate() {
            for (r, (&slot, &off)) in class.slots.iter().zip(syn_offs.iter()).enumerate() {
                let c = class.inverse[i * k + r];
                if c != 0 {
                    gf16_mul_add_direct(&syndromes[slot][off..off + len], dst, c);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_batch(
    plan: &ColumnRepairPlan,
    backend: SimdBackend,
    max_k: usize,
    scratch_workers: usize,
    globals: &[usize],
    row_coeffs: &[u16],
    batch_bufs: &[Vec<u8>],
    accumulators: &mut [Option<TiledOutputAccumulator>],
    syndromes: &mut [Vec<u8>],
) {
    let batch_len = globals.len();
    if batch_len == 0 {
        return;
    }

    // Handle small or un-tiled units directly into `syndromes` with zero extra heap scratch.
    let has_small = accumulators.iter().any(Option::is_none);
    if has_small {
        for (u_idx, acc_opt) in accumulators.iter().enumerate() {
            if acc_opt.is_some() {
                continue;
            }
            let unit = &plan.units[u_idx];
            let len = unit.len();
            let slots = &plan.classes[unit.class].slots;
            let syn_offs = &plan.unit_syndrome_offsets[u_idx];
            for (&slot, &syn_off) in slots.iter().zip(syn_offs.iter()) {
                let row = &row_coeffs[slot * batch_len..(slot + 1) * batch_len];
                let dst = &mut syndromes[slot][syn_off..syn_off + len];
                for (b, &coeff) in row.iter().enumerate() {
                    let src = &batch_bufs[b][unit.pack_offset..unit.pack_offset + len];
                    gf16_mul_add_direct(src, dst, coeff);
                }
            }
        }
    }

    if !accumulators.iter().any(Option::is_some) {
        return;
    }

    // Run tiled SIMD accumulators in parallel bounded by `scratch_workers`.
    let indices: Vec<usize> = (0..batch_len).collect();
    let process_unit = |u_idx: usize,
                        acc: &mut TiledOutputAccumulator,
                        scratch: &mut TiledBatchScratch| {
        let unit = &plan.units[u_idx];
        let len = unit.len();
        let slots = &plan.classes[unit.class].slots;
        let mut unit_coeffs = Vec::with_capacity(slots.len() * batch_len);
        for &slot in slots {
            unit_coeffs.extend_from_slice(&row_coeffs[slot * batch_len..(slot + 1) * batch_len]);
        }
        let direct_slots: Vec<&[u8]> = (0..batch_len)
            .map(|b| &batch_bufs[b][unit.pack_offset..unit.pack_offset + len])
            .collect();
        acc.flush_batch(scratch, &unit_coeffs, batch_len, &indices, &direct_slots);
    };

    let threads = rayon::current_num_threads().max(1);
    let workers = scratch_workers.clamp(1, threads);
    if workers == 1 {
        let mut scratch = TiledBatchScratch::new(backend, max_k);
        for (u_idx, acc_opt) in accumulators.iter_mut().enumerate() {
            if let Some(acc) = acc_opt {
                process_unit(u_idx, acc, &mut scratch);
            }
        }
    } else if workers >= threads {
        accumulators.par_iter_mut().enumerate().for_each_init(
            || TiledBatchScratch::new(backend, max_k),
            |scratch, (u_idx, acc_opt)| {
                if let Some(acc) = acc_opt {
                    process_unit(u_idx, acc, scratch);
                }
            },
        );
    } else {
        let chunk_size = accumulators.len().div_ceil(workers).max(1);
        let actual_workers = accumulators.len().div_ceil(chunk_size);
        let mut scratches: Vec<TiledBatchScratch> = (0..actual_workers)
            .map(|_| TiledBatchScratch::new(backend, max_k))
            .collect();
        accumulators
            .par_chunks_mut(chunk_size)
            .zip(scratches.par_iter_mut())
            .enumerate()
            .for_each(|(chunk_idx, (chunk, scratch))| {
                let base = chunk_idx * chunk_size;
                for (offset, acc_opt) in chunk.iter_mut().enumerate() {
                    if let Some(acc) = acc_opt {
                        process_unit(base + offset, acc, scratch);
                    }
                }
            });
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_write_piece(
    plan: &ColumnRepairPlan,
    file_base: usize,
    damaged_pos: &HashMap<usize, usize>,
    pieces: &[Vec<(usize, usize)>],
    rebuilt: &[Vec<u8>],
    at: u64,
    stop: u64,
    dst: &mut [u8],
) {
    let slice_size = plan.layout.slice_size;
    let mut pos = at;
    while pos < stop {
        let local = (pos / slice_size) as usize;
        let g = file_base + local;
        let span = plan.layout.spans[g];
        let d_idx = damaged_pos[&g];
        for &(u_idx, row) in &pieces[d_idx] {
            let unit = &plan.units[u_idx];
            let a = span.start + unit.from;
            let b = span.start + unit.to.min(span.len);
            let x = a.max(pos);
            let y = b.min(stop);
            if x >= y {
                continue;
            }
            let len = unit.len();
            let src_off = row * len + (x - span.start - unit.from) as usize;
            let count = (y - x) as usize;
            dst[(x - at) as usize..(y - at) as usize]
                .copy_from_slice(&rebuilt[u_idx][src_off..src_off + count]);
        }
        pos = (span.start + slice_size).min(stop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_gf_matrix_roundtrips_identity() {
        let cols = [2u16, 4, 16, 128];
        let exps = [0u32, 1, 2, 5];
        let mat = decode_matrix(&cols, &exps);
        let inv = invert_gf_matrix(&mat, cols.len()).expect("Vandermonde matrix is invertible");

        for i in 0..cols.len() {
            for j in 0..cols.len() {
                let mut sum = Galois16::ZERO;
                for k in 0..cols.len() {
                    sum += Galois16::new(inv[i * cols.len() + k]) * mat[k * cols.len() + j];
                }
                let expected = if i == j {
                    Galois16::ONE
                } else {
                    Galois16::ZERO
                };
                assert_eq!(sum, expected, "mismatch at ({i}, {j})");
            }
        }
    }

    #[test]
    fn select_independent_rows_skips_dependent_exponent() {
        let cols = [2u16, 4];
        // Duplicate exponent 0 followed by 1 should skip the duplicate and select [0, 1].
        let chosen = select_independent_rows(&cols, &[0, 0, 1, 2]);
        assert_eq!(chosen, vec![0, 1]);
    }

    #[test]
    fn segment_columns_coalesces_adjacent_and_splits_overlaps() {
        let damaged = vec![
            DamagedSlice {
                global: 0,
                cols: vec![(0, 100)],
            },
            DamagedSlice {
                global: 1,
                cols: vec![(50, 150)],
            },
            DamagedSlice {
                global: 2,
                cols: vec![(200, 300)],
            },
        ];
        let segs = segment_columns(&damaged);
        assert_eq!(segs.len(), 4);
        assert_eq!(
            (segs[0].from, segs[0].to, &segs[0].erased[..]),
            (0, 50, &[0][..])
        );
        assert_eq!(
            (segs[1].from, segs[1].to, &segs[1].erased[..]),
            (50, 100, &[0, 1][..])
        );
        assert_eq!(
            (segs[2].from, segs[2].to, &segs[2].erased[..]),
            (100, 150, &[1][..])
        );
        assert_eq!(
            (segs[3].from, segs[3].to, &segs[3].erased[..]),
            (200, 300, &[2][..])
        );
    }

    #[test]
    fn tiled_accumulator_matches_scalar_for_arbitrary_even_lengths() {
        let backend = SimdBackend::detect();
        for len in [128usize, 130, 256, 510, 1024, 1500] {
            let src0: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(37) ^ 0x11) as u8)
                .collect();
            let src1: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(91) ^ 0xA5) as u8)
                .collect();
            let src2: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(13) ^ 0x5A) as u8)
                .collect();
            let coeffs = [1u16, 0x1234, 0xBEEF, 0, 1, 0x0042];

            let mut scratch = TiledBatchScratch::new(backend, 2);
            let mut acc = TiledOutputAccumulator::new(backend, 2, len);
            acc.flush_batch(&mut scratch, &coeffs, 3, &[0, 1, 2], &[&src0, &src1, &src2]);

            let mut actual0 = vec![0u8; len];
            let mut actual1 = vec![0u8; len];
            acc.finish_output_into(0, &mut actual0);
            acc.finish_output_into(1, &mut actual1);

            let mut expected0 = vec![0u8; len];
            let mut expected1 = vec![0u8; len];
            for (src, &c) in [&src0, &src1, &src2].into_iter().zip(&coeffs[0..3]) {
                gf16_mul_add_direct(src, &mut expected0, c);
            }
            for (src, &c) in [&src0, &src1, &src2].into_iter().zip(&coeffs[3..6]) {
                gf16_mul_add_direct(src, &mut expected1, c);
            }

            assert_eq!(actual0, expected0, "output 0 mismatch for len={len}");
            assert_eq!(actual1, expected1, "output 1 mismatch for len={len}");
        }
    }
}
