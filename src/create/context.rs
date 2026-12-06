//! CreateContext - Main context for PAR2 creation
//!
//! Reference: par2cmdline-turbo/src/par2creator.h Par2Creator class

use super::error::{CreateError, CreateResult};
use super::error_helpers::{
    create_new_output_file, get_metadata, open_for_reading, packet_write_error,
};
use super::packet_generator::generate_recovery_set_id;
use super::progress::CreateReporter;
use super::source_file::{normalize_packet_path, packet_name_from_path, SourceFileInfo};
use super::types::{CreateConfig, RecoveryFileScheme};
use crate::checksum::md5x2::Md5State;
use crate::create::backend::{BatchInputSlot, CreateRecoveryBackend};
use crate::domain::{BlockSize, ChunkSize, Crc32Value, Md5Hash, RecoverySetId, SourceBlockCount};
use crate::reed_solomon::AlignedVec;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const DEFAULT_MEMORY_LIMIT: usize = 1024 * 1024 * 1024; // 1 GiB
const MAX_CREATE_CHUNK_SIZE: usize = 32 * 1024 * 1024;
const RECOVERY_PACKET_TYPE: &[u8; 16] = b"PAR 2.0\0RecvSlic";
const MULTI_CHUNK_MD5_BUF_BYTES: usize = 1024 * 1024;
const MAX_STREAM_WRITE_SLOTS: usize = 16;
const MAX_OPEN_VOLUME_WRITERS: usize = 64;

static STAGED_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn default_output_base_path(output_name: &str) -> PathBuf {
    Path::new(output_name)
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Seed a streaming MD5 hasher with the 36-byte hashed header tail of a PAR2
/// recovery slice packet (`recovery_set_id || RECOVERY_PACKET_TYPE || exponent`).
fn seed_recovery_packet_hasher(exponent: u32, recovery_set_id: RecoverySetId) -> FileMd5Hasher {
    let mut tail = [0u8; 36];
    tail[0..16].copy_from_slice(recovery_set_id.as_bytes());
    tail[16..32].copy_from_slice(RECOVERY_PACKET_TYPE);
    tail[32..36].copy_from_slice(&exponent.to_le_bytes());
    let mut hasher = FileMd5Hasher::new();
    hasher.update(&tail);
    hasher
}

/// Assemble the 68-byte PAR2 recovery slice packet header from a finalized MD5 digest.
fn assemble_recovery_slice_packet_header(
    exponent: u32,
    block_size: u64,
    recovery_set_id: RecoverySetId,
    packet_md5: [u8; 16],
) -> [u8; 68] {
    let packet_length = 68u64 + block_size;
    let mut header = [0u8; 68];
    header[0..8].copy_from_slice(crate::packets::MAGIC_BYTES);
    header[8..16].copy_from_slice(&packet_length.to_le_bytes());
    header[16..32].copy_from_slice(&packet_md5);
    header[32..48].copy_from_slice(recovery_set_id.as_bytes());
    header[48..64].copy_from_slice(RECOVERY_PACKET_TYPE);
    header[64..68].copy_from_slice(&exponent.to_le_bytes());
    header
}

/// Build the 68-byte PAR2 recovery slice packet header (including packet MD5).
#[cfg(test)]
fn build_recovery_slice_packet_header(
    exponent: u32,
    recovery_data: &[u8],
    recovery_set_id: RecoverySetId,
) -> [u8; 68] {
    let mut hasher = seed_recovery_packet_hasher(exponent, recovery_set_id);
    hasher.update(recovery_data);
    assemble_recovery_slice_packet_header(
        exponent,
        recovery_data.len() as u64,
        recovery_set_id,
        hasher.finalize_bytes(),
    )
}

/// Serialize and write a single PAR2 recovery slice packet
///
/// Computes the packet MD5, builds the packet, and writes it to `writer`.
///
/// Reference: par2cmdline-turbo/src/par2creator.cpp WriteRecoveryPackets()
#[cfg(test)]
fn write_recovery_slice_packet<W: std::io::Write>(
    writer: &mut W,
    exponent: u32,
    recovery_data: &[u8],
    recovery_set_id: RecoverySetId,
) -> std::io::Result<()> {
    let header = build_recovery_slice_packet_header(exponent, recovery_data, recovery_set_id);
    writer.write_all(&header)?;
    writer.write_all(recovery_data)
}

/// Plan `(reread_buf_len, max_workers)` for multi-chunk MD5 rereads so total
/// worker read buffers never exceed `memory_limit` (even for tiny `< 4 KiB` limits).
#[inline]
fn plan_md5_reread_budget(memory_limit: usize, thread_count: usize) -> (usize, usize) {
    let reread_buf_len = MULTI_CHUNK_MD5_BUF_BYTES.min(memory_limit.max(1));
    let max_workers = (memory_limit / reread_buf_len).clamp(1, thread_count.max(1));
    (reread_buf_len, max_workers)
}

/// Compute `(chunk_size, batch_cap)` for creation streaming.
///
/// Prefers keeping `chunk_size == block_size` (single-pass full-block mode so
/// multi-block files are hashed inline without a second full-file MD5 read):
/// if the backend's full batch capacity (e.g. 64 slots on AVX-512 GFNI) would
/// force multi-chunk splitting while a smaller batch capacity still fits a full
/// block within `memory_limit`, shrinks `batch_cap` so both sizing and batch
/// allocation share the same effective capacity.
fn plan_create_chunk_and_batch(
    block_size: usize,
    source_block_count: usize,
    recovery_block_count: usize,
    memory_limit: usize,
) -> (usize, usize) {
    let backend_batch_cap = CreateRecoveryBackend::active_batch_capacity();
    let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
    let stream_write_slots = recovery_block_count.min(MAX_STREAM_WRITE_SLOTS);
    let max_batch_cap = backend_batch_cap.min(source_block_count).max(1);
    let fixed_slots = recovery_block_count
        .saturating_add(staging_slots)
        .saturating_add(stream_write_slots);
    let slots_for = |cap: usize| -> usize {
        let raw_batch_slots = if source_block_count > cap {
            cap.saturating_mul(2)
        } else {
            cap
        };
        fixed_slots.saturating_add(raw_batch_slots).max(1)
    };

    let full_slots = slots_for(max_batch_cap);
    if block_size.saturating_mul(full_slots) <= memory_limit {
        return (block_size.min(MAX_CREATE_CHUNK_SIZE), max_batch_cap);
    }

    // If full-block mode fits by reducing batch_cap (e.g. 64 -> 20 on GFNI),
    // keep chunk_size == block_size so we avoid a second full-file MD5 read.
    if block_size > 0 && block_size <= MAX_CREATE_CHUNK_SIZE {
        let max_total_slots = memory_limit / block_size;
        if max_total_slots > fixed_slots {
            let max_raw_slots = max_total_slots - fixed_slots;
            let shrunk_cap =
                if source_block_count <= max_batch_cap && source_block_count <= max_raw_slots {
                    source_block_count
                } else {
                    (max_raw_slots / 2).min(max_batch_cap)
                };
            if shrunk_cap >= 1 && block_size.saturating_mul(slots_for(shrunk_cap)) <= memory_limit {
                return (block_size, shrunk_cap);
            }
        }
    }

    // Multi-chunk mode: cap batch_cap when recovery_block_count is smaller than
    // the backend's wide batch cap (e.g. 16 recovery blocks on 64-slot GFNI) so
    // raw batch buffers do not consume ~88% of memory_limit and shrink chunk_size
    // (tripling disk seeks).
    let multi_batch_cap = max_batch_cap.min(recovery_block_count.max(16)).max(1);
    let multi_slots = slots_for(multi_batch_cap);
    let chunk_size = memory_limit / multi_slots;
    let aligned = chunk_size & !3;
    (
        aligned.clamp(4, block_size.min(MAX_CREATE_CHUNK_SIZE)),
        multi_batch_cap,
    )
}

/// Compute the chunk size for chunked processing.
///
/// Returns the number of bytes to process per chunk. Equal to `block_size` when
/// the full-block memory fits within the limit; otherwise a fraction thereof,
/// aligned to 4 bytes.
///
/// Reference: par2cmdline-turbo/src/par2creator.cpp CalculateProcessBlockSize()
#[cfg(test)]
fn calculate_chunk_size_impl(
    block_size: usize,
    source_block_count: usize,
    recovery_block_count: usize,
    memory_limit: usize,
) -> usize {
    plan_create_chunk_and_batch(
        block_size,
        source_block_count,
        recovery_block_count,
        memory_limit,
    )
    .0
}

use crate::checksum::FileMd5Hasher;

#[inline]
fn hash_batch_blocks(
    md5_slice: &mut [Md5State],
    crc_slice: &mut [crc32fast::Hasher],
    active_slots: &[crate::create::backend::BatchInputSlot],
    chunk_len: usize,
) {
    let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
    md5_slice
        .par_chunks_mut(lanes)
        .zip(crc_slice.par_chunks_mut(lanes))
        .zip(active_slots.par_chunks(lanes))
        .for_each(|((md5s, crcs), slots)| {
            let count = slots.len();
            let mut slice_refs = [&[][..]; 16];
            for i in 0..count {
                slice_refs[i] = &slots[i].data[..chunk_len];
            }
            crate::checksum::md5mb::update_many_equal_len(md5s, &slice_refs[..count]);
            for i in 0..count {
                crcs[i].update(slice_refs[i]);
            }
        });
}

/// Per-file hash data computed during `encode_and_hash_files`.
struct FileHashState {
    hash_16k: crate::domain::Md5Hash,
    full_md5: crate::domain::Md5Hash,
    file_id: crate::domain::FileId,
    block_count: u32,
    global_block_offset: u32,
    block_checksums: Vec<super::source_file::BlockChecksum>,
}

/// Thread-safe random-offset writer for a pre-opened PAR2 volume file.
struct VolumeWriter {
    #[cfg(unix)]
    file: std::fs::File,
    #[cfg(not(unix))]
    file: std::sync::Mutex<std::fs::File>,
    path: PathBuf,
}

impl VolumeWriter {
    fn new(file: std::fs::File, path: PathBuf) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: std::sync::Mutex::new(file),
            path,
        }
    }

    fn write_all_at(&self, offset: u64, data: &[u8]) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut written = 0usize;
            while written < data.len() {
                match self
                    .file
                    .write_at(&data[written..], offset.saturating_add(written as u64))
                {
                    Ok(0) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::WriteZero,
                            "failed to write whole buffer",
                        ));
                    }
                    Ok(n) => written += n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = self.file.lock().unwrap_or_else(|p| p.into_inner());
            f.seek(SeekFrom::Start(offset))?;
            f.write_all(data)
        }
    }

    fn flush(&self) -> std::io::Result<()> {
        use std::io::Write;
        #[cfg(unix)]
        {
            (&self.file).flush()
        }
        #[cfg(not(unix))]
        {
            let mut f = self.file.lock().unwrap_or_else(|p| p.into_inner());
            f.flush()
        }
    }
}

/// Bounded pool of open `VolumeWriter` handles for streaming recovery chunks.
/// Keeps all handles directly open when `volume_count <= MAX_OPEN_VOLUME_WRITERS`
/// (zero locking overhead), and falls back to an LRU handle cache when a PAR2 set
/// spans more volumes than the open-file cap.
enum VolumeWriterPool {
    Direct(Vec<VolumeWriter>),
    Cached {
        paths: Vec<PathBuf>,
        cache: Mutex<VolumeWriterCache>,
    },
}

struct VolumeWriterCache {
    map: FxHashMap<usize, Arc<VolumeWriter>>,
    order: VecDeque<usize>,
    cap: usize,
}

impl VolumeWriterCache {
    fn new(cap: usize) -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::with_capacity(cap),
            cap: cap.max(1),
        }
    }

    fn get_or_open(&mut self, vol_idx: usize, path: &Path) -> std::io::Result<Arc<VolumeWriter>> {
        if let Some(writer) = self.map.get(&vol_idx) {
            return Ok(Arc::clone(writer));
        }
        if self.map.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                if let Some(old_writer) = self.map.remove(&evicted) {
                    let _ = old_writer.flush();
                }
            }
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let writer = Arc::new(VolumeWriter::new(file, path.to_path_buf()));
        self.map.insert(vol_idx, Arc::clone(&writer));
        self.order.push_back(vol_idx);
        Ok(writer)
    }
}

impl VolumeWriterPool {
    fn new(staged_paths: Vec<PathBuf>, open_files: Vec<std::fs::File>) -> Self {
        if staged_paths.len() <= MAX_OPEN_VOLUME_WRITERS {
            let writers = staged_paths
                .into_iter()
                .zip(open_files)
                .map(|(path, file)| VolumeWriter::new(file, path))
                .collect();
            Self::Direct(writers)
        } else {
            // Drop pre-created handles so total open FDs stay bounded to MAX_OPEN_VOLUME_WRITERS.
            drop(open_files);
            Self::Cached {
                paths: staged_paths,
                cache: Mutex::new(VolumeWriterCache::new(MAX_OPEN_VOLUME_WRITERS)),
            }
        }
    }

    fn path_for(&self, vol_idx: usize) -> &Path {
        match self {
            Self::Direct(writers) => &writers[vol_idx].path,
            Self::Cached { paths, .. } => &paths[vol_idx],
        }
    }

    fn write_all_at(&self, vol_idx: usize, offset: u64, data: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Direct(writers) => writers[vol_idx].write_all_at(offset, data),
            Self::Cached { paths, cache } => {
                let writer = {
                    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
                    guard.get_or_open(vol_idx, &paths[vol_idx])?
                };
                writer.write_all_at(offset, data)
            }
        }
    }

    fn flush_volume(&self, vol_idx: usize) -> std::io::Result<()> {
        match self {
            Self::Direct(writers) => writers[vol_idx].flush(),
            Self::Cached { cache, .. } => {
                let writer = {
                    let guard = cache.lock().unwrap_or_else(|p| p.into_inner());
                    guard.map.get(&vol_idx).cloned()
                };
                if let Some(writer) = writer {
                    writer.flush()?;
                }
                Ok(())
            }
        }
    }
}

/// Removes staged temporary files and newly published (non-overwrite) destination
/// files created by this run if creation fails before the entire set is published.
struct CreatedOutputGuard {
    staged_paths: Vec<PathBuf>,
    published_paths: Vec<PathBuf>,
}

impl CreatedOutputGuard {
    fn new() -> Self {
        Self {
            staged_paths: Vec::new(),
            published_paths: Vec::new(),
        }
    }

    fn record(&mut self, path: PathBuf) {
        self.staged_paths.push(path);
    }

    fn release(&mut self, path: &Path) {
        if let Some(pos) = self.staged_paths.iter().position(|p| p == path) {
            self.staged_paths.swap_remove(pos);
        }
    }

    fn record_published(&mut self, path: PathBuf) {
        self.published_paths.push(path);
    }

    fn commit(mut self) {
        self.staged_paths.clear();
        self.published_paths.clear();
    }
}

impl Drop for CreatedOutputGuard {
    fn drop(&mut self) {
        for path in &self.staged_paths {
            let _ = std::fs::remove_file(path);
        }
        for path in &self.published_paths {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Exclusively create a sibling temporary file for `dest` and register it with
/// `guard` so only files created by this operation are ever cleaned up on error.
fn create_staged_output_file(
    dest: &Path,
    guard: &mut CreatedOutputGuard,
) -> CreateResult<(PathBuf, std::fs::File)> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let base_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output.par2");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = STAGED_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let staged_path = parent.join(format!(".{base_name}.par2rs.tmp.{pid}.{seq}"));
        match create_new_output_file(&staged_path) {
            Ok(file) => {
                guard.record(staged_path.clone());
                return Ok((staged_path, file));
            }
            Err(CreateError::FileCreateError { ref source, .. })
                if source.kind() == std::io::ErrorKind::AlreadyExists =>
            {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Err(CreateError::FileCreateError {
        file: dest.to_string_lossy().to_string(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary staging file",
        ),
    })
}

/// Atomically publish a completed staged file to `dest`.
/// When `overwrite_existing` is true, replaces any existing file only after all
/// encoding succeeded; when false, uses `hard_link` so concurrent creation cannot
/// be clobbered.
fn publish_staged_file(
    staged: &Path,
    dest: &Path,
    overwrite_existing: bool,
    guard: &mut CreatedOutputGuard,
) -> CreateResult<()> {
    if overwrite_existing {
        std::fs::rename(staged, dest).map_err(|e| CreateError::FileCreateError {
            file: dest.to_string_lossy().to_string(),
            source: e,
        })?;
        guard.release(staged);
        return Ok(());
    }

    match std::fs::hard_link(staged, dest) {
        Ok(()) => {
            let _ = std::fs::remove_file(staged);
            guard.release(staged);
            guard.record_published(dest.to_path_buf());
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(CreateError::FileCreateError {
                file: dest.to_string_lossy().to_string(),
                source: e,
            })
        }
        Err(_) => {
            if dest.exists() {
                return Err(CreateError::FileCreateError {
                    file: dest.to_string_lossy().to_string(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "output file already exists",
                    ),
                });
            }
            std::fs::rename(staged, dest).map_err(|e| CreateError::FileCreateError {
                file: dest.to_string_lossy().to_string(),
                source: e,
            })?;
            guard.release(staged);
            guard.record_published(dest.to_path_buf());
            Ok(())
        }
    }
}

/// Destination offset metadata for streaming a single recovery block directly to disk.
#[derive(Clone, Copy)]
struct RecoveryWriteTarget {
    vol_idx: usize,
    header_offset: u64,
    data_offset: u64,
    exponent: u32,
}

#[cfg(unix)]
fn read_exact_at_full(
    file: &std::fs::File,
    mut offset: u64,
    buf: &mut [u8],
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < buf.len() {
        match file.read_at(&mut buf[total..], offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected end of file",
                ));
            }
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn serialize_critical_packets(
    recovery_set_id: RecoverySetId,
    block_size: u64,
    source_files: &[SourceFileInfo],
) -> CreateResult<Vec<u8>> {
    use super::packet_generator::{
        generate_creator_packet, generate_file_description_packet,
        generate_file_verification_packet, generate_main_packet, write_creator_packet,
        write_file_description_packet, write_file_verification_packet, write_main_packet,
    };

    let main_packet = generate_main_packet(recovery_set_id, block_size, source_files)?;
    let creator_packet = generate_creator_packet(recovery_set_id)?;

    let file_desc_packets: Vec<_> = source_files
        .iter()
        .map(|f| generate_file_description_packet(recovery_set_id, f))
        .collect::<CreateResult<_>>()?;

    let file_verif_packets: Vec<_> = source_files
        .iter()
        .map(|f| generate_file_verification_packet(recovery_set_id, f))
        .collect::<CreateResult<_>>()?;

    let mut critical_bytes: Vec<u8> = Vec::new();
    write_main_packet(&mut critical_bytes, &main_packet)
        .map_err(|e| packet_write_error("main packet", e))?;
    write_creator_packet(&mut critical_bytes, &creator_packet)
        .map_err(|e| packet_write_error("creator packet", e))?;
    for packet in &file_desc_packets {
        write_file_description_packet(&mut critical_bytes, packet)
            .map_err(|e| packet_write_error("file description packet", e))?;
    }
    for packet in &file_verif_packets {
        write_file_verification_packet(&mut critical_bytes, packet)
            .map_err(|e| packet_write_error("file verification packet", e))?;
    }
    Ok(critical_bytes)
}

/// Compute exact byte length of the critical packet prefix written at offset 0 of
/// every `.par2` file before block checksums and full-file MD5s are finalized.
fn compute_critical_packets_len(
    recovery_set_id: RecoverySetId,
    block_size: u64,
    source_files: &[SourceFileInfo],
) -> CreateResult<u64> {
    use super::packet_generator::{
        generate_creator_packet, generate_file_description_packet, generate_main_packet,
        write_creator_packet, write_file_description_packet, write_main_packet,
    };

    let main_packet = generate_main_packet(recovery_set_id, block_size, source_files)?;
    let creator_packet = generate_creator_packet(recovery_set_id)?;
    let mut prefix: Vec<u8> = Vec::new();
    write_main_packet(&mut prefix, &main_packet)
        .map_err(|e| packet_write_error("main packet", e))?;
    write_creator_packet(&mut prefix, &creator_packet)
        .map_err(|e| packet_write_error("creator packet", e))?;
    for file in source_files {
        let fd = generate_file_description_packet(recovery_set_id, file)?;
        write_file_description_packet(&mut prefix, &fd)
            .map_err(|e| packet_write_error("file description packet", e))?;
    }
    // Each InputFileSliceChecksumPacket is 64-byte header + 16-byte file_id + 20 bytes/block.
    let ifsc_total: u64 = source_files
        .iter()
        .map(|f| 64u64 + 16 + (f.block_count as u64) * 20)
        .sum();
    Ok(prefix.len() as u64 + ifsc_total)
}

#[inline]
fn block_bytes_at_offset(
    file_size: u64,
    block_size: u64,
    block_idx: u32,
    block_count: u32,
    block_offset: u64,
    chunk_len: usize,
) -> usize {
    let is_last = block_idx == block_count - 1;
    let block_actual = if is_last && !file_size.is_multiple_of(block_size) {
        (file_size % block_size) as usize
    } else {
        block_size as usize
    };
    let bytes_available = if block_offset >= block_actual as u64 {
        0
    } else {
        block_actual - block_offset as usize
    };
    bytes_available.min(chunk_len)
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct SingleChunkReadItem {
    f_idx: usize,
    file_pos: u64,
    bytes_to_read: usize,
}

#[cfg(unix)]
struct SingleChunkBatchScheduler {
    next_block_in_file: Vec<u32>,
    active_files: VecDeque<usize>,
    takes_scratch: Vec<usize>,
    read_plan: Vec<SingleChunkReadItem>,
    file_runs: Vec<(usize, usize, usize)>,
}

#[cfg(unix)]
impl SingleChunkBatchScheduler {
    fn new(file_block_meta: &[(u32, u32)], batch_cap: usize) -> Self {
        let active_files = file_block_meta
            .iter()
            .enumerate()
            .filter_map(|(idx, &(block_count, _))| (block_count > 0).then_some(idx))
            .collect();
        Self {
            next_block_in_file: vec![0; file_block_meta.len()],
            active_files,
            takes_scratch: Vec::with_capacity(file_block_meta.len().min(batch_cap)),
            read_plan: Vec::with_capacity(batch_cap),
            file_runs: Vec::with_capacity(batch_cap),
        }
    }

    /// Schedule up to `batch.len()` blocks interleaved across active source files
    /// so every active file in the batch owns a contiguous run of slots in
    /// ascending block order.
    fn plan_batch(
        &mut self,
        batch: &mut [BatchInputSlot],
        source_files: &[SourceFileInfo],
        file_block_meta: &[(u32, u32)],
        block_size: u64,
    ) -> usize {
        self.read_plan.clear();
        self.file_runs.clear();
        let cap = batch.len();
        if cap == 0 || self.active_files.is_empty() {
            return 0;
        }

        if self.active_files.len() >= cap {
            for (slot_idx, slot) in batch.iter_mut().enumerate() {
                let Some(f_idx) = self.active_files.pop_front() else {
                    break;
                };
                let (block_count, global_offset) = file_block_meta[f_idx];
                let block_idx = self.next_block_in_file[f_idx];
                self.next_block_in_file[f_idx] = block_idx + 1;
                if self.next_block_in_file[f_idx] < block_count {
                    self.active_files.push_back(f_idx);
                }

                let bytes_to_read = block_bytes_at_offset(
                    source_files[f_idx].size,
                    block_size,
                    block_idx,
                    block_count,
                    0,
                    block_size as usize,
                );
                slot.source_idx = (global_offset + block_idx) as usize;
                self.read_plan.push(SingleChunkReadItem {
                    f_idx,
                    file_pos: block_idx as u64 * block_size,
                    bytes_to_read,
                });
                self.file_runs.push((f_idx, slot_idx, slot_idx + 1));
            }
            return self.read_plan.len();
        }

        let active_len = self.active_files.len();
        self.takes_scratch.clear();
        self.takes_scratch.resize(active_len, 0);
        let mut remaining_cap = cap;
        loop {
            let mut eligible = 0usize;
            for (pos, &f_idx) in self.active_files.iter().enumerate() {
                let avail = (file_block_meta[f_idx].0 - self.next_block_in_file[f_idx]) as usize;
                if avail > self.takes_scratch[pos] {
                    eligible += 1;
                }
            }
            if eligible == 0 || remaining_cap == 0 {
                break;
            }
            let share = (remaining_cap / eligible).max(1);
            for (pos, &f_idx) in self.active_files.iter().enumerate() {
                if remaining_cap == 0 {
                    break;
                }
                let avail = (file_block_meta[f_idx].0 - self.next_block_in_file[f_idx]) as usize;
                let room = avail - self.takes_scratch[pos];
                if room > 0 {
                    let add = room.min(share).min(remaining_cap);
                    self.takes_scratch[pos] += add;
                    remaining_cap -= add;
                }
            }
        }

        for (pos, &f_idx) in self.active_files.iter().enumerate() {
            let take = self.takes_scratch[pos];
            if take == 0 {
                continue;
            }
            let (block_count, global_offset) = file_block_meta[f_idx];
            let file_size = source_files[f_idx].size;
            let start_slot = self.read_plan.len();
            let first_block = self.next_block_in_file[f_idx];
            self.next_block_in_file[f_idx] = first_block + take as u32;

            for offset in 0..take {
                let block_idx = first_block + offset as u32;
                let slot_idx = start_slot + offset;
                let bytes_to_read = block_bytes_at_offset(
                    file_size,
                    block_size,
                    block_idx,
                    block_count,
                    0,
                    block_size as usize,
                );
                batch[slot_idx].source_idx = (global_offset + block_idx) as usize;
                self.read_plan.push(SingleChunkReadItem {
                    f_idx,
                    file_pos: block_idx as u64 * block_size,
                    bytes_to_read,
                });
            }
            self.file_runs
                .push((f_idx, start_slot, self.read_plan.len()));
        }

        self.active_files
            .retain(|&f_idx| self.next_block_in_file[f_idx] < file_block_meta[f_idx].0);

        self.read_plan.len()
    }
}

#[cfg(unix)]
const MIN_SIMD_FILE_STREAMS: usize = if cfg!(target_arch = "x86_64") { 8 } else { 4 };

#[cfg(unix)]
enum SingleChunkFileMd5States {
    PerFileHasher(Vec<FileMd5Hasher>),
    SimdStates(Vec<Md5State>),
}

#[cfg(unix)]
impl SingleChunkFileMd5States {
    fn new(file_count: usize) -> Self {
        if file_count >= MIN_SIMD_FILE_STREAMS {
            Self::SimdStates((0..file_count).map(|_| Md5State::new()).collect())
        } else {
            Self::PerFileHasher((0..file_count).map(|_| FileMd5Hasher::new()).collect())
        }
    }

    fn update_batch(
        &mut self,
        batch: &[BatchInputSlot],
        read_plan: &[SingleChunkReadItem],
        file_runs: &[(usize, usize, usize)],
        chunk_len: usize,
        scratch_hashers: &mut Vec<FileMd5Hasher>,
        scratch_states: &mut Vec<Md5State>,
    ) {
        match self {
            Self::PerFileHasher(hashers) => {
                if file_runs.len() == 1 {
                    let &(f_idx, start_slot, end_slot) = &file_runs[0];
                    let hasher = &mut hashers[f_idx];
                    for slot_idx in start_slot..end_slot {
                        let bytes = read_plan[slot_idx].bytes_to_read;
                        if bytes > 0 {
                            hasher.update(&batch[slot_idx].data[..bytes]);
                        }
                    }
                    return;
                }
                scratch_hashers.clear();
                for &(f_idx, _, _) in file_runs {
                    scratch_hashers.push(std::mem::take(&mut hashers[f_idx]));
                }
                scratch_hashers
                    .par_iter_mut()
                    .zip(file_runs.par_iter())
                    .for_each(|(hasher, &(_, start_slot, end_slot))| {
                        for slot_idx in start_slot..end_slot {
                            let bytes = read_plan[slot_idx].bytes_to_read;
                            if bytes > 0 {
                                hasher.update(&batch[slot_idx].data[..bytes]);
                            }
                        }
                    });
                for (&(f_idx, _, _), hasher) in file_runs.iter().zip(scratch_hashers.drain(..)) {
                    hashers[f_idx] = hasher;
                }
            }
            Self::SimdStates(states) => {
                if file_runs.len() == 1 {
                    let &(f_idx, start_slot, end_slot) = &file_runs[0];
                    let st = &mut states[f_idx];
                    for slot_idx in start_slot..end_slot {
                        let bytes = read_plan[slot_idx].bytes_to_read;
                        if bytes > 0 {
                            st.update(&batch[slot_idx].data[..bytes]);
                        }
                    }
                    return;
                }

                scratch_states.clear();
                for &(f_idx, _, _) in file_runs {
                    scratch_states.push(std::mem::take(&mut states[f_idx]));
                }

                let max_steps = file_runs.iter().map(|&(_, s, e)| e - s).max().unwrap_or(0);
                let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);

                for step in 0..max_steps {
                    let all_full_equal = file_runs.len() >= MIN_SIMD_FILE_STREAMS
                        && file_runs.iter().all(|&(_, s, e)| {
                            s + step < e && read_plan[s + step].bytes_to_read == chunk_len
                        });
                    if all_full_equal {
                        scratch_states
                            .par_chunks_mut(lanes)
                            .zip(file_runs.par_chunks(lanes))
                            .for_each(|(chunk_states, runs)| {
                                let count = runs.len();
                                let mut slice_refs = [&[][..]; 16];
                                for (j, &(_, s, _)) in runs.iter().enumerate() {
                                    slice_refs[j] = &batch[s + step].data[..chunk_len];
                                }
                                crate::checksum::md5mb::update_many_equal_len(
                                    chunk_states,
                                    &slice_refs[..count],
                                );
                            });
                    } else {
                        scratch_states
                            .par_iter_mut()
                            .zip(file_runs.par_iter())
                            .for_each(|(st, &(_, s, e))| {
                                let slot_idx = s + step;
                                if slot_idx < e {
                                    let bytes = read_plan[slot_idx].bytes_to_read;
                                    if bytes > 0 {
                                        st.update(&batch[slot_idx].data[..bytes]);
                                    }
                                }
                            });
                    }
                }

                for (&(f_idx, _, _), st) in file_runs.iter().zip(scratch_states.drain(..)) {
                    states[f_idx] = st;
                }
            }
        }
    }

    fn finalize_all(self) -> Vec<[u8; 16]> {
        match self {
            Self::PerFileHasher(hashers) => hashers
                .into_iter()
                .map(FileMd5Hasher::finalize_bytes)
                .collect(),
            Self::SimdStates(states) => states.into_iter().map(Md5State::finalize_bytes).collect(),
        }
    }
}

#[inline]
fn hash_single_chunk_batch_blocks(
    batch_checksums: &mut [(Md5Hash, Crc32Value)],
    active_slots: &[BatchInputSlot],
    chunk_len: usize,
) {
    let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
    batch_checksums[..active_slots.len()]
        .par_chunks_mut(lanes)
        .zip(active_slots.par_chunks(lanes))
        .for_each(|(out_chunk, slots)| {
            let count = slots.len();
            let mut slice_refs = [&[][..]; 16];
            for i in 0..count {
                slice_refs[i] = &slots[i].data[..chunk_len];
            }
            crate::checksum::md5mb::hash_many_equal_len_md5_and_crc(
                &slice_refs[..count],
                out_chunk,
            );
        });
}

/// Encode all source files into recovery blocks, streaming each completed recovery
/// chunk directly to pre-opened volume files while maintaining per-block MD5s and
/// computing source file/block hashes in bounded RAM.
///
/// Returns `(recovery_packet_headers, per_file_hash_states)`.
///
/// Reference: par2cmdline-turbo/src/par2creator.cpp ProcessData()
#[allow(clippy::too_many_arguments)] // All params are logically distinct; a param struct would add noise
fn encode_and_stream_recovery_files(
    source_files: &[SourceFileInfo],
    file_handles: &mut [std::fs::File],
    block_size: u64,
    chunk_size: usize,
    effective_batch_cap: usize,
    source_block_count: u32,
    base_values: &[u16],
    first_recovery_block: u32,
    recovery_set_id: RecoverySetId,
    recovery_targets: &[RecoveryWriteTarget],
    volume_writers: &VolumeWriterPool,
    memory_limit: usize,
    thread_count: usize,
    reporter: &dyn CreateReporter,
) -> CreateResult<(Vec<[u8; 68]>, Vec<FileHashState>)> {
    use crate::create::source_file::BlockChecksum;
    use crc32fast::Hasher as Crc32Hasher;
    use std::io::{Read, Seek};

    let recovery_count = recovery_targets.len();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(thread_count)
        .build()
        .map_err(|err| CreateError::Other(format!("failed to create thread pool: {err}")))?;

    let single_chunk_pass = (chunk_size as u64) >= block_size;
    let mut file_positions: Vec<u64> = vec![0; source_files.len()];
    let mut file_md5_states: Vec<FileMd5Hasher> =
        if cfg!(unix) && single_chunk_pass && thread_count > 1 {
            Vec::new()
        } else {
            (0..source_files.len())
                .map(|_| FileMd5Hasher::new())
                .collect()
        };

    // Per-file metadata: (block_count, global_block_offset)
    let mut file_block_meta: Vec<(u32, u32)> = Vec::with_capacity(source_files.len());
    for file in source_files {
        file_block_meta.push((file.block_count, file.global_block_offset));
    }

    let mut block_md5_states: Vec<Md5State> = if single_chunk_pass {
        Vec::new()
    } else {
        vec![Md5State::new(); source_block_count as usize]
    };
    let mut block_crc32_states: Vec<Crc32Hasher> = if single_chunk_pass {
        Vec::new()
    } else {
        (0..source_block_count as usize)
            .map(|_| Crc32Hasher::new())
            .collect()
    };
    let mut single_chunk_checksums: Vec<(Md5Hash, Crc32Value)> = if single_chunk_pass {
        vec![(Md5Hash::new([0; 16]), Crc32Value::new(0)); source_block_count as usize]
    } else {
        Vec::new()
    };

    #[cfg(unix)]
    let mut single_chunk_file_md5s = (single_chunk_pass && thread_count > 1)
        .then(|| SingleChunkFileMd5States::new(source_files.len()));

    let mut recovery_md5_states: Vec<FileMd5Hasher> = recovery_targets
        .iter()
        .map(|target| seed_recovery_packet_hasher(target.exponent, recovery_set_id))
        .collect();

    pool.install(|| {
        let mut backend = CreateRecoveryBackend::new(
            base_values,
            first_recovery_block,
            recovery_count,
            chunk_size,
        );
        let batch_cap = backend
            .batch_capacity()
            .min(effective_batch_cap)
            .min(source_block_count as usize)
            .max(1);
        let needs_double_buffer = (source_block_count as usize) > batch_cap;
        let mut cur_batch: Vec<BatchInputSlot> = (0..batch_cap)
            .map(|_| BatchInputSlot {
                source_idx: 0,
                data: AlignedVec::new_zeroed(chunk_size),
            })
            .collect();
        let mut next_batch: Vec<BatchInputSlot> = if needs_double_buffer {
            (0..batch_cap)
                .map(|_| BatchInputSlot {
                    source_idx: 0,
                    data: AlignedVec::new_zeroed(chunk_size),
                })
                .collect()
        } else {
            Vec::new()
        };

        // Allocate one reusable chunk scratch buffer per streaming output worker
        // upfront (capped to MAX_STREAM_WRITE_SLOTS to stay within planned memory_limit)
        // with zero per-chunk heap allocations.
        let write_worker_count = thread_count
            .min(recovery_count)
            .clamp(1, MAX_STREAM_WRITE_SLOTS);
        let mut write_bufs: Vec<Vec<u8>> = (0..write_worker_count)
            .map(|_| vec![0u8; chunk_size])
            .collect();
        #[cfg(unix)]
        let mut read_plan: Vec<(usize, u64, usize, bool)> = Vec::with_capacity(batch_cap);
        #[cfg(unix)]
        let mut single_chunk_scheduler = (single_chunk_pass && thread_count > 1)
            .then(|| SingleChunkBatchScheduler::new(&file_block_meta, batch_cap));
        #[cfg(unix)]
        let mut scratch_hashers: Vec<FileMd5Hasher> = Vec::with_capacity(batch_cap);
        #[cfg(unix)]
        let mut scratch_states: Vec<Md5State> = Vec::with_capacity(batch_cap);
        let mut batch_checksums: Vec<(Md5Hash, Crc32Value)> = if single_chunk_pass {
            vec![(Md5Hash::new([0; 16]), Crc32Value::new(0)); batch_cap]
        } else {
            Vec::new()
        };

        // Main chunk loop
        let mut block_offset = 0u64;
        while block_offset < block_size {
            let chunk_len = ((block_size - block_offset) as usize).min(chunk_size);
            backend.begin_chunk(chunk_len);

            let mut cur_file_idx = 0usize;
            let mut cur_block_in_file = 0u32;
            let mut cur_global_block_idx = 0usize;

            let mut fill_batch = |batch: &mut [BatchInputSlot]| -> CreateResult<usize> {
                #[cfg(unix)]
                if let (Some(scheduler), Some(file_md5s)) = (
                    single_chunk_scheduler.as_mut(),
                    single_chunk_file_md5s.as_mut(),
                ) {
                    let filled =
                        scheduler.plan_batch(batch, source_files, &file_block_meta, block_size);
                    if filled == 0 {
                        return Ok(0);
                    }
                    batch[..filled]
                        .par_iter_mut()
                        .zip(scheduler.read_plan[..filled].par_iter())
                        .try_for_each(|(slot, item)| {
                            let chunk = &mut slot.data[..chunk_len];
                            if item.bytes_to_read > 0 {
                                read_exact_at_full(
                                    &file_handles[item.f_idx],
                                    item.file_pos,
                                    &mut chunk[..item.bytes_to_read],
                                )
                                .map_err(|e| {
                                    CreateError::FileReadError {
                                        file: source_files[item.f_idx]
                                            .path
                                            .to_string_lossy()
                                            .to_string(),
                                        source: e,
                                    }
                                })?;
                            }
                            if item.bytes_to_read < chunk_len {
                                chunk[item.bytes_to_read..].fill(0);
                            }
                            Ok::<_, CreateError>(())
                        })?;

                    file_md5s.update_batch(
                        &batch[..filled],
                        &scheduler.read_plan[..filled],
                        &scheduler.file_runs,
                        chunk_len,
                        &mut scratch_hashers,
                        &mut scratch_states,
                    );
                    return Ok(filled);
                }

                #[cfg(unix)]
                if !single_chunk_pass && thread_count > 1 {
                    read_plan.clear();
                    let mut filled = 0usize;
                    while filled < batch.len() && cur_file_idx < source_files.len() {
                        let (block_count, _) = file_block_meta[cur_file_idx];
                        if cur_block_in_file >= block_count {
                            cur_file_idx += 1;
                            cur_block_in_file = 0;
                            continue;
                        }

                        let file = &source_files[cur_file_idx];
                        let block_idx = cur_block_in_file;
                        let global_idx = cur_global_block_idx;
                        cur_block_in_file += 1;
                        cur_global_block_idx += 1;

                        let bytes_to_read = block_bytes_at_offset(
                            file.size,
                            block_size,
                            block_idx,
                            block_count,
                            block_offset,
                            chunk_len,
                        );
                        let file_pos = block_idx as u64 * block_size + block_offset;

                        batch[filled].source_idx = global_idx;
                        read_plan.push((cur_file_idx, file_pos, bytes_to_read, block_count <= 1));
                        filled += 1;
                    }

                    if filled == 0 {
                        return Ok(0);
                    }

                    batch[..filled]
                        .par_iter_mut()
                        .zip(read_plan[..filled].par_iter())
                        .try_for_each(|(slot, &(f_idx, file_pos, bytes_to_read, _))| {
                            let chunk = &mut slot.data[..chunk_len];
                            if bytes_to_read > 0 {
                                read_exact_at_full(
                                    &file_handles[f_idx],
                                    file_pos,
                                    &mut chunk[..bytes_to_read],
                                )
                                .map_err(|e| {
                                    CreateError::FileReadError {
                                        file: source_files[f_idx]
                                            .path
                                            .to_string_lossy()
                                            .to_string(),
                                        source: e,
                                    }
                                })?;
                            }
                            if bytes_to_read < chunk_len {
                                chunk[bytes_to_read..].fill(0);
                            }
                            Ok::<_, CreateError>(())
                        })?;

                    for (slot, &(f_idx, _, bytes_to_read, is_single_block)) in
                        batch[..filled].iter().zip(read_plan[..filled].iter())
                    {
                        if is_single_block && bytes_to_read > 0 {
                            file_md5_states[f_idx].update(&slot.data[..bytes_to_read]);
                        }
                    }

                    return Ok(filled);
                }

                let mut filled = 0usize;
                while filled < batch.len() && cur_file_idx < source_files.len() {
                    let (block_count, _) = file_block_meta[cur_file_idx];
                    if cur_block_in_file >= block_count {
                        cur_file_idx += 1;
                        cur_block_in_file = 0;
                        continue;
                    }

                    let file = &source_files[cur_file_idx];
                    let block_idx = cur_block_in_file;
                    let global_idx = cur_global_block_idx;
                    cur_block_in_file += 1;
                    cur_global_block_idx += 1;

                    let bytes_to_read = block_bytes_at_offset(
                        file.size,
                        block_size,
                        block_idx,
                        block_count,
                        block_offset,
                        chunk_len,
                    );

                    let slot = &mut batch[filled];
                    slot.source_idx = global_idx;
                    let chunk = &mut slot.data[..chunk_len];

                    if bytes_to_read > 0 {
                        let file_pos = block_idx as u64 * block_size + block_offset;
                        if file_positions[cur_file_idx] != file_pos {
                            file_handles[cur_file_idx]
                                .seek(std::io::SeekFrom::Start(file_pos))
                                .map_err(|e| CreateError::FileReadError {
                                    file: file.path.to_string_lossy().to_string(),
                                    source: e,
                                })?;
                            file_positions[cur_file_idx] = file_pos;
                        }
                        file_handles[cur_file_idx]
                            .read_exact(&mut chunk[..bytes_to_read])
                            .map_err(|e| CreateError::FileReadError {
                                file: file.path.to_string_lossy().to_string(),
                                source: e,
                            })?;
                        file_positions[cur_file_idx] = file_pos + bytes_to_read as u64;

                        if single_chunk_pass || block_count <= 1 {
                            file_md5_states[cur_file_idx].update(&chunk[..bytes_to_read]);
                        }
                    }

                    if bytes_to_read < chunk_len {
                        chunk[bytes_to_read..].fill(0);
                    }

                    filled += 1;
                }
                Ok(filled)
            };

            let mut cur_len = fill_batch(&mut cur_batch)?;
            while cur_len > 0 {
                if single_chunk_pass {
                    let active_slots = &cur_batch[..cur_len];
                    if needs_double_buffer {
                        let (next_res, ((), ())) = rayon::join(
                            || fill_batch(&mut next_batch),
                            || {
                                rayon::join(
                                    || {
                                        hash_single_chunk_batch_blocks(
                                            &mut batch_checksums,
                                            active_slots,
                                            chunk_len,
                                        )
                                    },
                                    || backend.process_batch_slots(active_slots),
                                )
                            },
                        );
                        for (slot, &(md5, crc)) in
                            active_slots.iter().zip(&batch_checksums[..cur_len])
                        {
                            single_chunk_checksums[slot.source_idx] = (md5, crc);
                        }
                        cur_len = next_res?;
                        std::mem::swap(&mut cur_batch, &mut next_batch);
                    } else {
                        rayon::join(
                            || {
                                hash_single_chunk_batch_blocks(
                                    &mut batch_checksums,
                                    active_slots,
                                    chunk_len,
                                )
                            },
                            || backend.process_batch_slots(active_slots),
                        );
                        for (slot, &(md5, crc)) in
                            active_slots.iter().zip(&batch_checksums[..cur_len])
                        {
                            single_chunk_checksums[slot.source_idx] = (md5, crc);
                        }
                        cur_len = 0;
                    }
                } else {
                    let base_idx = cur_batch[0].source_idx;
                    let active_slots = &cur_batch[..cur_len];
                    let md5_slice = &mut block_md5_states[base_idx..base_idx + cur_len];
                    let crc_slice = &mut block_crc32_states[base_idx..base_idx + cur_len];
                    if needs_double_buffer {
                        let (next_res, ((), ())) = rayon::join(
                            || fill_batch(&mut next_batch),
                            || {
                                rayon::join(
                                    || {
                                        hash_batch_blocks(
                                            md5_slice,
                                            crc_slice,
                                            active_slots,
                                            chunk_len,
                                        )
                                    },
                                    || backend.process_batch_slots(active_slots),
                                )
                            },
                        );
                        cur_len = next_res?;
                        std::mem::swap(&mut cur_batch, &mut next_batch);
                    } else {
                        rayon::join(
                            || hash_batch_blocks(md5_slice, crc_slice, active_slots, chunk_len),
                            || backend.process_batch_slots(active_slots),
                        );
                        cur_len = 0;
                    }
                }
            }

            backend.flush_chunk();

            // Un-tile, hash, and stream each recovery block's chunk directly to its
            // volume file in parallel without materializing full recovery blocks in RAM.
            if recovery_count > 0 {
                let per_worker = recovery_count.div_ceil(write_worker_count);
                write_bufs
                    .par_iter_mut()
                    .zip(recovery_md5_states.par_chunks_mut(per_worker))
                    .enumerate()
                    .try_for_each(|(worker_idx, (buf, md5_chunk))| {
                        let start_r = worker_idx * per_worker;
                        let out_slice = &mut buf[..chunk_len];
                        for (local_i, md5_state) in md5_chunk.iter_mut().enumerate() {
                            let r_idx = start_r + local_i;
                            backend.finish_recovery_chunk_into(r_idx, out_slice);
                            md5_state.update(out_slice);
                            let target = recovery_targets[r_idx];
                            volume_writers
                                .write_all_at(
                                    target.vol_idx,
                                    target.data_offset + block_offset,
                                    out_slice,
                                )
                                .map_err(|e| packet_write_error("recovery packet", e))?;
                        }
                        Ok::<_, CreateError>(())
                    })?;
            }

            block_offset += chunk_len as u64;
            let progress =
                ((block_offset as f64 / block_size as f64) * recovery_count as f64) as u32;
            reporter.report_recovery_generation(
                progress.min(recovery_count as u32),
                recovery_count as u32,
            );
        }

        Ok::<_, CreateError>(())
    })?;

    // Finalize file MD5s and block checksums.
    // In multi-chunk mode (chunk_size < block_size), blocks of a multi-block file
    // are read in transposed chunk-major order, so hash multi-block files using
    // bounded sequential read buffers that stay within `memory_limit` (encoder
    // buffers above have already been dropped).
    let finalized_file_md5s: Vec<[u8; 16]> = if single_chunk_pass {
        #[cfg(unix)]
        if let Some(file_md5s) = single_chunk_file_md5s {
            file_md5s.finalize_all()
        } else {
            file_md5_states
                .into_iter()
                .map(FileMd5Hasher::finalize_bytes)
                .collect()
        }
        #[cfg(not(unix))]
        {
            file_md5_states
                .into_iter()
                .map(FileMd5Hasher::finalize_bytes)
                .collect()
        }
    } else {
        let (reread_buf_len, max_reread_workers) =
            plan_md5_reread_budget(memory_limit, thread_count);

        #[cfg(unix)]
        {
            let hash_file = |file_idx: usize,
                             file: &SourceFileInfo,
                             mut state: FileMd5Hasher,
                             buf: &mut [u8]|
             -> CreateResult<[u8; 16]> {
                let (block_count, _) = file_block_meta[file_idx];
                if block_count <= 1 {
                    return Ok(state.finalize_bytes());
                }
                let handle = &file_handles[file_idx];
                let mut offset = 0u64;
                let mut remaining = file.size;
                while remaining > 0 {
                    let to_read = remaining.min(buf.len() as u64) as usize;
                    read_exact_at_full(handle, offset, &mut buf[..to_read]).map_err(|e| {
                        CreateError::FileReadError {
                            file: file.path.to_string_lossy().to_string(),
                            source: e,
                        }
                    })?;
                    state.update(&buf[..to_read]);
                    offset = offset.saturating_add(to_read as u64);
                    remaining -= to_read as u64;
                }
                Ok(state.finalize_bytes())
            };

            if max_reread_workers <= 1 {
                let mut buf = vec![0u8; reread_buf_len];
                source_files
                    .iter()
                    .enumerate()
                    .zip(file_md5_states)
                    .map(|((file_idx, file), state)| hash_file(file_idx, file, state, &mut buf))
                    .collect::<CreateResult<Vec<[u8; 16]>>>()?
            } else {
                let run_parallel = || {
                    source_files
                        .par_iter()
                        .enumerate()
                        .zip(file_md5_states.into_par_iter())
                        .map_init(
                            || vec![0u8; reread_buf_len],
                            |buf, ((file_idx, file), state)| hash_file(file_idx, file, state, buf),
                        )
                        .collect::<CreateResult<Vec<[u8; 16]>>>()
                };
                if max_reread_workers < thread_count {
                    let reread_pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(max_reread_workers)
                        .build()
                        .map_err(|err| {
                            CreateError::Other(format!(
                                "failed to create MD5 reread thread pool: {err}"
                            ))
                        })?;
                    reread_pool.install(run_parallel)?
                } else {
                    pool.install(run_parallel)?
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = max_reread_workers;
            let mut buf = vec![0u8; reread_buf_len];
            source_files
                .iter()
                .enumerate()
                .zip(file_md5_states)
                .map(|((file_idx, file), mut state)| {
                    let (block_count, _) = file_block_meta[file_idx];
                    if block_count <= 1 {
                        return Ok(state.finalize_bytes());
                    }
                    let handle = &mut file_handles[file_idx];
                    handle.seek(std::io::SeekFrom::Start(0)).map_err(|e| {
                        CreateError::FileReadError {
                            file: file.path.to_string_lossy().to_string(),
                            source: e,
                        }
                    })?;
                    let mut remaining = file.size;
                    while remaining > 0 {
                        let to_read = remaining.min(buf.len() as u64) as usize;
                        handle.read_exact(&mut buf[..to_read]).map_err(|e| {
                            CreateError::FileReadError {
                                file: file.path.to_string_lossy().to_string(),
                                source: e,
                            }
                        })?;
                        state.update(&buf[..to_read]);
                        remaining -= to_read as u64;
                    }
                    Ok(state.finalize_bytes())
                })
                .collect::<CreateResult<Vec<[u8; 16]>>>()?
        }
    };

    let recovery_headers: Vec<[u8; 68]> = recovery_md5_states
        .into_iter()
        .zip(recovery_targets.iter())
        .map(|(hasher, target)| {
            assemble_recovery_slice_packet_header(
                target.exponent,
                block_size,
                recovery_set_id,
                hasher.finalize_bytes(),
            )
        })
        .collect();

    let mut hash_states: Vec<FileHashState> = Vec::with_capacity(source_files.len());
    let mut block_md5_iter = block_md5_states.into_iter();
    let mut block_crc32_iter = block_crc32_states.into_iter();
    let mut global_block_idx = 0usize;

    for (file_idx, file) in source_files.iter().enumerate() {
        let (block_count, g_offset) = file_block_meta[file_idx];
        let full_md5 = crate::domain::Md5Hash::new(finalized_file_md5s[file_idx]);

        let mut checksums = Vec::with_capacity(block_count as usize);
        if single_chunk_pass {
            for block_idx in 0..block_count {
                let (hash, crc32_val) = single_chunk_checksums[global_block_idx];
                let crc32 = crc32_val.as_u32();
                log::debug!(
                    "Block {}: MD5={:02x}{:02x}..., CRC32={:08x}",
                    global_block_idx,
                    hash.as_bytes()[0],
                    hash.as_bytes()[1],
                    crc32
                );
                checksums.push(BlockChecksum {
                    crc32,
                    hash,
                    global_index: g_offset + block_idx,
                });
                global_block_idx += 1;
            }
        } else {
            for block_idx in 0..block_count {
                let md5_bytes = block_md5_iter
                    .next()
                    .expect("block_md5_states length matches source_block_count")
                    .finalize_bytes();
                let crc32 = block_crc32_iter
                    .next()
                    .expect("block_crc32_states length matches source_block_count")
                    .finalize();

                log::debug!(
                    "Block {}: MD5={:02x}{:02x}..., CRC32={:08x}",
                    global_block_idx,
                    md5_bytes[0],
                    md5_bytes[1],
                    crc32
                );

                checksums.push(BlockChecksum {
                    crc32,
                    hash: crate::domain::Md5Hash::new(md5_bytes),
                    global_index: g_offset + block_idx,
                });
                global_block_idx += 1;
            }
        }

        reporter.report_file_hashing(file.packet_name(), file.size, file.size);

        hash_states.push(FileHashState {
            hash_16k: file.hash_16k,
            full_md5,
            file_id: file.file_id,
            block_count,
            global_block_offset: g_offset,
            block_checksums: checksums,
        });
    }

    Ok((recovery_headers, hash_states))
}

/// Populate `source_files` from the hash data computed during `encode_and_hash_files`.
fn finalize_file_hashes(
    hash_states: Vec<FileHashState>,
    source_files: &mut [SourceFileInfo],
) -> CreateResult<()> {
    for (file, state) in source_files.iter_mut().zip(hash_states) {
        file.hash_16k = state.hash_16k;
        file.hash = state.full_md5;
        file.file_id = state.file_id;
        file.block_count = state.block_count;
        file.global_block_offset = state.global_block_offset;
        file.block_checksums = state.block_checksums;
    }
    Ok(())
}

/// Main context for PAR2 creation
///
/// This structure manages the entire PAR2 creation process:
/// 1. Scanning and validating source files
/// 2. Computing optimal block size
/// 3. Hashing files and blocks
/// 4. Generating Reed-Solomon recovery blocks
/// 5. Writing PAR2 files
///
/// Reference: par2cmdline-turbo/src/par2creator.cpp Par2Creator::Process()
pub struct CreateContext {
    /// Configuration
    config: CreateConfig,

    /// Progress reporter
    reporter: Box<dyn CreateReporter>,

    /// Recovery set ID (generated from source files)
    recovery_set_id: Option<RecoverySetId>,

    /// Source file information
    source_files: Vec<SourceFileInfo>,

    /// Calculated block size (bytes)
    block_size: BlockSize,

    /// Total number of source blocks across all files
    source_block_count: u32,

    /// Number of recovery blocks to generate
    recovery_block_count: u32,

    /// Output PAR2 files created
    output_files: Vec<String>,
}

impl CreateContext {
    /// Create a new CreateContext
    ///
    /// Called by CreateContextBuilder after validation
    /// Performs initial setup: scans files, calculates block size and recovery count
    pub(super) fn new(
        config: CreateConfig,
        reporter: Box<dyn CreateReporter>,
    ) -> CreateResult<Self> {
        let mut context = CreateContext {
            config,
            reporter,
            recovery_set_id: None,
            source_files: Vec::new(),
            block_size: BlockSize::new(0),
            source_block_count: 0,
            recovery_block_count: 0,
            output_files: Vec::new(),
        };

        // Perform initial setup
        context.scan_source_files()?;
        context.calculate_block_size()?;
        context.calculate_recovery_blocks()?;

        Ok(context)
    }

    /// Execute the PAR2 creation process
    ///
    /// Streams recovery block chunks directly to volume files during encoding so
    /// peak RAM stays bounded by `memory_limit` even for 100 GiB+ datasets.
    ///
    /// Reference: par2cmdline-turbo/src/par2creator.cpp Par2Creator::Process()
    pub fn create(&mut self) -> CreateResult<()> {
        self.encode_and_write_par2_files()?;
        self.reporter.report_complete(&self.output_files);
        Ok(())
    }

    /// Scan source files and validate accessibility
    ///
    /// Reference: par2cmdline-turbo/src/par2creator.cpp OpenSourceFiles()
    fn scan_source_files(&mut self) -> CreateResult<()> {
        let total_files = self.config.source_files.len();

        for (index, path) in self.config.source_files.iter().enumerate() {
            self.reporter.report_scanning_files(
                index + 1,
                total_files,
                path.to_str().unwrap_or(""),
            );

            // Check file exists
            if !path.exists() {
                return Err(CreateError::FileNotFound(
                    path.to_string_lossy().to_string(),
                ));
            }

            // Get file metadata
            let metadata = get_metadata(path)?;

            let size = metadata.len();
            if size == 0 {
                continue;
            }

            let packet_name = self.packet_name_for_path(path)?;
            let source_info =
                SourceFileInfo::new_with_packet_name(path.clone(), packet_name, size, index);

            self.source_files.push(source_info);
        }

        // Validate we have at least some data
        let total_size: u64 = self.source_files.iter().map(|f| f.size).sum();
        if total_size == 0 {
            return Err(CreateError::EmptySourceFiles);
        }

        Ok(())
    }

    fn packet_base_path(&self) -> Cow<'_, Path> {
        match &self.config.base_path {
            Some(base_path) => Cow::Borrowed(base_path.as_path()),
            None => Cow::Owned(default_output_base_path(&self.config.output_name)),
        }
    }

    fn packet_name_for_path(&self, path: &Path) -> CreateResult<String> {
        let base_path = self.packet_base_path();
        let base_path = base_path.as_ref();

        if !base_path.as_os_str().is_empty() {
            if let Ok(relative) = path.strip_prefix(base_path) {
                return Ok(normalize_packet_path(relative));
            }

            if let (Ok(canonical_base), Ok(canonical_path)) = (
                std::fs::canonicalize(base_path),
                std::fs::canonicalize(path),
            ) {
                if let Ok(relative) = canonical_path.strip_prefix(&canonical_base) {
                    return Ok(normalize_packet_path(relative));
                }
            }
        }

        Ok(packet_name_from_path(path))
    }

    /// Calculate optimal block size based on source_block_count or total file size
    ///
    /// Reference: par2cmdline-turbo/src/commandline.cpp:1120-1245 ComputeBlockSize()
    fn calculate_block_size(&mut self) -> CreateResult<()> {
        // Reference: par2cmdline-turbo/src/commandline.cpp:1120-1123
        // If neither block_size nor source_block_count specified, default to 2000 blocks
        let target_block_count =
            if self.config.block_size.is_none() && self.config.source_block_count.is_none() {
                SourceBlockCount::new(2000)
            } else if let Some(count) = self.config.source_block_count {
                count
            } else {
                // block_size is specified, we'll use it directly below
                SourceBlockCount::new(0) // Won't be used
            };

        if let Some(block_size) = self.config.block_size {
            // User specified block size explicitly (-s option)
            // Reference: par2cmdline-turbo/src/par2creator.cpp:108
            self.block_size = BlockSize::new(block_size);
        } else {
            // Calculate block_size from target_block_count
            // Reference: par2cmdline-turbo/src/commandline.cpp:1147-1239
            let block_count = target_block_count.as_u64();
            let file_count = self.source_files.len() as u64;

            if block_count < file_count {
                return Err(CreateError::Other(format!(
                    "Block count ({}) cannot be smaller than the number of files ({})",
                    block_count, file_count
                )));
            }

            if block_count == file_count {
                // If block count equals file count, use size of largest file
                // Reference: par2cmdline-turbo/src/commandline.cpp:1158-1173
                let largest_filesize = self.source_files.iter().map(|f| f.size).max().unwrap_or(0);
                let block_size = (largest_filesize + 3) & !3; // Round up to multiple of 4
                self.block_size = BlockSize::new(block_size);
            } else {
                // Use binary search to find block size that results in target block count
                // Reference: par2cmdline-turbo/src/commandline.cpp:1175-1237

                // Calculate total size in 4-byte units (par2 uses 4-byte alignment)
                let total_size: u64 = self.source_files.iter().map(|f| f.size.div_ceil(4)).sum();

                if block_count > total_size {
                    // Too many blocks requested, use minimum size
                    self.block_size = BlockSize::new(4);
                } else {
                    // Binary search for block size
                    // Lower/upper bounds are in 4-byte units
                    let mut lower_bound = total_size / block_count;
                    let mut upper_bound =
                        (total_size + block_count - file_count - 1) / (block_count - file_count);

                    let mut size = 0u64;
                    let mut count = 0u64;

                    while lower_bound < upper_bound {
                        size = (lower_bound + upper_bound) / 2;

                        // Calculate how many blocks result from this size
                        count = 0;
                        for file in &self.source_files {
                            count += file.size.div_ceil(4).div_ceil(size);
                        }

                        if count > block_count {
                            lower_bound = size + 1;
                            if lower_bound >= upper_bound {
                                size = lower_bound;
                                // Recalculate count with final size
                                count = 0;
                                for file in &self.source_files {
                                    count += file.size.div_ceil(4).div_ceil(size);
                                }
                            }
                        } else {
                            upper_bound = size;
                        }
                    }

                    if count > 32768 {
                        return Err(CreateError::Other(format!(
                            "Error calculating block size. Block count cannot be higher than 32768 (got {})",
                            count
                        )));
                    } else if count == 0 {
                        return Err(CreateError::Other(
                            "Error calculating block size. Block count cannot be 0".to_string(),
                        ));
                    }

                    // Convert from 4-byte units to bytes
                    self.block_size = BlockSize::new(size * 4);
                }
            }
        }

        // Calculate total source block count with the determined block_size
        self.source_block_count = self
            .source_files
            .iter()
            .map(|f| f.calculate_block_count(self.block_size.as_u64()))
            .sum();

        Ok(())
    }

    /// Calculate number of recovery blocks to generate
    fn calculate_recovery_blocks(&mut self) -> CreateResult<()> {
        let recovery_blocks = if let Some(count) = self.config.recovery_block_count {
            // Explicit count specified
            count as u64
        } else if let Some(target_size) = self.config.recovery_target_size {
            self.calculate_recovery_blocks_for_target_size(target_size)?
        } else if let Some(percent) = self.config.redundancy_percentage {
            // Reference: par2cmdline-turbo/src/commandline.cpp ComputeRecoveryBlockCount()
            let count = (self.source_block_count as u64 * percent as u64 + 50) / 100;
            count.max(1)
        } else {
            return Err(CreateError::Other(
                "Must specify recovery block count, redundancy percentage, or target recovery size"
                    .to_string(),
            ));
        };

        self.recovery_block_count = self.checked_recovery_block_count(recovery_blocks)?;
        Ok(())
    }

    fn checked_recovery_block_count(&self, recovery_blocks: u64) -> CreateResult<u32> {
        if recovery_blocks > 65536 {
            return Err(CreateError::Other(
                "Too many recovery blocks requested".to_string(),
            ));
        }

        if self.config.first_recovery_block as u64 + recovery_blocks >= 65536 {
            return Err(CreateError::Other(
                "First recovery block number is too high".to_string(),
            ));
        }

        Ok(recovery_blocks as u32)
    }

    fn calculate_recovery_blocks_for_target_size(&self, target_size: u64) -> CreateResult<u64> {
        use super::file_naming::default_recovery_file_count_for_scheme;

        let overhead_per_recovery_file = self.source_block_count as u64 * 21;
        let recovery_packet_size = self.block_size.as_u64() + 70;
        let largest_file_size = self.source_files.iter().map(|f| f.size).max().unwrap_or(0);

        let recovery_file_count = if let Some(count) = self.config.recovery_file_count {
            count
        } else {
            let estimated_file_count = 15u64;
            let overhead = estimated_file_count * overhead_per_recovery_file;
            let estimated_recovery_blocks = if overhead > target_size {
                1
            } else {
                ((target_size - overhead) / recovery_packet_size)
                    .max(1)
                    .min(u32::MAX as u64) as u32
            };
            default_recovery_file_count_for_scheme(
                self.config.recovery_file_scheme,
                estimated_recovery_blocks,
                largest_file_size,
                self.block_size.as_u64(),
            )
        };

        let overhead = recovery_file_count as u64 * overhead_per_recovery_file;
        let recovery_blocks = if overhead > target_size {
            1
        } else {
            ((target_size - overhead) / recovery_packet_size)
                .max(1)
                .min(u32::MAX as u64)
        };

        Ok(recovery_blocks)
    }

    /// Pre-compute 16 KiB hashes, file IDs, block counts, and recovery set ID so
    /// volume files and streaming recovery packet MD5s can be initialized before
    /// the chunk encoding loop.
    fn open_sources_and_prepare_ids(
        &mut self,
    ) -> CreateResult<(Vec<std::fs::File>, RecoverySetId)> {
        use crate::checksum::compute_file_id;
        use std::io::{Read, Seek};

        let block_size = self.block_size.as_u64();
        let mut file_handles = Vec::with_capacity(self.source_files.len());
        let mut buf_16k = [0u8; 16 * 1024];
        let mut global_block_offset = 0u32;

        for file in &mut self.source_files {
            let mut handle = open_for_reading(&file.path)?;
            let to_read = file.size.min(buf_16k.len() as u64) as usize;
            if to_read > 0 {
                handle.read_exact(&mut buf_16k[..to_read]).map_err(|e| {
                    CreateError::FileReadError {
                        file: file.path.to_string_lossy().to_string(),
                        source: e,
                    }
                })?;
                handle.seek(std::io::SeekFrom::Start(0)).map_err(|e| {
                    CreateError::FileReadError {
                        file: file.path.to_string_lossy().to_string(),
                        source: e,
                    }
                })?;
            }
            let mut st = Md5State::new();
            st.update(&buf_16k[..to_read]);
            let hash_16k = st.finalize();
            let file_id = compute_file_id(&hash_16k, file.size, file.packet_name().as_bytes());
            let block_count = file.calculate_block_count(block_size);

            file.hash_16k = hash_16k;
            file.file_id = file_id;
            file.block_count = block_count;
            file.global_block_offset = global_block_offset;
            global_block_offset += block_count;
            file_handles.push(handle);
        }

        let set_id = generate_recovery_set_id(block_size, &self.source_files)?;
        self.recovery_set_id = Some(set_id);
        Ok((file_handles, set_id))
    }

    /// Generate Reed-Solomon recovery blocks, stream chunks directly to `.vol*.par2`
    /// files, and finalize critical packets + recovery packet headers.
    ///
    /// Reference: par2cmdline-turbo/src/par2creator.cpp ProcessData(), WriteCriticalPackets()
    fn encode_and_write_par2_files(&mut self) -> CreateResult<()> {
        use super::file_naming::{default_recovery_file_count_for_scheme, plan_recovery_files};
        use crate::reed_solomon::RecoveryBlockEncoder;
        use std::io::Write;

        let (mut file_handles, recovery_set_id) = self.open_sources_and_prepare_ids()?;

        // Determine output directory, base name, and volume layout up front so we
        // validate `overwrite_existing` before encoding and stream recovery chunks
        // straight to disk.
        let output_path = Path::new(&self.config.output_name);
        let output_dir = output_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let base_name = output_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output")
            .to_string();

        let index_path = output_dir.join(format!("{}.par2", base_name));
        let largest_file_size = self.source_files.iter().map(|f| f.size).max().unwrap_or(0);
        let file_count = {
            let default_count = default_recovery_file_count_for_scheme(
                self.config.recovery_file_scheme,
                self.recovery_block_count,
                largest_file_size,
                self.block_size.as_u64(),
            );
            self.config.recovery_file_count.unwrap_or(default_count)
        };
        let plan = if self.recovery_block_count == 0 {
            Vec::new()
        } else {
            let mut planned = plan_recovery_files(
                &base_name,
                file_count,
                self.recovery_block_count,
                self.config.first_recovery_block,
                self.config.recovery_file_scheme,
                largest_file_size,
                self.block_size.as_u64(),
            );
            let planned_blocks: u64 = planned.iter().map(|e| e.block_count as u64).sum();
            if planned_blocks != self.recovery_block_count as u64
                && self.config.recovery_file_scheme == RecoveryFileScheme::Limited
            {
                planned = plan_recovery_files(
                    &base_name,
                    file_count,
                    self.recovery_block_count,
                    self.config.first_recovery_block,
                    RecoveryFileScheme::Uniform,
                    largest_file_size,
                    self.block_size.as_u64(),
                );
            }
            planned
        };

        let volume_paths: Vec<PathBuf> = plan
            .iter()
            .map(|entry| output_dir.join(&entry.filename))
            .collect();
        let output_paths: Vec<&Path> = std::iter::once(index_path.as_path())
            .chain(volume_paths.iter().map(PathBuf::as_path))
            .collect();

        let mut unique_outputs: FxHashSet<&Path> = FxHashSet::default();
        for &path in &output_paths {
            if !unique_outputs.insert(path) {
                return Err(CreateError::Other(format!(
                    "volume plan produced duplicate output path: {}",
                    path.display()
                )));
            }
        }

        if !self.config.overwrite_existing {
            for path in &output_paths {
                if path.exists() {
                    return Err(CreateError::FileCreateError {
                        file: path.to_string_lossy().to_string(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::AlreadyExists,
                            "output file already exists",
                        ),
                    });
                }
            }
        }

        if self.recovery_block_count == 0 {
            self.reporter.report_scanning_files(
                0,
                0,
                "No recovery blocks to generate (redundancy = 0%)",
            );
            let block_size_u64 = self.block_size.as_u64();
            let block_size_usize = self.block_size.as_usize();
            let chunk_cap = block_size_usize.clamp(1, MULTI_CHUNK_MD5_BUF_BYTES);
            let mut buf = vec![0u8; chunk_cap];
            for (file, handle) in self.source_files.iter_mut().zip(file_handles.iter_mut()) {
                use crate::checksum::crc_zero_pad;
                use crate::create::source_file::BlockChecksum;
                use std::io::Read;

                let mut file_md5 = FileMd5Hasher::new();
                let mut checksums = Vec::with_capacity(file.block_count as usize);
                let mut file_remaining = file.size;
                for block_idx in 0..file.block_count {
                    let actual = file_remaining.min(block_size_u64) as usize;
                    let mut blk_md5 = FileMd5Hasher::new();
                    let mut blk_crc = crc32fast::Hasher::new();
                    let mut left = actual;
                    while left > 0 {
                        let want = left.min(buf.len());
                        handle.read_exact(&mut buf[..want]).map_err(|e| {
                            CreateError::FileReadError {
                                file: file.path.to_string_lossy().to_string(),
                                source: e,
                            }
                        })?;
                        file_md5.update(&buf[..want]);
                        blk_md5.update(&buf[..want]);
                        blk_crc.update(&buf[..want]);
                        left -= want;
                    }
                    let zero_pad = block_size_usize.saturating_sub(actual);
                    if zero_pad > 0 {
                        blk_md5.update_zero_pad(zero_pad);
                    }
                    let crc32 = if zero_pad > 0 {
                        crc_zero_pad(blk_crc.finalize(), zero_pad)
                    } else {
                        blk_crc.finalize()
                    };
                    checksums.push(BlockChecksum {
                        crc32,
                        hash: crate::domain::Md5Hash::new(blk_md5.finalize_bytes()),
                        global_index: file.global_block_offset + block_idx,
                    });
                    file_remaining = file_remaining.saturating_sub(actual as u64);
                }
                file.hash = crate::domain::Md5Hash::new(file_md5.finalize_bytes());
                file.block_checksums = checksums;
                self.reporter
                    .report_file_hashing(file.packet_name(), file.size, file.size);
            }
            let critical_bytes =
                serialize_critical_packets(recovery_set_id, block_size_u64, &self.source_files)?;
            let mut cleanup_guard = CreatedOutputGuard::new();
            let (staged_index_path, mut index_file) =
                create_staged_output_file(&index_path, &mut cleanup_guard)?;
            index_file
                .write_all(&critical_bytes)
                .and_then(|()| index_file.flush())
                .map_err(|e| CreateError::FileCreateError {
                    file: index_path.to_string_lossy().to_string(),
                    source: e,
                })?;
            drop(index_file);
            publish_staged_file(
                &staged_index_path,
                &index_path,
                self.config.overwrite_existing,
                &mut cleanup_guard,
            )?;
            cleanup_guard.commit();
            self.output_files
                .push(index_path.to_string_lossy().to_string());
            return Ok(());
        }

        let block_size_u64 = self.block_size.as_u64();
        let critical_len =
            compute_critical_packets_len(recovery_set_id, block_size_u64, &self.source_files)?;

        // Validate that the volume plan covers every requested recovery exponent
        // exactly once before creating or touching any output files.
        let recovery_count = self.recovery_block_count as usize;
        let mut target_slots: Vec<Option<RecoveryWriteTarget>> = vec![None; recovery_count];
        for (vol_idx, entry) in plan.iter().enumerate() {
            for i in 0..entry.block_count {
                let packet_exponent = entry.first_exponent.checked_add(i).ok_or_else(|| {
                    CreateError::Other("recovery exponent overflow in volume plan".to_string())
                })?;
                let local_idx = packet_exponent
                    .checked_sub(self.config.first_recovery_block)
                    .map(|v| v as usize)
                    .filter(|&idx| idx < recovery_count)
                    .ok_or_else(|| {
                        CreateError::Other(format!(
                            "volume plan assigned out-of-range recovery exponent {packet_exponent}"
                        ))
                    })?;
                if target_slots[local_idx].is_some() {
                    return Err(CreateError::Other(format!(
                        "volume plan assigned duplicate recovery exponent {packet_exponent}"
                    )));
                }
                let header_offset = critical_len + (i as u64) * (68 + block_size_u64);
                target_slots[local_idx] = Some(RecoveryWriteTarget {
                    vol_idx,
                    header_offset,
                    data_offset: header_offset + 68,
                    exponent: packet_exponent,
                });
            }
        }
        let recovery_targets: Vec<RecoveryWriteTarget> = target_slots
            .into_iter()
            .enumerate()
            .map(|(local_idx, slot)| {
                slot.ok_or_else(|| {
                    CreateError::Other(format!(
                        "volume plan omitted recovery exponent {}",
                        self.config.first_recovery_block + local_idx as u32
                    ))
                })
            })
            .collect::<CreateResult<_>>()?;

        // Stage every volume in an exclusively created sibling temporary file so a
        // failed overwrite never truncates an existing recovery set, and cap live
        // file descriptors when many volumes are created.
        let mut cleanup_guard = CreatedOutputGuard::new();
        let mut staged_volume_paths = Vec::with_capacity(volume_paths.len());
        let mut open_volume_files =
            Vec::with_capacity(volume_paths.len().min(MAX_OPEN_VOLUME_WRITERS));
        for vol_path in &volume_paths {
            let (staged_path, vol_file) = create_staged_output_file(vol_path, &mut cleanup_guard)?;
            staged_volume_paths.push(staged_path);
            if volume_paths.len() <= MAX_OPEN_VOLUME_WRITERS {
                open_volume_files.push(vol_file);
            } else {
                drop(vol_file);
            }
        }
        let volume_writers = VolumeWriterPool::new(staged_volume_paths.clone(), open_volume_files);

        let encoder =
            RecoveryBlockEncoder::new(self.block_size.as_usize(), self.source_block_count as usize);
        let memory_limit = self.config.memory_limit.unwrap_or(DEFAULT_MEMORY_LIMIT);
        let (planned_chunk_size, planned_batch_cap) = plan_create_chunk_and_batch(
            self.block_size.as_usize(),
            self.source_block_count as usize,
            recovery_count,
            memory_limit,
        );
        let chunk_size = ChunkSize::new(planned_chunk_size);

        self.reporter.report_scanning_files(
            0,
            recovery_count,
            &format!(
                "Processing files (chunk size: {} bytes)...",
                chunk_size.as_usize()
            ),
        );

        let (recovery_headers, hash_states) = encode_and_stream_recovery_files(
            &self.source_files,
            &mut file_handles,
            block_size_u64,
            chunk_size.as_usize(),
            planned_batch_cap,
            self.source_block_count,
            encoder.base_values(),
            self.config.first_recovery_block,
            recovery_set_id,
            &recovery_targets,
            &volume_writers,
            memory_limit,
            self.config.effective_threads(),
            self.reporter.as_ref(),
        )?;

        finalize_file_hashes(hash_states, &mut self.source_files)?;

        self.reporter.report_scanning_files(
            recovery_count,
            recovery_count,
            "Processing complete (hashes + recovery blocks)",
        );

        let critical_bytes =
            serialize_critical_packets(recovery_set_id, block_size_u64, &self.source_files)?;
        debug_assert_eq!(
            critical_bytes.len() as u64,
            critical_len,
            "serialized critical packet prefix length must match precomputed offset"
        );
        if critical_bytes.len() as u64 != critical_len {
            return Err(CreateError::Other(format!(
                "internal critical packet size mismatch: expected {}, got {}",
                critical_len,
                critical_bytes.len()
            )));
        }

        // Write staged index file: critical packets only, no recovery data.
        let (staged_index_path, mut index_file) =
            create_staged_output_file(&index_path, &mut cleanup_guard)?;
        index_file
            .write_all(&critical_bytes)
            .and_then(|()| index_file.flush())
            .map_err(|e| CreateError::FileCreateError {
                file: index_path.to_string_lossy().to_string(),
                source: e,
            })?;
        drop(index_file);

        // Finalize each staged volume file: write critical packets at offset 0 and each
        // finalized 68-byte recovery slice packet header at its reserved offset.
        for (vol_idx, entry) in plan.iter().enumerate() {
            let vol_path_str = volume_writers
                .path_for(vol_idx)
                .to_string_lossy()
                .to_string();
            volume_writers
                .write_all_at(vol_idx, 0, &critical_bytes)
                .map_err(|e| CreateError::FileCreateError {
                    file: vol_path_str.clone(),
                    source: e,
                })?;

            for i in 0..entry.block_count {
                let packet_exponent = entry.first_exponent + i;
                let local_idx = (packet_exponent - self.config.first_recovery_block) as usize;
                let target = recovery_targets[local_idx];
                debug_assert_eq!(target.vol_idx, vol_idx);
                volume_writers
                    .write_all_at(vol_idx, target.header_offset, &recovery_headers[local_idx])
                    .map_err(|e| packet_write_error("recovery packet", e))?;
            }

            volume_writers
                .flush_volume(vol_idx)
                .map_err(|e| CreateError::FileCreateError {
                    file: vol_path_str,
                    source: e,
                })?;
        }
        // Close all staged volume handles before publishing so rename/hard_link works
        // cleanly on platforms that disallow renaming open files.
        drop(volume_writers);

        publish_staged_file(
            &staged_index_path,
            &index_path,
            self.config.overwrite_existing,
            &mut cleanup_guard,
        )?;
        for (staged_vol, final_vol) in staged_volume_paths.iter().zip(volume_paths.iter()) {
            publish_staged_file(
                staged_vol,
                final_vol,
                self.config.overwrite_existing,
                &mut cleanup_guard,
            )?;
        }
        cleanup_guard.commit();

        self.output_files
            .push(index_path.to_string_lossy().to_string());
        for vol_path in volume_paths {
            self.output_files
                .push(vol_path.to_string_lossy().to_string());
        }

        Ok(())
    }

    /// Get the list of created output files
    pub fn output_files(&self) -> &[String] {
        &self.output_files
    }

    /// Get block size
    pub fn block_size(&self) -> u64 {
        self.block_size.as_u64()
    }

    /// Get recovery block count
    pub fn recovery_block_count(&self) -> u32 {
        self.recovery_block_count
    }

    /// Get source block count
    pub fn source_block_count(&self) -> u32 {
        self.source_block_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- calculate_chunk_size_impl ---

    #[test]
    fn chunk_size_returns_full_block_when_fits_in_memory() {
        // Small scenario: easily fits in 1GB
        let result = calculate_chunk_size_impl(4096, 10, 5, DEFAULT_MEMORY_LIMIT);
        assert_eq!(result, 4096);
    }

    #[test]
    fn chunk_size_reduces_when_exceeds_memory_limit() {
        // block_size=512MB, 4 source blocks, 4 recovery blocks
        // full_block_memory = 512MB * 8 = 4GB > 1GB
        let block_size = 512 * 1024 * 1024;
        let result = calculate_chunk_size_impl(block_size, 4, 4, DEFAULT_MEMORY_LIMIT);
        assert!(result < block_size);
        assert!(result > 0);
        // must be multiple of 4
        assert_eq!(result % 4, 0);
    }

    #[test]
    fn chunk_size_is_at_most_block_size() {
        let block_size = 1024;
        let result = calculate_chunk_size_impl(block_size, 10, 5, DEFAULT_MEMORY_LIMIT);
        assert!(result <= block_size);
    }

    #[test]
    fn chunk_size_aligned_to_4_bytes() {
        // Force chunking by using a giant block size
        let block_size = 768 * 1024 * 1024; // 768MB
        let result = calculate_chunk_size_impl(block_size, 10, 10, DEFAULT_MEMORY_LIMIT);
        assert_eq!(result % 4, 0);
    }

    #[test]
    fn chunk_size_uses_turbo_style_bounded_overhead() {
        let block_size = 8 * 1024 * 1024;
        let recovery_count = 2;
        let source_count = 1_000;
        let backend_batch_cap = CreateRecoveryBackend::active_batch_capacity();
        let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
        let stream_write_slots = recovery_count.min(MAX_STREAM_WRITE_SLOTS);
        let total_slots =
            recovery_count + staging_slots + stream_write_slots + backend_batch_cap * 2;
        let memory_limit = block_size * total_slots;

        let result =
            calculate_chunk_size_impl(block_size, source_count, recovery_count, memory_limit);

        assert_eq!(result, block_size);
    }

    #[test]
    fn chunk_size_budgets_stream_write_slots_in_full_block_checks() {
        let block_size = 8 * 1024 * 1024;
        let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
        // 1 source block + 1 recovery block + 1 write slot + staging_slots:
        // omitting the write slot must chunk; including it fits full-block mode.
        let required_slots = 1 + 1 + 1 + staging_slots;
        let under_budget = block_size * (required_slots - 1);
        let (chunk_under, _) = plan_create_chunk_and_batch(block_size, 1, 1, under_budget);
        assert!(chunk_under < block_size);
        let exact_budget = block_size * required_slots;
        let (chunk_exact, batch_exact) =
            plan_create_chunk_and_batch(block_size, 1, 1, exact_budget);
        assert_eq!(chunk_exact, block_size);
        assert_eq!(batch_exact, 1);
    }

    #[test]
    fn chunk_size_budgets_double_buffered_raw_batches() {
        let block_size = 1024 * 1024;
        let recovery_count = 3;
        let backend_batch_cap = CreateRecoveryBackend::active_batch_capacity();
        let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
        let stream_write_slots = recovery_count.min(MAX_STREAM_WRITE_SLOTS);
        let fixed_slots = recovery_count + staging_slots + stream_write_slots;
        let source_count = backend_batch_cap + 1;
        // 1 slot below full double-buffered batch shrinks batch_cap to keep full-block mode
        // while staying within memory_limit.
        let tight_limit = (fixed_slots + backend_batch_cap * 2 - 1) * block_size;
        let (chunk_size, eff_batch) =
            plan_create_chunk_and_batch(block_size, source_count, recovery_count, tight_limit);
        assert_eq!(chunk_size, block_size);
        assert!(eff_batch < backend_batch_cap);
        assert!(
            block_size * (fixed_slots + eff_batch * 2) <= tight_limit,
            "shrunk double-buffered batch must stay within memory limit"
        );

        // Below even a 1-slot double-buffered batch must split into chunks.
        let sub_min_limit = (fixed_slots + 1) * block_size;
        let result =
            calculate_chunk_size_impl(block_size, source_count, recovery_count, sub_min_limit);
        assert!(
            result < block_size,
            "budget below minimum double-buffered raw batch footprint must chunk"
        );
        assert_eq!(result % 4, 0);
    }

    #[cfg(not(feature = "fearless-simd"))]
    #[test]
    fn chunk_size_keeps_full_block_pass_for_large_gfni_blocks_within_1gib() {
        // 2,400 MiB (100 x 24 MiB source blocks), 2 recovery blocks, 1 GiB limit:
        // shrinking effective batch_cap keeps chunk_size == block_size (single-pass MD5).
        let block_size = 24 * 1024 * 1024;
        let (chunk_size, eff_batch) =
            plan_create_chunk_and_batch(block_size, 100, 2, DEFAULT_MEMORY_LIMIT);
        assert_eq!(chunk_size, block_size);
        let expected_min_batch = CreateRecoveryBackend::active_batch_capacity().min(16);
        assert!(eff_batch >= expected_min_batch);
        assert!(block_size * (2 + 2 + eff_batch * 2) <= DEFAULT_MEMORY_LIMIT);
    }

    #[test]
    fn chunk_size_respects_explicit_memory_limit() {
        let block_size = 1024;
        let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
        // Single batch (source_count = 2 <= backend_batch_cap) in multi-chunk mode:
        // 2 output tiles + staging_slots + 2 raw slots + 2 streaming write slots.
        let total_slots = 2 + staging_slots + 2 + 2;
        let memory_limit = total_slots * 16;
        let result = calculate_chunk_size_impl(block_size, 2, 2, memory_limit);
        assert_eq!(result, 16);
    }

    #[test]
    fn streaming_multi_chunk_create_matches_single_chunk_bytes_and_verifies() {
        let tmp = tempfile::tempdir().unwrap();
        let mut src_paths = Vec::new();
        for f_idx in 0..3usize {
            let path = tmp.path().join(format!("part_{f_idx}.bin"));
            let len = 4096 * 4 + f_idx * 777 + 131;
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(37 + f_idx * 13) ^ (i >> 5)) & 0xFF) as u8)
                .collect();
            std::fs::write(&path, data).unwrap();
            src_paths.push(path);
        }

        let single_dir = tmp.path().join("single");
        let multi_dir = tmp.path().join("multi");
        std::fs::create_dir_all(&single_dir).unwrap();
        std::fs::create_dir_all(&multi_dir).unwrap();

        let single_par2 = single_dir.join("set.par2");
        let multi_par2 = multi_dir.join("set.par2");

        let mut single_ctx = crate::create::CreateContextBuilder::new()
            .output_name(single_par2.to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths.clone())
            .block_size(4096)
            .recovery_block_count(6)
            .recovery_file_count(2)
            .thread_count(4)
            .quiet(true)
            .build()
            .unwrap();
        single_ctx.create().unwrap();

        // Force tiny memory_limit so chunk_size < block_size (exercises multi-chunk
        // parallel pread, streaming pwrite across multiple volumes, and parallel second-pass MD5).
        let mut multi_ctx = crate::create::CreateContextBuilder::new()
            .output_name(multi_par2.to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths)
            .block_size(4096)
            .recovery_block_count(6)
            .recovery_file_count(2)
            .memory_limit(16 * 1024)
            .thread_count(4)
            .quiet(true)
            .build()
            .unwrap();
        multi_ctx.create().unwrap();

        assert_eq!(
            single_ctx.output_files().len(),
            multi_ctx.output_files().len()
        );
        for (s_path, m_path) in single_ctx
            .output_files()
            .iter()
            .zip(multi_ctx.output_files().iter())
        {
            let s_bytes = std::fs::read(s_path).unwrap();
            let m_bytes = std::fs::read(m_path).unwrap();
            assert_eq!(
                s_bytes, m_bytes,
                "multi-chunk streaming output {m_path} must be byte-for-byte identical to single-chunk {s_path}"
            );
        }
    }

    #[test]
    fn zero_recovery_blocks_writes_valid_index_with_real_hashes_and_checksums() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("only_index.bin");
        let par2 = tmp.path().join("only_index.par2");
        let data: Vec<u8> = (0..(4096 * 2 + 517))
            .map(|i| ((i * 29 + 7) % 256) as u8)
            .collect();
        std::fs::write(&src, &data).unwrap();

        let mut ctx = crate::create::CreateContextBuilder::new()
            .output_name(par2.to_str().unwrap())
            .source_files(vec![src.clone()])
            .block_size(4096)
            .recovery_block_count(0)
            .quiet(true)
            .build()
            .unwrap();
        ctx.create().unwrap();

        assert_eq!(ctx.output_files().len(), 1);
        let packet_set = crate::par2_files::load_par2_packets(&[par2], true, false);
        let fd = packet_set
            .packets
            .iter()
            .find_map(|p| match p {
                crate::Packet::FileDescription(fd) => Some(fd),
                _ => None,
            })
            .expect("FileDescription packet present");
        let expected_full = crate::checksum::compute_md5(&data);
        assert_eq!(fd.md5_hash, expected_full);

        let ifsc = packet_set
            .packets
            .iter()
            .find_map(|p| match p {
                crate::Packet::InputFileSliceChecksum(p) => Some(p),
                _ => None,
            })
            .expect("IFSC packet present");
        assert_eq!(ifsc.slice_checksums.len(), 3);
        let mut padded_tail = vec![0u8; 4096];
        padded_tail[..517].copy_from_slice(&data[8192..]);
        let expected_slices: [&[u8]; 3] = [&data[0..4096], &data[4096..8192], &padded_tail];
        for (idx, ((actual_md5, actual_crc), slice)) in ifsc
            .slice_checksums
            .iter()
            .zip(expected_slices.iter())
            .enumerate()
        {
            assert_eq!(
                *actual_md5,
                crate::checksum::compute_md5(slice),
                "slice {idx} MD5 mismatch"
            );
            assert_eq!(
                *actual_crc,
                crate::checksum::compute_crc32(slice),
                "slice {idx} CRC32 mismatch"
            );
        }
    }

    #[test]
    fn limited_scheme_single_volume_with_extra_recovery_blocks_writes_all_valid_exponents() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("two_blocks.bin");
        let par2 = tmp.path().join("two_blocks.par2");
        let data: Vec<u8> = (0usize..(4096 * 2))
            .map(|i| ((i.wrapping_mul(19) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        std::fs::write(&src, &data).unwrap();

        let mut ctx = crate::create::CreateContextBuilder::new()
            .output_name(par2.to_str().unwrap())
            .source_files(vec![src])
            .block_size(4096)
            .recovery_block_count(3)
            .recovery_file_count(1)
            .recovery_file_scheme(RecoveryFileScheme::Limited)
            .thread_count(1)
            .quiet(true)
            .build()
            .unwrap();
        ctx.create().unwrap();

        let par2_paths: Vec<PathBuf> = ctx.output_files().iter().map(PathBuf::from).collect();
        let packet_set = crate::par2_files::load_par2_packets(&par2_paths, true, false);
        let mut exponents: Vec<u32> = packet_set
            .packets
            .iter()
            .filter_map(|p| match p {
                crate::Packet::RecoverySlice(rs) => Some(rs.exponent),
                _ => None,
            })
            .collect();
        exponents.sort_unstable();
        assert_eq!(exponents, vec![0, 1, 2]);
    }

    #[test]
    fn many_volumes_exceeding_open_fd_cap_succeeds_and_verifies() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("many_vols.bin");
        let par2 = tmp.path().join("many_vols.par2");
        // 1-block source file + default Limited naming produces 1 recovery block per
        // volume, exceeding MAX_OPEN_VOLUME_WRITERS (64) without hitting explicit count caps.
        let data: Vec<u8> = (0..256).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        std::fs::write(&src, &data).unwrap();

        let vol_count = (MAX_OPEN_VOLUME_WRITERS + 6) as u32;
        let mut ctx = crate::create::CreateContextBuilder::new()
            .output_name(par2.to_str().unwrap())
            .source_files(vec![src])
            .block_size(256)
            .recovery_block_count(vol_count)
            .recovery_file_scheme(RecoveryFileScheme::Limited)
            .thread_count(2)
            .quiet(true)
            .build()
            .unwrap();
        ctx.create().unwrap();
        assert_eq!(ctx.output_files().len(), vol_count as usize + 1);

        let par2_paths: Vec<PathBuf> = ctx.output_files().iter().map(PathBuf::from).collect();
        let packet_set = crate::par2_files::load_par2_packets(&par2_paths, true, false);
        let rec_count = packet_set
            .packets
            .iter()
            .filter(|p| matches!(p, crate::Packet::RecoverySlice(_)))
            .count();
        assert_eq!(rec_count, vol_count as usize);
    }

    #[cfg(not(feature = "fearless-simd"))]
    #[test]
    fn chunk_size_fits_single_pass_for_direct_slot_backends() {
        // 576 MiB (24 x 24 MiB source blocks), 3 recovery blocks, 1 GiB limit:
        // direct-slot backends need 3 + 32 = 35 slots (840 MiB <= 1 GiB) and must not split.
        let block_size = 24 * 1024 * 1024;
        let result = calculate_chunk_size_impl(block_size, 24, 3, DEFAULT_MEMORY_LIMIT);
        assert_eq!(result, block_size);
    }

    #[test]
    fn recovery_slice_packet_writer_streams_borrowed_data() {
        let set_id = RecoverySetId::new([0xAB; 16]);
        let recovery_data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut bytes = Vec::new();

        write_recovery_slice_packet(&mut bytes, 7, &recovery_data, set_id).unwrap();

        assert_eq!(&bytes[0..8], crate::packets::MAGIC_BYTES);
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        assert_eq!(length as usize, bytes.len());
        assert_eq!(&bytes[32..48], set_id.as_bytes());
        assert_eq!(&bytes[48..64], RECOVERY_PACKET_TYPE);
        assert_eq!(u32::from_le_bytes(bytes[64..68].try_into().unwrap()), 7);
        assert_eq!(&bytes[68..], recovery_data.as_slice());

        let expected_md5 = crate::checksum::compute_md5_bytes(&bytes[32..]);
        assert_eq!(&bytes[16..32], expected_md5.as_slice());
    }

    #[test]
    fn create_uses_actual_first_recovery_block_exponent_for_parity_data() {
        let tmp = tempfile::tempdir().unwrap();
        let source_path = tmp.path().join("data.bin");
        let par2_path = tmp.path().join("data.par2");
        let data = vec![1u8, 0, 2, 0, 3, 0, 4, 0];
        std::fs::write(&source_path, &data).unwrap();

        let mut ctx = crate::create::CreateContextBuilder::new()
            .output_name(par2_path.to_str().unwrap())
            .source_files(vec![source_path])
            .block_size(4)
            .recovery_block_count(1)
            .first_recovery_block(7)
            .quiet(true)
            .build()
            .unwrap();

        ctx.create().unwrap();

        let par2_files: Vec<std::path::PathBuf> = ctx
            .output_files()
            .iter()
            .map(std::path::PathBuf::from)
            .collect();
        let packet_set = crate::par2_files::load_par2_packets(&par2_files, true, false);
        let recovery_packet = packet_set
            .packets
            .iter()
            .find_map(|packet| match packet {
                crate::Packet::RecoverySlice(recovery) => Some(recovery),
                _ => None,
            })
            .expect("recovery packet should be written");

        let encoder = crate::reed_solomon::RecoveryBlockEncoder::new(4, 2);
        let expected = encoder
            .encode_recovery_block(7, &[&data[0..4], &data[4..8]])
            .unwrap();

        assert_eq!(recovery_packet.exponent, 7);
        assert_eq!(recovery_packet.recovery_data, expected);
    }

    // --- calculate_chunk_size (method) via CreateContextBuilder ---

    #[test]
    fn calculate_chunk_size_method_respects_block_size() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("t.dat");
        std::fs::write(&path, b"hello").unwrap();

        let ctx = crate::create::CreateContextBuilder::new()
            .output_name("out.par2")
            .source_files(vec![path])
            .block_size(4096)
            .recovery_block_count(2)
            .build()
            .unwrap();

        // 4096 * (2 + small_source_count) << 1GB, so chunk = full block
        assert_eq!(ctx.block_size(), 4096);
    }

    #[test]
    fn duplicate_volume_paths_rejected_without_leaving_outputs_and_guard_rolls_back_published() {
        use std::io::Write;
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("dup.bin");
        let par2 = tmp.path().join("dup.par2");
        std::fs::write(&src, vec![0x5Au8; 1024]).unwrap();

        // recovery_file_count (4) > recovery_block_count (2) emits duplicate *.volN+0.par2 paths.
        let mut ctx = crate::create::CreateContextBuilder::new()
            .output_name(par2.to_str().unwrap())
            .source_files(vec![src])
            .block_size(256)
            .recovery_block_count(2)
            .recovery_file_count(4)
            .recovery_file_scheme(RecoveryFileScheme::Uniform)
            .quiet(true)
            .build()
            .unwrap();
        assert!(ctx.create().is_err());
        assert!(!par2.exists(), "rejected plan must not leave index file");

        // Verify CreatedOutputGuard removes already-published non-overwrite files if a later publish fails.
        let out1 = tmp.path().join("published_1.par2");
        let out2 = tmp.path().join("published_2.par2");
        std::fs::write(&out2, b"preexisting").unwrap();
        {
            let mut guard = CreatedOutputGuard::new();
            let (s1, mut f1) = create_staged_output_file(&out1, &mut guard).unwrap();
            f1.write_all(b"one").unwrap();
            drop(f1);
            let (s2, mut f2) = create_staged_output_file(&out2, &mut guard).unwrap();
            f2.write_all(b"two").unwrap();
            drop(f2);
            publish_staged_file(&s1, &out1, false, &mut guard).unwrap();
            assert!(out1.exists());
            assert!(publish_staged_file(&s2, &out2, false, &mut guard).is_err());
            // guard drops without commit -> must delete out1 and s2, preserving preexisting out2.
        }
        assert!(
            !out1.exists(),
            "guard must roll back published non-overwrite file"
        );
        assert_eq!(std::fs::read(&out2).unwrap(), b"preexisting");
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_plan_md5_reread_budget_stays_within_memory_limit(
                memory_limit in 1usize..=(64 * 1024 * 1024),
                threads in 1usize..=64,
            ) {
                let (buf_len, workers) = plan_md5_reread_budget(memory_limit, threads);
                prop_assert!(buf_len >= 1 && buf_len <= MULTI_CHUNK_MD5_BUF_BYTES);
                prop_assert!(workers >= 1 && workers <= threads);
                prop_assert!(buf_len.saturating_mul(workers) <= memory_limit);
            }

            #[test]
            fn prop_plan_create_chunk_and_batch_respects_budget_and_alignment(
                block_words in 1usize..=(16 * 1024 * 1024),
                source_blocks in 1usize..=10_000,
                recovery_blocks in 1usize..=256,
                memory_kib in 16usize..=(4 * 1024 * 1024),
            ) {
                let block_size = block_words * 4;
                let memory_limit = memory_kib * 1024;
                let (chunk_size, batch_cap) = plan_create_chunk_and_batch(
                    block_size,
                    source_blocks,
                    recovery_blocks,
                    memory_limit,
                );

                let backend_batch_cap = CreateRecoveryBackend::active_batch_capacity();
                let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
                let stream_write_slots = recovery_blocks.min(MAX_STREAM_WRITE_SLOTS);
                let max_batch_cap = backend_batch_cap.min(source_blocks).max(1);
                let slots_for = |cap: usize| -> usize {
                    let raw = if source_blocks > cap {
                        cap.saturating_mul(2)
                    } else {
                        cap
                    };
                    recovery_blocks
                        .saturating_add(staging_slots)
                        .saturating_add(stream_write_slots)
                        .saturating_add(raw)
                        .max(1)
                };

                prop_assert!(chunk_size >= 4);
                prop_assert!(chunk_size <= block_size.min(MAX_CREATE_CHUNK_SIZE));
                prop_assert_eq!(chunk_size % 4, 0);
                prop_assert!(batch_cap >= 1 && batch_cap <= max_batch_cap);

                let used_slots = slots_for(batch_cap);
                if chunk_size > 4 {
                    prop_assert!(
                        chunk_size.saturating_mul(used_slots) <= memory_limit,
                        "planned chunk_size ({chunk_size}) * slots ({used_slots}) exceeded memory_limit ({memory_limit})"
                    );
                }

                if block_size.saturating_mul(slots_for(max_batch_cap)) <= memory_limit {
                    prop_assert_eq!(chunk_size, block_size.min(MAX_CREATE_CHUNK_SIZE));
                    prop_assert_eq!(batch_cap, max_batch_cap);
                }
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(16))]

            #[test]
            fn prop_multi_chunk_streaming_create_matches_single_chunk_byte_for_byte(
                file_sizes in prop::collection::vec(1usize..=8192, 1..=3),
                block_words in 16usize..=512,
                recovery_blocks in 1u32..=6,
                scheme_idx in 0u8..3,
                rec_files in 1u32..=3,
                threads in 1u32..=4,
                seed in any::<u64>(),
            ) {
                let block_size = (block_words * 4) as u64;
                let scheme = match scheme_idx {
                    0 => RecoveryFileScheme::Uniform,
                    1 => RecoveryFileScheme::Variable,
                    _ => RecoveryFileScheme::Limited,
                };
                let rec_file_count = rec_files.min(recovery_blocks);

                let tmp = tempfile::tempdir().unwrap();
                let mut prng = seed ^ 0x517C_C1B7_2722_0A95;
                let mut src_paths = Vec::with_capacity(file_sizes.len());
                for (f_idx, &len) in file_sizes.iter().enumerate() {
                    let path = tmp.path().join(format!("prop_{f_idx}.bin"));
                    let data: Vec<u8> = (0..len)
                        .map(|_| {
                            prng ^= prng << 13;
                            prng ^= prng >> 7;
                            prng ^= prng << 17;
                            (prng & 0xFF) as u8
                        })
                        .collect();
                    std::fs::write(&path, data).unwrap();
                    src_paths.push(path);
                }

                let single_dir = tmp.path().join("single");
                let multi_dir = tmp.path().join("multi");
                std::fs::create_dir_all(&single_dir).unwrap();
                std::fs::create_dir_all(&multi_dir).unwrap();

                let single_par2 = single_dir.join("set.par2");
                let multi_par2 = multi_dir.join("set.par2");

                let mut single_ctx = crate::create::CreateContextBuilder::new()
                    .output_name(single_par2.to_str().unwrap())
                    .base_path(tmp.path().to_path_buf())
                    .source_files(src_paths.clone())
                    .block_size(block_size)
                    .recovery_block_count(recovery_blocks)
                    .recovery_file_count(rec_file_count)
                    .recovery_file_scheme(scheme)
                    .thread_count(threads)
                    .quiet(true)
                    .build()
                    .unwrap();
                single_ctx.create().unwrap();

                // Force multi-chunk streaming with a tiny memory budget.
                let mut multi_ctx = crate::create::CreateContextBuilder::new()
                    .output_name(multi_par2.to_str().unwrap())
                    .base_path(tmp.path().to_path_buf())
                    .source_files(src_paths)
                    .block_size(block_size)
                    .recovery_block_count(recovery_blocks)
                    .recovery_file_count(rec_file_count)
                    .recovery_file_scheme(scheme)
                    .memory_limit(4096)
                    .thread_count(threads)
                    .quiet(true)
                    .build()
                    .unwrap();
                multi_ctx.create().unwrap();

                prop_assert_eq!(single_ctx.output_files().len(), multi_ctx.output_files().len());
                for (s_path, m_path) in single_ctx
                    .output_files()
                    .iter()
                    .zip(multi_ctx.output_files().iter())
                {
                    prop_assert_eq!(std::fs::read(s_path).unwrap(), std::fs::read(m_path).unwrap());
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn single_chunk_batch_scheduler_covers_all_blocks_in_ascending_file_order() {
        let block_size = 1024u64;
        let sizes = [500usize, 1024, 3500, 1024 * 20 + 7, 4096, 1024 * 9 + 1];
        let mut source_files = Vec::new();
        let mut file_block_meta = Vec::new();
        let mut global_offset = 0u32;
        for (idx, &size) in sizes.iter().enumerate() {
            let mut info = SourceFileInfo::new_with_packet_name(
                PathBuf::from(format!("f_{idx}.bin")),
                format!("f_{idx}.bin"),
                size as u64,
                idx,
            );
            let block_count = info.calculate_block_count(block_size);
            info.block_count = block_count;
            info.global_block_offset = global_offset;
            file_block_meta.push((block_count, global_offset));
            global_offset += block_count;
            source_files.push(info);
        }

        for batch_cap in [1usize, 3, 4, 6, 12, 64] {
            let mut scheduler = SingleChunkBatchScheduler::new(&file_block_meta, batch_cap);
            let mut batch: Vec<BatchInputSlot> = (0..batch_cap)
                .map(|_| BatchInputSlot {
                    source_idx: 0,
                    data: AlignedVec::new_zeroed(block_size as usize),
                })
                .collect();

            let mut seen = vec![false; global_offset as usize];
            let mut next_expected_in_file = vec![0u32; sizes.len()];

            loop {
                let filled =
                    scheduler.plan_batch(&mut batch, &source_files, &file_block_meta, block_size);
                if filled == 0 {
                    break;
                }
                let mut covered_slots = 0usize;
                for &(f_idx, start_slot, end_slot) in &scheduler.file_runs {
                    assert_eq!(start_slot, covered_slots);
                    assert!(end_slot > start_slot);
                    for slot in &batch[start_slot..end_slot] {
                        let global_idx = slot.source_idx;
                        assert!(!seen[global_idx], "duplicate global block {global_idx}");
                        seen[global_idx] = true;

                        let expected_global =
                            (file_block_meta[f_idx].1 + next_expected_in_file[f_idx]) as usize;
                        assert_eq!(
                            global_idx, expected_global,
                            "out-of-order block for file {f_idx}"
                        );
                        next_expected_in_file[f_idx] += 1;
                    }
                    covered_slots = end_slot;
                }
                assert_eq!(covered_slots, filled);
            }

            assert!(seen.into_iter().all(|v| v), "missing scheduled block");
            for (f_idx, &(block_count, _)) in file_block_meta.iter().enumerate() {
                assert_eq!(next_expected_in_file[f_idx], block_count);
            }
        }
    }

    #[test]
    fn single_chunk_multifile_parallel_matches_single_thread_and_verifies() {
        let tmp = tempfile::tempdir().unwrap();
        let block_size = 4096u64;
        // 16 files totaling >70 blocks so both active_files >= batch_cap (on 12/16/64 caps)
        // and double-buffered multi-batch rounds are exercised.
        let mut src_paths = Vec::with_capacity(16);
        for f_idx in 0..16usize {
            let path = tmp.path().join(format!("multi_{f_idx:02}.bin"));
            let len = match f_idx % 4 {
                0 => 4096 * 6,
                1 => 4096 * 5 + 317 + f_idx * 19,
                2 => 4096 * 3 + 1,
                _ => 4096 + 123,
            };
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(31 + f_idx * 7) ^ (i >> 4) ^ (i >> 12)) & 0xFF) as u8)
                .collect();
            std::fs::write(&path, data).unwrap();
            src_paths.push(path);
        }

        let dir_t1 = tmp.path().join("t1");
        let dir_t4 = tmp.path().join("t4");
        std::fs::create_dir_all(&dir_t1).unwrap();
        std::fs::create_dir_all(&dir_t4).unwrap();

        let par2_t1 = dir_t1.join("set.par2");
        let par2_t4 = dir_t4.join("set.par2");

        let mut ctx_t1 = crate::create::CreateContextBuilder::new()
            .output_name(par2_t1.to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths.clone())
            .block_size(block_size)
            .recovery_block_count(10)
            .recovery_file_count(3)
            .thread_count(1)
            .quiet(true)
            .build()
            .unwrap();
        ctx_t1.create().unwrap();

        let mut ctx_t4 = crate::create::CreateContextBuilder::new()
            .output_name(par2_t4.to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths)
            .block_size(block_size)
            .recovery_block_count(10)
            .recovery_file_count(3)
            .thread_count(4)
            .quiet(true)
            .build()
            .unwrap();
        ctx_t4.create().unwrap();

        assert_eq!(ctx_t1.output_files().len(), ctx_t4.output_files().len());
        for (p1, p4) in ctx_t1
            .output_files()
            .iter()
            .zip(ctx_t4.output_files().iter())
        {
            assert_eq!(
                std::fs::read(p1).unwrap(),
                std::fs::read(p4).unwrap(),
                "parallel single-chunk output {p4} must match single-thread {p1}"
            );
        }

        let par2_paths: Vec<PathBuf> = ctx_t4.output_files().iter().map(PathBuf::from).collect();
        let packet_set = crate::par2_files::load_par2_packets(&par2_paths, true, false);
        let verify_config = crate::verify::VerificationConfig::default();
        let reporter = crate::reporters::SilentVerificationReporter;
        let verify_res = crate::verify::comprehensive_verify_files(
            packet_set,
            &verify_config,
            &reporter,
            tmp.path(),
        );
        assert_eq!(
            verify_res.present_file_count,
            16,
            "present={} missing={} corrupted={} renamed={} missing_blocks={} files={:?}",
            verify_res.present_file_count,
            verify_res.missing_file_count,
            verify_res.corrupted_file_count,
            verify_res.renamed_file_count,
            verify_res.missing_block_count,
            verify_res
                .files
                .iter()
                .map(|f| (&f.file_name, &f.status, f.blocks_available, f.total_blocks))
                .collect::<Vec<_>>()
        );
        assert_eq!(verify_res.missing_file_count, 0);
        assert_eq!(verify_res.corrupted_file_count, 0);
        assert_eq!(verify_res.missing_block_count, 0);
        assert!(verify_res.repair_possible);
    }

    #[test]
    fn single_chunk_multifile_edge_cases_match_single_thread_and_repair() {
        let tmp = tempfile::tempdir().unwrap();
        let work_dir = tmp.path().join("files");
        std::fs::create_dir_all(&work_dir).unwrap();

        // Non-64-byte-aligned block size (multiple of 4) with small files,
        // empty (0-byte) file, and multi-block files.
        let block_size = 4100u64;
        let file_specs: [(&str, usize); 11] = [
            ("empty.bin", 0),
            ("one_byte.bin", 1),
            ("sub_64.bin", 63),
            ("exact_64.bin", 64),
            ("over_64.bin", 65),
            ("exact_block.bin", 4100),
            ("over_block.bin", 4101),
            ("under_16k.bin", 16383),
            ("exact_16k.bin", 16384),
            ("over_16k.bin", 16385),
            ("multi_block.bin", 4100 * 7 + 555),
        ];

        let mut src_paths = Vec::new();
        let mut original_multi = Vec::new();
        for (idx, &(name, size)) in file_specs.iter().enumerate() {
            let path = work_dir.join(name);
            let data: Vec<u8> = (0..size)
                .map(|i| ((i.wrapping_mul(43 + idx * 11) ^ (i >> 3)) & 0xFF) as u8)
                .collect();
            if name == "multi_block.bin" {
                original_multi = data.clone();
            }
            std::fs::write(&path, data).unwrap();
            src_paths.push(path);
        }

        let dir_t1 = tmp.path().join("t1");
        let dir_t4 = tmp.path().join("t4");
        std::fs::create_dir_all(&dir_t1).unwrap();
        std::fs::create_dir_all(&dir_t4).unwrap();

        let mut ctx_t1 = crate::create::CreateContextBuilder::new()
            .output_name(dir_t1.join("edge.par2").to_str().unwrap())
            .base_path(work_dir.clone())
            .source_files(src_paths.clone())
            .block_size(block_size)
            .recovery_block_count(10)
            .recovery_file_count(2)
            .thread_count(1)
            .quiet(true)
            .build()
            .unwrap();
        ctx_t1.create().unwrap();

        let mut ctx_t4 = crate::create::CreateContextBuilder::new()
            .output_name(dir_t4.join("edge.par2").to_str().unwrap())
            .base_path(work_dir.clone())
            .source_files(src_paths)
            .block_size(block_size)
            .recovery_block_count(10)
            .recovery_file_count(2)
            .thread_count(4)
            .quiet(true)
            .build()
            .unwrap();
        ctx_t4.create().unwrap();

        assert_eq!(ctx_t1.output_files().len(), ctx_t4.output_files().len());
        for (p1, p4) in ctx_t1
            .output_files()
            .iter()
            .zip(ctx_t4.output_files().iter())
        {
            assert_eq!(std::fs::read(p1).unwrap(), std::fs::read(p4).unwrap());
        }

        // Delete multi_block.bin (8 blocks) and corrupt one_byte.bin (1 block), then repair
        // using the created PAR2 recovery files (10 recovery blocks available).
        let multi_path = work_dir.join("multi_block.bin");
        let one_path = work_dir.join("one_byte.bin");
        let orig_one = std::fs::read(&one_path).unwrap();
        std::fs::remove_file(&multi_path).unwrap();
        std::fs::write(&one_path, [orig_one[0] ^ 0xFF]).unwrap();

        let verify_config = crate::verify::VerificationConfig::default();
        let (_, repair_result) = crate::repair::repair_files_with_base_path(
            dir_t4.join("edge.par2").to_str().unwrap(),
            Box::new(crate::repair::SilentReporter::new()),
            &verify_config,
            Some(work_dir.as_path()),
        )
        .unwrap();
        assert!(matches!(
            repair_result,
            crate::repair::RepairResult::Success { .. }
        ));
        assert_eq!(std::fs::read(&multi_path).unwrap(), original_multi);
        assert_eq!(std::fs::read(&one_path).unwrap(), orig_one);
    }

    #[test]
    fn single_chunk_multifile_shrunk_batch_budget_matches_unbounded_single_thread() {
        let tmp = tempfile::tempdir().unwrap();
        let block_size = 4096usize;
        let recovery_count = 3usize;
        let file_count = 20usize;
        let mut src_paths = Vec::with_capacity(file_count);
        for f_idx in 0..file_count {
            let path = tmp.path().join(format!("b_{f_idx:02}.bin"));
            let len = block_size * 4 + (f_idx * 97) % block_size;
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(17 + f_idx) ^ (i >> 2) ^ (i / block_size)) & 0xFF) as u8)
                .collect();
            std::fs::write(&path, data).unwrap();
            src_paths.push(path);
        }

        let staging_slots = CreateRecoveryBackend::active_creation_staging_slots();
        let stream_write_slots = recovery_count.min(MAX_STREAM_WRITE_SLOTS);
        let fixed_slots = recovery_count + staging_slots + stream_write_slots;
        // Budget enough slots for single-chunk mode with batch_cap == 4 (< active_batch_capacity()).
        let target_batch_cap = 4usize;
        let tight_limit = block_size * (fixed_slots + target_batch_cap * 2);
        let (planned_chunk, planned_batch) =
            plan_create_chunk_and_batch(block_size, file_count * 5, recovery_count, tight_limit);
        assert_eq!(planned_chunk, block_size);
        assert!(planned_batch <= target_batch_cap);

        let dir_t1 = tmp.path().join("t1");
        let dir_tight = tmp.path().join("tight");
        std::fs::create_dir_all(&dir_t1).unwrap();
        std::fs::create_dir_all(&dir_tight).unwrap();

        let mut ctx_t1 = crate::create::CreateContextBuilder::new()
            .output_name(dir_t1.join("mem.par2").to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths.clone())
            .block_size(block_size as u64)
            .recovery_block_count(recovery_count as u32)
            .recovery_file_count(1)
            .thread_count(1)
            .quiet(true)
            .build()
            .unwrap();
        ctx_t1.create().unwrap();

        let mut ctx_tight = crate::create::CreateContextBuilder::new()
            .output_name(dir_tight.join("mem.par2").to_str().unwrap())
            .base_path(tmp.path().to_path_buf())
            .source_files(src_paths)
            .block_size(block_size as u64)
            .recovery_block_count(recovery_count as u32)
            .recovery_file_count(1)
            .memory_limit(tight_limit)
            .thread_count(4)
            .quiet(true)
            .build()
            .unwrap();
        ctx_tight.create().unwrap();

        assert_eq!(ctx_t1.output_files().len(), ctx_tight.output_files().len());
        for (p1, pt) in ctx_t1
            .output_files()
            .iter()
            .zip(ctx_tight.output_files().iter())
        {
            assert_eq!(std::fs::read(p1).unwrap(), std::fs::read(pt).unwrap());
        }
    }
}
