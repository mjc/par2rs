//! Slice data provider abstraction
//!
//! This module provides abstractions for accessing PAR2 slice data without
//! loading everything into memory. This is critical for memory-efficient repair
//! of large files (e.g., 8GB+ files).
//!
//! The design follows par2cmdline's approach of loading data in small chunks
//! (default 64KB) rather than loading entire slices or files into memory.

pub mod error;

pub use error::{Result, SliceProviderError};

use super::error_helpers::{slice_provider_open, slice_provider_read_exact, slice_provider_seek};
use crate::domain::Crc32Value;
use crate::RecoverySliceMetadata;
use rustc_hash::FxHashMap as HashMap;
use std::collections::BTreeMap;
use std::fs::File;
use std::hash::Hash;
use std::io::{BufReader, Read, SeekFrom};
use std::path::{Path, PathBuf};

/// Default chunk size for reading data (64KB, same as par2cmdline)
pub const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;

/// Maximum open file handles kept by `ChunkedSliceProvider` to avoid `EMFILE`.
const MAX_OPEN_FILE_HANDLES: usize = 128;
const NONE_IDX: usize = usize::MAX;

struct LruNode<K, V> {
    key: K,
    value: V,
    prev: usize,
    next: usize,
}

/// O(1) bounded LRU cache backed by an intrusive-index doubly linked list.
struct LruCache<K, V> {
    capacity: usize,
    nodes: Vec<LruNode<K, V>>,
    map: HashMap<K, usize>,
    head: usize,
    tail: usize,
}

impl<K: Eq + Hash + Clone, V> LruCache<K, V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            nodes: Vec::new(),
            map: HashMap::default(),
            head: NONE_IDX,
            tail: NONE_IDX,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        self.map.contains_key(key)
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != NONE_IDX {
            self.nodes[prev].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_IDX {
            self.nodes[next].prev = prev;
        } else {
            self.tail = prev;
        }
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = NONE_IDX;
    }

    #[inline]
    fn push_front(&mut self, idx: usize) {
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = self.head;
        if self.head != NONE_IDX {
            self.nodes[self.head].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn move_to_front(&mut self, idx: usize) {
        if self.head == idx {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    #[inline]
    fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        let &idx = self.map.get(key)?;
        self.move_to_front(idx);
        Some(&mut self.nodes[idx].value)
    }

    #[cfg(unix)]
    #[inline]
    fn get_ref<Q>(&self, key: &Q) -> Option<&V>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        let &idx = self.map.get(key)?;
        Some(&self.nodes[idx].value)
    }

    fn insert(&mut self, key: K, value: V) -> &mut V {
        debug_assert!(self.capacity > 0);
        if let Some(&idx) = self.map.get(&key) {
            self.nodes[idx].value = value;
            self.move_to_front(idx);
            return &mut self.nodes[idx].value;
        }

        if self.nodes.len() < self.capacity {
            let idx = self.nodes.len();
            self.nodes.push(LruNode {
                key: key.clone(),
                value,
                prev: NONE_IDX,
                next: NONE_IDX,
            });
            self.push_front(idx);
            self.map.insert(key, idx);
            return &mut self.nodes[idx].value;
        }

        let idx = self.tail;
        debug_assert_ne!(idx, NONE_IDX);
        self.map.remove(&self.nodes[idx].key);
        self.nodes[idx].key = key.clone();
        self.nodes[idx].value = value;
        self.move_to_front(idx);
        self.map.insert(key, idx);
        &mut self.nodes[idx].value
    }
}

struct CachedReader {
    reader: BufReader<File>,
    pos: Option<u64>,
}

/// Actual file data size (may be less than slice_size for last slice)
/// This is how many bytes are ACTUALLY in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActualDataSize(usize);

impl ActualDataSize {
    pub const fn new(size: usize) -> Self {
        Self(size)
    }

    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl From<usize> for ActualDataSize {
    fn from(size: usize) -> Self {
        Self(size)
    }
}

/// Logical slice size (always the full slice_size from PAR2, zero-padded if needed)
/// This is the size Reed-Solomon sees - always consistent across all slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicalSliceSize(usize);

impl LogicalSliceSize {
    pub const fn new(size: usize) -> Self {
        Self(size)
    }

    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl From<usize> for LogicalSliceSize {
    fn from(size: usize) -> Self {
        Self(size)
    }
}

/// Information about a slice location
#[derive(Debug, Clone)]
pub struct SliceLocation {
    /// Path to the file containing the slice
    pub file_path: PathBuf,
    /// Byte offset within the file
    pub offset: u64,
    /// Actual size of data in file (may be less than logical_size for last slice)
    pub actual_size: ActualDataSize,
    /// Logical size for Reed-Solomon (always slice_size, zero-padded)
    pub logical_size: LogicalSliceSize,
    /// Expected CRC32 checksum (if available)
    pub expected_crc: Option<Crc32Value>,
}

/// Result of reading a chunk of data
///
/// INVARIANT: valid_bytes == data.len() OR valid_bytes == 0 (for error case)
/// If valid_bytes > 0, data MUST contain exactly that many bytes
#[derive(Debug)]
pub struct ChunkData {
    /// The data read (may be less than requested if at end of slice)
    pub data: Vec<u8>,
    /// Number of valid bytes in data
    /// MUST equal data.len() if > 0
    pub valid_bytes: usize,
}

impl ChunkData {
    /// Create ChunkData, enforcing invariant
    pub fn new(data: Vec<u8>) -> Self {
        let valid_bytes = data.len();
        ChunkData { data, valid_bytes }
    }

    /// Create empty ChunkData (for errors)
    pub fn empty() -> Self {
        ChunkData {
            data: vec![],
            valid_bytes: 0,
        }
    }
}

/// Trait for providing slice data on-demand
pub trait SliceProvider {
    /// Read a chunk of data from a slice
    ///
    /// # Arguments
    /// * `slice_index` - Global slice index
    /// * `chunk_offset` - Byte offset within the slice
    /// * `chunk_size` - Number of bytes to read
    ///
    /// # Returns
    /// ChunkData with the requested data, or an error
    fn read_chunk(
        &mut self,
        slice_index: usize,
        chunk_offset: usize,
        chunk_size: usize,
    ) -> Result<ChunkData>;

    /// Read a chunk of data directly into a caller-provided buffer.
    ///
    /// Returns the number of valid bytes written into `dst` (which may be less
    /// than `dst.len()` at the end of a slice).
    fn read_chunk_into(
        &mut self,
        slice_index: usize,
        chunk_offset: usize,
        dst: &mut [u8],
    ) -> Result<usize> {
        let chunk = self.read_chunk(slice_index, chunk_offset, dst.len())?;
        let len = chunk.valid_bytes.min(dst.len());
        dst[..len].copy_from_slice(&chunk.data[..len]);
        Ok(len)
    }

    /// Read a batch of `(slice_index, chunk_offset)` chunks into matching `dsts`
    /// buffers, returning the valid byte count for each request.
    ///
    /// Providers backed by file descriptors may satisfy the batch in parallel via
    /// positional `pread` to increase NVMe queue depth in multi-chunk repair.
    fn read_chunks_into(
        &mut self,
        requests: &[(usize, usize)],
        dsts: &mut [&mut [u8]],
    ) -> Result<Vec<usize>> {
        debug_assert_eq!(requests.len(), dsts.len());
        let mut results = Vec::with_capacity(requests.len());
        for (&(slice_index, chunk_offset), dst) in requests.iter().zip(dsts.iter_mut()) {
            results.push(self.read_chunk_into(slice_index, chunk_offset, dst)?);
        }
        Ok(results)
    }

    /// Get the size of a slice
    fn get_slice_size(&self, slice_index: usize) -> Option<usize>;

    /// Check if a slice is available (exists and is valid)
    fn is_slice_available(&self, slice_index: usize) -> bool;

    /// Get the list of available slice indices
    fn available_slices(&self) -> Vec<usize>;

    /// Verify a slice's checksum (if available)
    /// Returns true if valid, false if invalid, None if no checksum available
    fn verify_slice(&mut self, slice_index: usize) -> Result<Option<bool>>;
}

/// A slice provider that reads data in chunks from files
///
/// This provider maintains bounded open file handles and reads data on-demand,
/// keeping only a small working set in memory.
pub struct ChunkedSliceProvider {
    /// Map of slice index to location info - BTreeMap maintains sorted order!
    slice_locations: BTreeMap<usize, SliceLocation>,
    /// Bounded LRU cache of open file handles with tracked cursor position
    file_handles: LruCache<PathBuf, CachedReader>,
    /// Logical slice size for Reed-Solomon (all slices appear this size, zero-padded)
    logical_slice_size: LogicalSliceSize,
    /// Cache of verified slices (to avoid re-verification)
    verified_slices: HashMap<usize, bool>,
    /// O(1) LRU read-ahead cache used only in multi-chunk mode: (slice_index, chunk_offset) -> data
    chunk_cache: LruCache<(usize, usize), Vec<u8>>,
    /// Maximum number of chunks to cache (limits memory usage)
    max_cache_size: usize,
}

impl ChunkedSliceProvider {
    /// Create a new chunked slice provider
    pub fn new(slice_size: usize) -> Self {
        // PERFORMANCE: Dynamic cache size based on slice size
        // For small slices (64KB): cache 1000 chunks = 64MB
        // For large slices (2MB): cache 32 chunks = 64MB
        // This maintains constant ~64MB cache regardless of chunk size
        const MB: usize = 1024 * 1024;
        let max_cache_size = if slice_size >= MB { 32 } else { 1000 };

        Self {
            slice_locations: BTreeMap::new(),
            file_handles: LruCache::new(MAX_OPEN_FILE_HANDLES),
            logical_slice_size: LogicalSliceSize::new(slice_size),
            verified_slices: HashMap::default(),
            chunk_cache: LruCache::new(max_cache_size),
            max_cache_size,
        }
    }

    /// Add a slice location
    pub fn add_slice(&mut self, slice_index: usize, location: SliceLocation) {
        self.slice_locations.insert(slice_index, location);
    }

    /// Get or create a reader for the given file path without cloning `PathBuf` on cache hits.
    fn get_or_create_reader<'a>(
        file_handles: &'a mut LruCache<PathBuf, CachedReader>,
        path: &Path,
    ) -> Result<&'a mut CachedReader> {
        if !file_handles.contains_key(path) {
            let file = slice_provider_open(path)?;
            file_handles.insert(
                path.to_path_buf(),
                CachedReader {
                    reader: BufReader::new(file),
                    pos: Some(0),
                },
            );
        }
        Ok(file_handles
            .get_mut(path)
            .expect("inserted reader must exist in cache"))
    }

    /// Read exact bytes from `path` at `file_offset`, skipping `seek` when already positioned.
    fn read_from_handle(
        file_handles: &mut LruCache<PathBuf, CachedReader>,
        path: &Path,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let handle = Self::get_or_create_reader(file_handles, path)?;
        if handle.pos != Some(file_offset) {
            handle.pos = None;
            slice_provider_seek(&mut handle.reader, SeekFrom::Start(file_offset), path)?;
        }
        if let Err(err) = slice_provider_read_exact(&mut handle.reader, dst, path) {
            handle.pos = None;
            return Err(err);
        }
        handle.pos = Some(file_offset + dst.len() as u64);
        Ok(())
    }

    /// Prefetch upcoming chunks from a slice to reduce I/O operations in multi-chunk mode.
    fn prefetch_chunks(
        chunk_cache: &mut LruCache<(usize, usize), Vec<u8>>,
        file_handles: &mut LruCache<PathBuf, CachedReader>,
        max_cache_size: usize,
        slice_index: usize,
        start_offset: usize,
        chunk_size: usize,
        location: &SliceLocation,
    ) -> Result<()> {
        if chunk_cache.len() >= max_cache_size * 9 / 10 {
            return Ok(());
        }

        const MB: usize = 1024 * 1024;
        let prefetch_count = if chunk_size >= MB { 1 } else { 4 };
        let logical_size = location.logical_size.as_usize();
        let actual_size = location.actual_size.as_usize();

        for i in 0usize..prefetch_count {
            let Some(offset) = i
                .checked_mul(chunk_size)
                .and_then(|delta| start_offset.checked_add(delta))
            else {
                break;
            };
            if offset >= actual_size || chunk_cache.contains_key(&(slice_index, offset)) {
                continue;
            }

            let target_len = chunk_size.min(logical_size - offset);
            let bytes_to_read = (actual_size - offset).min(target_len);
            let mut buffer = vec![0u8; target_len];
            Self::read_from_handle(
                file_handles,
                &location.file_path,
                location.offset + offset as u64,
                &mut buffer[..bytes_to_read],
            )?;
            chunk_cache.insert((slice_index, offset), buffer);
        }

        Ok(())
    }
}

impl SliceProvider for ChunkedSliceProvider {
    fn read_chunk(
        &mut self,
        slice_index: usize,
        chunk_offset: usize,
        chunk_size: usize,
    ) -> Result<ChunkData> {
        let location = self
            .slice_locations
            .get(&slice_index)
            .ok_or(SliceProviderError::SliceNotFound { index: slice_index })?;

        let logical_size = location.logical_size.as_usize();
        if chunk_offset >= logical_size {
            return Err(SliceProviderError::InvalidChunkOffset {
                offset: chunk_offset,
                slice_size: logical_size,
            });
        }

        let target_len = chunk_size.min(logical_size - chunk_offset);
        let single_chunk_mode =
            chunk_offset == 0 && chunk_size >= self.logical_slice_size.as_usize().max(logical_size);
        let cache_key = (slice_index, chunk_offset);

        if !single_chunk_mode {
            if let Some(cached_data) = self.chunk_cache.get_mut(&cache_key) {
                if cached_data.len() == target_len {
                    return Ok(ChunkData::new(cached_data.clone()));
                }
            }
        }

        let actual_data_end = location.actual_size.as_usize();
        if chunk_offset >= actual_data_end {
            return Ok(ChunkData::new(vec![0u8; target_len]));
        }

        let bytes_to_read = (actual_data_end - chunk_offset).min(target_len);
        let mut buffer = vec![0u8; target_len];
        Self::read_from_handle(
            &mut self.file_handles,
            &location.file_path,
            location.offset + chunk_offset as u64,
            &mut buffer[..bytes_to_read],
        )?;

        if !single_chunk_mode {
            self.chunk_cache.insert(cache_key, buffer.clone());
            if let Some(next_offset) = chunk_offset.checked_add(chunk_size) {
                Self::prefetch_chunks(
                    &mut self.chunk_cache,
                    &mut self.file_handles,
                    self.max_cache_size,
                    slice_index,
                    next_offset,
                    chunk_size,
                    location,
                )?;
            }
        }

        Ok(ChunkData::new(buffer))
    }

    fn read_chunk_into(
        &mut self,
        slice_index: usize,
        chunk_offset: usize,
        dst: &mut [u8],
    ) -> Result<usize> {
        let location = self
            .slice_locations
            .get(&slice_index)
            .ok_or(SliceProviderError::SliceNotFound { index: slice_index })?;

        let logical_size = location.logical_size.as_usize();
        if chunk_offset >= logical_size {
            return Err(SliceProviderError::InvalidChunkOffset {
                offset: chunk_offset,
                slice_size: logical_size,
            });
        }

        let target_len = dst.len().min(logical_size - chunk_offset);
        let actual_data_end = location.actual_size.as_usize();
        if chunk_offset >= actual_data_end {
            dst[..target_len].fill(0);
            return Ok(target_len);
        }

        let single_chunk_mode =
            chunk_offset == 0 && dst.len() >= self.logical_slice_size.as_usize().max(logical_size);
        if !single_chunk_mode {
            if let Some(cached_data) = self.chunk_cache.get_mut(&(slice_index, chunk_offset)) {
                if cached_data.len() == target_len {
                    dst[..target_len].copy_from_slice(cached_data);
                    return Ok(target_len);
                }
            }
        }

        let bytes_to_read = (actual_data_end - chunk_offset).min(target_len);
        Self::read_from_handle(
            &mut self.file_handles,
            &location.file_path,
            location.offset + chunk_offset as u64,
            &mut dst[..bytes_to_read],
        )?;
        dst[bytes_to_read..target_len].fill(0);
        Ok(target_len)
    }

    fn read_chunks_into(
        &mut self,
        requests: &[(usize, usize)],
        dsts: &mut [&mut [u8]],
    ) -> Result<Vec<usize>> {
        debug_assert_eq!(requests.len(), dsts.len());
        #[cfg(unix)]
        if requests.len() >= 2 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            use std::os::unix::fs::FileExt;

            let mut results = vec![0usize; requests.len()];
            // Process in windows <= MAX_OPEN_FILE_HANDLES so every distinct path in
            // a window fits in `self.file_handles` simultaneously without eviction.
            let mut base = 0usize;
            while base < requests.len() {
                let end = (base + MAX_OPEN_FILE_HANDLES).min(requests.len());
                let req_win = &requests[base..end];
                let dst_win = &mut dsts[base..end];
                let res_win = &mut results[base..end];

                // Stage 1 (sequential): validate requests, satisfy cache hits / zero-pad
                // tails, and ensure every referenced file path is open in `file_handles`.
                struct PendingRead<'a> {
                    path: &'a Path,
                    file_offset: u64,
                    bytes_to_read: usize,
                    target_len: usize,
                }
                let mut plans: Vec<Option<PendingRead<'_>>> = Vec::with_capacity(req_win.len());

                for ((&(slice_index, chunk_offset), dst), res_slot) in req_win
                    .iter()
                    .zip(dst_win.iter_mut())
                    .zip(res_win.iter_mut())
                {
                    let location = self
                        .slice_locations
                        .get(&slice_index)
                        .ok_or(SliceProviderError::SliceNotFound { index: slice_index })?;
                    let logical_size = location.logical_size.as_usize();
                    if chunk_offset >= logical_size {
                        return Err(SliceProviderError::InvalidChunkOffset {
                            offset: chunk_offset,
                            slice_size: logical_size,
                        });
                    }
                    let target_len = dst.len().min(logical_size - chunk_offset);
                    let actual_data_end = location.actual_size.as_usize();
                    if chunk_offset >= actual_data_end {
                        dst[..target_len].fill(0);
                        *res_slot = target_len;
                        plans.push(None);
                        continue;
                    }
                    let single_chunk_mode = chunk_offset == 0
                        && dst.len() >= self.logical_slice_size.as_usize().max(logical_size);
                    if !single_chunk_mode {
                        if let Some(cached_data) =
                            self.chunk_cache.get_mut(&(slice_index, chunk_offset))
                        {
                            if cached_data.len() == target_len {
                                dst[..target_len].copy_from_slice(cached_data);
                                *res_slot = target_len;
                                plans.push(None);
                                continue;
                            }
                        }
                    }

                    let _ =
                        Self::get_or_create_reader(&mut self.file_handles, &location.file_path)?;
                    let bytes_to_read = (actual_data_end - chunk_offset).min(target_len);
                    *res_slot = target_len;
                    plans.push(Some(PendingRead {
                        path: &location.file_path,
                        file_offset: location.offset + chunk_offset as u64,
                        bytes_to_read,
                        target_len,
                    }));
                }

                // Stage 2 (parallel): issue positional `pread`s across all pending slices
                // without touching `BufReader`'s cursor position.
                let file_handles = &self.file_handles;
                dst_win
                    .par_iter_mut()
                    .zip(plans.par_iter())
                    .try_for_each(|(dst, plan)| {
                        let Some(plan) = plan else {
                            return Ok(());
                        };
                        let file = file_handles
                            .get_ref(plan.path)
                            .expect("path pre-opened in stage 1")
                            .reader
                            .get_ref();
                        let mut total = 0usize;
                        let mut off = plan.file_offset;
                        while total < plan.bytes_to_read {
                            match file.read_at(&mut dst[total..plan.bytes_to_read], off) {
                                Ok(0) => {
                                    return Err(SliceProviderError::FileReadError {
                                        path: plan.path.to_path_buf(),
                                        source: std::io::Error::new(
                                            std::io::ErrorKind::UnexpectedEof,
                                            "unexpected end of file",
                                        ),
                                    });
                                }
                                Ok(n) => {
                                    total += n;
                                    off = off.saturating_add(n as u64);
                                }
                                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                                    continue;
                                }
                                Err(e) => {
                                    return Err(SliceProviderError::FileReadError {
                                        path: plan.path.to_path_buf(),
                                        source: e,
                                    });
                                }
                            }
                        }
                        dst[plan.bytes_to_read..plan.target_len].fill(0);
                        Ok(())
                    })?;

                base = end;
            }
            return Ok(results);
        }

        let mut results = Vec::with_capacity(requests.len());
        for (&(slice_index, chunk_offset), dst) in requests.iter().zip(dsts.iter_mut()) {
            results.push(self.read_chunk_into(slice_index, chunk_offset, dst)?);
        }
        Ok(results)
    }

    fn get_slice_size(&self, slice_index: usize) -> Option<usize> {
        // Return LOGICAL size (what Reed-Solomon sees), not actual size
        self.slice_locations
            .get(&slice_index)
            .map(|loc| loc.logical_size.as_usize())
    }

    fn is_slice_available(&self, slice_index: usize) -> bool {
        self.slice_locations.contains_key(&slice_index)
    }

    fn available_slices(&self) -> Vec<usize> {
        self.slice_locations.keys().copied().collect()
    }

    fn verify_slice(&mut self, slice_index: usize) -> Result<Option<bool>> {
        // Check cache first
        if let Some(&verified) = self.verified_slices.get(&slice_index) {
            return Ok(Some(verified));
        }

        let location = self
            .slice_locations
            .get(&slice_index)
            .ok_or(SliceProviderError::SliceNotFound { index: slice_index })?;

        // If no expected CRC, can't verify
        let expected_crc = match location.expected_crc {
            Some(crc) => crc,
            None => return Ok(None),
        };

        // Read entire slice and compute CRC32
        // Note: PAR2 spec requires CRC32 on padded data (full logical size)
        let mut buffer = vec![0u8; self.logical_slice_size.as_usize()];
        let handle = Self::get_or_create_reader(&mut self.file_handles, &location.file_path)?;
        if handle.pos != Some(location.offset) {
            handle.pos = None;
            slice_provider_seek(
                &mut handle.reader,
                SeekFrom::Start(location.offset),
                &location.file_path,
            )?;
        }

        let target_bytes = location.actual_size.as_usize();
        let mut bytes_read = 0usize;
        while bytes_read < target_bytes {
            match handle.reader.read(&mut buffer[bytes_read..target_bytes]) {
                Ok(0) => break,
                Ok(n) => bytes_read += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    handle.pos = None;
                    return Err(SliceProviderError::FileReadError {
                        path: location.file_path.clone(),
                        source: e,
                    });
                }
            }
        }
        handle.pos = Some(location.offset + bytes_read as u64);
        let is_valid = if bytes_read != target_bytes {
            false
        } else {
            // Compute CRC32 on padded buffer
            let computed_crc = crate::checksum::compute_crc32(&buffer);
            computed_crc == expected_crc
        };

        self.verified_slices.insert(slice_index, is_valid);
        Ok(Some(is_valid))
    }
}

/// Provider for recovery slice data with memory-efficient lazy loading
///
/// Uses metadata to load recovery data on-demand from disk in chunks,
/// avoiding loading all recovery data into memory (saves ~1.8GB for large PAR2 sets)
pub struct RecoverySliceProvider {
    /// Map of recovery slice index to metadata (lazy loading)
    recovery_metadata: HashMap<usize, RecoverySliceMetadata>,
    /// Session-scoped bounded handle cache so open `.par2` handles close on drop
    handle_cache: crate::repair::recovery_loader::FileHandleCache,
}

impl RecoverySliceProvider {
    /// Create a new recovery slice provider
    pub fn new(_slice_size: usize) -> Self {
        RecoverySliceProvider {
            recovery_metadata: HashMap::default(),
            handle_cache: crate::repair::recovery_loader::FileHandleCache::new(),
        }
    }

    /// Add recovery slice metadata for lazy loading
    pub fn add_recovery_metadata(&mut self, exponent: usize, metadata: RecoverySliceMetadata) {
        self.recovery_metadata.insert(exponent, metadata);
    }

    /// Read recovery slice data for a specific chunk directly into a caller-provided buffer.
    pub fn read_recovery_chunk_into(
        &self,
        exponent: usize,
        chunk_offset: usize,
        dst: &mut [u8],
    ) -> Result<usize> {
        let metadata = self
            .recovery_metadata
            .get(&exponent)
            .ok_or(SliceProviderError::RecoverySliceNotFound { exponent })?;

        let data_size = metadata.data_size();
        if chunk_offset >= data_size {
            return Ok(0);
        }

        let bytes_to_read = (data_size - chunk_offset).min(dst.len());
        if let Some((path, data_offset)) = metadata.file_source() {
            let absolute_offset = data_offset + chunk_offset as u64;
            self.handle_cache
                .read_exact(path, absolute_offset, &mut dst[..bytes_to_read])
                .map_err(|e| SliceProviderError::RecoveryChunkLoadError {
                    offset: chunk_offset,
                    source: e,
                })?;
            Ok(bytes_to_read)
        } else {
            metadata
                .load_chunk_into(chunk_offset, &mut dst[..bytes_to_read])
                .map_err(|e| SliceProviderError::RecoveryChunkLoadError {
                    offset: chunk_offset,
                    source: e,
                })
        }
    }

    /// Get recovery slice data for a specific chunk (loads from disk on-demand)
    pub fn get_recovery_chunk(
        &self,
        exponent: usize,
        chunk_offset: usize,
        chunk_size: usize,
    ) -> Result<ChunkData> {
        let metadata = self
            .recovery_metadata
            .get(&exponent)
            .ok_or(SliceProviderError::RecoverySliceNotFound { exponent })?;

        let data_size = metadata.data_size();
        if chunk_offset >= data_size {
            return Ok(ChunkData::new(Vec::new()));
        }

        let bytes_to_read = (data_size - chunk_offset).min(chunk_size);
        if bytes_to_read == 0 {
            return Ok(ChunkData::new(Vec::new()));
        }
        let mut chunk = vec![0u8; bytes_to_read];
        let read = self.read_recovery_chunk_into(exponent, chunk_offset, &mut chunk)?;
        chunk.truncate(read);
        Ok(ChunkData::new(chunk))
    }

    /// Get all available recovery slice exponents
    pub fn available_exponents(&self) -> Vec<usize> {
        let mut exponents: Vec<usize> = self.recovery_metadata.keys().copied().collect();
        exponents.sort_unstable();
        exponents
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_chunked_slice_provider() {
        // Create a temporary file with test data
        let mut temp_file = NamedTempFile::new().unwrap();
        let test_data = vec![0x42u8; 1000]; // 1000 bytes of 0x42
        temp_file.write_all(&test_data).unwrap();
        temp_file.flush().unwrap();

        let mut provider = ChunkedSliceProvider::new(1024);
        provider.add_slice(
            0,
            SliceLocation {
                file_path: temp_file.path().to_path_buf(),
                offset: 0,
                actual_size: ActualDataSize::new(1000),
                logical_size: LogicalSliceSize::new(1000),
                expected_crc: None,
            },
        );

        // Read first chunk
        let chunk = provider.read_chunk(0, 0, 64).unwrap();
        assert_eq!(chunk.valid_bytes, 64);
        assert_eq!(chunk.data.len(), 64);
        assert!(chunk.data.iter().all(|&b| b == 0x42));

        // Read chunk at end
        let chunk = provider.read_chunk(0, 950, 64).unwrap();
        assert_eq!(chunk.valid_bytes, 50); // Only 50 bytes left
        assert_eq!(chunk.data.len(), 50);
    }

    #[test]
    fn test_recovery_slice_provider() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        // Create a temporary file with recovery data
        let mut temp_file = NamedTempFile::new().unwrap();
        let recovery_data = vec![0x55u8; 1024];
        temp_file.write_all(&recovery_data).unwrap();
        temp_file.flush().unwrap();

        // Create metadata for lazy loading
        let metadata = crate::RecoverySliceMetadata::from_file(
            0, // exponent
            crate::domain::RecoverySetId::new([0u8; 16]),
            temp_file.path().to_path_buf(),
            0,    // offset
            1024, // size
        );

        let mut provider = RecoverySliceProvider::new(1024);
        provider.add_recovery_metadata(0, metadata);

        // Read chunk from recovery slice (should load from disk on-demand)
        let chunk = provider.get_recovery_chunk(0, 0, 64).unwrap();
        assert_eq!(chunk.valid_bytes, 64);
        assert!(chunk.data.iter().all(|&b| b == 0x55));
    }

    #[test]
    fn test_lru_cache_evicts_least_recently_used_in_o1() {
        let mut cache = LruCache::new(2);
        cache.insert((0, 0), vec![1]);
        cache.insert((1, 0), vec![2]);
        // Touch (0, 0) so (1, 0) becomes least recently used.
        assert_eq!(cache.get_mut(&(0, 0)), Some(&mut vec![1]));
        cache.insert((2, 0), vec![3]);

        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(&(0, 0)));
        assert!(!cache.contains_key(&(1, 0)));
        assert!(cache.contains_key(&(2, 0)));
    }

    #[test]
    fn test_chunked_slice_provider_read_chunk_into_single_and_multi_chunk() {
        let mut temp_file = NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..1000).map(|i| (i * 7) as u8).collect();
        temp_file.write_all(&data).unwrap();
        temp_file.flush().unwrap();

        let mut provider = ChunkedSliceProvider::new(1024);
        provider.add_slice(
            0,
            SliceLocation {
                file_path: temp_file.path().to_path_buf(),
                offset: 0,
                actual_size: ActualDataSize::new(1000),
                logical_size: LogicalSliceSize::new(1024),
                expected_crc: None,
            },
        );

        // Single-chunk mode (dst.len() == logical slice size): bypasses chunk_cache completely.
        let mut full_dst = vec![0xAAu8; 1024];
        let full_read = provider.read_chunk_into(0, 0, &mut full_dst).unwrap();
        assert_eq!(full_read, 1024);
        assert_eq!(&full_dst[..1000], &data[..]);
        assert!(full_dst[1000..].iter().all(|&b| b == 0));
        assert_eq!(provider.chunk_cache.len(), 0);

        // Multi-chunk mode: reads directly into caller buffer with padding.
        let mut part_dst = vec![0xBBu8; 64];
        let part_read = provider.read_chunk_into(0, 980, &mut part_dst).unwrap();
        assert_eq!(part_read, 44);
        assert_eq!(&part_dst[..20], &data[980..1000]);
        assert!(part_dst[20..44].iter().all(|&b| b == 0));
    }

    #[test]
    fn test_chunked_slice_provider_bounds_open_file_handles() {
        let dir = tempfile::TempDir::new().unwrap();
        let file_count = MAX_OPEN_FILE_HANDLES + 20;
        let mut provider = ChunkedSliceProvider::new(128);

        for idx in 0..file_count {
            let path = dir.path().join(format!("slice_{idx}.bin"));
            std::fs::write(&path, vec![idx as u8; 128]).unwrap();
            provider.add_slice(
                idx,
                SliceLocation {
                    file_path: path,
                    offset: 0,
                    actual_size: ActualDataSize::new(128),
                    logical_size: LogicalSliceSize::new(128),
                    expected_crc: None,
                },
            );
        }

        let mut buf = [0u8; 128];
        for idx in 0..file_count {
            let n = provider.read_chunk_into(idx, 0, &mut buf).unwrap();
            assert_eq!(n, 128);
            assert!(buf.iter().all(|&b| b == idx as u8));
        }
        assert!(provider.file_handles.len() <= MAX_OPEN_FILE_HANDLES);
    }

    #[test]
    fn test_verify_slice_handles_short_bufreader_boundary_without_false_failure() {
        // Use a slice size that does not evenly divide the 64 KiB BufReader buffer so
        // consecutive sequential verify_slice calls cross the internal buffer boundary.
        let slice_size = 50_000usize;
        let mut temp = NamedTempFile::new().unwrap();
        let slice0: Vec<u8> = (0..slice_size).map(|i| (i % 251) as u8).collect();
        let slice1: Vec<u8> = (0..slice_size).map(|i| ((i * 3 + 7) % 251) as u8).collect();
        temp.write_all(&slice0).unwrap();
        temp.write_all(&slice1).unwrap();
        temp.flush().unwrap();

        let crc0 = crate::checksum::compute_crc32(&slice0);
        let crc1 = crate::checksum::compute_crc32(&slice1);

        let mut provider = ChunkedSliceProvider::new(slice_size);
        provider.add_slice(
            0,
            SliceLocation {
                file_path: temp.path().to_path_buf(),
                offset: 0,
                actual_size: ActualDataSize::new(slice_size),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: Some(crc0),
            },
        );
        provider.add_slice(
            1,
            SliceLocation {
                file_path: temp.path().to_path_buf(),
                offset: slice_size as u64,
                actual_size: ActualDataSize::new(slice_size),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: Some(crc1),
            },
        );

        assert_eq!(provider.verify_slice(0).unwrap(), Some(true));
        assert_eq!(provider.verify_slice(1).unwrap(), Some(true));
        // Cached result must also remain true.
        assert_eq!(provider.verify_slice(1).unwrap(), Some(true));
    }

    #[test]
    fn test_get_recovery_chunk_zero_length_returns_empty() {
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(&[1, 2, 3, 4]).unwrap();
        temp.flush().unwrap();

        let mut provider = RecoverySliceProvider::new(4);
        let metadata = RecoverySliceMetadata::from_file(
            0,
            crate::domain::RecoverySetId::new([0; 16]),
            temp.path().to_path_buf(),
            0,
            4,
        );
        provider.add_recovery_metadata(0, metadata);

        let chunk = provider.get_recovery_chunk(0, 0, 0).unwrap();
        assert!(chunk.data.is_empty());
    }

    #[test]
    fn test_chunked_slice_provider_read_chunks_into_parallel_matches_single() {
        let mut f0 = NamedTempFile::new().unwrap();
        let mut f1 = NamedTempFile::new().unwrap();
        let slice_size = 4096usize;
        let data0: Vec<u8> = (0..(slice_size * 2))
            .map(|i| ((i.wrapping_mul(19).wrapping_add(3)) ^ (i >> 8) ^ (i >> 12)) as u8)
            .collect();
        let data1: Vec<u8> = (0..(slice_size + 777))
            .map(|i| ((i.wrapping_mul(43).wrapping_add(11)) ^ (i >> 7) ^ (i >> 11)) as u8)
            .collect();
        assert_ne!(
            &data0[..slice_size],
            &data0[slice_size..],
            "adjacent slices must differ so a dropped base offset is detected"
        );
        f0.write_all(&data0).unwrap();
        f0.flush().unwrap();
        f1.write_all(&data1).unwrap();
        f1.flush().unwrap();

        let mut provider = ChunkedSliceProvider::new(slice_size);
        provider.add_slice(
            0,
            SliceLocation {
                file_path: f0.path().to_path_buf(),
                offset: 0,
                actual_size: ActualDataSize::new(slice_size),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: None,
            },
        );
        provider.add_slice(
            1,
            SliceLocation {
                file_path: f0.path().to_path_buf(),
                offset: slice_size as u64,
                actual_size: ActualDataSize::new(slice_size),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: None,
            },
        );
        provider.add_slice(
            2,
            SliceLocation {
                file_path: f1.path().to_path_buf(),
                offset: 0,
                actual_size: ActualDataSize::new(slice_size),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: None,
            },
        );
        provider.add_slice(
            3,
            SliceLocation {
                file_path: f1.path().to_path_buf(),
                offset: slice_size as u64,
                actual_size: ActualDataSize::new(777),
                logical_size: LogicalSliceSize::new(slice_size),
                expected_crc: None,
            },
        );

        let requests = [(0usize, 512usize), (1, 512), (2, 512), (3, 512)];
        let chunk_len = 1024usize;
        let mut batch_bufs: Vec<Vec<u8>> = (0..requests.len())
            .map(|_| vec![0xAAu8; chunk_len])
            .collect();
        let mut dst_refs: Vec<&mut [u8]> = batch_bufs.iter_mut().map(Vec::as_mut_slice).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let valid_counts = pool
            .install(|| provider.read_chunks_into(&requests, &mut dst_refs))
            .unwrap();
        drop(dst_refs);

        for (idx, &(slice_idx, off)) in requests.iter().enumerate() {
            let mut single_buf = vec![0x55u8; chunk_len];
            let single_valid = provider
                .read_chunk_into(slice_idx, off, &mut single_buf)
                .unwrap();
            assert_eq!(valid_counts[idx], single_valid);
            assert_eq!(batch_bufs[idx][..single_valid], single_buf[..single_valid]);
        }
        // Slice 3 has actual_size 777; at offset 512, bytes [265..1024] must be zero-padded.
        assert!(batch_bufs[3][265..chunk_len].iter().all(|&b| b == 0));
    }
}
