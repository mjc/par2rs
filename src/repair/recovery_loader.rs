//! Pluggable recovery data loading system
//!
//! This module provides a trait-based approach to loading recovery slice data,
//! allowing for different strategies like filesystem reads, memory mapping, etc.

use rustc_hash::FxHashMap as HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

const MAX_CACHED_HANDLES: usize = 64;

#[cfg(unix)]
type CachedFile = Arc<File>;
#[cfg(not(unix))]
type CachedFile = Arc<Mutex<File>>;

struct FileHandleCacheInner {
    entries: HashMap<PathBuf, (CachedFile, u64)>,
    access_counter: u64,
}

impl FileHandleCacheInner {
    fn new() -> Self {
        Self {
            entries: HashMap::default(),
            access_counter: 0,
        }
    }

    fn get(&mut self, path: &Path) -> Option<CachedFile> {
        let (handle, last_used) = self.entries.get_mut(path)?;
        self.access_counter += 1;
        *last_used = self.access_counter;
        Some(Arc::clone(handle))
    }

    fn insert(&mut self, path: PathBuf, handle: CachedFile) {
        if !self.entries.contains_key(&path) && self.entries.len() >= MAX_CACHED_HANDLES {
            if let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&evict_key);
            }
        }
        self.access_counter += 1;
        self.entries.insert(path, (handle, self.access_counter));
    }

    fn remove(&mut self, path: &Path) {
        self.entries.remove(path);
    }
}

/// Scoped, bounded file-handle cache for reading recovery chunks during a
/// single repair session. All handles close deterministically on drop.
pub(crate) struct FileHandleCache {
    inner: Mutex<FileHandleCacheInner>,
}

impl FileHandleCache {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(FileHandleCacheInner::new()),
        }
    }

    fn open_handle(&self, path: &Path) -> io::Result<CachedFile> {
        {
            let mut cache = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(handle) = cache.get(path) {
                return Ok(handle);
            }
        }

        let file = File::open(path)?;
        #[cfg(unix)]
        let handle = Arc::new(file);
        #[cfg(not(unix))]
        let handle = Arc::new(Mutex::new(file));

        let mut cache = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.insert(path.to_path_buf(), Arc::clone(&handle));
        Ok(handle)
    }

    pub(crate) fn read_exact(&self, path: &Path, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let handle = self.open_handle(path)?;
        if let Err(_err) = read_exact_with_handle(&handle, offset, dst) {
            {
                let mut cache = self
                    .inner
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                cache.remove(path);
            }
            let fresh = self.open_handle(path)?;
            return read_exact_with_handle(&fresh, offset, dst);
        }
        Ok(())
    }
}

fn read_exact_with_handle(handle: &CachedFile, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }

    #[cfg(unix)]
    {
        handle.read_exact_at(dst, offset)
    }

    #[cfg(not(unix))]
    {
        let mut file = handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(dst)
    }
}

fn read_exact_direct(path: &Path, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(dst)
}

/// Trait for loading recovery data from various sources
///
/// Implementations can use different strategies:
/// - FileSystemLoader: Standard filesystem reads (current implementation)
/// - MmapLoader: Memory-mapped files (future implementation)
/// - CachedLoader: LRU cache with on-demand loading (future implementation)
pub trait RecoveryDataLoader: Send + Sync {
    /// Load the full recovery data
    fn load_data(&self) -> io::Result<Vec<u8>>;

    /// Load a chunk of recovery data (memory-efficient)
    ///
    /// # Arguments
    /// * `chunk_offset` - Byte offset within the recovery data (not file offset)
    /// * `chunk_size` - Number of bytes to read
    ///
    /// # Returns
    /// Vector containing the requested chunk (may be smaller if at end of data)
    fn load_chunk(&self, chunk_offset: usize, chunk_size: usize) -> io::Result<Vec<u8>>;

    /// Load a chunk of recovery data into a caller-provided buffer.
    ///
    /// Returns the number of bytes written (may be smaller than `dst.len()` at end of data).
    fn load_chunk_into(&self, chunk_offset: usize, dst: &mut [u8]) -> io::Result<usize> {
        let chunk = self.load_chunk(chunk_offset, dst.len())?;
        let len = chunk.len().min(dst.len());
        dst[..len].copy_from_slice(&chunk[..len]);
        Ok(len)
    }

    /// Return `(file_path, data_offset)` when backed by a regular filesystem file,
    /// enabling a scoped provider cache to reuse open handles without pinning them globally.
    #[doc(hidden)]
    fn file_source(&self) -> Option<(&Path, u64)> {
        None
    }

    /// Get the size of the recovery data
    fn data_size(&self) -> usize;
}

/// Standard filesystem-based loader
/// Reads recovery data from files on demand.
#[derive(Debug, Clone)]
pub struct FileSystemLoader {
    pub file_path: PathBuf,
    pub data_offset: u64, // Byte offset in file where recovery_data starts
    pub data_size: usize, // Length of recovery_data
}

impl RecoveryDataLoader for FileSystemLoader {
    fn load_data(&self) -> io::Result<Vec<u8>> {
        let mut data = vec![0u8; self.data_size];
        read_exact_direct(&self.file_path, self.data_offset, &mut data)?;
        Ok(data)
    }

    fn load_chunk(&self, chunk_offset: usize, chunk_size: usize) -> io::Result<Vec<u8>> {
        // Return empty if offset is beyond data
        if chunk_offset >= self.data_size {
            return Ok(Vec::new());
        }

        // Calculate actual bytes to read (don't go past end of data)
        let bytes_to_read = (self.data_size - chunk_offset).min(chunk_size);
        if bytes_to_read == 0 {
            return Ok(Vec::new());
        }
        let mut chunk = vec![0u8; bytes_to_read];
        let absolute_offset = self.data_offset + chunk_offset as u64;
        read_exact_direct(&self.file_path, absolute_offset, &mut chunk)?;
        Ok(chunk)
    }

    fn load_chunk_into(&self, chunk_offset: usize, dst: &mut [u8]) -> io::Result<usize> {
        if chunk_offset >= self.data_size {
            return Ok(0);
        }

        let bytes_to_read = (self.data_size - chunk_offset).min(dst.len());
        let absolute_offset = self.data_offset + chunk_offset as u64;
        read_exact_direct(&self.file_path, absolute_offset, &mut dst[..bytes_to_read])?;
        Ok(bytes_to_read)
    }

    fn file_source(&self) -> Option<(&Path, u64)> {
        Some((&self.file_path, self.data_offset))
    }

    fn data_size(&self) -> usize {
        self.data_size
    }
}

// Future: MmapLoader implementation
// #[derive(Debug)]
// pub struct MmapLoader {
//     mmap: memmap2::Mmap,
//     data_offset: usize,
//     data_size: usize,
// }
//
// impl RecoveryDataLoader for MmapLoader {
//     fn load_data(&self) -> io::Result<Vec<u8>> {
//         Ok(self.mmap[self.data_offset..self.data_offset + self.data_size].to_vec())
//     }
//
//     fn load_chunk(&self, chunk_offset: usize, chunk_size: usize) -> io::Result<Vec<u8>> {
//         let start = self.data_offset + chunk_offset;
//         let end = (start + chunk_size).min(self.data_offset + self.data_size);
//         Ok(self.mmap[start..end].to_vec())
//     }
//
//     fn data_size(&self) -> usize {
//         self.data_size
//     }
// }

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn load_chunk_into_reads_exact_slices_and_handles_eviction() {
        let dir = TempDir::new().unwrap();
        let file_count = MAX_CACHED_HANDLES + 20;
        let mut paths = Vec::with_capacity(file_count);

        for idx in 0..file_count {
            let path = dir.path().join(format!("rec_{idx}.bin"));
            let mut file = File::create(&path).unwrap();
            let payload: Vec<u8> = (0..128).map(|b| ((idx * 13 + b) & 0xFF) as u8).collect();
            file.write_all(&payload).unwrap();
            paths.push((path, payload));
        }

        // First pass populates and cycles past MAX_CACHED_HANDLES in a scoped cache;
        // second pass verifies reuse after eviction.
        let cache = FileHandleCache::new();
        for _pass in 0..2 {
            for (idx, (path, payload)) in paths.iter().enumerate() {
                let mut cached_buf = [0u8; 48];
                cache.read_exact(path, 24, &mut cached_buf).unwrap();
                assert_eq!(
                    &cached_buf[..],
                    &payload[24..72],
                    "cached mismatch on {idx}"
                );

                let loader = FileSystemLoader {
                    file_path: path.clone(),
                    data_offset: 16,
                    data_size: 96,
                };
                let mut buf = [0u8; 48];
                let read = loader.load_chunk_into(8, &mut buf).unwrap();
                assert_eq!(read, 48, "mismatch on file {idx}");
                assert_eq!(&buf[..], &payload[24..72]);

                let mut tail = [0u8; 64];
                let tail_read = loader.load_chunk_into(80, &mut tail).unwrap();
                assert_eq!(tail_read, 16);
                assert_eq!(&tail[..16], &payload[96..112]);
            }
        }
    }

    #[test]
    fn scoped_cache_releases_handles_and_reads_replaced_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("replaced.par2");
        let tmp = dir.path().join("replaced.par2.tmp");

        std::fs::write(&path, vec![0xAAu8; 64]).unwrap();
        {
            let cache = FileHandleCache::new();
            let mut buf = [0u8; 16];
            cache.read_exact(&path, 8, &mut buf).unwrap();
            assert_eq!(buf, [0xAAu8; 16]);
        }

        // Atomically replace with a same-size file containing different bytes.
        std::fs::write(&tmp, vec![0x55u8; 64]).unwrap();
        std::fs::rename(&tmp, &path).unwrap();

        let fresh_cache = FileHandleCache::new();
        let mut buf = [0u8; 16];
        fresh_cache.read_exact(&path, 8, &mut buf).unwrap();
        assert_eq!(buf, [0x55u8; 16]);
    }
}
