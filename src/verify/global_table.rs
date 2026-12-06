//! Global block table for efficient block verification and repair
//!
//! This module implements a global block verification table similar to par2cmdline's
//! VerificationHashTable. It provides efficient lookup and verification of blocks
//! across all files in a recovery set.

use crate::domain::{Crc32Value, FileId, Md5Hash};
use rustc_hash::FxHashMap as HashMap;
use std::collections::hash_map::Entry;

/// Global position of a block within the recovery set
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlobalBlockPosition {
    /// File ID that contains this block
    pub file_id: FileId,
    /// Block number within the file (0-based)
    pub block_number: u32,
    /// Whether this is the first block of the file
    pub is_first_block: bool,
}

/// Block checksums for fast lookup and verification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockChecksums {
    /// MD5 hash of the block content
    pub md5_hash: Md5Hash,
    /// CRC32 checksum of the block content
    pub crc32: Crc32Value,
}

/// Entry in the global block table
#[derive(Debug, Clone)]
pub struct GlobalBlockEntry {
    /// Position of this block
    pub position: GlobalBlockPosition,
    /// Checksums for verification
    pub checksums: BlockChecksums,
    /// Size of the block in bytes
    pub block_size: u64,
    /// Next entry with same checksums (for handling duplicates)
    pub next_duplicate: Option<Box<GlobalBlockEntry>>,
}

impl GlobalBlockEntry {
    /// Create a new block entry
    pub fn new(
        file_id: FileId,
        block_number: u32,
        is_first_block: bool,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        block_size: u64,
    ) -> Self {
        Self {
            position: GlobalBlockPosition {
                file_id,
                block_number,
                is_first_block,
            },
            checksums: BlockChecksums { md5_hash, crc32 },
            block_size,
            next_duplicate: None,
        }
    }

    /// Add a duplicate entry (same checksums, different position)
    pub fn add_duplicate(&mut self, other: GlobalBlockEntry) {
        match self.next_duplicate.as_mut() {
            Some(next) => next.add_duplicate(other),
            None => self.next_duplicate = Some(Box::new(other)),
        }
    }

    /// Iterate over all entries with the same checksums (including self)
    pub fn iter_duplicates(&self) -> impl Iterator<Item = &GlobalBlockEntry> {
        std::iter::successors(Some(self), |entry| {
            entry.next_duplicate.as_ref().map(|b| b.as_ref())
        })
    }
}

/// Statistics about the global block table
#[derive(Debug, Clone, Default)]
pub struct GlobalTableStats {
    /// Total number of blocks in the table
    pub total_blocks: usize,
    /// Number of unique block checksums
    pub unique_checksums: usize,
    /// Number of duplicate blocks (same content)
    pub duplicate_blocks: usize,
    /// Number of files represented in the table
    pub file_count: usize,
}

/// Compact per-file block reference used for O(1) sequential expected-block checks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FileBlockRef {
    pub checksums: BlockChecksums,
    pub has_duplicates: bool,
}

/// Size in `u64` words of the L1d-resident CRC32 prefilter bitmap (65,536 bits = 8 KiB).
const CRC_FILTER_WORDS: usize = 1024;

#[inline(always)]
fn crc_filter_slot(crc32: Crc32Value) -> (usize, u64) {
    let raw = crc32.as_u32();
    let idx = ((raw ^ (raw >> 16)) & 0xFFFF) as usize;
    (idx >> 6, 1u64 << (idx & 63))
}

/// Global block verification table
///
/// This table provides fast lookup of blocks by their checksums, similar to
/// par2cmdline's VerificationHashTable. It supports:
/// - O(1) sequential expected-block lookup per file
/// - O(1) lookup by CRC32 for initial filtering
/// - Full MD5 verification for confirmed matches
/// - Handling of duplicate blocks (same content in multiple locations)
/// - Efficient iteration over all blocks
pub struct GlobalBlockTable {
    /// L1d-resident 64 Kbit direct-indexed CRC32 prefilter to reject non-matching
    /// rolling-CRC bytes without probing `crc_table`.
    crc_filter: Box<[u64; CRC_FILTER_WORDS]>,
    /// Primary hash table indexed by CRC32 for fast lookup
    crc_table: HashMap<Crc32Value, Vec<GlobalBlockEntry>>,
    /// Per-file ordered block checksums for sequential expected-block checks
    file_blocks: HashMap<FileId, Vec<Option<FileBlockRef>>>,
    /// Statistics about the table
    stats: GlobalTableStats,
    /// Block size for this recovery set
    block_size: u64,
}

impl GlobalBlockTable {
    /// Create a new global block table
    pub fn new(block_size: u64) -> Self {
        Self {
            crc_filter: vec![0u64; CRC_FILTER_WORDS]
                .into_boxed_slice()
                .try_into()
                .expect("exact CRC_FILTER_WORDS allocation"),
            crc_table: HashMap::default(),
            file_blocks: HashMap::default(),
            stats: GlobalTableStats::default(),
            block_size,
        }
    }

    /// Add a block to the table
    pub fn add_block(
        &mut self,
        file_id: FileId,
        block_number: u32,
        md5_hash: Md5Hash,
        crc32: Crc32Value,
        block_size: u64,
    ) {
        let is_first_block = block_number == 0;
        let entry = GlobalBlockEntry::new(
            file_id,
            block_number,
            is_first_block,
            md5_hash,
            crc32,
            block_size,
        );

        // Update statistics and L1d CRC prefilter
        self.stats.total_blocks += 1;
        let (word, mask) = crc_filter_slot(crc32);
        self.crc_filter[word] |= mask;

        let mut existing_duplicate_pos: Option<GlobalBlockPosition> = None;

        // Add to CRC table
        match self.crc_table.entry(crc32) {
            Entry::Occupied(mut occupied) => {
                // Check if we already have this exact block (MD5 match)
                let existing_entries = occupied.get_mut();
                let mut found_duplicate = false;

                for existing in existing_entries.iter_mut() {
                    if existing.checksums.md5_hash == md5_hash {
                        // Found duplicate - add to chain
                        existing_duplicate_pos = Some(existing.position);
                        existing.add_duplicate(entry.clone());
                        self.stats.duplicate_blocks += 1;
                        found_duplicate = true;
                        break;
                    }
                }

                if !found_duplicate {
                    existing_entries.push(entry);
                    self.stats.unique_checksums += 1;
                }
            }
            Entry::Vacant(vacant) => {
                vacant.insert(vec![entry]);
                self.stats.unique_checksums += 1;
            }
        }

        // If this block duplicates an earlier block, mark the earlier slot too so
        // sequential fast-path lookup knows to emit all duplicate positions.
        if let Some(prev_pos) = existing_duplicate_pos {
            if let Some(prev_slots) = self.file_blocks.get_mut(&prev_pos.file_id) {
                if let Some(Some(prev_slot)) = prev_slots.get_mut(prev_pos.block_number as usize) {
                    prev_slot.has_duplicates = true;
                }
            }
        }

        let slots = self.file_blocks.entry(file_id).or_default();
        let idx = block_number as usize;
        if slots.len() <= idx {
            slots.resize(idx + 1, None);
        }
        slots[idx] = Some(FileBlockRef {
            checksums: BlockChecksums { md5_hash, crc32 },
            has_duplicates: existing_duplicate_pos.is_some(),
        });
    }

    /// Fast O(1) L1d prefilter check for rolling-CRC scans.
    ///
    /// Returns `false` only when `crc32` is guaranteed absent from the table.
    #[inline(always)]
    pub fn might_contain_crc32(&self, crc32: Crc32Value) -> bool {
        let (word, mask) = crc_filter_slot(crc32);
        (self.crc_filter[word] & mask) != 0
    }

    /// Find blocks matching the given CRC32
    #[inline(always)]
    pub fn find_by_crc32(&self, crc32: Crc32Value) -> Option<&[GlobalBlockEntry]> {
        if !self.might_contain_crc32(crc32) {
            return None;
        }
        self.crc_table.get(&crc32).map(|v| v.as_slice())
    }

    /// Get ordered block references for a file in O(1) time.
    #[inline(always)]
    pub(crate) fn file_block_slots(&self, file_id: FileId) -> Option<&[Option<FileBlockRef>]> {
        self.file_blocks.get(&file_id).map(|v| v.as_slice())
    }

    /// Get a single expected block reference by `(file_id, block_number)`.
    #[inline(always)]
    pub(crate) fn get_file_block_ref(
        &self,
        file_id: FileId,
        block_number: u32,
    ) -> Option<FileBlockRef> {
        self.file_blocks
            .get(&file_id)
            .and_then(|slots| slots.get(block_number as usize))
            .copied()
            .flatten()
    }

    /// Find exact block match by both CRC32 and MD5
    pub fn find_exact_match(
        &self,
        md5_hash: &Md5Hash,
        crc32: Crc32Value,
    ) -> Option<&GlobalBlockEntry> {
        self.crc_table.get(&crc32).and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry.checksums.md5_hash == *md5_hash)
        })
    }

    /// Get all entries for a specific file
    pub fn get_file_blocks(&self, file_id: FileId) -> Vec<&GlobalBlockEntry> {
        let mut file_blocks = Vec::new();

        for entries in self.crc_table.values() {
            for entry in entries {
                if entry.position.file_id == file_id {
                    file_blocks.push(entry);
                    // Also collect duplicates
                    for duplicate in entry.iter_duplicates().skip(1) {
                        if duplicate.position.file_id == file_id {
                            file_blocks.push(duplicate);
                        }
                    }
                }
            }
        }

        // Sort by block number for consistent ordering
        file_blocks.sort_by_key(|entry| entry.position.block_number);
        file_blocks
    }

    /// Get statistics about the table
    pub fn stats(&self) -> &GlobalTableStats {
        &self.stats
    }

    /// Get the block size for this table
    pub fn block_size(&self) -> u64 {
        self.block_size
    }

    /// Iterate over all unique blocks in the table
    pub fn iter_blocks(&self) -> impl Iterator<Item = &GlobalBlockEntry> {
        self.crc_table.values().flatten()
    }

    /// Check if the table contains any blocks for verification
    pub fn is_empty(&self) -> bool {
        self.crc_table.is_empty()
    }

    /// Update file count statistics
    pub fn update_file_count(&mut self, count: usize) {
        self.stats.file_count = count;
    }
}

/// Builder for constructing a global block table from packet data
pub struct GlobalBlockTableBuilder {
    table: GlobalBlockTable,
    file_count: usize,
}

impl GlobalBlockTableBuilder {
    /// Create a new builder
    pub fn new(block_size: u64) -> Self {
        Self {
            table: GlobalBlockTable::new(block_size),
            file_count: 0,
        }
    }

    /// Add all blocks from a file's slice checksums
    pub fn add_file_blocks(&mut self, file_id: FileId, slice_checksums: &[(Md5Hash, Crc32Value)]) {
        self.file_count += 1;
        self.table
            .file_blocks
            .entry(file_id)
            .or_default()
            .reserve(slice_checksums.len());

        for (block_number, (md5_hash, crc32)) in slice_checksums.iter().enumerate() {
            self.table.add_block(
                file_id,
                block_number as u32,
                *md5_hash,
                *crc32,
                self.table.block_size,
            );
        }
    }

    /// Build the final global block table
    pub fn build(mut self) -> GlobalBlockTable {
        self.table.update_file_count(self.file_count);
        self.table
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_block_table_creation() {
        let table = GlobalBlockTable::new(1024);
        assert_eq!(table.block_size(), 1024);
        assert!(table.is_empty());
        assert_eq!(table.stats().total_blocks, 0);
    }

    #[test]
    fn test_add_and_find_block() {
        let mut table = GlobalBlockTable::new(1024);
        let file_id = FileId::new([1; 16]);
        let md5_hash = Md5Hash::new([2; 16]);
        let crc32 = Crc32Value::new(12345);

        table.add_block(file_id, 0, md5_hash, crc32, 1024);

        // Test CRC32 lookup
        let crc_results = table.find_by_crc32(crc32);
        assert!(crc_results.is_some());
        assert_eq!(crc_results.unwrap().len(), 1);

        // Test per-file sequential block reference lookup
        let block_ref = table.get_file_block_ref(file_id, 0);
        assert!(block_ref.is_some());
        assert_eq!(block_ref.unwrap().checksums.md5_hash, md5_hash);
        assert_eq!(block_ref.unwrap().checksums.crc32, crc32);
        assert!(!block_ref.unwrap().has_duplicates);

        // Test exact match
        let exact_match = table.find_exact_match(&md5_hash, crc32);
        assert!(exact_match.is_some());
        assert_eq!(exact_match.unwrap().position.file_id, file_id);
        assert_eq!(exact_match.unwrap().position.block_number, 0);
        assert!(exact_match.unwrap().position.is_first_block);
    }

    #[test]
    fn test_duplicate_blocks() {
        let mut table = GlobalBlockTable::new(1024);
        let file_id1 = FileId::new([1; 16]);
        let file_id2 = FileId::new([2; 16]);
        let md5_hash = Md5Hash::new([3; 16]);
        let crc32 = Crc32Value::new(54321);

        // Add same block content to two different files
        table.add_block(file_id1, 0, md5_hash, crc32, 1024);
        table.add_block(file_id2, 5, md5_hash, crc32, 1024);

        let stats = table.stats();
        assert_eq!(stats.total_blocks, 2);
        assert_eq!(stats.unique_checksums, 1);
        assert_eq!(stats.duplicate_blocks, 1);

        // Both should be findable
        let crc_results = table.find_by_crc32(crc32).unwrap();
        assert_eq!(crc_results.len(), 1);

        // Check duplicate chain
        let entry = &crc_results[0];
        let duplicates: Vec<_> = entry.iter_duplicates().collect();
        assert_eq!(duplicates.len(), 2);
    }

    #[test]
    fn test_builder() {
        let mut builder = GlobalBlockTableBuilder::new(2048);
        let file_id = FileId::new([4; 16]);
        let checksums = vec![
            (Md5Hash::new([5; 16]), Crc32Value::new(111)),
            (Md5Hash::new([6; 16]), Crc32Value::new(222)),
            (Md5Hash::new([7; 16]), Crc32Value::new(333)),
        ];

        builder.add_file_blocks(file_id, &checksums);
        let table = builder.build();

        assert_eq!(table.stats().total_blocks, 3);
        assert_eq!(table.stats().unique_checksums, 3);
        assert_eq!(table.stats().file_count, 1);

        let file_blocks = table.get_file_blocks(file_id);
        assert_eq!(file_blocks.len(), 3);

        // Check they're sorted by block number
        for (i, block) in file_blocks.iter().enumerate() {
            assert_eq!(block.position.block_number, i as u32);
            assert_eq!(block.position.file_id, file_id);
        }
    }

    #[test]
    fn test_crc_prefilter_has_no_false_negatives_and_rejects_absent_crcs() {
        let mut table = GlobalBlockTable::new(4096);
        let file_id = FileId::new([9; 16]);
        let mut inserted = Vec::new();
        for i in 0..2000u32 {
            let crc = Crc32Value::new(i.wrapping_mul(0x9E37_79B1).wrapping_add(0x1357_9BDF));
            let mut md5 = [0u8; 16];
            md5[..4].copy_from_slice(&i.to_le_bytes());
            table.add_block(file_id, i, Md5Hash::new(md5), crc, 4096);
            inserted.push(crc);
        }

        for crc in inserted {
            assert!(table.might_contain_crc32(crc));
            assert!(table.find_by_crc32(crc).is_some());
        }

        // Across 10,000 arbitrary absent CRCs, the 64 Kbit filter should reject >90%.
        let mut rejected = 0usize;
        for probe in 0..10_000u32 {
            let crc = Crc32Value::new(probe.wrapping_mul(0x85EB_CA6B).wrapping_add(0xC2B2_AE35));
            if table.find_by_crc32(crc).is_none() && !table.might_contain_crc32(crc) {
                rejected += 1;
            }
        }
        assert!(rejected > 9_000, "expected >90% rejection, got {rejected}");
    }
}
