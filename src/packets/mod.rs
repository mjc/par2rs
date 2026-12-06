use binrw::BinReaderExt;
use std::io::{Read, Seek, SeekFrom};

pub mod creator_packet;
pub mod error;
pub mod file_description_packet;
pub mod input_file_slice_checksum_packet;
pub mod main_packet;
pub mod packed_main_packet;
pub mod processing;
pub mod recovery_slice_packet;

pub use creator_packet::CreatorPacket;
pub use error::{PacketParseError, PacketParseResult};
pub use file_description_packet::FileDescriptionPacket;
pub use input_file_slice_checksum_packet::InputFileSliceChecksumPacket;
pub use main_packet::MainPacket;
pub use packed_main_packet::PackedMainPacket;
pub use processing::*;
pub use recovery_slice_packet::{RecoverySliceMetadata, RecoverySlicePacket};

/// PAR2 packet magic bytes signature
/// Reference: par2cmdline-turbo/src/par2fileformat.h
pub const MAGIC_BYTES: &[u8] = b"PAR2\0PKT";

/// Minimum valid packet size (header only)
/// Reference: par2cmdline-turbo/src/par2repairer.cpp:476
pub const MIN_PACKET_SIZE: u64 = 64;

/// Maximum valid packet size (100MB)
/// Reference: par2cmdline-turbo/src/par2repairer.cpp:477-479
pub const MAX_PACKET_SIZE: u64 = 100 * 1024 * 1024;

/// PAR2 packet header (64 bytes)
/// Contains magic bytes, length, MD5 hash, set ID, and packet type
#[derive(Debug, Clone)]
struct PacketHeader {
    /// Raw header bytes (64 bytes total)
    raw: [u8; 64],
    /// Packet type identifier (16 bytes at offset 48)
    packet_type: [u8; 16],
    /// Total packet length including header
    length: u64,
}

impl PacketHeader {
    /// Parse and validate a packet header from a reader
    ///
    /// Reference: par2cmdline-turbo/src/par2repairer.cpp:458-485
    /// Validates magic signature and packet length bounds
    fn parse<R: Read>(reader: &mut R) -> PacketParseResult<Self> {
        let mut header = [0u8; 64];
        reader.read_exact(&mut header).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                PacketParseError::TruncatedData {
                    expected: 64,
                    actual: 0,
                }
            } else {
                PacketParseError::Io(e)
            }
        })?;

        // Validate magic bytes
        let magic: [u8; 8] = header[0..8].try_into().unwrap();
        if magic != *MAGIC_BYTES {
            return Err(PacketParseError::InvalidMagic(magic));
        }

        // Extract and validate packet length
        let length_bytes: [u8; 8] = header[8..16].try_into().unwrap();
        let length = u64::from_le_bytes(length_bytes);
        if !(MIN_PACKET_SIZE..=MAX_PACKET_SIZE).contains(&length) {
            return Err(PacketParseError::InvalidLength(length));
        }

        // Extract packet type
        let packet_type: [u8; 16] = header[48..64].try_into().unwrap();

        Ok(PacketHeader {
            raw: header,
            packet_type,
            length,
        })
    }
}

/// Read the complete packet data into a buffer for fast parsing
///
/// This is a critical optimization: reading the entire packet into memory
/// at once is ~10x faster than letting binrw make many small reads.
///
/// Reference: Original implementation in Packet::parse() - see commit history
fn read_full_packet<R: Read>(reader: &mut R, header: &PacketHeader) -> PacketParseResult<Vec<u8>> {
    let packet_length = header.length as usize;
    let mut packet_data = vec![0u8; packet_length];

    // Copy header we already read
    packet_data[..64].copy_from_slice(&header.raw);

    // Read remaining packet body
    reader.read_exact(&mut packet_data[64..]).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            PacketParseError::TruncatedData {
                expected: packet_length,
                actual: 64, // We got the header but not the body
            }
        } else {
            PacketParseError::Io(e)
        }
    })?;

    Ok(packet_data)
}

#[derive(Debug)]
pub enum Packet {
    Main(MainPacket),
    PackedMain(PackedMainPacket),
    FileDescription(FileDescriptionPacket),
    RecoverySlice(RecoverySlicePacket),
    Creator(CreatorPacket),
    InputFileSliceChecksum(InputFileSliceChecksumPacket),
}

impl Packet {
    pub fn verify(&self) -> bool {
        match self {
            Packet::Main(packet) => packet.verify(),
            Packet::PackedMain(packet) => packet.verify(),
            Packet::FileDescription(packet) => packet.verify(),
            Packet::RecoverySlice(packet) => packet.verify(),
            Packet::Creator(packet) => packet.verify(),
            Packet::InputFileSliceChecksum(packet) => packet.verify(),
        }
    }

    /// Parse a single packet from a reader
    ///
    /// This is the main packet parsing entry point. It:
    /// 1. Reads and validates the 64-byte header
    /// 2. Reads the entire packet into a memory buffer (critical performance optimization)
    /// 3. Parses the packet data using binrw
    ///
    /// Reference: par2cmdline-turbo/src/par2repairer.cpp:458-550
    pub fn parse<R: Read + Seek>(reader: &mut R) -> PacketParseResult<Self> {
        let header = PacketHeader::parse(reader)?;
        let packet_data = read_full_packet(reader, &header)?;

        // Parse from memory buffer (much faster than streaming)
        let mut cursor = std::io::Cursor::new(&packet_data);
        Self::match_packet_type(&mut cursor, &header.packet_type)
    }

    fn match_packet_type<R: Read + Seek>(
        reader: &mut R,
        type_of_packet: &[u8],
    ) -> PacketParseResult<Self> {
        let packet = match type_of_packet {
            main_packet::TYPE_OF_PACKET => reader.read_le::<MainPacket>().ok().map(Packet::Main),
            packed_main_packet::TYPE_OF_PACKET => reader
                .read_le::<PackedMainPacket>()
                .ok()
                .map(Packet::PackedMain),
            file_description_packet::TYPE_OF_PACKET => reader
                .read_le::<FileDescriptionPacket>()
                .ok()
                .map(Packet::FileDescription),
            recovery_slice_packet::TYPE_OF_PACKET => reader
                .read_le::<RecoverySlicePacket>()
                .ok()
                .map(Packet::RecoverySlice),
            creator_packet::TYPE_OF_PACKET => {
                reader.read_le::<CreatorPacket>().ok().map(Packet::Creator)
            }
            input_file_slice_checksum_packet::TYPE_OF_PACKET => reader
                .read_le::<InputFileSliceChecksumPacket>()
                .ok()
                .map(Packet::InputFileSliceChecksum),
            _ => None,
        };

        packet.ok_or_else(|| {
            PacketParseError::UnknownPacketType(type_of_packet.try_into().unwrap_or([0; 16]))
        })
    }
}

/// Parse all packets from a PAR2 file
///
/// This convenience function skips recovery slice data for memory efficiency.
/// For a PAR2 set with 98 recovery blocks of 15MB each, this saves ~1.47GB
/// of temporary allocations during packet parsing.
///
/// Returns empty vector if any I/O errors occur or no valid packets found.
pub fn parse_packets<R: Read + Seek>(reader: &mut R) -> Vec<Packet> {
    let (packets, _recovery_count) = parse_packets_with_options(reader, false);
    packets
}

/// Scan forward to find the next packet magic bytes
///
/// Reference: par2cmdline-turbo/src/par2repairer.cpp:458-485
/// When a packet fails validation, we scan forward byte-by-byte to find
/// the next valid PAR2\0PKT magic sequence, similar to how par2cmdline recovers
/// from corrupted packets.
fn scan_for_next_magic<R: Read>(reader: &mut R) -> std::io::Result<Option<[u8; 8]>> {
    let mut buffer = [0u8; 8];

    // Try to read initial 8 bytes
    if reader.read_exact(&mut buffer).is_err() {
        return Ok(None); // EOF or read error
    }

    // Slide through the stream looking for magic bytes
    // We keep a rolling window of 8 bytes and check if it matches
    loop {
        if buffer == *MAGIC_BYTES {
            return Ok(Some(buffer));
        }

        // Shift buffer left by 1 byte and read next byte
        buffer.rotate_left(1);
        let mut next_byte = [0u8; 1];
        match reader.read_exact(&mut next_byte) {
            Ok(()) => buffer[7] = next_byte[0],
            Err(_) => return Ok(None), // EOF
        }
    }
}

fn rewind_after_invalid_header<R: Seek>(reader: &mut R) -> std::io::Result<()> {
    reader.seek(SeekFrom::Current(-((MIN_PACKET_SIZE as i64) - 1)))?;
    Ok(())
}

/// Parse packets with optional recovery slice inclusion
///
/// When `include_recovery_slices` is false, recovery slice packet headers are still
/// validated (checking magic bytes, packet structure, MD5 if needed), but the actual
/// recovery data is NOT loaded into memory. This provides validation while saving memory.
///
/// When `include_recovery_slices` is true, recovery packets are fully loaded including
/// all recovery data (can be ~15MB per packet).
///
/// For a PAR2 set with 98 recovery blocks of 15MB each, skipping recovery data saves
/// ~1.47GB of temporary allocations during packet parsing.
///
/// Reference: par2cmdline-turbo/src/par2repairer.cpp:458-550
/// The reference implementation reads all packets but we optimize by skipping recovery data.
///
/// Returns (packets, recovery_block_count) where recovery_block_count includes validated
/// recovery blocks even when include_recovery_slices=false.
pub fn parse_packets_with_options<R: Read + Seek>(
    reader: &mut R,
    include_recovery_slices: bool,
) -> (Vec<Packet>, usize) {
    let mut packets = Vec::new();
    let mut recovery_block_count = 0;

    loop {
        // Try to parse packet header
        let header = match PacketHeader::parse(reader) {
            Ok(h) => h,
            Err(PacketParseError::TruncatedData { .. }) => {
                break;
            }
            Err(PacketParseError::InvalidMagic(_)) => {
                // Bad magic - try to find next valid packet by scanning forward
                if rewind_after_invalid_header(reader).is_err() {
                    break;
                }
                if scan_for_next_magic(reader).ok().flatten().is_some() {
                    // Found magic, but we need to rewind 8 bytes so the next parse reads the header
                    if reader.seek(SeekFrom::Current(-8)).is_err() {
                        break;
                    }
                    continue;
                } else {
                    break;
                }
            }
            Err(_) => {
                break;
            }
        };

        // Special handling for recovery slice packets when not loading data
        if !include_recovery_slices && header.packet_type == recovery_slice_packet::TYPE_OF_PACKET {
            match validate_recovery_packet(reader, &header) {
                Ok(()) => {
                    recovery_block_count += 1;
                }
                Err(_) => {
                    // Validation failed - try to find next valid packet
                    if scan_for_next_magic(reader).ok().flatten().is_some() {
                        // Found magic, rewind 8 bytes
                        if reader.seek(SeekFrom::Current(-8)).is_err() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            continue;
        }

        // Read and parse the full packet
        let packet_data = match read_full_packet(reader, &header) {
            Ok(data) => data,
            Err(_) => {
                // Failed to read packet body - try to find next valid packet
                if scan_for_next_magic(reader).ok().flatten().is_some() {
                    if reader.seek(SeekFrom::Current(-8)).is_err() {
                        break;
                    }
                    continue;
                } else {
                    break;
                }
            }
        };

        let mut cursor = std::io::Cursor::new(&packet_data);
        if let Ok(packet) = Packet::match_packet_type(&mut cursor, &header.packet_type) {
            // Count recovery slices when we're loading them
            if matches!(packet, Packet::RecoverySlice(_)) {
                recovery_block_count += 1;
            }
            packets.push(packet);
        }
        // Note: We silently skip unknown packet types to maintain forward compatibility
    }

    (packets, recovery_block_count)
}

/// Parse packets from a filesystem file, validating skipped recovery packets
/// in parallel via Rayon when `include_recovery_slices` is false.
///
/// Preserves the packet ordering and corruption-recovery semantics of
/// [`parse_packets_with_options`], while advancing past recovery slice payloads
/// in O(1) during the header scan and hashing recovery bodies across worker
/// threads.
pub fn parse_packets_from_file_with_options(
    path: &std::path::Path,
    include_recovery_slices: bool,
) -> std::io::Result<(Vec<Packet>, usize)> {
    let file = std::fs::File::open(path)?;

    if include_recovery_slices {
        let mut buffered = std::io::BufReader::with_capacity(1024 * 1024, file);
        return Ok(parse_packets_with_options(&mut buffered, true));
    }

    let metadata = file.metadata()?;
    if !metadata.is_file() {
        let mut buffered = std::io::BufReader::with_capacity(1024 * 1024, file);
        return Ok(parse_packets_with_options(
            &mut buffered,
            include_recovery_slices,
        ));
    }

    parse_packets_from_open_file(path, file, metadata.len())
}

/// Recovery slice packet discovered during the fast header scan, queued for
/// parallel MD5 validation.
struct PendingRecoveryPacket {
    header_offset: u64,
    length: u64,
    expected_md5: [u8; 16],
    hashed_header: [u8; 32],
}

const MIN_RECOVERY_PACKET_SIZE: u64 = 68;
const RECOVERY_VALIDATE_CHUNK_SIZE: usize = 64 * 1024;
const MAX_PENDING_RECOVERY_BATCH: usize = 4096;

#[cfg(unix)]
#[inline]
fn read_exact_at_pos(file: &mut std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
#[inline]
fn read_exact_at_pos(file: &mut std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf)
}

fn find_next_magic_in_file(
    file: &mut std::fs::File,
    mut offset: u64,
    file_len: u64,
) -> std::io::Result<Option<u64>> {
    const SCAN_CHUNK: usize = 8192;
    let mut buf = [0u8; SCAN_CHUNK];
    let mut carry = 0usize;

    while offset < file_len {
        let to_read = (file_len - offset).min((SCAN_CHUNK - carry) as u64) as usize;
        if to_read == 0 {
            break;
        }
        read_exact_at_pos(file, offset, &mut buf[carry..carry + to_read])?;
        let valid_len = carry + to_read;
        if let Some(rel) = buf[..valid_len]
            .windows(MAGIC_BYTES.len())
            .position(|window| window == MAGIC_BYTES)
        {
            return Ok(Some(offset - carry as u64 + rel as u64));
        }
        offset += to_read as u64;
        let keep = valid_len.min(MAGIC_BYTES.len() - 1);
        buf.copy_within(valid_len - keep..valid_len, 0);
        carry = keep;
    }

    Ok(None)
}

#[cfg(unix)]
fn validate_pending_recovery_packet_unix(
    file: &std::fs::File,
    pending: &PendingRecoveryPacket,
    scratch: &mut [u8],
) -> bool {
    use md5::Digest;
    use std::os::unix::fs::FileExt;

    let mut hasher = crate::checksum::new_md5_hasher();
    hasher.update(pending.hashed_header);

    let mut offset = pending.header_offset + MIN_PACKET_SIZE;
    let mut remaining = pending.length - MIN_PACKET_SIZE;
    while remaining > 0 {
        let to_read = remaining.min(scratch.len() as u64) as usize;
        if file.read_exact_at(&mut scratch[..to_read], offset).is_err() {
            return false;
        }
        hasher.update(&scratch[..to_read]);
        offset += to_read as u64;
        remaining -= to_read as u64;
    }

    let computed_md5: [u8; 16] = hasher.finalize().into();
    computed_md5 == pending.expected_md5
}

#[cfg(not(any(unix, windows)))]
fn validate_pending_recovery_packet_seek<R: Read + Seek>(
    file: &mut R,
    pending: &PendingRecoveryPacket,
    scratch: &mut [u8],
) -> bool {
    use md5::Digest;

    if file
        .seek(SeekFrom::Start(pending.header_offset + MIN_PACKET_SIZE))
        .is_err()
    {
        return false;
    }

    let mut hasher = crate::checksum::new_md5_hasher();
    hasher.update(pending.hashed_header);

    let mut remaining = pending.length - MIN_PACKET_SIZE;
    while remaining > 0 {
        let to_read = remaining.min(scratch.len() as u64) as usize;
        if file.read_exact(&mut scratch[..to_read]).is_err() {
            return false;
        }
        hasher.update(&scratch[..to_read]);
        remaining -= to_read as u64;
    }

    let computed_md5: [u8; 16] = hasher.finalize().into();
    computed_md5 == pending.expected_md5
}

#[cfg(unix)]
fn validate_equal_len_recovery_batch_unix(
    file: &std::fs::File,
    batch: &[PendingRecoveryPacket],
    bufs: &mut [Vec<u8>],
) -> usize {
    use crate::checksum::md5x2::Md5State;
    use std::os::unix::fs::FileExt;

    let count = batch.len();
    debug_assert!(count >= 2 && count <= 16);
    let packet_len = batch[0].length;
    debug_assert!(batch.iter().all(|p| p.length == packet_len));

    let mut states: [Md5State; 16] = std::array::from_fn(|_| Md5State::new());
    let mut header_refs = [&[][..]; 16];
    for i in 0..count {
        header_refs[i] = &batch[i].hashed_header[..];
    }
    crate::checksum::md5mb::update_many_equal_len(&mut states[..count], &header_refs[..count]);

    let mut rel_offset = MIN_PACKET_SIZE;
    let mut remaining = packet_len - MIN_PACKET_SIZE;
    let mut read_failed = false;

    while remaining > 0 {
        let to_read = remaining.min(RECOVERY_VALIDATE_CHUNK_SIZE as u64) as usize;
        for i in 0..count {
            let offset = batch[i].header_offset.saturating_add(rel_offset);
            if file.read_exact_at(&mut bufs[i][..to_read], offset).is_err() {
                read_failed = true;
                break;
            }
        }
        if read_failed {
            break;
        }
        let mut slice_refs = [&[][..]; 16];
        for i in 0..count {
            slice_refs[i] = &bufs[i][..to_read];
        }
        crate::checksum::md5mb::update_many_equal_len(&mut states[..count], &slice_refs[..count]);
        rel_offset += to_read as u64;
        remaining -= to_read as u64;
    }

    if read_failed {
        // Fall back per-packet so an I/O error on one packet does not reject valid siblings.
        let scratch = &mut bufs[0];
        return batch
            .iter()
            .map(|item| usize::from(validate_pending_recovery_packet_unix(file, item, scratch)))
            .sum();
    }

    let mut valid = 0usize;
    for (state, item) in states.into_iter().take(count).zip(batch.iter()) {
        if state.finalize_bytes() == item.expected_md5 {
            valid += 1;
        }
    }
    valid
}

#[cfg(unix)]
fn validate_pending_recovery_packets_parallel(
    _path: &std::path::Path,
    file: &std::fs::File,
    pending: &[PendingRecoveryPacket],
) -> usize {
    use rayon::prelude::*;

    let lanes = crate::checksum::md5mb::active_md5_lanes().min(16);
    let threads = rayon::current_num_threads().max(1);
    // Size SIMD multi-buffer chunks to keep all Rayon threads busy rather than
    // collapsing a 4..16-packet volume into a single serial I/O task.
    let target_batch = (pending.len() / threads).min(lanes);
    if target_batch >= 4 {
        return pending
            .par_chunks(target_batch)
            .map_init(
                || {
                    (0..target_batch)
                        .map(|_| vec![0u8; RECOVERY_VALIDATE_CHUNK_SIZE])
                        .collect::<Vec<_>>()
                },
                |bufs, chunk| {
                    if chunk.len() >= 4 && chunk.iter().all(|p| p.length == chunk[0].length) {
                        validate_equal_len_recovery_batch_unix(file, chunk, bufs)
                    } else {
                        let scratch = &mut bufs[0];
                        chunk
                            .iter()
                            .map(|item| {
                                usize::from(validate_pending_recovery_packet_unix(
                                    file, item, scratch,
                                ))
                            })
                            .sum()
                    }
                },
            )
            .sum();
    }

    pending
        .par_iter()
        .map_init(
            || vec![0u8; RECOVERY_VALIDATE_CHUNK_SIZE],
            |scratch, item| usize::from(validate_pending_recovery_packet_unix(file, item, scratch)),
        )
        .sum()
}

#[cfg(windows)]
fn validate_pending_recovery_packet_windows(
    file: &std::fs::File,
    pending: &PendingRecoveryPacket,
    scratch: &mut [u8],
) -> bool {
    use md5::Digest;
    use std::os::windows::fs::FileExt;

    let mut hasher = crate::checksum::new_md5_hasher();
    hasher.update(pending.hashed_header);

    let mut offset = pending.header_offset + MIN_PACKET_SIZE;
    let mut remaining = pending.length - MIN_PACKET_SIZE;
    while remaining > 0 {
        let to_read = remaining.min(scratch.len() as u64) as usize;
        let mut filled = 0usize;
        while filled < to_read {
            match file.seek_read(&mut scratch[filled..to_read], offset + filled as u64) {
                Ok(0) | Err(_) => return false,
                Ok(n) => filled += n,
            }
        }
        hasher.update(&scratch[..to_read]);
        offset += to_read as u64;
        remaining -= to_read as u64;
    }

    let computed_md5: [u8; 16] = hasher.finalize().into();
    computed_md5 == pending.expected_md5
}

#[cfg(windows)]
fn validate_pending_recovery_packets_parallel(
    _path: &std::path::Path,
    file: &std::fs::File,
    pending: &[PendingRecoveryPacket],
) -> usize {
    use rayon::prelude::*;

    pending
        .par_iter()
        .map_init(
            || vec![0u8; RECOVERY_VALIDATE_CHUNK_SIZE],
            |scratch, item| {
                usize::from(validate_pending_recovery_packet_windows(
                    file, item, scratch,
                ))
            },
        )
        .sum()
}

#[cfg(not(any(unix, windows)))]
fn validate_pending_recovery_packets_parallel(
    path: &std::path::Path,
    file: &std::fs::File,
    pending: &[PendingRecoveryPacket],
) -> usize {
    use rayon::prelude::*;
    use std::sync::Mutex;

    let fallback_file = Mutex::new(file);
    pending
        .par_iter()
        .map_init(
            || {
                (
                    std::fs::File::open(path).ok(),
                    vec![0u8; RECOVERY_VALIDATE_CHUNK_SIZE],
                )
            },
            |(file_opt, scratch), item| {
                if let Some(worker_file) = file_opt.as_mut() {
                    return usize::from(validate_pending_recovery_packet_seek(
                        worker_file,
                        item,
                        scratch,
                    ));
                }
                let shared = fallback_file
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let mut file_ref = &**shared;
                usize::from(validate_pending_recovery_packet_seek(
                    &mut file_ref,
                    item,
                    scratch,
                ))
            },
        )
        .sum()
}

fn validate_pending_recovery_batch(
    path: &std::path::Path,
    scan_file: &mut std::fs::File,
    pending_recovery: &mut Vec<PendingRecoveryPacket>,
) -> usize {
    if pending_recovery.is_empty() {
        return 0;
    }

    let valid = if pending_recovery.len() == 1 || rayon::current_num_threads() <= 1 {
        let mut scratch = vec![0u8; RECOVERY_VALIDATE_CHUNK_SIZE];
        pending_recovery
            .iter()
            .filter(|pending| {
                #[cfg(unix)]
                {
                    validate_pending_recovery_packet_unix(scan_file, pending, &mut scratch)
                }
                #[cfg(windows)]
                {
                    validate_pending_recovery_packet_windows(scan_file, pending, &mut scratch)
                }
                #[cfg(not(any(unix, windows)))]
                {
                    validate_pending_recovery_packet_seek(scan_file, pending, &mut scratch)
                }
            })
            .count()
    } else {
        validate_pending_recovery_packets_parallel(path, scan_file, pending_recovery)
    };

    pending_recovery.clear();
    valid
}

fn parse_packets_from_open_file(
    path: &std::path::Path,
    mut scan_file: std::fs::File,
    file_len: u64,
) -> std::io::Result<(Vec<Packet>, usize)> {
    let mut packets = Vec::new();
    let mut pending_recovery = Vec::new();
    let mut recovery_block_count = 0usize;
    let mut pos: u64 = 0;

    while pos + MIN_PACKET_SIZE <= file_len {
        let mut raw = [0u8; 64];
        if read_exact_at_pos(&mut scan_file, pos, &mut raw).is_err() {
            break;
        }

        let magic: [u8; 8] = raw[0..8].try_into().unwrap();
        if magic != *MAGIC_BYTES {
            match find_next_magic_in_file(&mut scan_file, pos + 1, file_len) {
                Ok(Some(magic_pos)) => {
                    pos = magic_pos;
                    continue;
                }
                _ => break,
            }
        }

        let length = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        if !(MIN_PACKET_SIZE..=MAX_PACKET_SIZE).contains(&length) {
            break;
        }

        let packet_type: [u8; 16] = raw[48..64].try_into().unwrap();
        let body_offset = pos + MIN_PACKET_SIZE;

        if packet_type == recovery_slice_packet::TYPE_OF_PACKET {
            if length < MIN_RECOVERY_PACKET_SIZE {
                match find_next_magic_in_file(&mut scan_file, body_offset, file_len) {
                    Ok(Some(magic_pos)) => {
                        pos = magic_pos;
                        continue;
                    }
                    _ => break,
                }
            }

            match pos.checked_add(length) {
                Some(packet_end) if packet_end <= file_len => {
                    let mut expected_md5 = [0u8; 16];
                    expected_md5.copy_from_slice(&raw[16..32]);
                    let mut hashed_header = [0u8; 32];
                    hashed_header.copy_from_slice(&raw[32..64]);
                    pending_recovery.push(PendingRecoveryPacket {
                        header_offset: pos,
                        length,
                        expected_md5,
                        hashed_header,
                    });
                    if pending_recovery.len() >= MAX_PENDING_RECOVERY_BATCH {
                        recovery_block_count += validate_pending_recovery_batch(
                            path,
                            &mut scan_file,
                            &mut pending_recovery,
                        );
                    }
                    pos = packet_end;
                    continue;
                }
                _ => break,
            }
        }

        let Some(packet_end) = pos.checked_add(length) else {
            break;
        };
        if packet_end > file_len {
            break;
        }

        let packet_length = length as usize;
        let mut packet_data = vec![0u8; packet_length];
        packet_data[..64].copy_from_slice(&raw);
        if read_exact_at_pos(&mut scan_file, body_offset, &mut packet_data[64..]).is_err() {
            match find_next_magic_in_file(&mut scan_file, body_offset, file_len) {
                Ok(Some(magic_pos)) => {
                    pos = magic_pos;
                    continue;
                }
                _ => break,
            }
        }

        let mut cursor = std::io::Cursor::new(&packet_data);
        if let Ok(packet) = Packet::match_packet_type(&mut cursor, &packet_type) {
            packets.push(packet);
        }
        pos = packet_end;
    }

    recovery_block_count +=
        validate_pending_recovery_batch(path, &mut scan_file, &mut pending_recovery);

    Ok((packets, recovery_block_count))
}

/// Validate a recovery packet by streaming its body into an MD5 hasher
/// without allocating heap memory for the recovery payload.
fn validate_recovery_packet<R: Read + Seek>(
    reader: &mut R,
    header: &PacketHeader,
) -> std::io::Result<()> {
    use md5::Digest;

    if header.length < MIN_RECOVERY_PACKET_SIZE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Recovery packet length {} is smaller than minimum {}",
                header.length, MIN_RECOVERY_PACKET_SIZE
            ),
        ));
    }

    let mut hasher = crate::checksum::new_md5_hasher();
    // Hash set_id (32..48) and packet_type (48..64) from the already-read header
    hasher.update(&header.raw[32..64]);

    let mut exponent_bytes = [0u8; 4];
    reader.read_exact(&mut exponent_bytes).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Truncated recovery packet exponent",
            )
        } else {
            e
        }
    })?;
    let exponent = u32::from_le_bytes(exponent_bytes);
    hasher.update(exponent_bytes);

    let mut remaining = (header.length - MIN_RECOVERY_PACKET_SIZE) as usize;
    let mut chunk_buf = [0u8; 16 * 1024];
    while remaining > 0 {
        let to_read = remaining.min(chunk_buf.len());
        match reader.read(&mut chunk_buf[..to_read]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Truncated recovery packet body",
                ));
            }
            Ok(n) => {
                hasher.update(&chunk_buf[..n]);
                remaining -= n;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }

    let computed_md5: [u8; 16] = hasher.finalize().into();
    if computed_md5 != header.raw[16..32] {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Recovery packet MD5 verification failed for exponent {}",
                exponent
            ),
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Helper to create a valid minimal packet header
    fn create_valid_header(packet_type: &[u8; 16], length: u64) -> Vec<u8> {
        let mut data = vec![0u8; length as usize];
        data[0..8].copy_from_slice(MAGIC_BYTES);
        data[8..16].copy_from_slice(&length.to_le_bytes());
        // MD5 hash at 16..32 (zeros for test)
        // Set ID at 32..48 (zeros for test)
        data[48..64].copy_from_slice(packet_type);
        data
    }

    mod packet_header_parsing {
        use super::*;

        #[test]
        fn parse_valid_header() {
            let header_bytes = create_valid_header(&[0u8; 16], 64);
            let mut cursor = Cursor::new(&header_bytes[..64]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(result.is_ok());
            let header = result.unwrap();
            assert_eq!(header.length, 64);
        }

        #[test]
        fn parse_invalid_magic_bytes() {
            let mut data = [0u8; 64];
            data[0..8].copy_from_slice(b"INVALID!");
            let mut cursor = Cursor::new(&data[..]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidMagic(_))));
        }

        #[test]
        fn parse_length_too_small() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&(63u64).to_le_bytes());
            let mut cursor = Cursor::new(&data[..64]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidLength(63))));
        }

        #[test]
        fn parse_length_at_minimum() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&(64u64).to_le_bytes());
            let mut cursor = Cursor::new(&data[..64]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(result.is_ok());
        }

        #[test]
        fn parse_length_too_large() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&(MAX_PACKET_SIZE + 1).to_le_bytes());
            let mut cursor = Cursor::new(&data[..64]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidLength(_))));
        }

        #[test]
        fn parse_length_at_maximum() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&MAX_PACKET_SIZE.to_le_bytes());
            let mut cursor = Cursor::new(&data[..64]);
            let result = PacketHeader::parse(&mut cursor);
            assert!(result.is_ok());
        }

        #[test]
        fn parse_truncated_header() {
            let data = vec![0u8; 32]; // Only half a header
            let mut cursor = Cursor::new(&data);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(
                result,
                Err(PacketParseError::TruncatedData { .. })
            ));
        }

        #[test]
        fn parse_empty_reader() {
            let data = Vec::<u8>::new();
            let mut cursor = Cursor::new(&data);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(
                result,
                Err(PacketParseError::TruncatedData { .. })
            ));
        }
    }

    mod full_packet_reading {
        use super::*;

        #[test]
        fn read_complete_packet() {
            let packet_data = create_valid_header(&[0u8; 16], 128);
            let mut cursor = Cursor::new(&packet_data);
            let header = PacketHeader::parse(&mut cursor).unwrap();
            let result = read_full_packet(&mut cursor, &header);
            assert!(result.is_ok());
            assert_eq!(result.unwrap().len(), 128);
        }

        #[test]
        fn read_truncated_packet() {
            let mut packet_data = create_valid_header(&[0u8; 16], 256);
            packet_data.truncate(100); // Truncate to less than claimed length
            let mut cursor = Cursor::new(&packet_data);
            let header = PacketHeader::parse(&mut cursor).unwrap();
            let result = read_full_packet(&mut cursor, &header);
            assert!(matches!(
                result,
                Err(PacketParseError::TruncatedData { .. })
            ));
        }

        #[test]
        fn read_minimum_size_packet() {
            let packet_data = create_valid_header(&[0u8; 16], 64);
            let mut cursor = Cursor::new(&packet_data);
            let header = PacketHeader::parse(&mut cursor).unwrap();
            let result = read_full_packet(&mut cursor, &header);
            assert!(result.is_ok());
            assert_eq!(result.unwrap().len(), 64);
        }
    }

    mod packet_parsing {
        use super::*;

        #[test]
        fn parse_unknown_packet_type() {
            let unknown_type = [0xFFu8; 16];
            let packet_data = create_valid_header(&unknown_type, 64);
            let mut cursor = Cursor::new(&packet_data);
            let result = Packet::parse(&mut cursor);
            assert!(matches!(
                result,
                Err(PacketParseError::UnknownPacketType(_))
            ));
        }

        #[test]
        fn parse_empty_file() {
            let data = Vec::<u8>::new();
            let mut cursor = Cursor::new(&data);
            let result = Packet::parse(&mut cursor);
            assert!(matches!(
                result,
                Err(PacketParseError::TruncatedData { .. })
            ));
        }

        #[test]
        fn parse_corrupted_magic() {
            let data = vec![0xFFu8; 128];
            let mut cursor = Cursor::new(&data);
            let result = Packet::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidMagic(_))));
        }
    }

    mod parse_packets_with_options {
        use super::*;

        #[test]
        fn parse_empty_file() {
            let data = Vec::<u8>::new();
            let mut cursor = Cursor::new(&data);
            let packets = parse_packets(&mut cursor);
            assert!(packets.is_empty());
        }

        #[test]
        fn parse_file_with_invalid_magic() {
            let data = vec![0xFFu8; 1000];
            let mut cursor = Cursor::new(&data);
            let packets = parse_packets(&mut cursor);
            assert!(packets.is_empty());
        }

        #[test]
        fn parse_recovers_when_magic_starts_inside_invalid_header() {
            let mut data = Vec::new();
            data.push(0xFF);
            data.extend_from_slice(include_bytes!(
                "../../tests/fixtures/packets/CreatorPacket.par2"
            ));

            let mut cursor = Cursor::new(&data);
            let packets = parse_packets(&mut cursor);

            assert_eq!(packets.len(), 1);
            assert!(matches!(packets[0], Packet::Creator(_)));
        }

        #[test]
        fn parse_multiple_unknown_packets() {
            let unknown_type = [0xFFu8; 16];
            let mut data = Vec::new();

            // Create two unknown packets
            data.extend_from_slice(&create_valid_header(&unknown_type, 64));
            data.extend_from_slice(&create_valid_header(&unknown_type, 64));

            let mut cursor = Cursor::new(&data);
            let packets = parse_packets(&mut cursor);
            // Unknown packets are silently skipped for forward compatibility
            assert!(packets.is_empty());
        }

        #[test]
        fn parse_stops_on_invalid_length() {
            let mut data = Vec::new();

            // First packet valid, second has invalid length
            data.extend_from_slice(&create_valid_header(&[0u8; 16], 64));

            let mut invalid_packet = create_valid_header(&[0u8; 16], 64);
            invalid_packet[8..16].copy_from_slice(&(MAX_PACKET_SIZE + 1).to_le_bytes());
            data.extend_from_slice(&invalid_packet);

            let mut cursor = Cursor::new(&data);
            let packets = parse_packets(&mut cursor);
            // Should stop parsing at the invalid packet
            assert_eq!(packets.len(), 0); // First packet is also unknown type
        }

        #[test]
        fn parse_recovery_skip_option() {
            // Create a 16-byte array for the recovery packet type
            let mut recovery_type = [0u8; 16];
            recovery_type.copy_from_slice(recovery_slice_packet::TYPE_OF_PACKET);

            // Test that recovery packet detection works
            // We can't easily test actual parsing without a valid recovery packet,
            // but we can verify the TYPE_OF_PACKET constant is correct
            assert_eq!(recovery_type.len(), 16);

            // The actual skip behavior is tested in integration tests with real PAR2 files
            // This unit test just validates the basic structure
        }
    }

    mod edge_cases {
        use super::*;

        #[test]
        fn boundary_length_63() {
            let mut data = create_valid_header(&[0u8; 16], 64); // Create full header
            data[8..16].copy_from_slice(&(63u64).to_le_bytes()); // Change length field to 63
            let mut cursor = Cursor::new(&data);
            let result = Packet::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidLength(63))));
        }

        #[test]
        fn boundary_length_64() {
            let data = create_valid_header(&[0xFFu8; 16], 64);
            let mut cursor = Cursor::new(&data);
            let result = Packet::parse(&mut cursor);
            // Will fail on unknown packet type, but length validation passed
            assert!(matches!(
                result,
                Err(PacketParseError::UnknownPacketType(_))
            ));
        }

        #[test]
        fn max_packet_size() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&MAX_PACKET_SIZE.to_le_bytes());
            let mut cursor = Cursor::new(&data);
            let header = PacketHeader::parse(&mut cursor);
            assert!(header.is_ok());
            assert_eq!(header.unwrap().length, MAX_PACKET_SIZE);
        }

        #[test]
        fn max_packet_size_plus_one() {
            let mut data = create_valid_header(&[0u8; 16], 64);
            data[8..16].copy_from_slice(&(MAX_PACKET_SIZE + 1).to_le_bytes());
            let mut cursor = Cursor::new(&data);
            let result = PacketHeader::parse(&mut cursor);
            assert!(matches!(result, Err(PacketParseError::InvalidLength(_))));
        }

        #[test]
        fn scan_for_next_magic_finds_magic() {
            // Test that scan_for_next_magic can find PAR2 magic in garbage data
            let mut data = Vec::new();

            // Add garbage bytes
            data.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
            data.extend_from_slice(&[0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00]);

            // Add PAR2 magic
            data.extend_from_slice(MAGIC_BYTES);

            let mut cursor = Cursor::new(&data);
            let result = scan_for_next_magic(&mut cursor);

            assert!(result.is_ok());
            let magic = result.unwrap();
            assert!(magic.is_some());
            assert_eq!(magic.unwrap(), MAGIC_BYTES);

            // Cursor should be positioned right after the magic
            let pos = cursor.position();
            assert_eq!(pos, 24); // 16 garbage bytes + 8 magic bytes
        }

        #[test]
        fn scan_for_next_magic_no_magic_found() {
            // Test that scan_for_next_magic returns None when no magic is found
            let data = vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
            let mut cursor = Cursor::new(&data);
            let result = scan_for_next_magic(&mut cursor);

            assert!(result.is_ok());
            assert!(result.unwrap().is_none());
        }

        #[test]
        fn scan_for_next_magic_empty_reader() {
            // Test that scan_for_next_magic handles empty input
            let data = Vec::<u8>::new();
            let mut cursor = Cursor::new(&data);
            let result = scan_for_next_magic(&mut cursor);

            assert!(result.is_ok());
            assert!(result.unwrap().is_none());
        }

        #[test]
        fn scan_for_next_magic_at_beginning() {
            // Test that scan_for_next_magic finds magic at the very start
            let mut data = Vec::new();
            data.extend_from_slice(MAGIC_BYTES);
            data.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]); // Some trailing data

            let mut cursor = Cursor::new(&data);
            let result = scan_for_next_magic(&mut cursor);

            assert!(result.is_ok());
            let magic = result.unwrap();
            assert!(magic.is_some());
            assert_eq!(magic.unwrap(), MAGIC_BYTES);
        }

        #[test]
        fn scan_for_next_magic_partial_match() {
            // Test that scan_for_next_magic doesn't false-positive on partial matches
            let mut data = Vec::new();

            // Add partial magic (first 7 bytes of PAR2 magic)
            data.extend_from_slice(&[0x50, 0x41, 0x52, 0x32, 0x00, 0x50, 0x4B]);
            // Add garbage
            data.extend_from_slice(&[0xFF]);
            // Add more garbage
            data.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
            // Add real magic
            data.extend_from_slice(MAGIC_BYTES);

            let mut cursor = Cursor::new(&data);
            let result = scan_for_next_magic(&mut cursor);

            assert!(result.is_ok());
            let magic = result.unwrap();
            assert!(magic.is_some());
            // Should find the real magic at byte 12 (7 + 1 + 4)
            let pos = cursor.position();
            assert_eq!(pos, 20); // 12 bytes before magic + 8 magic bytes
        }

        #[test]
        fn corrupt_packet_recovery() {
            // Test that we can recover from a corrupt packet by finding the next valid magic
            // Simulates the scenario from vol003-007.par2 where a recovery packet has
            // corrupt length/MD5 but we can find the next valid packet

            let mut file_data = Vec::new();

            // 1. Valid Main packet (92 bytes)
            let mut main_type = [0u8; 16];
            main_type.copy_from_slice(main_packet::TYPE_OF_PACKET);
            let mut main_packet = create_valid_header(&main_type, 92);
            // Add minimal body (slice_size + file_count)
            main_packet.extend_from_slice(&5242880u64.to_le_bytes()); // slice size
            main_packet.extend_from_slice(&1u32.to_le_bytes()); // 1 file
            main_packet.extend_from_slice(&[0u8; 16]); // 1 file ID
            file_data.extend_from_slice(&main_packet);

            // 2. Corrupt recovery packet - valid header but wrong length field
            // Header says 200 bytes but we'll put garbage data
            let mut recovery_type = [0u8; 16];
            recovery_type.copy_from_slice(recovery_slice_packet::TYPE_OF_PACKET);
            let mut corrupt_recovery = vec![0u8; 64];
            corrupt_recovery[0..8].copy_from_slice(MAGIC_BYTES);
            corrupt_recovery[8..16].copy_from_slice(&200u64.to_le_bytes()); // Says 200 bytes
            corrupt_recovery[16..32].copy_from_slice(&[0x99u8; 16]); // Bad MD5
            corrupt_recovery[32..48].copy_from_slice(&[0xAAu8; 16]); // Set ID
            corrupt_recovery[48..64].copy_from_slice(&recovery_type);
            // Add 4 bytes exponent
            corrupt_recovery.extend_from_slice(&3u32.to_le_bytes());
            // Add garbage data (but NOT 200 bytes total - simulate corruption)
            corrupt_recovery.extend_from_slice(&[0x42u8; 500]); // Way more than header claims
            file_data.extend_from_slice(&corrupt_recovery);

            // 3. Add some garbage bytes before next packet
            file_data.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);

            // 4. Valid Creator packet (88 bytes)
            let mut creator_type = [0u8; 16];
            creator_type.copy_from_slice(creator_packet::TYPE_OF_PACKET);
            let mut creator_packet = create_valid_header(&creator_type, 88);
            creator_packet.extend_from_slice(b"par2rs test\0\0\0\0\0\0\0\0\0\0\0\0\0"); // 24 byte client string
            file_data.extend_from_slice(&creator_packet);

            // Try to parse - should skip corrupt packet and find valid ones
            let mut cursor = Cursor::new(&file_data);
            let (packets, _recovery_count) = parse_packets_with_options(&mut cursor, false);

            // Should have found the Main and Creator packets, skipped the corrupt recovery
            assert!(!packets.is_empty(), "Should find at least main packet");
            assert!(
                matches!(packets[0], Packet::Main(_)),
                "First packet should be Main"
            );
        }

        #[test]
        fn streaming_recovery_validation_spans_multiple_chunks_and_advances_cursor() {
            let exponent = 7u32;
            let recovery_data: Vec<u8> = (0..(50 * 1024)).map(|i| (i % 251) as u8).collect();
            let set_id = [0x22u8; 16];
            let recovery_type = recovery_slice_packet::TYPE_OF_PACKET;

            let mut md5_input = Vec::with_capacity(36 + recovery_data.len());
            md5_input.extend_from_slice(&set_id);
            md5_input.extend_from_slice(recovery_type);
            md5_input.extend_from_slice(&exponent.to_le_bytes());
            md5_input.extend_from_slice(&recovery_data);
            let md5 = crate::checksum::compute_md5_bytes(&md5_input);

            let total_length = 68u64 + recovery_data.len() as u64;
            let mut stream = Vec::new();
            stream.extend_from_slice(MAGIC_BYTES);
            stream.extend_from_slice(&total_length.to_le_bytes());
            stream.extend_from_slice(&md5);
            stream.extend_from_slice(&set_id);
            stream.extend_from_slice(recovery_type);
            stream.extend_from_slice(&exponent.to_le_bytes());
            stream.extend_from_slice(&recovery_data);

            // Follow immediately with a Creator packet to confirm exact stream positioning.
            stream.extend_from_slice(include_bytes!(
                "../../tests/fixtures/packets/CreatorPacket.par2"
            ));

            let mut cursor = Cursor::new(&stream);
            let (packets, recovery_count) = parse_packets_with_options(&mut cursor, false);
            assert_eq!(recovery_count, 1);
            assert_eq!(packets.len(), 1);
            assert!(matches!(packets[0], Packet::Creator(_)));
        }

        #[test]
        fn streaming_recovery_validation_rejects_short_header_length() {
            let mut recovery_type = [0u8; 16];
            recovery_type.copy_from_slice(recovery_slice_packet::TYPE_OF_PACKET);
            let short_packet = create_valid_header(&recovery_type, 64);

            let mut cursor = Cursor::new(&short_packet);
            let (packets, recovery_count) = parse_packets_with_options(&mut cursor, false);
            assert_eq!(recovery_count, 0);
            assert!(packets.is_empty());
        }

        fn build_valid_recovery_packet_bytes(
            set_id: [u8; 16],
            exponent: u32,
            payload: &[u8],
        ) -> Vec<u8> {
            let recovery_type = recovery_slice_packet::TYPE_OF_PACKET;
            let mut md5_input = Vec::with_capacity(36 + payload.len());
            md5_input.extend_from_slice(&set_id);
            md5_input.extend_from_slice(recovery_type);
            md5_input.extend_from_slice(&exponent.to_le_bytes());
            md5_input.extend_from_slice(payload);
            let md5 = crate::checksum::compute_md5_bytes(&md5_input);

            let total_length = 68u64 + payload.len() as u64;
            let mut out = Vec::with_capacity(total_length as usize);
            out.extend_from_slice(MAGIC_BYTES);
            out.extend_from_slice(&total_length.to_le_bytes());
            out.extend_from_slice(&md5);
            out.extend_from_slice(&set_id);
            out.extend_from_slice(recovery_type);
            out.extend_from_slice(&exponent.to_le_bytes());
            out.extend_from_slice(payload);
            out
        }

        #[test]
        fn parallel_file_recovery_validation_accepts_valid_and_rejects_corrupted() {
            use std::io::Write;

            let set_id = [0x44u8; 16];
            let creator_bytes = include_bytes!("../../tests/fixtures/packets/CreatorPacket.par2");

            let mut file_bytes = Vec::new();
            file_bytes.extend_from_slice(creator_bytes);

            // 8 valid recovery slices spanning > 64 KiB each (exercises multi-chunk pread)
            // plus 1 corrupted recovery slice in the middle whose payload bit is flipped.
            for exp in 0u32..9 {
                let payload: Vec<u8> = (0..(72 * 1024))
                    .map(|i| ((i + exp as usize * 37) % 251) as u8)
                    .collect();
                let mut pkt = build_valid_recovery_packet_bytes(set_id, exp, &payload);
                if exp == 4 {
                    // Corrupt a byte deep inside the recovery payload
                    pkt[68 + 40_000] ^= 0x5A;
                }
                file_bytes.extend_from_slice(&pkt);
            }

            // Append a second distinct Creator packet after all recovery slices to confirm ordering.
            let second_creator = {
                use md5::Digest;
                let creator_info = b"par2rs-second-creator-order-test";
                let packet_len = 64u64 + creator_info.len() as u64;
                let mut pkt = Vec::with_capacity(packet_len as usize);
                pkt.extend_from_slice(MAGIC_BYTES);
                pkt.extend_from_slice(&packet_len.to_le_bytes());
                pkt.extend_from_slice(&[0u8; 16]); // MD5 placeholder
                pkt.extend_from_slice(&set_id);
                pkt.extend_from_slice(creator_packet::TYPE_OF_PACKET);
                pkt.extend_from_slice(creator_info);
                let mut hasher = crate::checksum::new_md5_hasher();
                hasher.update(&pkt[32..]);
                let digest: [u8; 16] = hasher.finalize().into();
                pkt[16..32].copy_from_slice(&digest);
                pkt
            };
            file_bytes.extend_from_slice(&second_creator);

            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            tmp.write_all(&file_bytes).unwrap();
            tmp.flush().unwrap();

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let (file_packets, file_recovery_count) = pool
                .install(|| parse_packets_from_file_with_options(tmp.path(), false))
                .unwrap();

            let mut cursor = Cursor::new(&file_bytes);
            let (stream_packets, stream_recovery_count) =
                parse_packets_with_options(&mut cursor, false);

            assert_eq!(file_recovery_count, 8, "corrupted slice 4 must be rejected");
            assert_eq!(file_recovery_count, stream_recovery_count);
            assert_eq!(file_packets.len(), 2);
            assert_eq!(file_packets.len(), stream_packets.len());
            match (&file_packets[0], &file_packets[1]) {
                (Packet::Creator(first), Packet::Creator(second)) => {
                    assert_ne!(first.creator_info, second.creator_info);
                    assert_eq!(second.creator_info, b"par2rs-second-creator-order-test");
                }
                other => panic!("expected two distinct Creator packets in order, got {other:?}"),
            }
        }

        #[test]
        fn parallel_file_recovery_validation_recovers_after_corrupt_packet_and_truncation() {
            use std::io::Write;

            let set_id = [0x55u8; 16];
            let creator_bytes = include_bytes!("../../tests/fixtures/packets/CreatorPacket.par2");

            let mut file_bytes = Vec::new();
            file_bytes.extend_from_slice(creator_bytes);
            file_bytes.extend_from_slice(&build_valid_recovery_packet_bytes(
                set_id,
                0,
                &vec![0x11u8; 1024],
            ));

            // Corrupt recovery packet with bogus length followed by garbage before next Creator packet
            let mut corrupt = build_valid_recovery_packet_bytes(set_id, 1, &vec![0x22u8; 256]);
            corrupt[16..32].fill(0x99); // bad MD5
            file_bytes.extend_from_slice(&corrupt);
            file_bytes.extend_from_slice(&[0x77u8; 9000]); // spans > 8 KiB magic-scan chunk
            file_bytes.extend_from_slice(creator_bytes);

            // Trailing valid recovery packet followed by a truncated recovery packet at EOF
            file_bytes.extend_from_slice(&build_valid_recovery_packet_bytes(
                set_id,
                2,
                &vec![0x33u8; 2048],
            ));
            let mut truncated = build_valid_recovery_packet_bytes(set_id, 3, &vec![0x44u8; 2048]);
            truncated.truncate(120);
            file_bytes.extend_from_slice(&truncated);

            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            tmp.write_all(&file_bytes).unwrap();
            tmp.flush().unwrap();

            let (file_packets, file_recovery_count) =
                parse_packets_from_file_with_options(tmp.path(), false).unwrap();

            let mut cursor = Cursor::new(&file_bytes);
            let (stream_packets, stream_recovery_count) =
                parse_packets_with_options(&mut cursor, false);

            assert_eq!(file_recovery_count, 2);
            assert_eq!(file_recovery_count, stream_recovery_count);
            assert_eq!(file_packets.len(), 2);
            assert_eq!(file_packets.len(), stream_packets.len());
        }

        #[test]
        fn test_parse_file_recovery_packets_md5mb_batch_validation() {
            use std::io::Write;

            let set_id = [0x3Au8; 16];
            let mut file_bytes = Vec::new();
            // Emit enough equal-length recovery packets to exercise full md5mb batches
            // plus a 2-packet tail in a deterministic 2-thread Rayon pool (independent
            // of host CPU count).
            let lanes = crate::checksum::md5mb::active_md5_lanes();
            let total_packets = if cfg!(unix) && lanes >= 4 {
                (2 * lanes + 2) as u32
            } else {
                18u32
            };
            let bad_in_batch = 1u32;
            let bad_in_tail = total_packets - 1;
            let payload_len = 80 * 1024usize;
            for exp in 0u32..total_packets {
                let data: Vec<u8> = (0..payload_len)
                    .map(|i| ((i.wrapping_mul(31) ^ (exp as usize * 17)) & 0xFF) as u8)
                    .collect();
                let mut pkt = build_valid_recovery_packet_bytes(set_id, exp, &data);
                if exp == bad_in_batch || exp == bad_in_tail {
                    let last = pkt.len() - 1;
                    pkt[last] ^= 0xFF;
                }
                file_bytes.extend_from_slice(&pkt);
            }

            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            tmp.write_all(&file_bytes).unwrap();
            tmp.flush().unwrap();

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let (_packets, recovery_count) = pool
                .install(|| parse_packets_from_file_with_options(tmp.path(), false))
                .unwrap();
            assert_eq!(recovery_count, (total_packets - 2) as usize);
        }
    }
}
