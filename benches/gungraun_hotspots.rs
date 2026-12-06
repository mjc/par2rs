//! Gungraun (Valgrind/Callgrind) deterministic instruction & cache microbenchmarks.
//!
//! Linux-only runner (`gungraun-runner 0.19.4` + `valgrind`). Run on Linux:
//!   cargo bench --bench gungraun_hotspots

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("gungraun_hotspots requires Linux with valgrind and gungraun-runner 0.19.4");
}

#[cfg(target_os = "linux")]
use gungraun::{library_benchmark, library_benchmark_group, main};
#[cfg(target_os = "linux")]
use par2rs::checksum::md5x2::{DualMd5, Md5State};
#[cfg(target_os = "linux")]
use par2rs::checksum::rolling_crc::RollingCrcTable;
#[cfg(target_os = "linux")]
use par2rs::checksum::{compute_md5_crc32_simultaneous, FileMd5Hasher};
#[cfg(target_os = "linux")]
use par2rs::reed_solomon::simd::bitsliced::{
    mul_add_tile_all_outputs, prepare_input_slot, BatchXorSchedule, BitSliceIsa, SLAB_PLANES,
    TILE_BYTES, TILE_PLANE_WORDS, TILE_TOTAL_WORDS,
};
#[cfg(target_os = "linux")]
use std::hint::black_box;

#[cfg(target_os = "linux")]
fn make_bytes(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            ((i.wrapping_mul(31)
                .wrapping_add(seed.wrapping_mul(53))
                .wrapping_add(11))
                & 0xFF) as u8
        })
        .collect()
}

// ------------------------------------------------------------------------
// Multi-buffer MD5
// ------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn setup_md5_blocks(count: usize, block_len: usize) -> Vec<Vec<u8>> {
    (0..count).map(|s| make_bytes(block_len, s + 1)).collect()
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::pair_128k(args = [2, 128 * 1024], setup = setup_md5_blocks)]
#[bench::batch_16x16k(args = [16, 16 * 1024], setup = setup_md5_blocks)]
fn bench_md5_current_2x(blocks: Vec<Vec<u8>>) -> [u8; 16] {
    let mut acc = [0u8; 16];
    for pair in blocks.chunks_exact(2) {
        let mut h0 = Md5State::new();
        let mut h1 = Md5State::new();
        Md5State::update_pair_distinct(&mut h0, black_box(&pair[0]), &mut h1, black_box(&pair[1]));
        let d0 = h0.finalize_bytes();
        let d1 = h1.finalize_bytes();
        for i in 0..16 {
            acc[i] ^= d0[i] ^ d1[i];
        }
    }
    black_box(acc)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::batch_8x16k(args = [8, 16 * 1024], setup = setup_md5_blocks)]
#[bench::batch_16x16k(args = [16, 16 * 1024], setup = setup_md5_blocks)]
fn bench_md5_md5mb(blocks: Vec<Vec<u8>>) -> [u8; 16] {
    use par2rs::checksum::md5mb::hash_many_equal_len;
    let count = blocks.len().min(16);
    let mut refs = [&[][..]; 16];
    for (dst, src) in refs[..count].iter_mut().zip(blocks.iter()) {
        *dst = src.as_slice();
    }
    let mut out = [[0u8; 16]; 16];
    hash_many_equal_len(black_box(&refs[..count]), &mut out[..count]);
    let mut acc = [0u8; 16];
    for d in &out[..count] {
        for i in 0..16 {
            acc[i] ^= d[i];
        }
    }
    black_box(acc)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::batch_8x16k(args = [8, 16 * 1024], setup = setup_md5_blocks)]
#[bench::batch_16x16k(args = [16, 16 * 1024], setup = setup_md5_blocks)]
fn bench_md5_md5mb_and_crc(blocks: Vec<Vec<u8>>) -> ([u8; 16], u32) {
    use par2rs::checksum::md5mb::hash_many_equal_len_md5_and_crc;
    use par2rs::domain::{Crc32Value, Md5Hash};
    let count = blocks.len().min(16);
    let mut refs = [&[][..]; 16];
    for (dst, src) in refs[..count].iter_mut().zip(blocks.iter()) {
        *dst = src.as_slice();
    }
    let mut out = [(Md5Hash::new([0u8; 16]), Crc32Value::new(0)); 16];
    hash_many_equal_len_md5_and_crc(black_box(&refs[..count]), &mut out[..count]);
    let mut acc = [0u8; 16];
    let mut crc_acc = 0u32;
    for (m, c) in &out[..count] {
        for i in 0..16 {
            acc[i] ^= m.as_bytes()[i];
        }
        crc_acc ^= c.as_u32();
    }
    black_box((acc, crc_acc))
}

#[cfg(target_os = "linux")]
fn setup_single_stream(len: usize) -> Vec<u8> {
    make_bytes(len, 17)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::stream_256k(args = [256 * 1024], setup = setup_single_stream)]
fn bench_md5_file_hasher(data: Vec<u8>) -> [u8; 16] {
    let mut hasher = FileMd5Hasher::new();
    hasher.update(black_box(&data));
    black_box(hasher.finalize_bytes())
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::batch_16x16k(args = [16, 16 * 1024], setup = setup_md5_blocks)]
fn bench_md5_dual_stream(blocks: Vec<Vec<u8>>) -> [u8; 16] {
    let mut dual = DualMd5::new();
    let mut acc = [0u8; 16];
    for blk in &blocks {
        dual.update_both(black_box(blk));
        let h = dual.finalize_lane1_and_reset();
        for i in 0..16 {
            acc[i] ^= h.as_bytes()[i];
        }
    }
    let (h16k, hfull, _) = dual.finalize_lane0_with_16k();
    for i in 0..16 {
        acc[i] ^= h16k.as_bytes()[i] ^ hfull.as_bytes()[i];
    }
    black_box(acc)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::stream_256k(args = [256 * 1024], setup = setup_single_stream)]
fn bench_md5_simultaneous_crc(data: Vec<u8>) -> ([u8; 16], u32) {
    let (md5, crc) = compute_md5_crc32_simultaneous(black_box(&data));
    black_box((*md5.as_bytes(), crc.as_u32()))
}

// ------------------------------------------------------------------------
// GF(2^16) AVX2 Shuffle2x full-tile kernel (runs under Valgrind CPUID)
// ------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Shuffle2xTileFixture {
    slab_tile: Vec<u8>,
    source_indices: Vec<usize>,
    coeffs: Vec<u16>,
    batch_tables: Vec<par2rs::reed_solomon::simd::pshufb::Shuffle2xTable>,
    out_tile: Vec<u8>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn setup_shuffle2x_tile(output_count: usize) -> Shuffle2xTileFixture {
    use par2rs::reed_solomon::simd::pshufb::{
        prepare_shuffle2x_avx2, Shuffle2xTable, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
    };
    assert!(
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("ssse3"),
        "bench_shuffle2x_avx2_tile requires AVX2 and SSSE3 support"
    );
    let batch_len = SHUFFLE2X_BATCH_CAP;
    let source_indices: Vec<usize> = (0..batch_len).collect();
    let mut slab_tile = vec![0u8; batch_len * SHUFFLE2X_TILE_BYTES];
    for slot in 0..batch_len {
        let src = make_bytes(SHUFFLE2X_TILE_BYTES, slot + 3);
        unsafe {
            prepare_shuffle2x_avx2(
                &src,
                &mut slab_tile[slot * SHUFFLE2X_TILE_BYTES..(slot + 1) * SHUFFLE2X_TILE_BYTES],
            );
        }
    }
    let coeffs: Vec<u16> = (0..output_count * batch_len)
        .map(|i| (((i * 97 + 13) % 65533) + 2) as u16)
        .collect();
    let batch_tables: Vec<Shuffle2xTable> = coeffs
        .iter()
        .map(|&c| Shuffle2xTable::from_coeff(c))
        .collect();
    let out_tile = vec![0u8; output_count * SHUFFLE2X_TILE_BYTES];
    Shuffle2xTileFixture {
        slab_tile,
        source_indices,
        coeffs,
        batch_tables,
        out_tile,
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark]
#[bench::outputs_64(args = [64], setup = setup_shuffle2x_tile)]
#[bench::outputs_200(args = [200], setup = setup_shuffle2x_tile)]
fn bench_shuffle2x_avx2_tile(mut f: Shuffle2xTileFixture) -> u8 {
    use par2rs::reed_solomon::simd::pshufb::{
        mul_add_shuffle2x_tile_all_outputs_avx2, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
    };
    unsafe {
        mul_add_shuffle2x_tile_all_outputs_avx2(
            black_box(&f.slab_tile),
            SHUFFLE2X_TILE_BYTES,
            SHUFFLE2X_BATCH_CAP,
            SHUFFLE2X_BATCH_CAP,
            black_box(&f.source_indices),
            SHUFFLE2X_BATCH_CAP,
            black_box(&f.coeffs),
            black_box(&f.batch_tables),
            black_box(&mut f.out_tile),
        );
    }
    black_box(f.out_tile[0])
}

// ------------------------------------------------------------------------
// GF(2^16) BitSliced tile kernel
// ------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct BitSlicedTileFixture {
    isa: BitSliceIsa,
    slab: Vec<u64>,
    schedules: Vec<BatchXorSchedule>,
    out_tiles: Vec<u64>,
}

#[cfg(target_os = "linux")]
fn setup_bitsliced_tile(output_count: usize) -> BitSlicedTileFixture {
    let isa = BitSliceIsa::detect();
    let batch_len = 16usize;
    let mut slab = vec![0u64; TILE_PLANE_WORDS * SLAB_PLANES];
    for slot in 0..batch_len {
        let src = make_bytes(TILE_BYTES, slot + 11);
        prepare_input_slot(&src, &mut slab, slot, isa);
    }
    let schedules: Vec<BatchXorSchedule> = (0..output_count)
        .map(|o| {
            let coeffs: Vec<u16> = (0..batch_len)
                .map(|s| (((o * 97 + s * 251 + 17) % 65533) + 2) as u16)
                .collect();
            BatchXorSchedule::from_coeffs(&coeffs)
        })
        .collect();
    let out_tiles = vec![0u64; output_count * TILE_TOTAL_WORDS];
    BitSlicedTileFixture {
        isa,
        slab,
        schedules,
        out_tiles,
    }
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::outputs_64(args = [64], setup = setup_bitsliced_tile)]
fn bench_bitsliced_tile(mut f: BitSlicedTileFixture) -> u64 {
    mul_add_tile_all_outputs(
        black_box(&f.schedules),
        black_box(&f.slab),
        TILE_PLANE_WORDS,
        black_box(&mut f.out_tiles),
        f.isa,
    );
    black_box(f.out_tiles[0])
}

// ------------------------------------------------------------------------
// Rolling CRC32 slide
// ------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn setup_rolling_crc(scan_bytes: usize) -> (RollingCrcTable, Vec<u8>, usize) {
    let window_size = 16 * 1024;
    let table = RollingCrcTable::new(window_size);
    let buf = make_bytes(window_size + scan_bytes, 23);
    (table, buf, scan_bytes)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::scan_64k(args = [64 * 1024], setup = setup_rolling_crc)]
fn bench_rolling_crc_slide((table, buf, scan_bytes): (RollingCrcTable, Vec<u8>, usize)) -> u32 {
    let window_size = table.window_size();
    let mut crc = 0x1234_5678u32;
    for pos in 0..scan_bytes {
        crc = table.slide(crc, black_box(buf[pos + window_size]), black_box(buf[pos]));
    }
    black_box(crc)
}

#[cfg(target_os = "linux")]
fn setup_rolling_crc_lookup(
    scan_bytes: usize,
) -> (
    RollingCrcTable,
    par2rs::verify::GlobalBlockTable,
    Vec<u8>,
    usize,
) {
    use par2rs::domain::{Crc32Value, FileId, Md5Hash};
    use par2rs::verify::GlobalBlockTable;

    let window_size = 16 * 1024;
    let table = RollingCrcTable::new(window_size);
    let buf = make_bytes(window_size + scan_bytes, 29);
    let mut block_table = GlobalBlockTable::new(window_size as u64);
    let file_id = FileId::new([7u8; 16]);
    for i in 0..2000u32 {
        let crc = Crc32Value::new(i.wrapping_mul(0x9E37_79B1).wrapping_add(0x1357_9BDF));
        let mut md5 = [0u8; 16];
        md5[..4].copy_from_slice(&i.to_le_bytes());
        block_table.add_block(file_id, i, Md5Hash::new(md5), crc, window_size as u64);
    }
    (table, block_table, buf, scan_bytes)
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::scan_64k_2000blocks(args = [64 * 1024], setup = setup_rolling_crc_lookup)]
fn bench_rolling_crc_lookup(
    (table, block_table, buf, scan_bytes): (
        RollingCrcTable,
        par2rs::verify::GlobalBlockTable,
        Vec<u8>,
        usize,
    ),
) -> (u32, usize) {
    use par2rs::domain::Crc32Value;

    let window_size = table.window_size();
    let mut crc = 0x1234_5678u32;
    let mut hits = 0usize;
    for pos in 0..scan_bytes {
        if block_table.find_by_crc32(Crc32Value::new(crc)).is_some() {
            hits += 1;
        }
        crc = table.slide(crc, buf[pos + window_size], buf[pos]);
    }
    black_box((crc, hits))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(
    name = hotspot_group,
    benchmarks = [
        bench_md5_current_2x,
        bench_md5_md5mb,
        bench_md5_md5mb_and_crc,
        bench_md5_file_hasher,
        bench_md5_dual_stream,
        bench_md5_simultaneous_crc,
        bench_shuffle2x_avx2_tile,
        bench_bitsliced_tile,
        bench_rolling_crc_slide,
        bench_rolling_crc_lookup,
    ]
);

#[cfg(all(target_os = "linux", not(target_arch = "x86_64")))]
library_benchmark_group!(
    name = hotspot_group,
    benchmarks = [
        bench_md5_current_2x,
        bench_md5_md5mb,
        bench_md5_md5mb_and_crc,
        bench_md5_file_hasher,
        bench_md5_dual_stream,
        bench_md5_simultaneous_crc,
        bench_bitsliced_tile,
        bench_rolling_crc_slide,
        bench_rolling_crc_lookup,
    ]
);

#[cfg(target_os = "linux")]
main!(library_benchmark_groups = hotspot_group);
