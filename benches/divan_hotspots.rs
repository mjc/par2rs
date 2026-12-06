//! Divan wall-clock and allocation microbenchmarks for profiled `par2rs` hotspots.
//!
//! Run everywhere (macOS Apple Silicon and Linux x86_64):
//!   cargo bench --bench divan_hotspots

use divan::counter::BytesCount;
use divan::{black_box, Bencher};
use par2rs::checksum::md5x2::Md5State;
use par2rs::checksum::rolling_crc::RollingCrcTable;
use par2rs::checksum::FileMd5Hasher;
use par2rs::create::backend::{BatchInputSlot, CreateRecoveryBackend};
use par2rs::reed_solomon::simd::bitsliced::{
    mul_add_tile_all_outputs, prepare_input_slot, BatchXorSchedule, BitSliceIsa, SLAB_PLANES,
    TILE_BYTES, TILE_PLANE_WORDS, TILE_TOTAL_WORDS,
};
use par2rs::reed_solomon::{AlignedVec, RecoveryBlockEncoder};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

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

// ============================================================================
// Multi-buffer & single-stream MD5 (verify_multi ~90%, verify_256m ~92%, create ~31%)
// ============================================================================

#[divan::bench_group(name = "md5")]
mod md5_benches {
    use super::*;

    #[divan::bench(args = [16 * 1024, 128 * 1024, 256 * 1024])]
    fn pair_distinct(bencher: Bencher, block_len: usize) {
        let a = make_bytes(block_len, 1);
        let b = make_bytes(block_len, 2);
        bencher
            .counter(BytesCount::new((block_len * 2) as u64))
            .bench_local(|| {
                let mut h0 = Md5State::new();
                let mut h1 = Md5State::new();
                Md5State::update_pair_distinct(&mut h0, black_box(&a), &mut h1, black_box(&b));
                black_box((h0.finalize_bytes(), h1.finalize_bytes()))
            });
    }

    #[divan::bench(args = [16 * 1024, 128 * 1024])]
    fn batch_16_blocks_current_2x(bencher: Bencher, block_len: usize) {
        let blocks: Vec<Vec<u8>> = (0..16).map(|s| make_bytes(block_len, s + 1)).collect();
        bencher
            .counter(BytesCount::new((block_len * 16) as u64))
            .bench_local(|| {
                let mut out = [[0u8; 16]; 16];
                for pair in 0..8 {
                    let i = pair * 2;
                    let mut h0 = Md5State::new();
                    let mut h1 = Md5State::new();
                    Md5State::update_pair_distinct(
                        &mut h0,
                        black_box(&blocks[i]),
                        &mut h1,
                        black_box(&blocks[i + 1]),
                    );
                    out[i] = h0.finalize_bytes();
                    out[i + 1] = h1.finalize_bytes();
                }
                black_box(out)
            });
    }

    #[divan::bench(args = [16 * 1024, 128 * 1024])]
    fn batch_16_blocks_md5mb(bencher: Bencher, block_len: usize) {
        use par2rs::checksum::md5mb::hash_many_equal_len;
        let blocks: Vec<Vec<u8>> = (0..16).map(|s| make_bytes(block_len, s + 1)).collect();
        let refs: Vec<&[u8]> = blocks.iter().map(Vec::as_slice).collect();
        bencher
            .counter(BytesCount::new((block_len * 16) as u64))
            .bench_local(|| {
                let mut out = [[0u8; 16]; 16];
                hash_many_equal_len(black_box(&refs), &mut out);
                black_box(out)
            });
    }

    #[divan::bench(args = [2, 8, 16], sample_count = 30)]
    fn batch_1m_blocks_md5mb(bencher: Bencher, block_count: usize) {
        use par2rs::checksum::md5mb::hash_many_equal_len;
        let block_len = 1024 * 1024;
        let blocks: Vec<Vec<u8>> = (0..block_count)
            .map(|s| make_bytes(block_len, s + 1))
            .collect();
        let refs: Vec<&[u8]> = blocks.iter().map(Vec::as_slice).collect();
        let mut out = vec![[0u8; 16]; block_count];
        bencher
            .counter(BytesCount::new((block_len * block_count) as u64))
            .bench_local(|| {
                hash_many_equal_len(black_box(&refs), &mut out);
                black_box(out[0])
            });
    }

    #[cfg(target_arch = "x86_64")]
    #[divan::bench(args = [16 * 1024, 128 * 1024])]
    fn batch_16_blocks_avx2_8x(bencher: Bencher, block_len: usize) {
        use par2rs::checksum::md5mb::compress_8x_blocks_avx2;
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let blocks: Vec<Vec<u8>> = (0..16).map(|s| make_bytes(block_len, s + 1)).collect();
        let count = block_len / 64;
        let refs0: [&[[u8; 64]]; 8] = std::array::from_fn(|i| blocks[i].as_chunks::<64>().0);
        let refs1: [&[[u8; 64]]; 8] = std::array::from_fn(|i| blocks[i + 8].as_chunks::<64>().0);
        bencher
            .counter(BytesCount::new((block_len * 16) as u64))
            .bench_local(|| {
                let mut st0 = [[0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476]; 8];
                let mut st1 = [[0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476]; 8];
                unsafe {
                    compress_8x_blocks_avx2(&mut st0, black_box(refs0), count);
                    compress_8x_blocks_avx2(&mut st1, black_box(refs1), count);
                }
                black_box((st0, st1))
            });
    }

    #[divan::bench(args = [128 * 1024, 1024 * 1024])]
    fn single_stream_file_md5(bencher: Bencher, len: usize) {
        let data = make_bytes(len, 7);
        bencher
            .counter(BytesCount::new(len as u64))
            .bench_local(|| {
                let mut hasher = FileMd5Hasher::new();
                hasher.update(black_box(&data));
                black_box(hasher.finalize_bytes())
            });
    }

    #[divan::bench(sample_count = 10)]
    fn large_block_16m_dual_md5_and_crc(bencher: Bencher) {
        use par2rs::checksum::md5x2::DualMd5;

        let len = 16 * 1024 * 1024;
        let data = make_bytes(len, 31);
        bencher
            .counter(BytesCount::new(len as u64))
            .bench_local(|| {
                let mut dual = DualMd5::new();
                let mut crc = crc32fast::Hasher::new();
                for chunk in black_box(&data).chunks(256 * 1024) {
                    dual.update_both(chunk);
                    crc.update(chunk);
                }
                let blk_md5 = dual.finalize_lane1_and_reset();
                let (_, file_md5, _) = dual.finalize_lane0_with_16k();
                black_box((blk_md5, file_md5, crc.finalize()))
            });
    }

    #[divan::bench(sample_count = 10)]
    fn large_block_16m_parallel_file_and_block(bencher: Bencher) {
        let len = 16 * 1024 * 1024;
        let data = make_bytes(len, 31);
        bencher
            .counter(BytesCount::new(len as u64))
            .bench_local(|| {
                let mut file_md5 = FileMd5Hasher::new();
                let mut block_md5 = FileMd5Hasher::new();
                let mut crc = crc32fast::Hasher::new();
                for chunk in black_box(&data).chunks(1024 * 1024) {
                    rayon::join(
                        || file_md5.update(chunk),
                        || {
                            block_md5.update(chunk);
                            crc.update(chunk);
                        },
                    );
                }
                black_box((
                    file_md5.finalize_bytes(),
                    block_md5.finalize_bytes(),
                    crc.finalize(),
                ))
            });
    }
}

// ============================================================================
// GF(2^16) tiled multiply-add kernels (create ~65%, repair_heavy ~71%)
// ============================================================================

#[divan::bench_group(name = "gf16_kernels")]
mod gf16_benches {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[divan::bench(args = [16, 64, 200])]
    fn gfni_full_tile_all_outputs(bencher: Bencher, output_count: usize) {
        use par2rs::reed_solomon::simd::gfni::{
            is_gfni_avx512_supported, mul_add_gfni_full_tile_all_outputs_avx512,
            prepare_gfni_avx512, GfniTable, GFNI_BATCH_CAP, GFNI_TILE_BYTES,
        };

        if !is_gfni_avx512_supported() {
            return;
        }

        let batch_len = GFNI_BATCH_CAP;
        let source_count = batch_len;
        let mut slab_tile = vec![0u8; batch_len * GFNI_TILE_BYTES];
        for slot in 0..batch_len {
            let src = make_bytes(GFNI_TILE_BYTES, slot + 3);
            unsafe {
                prepare_gfni_avx512(
                    &src,
                    &mut slab_tile[slot * GFNI_TILE_BYTES..(slot + 1) * GFNI_TILE_BYTES],
                );
            }
        }
        let coeffs: Vec<u16> = (0..output_count * source_count)
            .map(|i| (((i * 97 + 13) % 65533) + 2) as u16)
            .collect();
        let batch_tables: Vec<GfniTable> =
            coeffs.iter().map(|&c| GfniTable::from_coeff(c)).collect();
        let mut out_tile = vec![0u8; output_count * GFNI_TILE_BYTES];

        // Report total GF16 multiply-add input-output byte work (batch_len * output_count * tile).
        let work_bytes = (batch_len * output_count * GFNI_TILE_BYTES) as u64;
        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                unsafe {
                    mul_add_gfni_full_tile_all_outputs_avx512(
                        black_box(&slab_tile),
                        batch_len,
                        GFNI_BATCH_CAP,
                        black_box(&batch_tables),
                        black_box(&mut out_tile),
                    );
                }
                black_box(out_tile[0])
            });
    }

    #[cfg(target_arch = "x86_64")]
    #[divan::bench(args = [64, 200])]
    fn gfni_flush_128k_chunk_direct(bencher: Bencher, output_count: usize) {
        use par2rs::reed_solomon::simd::gfni::{
            flush_gfni_tile_slots, gfni_padded_bytes, is_gfni_avx512_supported, GfniTable,
            GFNI_BATCH_CAP,
        };

        if !is_gfni_avx512_supported() {
            return;
        }

        let chunk_len = 128 * 1024;
        let batch_len = GFNI_BATCH_CAP;
        let source_count = batch_len;
        let source_indices: Vec<usize> = (0..batch_len).collect();
        let inputs: Vec<Vec<u8>> = (0..batch_len)
            .map(|s| make_bytes(chunk_len, s + 5))
            .collect();
        let slot_refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        let coeffs: Vec<u16> = (0..output_count * source_count)
            .map(|i| (((i * 131 + 7) % 65533) + 2) as u16)
            .collect();
        let mut batch_tables = vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP];
        let mut output_tiles = vec![0u8; output_count * gfni_padded_bytes(chunk_len)];

        let work_bytes = (batch_len * output_count * chunk_len) as u64;
        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                unsafe {
                    flush_gfni_tile_slots(
                        &mut batch_tables,
                        black_box(&coeffs),
                        source_count,
                        output_count,
                        black_box(&source_indices),
                        chunk_len,
                        black_box(&mut output_tiles),
                        Some(black_box(&slot_refs)),
                        &[],
                    );
                }
                black_box(output_tiles[0])
            });
    }

    #[cfg(target_arch = "x86_64")]
    #[divan::bench(args = [200], sample_count = 10)]
    fn gfni_flush_2m_chunk_direct(bencher: Bencher, output_count: usize) {
        use par2rs::reed_solomon::simd::gfni::{
            flush_gfni_tile_slots, gfni_padded_bytes, is_gfni_avx512_supported, GfniTable,
            GFNI_BATCH_CAP,
        };

        if !is_gfni_avx512_supported() {
            return;
        }

        let chunk_len = 2 * 1024 * 1024;
        let batch_len = GFNI_BATCH_CAP;
        let source_count = batch_len;
        let source_indices: Vec<usize> = (0..batch_len).collect();
        let inputs: Vec<Vec<u8>> = (0..batch_len)
            .map(|s| make_bytes(chunk_len, s + 5))
            .collect();
        let slot_refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        let coeffs: Vec<u16> = (0..output_count * source_count)
            .map(|i| (((i * 131 + 7) % 65533) + 2) as u16)
            .collect();
        let mut batch_tables = vec![GfniTable::zeroed(); output_count * GFNI_BATCH_CAP];
        let mut output_tiles = vec![0u8; output_count * gfni_padded_bytes(chunk_len)];

        let work_bytes = (batch_len * output_count * chunk_len) as u64;
        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                unsafe {
                    flush_gfni_tile_slots(
                        &mut batch_tables,
                        black_box(&coeffs),
                        source_count,
                        output_count,
                        black_box(&source_indices),
                        chunk_len,
                        black_box(&mut output_tiles),
                        Some(black_box(&slot_refs)),
                        &[],
                    );
                }
                black_box(output_tiles[0])
            });
    }

    #[cfg(target_arch = "x86_64")]
    #[divan::bench(args = [16, 64, 200])]
    fn shuffle2x_avx2_tile_all_outputs(bencher: Bencher, output_count: usize) {
        use par2rs::reed_solomon::simd::pshufb::{
            mul_add_shuffle2x_tile_all_outputs_avx2, prepare_shuffle2x_avx2, Shuffle2xTable,
            SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
        };

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("ssse3"))
        {
            return;
        }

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
        let mut out_tile = vec![0u8; output_count * SHUFFLE2X_TILE_BYTES];
        let work_bytes = (batch_len * output_count * SHUFFLE2X_TILE_BYTES) as u64;

        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                unsafe {
                    mul_add_shuffle2x_tile_all_outputs_avx2(
                        black_box(&slab_tile),
                        SHUFFLE2X_TILE_BYTES,
                        batch_len,
                        SHUFFLE2X_BATCH_CAP,
                        black_box(&source_indices),
                        batch_len,
                        black_box(&coeffs),
                        black_box(&batch_tables),
                        black_box(&mut out_tile),
                    );
                }
                black_box(out_tile[0])
            });
    }

    #[divan::bench(args = [16, 64, 200])]
    fn bitsliced_full_tile_all_outputs(bencher: Bencher, output_count: usize) {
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
        let mut out_tiles = vec![0u64; output_count * TILE_TOTAL_WORDS];
        let work_bytes = (batch_len * output_count * TILE_BYTES) as u64;

        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                mul_add_tile_all_outputs(
                    black_box(&schedules),
                    black_box(&slab),
                    TILE_PLANE_WORDS,
                    black_box(&mut out_tiles),
                    isa,
                );
                black_box(out_tiles[0])
            });
    }

    #[divan::bench(args = [64, 200])]
    fn create_backend_128k_batch(bencher: Bencher, recovery_count: usize) {
        let chunk_len = 128 * 1024;
        let source_count = CreateRecoveryBackend::active_batch_capacity();
        let encoder = RecoveryBlockEncoder::new(chunk_len, source_count);
        let mut backend =
            CreateRecoveryBackend::new(encoder.base_values(), 0, recovery_count, chunk_len);
        let slots: Vec<BatchInputSlot> = (0..source_count)
            .map(|s| {
                let mut data = AlignedVec::new_zeroed(chunk_len);
                data.as_mut_slice()
                    .copy_from_slice(&make_bytes(chunk_len, s + 19));
                BatchInputSlot {
                    source_idx: s,
                    data,
                }
            })
            .collect();
        let mut recovery_blocks = backend.recovery_blocks(chunk_len);
        let work_bytes = (source_count * recovery_count * chunk_len) as u64;

        bencher
            .counter(BytesCount::new(work_bytes))
            .bench_local(|| {
                for (_, blk) in &mut recovery_blocks {
                    blk.clear();
                }
                backend.begin_chunk(chunk_len);
                backend.process_batch_slots(black_box(&slots));
                backend.finish_chunk(black_box(&mut recovery_blocks), chunk_len);
                black_box(recovery_blocks[0].1[0])
            });
    }
}

// ============================================================================
// Rolling CRC32 slide (repair_light damaged-file scan path)
// ============================================================================

#[divan::bench_group(name = "rolling_crc")]
mod rolling_crc_benches {
    use super::*;

    #[divan::bench(args = [64 * 1024, 256 * 1024])]
    fn slide_window_bytes(bencher: Bencher, scan_bytes: usize) {
        let window_size = 16 * 1024;
        let table = RollingCrcTable::new(window_size);
        let buf = make_bytes(window_size + scan_bytes, 23);

        bencher
            .counter(BytesCount::new(scan_bytes as u64))
            .bench_local(|| {
                let mut crc = 0x1234_5678u32;
                for pos in 0..scan_bytes {
                    crc = table.slide(crc, black_box(buf[pos + window_size]), black_box(buf[pos]));
                }
                black_box(crc)
            });
    }

    #[divan::bench(args = [64 * 1024, 256 * 1024])]
    fn scan_damaged_window_lookup(bencher: Bencher, scan_bytes: usize) {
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

        bencher
            .counter(BytesCount::new(scan_bytes as u64))
            .bench_local(|| {
                let mut crc = 0x1234_5678u32;
                let mut hits = 0usize;
                for pos in 0..scan_bytes {
                    if block_table.find_by_crc32(Crc32Value::new(crc)).is_some() {
                        hits += 1;
                    }
                    crc = table.slide(crc, buf[pos + window_size], buf[pos]);
                }
                black_box((crc, hits))
            });
    }
}

#[divan::bench_group(name = "rs_encode_scale")]
mod rs_encode_scale_benches {
    use super::*;
    use par2rs::reed_solomon::RecoveryBlockEncoder;

    #[divan::bench(args = [(512, 52), (2048, 256), (4096, 512)])]
    fn encode_blocks_single_thread(bencher: Bencher, (src_blocks, rec_blocks): (usize, usize)) {
        let block_size = 8192usize;
        let inputs_owned: Vec<Vec<u8>> = (0..src_blocks)
            .map(|i| make_bytes(block_size, i & 0xFF))
            .collect();
        let input_refs: Vec<&[u8]> = inputs_owned.iter().map(|v| v.as_slice()).collect();
        let exponents: Vec<u16> = (0..rec_blocks as u16).collect();
        let encoder = RecoveryBlockEncoder::new(block_size, src_blocks);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("single-thread pool");

        bencher
            .counter(BytesCount::new((src_blocks * block_size) as u64))
            .bench_local(|| {
                let res = pool
                    .install(|| encoder.encode_recovery_blocks_parallel(&exponents, &input_refs))
                    .expect("encode");
                black_box(res)
            });
    }
}
