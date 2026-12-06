//! Cache-tiled GF(2^16) multiply-accumulate with split byte planes.

use super::common::{build_nibble_tables_from_coeff, NibbleTables};
use fearless_simd::{dispatch, u8x16, Level, Simd, SimdBase};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{u8x32, SimdCombine};
use rayon::prelude::*;

const TILE_BYTES: usize = 1024;
const BATCH_CAP: usize = 16;
const VECTOR_BLOCK_BYTES: usize = 64;
type Tables = (NibbleTables, NibbleTables);

pub(crate) struct FearlessBackend {
    level: Level,
    tile_bytes: usize,
    tile_count: usize,
    output_tiles: Vec<u8>,
    input_slab: Vec<u8>,
    batch_tables: Vec<Tables>,
    batch_source_indices: [usize; BATCH_CAP],
}

impl FearlessBackend {
    pub(crate) fn new(recovery_count: usize, max_chunk_len: usize) -> Self {
        let tile_bytes = max_chunk_len
            .clamp(1, TILE_BYTES)
            .next_multiple_of(VECTOR_BLOCK_BYTES);
        let padded_bytes = max_chunk_len.div_ceil(tile_bytes) * tile_bytes;
        Self {
            level: Level::new(),
            tile_bytes,
            tile_count: 0,
            output_tiles: vec![0; padded_bytes * recovery_count],
            input_slab: vec![0; padded_bytes * BATCH_CAP],
            batch_tables: vec![build_nibble_tables_from_coeff(0); recovery_count * BATCH_CAP],
            batch_source_indices: [0; BATCH_CAP],
        }
    }

    pub(crate) const fn batch_capacity() -> usize {
        BATCH_CAP
    }

    pub(crate) fn begin_chunk(&mut self, chunk_len: usize) {
        self.tile_count = chunk_len.div_ceil(self.tile_bytes);
        let recovery_count = self.batch_tables.len() / BATCH_CAP;
        self.output_tiles[..self.tile_count * self.tile_bytes * recovery_count].fill(0);
    }

    pub(crate) fn stage(&mut self, input: &[u8], source_idx: usize, slot: usize) -> bool {
        let tile_bytes = self.tile_bytes;
        for (src, slab) in input
            .chunks(tile_bytes)
            .zip(self.input_slab.chunks_exact_mut(tile_bytes * BATCH_CAP))
        {
            let start = slot * tile_bytes;
            split_bytes(src, &mut slab[start..start + tile_bytes]);
        }
        self.batch_source_indices[slot] = source_idx;
        slot + 1 == BATCH_CAP
    }

    pub(crate) fn flush(&mut self, coeffs: &[u16], source_count: usize, batch_len: usize) {
        let sources = &self.batch_source_indices[..batch_len];
        self.batch_tables
            .par_chunks_exact_mut(BATCH_CAP)
            .zip(coeffs.par_chunks_exact(source_count))
            .for_each(|(tables, coeff_row)| {
                for (table, &source) in tables.iter_mut().zip(sources) {
                    *table = build_nibble_tables_from_coeff(coeff_row[source]);
                }
            });

        let tile_bytes = self.tile_bytes;
        let output_stride = tile_bytes * (self.batch_tables.len() / BATCH_CAP);
        let slab_stride = tile_bytes * BATCH_CAP;
        let level = self.level;
        self.output_tiles[..self.tile_count * output_stride]
            .par_chunks_exact_mut(output_stride)
            .zip(self.input_slab[..self.tile_count * slab_stride].par_chunks_exact(slab_stride))
            .for_each(|(outputs, slab)| {
                dispatch!(level, simd => accumulate_tile(simd, outputs, slab, &self.batch_tables, batch_len));
            });
    }

    pub(crate) fn finish_single(&self, index: usize, out_dst: &mut [u8]) {
        let tile_bytes = self.tile_bytes;
        let output_stride = tile_bytes * (self.batch_tables.len() / BATCH_CAP);
        for (dst, tile) in out_dst
            .chunks_mut(tile_bytes)
            .zip(self.output_tiles.chunks_exact(output_stride))
        {
            let start = index * tile_bytes;
            let (lo, hi) = tile[start..start + tile_bytes].split_at(tile_bytes / 2);
            let mut pairs = dst.chunks_exact_mut(2);
            let pair_count = pairs.len();

            for ((pair, &low), &high) in pairs.by_ref().zip(lo).zip(hi) {
                pair[0] = low;
                pair[1] = high;
            }
            if let [last] = pairs.into_remainder() {
                *last = lo[pair_count];
            }
        }
    }

    pub(crate) fn finish(
        &self,
        blocks: &mut [(u16, Vec<u8>)],
        chunk_len: usize,
        block_size: usize,
    ) {
        blocks
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, (_, data))| {
                debug_assert!(data.capacity() >= block_size);
                debug_assert!(data.capacity() - data.len() >= chunk_len);
                let start = data.len();
                data.resize(start + chunk_len, 0);
                self.finish_single(index, &mut data[start..]);
            });
    }
}

fn split_bytes(src: &[u8], dst: &mut [u8]) {
    let (lo, hi) = dst.split_at_mut(dst.len() / 2);
    let (pairs, tail) = src.as_chunks::<2>();
    let (lo_used, lo_pad) = lo.split_at_mut(pairs.len());
    let (hi_used, hi_pad) = hi.split_at_mut(pairs.len());
    for ((low, high), &[a, b]) in lo_used.iter_mut().zip(hi_used).zip(pairs) {
        *low = a;
        *high = b;
    }
    lo_pad.fill(0);
    hi_pad.fill(0);
    if let [last] = tail {
        lo_pad[0] = *last;
    }
}

#[inline(always)]
fn accumulate_tile<S: Simd>(
    simd: S,
    outputs: &mut [u8],
    slab: &[u8],
    tables: &[Tables],
    len: usize,
) {
    let tile_bytes = slab.len() / BATCH_CAP;

    for (output, row) in outputs
        .chunks_exact_mut(tile_bytes)
        .zip(tables.chunks_exact(BATCH_CAP))
    {
        let inputs = slab.chunks_exact(tile_bytes);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if simd.level().as_avx2().is_some() {
            for (input, table) in inputs.zip(&row[..len]) {
                accumulate_256::<S, false>(simd, output, input, table, input, table);
            }
            continue;
        }

        let mut pairs = row[..len].chunks_exact(2);
        let mut inputs = inputs;
        for pair in pairs.by_ref() {
            let first = inputs.next().unwrap();
            let second = inputs.next().unwrap();
            accumulate_128::<S, true>(simd, output, first, &pair[0], second, &pair[1]);
        }
        if let [table] = pairs.remainder() {
            let input = inputs.next().unwrap();
            accumulate_128::<S, false>(simd, output, input, table, input, table);
        }
    }
}

// Both widths use the same byte-plane layout. Each AVX2 lane gets an identical
// copy of the lookup tables, so the multiply loop needs no cross-lane shuffles.
macro_rules! byte_kernel {
    ($name:ident, $vector:ident, $width:literal, $load_table:expr) => {
        #[inline(always)]
        fn $name<S: Simd, const PAIR: bool>(
            simd: S,
            output: &mut [u8],
            first: &[u8],
            first_tables: &Tables,
            second: &[u8],
            second_tables: &Tables,
        ) {
            type Vector<S> = $vector<S>;
            let load = |table: &[u8; 16]| $load_table(simd, table);
            let load_byte_tables = |table: &NibbleTables| {
                [
                    load(&table.lo_nib_lo_byte),
                    load(&table.lo_nib_hi_byte),
                    load(&table.hi_nib_lo_byte),
                    load(&table.hi_nib_hi_byte),
                ]
            };
            let first_low = load_byte_tables(&first_tables.0);
            let first_high = load_byte_tables(&first_tables.1);
            let second_low = PAIR.then(|| load_byte_tables(&second_tables.0));
            let second_high = PAIR.then(|| load_byte_tables(&second_tables.1));
            let mask = Vector::splat(simd, 15);
            let product = |bytes: &[u8; $width], [ll, lh, hl, hh]: [Vector<S>; 4]| {
                let input = Vector::from_slice(simd, bytes);
                let low = input & mask;
                let high = input >> 4u32;
                (
                    ll.swizzle_dyn_within_blocks(low) ^ hl.swizzle_dyn_within_blocks(high),
                    lh.swizzle_dyn_within_blocks(low) ^ hh.swizzle_dyn_within_blocks(high),
                )
            };
            let (out_low, out_high) = output.split_at_mut(output.len() / 2);
            let (first_lo, first_hi) = first.split_at(first.len() / 2);
            let (second_lo, second_hi) = second.split_at(second.len() / 2);
            let (out_low, _) = out_low.as_chunks_mut::<$width>();
            let (out_high, _) = out_high.as_chunks_mut::<$width>();
            let (first_lo, _) = first_lo.as_chunks::<$width>();
            let (first_hi, _) = first_hi.as_chunks::<$width>();
            let (second_lo, _) = second_lo.as_chunks::<$width>();
            let (second_hi, _) = second_hi.as_chunks::<$width>();

            let vector_count = out_low.len();
            let out_high = &mut out_high[..vector_count];
            let first_lo = &first_lo[..vector_count];
            let first_hi = &first_hi[..vector_count];
            let second_lo = &second_lo[..vector_count];
            let second_hi = &second_hi[..vector_count];

            for index in 0..vector_count {
                let out_low = &mut out_low[index];
                let out_high = &mut out_high[index];
                let (ll, lh) = product(&first_lo[index], first_low);
                let (hl, hh) = product(&first_hi[index], first_high);
                let mut lo = Vector::from_slice(simd, out_low) ^ ll ^ hl;
                let mut hi = Vector::from_slice(simd, out_high) ^ lh ^ hh;
                if let (Some(low), Some(high)) = (second_low, second_high) {
                    let (ll, lh) = product(&second_lo[index], low);
                    let (hl, hh) = product(&second_hi[index], high);
                    lo = lo ^ ll ^ hl;
                    hi = hi ^ lh ^ hh;
                }
                lo.store_slice(out_low);
                hi.store_slice(out_high);
            }
        }
    };
}

byte_kernel!(accumulate_128, u8x16, 16, u8x16::from_slice);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
byte_kernel!(accumulate_256, u8x32, 32, |simd, table| {
    let lane = u8x16::from_slice(simd, table);
    lane.combine(lane)
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::Galois16;

    #[test]
    fn every_coefficient_matches_field_multiplication() {
        let level = Level::new();
        for coeff in 0..=u16::MAX {
            let inputs: [u16; 32] = std::array::from_fn(|index| {
                coeff.rotate_left(index as u32) ^ (index as u16 * 2039)
            });
            let mut interleaved = [0; 64];
            for (dst, value) in interleaved.chunks_exact_mut(2).zip(inputs) {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            let mut slab = [0; BATCH_CAP * 64];
            split_bytes(&interleaved, &mut slab[..64]);
            let mut tables =
                std::array::from_fn::<_, BATCH_CAP, _>(|_| build_nibble_tables_from_coeff(0));
            tables[0] = build_nibble_tables_from_coeff(coeff);
            let mut output = [0x5a; 64];
            dispatch!(level, simd => accumulate_tile(simd, &mut output, &slab, &tables, 1));
            for (index, input) in inputs.into_iter().enumerate() {
                let actual = u16::from_le_bytes([output[index], output[32 + index]]);
                let expected = (Galois16::new(coeff) * Galois16::new(input)).value() ^ 0x5a5a;
                assert_eq!(actual, expected, "coefficient {coeff}, lane {index}");
            }
        }
    }
}
