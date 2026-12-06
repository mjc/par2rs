//! Allocation-disciplined backend for PAR2 create recovery generation.

use crate::reed_solomon::galois::Galois16;
#[cfg(not(feature = "fearless-simd"))]
use crate::reed_solomon::simd::bitsliced::{
    finish_tile_bitsliced, mul_add_tile_all_outputs, plane_words_for_bytes, tile_layout,
    BatchXorSchedule, BATCH_CAP, BITSLICE_UNIT_BYTES, GF16_BITS, SLAB_PLANES, TILE_BYTES,
    TILE_PLANE_WORDS,
};
#[cfg(not(feature = "fearless-simd"))]
use crate::reed_solomon::simd::tiled::{BitSlicedEngine, Gf16TiledEngine};
use crate::reed_solomon::AlignedVec;
#[cfg(not(feature = "fearless-simd"))]
use rayon::prelude::*;

#[cfg(feature = "fearless-simd")]
use crate::reed_solomon::simd::fearless::FearlessBackend;

#[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
use crate::reed_solomon::simd::pshufb::{
    finish_shuffle2x_avx2, mul_add_shuffle2x_tile_all_outputs_avx2, prepare_shuffle2x_avx2,
    shuffle2x_padded_bytes, Shuffle2xTable, SHUFFLE2X_BATCH_CAP, SHUFFLE2X_TILE_BYTES,
};

const TRANSFER_BUFFER_COUNT: usize = 2;

enum TiledBackendState {
    #[cfg(feature = "fearless-simd")]
    FearlessSimd(FearlessBackend),
    #[cfg(not(feature = "fearless-simd"))]
    BitSliced {
        max_plane_words: usize,
        current_plane_words: usize,
        output_tiles: Vec<u64>,
        input_slab: Vec<u64>,
        schedules: Vec<BatchXorSchedule>,
        batch_source_indices: [usize; BATCH_CAP],
        engine: BitSlicedEngine,
    },
    #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
    Shuffle2xAvx2 {
        max_padded_bytes: usize,
        current_padded_bytes: usize,
        output_tiles: Vec<u8>,
        input_slab: Vec<u8>,
        batch_tables: Vec<Shuffle2xTable>,
        batch_source_indices: [usize; SHUFFLE2X_BATCH_CAP],
    },
}

/// Preallocated raw source block slot for double-buffered I/O and GF16 pipelining.
pub struct BatchInputSlot {
    pub source_idx: usize,
    pub data: AlignedVec,
}

/// Create-side recovery backend with all hot-path storage owned up front.
///
/// Both input staging and output accumulators are stored tile-major so each
/// Rayon worker sweeps all recovery outputs for a single L1d-resident input
/// tile slab, with zero hot-path heap allocations:
/// - With `fearless-simd`: split-byte GF16 lookups over a 16 KiB input slab.
/// - Default ARM64 / non-AVX2: pure auto-vectorized bit-sliced engine (`16 KiB` L1d slab,
///   emitting NEON `eor3` on Apple Silicon).
/// - x86-64 AVX2: zero-spill split-byte `shuffle2x` engine (`24 KiB` L1d slab,
///   4 YMM table regs/coeff, 2 inputs in 13 YMM regs).
pub struct CreateRecoveryBackend {
    pub recovery_exponents: Vec<u16>,
    pub source_count: usize,
    pub chunk_len: usize,
    pub coeffs: Vec<u16>,
    recovery_count: usize,
    transfer_buffers: Vec<AlignedVec>,
    batch_len: usize,
    state: TiledBackendState,
}

impl CreateRecoveryBackend {
    pub fn new(
        base_values: &[u16],
        first_recovery_block: u32,
        recovery_count: usize,
        max_chunk_len: usize,
    ) -> Self {
        let source_count = base_values.len();
        let recovery_exponents = (0..recovery_count)
            .map(|offset| (first_recovery_block + offset as u32) as u16)
            .collect::<Vec<_>>();

        let mut coeffs = vec![0u16; recovery_count * source_count];
        Galois16::fill_vandermonde_matrix(
            base_values,
            first_recovery_block,
            recovery_count,
            &mut coeffs,
        );

        #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
        let state = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
            let max_padded_bytes = shuffle2x_padded_bytes(max_chunk_len);
            TiledBackendState::Shuffle2xAvx2 {
                max_padded_bytes,
                current_padded_bytes: 0,
                output_tiles: vec![0u8; recovery_count * max_padded_bytes],
                input_slab: vec![0u8; SHUFFLE2X_BATCH_CAP * max_padded_bytes],
                batch_tables: vec![Shuffle2xTable::zeroed(); recovery_count * SHUFFLE2X_BATCH_CAP],
                batch_source_indices: [0; SHUFFLE2X_BATCH_CAP],
            }
        } else {
            Self::new_bitsliced_state(recovery_count, max_chunk_len)
        };

        #[cfg(all(not(feature = "fearless-simd"), not(target_arch = "x86_64")))]
        let state = Self::new_bitsliced_state(recovery_count, max_chunk_len);

        #[cfg(feature = "fearless-simd")]
        let state =
            TiledBackendState::FearlessSimd(FearlessBackend::new(recovery_count, max_chunk_len));

        Self {
            recovery_exponents,
            source_count,
            chunk_len: 0,
            coeffs,
            recovery_count,
            transfer_buffers: (0..TRANSFER_BUFFER_COUNT)
                .map(|_| AlignedVec::new_zeroed(max_chunk_len))
                .collect(),
            batch_len: 0,
            state,
        }
    }

    #[cfg(not(feature = "fearless-simd"))]
    fn new_bitsliced_state(recovery_count: usize, max_chunk_len: usize) -> TiledBackendState {
        let engine = BitSlicedEngine::detect();
        let max_plane_words = plane_words_for_bytes(max_chunk_len);
        let max_output_words = recovery_count * max_plane_words * GF16_BITS;
        let max_slab_words = engine.batch_slab_words(max_chunk_len);
        TiledBackendState::BitSliced {
            max_plane_words,
            current_plane_words: 0,
            output_tiles: vec![0u64; max_output_words],
            input_slab: vec![0u64; max_slab_words],
            schedules: vec![BatchXorSchedule::default(); recovery_count],
            batch_source_indices: [0; BATCH_CAP],
            engine,
        }
    }

    #[inline]
    pub fn begin_chunk(&mut self, chunk_len: usize) {
        self.chunk_len = chunk_len;
        self.batch_len = 0;

        debug_assert_eq!(
            self.coeffs.len(),
            self.recovery_exponents.len() * self.source_count
        );

        match &mut self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => state.begin_chunk(chunk_len),
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                max_plane_words,
                current_plane_words,
                output_tiles,
                ..
            } => {
                *current_plane_words = plane_words_for_bytes(chunk_len);
                debug_assert!(*current_plane_words <= *max_plane_words);
                let active_words = self.recovery_count * (*current_plane_words) * GF16_BITS;
                output_tiles[..active_words].fill(0);
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                max_padded_bytes,
                current_padded_bytes,
                output_tiles,
                ..
            } => {
                *current_padded_bytes = shuffle2x_padded_bytes(chunk_len);
                debug_assert!(*current_padded_bytes <= *max_padded_bytes);
                let active_bytes = self.recovery_count * (*current_padded_bytes);
                output_tiles[..active_bytes].fill(0);
            }
        }
    }

    /// Return the input batch capacity of the backend that `CreateRecoveryBackend::new`
    /// selects on the current target and feature set.
    #[inline]
    pub fn active_batch_capacity() -> usize {
        #[cfg(feature = "fearless-simd")]
        {
            FearlessBackend::batch_capacity()
        }
        #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
                SHUFFLE2X_BATCH_CAP
            } else {
                BATCH_CAP
            }
        }
        #[cfg(all(not(feature = "fearless-simd"), not(target_arch = "x86_64")))]
        {
            BATCH_CAP
        }
    }

    #[inline]
    pub fn batch_capacity(&self) -> usize {
        match &self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(_) => FearlessBackend::batch_capacity(),
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced { .. } => BATCH_CAP,
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 { .. } => SHUFFLE2X_BATCH_CAP,
        }
    }

    /// Stage a prefilled batch of source block chunks and accumulate them into
    /// all recovery outputs in one flush.
    ///
    /// On AVX2 and BitSliced backends, staging is done per tile inside the parallel
    /// multiply-add pass so every 12–16 KiB tile slab stays L1d-resident and no
    /// single-threaded pre-transposition serializes worker threads.
    #[inline]
    pub fn process_batch_slots(&mut self, slots: &[BatchInputSlot]) {
        if slots.is_empty() || self.chunk_len == 0 || self.recovery_count == 0 {
            return;
        }
        if self.batch_len > 0 {
            self.flush_batch();
        }
        debug_assert!(slots.len() <= self.batch_capacity());

        #[cfg(feature = "fearless-simd")]
        let chunk_len = self.chunk_len;
        match &mut self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    state.stage(&slot.data[..chunk_len], slot.source_idx, slot_idx);
                }
                self.batch_len = slots.len();
                self.flush_batch();
            }
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                batch_source_indices,
                ..
            } => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    batch_source_indices[slot_idx] = slot.source_idx;
                }
                self.batch_len = slots.len();
                self.flush_batch_with_slots(Some(slots));
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                batch_source_indices,
                ..
            } => {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    debug_assert!(slot.source_idx < self.source_count);
                    batch_source_indices[slot_idx] = slot.source_idx;
                }
                self.batch_len = slots.len();
                self.flush_batch_with_slots(Some(slots));
            }
        }
    }

    #[inline]
    pub fn prepare_transfer_buffer(&mut self, ring_index: usize) -> &mut [u8] {
        let idx = ring_index % self.transfer_buffers.len();
        let chunk = &mut self.transfer_buffers[idx][..self.chunk_len];
        chunk.fill(0);
        chunk
    }

    #[inline]
    pub fn add_input(&mut self, source_idx: usize, input_chunk: &[u8]) {
        debug_assert!(source_idx < self.source_count);
        debug_assert_eq!(input_chunk.len(), self.chunk_len);

        let slot = self.batch_len;
        let full = match &mut self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => state.stage(input_chunk, source_idx, slot),
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                current_plane_words,
                input_slab,
                batch_source_indices,
                engine,
                ..
            } => {
                let slab_words = (*current_plane_words) * SLAB_PLANES;
                engine.prepare_input_slot(input_chunk, &mut input_slab[..slab_words], slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == BATCH_CAP
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                current_padded_bytes,
                input_slab,
                batch_source_indices,
                ..
            } => {
                Self::prepare_shuffle2x_slot(input_chunk, *current_padded_bytes, input_slab, slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == SHUFFLE2X_BATCH_CAP
            }
        };

        self.batch_len = slot + 1;
        if full {
            self.flush_batch();
        }
    }

    #[inline]
    pub fn add_transfer_input(&mut self, source_idx: usize, ring_index: usize) {
        let idx = ring_index % self.transfer_buffers.len();
        debug_assert!(self.chunk_len <= self.transfer_buffers[idx].len());

        let slot = self.batch_len;
        let input_chunk = &self.transfer_buffers[idx][..self.chunk_len];
        let full = match &mut self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => state.stage(input_chunk, source_idx, slot),
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                current_plane_words,
                input_slab,
                batch_source_indices,
                engine,
                ..
            } => {
                let slab_words = (*current_plane_words) * SLAB_PLANES;
                engine.prepare_input_slot(input_chunk, &mut input_slab[..slab_words], slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == BATCH_CAP
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                current_padded_bytes,
                input_slab,
                batch_source_indices,
                ..
            } => {
                Self::prepare_shuffle2x_slot(input_chunk, *current_padded_bytes, input_slab, slot);
                batch_source_indices[slot] = source_idx;
                slot + 1 == SHUFFLE2X_BATCH_CAP
            }
        };

        self.batch_len = slot + 1;
        if full {
            self.flush_batch();
        }
    }

    #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
    #[inline]
    fn prepare_shuffle2x_slot(src: &[u8], padded_bytes: usize, input_slab: &mut [u8], slot: usize) {
        let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
        let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;

        for tile_idx in 0..full_tiles {
            let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
            let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(src.len());
            let dst_start =
                tile_idx * SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES + slot * SHUFFLE2X_TILE_BYTES;
            unsafe {
                prepare_shuffle2x_avx2(
                    &src[byte_start..byte_end],
                    &mut input_slab[dst_start..dst_start + SHUFFLE2X_TILE_BYTES],
                );
            }
        }

        if tail_bytes > 0 {
            let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
            let dst_start =
                full_tiles * SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES + slot * tail_bytes;
            unsafe {
                prepare_shuffle2x_avx2(
                    &src[byte_start..],
                    &mut input_slab[dst_start..dst_start + tail_bytes],
                );
            }
        }
    }

    #[inline]
    pub fn finish_chunk(&mut self, recovery_blocks: &mut [(u16, Vec<u8>)], block_size: usize) {
        self.flush_batch();

        let chunk_len = self.chunk_len;
        let recovery_count = self.recovery_count;
        if chunk_len == 0 || recovery_count == 0 {
            return;
        }

        match &self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => {
                state.finish(recovery_blocks, chunk_len, block_size)
            }
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                current_plane_words,
                output_tiles,
                engine,
                ..
            } => {
                let total_plane_words = *current_plane_words;
                if total_plane_words == 0 {
                    return;
                }
                let tiles = total_plane_words.div_ceil(TILE_PLANE_WORDS);
                let isa = engine.isa();

                recovery_blocks.par_iter_mut().enumerate().for_each(
                    |(recovery_idx, (_, recovery_data))| {
                        debug_assert!(recovery_data.capacity() >= block_size);
                        debug_assert!(recovery_data.len() + chunk_len <= recovery_data.capacity());
                        let old_len = recovery_data.len();
                        recovery_data.resize(old_len + chunk_len, 0);
                        let out_dst = &mut recovery_data[old_len..old_len + chunk_len];

                        for tile_idx in 0..tiles {
                            let (base_out_off, _, plane_words) =
                                tile_layout(total_plane_words, tile_idx);
                            let tile_start = base_out_off * recovery_count
                                + recovery_idx * plane_words * GF16_BITS;
                            let tile_src =
                                &output_tiles[tile_start..tile_start + plane_words * GF16_BITS];
                            let byte_start = tile_idx * TILE_BYTES;
                            let byte_end =
                                (byte_start + plane_words * BITSLICE_UNIT_BYTES).min(chunk_len);
                            finish_tile_bitsliced(
                                tile_src,
                                &mut out_dst[byte_start..byte_end],
                                plane_words,
                                isa,
                            );
                        }
                    },
                );
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                current_padded_bytes,
                output_tiles,
                ..
            } => {
                let padded_bytes = *current_padded_bytes;
                let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
                let full_tile_out_stride = recovery_count * SHUFFLE2X_TILE_BYTES;

                recovery_blocks.par_iter_mut().enumerate().for_each(
                    |(recovery_idx, (_, recovery_data))| {
                        debug_assert!(recovery_data.capacity() >= block_size);
                        debug_assert!(recovery_data.len() + chunk_len <= recovery_data.capacity());
                        let old_len = recovery_data.len();
                        recovery_data.resize(old_len + chunk_len, 0);
                        let out_dst = &mut recovery_data[old_len..old_len + chunk_len];

                        for tile_idx in 0..full_tiles {
                            let src_start = tile_idx * full_tile_out_stride
                                + recovery_idx * SHUFFLE2X_TILE_BYTES;
                            let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
                            let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(chunk_len);
                            unsafe {
                                finish_shuffle2x_avx2(
                                    &output_tiles[src_start..src_start + SHUFFLE2X_TILE_BYTES],
                                    &mut out_dst[byte_start..byte_end],
                                );
                            }
                        }

                        if tail_bytes > 0 {
                            let src_start =
                                full_tiles * full_tile_out_stride + recovery_idx * tail_bytes;
                            let byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                            unsafe {
                                finish_shuffle2x_avx2(
                                    &output_tiles[src_start..src_start + tail_bytes],
                                    &mut out_dst[byte_start..chunk_len],
                                );
                            }
                        }
                    },
                );
            }
        }
    }

    #[inline]
    pub fn recovery_blocks(&self, block_size: usize) -> Vec<(u16, Vec<u8>)> {
        self.recovery_exponents
            .iter()
            .map(|&exponent| (exponent, Vec::with_capacity(block_size)))
            .collect()
    }

    #[inline]
    fn flush_batch(&mut self) {
        self.flush_batch_with_slots(None);
    }

    fn flush_batch_with_slots(&mut self, direct_slots: Option<&[BatchInputSlot]>) {
        if self.batch_len == 0 || self.chunk_len == 0 || self.recovery_count == 0 {
            self.batch_len = 0;
            return;
        }

        let chunk_len = self.chunk_len;
        let source_count = self.source_count;
        #[cfg(not(feature = "fearless-simd"))]
        let recovery_count = self.recovery_count;
        let batch_len = self.batch_len;
        let coeffs = &self.coeffs;

        match &mut self.state {
            #[cfg(feature = "fearless-simd")]
            TiledBackendState::FearlessSimd(state) => {
                let _ = direct_slots;
                state.flush(coeffs, source_count, batch_len);
            }
            #[cfg(not(feature = "fearless-simd"))]
            TiledBackendState::BitSliced {
                current_plane_words,
                output_tiles,
                input_slab,
                schedules,
                batch_source_indices,
                engine,
                ..
            } => {
                let total_plane_words = *current_plane_words;
                let source_indices = &batch_source_indices[..batch_len];
                let isa = engine.isa();

                schedules
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(recovery_idx, schedule)| {
                        let mut batch_coeffs = [0u16; BATCH_CAP];
                        for (slot, &source_idx) in source_indices.iter().enumerate() {
                            batch_coeffs[slot] =
                                coeffs[gf_coeff_index(recovery_idx, source_idx, source_count)];
                        }
                        schedule.fill_from_coeffs(&batch_coeffs[..batch_len]);
                    });

                let schedules_ref = &*schedules;
                let full_tiles = total_plane_words / TILE_PLANE_WORDS;
                let tail_words = total_plane_words % TILE_PLANE_WORDS;
                let full_out_tile_words = recovery_count * TILE_PLANE_WORDS * GF16_BITS;
                let full_slab_tile_words = TILE_PLANE_WORDS * SLAB_PLANES;
                let full_out_total = full_tiles * full_out_tile_words;
                let full_slab_total = full_tiles * full_slab_tile_words;

                let (full_outputs, tail_outputs) = output_tiles
                    [..recovery_count * total_plane_words * GF16_BITS]
                    .split_at_mut(full_out_total);

                #[repr(C, align(64))]
                struct AlignedBitTileSlab([u64; TILE_PLANE_WORDS * SLAB_PLANES]);

                let mut run_full = || {
                    if full_tiles == 0 {
                        return;
                    }
                    if let Some(slots) = direct_slots {
                        full_outputs
                            .par_chunks_exact_mut(full_out_tile_words)
                            .enumerate()
                            .for_each(|(tile_idx, out_tile)| {
                                let byte_start = tile_idx * TILE_BYTES;
                                let byte_end = (byte_start + TILE_BYTES).min(chunk_len);
                                let mut local_slab =
                                    AlignedBitTileSlab([0u64; TILE_PLANE_WORDS * SLAB_PLANES]);
                                for (slot_idx, slot) in slots.iter().enumerate() {
                                    engine.prepare_input_slot(
                                        &slot.data[byte_start..byte_end],
                                        &mut local_slab.0,
                                        slot_idx,
                                    );
                                }
                                mul_add_tile_all_outputs(
                                    schedules_ref,
                                    &local_slab.0,
                                    TILE_PLANE_WORDS,
                                    out_tile,
                                    isa,
                                );
                            });
                    } else {
                        let full_slabs = &input_slab[..full_slab_total];
                        full_outputs
                            .par_chunks_exact_mut(full_out_tile_words)
                            .zip(full_slabs.par_chunks_exact(full_slab_tile_words))
                            .for_each(|(out_tile, slab_tile)| {
                                mul_add_tile_all_outputs(
                                    schedules_ref,
                                    slab_tile,
                                    TILE_PLANE_WORDS,
                                    out_tile,
                                    isa,
                                );
                            });
                    }
                };
                if tail_words > 0 {
                    if let Some(slots) = direct_slots {
                        rayon::join(run_full, || {
                            let tail_byte_start = full_tiles * TILE_BYTES;
                            let mut tail_slab = vec![0u64; tail_words * SLAB_PLANES];
                            for (slot_idx, slot) in slots.iter().enumerate() {
                                engine.prepare_input_slot(
                                    &slot.data[tail_byte_start..chunk_len],
                                    &mut tail_slab,
                                    slot_idx,
                                );
                            }
                            mul_add_tile_all_outputs(
                                schedules_ref,
                                &tail_slab,
                                tail_words,
                                tail_outputs,
                                isa,
                            );
                        });
                    } else {
                        let tail_slab =
                            &input_slab[full_slab_total..total_plane_words * SLAB_PLANES];
                        rayon::join(run_full, || {
                            mul_add_tile_all_outputs(
                                schedules_ref,
                                tail_slab,
                                tail_words,
                                tail_outputs,
                                isa,
                            );
                        });
                    }
                } else {
                    run_full();
                }
            }
            #[cfg(all(not(feature = "fearless-simd"), target_arch = "x86_64"))]
            TiledBackendState::Shuffle2xAvx2 {
                current_padded_bytes,
                output_tiles,
                input_slab,
                batch_tables,
                batch_source_indices,
                ..
            } => {
                let padded_bytes = *current_padded_bytes;
                let source_indices = &batch_source_indices[..batch_len];

                batch_tables
                    .par_chunks_exact_mut(SHUFFLE2X_BATCH_CAP)
                    .enumerate()
                    .for_each(|(recovery_idx, table_row)| {
                        let coeff_row =
                            &coeffs[recovery_idx * source_count..(recovery_idx + 1) * source_count];
                        for (slot, &source_idx) in source_indices.iter().enumerate() {
                            let coeff = coeff_row[source_idx];
                            if coeff > 1 {
                                table_row[slot] = Shuffle2xTable::from_coeff(coeff);
                            }
                        }
                    });

                let batch_tables_ref = &*batch_tables;
                let full_tiles = padded_bytes / SHUFFLE2X_TILE_BYTES;
                let tail_bytes = padded_bytes % SHUFFLE2X_TILE_BYTES;
                let full_out_tile_bytes = recovery_count * SHUFFLE2X_TILE_BYTES;
                let full_slab_tile_bytes = SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES;
                let full_out_total = full_tiles * full_out_tile_bytes;
                let full_slab_total = full_tiles * full_slab_tile_bytes;

                let (full_outputs, tail_outputs) =
                    output_tiles[..recovery_count * padded_bytes].split_at_mut(full_out_total);

                #[repr(C, align(32))]
                struct AlignedShuffleTileSlab([u8; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES]);

                let mut run_full = || {
                    if full_tiles == 0 {
                        return;
                    }
                    if let Some(slots) = direct_slots {
                        full_outputs
                            .par_chunks_exact_mut(full_out_tile_bytes)
                            .enumerate()
                            .for_each(|(tile_idx, out_tile)| {
                                let byte_start = tile_idx * SHUFFLE2X_TILE_BYTES;
                                let byte_end = (byte_start + SHUFFLE2X_TILE_BYTES).min(chunk_len);
                                let mut local_slab = AlignedShuffleTileSlab(
                                    [0u8; SHUFFLE2X_BATCH_CAP * SHUFFLE2X_TILE_BYTES],
                                );
                                for (slot_idx, slot) in slots.iter().enumerate() {
                                    let dst_start = slot_idx * SHUFFLE2X_TILE_BYTES;
                                    unsafe {
                                        prepare_shuffle2x_avx2(
                                            &slot.data[byte_start..byte_end],
                                            &mut local_slab.0
                                                [dst_start..dst_start + SHUFFLE2X_TILE_BYTES],
                                        );
                                    }
                                }
                                unsafe {
                                    mul_add_shuffle2x_tile_all_outputs_avx2(
                                        &local_slab.0[..batch_len * SHUFFLE2X_TILE_BYTES],
                                        SHUFFLE2X_TILE_BYTES,
                                        batch_len,
                                        SHUFFLE2X_BATCH_CAP,
                                        source_indices,
                                        source_count,
                                        coeffs,
                                        batch_tables_ref,
                                        out_tile,
                                    );
                                }
                            });
                    } else {
                        let full_slabs = &input_slab[..full_slab_total];
                        full_outputs
                            .par_chunks_exact_mut(full_out_tile_bytes)
                            .zip(full_slabs.par_chunks_exact(full_slab_tile_bytes))
                            .for_each(|(out_tile, slab_tile)| unsafe {
                                mul_add_shuffle2x_tile_all_outputs_avx2(
                                    slab_tile,
                                    SHUFFLE2X_TILE_BYTES,
                                    batch_len,
                                    SHUFFLE2X_BATCH_CAP,
                                    source_indices,
                                    source_count,
                                    coeffs,
                                    batch_tables_ref,
                                    out_tile,
                                );
                            });
                    }
                };

                if tail_bytes > 0 {
                    if let Some(slots) = direct_slots {
                        rayon::join(run_full, || unsafe {
                            let tail_byte_start = full_tiles * SHUFFLE2X_TILE_BYTES;
                            let mut tail_slab = vec![0u8; batch_len * tail_bytes];
                            for (slot_idx, slot) in slots.iter().enumerate() {
                                let dst_start = slot_idx * tail_bytes;
                                prepare_shuffle2x_avx2(
                                    &slot.data[tail_byte_start..chunk_len],
                                    &mut tail_slab[dst_start..dst_start + tail_bytes],
                                );
                            }
                            mul_add_shuffle2x_tile_all_outputs_avx2(
                                &tail_slab,
                                tail_bytes,
                                batch_len,
                                SHUFFLE2X_BATCH_CAP,
                                source_indices,
                                source_count,
                                coeffs,
                                batch_tables_ref,
                                tail_outputs,
                            );
                        });
                    } else {
                        let tail_slab =
                            &input_slab[full_slab_total..SHUFFLE2X_BATCH_CAP * padded_bytes];
                        rayon::join(run_full, || unsafe {
                            mul_add_shuffle2x_tile_all_outputs_avx2(
                                tail_slab,
                                tail_bytes,
                                batch_len,
                                SHUFFLE2X_BATCH_CAP,
                                source_indices,
                                source_count,
                                coeffs,
                                batch_tables_ref,
                                tail_outputs,
                            );
                        });
                    }
                } else {
                    run_full();
                }
            }
        }

        self.batch_len = 0;
    }
}

#[inline]
pub fn gf_coeff_index(recovery_idx: usize, source_idx: usize, source_count: usize) -> usize {
    recovery_idx * source_count + source_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::RecoveryBlockEncoder;

    #[test]
    fn backend_output_matches_encoder_for_partial_batch() {
        let block_size = 64;
        let source_count = 5;
        let encoder = RecoveryBlockEncoder::new(block_size, source_count);
        let inputs = (0..source_count)
            .map(|src| {
                (0..block_size)
                    .map(|byte| (src * 17 + byte) as u8)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let mut backend = CreateRecoveryBackend::new(encoder.base_values(), 0, 3, block_size);
        let mut recovery_blocks = backend.recovery_blocks(block_size);
        backend.begin_chunk(block_size);
        inputs
            .iter()
            .enumerate()
            .for_each(|(idx, input)| backend.add_input(idx, input));
        backend.finish_chunk(&mut recovery_blocks, block_size);

        recovery_blocks
            .iter()
            .for_each(|(exponent, recovery_data)| {
                let refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let expected = encoder.encode_recovery_block(*exponent, &refs).unwrap();
                assert_eq!(recovery_data, &expected);
            });
    }

    #[test]
    fn backend_output_matches_encoder_across_multiple_batches_and_chunks() {
        let block_size = 97;
        let max_chunk_len = 40;
        let source_count = 29;
        let first_recovery_block = 3;
        let recovery_count = 4;
        let encoder = RecoveryBlockEncoder::new(block_size, source_count);
        let inputs = (0..source_count)
            .map(|src| {
                (0..block_size)
                    .map(|byte| ((src * 31 + byte * 7) & 0xFF) as u8)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let mut backend = CreateRecoveryBackend::new(
            encoder.base_values(),
            first_recovery_block,
            recovery_count,
            max_chunk_len,
        );
        let mut recovery_blocks = backend.recovery_blocks(block_size);

        let mut offset = 0;
        while offset < block_size {
            let chunk_len = (block_size - offset).min(max_chunk_len);
            backend.begin_chunk(chunk_len);
            for (idx, input) in inputs.iter().enumerate() {
                backend.add_input(idx, &input[offset..offset + chunk_len]);
            }
            backend.finish_chunk(&mut recovery_blocks, block_size);
            offset += chunk_len;
        }

        let refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        for (exponent, recovery_data) in &recovery_blocks {
            let expected = encoder.encode_recovery_block(*exponent, &refs).unwrap();
            assert_eq!(recovery_data, &expected, "mismatch for exponent={exponent}");
        }
    }

    #[test]
    fn backend_reuses_fixed_transfer_buffers() {
        let encoder = RecoveryBlockEncoder::new(64, 2);
        let mut backend = CreateRecoveryBackend::new(encoder.base_values(), 7, 1, 64);
        backend.begin_chunk(32);
        let first = backend.prepare_transfer_buffer(0).as_ptr();
        let second = backend.prepare_transfer_buffer(1).as_ptr();
        let first_again = backend.prepare_transfer_buffer(2).as_ptr();

        assert_ne!(first, second);
        assert_eq!(first, first_again);
        assert_eq!(first as usize % 32, 0);
        assert_eq!(second as usize % 32, 0);
    }

    #[test]
    fn backend_stores_flat_u16_coefficients() {
        let encoder = RecoveryBlockEncoder::new(64, 2000);
        let backend = CreateRecoveryBackend::new(encoder.base_values(), 0, 200, 64);
        assert_eq!(backend.coeffs.len(), 200 * 2000);
        assert_eq!(
            std::mem::size_of_val(backend.coeffs.as_slice()),
            200 * 2000 * std::mem::size_of::<u16>()
        );
    }

    #[test]
    fn backend_process_batch_slots_flushes_pending_add_input() {
        let block_size = 64;
        let inputs = vec![vec![0x11u8; block_size], vec![0x22u8; block_size]];
        let encoder = RecoveryBlockEncoder::new(block_size, inputs.len());
        let mut backend = CreateRecoveryBackend::new(encoder.base_values(), 0, 2, block_size);
        let mut recovery_blocks = backend.recovery_blocks(block_size);

        backend.begin_chunk(block_size);
        backend.add_input(0, &inputs[0]);
        let mut slot1 = BatchInputSlot {
            source_idx: 1,
            data: AlignedVec::new_zeroed(block_size),
        };
        slot1.data.as_mut_slice().copy_from_slice(&inputs[1]);
        backend.process_batch_slots(&[slot1]);
        backend.finish_chunk(&mut recovery_blocks, block_size);

        let refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        for (exponent, recovery_data) in &recovery_blocks {
            let expected = encoder.encode_recovery_block(*exponent, &refs).unwrap();
            assert_eq!(recovery_data, &expected, "mismatch for exponent={exponent}");
        }
    }
}
