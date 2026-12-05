//! Cache-tiled GF(2^16) engine abstraction shared by create, repair, and
//! pluggable SIMD backends (auto-vectorized bit-sliced, `fearless-simd`, etc.).

use super::bitsliced::{
    batch_slab_words_for_bytes, finish_slice_bitsliced, mul_add_batch_slab, plane_words_for_bytes,
    prepare_input_slot, total_words_for_bytes, BatchXorSchedule, BitSliceIsa, BATCH_CAP,
};

/// Cache-tiled GF(2^16) slice multiply-accumulate engine.
///
/// Callers transform each input block once into a tile-major batch slab
/// (`prepare_input_slot`), accumulate batches into prepared outputs
/// (`mul_add_batch`), and transform each output block back once (`finish_output`).
pub trait Gf16TiledEngine: Send + Sync {
    /// Prepared storage word type (`u64` for bit-sliced, `u8` for split-byte).
    type Word: Copy + Default + Send + Sync;
    /// Stack-allocated schedule reusable across all tiles for one `(output, batch)`.
    type Schedule;

    /// Maximum inputs accumulated per batch slab.
    fn batch_capacity(&self) -> usize;

    /// Number of `Self::Word` elements required per prepared output slice of `byte_len` bytes.
    fn output_words(&self, byte_len: usize) -> usize;

    /// Number of `Self::Word` elements required for a full tile-major batch slab of `byte_len` bytes.
    fn batch_slab_words(&self, byte_len: usize) -> usize;

    /// Prepare an interleaved PAR2 slice directly into `slot` of the tile-major batch slab.
    fn prepare_input_slot(&self, src: &[u8], slab: &mut [Self::Word], slot: usize);

    /// Build a zero-allocation schedule for one output across `coeffs`.
    fn build_schedule(&self, coeffs: &[u16]) -> Self::Schedule;

    /// Accumulate a tile-major batch slab into one prepared output slice.
    fn mul_add_batch(
        &self,
        schedule: &Self::Schedule,
        slab: &[Self::Word],
        byte_len: usize,
        output: &mut [Self::Word],
    );

    /// Convert a prepared output slice back into interleaved PAR2 byte order.
    fn finish_output(&self, src: &[Self::Word], dst: &mut [u8]);
}

/// Pure auto-vectorized bit-sliced GF(2^16) engine.
#[derive(Debug, Clone, Copy)]
pub struct BitSlicedEngine {
    isa: BitSliceIsa,
}

impl BitSlicedEngine {
    /// Detect the fastest auto-vectorized XOR tier for the current CPU.
    #[must_use]
    pub fn detect() -> Self {
        Self {
            isa: BitSliceIsa::detect(),
        }
    }

    /// Construct with an explicit ISA tier (useful for tests/benchmarks).
    #[must_use]
    pub const fn with_isa(isa: BitSliceIsa) -> Self {
        Self { isa }
    }

    /// Active auto-vectorization tier.
    #[must_use]
    pub const fn isa(&self) -> BitSliceIsa {
        self.isa
    }
}

impl Default for BitSlicedEngine {
    fn default() -> Self {
        Self::detect()
    }
}

impl Gf16TiledEngine for BitSlicedEngine {
    type Word = u64;
    type Schedule = BatchXorSchedule;

    #[inline]
    fn batch_capacity(&self) -> usize {
        BATCH_CAP
    }

    #[inline]
    fn output_words(&self, byte_len: usize) -> usize {
        total_words_for_bytes(byte_len)
    }

    #[inline]
    fn batch_slab_words(&self, byte_len: usize) -> usize {
        batch_slab_words_for_bytes(byte_len)
    }

    #[inline]
    fn prepare_input_slot(&self, src: &[u8], slab: &mut [u64], slot: usize) {
        prepare_input_slot(src, slab, slot, self.isa);
    }

    #[inline]
    fn build_schedule(&self, coeffs: &[u16]) -> BatchXorSchedule {
        BatchXorSchedule::from_coeffs(coeffs)
    }

    #[inline]
    fn mul_add_batch(
        &self,
        schedule: &BatchXorSchedule,
        slab: &[u64],
        byte_len: usize,
        output: &mut [u64],
    ) {
        let total_plane_words = plane_words_for_bytes(byte_len);
        mul_add_batch_slab(schedule, slab, total_plane_words, output, self.isa);
    }

    #[inline]
    fn finish_output(&self, src: &[u64], dst: &mut [u8]) {
        finish_slice_bitsliced(src, dst, self.isa);
    }
}
