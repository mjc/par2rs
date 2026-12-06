//! Additive and Good-Thomas CRT Reed-Solomon transforms over GF(2^16) (`0x1100B`).
//!
//! Provides two fast transforms that operate on contiguous data strips kept in the
//! backend's split-byte representation (GFNI AVX-512, AVX2 `shuffle2x`, or interleaved
//! fallback) to avoid packing/unpacking inside inner butterflies:
//! - Transposed Vandermonde power-sum binary product tree using Cantor-basis LCH
//!   additive FFT polynomial multiplication (`O(N log^2 M)`).
//! - Good-Thomas `255 x 257` CRT DFT with a `3 x 5 x 17` pruned 255-point DFT and
//!   Rader-257 cyclic convolution accelerated by a 512-point LCH additive FFT.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::galois::{Galois16, GaloisTable};
use super::simd::common::{process_slice_multiply_add_coeff_scalar, process_slice_xor};
#[cfg(target_arch = "x86_64")]
use super::simd::gfni::{
    finish_gfni_avx512, is_gfni_avx512_supported, prepare_gfni_avx512, GfniTable, GFNI_PAIR_BYTES,
};
#[cfg(target_arch = "aarch64")]
use super::simd::neon::process_slice_multiply_add_coeff_neon;
#[cfg(target_arch = "x86_64")]
use super::simd::pshufb::{
    finish_shuffle2x_avx2, mul_add_shuffle2x_avx2_x1, prepare_shuffle2x_avx2, Shuffle2xTable,
};

const GF_LIMIT: usize = 65535;
const STRIP_BYTES: usize = 8192;

/// Selection of the evaluation strategy for multiplying a source set against Vandermonde rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvalPlan {
    Dense,
    PowerSumTree { first_exp: u16, count: usize },
    Crt255x257,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BandSimd {
    #[cfg(target_arch = "x86_64")]
    Gfni512,
    #[cfg(target_arch = "x86_64")]
    Avx2Shuffle2x,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl BandSimd {
    #[inline]
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_gfni_avx512_supported() {
                return Self::Gfni512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("ssse3") {
                return Self::Avx2Shuffle2x;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    #[inline]
    fn padded_bytes(self, byte_len: usize) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => byte_len.div_ceil(GFNI_PAIR_BYTES) * GFNI_PAIR_BYTES,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Shuffle2x => byte_len.div_ceil(32) * 32,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => byte_len.div_ceil(2) * 2,
            Self::Scalar => byte_len.div_ceil(2) * 2,
        }
    }

    fn prepare_band(self, src: &[u8], dst: &mut [u8]) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { prepare_gfni_avx512(src, dst) },
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Shuffle2x => {
                unsafe { prepare_shuffle2x_avx2(src, dst) };
                let written = src.len().div_ceil(32) * 32;
                if written < dst.len() {
                    dst[written..].fill(0);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                dst[..src.len()].copy_from_slice(src);
                if src.len() < dst.len() {
                    dst[src.len()..].fill(0);
                }
            }
            Self::Scalar => {
                dst[..src.len()].copy_from_slice(src);
                if src.len() < dst.len() {
                    dst[src.len()..].fill(0);
                }
            }
        }
    }

    fn finish_band(self, src: &[u8], dst: &mut [u8]) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { finish_gfni_avx512(src, dst) },
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Shuffle2x => unsafe { finish_shuffle2x_avx2(src, dst) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => dst.copy_from_slice(&src[..dst.len()]),
            Self::Scalar => dst.copy_from_slice(&src[..dst.len()]),
        }
    }

    #[inline]
    fn xor_into(self, src: &[u8], dst: &mut [u8]) {
        debug_assert_eq!(src.len(), dst.len());
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { xor_band_avx512(src, dst) },
            _ => process_slice_xor(src, dst),
        }
    }

    fn mul_add(self, src: &[u8], coeff: u16, dst: &mut [u8]) {
        if coeff == 0 {
            return;
        }
        if coeff == 1 {
            self.xor_into(src, dst);
            return;
        }
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { mul_add_band_gfni(src, coeff, dst) },
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Shuffle2x => unsafe {
                let tbl = Shuffle2xTable::from_coeff(coeff);
                mul_add_shuffle2x_avx2_x1(src, &tbl, dst);
            },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => process_slice_multiply_add_coeff_neon(src, dst, coeff),
            Self::Scalar => process_slice_multiply_add_coeff_scalar(src, dst, coeff),
        }
    }

    fn lch_butterfly_fwd(self, left: &mut [u8], right: &mut [u8], twiddle: u16) {
        if twiddle == 0 {
            self.xor_into(left, right);
            return;
        }
        if twiddle == 1 {
            self.xor_into(right, left);
            self.xor_into(left, right);
            return;
        }
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { lch_butterfly_fwd_gfni(left, right, twiddle) },
            _ => {
                self.mul_add(right, twiddle, left);
                self.xor_into(left, right);
            }
        }
    }

    fn lch_butterfly_inv(self, left: &mut [u8], right: &mut [u8], twiddle: u16) {
        if twiddle == 0 {
            self.xor_into(left, right);
            return;
        }
        if twiddle == 1 {
            self.xor_into(left, right);
            self.xor_into(right, left);
            return;
        }
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Gfni512 => unsafe { lch_butterfly_inv_gfni(left, right, twiddle) },
            _ => {
                self.xor_into(left, right);
                self.mul_add(right, twiddle, left);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn xor_band_avx512(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_xor_si512};
    let len = dst.len();
    debug_assert_eq!(len % 64, 0);
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut off = 0usize;
    while off < len {
        let a = _mm512_loadu_si512(s.add(off) as *const __m512i);
        let b = _mm512_loadu_si512(d.add(off) as *const __m512i);
        _mm512_storeu_si512(d.add(off) as *mut __m512i, _mm512_xor_si512(a, b));
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
#[inline]
unsafe fn mul_add_band_gfni(src: &[u8], coeff: u16, dst: &mut [u8]) {
    use std::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_set1_epi64,
        _mm512_storeu_si512, _mm512_ternarylogic_epi32,
    };
    let len = dst.len();
    debug_assert_eq!(len % GFNI_PAIR_BYTES, 0);
    let half = len / 2;
    let t = GfniTable::from_coeff(coeff);
    let m_ll = _mm512_set1_epi64(t.ll as i64);
    let m_lh = _mm512_set1_epi64(t.lh as i64);
    let m_hl = _mm512_set1_epi64(t.hl as i64);
    let m_hh = _mm512_set1_epi64(t.hh as i64);

    let s_lo = src.as_ptr();
    let s_hi = s_lo.add(half);
    let d_lo = dst.as_mut_ptr();
    let d_hi = d_lo.add(half);

    let mut off = 0usize;
    while off < half {
        let in_lo = _mm512_loadu_si512(s_lo.add(off) as *const __m512i);
        let in_hi = _mm512_loadu_si512(s_hi.add(off) as *const __m512i);
        let acc_lo = _mm512_loadu_si512(d_lo.add(off) as *const __m512i);
        let acc_hi = _mm512_loadu_si512(d_hi.add(off) as *const __m512i);

        let r_lo = _mm512_ternarylogic_epi32::<0x96>(
            acc_lo,
            _mm512_gf2p8affine_epi64_epi8::<0>(in_lo, m_ll),
            _mm512_gf2p8affine_epi64_epi8::<0>(in_hi, m_lh),
        );
        let r_hi = _mm512_ternarylogic_epi32::<0x96>(
            acc_hi,
            _mm512_gf2p8affine_epi64_epi8::<0>(in_lo, m_hl),
            _mm512_gf2p8affine_epi64_epi8::<0>(in_hi, m_hh),
        );
        _mm512_storeu_si512(d_lo.add(off) as *mut __m512i, r_lo);
        _mm512_storeu_si512(d_hi.add(off) as *mut __m512i, r_hi);
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
#[inline]
unsafe fn lch_butterfly_fwd_gfni(left: &mut [u8], right: &mut [u8], twiddle: u16) {
    use std::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_set1_epi64,
        _mm512_storeu_si512, _mm512_ternarylogic_epi32, _mm512_xor_si512,
    };
    let len = left.len();
    debug_assert_eq!(right.len(), len);
    debug_assert_eq!(len % GFNI_PAIR_BYTES, 0);
    let half = len / 2;
    let t = GfniTable::from_coeff(twiddle);
    let m_ll = _mm512_set1_epi64(t.ll as i64);
    let m_lh = _mm512_set1_epi64(t.lh as i64);
    let m_hl = _mm512_set1_epi64(t.hl as i64);
    let m_hh = _mm512_set1_epi64(t.hh as i64);

    let l_lo = left.as_mut_ptr();
    let l_hi = l_lo.add(half);
    let r_lo = right.as_mut_ptr();
    let r_hi = r_lo.add(half);

    let mut off = 0usize;
    while off < half {
        let lv_lo = _mm512_loadu_si512(l_lo.add(off) as *const __m512i);
        let lv_hi = _mm512_loadu_si512(l_hi.add(off) as *const __m512i);
        let rv_lo = _mm512_loadu_si512(r_lo.add(off) as *const __m512i);
        let rv_hi = _mm512_loadu_si512(r_hi.add(off) as *const __m512i);

        let nl_lo = _mm512_ternarylogic_epi32::<0x96>(
            lv_lo,
            _mm512_gf2p8affine_epi64_epi8::<0>(rv_lo, m_ll),
            _mm512_gf2p8affine_epi64_epi8::<0>(rv_hi, m_lh),
        );
        let nl_hi = _mm512_ternarylogic_epi32::<0x96>(
            lv_hi,
            _mm512_gf2p8affine_epi64_epi8::<0>(rv_lo, m_hl),
            _mm512_gf2p8affine_epi64_epi8::<0>(rv_hi, m_hh),
        );
        _mm512_storeu_si512(l_lo.add(off) as *mut __m512i, nl_lo);
        _mm512_storeu_si512(l_hi.add(off) as *mut __m512i, nl_hi);
        _mm512_storeu_si512(
            r_lo.add(off) as *mut __m512i,
            _mm512_xor_si512(rv_lo, nl_lo),
        );
        _mm512_storeu_si512(
            r_hi.add(off) as *mut __m512i,
            _mm512_xor_si512(rv_hi, nl_hi),
        );
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
#[inline]
unsafe fn lch_butterfly_inv_gfni(left: &mut [u8], right: &mut [u8], twiddle: u16) {
    use std::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_set1_epi64,
        _mm512_storeu_si512, _mm512_ternarylogic_epi32, _mm512_xor_si512,
    };
    let len = left.len();
    debug_assert_eq!(right.len(), len);
    debug_assert_eq!(len % GFNI_PAIR_BYTES, 0);
    let half = len / 2;
    let t = GfniTable::from_coeff(twiddle);
    let m_ll = _mm512_set1_epi64(t.ll as i64);
    let m_lh = _mm512_set1_epi64(t.lh as i64);
    let m_hl = _mm512_set1_epi64(t.hl as i64);
    let m_hh = _mm512_set1_epi64(t.hh as i64);

    let l_lo = left.as_mut_ptr();
    let l_hi = l_lo.add(half);
    let r_lo = right.as_mut_ptr();
    let r_hi = r_lo.add(half);

    let mut off = 0usize;
    while off < half {
        let lv_lo = _mm512_loadu_si512(l_lo.add(off) as *const __m512i);
        let lv_hi = _mm512_loadu_si512(l_hi.add(off) as *const __m512i);
        let rv_lo = _mm512_loadu_si512(r_lo.add(off) as *const __m512i);
        let rv_hi = _mm512_loadu_si512(r_hi.add(off) as *const __m512i);

        let nr_lo = _mm512_xor_si512(rv_lo, lv_lo);
        let nr_hi = _mm512_xor_si512(rv_hi, lv_hi);
        let nl_lo = _mm512_ternarylogic_epi32::<0x96>(
            lv_lo,
            _mm512_gf2p8affine_epi64_epi8::<0>(nr_lo, m_ll),
            _mm512_gf2p8affine_epi64_epi8::<0>(nr_hi, m_lh),
        );
        let nl_hi = _mm512_ternarylogic_epi32::<0x96>(
            lv_hi,
            _mm512_gf2p8affine_epi64_epi8::<0>(nr_lo, m_hl),
            _mm512_gf2p8affine_epi64_epi8::<0>(nr_hi, m_hh),
        );
        _mm512_storeu_si512(l_lo.add(off) as *mut __m512i, nl_lo);
        _mm512_storeu_si512(l_hi.add(off) as *mut __m512i, nl_hi);
        _mm512_storeu_si512(r_lo.add(off) as *mut __m512i, nr_lo);
        _mm512_storeu_si512(r_hi.add(off) as *mut __m512i, nr_hi);
        off += 64;
    }
}

/// Contiguous `rows x band_padded` workspace backed by `Vec<u16>` so rows
/// always satisfy `u16` alignment while avoiding per-term heap allocations.
struct BandMatrix {
    data: Vec<u16>,
    stride: usize,
}

impl BandMatrix {
    #[inline]
    fn new(rows: usize, stride: usize) -> Self {
        debug_assert_eq!(stride % 2, 0);
        Self {
            data: vec![0u16; rows * (stride / 2)],
            stride,
        }
    }

    #[inline]
    fn rows(&self) -> usize {
        if self.stride == 0 {
            0
        } else {
            (self.data.len() * 2) / self.stride
        }
    }

    #[inline]
    fn clear_prefix(&mut self, rows: usize) {
        self.data[..rows * (self.stride / 2)].fill(0);
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.data)
    }

    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(&mut self.data)
    }

    #[inline]
    fn row(&self, idx: usize) -> &[u8] {
        let start = idx * self.stride;
        &self.as_bytes()[start..start + self.stride]
    }

    #[inline]
    fn row_mut(&mut self, idx: usize) -> &mut [u8] {
        let stride = self.stride;
        let start = idx * stride;
        &mut self.as_bytes_mut()[start..start + stride]
    }

    #[inline]
    fn row_pair_mut(&mut self, i: usize, j: usize) -> (&mut [u8], &mut [u8]) {
        debug_assert_ne!(i, j);
        let s = self.stride;
        let bytes = self.as_bytes_mut();
        if i < j {
            let (lo, hi) = bytes.split_at_mut(j * s);
            (&mut lo[i * s..(i + 1) * s], &mut hi[..s])
        } else {
            let (lo, hi) = bytes.split_at_mut(i * s);
            (&mut hi[..s], &mut lo[j * s..(j + 1) * s])
        }
    }
}

#[inline]
fn gf_mul(table: &GaloisTable, a: u16, b: u16) -> u16 {
    if a == 0 || b == 0 {
        return 0;
    }
    let mut sum = table.log[a as usize] as usize + table.log[b as usize] as usize;
    if sum >= GF_LIMIT {
        sum -= GF_LIMIT;
    }
    table.antilog[sum]
}

#[inline]
fn gf_pow_log(table: &GaloisTable, base: u16, exp: u32) -> u16 {
    if base == 0 {
        return 0;
    }
    if exp == 0 {
        return 1;
    }
    let log_b = table.log[base as usize] as u64;
    table.antilog[((log_b * exp as u64) % GF_LIMIT as u64) as usize]
}

/// Cantor basis and CRT tables for GF(2^16) (`0x1100B`), built once per process.
struct TransformTables {
    /// Cantor basis elements `v_0..v_15` where `v_0 = 1` and `v_i^2 + v_i = v_{i-1}`.
    #[cfg_attr(not(test), allow(dead_code))]
    cantor_basis: [u16; 16],
    /// Evaluation points `omega[i] = sum_{b} bit_b(i) * v_b` for `i < 512`.
    omega: [u16; 512],
    /// Order-255 roots: `omega_255[p] = g^(32896 * p mod 65535)`.
    omega_255: [u16; 255],
    /// Order-257 roots: `omega_257[q] = g^(32640 * q mod 65535)`.
    omega_257: [u16; 257],
    /// Primitive root powers `3^k mod 257` and inverse exponents for Rader-257.
    rader_pow3: [usize; 256],
    rader_log3: [usize; 257],
    /// Scalar LCH-512 evaluation of Rader-257 cyclic convolution kernel.
    rader_257_kernel_eval: [u16; 512],
}

fn transform_tables() -> &'static TransformTables {
    static TABLES: OnceLock<TransformTables> = OnceLock::new();
    TABLES.get_or_init(build_transform_tables)
}

fn build_transform_tables() -> TransformTables {
    let table = Galois16::table();

    let mut sq_plus_self = [0u16; 16];
    for bit in 0..16 {
        let e = 1u16 << bit;
        sq_plus_self[bit] = gf_mul(table, e, e) ^ e;
    }

    let solve_s = |rhs: u16| -> u16 {
        let mut rows = [0u32; 16];
        for col in 0..16 {
            let y = sq_plus_self[col];
            for row in 0..16 {
                if (y >> row) & 1 != 0 {
                    rows[row] |= 1u32 << col;
                }
            }
        }
        for row in 0..16 {
            if (rhs >> row) & 1 != 0 {
                rows[row] |= 1u32 << 16;
            }
        }
        let mut pivot_cols = [usize::MAX; 16];
        let mut r = 0usize;
        for c in 0..16 {
            if let Some(p) = (r..16).find(|&i| (rows[i] >> c) & 1 != 0) {
                rows.swap(r, p);
                for i in 0..16 {
                    if i != r && (rows[i] >> c) & 1 != 0 {
                        rows[i] ^= rows[r];
                    }
                }
                pivot_cols[r] = c;
                r += 1;
            }
        }
        let mut sol = 0u16;
        for i in 0..r {
            let pc = pivot_cols[i];
            if (rows[i] >> 16) & 1 != 0 {
                sol |= 1u16 << pc;
            }
        }
        sol
    };

    let mut cantor_basis = [0u16; 16];
    cantor_basis[0] = 1;
    for i in 1..16 {
        let cand = solve_s(cantor_basis[i - 1]);
        debug_assert_eq!(gf_mul(table, cand, cand) ^ cand, cantor_basis[i - 1]);
        cantor_basis[i] = cand;
    }

    let mut omega = [0u16; 512];
    for (idx, val) in omega.iter_mut().enumerate() {
        let mut acc = 0u16;
        for bit in 0..9 {
            if (idx >> bit) & 1 != 0 {
                acc ^= cantor_basis[bit];
            }
        }
        *val = acc;
    }

    let mut omega_255 = [0u16; 255];
    for (p, dst) in omega_255.iter_mut().enumerate() {
        *dst = table.antilog[(p * 32896) % GF_LIMIT];
    }

    let mut omega_257 = [0u16; 257];
    for (q, dst) in omega_257.iter_mut().enumerate() {
        *dst = table.antilog[(q * 32640) % GF_LIMIT];
    }

    let mut rader_pow3 = [0usize; 256];
    let mut rader_log3 = [0usize; 257];
    let mut cur = 1usize;
    for (k, slot) in rader_pow3.iter_mut().enumerate() {
        *slot = cur;
        rader_log3[cur] = k;
        cur = (cur * 3) % 257;
    }

    let mut rader_b_mon = vec![0u16; 512];
    for k in 0..256 {
        rader_b_mon[k] = omega_257[rader_pow3[k]];
    }
    scalar_monomial_to_novel(&mut rader_b_mon);
    scalar_lch_forward(&mut rader_b_mon, &omega, table);
    let mut rader_257_kernel_eval = [0u16; 512];
    rader_257_kernel_eval.copy_from_slice(&rader_b_mon);

    TransformTables {
        cantor_basis,
        omega,
        omega_255,
        omega_257,
        rader_pow3,
        rader_log3,
        rader_257_kernel_eval,
    }
}

fn scalar_monomial_to_novel(coeffs: &mut [u16]) {
    let n = coeffs.len();
    debug_assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    for level in 0..log_n.saturating_sub(1) {
        let elem_stride = 1usize << level;
        let sub_len = n >> level;
        for offset in 0..elem_stride {
            let mut h = sub_len >> 2;
            while h >= 1 {
                let group_span = h << 2;
                let mut g = 0usize;
                while g < sub_len {
                    for k in 0..h {
                        let i1 = offset + (g + h + k) * elem_stride;
                        let i2 = offset + (g + 2 * h + k) * elem_stride;
                        let i3 = offset + (g + 3 * h + k) * elem_stride;
                        coeffs[i2] ^= coeffs[i3];
                        coeffs[i1] ^= coeffs[i2];
                    }
                    g += group_span;
                }
                h >>= 1;
            }
        }
    }
}

#[cfg(test)]
fn scalar_novel_to_monomial(coeffs: &mut [u16]) {
    let n = coeffs.len();
    debug_assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    for level in (0..log_n.saturating_sub(1)).rev() {
        let elem_stride = 1usize << level;
        let sub_len = n >> level;
        for offset in 0..elem_stride {
            let mut h = 1usize;
            while h <= (sub_len >> 2) {
                let group_span = h << 2;
                let mut g = 0usize;
                while g < sub_len {
                    for k in 0..h {
                        let i1 = offset + (g + h + k) * elem_stride;
                        let i2 = offset + (g + 2 * h + k) * elem_stride;
                        let i3 = offset + (g + 3 * h + k) * elem_stride;
                        coeffs[i1] ^= coeffs[i2];
                        coeffs[i2] ^= coeffs[i3];
                    }
                    g += group_span;
                }
                h <<= 1;
            }
        }
    }
}

fn scalar_lch_forward(data: &mut [u16], omega: &[u16], table: &GaloisTable) {
    let n = data.len();
    debug_assert!(n.is_power_of_two());
    let k = n.trailing_zeros() as usize;
    for b in (0..k).rev() {
        let stride = 1usize << b;
        let mut start = 0usize;
        while start < n {
            let twiddle = omega[start >> b];
            for i in 0..stride {
                let r = data[start + stride + i];
                let nl = data[start + i] ^ gf_mul(table, r, twiddle);
                data[start + i] = nl;
                data[start + stride + i] = r ^ nl;
            }
            start += stride << 1;
        }
    }
}

#[cfg(test)]
fn scalar_lch_inverse(data: &mut [u16], omega: &[u16], table: &GaloisTable) {
    let n = data.len();
    debug_assert!(n.is_power_of_two());
    let k = n.trailing_zeros() as usize;
    for b in 0..k {
        let stride = 1usize << b;
        let mut start = 0usize;
        while start < n {
            let twiddle = omega[start >> b];
            for i in 0..stride {
                let l = data[start + i];
                let nr = data[start + stride + i] ^ l;
                data[start + stride + i] = nr;
                data[start + i] = l ^ gf_mul(table, nr, twiddle);
            }
            start += stride << 1;
        }
    }
}

fn band_monomial_to_novel(bands: &mut BandMatrix, count: usize, ops: BandSimd) {
    debug_assert!(count.is_power_of_two());
    let log_n = count.trailing_zeros() as usize;
    for level in 0..log_n.saturating_sub(1) {
        let elem_stride = 1usize << level;
        let sub_len = count >> level;
        for offset in 0..elem_stride {
            let mut h = sub_len >> 2;
            while h >= 1 {
                let group_span = h << 2;
                let mut g = 0usize;
                while g < sub_len {
                    for k in 0..h {
                        let i1 = offset + (g + h + k) * elem_stride;
                        let i2 = offset + (g + 2 * h + k) * elem_stride;
                        let i3 = offset + (g + 3 * h + k) * elem_stride;
                        let (r2, r3) = bands.row_pair_mut(i2, i3);
                        ops.xor_into(r3, r2);
                        let (r1, r2) = bands.row_pair_mut(i1, i2);
                        ops.xor_into(r2, r1);
                    }
                    g += group_span;
                }
                h >>= 1;
            }
        }
    }
}

fn band_novel_to_monomial(bands: &mut BandMatrix, count: usize, ops: BandSimd) {
    debug_assert!(count.is_power_of_two());
    let log_n = count.trailing_zeros() as usize;
    for level in (0..log_n.saturating_sub(1)).rev() {
        let elem_stride = 1usize << level;
        let sub_len = count >> level;
        for offset in 0..elem_stride {
            let mut h = 1usize;
            while h <= (sub_len >> 2) {
                let group_span = h << 2;
                let mut g = 0usize;
                while g < sub_len {
                    for k in 0..h {
                        let i1 = offset + (g + h + k) * elem_stride;
                        let i2 = offset + (g + 2 * h + k) * elem_stride;
                        let i3 = offset + (g + 3 * h + k) * elem_stride;
                        let (r1, r2) = bands.row_pair_mut(i1, i2);
                        ops.xor_into(r2, r1);
                        let (r2, r3) = bands.row_pair_mut(i2, i3);
                        ops.xor_into(r3, r2);
                    }
                    g += group_span;
                }
                h <<= 1;
            }
        }
    }
}

fn band_lch_forward(bands: &mut BandMatrix, count: usize, omega: &[u16], ops: BandSimd) {
    debug_assert!(count.is_power_of_two());
    debug_assert!(count <= omega.len());
    let k = count.trailing_zeros() as usize;
    let stride_bytes = bands.stride;
    for b in (0..k).rev() {
        let span = 1usize << b;
        let byte_span = span * stride_bytes;
        let mut start = 0usize;
        while start < count {
            let twiddle = omega[start >> b];
            let base_byte = start * stride_bytes;
            let (left_slice, right_slice) =
                bands.as_bytes_mut()[base_byte..base_byte + 2 * byte_span].split_at_mut(byte_span);
            for i in 0..span {
                let off = i * stride_bytes;
                ops.lch_butterfly_fwd(
                    &mut left_slice[off..off + stride_bytes],
                    &mut right_slice[off..off + stride_bytes],
                    twiddle,
                );
            }
            start += span << 1;
        }
    }
}

fn band_lch_inverse(bands: &mut BandMatrix, count: usize, omega: &[u16], ops: BandSimd) {
    debug_assert!(count.is_power_of_two());
    debug_assert!(count <= omega.len());
    let k = count.trailing_zeros() as usize;
    let stride_bytes = bands.stride;
    for b in 0..k {
        let span = 1usize << b;
        let byte_span = span * stride_bytes;
        let mut start = 0usize;
        while start < count {
            let twiddle = omega[start >> b];
            let base_byte = start * stride_bytes;
            let (left_slice, right_slice) =
                bands.as_bytes_mut()[base_byte..base_byte + 2 * byte_span].split_at_mut(byte_span);
            for i in 0..span {
                let off = i * stride_bytes;
                ops.lch_butterfly_inv(
                    &mut left_slice[off..off + stride_bytes],
                    &mut right_slice[off..off + stride_bytes],
                    twiddle,
                );
            }
            start += span << 1;
        }
    }
}

/// Multiply band polynomial `a[0..a_len]` by scalar polynomial `b_scalar[0..b_len]`
/// and XOR-accumulate into `dst[dst_row_off .. dst_row_off + dst_limit]`.
#[allow(clippy::too_many_arguments)]
fn band_poly_mul_scalar_acc(
    a: &BandMatrix,
    a_start: usize,
    a_len: usize,
    b_scalar: &[u16],
    dst: &mut BandMatrix,
    dst_start: usize,
    dst_limit: usize,
    scratch: &mut BandMatrix,
    tables: &TransformTables,
    ops: BandSimd,
    gf_table: &GaloisTable,
) {
    let a_len = a_len.min(dst_limit);
    let b_len = b_scalar.len().min(dst_limit);
    if a_len == 0 || b_len == 0 || dst_limit == 0 {
        return;
    }

    if a_len.min(b_len) < 16 || dst_limit < 24 {
        for i in 0..a_len {
            let a_row = a.row(a_start + i);
            let max_j = (dst_limit - i).min(b_len);
            for (j, &c) in b_scalar[..max_j].iter().enumerate() {
                ops.mul_add(a_row, c, dst.row_mut(dst_start + i + j));
            }
        }
        return;
    }

    let prod_len = (a_len + b_len - 1).min(dst_limit);
    let fft_len = (a_len + b_len - 1).next_power_of_two();
    if fft_len <= 512 {
        let band_stride = a.stride;
        if scratch.rows() <= fft_len {
            *scratch = BandMatrix::new(fft_len + 1, band_stride);
        } else {
            scratch.clear_prefix(fft_len);
        }
        let copy_bytes = a_len * band_stride;
        let src_start = a_start * band_stride;
        scratch.as_bytes_mut()[..copy_bytes]
            .copy_from_slice(&a.as_bytes()[src_start..src_start + copy_bytes]);

        band_monomial_to_novel(scratch, fft_len, ops);
        band_lch_forward(scratch, fft_len, &tables.omega, ops);

        let mut b_eval = [0u16; 512];
        b_eval[..b_len].copy_from_slice(&b_scalar[..b_len]);
        scalar_monomial_to_novel(&mut b_eval[..fft_len]);
        scalar_lch_forward(&mut b_eval[..fft_len], &tables.omega, gf_table);

        for (i, &c) in b_eval[..fft_len].iter().enumerate() {
            if c == 0 {
                scratch.row_mut(i).fill(0);
            } else if c != 1 {
                let (row_i, tmp_row) = scratch.row_pair_mut(i, fft_len);
                tmp_row.fill(0);
                ops.mul_add(row_i, c, tmp_row);
                row_i.swap_with_slice(tmp_row);
            }
        }

        band_lch_inverse(scratch, fft_len, &tables.omega, ops);
        band_novel_to_monomial(scratch, fft_len, ops);
        for k in 0..prod_len {
            ops.xor_into(scratch.row(k), dst.row_mut(dst_start + k));
        }
        return;
    }

    let half = fft_len >> 1;
    let a0_len = a_len.min(half);
    let a1_len = a_len.saturating_sub(half);
    let b0 = &b_scalar[..b_len.min(half)];
    let b1 = if b_len > half {
        &b_scalar[half..b_len]
    } else {
        &[]
    };

    band_poly_mul_scalar_acc(
        a, a_start, a0_len, b0, dst, dst_start, dst_limit, scratch, tables, ops, gf_table,
    );
    if a1_len > 0 && dst_limit > half {
        band_poly_mul_scalar_acc(
            a,
            a_start + half,
            a1_len,
            b0,
            dst,
            dst_start + half,
            dst_limit - half,
            scratch,
            tables,
            ops,
            gf_table,
        );
    }
    if !b1.is_empty() && dst_limit > half {
        band_poly_mul_scalar_acc(
            a,
            a_start,
            a0_len,
            b1,
            dst,
            dst_start + half,
            dst_limit - half,
            scratch,
            tables,
            ops,
            gf_table,
        );
    }
    if a1_len > 0 && !b1.is_empty() && dst_limit > half * 2 {
        band_poly_mul_scalar_acc(
            a,
            a_start + half,
            a1_len,
            b1,
            dst,
            dst_start + half * 2,
            dst_limit - half * 2,
            scratch,
            tables,
            ops,
            gf_table,
        );
    }
}

fn scalar_poly_mul_trunc(a: &[u16], b: &[u16], max_len: usize, table: &GaloisTable) -> Vec<u16> {
    let out_len = (a.len() + b.len() - 1).min(max_len);
    let mut out = vec![0u16; out_len];
    for (i, &av) in a.iter().enumerate() {
        if av == 0 {
            continue;
        }
        let max_j = (out_len - i).min(b.len());
        for (j, &bv) in b[..max_j].iter().enumerate() {
            if bv != 0 {
                out[i + j] ^= gf_mul(table, av, bv);
            }
        }
    }
    out
}

fn scalar_poly_inv_trunc(q: &[u16], max_len: usize, table: &GaloisTable) -> Vec<u16> {
    debug_assert_eq!(q[0], 1);
    let mut inv = vec![0u16; max_len];
    inv[0] = 1;
    let q_limit = q.len().min(max_len);
    for i in 1..max_len {
        let mut acc = 0u16;
        let k_max = i.min(q_limit - 1);
        for k in 1..=k_max {
            let qk = q[k];
            if qk != 0 {
                acc ^= gf_mul(table, qk, inv[i - k]);
            }
        }
        inv[i] = acc;
    }
    inv
}

struct ScalarTreeStep {
    left_len: usize,
    right_len: usize,
}

/// Precomputed scalar denominators and merge plan across all binary tree merges.
struct PowerSumPrecompute {
    leaf_scales: Vec<u16>,
    active_bases: Vec<u16>,
    dens: Vec<Vec<u16>>,
    inv_q: Vec<u16>,
    merge_steps: Vec<(usize, usize, ScalarTreeStep)>,
    final_pairs: Vec<(usize, usize, usize)>,
}

fn precompute_power_sum(active_bases: &[u16], first_exp: u16, m: usize) -> PowerSumPrecompute {
    let gf_table = Galois16::table();
    let leaf_scales: Vec<u16> = if first_exp == 0 {
        Vec::new()
    } else {
        active_bases
            .iter()
            .map(|&b| gf_pow_log(gf_table, b, first_exp as u32))
            .collect()
    };

    // Simulate stack push/pop order deterministically to precompute every scalar `den` once.
    let mut dens: Vec<Vec<u16>> = Vec::with_capacity(active_bases.len().saturating_mul(2));
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut merge_steps = Vec::with_capacity(active_bases.len());

    for (idx, &base) in active_bases.iter().enumerate() {
        let den_idx = dens.len();
        dens.push(if m > 1 { vec![1, base] } else { vec![1] });
        let mut cur_den = den_idx;
        let mut cur_level = 0usize;
        while let Some((top_level, _)) = stack.last() {
            if *top_level != cur_level {
                break;
            }
            let (_, left_den) = stack.pop().expect("non-empty stack");
            let merged_den =
                scalar_poly_mul_trunc(&dens[left_den], &dens[cur_den], m + 1, gf_table);
            let out_den = dens.len();
            let step = ScalarTreeStep {
                left_len: left_den,
                right_len: cur_den,
            };
            dens.push(merged_den);
            merge_steps.push((idx, out_den, step));
            cur_den = out_den;
            cur_level += 1;
        }
        stack.push((cur_level, cur_den));
    }

    let mut final_pairs = Vec::new();
    while stack.len() > 1 {
        let (_, r_den) = stack.pop().expect("right");
        let (_, l_den) = stack.pop().expect("left");
        let merged_den = scalar_poly_mul_trunc(&dens[l_den], &dens[r_den], m + 1, gf_table);
        let out_den = dens.len();
        dens.push(merged_den);
        final_pairs.push((l_den, r_den, out_den));
        stack.push((0, out_den));
    }

    let (_, root_den_idx) = stack.pop().expect("root");
    let inv_q = scalar_poly_inv_trunc(&dens[root_den_idx], m, gf_table);

    PowerSumPrecompute {
        leaf_scales,
        active_bases: active_bases.to_vec(),
        dens,
        inv_q,
        merge_steps,
        final_pairs,
    }
}

#[inline]
fn est_poly_mul_cost(term_len: usize) -> usize {
    if term_len <= 1 {
        1
    } else if term_len < 16 {
        term_len * term_len
    } else {
        let prod = (2 * term_len - 1).next_power_of_two();
        if prod <= 512 {
            let log_n = prod.trailing_zeros() as usize;
            prod * (log_n + 1)
        } else {
            // Karatsuba split over 512-point tiles scales ~ 3^k * 5120
            let chunks = term_len.div_ceil(256);
            chunks * chunks * 5120
        }
    }
}

fn est_power_sum_tree_folds(source_count: usize, out_count: usize) -> usize {
    let mut total = source_count;
    let mut nodes = source_count;
    let mut term_len = 1usize;
    while nodes > 1 {
        let pairs = nodes / 2;
        total += pairs * 2 * est_poly_mul_cost(term_len);
        nodes = nodes.div_ceil(2);
        term_len = (term_len * 2).min(out_count);
    }
    total + est_poly_mul_cost(out_count)
}

fn est_crt_255x257_folds(source_count: usize, exponents: &[u16]) -> (usize, bool) {
    let mut p_seen = [false; 255];
    let mut q_seen = [false; 257];
    let mut p_cnt = 0usize;
    let mut q_cnt = 0usize;
    for &e in exponents {
        let p = (e as usize) % 255;
        if !p_seen[p] {
            p_seen[p] = true;
            p_cnt += 1;
        }
        let q = (e as usize) % 257;
        if !q_seen[q] {
            q_seen[q] = true;
            q_cnt += 1;
        }
    }
    let active_u = source_count.min(128);
    let active_v = source_count.min(256);

    let avg_kv = source_count.div_ceil(active_v.max(1));
    let per_v = (avg_kv * p_cnt).min(1760);
    let cost_a = active_v * per_v + active_v * exponents.len();

    let avg_mu = source_count.div_ceil(active_u.max(1));
    let per_u = (avg_mu * q_cnt).min(4800);
    let stage2_direct = active_u * exponents.len();
    let stage2_255 = q_cnt * 1760;
    let cost_b = active_u * per_u + stage2_direct.min(stage2_255);

    if cost_a <= cost_b {
        (cost_a, false)
    } else {
        (cost_b, true)
    }
}

/// Choose the lowest-cost Reed-Solomon evaluation strategy for `(source_count, exponents)`.
pub(crate) fn choose_eval_plan(source_count: usize, exponents: &[u16]) -> EvalPlan {
    let m = exponents.len();
    if source_count < 512 || m < 64 {
        return EvalPlan::Dense;
    }

    let dense_cost = source_count.saturating_mul(m);
    let is_contiguous = exponents.windows(2).all(|w| w[1] == w[0].wrapping_add(1))
        && (exponents[0] as usize + m) <= 65535;

    let tree_cost = if is_contiguous {
        est_power_sum_tree_folds(source_count, m)
    } else {
        usize::MAX
    };
    let (crt_cost, _) = est_crt_255x257_folds(source_count, exponents);

    let (best_plan, best_cost) = if tree_cost <= crt_cost {
        (
            EvalPlan::PowerSumTree {
                first_exp: exponents[0],
                count: m,
            },
            tree_cost,
        )
    } else {
        (EvalPlan::Crt255x257, crt_cost)
    };

    if best_cost.saturating_mul(9) <= dense_cost.saturating_mul(5) {
        best_plan
    } else {
        EvalPlan::Dense
    }
}

/// Execute `num_strips` transform evaluations in bounded waves (~48 MiB retained wave cap)
/// so multi-core chunking never duplicates the full output set in memory.
fn run_strip_waves<F>(
    num_strips: usize,
    slice_len: usize,
    output_slices: &mut [&mut [u8]],
    eval_strip: F,
) where
    F: Fn(usize, usize, usize) -> Vec<Vec<u8>> + Sync,
{
    let m = output_slices.len();
    let per_strip_out_bytes = m.saturating_mul(STRIP_BYTES).max(1);
    let max_wave_bytes = 48 * 1024 * 1024usize;
    let wave_strips = (max_wave_bytes / per_strip_out_bytes)
        .max(1)
        .min(num_strips);

    let mut wave_start = 0usize;
    while wave_start < num_strips {
        let wave_end = (wave_start + wave_strips).min(num_strips);
        let mut wave_outputs: Vec<Vec<Vec<u8>>> = (wave_start..wave_end)
            .into_par_iter()
            .map(|strip_idx| {
                let strip_off = strip_idx * STRIP_BYTES;
                let strip_len = (slice_len - strip_off).min(STRIP_BYTES);
                eval_strip(strip_idx, strip_off, strip_len)
            })
            .collect();

        for (offset_idx, strip_res) in wave_outputs.drain(..).enumerate() {
            let strip_off = (wave_start + offset_idx) * STRIP_BYTES;
            let strip_len = (slice_len - strip_off).min(STRIP_BYTES);
            for (out_slice, raw) in output_slices.iter_mut().zip(strip_res.iter()) {
                out_slice[strip_off..strip_off + strip_len].copy_from_slice(raw);
            }
        }
        wave_start = wave_end;
    }
}

/// Compute `out[r] = sum_{s in source_indices} base_values[s]^exponents[r] * input_slices[idx]`
/// using the selected transform plan, parallelized across bounded waves of cache-resident strips.
pub(crate) fn eval_vandermonde_transform(
    base_values: &[u16],
    source_indices: &[usize],
    input_slices: &[&[u8]],
    exponents: &[u16],
    output_slices: &mut [&mut [u8]],
    plan: EvalPlan,
) {
    debug_assert_eq!(source_indices.len(), input_slices.len());
    debug_assert_eq!(exponents.len(), output_slices.len());
    if source_indices.is_empty() || exponents.is_empty() {
        return;
    }
    let slice_len = output_slices[0].len();
    if slice_len == 0 {
        return;
    }
    for s in input_slices {
        debug_assert_eq!(s.len(), slice_len);
    }
    for o in output_slices.iter() {
        debug_assert_eq!(o.len(), slice_len);
    }

    let ops = BandSimd::detect();
    let tables = transform_tables();
    let gf_table = Galois16::table();
    let active_bases: Vec<u16> = source_indices.iter().map(|&idx| base_values[idx]).collect();
    let num_strips = slice_len.div_ceil(STRIP_BYTES);

    match plan {
        EvalPlan::PowerSumTree { first_exp, count } => {
            debug_assert_eq!(count, exponents.len());
            let pre = precompute_power_sum(&active_bases, first_exp, count);
            if num_strips > 1 && rayon::current_num_threads() > 1 {
                run_strip_waves(
                    num_strips,
                    slice_len,
                    output_slices,
                    |_strip_idx, strip_off, strip_len| {
                        let band_padded = ops.padded_bytes(strip_len);
                        let out_bands = eval_strip_power_sum_tree(
                            &pre,
                            input_slices,
                            strip_off,
                            strip_len,
                            band_padded,
                            count,
                            tables,
                            ops,
                            gf_table,
                        );
                        finish_strip_outputs(ops, &out_bands, count, strip_len)
                    },
                );
            } else {
                for strip_idx in 0..num_strips {
                    let strip_off = strip_idx * STRIP_BYTES;
                    let strip_len = (slice_len - strip_off).min(STRIP_BYTES);
                    let band_padded = ops.padded_bytes(strip_len);
                    let out_bands = eval_strip_power_sum_tree(
                        &pre,
                        input_slices,
                        strip_off,
                        strip_len,
                        band_padded,
                        count,
                        tables,
                        ops,
                        gf_table,
                    );
                    for (r, out_slice) in output_slices.iter_mut().enumerate() {
                        ops.finish_band(
                            out_bands.row(r),
                            &mut out_slice[strip_off..strip_off + strip_len],
                        );
                    }
                }
            }
        }
        EvalPlan::Crt255x257 => {
            let pre_crt = CrtPrecompute::new(&active_bases, exponents, gf_table);
            if num_strips > 1 && rayon::current_num_threads() > 1 {
                run_strip_waves(
                    num_strips,
                    slice_len,
                    output_slices,
                    |_strip_idx, strip_off, strip_len| {
                        let band_padded = ops.padded_bytes(strip_len);
                        let out_bands = eval_strip_crt_255x257(
                            &pre_crt,
                            input_slices,
                            strip_off,
                            strip_len,
                            band_padded,
                            exponents,
                            tables,
                            ops,
                            gf_table,
                        );
                        finish_strip_outputs(ops, &out_bands, exponents.len(), strip_len)
                    },
                );
            } else {
                for strip_idx in 0..num_strips {
                    let strip_off = strip_idx * STRIP_BYTES;
                    let strip_len = (slice_len - strip_off).min(STRIP_BYTES);
                    let band_padded = ops.padded_bytes(strip_len);
                    let out_bands = eval_strip_crt_255x257(
                        &pre_crt,
                        input_slices,
                        strip_off,
                        strip_len,
                        band_padded,
                        exponents,
                        tables,
                        ops,
                        gf_table,
                    );
                    for (r, out_slice) in output_slices.iter_mut().enumerate() {
                        ops.finish_band(
                            out_bands.row(r),
                            &mut out_slice[strip_off..strip_off + strip_len],
                        );
                    }
                }
            }
        }
        EvalPlan::Dense => unreachable!("Dense plan should not call eval_vandermonde_transform"),
    }
}

fn finish_strip_outputs(
    ops: BandSimd,
    out_bands: &BandMatrix,
    m: usize,
    strip_len: usize,
) -> Vec<Vec<u8>> {
    let mut out = vec![vec![0u8; strip_len]; m];
    for (r, dst) in out.iter_mut().enumerate() {
        ops.finish_band(out_bands.row(r), dst);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn eval_strip_power_sum_tree(
    pre: &PowerSumPrecompute,
    input_slices: &[&[u8]],
    strip_off: usize,
    strip_len: usize,
    band_padded: usize,
    m: usize,
    tables: &TransformTables,
    ops: BandSimd,
    gf_table: &GaloisTable,
) -> BandMatrix {
    let mut scratch = BandMatrix::new(0, band_padded);
    let mut stack: Vec<(usize, BandMatrix, usize)> = Vec::new();
    let mut tmp_in = vec![0u8; band_padded];
    let mut step_cursor = 0usize;

    for (idx, src_slice) in input_slices.iter().enumerate() {
        let mut leaf_band = BandMatrix::new(1, band_padded);
        if pre.leaf_scales.is_empty() {
            ops.prepare_band(
                &src_slice[strip_off..strip_off + strip_len],
                leaf_band.row_mut(0),
            );
        } else {
            ops.prepare_band(&src_slice[strip_off..strip_off + strip_len], &mut tmp_in);
            ops.mul_add(&tmp_in, pre.leaf_scales[idx], leaf_band.row_mut(0));
        }
        let _ = pre.active_bases[idx];
        let mut cur_num = leaf_band;
        let mut cur_level = 0usize;
        let mut cur_den_idx =
            if step_cursor < pre.merge_steps.len() && pre.merge_steps[step_cursor].0 == idx {
                pre.merge_steps[step_cursor].2.right_len
            } else if let Some((_, _r, _)) = pre.final_pairs.first() {
                idx
            } else {
                0
            };
        let _ = cur_den_idx;

        while step_cursor < pre.merge_steps.len() && pre.merge_steps[step_cursor].0 == idx {
            let (_, out_den, ref step) = pre.merge_steps[step_cursor];
            step_cursor += 1;
            let (_, left_num, _) = stack.pop().expect("left stack item");
            let l_den = &pre.dens[step.left_len];
            let r_den = &pre.dens[step.right_len];
            let num_len = (left_num.rows() + r_den.len() - 1)
                .max(cur_num.rows() + l_den.len() - 1)
                .min(m);
            let mut merged = BandMatrix::new(num_len, band_padded);
            band_poly_mul_scalar_acc(
                &left_num,
                0,
                left_num.rows(),
                r_den,
                &mut merged,
                0,
                num_len,
                &mut scratch,
                tables,
                ops,
                gf_table,
            );
            band_poly_mul_scalar_acc(
                &cur_num,
                0,
                cur_num.rows(),
                l_den,
                &mut merged,
                0,
                num_len,
                &mut scratch,
                tables,
                ops,
                gf_table,
            );
            cur_num = merged;
            cur_den_idx = out_den;
            cur_level += 1;
        }
        stack.push((cur_level, cur_num, cur_den_idx));
    }

    for &(l_den_idx, r_den_idx, out_den_idx) in &pre.final_pairs {
        let (_, right_num, _) = stack.pop().expect("right");
        let (_, left_num, _) = stack.pop().expect("left");
        let l_den = &pre.dens[l_den_idx];
        let r_den = &pre.dens[r_den_idx];
        let num_len = (left_num.rows() + r_den.len() - 1)
            .max(right_num.rows() + l_den.len() - 1)
            .min(m);
        let mut merged = BandMatrix::new(num_len, band_padded);
        band_poly_mul_scalar_acc(
            &left_num,
            0,
            left_num.rows(),
            r_den,
            &mut merged,
            0,
            num_len,
            &mut scratch,
            tables,
            ops,
            gf_table,
        );
        band_poly_mul_scalar_acc(
            &right_num,
            0,
            right_num.rows(),
            l_den,
            &mut merged,
            0,
            num_len,
            &mut scratch,
            tables,
            ops,
            gf_table,
        );
        stack.push((0, merged, out_den_idx));
    }
    let (_, root_num, _) = stack.pop().expect("root node");

    let mut out_bands = BandMatrix::new(m, band_padded);
    band_poly_mul_scalar_acc(
        &root_num,
        0,
        root_num.rows(),
        &pre.inv_q,
        &mut out_bands,
        0,
        m,
        &mut scratch,
        tables,
        ops,
        gf_table,
    );
    out_bands
}

struct CrtPrecompute {
    prefer_u_outer: bool,
    by_v: Vec<Vec<(usize, usize)>>,
    by_u: Vec<Vec<(usize, usize)>>,
    unique_p: Vec<usize>,
    unique_q: Vec<usize>,
    exp_pq: Vec<(usize, usize)>,
}

impl CrtPrecompute {
    fn new(active_bases: &[u16], exponents: &[u16], gf_table: &GaloisTable) -> Self {
        let (_, prefer_u_outer) = est_crt_255x257_folds(active_bases.len(), exponents);
        let mut p_seen = [false; 255];
        let mut q_seen = [false; 257];
        let mut unique_p = Vec::with_capacity(255);
        let mut unique_q = Vec::with_capacity(257);
        let mut exp_pq = Vec::with_capacity(exponents.len());

        for &e in exponents {
            let p = (e as usize) % 255;
            let q = (e as usize) % 257;
            if !p_seen[p] {
                p_seen[p] = true;
                unique_p.push(p);
            }
            if !q_seen[q] {
                q_seen[q] = true;
                unique_q.push(q);
            }
            exp_pq.push((p, q));
        }

        let (by_v, by_u) = if !prefer_u_outer {
            let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 257];
            for (src_pos, &base) in active_bases.iter().enumerate() {
                let l = gf_table.log[base as usize] as usize;
                groups[l % 257].push((l % 255, src_pos));
            }
            (groups, Vec::new())
        } else {
            let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 255];
            for (src_pos, &base) in active_bases.iter().enumerate() {
                let l = gf_table.log[base as usize] as usize;
                groups[l % 255].push((l % 257, src_pos));
            }
            (Vec::new(), groups)
        };

        Self {
            prefer_u_outer,
            by_v,
            by_u,
            unique_p,
            unique_q,
            exp_pq,
        }
    }
}

fn rader_257_transform(
    x: &BandMatrix,
    present_v: &[usize],
    out_q: &mut BandMatrix,
    scratch: &mut BandMatrix,
    band_padded: usize,
    tables: &TransformTables,
    ops: BandSimd,
) {
    debug_assert_eq!(out_q.rows(), 257);
    out_q.clear_prefix(257);

    if scratch.rows() < 513 {
        *scratch = BandMatrix::new(513, band_padded);
    } else {
        scratch.clear_prefix(512);
    }

    for &v in present_v {
        ops.xor_into(x.row(v), out_q.row_mut(0));
        if v != 0 {
            let neg_i = (256 - tables.rader_log3[v]) & 255;
            ops.xor_into(x.row(v), scratch.row_mut(neg_i));
        }
    }

    band_monomial_to_novel(scratch, 512, ops);
    band_lch_forward(scratch, 512, &tables.omega, ops);

    for (i, &k_val) in tables.rader_257_kernel_eval.iter().enumerate() {
        if k_val == 0 {
            scratch.row_mut(i).fill(0);
        } else if k_val != 1 {
            let (row_i, tmp_row) = scratch.row_pair_mut(i, 512);
            tmp_row.fill(0);
            ops.mul_add(row_i, k_val, tmp_row);
            row_i.swap_with_slice(tmp_row);
        }
    }

    band_lch_inverse(scratch, 512, &tables.omega, ops);
    band_novel_to_monomial(scratch, 512, ops);

    let has_v0 = present_v.contains(&0);
    for (j, &q) in tables.rader_pow3.iter().enumerate() {
        ops.xor_into(scratch.row(j), out_q.row_mut(q));
        ops.xor_into(scratch.row(j + 256), out_q.row_mut(q));
        if has_v0 {
            ops.xor_into(x.row(0), out_q.row_mut(q));
        }
    }
}

fn dft_255_crt(
    x: &BandMatrix,
    present_u: &[usize],
    out_p: &mut BandMatrix,
    tmp: &mut BandMatrix,
    tables: &TransformTables,
    ops: BandSimd,
) {
    debug_assert_eq!(out_p.rows(), 255);
    debug_assert!(tmp.rows() >= 255);
    tmp.clear_prefix(255);
    out_p.clear_prefix(255);

    let z3_1 = tables.omega_255[85];
    let z3_2 = tables.omega_255[170];
    let z5 = [
        1u16,
        tables.omega_255[51],
        tables.omega_255[102],
        tables.omega_255[153],
        tables.omega_255[204],
    ];
    let z17: [u16; 17] = std::array::from_fn(|k| tables.omega_255[(k * 120) % 255]);

    let mut active_5_17 = [[false; 17]; 5];
    let mut active_17 = [false; 17];
    for &u in present_u {
        let u3 = u % 3;
        let u5 = u % 5;
        let u17 = u % 17;
        active_5_17[u5][u17] = true;
        active_17[u17] = true;
        let slot = (u3 * 5 + u5) * 17 + u17;
        ops.xor_into(x.row(u), out_p.row_mut(slot));
    }

    for (u5, row5) in active_5_17.iter().enumerate() {
        for (u17, &is_act) in row5.iter().enumerate() {
            if !is_act {
                continue;
            }
            let s0 = u5 * 17 + u17;
            let s1 = (5 + u5) * 17 + u17;
            let s2 = (10 + u5) * 17 + u17;
            ops.xor_into(out_p.row(s0), tmp.row_mut(s0));
            ops.xor_into(out_p.row(s1), tmp.row_mut(s0));
            ops.xor_into(out_p.row(s2), tmp.row_mut(s0));

            ops.xor_into(out_p.row(s0), tmp.row_mut(s1));
            ops.mul_add(out_p.row(s1), z3_1, tmp.row_mut(s1));
            ops.mul_add(out_p.row(s2), z3_2, tmp.row_mut(s1));

            ops.xor_into(out_p.row(s0), tmp.row_mut(s2));
            ops.mul_add(out_p.row(s1), z3_2, tmp.row_mut(s2));
            ops.mul_add(out_p.row(s2), z3_1, tmp.row_mut(s2));
        }
    }

    out_p.clear_prefix(255);
    for (u17, &col_act) in active_17.iter().enumerate() {
        if !col_act {
            continue;
        }
        for p3 in 0..3 {
            let base = p3 * 5 * 17 + u17;
            for (u5, row5) in active_5_17.iter().enumerate() {
                if !row5[u17] {
                    continue;
                }
                let src = tmp.row(base + u5 * 17);
                for (p5, _) in (0..5).enumerate() {
                    let c = z5[(u5 * p5) % 5];
                    ops.mul_add(src, c, out_p.row_mut(base + p5 * 17));
                }
            }
        }
    }

    tmp.clear_prefix(255);
    for p3 in 0..3 {
        for p5 in 0..5 {
            let base = (p3 * 5 + p5) * 17;
            for (u17, &col_act) in active_17.iter().enumerate() {
                if !col_act {
                    continue;
                }
                let src = out_p.row(base + u17);
                for (p17, _) in (0..17).enumerate() {
                    let c = z17[(u17 * p17) % 17];
                    ops.mul_add(src, c, tmp.row_mut(base + p17));
                }
            }
        }
    }

    for p in 0..255 {
        let slot = ((p % 3) * 5 + (p % 5)) * 17 + (p % 17);
        out_p.row_mut(p).copy_from_slice(tmp.row(slot));
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_strip_crt_255x257(
    pre: &CrtPrecompute,
    input_slices: &[&[u8]],
    strip_off: usize,
    strip_len: usize,
    band_padded: usize,
    exponents: &[u16],
    tables: &TransformTables,
    ops: BandSimd,
    _gf_table: &GaloisTable,
) -> BandMatrix {
    let m = exponents.len();
    let mut out_bands = BandMatrix::new(m, band_padded);
    let mut tmp_band = vec![0u8; band_padded];
    let mut scratch = BandMatrix::new(0, band_padded);

    if !pre.prefer_u_outer {
        let mut x_255 = BandMatrix::new(255, band_padded);
        let mut f_255 = BandMatrix::new(255, band_padded);
        let mut dft_tmp = BandMatrix::new(255, band_padded);
        let mut present_u = Vec::with_capacity(255);

        for (v, group) in pre.by_v.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            present_u.clear();
            x_255.clear_prefix(255);
            for &(u, src_pos) in group {
                ops.prepare_band(
                    &input_slices[src_pos][strip_off..strip_off + strip_len],
                    &mut tmp_band,
                );
                ops.xor_into(&tmp_band, x_255.row_mut(u));
                present_u.push(u);
            }
            present_u.sort_unstable();
            present_u.dedup();

            if present_u.len() * pre.unique_p.len() <= 1760 {
                for &p in &pre.unique_p {
                    let dst = f_255.row_mut(p);
                    dst.fill(0);
                    for &u in &present_u {
                        let c = tables.omega_255[(u * p) % 255];
                        ops.mul_add(x_255.row(u), c, dst);
                    }
                }
            } else {
                dft_255_crt(&x_255, &present_u, &mut f_255, &mut dft_tmp, tables, ops);
            }

            for (r, &(p, q)) in pre.exp_pq.iter().enumerate() {
                let c = tables.omega_257[(v * q) % 257];
                ops.mul_add(f_255.row(p), c, out_bands.row_mut(r));
            }
        }
    } else {
        let mut x_257 = BandMatrix::new(257, band_padded);
        let mut y_257 = BandMatrix::new(257, band_padded);
        let mut present_v = Vec::with_capacity(257);

        let active_u_indices: Vec<usize> = pre
            .by_u
            .iter()
            .enumerate()
            .filter_map(|(u, g)| if g.is_empty() { None } else { Some(u) })
            .collect();
        let active_u_count = active_u_indices.len();
        let use_full_2d = m > active_u_count.max(1)
            && pre.unique_q.len() * 1760 < active_u_count * m
            && pre.unique_q.len() * 255 * band_padded <= 32 * 1024 * 1024;

        if use_full_2d {
            let mut u_q_store: Vec<BandMatrix> = (0..257)
                .map(|q| {
                    if pre.unique_q.contains(&q) {
                        BandMatrix::new(255, band_padded)
                    } else {
                        BandMatrix::new(0, band_padded)
                    }
                })
                .collect();

            for &u in &active_u_indices {
                present_v.clear();
                x_257.clear_prefix(257);
                for &(v, src_pos) in &pre.by_u[u] {
                    ops.prepare_band(
                        &input_slices[src_pos][strip_off..strip_off + strip_len],
                        &mut tmp_band,
                    );
                    ops.xor_into(&tmp_band, x_257.row_mut(v));
                    present_v.push(v);
                }
                present_v.sort_unstable();
                present_v.dedup();
                if present_v.len() * pre.unique_q.len() <= 4800 {
                    for &q in &pre.unique_q {
                        let dst = u_q_store[q].row_mut(u);
                        dst.fill(0);
                        for &v in &present_v {
                            let c = tables.omega_257[(v * q) % 257];
                            ops.mul_add(x_257.row(v), c, dst);
                        }
                    }
                } else {
                    rader_257_transform(
                        &x_257,
                        &present_v,
                        &mut y_257,
                        &mut scratch,
                        band_padded,
                        tables,
                        ops,
                    );
                    for &q in &pre.unique_q {
                        u_q_store[q].row_mut(u).copy_from_slice(y_257.row(q));
                    }
                }
            }

            let mut f_255 = BandMatrix::new(255, band_padded);
            let mut dft_tmp = BandMatrix::new(255, band_padded);
            let mut by_q: [Vec<(usize, usize)>; 257] = std::array::from_fn(|_| Vec::new());
            for (r, &(p, q)) in pre.exp_pq.iter().enumerate() {
                by_q[q].push((p, r));
            }
            for &q in &pre.unique_q {
                dft_255_crt(
                    &u_q_store[q],
                    &active_u_indices,
                    &mut f_255,
                    &mut dft_tmp,
                    tables,
                    ops,
                );
                for &(p, r) in &by_q[q] {
                    out_bands.row_mut(r).copy_from_slice(f_255.row(p));
                }
            }
            return out_bands;
        }

        for (u, group) in pre.by_u.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            present_v.clear();
            x_257.clear_prefix(257);
            for &(v, src_pos) in group {
                ops.prepare_band(
                    &input_slices[src_pos][strip_off..strip_off + strip_len],
                    &mut tmp_band,
                );
                ops.xor_into(&tmp_band, x_257.row_mut(v));
                present_v.push(v);
            }
            present_v.sort_unstable();
            present_v.dedup();

            if present_v.len() * pre.unique_q.len() <= 4800 {
                for &q in &pre.unique_q {
                    let dst = y_257.row_mut(q);
                    dst.fill(0);
                    for &v in &present_v {
                        let c = tables.omega_257[(v * q) % 257];
                        ops.mul_add(x_257.row(v), c, dst);
                    }
                }
            } else {
                rader_257_transform(
                    &x_257,
                    &present_v,
                    &mut y_257,
                    &mut scratch,
                    band_padded,
                    tables,
                    ops,
                );
            }

            for (r, &(p, q)) in pre.exp_pq.iter().enumerate() {
                let c = tables.omega_255[(u * p) % 255];
                ops.mul_add(y_257.row(q), c, out_bands.row_mut(r));
            }
        }
    }

    out_bands
}

/// Chunked transform-assisted syndrome accumulator for `ReconstructionEngine`.
///
/// Computes `syn[r] = sum_{idx in valid_available} base_values[idx]^exponents[r] * avail[idx]`
/// chunk-by-chunk within a bounded memory footprint.
pub(crate) struct TransformSyndromeAcc {
    ops: BandSimd,
    mode: SyndromeAccMode,
    exponents: Vec<u16>,
}

enum SyndromeAccMode {
    Tree {
        pre: PowerSumPrecompute,
        num_strips: usize,
        chunk_len: usize,
        /// Per-strip streaming binary-tree stack: `(level, num_bands)`.
        stacks: Vec<Vec<(usize, BandMatrix)>>,
        steps_cursor: usize,
        pushed_leaves: usize,
    },
    Crt {
        pre: CrtPrecompute,
        buckets: Vec<CrtBucket>,
    },
}

pub(crate) struct CrtBucket {
    pub(crate) outer_idx: usize,
    /// `(inner_mod, pos_in_valid_available)`
    pub(crate) items: Vec<(usize, usize)>,
}

impl TransformSyndromeAcc {
    /// Plan a chunked transform accumulator within `max_working_bytes`, accounting for
    /// `extra_live_slots` (syndromes, solver tiles, output buffers) held alongside it.
    ///
    /// Returns `None` if even a minimal transform chunk does not fit within the budget.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        base_values: &[u16],
        valid_available: &[usize],
        exponents: &[u16],
        requested_chunk_size: usize,
        slice_size: usize,
        plan: EvalPlan,
        extra_live_slots: usize,
        max_working_bytes: usize,
    ) -> Option<(Self, usize)> {
        let ops = BandSimd::detect();
        let gf_table = Galois16::table();
        let m = exponents.len();
        let active_bases: Vec<u16> = valid_available
            .iter()
            .map(|&idx| base_values[idx])
            .collect();
        let caller_cap = if requested_chunk_size < slice_size {
            // Keep interior chunk boundaries 2-byte aligned so no GF(2^16) word
            // is ever split across adjacent chunks while honoring the caller cap.
            (requested_chunk_size & !1).max(2)
        } else {
            slice_size.max(1)
        };
        if requested_chunk_size < 2 && slice_size > 1 {
            return None;
        }

        let read_batch_slots = 64usize.min(active_bases.len().max(1));

        // Account for tree stacks + read batch + caller solver buffers under shared working budget.
        let use_tree = match plan {
            EvalPlan::PowerSumTree { .. } => {
                let depth = (active_bases.len().max(2)).ilog2() as usize + 1;
                let tree_slots = depth.saturating_mul(m);
                let total_slots = tree_slots
                    .saturating_add(read_batch_slots)
                    .saturating_add(extra_live_slots)
                    .max(1);
                max_working_bytes / total_slots >= STRIP_BYTES.min(caller_cap)
            }
            _ => false,
        };

        if use_tree {
            if let EvalPlan::PowerSumTree { first_exp, count } = plan {
                let depth = (active_bases.len().max(2)).ilog2() as usize + 1;
                let total_slots = depth
                    .saturating_mul(m)
                    .saturating_add(read_batch_slots)
                    .saturating_add(extra_live_slots)
                    .max(1);
                let raw_budget = max_working_bytes / total_slots;
                let budget_chunk = if raw_budget >= STRIP_BYTES {
                    (raw_budget / STRIP_BYTES) * STRIP_BYTES
                } else {
                    raw_budget & !1
                };
                if budget_chunk < 2 && slice_size > 1 {
                    return None;
                }
                let chosen = caller_cap.min(budget_chunk.max(1));
                let pre = precompute_power_sum(&active_bases, first_exp, count);
                return Some((
                    Self {
                        ops,
                        mode: SyndromeAccMode::Tree {
                            pre,
                            num_strips: 0,
                            chunk_len: 0,
                            stacks: Vec::new(),
                            steps_cursor: 0,
                            pushed_leaves: 0,
                        },
                        exponents: exponents.to_vec(),
                    },
                    chosen,
                ));
            }
        }

        let pre = CrtPrecompute::new(&active_bases, exponents, gf_table);
        let slots_needed = if pre.prefer_u_outer {
            257usize
        } else {
            255usize
        };
        // Simultaneously live buffers: CRT input strips + CRT output accumulators + read batch + solver.
        let total_crt_slots = slots_needed
            .saturating_add(m)
            .saturating_add(read_batch_slots)
            .saturating_add(extra_live_slots)
            .max(1);
        let raw_crt_budget = max_working_bytes / total_crt_slots;
        let max_crt_chunk = if raw_crt_budget >= STRIP_BYTES {
            (raw_crt_budget / STRIP_BYTES).max(1) * STRIP_BYTES
        } else {
            raw_crt_budget & !1
        };
        if max_crt_chunk < 2 && slice_size > 1 {
            return None;
        }
        let chosen = caller_cap.min(max_crt_chunk.max(1));

        let mut buckets = Vec::new();
        if pre.prefer_u_outer {
            for (u, grp) in pre.by_u.iter().enumerate() {
                if !grp.is_empty() {
                    buckets.push(CrtBucket {
                        outer_idx: u,
                        items: grp.clone(),
                    });
                }
            }
        } else {
            for (v, grp) in pre.by_v.iter().enumerate() {
                if !grp.is_empty() {
                    buckets.push(CrtBucket {
                        outer_idx: v,
                        items: grp.clone(),
                    });
                }
            }
        }

        Some((
            Self {
                ops,
                mode: SyndromeAccMode::Crt { pre, buckets },
                exponents: exponents.to_vec(),
            },
            chosen,
        ))
    }

    #[cfg(test)]
    pub(crate) fn new(
        base_values: &[u16],
        valid_available: &[usize],
        exponents: &[u16],
        requested_chunk_size: usize,
        slice_size: usize,
        plan: EvalPlan,
    ) -> (Self, usize) {
        Self::try_new(
            base_values,
            valid_available,
            exponents,
            requested_chunk_size,
            slice_size,
            plan,
            0,
            64 * 1024 * 1024,
        )
        .expect("default 64 MiB transform budget should accommodate small test inputs")
    }

    /// Evaluate all `exponents` for the chunk `[chunk_offset .. chunk_offset + chunk_len]`
    /// directly from `input_provider`, returning raw uncompressed syndrome slices `out[0..M]`.
    pub(crate) fn compute_chunk_syndromes(
        &mut self,
        valid_available: &[usize],
        chunk_offset: usize,
        chunk_len: usize,
        input_provider: &mut dyn crate::repair::slice_provider::SliceProvider,
        syndromes: &mut [Vec<u8>],
    ) -> std::result::Result<(), String> {
        let m = self.exponents.len();
        debug_assert_eq!(syndromes.len(), m);
        for s in syndromes.iter_mut() {
            if s.len() < chunk_len {
                s.resize(chunk_len, 0);
            }
            s[..chunk_len].fill(0);
        }
        if chunk_len == 0 || valid_available.is_empty() || m == 0 {
            return Ok(());
        }

        let ops = self.ops;
        let tables = transform_tables();
        let gf_table = Galois16::table();
        let num_strips = chunk_len.div_ceil(STRIP_BYTES);

        match &mut self.mode {
            SyndromeAccMode::Tree {
                pre,
                num_strips: stored_strips,
                chunk_len: stored_len,
                stacks,
                steps_cursor,
                pushed_leaves,
            } => {
                *stored_strips = num_strips;
                *stored_len = chunk_len;
                stacks.clear();
                stacks.resize_with(num_strips, Vec::new);
                *steps_cursor = 0;
                *pushed_leaves = 0;

                let batch_cap = 64usize.min(valid_available.len().max(1));
                let mut read_bufs: Vec<Vec<u8>> =
                    (0..batch_cap).map(|_| vec![0u8; chunk_len]).collect();
                let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(batch_cap);
                let mut cursor = 0usize;

                while cursor < valid_available.len() {
                    let take = batch_cap.min(valid_available.len() - cursor);
                    reqs.clear();
                    for &global_idx in &valid_available[cursor..cursor + take] {
                        reqs.push((global_idx, chunk_offset));
                    }
                    let mut dst_refs: Vec<&mut [u8]> = read_bufs[..take]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    let valid_counts = input_provider
                        .read_chunks_into(&reqs, &mut dst_refs)
                        .map_err(|e| format!("Failed to read input chunk batch: {e}"))?;
                    drop(dst_refs);
                    for (slot, valid) in valid_counts.into_iter().enumerate() {
                        if valid < chunk_len {
                            read_bufs[slot][valid..chunk_len].fill(0);
                        }
                    }

                    let batch_start = cursor;
                    for (slot_idx, slot_data) in read_bufs[..take].iter().enumerate() {
                        let global_leaf_idx = batch_start + slot_idx;
                        let mut merge_count = 0usize;
                        while *steps_cursor + merge_count < pre.merge_steps.len()
                            && pre.merge_steps[*steps_cursor + merge_count].0 == global_leaf_idx
                        {
                            merge_count += 1;
                        }
                        let step_slice =
                            &pre.merge_steps[*steps_cursor..*steps_cursor + merge_count];
                        *steps_cursor += merge_count;

                        let process_strip =
                            |(strip_idx, stack): (usize, &mut Vec<(usize, BandMatrix)>)| {
                                let strip_off = strip_idx * STRIP_BYTES;
                                let strip_len = (chunk_len - strip_off).min(STRIP_BYTES);
                                let band_padded = ops.padded_bytes(strip_len);
                                let mut scratch = BandMatrix::new(0, band_padded);
                                let mut tmp_in = vec![0u8; band_padded];
                                let mut cur_num = BandMatrix::new(1, band_padded);
                                if pre.leaf_scales.is_empty() {
                                    ops.prepare_band(
                                        &slot_data[strip_off..strip_off + strip_len],
                                        cur_num.row_mut(0),
                                    );
                                } else {
                                    ops.prepare_band(
                                        &slot_data[strip_off..strip_off + strip_len],
                                        &mut tmp_in,
                                    );
                                    ops.mul_add(
                                        &tmp_in,
                                        pre.leaf_scales[global_leaf_idx],
                                        cur_num.row_mut(0),
                                    );
                                }
                                let mut cur_level = 0usize;
                                for (_, _, step) in step_slice {
                                    let (_, left_num) = stack.pop().expect("left node");
                                    let l_den = &pre.dens[step.left_len];
                                    let r_den = &pre.dens[step.right_len];
                                    let num_len = (left_num.rows() + r_den.len() - 1)
                                        .max(cur_num.rows() + l_den.len() - 1)
                                        .min(m);
                                    let mut merged = BandMatrix::new(num_len, band_padded);
                                    band_poly_mul_scalar_acc(
                                        &left_num,
                                        0,
                                        left_num.rows(),
                                        r_den,
                                        &mut merged,
                                        0,
                                        num_len,
                                        &mut scratch,
                                        tables,
                                        ops,
                                        gf_table,
                                    );
                                    band_poly_mul_scalar_acc(
                                        &cur_num,
                                        0,
                                        cur_num.rows(),
                                        l_den,
                                        &mut merged,
                                        0,
                                        num_len,
                                        &mut scratch,
                                        tables,
                                        ops,
                                        gf_table,
                                    );
                                    cur_num = merged;
                                    cur_level += 1;
                                }
                                stack.push((cur_level, cur_num));
                            };

                        if num_strips > 1 && rayon::current_num_threads() > 1 {
                            stacks.par_iter_mut().enumerate().for_each(process_strip);
                        } else {
                            stacks.iter_mut().enumerate().for_each(process_strip);
                        }
                        *pushed_leaves += 1;
                    }
                    cursor += take;
                }

                let finish_strip = |(strip_idx, stack): (usize, &mut Vec<(usize, BandMatrix)>)| {
                    let strip_off = strip_idx * STRIP_BYTES;
                    let strip_len = (chunk_len - strip_off).min(STRIP_BYTES);
                    let band_padded = ops.padded_bytes(strip_len);
                    let mut scratch = BandMatrix::new(0, band_padded);
                    for &(l_den_idx, r_den_idx, _) in &pre.final_pairs {
                        let (_, right_num) = stack.pop().expect("right");
                        let (_, left_num) = stack.pop().expect("left");
                        let l_den = &pre.dens[l_den_idx];
                        let r_den = &pre.dens[r_den_idx];
                        let num_len = (left_num.rows() + r_den.len() - 1)
                            .max(right_num.rows() + l_den.len() - 1)
                            .min(m);
                        let mut merged = BandMatrix::new(num_len, band_padded);
                        band_poly_mul_scalar_acc(
                            &left_num,
                            0,
                            left_num.rows(),
                            r_den,
                            &mut merged,
                            0,
                            num_len,
                            &mut scratch,
                            tables,
                            ops,
                            gf_table,
                        );
                        band_poly_mul_scalar_acc(
                            &right_num,
                            0,
                            right_num.rows(),
                            l_den,
                            &mut merged,
                            0,
                            num_len,
                            &mut scratch,
                            tables,
                            ops,
                            gf_table,
                        );
                        stack.push((0, merged));
                    }
                    let (_, root_num) = stack.pop().expect("root node");
                    let mut out_bands = BandMatrix::new(m, band_padded);
                    band_poly_mul_scalar_acc(
                        &root_num,
                        0,
                        root_num.rows(),
                        &pre.inv_q,
                        &mut out_bands,
                        0,
                        m,
                        &mut scratch,
                        tables,
                        ops,
                        gf_table,
                    );
                    finish_strip_outputs(ops, &out_bands, m, strip_len)
                };

                let strip_results: Vec<Vec<Vec<u8>>> =
                    if num_strips > 1 && rayon::current_num_threads() > 1 {
                        stacks
                            .par_iter_mut()
                            .enumerate()
                            .map(finish_strip)
                            .collect()
                    } else {
                        stacks.iter_mut().enumerate().map(finish_strip).collect()
                    };
                for (strip_idx, strip_res) in strip_results.into_iter().enumerate() {
                    let strip_off = strip_idx * STRIP_BYTES;
                    let strip_len = (chunk_len - strip_off).min(STRIP_BYTES);
                    for (syn, src) in syndromes.iter_mut().zip(strip_res.iter()) {
                        syn[strip_off..strip_off + strip_len].copy_from_slice(src);
                    }
                }
            }
            SyndromeAccMode::Crt { pre, buckets } => {
                let inner_cap = if pre.prefer_u_outer {
                    257usize
                } else {
                    255usize
                };
                let batch_cap = 64usize.min(valid_available.len().max(1));
                let mut read_bufs: Vec<Vec<u8>> =
                    (0..batch_cap).map(|_| vec![0u8; chunk_len]).collect();
                let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(batch_cap);

                let mut strip_accs: Vec<BandMatrix> = (0..num_strips)
                    .map(|strip_idx| {
                        let strip_len = (chunk_len - strip_idx * STRIP_BYTES).min(STRIP_BYTES);
                        BandMatrix::new(m, ops.padded_bytes(strip_len))
                    })
                    .collect();

                let mut x_strips: Vec<BandMatrix> = (0..num_strips)
                    .map(|strip_idx| {
                        let strip_len = (chunk_len - strip_idx * STRIP_BYTES).min(STRIP_BYTES);
                        BandMatrix::new(inner_cap, ops.padded_bytes(strip_len))
                    })
                    .collect();
                let mut tmp_band = vec![0u8; ops.padded_bytes(STRIP_BYTES.min(chunk_len))];

                for bucket in buckets.iter() {
                    let mut present_inner: Vec<usize> = Vec::with_capacity(bucket.items.len());
                    for x_strip in x_strips.iter_mut() {
                        x_strip.clear_prefix(inner_cap);
                    }

                    let mut cursor = 0usize;
                    while cursor < bucket.items.len() {
                        let take = batch_cap.min(bucket.items.len() - cursor);
                        reqs.clear();
                        for &(_, src_pos) in &bucket.items[cursor..cursor + take] {
                            reqs.push((valid_available[src_pos], chunk_offset));
                        }
                        let mut dst_refs: Vec<&mut [u8]> = read_bufs[..take]
                            .iter_mut()
                            .map(|v| v.as_mut_slice())
                            .collect();
                        let valid_counts = input_provider
                            .read_chunks_into(&reqs, &mut dst_refs)
                            .map_err(|e| format!("Failed to read input chunk batch: {e}"))?;
                        drop(dst_refs);

                        for (slot_idx, valid) in valid_counts.into_iter().enumerate() {
                            if valid == 0 {
                                continue;
                            }
                            if valid < chunk_len {
                                read_bufs[slot_idx][valid..chunk_len].fill(0);
                            }
                            let inner_idx = bucket.items[cursor + slot_idx].0;
                            present_inner.push(inner_idx);
                            let raw_slice = &read_bufs[slot_idx];
                            for (strip_idx, x_strip) in x_strips.iter_mut().enumerate() {
                                let strip_off = strip_idx * STRIP_BYTES;
                                let strip_len = (chunk_len - strip_off).min(STRIP_BYTES);
                                let band_padded = ops.padded_bytes(strip_len);
                                ops.prepare_band(
                                    &raw_slice[strip_off..strip_off + strip_len],
                                    &mut tmp_band[..band_padded],
                                );
                                ops.xor_into(&tmp_band[..band_padded], x_strip.row_mut(inner_idx));
                            }
                        }
                        cursor += take;
                    }

                    if present_inner.is_empty() {
                        continue;
                    }
                    present_inner.sort_unstable();
                    present_inner.dedup();

                    let run_bucket_strip = |(strip_idx, (x_strip, syn_strip)): (
                        usize,
                        (&BandMatrix, &mut BandMatrix),
                    )| {
                        let strip_len = (chunk_len - strip_idx * STRIP_BYTES).min(STRIP_BYTES);
                        let band_padded = ops.padded_bytes(strip_len);
                        let mut scratch = BandMatrix::new(0, band_padded);
                        if !pre.prefer_u_outer {
                            let v = bucket.outer_idx;
                            let mut f_255 = BandMatrix::new(255, band_padded);
                            let mut dft_tmp = BandMatrix::new(255, band_padded);
                            if present_inner.len() * pre.unique_p.len() <= 1760 {
                                for &p in &pre.unique_p {
                                    let dst = f_255.row_mut(p);
                                    dst.fill(0);
                                    for &u in &present_inner {
                                        let c = tables.omega_255[(u * p) % 255];
                                        ops.mul_add(x_strip.row(u), c, dst);
                                    }
                                }
                            } else {
                                dft_255_crt(
                                    x_strip,
                                    &present_inner,
                                    &mut f_255,
                                    &mut dft_tmp,
                                    tables,
                                    ops,
                                );
                            }
                            for (r, &(p, q)) in pre.exp_pq.iter().enumerate() {
                                let c = tables.omega_257[(v * q) % 257];
                                ops.mul_add(f_255.row(p), c, syn_strip.row_mut(r));
                            }
                        } else {
                            let u = bucket.outer_idx;
                            let mut y_257 = BandMatrix::new(257, band_padded);
                            if present_inner.len() * pre.unique_q.len() <= 4800 {
                                for &q in &pre.unique_q {
                                    let dst = y_257.row_mut(q);
                                    dst.fill(0);
                                    for &v in &present_inner {
                                        let c = tables.omega_257[(v * q) % 257];
                                        ops.mul_add(x_strip.row(v), c, dst);
                                    }
                                }
                            } else {
                                rader_257_transform(
                                    x_strip,
                                    &present_inner,
                                    &mut y_257,
                                    &mut scratch,
                                    band_padded,
                                    tables,
                                    ops,
                                );
                            }
                            for (r, &(p, q)) in pre.exp_pq.iter().enumerate() {
                                let c = tables.omega_255[(u * p) % 255];
                                ops.mul_add(y_257.row(q), c, syn_strip.row_mut(r));
                            }
                        }
                    };

                    if num_strips > 1 && rayon::current_num_threads() > 1 {
                        x_strips
                            .par_iter()
                            .zip(strip_accs.par_iter_mut())
                            .enumerate()
                            .for_each(run_bucket_strip);
                    } else {
                        x_strips
                            .iter()
                            .zip(strip_accs.iter_mut())
                            .enumerate()
                            .for_each(run_bucket_strip);
                    }
                }

                for (strip_idx, syn_strip) in strip_accs.iter().enumerate() {
                    let strip_off = strip_idx * STRIP_BYTES;
                    let strip_len = (chunk_len - strip_off).min(STRIP_BYTES);
                    for (r, syn) in syndromes.iter_mut().enumerate() {
                        ops.finish_band(
                            syn_strip.row(r),
                            &mut syn[strip_off..strip_off + strip_len],
                        );
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reed_solomon::codec::{build_split_mul_table, process_slice_multiply_add};
    use crate::reed_solomon::encoder::RecoveryBlockEncoder;

    #[test]
    fn cantor_basis_and_lch_novel_roundtrip_all_sizes() {
        let tables = transform_tables();
        let gf_table = Galois16::table();

        assert_eq!(tables.cantor_basis[0], 1);
        for i in 1..16 {
            let v = tables.cantor_basis[i];
            assert_eq!(
                gf_mul(gf_table, v, v) ^ v,
                tables.cantor_basis[i - 1],
                "Artin-Schreier mismatch at bit {i}"
            );
        }
        let mut seen = vec![false; 65536];
        for &w in &tables.omega {
            assert!(!seen[w as usize], "duplicate omega value {w:#06x}");
            seen[w as usize] = true;
        }

        for n in [4usize, 8, 16, 32, 64, 128, 256, 512] {
            let poly: Vec<u16> = (0..n).map(|i| ((i * 7919 + 131) & 0xFFFF) as u16).collect();
            let mut work = poly.clone();
            scalar_monomial_to_novel(&mut work);
            scalar_lch_forward(&mut work, &tables.omega, gf_table);

            for (pt_idx, &eval) in work.iter().enumerate() {
                let x = tables.omega[pt_idx];
                let mut horner = 0u16;
                for &coeff in poly.iter().rev() {
                    horner = gf_mul(gf_table, horner, x) ^ coeff;
                }
                assert_eq!(eval, horner, "Horner mismatch for n={n}, pt={pt_idx}");
            }

            scalar_lch_inverse(&mut work, &tables.omega, gf_table);
            scalar_novel_to_monomial(&mut work);
            assert_eq!(work, poly, "roundtrip mismatch for n={n}");
        }
    }

    #[test]
    fn rader_257_and_dft_255_match_direct_dft() {
        let tables = transform_tables();
        let ops = BandSimd::detect();
        let band_len = 264usize;
        let band_padded = ops.padded_bytes(band_len);

        let x_raw: Vec<Vec<u8>> = (0..257)
            .map(|i| {
                (0..band_len)
                    .map(|j| ((i * 41 + j * 13 + 7) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut x_prep = BandMatrix::new(257, band_padded);
        for (i, row) in x_raw.iter().enumerate() {
            ops.prepare_band(row, x_prep.row_mut(i));
        }
        let present_v: Vec<usize> = (0..257).collect();
        let mut y_out = BandMatrix::new(257, band_padded);
        let mut scratch = BandMatrix::new(0, band_padded);
        rader_257_transform(
            &x_prep,
            &present_v,
            &mut y_out,
            &mut scratch,
            band_padded,
            tables,
            ops,
        );

        for q in [0usize, 1, 2, 17, 128, 255, 256] {
            let mut expected = vec![0u8; band_len];
            for (v, src) in x_raw.iter().enumerate() {
                let c = tables.omega_257[(v * q) % 257];
                let tbl = build_split_mul_table(Galois16::new(c));
                process_slice_multiply_add(src, &mut expected, &tbl);
            }
            let mut actual = vec![0u8; band_len];
            ops.finish_band(y_out.row(q), &mut actual);
            assert_eq!(actual, expected, "Rader-257 mismatch at q={q}");
        }

        let mut out_p = BandMatrix::new(255, band_padded);
        let mut dft_tmp = BandMatrix::new(255, band_padded);
        let present_u: Vec<usize> = (0..255).filter(|u| u % 3 != 0 && u % 5 != 0).collect();
        let mut x_255 = BandMatrix::new(255, band_padded);
        for &u in &present_u {
            x_255.row_mut(u).copy_from_slice(x_prep.row(u));
        }
        dft_255_crt(&x_255, &present_u, &mut out_p, &mut dft_tmp, tables, ops);

        for p in [0usize, 1, 3, 17, 51, 85, 199, 254] {
            let mut expected = vec![0u8; band_len];
            for &u in &present_u {
                let c = tables.omega_255[(u * p) % 255];
                let tbl = build_split_mul_table(Galois16::new(c));
                process_slice_multiply_add(&x_raw[u], &mut expected, &tbl);
            }
            let mut actual = vec![0u8; band_len];
            ops.finish_band(out_p.row(p), &mut actual);
            assert_eq!(actual, expected, "DFT-255 mismatch at p={p}");
        }
    }

    fn verify_transform_against_dense(
        source_count: usize,
        slice_len: usize,
        exponents: &[u16],
        plan: EvalPlan,
    ) {
        let base_values = RecoveryBlockEncoder::new(slice_len.max(2), source_count)
            .base_values()
            .to_vec();
        let inputs: Vec<Vec<u8>> = (0..source_count)
            .map(|s| {
                (0..slice_len)
                    .map(|i| ((s * 53 + i * 29 + 5) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let input_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
        let source_indices: Vec<usize> = (0..source_count).collect();

        let mut expected: Vec<Vec<u8>> =
            (0..exponents.len()).map(|_| vec![0u8; slice_len]).collect();
        for (out, &exp) in expected.iter_mut().zip(exponents.iter()) {
            for (&base, &src) in base_values.iter().zip(input_refs.iter()) {
                let coeff = Galois16::new(base).pow(exp);
                let tbl = build_split_mul_table(coeff);
                process_slice_multiply_add(src, out, &tbl);
            }
        }

        let mut actual: Vec<Vec<u8>> = (0..exponents.len()).map(|_| vec![0u8; slice_len]).collect();
        let mut actual_refs: Vec<&mut [u8]> = actual.iter_mut().map(|v| v.as_mut_slice()).collect();
        eval_vandermonde_transform(
            &base_values,
            &source_indices,
            &input_refs,
            exponents,
            &mut actual_refs,
            plan,
        );
        for (r, &exp) in exponents.iter().enumerate() {
            assert_eq!(
                actual[r], expected[r],
                "mismatch for plan={plan:?}, source_count={source_count}, exp={exp}"
            );
        }
    }

    #[test]
    fn power_sum_tree_matches_dense_across_offsets_and_multi_strip() {
        let exps_zero: Vec<u16> = (0..70).collect();
        verify_transform_against_dense(
            137,
            306,
            &exps_zero,
            EvalPlan::PowerSumTree {
                first_exp: 0,
                count: exps_zero.len(),
            },
        );
        // Span > STRIP_BYTES (8192) to exercise multi-strip splitting + Rayon path.
        let exps_offset: Vec<u16> = (23..23 + 35).collect();
        verify_transform_against_dense(
            65,
            10_002,
            &exps_offset,
            EvalPlan::PowerSumTree {
                first_exp: 23,
                count: exps_offset.len(),
            },
        );
    }

    #[test]
    fn crt_255x257_matches_dense_order_a_and_order_b() {
        let exps_small: Vec<u16> = vec![0, 1, 5, 17, 51, 85, 128, 255, 256, 257, 1000, 65000];
        verify_transform_against_dense(300, 130, &exps_small, EvalPlan::Crt255x257);

        let exps_large: Vec<u16> = (0..260).map(|i| (i * 7 + 3) as u16).collect();
        verify_transform_against_dense(260, 10_002, &exps_large, EvalPlan::Crt255x257);
    }

    #[test]
    fn encoder_and_decoder_differential_across_crossover_and_odd_sizes() {
        use crate::domain::{Md5Hash, RecoverySetId};
        use crate::packets::RecoverySlicePacket;
        use crate::reed_solomon::codec::ReconstructionEngine;
        use crate::repair::slice_provider::{
            ChunkData, RecoverySliceProvider, Result as SliceProviderResult, SliceProvider,
        };
        use rustc_hash::FxHashMap as HashMap;

        struct MemSlices {
            slices: Vec<Vec<u8>>,
            available: Vec<usize>,
            slice_size: usize,
        }

        impl SliceProvider for MemSlices {
            fn read_chunk(
                &mut self,
                slice_index: usize,
                offset: usize,
                size: usize,
            ) -> SliceProviderResult<ChunkData> {
                let end = (offset + size).min(self.slice_size);
                Ok(ChunkData::new(
                    self.slices[slice_index][offset..end].to_vec(),
                ))
            }

            fn is_slice_available(&self, slice_index: usize) -> bool {
                self.available.contains(&slice_index)
            }

            fn available_slices(&self) -> Vec<usize> {
                self.available.clone()
            }

            fn get_slice_size(&self, _slice_index: usize) -> Option<usize> {
                Some(self.slice_size)
            }

            fn verify_slice(&mut self, _slice_index: usize) -> SliceProviderResult<Option<bool>> {
                Ok(None)
            }
        }

        // Verify choose_eval_plan stays Dense for small inputs and enables both transforms at scale.
        assert_eq!(
            choose_eval_plan(512, &(0..52u16).collect::<Vec<_>>()),
            EvalPlan::Dense
        );
        assert!(matches!(
            choose_eval_plan(2048, &(0..256u16).collect::<Vec<_>>()),
            EvalPlan::PowerSumTree { .. }
        ));
        assert_eq!(
            choose_eval_plan(4096, &(0..300u16).map(|k| k * 3 + 1).collect::<Vec<_>>()),
            EvalPlan::Crt255x257
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let cases: &[(usize, usize, Vec<u16>, usize)] = &[
            (1, 130, vec![0], 1),
            (4, 132, vec![0, 1, 2], 2),
            (37, 260, vec![3, 4, 5, 6, 7], 4),
            (255, 198, (0..20u16).collect(), 12),
            (513, 134, (10..80u16).collect(), 65),
            (1500, 136, (0..160u16).map(|k| k * 3 + 1).collect(), 140),
            (2304, 130, (0..256u16).collect(), 256),
            (4096, 66, (0..320u16).map(|k| k * 3 + 1).collect(), 300),
        ];

        for &(n, slice_len, ref exponents, missing_count) in cases {
            let slices: Vec<Vec<u8>> = (0..n)
                .map(|s| {
                    (0..slice_len)
                        .map(|b| ((s * 43 + b * 17 + 9) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let refs: Vec<&[u8]> = slices.iter().map(|v| v.as_slice()).collect();

            let encoder = RecoveryBlockEncoder::new(slice_len, n);
            let encoded = encoder
                .encode_recovery_blocks_parallel(exponents, &refs)
                .expect("parallel encode");

            // Spot-check selected recovery blocks against reference single-block scalar encoder.
            for &sample_idx in &[0usize, encoded.len() / 2, encoded.len() - 1] {
                let (exp, ref actual) = encoded[sample_idx];
                let expected = encoder
                    .encode_recovery_block(exp, &refs)
                    .expect("single encode");
                assert_eq!(actual, &expected, "encode mismatch n={n}, exp={exp}");
            }

            let missing_indices: Vec<usize> = (0..missing_count)
                .map(|k| (k * (n / missing_count.max(1)).max(1)).min(n - 1))
                .collect();
            // Deduplicate only happens if n == missing_count, which holds for n == 1.
            let mut uniq_missing = missing_indices;
            uniq_missing.sort_unstable();
            uniq_missing.dedup();
            let m_used = uniq_missing.len();

            let mut packets = Vec::with_capacity(m_used);
            let mut rec_provider = RecoverySliceProvider::new(slice_len);
            let case_dir = dir.path().join(format!("case_{n}"));
            std::fs::create_dir_all(&case_dir).expect("mkdir");
            for (r_idx, (exp, data)) in encoded.iter().take(m_used).enumerate() {
                let rec_path = case_dir.join(format!("rec_{r_idx}.bin"));
                std::fs::write(&rec_path, data).expect("write recovery");
                rec_provider.add_recovery_metadata(
                    *exp as usize,
                    crate::RecoverySliceMetadata::from_file(
                        *exp as u32,
                        RecoverySetId::new([0u8; 16]),
                        rec_path,
                        0,
                        data.len(),
                    ),
                );
                packets.push(RecoverySlicePacket {
                    length: (68 + data.len()) as u64,
                    md5: Md5Hash::new([0u8; 16]),
                    set_id: RecoverySetId::new([0u8; 16]),
                    type_of_packet: *b"PAR 2.0\0RecvSlic",
                    exponent: *exp as u32,
                    recovery_data: data.clone(),
                });
            }

            let engine = ReconstructionEngine::new(slice_len, n, packets);
            let available: Vec<usize> = (0..n).filter(|i| !uniq_missing.contains(i)).collect();

            // Verify reconstruct_missing_slices_global.
            let mut global_map: HashMap<usize, Vec<u8>> = HashMap::default();
            for &idx in &available {
                global_map.insert(idx, slices[idx].clone());
            }
            let global_res =
                engine.reconstruct_missing_slices_global(&global_map, &uniq_missing, n);
            assert!(
                global_res.success,
                "global repair failed for n={n}: {:?}",
                global_res.error_message
            );
            for &m in &uniq_missing {
                assert_eq!(
                    global_res.reconstructed_slices[&m], slices[m],
                    "global repair byte mismatch n={n}, missing={m}"
                );
            }

            // Verify reconstruct_missing_slices_chunked.
            let mut provider = MemSlices {
                slices: slices.clone(),
                available,
                slice_size: slice_len,
            };
            let mut writers: HashMap<usize, Vec<u8>> = HashMap::default();
            for &m in &uniq_missing {
                writers.insert(m, Vec::with_capacity(slice_len));
            }
            let chunk_cap = if n >= 4096 { slice_len } else { 64 };
            let chunked_res = engine.reconstruct_missing_slices_chunked(
                &mut provider,
                &rec_provider,
                &uniq_missing,
                &mut writers,
                chunk_cap,
            );
            assert!(
                chunked_res.success,
                "chunked repair failed for n={n}: {:?}",
                chunked_res.error_message
            );
            for &m in &uniq_missing {
                assert_eq!(
                    writers[&m], slices[m],
                    "chunked repair byte mismatch n={n}, missing={m}"
                );
            }
        }

        // Verify the 4,096-source noncontiguous case uses EvalPlan::Crt255x257 on chunked repair
        // when chunk_cap >= slice_len and falls back to Dense cleanly under extreme memory limits.
        let crt_exps: Vec<u16> = (0..320u16).map(|k| k * 3 + 1).collect();
        let crt_avail_count = 4096 - 300;
        assert_eq!(
            choose_eval_plan(crt_avail_count, &crt_exps[..300]),
            EvalPlan::Crt255x257
        );
        let tiny_bases = RecoveryBlockEncoder::new(16_384, 4096)
            .base_values()
            .to_vec();
        let crt_avail: Vec<usize> = (0..crt_avail_count).collect();
        assert!(TransformSyndromeAcc::try_new(
            &tiny_bases,
            &crt_avail,
            &crt_exps[..300],
            16_384,
            16_384,
            EvalPlan::Crt255x257,
            2000,
            1024, // smaller than minimum 2-byte transform chunk
        )
        .is_none());
        // Verify 1-strip budget allows 8192 bytes cleanly even when M = 4096.
        let big_exps: Vec<u16> = (0..4096u16).collect();
        let (_, one_strip_chunk) = TransformSyndromeAcc::try_new(
            &tiny_bases,
            &(0..2048).collect::<Vec<_>>(),
            &big_exps,
            65_536,
            65_536,
            EvalPlan::Crt255x257,
            2 * 4096,
            128 * 1024 * 1024,
        )
        .expect("1-strip CRT fits within 128 MiB");
        assert!((STRIP_BYTES..=65_536).contains(&one_strip_chunk));

        // Verify TransformSyndromeAcc never raises chunk size above caller's requested limit.
        let avail_bases = RecoveryBlockEncoder::new(16_384, 2048)
            .base_values()
            .to_vec();
        let avail_idx: Vec<usize> = (0..2048).collect();
        let exps: Vec<u16> = (0..256u16).collect();
        let plan = choose_eval_plan(avail_idx.len(), &exps);
        let (_, capped_4k) =
            TransformSyndromeAcc::new(&avail_bases, &avail_idx, &exps, 4096, 16_384, plan);
        assert!(capped_4k <= 4096, "expected <= 4096, got {capped_4k}");
        let (_, capped_crt) = TransformSyndromeAcc::new(
            &avail_bases,
            &avail_idx,
            &exps,
            4096,
            16_384,
            EvalPlan::Crt255x257,
        );
        assert!(capped_crt <= 4096, "expected <= 4096, got {capped_crt}");
    }
}
