//! Architecture-specific inline-assembly kernels for single-stream and paired MD5.
//!
//! Attribution & Licensing:
//! - `md5_pair_x86.inc`, `md5_pair_x86_sse2.inc`, `md5_pair_x86_avx512.inc`,
//!   `md5_pair_aarch64.inc`, and `md5_x86_avx512.inc`: derived from
//!   `animetosho/ParPar` (CC0-1.0 / Public Domain).
//! - Single-stream x86-64 (`compress_1x_blocks_x86`): modified inline-assembly
//!   port derived from OpenSSL `crypto/md5/asm/md5-x86_64.pl` (originally
//!   authored by Marc Bevand and modified in OpenSSL; OpenSSL 3.5.0).
//!   Copyright 2005-2025 The OpenSSL Project Authors. All Rights Reserved.
//! - Single-stream AArch64 (`compress_1x_blocks_aarch64`): modified
//!   inline-assembly port derived from OpenSSL `crypto/md5/asm/md5-aarch64.pl`
//!   (OpenSSL 3.5.0).
//!   Copyright 2021-2025 The OpenSSL Project Authors. All Rights Reserved.
//! - Both OpenSSL-derived ports are licensed under the Apache License,
//!   Version 2.0 (see `LICENSES/Apache-2.0.txt` and `THIRD_PARTY_LICENSES.md`).

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
use core::arch::asm;

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
use core::arch::asm;

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
const K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
const VECTOR_CONSTANTS: [u32; 128] = {
    const ORDER: [[usize; 4]; 4] = [[0, 1, 2, 3], [3, 0, 1, 2], [1, 0, 3, 2], [0, 1, 2, 3]];
    let mut table = [0u32; 128];
    let mut group = 0;
    while group < 16 {
        let order = ORDER[group / 4];
        let mut operand = 0;
        while operand < 2 {
            let low = K[group * 4 + order[operand * 2]];
            let high = K[group * 4 + order[operand * 2 + 1]];
            let at = group * 8 + operand * 4;
            table[at] = low;
            table[at + 1] = high;
            table[at + 2] = low;
            table[at + 3] = high;
            operand += 1;
        }
        group += 1;
    }
    table
};

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
static AVX512VL_PAIR_CONSTANTS: [u32; 128] = VECTOR_CONSTANTS;

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[repr(C, align(16))]
struct Aligned16([u32; 128]);

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
static SSE2_PAIR_CONSTANTS: Aligned16 = Aligned16(VECTOR_CONSTANTS);

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
static AVX512VL_SINGLE_CONSTANTS: [u32; 64] = {
    const fn word(round: usize, step: usize) -> usize {
        match round {
            0 => step,
            1 => (1 + 5 * step) % 16,
            2 => (5 + 3 * step) % 16,
            _ => (7 * step) % 16,
        }
    }
    let mut by_word = [[0u32; 16]; 4];
    let mut round = 0;
    while round < 4 {
        let mut step = 0;
        while step < 16 {
            by_word[round][word(round, step)] = K[round * 16 + step];
            step += 1;
        }
        round += 1;
    }
    let mut table = [0u32; 64];
    let mut at = 0;
    while at < 64 {
        let (round, w) = (at / 16, at % 16);
        table[at] = if round == 0 {
            by_word[0][w]
        } else {
            by_word[round][w].wrapping_sub(by_word[round - 1][w])
        };
        at += 1;
    }
    table
};

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline]
pub(crate) fn avx512vl_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// AMD families 19h and 1Ah execute `vprord` with 2-cycle latency, making the
/// 128-bit AVX-512VL scalar/pair rotate chains slower than integer GPR chains.
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
fn vector_rotate_is_slow() -> bool {
    let vendor = core::arch::x86_64::__cpuid(0);
    if (vendor.ebx, vendor.edx, vendor.ecx) != (0x6874_7541, 0x6974_6e65, 0x444d_4163) {
        return false;
    }
    let signature = core::arch::x86_64::__cpuid(1).eax;
    let family = ((signature >> 8) & 0xf) + ((signature >> 20) & 0xff);
    matches!(family, 0x19 | 0x1a)
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[derive(Clone, Copy)]
enum PairKernelX86 {
    Avx512Vl,
    Bmi1,
    Sse2,
    Baseline,
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline]
fn select_pair_kernel_x86() -> PairKernelX86 {
    static SELECTED: std::sync::OnceLock<PairKernelX86> = std::sync::OnceLock::new();
    *SELECTED.get_or_init(|| {
        if avx512vl_supported() && !vector_rotate_is_slow() {
            PairKernelX86::Avx512Vl
        } else if std::arch::is_x86_feature_detected!("bmi1") {
            PairKernelX86::Bmi1
        } else if !std::arch::is_x86_feature_detected!("avx") {
            PairKernelX86::Sse2
        } else {
            PairKernelX86::Baseline
        }
    })
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline]
pub(crate) fn avx512vl_rot1_selected() -> bool {
    matches!(select_pair_kernel_x86(), PairKernelX86::Avx512Vl)
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[target_feature(enable = "avx2,avx512f,avx512vl")]
#[inline(never)]
pub(super) unsafe fn compress_1x_blocks_avx512vl(state: &mut [u32; 4], blocks: &[[u8; 64]]) {
    use core::arch::x86_64::{__m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_cvtsi32_si128};
    let mut s: [__m128i; 4] = state.map(|word| _mm_cvtsi32_si128(word as i32));
    for block in blocks {
        let (a, b, c, d): (__m128i, __m128i, __m128i, __m128i);
        asm!(
            include_str!("md5_x86_avx512.inc"),
            out("xmm0") a,
            out("xmm1") b,
            out("xmm2") c,
            out("xmm3") d,
            out("xmm4") _,
            out("xmm5") _,
            out("xmm6") _,
            out("xmm7") _,
            out("xmm8") _,
            out("xmm9") _,
            in("xmm10") s[0],
            in("xmm11") s[1],
            in("xmm12") s[2],
            in("xmm13") s[3],
            x = in(reg) block.as_ptr(),
            k = in(reg) AVX512VL_SINGLE_CONSTANTS.as_ptr(),
            options(att_syntax, nostack, readonly, preserves_flags),
        );
        s = [
            _mm_add_epi32(a, s[0]),
            _mm_add_epi32(b, s[1]),
            _mm_add_epi32(c, s[2]),
            _mm_add_epi32(d, s[3]),
        ];
    }
    *state = s.map(|v| _mm_cvtsi128_si32(v) as u32);
}

/// # Safety
/// `blocks` must be non-empty and its block count must fit comfortably within 32 bits.
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline]
pub(super) unsafe fn compress_1x_blocks_x86(state: &mut [u32; 4], blocks: &[[u8; 64]]) {
    for chunk in blocks.chunks(1 << 20) {
        let nblocks = chunk.len();
        if nblocks > 0 {
            let [mut a, mut b, mut c, mut d] = *state;
            let data = chunk.as_ptr().cast::<u8>();
            let end = data.add(nblocks * 64);
            asm!(
                "2:",
                "mov %eax, %r8d",
                "mov %r13d, %r9d",
                "mov %ecx, %r14d",
                "mov %edx, %r15d",
                "mov 0*4(%rsi), %r10d",
                "mov %edx, %r11d",
                "xor %ecx, %r11d",
                "lea 0xd76aa478(%eax,%r10d), %eax",
                "and %r13d, %r11d",
                "xor %edx, %r11d",
                "mov 1*4(%rsi), %r10d",
                "add %r11d, %eax",
                "rol $7, %eax",
                "mov %ecx, %r11d",
                "add %r13d, %eax",
                "xor %r13d, %r11d",
                "lea 0xe8c7b756(%edx,%r10d), %edx",
                "and %eax, %r11d",
                "xor %ecx, %r11d",
                "mov 2*4(%rsi), %r10d",
                "add %r11d, %edx",
                "rol $12, %edx",
                "mov %r13d, %r11d",
                "add %eax, %edx",
                "xor %eax, %r11d",
                "lea 0x242070db(%ecx,%r10d), %ecx",
                "and %edx, %r11d",
                "xor %r13d, %r11d",
                "mov 3*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "rol $17, %ecx",
                "mov %eax, %r11d",
                "add %edx, %ecx",
                "xor %edx, %r11d",
                "lea 0xc1bdceee(%r13d,%r10d), %r13d",
                "and %ecx, %r11d",
                "xor %eax, %r11d",
                "mov 4*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "rol $22, %r13d",
                "mov %edx, %r11d",
                "add %ecx, %r13d",
                "xor %ecx, %r11d",
                "lea 0xf57c0faf(%eax,%r10d), %eax",
                "and %r13d, %r11d",
                "xor %edx, %r11d",
                "mov 5*4(%rsi), %r10d",
                "add %r11d, %eax",
                "rol $7, %eax",
                "mov %ecx, %r11d",
                "add %r13d, %eax",
                "xor %r13d, %r11d",
                "lea 0x4787c62a(%edx,%r10d), %edx",
                "and %eax, %r11d",
                "xor %ecx, %r11d",
                "mov 6*4(%rsi), %r10d",
                "add %r11d, %edx",
                "rol $12, %edx",
                "mov %r13d, %r11d",
                "add %eax, %edx",
                "xor %eax, %r11d",
                "lea 0xa8304613(%ecx,%r10d), %ecx",
                "and %edx, %r11d",
                "xor %r13d, %r11d",
                "mov 7*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "rol $17, %ecx",
                "mov %eax, %r11d",
                "add %edx, %ecx",
                "xor %edx, %r11d",
                "lea 0xfd469501(%r13d,%r10d), %r13d",
                "and %ecx, %r11d",
                "xor %eax, %r11d",
                "mov 8*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "rol $22, %r13d",
                "mov %edx, %r11d",
                "add %ecx, %r13d",
                "xor %ecx, %r11d",
                "lea 0x698098d8(%eax,%r10d), %eax",
                "and %r13d, %r11d",
                "xor %edx, %r11d",
                "mov 9*4(%rsi), %r10d",
                "add %r11d, %eax",
                "rol $7, %eax",
                "mov %ecx, %r11d",
                "add %r13d, %eax",
                "xor %r13d, %r11d",
                "lea 0x8b44f7af(%edx,%r10d), %edx",
                "and %eax, %r11d",
                "xor %ecx, %r11d",
                "mov 10*4(%rsi), %r10d",
                "add %r11d, %edx",
                "rol $12, %edx",
                "mov %r13d, %r11d",
                "add %eax, %edx",
                "xor %eax, %r11d",
                "lea 0xffff5bb1(%ecx,%r10d), %ecx",
                "and %edx, %r11d",
                "xor %r13d, %r11d",
                "mov 11*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "rol $17, %ecx",
                "mov %eax, %r11d",
                "add %edx, %ecx",
                "xor %edx, %r11d",
                "lea 0x895cd7be(%r13d,%r10d), %r13d",
                "and %ecx, %r11d",
                "xor %eax, %r11d",
                "mov 12*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "rol $22, %r13d",
                "mov %edx, %r11d",
                "add %ecx, %r13d",
                "xor %ecx, %r11d",
                "lea 0x6b901122(%eax,%r10d), %eax",
                "and %r13d, %r11d",
                "xor %edx, %r11d",
                "mov 13*4(%rsi), %r10d",
                "add %r11d, %eax",
                "rol $7, %eax",
                "mov %ecx, %r11d",
                "add %r13d, %eax",
                "xor %r13d, %r11d",
                "lea 0xfd987193(%edx,%r10d), %edx",
                "and %eax, %r11d",
                "xor %ecx, %r11d",
                "mov 14*4(%rsi), %r10d",
                "add %r11d, %edx",
                "rol $12, %edx",
                "mov %r13d, %r11d",
                "add %eax, %edx",
                "xor %eax, %r11d",
                "lea 0xa679438e(%ecx,%r10d), %ecx",
                "and %edx, %r11d",
                "xor %r13d, %r11d",
                "mov 15*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "rol $17, %ecx",
                "mov %eax, %r11d",
                "add %edx, %ecx",
                "xor %edx, %r11d",
                "lea 0x49b40821(%r13d,%r10d), %r13d",
                "and %ecx, %r11d",
                "xor %eax, %r11d",
                "mov 0*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "rol $22, %r13d",
                "mov %edx, %r11d",
                "add %ecx, %r13d",
                "mov 1*4(%rsi), %r10d",
                "mov %edx, %r11d",
                "mov %edx, %r12d",
                "not %r11d",
                "lea 0xf61e2562(%eax,%r10d), %eax",
                "and %r13d, %r12d",
                "and %ecx, %r11d",
                "mov 6*4(%rsi), %r10d",
                "add %r11d, %eax",
                "mov %ecx, %r11d",
                "add %r12d, %eax",
                "mov %ecx, %r12d",
                "rol $5, %eax",
                "add %r13d, %eax",
                "not %r11d",
                "lea 0xc040b340(%edx,%r10d), %edx",
                "and %eax, %r12d",
                "and %r13d, %r11d",
                "mov 11*4(%rsi), %r10d",
                "add %r11d, %edx",
                "mov %r13d, %r11d",
                "add %r12d, %edx",
                "mov %r13d, %r12d",
                "rol $9, %edx",
                "add %eax, %edx",
                "not %r11d",
                "lea 0x265e5a51(%ecx,%r10d), %ecx",
                "and %edx, %r12d",
                "and %eax, %r11d",
                "mov 0*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "mov %eax, %r11d",
                "add %r12d, %ecx",
                "mov %eax, %r12d",
                "rol $14, %ecx",
                "add %edx, %ecx",
                "not %r11d",
                "lea 0xe9b6c7aa(%r13d,%r10d), %r13d",
                "and %ecx, %r12d",
                "and %edx, %r11d",
                "mov 5*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "mov %edx, %r11d",
                "add %r12d, %r13d",
                "mov %edx, %r12d",
                "rol $20, %r13d",
                "add %ecx, %r13d",
                "not %r11d",
                "lea 0xd62f105d(%eax,%r10d), %eax",
                "and %r13d, %r12d",
                "and %ecx, %r11d",
                "mov 10*4(%rsi), %r10d",
                "add %r11d, %eax",
                "mov %ecx, %r11d",
                "add %r12d, %eax",
                "mov %ecx, %r12d",
                "rol $5, %eax",
                "add %r13d, %eax",
                "not %r11d",
                "lea 0x2441453(%edx,%r10d), %edx",
                "and %eax, %r12d",
                "and %r13d, %r11d",
                "mov 15*4(%rsi), %r10d",
                "add %r11d, %edx",
                "mov %r13d, %r11d",
                "add %r12d, %edx",
                "mov %r13d, %r12d",
                "rol $9, %edx",
                "add %eax, %edx",
                "not %r11d",
                "lea 0xd8a1e681(%ecx,%r10d), %ecx",
                "and %edx, %r12d",
                "and %eax, %r11d",
                "mov 4*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "mov %eax, %r11d",
                "add %r12d, %ecx",
                "mov %eax, %r12d",
                "rol $14, %ecx",
                "add %edx, %ecx",
                "not %r11d",
                "lea 0xe7d3fbc8(%r13d,%r10d), %r13d",
                "and %ecx, %r12d",
                "and %edx, %r11d",
                "mov 9*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "mov %edx, %r11d",
                "add %r12d, %r13d",
                "mov %edx, %r12d",
                "rol $20, %r13d",
                "add %ecx, %r13d",
                "not %r11d",
                "lea 0x21e1cde6(%eax,%r10d), %eax",
                "and %r13d, %r12d",
                "and %ecx, %r11d",
                "mov 14*4(%rsi), %r10d",
                "add %r11d, %eax",
                "mov %ecx, %r11d",
                "add %r12d, %eax",
                "mov %ecx, %r12d",
                "rol $5, %eax",
                "add %r13d, %eax",
                "not %r11d",
                "lea 0xc33707d6(%edx,%r10d), %edx",
                "and %eax, %r12d",
                "and %r13d, %r11d",
                "mov 3*4(%rsi), %r10d",
                "add %r11d, %edx",
                "mov %r13d, %r11d",
                "add %r12d, %edx",
                "mov %r13d, %r12d",
                "rol $9, %edx",
                "add %eax, %edx",
                "not %r11d",
                "lea 0xf4d50d87(%ecx,%r10d), %ecx",
                "and %edx, %r12d",
                "and %eax, %r11d",
                "mov 8*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "mov %eax, %r11d",
                "add %r12d, %ecx",
                "mov %eax, %r12d",
                "rol $14, %ecx",
                "add %edx, %ecx",
                "not %r11d",
                "lea 0x455a14ed(%r13d,%r10d), %r13d",
                "and %ecx, %r12d",
                "and %edx, %r11d",
                "mov 13*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "mov %edx, %r11d",
                "add %r12d, %r13d",
                "mov %edx, %r12d",
                "rol $20, %r13d",
                "add %ecx, %r13d",
                "not %r11d",
                "lea 0xa9e3e905(%eax,%r10d), %eax",
                "and %r13d, %r12d",
                "and %ecx, %r11d",
                "mov 2*4(%rsi), %r10d",
                "add %r11d, %eax",
                "mov %ecx, %r11d",
                "add %r12d, %eax",
                "mov %ecx, %r12d",
                "rol $5, %eax",
                "add %r13d, %eax",
                "not %r11d",
                "lea 0xfcefa3f8(%edx,%r10d), %edx",
                "and %eax, %r12d",
                "and %r13d, %r11d",
                "mov 7*4(%rsi), %r10d",
                "add %r11d, %edx",
                "mov %r13d, %r11d",
                "add %r12d, %edx",
                "mov %r13d, %r12d",
                "rol $9, %edx",
                "add %eax, %edx",
                "not %r11d",
                "lea 0x676f02d9(%ecx,%r10d), %ecx",
                "and %edx, %r12d",
                "and %eax, %r11d",
                "mov 12*4(%rsi), %r10d",
                "add %r11d, %ecx",
                "mov %eax, %r11d",
                "add %r12d, %ecx",
                "mov %eax, %r12d",
                "rol $14, %ecx",
                "add %edx, %ecx",
                "not %r11d",
                "lea 0x8d2a4c8a(%r13d,%r10d), %r13d",
                "and %ecx, %r12d",
                "and %edx, %r11d",
                "mov 0*4(%rsi), %r10d",
                "add %r11d, %r13d",
                "mov %edx, %r11d",
                "add %r12d, %r13d",
                "mov %edx, %r12d",
                "rol $20, %r13d",
                "add %ecx, %r13d",
                "mov 5*4(%rsi), %r10d",
                "mov %ecx, %r11d",
                "lea 0xfffa3942(%eax,%r10d), %eax",
                "mov 8*4(%rsi), %r10d",
                "xor %edx, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %eax",
                "rol $4, %eax",
                "mov %r13d, %r11d",
                "add %r13d, %eax",
                "lea 0x8771f681(%edx,%r10d), %edx",
                "mov 11*4(%rsi), %r10d",
                "xor %ecx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %edx",
                "rol $11, %edx",
                "mov %eax, %r11d",
                "add %eax, %edx",
                "lea 0x6d9d6122(%ecx,%r10d), %ecx",
                "mov 14*4(%rsi), %r10d",
                "xor %r13d, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %ecx",
                "rol $16, %ecx",
                "mov %edx, %r11d",
                "add %edx, %ecx",
                "lea 0xfde5380c(%r13d,%r10d), %r13d",
                "mov 1*4(%rsi), %r10d",
                "xor %eax, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %r13d",
                "rol $23, %r13d",
                "mov %ecx, %r11d",
                "add %ecx, %r13d",
                "lea 0xa4beea44(%eax,%r10d), %eax",
                "mov 4*4(%rsi), %r10d",
                "xor %edx, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %eax",
                "rol $4, %eax",
                "mov %r13d, %r11d",
                "add %r13d, %eax",
                "lea 0x4bdecfa9(%edx,%r10d), %edx",
                "mov 7*4(%rsi), %r10d",
                "xor %ecx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %edx",
                "rol $11, %edx",
                "mov %eax, %r11d",
                "add %eax, %edx",
                "lea 0xf6bb4b60(%ecx,%r10d), %ecx",
                "mov 10*4(%rsi), %r10d",
                "xor %r13d, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %ecx",
                "rol $16, %ecx",
                "mov %edx, %r11d",
                "add %edx, %ecx",
                "lea 0xbebfbc70(%r13d,%r10d), %r13d",
                "mov 13*4(%rsi), %r10d",
                "xor %eax, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %r13d",
                "rol $23, %r13d",
                "mov %ecx, %r11d",
                "add %ecx, %r13d",
                "lea 0x289b7ec6(%eax,%r10d), %eax",
                "mov 0*4(%rsi), %r10d",
                "xor %edx, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %eax",
                "rol $4, %eax",
                "mov %r13d, %r11d",
                "add %r13d, %eax",
                "lea 0xeaa127fa(%edx,%r10d), %edx",
                "mov 3*4(%rsi), %r10d",
                "xor %ecx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %edx",
                "rol $11, %edx",
                "mov %eax, %r11d",
                "add %eax, %edx",
                "lea 0xd4ef3085(%ecx,%r10d), %ecx",
                "mov 6*4(%rsi), %r10d",
                "xor %r13d, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %ecx",
                "rol $16, %ecx",
                "mov %edx, %r11d",
                "add %edx, %ecx",
                "lea 0x4881d05(%r13d,%r10d), %r13d",
                "mov 9*4(%rsi), %r10d",
                "xor %eax, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %r13d",
                "rol $23, %r13d",
                "mov %ecx, %r11d",
                "add %ecx, %r13d",
                "lea 0xd9d4d039(%eax,%r10d), %eax",
                "mov 12*4(%rsi), %r10d",
                "xor %edx, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %eax",
                "rol $4, %eax",
                "mov %r13d, %r11d",
                "add %r13d, %eax",
                "lea 0xe6db99e5(%edx,%r10d), %edx",
                "mov 15*4(%rsi), %r10d",
                "xor %ecx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %edx",
                "rol $11, %edx",
                "mov %eax, %r11d",
                "add %eax, %edx",
                "lea 0x1fa27cf8(%ecx,%r10d), %ecx",
                "mov 2*4(%rsi), %r10d",
                "xor %r13d, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %ecx",
                "rol $16, %ecx",
                "mov %edx, %r11d",
                "add %edx, %ecx",
                "lea 0xc4ac5665(%r13d,%r10d), %r13d",
                "mov 0*4(%rsi), %r10d",
                "xor %eax, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %r13d",
                "rol $23, %r13d",
                "mov %ecx, %r11d",
                "add %ecx, %r13d",
                "mov 0*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "xor %edx, %r11d",
                "lea 0xf4292244(%eax,%r10d), %eax",
                "or %r13d, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %eax",
                "mov 7*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $6, %eax",
                "xor %ecx, %r11d",
                "add %r13d, %eax",
                "lea 0x432aff97(%edx,%r10d), %edx",
                "or %eax, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %edx",
                "mov 14*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $10, %edx",
                "xor %r13d, %r11d",
                "add %eax, %edx",
                "lea 0xab9423a7(%ecx,%r10d), %ecx",
                "or %edx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %ecx",
                "mov 5*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $15, %ecx",
                "xor %eax, %r11d",
                "add %edx, %ecx",
                "lea 0xfc93a039(%r13d,%r10d), %r13d",
                "or %ecx, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %r13d",
                "mov 12*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $21, %r13d",
                "xor %edx, %r11d",
                "add %ecx, %r13d",
                "lea 0x655b59c3(%eax,%r10d), %eax",
                "or %r13d, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %eax",
                "mov 3*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $6, %eax",
                "xor %ecx, %r11d",
                "add %r13d, %eax",
                "lea 0x8f0ccc92(%edx,%r10d), %edx",
                "or %eax, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %edx",
                "mov 10*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $10, %edx",
                "xor %r13d, %r11d",
                "add %eax, %edx",
                "lea 0xffeff47d(%ecx,%r10d), %ecx",
                "or %edx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %ecx",
                "mov 1*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $15, %ecx",
                "xor %eax, %r11d",
                "add %edx, %ecx",
                "lea 0x85845dd1(%r13d,%r10d), %r13d",
                "or %ecx, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %r13d",
                "mov 8*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $21, %r13d",
                "xor %edx, %r11d",
                "add %ecx, %r13d",
                "lea 0x6fa87e4f(%eax,%r10d), %eax",
                "or %r13d, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %eax",
                "mov 15*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $6, %eax",
                "xor %ecx, %r11d",
                "add %r13d, %eax",
                "lea 0xfe2ce6e0(%edx,%r10d), %edx",
                "or %eax, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %edx",
                "mov 6*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $10, %edx",
                "xor %r13d, %r11d",
                "add %eax, %edx",
                "lea 0xa3014314(%ecx,%r10d), %ecx",
                "or %edx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %ecx",
                "mov 13*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $15, %ecx",
                "xor %eax, %r11d",
                "add %edx, %ecx",
                "lea 0x4e0811a1(%r13d,%r10d), %r13d",
                "or %ecx, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %r13d",
                "mov 4*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $21, %r13d",
                "xor %edx, %r11d",
                "add %ecx, %r13d",
                "lea 0xf7537e82(%eax,%r10d), %eax",
                "or %r13d, %r11d",
                "xor %ecx, %r11d",
                "add %r11d, %eax",
                "mov 11*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $6, %eax",
                "xor %ecx, %r11d",
                "add %r13d, %eax",
                "lea 0xbd3af235(%edx,%r10d), %edx",
                "or %eax, %r11d",
                "xor %r13d, %r11d",
                "add %r11d, %edx",
                "mov 2*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $10, %edx",
                "xor %r13d, %r11d",
                "add %eax, %edx",
                "lea 0x2ad7d2bb(%ecx,%r10d), %ecx",
                "or %edx, %r11d",
                "xor %eax, %r11d",
                "add %r11d, %ecx",
                "mov 9*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $15, %ecx",
                "xor %eax, %r11d",
                "add %edx, %ecx",
                "lea 0xeb86d391(%r13d,%r10d), %r13d",
                "or %ecx, %r11d",
                "xor %edx, %r11d",
                "add %r11d, %r13d",
                "mov 0*4(%rsi), %r10d",
                "mov $0xffffffff, %r11d",
                "rol $21, %r13d",
                "xor %edx, %r11d",
                "add %ecx, %r13d",
                "add %r8d, %eax",
                "add %r9d, %r13d",
                "add %r14d, %ecx",
                "add %r15d, %edx",
                "add $64, %rsi",
                "cmp %rdi, %rsi",
                "jb 2b",
                inout("eax") a,
                inout("r13d") b,
                inout("ecx") c,
                inout("edx") d,
                inout("rsi") data => _,
                in("rdi") end,
                out("r8") _,
                out("r9") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r14") _,
                out("r15") _,
                options(att_syntax, nostack, readonly),
            );
            *state = [a, b, c, d];
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline]
pub(super) unsafe fn compress_1x_blocks_aarch64(state: &mut [u32; 4], blocks: &[[u8; 64]]) {
    for chunk in blocks.chunks(1 << 20) {
        let nblocks = chunk.len();
        if nblocks > 0 {
            let data = chunk.as_ptr().cast::<u8>();
            asm!(
                "ldp w10, w11, [x0, #0]",
                "ldp w12, w13, [x0, #8]",
                "2:",
                "eor x17, x12, x13",
                "and x16, x17, x11",
                "ldp x15, x3, [x1]",
                "eor x14, x16, x13",
                "movz x9, #0xa478",
                "movk x9, #0xd76a, lsl #16",
                "add w8, w10, w15",
                "add w7, w8, w9",
                "add w6, w7, w14",
                "ror w6, w6, #25",
                "eor x5, x11, x12",
                "add w4, w11, w6",
                "and x8, x5, x4",
                "eor x17, x8, x12",
                "movz x16, #0xb756",
                "movk x16, #0xe8c7, lsl #16",
                "lsr x20, x15, #32",
                "add w9, w13, w20",
                "add w7, w9, w16",
                "add w14, w7, w17",
                "ror w14, w14, #20",
                "eor x6, x4, x11",
                "add w5, w4, w14",
                "and x8, x6, x5",
                "eor x9, x8, x11",
                "movz x16, #0x70db",
                "movk x16, #0x2420, lsl #16",
                "add w7, w12, w3",
                "add w17, w7, w16",
                "add w14, w17, w9",
                "ror w14, w14, #15",
                "eor x6, x5, x4",
                "add w8, w5, w14",
                "and x7, x6, x8",
                "eor x16, x7, x4",
                "movz x9, #0xceee",
                "movk x9, #0xc1bd, lsl #16",
                "lsr x21, x3, #32",
                "add w14, w11, w21",
                "add w6, w14, w9",
                "add w7, w6, w16",
                "ror w7, w7, #10",
                "eor x17, x8, x5",
                "add w9, w8, w7",
                "ldp x14, x7, [x1, #16]",
                "and x16, x17, x9",
                "eor x6, x16, x5",
                "movz x16, #0xfaf",
                "movk x16, #0xf57c, lsl #16",
                "add w17, w4, w14",
                "add w16, w17, w16",
                "add w4, w16, w6",
                "ror w4, w4, #25",
                "eor x16, x9, x8",
                "add w17, w9, w4",
                "and x16, x16, x17",
                "eor x6, x16, x8",
                "movz x4, #0xc62a",
                "movk x4, #0x4787, lsl #16",
                "lsr x22, x14, #32",
                "add w16, w5, w22",
                "add w16, w16, w4",
                "add w5, w16, w6",
                "ror w5, w5, #20",
                "eor x4, x17, x9",
                "add w30, w17, w5",
                "and x6, x4, x30",
                "eor x5, x6, x9",
                "movz x4, #0x4613",
                "movk x4, #0xa830, lsl #16",
                "add w6, w8, w7",
                "add w8, w6, w4",
                "add w4, w8, w5",
                "ror w4, w4, #15",
                "eor x6, x30, x17",
                "add w8, w30, w4",
                "and x5, x6, x8",
                "eor x4, x5, x17",
                "movz x6, #0x9501",
                "movk x6, #0xfd46, lsl #16",
                "lsr x23, x7, #32",
                "add w9, w9, w23",
                "add w5, w9, w6",
                "add w9, w5, w4",
                "ror w9, w9, #10",
                "eor x6, x8, x30",
                "add w4, w8, w9",
                "ldp x5, x16, [x1, #32]",
                "and x9, x6, x4",
                "eor x6, x9, x30",
                "movz x9, #0x98d8",
                "movk x9, #0x6980, lsl #16",
                "add w17, w17, w5",
                "add w9, w17, w9",
                "add w17, w9, w6",
                "ror w17, w17, #25",
                "eor x9, x4, x8",
                "add w6, w4, w17",
                "and x17, x9, x6",
                "eor x9, x17, x8",
                "movz x17, #0xf7af",
                "movk x17, #0x8b44, lsl #16",
                "lsr x24, x5, #32",
                "add w30, w30, w24",
                "add w17, w30, w17",
                "add w30, w17, w9",
                "ror w30, w30, #20",
                "eor x9, x6, x4",
                "add w17, w6, w30",
                "and x9, x9, x17",
                "eor x9, x9, x4",
                "movz x11, #0x5bb1",
                "movk x11, #0xffff, lsl #16",
                "add w8, w8, w16",
                "add w8, w8, w11",
                "add w8, w8, w9",
                "ror w8, w8, #15",
                "eor x9, x17, x6",
                "add w8, w17, w8",
                "and x9, x9, x8",
                "eor x9, x9, x6",
                "movz x11, #0xd7be",
                "movk x11, #0x895c, lsl #16",
                "lsr x25, x16, #32",
                "add w4, w4, w25",
                "add w4, w4, w11",
                "add w9, w4, w9",
                "ror w9, w9, #10",
                "eor x4, x8, x17",
                "add w9, w8, w9",
                "ldp x11, x12, [x1, #48]",
                "and x4, x4, x9",
                "eor x4, x4, x17",
                "movz x30, #0x1122",
                "movk x30, #0x6b90, lsl #16",
                "add w6, w6, w11",
                "add w6, w6, w30",
                "add w4, w6, w4",
                "ror w4, w4, #25",
                "eor x6, x9, x8",
                "add w4, w9, w4",
                "and x6, x6, x4",
                "eor x6, x6, x8",
                "movz x30, #0x7193",
                "movk x30, #0xfd98, lsl #16",
                "lsr x26, x11, #32",
                "add w17, w17, w26",
                "add w17, w17, w30",
                "add w17, w17, w6",
                "ror w17, w17, #20",
                "eor x6, x4, x9",
                "add w17, w4, w17",
                "and x6, x6, x17",
                "eor x6, x6, x9",
                "movz x13, #0x438e",
                "movk x13, #0xa679, lsl #16",
                "add w8, w8, w12",
                "add w8, w8, w13",
                "add w8, w8, w6",
                "ror w8, w8, #15",
                "eor x6, x17, x4",
                "add w8, w17, w8",
                "and x6, x6, x8",
                "eor x6, x6, x4",
                "movz x13, #0x821",
                "movk x13, #0x49b4, lsl #16",
                "lsr x27, x12, #32",
                "add w9, w9, w27",
                "add w9, w9, w13",
                "add w9, w9, w6",
                "ror w9, w9, #10",
                "bic x6, x8, x17",
                "add w9, w8, w9",
                "movz x13, #0x2562",
                "movk x13, #0xf61e, lsl #16",
                "add w4, w4, w20",
                "add w4, w4, w13",
                "and x13, x9, x17",
                "add w4, w4, w6",
                "add w4, w4, w13",
                "ror w4, w4, #27",
                "bic x6, x9, x8",
                "add w4, w9, w4",
                "movz x13, #0xb340",
                "movk x13, #0xc040, lsl #16",
                "add w17, w17, w7",
                "add w17, w17, w13",
                "and x13, x4, x8",
                "add w17, w17, w6",
                "add w17, w17, w13",
                "ror w17, w17, #23",
                "bic x6, x4, x9",
                "add w17, w4, w17",
                "movz x13, #0x5a51",
                "movk x13, #0x265e, lsl #16",
                "add w8, w8, w25",
                "add w8, w8, w13",
                "and x13, x17, x9",
                "add w8, w8, w6",
                "add w8, w8, w13",
                "ror w8, w8, #18",
                "bic x6, x17, x4",
                "add w8, w17, w8",
                "movz x13, #0xc7aa",
                "movk x13, #0xe9b6, lsl #16",
                "add w9, w9, w15",
                "add w9, w9, w13",
                "and x13, x8, x4",
                "add w9, w9, w6",
                "add w9, w9, w13",
                "ror w9, w9, #12",
                "bic x6, x8, x17",
                "add w9, w8, w9",
                "movz x13, #0x105d",
                "movk x13, #0xd62f, lsl #16",
                "add w4, w4, w22",
                "add w4, w4, w13",
                "and x13, x9, x17",
                "add w4, w4, w6",
                "add w4, w4, w13",
                "ror w4, w4, #27",
                "bic x6, x9, x8",
                "add w4, w9, w4",
                "movz x13, #0x1453",
                "movk x13, #0x244, lsl #16",
                "add w17, w17, w16",
                "add w17, w17, w13",
                "and x13, x4, x8",
                "add w17, w17, w6",
                "add w17, w17, w13",
                "ror w17, w17, #23",
                "bic x6, x4, x9",
                "add w17, w4, w17",
                "movz x13, #0xe681",
                "movk x13, #0xd8a1, lsl #16",
                "add w8, w8, w27",
                "add w8, w8, w13",
                "and x13, x17, x9",
                "add w8, w8, w6",
                "add w8, w8, w13",
                "ror w8, w8, #18",
                "bic x6, x17, x4",
                "add w8, w17, w8",
                "movz x13, #0xfbc8",
                "movk x13, #0xe7d3, lsl #16",
                "add w9, w9, w14",
                "add w9, w9, w13",
                "and x13, x8, x4",
                "add w9, w9, w6",
                "add w9, w9, w13",
                "ror w9, w9, #12",
                "bic x6, x8, x17",
                "add w9, w8, w9",
                "movz x13, #0xcde6",
                "movk x13, #0x21e1, lsl #16",
                "add w4, w4, w24",
                "add w4, w4, w13",
                "and x13, x9, x17",
                "add w4, w4, w6",
                "add w4, w4, w13",
                "ror w4, w4, #27",
                "bic x6, x9, x8",
                "add w4, w9, w4",
                "movz x13, #0x7d6",
                "movk x13, #0xc337, lsl #16",
                "add w17, w17, w12",
                "add w17, w17, w13",
                "and x13, x4, x8",
                "add w17, w17, w6",
                "add w17, w17, w13",
                "ror w17, w17, #23",
                "bic x6, x4, x9",
                "add w17, w4, w17",
                "movz x13, #0xd87",
                "movk x13, #0xf4d5, lsl #16",
                "add w8, w8, w21",
                "add w8, w8, w13",
                "and x13, x17, x9",
                "add w8, w8, w6",
                "add w8, w8, w13",
                "ror w8, w8, #18",
                "bic x6, x17, x4",
                "add w8, w17, w8",
                "movz x13, #0x14ed",
                "movk x13, #0x455a, lsl #16",
                "add w9, w9, w5",
                "add w9, w9, w13",
                "and x13, x8, x4",
                "add w9, w9, w6",
                "add w9, w9, w13",
                "ror w9, w9, #12",
                "bic x6, x8, x17",
                "add w9, w8, w9",
                "movz x13, #0xe905",
                "movk x13, #0xa9e3, lsl #16",
                "add w4, w4, w26",
                "add w4, w4, w13",
                "and x13, x9, x17",
                "add w4, w4, w6",
                "add w4, w4, w13",
                "ror w4, w4, #27",
                "bic x6, x9, x8",
                "add w4, w9, w4",
                "movz x13, #0xa3f8",
                "movk x13, #0xfcef, lsl #16",
                "add w17, w17, w3",
                "add w17, w17, w13",
                "and x13, x4, x8",
                "add w17, w17, w6",
                "add w17, w17, w13",
                "ror w17, w17, #23",
                "bic x6, x4, x9",
                "add w17, w4, w17",
                "movz x13, #0x2d9",
                "movk x13, #0x676f, lsl #16",
                "add w8, w8, w23",
                "add w8, w8, w13",
                "and x13, x17, x9",
                "add w8, w8, w6",
                "add w8, w8, w13",
                "ror w8, w8, #18",
                "bic x6, x17, x4",
                "add w8, w17, w8",
                "movz x13, #0x4c8a",
                "movk x13, #0x8d2a, lsl #16",
                "add w9, w9, w11",
                "add w9, w9, w13",
                "and x13, x8, x4",
                "add w9, w9, w6",
                "add w9, w9, w13",
                "eor x6, x8, x17",
                "ror w9, w9, #12",
                "movz x10, #0x3942",
                "add w9, w8, w9",
                "movk x10, #0xfffa, lsl #16",
                "add w4, w4, w22",
                "eor x6, x6, x9",
                "add w4, w4, w10",
                "add w4, w4, w6",
                "ror w4, w4, #28",
                "eor x6, x9, x8",
                "movz x10, #0xf681",
                "add w4, w9, w4",
                "movk x10, #0x8771, lsl #16",
                "add w17, w17, w5",
                "eor x6, x6, x4",
                "add w17, w17, w10",
                "add w17, w17, w6",
                "eor x6, x4, x9",
                "ror w17, w17, #21",
                "movz x13, #0x6122",
                "add w17, w4, w17",
                "movk x13, #0x6d9d, lsl #16",
                "add w8, w8, w25",
                "eor x6, x6, x17",
                "add w8, w8, w13",
                "add w8, w8, w6",
                "ror w8, w8, #16",
                "eor x6, x17, x4",
                "movz x13, #0x380c",
                "add w8, w17, w8",
                "movk x13, #0xfde5, lsl #16",
                "add w9, w9, w12",
                "eor x6, x6, x8",
                "add w9, w9, w13",
                "add w9, w9, w6",
                "eor x6, x8, x17",
                "ror w9, w9, #9",
                "movz x10, #0xea44",
                "add w9, w8, w9",
                "movk x10, #0xa4be, lsl #16",
                "add w4, w4, w20",
                "eor x6, x6, x9",
                "add w4, w4, w10",
                "add w4, w4, w6",
                "ror w4, w4, #28",
                "eor x6, x9, x8",
                "movz x10, #0xcfa9",
                "add w4, w9, w4",
                "movk x10, #0x4bde, lsl #16",
                "add w17, w17, w14",
                "eor x6, x6, x4",
                "add w17, w17, w10",
                "add w17, w17, w6",
                "eor x6, x4, x9",
                "ror w17, w17, #21",
                "movz x13, #0x4b60",
                "add w17, w4, w17",
                "movk x13, #0xf6bb, lsl #16",
                "add w8, w8, w23",
                "eor x6, x6, x17",
                "add w8, w8, w13",
                "add w8, w8, w6",
                "ror w8, w8, #16",
                "eor x6, x17, x4",
                "movz x13, #0xbc70",
                "add w8, w17, w8",
                "movk x13, #0xbebf, lsl #16",
                "add w9, w9, w16",
                "eor x6, x6, x8",
                "add w9, w9, w13",
                "add w9, w9, w6",
                "eor x6, x8, x17",
                "ror w9, w9, #9",
                "movz x10, #0x7ec6",
                "add w9, w8, w9",
                "movk x10, #0x289b, lsl #16",
                "add w4, w4, w26",
                "eor x6, x6, x9",
                "add w4, w4, w10",
                "add w4, w4, w6",
                "ror w4, w4, #28",
                "eor x6, x9, x8",
                "movz x10, #0x27fa",
                "add w4, w9, w4",
                "movk x10, #0xeaa1, lsl #16",
                "add w17, w17, w15",
                "eor x6, x6, x4",
                "add w17, w17, w10",
                "add w17, w17, w6",
                "eor x6, x4, x9",
                "ror w17, w17, #21",
                "movz x13, #0x3085",
                "add w17, w4, w17",
                "movk x13, #0xd4ef, lsl #16",
                "add w8, w8, w21",
                "eor x6, x6, x17",
                "add w8, w8, w13",
                "add w8, w8, w6",
                "ror w8, w8, #16",
                "eor x6, x17, x4",
                "movz x13, #0x1d05",
                "add w8, w17, w8",
                "movk x13, #0x488, lsl #16",
                "add w9, w9, w7",
                "eor x6, x6, x8",
                "add w9, w9, w13",
                "add w9, w9, w6",
                "ror w9, w9, #9",
                "eor x6, x8, x17",
                "movz x10, #0xd039",
                "add w9, w8, w9",
                "movk x10, #0xd9d4, lsl #16",
                "add w4, w4, w24",
                "eor x6, x6, x9",
                "add w4, w4, w10",
                "add w4, w4, w6",
                "ror w4, w4, #28",
                "eor x6, x9, x8",
                "movz x10, #0x99e5",
                "add w4, w9, w4",
                "movk x10, #0xe6db, lsl #16",
                "add w17, w17, w11",
                "eor x6, x6, x4",
                "add w17, w17, w10",
                "add w17, w17, w6",
                "eor x6, x4, x9",
                "ror w17, w17, #21",
                "movz x13, #0x7cf8",
                "add w17, w4, w17",
                "movk x13, #0x1fa2, lsl #16",
                "add w8, w8, w27",
                "eor x6, x6, x17",
                "add w8, w8, w13",
                "add w8, w8, w6",
                "ror w8, w8, #16",
                "eor x6, x17, x4",
                "movz x13, #0x5665",
                "add w8, w17, w8",
                "movk x13, #0xc4ac, lsl #16",
                "add w9, w9, w3",
                "eor x6, x6, x8",
                "add w9, w9, w13",
                "add w9, w9, w6",
                "ror w9, w9, #9",
                "movz x6, #0x2244",
                "movk x6, #0xf429, lsl #16",
                "add w9, w8, w9",
                "add w4, w4, w15",
                "orn x13, x9, x17",
                "add w4, w4, w6",
                "eor x6, x8, x13",
                "add w4, w4, w6",
                "ror w4, w4, #26",
                "movz x6, #0xff97",
                "movk x6, #0x432a, lsl #16",
                "add w4, w9, w4",
                "orn x10, x4, x8",
                "add w17, w17, w23",
                "eor x10, x9, x10",
                "add w17, w17, w6",
                "add w6, w17, w10",
                "ror w6, w6, #22",
                "movz x17, #0x23a7",
                "movk x17, #0xab94, lsl #16",
                "add w6, w4, w6",
                "add w8, w8, w12",
                "orn x10, x6, x9",
                "add w8, w8, w17",
                "eor x17, x4, x10",
                "add w8, w8, w17",
                "ror w8, w8, #17",
                "movz x17, #0xa039",
                "movk x17, #0xfc93, lsl #16",
                "add w8, w6, w8",
                "orn x13, x8, x4",
                "add w9, w9, w22",
                "eor x13, x6, x13",
                "add w9, w9, w17",
                "add w17, w9, w13",
                "ror w17, w17, #11",
                "movz x9, #0x59c3",
                "movk x9, #0x655b, lsl #16",
                "add w17, w8, w17",
                "add w4, w4, w11",
                "orn x13, x17, x6",
                "add w9, w4, w9",
                "eor x4, x8, x13",
                "add w9, w9, w4",
                "ror w9, w9, #26",
                "movz x4, #0xcc92",
                "movk x4, #0x8f0c, lsl #16",
                "add w9, w17, w9",
                "orn x10, x9, x8",
                "add w6, w6, w21",
                "eor x10, x17, x10",
                "add w4, w6, w4",
                "add w6, w4, w10",
                "ror w6, w6, #22",
                "movz x4, #0xf47d",
                "movk x4, #0xffef, lsl #16",
                "add w6, w9, w6",
                "add w8, w8, w16",
                "orn x10, x6, x17",
                "add w8, w8, w4",
                "eor x4, x9, x10",
                "add w8, w8, w4",
                "ror w8, w8, #17",
                "movz x4, #0x5dd1",
                "movk x4, #0x8584, lsl #16",
                "add w8, w6, w8",
                "orn x10, x8, x9",
                "add w15, w17, w20",
                "eor x17, x6, x10",
                "add w15, w15, w4",
                "add w4, w15, w17",
                "ror w4, w4, #11",
                "movz x15, #0x7e4f",
                "movk x15, #0x6fa8, lsl #16",
                "add w17, w8, w4",
                "add w4, w9, w5",
                "orn x9, x17, x6",
                "add w15, w4, w15",
                "eor x4, x8, x9",
                "add w9, w15, w4",
                "ror w9, w9, #26",
                "movz x15, #0xe6e0",
                "movk x15, #0xfe2c, lsl #16",
                "add w4, w17, w9",
                "orn x9, x4, x8",
                "add w6, w6, w27",
                "eor x9, x17, x9",
                "add w15, w6, w15",
                "add w6, w15, w9",
                "ror w6, w6, #22",
                "movz x9, #0x4314",
                "movk x9, #0xa301, lsl #16",
                "add w15, w4, w6",
                "add w6, w8, w7",
                "orn x7, x15, x17",
                "add w8, w6, w9",
                "eor x9, x4, x7",
                "add w6, w8, w9",
                "ror w6, w6, #17",
                "movz x7, #0x11a1",
                "movk x7, #0x4e08, lsl #16",
                "add w8, w15, w6",
                "orn x9, x8, x4",
                "add w6, w17, w26",
                "eor x17, x15, x9",
                "add w9, w6, w7",
                "add w7, w9, w17",
                "ror w7, w7, #11",
                "movz x6, #0x7e82",
                "movk x6, #0xf753, lsl #16",
                "add w9, w8, w7",
                "add w17, w4, w14",
                "orn x7, x9, x15",
                "add w14, w17, w6",
                "eor x4, x8, x7",
                "add w17, w14, w4",
                "ror w17, w17, #26",
                "movz x6, #0xf235",
                "movk x6, #0xbd3a, lsl #16",
                "add w7, w9, w17",
                "orn x14, x7, x8",
                "add w4, w15, w25",
                "eor x17, x9, x14",
                "add w15, w4, w6",
                "add w16, w15, w17",
                "ror w16, w16, #22",
                "movz x14, #0xd2bb",
                "movk x14, #0x2ad7, lsl #16",
                "add w4, w7, w16",
                "add w6, w8, w3",
                "orn x15, x4, x9",
                "add w17, w6, w14",
                "eor x16, x7, x15",
                "add w8, w17, w16",
                "ror w8, w8, #17",
                "movz x3, #0xd391",
                "movk x3, #0xeb86, lsl #16",
                "add w14, w4, w8",
                "orn x6, x14, x7",
                "add w15, w9, w24",
                "eor x17, x4, x6",
                "add w16, w15, w3",
                "add w8, w16, w17",
                "ror w8, w8, #11",
                "ldp w6, w15, [x0]",
                "ldp w5, w9, [x0, #8]",
                "add w3, w14, w8",
                "add w13, w4, w9",
                "add w12, w14, w5",
                "add w10, w7, w6",
                "add w11, w3, w15",
                "stp w12, w13, [x0, #8]",
                "stp w10, w11, [x0]",
                "add x1, x1, #64",
                "subs w2, w2, #1",
                "b.ne 2b",
                inout("x0") state.as_mut_ptr() => _,
                inout("x1") data => _,
                inout("x2") nblocks => _,
                out("x3") _,
                out("x4") _,
                out("x5") _,
                out("x6") _,
                out("x7") _,
                out("x8") _,
                out("x9") _,
                out("x10") _,
                out("x11") _,
                out("x12") _,
                out("x13") _,
                out("x14") _,
                out("x15") _,
                out("x16") _,
                out("x17") _,
                out("x20") _,
                out("x21") _,
                out("x22") _,
                out("x23") _,
                out("x24") _,
                out("x25") _,
                out("x26") _,
                out("x27") _,
                out("x28") _,
                out("x30") _,
                options(nostack),
            );
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline(never)]
pub(super) unsafe fn blocks_pair_x86<const BMI: bool>(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    let [mut a1, mut b1, mut c1, mut d1] = *state0;
    let [mut a2, mut b2, mut c2, mut d2] = *state1;
    for (x, y) in blocks0.iter().zip(blocks1.iter()) {
        let prev = [a1, b1, c1, d1, a2, b2, c2, d2];
        asm!(
            include_str!("md5_pair_x86.inc"),
            a1 = inout(reg) a1,
            b1 = inout(reg) b1,
            c1 = inout(reg) c1,
            d1 = inout(reg) d1,
            a2 = inout(reg) a2,
            b2 = inout(reg) b2,
            c2 = inout(reg) c2,
            d2 = inout(reg) d2,
            tmp1 = out(reg) _,
            tmp2 = out(reg) _,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            bmi1 = const BMI as u8,
            options(att_syntax, nostack, readonly),
        );
        a1 = a1.wrapping_add(prev[0]);
        b1 = b1.wrapping_add(prev[1]);
        c1 = c1.wrapping_add(prev[2]);
        d1 = d1.wrapping_add(prev[3]);
        a2 = a2.wrapping_add(prev[4]);
        b2 = b2.wrapping_add(prev[5]);
        c2 = c2.wrapping_add(prev[6]);
        d2 = d2.wrapping_add(prev[7]);
    }
    *state0 = [a1, b1, c1, d1];
    *state1 = [a2, b2, c2, d2];
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[target_feature(enable = "bmi1")]
#[inline(never)]
pub(super) unsafe fn blocks_pair_bmi1(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    blocks_pair_x86::<true>(state0, blocks0, state1, blocks1);
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[target_feature(enable = "sse2")]
#[inline(never)]
pub(super) unsafe fn blocks_pair_sse2(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_set_epi32, _mm_shuffle_epi32,
    };
    let pair = |one: u32, two: u32| _mm_set_epi32(0, two as i32, 0, one as i32);
    let mut a = pair(state0[0], state1[0]);
    let mut b = pair(state0[1], state1[1]);
    let mut c = pair(state0[2], state1[2]);
    let mut d = pair(state0[3], state1[3]);
    for (x, y) in blocks0.iter().zip(blocks1.iter()) {
        let prev = [a, b, c, d];
        asm!(
            include_str!("md5_pair_x86_sse2.inc"),
            inout("xmm0") a,
            inout("xmm1") b,
            inout("xmm2") c,
            inout("xmm3") d,
            out("xmm4") _,
            out("xmm5") _,
            out("xmm6") _,
            out("xmm7") _,
            out("xmm8") _,
            out("xmm9") _,
            out("xmm10") _,
            out("xmm11") _,
            out("xmm12") _,
            out("xmm13") _,
            out("xmm14") _,
            out("xmm15") _,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            k = in(reg) SSE2_PAIR_CONSTANTS.0.as_ptr(),
            options(att_syntax, nostack, readonly, preserves_flags),
        );
        a = _mm_add_epi32(a, prev[0]);
        b = _mm_add_epi32(b, prev[1]);
        c = _mm_add_epi32(c, prev[2]);
        d = _mm_add_epi32(d, prev[3]);
    }
    let one = |v| _mm_cvtsi128_si32(v) as u32;
    let two = |v: __m128i| _mm_cvtsi128_si32(_mm_shuffle_epi32::<0b10>(v)) as u32;
    *state0 = [one(a), one(b), one(c), one(d)];
    *state1 = [two(a), two(b), two(c), two(d)];
}

#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[target_feature(enable = "avx2,avx512f,avx512vl")]
#[inline(never)]
pub(super) unsafe fn blocks_pair_avx512vl(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    use core::arch::x86_64::{_mm_add_epi32, _mm_cvtsi128_si32, _mm_extract_epi32, _mm_set_epi32};
    let pair = |one: u32, two: u32| _mm_set_epi32(0, two as i32, 0, one as i32);
    let mut a = pair(state0[0], state1[0]);
    let mut b = pair(state0[1], state1[1]);
    let mut c = pair(state0[2], state1[2]);
    let mut d = pair(state0[3], state1[3]);
    for (x, y) in blocks0.iter().zip(blocks1.iter()) {
        let prev = [a, b, c, d];
        asm!(
            include_str!("md5_pair_x86_avx512.inc"),
            inout("xmm0") a,
            inout("xmm1") b,
            inout("xmm2") c,
            inout("xmm3") d,
            out("xmm4") _,
            out("xmm5") _,
            out("xmm6") _,
            out("xmm7") _,
            out("xmm8") _,
            out("xmm9") _,
            out("xmm10") _,
            out("xmm11") _,
            out("xmm12") _,
            out("xmm13") _,
            out("xmm14") _,
            out("xmm15") _,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            k = in(reg) AVX512VL_PAIR_CONSTANTS.as_ptr(),
            options(att_syntax, nostack, readonly, preserves_flags),
        );
        a = _mm_add_epi32(a, prev[0]);
        b = _mm_add_epi32(b, prev[1]);
        c = _mm_add_epi32(c, prev[2]);
        d = _mm_add_epi32(d, prev[3]);
    }
    let one = |v| _mm_cvtsi128_si32(v) as u32;
    let two = |v| _mm_extract_epi32::<2>(v) as u32;
    *state0 = [one(a), one(b), one(c), one(d)];
    *state1 = [two(a), two(b), two(c), two(d)];
}

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
#[inline(never)]
pub(super) unsafe fn blocks_pair_aarch64(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) {
    let [mut a1, mut b1, mut c1, mut d1] = *state0;
    let [mut a2, mut b2, mut c2, mut d2] = *state1;
    for (x, y) in blocks0.iter().zip(blocks1.iter()) {
        let prev = [a1, b1, c1, d1, a2, b2, c2, d2];
        asm!(
            include_str!("md5_pair_aarch64.inc"),
            a1 = inout(reg) a1,
            b1 = inout(reg) b1,
            c1 = inout(reg) c1,
            d1 = inout(reg) d1,
            a2 = inout(reg) a2,
            b2 = inout(reg) b2,
            c2 = inout(reg) c2,
            d2 = inout(reg) d2,
            tmp1 = out(reg) _,
            tmp2 = out(reg) _,
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            options(nostack, readonly, preserves_flags),
        );
        a1 = a1.wrapping_add(prev[0]);
        b1 = b1.wrapping_add(prev[1]);
        c1 = c1.wrapping_add(prev[2]);
        d1 = d1.wrapping_add(prev[3]);
        a2 = a2.wrapping_add(prev[4]);
        b2 = b2.wrapping_add(prev[5]);
        c2 = c2.wrapping_add(prev[6]);
        d2 = d2.wrapping_add(prev[7]);
    }
    *state0 = [a1, b1, c1, d1];
    *state1 = [a2, b2, c2, d2];
}

#[inline]
pub(super) fn dispatch_compress_1x_blocks(state: &mut [u32; 4], blocks: &[[u8; 64]]) -> bool {
    if blocks.is_empty() {
        return true;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    {
        if avx512vl_rot1_selected() {
            unsafe { compress_1x_blocks_avx512vl(state, blocks) };
        } else {
            unsafe { compress_1x_blocks_x86(state, blocks) };
        }
        return true;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    {
        unsafe { compress_1x_blocks_aarch64(state, blocks) };
        return true;
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little"
        )
    )))]
    {
        false
    }
}

#[inline]
pub(super) fn dispatch_compress_2x_pairs(
    state0: &mut [u32; 4],
    blocks0: &[[u8; 64]],
    state1: &mut [u32; 4],
    blocks1: &[[u8; 64]],
) -> bool {
    let common = blocks0.len().min(blocks1.len());
    if common == 0 {
        return true;
    }
    let b0 = &blocks0[..common];
    let b1 = &blocks1[..common];
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    {
        match select_pair_kernel_x86() {
            PairKernelX86::Avx512Vl => unsafe { blocks_pair_avx512vl(state0, b0, state1, b1) },
            PairKernelX86::Bmi1 => unsafe { blocks_pair_bmi1(state0, b0, state1, b1) },
            PairKernelX86::Sse2 => unsafe { blocks_pair_sse2(state0, b0, state1, b1) },
            PairKernelX86::Baseline => unsafe { blocks_pair_x86::<false>(state0, b0, state1, b1) },
        }
        return true;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    {
        unsafe { blocks_pair_aarch64(state0, b0, state1, b1) };
        return true;
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little"
        )
    )))]
    {
        let _ = (b0, b1);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::md5x2::{compress_1x_blocks_scalar, compress_2x_pairs_scalar};
    use super::*;

    fn test_inputs(count: usize) -> (Vec<[u8; 64]>, Vec<[u8; 64]>, [u32; 4], [u32; 4]) {
        let blocks0 = (0..count)
            .map(|b| std::array::from_fn(|j| ((b * 31 + j * 17 + 9) & 0xFF) as u8))
            .collect();
        let blocks1 = (0..count)
            .map(|b| std::array::from_fn(|j| ((b * 43 + j * 13 + 71) & 0xFF) as u8))
            .collect();
        let init0 = [0x1234_5678u32, 0x9abc_def0, 0x0fed_cba9, 0x7654_3210];
        let init1 = [0x5555_aaaau32, 0x0403_0201, 0x98ba_dcfe, 0x2468_1357];
        (blocks0, blocks1, init0, init1)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    #[test]
    fn x86_all_asm_kernels_match_scalar() {
        for &count in &[1usize, 2, 7, 65] {
            let (blocks0, blocks1, init0, init1) = test_inputs(count);
            let mut exp1 = init0;
            compress_1x_blocks_scalar(&mut exp1, &blocks0);

            let mut got_x86 = init0;
            unsafe { compress_1x_blocks_x86(&mut got_x86, &blocks0) };
            assert_eq!(got_x86, exp1, "x86 1x mismatch count={count}");

            let mut exp2_0 = init0;
            let mut exp2_1 = init1;
            compress_2x_pairs_scalar(&mut exp2_0, &blocks0, &mut exp2_1, &blocks1);

            let mut p0_base = init0;
            let mut p1_base = init1;
            unsafe { blocks_pair_x86::<false>(&mut p0_base, &blocks0, &mut p1_base, &blocks1) };
            assert_eq!(
                (p0_base, p1_base),
                (exp2_0, exp2_1),
                "pair baseline count={count}"
            );

            if std::arch::is_x86_feature_detected!("sse2") {
                let mut p0_sse2 = init0;
                let mut p1_sse2 = init1;
                unsafe { blocks_pair_sse2(&mut p0_sse2, &blocks0, &mut p1_sse2, &blocks1) };
                assert_eq!(
                    (p0_sse2, p1_sse2),
                    (exp2_0, exp2_1),
                    "pair sse2 count={count}"
                );
            }

            if std::arch::is_x86_feature_detected!("bmi1") {
                let mut p0_bmi1 = init0;
                let mut p1_bmi1 = init1;
                unsafe { blocks_pair_bmi1(&mut p0_bmi1, &blocks0, &mut p1_bmi1, &blocks1) };
                assert_eq!(
                    (p0_bmi1, p1_bmi1),
                    (exp2_0, exp2_1),
                    "pair bmi1 count={count}"
                );
            }

            if avx512vl_supported() {
                let mut got_avx512 = init0;
                unsafe { compress_1x_blocks_avx512vl(&mut got_avx512, &blocks0) };
                assert_eq!(got_avx512, exp1, "avx512vl 1x mismatch count={count}");

                let mut p0_vl = init0;
                let mut p1_vl = init1;
                unsafe { blocks_pair_avx512vl(&mut p0_vl, &blocks0, &mut p1_vl, &blocks1) };
                assert_eq!(
                    (p0_vl, p1_vl),
                    (exp2_0, exp2_1),
                    "pair avx512vl count={count}"
                );
            }
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    #[test]
    fn aarch64_asm_kernels_match_scalar() {
        for &count in &[1usize, 2, 7, 65] {
            let (blocks0, blocks1, init0, init1) = test_inputs(count);
            let mut exp1 = init0;
            compress_1x_blocks_scalar(&mut exp1, &blocks0);

            let mut got1 = init0;
            unsafe { compress_1x_blocks_aarch64(&mut got1, &blocks0) };
            assert_eq!(got1, exp1, "aarch64 1x mismatch count={count}");

            let mut exp2_0 = init0;
            let mut exp2_1 = init1;
            compress_2x_pairs_scalar(&mut exp2_0, &blocks0, &mut exp2_1, &blocks1);

            let mut p0 = init0;
            let mut p1 = init1;
            unsafe { blocks_pair_aarch64(&mut p0, &blocks0, &mut p1, &blocks1) };
            assert_eq!((p0, p1), (exp2_0, exp2_1), "aarch64 pair count={count}");
        }
    }
}
