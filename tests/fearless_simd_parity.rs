#![cfg(feature = "fearless-simd")]

use par2rs::create::backend::CreateRecoveryBackend;
use par2rs::reed_solomon::{Galois16, RecoveryBlockEncoder};

#[test]
fn create_matches_field_reference_for_every_length_through_4111() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let max_len = 4111;
        let inputs: Vec<Vec<u8>> = (0..19)
            .map(|source| {
                (0..max_len)
                    .map(|byte| (byte * 157 + byte / 257 + source * 53) as u8)
                    .collect()
            })
            .collect();
        let encoder = RecoveryBlockEncoder::new(max_len, inputs.len());
        let mut backend = CreateRecoveryBackend::new(encoder.base_values(), 0, 3, max_len);
        let mut blocks = backend.recovery_blocks(max_len);

        // A populated batch plus an odd tail exercises both transfer paths.
        // Descending lengths also test padding reuse with stale slab contents.
        for len in (1..=max_len).rev() {
            let source_count = if len % 64 == 1 { inputs.len() } else { 3 };
            for (_, data) in &mut blocks {
                data.clear();
            }
            backend.begin_chunk(len);
            for (source, input) in inputs[..source_count].iter().enumerate() {
                if source % 2 == 0 {
                    backend.add_input(source, &input[..len]);
                } else {
                    backend
                        .prepare_transfer_buffer(source)
                        .copy_from_slice(&input[..len]);
                    backend.add_transfer_input(source, source);
                }
            }
            backend.finish_chunk(&mut blocks, max_len);

            for (index, (_, output)) in blocks.iter().enumerate() {
                assert_eq!(
                    output.len(),
                    len,
                    "length {len}, recovery {index}: output length mismatch"
                );
                let coeffs = &backend.coeffs[index * inputs.len()..][..source_count];
                for (symbol, actual) in output.chunks(2).enumerate() {
                    let offset = symbol * 2;
                    let expected = inputs.iter().zip(coeffs).fold(0, |value, (input, &coeff)| {
                        let high = if offset + 1 < len {
                            input[offset + 1]
                        } else {
                            0
                        };
                        let input = u16::from_le_bytes([input[offset], high]);
                        value ^ (Galois16::new(input) * Galois16::new(coeff)).value()
                    });
                    assert_eq!(
                        actual,
                        &expected.to_le_bytes()[..actual.len()],
                        "length {len}, recovery {index}, symbol {symbol}"
                    );
                }
            }
        }
    });
}
