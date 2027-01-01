use super::*;

#[test]
fn stateful_claim_gate_rejects_ratio_specific_arity() {
    let mut graph = Graph::new();
    let ratio4 = stateful_node(&mut graph, 4, 11, 5);
    let message = match CompressedSparseAttentionFactory.create(&ratio4, &vec![vec![]; 11]) {
        Ok(_) => panic!("ratio-4 must require its index inputs at claim time"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("ratio-4 requires all eight positional index inputs (11..=18)"));

    let mut graph = Graph::new();
    let ratio128_outputs = stateful_node(&mut graph, 128, 11, 4);
    let message =
        match CompressedSparseAttentionFactory.create(&ratio128_outputs, &vec![vec![]; 11]) {
            Ok(_) => panic!("ratio-128 must reject ratio-4 output arity at claim time"),
            Err(error) => error.to_string(),
        };
    assert!(message.contains("ratio-128 supports exactly 3 outputs, got 4"));

    let mut graph = Graph::new();
    let ratio128_index_input = stateful_node(&mut graph, 128, 12, 3);
    let message =
        match CompressedSparseAttentionFactory.create(&ratio128_index_input, &vec![vec![]; 12]) {
            Ok(_) => panic!("ratio-128 must reject ratio-4 inputs at claim time"),
            Err(error) => error.to_string(),
        };
    assert!(message.contains("ratio-4-only inputs (11..=18)"));
}

#[test]
fn attention_bias_rejects_unsupported_dtype_rank_and_broadcast() {
    let boolean = Owned::bool_(&[1], &[true]);
    let message = match AttentionBias::new(&boolean.view(), [1, 1, 1, 1]) {
        Ok(_) => panic!("boolean attention bias must remain unsupported"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("boolean attention_bias semantics are deferred"));

    let rank_five = Owned::zeros_f32(&[1, 1, 1, 1, 1]);
    let message = match AttentionBias::new(&rank_five.view(), [1, 1, 1, 1]) {
        Ok(_) => panic!("rank-five attention bias must be rejected"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("attention_bias rank must be <= 4"));

    let non_broadcastable = Owned::zeros_f32(&[2, 2]);
    let message = match AttentionBias::new(&non_broadcastable.view(), [1, 1, 1, 2]) {
        Ok(_) => panic!("non-broadcastable attention bias must be rejected"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("is not broadcastable"));
}

#[test]
fn packed_cache_formats_reject_invalid_block_widths() {
    let fp8 = CacheFormat::Fp8E4m3Block64
        .stored_width(FP8_E4M3_BLOCK_SIZE + 1, 0)
        .unwrap_err()
        .to_string();
    assert!(fp8.contains("must be divisible by FP8 block size"));

    let fp4 = CacheFormat::Fp4E2m1Block32
        .stored_width(FP4_E2M1_BLOCK_SIZE + 1, 0)
        .unwrap_err()
        .to_string();
    assert!(fp4.contains("must be divisible by FP4 block size"));
}

#[test]
fn fp8_compressed_cache_matches_same_logical_f32_cache() {
    let dim = FP8_E4M3_BLOCK_SIZE;
    let query = Owned::f32(&[1, 1, 1, dim], &vec![0.125; dim]);
    let indices = Owned::i32(&[1, 1, 1, 2], &[0, 1]);
    let sink = Owned::f32(&[1], &[0.25]);
    let record_codes = [[0x38, 0x3c, 0x40, 0xb8], [0x30, 0x34, 0xb0, 0xb4]];
    let mut packed = Vec::new();
    let mut dense = Vec::new();
    for codes in record_codes {
        packed.push(127);
        for code in codes.into_iter().cycle().take(dim) {
            packed.push(code);
            dense.push(decode_e4m3fn(code));
        }
    }
    let dense_cache = Owned::f32(&[1, 1, 2, dim], &dense);
    let packed_cache = Owned::u8(&[1, 1, 2, FP8_E4M3_PACKED_BYTES + 1], &packed);

    let expected = run_reference(128, None, &query, &dense_cache, &indices, &sink);
    let actual = run_reference(
        128,
        Some("fp8_e4m3_block64"),
        &query,
        &packed_cache,
        &indices,
        &sink,
    );
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn fp8_hybrid_d512_preserves_bf16_rope_tail() {
    const DIM: usize = 512;
    const ROPE_DIM: usize = 64;
    const NON_ROPE_DIM: usize = DIM - ROPE_DIM;
    const FP8_HALF_ULP_AT_TWO: f32 = 0.125;

    let block_codes = [0x38, 0x3c, 0x40, 0xb8, 0x30, 0x34, 0x28];
    let block_values = [1.0, 1.5, 2.0, -1.0, 0.5, 0.75, 0.25];
    let dense_block_values = [1.03, 1.47, 1.94, -1.03, 0.48, 0.77, 0.26];
    let rope_pattern = [8.0, -4.0, 0.5, -0.25];

    let mut packed = Vec::new();
    let mut expected = Vec::new();
    let mut dense = Vec::new();
    for ((code, expected_value), dense_value) in block_codes
        .into_iter()
        .zip(block_values)
        .zip(dense_block_values)
    {
        packed.push(127);
        packed.extend(std::iter::repeat_n(code, FP8_E4M3_BLOCK_SIZE));
        expected.extend(std::iter::repeat_n(expected_value, FP8_E4M3_BLOCK_SIZE));
        dense.extend(std::iter::repeat_n(dense_value, FP8_E4M3_BLOCK_SIZE));
    }
    for value in rope_pattern.into_iter().cycle().take(ROPE_DIM) {
        packed.extend_from_slice(&half::bf16::from_f32(value).to_bits().to_le_bytes());
        expected.push(value);
        dense.push(value);
    }
    assert_eq!(expected.len(), DIM);
    assert_eq!(dense.len(), DIM);
    assert_eq!(
        packed.len(),
        (NON_ROPE_DIM / FP8_E4M3_BLOCK_SIZE) * (FP8_E4M3_PACKED_BYTES + 1)
            + ROPE_DIM * std::mem::size_of::<u16>()
    );

    let query = Owned::f32(&[1, 1, 1, DIM], &vec![0.0; DIM]);
    let packed_cache = Owned::u8(&[1, 1, 1, packed.len()], &packed);
    let dense_cache = Owned::f32(&[1, 1, 1, DIM], &dense);
    let indices = Owned::i32(&[1, 1, 1, 1], &[0]);
    let sink = Owned::f32(&[1], &[f32::NEG_INFINITY]);
    let shapes = vec![
        query.shape.clone(),
        packed_cache.shape.clone(),
        indices.shape.clone(),
        sink.shape.clone(),
    ];
    let kernel = kernel_with_rope_dim(128, Some("fp8_e4m3_block64"), ROPE_DIM, &shapes).unwrap();
    let mut output = Owned::zeros_f32(&query.shape);
    kernel
        .execute(
            &[
                query.view(),
                packed_cache.view(),
                indices.view(),
                sink.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
    let actual = output.to_f32();
    assert_eq!(actual, expected);

    let dense_output = run_reference(128, None, &query, &dense_cache, &indices, &sink);
    for d in 0..NON_ROPE_DIM {
        assert!(
            (actual[d] - dense_output[d]).abs() <= FP8_HALF_ULP_AT_TWO,
            "non-RoPE dim {d}: compressed={} dense={}",
            actual[d],
            dense_output[d]
        );
    }
    for d in NON_ROPE_DIM..DIM {
        assert_eq!(
            actual[d], dense_output[d],
            "RoPE dim {d} must bypass FP8 quantization"
        );
    }
}

#[test]
fn fp4_compressed_cache_quantizes_nontrivial_values_with_e2m1_bound() {
    let dim = FP4_E2M1_BLOCK_SIZE;
    let query = Owned::f32(
        &[1, 1, 1, dim],
        &(0..dim)
            .map(|d| 0.05 + (d % 11) as f32 * 0.0125)
            .collect::<Vec<_>>(),
    );
    let indices = Owned::i32(&[1, 1, 1, 2], &[0, 1]);
    let sink = Owned::f32(&[1], &[-0.5]);
    let mut packed = Vec::new();
    let mut dense = Vec::new();
    let mut observed_quantization_error = false;
    for record in 0..2 {
        let source = (0..dim)
            .map(|d| {
                let magnitude = 0.3 + ((d * 7 + record * 5) % 24) as f32 * 0.23;
                if (d + record).is_multiple_of(3) {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect::<Vec<_>>();
        let amax = source
            .iter()
            .map(|value| value.abs())
            .fold(6.0 * 2.0f32.powi(-126), f32::max);
        let scale_power = (amax / 6.0).log2().ceil() as i32;
        let scale = 2.0f32.powi(scale_power);
        packed.push((scale_power + 127) as u8);
        for pair in source.as_chunks::<2>().0 {
            let mut byte = 0u8;
            for (nibble, &value) in pair.iter().enumerate() {
                let normalized = (value / scale).clamp(-6.0, 6.0);
                let (code, quantized) = (0u8..16)
                    .map(|code| (code, decode_e2m1(code)))
                    .min_by(|(_, left), (_, right)| {
                        (normalized - *left)
                            .abs()
                            .total_cmp(&(normalized - *right).abs())
                    })
                    .unwrap();
                byte |= code << (nibble * 4);
                let dequantized = quantized * scale;
                let error = (dequantized - value).abs();
                observed_quantization_error |= error > 0.0;
                assert!(
                    error <= scale,
                    "FP4 error {error} exceeds half of the maximum E2M1 gap {scale}"
                );
                dense.push(dequantized);
            }
            packed.push(byte);
        }
    }
    assert!(observed_quantization_error);
    let dense_cache = Owned::f32(&[1, 1, 2, dim], &dense);
    let packed_cache = Owned::u8(&[1, 1, 2, FP4_E2M1_PACKED_BYTES + 1], &packed);

    let expected = run_reference(128, None, &query, &dense_cache, &indices, &sink);
    let actual = run_reference(
        128,
        Some("fp4_e2m1_block32"),
        &query,
        &packed_cache,
        &indices,
        &sink,
    );
    assert_eq!(actual, expected);
}

#[test]
fn ratio128_stateful_carry_matches_full_recompute_across_decode_boundary() {
    const DIM: usize = 512;
    const ROPE_DIM: usize = 64;
    const RATIO: usize = 128;
    const BLOCK_START: usize = 128;
    const STORED_WIDTH: usize =
        ((DIM - ROPE_DIM) / FP8_E4M3_BLOCK_SIZE) * (FP8_E4M3_PACKED_BYTES + 1) + ROPE_DIM * 2;

    fn compressor_value(position: usize, d: usize) -> f32 {
        0.4 + (position % RATIO) as f32 * 0.00625
            + (position / RATIO) as f32 * 0.03125
            + (d % 23) as f32 * 0.009
            + ((position * 11 + d * 3) % 7) as f32 * 0.001
    }

    fn compressor_score(position: usize, d: usize) -> f32 {
        ((position * 3 + d * 5) % 19) as f32 * 0.0625 - 0.5625
            + ((position + d) % 3) as f32 * 0.015625
    }

    fn ape_value(slot: usize, d: usize) -> f32 {
        0.03125 + ((slot * 5 + d * 7) % 17) as f32 * 0.0078125 - 0.0625
    }

    fn query_value(position: usize, d: usize) -> f32 {
        0.01 + ((position * 17 + d * 13) % 37) as f32 * 0.00025
    }

    fn kv_value(position: usize, d: usize) -> f32 {
        0.2 + ((position * 7 + d * 11) % 41) as f32 * 0.0125 + (position % 5) as f32 * 0.003
    }

    fn rows(start: usize, count: usize, value: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut values = Vec::with_capacity(count * DIM);
        for position in start..start + count {
            for d in 0..DIM {
                values.push(value(position, d));
            }
        }
        values
    }

    fn initial_carry() -> Owned {
        let mut values = vec![0.0f32; RATIO * 2 * DIM];
        for slot in 0..RATIO {
            for d in 0..DIM {
                values[(slot * 2 + 1) * DIM + d] = f32::NEG_INFINITY;
            }
        }
        Owned::f32(&[1, RATIO, 2, DIM], &values)
    }

    fn expected_carry(position: usize) -> Vec<f32> {
        let mut values = initial_carry().to_f32();
        if (position + 1).is_multiple_of(RATIO) {
            return values;
        }
        let block_start = position - position % RATIO;
        for absolute in block_start..=position {
            let slot = absolute % RATIO;
            for d in 0..DIM {
                values[(slot * 2) * DIM + d] = compressor_value(absolute, d);
                values[(slot * 2 + 1) * DIM + d] = compressor_score(absolute, d);
            }
        }
        values
    }

    fn oracle_decode_e4m3(code: u8) -> f32 {
        let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = (code >> 3) & 0x0f;
        let mantissa = code & 0x07;
        let magnitude = if exponent == 0 {
            f32::from(mantissa) * 2.0f32.powi(-9)
        } else {
            (1.0 + f32::from(mantissa) / 8.0) * 2.0f32.powi(i32::from(exponent) - 7)
        };
        sign * magnitude
    }

    fn oracle_encode_e4m3(value: f32) -> u8 {
        let mut best_code = 0u8;
        let mut best_distance = f32::INFINITY;
        for code in 0u8..=0xfe {
            if code == 0x7f {
                continue;
            }
            let distance = (value - oracle_decode_e4m3(code)).abs();
            if distance < best_distance
                || (distance == best_distance && code & 1 == 0 && best_code & 1 != 0)
            {
                best_code = code;
                best_distance = distance;
            }
        }
        best_code
    }

    fn oracle_record(block_start: usize, norm: &[f32]) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut pooled = vec![0.0f32; DIM];
        for (d, destination) in pooled.iter_mut().enumerate() {
            let maximum = (block_start..block_start + RATIO)
                .map(|position| compressor_score(position, d))
                .fold(f32::NEG_INFINITY, f32::max);
            let mut numerator = 0.0f32;
            let mut denominator = 0.0f32;
            for position in block_start..block_start + RATIO {
                let weight = (compressor_score(position, d) - maximum).exp();
                numerator += weight * compressor_value(position, d);
                denominator += weight;
            }
            *destination = numerator / denominator;
        }

        let mut finalized = pooled
            .iter()
            .map(|&value| half::bf16::from_f32(value).to_f32())
            .collect::<Vec<_>>();
        let square_sum = finalized.iter().map(|value| value * value).sum::<f32>();
        let inverse_rms = (square_sum / DIM as f32 + 1.0e-6).sqrt().recip();
        for (value, &weight) in finalized.iter_mut().zip(norm) {
            *value = half::bf16::from_f32(*value * inverse_rms * weight).to_f32();
        }
        let pre_rope = finalized.clone();

        const BASE: f32 = 160_000.0;
        const FACTOR: f32 = 16.0;
        const LOW: f32 = 15.0;
        const HIGH: f32 = 25.0;
        let tail = &mut finalized[DIM - ROPE_DIM..];
        for pair in 0..ROPE_DIM / 2 {
            let ramp = ((pair as f32 - LOW) / (HIGH - LOW)).clamp(0.0, 1.0);
            let base_frequency = BASE.powf(-((2 * pair) as f32) / ROPE_DIM as f32);
            let frequency = base_frequency * (1.0 - ramp) + base_frequency / FACTOR * ramp;
            let (sin, cos) = (block_start as f32 * frequency).sin_cos();
            let real = tail[pair * 2];
            let imaginary = tail[pair * 2 + 1];
            tail[pair * 2] = half::bf16::from_f32(real * cos - imaginary * sin).to_f32();
            tail[pair * 2 + 1] = half::bf16::from_f32(real * sin + imaginary * cos).to_f32();
        }

        let pre_fp8 = finalized.clone();
        let mut packed = Vec::with_capacity(STORED_WIDTH);
        for block in finalized[..DIM - ROPE_DIM]
            .as_chunks_mut::<FP8_E4M3_BLOCK_SIZE>()
            .0
        {
            let amax = block
                .iter()
                .map(|value| value.abs())
                .fold(1.0e-4f32, f32::max);
            let scale_power = (amax / 448.0).log2().ceil() as i32;
            let scale = 2.0f32.powi(scale_power);
            packed.push((scale_power + 127) as u8);
            for value in block {
                let code = oracle_encode_e4m3((*value / scale).clamp(-448.0, 448.0));
                packed.push(code);
                *value = oracle_decode_e4m3(code) * scale;
            }
        }
        for value in &finalized[DIM - ROPE_DIM..] {
            packed.extend_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes());
        }
        (packed, finalized, pre_fp8, pre_rope)
    }

    let ape_values = rows(0, RATIO, ape_value);
    let norm_values = (0..DIM)
        .map(|d| 0.75 + (d % 17) as f32 * 0.03125)
        .collect::<Vec<_>>();
    let ape = Owned::f32(&[RATIO, DIM], &ape_values);
    let norm = Owned::f32(&[DIM], &norm_values);
    let sink = Owned::f32(&[1], &[-0.375]);
    let (past_bytes, _, _, _) = oracle_record(0, &norm_values);
    let past_cache = Owned::u8(&[1, 1, STORED_WIDTH], &past_bytes);
    let (expected_record, expected_logical, pre_fp8, pre_rope) =
        oracle_record(BLOCK_START, &norm_values);
    assert_eq!(
        &expected_record[..8],
        &[119, 115, 115, 116, 116, 117, 118, 118],
        "first block must use E8M0 scale 2^-8 and the contract-derived E4M3 codes"
    );
    assert_eq!(
        &expected_record[STORED_WIDTH - ROPE_DIM * 2..][..8],
        &[173, 191, 51, 186, 117, 63, 143, 63],
        "block-start 128 must produce the contract-derived BF16 RoPE bytes"
    );

    let prefill_query = Owned::f32(&[1, 126, 1, DIM], &rows(BLOCK_START, 126, query_value));
    let prefill_kv = Owned::f32(
        &[1, BLOCK_START + 126, DIM],
        &rows(0, BLOCK_START + 126, kv_value),
    );
    let prefill_compressor = Owned::f32(&[1, 126, DIM], &rows(BLOCK_START, 126, compressor_value));
    let prefill_gate = Owned::f32(
        &[1, 126, DIM],
        &rows(BLOCK_START, 126, |position, d| {
            compressor_score(position, d) - ape_value(position % RATIO, d)
        }),
    );
    let prefill = run_ratio128_stateful(
        &prefill_query,
        &prefill_kv,
        &prefill_compressor,
        &prefill_gate,
        &ape,
        &norm,
        &past_cache,
        &initial_carry(),
        &Owned::i32(&[1], &[253]),
        &Owned::i64(&[], &[254]),
        &sink,
    );
    assert_eq!(prefill.cache.to_u8(), past_bytes);
    assert_eq!(prefill.carry.to_f32(), expected_carry(253));

    let mut incremental = prefill;
    let mut decode_outputs = Vec::new();
    for position in 254usize..=256 {
        let window_start = position.saturating_sub(127);
        let window_len = position - window_start + 1;
        let query = Owned::f32(&[1, 1, 1, DIM], &rows(position, 1, query_value));
        let current_kv = Owned::f32(
            &[1, window_len, DIM],
            &rows(window_start, window_len, kv_value),
        );
        let compressor = Owned::f32(&[1, 1, DIM], &rows(position, 1, compressor_value));
        let gate = Owned::f32(
            &[1, 1, DIM],
            &rows(position, 1, |absolute, d| {
                compressor_score(absolute, d) - ape_value(absolute % RATIO, d)
            }),
        );
        incremental = run_ratio128_stateful(
            &query,
            &current_kv,
            &compressor,
            &gate,
            &ape,
            &norm,
            &incremental.cache,
            &incremental.carry,
            &Owned::i32(&[1], &[position as i32]),
            &Owned::i64(&[], &[(position + 1) as i64]),
            &sink,
        );
        decode_outputs.push(incremental.y.to_f32());
        assert_eq!(
            incremental.carry.to_f32(),
            expected_carry(position),
            "complete carry mismatch after absolute position {position}"
        );
    }

    let full_query = Owned::f32(&[1, 129, 1, DIM], &rows(BLOCK_START, 129, query_value));
    let full_kv = Owned::f32(
        &[1, BLOCK_START + 129, DIM],
        &rows(0, BLOCK_START + 129, kv_value),
    );
    let full_compressor = Owned::f32(&[1, 129, DIM], &rows(BLOCK_START, 129, compressor_value));
    let full_gate = Owned::f32(
        &[1, 129, DIM],
        &rows(BLOCK_START, 129, |position, d| {
            compressor_score(position, d) - ape_value(position % RATIO, d)
        }),
    );
    let full = run_ratio128_stateful(
        &full_query,
        &full_kv,
        &full_compressor,
        &full_gate,
        &ape,
        &norm,
        &past_cache,
        &initial_carry(),
        &Owned::i32(&[1], &[256]),
        &Owned::i64(&[], &[257]),
        &sink,
    );

    let full_y = full.y.to_f32();
    for (step, actual) in decode_outputs.iter().enumerate() {
        let full_offset = (126 + step) * DIM;
        assert_eq!(
            actual.as_slice(),
            &full_y[full_offset..full_offset + DIM],
            "incremental/full attention mismatch at decode step {step}"
        );
    }
    assert_eq!(incremental.carry.to_f32(), full.carry.to_f32());
    assert_eq!(incremental.cache.to_u8(), full.cache.to_u8());
    let cache_bytes = incremental.cache.to_u8();
    assert_eq!(&cache_bytes[..STORED_WIDTH], past_bytes.as_slice());
    assert_eq!(&cache_bytes[STORED_WIDTH..], expected_record.as_slice());

    let decoded = dequantize_cache(
        &incremental.cache.view(),
        [1, 1, 2, STORED_WIDTH],
        DIM,
        ROPE_DIM,
        CacheFormat::Fp8E4m3Block64,
    )
    .unwrap();
    assert_eq!(&decoded[DIM..], expected_logical.as_slice());

    let mut observed_quantization_error = false;
    for block_start in (0..DIM - ROPE_DIM).step_by(FP8_E4M3_BLOCK_SIZE) {
        let scale = decode_e8m0_scale(
            expected_record[block_start / FP8_E4M3_BLOCK_SIZE * (FP8_E4M3_PACKED_BYTES + 1)],
        );
        let absolute_bound = 16.0 * scale;
        for d in block_start..block_start + FP8_E4M3_BLOCK_SIZE {
            let error = (expected_logical[d] - pre_fp8[d]).abs();
            observed_quantization_error |= error > 0.0;
            assert!(
                error <= absolute_bound,
                "FP8 dim {d} error {error} exceeds half of the maximum E4M3 ULP {absolute_bound}"
            );
        }
    }
    assert!(observed_quantization_error);
    assert_eq!(
        &expected_logical[DIM - ROPE_DIM..],
        &pre_fp8[DIM - ROPE_DIM..],
        "BF16 RoPE tail must bypass FP8"
    );
    assert_ne!(
        expected_logical[DIM - ROPE_DIM],
        pre_rope[DIM - ROPE_DIM],
        "nonzero block-start RoPE must rotate the first tail pair"
    );
}

#[test]
fn ratio4_index_compression_topk_and_streaming_match_independent_oracle() {
    const D: usize = 512;
    const RD: usize = 64;
    const ID: usize = 128;
    const IH: usize = 2;
    const R: usize = 4;
    const S: usize = 16;
    const TOPK: usize = 2;
    const MAIN_WIDTH: usize =
        ((D - RD) / FP8_E4M3_BLOCK_SIZE) * (FP8_E4M3_PACKED_BYTES + 1) + RD * 2;
    const INDEX_WIDTH: usize = (ID / FP4_E2M1_BLOCK_SIZE) * (FP4_E2M1_PACKED_BYTES + 1);

    fn main_value(position: usize, channel: usize, d: usize) -> f32 {
        0.35 + position as f32 * 0.017 + channel as f32 * 0.11 + (d % 29) as f32 * 0.0065
    }
    fn main_score(position: usize, channel: usize, d: usize) -> f32 {
        ((position * 7 + channel * 11 + d * 3) % 23) as f32 * 0.041 - 0.37
    }
    fn index_value(position: usize, channel: usize, d: usize) -> f32 {
        0.22 + position as f32 * 0.023 + channel as f32 * 0.085 + (d % 19) as f32 * 0.008
    }
    fn index_score(position: usize, channel: usize, d: usize) -> f32 {
        ((position * 13 + channel * 5 + d * 7) % 31) as f32 * 0.027 - 0.29
    }
    fn main_ape(slot: usize, source_dim: usize) -> f32 {
        ((slot * 17 + source_dim * 3) % 37) as f32 * 0.002 - 0.031
    }
    fn index_ape(slot: usize, source_dim: usize) -> f32 {
        ((slot * 11 + source_dim * 5) % 29) as f32 * 0.0025 - 0.027
    }
    fn main_carried_score(position: usize, channel: usize, d: usize) -> f32 {
        let source_dim = channel * D + d;
        let ape = main_ape(position % R, source_dim);
        (main_score(position, channel, d) - ape) + ape
    }
    fn index_carried_score(position: usize, channel: usize, d: usize) -> f32 {
        let source_dim = channel * ID + d;
        let ape = index_ape(position % R, source_dim);
        (index_score(position, channel, d) - ape) + ape
    }
    fn query_value(position: usize, d: usize) -> f32 {
        0.012 + ((position * 19 + d * 7) % 43) as f32 * 0.0007
    }
    fn dense_value(position: usize, d: usize) -> f32 {
        0.18 + ((position * 5 + d * 11) % 47) as f32 * 0.009
    }
    fn index_query_value(position: usize, head: usize, d: usize) -> f32 {
        0.08 + position as f32 * 0.0017
            + head as f32 * 0.013
            + ((d * 9 + position * 3 + head) % 41) as f32 * 0.003
    }
    fn index_weight_value(position: usize, head: usize) -> f32 {
        0.65 + position as f32 * 0.009 + head as f32 * 0.17
    }
    fn rows(
        start: usize,
        count: usize,
        width: usize,
        value: impl Fn(usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut values = Vec::with_capacity(count * width);
        for position in start..start + count {
            for d in 0..width {
                values.push(value(position, d));
            }
        }
        values
    }
    fn compressor_rows(
        start: usize,
        count: usize,
        width: usize,
        value: impl Fn(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut values = Vec::with_capacity(count * width * 2);
        for position in start..start + count {
            for source_dim in 0..width * 2 {
                values.push(value(position, source_dim / width, source_dim % width));
            }
        }
        values
    }
    fn gate_rows(
        start: usize,
        count: usize,
        width: usize,
        score: impl Fn(usize, usize, usize) -> f32,
        ape: impl Fn(usize, usize) -> f32,
    ) -> Vec<f32> {
        compressor_rows(start, count, width, |position, channel, d| {
            let source_dim = channel * width + d;
            score(position, channel, d) - ape(position % R, source_dim)
        })
    }
    fn ape_rows(width: usize, value: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut values = Vec::with_capacity(R * width * 2);
        for slot in 0..R {
            for d in 0..width * 2 {
                values.push(value(slot, d));
            }
        }
        values
    }
    fn initial_carry(width: usize) -> Owned {
        let mut values = vec![0.0f32; 8 * 2 * width * 2];
        for slot in 0..8 {
            for d in 0..width * 2 {
                values[(slot * 2 + 1) * width * 2 + d] = f32::NEG_INFINITY;
            }
        }
        Owned::f32(&[1, 8, 2, width * 2], &values)
    }
    fn expected_carry(
        position: usize,
        width: usize,
        value: impl Fn(usize, usize, usize) -> f32,
        score: impl Fn(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut result = initial_carry(width).to_f32();
        let completed = (position + 1) / R * R;
        if completed >= R {
            for slot in 0..R {
                let absolute = completed - R + slot;
                for source_dim in 0..width * 2 {
                    let channel = source_dim / width;
                    let d = source_dim % width;
                    result[(slot * 2) * width * 2 + source_dim] = value(absolute, channel, d);
                    result[(slot * 2 + 1) * width * 2 + source_dim] = score(absolute, channel, d);
                }
            }
        }
        for absolute in completed..=position {
            let slot = R + absolute % R;
            for source_dim in 0..width * 2 {
                let channel = source_dim / width;
                let d = source_dim % width;
                result[(slot * 2) * width * 2 + source_dim] = value(absolute, channel, d);
                result[(slot * 2 + 1) * width * 2 + source_dim] = score(absolute, channel, d);
            }
        }
        result
    }
    fn oracle_pool(
        block_start: usize,
        width: usize,
        value: impl Fn(usize, usize, usize) -> f32,
        score: impl Fn(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut pooled = vec![0.0f32; width];
        for (d, pooled_value) in pooled.iter_mut().enumerate() {
            let mut candidates = Vec::with_capacity(8);
            if block_start >= R {
                for position in block_start - R..block_start {
                    candidates.push((value(position, 0, d), score(position, 0, d)));
                }
            }
            for position in block_start..block_start + R {
                candidates.push((value(position, 1, d), score(position, 1, d)));
            }
            let maximum = candidates
                .iter()
                .map(|(_, score)| *score)
                .fold(f32::NEG_INFINITY, f32::max);
            let denominator = candidates
                .iter()
                .map(|(_, score)| (*score - maximum).exp())
                .sum::<f32>();
            *pooled_value = candidates
                .iter()
                .map(|(value, score)| value * (*score - maximum).exp())
                .sum::<f32>()
                / denominator;
        }
        pooled
    }
    fn oracle_rope(values: &mut [f32], position: usize) {
        for pair in 0..values.len() / 2 {
            let ramp = ((pair as f32 - 15.0) / 10.0).clamp(0.0, 1.0);
            let base = 160_000.0f32.powf(-((2 * pair) as f32) / values.len() as f32);
            let frequency = base * (1.0 - ramp) + base / 16.0 * ramp;
            let (sin, cos) = (position as f32 * frequency).sin_cos();
            let real = values[pair * 2];
            let imaginary = values[pair * 2 + 1];
            values[pair * 2] = half::bf16::from_f32(real * cos - imaginary * sin).to_f32();
            values[pair * 2 + 1] = half::bf16::from_f32(real * sin + imaginary * cos).to_f32();
        }
    }
    fn oracle_norm(mut values: Vec<f32>, norm: &[f32]) -> Vec<f32> {
        for value in &mut values {
            *value = half::bf16::from_f32(*value).to_f32();
        }
        let inverse = (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32
            + 1.0e-6)
            .sqrt()
            .recip();
        for (value, weight) in values.iter_mut().zip(norm) {
            *value = half::bf16::from_f32(*value * inverse * weight).to_f32();
        }
        values
    }
    fn oracle_hadamard(values: &mut [f32]) {
        let mut span = 1;
        while span < values.len() {
            for start in (0..values.len()).step_by(span * 2) {
                for offset in 0..span {
                    let a = values[start + offset];
                    let b = values[start + offset + span];
                    values[start + offset] = a + b;
                    values[start + offset + span] = a - b;
                }
            }
            span *= 2;
        }
        let scale = 1.0 / (values.len() as f32).sqrt();
        for value in values {
            *value = half::bf16::from_f32(*value * scale).to_f32();
        }
    }
    fn decode_fp4(code: u8) -> f32 {
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ][usize::from(code & 15)]
    }
    fn encode_fp4(value: f32) -> u8 {
        (0u8..16)
            .min_by(|left, right| {
                let left_distance = (value - decode_fp4(*left)).abs();
                let right_distance = (value - decode_fp4(*right)).abs();
                left_distance
                    .total_cmp(&right_distance)
                    .then_with(|| (left & 1).cmp(&(right & 1)))
            })
            .unwrap()
    }
    fn oracle_fp4(values: &mut [f32]) -> Vec<u8> {
        let mut packed = Vec::new();
        for block in values.as_chunks_mut::<32>().0 {
            let amax = block
                .iter()
                .map(|value| value.abs())
                .fold(6.0 * 2.0f32.powi(-126), f32::max);
            let power = (amax / 6.0).log2().ceil() as i32;
            let scale = 2.0f32.powi(power);
            packed.push((power + 127) as u8);
            for pair in block.as_chunks_mut::<2>().0 {
                let low = encode_fp4((pair[0] / scale).clamp(-6.0, 6.0));
                let high = encode_fp4((pair[1] / scale).clamp(-6.0, 6.0));
                packed.push(low | high << 4);
                pair[0] = decode_fp4(low) * scale;
                pair[1] = decode_fp4(high) * scale;
            }
        }
        packed
    }
    fn decode_fp8(code: u8) -> f32 {
        let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = (code >> 3) & 15;
        let mantissa = code & 7;
        let magnitude = if exponent == 0 {
            f32::from(mantissa) * 2.0f32.powi(-9)
        } else {
            (1.0 + f32::from(mantissa) / 8.0) * 2.0f32.powi(i32::from(exponent) - 7)
        };
        sign * magnitude
    }
    fn encode_fp8(value: f32) -> u8 {
        (0u8..=0xfe)
            .filter(|&code| code != 0x7f)
            .min_by(|left, right| {
                let left_distance = (value - decode_fp8(*left)).abs();
                let right_distance = (value - decode_fp8(*right)).abs();
                left_distance
                    .total_cmp(&right_distance)
                    .then_with(|| (left & 1).cmp(&(right & 1)))
            })
            .unwrap()
    }
    fn oracle_main_record(block_start: usize, norm: &[f32]) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let pooled = oracle_pool(block_start, D, main_value, main_score);
        let mut record = oracle_norm(pooled, norm);
        oracle_rope(&mut record[D - RD..], block_start);
        let pre_fp8 = record.clone();
        let mut packed = Vec::new();
        for block in record[..D - RD].as_chunks_mut::<64>().0 {
            let amax = block
                .iter()
                .map(|value| value.abs())
                .fold(1.0e-4f32, f32::max);
            let power = (amax / 448.0).log2().ceil() as i32;
            let scale = 2.0f32.powi(power);
            packed.push((power + 127) as u8);
            for value in block {
                let code = encode_fp8((*value / scale).clamp(-448.0, 448.0));
                packed.push(code);
                *value = decode_fp8(code) * scale;
            }
        }
        for value in &record[D - RD..] {
            packed.extend_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes());
        }
        (packed, record, pre_fp8)
    }
    fn oracle_index_record(
        block_start: usize,
        norm: &[f32],
    ) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let pooled = oracle_pool(block_start, ID, index_value, index_score);
        let mut record = oracle_norm(pooled, norm);
        let pre_rope = record.clone();
        oracle_rope(&mut record[ID - RD..], block_start);
        oracle_hadamard(&mut record);
        let pre_fp4 = record.clone();
        let packed = oracle_fp4(&mut record);
        (packed, record, pre_fp4, pre_rope)
    }
    fn oracle_index_query(position: usize, head: usize) -> Vec<f32> {
        let mut values = (0..ID)
            .map(|d| half::bf16::from_f32(index_query_value(position, head, d)).to_f32())
            .collect::<Vec<_>>();
        oracle_rope(&mut values[ID - RD..], position);
        oracle_hadamard(&mut values);
        let _ = oracle_fp4(&mut values);
        values
    }

    let main_norm = (0..D)
        .map(|d| 0.72 + (d % 21) as f32 * 0.018)
        .collect::<Vec<_>>();
    let index_norm = (0..ID)
        .map(|d| 0.81 + (d % 13) as f32 * 0.021)
        .collect::<Vec<_>>();
    let query = Owned::f32(&[1, S, 1, D], &rows(0, S, D, query_value));
    let current_kv = Owned::f32(&[1, S, D], &rows(0, S, D, dense_value));
    let main_kv = Owned::f32(&[1, S, D * 2], &compressor_rows(0, S, D, main_value));
    let main_gate = Owned::f32(&[1, S, D * 2], &gate_rows(0, S, D, main_score, main_ape));
    let main_ape_tensor = Owned::f32(&[R, D * 2], &ape_rows(D, main_ape));
    let main_norm_tensor = Owned::f32(&[D], &main_norm);
    let mut index_query_values = Vec::with_capacity(S * IH * ID);
    let mut index_weight_values = Vec::with_capacity(S * IH);
    for position in 0..S {
        for head in 0..IH {
            for d in 0..ID {
                index_query_values.push(index_query_value(position, head, d));
            }
            index_weight_values.push(index_weight_value(position, head));
        }
    }
    let index_query = Owned::f32(&[1, S, IH, ID], &index_query_values);
    let index_weight = Owned::f32(&[1, S, IH], &index_weight_values);
    let index_kv = Owned::f32(&[1, S, ID * 2], &compressor_rows(0, S, ID, index_value));
    let index_gate = Owned::f32(
        &[1, S, ID * 2],
        &gate_rows(0, S, ID, index_score, index_ape),
    );
    let index_ape_tensor = Owned::f32(&[R, ID * 2], &ape_rows(ID, index_ape));
    let index_norm_tensor = Owned::f32(&[ID], &index_norm);
    let empty_main = Owned::u8(&[1, 0, MAIN_WIDTH], &[]);
    let empty_index = Owned::u8(&[1, 0, INDEX_WIDTH], &[]);
    let full = run_ratio4_stateful(
        &query,
        &current_kv,
        &main_kv,
        &main_gate,
        &main_ape_tensor,
        &main_norm_tensor,
        &empty_main,
        &initial_carry(D),
        &Owned::i32(&[1], &[S as i32 - 1]),
        &Owned::i64(&[], &[S as i64]),
        &Owned::f32(&[1], &[-0.41]),
        &index_query,
        &index_weight,
        &index_kv,
        &index_gate,
        &index_ape_tensor,
        &index_norm_tensor,
        &empty_index,
        &initial_carry(ID),
        TOPK,
    );

    let mut expected_main = Vec::new();
    let mut expected_index = Vec::new();
    let mut index_records = Vec::new();
    for block_start in (0..S).step_by(R) {
        let (packed, logical, pre_fp8) = oracle_main_record(block_start, &main_norm);
        for block in 0..(D - RD) / 64 {
            let scale = 2.0f32.powi(i32::from(packed[block * 65]) - 127);
            for d in block * 64..block * 64 + 64 {
                assert!(
                    (logical[d] - pre_fp8[d]).abs() <= 16.0 * scale,
                    "ratio-4 FP8 error exceeds calibrated 16x-scale bound at block {block_start}, dim {d}"
                );
            }
        }
        expected_main.extend(packed);

        let (packed, logical, pre_fp4, pre_rope) = oracle_index_record(block_start, &index_norm);
        for block in 0..ID / 32 {
            let scale = 2.0f32.powi(i32::from(packed[block * 17]) - 127);
            for d in block * 32..block * 32 + 32 {
                assert!(
                    (logical[d] - pre_fp4[d]).abs() <= scale,
                    "ratio-4 FP4 error exceeds calibrated 1x-scale bound at block {block_start}, dim {d}"
                );
            }
        }
        if block_start != 0 {
            assert_ne!(
                &pre_fp4[ID - RD..ID - RD + 2],
                &pre_rope[ID - RD..ID - RD + 2],
                "nonzero compressed block start must affect the RoPE tail before Hadamard"
            );
        }
        expected_index.extend(packed);
        index_records.push(logical);
    }
    assert_eq!(full.cache.to_u8(), expected_main);
    assert_eq!(full.index.to_u8(), expected_index);
    let expected_main_carry = expected_carry(S - 1, D, main_value, main_carried_score);
    let actual_main_carry = full.carry.to_f32();
    assert_eq!(actual_main_carry.len(), expected_main_carry.len());
    for (offset, (actual, expected)) in actual_main_carry
        .iter()
        .zip(&expected_main_carry)
        .enumerate()
    {
        assert_eq!(actual, expected, "main carry mismatch at {offset}");
    }
    let expected_index_carry = expected_carry(S - 1, ID, index_value, index_carried_score);
    let actual_index_carry = full.index_carry.to_f32();
    assert_eq!(actual_index_carry.len(), expected_index_carry.len());
    for (offset, (actual, expected)) in actual_index_carry
        .iter()
        .zip(&expected_index_carry)
        .enumerate()
    {
        assert_eq!(actual, expected, "index carry mismatch at {offset}");
    }

    let replicated_selected = full.selected.to_i32();
    assert_eq!(
        &replicated_selected[..S * TOPK],
        &replicated_selected[S * TOPK..],
        "official selection is shared after reducing index heads"
    );
    let actual_selected = replicated_selected[..S * TOPK].to_vec();
    let mut expected_selected = vec![-1i32; S * TOPK];
    for position in 0..S {
        let valid = (position + 1) / R;
        let queries = (0..IH)
            .map(|head| oracle_index_query(position, head))
            .collect::<Vec<_>>();
        let mut scores = (0..valid)
            .map(|record| {
                let score = (0..IH)
                    .map(|head| {
                        let dot = queries[head]
                            .iter()
                            .zip(&index_records[record])
                            .map(|(q, k)| q * k)
                            .sum::<f32>();
                        dot.max(0.0) * index_weight_value(position, head)
                            / (ID as f32).sqrt()
                            / (IH as f32).sqrt()
                    })
                    .sum::<f32>();
                (record, score)
            })
            .collect::<Vec<_>>();
        assert!(
            scores
                .iter()
                .enumerate()
                .all(|(left, (_, a))| scores[left + 1..].iter().all(|(_, b)| a != b)),
            "oracle fixture must not contain unresolved top-k ties"
        );
        scores.sort_unstable_by(|left, right| right.1.total_cmp(&left.1));
        for (slot, &(record, _)) in scores.iter().take(TOPK).enumerate() {
            expected_selected[position * TOPK + slot] = record as i32;
        }
    }
    assert_eq!(actual_selected, expected_selected);
    let last = &actual_selected[(S - 1) * TOPK..S * TOPK];
    assert_eq!(last.len(), TOPK);
    assert!(
        (0..S / R)
            .filter(|record| !last.contains(&(*record as i32)))
            .count()
            >= 2,
        "top-k fixture must observably exclude coarse blocks"
    );

    let prefix_len = 6;
    let prefix = run_ratio4_stateful(
        &Owned::f32(&[1, prefix_len, 1, D], &rows(0, prefix_len, D, query_value)),
        &Owned::f32(&[1, prefix_len, D], &rows(0, prefix_len, D, dense_value)),
        &Owned::f32(
            &[1, prefix_len, D * 2],
            &compressor_rows(0, prefix_len, D, main_value),
        ),
        &Owned::f32(
            &[1, prefix_len, D * 2],
            &gate_rows(0, prefix_len, D, main_score, main_ape),
        ),
        &main_ape_tensor,
        &main_norm_tensor,
        &empty_main,
        &initial_carry(D),
        &Owned::i32(&[1], &[prefix_len as i32 - 1]),
        &Owned::i64(&[], &[prefix_len as i64]),
        &Owned::f32(&[1], &[-0.41]),
        &Owned::f32(
            &[1, prefix_len, IH, ID],
            &index_query_values[..prefix_len * IH * ID],
        ),
        &Owned::f32(
            &[1, prefix_len, IH],
            &index_weight_values[..prefix_len * IH],
        ),
        &Owned::f32(
            &[1, prefix_len, ID * 2],
            &compressor_rows(0, prefix_len, ID, index_value),
        ),
        &Owned::f32(
            &[1, prefix_len, ID * 2],
            &gate_rows(0, prefix_len, ID, index_score, index_ape),
        ),
        &index_ape_tensor,
        &index_norm_tensor,
        &empty_index,
        &initial_carry(ID),
        TOPK,
    );
    assert_eq!(
        prefix.index_carry.to_f32(),
        expected_carry(prefix_len - 1, ID, index_value, index_carried_score)
    );
    let mut incremental = prefix;
    for position in prefix_len..=7 {
        let mut one_index_query = Vec::with_capacity(IH * ID);
        let mut one_index_weight = Vec::with_capacity(IH);
        for head in 0..IH {
            for d in 0..ID {
                one_index_query.push(index_query_value(position, head, d));
            }
            one_index_weight.push(index_weight_value(position, head));
        }
        incremental = run_ratio4_stateful(
            &Owned::f32(&[1, 1, 1, D], &rows(position, 1, D, query_value)),
            &Owned::f32(
                &[1, position + 1, D],
                &rows(0, position + 1, D, dense_value),
            ),
            &Owned::f32(&[1, 1, D * 2], &compressor_rows(position, 1, D, main_value)),
            &Owned::f32(
                &[1, 1, D * 2],
                &gate_rows(position, 1, D, main_score, main_ape),
            ),
            &main_ape_tensor,
            &main_norm_tensor,
            &incremental.cache,
            &incremental.carry,
            &Owned::i32(&[1], &[position as i32]),
            &Owned::i64(&[], &[(position + 1) as i64]),
            &Owned::f32(&[1], &[-0.41]),
            &Owned::f32(&[1, 1, IH, ID], &one_index_query),
            &Owned::f32(&[1, 1, IH], &one_index_weight),
            &Owned::f32(
                &[1, 1, ID * 2],
                &compressor_rows(position, 1, ID, index_value),
            ),
            &Owned::f32(
                &[1, 1, ID * 2],
                &gate_rows(position, 1, ID, index_score, index_ape),
            ),
            &index_ape_tensor,
            &index_norm_tensor,
            &incremental.index,
            &incremental.index_carry,
            TOPK,
        );
        assert_eq!(
            incremental.index_carry.to_f32(),
            expected_carry(position, ID, index_value, index_carried_score),
            "index carry mismatch at streaming position {position}"
        );
    }
    let full_eight = run_ratio4_stateful(
        &Owned::f32(&[1, 8, 1, D], &rows(0, 8, D, query_value)),
        &Owned::f32(&[1, 8, D], &rows(0, 8, D, dense_value)),
        &Owned::f32(&[1, 8, D * 2], &compressor_rows(0, 8, D, main_value)),
        &Owned::f32(&[1, 8, D * 2], &gate_rows(0, 8, D, main_score, main_ape)),
        &main_ape_tensor,
        &main_norm_tensor,
        &empty_main,
        &initial_carry(D),
        &Owned::i32(&[1], &[7]),
        &Owned::i64(&[], &[8]),
        &Owned::f32(&[1], &[-0.41]),
        &Owned::f32(&[1, 8, IH, ID], &index_query_values[..8 * IH * ID]),
        &Owned::f32(&[1, 8, IH], &index_weight_values[..8 * IH]),
        &Owned::f32(&[1, 8, ID * 2], &compressor_rows(0, 8, ID, index_value)),
        &Owned::f32(
            &[1, 8, ID * 2],
            &gate_rows(0, 8, ID, index_score, index_ape),
        ),
        &index_ape_tensor,
        &index_norm_tensor,
        &empty_index,
        &initial_carry(ID),
        TOPK,
    );
    assert_eq!(incremental.cache.to_u8(), full_eight.cache.to_u8());
    assert_eq!(incremental.index.to_u8(), full_eight.index.to_u8());
    assert_eq!(incremental.carry.to_f32(), full_eight.carry.to_f32());
    assert_eq!(
        incremental.index_carry.to_f32(),
        full_eight.index_carry.to_f32()
    );
    assert_eq!(incremental.y.to_f32(), full_eight.y.to_f32()[7 * D..8 * D]);
    assert_eq!(
        &incremental.selected.to_i32()[..TOPK],
        &full_eight.selected.to_i32()[7 * TOPK..8 * TOPK]
    );
}
