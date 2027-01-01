use super::*;

pub(super) fn quantize(
    weights_nk: &[f32],
    n: usize,
    k: usize,
    block_size: usize,
    asymmetric: bool,
) -> (Vec<u8>, Vec<f32>, Option<Vec<u8>>, Vec<f32>) {
    let blocks = k.div_ceil(block_size);
    let blob = block_size / 2;
    let mut packed = vec![0u8; n * blocks * blob];
    let mut scales = vec![0.0f32; n * blocks];
    let mut zps = vec![0u8; n * blocks.div_ceil(2)];
    let mut dequantized = vec![0.0f32; n * k];
    for row in 0..n {
        for block in 0..blocks {
            let start = block * block_size;
            let end = (start + block_size).min(k);
            let values = &weights_nk[row * k + start..row * k + end];
            let (scale, zp) = if asymmetric {
                let min = values.iter().copied().fold(f32::INFINITY, f32::min);
                let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let scale = ((max - min) / 15.0).max(1e-6);
                (scale, (-min / scale).round().clamp(0.0, 15.0) as u8)
            } else {
                let max_abs = values.iter().map(|value| value.abs()).fold(0.0, f32::max);
                ((max_abs / 7.0).max(1e-6), 8)
            };
            scales[row * blocks + block] = scale;
            if asymmetric {
                let byte = &mut zps[row * blocks.div_ceil(2) + block / 2];
                *byte |= zp << (4 * (block % 2));
            }
            for (offset, &value) in values.iter().enumerate() {
                let q = (value / scale + zp as f32).round().clamp(0.0, 15.0) as u8;
                packed[(row * blocks + block) * blob + offset / 2] |= q << (4 * (offset % 2));
                dequantized[row * k + start + offset] = (q as f32 - zp as f32) * scale;
            }
        }
    }
    (packed, scales, asymmetric.then_some(zps), dequantized)
}

pub(super) fn reference(a: &[f32], weights_nk: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; m * n];
    for row in 0..m {
        for column in 0..n {
            for depth in 0..k {
                output[row * n + column] += a[row * k + depth] * weights_nk[column * k + depth];
            }
        }
    }
    output
}

pub(super) fn dequantize_reference(
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    block_size: usize,
) -> Vec<f32> {
    let blocks = k.div_ceil(block_size);
    let blob_size = block_size / 2;
    let zp_row_bytes = blocks.div_ceil(2);
    let mut weights = vec![0.0; n * k];
    for output in 0..n {
        for depth in 0..k {
            let block = depth / block_size;
            let within_block = depth % block_size;
            let byte = packed[(output * blocks + block) * blob_size + within_block / 2];
            let q = if within_block.is_multiple_of(2) {
                byte & 0x0f
            } else {
                byte >> 4
            };
            let zero_point = zero_points.map_or(8, |points| {
                let byte = points[output * zp_row_bytes + block / 2];
                if block.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    byte >> 4
                }
            });
            weights[output * k + depth] =
                (q as f32 - zero_point as f32) * scales[output * blocks + block];
        }
    }
    weights
}

pub(super) fn quantize_2bit(
    weights_nk: &[f32],
    n: usize,
    k: usize,
    block_size: usize,
    asymmetric: bool,
) -> (Vec<u8>, Vec<f32>, Option<Vec<u8>>) {
    let blocks = k.div_ceil(block_size);
    let blob_size = block_size / 4;
    let mut packed = vec![0u8; n * blocks * blob_size];
    let mut scales = vec![0.0f32; n * blocks];
    let zero_point_row_size = blocks.div_ceil(4);
    let mut zero_points = vec![0u8; n * zero_point_row_size];
    for output in 0..n {
        for block in 0..blocks {
            let start = block * block_size;
            let end = (start + block_size).min(k);
            let values = &weights_nk[output * k + start..output * k + end];
            let (scale, zero_point) = if asymmetric {
                let minimum = values.iter().copied().fold(f32::INFINITY, f32::min);
                let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let scale = ((maximum - minimum) / 3.0).max(1e-6);
                (scale, (-minimum / scale).round().clamp(0.0, 3.0) as u8)
            } else {
                let maximum_absolute = values.iter().map(|value| value.abs()).fold(0.0, f32::max);
                (maximum_absolute.max(1e-6), 2)
            };
            scales[output * blocks + block] = scale;
            if asymmetric {
                zero_points[output * zero_point_row_size + block / 4] |=
                    zero_point << (2 * (block % 4));
            }
            for (offset, &value) in values.iter().enumerate() {
                let q = (value / scale + zero_point as f32).round().clamp(0.0, 3.0) as u8;
                packed[(output * blocks + block) * blob_size + offset / 4] |=
                    q << (2 * (offset % 4));
            }
        }
    }
    (packed, scales, asymmetric.then_some(zero_points))
}

pub(super) fn dequantize_2bit_reference(
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    block_size: usize,
) -> Vec<f32> {
    let blocks = k.div_ceil(block_size);
    let blob_size = block_size / 4;
    let zero_point_row_size = blocks.div_ceil(4);
    let mut dequantized = vec![0.0f32; n * k];
    for output in 0..n {
        for depth in 0..k {
            let block = depth / block_size;
            let within_block = depth % block_size;
            let byte = packed[(output * blocks + block) * blob_size + within_block / 4];
            let q = (byte >> (2 * (within_block % 4))) & 0x03;
            let zero_point = zero_points.map_or(2, |points| {
                (points[output * zero_point_row_size + block / 4] >> (2 * (block % 4))) & 0x03
            });
            dequantized[output * k + depth] =
                (q as f32 - zero_point as f32) * scales[output * blocks + block];
        }
    }
    dequantized
}

pub(super) fn run_direct_2bit_parity_case(
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
    asymmetric: bool,
    scale_dtype: DataType,
) {
    let activations: Vec<f32> = (0..m * k)
        .map(|index| ((index * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|index| ((index * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let (packed, scales, zero_points) = quantize_2bit(&weights, n, k, block_size, asymmetric);
    let reference_scales: Vec<f32> = match scale_dtype {
        DataType::Float32 => scales.clone(),
        DataType::Float16 => scales
            .iter()
            .map(|&scale| half::f16::from_f32(scale).to_f32())
            .collect(),
        _ => unreachable!(),
    };
    let dequantized = dequantize_2bit_reference(
        &packed,
        &reference_scales,
        zero_points.as_deref(),
        n,
        k,
        block_size,
    );
    let expected = reference(&activations, &dequantized, m, k, n);
    let blocks = k.div_ceil(block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.bits = 2;
    kernel.set_constant_inputs(&[false, true, true, true, false]);

    let activation = Owned::f32(&[m, k], &activations);
    let packed = Owned::u8(&[n, blocks, block_size / 4], &packed);
    let scales = match scale_dtype {
        DataType::Float32 => Owned::f32(&[n, blocks], &scales),
        DataType::Float16 => Owned::f16(&[n, blocks], &scales),
        _ => unreachable!(),
    };
    let zero_points = zero_points.map(|points| Owned::u8(&[n, (blocks * 2).div_ceil(8)], &points));
    let mut output = Owned::zeros_f32(&[m, n]);
    if let Some(zero_points) = &zero_points {
        kernel
            .execute_prepared(
                &[
                    activation.view(),
                    packed.view(),
                    scales.view(),
                    zero_points.view(),
                ],
                &mut [output.view_mut()],
            )
            .unwrap();
    } else {
        kernel
            .execute_prepared(
                &[activation.view(), packed.view(), scales.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
    }

    assert_close(&output.to_f32(), &expected);
    assert_eq!(
        kernel.native_packs.packed_nbits_weight.get().is_some(),
        scale_dtype != DataType::Float32,
        "bits=2 must borrow wire operands, caching only required conversions"
    );
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "bits=2 direct decode must not materialize an f32 weight matrix"
    );
}

pub(super) fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "index {index}: actual={actual}, expected={expected}"
        );
    }
}

pub(super) fn assert_int8_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 0.05 + 0.05 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: actual={actual}, expected={expected}, tolerance={tolerance}"
        );
    }
}

pub(super) fn assert_qai8dxp_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 0.12 + 0.10 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: actual={actual}, expected={expected}, tolerance={tolerance}"
        );
    }
}

pub(super) fn run_decode_case(
    activations: &[f32],
    packed: &[u8],
    scales: &[f32],
    n: usize,
    block_size: usize,
    accuracy_level: Option<i64>,
) -> Vec<f32> {
    let k = activations.len();
    let blocks = k.div_ceil(block_size);
    let (mut graph, node) = model_node(
        &[1, k],
        &[n, blocks, block_size / 2],
        &[n, blocks],
        None,
        &[1, n],
        k,
        n,
        block_size,
    );
    if let Some(level) = accuracy_level {
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("accuracy_level".into(), Attribute::Int(level));
    }
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let a = Owned::f32(&[1, k], activations);
    let b = Owned::u8(&[n, blocks, block_size / 2], packed);
    let scales = Owned::f32(&[n, blocks], scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    y.to_f32()
}

/// [`run_decode_case`] with an explicit zero-point tensor.
///
/// `run_decode_case` passes `None` for zero points, so a fixture quantized
/// asymmetrically silently runs against ONNX's default of 8 and disagrees
/// with its own dequantized reference. Anything asserting asymmetric
/// numerics has to go through here.
pub(super) fn run_decode_case_zp(
    activations: &[f32],
    packed: &[u8],
    scales: &[f32],
    zero_points: &[u8],
    n: usize,
    block_size: usize,
    accuracy_level: Option<i64>,
) -> Vec<f32> {
    let k = activations.len();
    let blocks = k.div_ceil(block_size);
    let zero_point_shape = [n * blocks.div_ceil(2)];
    let (mut graph, node) = model_node(
        &[1, k],
        &[n, blocks, block_size / 2],
        &[n, blocks],
        Some(&zero_point_shape),
        &[1, n],
        k,
        n,
        block_size,
    );
    if let Some(level) = accuracy_level {
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("accuracy_level".into(), Attribute::Int(level));
    }
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let a = Owned::f32(&[1, k], activations);
    let b = Owned::u8(&[n, blocks, block_size / 2], packed);
    let scales = Owned::f32(&[n, blocks], scales);
    let points = Owned::u8(&zero_point_shape, zero_points);
    let mut y = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), points.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    y.to_f32()
}

pub(super) fn accuracy4_model(m: usize, k: usize, n: usize, block_size: usize) -> (Graph, NodeId) {
    let blocks = k.div_ceil(block_size);
    let (mut graph, node) = model_node(
        &[m, k],
        &[n, blocks, block_size / 2],
        &[n, blocks],
        None,
        &[m, n],
        k,
        n,
        block_size,
    );
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("accuracy_level".into(), Attribute::Int(4));
    let proto = encode_model_proto(&Model::new(&graph)).expect("IR model must encode to ONNX");
    let attribute = &proto.graph.as_ref().unwrap().node[0].attribute;
    assert!(
        attribute
            .iter()
            .any(|attr| attr.name == "accuracy_level" && attr.i == Some(4))
    );
    (graph, node)
}

pub(super) fn run_accuracy4_case(m: usize, k: usize, n: usize, block_size: usize) {
    let a_values: Vec<f32> = (0..m * k)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let expected = reference(&a_values, &dequantized, m, k, n);
    let (graph, node) = accuracy4_model(m, k, n, block_size);
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let a = Owned::f32(&[m, k], &a_values);
    let b = Owned::u8(&[n, k.div_ceil(block_size), block_size / 2], &packed);
    let scales = Owned::f32(&[n, k.div_ceil(block_size)], &scales);
    let mut y = Owned::zeros_f32(&[m, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert_int8_close(&y.to_f32(), &expected);
}

pub(super) fn rmse(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let sum: f32 = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e) * (a - e))
        .sum();
    (sum / actual.len() as f32).sqrt()
}

/// Fake-quantize `activations` to int8 the way the CompInt8 path does, then
/// dequantize, so the resulting matmul against the f32-dequantized weights
/// isolates the *activation* quantization error. `per_block == false`
/// reproduces the old single-per-row scale (one outlier inflates the whole
/// row); `per_block == true` is the ORT/MLAS scheme this fix adopts.
pub(super) fn activation_quant_oracle(
    activations: &[f32],
    dequantized: &[f32],
    k: usize,
    n: usize,
    block_size: usize,
    per_block: bool,
) -> Vec<f32> {
    let mut hat = activations.to_vec();
    if per_block {
        for block in 0..k.div_ceil(block_size) {
            let start = block * block_size;
            let end = (start + block_size).min(k);
            let max_abs = activations[start..end]
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f32::max);
            if max_abs == 0.0 {
                continue;
            }
            let scale = max_abs / 127.0;
            for i in start..end {
                hat[i] = (activations[i] / scale).round().clamp(-127.0, 127.0) * scale;
            }
        }
    } else {
        let max_abs = activations.iter().map(|v| v.abs()).fold(0.0, f32::max);
        let scale = max_abs / 127.0;
        for value in hat.iter_mut() {
            *value = (*value / scale).round().clamp(-127.0, 127.0) * scale;
        }
    }
    reference(&hat, dequantized, 1, k, n)
}

/// Round-trip quantize `weights_nk` ([N, K], row-major) to 8-bit blocks the
/// way ORT's `MatMulNBits` stores them (LSB-first, one byte per weight, one
/// scale per K block, an optional one-byte-per-block uint8 zero point).
/// Returns the packed bytes, scales, optional zero points, and the exact f32
/// dequantization (`(q - zp) * scale`) so a test can build the same oracle
/// the kernel's `dequantize_weight` reconstructs.
pub(super) fn quantize_8bit(
    weights_nk: &[f32],
    n: usize,
    k: usize,
    block_size: usize,
    asymmetric: bool,
) -> (Vec<u8>, Vec<f32>, Option<Vec<u8>>, Vec<f32>) {
    let blocks = k.div_ceil(block_size);
    let blob = block_size; // 8 bits -> one byte per weight
    let mut packed = vec![0u8; n * blocks * blob];
    let mut scales = vec![0.0f32; n * blocks];
    let mut zps = vec![128u8; n * blocks];
    let mut dequantized = vec![0.0f32; n * k];
    for row in 0..n {
        for block in 0..blocks {
            let start = block * block_size;
            let end = (start + block_size).min(k);
            let values = &weights_nk[row * k + start..row * k + end];
            let (scale, zp) = if asymmetric {
                let min = values.iter().copied().fold(f32::INFINITY, f32::min);
                let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let scale = ((max - min) / 255.0).max(1e-6);
                (scale, (-min / scale).round().clamp(0.0, 255.0) as u8)
            } else {
                let max_abs = values.iter().map(|value| value.abs()).fold(0.0, f32::max);
                ((max_abs / 127.0).max(1e-6), 128u8)
            };
            scales[row * blocks + block] = scale;
            zps[row * blocks + block] = zp;
            for (offset, &value) in values.iter().enumerate() {
                let q = (value / scale + zp as f32).round().clamp(0.0, 255.0) as u8;
                packed[(row * blocks + block) * blob + offset] = q;
                dequantized[row * k + start + offset] = (q as f32 - zp as f32) * scale;
            }
        }
    }
    (packed, scales, asymmetric.then_some(zps), dequantized)
}

#[allow(clippy::needless_range_loop)]
pub(super) fn bits8_n16_i16_reference(
    activation: &[f32],
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    block_size: usize,
) -> Vec<f32> {
    let blocks = k.div_ceil(block_size);
    let group = 32usize;
    let groups = k.div_ceil(group);
    let mut quantized = vec![0i16; k];
    let mut group_scales = vec![0.0f32; groups];
    for g in 0..groups {
        let start = g * group;
        let end = (start + group).min(k);
        group_scales[g] = quantize_block_i16(&activation[start..end], &mut quantized[start..end]);
    }
    let mut output = vec![0.0f32; n];
    for column in 0..n {
        for block in 0..blocks {
            let block_start = block * block_size;
            let block_end = (block_start + block_size).min(k);
            let zp = zero_points.map_or(128u8, |points| points[column * blocks + block]);
            let scale = scales[column * blocks + block];
            let block_sum: f32 = activation[block_start..block_end].iter().sum();
            let mut product = 0.0f32;
            for g in block_start / group..block_end.div_ceil(group) {
                let start = (g * group).max(block_start);
                let end = ((g + 1) * group).min(block_end);
                let dot: i32 = (start..end)
                    .map(|depth| {
                        let q =
                            packed[(column * blocks + block) * block_size + (depth - block_start)];
                        q as i32 * quantized[depth] as i32
                    })
                    .sum();
                product += group_scales[g] * dot as f32;
            }
            output[column] += scale * product - scale * zp as f32 * block_sum;
        }
    }
    output
}

/// Whether the executed 8-bit `m == 1` route quantizes the activations to
/// int8, and therefore cannot be held to the fp32 oracle's tolerance.
///
/// `accuracy_level` mirrors the production gate: int8 activation compute is
/// ONNX CompInt8 and is only reachable at `accuracy_level == 4`, so at
/// every other level this returns `false` and the fp32 tolerance applies.
pub(super) fn bits8_int8_activation_active_for_test(
    accuracy_level: i64,
    block_size: usize,
) -> bool {
    if accuracy_level != 4 {
        return false;
    }
    let dot_kernel = selected_dot_kernel();
    dot_kernel.uses_kai_sdot_direct(8, block_size)
}

/// Run the real end-to-end `MatMulNBits` kernel (`execute`) for an 8-bit,
/// block-128 weight -- the exact path Qwen3-0.6B CPU int8 decode and prefill
/// take (`dequantize_weight` -> `gemv_nk` for M=1, `-> gemm` for M>1). The
/// output must track an independent dequantize-to-f32 oracle to near-float
/// precision AND, crucially for greedy token selection, pick the SAME argmax
/// in every row. This pins the 8-bit block-128 route that previously had no
/// end-to-end execute-level oracle coverage.
pub(super) fn run_8bit_execute(
    n: usize,
    k: usize,
    block_size: usize,
    m: usize,
    asymmetric: bool,
    activations: &[f32],
    weights_nk: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let blocks = k.div_ceil(block_size);
    let (packed, scales, zps, dequantized) =
        quantize_8bit(weights_nk, n, k, block_size, asymmetric);

    let zp_shape = zps.as_ref().map(|_| vec![n, blocks]);
    let (graph, node) = model_node(
        &[m, k],
        &[n, blocks, block_size],
        &[n, blocks],
        zp_shape.as_deref(),
        &[m, n],
        k,
        n,
        block_size,
    );
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(8));
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("bits=8 block-128 kernel must build");

    let a = Owned::f32(&[m, k], activations);
    let b = Owned::u8(&[n, blocks, block_size], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    let zp_owned = zps.as_ref().map(|z| Owned::u8(&[n, blocks], z));
    let mut inputs = vec![a.view(), b.view(), scales_tensor.view()];
    if let Some(zp) = zp_owned.as_ref() {
        inputs.push(zp.view());
    }
    let mut y = Owned::zeros_f32(&[m, n]);
    kernel
        .execute_prepared(&inputs, &mut [y.view_mut()])
        .expect("8-bit block-128 execute must succeed");

    let oracle = reference(activations, &dequantized, m, k, n);
    (y.to_f32(), oracle)
}

/// Run the 8-bit `execute` path at an explicit `accuracy_level` and return
/// the largest absolute deviation from a float64 dequantize-and-reduce
/// oracle.
///
/// float64, not the usual f32 `reference`, because the quantity under test
/// here *is* the reduction's precision: an f32 oracle carries its own
/// ~1e-4 of rounding at this K and would mask the effect entirely.
pub(super) fn bits8_m1_max_abs_error_at(
    accuracy_level: i64,
    n: usize,
    k: usize,
    block_size: usize,
) -> f32 {
    // One large value per block and many small ones: a per-block int16
    // activation scale is set by the large value, so every small value is
    // quantized coarsely. This is the shape of real decode activations
    // (a few outlier channels) and it is where a 16-bit activation loses
    // most, which is what makes this test sensitive rather than lucky.
    let activations: Vec<f32> = (0..k)
        .map(|i| {
            if i % block_size == 0 {
                18.0
            } else {
                (i as f32 * 0.031 + 0.7).sin() * 0.05
            }
        })
        .collect();
    let weights_nk: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.0091).sin() * 1.2 + (i as f32 * 0.0003).cos() * 0.5)
        .collect();
    let blocks = k.div_ceil(block_size);
    let (packed, scales, _, dequantized) = quantize_8bit(&weights_nk, n, k, block_size, false);
    let (graph, node) = model_node(
        &[1, k],
        &[n, blocks, block_size],
        &[n, blocks],
        None,
        &[1, n],
        k,
        n,
        block_size,
    );
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(8));
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("accuracy_level".into(), Attribute::Int(accuracy_level));
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("bits=8 kernel must build");
    let a = Owned::f32(&[1, k], &activations);
    let b = Owned::u8(&[n, blocks, block_size], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales_tensor.view()],
            &mut [y.view_mut()],
        )
        .expect("8-bit execute must succeed");
    let out = y.to_f32();
    (0..n)
        .map(|column| {
            let oracle: f64 = (0..k)
                .map(|i| activations[i] as f64 * dequantized[column * k + i] as f64)
                .sum();
            (out[column] as f64 - oracle).abs() as f32
        })
        .fold(0.0f32, f32::max)
}

pub(super) fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}
