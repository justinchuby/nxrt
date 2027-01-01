use super::*;

#[test]
fn block_quantized_moe_matches_dense_reference_topk_softmax() {
    let input: Vec<f32> = (0..H).map(|i| i as f32 / 16.0 - 1.0).collect();
    let fc1 = identity_projection([2, 4]);
    let fc2 = identity_projection([2, 2]);
    let actual = run(
        "identity",
        2,
        false,
        0,
        &input,
        &[0.0, 3.0f32.ln()],
        &fc1,
        H,
        &fc2,
        None,
    );
    let expected: Vec<f32> = input.iter().map(|value| value * 1.75).collect();
    assert_close(&actual, &expected);
}

#[test]
fn block_quantized_moe_topk_selects_the_highest_scoring_expert() {
    const EXPERTS: usize = 3;
    let input: Vec<f32> = (0..H).map(|i| i as f32 / 8.0 - 1.0).collect();
    let fc1 = packed_matrix(EXPERTS, H, |expert, output, input| {
        if output == input {
            [2, 4, 6][expert]
        } else {
            0
        }
    });
    let fc2 = packed_matrix(
        EXPERTS,
        H,
        |_, output, input| {
            if output == input { 2 } else { 0 }
        },
    );
    let actual = run_with_attrs_and_experts(
        &attrs("identity", 2, true, 0),
        EXPERTS,
        &input,
        &[4.0, -5.0, 3.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    let expert_zero_weight = 1.0 / (1.0 + (-1.0f32).exp());
    let expert_two_weight = 1.0 - expert_zero_weight;
    let expected: Vec<f32> = input
        .iter()
        .map(|value| value * (expert_zero_weight + 4.0 * expert_two_weight))
        .collect();
    assert_close(&actual, &expected);
}

#[test]
fn block_quantized_moe_router_weights_and_normalization_match_reference() {
    let input = vec![1.0f32; H];
    let fc1 = identity_projection([2, 4]);
    let fc2 = identity_projection([2, 2]);
    let unnormalized = run(
        "identity",
        2,
        false,
        0,
        &input,
        &[2.0, 1.0],
        &fc1,
        H,
        &fc2,
        Some(&[2.0, 1.0]),
    );
    let normalized = run(
        "identity",
        2,
        true,
        0,
        &input,
        &[2.0, 1.0],
        &fc1,
        H,
        &fc2,
        Some(&[2.0, 1.0]),
    );
    assert_close(&unnormalized, &[4.0; H]);
    assert_close(&normalized, &[4.0 / 3.0; H]);
}

#[test]
fn block_quantized_moe_silu_matches_dense_reference() {
    let input: Vec<f32> = (0..H).map(|i| i as f32 / 32.0 - 0.5).collect();
    let fc1 = identity_projection([2, 2]);
    let fc2 = identity_projection([2, 2]);
    let actual = run(
        "silu",
        1,
        true,
        0,
        &input,
        &[2.0, -2.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    let expected: Vec<f32> = input
        .iter()
        .map(|&value| value / (1.0 + (-value).exp()))
        .collect();
    assert_close(&actual, &expected);
}

#[test]
fn block_quantized_moe_relu_and_gelu_match_dense_reference() {
    let input: Vec<f32> = (0..H).map(|i| i as f32 / 8.0 - 2.0).collect();
    let fc1 = identity_projection([2, 2]);
    let fc2 = identity_projection([2, 2]);
    let relu = run(
        "relu",
        1,
        true,
        0,
        &input,
        &[3.0, -3.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    assert_close(
        &relu,
        &input.iter().map(|value| value.max(0.0)).collect::<Vec<_>>(),
    );

    let gelu = run(
        "gelu",
        1,
        true,
        0,
        &input,
        &[3.0, -3.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    let expected: Vec<f32> = input
        .iter()
        .map(|&value| {
            0.5 * value
                * (1.0 + (0.797_884_6_f32 * (value + 0.044_715 * value * value * value)).tanh())
        })
        .collect();
    assert_close(&gelu, &expected);
}

#[test]
fn block_quantized_moe_fused_swiglu_matches_dense_reference() {
    let input: Vec<f32> = (0..H).map(|i| i as f32 / 32.0 + 0.25).collect();
    let fc1 = packed_matrix(E, 2 * H, |_, output, input| {
        if output < H && output == input {
            2
        } else if output >= H && output - H == input {
            4
        } else {
            0
        }
    });
    let fc2 = identity_projection([2, 2]);
    let actual = run(
        "swiglu",
        1,
        true,
        2,
        &input,
        &[2.0, -2.0],
        &fc1,
        2 * H,
        &fc2,
        None,
    );
    let expected: Vec<f32> = input
        .iter()
        .map(|&value| 2.0 * value * value / (1.0 + (-value).exp()))
        .collect();
    assert_close(&actual, &expected);
}

#[test]
fn block_quantized_moe_swiglu_attributes_affect_dense_reference() {
    let input = vec![1.0f32; H];
    let fc1 = packed_matrix(E, 2 * H, |_, output, input| {
        if output < H && output == input {
            2
        } else if output >= H && output - H == input {
            4
        } else {
            0
        }
    });
    let fc2 = identity_projection([2, 2]);
    let default = run(
        "swiglu",
        1,
        true,
        2,
        &input,
        &[2.0, -2.0],
        &fc1,
        2 * H,
        &fc2,
        None,
    );
    let mut custom_attrs = attrs("swiglu", 1, true, 2);
    custom_attrs.extend([
        ("activation_alpha", Attribute::Float(2.0)),
        ("activation_beta", Attribute::Float(1.0)),
        ("swiglu_limit", Attribute::Float(0.5)),
    ]);
    let actual = run_with_attrs(&custom_attrs, &input, &[2.0, -2.0], &fc1, 2 * H, &fc2, None);
    let expected = 0.5 * (1.0 / (1.0 + (-1.0f32).exp())) * 1.5;
    assert_close(&actual, &[expected; H]);
    assert!(
        actual
            .iter()
            .zip(default)
            .any(|(&actual, default)| actual != default)
    );
}

#[test]
fn block_quantized_moe_is_bit_deterministic() {
    let input: Vec<f32> = (0..H).map(|i| i as f32 * 0.03125).collect();
    let fc1 = identity_projection([2, 4]);
    let fc2 = identity_projection([2, 2]);
    let first = run(
        "identity",
        2,
        true,
        0,
        &input,
        &[1.0, 1.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    let second = run(
        "identity",
        2,
        true,
        0,
        &input,
        &[1.0, 1.0],
        &fc1,
        H,
        &fc2,
        None,
    );
    assert_eq!(
        first
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        second
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn block_quantized_moe_manifest_counter_proves_dense_f32_expert_dispatch() {
    let before = BLOCK_QUANTIZED_MOE_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    let input = vec![1.0f32; H];
    let fc1 = identity_projection([2, 4]);
    let fc2 = identity_projection([2, 2]);

    let actual = run(
        "identity",
        1,
        true,
        0,
        &input,
        &[3.0, -3.0],
        &fc1,
        H,
        &fc2,
        None,
    );

    let after = BLOCK_QUANTIZED_MOE_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        after > before,
        "dispatch manifest counter must prove BlockQuantizedMoE ran the dense-f32 expert path"
    );
    assert_close(&actual, &[1.0; H]);
}

#[test]
fn block_quantized_moe_claim_gate_accepts_valid_and_omitted_optionals() {
    let (graph, node, shapes, dtypes) = claim_fixture();
    let ep = CpuExecutionProvider::new().unwrap();
    assert!(
        ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[])
            .is_supported()
    );
}

#[test]
fn block_quantized_moe_claim_gate_rejects_bad_dtype_format_and_arity() {
    let (graph, node, shapes, mut dtypes) = claim_fixture();
    let ep = CpuExecutionProvider::new().unwrap();
    dtypes[2] = DataType::Float32;
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("dtype"));

    let (mut graph, node, shapes, dtypes) = claim_fixture();
    graph.node_mut(node).attributes_mut().insert(
        "fc1_format".into(),
        Attribute::String(b"k3_unpublished".to_vec()),
    );
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("unsupported format"));

    let (mut graph, node, shapes, dtypes) = claim_fixture();
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("use_sparse_mixer".into(), Attribute::Int(0));
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(
        rejected
            .reason()
            .unwrap()
            .contains("not part of the BlockQuantizedMoE ABI")
    );

    let (mut graph, node, mut shapes, mut dtypes) = claim_fixture();
    graph.truncate_inputs(node, 4);
    shapes.truncate(4);
    dtypes.truncate(4);
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("5 to 9"));
}

#[test]
fn block_quantized_moe_claim_gate_rejects_static_optional_and_fc3_errors_with_symbolic_dims() {
    let inputs = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        Some((DataType::Float32, vec![E, H])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        Some((DataType::Float32, vec![E, H])),
        Some((DataType::Float32, vec![1, E])),
    ];
    let (graph, node) = model_node(
        &inputs,
        &with_fc3_format(attrs("swiglu", 1, false, 0), "mxfp4"),
    );
    let mut shapes: Vec<Shape> = inputs
        .iter()
        .map(|input| {
            input
                .as_ref()
                .map_or_else(Vec::new, |(_, shape)| static_shape(shape.iter().copied()))
        })
        .collect();
    shapes[0][0] = Dim::Symbolic(SymbolId(0));
    let dtypes = inputs
        .iter()
        .map(|input| {
            input
                .as_ref()
                .map_or(DataType::Undefined, |(dtype, _)| *dtype)
        })
        .collect::<Vec<_>>();
    let ep = CpuExecutionProvider::new().unwrap();

    shapes[3][1] = H.saturating_add(1).into();
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("fc1_experts_bias"));

    shapes[3][1] = H.into();
    shapes[6][1] = H.saturating_add(1).into();
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("fc3_experts_weights"));

    shapes[6][1] = H.into();
    shapes[8][1] = E.saturating_add(1).into();
    let rejected = ep.supports_op(graph.node(node), 1, &shapes, &dtypes, &[]);
    assert!(rejected.reason().unwrap().contains("router_weights"));
}

#[test]
fn mixed_fc1_fc2_formats_match_per_projection_dense_reference() {
    // Real GLM-5.2 UD-IQ1_S routed experts pack gate/up (fc1) at IQ1_S and
    // down (fc2) at IQ3_XXS — different qtypes AND block byte widths on the
    // same node. The frozen single-format v1 ABI could not represent this;
    // each projection must decode with its own format.
    const HID: usize = 256;
    let experts = 2usize;
    let fc1_format = BlockFormat::Iq1S;
    let fc2_format = BlockFormat::Iq3Xxs;
    assert_ne!(
        fc1_format.block_bytes(),
        fc2_format.block_bytes(),
        "fixture must exercise different block widths per projection"
    );

    let fc1 = packed_for_format(fc1_format, experts, HID, HID);
    let fc2 = packed_for_format(fc2_format, experts, HID, HID);

    let mut spec = attrs("identity", 1, true, 0);
    spec[0] = ("fc1_format", Attribute::String(b"iq1_s".to_vec()));
    spec[1] = ("fc2_format", Attribute::String(b"iq3_xxs".to_vec()));
    let shapes = vec![
        Some((DataType::Float32, vec![1, HID])),
        Some((DataType::Float32, vec![1, experts])),
        Some((
            DataType::Uint8,
            vec![experts, HID, 1, fc1_format.block_bytes()],
        )),
        None,
        Some((
            DataType::Uint8,
            vec![experts, HID, 1, fc2_format.block_bytes()],
        )),
        None,
        None,
        None,
    ];
    let (graph, node) = model_node(&shapes, &spec);
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).expect("valid mixed-format metadata");
    assert_eq!(formats.fc1, fc1_format);
    assert_eq!(formats.fc2, fc2_format);
    assert!(formats.fc3.is_none());

    let kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::default(),
    };

    let input_values: Vec<f32> = (0..HID)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let input = Owned::f32(&[1, HID], &input_values);
    let logits = Owned::f32(&[1, experts], &[4.0, -4.0]);
    let fc1_view = Owned::u8(&[experts, HID, 1, fc1_format.block_bytes()], &fc1);
    let fc2_view = Owned::u8(&[experts, HID, 1, fc2_format.block_bytes()], &fc2);
    let views = [
        input.view(),
        logits.view(),
        fc1_view.view(),
        TensorView::absent(DataType::Float32),
        fc2_view.view(),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Uint8),
        TensorView::absent(DataType::Float32),
    ];
    let mut output = Owned::f32(&[1, HID], &vec![0.0; HID]);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("execute mixed-format MoE");

    // Reference: expert 0 is the top-1 routed expert; decode each projection
    // with ITS OWN format from its own byte-exact expert bank derived from
    // the shared layout contract.
    let fc1_layout = ProjectionLayout::new(fc1_format, HID, HID, experts);
    let fc2_layout = ProjectionLayout::new(fc2_format, HID, HID, experts);
    let dense_fc1 = dequantize_expert_slice(
        fc1_format,
        &fc1[fc1_layout.expert_byte_range(0).unwrap()],
        HID,
        HID,
    )
    .unwrap();
    let dense_fc2 = dequantize_expert_slice(
        fc2_format,
        &fc2[fc2_layout.expert_byte_range(0).unwrap()],
        HID,
        HID,
    )
    .unwrap();
    let expected = run_expert_grouped(
        &input_values,
        1,
        &dense_fc1,
        None,
        &dense_fc2,
        None,
        None,
        None,
        HID,
        HID,
        HID,
        &attributes,
    )
    .expect("dense mixed-format reference");
    assert_close(&output.to_f32(), &expected);
}
