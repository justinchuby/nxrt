use super::*;

#[test]
fn mixed_unfused_gate_uses_independent_fc3_format() {
    // Unfused gated GLU: up (fc1), down (fc2) and the separate gate (fc3)
    // each carry an independent native qtype. Prove fc3 decodes with its
    // own format, not fc1's.
    const HID: usize = 256;
    let experts = 2usize;
    let fc1_format = BlockFormat::Iq1S; // up
    let fc2_format = BlockFormat::Iq3Xxs; // down
    let fc3_format = BlockFormat::Iq2Xxs; // gate — independent qtype
    let fc1 = packed_for_format(fc1_format, experts, HID, HID);
    let fc2 = packed_for_format(fc2_format, experts, HID, HID);
    let fc3 = packed_for_format(fc3_format, experts, HID, HID);

    let mut spec = attrs("swiglu", 1, true, 0);
    spec[0] = ("fc1_format", Attribute::String(b"iq1_s".to_vec()));
    spec[1] = ("fc2_format", Attribute::String(b"iq3_xxs".to_vec()));
    let spec = with_fc3_format(spec, "iq2_xxs");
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
        Some((
            DataType::Uint8,
            vec![experts, HID, 1, fc3_format.block_bytes()],
        )),
        None,
    ];
    let (graph, node) = model_node(&shapes, &spec);
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).expect("valid mixed gated metadata");
    assert_eq!(formats.fc1, fc1_format);
    assert_eq!(formats.fc2, fc2_format);
    assert_eq!(formats.fc3, Some(fc3_format));

    let kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::default(),
    };
    let input_values: Vec<f32> = (0..HID).map(|index| (index as f32) / 256.0 + 0.1).collect();
    let input = Owned::f32(&[1, HID], &input_values);
    let logits = Owned::f32(&[1, experts], &[4.0, -4.0]);
    let fc1_view = Owned::u8(&[experts, HID, 1, fc1_format.block_bytes()], &fc1);
    let fc2_view = Owned::u8(&[experts, HID, 1, fc2_format.block_bytes()], &fc2);
    let fc3_view = Owned::u8(&[experts, HID, 1, fc3_format.block_bytes()], &fc3);
    let views = [
        input.view(),
        logits.view(),
        fc1_view.view(),
        TensorView::absent(DataType::Float32),
        fc2_view.view(),
        TensorView::absent(DataType::Float32),
        fc3_view.view(),
        TensorView::absent(DataType::Float32),
    ];
    let mut output = Owned::f32(&[1, HID], &vec![0.0; HID]);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("execute mixed gated MoE");

    let fc1_layout = ProjectionLayout::new(fc1_format, HID, HID, experts);
    let fc2_layout = ProjectionLayout::new(fc2_format, HID, HID, experts);
    let fc3_layout = ProjectionLayout::new(fc3_format, HID, HID, experts);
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
    let dense_fc3 = dequantize_expert_slice(
        fc3_format,
        &fc3[fc3_layout.expert_byte_range(0).unwrap()],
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
        Some(&dense_fc3),
        None,
        HID,
        HID,
        HID,
        &attributes,
    )
    .expect("dense mixed gated reference");
    assert_close(&output.to_f32(), &expected);
}

#[test]
fn projection_layout_contract_is_byte_exact_and_rejects_tails() {
    // Byte offsets, per-row and per-expert strides all derive from one
    // contract, and expert banks tile the tensor with no gap/overlap.
    for (format, out, in_features) in [
        (BlockFormat::Iq1S, 3usize, 256usize),
        (BlockFormat::Iq3Xxs, 5, 512),
        (BlockFormat::Mxfp4, 4, 64),
        (BlockFormat::Iq4Nl, 2, 96),
    ] {
        let experts = 4usize;
        let layout = ProjectionLayout::new(format, out, in_features, experts);
        let blocks = in_features.div_ceil(format.qk());
        assert_eq!(
            layout.packed_shape(),
            [experts, out, blocks, format.block_bytes()]
        );
        assert_eq!(
            layout.row_stride_bytes().unwrap(),
            blocks * format.block_bytes()
        );
        assert_eq!(
            layout.expert_stride_bytes().unwrap(),
            out * blocks * format.block_bytes()
        );
        assert_eq!(
            layout.total_bytes().unwrap(),
            experts * out * blocks * format.block_bytes()
        );

        let stride = layout.expert_stride_bytes().unwrap();
        let mut prev_end = 0usize;
        for expert in 0..experts {
            let range = layout.expert_byte_range(expert).unwrap();
            assert_eq!(range.start, expert * stride);
            assert_eq!(range.end - range.start, stride);
            assert_eq!(range.start, prev_end, "expert banks must be contiguous");
            prev_end = range.end;
        }
        assert_eq!(
            prev_end,
            layout.total_bytes().unwrap(),
            "expert banks must cover the whole packed projection"
        );
    }

    for (format, width) in [(BlockFormat::Iq3Xxs, 257), (BlockFormat::Mxfp4, 33)] {
        let layout = ProjectionLayout::new(format, 2, width, 1);
        let error = validate_packed_shape(2, &layout.packed_shape(), layout).unwrap_err();
        assert!(error.to_string().contains("partial"));
    }
}

#[test]
fn projection_layout_rejects_overflowing_dimensions() {
    // Offset/stride arithmetic is checked; degenerate dimensions must error
    // rather than wrap and read out of bounds.
    let layout = ProjectionLayout::new(BlockFormat::Iq1S, usize::MAX, usize::MAX, usize::MAX);
    assert!(layout.expert_stride_bytes().is_err());
    assert!(layout.total_bytes().is_err());
    assert!(layout.expert_byte_range(0).is_err());
}

#[test]
fn glm52_native_formats_are_accepted_per_projection() {
    let shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        None,
        None,
    ];
    for native in ["q2_k", "q3_k", "q5_k", "q6_k", "q8_0"] {
        let mut fc1_spec = attrs("identity", 1, false, 0);
        fc1_spec[0] = ("fc1_format", Attribute::String(native.as_bytes().to_vec()));
        let (graph, node) = model_node(&shapes, &fc1_spec);
        validate_metadata(graph.node(node), None)
            .unwrap_or_else(|error| panic!("fc1 {native}: {error}"));

        let mut fc2_spec = attrs("identity", 1, false, 0);
        fc2_spec[1] = ("fc2_format", Attribute::String(native.as_bytes().to_vec()));
        let (graph, node) = model_node(&shapes, &fc2_spec);
        validate_metadata(graph.node(node), None)
            .unwrap_or_else(|error| panic!("fc2 {native}: {error}"));
    }
}

#[test]
fn fc3_format_wiring_mismatch_is_typed_rejected() {
    // fc3 weights wired but fc3_format attribute missing.
    let wired = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
    ];
    let (graph, node) = model_node(&wired, &attrs("swiglu", 1, false, 0));
    let err = validate_metadata(graph.node(node), None)
        .expect_err("wired fc3 without fc3_format must be rejected");
    assert!(err.to_string().contains("fc3_format"), "{err}");

    // fc3_format attribute present but fc3 weights not wired.
    let unwired = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        None,
        None,
    ];
    let (graph, node) = model_node(
        &unwired,
        &with_fc3_format(attrs("identity", 1, false, 0), "mxfp4"),
    );
    let err = validate_metadata(graph.node(node), None)
        .expect_err("fc3_format without wired fc3 must be rejected");
    assert!(
        err.to_string().contains("fc3_format is only valid"),
        "{err}"
    );
}

#[test]
fn streamed_fc_banks_match_owned_driver_bits_across_gates_zero_axes_and_dirty_reuse() {
    use super::super::super::moe::run_expert_projections;
    for format in [BlockFormat::Mxfp4, BlockFormat::Q8_0] {
        for (hidden, inter) in [(32, 64), (64, 32), (32, 0), (0, 32), (0, 0)] {
            for rows in [0, 1, 3] {
                for (activation, fusion, separate) in [
                    ("identity", 0, false),
                    ("silu", 0, false),
                    ("silu", 0, true),
                    ("swiglu", 0, true),
                    ("swiglu", 1, false),
                    ("swiglu", 2, false),
                ] {
                    let mut spec = attrs(activation, 1, true, fusion);
                    spec.extend([
                        ("activation_alpha", Attribute::Float(1.7)),
                        ("activation_beta", Attribute::Float(0.2)),
                        ("swiglu_limit", Attribute::Float(3.0)),
                    ]);
                    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
                    node.attributes.extend(
                        spec.into_iter()
                            .map(|(name, value)| (name.to_owned(), value)),
                    );
                    let attributes = MoeAttributes::from_block_quantized_node(&node).unwrap();
                    let fc1_size = if fusion == 0 { inter } else { 2 * inter };
                    let owner = |n, k: usize| {
                        Owned::u8(
                            &[1, n, k.div_ceil(format.qk()), format.block_bytes()],
                            &packed_for_format(format, 1, n, k),
                        )
                    };
                    let owners = [
                        owner(fc1_size, hidden),
                        owner(hidden, inter),
                        owner(inter, hidden),
                    ];
                    let views = owners.each_ref().map(Owned::view);
                    let fc1 = packed_projection(&views[0], format, 0, fc1_size, hidden, 1).unwrap();
                    let fc2 = packed_projection(&views[1], format, 0, hidden, inter, 1).unwrap();
                    let fc3 = separate.then(|| {
                        packed_projection(&views[2], format, 0, inter, hidden, 1).unwrap()
                    });
                    let bias = |n| {
                        (0..n)
                            .map(|i| {
                                if i == 0 {
                                    -0.0
                                } else {
                                    (i % 7) as f32 * 0.01 - 0.03
                                }
                            })
                            .collect::<Vec<_>>()
                    };
                    let b1 = bias(fc1_size);
                    let b2 = bias(hidden);
                    let b3 = bias(inter);
                    let input = (0..rows * hidden)
                        .map(|i| (i % 19) as f32 * 0.001 - 0.009)
                        .collect::<Vec<_>>();
                    let row_indices: Vec<_> = (0..rows).rev().collect();
                    let gathered: Vec<_> = row_indices
                        .iter()
                        .flat_map(|&row| input[row * hidden..(row + 1) * hidden].iter().copied())
                        .collect();
                    let plan =
                        PackedProjectionPlan::for_current_pool(ActivationArithmetic::Float32);
                    let max_decode = [(hidden, fc1_size), (inter, hidden), (hidden, inter)]
                        .into_iter()
                        .map(|(k, n)| plan.layout(rows, k, n).unwrap().bytes())
                        .max()
                        .unwrap();
                    let mut old_decode = vec![0.; max_decode / 4];
                    let expected = run_expert_projections(
                        &gathered,
                        rows,
                        &fc1,
                        Some(&b1),
                        &fc2,
                        Some(&b2),
                        fc3.as_ref(),
                        separate.then_some(b3.as_slice()),
                        &attributes,
                        |p, x, rows, bias| {
                            let mut output = vec![0.; rows * p.out_features];
                            plan.project(
                                p.format,
                                &p.source.owned()?,
                                x,
                                rows,
                                p.in_features,
                                p.out_features,
                                bias,
                                &mut ProjectionScratch::test_binding(&mut old_decode),
                                &mut output,
                            )?;
                            Ok(output)
                        },
                    )
                    .unwrap();
                    let [a, b] =
                        MoeWorkspace::bank_layouts(rows, hidden, inter, &attributes, separate)
                            .unwrap();
                    let layout = WorkspaceLayout::new([
                        std::alloc::Layout::array::<f32>(max_decode / 4).unwrap(),
                        a,
                        b,
                    ])
                    .unwrap();
                    let count = layout.bytes() / 4;
                    let mut backing = vec![91.0f32; count + 7];
                    for _ in 0..2 {
                        backing[..count].fill(f32::NAN);
                        let view = WorkspaceView::new(
                            DevicePtrMut(backing.as_mut_ptr().cast()),
                            layout.bytes(),
                        );
                        // SAFETY: this checked layout exclusively lends the
                        // live aligned Host prefix; guards are outside it.
                        let [mut decode, input_bank, projection_bank] = unsafe {
                            ProjectionScratch::bind_layout(
                                "block MoE bank test",
                                layout,
                                Some(view),
                            )
                        }
                        .unwrap();
                        let mut banks = MoeWorkspace {
                            input: input_bank,
                            projection: projection_bank,
                        };
                        let actual = banks
                            .run_expert_projections(
                                &input,
                                row_indices.iter().copied(),
                                &fc1,
                                Some(&b1),
                                &fc2,
                                Some(&b2),
                                fc3.as_ref(),
                                separate.then_some(b3.as_slice()),
                                &attributes,
                                |p, x, rows, bias, output| {
                                    plan.project(
                                        p.format,
                                        &p.source.owned()?,
                                        x,
                                        rows,
                                        p.in_features,
                                        p.out_features,
                                        bias,
                                        &mut decode,
                                        output,
                                    )
                                },
                            )
                            .unwrap();
                        assert_eq!(
                            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "{format:?}, rows={rows}, H={hidden}, I={inter}, activation={activation:?}, fusion={fusion}, separate={separate}"
                        );
                        assert!(backing[count..].iter().all(|&x| x == 91.));
                    }
                }
            }
        }
    }
}
