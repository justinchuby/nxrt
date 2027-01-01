use super::*;

#[test]
fn nonconstant_fc3_matches_dense_reference_for_unfused_gated_activations() {
    let experts = E;
    let input_values: Vec<f32> = (0..H).map(|i| i as f32 / 32.0 + 0.25).collect();
    let logits_values = [4.0, -4.0];
    let fc1_values = identity_projection([2, 4]);
    let fc2_values = identity_projection([2, 2]);
    let fc3_values = identity_projection([4, 6]);

    for activation in ["swiglu", "silu"] {
        let shapes = vec![
            Some((DataType::Float32, vec![1, H])),
            Some((DataType::Float32, vec![1, experts])),
            Some((DataType::Uint8, vec![experts, H, 1, 17])),
            None,
            Some((DataType::Uint8, vec![experts, H, 1, 17])),
            None,
            Some((DataType::Uint8, vec![experts, H, 1, 17])),
            None,
        ];
        let attributes_spec = with_fc3_format(attrs(activation, 1, true, 0), "mxfp4");
        let (graph, node) = model_node(&shapes, &attributes_spec);
        let ValidatedMetadata {
            attributes,
            formats,
            ..
        } = validate_metadata(graph.node(node), None).expect("valid gated MoE metadata");
        let mut kernel = BlockQuantizedMoEKernel {
            arithmetic: ActivationArithmetic::Float32,
            attributes,
            formats,
            constant_inputs: [false; 9],
            weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
            prepared_projection: std::cell::Cell::new(None),
            weight_cache: WeightCache::default(),
        };
        kernel.set_constant_inputs(&[false, false, true, false, true, false, false, false]);
        assert!(
            !kernel.constant_inputs[6],
            "fc3 must remain a runtime input"
        );

        let input = Owned::f32(&[1, H], &input_values);
        let logits = Owned::f32(&[1, experts], &logits_values);
        let fc1 = Owned::u8(&[experts, H, 1, 17], &fc1_values);
        let fc2 = Owned::u8(&[experts, H, 1, 17], &fc2_values);
        let fc3 = Owned::u8(&[experts, H, 1, 17], &fc3_values);
        let views = [
            input.view(),
            logits.view(),
            fc1.view(),
            TensorView::absent(DataType::Float32),
            fc2.view(),
            TensorView::absent(DataType::Float32),
            fc3.view(),
            TensorView::absent(DataType::Float32),
        ];
        let mut output = Owned::f32(&[1, H], &[0.0; H]);
        kernel
            .execute_prepared(&views, &mut [output.view_mut()])
            .expect("execute gated BlockQuantizedMoE with runtime fc3");

        let expert_bytes = H * 17;
        let dense_fc1 =
            dequantize_expert_slice(formats.fc1, &fc1_values[..expert_bytes], H, H).unwrap();
        let dense_fc2 =
            dequantize_expert_slice(formats.fc2, &fc2_values[..expert_bytes], H, H).unwrap();
        let dense_fc3 = dequantize_expert_slice(
            formats.fc3.expect("fc3_format present for gated path"),
            &fc3_values[..expert_bytes],
            H,
            H,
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
            H,
            H,
            H,
            &attributes,
        )
        .expect("dense gated MoE reference");
        assert_close(&output.to_f32(), &expected);
    }
}

#[test]
fn zero_budget_streaming_reads_fresh_and_strided_expert_bytes() {
    let shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, true, 0));
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).unwrap();
    let mut kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::with_limit(0),
    };
    kernel.set_constant_inputs(&[false, false, true, false, true]);
    let values = (0..H).map(|i| i as f32 / 32. + 0.25).collect::<Vec<_>>();
    let input = Owned::f32(&[1, H], &values);
    let logits = Owned::f32(&[1, E], &[4., -4.]);
    let packed = identity_projection([2, 2]);
    let mut fc1 = Owned::u8(&[E, H, 1, 17], &packed);
    let fc2 = Owned::u8(&[E, H, 1, 17], &packed);
    for changed in [false, true] {
        if changed {
            // SAFETY: this mutable view owns the same live Uint8 allocation;
            // all immutable input views from the previous call are dropped.
            unsafe {
                *fc1.view_mut().data_ptr_mut::<u8>().add(1) = 4;
            }
        }
        let views = [
            input.view(),
            logits.view(),
            fc1.view(),
            TensorView::absent(DataType::Float32),
            fc2.view(),
        ];
        let mut output = Owned::f32(&[1, H], &[0.; H]);
        kernel
            .execute_prepared(&views, &mut [output.view_mut()])
            .unwrap();
        let mut expected = values.clone();
        if changed {
            expected[0] *= 2.;
        }
        assert_close(&output.to_f32(), &expected);
    }
    let mut padded = packed.iter().flat_map(|&b| [b, 0xa5]).collect::<Vec<_>>();
    padded[2] = 4;
    let shape = [E, H, 1, 17];
    let strides = nxrt_ir::compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides")
        .into_iter()
        .map(|stride| stride * 2)
        .collect::<Vec<_>>();
    let strided = TensorView::new(
        nxrt_ep_api::DevicePtr(padded.as_ptr().cast()),
        DataType::Uint8,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let views = [
        input.view(),
        logits.view(),
        strided,
        TensorView::absent(DataType::Float32),
        fc2.view(),
    ];
    let mut output = Owned::f32(&[1, H], &[0.; H]);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .unwrap();
    let mut expected = values.clone();
    expected[0] *= 2.;
    assert_close(&output.to_f32(), &expected);
    assert_eq!(kernel.weight_cache.activity(), (0, 0));
    for identity in &kernel.weight_identities {
        assert_eq!(identity.stats(), (0, 0));
    }
}

#[test]
fn provider_moe_factories_share_atomic_projection_group_grants() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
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
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, false, 0));
    let bytes = (2 * H * H * 4) as u64;
    let governor = MemoryLedger::new(LeaseLedger::new(0, bytes, 0));
    let provider = CpuExecutionProvider::with_resources(
        crate::CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
            crate::CpuWeightCacheLimits {
                dense_bytes: bytes as usize,
                ..Default::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    let mut first = provider.get_kernel(graph.node(node), &[], 1).unwrap();
    let mut second = provider.get_kernel(graph.node(node), &[], 1).unwrap();
    first.set_constant_inputs(&[false, false, true, false, true]);
    second.set_constant_inputs(&[false, false, true, false, true]);
    let input = Owned::f32(&[1, H], &[0.125; H]);
    let logits = Owned::f32(&[1, E], &[4., -4.]);
    let fc1 = Owned::u8(&[E, H, 1, 17], &identity_projection([2, 4]));
    let fc2 = Owned::u8(&[E, H, 1, 17], &identity_projection([2, 2]));
    let views = [
        input.view(),
        logits.view(),
        fc1.view(),
        TensorView::absent(DataType::Float32),
        fc2.view(),
    ];
    let mut expected = Owned::zeros_f32(&[1, H]);
    let mut actual = Owned::zeros_f32(&[1, H]);
    first
        .execute_prepared(&views, &mut [expected.view_mut()])
        .unwrap();
    assert_eq!(
        governor.used(Tier::Host),
        bytes,
        "both projection buffers retain their exact slices"
    );
    let concrete = first
        .as_any()
        .downcast_ref::<BlockQuantizedMoEKernel>()
        .unwrap();
    let mut active = Vec::new();
    for (index, slot) in [(0, 2), (1, 4)] {
        let resolved = concrete.weight_identities[index]
            .resolve(
                &views[slot],
                BlockFormat::Mxfp4,
                H,
                H,
                (index + 1) as u8,
                Some(0),
                || PackedByteSource::expert(OP, &views[slot], 0)?.digest(),
            )
            .unwrap();
        active.push(concrete.weight_cache.test_get(&resolved).unwrap());
    }
    second
        .execute_prepared(&views, &mut [actual.view_mut()])
        .unwrap();
    assert_eq!(actual.bytes, expected.bytes);
    assert_eq!(
        governor.used(Tier::Host),
        bytes,
        "second expert kernel must stream rather than claim another full grant"
    );
    assert_eq!(
        second
            .as_any()
            .downcast_ref::<BlockQuantizedMoEKernel>()
            .unwrap()
            .weight_cache
            .stats(),
        (0, 0),
        "the refused complete group must build neither projection"
    );
    drop(first);
    assert_eq!(
        governor.used(Tier::Host),
        bytes,
        "active projection Arcs retain their grants after kernel drop"
    );
    drop(active);
    assert_eq!(governor.used(Tier::Host), 0);
    second
        .execute_prepared(&views, &mut [actual.view_mut()])
        .unwrap();
    assert_eq!(actual.bytes, expected.bytes);
    assert_eq!(governor.used(Tier::Host), bytes);
    drop(provider);
    drop(second);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn streamed_experts_preserve_grouped_routing_mixed_formats_biases_and_gates() {
    let formats = [
        "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ];
    let cases = [
        ("identity", 0, false),
        ("relu", 0, false),
        ("gelu", 0, false),
        ("silu", 0, false),
        ("silu", 0, true),
        ("swiglu", 0, true),
        ("swiglu", 1, false),
        ("swiglu", 2, false),
    ];
    let (rows, hidden, inter, experts) = (3, 256, 256, 2);
    for (case, (activation, fusion, has_fc3)) in cases.into_iter().enumerate() {
        let fc1_size = if fusion != 0 { 2 * inter } else { inter };
        let f1 = BlockFormat::parse(formats[case]).unwrap();
        let f2 = BlockFormat::parse(formats[case + 5]).unwrap();
        let f3 = BlockFormat::parse(formats[(case + 10) % formats.len()]).unwrap();
        let mut spec = attrs(activation, 2, true, fusion);
        spec[0] = (
            "fc1_format",
            Attribute::String(formats[case].as_bytes().to_vec()),
        );
        spec[1] = (
            "fc2_format",
            Attribute::String(formats[case + 5].as_bytes().to_vec()),
        );
        if has_fc3 {
            spec = with_fc3_format(spec, formats[(case + 10) % formats.len()]);
        }
        let l1 = ProjectionLayout::new(f1, fc1_size, hidden, experts);
        let l2 = ProjectionLayout::new(f2, hidden, inter, experts);
        let l3 = ProjectionLayout::new(f3, inter, hidden, experts);
        let shapes = vec![
            Some((DataType::Float32, vec![rows, hidden])),
            Some((DataType::Float32, vec![rows, experts])),
            Some((DataType::Uint8, l1.packed_shape().to_vec())),
            Some((DataType::Float32, vec![experts, fc1_size])),
            Some((DataType::Uint8, l2.packed_shape().to_vec())),
            Some((DataType::Float32, vec![experts, hidden])),
            has_fc3.then(|| (DataType::Uint8, l3.packed_shape().to_vec())),
            has_fc3.then(|| (DataType::Float32, vec![experts, inter])),
            Some((DataType::Float32, vec![rows, experts])),
        ];
        let (graph, node) = model_node(&shapes, &spec);
        let ValidatedMetadata {
            attributes,
            formats,
            ..
        } = validate_metadata(graph.node(node), None).unwrap();
        let make_kernel = |budget| {
            let mut kernel = BlockQuantizedMoEKernel {
                arithmetic: ActivationArithmetic::Float32,
                attributes,
                formats,
                constant_inputs: [false; 9],
                weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
                prepared_projection: std::cell::Cell::new(None),
                weight_cache: WeightCache::with_limit(budget),
            };
            kernel.set_constant_inputs(&[false, false, true, false, true, false, has_fc3]);
            kernel
        };
        let dense_bytes =
            (fc1_size * hidden + hidden * inter + if has_fc3 { inter * hidden } else { 0 }) * 4;
        let reference = make_kernel(dense_bytes);
        let streamed = make_kernel(dense_bytes - 1);
        let governor = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new(0, (dense_bytes - 1) as u64, 0),
        );
        let memory = crate::DerivedWeightMemory::governed(
            &governor,
            nxrt_memory_governor::HolderId::new(13),
        )
        .unwrap();
        let mut denied = make_kernel(dense_bytes);
        denied.weight_cache = WeightCache::with_limit_and_memory(dense_bytes, memory);
        let input = Owned::f32(
            &[rows, hidden],
            &(0..rows * hidden)
                .map(|i| (i % 17) as f32 / 1000. - 0.008)
                .collect::<Vec<_>>(),
        );
        let logits = Owned::f32(&[rows, experts], &[2., 1., 0., 3., -1., 2.]);
        let router = Owned::f32(&[rows, experts], &[0.2, 0.8, 0.4, 0.6, 0.75, 0.25]);
        let w1 = Owned::u8(
            &l1.packed_shape(),
            &packed_for_format(f1, experts, fc1_size, hidden),
        );
        let w2 = Owned::u8(
            &l2.packed_shape(),
            &packed_for_format(f2, experts, hidden, inter),
        );
        let w3 = has_fc3.then(|| {
            Owned::u8(
                &l3.packed_shape(),
                &packed_for_format(f3, experts, inter, hidden),
            )
        });
        let bias = |width| {
            Owned::f32(
                &[experts, width],
                &(0..experts * width)
                    .map(|i| (i % 7) as f32 / 100.)
                    .collect::<Vec<_>>(),
            )
        };
        let b1 = bias(fc1_size);
        let b2 = bias(hidden);
        let b3 = has_fc3.then(|| bias(inter));
        let views = [
            input.view(),
            logits.view(),
            w1.view(),
            b1.view(),
            w2.view(),
            b2.view(),
            w3.as_ref()
                .map_or_else(|| TensorView::absent(DataType::Uint8), Owned::view),
            b3.as_ref()
                .map_or_else(|| TensorView::absent(DataType::Float32), Owned::view),
            router.view(),
        ];
        let oracle = super::super::numerical::Oracle::new(
            &input,
            &router,
            [Some(&w1), Some(&w2), w3.as_ref()],
            [Some(&b1), Some(&b2), b3.as_ref()],
            [l1, l2, l3],
            nxrt_ir::moe::MoeActivationAttributes {
                activation: match activation {
                    "identity" => nxrt_ir::moe::Activation::Identity,
                    "relu" => nxrt_ir::moe::Activation::Relu,
                    "gelu" => nxrt_ir::moe::Activation::Gelu,
                    "silu" => nxrt_ir::moe::Activation::Silu,
                    "swiglu" => nxrt_ir::moe::Activation::Swiglu,
                    _ => unreachable!(),
                },
                swiglu_fusion: fusion,
                activation_alpha: 1.,
                activation_beta: 0.,
                swiglu_limit: f32::MAX,
            },
        );
        for iteration in 0..2 {
            let mut expected = Owned::f32(&[rows, hidden], &vec![0.; rows * hidden]);
            let mut actual = Owned::f32(&[rows, hidden], &vec![0.; rows * hidden]);
            let trace = crate::kernels::moe::numerical_trace::Trace::start();
            reference
                .execute_prepared(&views, &mut [expected.view_mut()])
                .unwrap();
            let dense_trace = trace.finish();
            let trace = crate::kernels::moe::numerical_trace::Trace::start();
            streamed
                .execute_prepared(&views, &mut [actual.view_mut()])
                .unwrap();
            let streamed_trace = trace.finish();
            let mut denied_output = Owned::zeros_f32(&[rows, hidden]);
            denied
                .execute_prepared(&views, &mut [denied_output.view_mut()])
                .unwrap();
            assert_eq!(
                denied_output.bytes, actual.bytes,
                "global grant refusal must use the existing streamed expert computation"
            );
            assert_eq!(
                denied.weight_cache.activity(),
                (0, 0),
                "no partial fc1/fc2/fc3 expansion before whole-group grant"
            );
            assert_eq!(
                nxrt_memory_governor::MemoryAuthority::used(&governor, nxrt_memory_api::Tier::Host),
                0
            );

            oracle.check(
                &format!("case {case} dense pass {iteration}"),
                &dense_trace,
                &expected,
            );
            oracle.check(
                &format!("case {case} streamed pass {iteration}"),
                &streamed_trace,
                &actual,
            );
            if iteration == 0 {
                oracle.check_negative_controls(&dense_trace, &expected);
            }
        }
        assert_eq!(
            streamed.weight_cache.activity(),
            (0, 0),
            "streamed expert must not build or retain full f32 projections"
        );
        assert_eq!(streamed.weight_cache.stats(), (0, 0));
        for identity in &streamed.weight_identities {
            assert_eq!(identity.stats(), (0, 0));
        }
        assert!(
            reference.weight_cache.activity().1 > 0,
            "dense control must actually expand projections"
        );
    }
}

#[test]
fn cached_moe_matches_uncached_for_all_supported_block_formats() {
    for (format_name, expected_format) in [
        ("mxfp4", BlockFormat::Mxfp4),
        ("iq4_nl", BlockFormat::Iq4Nl),
        ("iq4_xs", BlockFormat::Iq4Xs),
        ("iq3_s", BlockFormat::Iq3S),
        ("iq3_xxs", BlockFormat::Iq3Xxs),
        ("iq2_s", BlockFormat::Iq2S),
        ("iq2_xs", BlockFormat::Iq2Xs),
        ("iq2_xxs", BlockFormat::Iq2Xxs),
        ("iq1_s", BlockFormat::Iq1S),
        ("iq1_m", BlockFormat::Iq1M),
    ] {
        let hidden = expected_format.qk();
        let experts = 2usize;
        let block_bytes = expected_format.block_bytes();
        let mut packed = vec![0u8; experts * hidden * block_bytes];
        for (block_index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            for (index, byte) in block.iter_mut().enumerate() {
                *byte = block_index.wrapping_mul(29).wrapping_add(index * 17) as u8;
            }
            match expected_format {
                BlockFormat::Mxfp4 => block[0] = 127,
                BlockFormat::Iq1M => block[48..56].fill(0),
                _ => block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes()),
            }
        }
        let mut attributes_spec = attrs("identity", 1, true, 0);
        attributes_spec[0] = (
            "fc1_format",
            Attribute::String(format_name.as_bytes().to_vec()),
        );
        attributes_spec[1] = (
            "fc2_format",
            Attribute::String(format_name.as_bytes().to_vec()),
        );
        let shapes = vec![
            Some((DataType::Float32, vec![1, hidden])),
            Some((DataType::Float32, vec![1, experts])),
            Some((DataType::Uint8, vec![experts, hidden, 1, block_bytes])),
            None,
            Some((DataType::Uint8, vec![experts, hidden, 1, block_bytes])),
            None,
            None,
            None,
        ];
        let (graph, node) = model_node(&shapes, &attributes_spec);
        let ValidatedMetadata {
            attributes,
            formats,
            ..
        } = validate_metadata(graph.node(node), None).expect("valid block format");
        assert_eq!(formats.fc1, expected_format);
        assert_eq!(formats.fc2, expected_format);
        let input_values: Vec<f32> = (0..hidden)
            .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
            .collect();
        let input = Owned::f32(&[1, hidden], &input_values);
        let logits = Owned::f32(&[1, experts], &[4.0, -4.0]);
        let fc1 = Owned::u8(&[experts, hidden, 1, block_bytes], &packed);
        let fc2 = Owned::u8(&[experts, hidden, 1, block_bytes], &packed);
        let views = [
            input.view(),
            logits.view(),
            fc1.view(),
            TensorView::absent(DataType::Float32),
            fc2.view(),
            TensorView::absent(DataType::Float32),
            TensorView::absent(DataType::Uint8),
            TensorView::absent(DataType::Float32),
        ];

        let uncached = BlockQuantizedMoEKernel {
            arithmetic: ActivationArithmetic::Float32,
            attributes,
            formats,
            constant_inputs: [false; 9],
            weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
            prepared_projection: std::cell::Cell::new(None),
            weight_cache: WeightCache::default(),
        };
        let mut expected = Owned::f32(&[1, hidden], &vec![0.0; hidden]);
        uncached
            .execute_prepared(&views, &mut [expected.view_mut()])
            .expect("uncached MoE reference");

        let mut cached = BlockQuantizedMoEKernel {
            arithmetic: ActivationArithmetic::Float32,
            attributes,
            formats,
            constant_inputs: [false; 9],
            weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
            prepared_projection: std::cell::Cell::new(None),
            weight_cache: WeightCache::default(),
        };
        cached.set_constant_inputs(&[false, false, true, false, true]);
        let mut actual = Owned::f32(&[1, hidden], &vec![0.0; hidden]);
        cached
            .execute_prepared(&views, &mut [actual.view_mut()])
            .expect("cold cached MoE");
        cached
            .execute_prepared(&views, &mut [actual.view_mut()])
            .expect("warm cached MoE");
        assert_close(&actual.to_f32(), &expected.to_f32());
    }
}
