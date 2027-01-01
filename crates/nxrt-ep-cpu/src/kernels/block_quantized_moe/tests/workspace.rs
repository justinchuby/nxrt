use super::*;

#[test]
fn q8_mixed_three_projection_kernel_matches_closed_form_gates_biases_and_routing() {
    let rows = 3;
    let mut spec = attrs("silu", 2, true, 0);
    for (name, value) in &mut spec {
        match *name {
            "fc1_format" => *value = Attribute::String(b"gguf:q4_0".to_vec()),
            "fc2_format" => *value = Attribute::String(b"q8_0".to_vec()),
            "block_layout_version" => *value = Attribute::Int(2),
            _ => {}
        }
    }
    spec = with_fc3_format(spec, "gguf:q4_0");
    spec.push(("activation_arithmetic", Attribute::String(b"q8_0".to_vec())));
    let shapes = vec![
        Some((DataType::Float32, vec![rows, H])),
        Some((DataType::Float32, vec![rows, E])),
        Some((DataType::Uint8, vec![E, H, 1, 18])),
        Some((DataType::Float32, vec![E, H])),
        Some((DataType::Uint8, vec![E, H, 1, 34])),
        Some((DataType::Float32, vec![E, H])),
        Some((DataType::Uint8, vec![E, H, 1, 18])),
        Some((DataType::Float32, vec![E, H])),
    ];
    let (graph, node) = model_node(&shapes, &spec);
    let ValidatedMetadata {
        attributes,
        formats,
        arithmetic,
    } = validate_metadata(graph.node(node), None).unwrap();
    let kernel = BlockQuantizedMoEKernel {
        arithmetic,
        attributes,
        formats,
        constant_inputs: [true; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        weight_cache: WeightCache::new(Default::default(), 1 << 20),
        prepared_projection: std::cell::Cell::new(None),
    };
    // Independent identity matrices: Q4 uses offset binary low/high halves;
    // Q8 uses signed bytes. No production pack/decode helper is used.
    let identity = |q4: bool| {
        let width = if q4 { 18 } else { 34 };
        let mut bytes = vec![if q4 { 0x88 } else { 0 }; E * H * width];
        for expert in 0..E {
            for feature in 0..H {
                let block = &mut bytes[(expert * H + feature) * width..][..width];
                block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
                if q4 {
                    block[2 + feature % 16] += if feature < 16 { 1 } else { 16 };
                } else {
                    block[2 + feature] = 1;
                }
            }
        }
        Owned::u8(&[E, H, 1, width], &bytes)
    };
    let input = Owned::f32(&[rows, H], &[127.; 3 * H]);
    let router = Owned::f32(&[rows, E], &[3., -2., -2., 3., 0., 0.]);
    let w1 = identity(true);
    let w2 = identity(false);
    let w3 = identity(true);
    let zero = Owned::f32(&[E, H], &[0.; E * H]);
    let bias = Owned::f32(&[E, H], &[1.; E * H]);
    let views = [
        input.view(),
        router.view(),
        w1.view(),
        zero.view(),
        w2.view(),
        bias.view(),
        w3.view(),
        zero.view(),
    ];
    let mut output = Owned::zeros_f32(&[rows, H]);
    for _ in 0..3 {
        kernel
            .execute_prepared(&views, &mut [output.view_mut()])
            .unwrap();
        // silu(127) rounds to 127 in f32; gate=127, identity down, bias=1.
        // Identical experts make every normalized route sum to that value.
        for value in output.to_f32() {
            assert!((value - 16130.).abs() <= 0.004, "{value}");
        }
        assert_eq!(kernel.weight_cache.activity(), (0, 0));
    }
    let mut invalid = graph.node(node).clone();
    invalid
        .attributes
        .insert("fc3_format".into(), Attribute::String(b"mxfp4".to_vec()));
    let error = validate_metadata(&invalid, None).unwrap_err().to_string();
    assert!(
        error.contains("q8_0") && error.contains("float32"),
        "{error}"
    );
}

#[test]
fn execution_refinement_selects_current_pool_and_consumes_plan() {
    const R: usize = 3;
    const HIDDEN: usize = 32;
    const INTER: usize = 64;
    const EXPERTS: usize = 4;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let shapes = vec![
        Some((DataType::Float32, vec![R, HIDDEN])),
        Some((DataType::Float32, vec![R, EXPERTS])),
        Some((DataType::Uint8, vec![EXPERTS, INTER, 1, 17])),
        None,
        Some((DataType::Uint8, vec![EXPERTS, HIDDEN, 2, 17])),
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 2, true, 0));
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).unwrap();
    let mut kernel = one.install(|| BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::with_limit(0),
    });
    let mut packed = Vec::new();
    for _ in 0..EXPERTS * INTER {
        packed.push(127);
        packed.extend([0x22; 16]);
    }
    let x = Owned::f32(&[R, HIDDEN], &[1.; R * HIDDEN]);
    let router = Owned::f32(&[R, EXPERTS], &[4., 3., -4., -5.].repeat(R));
    let w1 = Owned::u8(&[EXPERTS, INTER, 1, 17], &packed);
    let w2 = Owned::u8(&[EXPERTS, HIDDEN, 2, 17], &packed);
    let mut y = Owned::zeros_f32(&[R, HIDDEN]);
    for target in [&four, &one, &four] {
        let width = target.current_num_threads();
        let kernel = &mut kernel;
        let (x, router, w1, w2, y) = (&x, &router, &w1, &w2, &mut y);
        target.install(move || {
            let inputs = [
                x.view(),
                router.view(),
                w1.view(),
                TensorView::absent(DataType::Float32),
                w2.view(),
            ];
            let metadata = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                .collect::<Vec<_>>();
            let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
            assert!(matches!(
                cached,
                nxrt_ep_api::WorkspacePreparation::Deferred
            ));
            let req = kernel
                .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], Some(cached))
                .unwrap()
                .require_ready()
                .unwrap();
            let tile = if super::super::super::matmul::serial_projection_is_portable() {
                4
            } else {
                1
            };
            let decoder =
                (R * INTER + width * tile * HIDDEN).max(R * HIDDEN + width * tile * INTER);
            let base = (decoder + R * (HIDDEN + INTER + HIDDEN)) * 4;
            let expected = std::alloc::Layout::from_size_align(base, 4)
                .unwrap()
                .extend(RoutingArena::layout(R, EXPERTS, 2, false).unwrap())
                .unwrap()
                .0
                .size();
            assert_eq!(req.capacity.minimum(), expected as u64);
            let mut scratch = vec![f32::NAN; expected / 4 + 7];
            scratch[expected / 4..].fill(83.);
            let view = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), expected);
            for preparation in [
                Some(cached),
                Some(nxrt_ep_api::WorkspacePreparation::Deferred),
                None,
            ] {
                let queries_before = WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get);
                assert_eq!(
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[y.view_mut()],
                            &metadata,
                            &[],
                            preparation
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap(),
                    req
                );
                assert_eq!(
                    WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get) - queries_before,
                    usize::from(preparation.is_none()),
                    "cached Ready/Deferred reuse metadata; only None queries again"
                );
                kernel
                    .execute_in_context(
                        &inputs,
                        &mut [y.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                    )
                    .unwrap();
                assert!(y.to_f32().iter().all(|v| *v == (HIDDEN * INTER) as f32));
                assert!(scratch[expected / 4..].iter().all(|v| *v == 83.));
                let unchanged = y.bytes.clone();
                assert!(
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [y.view_mut()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None)
                        )
                        .unwrap_err()
                        .to_string()
                        .contains("absent or consumed")
                );
                kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[y.view_mut()],
                        &metadata,
                        &[],
                        None,
                    )
                    .unwrap();
                let mut invalid = metadata.clone();
                invalid[0].present = false;
                assert!(
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[y.view_mut()],
                            &invalid,
                            &[],
                            None
                        )
                        .is_err()
                );
                assert!(
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [y.view_mut()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None)
                        )
                        .unwrap_err()
                        .to_string()
                        .contains("absent or consumed")
                );
                assert_eq!(y.bytes, unchanged);
            }
        });
    }
}

#[test]
fn zero_hidden_empty_outputs_need_no_workspace_or_weight_decode() {
    let shapes = vec![
        Some((DataType::Float32, vec![1, 0])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 0, 17])),
        None,
        Some((DataType::Uint8, vec![E, 0, 1, 17])),
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, true, 0));
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(graph.node(node), &[], 1)
        .unwrap();
    let metadata: Vec<_> = shapes
        .iter()
        .map(|input| match input {
            Some((dtype, shape)) => TensorMetadata::new(*dtype, shape, true),
            None => TensorMetadata::new(DataType::Float32, &[], false),
        })
        .collect();
    assert_eq!(
        kernel
            .workspace_requirement(&metadata, &[])
            .unwrap()
            .require_ready()
            .unwrap()
            .capacity
            .minimum(),
        0
    );
    let input = Owned::f32(&[1, 0], &[]);
    let router = Owned::f32(&[1, E], &[4., -4.]);
    let fc1 = Owned::u8(&[E, H, 0, 17], &[]);
    let fc2 = Owned::u8(&[E, 0, 1, 17], &[]);
    let mut output = Owned::zeros_f32(&[1, 0]);
    kernel
        .execute(
            &[
                input.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
    assert!(output.to_f32().is_empty());
}
