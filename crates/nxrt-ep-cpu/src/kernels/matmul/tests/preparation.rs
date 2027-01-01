use super::*;

#[test]
fn graph_projection_resolves_broadcast_and_vector_matmul() {
    let kernel = MatMulKernel::default();
    let resolve = |a: &[usize], b: &[usize]| {
        kernel.resolve_output_shapes(&[
            nxrt_ep_api::TensorMetadata::new(DataType::Float32, a, true),
            nxrt_ep_api::TensorMetadata::new(DataType::Float32, b, true),
        ])
    };
    assert_eq!(
        resolve(&[3], &[3]).unwrap(),
        Some(vec![Vec::<usize>::new()])
    );
    assert_eq!(
        resolve(&[2, 1, 4, 3], &[7, 3, 5]).unwrap(),
        Some(vec![vec![2, 7, 4, 5]])
    );
    assert_eq!(resolve(&[0, 3], &[3]).unwrap(), Some(vec![vec![0]]));
    assert!(resolve(&[3], &[4]).is_err());
}

#[test]
fn f64_projection_preserves_original_views_with_resolved_backend() {
    let a = crate::kernels::testutil::Owned::f64(&[1, 1], &[2.0]);
    let b = crate::kernels::testutil::Owned::f64(&[1, 1], &[3.0]);
    let mut y = crate::kernels::testutil::Owned::f64(&[1, 1], &[f64::NAN]);
    MatMulKernel::new(Default::default(), None, CpuBackend::from_env().unwrap())
        .run_with_backend(
            &[a.view(), b.view()],
            &mut [y.view_mut()],
            CpuBackend::Generic,
            None,
        )
        .unwrap();
    assert_eq!(y.to_f64(), [6.0]);
}

#[test]
fn f64_projection_family_preserves_extreme_finite_operands_before_final_rounding() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    let a = Owned::f64(&[1, 2], &[1e-200, 2e-200]);
    let b = Owned::f64(&[2, 1], &[1e200, 3e200]);
    let bias = Owned::f64(&[1], &[0.5]);
    for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
        let provider = crate::CpuExecutionProvider::with_resources(Default::default()).unwrap();
        let mut node = crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        if matches!(op, "FusedMatMulBias" | "FusedGemm") {
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        }
        let mut kernel = provider
            .get_kernel(
                &node,
                &[vec![1, 2], vec![2, 1], vec![1]],
                if node.is_default_domain() { 29 } else { 1 },
            )
            .unwrap();
        kernel.set_constant_inputs(&[false, true, true]);
        let mut output = Owned::zeros(DataType::Float64, &[1, 1]);
        let inputs = if op == "MatMul" {
            vec![a.view(), b.view()]
        } else {
            vec![a.view(), b.view(), bias.view()]
        };
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        let expected = if op == "MatMul" { 7.0 } else { 7.5 };
        assert!(
            (output.to_f64()[0] - expected).abs() < 1e-12,
            "{op}: {:?} != {expected}",
            output.to_f64()
        );
    }
}

#[test]
fn portable_projection_preserves_the_two_ulp_argmax_margin() {
    const K: usize = 1024;
    let (weights, input) = two_ulp_projection_fixture();
    let mut output = [0.0f32; 4];
    gemm_bt_block_portable(&weights, &input, &mut output, 4, K, 1);
    assert_eq!(output.map(f32::to_bits), [0x3fd9_6455, 0x3fd9_6457, 0, 0]);
    assert!(
        output[1] > output[0],
        "preserve the baseline's strict winning logit"
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn native_neon_projection_dispatch_preserves_the_two_ulp_argmax_margin() {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return;
    }
    const K: usize = 1024;
    let (weights, input) = two_ulp_projection_fixture();
    let inputs = input.repeat(4);
    let mut output = [f32::NAN; 16];
    let before = gemm_bt_neon::block_calls();
    let wide_before = gemm_bt_neon::eight_row_tiles();
    gemm_bt_serial_with_backend(&weights, &inputs, &mut output, 4, K, 4, CpuBackend::Generic)
        .unwrap();
    assert_eq!(
        gemm_bt_neon::block_calls(),
        before + 1,
        "the public serial entry must actually enter the NEON tile"
    );
    for column in 0..4 {
        assert_eq!(output[column].to_bits(), 0x3fd9_6455);
        assert_eq!(output[4 + column].to_bits(), 0x3fd9_6457);
        assert!(
            output[4 + column] > output[column],
            "keep the strict winning feature at every input row"
        );
    }
    let mut decode = [f32::NAN; 4];
    gemm_bt_serial_with_backend(
        &weights[..K],
        &inputs,
        &mut decode,
        1,
        K,
        4,
        CpuBackend::Generic,
    )
    .unwrap();
    assert_eq!(
        gemm_bt_neon::block_calls(),
        before + 2,
        "four output columns use the NEON tile even with one input row"
    );
    assert_eq!(decode.map(f32::to_bits), [0x3fd9_6455; 4]);
    let mut scalar = [f32::NAN];
    gemm_bt_serial_with_backend(
        &weights[..K],
        &inputs[..K],
        &mut scalar,
        1,
        K,
        1,
        CpuBackend::Generic,
    )
    .unwrap();
    assert_eq!(scalar[0].to_bits(), 0x3fd9_6455);
    assert_eq!(
        gemm_bt_neon::block_calls(),
        before + 2,
        "a single output in both dimensions retains the portable route"
    );
    assert_eq!(gemm_bt_neon::eight_row_tiles(), wide_before);
    let mut wide_weights = weights;
    wide_weights.resize(8 * K, 0.0);
    let mut wide_output = [f32::NAN; 32];
    gemm_bt_serial_with_backend(
        &wide_weights,
        &inputs,
        &mut wide_output,
        8,
        K,
        4,
        CpuBackend::Generic,
    )
    .unwrap();
    assert_eq!(gemm_bt_neon::block_calls(), before + 3);
    assert_eq!(
        gemm_bt_neon::eight_row_tiles(),
        wide_before + 1,
        "the public entry must actually execute an eight-row output tile"
    );
    for column in 0..4 {
        assert_eq!(wide_output[column].to_bits(), 0x3fd9_6455);
        assert_eq!(wide_output[4 + column].to_bits(), 0x3fd9_6457);
        assert!(wide_output[4 + column] > wide_output[column]);
    }
    assert!(wide_output[8..].iter().all(|&value| value == 0.0));
}

#[test]
fn portable_projection_retains_each_scalar_k_chain_across_microtile_edges() {
    let mut state = 0x31c2_7a95u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 16) as i16 as f32) / 17003.
    };
    for (m, n) in [
        (0, 5),
        (5, 0),
        (1, 1),
        (3, 3),
        (4, 4),
        (5, 7),
        (8, 9),
        (13, 5),
    ] {
        for k in [0, 1, 7, 15, 16, 17, 31, 33, 65, 257, 4097] {
            let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let expected = naive_bt(&a, &b, m, k, n);
            let mut actual = vec![f32::NAN; m * n];
            gemm_bt_block_portable(&a, &b, &mut actual, m, k, n);
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "M={m} K={k} N={n}"
            );
        }
    }
}

#[test]
fn serial_projection_explicit_backends_match_f64_and_reject_bad_geometry() {
    let backends = [CpuBackend::Generic];

    for backend in backends {
        for (m, k, n) in [
            (1, 0, 3),
            (0, 17, 3),
            (2, 17, 0),
            (1, 7, 1),
            (1, 4097, 5),
            (4, 33, 9),
            (17, 64, 3),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 23) as f32 - 11.) / 16.)
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| ((i * 13 % 29) as f32 - 14.) / 32.)
                .collect();
            let mut c = vec![73.; m * n];
            let before = SERIAL_PROJECTION_ROUTES.with(|routes| routes.get());
            gemm_bt_serial_with_backend(&a, &b, &mut c, m, k, n, backend).unwrap();
            let after = SERIAL_PROJECTION_ROUTES.with(|routes| routes.get());
            let computes = m != 0 && k != 0 && n != 0;
            assert_eq!(
                (after.0 - before.0, after.1 - before.1),
                (
                    usize::from(computes && backend == CpuBackend::Generic),
                    usize::from(computes && backend != CpuBackend::Generic),
                ),
                "{backend:?} M={m} K={k} N={n} must reach its actual compute route once; empty/zero-K must bypass both"
            );
            for i in 0..m {
                for j in 0..n {
                    let exact: f64 = (0..k)
                        .map(|p| a[i * k + p] as f64 * b[j * k + p] as f64)
                        .sum();
                    assert!(
                        (c[i * n + j] as f64 - exact).abs() <= 1e-5 * (1. + exact.abs()),
                        "{backend:?} M={m} K={k} N={n} got {} expected {exact}",
                        c[i * n + j]
                    );
                }
            }
        }
        let mut output = [73.];
        let before = SERIAL_PROJECTION_ROUTES.with(|routes| routes.get());
        let e = gemm_bt_serial_with_backend(&[1.; 2], &[1.; 3], &mut output, 1, 3, 1, backend)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("geometry mismatch") && e.contains("supply"),
            "{e}"
        );
        assert_eq!(output, [73.]);
        assert_eq!(SERIAL_PROJECTION_ROUTES.with(|routes| routes.get()), before);
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn serial_projection_refuses_a_backend_with_uncontrolled_parallelism() {
    let mut output = [73.];
    let e = gemm_bt_serial_with_backend(
        &[1.; 3],
        &[1.; 3],
        &mut output,
        1,
        3,
        1,
        CpuBackend::Accelerate,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("Accelerate") && e.contains("serial") && e.contains("select Generic"),
        "{e}"
    );
    assert_eq!(output, [73.]);
}

#[test]
fn direct_transpose_conversion_preserves_float_bits_and_special_values() {
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let source = Owned::f16_bits(&[256, 256], &bits);
    let prepack = constant_b_prepack();
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut view = source.view();
        view.dtype = dtype;
        let dense = to_dense_f32_widen("reference conversion", &view).unwrap();
        let expected = reference_transpose(&dense, 256, 256);
        let got = prepack.transposed_b(&view, 256, 256).unwrap().unwrap();
        for (index, (&got, &expected)) in got.as_slice().iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{dtype:?} transposed element {index}"
            );
        }
    }
    assert!(
        !prepack.dense_is_filled(1),
        "source conversion writes only the final transpose"
    );
    for source in [
        Owned::f64(
            &[2, 3],
            &[
                f64::from_bits(0x7ff0000000000001),
                f64::from_bits(0xfff0000000000001),
                f64::from_bits(1),
                f64::NAN,
                -0.,
                f64::MAX,
            ],
        ),
        Owned::f32(
            &[2, 3],
            &[
                f32::from_bits(0x7f800001),
                f32::from_bits(0xff800001),
                f32::from_bits(1),
                f32::NAN,
                -0.,
                f32::MAX,
            ],
        ),
    ] {
        let view = source.view();
        let dense = to_dense_f32_widen("reference conversion", &view).unwrap();
        let expected = reference_transpose(&dense, 2, 3);
        let got = prepack.transposed_b(&view, 2, 3).unwrap().unwrap();
        assert_eq!(
            got.as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn f32_transpose_is_funded_reclaimable_and_warm_without_accounting() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let books = RecordingGovernor::new(24);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let source = Owned::f32(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    let view = source.view();
    let reader = prepack.transposed_b(&view, 3, 2).unwrap().unwrap();
    assert_eq!(reader.as_slice(), [1., 3., 5., 2., 4., 6.]);
    assert_eq!(books.used(Tier::Host), 24);
    let before = (books.claims(), books.releases());
    for _ in 0..4096 {
        let warm = prepack.transposed_b(&view, 3, 2).unwrap().unwrap();
        assert!(Arc::ptr_eq(&reader, &warm));
    }
    assert_eq!((books.claims(), books.releases()), before);
    assert!(
        books
            .reserve(Tier::Host, 24, MemoryRole::KvCache, HolderId::new(7))
            .is_err()
    );
    drop(reader);
    let kv = books
        .reserve(Tier::Host, 24, MemoryRole::KvCache, HolderId::new(7))
        .unwrap();
    assert_eq!(prepack.f32_transpose_stats(), (0, 0));
    let builds = prepack.weights.transposed_b.activity().1;
    assert!(prepack.transposed_b(&view, 3, 2).unwrap().is_none());
    assert_eq!(prepack.weights.transposed_b.activity().1, builds);
    drop(kv);
    let reader = prepack.transposed_b(&view, 3, 2).unwrap().unwrap();
    assert_eq!(prepack.weights.transposed_b.activity().1, builds + 1);
    drop(prepack);
    assert_eq!(books.used(Tier::Host), 24);
    drop(reader);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn f32_transpose_keys_original_layout_without_materializing_a_copy() {
    let source = Owned::f64(&[24], &(1..=24).map(|n| n as f64).collect::<Vec<_>>());
    let shape = [3, 2];
    let first_strides = [4, 1];
    let next_strides = [1, 3];
    let mut first = source.view();
    first.shape = &shape;
    first.strides = &first_strides;
    let mut next = first;
    next.strides = &next_strides;
    let prepack = constant_b_prepack();

    let first_t = prepack.transposed_b(&first, 3, 2).unwrap().unwrap();

    let next_t = prepack.transposed_b(&next, 3, 2).unwrap().unwrap();
    assert_eq!(first_t.as_slice(), [1., 5., 9., 2., 6., 10.]);
    assert_eq!(next_t.as_slice(), [1., 2., 3., 4., 5., 6.]);
    assert!(!Arc::ptr_eq(&first_t, &next_t));
    let warm = prepack.transposed_b(&first, 3, 2).unwrap().unwrap();
    assert!(Arc::ptr_eq(&first_t, &warm));
    let reversed_strides = [-4, -1];
    let mut reversed = first;
    reversed.strides = &reversed_strides;
    reversed.byte_offset = 9 * 8;
    let reversed_t = prepack.transposed_b(&reversed, 3, 2).unwrap().unwrap();
    assert_eq!(reversed_t.as_slice(), [10., 6., 2., 9., 5., 1.]);
    assert!(!prepack.dense_is_filled(1));
}
