use super::*;

#[test]
fn prepared_operands_keep_funded_readers_and_pack_identity_through_concurrent_compute() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let backends = vec![CpuBackend::Generic, CpuBackend::from_env().unwrap()];

    for backend in backends {
        const CAP: u64 = 1 << 20;
        let books = RecordingGovernor::new_host(CAP);
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap();
        let mut kernel = MatMulKernel::new(resources, None, CpuBackend::from_env().unwrap());
        kernel.set_constant_inputs(&[false, true]);
        let a_values = [1f32; 85];
        let a = DenseOperand::borrowed(&a_values);
        let scratch = DenseOperand(DenseOperandStorage::Direct(Cow::Owned(vec![1.; 153])));
        assert_eq!(scratch.scratch_bytes(), Some(612));
        let before = (books.claims(), books.releases());
        let mut output = vec![73.; 45];
        kernel
            .execute_prepared_fixture_with_backend(
                &a,
                &[5, 17],
                &scratch,
                &[17, 9],
                &mut output,
                backend,
            )
            .unwrap();
        assert_eq!(output, [17.; 45]);
        assert_eq!(
            (books.claims(), books.releases()),
            before,
            "unfunded scratch has no immutable packing identity"
        );
        let b1 = Owned::f32(&[9, 17], &[1.; 153]).with_view(&[17, 9], &[1, 17]);
        let view1 = b1.view();
        let b2 = Owned::f32(&[9, 17], &[2.; 153]).with_view(&[17, 9], &[1, 17]);
        let view2 = b2.view();
        let first = kernel.prepare_operand(1, &view1).unwrap();
        let second = kernel.prepare_operand(1, &view2).unwrap();
        assert_eq!(first.scratch_bytes(), Some(0));
        assert_eq!(second.scratch_bytes(), Some(0));
        for (b, expected) in [(&first, 17.), (&second, 34.)] {
            kernel
                .execute_prepared_fixture_with_backend(
                    &a,
                    &[5, 17],
                    b,
                    &[17, 9],
                    &mut output,
                    backend,
                )
                .unwrap();
            assert_eq!(output, [expected; 45]);
        }

        let held = books.used(Tier::Host);
        let calls = (books.claims(), books.releases());
        let entered = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            for (b, expected) in [(&first, 17.), (&second, 34.)] {
                let (kernel, a, entered) = (&kernel, &a, &entered);
                scope.spawn(move || {
                    let mut output = [73.; 45];
                    entered.wait();
                    for _ in 0..64 {
                        kernel
                            .execute_prepared_fixture_with_backend(
                                a,
                                &[5, 17],
                                b,
                                &[17, 9],
                                &mut output,
                                backend,
                            )
                            .unwrap();
                        assert_eq!(output, [expected; 45]);
                    }
                });
            }
            entered.wait();
        });
        assert_eq!(books.used(Tier::Host), held);
        assert_eq!((books.claims(), books.releases()), calls);
        assert!(
            books
                .reserve(Tier::Host, CAP, MemoryRole::KvCache, HolderId::new(7))
                .is_err(),
            "active prepared readers cannot be revoked by pressure"
        );
        assert_eq!(
            books.used(Tier::Host),
            1224,
            "both active converted payloads keep their grants after cache eviction"
        );
        kernel
            .execute_prepared_fixture_with_backend(
                &a,
                &[5, 17],
                &first,
                &[17, 9],
                &mut output,
                backend,
            )
            .unwrap();
        assert_eq!(output, [17.; 45]);
        drop(first);
        drop(second);
        let pressure = books
            .reserve(Tier::Host, CAP, MemoryRole::KvCache, HolderId::new(7))
            .unwrap();
        drop(pressure);
        assert_eq!(books.used(Tier::Host), 0);
        let rebuilt = kernel.prepare_operand(1, &view2).unwrap();
        kernel
            .execute_prepared_fixture_with_backend(
                &a,
                &[5, 17],
                &rebuilt,
                &[17, 9],
                &mut output,
                backend,
            )
            .unwrap();
        assert_eq!(output, [34.; 45]);
        drop(rebuilt);
        drop(kernel);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn prepared_operands_validate_spans_and_empty_products_before_compute() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_governor::HolderId;
    let books = RecordingGovernor::new_host(0);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let mut kernel = MatMulKernel::new(resources, None, CpuBackend::from_env().unwrap());
    kernel.set_constant_inputs(&[false, true]);
    let empty = DenseOperand::borrowed(&[]);
    let b = DenseOperand::borrowed(&[1.; 153]);
    let calls = (books.claims(), books.releases());
    kernel
        .execute_prepared_fixture(&empty, &[0, 5, 17], &b, &[1, 17, 9], &mut [])
        .unwrap();
    kernel
        .execute_prepared_fixture(
            &empty,
            &[0, usize::MAX, usize::MAX],
            &empty,
            &[1, usize::MAX, 0],
            &mut [],
        )
        .unwrap();
    let mut output = [73.; 10];
    kernel
        .execute_prepared_fixture(&empty, &[5, 0], &empty, &[0, 2], &mut output)
        .unwrap();
    assert_eq!(output, [0.; 10]);
    assert_eq!(
        (books.claims(), books.releases()),
        calls,
        "empty and zero-K compute must not pack or issue zero-byte grants"
    );
    let a = DenseOperand::borrowed(&[1.; 3]);
    let right = DenseOperand::borrowed(&[1.; 6]);
    let mut output = [73.; 2];
    let validation_plan = operation::OperationPlan::EMPTY;
    // SAFETY: this empty validation capability has no backing or aliases.
    let mut validation_only = unsafe { validation_plan.bind(None) }.unwrap();
    for (a_shape, b_shape) in [
        (&[2, 3][..], &[3, 2][..]),
        (&[usize::MAX, 2][..], &[2, 1][..]),
        (&[usize::MAX / 4, 1][..], &[1, 2][..]),
    ] {
        let error = kernel
            .execute_prepared_operands(
                &a,
                a_shape,
                &right,
                b_shape,
                &mut output,
                &mut validation_only,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("MatMul")
                && (error.contains("dimensions") || error.contains("complete prepared operand")),
            "{error}"
        );
        assert_eq!(output, [73.; 2]);
    }
    let error = kernel
        .execute_prepared_operands(
            &a,
            &[1, 3],
            &right,
            &[3, 2],
            &mut [73.],
            &mut validation_only,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("output") && error.contains("complete result buffer"),
        "{error}"
    );
}

#[test]
fn matmul_geometry_checks_cross_broadcast_and_matrix_overflow() {
    for (a, b) in [
        (vec![usize::MAX, 2], vec![2, 1]),
        (vec![1, 2], vec![2, usize::MAX]),
        (vec![usize::MAX / 2, 1], vec![1, 3]),
        (vec![usize::MAX / 2, 1, 1, 1], vec![1, usize::MAX / 2, 1, 1]),
    ] {
        let error = match matmul_geometry_from_shapes(&a, &b) {
            Ok(_) => panic!("overflowed geometry must be rejected: {a:?} {b:?}"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("overflow") && error.contains("reduce"),
            "{error}"
        );
    }
}

#[test]
fn matmul_shared_weights_reject_foreign_sources_and_constant_flags() {
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 1024, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut owner = MatMulPrepack::new(resources.clone());
    owner.set_constant_inputs(&[false, true]);
    let state = owner.shareable_constant_state().unwrap();
    let mut peer = MatMulPrepack::new(resources.clone());
    peer.set_constant_inputs(&[false, true]);
    assert!(
        !peer
            .adopt_shareable_constant_state(Arc::new(7usize))
            .unwrap()
    );
    assert!(!Arc::ptr_eq(&owner.weights, &peer.weights));
    assert!(peer.adopt_shareable_constant_state(state.clone()).unwrap());
    assert!(Arc::ptr_eq(&owner.weights, &peer.weights));
    let mut wrong_flags = MatMulPrepack::new(resources.clone());
    wrong_flags.set_constant_inputs(&[true, false]);
    assert!(
        wrong_flags
            .adopt_shareable_constant_state(state.clone())
            .unwrap_err()
            .to_string()
            .contains("constant flags")
    );
    assert!(!Arc::ptr_eq(&owner.weights, &wrong_flags.weights));
    let mut disabled =
        MatMulPrepack::new(resources.with_cache_retention(crate::CpuCacheRetention::new(false)));
    disabled.set_constant_inputs(&[false, true]);
    assert!(disabled.shareable_constant_state().is_none());
    assert!(
        !disabled
            .adopt_shareable_constant_state(state.clone())
            .unwrap()
    );
    let other = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(14)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut foreign = MatMulPrepack::new(other);
    foreign.set_constant_inputs(&[false, true]);
    assert!(
        foreign
            .adopt_shareable_constant_state(state)
            .unwrap_err()
            .to_string()
            .contains("derived-weight grant source")
    );
    assert!(!Arc::ptr_eq(&owner.weights, &foreign.weights));
    let mut dynamic = MatMulPrepack::default();
    dynamic.set_constant_inputs(&[false, false]);
    assert!(dynamic.shareable_constant_state().is_none());
}

#[test]
fn matmul_funded_transpose_survives_shared_owners_and_executing_readers() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 48, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut first = MatMulPrepack::new(resources.clone());
    first.set_constant_inputs(&[false, true]);
    let storage = Owned::f64(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    let view = storage.view();
    let reader = first.dense(1, &view).unwrap();
    let transpose = first.transposed_b(&view, 3, 2).unwrap().unwrap();
    assert_eq!(transpose.as_slice(), [1., 3., 5., 2., 4., 6.]);
    assert_eq!(books.used(Tier::Host), 48);
    let mut peer = MatMulPrepack::new(resources);
    peer.set_constant_inputs(&[false, true]);
    peer.adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
        .unwrap();
    drop(first);
    let again = peer.transposed_b(&view, 3, 2).unwrap().unwrap();
    assert!(Arc::ptr_eq(&transpose, &again));
    drop(again);
    drop(reader);
    drop(peer);
    assert_eq!(
        books.used(Tier::Host),
        24,
        "only the executing transpose remains"
    );
    assert_eq!(transpose.as_slice(), [1., 3., 5., 2., 4., 6.]);
    drop(transpose);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn dense_prediction_covers_every_resource_bearing_matmul_factory() {
    let original = dense_matmul_graph(3, 2, DataType::BFloat16, true);
    let expected = 3 * 2 * 4;
    for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
        let mut graph = original.clone();
        let mut node = graph.nodes_mut().next().unwrap();
        node.set_op_type(op);
        node.set_domain(if matches!(op, "FusedMatMulBias" | "FusedGemm") {
            nxrt_ir::RUNTIME_DOMAIN
        } else {
            ""
        });
        assert_eq!(matmul_dense_cache_predicted_bytes(&graph), expected, "{op}");
        let mut node = graph.nodes_mut().next().unwrap();
        node.set_domain("unregistered.example");
        assert_eq!(
            matmul_dense_cache_predicted_bytes(&graph),
            0,
            "foreign-domain {op} is not our factory"
        );
    }
}

#[test]
fn half_copy_rejects_invalid_sources_before_admission_and_handles_empty_layouts() {
    use nxrt_ir::DeviceId;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 0, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let storage = Owned::f16(&[2, 4], &[0.; 8]);
    let mut view = storage.view();
    let shape = [2, 2];
    let strides = [4, 2];
    view.shape = &shape;
    view.strides = &strides;
    view.byte_offset = 1;
    let error = prepack.contiguous_b_f16(&view).err().unwrap().to_string();
    assert!(error.contains("byte_offset"), "{error}");
    view.byte_offset = 0;
    view.device = DeviceId::cuda(0);
    let error = prepack.contiguous_b_f16(&view).err().unwrap().to_string();
    assert!(error.contains("host-accessible storage"), "{error}");
    assert_eq!(prepack.weights.contiguous_b_f16.activity(), (0, 0));
    assert_eq!(books.used(Tier::Host), 0);
    view.device = DeviceId::cpu();
    let shape = [2, 0];
    view.shape = &shape;
    let empty = prepack.contiguous_b_f16(&view).unwrap().unwrap();
    assert!(empty.as_slice().is_empty());
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn half_copy_grants_cover_readers_refusal_and_idle_reclamation() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let values = [0.25f32, -0.5, 1.0, 2.0, -4.0, 0.0];
    let storage: Vec<f32> = values.iter().rev().flat_map(|&v| [v, -99.]).collect();
    let weight = Owned::f16(&[3, 4], &storage);
    let mut view = weight.view();
    let shape = [3, 2];
    let strides = [-4, -2];
    view.shape = &shape;
    view.strides = &strides;
    view.byte_offset = 20;
    let expected = values.map(|v| half::f16::from_f32(v).to_bits());
    let bytes = values.len() * 2;
    for retained in [false, true] {
        let books = MemoryLedger::new(LeaseLedger::new(0, bytes as u64, 0));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_cache_retention(crate::CpuCacheRetention::new(retained));
        let mut prepack = MatMulPrepack::new(resources);
        prepack.set_constant_inputs(&[false, true]);
        assert_eq!(books.used(Tier::Host), 0);
        let reader = prepack.contiguous_b_f16(&view).unwrap().unwrap();
        assert_eq!(reader.as_slice(), &expected);
        assert_eq!(books.used(Tier::Host), bytes as u64);
        assert_eq!(
            prepack.weights.contiguous_b_f16.stats().1 as u64,
            if retained { bytes as u64 } else { 0 }
        );
        assert!(
            books
                .reserve(Tier::Host, 1, MemoryRole::KvCache, HolderId::new(7))
                .is_err(),
            "a live call must retain the complete grant"
        );
        if retained {
            let warm = prepack.contiguous_b_f16(&view).unwrap().unwrap();
            assert_eq!(reader.as_slice().as_ptr(), warm.as_slice().as_ptr());
        } else {
            let error = prepack
                .contiguous_b_f16(&view)
                .err()
                .expect("a second transient needs its own grant");
            assert!(
                error
                    .to_string()
                    .contains("MatMul constant f16 contiguous preparation admission")
            );
        }
        drop(reader);
        if retained {
            let kv = books
                .reserve(
                    Tier::Host,
                    bytes as u64,
                    MemoryRole::KvCache,
                    HolderId::new(7),
                )
                .unwrap();
            assert_eq!(
                prepack.weights.contiguous_b_f16.stats().1 as u64,
                0,
                "ordinary KV pressure must reclaim idle derived constants"
            );
            let before = prepack.weights.contiguous_b_f16.activity();
            assert!(prepack.contiguous_b_f16(&view).is_err());
            assert_eq!(
                prepack.weights.contiguous_b_f16.activity(),
                before,
                "refusal must precede conversion"
            );
            drop(kv);
        }
        let reader = prepack.contiguous_b_f16(&view).unwrap().unwrap();
        let witness = prepack.weights.contiguous_b_f16.test_first();
        assert_eq!(witness.is_some(), retained);
        drop(witness);
        drop(prepack);
        assert_eq!(
            books.used(Tier::Host),
            bytes as u64,
            "kernel drop cannot revoke an executing reader"
        );
        assert_eq!(reader.as_slice(), &expected);
        drop(reader);
        assert_eq!(books.used(Tier::Host), 0);
    }
}
