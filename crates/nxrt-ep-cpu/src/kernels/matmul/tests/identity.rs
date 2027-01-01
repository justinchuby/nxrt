use super::*;

#[test]
fn dense_operand_grants_cover_retained_and_call_owned_readers() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let values = [0.25f64, -0.5, 1.0, 2.0, -4.0, 0.0];
    let weight = Owned::f64(&[3, 2], &values);
    let view = weight.view();
    let bytes = values.len() * 4;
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
        let reader = prepack.dense(1, &view).unwrap();
        assert_eq!(&*reader, &values.map(|value| value as f32));
        assert_eq!(books.used(Tier::Host), bytes as u64);
        assert_eq!(
            prepack.dense_live_bytes(),
            if retained { bytes as u64 } else { 0 }
        );
        assert!(
            books
                .reserve(Tier::Host, 1, MemoryRole::KvCache, HolderId::new(7))
                .is_err(),
            "a live call must retain the complete grant"
        );
        if retained {
            let warm = prepack.dense(1, &view).unwrap();
            assert_eq!(reader.as_ptr(), warm.as_ptr());
        } else {
            let error = prepack
                .dense(1, &view)
                .err()
                .expect("a second transient needs its own grant");
            assert!(
                error
                    .to_string()
                    .contains("MatMul constant B widening admission")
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
                prepack.dense_live_bytes(),
                0,
                "ordinary KV pressure must reclaim idle derived constants"
            );
            let before = prepack.weights.dense[1].activity();
            assert!(prepack.dense(1, &view).is_err());
            assert_eq!(
                prepack.weights.dense[1].activity(),
                before,
                "refusal must precede conversion"
            );
            drop(kv);
        }
        let reader = prepack.dense(1, &view).unwrap();
        let witness = prepack.dense_payload(1);
        assert_eq!(witness.is_some(), retained);
        drop(witness);
        drop(prepack);
        assert_eq!(
            books.used(Tier::Host),
            bytes as u64,
            "kernel drop cannot revoke an executing reader"
        );
        assert_eq!(&*reader, &values.map(|value| value as f32));
        drop(reader);
        assert_eq!(books.used(Tier::Host), 0);
    }
    // Borrowing an unchanged constant f32 input requires no grant at all.
    let books = MemoryLedger::new(LeaseLedger::new(0, 0, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let f32_weight = Owned::f32(&[3, 2], &[0.25; 6]);
    let f32_view = f32_weight.view();
    let reader = prepack.dense(1, &f32_view).unwrap();
    assert_eq!(reader.as_ptr(), f32_view.data_ptr::<f32>());
    assert_eq!(books.used(Tier::Host), 0);
    assert!(!prepack.dense_is_filled(1));
}

#[test]
fn original_view_transpose_identity_does_not_pin_a_conversion() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 48, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let weight = Owned::f64(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    let view = weight.view();
    let reader = prepack.dense(1, &view).unwrap();
    let source = match &reader.0 {
        DenseOperandStorage::Funded(owner) => Arc::downgrade(owner),
        _ => panic!("funded"),
    };
    let transpose = prepack.transposed_b(&view, 3, 2).unwrap().unwrap();
    drop(reader);
    let kv = books
        .reserve(Tier::Host, 24, MemoryRole::KvCache, HolderId::new(7))
        .unwrap();
    assert!(
        source.upgrade().is_none(),
        "original-view identity must not pin the conversion"
    );
    assert_eq!(transpose.as_slice(), [1., 3., 5., 2., 4., 6.]);
    let warm = prepack.transposed_b(&view, 3, 2).unwrap().unwrap();
    assert!(Arc::ptr_eq(&warm, &transpose));
    drop(warm);
    drop(kv);
    drop(prepack);
    assert_eq!(books.used(Tier::Host), 24);
    drop(transpose);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn half_copy_concurrent_builders_share_one_granted_payload() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 12, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let weight = Owned::f16(&[3, 4], &[0.25; 12]);
    let barrier = std::sync::Barrier::new(8);
    let readers = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    let mut view = weight.view();
                    let shape = [3, 2];
                    let strides = [4, 2];
                    view.shape = &shape;
                    view.strides = &strides;
                    prepack.contiguous_b_f16(&view).unwrap().unwrap()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(
        readers
            .iter()
            .all(|reader| Arc::ptr_eq(reader, &readers[0]))
    );
    assert_eq!(prepack.weights.contiguous_b_f16.activity().1, 1);
    assert_eq!(books.used(Tier::Host), 12);
    drop(prepack);
    assert_eq!(books.used(Tier::Host), 12);
    drop(readers);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn dense_operand_concurrent_builders_share_one_granted_payload() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 24, 0));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let mut prepack = MatMulPrepack::new(resources);
    prepack.set_constant_inputs(&[false, true]);
    let weight = Owned::f64(&[3, 2], &[0.25; 6]);
    let barrier = std::sync::Barrier::new(8);
    let readers = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    match prepack.dense(1, &weight.view()).unwrap().0 {
                        DenseOperandStorage::Funded(reader) => reader,
                        _ => panic!("constant widening must return a grant-carrying reader"),
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(
        readers
            .iter()
            .all(|reader| Arc::ptr_eq(reader, &readers[0]))
    );
    assert_eq!(prepack.weights.dense[1].activity().1, 1);
    assert_eq!(books.used(Tier::Host), 24);
    drop(prepack);
    assert_eq!(books.used(Tier::Host), 24);
    drop(readers);
    assert_eq!(books.used(Tier::Host), 0);
}

/// Every non-f32 constant contributes one node-owned dense payload;
/// activation shapes do not multiply the retained preparation estimate.
#[test]
fn dense_cache_predictor_counts_only_constant_non_f32_operands() {
    let (k, n) = (10usize, 7usize);
    let bytes = (k * n * 4) as u64;
    assert_eq!(
        matmul_dense_cache_predicted_bytes(&dense_matmul_graph(k, n, DataType::Float16, true)),
        bytes,
        "f16 constant widens to a 4*k*n f32 copy"
    );
    assert_eq!(
        matmul_dense_cache_predicted_bytes(&dense_matmul_graph(k, n, DataType::BFloat16, true)),
        bytes,
        "bf16 constant widens to a 4*k*n f32 copy"
    );
    assert_eq!(
        matmul_dense_cache_predicted_bytes(&dense_matmul_graph(k, n, DataType::Float32, true)),
        0,
        "a contiguous f32 constant is borrowed zero-copy, nothing cached"
    );
    assert_eq!(
        matmul_dense_cache_predicted_bytes(&dense_matmul_graph(k, n, DataType::Float16, false)),
        0,
        "a non-constant operand is never memoised as a weight"
    );
}

/// Mutation guard: `FusedMatMulBias` ships in the optimizer's
/// `pkg.nxrt._private` domain, never the default domain. A predictor gated on
/// `node.is_default_domain()` alone silently zeros every fused node here —
/// the exact defect #1702 fixed in `node_weight_transpose_cache_bytes` but
/// which this predictor still carried until this test caught it. `MatMul`
/// (default domain) and `FusedMatMulBias` (`pkg.nxrt._private`) with identical
/// geometry must be budgeted identically.
#[test]
fn fused_matmul_bias_dense_cache_is_budgeted_in_its_shipping_domain() {
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    let (k, n) = (10usize, 7usize);

    let matmul_bytes =
        matmul_dense_cache_predicted_bytes(&dense_matmul_graph(k, n, DataType::Float16, true));
    assert_ne!(matmul_bytes, 0, "sanity: MatMul itself must be budgeted");

    let mut graph = Graph::new();
    let a = graph.create_named_value("A", DataType::Float32, static_shape([1, k]));
    let b = graph.create_named_value("B", DataType::Float16, static_shape([k, n]));
    let bias = graph.create_named_value("C", DataType::Float32, static_shape([n]));
    let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, n]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_input(bias);
    let mut node = Node::new(
        NodeId(0),
        "FusedMatMulBias",
        vec![Some(a), Some(b), Some(bias)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph.insert_node(node);
    graph.add_output(y);
    graph.set_initializer(
        b,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![k, n], vec![0u8; k * n * 2]).into(),
        ),
    );

    let fused_bytes = matmul_dense_cache_predicted_bytes(&graph);
    assert_eq!(
        fused_bytes, matmul_bytes,
        "FusedMatMulBias must be budgeted exactly like MatMul in its \
             shipping (`pkg.nxrt._private`) domain -- a 0 here means the domain \
             gate silently excludes every fused node again"
    );
}

/// Multiple activation shapes keep one funded dense preparation per node.
#[test]
fn predicted_dense_bytes_equal_actual_after_matmul_execution() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    // Half-to-F32 still owns one shared granted conversion. F64 instead
    // reads its original storage and must own no narrowed cache at all.
    for dtype in [DataType::BFloat16, DataType::Float64] {
        let (k, n) = (7, 5);
        let graph = dense_matmul_graph(k, n, dtype, true);
        let predicted = matmul_dense_cache_predicted_bytes(&graph);
        assert_eq!(
            predicted,
            if dtype == DataType::Float64 {
                0
            } else {
                (k * n * 4) as u64
            }
        );
        let books = MemoryLedger::new(LeaseLedger::new(0, predicted, 0));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap();
        let b = if dtype == DataType::Float64 {
            Owned::f64(&[k, n], &vec![0.5; k * n])
        } else {
            Owned::bf16(&[k, n], &vec![0.5; k * n])
        };
        let mut shared = None;
        let mut variants = Vec::new();
        for m in [4, 1, 7] {
            let a = if dtype == DataType::Float64 {
                Owned::f64(&[m, k], &vec![0.25; m * k])
            } else {
                Owned::f32(&[m, k], &vec![0.25; m * k])
            };
            let mut out = Owned::zeros(
                if dtype == DataType::Float64 {
                    DataType::Float64
                } else {
                    DataType::Float32
                },
                &[m, n],
            );
            let mut kernel = MatMulKernel {
                backend: CpuBackend::from_env().unwrap(),
                prepack: MatMulPrepack::new(resources.clone()),
                flops: None,
            };
            kernel.set_constant_inputs(&[false, true]);
            if let Some(state) = &shared {
                assert!(
                    kernel
                        .adopt_shareable_constant_state(Arc::clone(state))
                        .unwrap()
                );
            }
            kernel
                .execute_with_backend(
                    &[a.view(), b.view()],
                    &mut [out.view_mut()],
                    CpuBackend::Generic,
                )
                .unwrap();
            assert_eq!(
                if dtype == DataType::Float64 {
                    out.to_f64()
                } else {
                    out.to_f32().into_iter().map(f64::from).collect()
                },
                vec![k as f64 * 0.125; m * n]
            );
            assert_eq!(books.used(Tier::Host), predicted);
            assert_eq!(kernel.prepack.dense_live_bytes(), predicted);
            if shared.is_none() {
                shared = kernel.shareable_constant_state();
            }
            variants.push(kernel);
        }
        assert_eq!(variants.len(), 3);
        assert!(
            variants
                .iter()
                .all(|kernel| Arc::ptr_eq(&kernel.prepack.weights, &variants[0].prepack.weights))
        );
        drop(variants);
        assert_eq!(
            books.used(Tier::Host),
            predicted,
            "the exported node owner keeps its preparation alive"
        );
        drop(shared);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

/// #1056 decline contract: when the cache is declined, a constant operand
/// retains **nothing** (widened per call and freed), and the result is
/// byte-identical to the admitted run — a pure performance tradeoff, never a
/// numerical one.
#[test]
fn declined_dense_cache_retains_nothing_and_is_byte_identical() {
    let (m, k, n) = (4usize, 40usize, 24usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.011).cos()).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.019).sin()).collect();

    let run = |enabled: bool| -> (Vec<f32>, u64) {
        // Each kernel captures its own verdict at construction.
        let a = Owned::f32(&[m, k], &a_data);
        let b = Owned::f16(&[k, n], &b_data);
        let mut out = Owned::zeros_f32(&[m, n]);
        let mut kernel = MatMulKernel::new(
            CpuMemoryResources::default()
                .with_cache_retention(crate::CpuCacheRetention::new(enabled)),
            None,
            CpuBackend::from_env().unwrap(),
        );
        kernel.set_constant_inputs(&[false, true]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        (out.to_f32(), kernel.prepack.dense_live_bytes())
    };

    let (admitted_out, admitted_bytes) = run(true);
    let (declined_out, declined_bytes) = run(false);

    assert_eq!(
        admitted_bytes,
        (k * n * 4) as u64,
        "admitted holds exactly one 4*k*n f32 copy"
    );
    assert_eq!(declined_bytes, 0, "declined retains nothing resident");
    assert_eq!(
        admitted_out, declined_out,
        "output must be byte-identical whether the cache is admitted or declined"
    );
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn large_f32_constant_is_transposed_only_on_demand_and_shared() {
    let (k, n) = (2048, 2048);
    let b = Owned::f32(&[k, n], &vec![0.25; k * n]);
    let mut owner = MatMulPrepack::new(
        crate::CpuMemoryResources::default()
            .with_cache_retention(crate::CpuCacheRetention::new(true)),
    );
    owner.set_constant_inputs(&[false, true]);
    assert!(
        owner
            .prepare_constants(&[
                None,
                Some(nxrt_ep_api::KernelConstantInput {
                    dtype: b.dtype,
                    shape: &b.shape,
                    bytes: &b.bytes,
                    immutable_owner: None,
                })
            ])
            .unwrap()
    );
    assert_eq!(owner.f32_transpose_stats(), (0, 0));
    let mut peer = constant_b_prepack();
    peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
        .unwrap();
    let first = peer.transposed_b(&b.view(), k, n).unwrap().unwrap();
    let second = owner.transposed_b(&b.view(), k, n).unwrap().unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(owner.f32_transpose_stats(), (1, k * n * 4));
}
