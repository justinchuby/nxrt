use super::*;

#[test]
fn nbits_shape_variants_share_one_native_pack_within_the_session_node() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(33)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(3)],
    );
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(nxrt_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 4], vec![0x39; 36]);
    // Half scales require native preparation; f32 contiguous wire scales borrow.
    let scales = init(
        "scales",
        DataType::Float16,
        vec![3, 3],
        [0x3000u16.to_le_bytes(); 9].concat(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", 33), ("N", 3), ("bits", 2), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let governor = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(governor.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    for rows in [3, 1, 5, 1] {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 33],
            &[0.25f32.to_le_bytes(); 165][..rows * 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        // Repeated 2-bit values 1,2,3,0 with implicit zero 2 sum to -17 over K.
        assert_eq!(
            output[0].as_bytes(),
            &[(-0.53125f32).to_le_bytes(); 15][..rows * 3].concat()
        );
        assert_eq!(
            governor.used(Tier::Host),
            72 + manager.process_used(Tier::Host),
            "activation shape variants must share 36 wire bytes and 9 f32 scales"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "the test must construct distinct shape-specialized kernels"
    );
    let mut peer = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![1, 33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[(-0.53125f32).to_le_bytes(); 3].concat()
    );
    assert_eq!(
        governor.used(Tier::Host),
        144 + manager.process_used(Tier::Host),
        "separate sessions own separate node state"
    );
    drop(executor);
    assert_eq!(
        governor.used(Tier::Host),
        72 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(governor.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn matmul_shape_variants_share_node_weights_without_crossing_nodes_or_sessions() {
    use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthorityId,
        MemoryAuthority, MemoryLease, AllocationRegistry,
    };
    struct FixedBooks(MemoryLedger);
    impl MemoryAuthority for FixedBooks {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.0.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.0.reserve(tier, bytes, role, holder)
        }
        fn try_reserve_range(
            &self,
            tier: Tier,
            capacity: nxrt_memory_governor::CapacityRange,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<Option<MemoryLease>, MemoryError> {
            self.0.try_reserve_range(tier, capacity, role, holder)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.used(tier)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.available(tier)
        }
    }
    // Half conversions retain the original exact per-node/peer budgets. F64
    // must instead execute all shapes under zero narrowed-weight capacity.
    for weight_dtype in [DataType::BFloat16, DataType::Float64] {
        let activation_dtype = if weight_dtype == DataType::Float64 {
            DataType::Float64
        } else {
            DataType::Float32
        };
        for nodes in [1usize, 2] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let a = graph.create_named_value("a", activation_dtype, vec![]);
            graph.mark_value_shape_unknown(a);
            graph.add_input(a);
            let b = graph.create_named_value("b", weight_dtype, static_shape([3, 2]));
            graph.set_initializer(
                b,
                WeightRef::Inline(
                    nxrt_ir::TensorData::from_raw(
                        weight_dtype,
                        vec![3, 2],
                        if weight_dtype == DataType::Float64 {
                            [0.5f64.to_le_bytes(); 6].concat()
                        } else {
                            [half::bf16::from_f32(0.5).to_le_bytes(); 6].concat()
                        },
                    )
                    .into(),
                ),
            );
            for index in 0..nodes {
                let y = graph.create_named_value(format!("y{index}"), activation_dtype, vec![]);
                graph.mark_value_shape_unknown(y);
                graph.add_output(y);
                graph.insert_node(Node::new(
                    NodeId(index as u32),
                    "MatMul",
                    vec![Some(a), Some(b)],
                    vec![y],
                ));
            }
            let expected = if weight_dtype == DataType::Float64 {
                0
            } else {
                24 * nodes as u64
            };
            assert_eq!(
                nxrt_ep_cpu::matmul_dense_cache_predicted_bytes(&graph),
                expected
            );
            // Enough for four node/session owners, too small for an optional native
            // SGEMM panel. No pressure registration can hide duplicate preparation
            // or let a denied optional pack evict another node's idle dense payload.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let retains_transpose = weight_dtype != DataType::Float64
                && nxrt_ep_cpu::backend::CpuBackend::from_env()
                    .expect("resolve CPU GEMM backend")
                    == nxrt_ep_cpu::backend::CpuBackend::Accelerate;
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let retains_transpose = false;
            let weight_budget = if weight_dtype == DataType::Float64 {
                0
            } else if retains_transpose {
                192
            } else {
                96
            };
            let weight = Tensor::from_raw(
                weight_dtype,
                vec![3, 2],
                &if weight_dtype == DataType::Float64 {
                    [0.5f64.to_le_bytes(); 6].concat()
                } else {
                    [half::bf16::from_f32(0.5).to_le_bytes(); 6].concat()
                },
            )
            .unwrap();
            let sizing = CpuExecutionProvider::new().unwrap();
            let mut workspace = WorkspaceRequirement::NONE;
            for m in [3, 1, 5, 2, 4, 1] {
                let input = Tensor::from_raw(
                    activation_dtype,
                    vec![m, 3],
                    &if activation_dtype == DataType::Float64 {
                        vec![0.25f64.to_le_bytes(); m * 3].concat()
                    } else {
                        vec![0.25f32.to_le_bytes(); m * 3].concat()
                    },
                )
                .unwrap();
                super::super::bindings::merge_workspace_peak(
                    &mut workspace,
                    cpu_fixture_workspace(&sizing, &graph, NodeId(0), &[&input, &weight], &[m, 2]),
                );
            }
            let books = Arc::new(FixedBooks(MemoryLedger::new(
                LeaseLedger::new_for_device(
                    DeviceKey::HOST,
                    0,
                    weight_budget + workspace.capacity.preferred(),
                    0,
                ),
            )));
            let manager = AllocationRegistry::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let memory = nxrt_ep_cpu::DerivedWeightMemory::governed(
                books.as_ref(),
                HolderId::new(13),
            )
            .unwrap();
            let resources =
                nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
                    .unwrap()
                    .with_workspace_pool(pool.clone())
                    .unwrap();
            let cpu: Arc<dyn ExecutionProvider> =
                Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
            let mut executor = crate::session_build::build(
                graph.clone(),
                Arc::new(WeightStore::new()),
                cpu.clone(),
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            let mut resident_expected = expected;
            for m in [3, 1, 5, 2, 4, 1] {
                if retains_transpose && m == 1 {
                    resident_expected = 2 * expected;
                }
                let input = Tensor::from_raw(
                    activation_dtype,
                    vec![m, 3],
                    &if activation_dtype == DataType::Float64 {
                        vec![0.25f64.to_le_bytes(); m * 3].concat()
                    } else {
                        vec![0.25f32.to_le_bytes(); m * 3].concat()
                    },
                )
                .unwrap();
                let live = cpu_fixture_workspace(
                    &sizing,
                    &executor.graph,
                    NodeId(0),
                    &[&input, &weight],
                    &[m, 2],
                );
                let outputs = executor.run(&[("a", &input)]).unwrap();
                assert_eq!(outputs.len(), nodes);
                for output in &outputs {
                    assert_eq!(output.shape, [m, 2]);
                    assert_eq!(
                        output.as_bytes(),
                        if activation_dtype == DataType::Float64 {
                            vec![0.375f64.to_le_bytes(); m * 2].concat()
                        } else {
                            vec![0.375f32.to_le_bytes(); m * 2].concat()
                        }
                    );
                }
                drop(outputs);
                assert_eq!(
                    manager.process_used(Tier::Host),
                    live.capacity.preferred(),
                    "the selected workspace phase must be physically funded independently of retained weights"
                );
                pool.trim_idle(u64::MAX).unwrap();
                assert_eq!(manager.process_used(Tier::Host), 0);
                assert_eq!(
                    books.used(Tier::Host),
                    resident_expected,
                    "activation shape changes cannot multiply node-owned weights"
                );
            }
            assert!(
                executor.cache.stats().entries >= 2 * nodes,
                "the fixture must compile multiple shape variants per node"
            );
            let mut peer = crate::session_build::build(
                graph,
                Arc::new(WeightStore::new()),
                cpu,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let input = Tensor::from_raw(
                activation_dtype,
                vec![1, 3],
                &if activation_dtype == DataType::Float64 {
                    [0.25f64.to_le_bytes(); 3].concat()
                } else {
                    [0.25f32.to_le_bytes(); 3].concat()
                },
            )
            .unwrap();
            assert_eq!(peer.run(&[("a", &input)]).unwrap().len(), nodes);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert_eq!(
                books.used(Tier::Host),
                resident_expected + expected,
                "the decode-only peer owns one independent final B representation"
            );
            drop(executor);
            assert_eq!(books.used(Tier::Host), expected);
            drop(peer);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}

#[test]
fn nbits_shape_variants_share_one_dense_weight_within_the_session_node() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    // Unknown-rank ONNX inputs allow vector/matrix/batched-vector shapes. All
    // have one row, so every backend exercises the resident NK dense route.
    graph.mark_value_shape_unknown(a);
    graph.mark_value_shape_unknown(y);
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(nxrt_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 8], vec![0x98; 72]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![3, 3],
        [0.125f32.to_le_bytes(); 9].concat(),
    );
    let groups = init(
        "groups",
        DataType::Int32,
        vec![33],
        (0..33i32).flat_map(|i| (i / 16).to_le_bytes()).collect(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales), None, Some(groups)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", 33), ("N", 3), ("bits", 4), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for shape in [vec![33], vec![1, 33], vec![1, 1, 33], vec![1, 33]] {
        let mut expected_shape = shape[..shape.len() - 1].to_vec();
        expected_shape.push(3);
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &[0.25f32.to_le_bytes(); 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, expected_shape);
        // Nibbles 8,9 with implicit zero 8 give sixteen ones over K=33.
        assert_eq!(output[0].as_bytes(), &[0.5f32.to_le_bytes(); 3].concat());
        assert_eq!(
            books.used(Tier::Host),
            396 + manager.process_used(Tier::Host),
            "all activation ranks must share one 33*3 f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct resolved activation ranks must build separate kernels"
    );
    let mut peer = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[0.5f32.to_le_bytes(); 3].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        792 + manager.process_used(Tier::Host),
        "sessions must own distinct expansions"
    );
    drop(executor);
    assert_eq!(
        books.used(Tier::Host),
        396 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn nbits_native_shape_variants_borrow_wire_weights_without_retained_packs() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    // Dynamic rows compile distinct shape variants of one native wire-weight node.
    graph.mark_value_shape_unknown(a);
    graph.mark_value_shape_unknown(y);
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(nxrt_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![16, 4, 16], vec![0x98; 1024]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![16, 4],
        [0.125f32.to_le_bytes(); 64].concat(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", 128), ("N", 16), ("bits", 4), ("block_size", 32)] {
        node.attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for shape in [vec![3, 128], vec![4, 128], vec![5, 128], vec![3, 128]] {
        let rows = shape[0];
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &[0.25f32.to_le_bytes(); 128].repeat(rows).concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, [rows, 16]);
        assert_eq!(
            output[0].as_bytes(),
            &[2.0f32.to_le_bytes(); 16].repeat(rows).concat()
        );
        assert!(
            manager.process_used(Tier::Host) > 0,
            "execution must exercise real governed workspace"
        );
        assert_eq!(
            books.used(Tier::Host),
            manager.process_used(Tier::Host),
            "native wire weights must not create a retained reference pack or f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct resolved activation shapes must build separate kernels"
    );
    let mut peer = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 128],
        &[0.25f32.to_le_bytes(); 384].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[2.0f32.to_le_bytes(); 48].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        manager.process_used(Tier::Host),
        "separate sessions borrow wire weights without retained reference packs"
    );
    drop(executor);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[2.0f32.to_le_bytes(); 48].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        manager.process_used(Tier::Host),
        "other session teardown preserves native numerical execution and workspace ownership"
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}
