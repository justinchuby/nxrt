use super::*;

#[test]
fn storage_attention_claim_prepares_nonzero_metadata_workspace() {
    use nxrt_ep_api::{OutputMetadata, TensorMetadata, WorkspacePlanning};
    use nxrt_ir::storage_attention::{KV_COMPUTE_DTYPE, KvComputePrecision, OP, SOURCE_OPSET};
    use nxrt_ir::{Attribute, ValueId, static_shape};

    let ep = CpuExecutionProvider::new().unwrap();
    let mut node = Node::new(
        NodeId(0),
        OP,
        (0..3).map(|id| Some(ValueId(id))).collect(),
        vec![ValueId(3)],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.version = Some(1);
    node.attributes
        .insert(SOURCE_OPSET.into(), Attribute::Int(25));
    node.attributes.insert(
        KV_COMPUTE_DTYPE.into(),
        KvComputePrecision::Storage.attribute(),
    );
    let concrete = [vec![1, 4, 2, 3], vec![1, 1, 2, 3], vec![1, 1, 2, 5]];
    let shapes: Vec<_> = concrete
        .iter()
        .map(|shape| static_shape(shape.clone()))
        .collect();
    let dtypes = [DataType::Float32, DataType::Float16, DataType::BFloat16];
    let claim = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(
        matches!(
            claim,
            KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                ..
            }
        ),
        "{claim:?}"
    );
    let kernel = ep.get_kernel(&node, &concrete, 1).unwrap();
    let metadata: Vec<_> = concrete
        .iter()
        .zip(dtypes)
        .map(|(shape, dtype)| TensorMetadata::new(dtype, shape, true))
        .collect();
    let outputs = [OutputMetadata::Unresolved {
        dtype: DataType::Float32,
    }];
    let requirement = kernel
        .workspace_requirement(&metadata, &outputs)
        .unwrap()
        .require_ready()
        .unwrap();
    assert!(
        requirement.capacity.minimum() > 0,
        "registered StorageAttention must prepare its governed scratch before admission"
    );

    node.op_type = "Attention".into();
    node.set_domain("");
    node.version = Some(29);
    node.attributes.clear();
    let claim = ep.supports_op(&node, 29, &shapes, &[DataType::Float32; 3], &[]);
    assert!(
        matches!(
            claim,
            KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::None,
                ..
            }
        ),
        "{claim:?}"
    );
}

#[test]
fn expert_metadata_forwarding_selects_effective_registry_revision_without_compilation() {
    use nxrt_ep_api::{ExpertBankMetadata, KernelFactory, OpKey, WorkspacePlanning};

    use nxrt_ir::weight_layout::{ExpertQuantization, ExpertStorageOrder, ExpertTensorLayout};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Factory {
        block: usize,
        creates: Arc<AtomicUsize>,
    }
    impl KernelFactory for Factory {
        fn weight_delivery(&self, _node: &Node) -> nxrt_ep_api::NodeWeightDelivery {
            nxrt_ep_api::NodeWeightDelivery::Independent(vec![(
                0,
                nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                    boundary: if self.block == 1 {
                        nxrt_ep_api::LazyWeightBoundary::MatMul
                    } else {
                        nxrt_ep_api::LazyWeightBoundary::MatMulNBits
                    },
                    prefetch: true,
                },
            )])
        }
        fn expert_bank_metadata(
            &self,
            _: &nxrt_ir::Graph,
            node: &Node,
        ) -> Result<Vec<ExpertBankMetadata>> {
            Ok(vec![ExpertBankMetadata {
                value: node.inputs()[0].unwrap(),
                layout: ExpertTensorLayout {
                    version: 1,
                    source_shape: vec![1],
                    experts: 1,
                    rows_per_expert: 1,
                    storage_elements_per_row: 1,
                    order: ExpertStorageOrder::ExpertMajor,
                    quantization: Some(ExpertQuantization {
                        bits: 4,
                        block_size: self.block,
                        blocks_per_row: 1,
                    }),
                },
            }])
        }
        fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            self.creates.fetch_add(1, Ordering::Relaxed);
            Err(EpError::KernelFailed(
                "metadata query must not compile a kernel".into(),
            ))
        }
    }
    let creates = Arc::new(AtomicUsize::new(0));
    let mut provider = CpuExecutionProvider::new().unwrap();
    let registry = &mut Arc::get_mut(&mut provider.context).unwrap().registry;
    for (since, end) in [(1, 4), (5, 7)] {
        registry.register_through(
            OpKey::new("MetadataProbe", "test.expert", since),
            end,
            WorkspacePlanning::None,
            Box::new(Factory {
                block: since as usize,
                creates: creates.clone(),
            }),
        );
    }
    let mut graph = nxrt_ir::Graph::new();
    let value = graph.create_value(DataType::Uint8, nxrt_ir::static_shape([1]));
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "MetadataProbe",
        vec![Some(value)],
        vec![],
    );
    node.set_domain("test.expert");
    assert!(
        provider
            .expert_bank_metadata(&graph, &node)
            .unwrap()
            .is_empty()
    );
    for (opset, expected) in [
        (1, Some(1)),
        (4, Some(1)),
        (5, Some(5)),
        (7, Some(5)),
        (8, None),
    ] {
        graph.set_opset_import(node.domain(), opset);
        assert_eq!(
            provider
                .weight_delivery(&node, graph.effective_opset(&node).unwrap())
                .input(0)
                .boundary(),
            expected.map(|v| if v == 1 {
                nxrt_ep_api::LazyWeightBoundary::MatMul
            } else {
                nxrt_ep_api::LazyWeightBoundary::MatMulNBits
            })
        );
        assert_eq!(
            provider.weight_delivery(&node, opset).input(1),
            nxrt_ep_api::LazyWeightDelivery::Resident
        );
        let facts = provider.expert_bank_metadata(&graph, &node).unwrap();
        assert_eq!(
            facts
                .first()
                .map(|f| f.layout.quantization.unwrap().block_size),
            expected
        );
    }
    // A real per-node source revision takes precedence over graph imports.
    node.version = Some(1);
    assert_eq!(
        provider.expert_bank_metadata(&graph, &node).unwrap()[0]
            .layout
            .quantization
            .unwrap()
            .block_size,
        1
    );
    node.op_type = "UnregisteredProbe".into();
    assert!(
        provider
            .expert_bank_metadata(&graph, &node)
            .unwrap()
            .is_empty()
    );
    assert_eq!(creates.load(Ordering::Relaxed), 0);
}

#[test]
fn static_constant_preparation_uses_versioned_factory_without_creating_kernel() {
    use nxrt_ep_api::{KernelConstantInput, KernelFactory, OpKey, WorkspacePlanning};
    struct Factory(u32);
    impl KernelFactory for Factory {
        fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            panic!("static preparation must not construct a runtime kernel")
        }
        fn prepare_static_constants(
            &self,
            node: &Node,
            constant_inputs: &[bool],
            constants: &[Option<KernelConstantInput<'_>>],
        ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
            assert_eq!(node.op_type, "ConstantProbe");
            assert_eq!(constant_inputs, [false, true]);
            assert!(constants[0].is_none());
            assert_eq!(constants[1].as_ref().unwrap().bytes, 1.25f32.to_le_bytes());
            if self.0 == 99 {
                return Err(EpError::KernelFailed(
                        "ConstantProbe: preparation rejected test storage; bind readable immutable bytes".into(),
                    ));
            }
            Ok(Some(std::sync::Arc::new(self.0)))
        }
    }
    struct NoPreparation;
    impl KernelFactory for NoPreparation {
        fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            panic!("a factory with no preparation capability must not be created")
        }
    }
    let mut provider = CpuExecutionProvider::new().unwrap();
    let registry = &mut std::sync::Arc::get_mut(&mut provider.context)
        .unwrap()
        .registry;
    for (since, through, id) in [(1, 12, 1), (13, 18, 13), (20, 20, 20), (21, 21, 99)] {
        registry.register_through(
            OpKey::new("ConstantProbe", "", since),
            through,
            WorkspacePlanning::None,
            Box::new(Factory(id)),
        );
    }
    registry.register(
        OpKey::new("ConstantProbe", "pkg.nxrt._private", 3),
        WorkspacePlanning::None,
        Box::new(Factory(7)),
    );
    registry.register(
        OpKey::new("NoPreparation", "", 1),
        WorkspacePlanning::None,
        Box::new(NoPreparation),
    );
    let bytes = 1.25f32.to_le_bytes();
    let constants = [
        None,
        Some(KernelConstantInput {
            dtype: nxrt_ir::DataType::Float32,
            shape: &[1],
            bytes: &bytes,
            immutable_owner: None,
        }),
    ];
    for (domain, opset, expected) in [
        ("", 0, None),
        ("", 1, Some(1)),
        ("ai.onnx", 12, Some(1)),
        ("", 13, Some(13)),
        ("ai.onnx", 18, Some(13)),
        ("", 19, None),
        ("", 20, Some(20)),
        ("", 22, None),
        ("other.domain", 20, None),
        ("pkg.nxrt._private", 2, None),
        ("pkg.nxrt._private", 3, Some(7)),
    ] {
        let mut node = Node::new(nxrt_ir::NodeId(0), "ConstantProbe", vec![], vec![]);
        node.set_domain(domain);
        let state = provider
            .prepare_static_constants(&node, opset, &[false, true], &constants)
            .unwrap();
        assert_eq!(
            state.map(|s| *s.downcast_ref::<u32>().unwrap()),
            expected,
            "domain={domain}, opset={opset}"
        );
    }
    let node = Node::new(nxrt_ir::NodeId(0), "ConstantProbe", vec![], vec![]);
    let error = provider
        .prepare_static_constants(&node, 21, &[false, true], &constants)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("ConstantProbe: preparation rejected test storage")
    );
    let node = Node::new(nxrt_ir::NodeId(0), "NoPreparation", vec![], vec![]);
    assert!(
        provider
            .prepare_static_constants(&node, 1, &[false, true], &constants)
            .unwrap()
            .is_none()
    );
    assert!(provider.context.local_workspace.get().is_none());
}

#[test]
fn logarithmic_reductions_apply_opset_28_float_boundary_at_admission() {
    let ep = CpuExecutionProvider::new().unwrap();
    for op_type in ["ReduceLogSum", "ReduceLogSumExp"] {
        let node = Node::new(NodeId(0), op_type, vec![], vec![]);
        assert!(
            !ep.supports_op(&node, 27, &[], &[DataType::Int64], &[])
                .is_supported(),
            "{op_type} opset 27 requires graph conversion"
        );

        let current = ep.supports_op(&node, 29, &[], &[DataType::Int64], &[]);
        assert!(
            !current.is_supported(),
            "{op_type} opset 29 must reject Int64"
        );
        let current_reason = current
            .reason()
            .expect("opset-28 rejection must explain the boundary");
        assert!(
            current_reason.contains("does not accept Int64 data at opset 29"),
            "{current_reason}"
        );
        assert!(
            current_reason.contains("opset-28 schema is float-only"),
            "{current_reason}"
        );
        assert!(
            ep.supports_op(&node, 29, &[], &[DataType::Float64], &[])
                .is_supported(),
            "{op_type} opset 29 accepts Float64"
        );
    }
}

#[test]
fn execution_workspace_keeps_one_managed_peak_and_yields_idle_backing_to_kv() {
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let books = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let first = CpuExecutionProvider::with_resources(resources.clone()).unwrap();
    let second = CpuExecutionProvider::with_resources(resources).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let slot = first
        .allocate_workspace(nxrt_ep_api::CapacityRange::exact(64), 16, role)
        .unwrap();
    let identity = slot.managed_owner().unwrap().identity();
    let wrapper = std::ptr::from_ref(slot.managed_owner().unwrap());
    let buffer = slot.into_buffer();
    first
        .deallocate_workspace(nxrt_ep_api::WorkspaceAllocation::new(buffer))
        .unwrap();
    for _ in 0..32 {
        let next = second
            .allocate_workspace(nxrt_ep_api::CapacityRange::exact(16), 8, role)
            .unwrap();
        assert_eq!(next.managed_owner().unwrap().identity(), identity);
        assert_eq!(std::ptr::from_ref(next.managed_owner().unwrap()), wrapper);
        assert_eq!(next.len(), 64);
        second.deallocate_workspace(next).unwrap();
    }
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
    let snapshot = manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations.len(), 1);
    assert_eq!(snapshot.allocations[0].role, role);
    let kv = books
        .reserve(Tier::Host, 64, MemoryRole::KvCache, HolderId::new(99))
        .unwrap();
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    drop(kv);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn optional_host_workspace_upgrade_preserves_mandatory_owner_and_weights() {
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let books = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        80,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = CpuExecutionProvider::with_resources(resources).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let mut current = Some(
        ep.allocate_workspace(nxrt_ep_api::CapacityRange::exact(16), 16, role)
            .unwrap(),
    );
    let identity = current
        .as_ref()
        .unwrap()
        .managed_owner()
        .unwrap()
        .identity();
    // SAFETY: exclusive access to 16 live Host bytes; no workspace view exists.
    unsafe {
        current
            .as_mut()
            .unwrap()
            .as_mut_ptr()
            .cast::<u8>()
            .write_bytes(0x5a, 16);
    }
    let weight = books
        .reserve(Tier::Host, 32, MemoryRole::Weights, HolderId::new(99))
        .unwrap();
    let service = ep.synchronous_host_workspace().unwrap();
    assert!(!service.try_upgrade(&mut current, 48, 64, role).unwrap());
    assert_eq!(
        current
            .as_ref()
            .unwrap()
            .managed_owner()
            .unwrap()
            .identity(),
        identity
    );
    // SAFETY: refusal retained the original live allocation and its contents.
    assert!(
        unsafe { std::slice::from_raw_parts(current.as_ref().unwrap().as_ptr().cast::<u8>(), 16) }
            .iter()
            .all(|byte| *byte == 0x5a)
    );
    assert_eq!(books.used(Tier::Host), 48);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = ManagedHostWorkspaceSlot::take(&mut current, ep.device).unwrap();
        panic!("injected operation unwind");
    }));
    assert!(unwind.is_err());
    assert_eq!(
        current
            .as_ref()
            .unwrap()
            .managed_owner()
            .unwrap()
            .identity(),
        identity
    );
    assert_eq!(books.used(Tier::Host), 48);
    drop(weight);
    assert!(service.try_upgrade(&mut current, 48, 64, role).unwrap());
    let identity = current
        .as_ref()
        .unwrap()
        .managed_owner()
        .unwrap()
        .identity();
    assert_eq!(current.as_ref().unwrap().len(), 48);
    assert_eq!(current.as_ref().unwrap().alignment(), 64);
    assert_eq!(books.used(Tier::Host), 48);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    for _ in 0..128 {
        assert!(service.try_upgrade(&mut current, 48, 64, role).unwrap());
        assert_eq!(
            current
                .as_ref()
                .unwrap()
                .managed_owner()
                .unwrap()
                .identity(),
            identity
        );
    }
    ep.deallocate_workspace(current.take().unwrap()).unwrap();
    assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 48);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn cold_host_workspace_replacement_retires_active_peak_before_exact_admission() {
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let books = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = CpuExecutionProvider::with_resources(resources).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let mut old = Some(
        ep.allocate_workspace(nxrt_ep_api::CapacityRange::exact(64), 64, role)
            .unwrap(),
    );
    let identity = old.as_ref().unwrap().managed_owner().unwrap().identity();
    assert!(
        books
            .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
            .is_err()
    );
    let service = ep.synchronous_host_workspace().unwrap();
    let fresh = service.replace_tight(&mut old, 8, 16, role).unwrap();
    assert!(old.is_none());
    assert_eq!(fresh.len(), 8);
    assert_eq!(fresh.alignment(), 16);
    assert_ne!(fresh.managed_owner().unwrap().identity(), identity);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    assert_eq!(manager.process_used(Tier::Host), 8);
    let weight = books
        .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
        .unwrap();
    assert_eq!(books.used(Tier::Host), 48);
    ep.deallocate_workspace(fresh).unwrap();
    drop(weight);
    assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 8);
    assert_eq!(books.used(Tier::Host), 0);
}
