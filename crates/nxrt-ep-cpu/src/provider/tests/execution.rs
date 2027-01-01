use super::*;

#[test]
fn cold_host_workspace_preflight_preserves_invalid_borrowed_and_foreign_owners() {
    use nxrt_memory_api::MemoryRole;
    let ep = CpuExecutionProvider::new().unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let mut old = Some(
        ep.allocate_workspace(nxrt_ep_api::CapacityRange::exact(32), 16, role)
            .unwrap(),
    );
    let identity = old.as_ref().unwrap().managed_owner().unwrap().identity();
    let service = ep.synchronous_host_workspace().unwrap();
    for (minimum, alignment, request_role) in [
        (0, 16, role),
        (8, 3, role),
        (8, 16, MemoryRole::Weights),
        (8, 16, MemoryRole::Workspace { step_scoped: false }),
    ] {
        assert!(
            service
                .replace_tight(&mut old, minimum, alignment, request_role)
                .is_err()
        );
        assert!(
            service
                .try_upgrade(&mut old, minimum, alignment, request_role)
                .is_err()
        );
        assert_eq!(
            old.as_ref().unwrap().managed_owner().unwrap().identity(),
            identity
        );
    }
    let view = old
        .as_ref()
        .unwrap()
        .managed_owner()
        .unwrap()
        .view(0, 8)
        .unwrap();
    assert!(service.try_upgrade(&mut old, 64, 16, role).is_err());
    let error = service.replace_tight(&mut old, 8, 16, role).unwrap_err();
    assert!(
        error.to_string().contains("outstanding owned views"),
        "{error}"
    );
    assert_eq!(
        old.as_ref().unwrap().managed_owner().unwrap().identity(),
        identity
    );
    drop(view);
    let other = CpuExecutionProvider::new().unwrap();
    assert!(
        other
            .synchronous_host_workspace()
            .unwrap()
            .try_upgrade(&mut old, 64, 16, role)
            .is_err()
    );
    assert!(
        other
            .synchronous_host_workspace()
            .unwrap()
            .replace_tight(&mut old, 8, 16, role)
            .is_err()
    );
    assert_eq!(
        old.as_ref().unwrap().managed_owner().unwrap().identity(),
        identity
    );
    ep.deallocate_workspace(old.take().unwrap()).unwrap();
}

#[test]
fn governed_workspace_requires_the_same_host_authority_as_weights() {
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger,
    };
    let books = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64,
        0,
    )));
    let resources = CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap();
    let ep = CpuExecutionProvider::with_resources(resources.clone()).unwrap();
    assert!(
        ep.allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(16),
            16,
            nxrt_memory_api::MemoryRole::Workspace { step_scoped: true }
        )
        .unwrap_err()
        .to_string()
        .contains("no Host workspace resource domain")
    );
    let other = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64,
        0,
    )));
    let pool = HostWorkspacePool::governed(&AllocationRegistry::new().unwrap(), other).unwrap();
    assert!(
        resources
            .with_workspace_pool(pool)
            .err()
            .unwrap()
            .to_string()
            .contains("different Host authorities")
    );
}

#[test]
fn ungoverned_cpu_workspace_reuses_real_backing_without_inventing_a_budget() {
    let ep = CpuExecutionProvider::new().unwrap();
    let role = nxrt_memory_api::MemoryRole::Workspace { step_scoped: true };
    let first = ep
        .allocate_workspace(nxrt_ep_api::CapacityRange::exact(64), 16, role)
        .unwrap();
    let identity = first.managed_owner().unwrap().identity();
    assert!(ep.workspace_pool().unwrap().authority_id().is_none());
    ep.deallocate_workspace(first).unwrap();
    let next = ep
        .allocate_workspace(nxrt_ep_api::CapacityRange::exact(32), 16, role)
        .unwrap();
    assert_eq!(next.managed_owner().unwrap().identity(), identity);
    ep.deallocate_workspace(next).unwrap();
}

#[test]
fn expert_partition_preparation_preserves_cpu_order_and_is_explicit() {
    let mut cpu = CpuExecutionProvider::with_resources_and_backend(
        CpuMemoryResources::default(),
        crate::CpuBackend::Generic,
    );
    cpu.initialize(&EpConfig::default()).unwrap();
    let names = |passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>>| {
        passes
            .iter()
            .map(|pass| pass.name().to_owned())
            .collect::<Vec<_>>()
    };
    let sparse = names(cpu.partition_preparation_passes());
    assert_eq!(
        sparse,
        ["AffineGatherFusion", "DequantizePackedGatherFusion"]
    );
    let mut ordinary = sparse;
    ordinary.extend(names(cpu.custom_passes()));
    let target = std::sync::Arc::new(CpuExecutionProvider::with_resources_and_backend(
        CpuMemoryResources::default(),
        crate::CpuBackend::Generic,
    ));
    let hybrid = cpu
        .fork_with_all_expert_body_provider(
            target,
            nxrt_ep_api::ExpertPlacementPolicy::Cached(
                nxrt_ep_api::ExpertCachePolicy::new(2 << 20, 0.5, 8).unwrap(),
            ),
        )
        .unwrap();
    let preparation = names(hybrid.partition_preparation_passes());
    assert!(
        preparation
            .iter()
            .any(|name| name == "QuantizedGroupedFusion")
    );
    assert!(
        preparation
            .iter()
            .any(|name| name == "DequantizePackedGatherFusion")
    );
    let compute = names(hybrid.custom_passes());
    assert!(!compute.iter().any(|name| preparation.contains(name)));
    let mut combined = preparation;
    combined.extend(compute);
    // Sparse roots and directly decoded grouped banks do not compete;
    // only the relative phase of the routed boundary changes.
    for passes in [&combined, &ordinary] {
        let grouped = passes
            .iter()
            .position(|name| name == "QuantizedGroupedFusion")
            .unwrap();
        let transpose = passes
            .iter()
            .position(|name| name == "GroupedMatMulTransposeFusion")
            .unwrap();
        assert!(transpose < grouped);
        let silu = passes.iter().position(|name| name == "LocalSwish").unwrap();
        assert!(grouped < silu);
        if let Some(softmax) = passes
            .iter()
            .position(|name| name == "SoftmaxFirstMoeFusion")
        {
            assert!(grouped < softmax && softmax < silu);
        }
    }
    let expansion = combined
        .iter()
        .position(|name| name == "SoftmaxFirstMoeExpansion")
        .unwrap();
    let grouped = combined
        .iter()
        .position(|name| name == "QuantizedGroupedFusion")
        .unwrap();
    assert!(expansion < grouped);
    assert!(
        !ordinary
            .iter()
            .any(|name| name == "SoftmaxFirstMoeExpansion")
    );
    combined.remove(expansion);
    combined.sort();
    ordinary.sort();
    assert_eq!(
        combined, ordinary,
        "each normalization must run exactly once"
    );
}

#[test]
fn identity_and_lifecycle() {
    let mut ep = CpuExecutionProvider::new().unwrap();
    assert_eq!(ep.name(), "cpu_ep");
    assert_eq!(ep.device_type(), DeviceType::Cpu);
    assert_eq!(ep.device_id(), DeviceId::cpu());
    ep.initialize(&EpConfig::default()).unwrap();
    assert!(ep.initialized);
    ep.shutdown().unwrap();
    assert!(!ep.initialized);
}

#[test]
fn graph_view_capabilities_follow_the_cpu_kernel_registry() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let input = graph.create_value(DataType::Float32, static_shape([2]));
    let add_out = graph.create_value(DataType::Float32, static_shape([2]));
    let custom_out = graph.create_value(DataType::Float32, static_shape([2]));
    let relu_out = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(input), Some(input)],
        vec![add_out],
    ));
    let custom = graph.insert_node(Node::new(
        NodeId(0),
        "UnregisteredCustom",
        vec![Some(add_out)],
        vec![custom_out],
    ));
    let relu = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(custom_out)],
        vec![relu_out],
    ));
    graph.add_output(relu_out);

    let frozen = FrozenGraph::build(graph).unwrap();
    let view = frozen.view();
    let ep = CpuExecutionProvider::new().unwrap();
    let claims = OrtGraphView::new(&view).query_capabilities(&ep).unwrap();
    assert_eq!(claims.len(), 2);
    assert_eq!(claims[0].node_ids, vec![add]);
    assert_eq!(claims[1].node_ids, vec![relu]);
    let registry = ep.registry().unwrap();
    assert!(registry.supports("Add", "", 29));
    assert!(!registry.supports("UnregisteredCustom", "", 29));
    assert!(registry.supports("Relu", "", 29));
    assert!(!claims.iter().any(|claim| claim.node_ids.contains(&custom)));
}

#[test]
fn gemm_direct_calls_require_current_revision_and_matching_types() {
    let ep = CpuExecutionProvider::new().unwrap();
    let node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
    let shapes = [static_shape([2, 3]), static_shape([3, 4])];
    let mixed = [DataType::Float64, DataType::Float32];
    let homogeneous = [DataType::Float64, DataType::Float64];
    let unsupported = [DataType::Float32, DataType::Int32];
    assert!(
        !ep.supports_op(&node, 28, &shapes, &mixed, &[])
            .is_supported()
    );
    assert!(
        !ep.supports_op(&node, 29, &shapes, &mixed, &[])
            .is_supported()
    );
    assert!(
        ep.supports_op(&node, 29, &shapes, &homogeneous, &[])
            .is_supported()
    );
    assert!(
        !ep.supports_op(&node, 29, &shapes, &unsupported, &[])
            .is_supported()
    );
}

#[test]
fn allocate_deallocate_single_free_and_aligned() {
    let ep = CpuExecutionProvider::new().unwrap();
    let buf = ep.allocate(256, 64).unwrap();
    assert_eq!(buf.len(), 256);
    assert_eq!(buf.alignment(), 64);
    assert_eq!(buf.device(), DeviceId::cpu());
    // 64-byte aligned base.
    assert_eq!(buf.as_ptr() as usize % 64, 0);
    // Single free — a double free would trip ASan/Miri.
    ep.deallocate(buf).unwrap();
}

#[test]
fn allocate_zero_size_is_nonnull() {
    let ep = CpuExecutionProvider::new().unwrap();
    let buf = ep.allocate(0, 16).unwrap();
    assert_eq!(buf.len(), 0);
    assert!(!buf.as_ptr().is_null());
    ep.deallocate(buf).unwrap();
}

/// `deallocate` must be a no-op free for a borrowed buffer: it aliases
/// memory the EP never allocated (here a `Vec`), so freeing it would be UB.
/// After deallocation the backing must remain fully valid.
#[test]
fn deallocate_borrowed_buffer_is_a_noop_free() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mut backing = vec![42u8; 128];
    let ptr = backing.as_mut_ptr() as *mut c_void;
    // SAFETY: `ptr`/`len` name `backing`'s live allocation; `backing`
    // outlives the buffer, we never write through it, and `deallocate` must
    // skip the free because the buffer is borrowed.
    let buf = unsafe { DeviceBuffer::from_borrowed_parts(ptr, ep.device_id(), 128, 1) };
    assert!(buf.is_borrowed());
    ep.deallocate(buf).unwrap();
    // No free happened: the Vec is still valid and unmodified.
    assert!(backing.iter().all(|&b| b == 42));
    backing[0] = 1; // proves the allocation is live (would be UAF if freed)
    assert_eq!(backing[0], 1);
}

#[test]
fn allocate_rejects_bad_alignment() {
    let ep = CpuExecutionProvider::new().unwrap();
    assert!(matches!(ep.allocate(16, 0), Err(EpError::AlignmentError)));
    assert!(matches!(
        ep.allocate(16, 24), // not a power of two
        Err(EpError::AlignmentError)
    ));
}

#[test]
fn copy_moves_bytes_and_checks_size() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mut src = ep.allocate(16, 16).unwrap();
    let mut dst = ep.allocate(16, 16).unwrap();
    // Write a pattern into src.
    // SAFETY: host buffer of 16 bytes, unique &mut access.
    unsafe {
        let p = src.as_mut_ptr() as *mut u8;
        for i in 0..16u8 {
            *p.add(i as usize) = i;
        }
    }
    ep.copy(&src, &mut dst, 16).unwrap();
    // SAFETY: dst is a valid 16-byte host buffer.
    unsafe {
        let p = dst.as_ptr() as *const u8;
        for i in 0..16u8 {
            assert_eq!(*p.add(i as usize), i);
        }
    }
    // Oversized copy is rejected.
    assert!(ep.copy(&src, &mut dst, 32).is_err());
    ep.deallocate(src).unwrap();
    ep.deallocate(dst).unwrap();
}

#[test]
fn deallocate_rejects_cross_device_buffer() {
    let ep = CpuExecutionProvider::new().unwrap();
    // Fabricate a buffer tagged with a CUDA device to trip invariant #3.
    let boxed = vec![0u8; 8].into_boxed_slice();
    let ptr = Box::into_raw(boxed) as *mut c_void;
    // SAFETY: valid 8-byte host allocation; we only use it to exercise the
    // device assert. The allocation is reclaimed after catching the panic.
    let foreign = unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cuda(0), 8, 8) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ep.deallocate(foreign); // must panic before freeing
    }));
    let panic = result.expect_err("cross-device deallocate must panic before freeing");
    let message = if let Some(message) = panic.downcast_ref::<String>() {
        message.as_str()
    } else if let Some(message) = panic.downcast_ref::<&str>() {
        *message
    } else {
        panic!("cross-device deallocate panic used a non-string payload");
    };
    assert!(
        message.contains("cpu_ep: refusing to deallocate a buffer from device"),
        "unexpected deallocate panic: {message}"
    );
    assert!(
        message.contains("Cuda") || message.contains("cuda"),
        "cross-device deallocate panic did not identify the foreign CUDA device: {message}"
    );
    // SAFETY: `deallocate` panicked before freeing, so `ptr` still names the
    // original boxed slice allocation.
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            ptr as *mut u8,
            8,
        )));
    }
}

#[test]
fn get_kernel_dispatches_phase1_ops() {
    let ep = CpuExecutionProvider::new().unwrap();
    for (i, op) in crate::kernels::PHASE1_OPS.iter().enumerate() {
        let random = matches!(
            *op,
            "RandomNormal" | "RandomNormalLike" | "RandomUniform" | "RandomUniformLike"
        );
        let random_like = matches!(*op, "RandomNormalLike" | "RandomUniformLike");
        let inputs = if random_like {
            vec![Some(nxrt_ir::ValueId(0))]
        } else {
            Vec::new()
        };
        let outputs = if random {
            vec![nxrt_ir::ValueId(1)]
        } else {
            Vec::new()
        };
        let mut node = Node::new(nxrt_ir::NodeId(i as u32), *op, inputs, outputs);
        let shapes = if *op == "Einsum" {
            node.attributes
                .insert("equation".into(), Attribute::String(b"i->i".to_vec()));
            vec![vec![2]]
        } else if random_like {
            vec![vec![2]]
        } else {
            Vec::new()
        };
        match *op {
            "BitShift" => {
                node.attributes
                    .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
            }
            "Pack" | "Unpack" => {
                node.attributes.insert("bits".into(), Attribute::Int(3));
            }
            "RandomNormal" | "RandomUniform" => {
                node.attributes
                    .insert("shape".into(), Attribute::Ints(vec![2]));
            }
            _ => {}
        }
        let since = ep
            .context
            .registry
            .earliest_since_version(op, "")
            .unwrap_or_else(|| panic!("no standard-domain registration for {op}"));
        let opset = nxrt_ir::TARGET_ONNX_OPSET;
        assert_eq!(since, opset);
        assert!(ep.get_kernel(&node, &shapes, since - 1).is_err());
        ep.get_kernel(&node, &shapes, opset)
            .unwrap_or_else(|err| panic!("cannot construct {op} at opset {opset}: {err}"));
    }
    let bad = Node::new(nxrt_ir::NodeId(99), "UnknownOp", vec![], vec![]);
    assert!(ep.get_kernel(&bad, &[], 29).is_err());
}

/// Every attribute a kernel factory rejects must also be rejected by
/// `supports_op`, because a factory rejection lands after ORT has compiled
/// the node onto this EP and is a hard session failure no fallback recovers
/// from — strictly worse than never claiming. This is the pure-Rust half of
/// `plugin_ort_e2e::factory_only_capability_limits_are_declined_at_claim_time`,
/// so a regression is caught even where ORT is unavailable.
#[test]
fn every_factory_attribute_rejection_is_mirrored_at_claim_time() {
    let ep = CpuExecutionProvider::new().unwrap();
    /// `(op, domain, opset, rejecting attribute, prerequisite attributes)`.
    type FactoryRejection = (
        &'static str,
        &'static str,
        u64,
        (&'static str, Attribute),
        &'static [(&'static str, Attribute)],
    );
    let cases: &[FactoryRejection] = &[
        (
            "SelectedExperts",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("use_sparse_mixer", Attribute::Int(1)),
            &[],
        ),
        (
            "SelectedQuantizedExperts",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("block_size", Attribute::Int(0)),
            &[],
        ),
        (
            "SelectedQuantizedExperts",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("expert_weight_bits", Attribute::Int(3)),
            &[("block_size", Attribute::Int(32))],
        ),
        (
            "GroupQueryAttention",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("smooth_softmax", Attribute::Int(1)),
            &[
                ("num_heads", Attribute::Int(4)),
                ("kv_num_heads", Attribute::Int(2)),
            ],
        ),
        (
            "GroupQueryAttention",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("qk_output", Attribute::Int(1)),
            &[
                ("num_heads", Attribute::Int(4)),
                ("kv_num_heads", Attribute::Int(2)),
            ],
        ),
        (
            "GroupQueryAttention",
            nxrt_ir::RUNTIME_DOMAIN,
            1,
            ("kv_cache_bit_width", Attribute::Int(8)),
            &[
                ("num_heads", Attribute::Int(4)),
                ("kv_num_heads", Attribute::Int(2)),
            ],
        ),
        (
            "Attention",
            "ai.onnx",
            23,
            ("qk_matmul_output_mode", Attribute::Int(7)),
            &[],
        ),
        (
            "Attention",
            "ai.onnx",
            24,
            ("left_window_size", Attribute::Int(0)),
            &[],
        ),
        (
            "Attention",
            "ai.onnx",
            25,
            ("right_window_size", Attribute::Int(-2)),
            &[],
        ),
    ];

    for (op, domain, opset, (attr, value), extra) in cases {
        let mut node = Node::new(NodeId(0), *op, vec![], vec![]);
        node.set_domain(*domain);
        for (name, extra_value) in *extra {
            node.attributes.insert((*name).into(), extra_value.clone());
        }
        node.attributes.insert((*attr).into(), value.clone());

        let factory = ep.get_kernel(&node, &[], *opset);
        assert!(
            factory.is_err(),
            "{domain}::{op} with {attr} is expected to be a factory rejection; if the \
                 kernel now implements it, drop this row rather than the claim-time guard"
        );

        let claim = ep.supports_op(&node, *opset, &[], &[], &[]);
        assert!(
            !claim.is_supported(),
            "{domain}::{op} with {attr} is claimed but its factory rejects it, so the \
                 session dies at CreateSession with no fallback. Mirror the limit in \
                 `supports_op`."
        );
    }
}

#[test]
fn claim_uses_selected_factory_metadata_without_creating_a_kernel() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Gate {
        revision: usize,
        queried: Arc<AtomicUsize>,
        created: Arc<AtomicUsize>,
    }
    impl nxrt_ep_api::KernelFactory for Gate {
        fn unsupported_reason(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[Shape],
            dtypes: &[DataType],
        ) -> Option<String> {
            assert_eq!(node.op_type, "FactoryMetadataProbe");
            assert_eq!(
                node.attr("marker").and_then(nxrt_ir::Attribute::as_int),
                Some(42)
            );
            assert_eq!(shapes, &[nxrt_ir::static_shape([2, 3, 4])]);
            assert_eq!(dtypes, &[DataType::Float32]);
            assert_eq!(usize::from(opset >= 13), self.revision);
            self.queried.fetch_add(1, Ordering::Relaxed);
            Some(format!(
                "factory revision {} rejects this metadata",
                self.revision
            ))
        }
        fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            self.created.fetch_add(1, Ordering::Relaxed);
            panic!("claim must not construct or prepare a kernel")
        }
    }
    struct NoGate;
    impl nxrt_ep_api::KernelFactory for NoGate {
        fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            panic!("default metadata query must not construct a kernel")
        }
    }
    let mut ep = CpuExecutionProvider::new().unwrap();
    let created = Arc::new(AtomicUsize::new(0));
    let queried = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    for (revision, since) in [(0, 1), (1, 13)] {
        ep.context_mut().unwrap().registry.register(
            nxrt_ep_api::OpKey::new("FactoryMetadataProbe", "pkg.claim", since),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(Gate {
                revision,
                queried: queried[revision].clone(),
                created: created.clone(),
            }),
        );
    }
    let mut node = Node::new(NodeId(0), "FactoryMetadataProbe", vec![], vec![]);
    node.set_domain("pkg.claim");
    node.attributes
        .insert("marker".into(), nxrt_ir::Attribute::Int(42));
    for opset in [1, 12, 13, 29] {
        let claim = ep.supports_op(
            &node,
            opset,
            &[nxrt_ir::static_shape([2, 3, 4])],
            &[DataType::Float32],
            &[],
        );
        let expected = format!(
            "factory revision {} rejects this metadata",
            usize::from(opset >= 13)
        );
        assert_eq!(claim.reason(), Some(expected.as_str()));
    }
    assert_eq!(created.load(Ordering::Relaxed), 0);
    assert_eq!(queried[0].load(Ordering::Relaxed), 2);
    assert_eq!(queried[1].load(Ordering::Relaxed), 2);
    ep.context_mut().unwrap().registry.register(
        nxrt_ep_api::OpKey::new("NoExtraGate", "pkg.claim", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(NoGate),
    );
    let mut node = Node::new(NodeId(1), "NoExtraGate", vec![], vec![]);
    node.set_domain("pkg.claim");
    assert!(ep.supports_op(&node, 1, &[], &[], &[]).is_supported());
}
