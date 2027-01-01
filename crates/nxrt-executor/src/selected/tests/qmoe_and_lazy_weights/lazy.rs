use super::*;

#[test]
fn executor_selects_lazy_or_resident_weight_delivery_from_ep_capability() {
    for (lazy, expected) in [(true, "lazy"), (false, "resident")] {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(lazy, Arc::clone(&deliveries)));
        let mut executor =
            crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let outputs = executor.run(&[]).unwrap();

        assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(&*deliveries.lock().unwrap(), &[expected]);
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn lazy_weight_execution_borrows_prepared_workspace_with_logical_geometry() {
    for prepare in [false, true] {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
        // Four logical weight rows require 64 bytes. The absent device view
        // would incorrectly produce the one-row 16-byte bound.
        ep.workspace_bytes_per_row = 16;
        let mut executor = crate::session_build::build(
            graph,
            weights,
            Arc::new(ep),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        if prepare {
            executor
                .prepare_with_device_bindings(&[], &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                executor
                    .workspaces
                    .active_mut()
                    .persistent
                    .as_ref()
                    .unwrap()
                    .bytes,
                64
            );
        }
        let mut address = None;
        for _ in 0..3 {
            let outputs = executor.run(&[]).unwrap();
            assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
            let workspace = executor
                .workspaces
                .active_mut()
                .persistent
                .as_ref()
                .unwrap();
            assert_eq!(workspace.bytes, 64);
            let current = workspace.buffer.as_ptr() as usize;
            assert_eq!(*address.get_or_insert(current), current);
        }
        assert_eq!(
            &*deliveries.lock().unwrap(),
            &["allocate_workspace", "lazy", "lazy", "lazy"]
        );
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn lazy_weight_workspace_metadata_follows_execution_slots() {
    let (graph, weights, path) = weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
    ep.workspace_bytes_per_row = 16;
    let mut executor = crate::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Captures can append slots after an omitted explicit input. No Node
    // descriptor is needed to recover logical geometry from the live slot.
    let views = [TensorView::absent(DataType::Undefined), TensorView::absent(DataType::Uint8)];
    let metadata = crate::selected::dispatch::workspace_input_metadata(
        &[None, executor.plan[0].inputs[0]],
        &views,
        &executor.weight_handles,
    );
    assert!(!metadata[0].present);
    assert!(metadata[1].present);
    assert_eq!(metadata[1].shape, [4]);
    drop(metadata);
    let output = executor.run(&[]).unwrap();
    assert_eq!(output[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        64
    );
    assert_eq!(
        &*deliveries.lock().unwrap(),
        &["allocate_workspace", "lazy"]
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn lazy_weight_workspace_refusal_precedes_materialization_and_can_retry() {
    let (graph, weights, path) = weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
    ep.workspace_bytes = 64;
    // Only refuse the workspace; output allocation has a different extent.
    ep.fail_allocation_size.store(64, Ordering::Relaxed);
    let mut executor = crate::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let error = executor.run(&[]).unwrap_err().to_string();
    assert!(error.contains("64"), "{error}");
    assert!(!deliveries.lock().unwrap().contains(&"lazy"));
    assert!(executor.workspaces.active_mut().persistent.is_none());
    let outputs = executor.run(&[]).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(
        deliveries
            .lock()
            .unwrap()
            .iter()
            .filter(|&&x| x == "lazy")
            .count(),
        1
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Miri cannot model the file-backed memmap2 mmap used by WeightStore::map_external"
)]
fn executor_prefetches_next_lazy_weight_before_current_node_runs() {
    // This fixture deliberately uses an external initializer because the lazy
    // weight production path requires mmap provenance. Miri rejects that mmap
    // syscall before executor dispatch, so the Miri suite covers the pure
    // executor prefetch machinery in `executor::prefetch::tests` instead.
    let (graph, weights, path) = two_node_weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep: Arc<dyn ExecutionProvider> =
        Arc::new(WeightDeliveryEp::new(true, Arc::clone(&deliveries)));
    let mut executor =
        crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
    let outputs = executor.run(&[]).unwrap();

    assert_eq!(outputs[0].as_bytes(), &[5, 6, 7, 8]);
    assert_eq!(
        &*deliveries.lock().unwrap(),
        &["prefetch", "lazy", "lazy"],
        "the executor must drive a production lookahead call before dispatching node 0"
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "file-backed mmap is unavailable under Miri")]
fn host_mapping_delivery_is_per_consumer_and_skips_only_its_lookahead() {
    for host_node in [NodeId(0), NodeId(1)] {
        for shared in [false, true] {
            let (mut graph, weights, path) = two_node_weight_delivery_fixture();
            if shared {
                let first_weight = graph.node(NodeId(0)).inputs()[0];
                graph.replace_input(NodeId(1), 0, first_weight);
            }
            let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut ep = WeightDeliveryEp::new(true, deliveries.clone());
            ep.host_mapping_slots.push((host_node, 0));
            let mut executor = crate::session_build::build(
                graph,
                weights,
                Arc::new(ep),
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let outputs = executor.run(&[]).unwrap();
            assert_eq!(
                outputs[0].as_bytes(),
                if shared { &[1, 2, 3, 4] } else { &[5, 6, 7, 8] }
            );
            let expected: &[&str] = if host_node == NodeId(0) {
                &["prefetch", "resident", "lazy"]
            } else {
                &["lazy", "resident"]
            };
            assert_eq!(
                &*deliveries.lock().unwrap(),
                expected,
                "host node {host_node:?}, shared={shared}"
            );
            drop(executor);
            std::fs::remove_file(path).unwrap();
        }
    }
}

#[test]
fn non_host_lazy_only_initializer_skips_eager_device_residency() {
    for (lazy, expected_allocations, expected_uploads, expected_delivery) in
        [(true, 1, 0, "lazy"), (false, 2, 1, "resident")]
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let allocations = Arc::new(AtomicUsize::new(0));
        let host_uploads = Arc::new(AtomicUsize::new(0));
        let ep: Arc<dyn ExecutionProvider> = Arc::new(WeightDeliveryEp::non_host(
            lazy,
            Arc::clone(&deliveries),
            Arc::clone(&allocations),
            Arc::clone(&host_uploads),
        ));
        let mut executor =
            crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();

        assert_eq!(
            allocations.load(Ordering::Relaxed),
            expected_allocations,
            "lazy nxrt builds only the output; stock EPs also allocate the initializer"
        );
        assert_eq!(
            host_uploads.load(Ordering::Relaxed),
            expected_uploads,
            "lazy nxrt must not upload the initializer during build"
        );

        let outputs = executor.run(&[]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(&*deliveries.lock().unwrap(), &[expected_delivery]);
        assert_eq!(
            host_uploads.load(Ordering::Relaxed),
            expected_uploads,
            "dispatch must not introduce a second EP upload"
        );
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn initializer_shared_with_resident_consumer_uses_one_device_copy() {
    let (mut graph, weights, path) = weight_delivery_fixture();
    graph.set_opset_import(String::new(), 17);
    let weight = graph
        .values()
        .iter()
        .find_map(|(vid, value)| (value.name.as_deref() == Some("weight")).then_some(vid))
        .unwrap();
    let resident_output =
        graph.create_named_value("resident_output", DataType::Uint8, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(weight)],
        vec![resident_output],
    ));
    graph.add_output(resident_output);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let allocations = Arc::new(AtomicUsize::new(0));
    let host_uploads = Arc::new(AtomicUsize::new(0));
    let ep: Arc<dyn ExecutionProvider> = Arc::new(WeightDeliveryEp::non_host(
        true,
        Arc::clone(&deliveries),
        Arc::clone(&allocations),
        Arc::clone(&host_uploads),
    ));
    let mut executor =
        crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();

    assert!(
        !executor.weight_handles.contains_key(&weight),
        "a resident consumer makes the single eager device copy authoritative"
    );
    assert_eq!(allocations.load(Ordering::Relaxed), 3);
    assert_eq!(host_uploads.load(Ordering::Relaxed), 1);

    let outputs = executor.run(&[]).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(outputs[1].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(&*deliveries.lock().unwrap(), &["resident", "resident"]);
    assert_eq!(
        host_uploads.load(Ordering::Relaxed),
        1,
        "both consumers must share the one resident initializer"
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn coverage_collector_surfaces_ep_decline_reason() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "NotRegistered",
        vec![Some(input)],
        vec![output],
    ));

    let ep = Arc::new(CpuExecutionProvider::new().unwrap());
    let transaction = ArtifactBuildTransaction::begin(ep.clone()).unwrap();
    let artifact_config = transaction.scope();
    let Err(RuntimeError::CoverageDeclined(report)) =
        Coverage::factories(artifact_config, FactoryProbe::Candidate).validate(&graph, ep.as_ref(), false)
    else {
        panic!("the candidate must decline the unsupported operator");
    };
    let issues = report.declines;

    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].op_type, "NotRegistered");
    assert_eq!(issues[0].domain, "ai.onnx");
    assert!(
        issues[0]
            .reason
            .contains("no handler for ai.onnx::NotRegistered at opset 29"),
        "{}",
        issues[0].reason
    );
    assert!(
        !issues[0].reason.contains("unsupported by"),
        "{}",
        issues[0].reason
    );
}

#[test]
fn coverage_walk_keeps_unclaimed_branch_declines_in_their_own_scopes() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let cond = graph.create_named_value("cond", DataType::Bool, vec![]);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(cond);
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    graph.add_output(y);
    let mut scopes = Vec::new();
    for attribute in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let input = body.create_named_value("x", DataType::Float32, static_shape([1]));
        let output = body.create_named_value("z", DataType::Float32, static_shape([1]));
        let child = body.insert_node(Node::new(
            NodeId(0),
            "MissingLeaf",
            vec![Some(input)],
            vec![output],
        ));
        body.add_output(output);
        graph.set_subgraph(owner, attribute, body);
        scopes.push(format!(
            "graph/node#{}/{attribute}/node#{}",
            owner.0, child.0
        ));
    }

    let ep = Arc::new(CpuExecutionProvider::new().unwrap());
    let transaction = ArtifactBuildTransaction::begin(ep.clone()).unwrap();
    let Err(RuntimeError::OrderedProviderDeclined { reason }) =
        Coverage::Prepared.validate(&graph, ep.as_ref(), true)
    else {
        panic!("ordered coverage must check the unclaimed bodies");
    };
    assert!(
        scopes
            .iter()
            .any(|path| reason.contains(path.rsplit_once("/node#").unwrap().0)),
        "{reason}"
    );
    let Err(RuntimeError::CoverageDeclined(report)) =
        Coverage::factories(transaction.scope(), FactoryProbe::Candidate).validate(&graph, ep.as_ref(), false)
    else {
        panic!("both unsupported branches must block admission");
    };
    let mut actual = Vec::new();
    for issue in report.declines {
        actual.push(issue.node);
        assert!(issue.reason.contains("opset 29"), "{}", issue.reason);
    }
    scopes.sort();
    actual.sort();
    assert_eq!(actual, scopes);
}

#[test]
fn cuda_coverage_report_groups_all_distinct_failure_classes_deterministically() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);

    let op_types = [
        "RepeatedMissing",
        "Missing08",
        "RepeatedMissing",
        "Missing07",
        "Missing06",
        "RepeatedMissing",
        "Missing05",
        "Missing04",
        "Missing03",
        "Missing02",
        "Missing01",
        "Missing00",
        "RepeatedMissing",
    ];
    for (index, op_type) in op_types.into_iter().enumerate() {
        let output = graph.create_named_value(
            format!("output_{index}"),
            DataType::Float32,
            vec![Dim::Static(1)],
        );
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op_type,
            vec![Some(input)],
            vec![output],
        ));
    }

    let ep = Arc::new(WeightDeliveryEp::with_device(
        false,
        Arc::new(std::sync::Mutex::new(Vec::new())),
        nxrt_ir::DeviceId::cuda(0),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    ));
    let transaction = ArtifactBuildTransaction::begin(ep.clone()).unwrap();
    let artifact_config = transaction.scope();
    let report = || {
        let Err(RuntimeError::CoverageDeclined(report)) =
            Coverage::factories(artifact_config, FactoryProbe::Candidate).validate(&graph, ep.as_ref(), false)
        else {
            panic!("the candidate must report missing nodes");
        };
        report.into_report(&graph, "cpu_ep").to_string()
    };
    let first = report();
    let second = report();

    assert_eq!(first, second);
    assert!(first.contains("13 nodes assigned to CPU"));
    assert!(first.contains("EP stock_test_ep did not claim 13 node(s)"));
    assert!(first.contains("the whole session uses cpu_ep"));
    assert_eq!(first.matches("ai.onnx::RepeatedMissing:").count(), 1);
    assert!(first.contains("ai.onnx::RepeatedMissing: no handler"));
    assert!(first.contains("[count=4; examples: graph/node#0, graph/node#12, graph/node#2]"));
    assert!(!first.contains("graph/node#5"));

    for op_type in [
        "Missing00",
        "Missing01",
        "Missing02",
        "Missing03",
        "Missing04",
        "Missing05",
        "Missing06",
        "Missing07",
        "Missing08",
    ] {
        assert_eq!(
            first.matches(&format!("ai.onnx::{op_type}:")).count(),
            1,
            "{first}"
        );
        assert!(
            first.contains(&format!("ai.onnx::{op_type}: no handler")),
            "{first}"
        );
    }
    assert!(!first.contains("more unsupported node"));
}

#[test]
fn static_preparation_reaches_first_kernels_and_keeps_unrecognized_owners_alive() {
    #[derive(Default)]
    struct Probe {
        adopted: AtomicUsize,
        prepared: AtomicUsize,
        owners: std::sync::Mutex<Vec<std::sync::Weak<dyn std::any::Any + Send + Sync>>>,
        kernel_owners: std::sync::Mutex<Vec<std::sync::Weak<dyn std::any::Any + Send + Sync>>>,
        share_kernel: bool,
    }
    struct Ready {
        node: NodeId,
        flags: Vec<bool>,
        value: f32,
    }
    struct PreparedEp {
        cpu: CpuExecutionProvider,
        probe: Arc<Probe>,
        recognized: bool,
    }
    struct PreparedKernel {
        inner: Box<dyn Kernel>,
        node: NodeId,
        flags: Vec<bool>,
        ready: Option<Arc<Ready>>,
        probe: Arc<Probe>,
    }
    impl Kernel for PreparedKernel {
        fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
            if !self.probe.share_kernel {
                return None;
            }
            self.ready
                .as_ref()
                .map(|ready| Arc::clone(ready) as Arc<dyn std::any::Any + Send + Sync>)
        }
        fn set_constant_inputs(&mut self, flags: &[bool]) {
            self.flags = flags.to_vec();
            self.inner.set_constant_inputs(flags);
        }
        fn adopt_shareable_constant_state(
            &mut self,
            state: Arc<dyn std::any::Any + Send + Sync>,
        ) -> nxrt_ep_api::Result<bool> {
            let Ok(ready) = Arc::downcast::<Ready>(state) else {
                return Ok(false);
            };
            assert_eq!(
                ready.node, self.node,
                "prepared state crossed node boundaries"
            );
            assert_eq!(ready.flags, self.flags);
            self.probe.adopted.fetch_add(1, Ordering::Relaxed);
            self.ready = Some(ready);
            Ok(true)
        }
        fn prepare_constant_inputs(
            &mut self,
            constants: &[Option<KernelConstantInput<'_>>],
            _: &dyn ExecutionProvider,
        ) -> nxrt_ep_api::Result<()> {
            self.probe.prepared.fetch_add(1, Ordering::Relaxed);
            let constant = constants[1].as_ref().unwrap();
            self.ready = Some(Arc::new(Ready {
                node: self.node,
                flags: self.flags.clone(),
                value: f32::from_le_bytes(constant.bytes[..4].try_into().unwrap()),
            }));
            if self.probe.share_kernel {
                let owner: Arc<dyn std::any::Any + Send + Sync> =
                    self.ready.as_ref().unwrap().clone();
                self.probe
                    .kernel_owners
                    .lock()
                    .unwrap()
                    .push(Arc::downgrade(&owner));
            }
            Ok(())
        }
        fn execute(
            &self,
            inputs: &[TensorView],
            outputs: &mut [TensorMut],
        ) -> nxrt_ep_api::Result<()> {
            let ready = self
                .ready
                .as_ref()
                .expect("kernel must adopt or prepare before execution");
            inputs[1].validate()?;
            // SAFETY: the graph supplies one initialized f32 scalar constant.
            assert_eq!(
                unsafe { inputs[1].data_ptr::<f32>().read_unaligned() },
                ready.value
            );
            self.inner.execute(inputs, outputs)
        }
    }
    impl ExecutionProvider for PreparedEp {
        fn name(&self) -> &str {
            "static_preparation_probe"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> nxrt_ir::DeviceId {
            self.cpu.device_id()
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            self.cpu.copy_async(src, dst, size)
        }
        fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[Shape],
            dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
        fn get_kernel(
            &self,
            node: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            Ok(Box::new(PreparedKernel {
                inner: self.cpu.get_kernel(node, shapes, opset)?,
                node: node.id(),
                flags: Vec::new(),
                ready: None,
                probe: self.probe.clone(),
            }))
        }
        fn prepare_static_constants(
            &self,
            node: &Node,
            opset: u64,
            constant_inputs: &[bool],
            constants: &[Option<KernelConstantInput<'_>>],
        ) -> nxrt_ep_api::Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
            assert_eq!(opset, 29);
            assert_eq!(constant_inputs, [false, true]);
            let value = f32::from_le_bytes(
                constants[1].as_ref().unwrap().bytes[..4]
                    .try_into()
                    .unwrap(),
            );
            let state: Arc<dyn std::any::Any + Send + Sync> = if self.recognized {
                Arc::new(Ready {
                    node: node.id(),
                    flags: constant_inputs.to_vec(),
                    value,
                })
            } else {
                Arc::new(value)
            };
            self.probe
                .owners
                .lock()
                .unwrap()
                .push(Arc::downgrade(&state));
            Ok(Some(state))
        }
        fn allocate(
            &self,
            size: usize,
            alignment: usize,
        ) -> nxrt_ep_api::Result<DeviceBuffer> {
            self.cpu.allocate(size, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            self.cpu.deallocate(buffer)
        }
        fn copy(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.cpu.copy(src, dst, size)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            self.cpu.sync()
        }
        fn copy_to_host(
            &self,
            src: &DeviceBuffer,
            dst: &mut [u8],
        ) -> nxrt_ep_api::Result<()> {
            self.cpu.copy_to_host(src, dst)
        }
    }
    for symbolic in [false, true] {
        for mode in 0..4 {
            if !symbolic && mode == 2 {
                continue;
            }
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let shape = if symbolic {
                let batch = graph.create_symbol(None);
                vec![Dim::Symbolic(batch), Dim::Static(2)]
            } else {
                static_shape([1, 2])
            };
            let x = graph.create_named_value("x", DataType::Float32, shape.clone());
            graph.add_input(x);
            for index in 0..2 {
                let b = graph.create_named_value(
                    format!("b{index}"),
                    DataType::Float32,
                    static_shape([1]),
                );
                graph.set_initializer(
                    b,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(
                            DataType::Float32,
                            vec![1],
                            (index as f32 + 2.).to_le_bytes().to_vec(),
                        )
                        .into(),
                    ),
                );
                let y =
                    graph.create_named_value(format!("y{index}"), DataType::Float32, shape.clone());
                graph.add_output(y);
                graph.insert_node(Node::new(
                    NodeId(index),
                    "Add",
                    vec![Some(x), Some(b)],
                    vec![y],
                ));
            }
            let probe = Arc::new(Probe {
                share_kernel: mode == 3,
                ..Probe::default()
            });
            let ep = Arc::new(PreparedEp {
                cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
                probe: probe.clone(),
                recognized: matches!(mode, 0 | 2),
            });
            let mut executor = crate::session_build::build(
                graph,
                Arc::new(WeightStore::new()),
                ep,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(probe.owners.lock().unwrap().len(), 2);
            assert_eq!(executor.cache.constant_states.len(), 2);
            if mode == 2 {
                for owners in executor.cache.constant_states.values_mut() {
                    owners.load_time.as_mut().unwrap().constant_inputs[0] = true;
                }
            }
            if !symbolic && mode == 0 {
                assert!(
                    probe.adopted.load(Ordering::Relaxed) >= 2,
                    "fully static materialization must receive load-time state"
                );
            }
            let rows: Vec<_> = if symbolic { vec![1, 2, 1] } else { vec![1, 1] };
            for rows in rows {
                let input = Tensor::from_f32(&[rows, 2], &vec![1.; rows * 2]).unwrap();
                let outputs = executor.run(&[("x", &input)]).unwrap();
                assert_eq!(outputs[0].to_vec_f32(), vec![3.; rows * 2]);
                assert_eq!(outputs[1].to_vec_f32(), vec![4.; rows * 2]);
            }
            if mode == 0 {
                assert!(probe.adopted.load(Ordering::Relaxed) >= 2);
                assert_eq!(
                    probe.prepared.load(Ordering::Relaxed),
                    0,
                    "compatible load-time work must not be prepared again"
                );
            } else if mode == 3 {
                assert_eq!(
                    probe.prepared.load(Ordering::Relaxed),
                    2,
                    "each node prepares its derived constant once despite an unrecognized load-time owner"
                );
                // Retiring every compiled kernel must retain both distinct
                // owner roles, not overwrite the provider's opaque preparation.
                executor.cache.entries.clear();
                executor.kernel_bindings.fill(None);
                assert!(
                    probe
                        .owners
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|owner| owner.upgrade().is_some())
                );
                assert_eq!(probe.kernel_owners.lock().unwrap().len(), 2);
                assert!(
                    probe
                        .kernel_owners
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|owner| owner.upgrade().is_some())
                );
                let input = Tensor::from_f32(&[1, 2], &[1., 1.]).unwrap();
                let outputs = executor.run(&[("x", &input)]).unwrap();
                assert_eq!(outputs[0].to_vec_f32(), [3., 3.]);
                assert_eq!(outputs[1].to_vec_f32(), [4., 4.]);
                assert_eq!(probe.prepared.load(Ordering::Relaxed), 2);
                assert!(probe.adopted.load(Ordering::Relaxed) >= 2);
            } else {
                assert_eq!(probe.adopted.load(Ordering::Relaxed), 0);
                assert!(
                    probe.prepared.load(Ordering::Relaxed) >= 2,
                    "unrecognized or incompatible state must fall through to normal preparation"
                );
            }
            assert!(
                probe
                    .owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_some()),
                "even unrecognized provider owners must survive until teardown"
            );
            drop(executor);
            assert!(
                probe
                    .kernel_owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_none()),
                "kernel-derived constant owners end with their session"
            );
            assert!(
                probe
                    .owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_none())
            );
        }
    }
}
