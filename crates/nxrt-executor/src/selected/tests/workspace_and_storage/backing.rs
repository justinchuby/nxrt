use super::*;

#[test]
fn output_backings_survive_workspace_planning_admission_execution_errors_and_unwinding() {
    use nxrt_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::ptr::NonNull;

    #[derive(Debug, Default)]
    struct Allocations {
        inner: HostAllocator,
        live: AtomicUsize,
        allocated: AtomicUsize,
    }
    impl DeviceAllocator for Allocations {
        fn device(&self) -> DeviceKey {
            self.inner.device()
        }
        fn allocate(
            &self,
            bytes: usize,
            align: usize,
        ) -> std::result::Result<NonNull<u8>, MemoryError> {
            let pointer = self.inner.allocate(bytes, align)?;
            self.live.fetch_add(1, Ordering::SeqCst);
            self.allocated.fetch_add(1, Ordering::SeqCst);
            Ok(pointer)
        }
        unsafe fn release(
            &self,
            pointer: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> nxrt_memory_api::AllocationReleaseOutcome {
            self.live.fetch_sub(1, Ordering::SeqCst);
            unsafe { self.inner.release(pointer, bytes, align) }
        }
    }
    for stage in 1..=4 {
        let allocations = Arc::new(Allocations::default());
        let mut cpu = CpuExecutionProvider::new()
            .unwrap()
            .with_memory(allocations.clone())
            .unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        let ep = Arc::new(OutputWorkspaceProbeEp {
            deferred: true,
            failure: Arc::new(AtomicU8::new(stage)),
            cpu,
            plans: Default::default(),
        });
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let outputs = ["left", "right"].map(|name| {
            let value = graph.create_named_value(name, DataType::Float32, static_shape([3]));
            graph.add_output(value);
            value
        });
        graph.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![],
            outputs.to_vec(),
        ));
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        executor
            .size_buffers(&executor.resolve_all(&HashMap::new()).unwrap())
            .unwrap();
        let origins = outputs.map(|value| executor.buffers[&value].as_ptr() as usize);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executor.run(&[])));
        if stage == 3 {
            assert!(outcome.is_err(), "the unwind positive control must panic");
        } else {
            let error = outcome.unwrap().unwrap_err().to_string();
            assert!(error.contains("forced output"), "stage {stage}: {error}");
        }
        for (value, origin) in outputs.into_iter().zip(origins) {
            assert_eq!(
                executor
                    .buffers
                    .get(&value)
                    .map(|buffer| buffer.as_ptr() as usize),
                Some(origin),
                "stage {stage} must preserve the real output allocation owner"
            );
        }
        assert!(
            allocations.allocated.load(Ordering::SeqCst) >= 2,
            "the leak positive control allocated nothing"
        );
        if stage != 3 {
            let recovered = executor.run(&[]).unwrap();
            assert_eq!(recovered.len(), 2);
            for output in recovered {
                assert_eq!(output.as_bytes(), &[0x5a; 12]);
            }
        }
        drop(executor);
        drop(ep);
        assert_eq!(
            allocations.live.load(Ordering::SeqCst),
            0,
            "stage {stage} leaked allocation ownership"
        );
    }
}

#[test]
fn input_upload_failure_or_panic_never_publishes_partial_borrowed_handles() {
    for stage in [5, 6] {
        let (mut executor, _, first, second) = run_storage_fixture(stage);
        let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
        assert!(
            (a.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment),
            "the positive control must qualify for zero-copy borrowing"
        );
        let inputs = [("first", &a), ("second", &b)];
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executor.run(&inputs)));
        if stage == 5 {
            assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("forced input upload failure")
            );
        } else {
            assert!(result.is_err(), "the unwind positive control must panic");
        }
        assert!(
            executor.parked_input_buffers.is_empty(),
            "a later upload failure left an earlier input loan installed"
        );
        for value in [first, second] {
            assert!(!executor.buffers[&value].is_borrowed());
        }
        assert_ne!(
            executor.buffers[&first].as_ptr().cast::<u8>(),
            a.as_bytes().as_ptr()
        );
        if stage == 5 {
            let recovered = executor.run(&inputs).unwrap();
            assert_eq!(recovered[0].as_bytes(), &[0x5a; 12]);
            assert_eq!(recovered[1].as_bytes(), b.as_bytes());
            assert!(executor.parked_input_buffers.is_empty());
        }
    }
}

#[test]
fn run_storage_preparation_preserves_backing_without_uploading_inputs_or_running_kernels() {
    let (mut executor, ep, first, second) = run_storage_fixture(5);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    ep.cpu
        .copy_from_host(&[0xa5; 256], executor.buffers.get_mut(&first).unwrap())
        .unwrap();
    let origins = [first, second].map(|value| executor.buffers[&value].as_ptr() as usize);
    for _ in 0..3 {
        executor
            .prepare_run_storage(&ExternalBindings::default(), &resolved, None)
            .unwrap();
        assert_eq!(
            [first, second].map(|value| executor.buffers[&value].as_ptr() as usize),
            origins
        );
        assert!(executor.parked_input_buffers.is_empty());
        assert_eq!(
            ep.failure.load(Ordering::SeqCst),
            5,
            "storage-only prep unexpectedly attempted upload"
        );
        assert!(ep.plans.lock().unwrap().is_empty());
    }
    let mut bytes = [0u8; 256];
    ep.cpu
        .copy_to_host(&executor.buffers[&first], &mut bytes)
        .unwrap();
    assert_eq!(bytes, [0xa5; 256]);
}

#[test]
fn run_storage_preparation_excludes_real_external_input_backing() {
    let (mut executor, ep, first, second) = run_storage_fixture(5);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    let second_origin = executor.buffers[&second].as_ptr() as usize;
    let mut backing = [9f32; 64];
    let mut external = ExternalBindings::default();
    external.inputs.insert(
        first,
        ExternalValue {
            backing_source: None,
            dtype: DataType::Float32,
            shape: vec![64],
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
            ptr: backing.as_mut_ptr() as usize,
            len: size_of_val(&backing),
            alignment: align_of::<f32>(),
            device: nxrt_ir::DeviceId::cpu(),
        },
    );
    executor
        .prepare_run_storage(&external, &resolved, None)
        .unwrap();
    assert!(
        !executor.buffers.contains_key(&first),
        "an externally bound input must not acquire a shadow allocation"
    );
    assert_eq!(executor.buffers[&second].as_ptr() as usize, second_origin);
    assert_eq!(external.inputs[&first].ptr, backing.as_mut_ptr() as usize);
    assert_eq!(backing, [9.; 64]);
    assert_eq!(ep.failure.load(Ordering::SeqCst), 5);
    assert!(executor.parked_input_buffers.is_empty());
}

#[test]
fn shape_evolution_separates_positive_growth_from_unknown_capture_policy() {
    let mut graph = Graph::new();
    let growing = graph.create_symbol(None);
    let declared = graph.create_symbol(None);
    graph.inference_symbol_floor = Some(2);
    let opaque = graph.create_symbol(None);
    graph.symbol_opaque.push(opaque);
    let untraced = graph.create_symbol(None);
    let derived = graph.create_symbol(None);
    graph.symbol_derivations.push((derived, growing));
    let alias = graph.create_symbol(None);
    graph.symbol_unifications.push((alias, derived));
    let past = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(growing),
            Dim::Static(8),
        ],
    );
    graph.add_input(past);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    let node = Node::new(NodeId(0), "Relu", vec![Some(input)], vec![output]);
    let classifier = ShapeEvolutionClassifier::new(&graph, &HashSet::new());
    let denylist = compute_capture_growing_symbols(&graph);
    let failsafe = compute_not_pinned_symbols(&graph);
    assert_eq!(
        classifier.facts(&graph, &node, &failsafe).evolution,
        ShapeEvolution::Stable
    );
    for symbol in [growing, derived, alias] {
        graph.value_mut(input).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &denylist).evolution,
            ShapeEvolution::Growing
        );
        graph.value_mut(input).set_shape(vec![Dim::Static(1)]);
        graph.value_mut(output).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &failsafe).evolution,
            ShapeEvolution::Growing
        );
        graph.value_mut(output).set_shape(vec![Dim::Static(1)]);
    }
    for symbol in [opaque, untraced] {
        graph.value_mut(input).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &denylist).evolution,
            ShapeEvolution::Unknown
        );
        assert!(!classifier.facts(&graph, &node, &failsafe).capture_eligible);
    }
    graph.value_mut(input).set_shape(vec![Dim::Symbolic(untraced)]);
    assert!(
        classifier.facts(&graph, &node, &denylist).capture_eligible,
        "Denylist capture policy must not become a positive growth proof"
    );
    graph.value_mut(input).set_shape(vec![Dim::Symbolic(declared)]);
    assert_eq!(
        classifier.facts(&graph, &node, &failsafe).evolution,
        ShapeEvolution::Stable
    );
    graph.mark_value_shape_unknown(input);
    assert_eq!(
        classifier.facts(&graph, &node, &denylist).evolution,
        ShapeEvolution::Unknown
    );
}

#[test]
fn capacity_pinning_changes_shape_facts_without_changing_concrete_shapes() {
    let mut graph = Graph::new();
    let growing = graph.create_symbol(None);
    let past = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(growing),
            Dim::Static(8),
        ],
    );
    graph.add_input(past);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    let node = Node::new(NodeId(0), "Shape", vec![Some(past)], vec![output]);
    let before = ShapeEvolutionClassifier::new(&graph, &HashSet::new()).facts(
        &graph,
        &node,
        &compute_not_pinned_symbols(&graph),
    );
    assert_eq!(before.evolution, ShapeEvolution::Growing);
    assert!(!before.capture_eligible);
    let pinned = HashSet::from([growing]);
    let after = ShapeEvolutionClassifier::new(&graph, &pinned).facts(
        &graph,
        &node,
        &compute_not_pinned_symbols_excluding(&graph, &pinned),
    );
    assert_eq!(after.evolution, ShapeEvolution::Stable);
    assert!(after.capture_eligible);
    let shape = vec![vec![1, 1, 16, 8]];
    let before_key = KernelKey::new(0, shape.clone(), before);
    let after_key = KernelKey::new(0, shape, after);
    assert_ne!(before_key, after_key);
}

#[test]
fn kernel_cache_and_prebinding_require_exact_cold_shape_facts() {
    let ep = Arc::new(CpuExecutionProvider::new().unwrap());
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    let mut cache = KernelCache::default();
    let node = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);
    let shapes = [vec![1]];
    let compile = |cache: &mut KernelCache, artifacts: &mut CompiledProviderArtifacts, facts| {
        cache
            .get_or_create(
                NodeId(0),
                &node,
                &shapes,
                &[DataType::Float32],
                &[false],
                &[None],
                29,
                facts,
                artifacts,
                ep.as_ref(),
                None,
                None,
            None,
)
            .unwrap()
            .1
    };
    let stable = KernelShapeFacts {
        evolution: ShapeEvolution::Stable,
        capture_eligible: true,
    };
    let growing = KernelShapeFacts {
        evolution: ShapeEvolution::Growing,
        capture_eligible: false,
    };
    let first = compile(&mut cache, &mut artifacts, stable);
    assert!(cache.get_prebound(&first, &shapes, stable).is_some());
    assert!(!cache.has_prebound(&first, &shapes, growing));
    assert!(cache.get_prebound(&first, &shapes, growing).is_none());
    let second = compile(&mut cache, &mut artifacts, growing);
    assert_ne!(first, second);
    assert!(cache.has_prebound(&second, &shapes, growing));
    let unknown = KernelShapeFacts::default();
    assert!(!cache.has_prebound(&second, &shapes, unknown));
    let third = compile(&mut cache, &mut artifacts, unknown);
    assert_ne!(second, third);
    assert!(cache.get_prebound(&third, &shapes, unknown).is_some());
    let changed_policy = KernelShapeFacts {
        capture_eligible: true,
        ..unknown
    };
    assert!(!cache.has_prebound(&third, &shapes, changed_policy));
    let fourth = compile(&mut cache, &mut artifacts, changed_policy);
    assert_ne!(third, fourth);
    assert_eq!(cache.stats().misses, 4);
}

#[test]
fn stft_frames_share_one_prepared_peak_and_scalar_lengths_refine_before_dispatch() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    for scalar_only in [false, true] {
        let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let manager = AllocationRegistry::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let signal = graph.create_named_value("signal", DataType::Float32, static_shape([1, 8, 1]));
        let step = graph.create_named_value("step", DataType::Int64, static_shape([]));
        graph.add_input(signal);
        graph.add_input(step);
        if scalar_only {
            let length = graph.create_named_value("length", DataType::Int64, static_shape([]));
            graph.add_input(length);
            let output = graph.create_named_value("spectrum", DataType::Float32, vec![]);
            graph.add_output(output);
            let mut node = Node::new(
                NodeId(0),
                "STFT",
                vec![Some(signal), Some(step), None, Some(length)],
                vec![output],
            );
            node.attributes
                .insert("onesided".into(), nxrt_ir::Attribute::Int(0));
            graph.insert_node(node);
        } else {
            for (id, n) in [(0, 3), (1, 4)] {
                let window = graph.create_named_value(
                    format!("window{n}"),
                    DataType::Float32,
                    static_shape([n]),
                );
                let output = graph.create_named_value(
                    format!("spectrum{n}"),
                    DataType::Float32,
                    static_shape([1, 3, n, 2]),
                );
                graph.add_input(window);
                graph.add_output(output);
                let mut node = Node::new(
                    NodeId(id),
                    "STFT",
                    vec![Some(signal), Some(step), Some(window)],
                    vec![output],
                );
                node.attributes
                    .insert("onesided".into(), nxrt_ir::Attribute::Int(0));
                graph.insert_node(node);
            }
        }
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let floats = |shape, count| {
            Tensor::from_raw(
                DataType::Float32,
                shape,
                &[1f32.to_le_bytes(); 8][..count].concat(),
            )
            .unwrap()
        };
        let signal = floats(vec![1, 8, 1], 8);
        let step = Tensor::from_raw(DataType::Int64, vec![], &2i64.to_le_bytes()).unwrap();
        let w3 = floats(vec![3], 3);
        let w4 = floats(vec![4], 4);
        let mut identity = None;
        for n in [3i64, 4, 3, 4] {
            let length = Tensor::from_raw(DataType::Int64, vec![], &n.to_le_bytes()).unwrap();
            let mut inputs = vec![("signal", &signal), ("step", &step)];
            if scalar_only {
                inputs.push(("length", &length));
                assert!(
                    executor
                        .prepare_with_device_bindings(&inputs, &mut [])
                        .unwrap()
                        .require_complete()
                        .is_err(),
                    "runtime scalar must not enter the metadata-only plan"
                );
            } else {
                inputs.extend([("window3", &w3), ("window4", &w4)]);
                let peak = executor
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap();
                assert_eq!(
                    peak.step().capacity.minimum(),
                    64,
                    "max(48,64), not sum or signal length"
                );
            }
            let outputs = executor.run(&inputs).unwrap();
            assert_eq!(outputs.len(), if scalar_only { 1 } else { 2 });
            for (index, output) in outputs.iter().enumerate() {
                let width = if scalar_only { n as usize } else { index + 3 };
                assert_eq!(output.shape, [1, 3, width, 2]);
                for frame in output.try_as_slice_f32().unwrap().chunks_exact(width * 2) {
                    assert!((frame[0] - width as f32).abs() < 1e-4);
                    assert!(frame[1..].iter().all(|v| v.abs() < 1e-4));
                }
            }
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), 1);
            // Scalar 3 -> 4 grows once; thereafter both lengths reuse the peak.
            if !scalar_only || n == 4 {
                let expected = identity.get_or_insert(snapshot.allocations[0].identity);
                assert_eq!(snapshot.allocations[0].identity, *expected);
                assert_eq!(books.used(Tier::Host), 64);
            }
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn captured_external_initializer_skips_materialization_from_the_first_branch_run() {
    let path = weightstream_tmp_dir().join("control_flow_shared_bank.bin");
    let values: Vec<f32> = (0..129).map(|index| index as f32 - 32.).collect();
    std::fs::write(&path, f32_le(&values)).unwrap();
    let mut weights = WeightStore::new();
    weights.map_external(&path).unwrap();
    let weights = Arc::new(weights);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let bank = graph.create_named_value("bank", DataType::Float32, static_shape([values.len()]));
    graph.set_initializer(
        bank,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: values.len() * 4,
            dtype: DataType::Float32,
            dims: vec![values.len()],
        },
    );
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.add_input(condition);
    let output =
        graph.create_named_value("output", DataType::Float32, static_shape([values.len()]));
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let captured =
            body.create_named_value("bank", DataType::Float32, static_shape([values.len()]));
        let out = body.create_named_value(
            "child_output",
            DataType::Float32,
            static_shape([values.len()]),
        );
        body.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(captured)],
            vec![out],
        ));
        body.add_output(out);
        graph.set_subgraph(node, name, body);
    }
    let ep = auto_detect_cpu_ep().unwrap();
    let mut executor = crate::session_build::build(
        graph,
        weights.clone(),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let resolved: FastMap<_, _> = [(bank, vec![values.len()])].into_iter().collect();
    let external = ExternalBindings::default();
    // Positive control: the former capture-materialization path really copies
    // this bank; pointer checks below would catch retaining that path.
    let copied = executor.value_tensor(bank, &resolved, &external).unwrap();
    let source = weights
        .bytes(&executor.graph.initializers()[&bank])
        .unwrap()
        .as_ptr();
    assert_ne!(copied.as_bytes().as_ptr(), source);
    assert_eq!(copied.as_bytes().len(), values.len() * 4);
    for name in ["then_branch", "else_branch"] {
        let prepared = executor
            .prepare_subgraph(node, name, &resolved, &HashMap::new(), &external)
            .unwrap();
        assert!(
            prepared.captures.is_empty(),
            "immutable bank never enters the copying path, including the first call"
        );
        let child = &executor.subgraph_execs[&prepared.key];
        assert!(Arc::ptr_eq(&child.context.weights, &weights));
assert!(Arc::ptr_eq(&child.context, executor.child_context.as_ref().unwrap()));
        assert!(Arc::ptr_eq(&child.context.ep, &ep));
    }
    let expected: Vec<f32> = values.iter().map(|value| value.max(0.)).collect();
    for predicate in [1, 0, 1, 0] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[predicate]).unwrap();
        assert_eq!(
            executor.run(&[("condition", &condition)]).unwrap()[0].to_vec_f32(),
            expected
        );
        for child in executor.subgraph_execs.values() {
            for plan in &child.compiled {
                let (id, weight) = plan
                    .direct()
                    .graph
                    .initializers()
                    .iter()
                    .find(|(id, _)| plan.direct().graph.value(**id).name.as_deref() == Some("bank"))
                    .unwrap();
                assert_eq!(plan.direct().weights().bytes(weight).unwrap().as_ptr(), source);
                assert!(plan.direct().buffers[id].is_borrowed());
                assert_eq!(plan.direct().buffers[id].as_ptr() as *const u8, source);
            }
        }
    }
    assert_eq!(
        executor.control_flow_stats.subgraph_runs, 4,
        "do not broaden If memoization"
    );
    drop(executor);
    drop(weights);
    std::fs::remove_file(path).unwrap();
}
