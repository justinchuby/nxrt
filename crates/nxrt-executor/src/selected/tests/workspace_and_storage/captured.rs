use super::*;

#[test]
fn captured_external_initializer_is_shared_in_loop_and_scan() {
    let path = weightstream_tmp_dir().join("control_flow_loop_scan_bank.bin");
    std::fs::write(&path, f32_le(&[1., 2.])).unwrap();
    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    let weights = Arc::new(store);
    for op in ["Loop", "Scan"] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let bank = graph.create_named_value("bank", DataType::Float32, static_shape([2]));
        graph.set_initializer(
            bank,
            WeightRef::External {
                path: path.clone(),
                offset: 0,
                length: 8,
                dtype: DataType::Float32,
                dims: vec![2],
            },
        );
        let mut body = Graph::new();
        if op == "Loop" {
            for (name, dtype) in [("iteration", DataType::Int64), ("continue", DataType::Bool)] {
                let input = body.create_named_value(name, dtype, static_shape([]));
                body.add_input(input);
            }
            body.add_output(body.inputs()[1]);
        }
        let value = body.create_named_value("value", DataType::Float32, static_shape([2]));
        body.add_input(value);
        let capture = body.create_named_value("bank", DataType::Float32, static_shape([2]));
        let sum = body.create_named_value("sum", DataType::Float32, static_shape([2]));
        body.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(value), Some(capture)],
            vec![sum],
        ));
        body.add_output(sum);
        let input_shape = if op == "Loop" { vec![2] } else { vec![3, 2] };
        let input = graph.create_named_value(
            "input",
            DataType::Float32,
            static_shape(input_shape.clone()),
        );
        graph.add_input(input);
        let mut inputs = Vec::new();
        if op == "Loop" {
            for (name, dtype, bytes) in [
                ("trip_count", DataType::Int64, 3i64.to_le_bytes().to_vec()),
                ("condition", DataType::Bool, vec![1]),
            ] {
                let id = graph.create_named_value(name, dtype, static_shape([]));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(dtype, vec![], bytes).into(),
                    ),
                );
                inputs.push(Some(id));
            }
        }
        inputs.push(Some(input));
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            static_shape(input_shape.clone()),
        );
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
        if op == "Scan" {
            node.attributes
                .insert("num_scan_inputs".into(), Attribute::Int(1));
        }
        let node = graph.insert_node(node);
        graph.set_subgraph(node, "body", body);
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
        let source = weights
            .bytes(&executor.graph.initializers()[&bank])
            .unwrap()
            .as_ptr();
        let input =
            Tensor::from_f32(&input_shape, &vec![0.; input_shape.iter().product()]).unwrap();
        let expected = if op == "Loop" {
            vec![3., 6.]
        } else {
            vec![1., 2., 1., 2., 1., 2.]
        };
        for run in 1..=2 {
            assert_eq!(
                executor.run(&[("input", &input)]).unwrap()[0].to_vec_f32(),
                expected,
                "{op}"
            );
            let child = &executor.subgraph_execs[&(node, "body".into())];
            assert!(
                child.capture_names.is_empty(),
                "{op} bank is not a run-scoped capture"
            );
            assert!(Arc::ptr_eq(&child.context.weights, &weights));
assert!(Arc::ptr_eq(&child.context, executor.child_context.as_ref().unwrap()));
            assert!(Arc::ptr_eq(&child.context.ep, &ep));
            assert_eq!(child.stats().runs, run * 3, "{op} executes every iteration");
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
    drop(weights);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn run_input_scope_restores_borrowed_storage_after_kernel_error_or_unwind() {
    for stage in [2, 3] {
        let (mut executor, _, first, second) = run_storage_fixture(stage);
        let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
        assert!(
            (a.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment)
        );
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run(&[("first", &a), ("second", &b)])
        }));
        if stage == 3 {
            let panic = outcome.expect_err("injected kernel panic must unwind");
            assert_eq!(
                panic.downcast_ref::<&str>(),
                Some(&"forced output kernel panic")
            );
        } else {
            assert!(
                outcome
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("forced output kernel execution failure")
            );
        }
        assert!(
            executor.parked_input_buffers.is_empty(),
            "stage {stage}: every caller-backed loan must end before unwinding reaches the caller"
        );
        for value in [first, second] {
            assert!(!executor.buffers[&value].is_borrowed());
        }
        assert_ne!(
            executor.buffers[&first].as_ptr().cast::<u8>(),
            a.as_bytes().as_ptr()
        );
        assert!(matches!(
            executor.workspace_completion,
            WorkspaceCompletion::Pending
        ));
        drop(a);
        drop(b);
        let a = Tensor::from_f32(&[64], &[3.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[4.; 64]).unwrap();
        let outputs = executor.run(&[("first", &a), ("second", &b)]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[0x5a; 12]);
        assert_eq!(outputs[1].as_bytes(), b.as_bytes());
        assert!(executor.parked_input_buffers.is_empty());
    }
}

#[test]
fn nested_kernel_unwind_restores_parent_and_child_input_loans() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: false,
        failure: Arc::new(AtomicU8::new(3)),
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([64]));
    graph.add_input(input);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.set_initializer(
        condition,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Bool, vec![], vec![1]).into(),
        ),
    );
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let capture = body.create_named_value("input", DataType::Float32, static_shape([64]));
        let out = body.create_named_value("child_output", DataType::Float32, static_shape([3]));
        body.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(capture)],
            vec![out],
        ));
        body.add_output(out);
        graph.set_subgraph(node, name, body);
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
    let tensor = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
    assert!(
        (tensor.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment)
    );
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.run(&[("input", &tensor)])
    }));
    assert!(outcome.is_err(), "nested kernel must execute and unwind");
    assert!(executor.parked_input_buffers.is_empty());
    assert!(!executor.buffers[&input].is_borrowed());
    let child = &executor.subgraph_execs[&(node, "then_branch".into())];
    assert_eq!(
        child.compiled.len(),
        1,
        "must reach the actual child executor"
    );
    let nested = child.compiled[0].direct();
    assert!(nested.parked_input_buffers.is_empty());
    assert!(!nested.buffers[&nested.input_ports.index["input"]].is_borrowed());
    assert!(nested.parent_workspace_policy.is_none());
    assert!(matches!(
        nested.workspace_completion,
        WorkspaceCompletion::Pending
    ));
    drop(tensor);
    let next = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
    assert_eq!(
        executor.run(&[("input", &next)]).unwrap()[0].as_bytes(),
        &[0x5a; 12]
    );
}

#[test]
fn input_loan_cleanup_drains_all_aliases_even_after_provider_deallocation_error() {
    let (mut executor, ep, first, second) = run_storage_fixture(0);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
    let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
    let mut originals = HashMap::new();
    for (vid, tensor) in [(first, &a), (second, &b)] {
        let slot = executor.buffers.get_mut(&vid).unwrap();
        originals.insert(vid, slot.as_ptr());
        // SAFETY: both caller tensors outlive cleanup, these handles are
        // read-only and non-owning, and their owned buffers are parked below.
        let borrowed = unsafe {
            DeviceBuffer::from_borrowed_parts(
                tensor.as_bytes().as_ptr() as *mut std::ffi::c_void,
                slot.device(),
                tensor.as_bytes().len(),
                TensorLayout::contiguous().alignment,
            )
        };
        let owned = std::mem::replace(slot, borrowed);
        executor.parked_input_buffers.push((vid, owned));
    }
    // A sequence operation may replace a borrowed slot with a new owned buffer.
    // Cleanup must preserve the replacement and free the parked original.
    let replacement = ep
        .allocate(b.as_bytes().len(), TensorLayout::contiguous().alignment)
        .unwrap();
    let replacement_ptr = replacement.as_ptr();
    let borrowed = executor.buffers.insert(second, replacement).unwrap();
    assert!(borrowed.is_borrowed());
    ep.failure.store(9, Ordering::SeqCst);
    let error = executor.unbind_borrowed_inputs().unwrap_err().to_string();
    assert!(
        error.contains("forced parked buffer deallocation error")
            && error.contains("second")
            && error.contains("output_workspace_probe")
            && error.contains("inspect the provider allocator"),
        "{error}"
    );
    assert_eq!(
        ep.failure.load(Ordering::SeqCst),
        0,
        "the fallible provider callback must actually execute"
    );
    assert!(
        executor.parked_input_buffers.is_empty(),
        "a callback error must not leave later loans installed"
    );
    assert_eq!(executor.buffers[&first].as_ptr(), originals[&first]);
    assert_eq!(executor.buffers[&second].as_ptr(), replacement_ptr);
    for vid in [first, second] {
        assert!(!executor.buffers[&vid].is_borrowed());
    }
    executor.unbind_borrowed_inputs().unwrap();
}

#[test]
fn temporary_external_inputs_forget_addresses_after_planning_execution_errors_and_panic() {
    for stage in [1, 2, 3, 4] {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        let failure = Arc::new(AtomicU8::new(stage));
        let ep = Arc::new(OutputWorkspaceProbeEp {
            deferred: true,
            failure: failure.clone(),
            cpu,
            plans: Default::default(),
        });
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("borrowed", DataType::Float32, static_shape([3]));
        graph.add_input(input);
        let output = graph.create_named_value("result", DataType::Float32, static_shape([3]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(input)],
            vec![output],
        ));
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let tensor = Tensor::from_f32(&[3], &[1., 2., 3.]).unwrap();
        let inputs = [(
            "borrowed",
            crate::HostTensorRef::new(DataType::Float32, &[3], tensor.as_bytes()).unwrap(),
        )];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run_scoped_host_inputs(&inputs)
        }));
        if stage == 3 {
            assert!(result.is_err(), "panic control must run");
        } else {
            let error = result.unwrap().unwrap_err().to_string();
            assert!(error.contains("forced output"), "stage {stage}: {error}");
        }
        assert!(
            executor
                .port_storage
                .inputs
                .values()
                .all(|value| value.ptr == 0)
        );
        assert!(
            executor
                .scratch_input_infos
                .iter()
                .all(|value| value.base_ptr == 0 && !value.present)
        );
        assert!(executor.decode_view_plan.is_none());
        assert!(executor.capture.capture_warm_signature.is_none());
        assert!(executor.parked_input_buffers.is_empty());
        drop(tensor);
        failure.store(0, Ordering::SeqCst);
        let fresh = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
        // A subsequent ordinary run must rebuild valid bindings after cleanup.
        executor.run(&[("borrowed", &fresh)]).unwrap();
    }
}

#[test]
fn child_plan_lookup_borrows_owned_and_scoped_capture_geometry_without_allocating() {
    let mut child = captured_add_child("borrowed-signatures");
    let input = Tensor::from_f32(&[1], &[1.]).unwrap();
    let capture = Tensor::from_f32(&[1], &[2.]).unwrap();
    let mut owned = HashMap::from([("captured".to_string(), capture)]);
    child.run(&[&input], &owned).unwrap();
    let source = ExternalBindings::default();
    let empty_scoped = HashMap::new();
    let scope = ChildCaptureScope {
        owned: &owned,
        scoped: &empty_scoped,
        source: &source,
    };
    let (hit, allocations) = count_host_allocations(|| child.cached_plan_index(&[&input], &scope));
    assert_eq!(hit.unwrap(), Some(0));
    assert_eq!(
        allocations, 0,
        "a cached lookup must not allocate a signature or clone any shape"
    );
    let wider = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
    let (miss, allocations) = count_host_allocations(|| child.cached_plan_index(&[&wider], &scope));
    assert_eq!(miss.unwrap(), None);
    assert_eq!(
        allocations, 0,
        "a miss compares borrowed metadata before compiling a new signature"
    );
    let changed_dtype = Tensor::from_raw(DataType::Int32, vec![1], &1i32.to_le_bytes()).unwrap();
    assert_eq!(
        child.cached_plan_index(&[&changed_dtype], &scope).unwrap(),
        None
    );

    let borrowed = &owned["captured"];
    let scoped = HashMap::from([(
        "captured".to_string(),
        ExternalValue {
            backing_source: None,
            dtype: borrowed.dtype,
            shape: borrowed.shape.clone(),
            ptr: borrowed.as_bytes().as_ptr() as usize,
            len: borrowed.as_bytes().len(),
            alignment: 4,
            device: borrowed.device(),
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
        },
    )]);
    let no_owned = HashMap::new();
    let source = ExternalBindings {
        lifetime: RunBindingLifetime::Scoped,
        ..Default::default()
    };
    let scope = ChildCaptureScope {
        owned: &no_owned,
        scoped: &scoped,
        source: &source,
    };
    let (hit, allocations) = count_host_allocations(|| child.cached_plan_index(&[&input], &scope));
    assert_eq!(hit.unwrap(), Some(0));
    assert_eq!(
        allocations, 0,
        "temporary captures must use the same metadata comparison without owning shape copies"
    );

    owned.clear();
    let scope = ChildCaptureScope {
        owned: &owned,
        scoped: &empty_scoped,
        source: &source,
    };
    let error = child
        .cached_plan_index(&[&wider], &scope)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("captured") && error.contains("borrowed-signatures"),
        "{error}"
    );
}

#[test]
fn checked_storage_bytes_undefined_is_an_actionable_type_error_not_overflow() {
    let error = checked_storage_bytes(DataType::Undefined, 1, || "portable_condition".into(), &[])
        .unwrap_err();
    assert!(
        !matches!(error, RuntimeError::Tensor(crate::TensorError::ShapeOverflow { .. })),
        "{error}"
    );
    let message = error.to_string();
    for expected in [
        "portable_condition",
        "Undefined",
        "dims []",
        "type inference",
    ] {
        assert!(
            message.contains(expected),
            "missing {expected:?}: {message}"
        );
    }
}

#[test]
fn ensure_buffer_names_unresolved_dtype_without_claiming_shape_overflow() {
    let mut graph = Graph::new();
    let value = graph.create_named_value(
        "unresolved_condition",
        DataType::Float32,
        nxrt_ir::static_shape([]),
    );
    graph.add_input(value);
    graph.add_output(value);
    let mut session = session_build::build(graph, Arc::new(WeightStore::new()), auto_detect_cpu_ep().unwrap(), None, None, &Default::default()).unwrap();
    let error = session
        .ensure_buffer(value, DataType::Undefined, &[])
        .unwrap_err();
    assert!(
        matches!(&error, RuntimeError::UnresolvedTensorType { value, dims } if value == "unresolved_condition" && dims.is_empty()),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("Undefined") && message.contains("type inference"),
        "{message}"
    );
}

#[test]
fn streaming_transient_run_reclaims_view_roots_and_preserves_output() {
    use nxrt_ir::{TensorData, WeightRef};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([2, 4]));
    let shape_id = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    let added = graph.create_value(DataType::Float32, static_shape([2, 4]));
    let reshaped = graph.create_value(DataType::Float32, static_shape([4, 2]));
    let out = graph.create_named_value("y", DataType::Float32, static_shape([4, 2]));
    graph.add_input(x);
    graph.add_input(bias);
    graph.add_output(out);
    let shape_bytes: Vec<u8> = [4i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        shape_id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            shape_bytes,
        ))),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![added],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(added), Some(shape_id)],
        vec![reshaped],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(reshaped), Some(reshaped)],
        vec![out],
    ));

    let mut session = session_build::build(graph, Arc::new(WeightStore::new()), auto_detect_cpu_ep().unwrap(), None, None, &Default::default()).unwrap();
    session.set_release_dead_values(true);
    let tx = Tensor::from_f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let tb = Tensor::from_f32(&[2, 4], &[10.; 8]).unwrap();
    let outputs = session.run(&[("x", &tx), ("bias", &tb)]).unwrap();
    let got: Vec<f32> = outputs[0]
        .as_bytes()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![22., 24., 26., 28., 30., 32., 34., 36.]);
    // Verify `added` (the view root of `reshaped`) was released once `reshaped`
    // died, rather than staying pinned in `buffers`.
    assert!(
        !session.buffers.contains_key(&added),
        "view root `added` should be released once its last view dies"
    );
    assert!(session.streaming_view_refcounts.is_empty());
    assert!(session.streaming_dead_view_roots.is_empty());
}
