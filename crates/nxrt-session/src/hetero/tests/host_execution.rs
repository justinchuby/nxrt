use super::*;

#[test]
fn mixed_inputs_fail_before_first_dispatch_and_remain_replaceable() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let late = graph.create_named_value("late", DataType::Float32, static_shape([4]));
    graph.add_input(late);
    graph.add_output(late);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let other = Tensor::from_f32(&[4], &[8., 7., 6., 5.]).unwrap();
    let short = Tensor::from_f32(&[1], &[0.]).unwrap();
    let integer = Tensor::from_i64(&[4], &[0; 4]).unwrap();
    let initial: Vec<_> = executor
        .native_regions()
        .map(|e| e.cache_stats().misses)
        .collect();
    for (feeds, reason) in [
        (vec![("x", &x)], "missing required"),
        (vec![("x", &x), ("late", &short)], "shape mismatch"),
        (vec![("x", &x), ("late", &integer)], "dtype mismatch"),
        (
            vec![("x", &x), ("late", &other), ("x", &other)],
            "more than once",
        ),
        (vec![("x", &x), ("late", &other), ("typo", &other)], "typo"),
    ] {
        let error = executor.run(&feeds).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
        let views = feeds
            .iter()
            .map(|&(name, tensor)| (name, tensor.borrow_host().unwrap()))
            .collect::<Vec<_>>();
        let error = executor
            .run_inputs(RegionInputs::Host(&views), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
        let error = executor
            .run_inputs(RegionInputs::ScopedHost(&views), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
        assert!(
            executor
                .native_regions()
                .map(|e| e.cache_stats().misses)
                .eq(initial.iter().copied())
        );
    }
    for feeds in [[("x", &x), ("late", &other)], [("late", &x), ("x", &other)]] {
        let expected = reference(&graph, &feeds);
        let returned = {
            let mut padded = feeds[1].1.as_bytes().to_vec();
            padded.extend_from_slice(&[0xab; 16]);
            let view = crate::HostTensorRef::new(DataType::Float32, &[4], &padded).unwrap();
            let views = [
                (feeds[0].0, feeds[0].1.borrow_host().unwrap()),
                (feeds[1].0, view),
            ];
            assert_byte_identical(
                &executor
                    .run_inputs(RegionInputs::Host(&views), None)
                    .unwrap(),
                &expected,
            );
            let outputs = executor
                .run_inputs(RegionInputs::ScopedHost(&views), None)
                .unwrap();
            padded.fill(0);
            outputs
        };
        assert_byte_identical(&returned, &expected);
        assert_byte_identical(&executor.run(&feeds).unwrap(), &expected);
    }
}

#[test]
fn region_layout_checks_logical_bytes_separately_from_backing() {
    let packed = BoundaryLayout::new(DataType::Int4, vec![5]).unwrap();
    assert_eq!((packed.bytes, packed.allocation.size()), (3, 3));
    let empty = BoundaryLayout::new(DataType::Float32, vec![3, 0]).unwrap();
    assert_eq!((empty.bytes, empty.allocation.size()), (0, 1));
    let scalar = BoundaryLayout::new(DataType::Float32, vec![]).unwrap();
    assert_eq!((scalar.bytes, scalar.allocation.size()), (4, 4));
    assert!(BoundaryLayout::new(DataType::Float32, vec![usize::MAX]).is_err());
    assert!(BoundaryLayout::new(DataType::Uint8, vec![isize::MAX as usize]).is_err());
}

#[test]
fn completed_host_output_moves_its_exact_buffer_and_retires_once() {
    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    let owner = Arc::new(provider);
    let layout = BoundaryLayout::new(DataType::Float32, vec![1]).unwrap();
    let mut value = ResidentValue::allocate(&layout, owner.clone()).unwrap();
    owner
        .copy_from_host(&3.5f32.to_le_bytes(), value.buffer_mut())
        .unwrap();
    let ptr = value.buffer().as_ptr();
    // SAFETY: the synchronous copy initialized the only element, with no other bindings.
    let output = unsafe { value.publish(layout) }.unwrap();
    assert_eq!(output.device_ptr(), ptr);
    assert_eq!(output.to_vec_f32(), [3.5]);
    assert_eq!(owner.frees.load(Ordering::Relaxed), 0);
    drop(output);
    assert_eq!(owner.frees.load(Ordering::Relaxed), 1);
}

#[test]
fn borrowed_host_output_is_copied_before_publication() {
    let mut bytes = 9.5f32.to_le_bytes();
    let owner = cpu_slot(0).provider;
    // SAFETY: the initialized bytes outlive the borrowed handle and remain read-only.
    let borrowed = unsafe {
        DeviceBuffer::from_borrowed_parts(
            bytes.as_mut_ptr().cast(),
            owner.device_id(),
            bytes.len(),
            1,
        )
    };
    let layout = BoundaryLayout::new(DataType::Float32, vec![1]).unwrap();
    let value = ResidentValue {
        owner,
        storage: Some(ResidentStorage::Allocation(borrowed)),
        shared: None,
    };
    // SAFETY: no producers or consumers remain in flight.
    let output = unsafe { value.publish(layout) }.unwrap();
    assert_ne!(output.device_ptr(), bytes.as_ptr().cast());
    bytes.fill(0);
    assert_eq!(output.to_vec_f32(), [9.5]);
}

#[test]
fn repeated_string_results_match_across_whole_and_mixed_plans() {
    let mut graph = string_then_numeric_graph();
    let [number, text] = [graph.outputs()[0], graph.outputs()[1]];
    graph.set_outputs(vec![text, number, text, number, text]);
    let mut whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let providers = [accel_slot(0, vec!["Neg"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let mut mixed = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();

    for (value, word) in [(3., "a"), (-2., "b")] {
        let x = Tensor::from_f32(&[4], &[value; 4]).unwrap();
        let strings = Tensor::from_strings(vec![4], vec![word.to_owned(); 4]).unwrap();
        let feeds = [("x", &x), ("text", &strings)];
        for outputs in [
            whole.run_outputs(&feeds).unwrap(),
            mixed
                .run_input_values(RegionInputs::Tensors(&feeds))
                .unwrap(),
            mixed.run_outputs_with_maps(&feeds, &[]).unwrap(),
        ] {
            assert_eq!(outputs[3].as_tensor().unwrap().to_vec_f32(), [-value; 4]);
            assert_eq!(
                outputs[4].as_tensor().unwrap().as_strings().unwrap(),
                vec![word.repeat(2); 4]
            );
        }
        for mut result in [whole.run(&feeds).unwrap(), mixed.run(&feeds).unwrap()] {
            assert_eq!(result.len(), 5);
            for slot in [0, 2, 4] {
                assert_eq!(result[slot].as_strings().unwrap(), vec![word.repeat(2); 4]);
            }
            assert_eq!(result[1].to_vec_f32(), [-value; 4]);
            result[1].unique_host_bytes_mut().unwrap().fill(0);
            assert_eq!(result[3].to_vec_f32(), [-value; 4]);
        }
    }
}

#[test]
fn verify_and_state_access_reject_the_same_invalid_region_order_before_publication() {
    let mut session =
        two_region_session(&build_chain(&["Relu", "Neg"]), [cpu_slot(0), cpu_slot(1)]);
    let swap_steps = |session: &mut crate::InferenceSession| {
        let (routes, _) = session.exec.routed_mut().unwrap();
        Arc::get_mut(&mut routes.program).unwrap().steps.swap(0, 1);
    };
    swap_steps(&mut session);
    let initial = session
        .visit_initial_node_execution_states(|_, _| unreachable!())
        .unwrap_err();
    let live = session
        .visit_node_execution_states(|_, _| unreachable!())
        .unwrap_err();
    let verify = session.enable_verify_sibling().unwrap_err();
    for error in [initial, live, verify] {
        assert!(
            error
                .to_string()
                .contains("no matching source for Native executor 0"),
            "{error}"
        );
    }
    assert!(!session.verify_sibling_ready());
    swap_steps(&mut session);
    assert!(session.enable_verify_sibling().unwrap());
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    let feeds = [("x", &input)];
    let reference = session.run(&feeds).unwrap();
    let outputs = session
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&feeds), &mut [])
        .unwrap();
    assert_eq!(reference.len(), outputs.len());
    for (expected, output) in reference.iter().zip(outputs) {
        assert_eq!(expected.as_bytes(), output.unwrap().as_bytes());
    }
}

#[test]
fn persistent_region_state_keeps_original_names_addresses_and_output_order() {
    for mut session in persistent_state_sessions() {
        let state = session
            .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
            .unwrap();
        let feed = session
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap();
        let past = session
            .allocate_device_binding("past", None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap();
        let mut bindings = [state, past, feed];
        let addresses = bindings.each_ref().map(|binding| binding.device_ptr());
        let tensor = |values: [f32; 4]| Tensor::from_f32(&[4], &values).unwrap();
        bindings[1]
            .write_bytes(0, tensor([7.; 4]).as_bytes())
            .unwrap();
        bindings[2]
            .write_bytes(0, tensor([1., -2., 3., 4.]).as_bytes())
            .unwrap();
        let before = bindings.each_ref().map(|binding| binding.transfer_stats());
        let outputs = session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [1., 0., 3., 4.]);
        assert_eq!(
            bindings.each_ref().map(|binding| binding.transfer_stats()),
            before
        );
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([8., 7., 10., 11.]).as_bytes()
        );
        let x = tensor([2.; 4]);
        session
            .run_host_inputs_with_device_bindings(
                &[("x", x.borrow_host().unwrap())],
                &mut bindings[..2],
            )
            .unwrap();
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([9.; 4]).as_bytes()
        );
        bindings[2]
            .write_bytes(0, tensor([3.; 4]).as_bytes())
            .unwrap();
        let outputs = session
            .execution_lane()
            .run_with_device_bindings(RegionInputs::Tensors(&[]), &mut bindings)
            .unwrap();
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [3.; 4]);
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([10.; 4]).as_bytes()
        );
        assert_eq!(bindings[1].input_name(), "past");
        assert_eq!(bindings[0].output_name(), Some("present"));
        assert_eq!(bindings[2].input_name(), "x");
        assert_eq!(
            bindings.each_ref().map(|binding| binding.device_ptr()),
            addresses
        );
    }
}

#[test]
fn persistent_region_reservation_and_dispatch_reclaim_ports_after_failure() {
    let [whole, mut mixed] = persistent_state_sessions();
    let allocate = |session: &crate::InferenceSession, name: &str| {
        session
            .allocate_device_binding(name, None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap()
    };
    let mut bindings = [
        mixed
            .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
            .unwrap(),
        allocate(&mixed, "past"),
        allocate(&mixed, "x"),
    ];
    let tensor = |n| Tensor::from_f32(&[4], &[n; 4]).unwrap();
    bindings[0].write_bytes(0, tensor(77.).as_bytes()).unwrap();
    bindings[1].write_bytes(0, tensor(2.).as_bytes()).unwrap();
    bindings[2].write_bytes(0, tensor(3.).as_bytes()).unwrap();
    let capacity = |session: &crate::InferenceSession| {
        let scratch = &session.exec.routing().unwrap().scratch_bindings.bound;
        assert!(scratch.is_empty());
        scratch.capacity()
    };
    mixed
        .prepare_with_device_bindings(&[], &mut bindings)
        .unwrap()
        .require_complete()
        .unwrap();
    let warm = capacity(&mixed);
    assert!(warm >= bindings.len());
    let parked = |session: &crate::InferenceSession| {
        session
            .exec
            .routing()
            .unwrap()
            .scratch_bindings
            .parked_groups()
    };
    assert!(parked(&mixed).is_empty(), "reservation projected a port");
    for (mut bad, expected) in [
        (allocate(&mixed, "past"), "duplicate binding"),
        (allocate(&whole, "x"), "allocation domain"),
    ] {
        std::mem::swap(&mut bad, &mut bindings[2]);
        let error = mixed
            .prepare_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(capacity(&mixed), warm);
        let error = mixed
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(capacity(&mixed), warm);
        std::mem::swap(&mut bad, &mut bindings[2]);
    }
    let missing = mixed
        .prepare_with_device_bindings(&[], &mut bindings[..2])
        .unwrap_err();
    assert!(
        missing
            .to_string()
            .contains("missing required graph input 'x'"),
        "{missing}"
    );
    assert_eq!(bindings[0].read_bytes().unwrap(), tensor(77.).as_bytes());
    for step in 0..4 {
        bindings.rotate_left(1);
        let before = parked(&mixed);
        mixed
            .prepare_with_device_bindings(&[], &mut bindings)
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(parked(&mixed), before, "reservation changed parked groups");
        let outputs = mixed.run_with_device_bindings(&[], &mut bindings).unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(capacity(&mixed), warm);
        let present = bindings
            .iter_mut()
            .find(|b| b.output_name() == Some("present"))
            .unwrap();
        assert_eq!(
            present.read_bytes().unwrap(),
            tensor(5.).as_bytes(),
            "step {step}"
        );
    }
    let outputs = mixed
        .run_with_device_bindings(&[("x", &tensor(4.)), ("past", &tensor(7.))], &mut [])
        .unwrap();
    assert_eq!(
        outputs[0].as_ref().unwrap().as_bytes(),
        tensor(11.).as_bytes()
    );
    assert_eq!(capacity(&mixed), warm);
}

#[test]
fn persistent_region_groups_release_callers_and_reuse_only_capacity() {
    use crate::{ExternalTensorBinding, RegionInputs};
    let [_, mut session] = persistent_state_sessions();
    let tensor = |n| Tensor::from_f32(&[4], &[n; 4]).unwrap();
    let mut x = session
        .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![4])
        .unwrap();
    x.write_bytes(0, tensor(2.).as_bytes()).unwrap();
    let mut y = session
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let parked =
        |s: &crate::InferenceSession| s.exec.routing().unwrap().scratch_bindings.parked_groups();
    let mut out = tensor(71.);
    for step in 0..2 {
        // Partial projection on an error must leave no borrowed ports.
        let mut bindings = [x, y];
        let err = session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("missing required graph input 'past'"),
            "{err}"
        );
        let groups = parked(&session);
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|g| g.0 > 0));
        [x, y] = bindings;

        let past = tensor(3.);
        let outputs = session
            .run_with_device_bindings(&[("past", &past)], std::slice::from_mut(&mut x))
            .unwrap();
        assert_eq!(
            outputs[0].as_ref().unwrap().as_bytes(),
            tensor(5.).as_bytes()
        );
        assert_eq!(parked(&session), groups);

        let input = tensor(6. + step as f32);
        let feeds = [("past", &past), ("x", &input)];
        // SAFETY: the terminal synchronous writer exclusively borrows out.
        let (outputs, stats) = unsafe {
            session.run_with_external_tensor_bindings(
                RegionInputs::Tensors(&feeds),
                &mut [ExternalTensorBinding::output_host("present", &mut out)],
            )
        }
        .unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(out.as_bytes(), tensor(9. + step as f32).as_bytes());
        assert_eq!(stats.len(), 1);
        let after = parked(&session);
        assert_eq!(after[0], groups[0]);
        assert_eq!(after[1].0, groups[1].0);
        assert!(after[1].1 > 0);
        assert_eq!(after[1].2, 0, "one group needs no transfer permutation");
        if step == 1 {
            assert_eq!(after, groups);
        }
        session
            .run_with_device_bindings(
                &[("x", &past), ("past", &past)],
                std::slice::from_mut(&mut y),
            )
            .unwrap();
        assert_eq!(y.read_bytes().unwrap(), tensor(6.).as_bytes());
        assert_eq!(out.as_bytes(), tensor(9. + step as f32).as_bytes());
        assert_eq!(parked(&session), after);
    }
}

#[test]
fn shared_host_peer_can_lend_read_only_inputs_but_cannot_register_writes_or_graphs() {
    let mut session = crate::InferenceSession::from_graph(build_chain(&["Relu"])).unwrap();
    let mut peer = AcceleratorEp::new(vec!["Relu"]);
    peer.device = DeviceId::cpu();
    peer.host_model_paths = Some(ModelPathLog::default());
    peer.host_buffer_fallback = Some(session.exec.single().unwrap().provider().clone());
    let peer = Arc::new(peer);
    let allocate = |input: bool, output: bool| {
        crate::DeviceIoBinding::allocate(
            peer.clone(),
            nxrt_tensor::tensor::DeviceBindingSpec {
                input_name: "x".into(),
                bind_input: input,
                output_name: output.then(|| "t0".into()),
                dtype: DataType::Float32,
                physical_shape: vec![4],
                logical_shape: vec![4],
                expose_logical_input_shape: true,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap()
    };
    let mut inputs = [allocate(true, false)];
    let value = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    inputs[0].write_bytes(0, value.as_bytes()).unwrap();
    session
        .prepare_with_device_bindings(&[], &mut inputs)
        .unwrap()
        .require_complete()
        .unwrap();
    let outputs = session.run_with_device_bindings(&[], &mut inputs).unwrap();
    assert_eq!(outputs[0].as_ref().unwrap().to_vec_f32(), [1., 0., 3., 0.]);
    let error = session
        .try_capture_with_device_bindings(&[], &mut inputs)
        .err()
        .unwrap();
    assert!(error.to_string().contains("allocation domain"), "{error}");
    for input in [true, false] {
        let mut output = [allocate(input, true)];
        let error = session
            .run_with_device_bindings(&[], &mut output)
            .unwrap_err();
        assert!(error.to_string().contains("allocation domain"), "{error}");
    }
}

#[test]
fn whole_and_mixed_reject_foreign_persistent_ports_before_using_any_address() {
    for reverse in [false, true] {
        let [mut whole, mut mixed] = persistent_state_sessions();
        let (session, other) = if reverse {
            (&mut mixed, &whole)
        } else {
            (&mut whole, &mixed)
        };
        for foreign_port in ["x", "present"] {
            let allocate = |owner: &crate::InferenceSession, name: &str| {
                let shape = vec![4];
                if name == "present" {
                    owner
                        .allocate_device_output_binding(
                            name,
                            DataType::Float32,
                            shape.clone(),
                            shape,
                        )
                        .unwrap()
                } else {
                    owner
                        .allocate_device_binding(
                            name,
                            None::<String>,
                            DataType::Float32,
                            shape.clone(),
                            shape,
                        )
                        .unwrap()
                }
            };
            let mut bindings = ["present", "past", "x"].map(|name| allocate(session, name));
            let index = if foreign_port == "x" { 2 } else { 0 };
            let mut replacement = allocate(other, foreign_port);
            assert_eq!(replacement.device(), bindings[index].device());
            assert!(!Arc::ptr_eq(
                replacement.allocator(),
                bindings[index].allocator()
            ));
            std::mem::swap(&mut bindings[index], &mut replacement);
            let tensor = |n| Tensor::from_f32(&[4], &[n; 4]).unwrap();
            for (binding, n) in bindings.iter_mut().zip([77., 2., 3.]) {
                binding.write_bytes(0, tensor(n).as_bytes()).unwrap();
            }
            let error = session
                .run_with_device_bindings(&[], &mut bindings)
                .expect_err("foreign port reached execution");
            assert!(error.to_string().contains("allocation domain"), "{error}");
            let error = session
                .prepare_with_device_bindings(&[], &mut bindings)
                .expect_err("foreign port reached reservation");
            assert!(error.to_string().contains("allocation domain"), "{error}");
            assert_eq!(bindings[0].read_bytes().unwrap(), tensor(77.).as_bytes());
            std::mem::swap(&mut bindings[index], &mut replacement);
            bindings[index]
                .write_bytes(0, tensor(3.).as_bytes())
                .unwrap();
            session
                .run_with_device_bindings(&[], &mut bindings)
                .unwrap();
            assert_eq!(bindings[0].read_bytes().unwrap(), tensor(5.).as_bytes());
        }
    }
}

#[test]
fn persistent_region_rejects_ambiguous_ports_and_foreign_allocators_before_writing() {
    let [whole, mut mixed] = persistent_state_sessions();
    let allocate = |session: &crate::InferenceSession, input, output| {
        session.allocate_device_binding(input, output, DataType::Float32, vec![4], vec![4])
    };
    assert!(
        allocate(&mixed, "x", Some("present"))
            .unwrap_err()
            .to_string()
            .contains("exclusively")
    );
    assert!(
        mixed
            .allocate_device_output_binding("t0", DataType::Float32, vec![4], vec![4])
            .is_err()
    );
    assert!(
        mixed
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![3])
            .is_err()
    );
    assert!(
        mixed
            .prepare_host_alias("past", "present", "x", 0, 1)
            .is_err()
    );
    assert!(
        allocate(&mixed, "past", Some("present"))
            .unwrap_err()
            .to_string()
            .contains("prepare_host_alias")
    );
    let state = mixed
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let foreign = allocate(&whole, "x", None).unwrap();
    let mut bindings = [state, foreign];
    let sentinel = Tensor::from_f32(&[4], &[7.; 4]).unwrap();
    bindings[0].write_bytes(0, sentinel.as_bytes()).unwrap();
    let err = mixed
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap_err();
    assert!(err.to_string().contains("allocation domain"), "{err}");
    bindings[1] = mixed
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let err = mixed
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap_err();
    assert!(err.to_string().contains("duplicate binding"), "{err}");
    assert_eq!(bindings[0].read_bytes().unwrap(), sentinel.as_bytes());
}

#[test]
fn scoped_views_and_aliased_state_share_one_invocation() {
    let (mut graph, present, _) = state_graph();
    graph.set_outputs(vec![present]);

    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let first = Arc::new(AcceleratorEp::new(vec!["Relu"]));
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            first.clone(),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert!(mixed.heterogeneous_plan().is_some());
    for mut session in [whole, mixed] {
        let mut state = Tensor::from_f32(&[4], &[7.; 4]).unwrap();
        let original = state.as_bytes().as_ptr();
        let run = |session: &mut crate::InferenceSession,
                   inputs: RegionInputs<'_>,
                   state: &mut Tensor| {
            let alias = crate::ExternalTensorBinding::alias_host("past", "present", state);
            // SAFETY: state is exclusively borrowed. The synchronous Add reads
            // each past element before publishing the result in that slot.
            unsafe { session.run_with_external_tensor_bindings(inputs, &mut [alias]) }
        };
        let x = Tensor::from_f32(&[4], &[1., -2., 3., 4.]).unwrap();
        let view = x.borrow_host().unwrap();
        let error = run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", view), ("past", view)]),
            &mut state,
        )
        .unwrap_err();
        assert!(error.to_string().contains("past"), "{error}");
        assert_eq!(state.to_vec_f32(), [7.; 4]);
        let (outputs, stats) = run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", view)]),
            &mut state,
        )
        .unwrap();
        assert!(matches!(outputs.as_slice(), [None]));
        assert_eq!(stats, [crate::DeviceBindingTransferStats::default()]);
        assert_eq!(state.to_vec_f32(), [8., 7., 10., 11.]);
        assert_eq!(first.uploads.load(Ordering::Relaxed), 0);

        // The next call reuses the same state and changes both the input
        // address and alignment. An unaligned view requires an owned copy.
        let mut bytes = [0u8; 20];
        let offset = 1 + bytes.as_ptr().align_offset(4);
        bytes[offset..offset + 16].copy_from_slice(x.as_bytes());
        let unaligned =
            crate::HostTensorRef::new(DataType::Float32, &[4], &bytes[offset..]).unwrap();
        run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", unaligned)]),
            &mut state,
        )
        .unwrap();
        assert_eq!(state.to_vec_f32(), [9., 7., 13., 15.]);
        if session.heterogeneous_plan().is_some() {
            assert_eq!(first.uploads.load(Ordering::Relaxed), 16);
        }
        let replacement = Tensor::from_f32(&[4], &[0., 5., -1., 1.]).unwrap();
        run(
            &mut session,
            RegionInputs::Host(&[("x", replacement.borrow_host().unwrap())]),
            &mut state,
        )
        .unwrap();
        assert_eq!(state.to_vec_f32(), [9., 12., 13., 16.]);
        assert_eq!(state.as_bytes().as_ptr(), original);
    }
}

#[test]
fn repeated_terminal_bindings_keep_original_positions_on_whole_and_mixed_plans() {
    let mut graph = build_chain(&["Relu", "Neg"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    // Exercise both inline and spilled result positions with one bound value.
    graph.set_outputs([y, x].repeat(12));
    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu"]).provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert!(mixed.heterogeneous_plan().is_some());
    for mut session in [whole, mixed] {
        let mut output = Tensor::from_f32(&[4], &[99.; 4]).unwrap();
        let mut lane = session.execution_lane();
        for value in [7., 4.] {
            let x = Tensor::from_f32(&[4], &[value; 4]).unwrap();
            let binding = crate::ExternalTensorBinding::output_host("t1", &mut output);
            // SAFETY: the synchronous Host writer owns this distinct terminal destination.
            let (results, stats) = unsafe {
                lane.run_with_external_tensor_bindings(
                    crate::RegionInputs::Tensors(&[("x", &x)]),
                    &mut [binding],
                )
            }
            .unwrap();
            assert_eq!(output.to_vec_f32(), [-value; 4]);
            assert_eq!(stats.len(), 1);
            assert_eq!(results.len(), 24);
            for pair in results.chunks_exact(2) {
                assert!(pair[0].is_none());
                assert_eq!(pair[1].as_ref().unwrap().to_vec_f32(), [value; 4]);
            }
        }
    }
}

#[test]
fn repeated_map_results_keep_typed_rows_after_a_later_run() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 5);
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 2]));
    let maps = graph.create_named_value("maps", DataType::Undefined, vec![]);
    graph.add_input(scores);
    graph.set_outputs(vec![maps, scores, maps]);
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes
        .insert("classlabels_int64s".into(), Attribute::Ints(vec![1, 0]));
    graph.insert_node(zip);
    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    let x = Tensor::from_f32(&[1, 2], &[5., 6.]).unwrap();
    let feeds = [("scores", &x)];
    let before = session.cache_stats();
    let error = session.run(&feeds).unwrap_err().to_string();
    assert!(
        error.contains("maps") && error.contains("run_outputs"),
        "{error}"
    );
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = session
        .try_capture_with_device_bindings(&feeds, &mut [])
        .unwrap()
    else {
        panic!("a map output must decline capture before recording");
    };
    assert!(report.to_string().contains("maps"), "{report}");
    let after = session.cache_stats();
    assert_eq!((before.hits, before.misses), (after.hits, after.misses));
    let mut run = |values: [f32; 2]| {
        let x = Tensor::from_f32(&[1, 2], &values).unwrap();
        session.run_outputs(&[("scores", &x)]).unwrap()
    };
    let first = run([1., 2.]);
    let second = run([3., 4.]);
    for (outputs, values) in [(first, [1., 2.]), (second, [3., 4.])] {
        assert_eq!(outputs[1].as_tensor().unwrap().to_vec_f32(), values);
        for slot in [0, 2] {
            let maps = outputs[slot].as_map_sequence().unwrap();
            assert_eq!(maps.values_at(0).unwrap(), [values[1], values[0]]);
        }
    }
}

#[test]
fn repeated_results_are_independent_and_keep_the_first_output_position() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    graph.set_outputs(vec![y, x, y, y, x]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let slots = &executor.routing().unwrap().program.slots;
    assert_eq!(
        &*executor.routing().unwrap().program.outputs,
        &[
            OutputSlot::Resident(y, EpId(1), slots.get(y, EpId(1)).unwrap()),
            OutputSlot::Forward(x),
            OutputSlot::Repeat(0),
            OutputSlot::Repeat(0),
            OutputSlot::Repeat(1)
        ]
    );
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let mut outputs = executor.run(&[("x", &input)]).unwrap();
    let next = Tensor::from_f32(&[4], &[5., 6., 7., 8.]).unwrap();
    let second = executor.run(&[("x", &next)]).unwrap();
    drop(executor);
    outputs[0].unique_host_bytes_mut().unwrap().fill(0);
    outputs[1].unique_host_bytes_mut().unwrap().fill(0);
    assert_eq!(outputs[2].to_vec_f32(), [0., 2., 0., 4.]);
    assert_eq!(outputs[3].to_vec_f32(), [0., 2., 0., 4.]);
    assert_eq!(outputs[4].to_vec_f32(), [-1., 2., -3., 4.]);
    assert_eq!(input.to_vec_f32(), [-1., 2., -3., 4.]);
    assert_eq!(second[0].to_vec_f32(), [5., 6., 7., 8.]);
}

#[test]
fn returned_boundary_survives_its_last_consumer_and_failed_invocations() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let y = graph
        .values()
        .iter()
        .find_map(|(id, value)| (value.name.as_deref() == Some("t0")).then_some(id))
        .unwrap();
    graph.add_output(y);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let slots = &executor.routing().unwrap().program.slots;
    // Only the original result is published. Its CPU copy can be
    // released as soon as the consuming region has completed.
    assert!(
        executor
            .routing()
            .unwrap()
            .program
            .outputs
            .contains(&OutputSlot::Resident(
                y,
                EpId(0),
                slots.get(y, EpId(0)).unwrap()
            ))
    );
    assert!(
        executor.routing().unwrap().program.steps[0]
            .release_after
            .is_empty()
    );
    assert_eq!(
        executor.routing().unwrap().program.steps[1].release_after,
        [RegionRelease::Resident(
            y,
            EpId(1),
            slots.get(y, EpId(1)).unwrap()
        )]
    );
    for data in [[-1., 2., -3., 4.], [7., -5., 3., 0.]] {
        let missing = executor.run(&[]).unwrap_err();
        assert!(
            missing.to_string().contains("missing required"),
            "{missing}"
        );
        let x = Tensor::from_f32(&[4], &data).unwrap();
        let feeds = [("x", &x)];
        assert_byte_identical(&executor.run(&feeds).unwrap(), &reference(&graph, &feeds));
        for owner in [EpId(0), EpId(1)] {
            assert_eq!(executor.routing().unwrap().last_release_count(y, owner), 1);
        }
    }
}

#[test]
fn topological_order_preserved() {
    // Every producing partition precedes its consumers in the plan order.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    let mut produced_by: std::collections::HashMap<ValueId, usize> = Default::default();
    for (i, part) in plan.partitions.iter().enumerate() {
        for &node in &part.nodes {
            for out in graph.node(node).output_values() {
                produced_by.insert(out, i);
            }
        }
    }
    for (j, part) in plan.partitions.iter().enumerate() {
        for &input in &part.inputs {
            if let Some(&i) = produced_by.get(&input) {
                assert!(i < j, "partition {j} consumes a value produced by {i}");
            }
        }
    }
}

#[test]
fn empty_graph_has_no_partitions() {
    // A graph with a single pass-through value (input == output) and no nodes:
    // no partitions, no transfers; execution returns the input unchanged.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let v = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    graph.add_input(v);
    graph.add_output(v);

    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[3], &[7.0, 8.0, 9.0]).unwrap();
    let out = plan
        .into_session(&graph, &weights(), &providers, &OnnxLoadLimits::default())
        .and_then(|mut session| session.run(&[("x", &x)]))
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_bytes(), x.as_bytes());
}

#[test]
fn initializer_only_outputs_use_canonical_bytes_including_zero_size() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let values = graph.create_named_value("values", DataType::Int64, static_shape([3]));
    graph.set_initializer(values, inline_i64(&[3], &[7, -2, 99]));
    graph.add_output(values);
    let empty = graph.create_named_value("empty", DataType::Float32, static_shape([0]));
    graph.set_initializer(empty, inline_f32(&[0], &[]));
    graph.add_output(empty);

    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let output = plan
        .into_session(&graph, &weights(), &providers, &OnnxLoadLimits::default())
        .and_then(|mut session| session.run(&[]))
        .unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0].dtype, DataType::Int64);
    assert_eq!(output[0].shape, [3]);
    assert_eq!(output[0].device(), DeviceId::cpu());
    assert_eq!(
        output[0].as_bytes(),
        [7i64, -2, 99]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(output[1].dtype, DataType::Float32);
    assert_eq!(output[1].shape, [0]);
    assert_eq!(output[1].device(), DeviceId::cpu());
    assert!(output[1].as_bytes().is_empty());
}

#[test]
fn initializer_consumed_by_partition_and_returned_as_output_is_not_a_transfer() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([4]));
    let bias_values = [1.0f32, -3.0, 10.0, -20.0];
    graph.set_initializer(bias, inline_f32(&[4], &bias_values));
    graph.add_output(bias);
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(sum)], vec![output]));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Add"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.transfers.len(),
        1,
        "the initializer is attached to its partition, not planned as a transfer"
    );
    let mut missing_bias = plan.partitions.clone();
    missing_bias[0].inputs.retain(|&id| id != bias);
    let error = plan_selected_regions(&graph, missing_bias).unwrap_err();
    assert!(
        error
            .to_string()
            .contains(&format!("external value #{}", bias.0))
    );
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[4], &[2.0, 4.0, -5.0, 8.0]).unwrap();
    let outputs = executor.run(&[("x", &input)]).unwrap();

    let bias_bytes = bias_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(outputs[0].as_bytes(), bias_bytes);
    assert_eq!(outputs[0].device(), DeviceId::cpu());
    assert_eq!(outputs[1].to_vec_f32(), vec![3.0, 1.0, 5.0, 12.0]);
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
    assert_eq!(
        executor.routing().unwrap().last_release_count(sum, EpId(0)),
        1
    );
    assert_eq!(
        executor.routing().unwrap().last_release_count(sum, EpId(1)),
        1
    );
    assert_eq!(
        executor
            .routing()
            .unwrap()
            .last_release_count(bias, EpId(0)),
        0,
        "canonical initializer storage is owned by the child executor/WeightStore, not duplicated \
         as a heterogeneous resident"
    );
}

#[test]
fn unknown_producerless_output_fails_with_source_classification() {
    let mut graph = Graph::new();
    let orphan = graph.create_named_value("orphan", DataType::Float32, static_shape([1]));
    graph.add_output(orphan);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = plan
        .into_session(&graph, &weights(), &providers, &OnnxLoadLimits::default())
        .and_then(|mut session| session.run(&[]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("orphan"), "{error}");
    assert!(
        error.contains("neither a graph input nor an initializer"),
        "{error}"
    );
    assert!(error.contains("optional absent"), "{error}");
}

#[test]
fn node_unsupported_by_all_providers_fails_before_execution() {
    // No provider supports Sqrt (both slots only advertise Relu), so planning
    // must fail with an actionable error before any execution.
    let graph = build_chain(&["Relu", "Sqrt"]);
    let providers = vec![accel_slot(0, vec!["Relu"]), accel_slot(1, vec!["Relu"])];
    let err = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Sqrt"),
        "error should name the unsupported op: {msg}"
    );
    assert_eq!(
        msg.matches("accelerator does not support this op").count(),
        2,
        "the error must preserve both provider decline reasons: {msg}"
    );
    assert!(msg.contains("ai.onnx::Sqrt"), "{msg}");
    assert!(msg.contains("opset 17"), "{msg}");
}

#[test]
fn placement_is_deterministic_across_runs() {
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let a = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let b = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(a.node_placement, b.node_placement);
    assert_eq!(a.partitions, b.partitions);
    assert_eq!(a.transfers, b.transfers);
}

#[test]
fn routed_map_inputs_validate_before_dispatch_and_preserve_output_order() {
    use crate::map_sequence::{MapKeys, MapSequence};
    fn map_type(keys: DataType, values: DataType) -> nxrt_ir::onnx::TypeProto {
        use nxrt_ir::onnx::{TypeProto, type_proto};
        TypeProto {
            value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
                key_type: keys.to_onnx(),
                value_type: Some(Box::new(TypeProto {
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type: values.to_onnx(),
                        shape: None,
                    })),
                    ..Default::default()
                })),
            }))),
            ..Default::default()
        }
    }
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    graph.set_opset_import("ai.onnx.ml", 5);
    let map = graph.create_named_value("map", DataType::Undefined, vec![]);
    graph
        .value_mut(map)
        .set_declared_type(Some(map_type(DataType::Int64, DataType::Float32)));
    let y = graph.create_named_value("vector", DataType::Float32, static_shape([1, 2]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1, 2]));
    graph.set_inputs(vec![map]);
    graph.set_outputs(vec![map, z, map]);
    let mut vectorize = Node::new(NodeId(0), "DictVectorizer", vec![Some(map)], vec![y]);
    vectorize.set_domain("ai.onnx.ml");
    vectorize.attributes.insert(
        "int64_vocabulary".into(),
        nxrt_ir::Attribute::Ints(vec![1, 2]),
    );
    let reader = graph.insert_node(vectorize);
    graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![z]));
    let providers = [cpu_slot(0), accel_slot(1, vec!["Neg"])];
    let limits = OnnxLoadLimits::default();
    let plan = plan_assigned(Cow::Borrowed(&graph), false, &providers, |id| {
        Some(if id == reader { EpId(0) } else { EpId(1) })
    })
    .unwrap();
    assert_eq!(plan.partitions.len(), 2);
    let mut session = plan
        .into_session(&graph, &weights(), &providers, &limits)
        .unwrap();
    let maps =
        MapSequence::from_columns(MapKeys::Int64(vec![2, 1]), 2, vec![3., 4., 5., 6.]).unwrap();
    let first = maps.at(0).unwrap();
    let second = maps.at(1).unwrap();
    assert!(session.run_outputs_with_maps(&[], &[]).is_err());
    assert!(
        session
            .run_outputs_with_maps(&[], &[("unknown", &first)])
            .is_err()
    );
    let wrong = MapSequence::from_columns(MapKeys::String(vec!["a".into()]), 1, vec![9.])
        .unwrap()
        .at(0)
        .unwrap();
    assert!(
        session
            .run_outputs_with_maps(&[], &[("map", &wrong)])
            .is_err()
    );
    assert!(
        session
            .run_outputs_with_maps(&[], &[("map", &first), ("map", &second)])
            .is_err()
    );
    for (input, expected) in [
        (&first, [-4., -3.]),
        (&second, [-6., -5.]),
        (&first, [-4., -3.]),
    ] {
        let out = session
            .run_outputs_with_maps(&[], &[("map", input)])
            .unwrap();
        assert!(out[0].as_map().is_some() && out[2].as_map().is_some());
        assert_eq!(out[1].as_tensor().unwrap().to_vec_f32(), expected);
    }
}
