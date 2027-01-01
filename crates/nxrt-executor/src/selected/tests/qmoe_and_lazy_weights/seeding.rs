use super::*;

#[test]
fn scoped_shape_operands_follow_live_external_loans() {
    use nxrt_ir::static_shape;

    for (dtype, through_view) in [
        (DataType::Int64, false),
        (DataType::Float32, false),
        (DataType::Int64, true),
        (DataType::Float32, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let offset = graph.create_named_value("offset", dtype, static_shape([]));
        let width_input = graph.create_named_value("width", dtype, static_shape([]));
        let delta = graph.create_named_value("delta", dtype, static_shape([]));
        for value in [offset, width_input, delta] {
            graph.add_input(value);
        }
        let range_offset = if through_view {
            let view = graph.create_named_value("offset_view", dtype, static_shape([]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(offset)],
                vec![view],
            ));
            view
        } else {
            offset
        };
        let end = graph.create_named_value("end", dtype, static_shape([]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(offset), Some(width_input)],
            vec![end],
        ));
        let length = graph.intern_symbol("range_length");
        let output = graph.create_named_value("positions", dtype, vec![length.into()]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(range_offset), Some(end), Some(delta)],
            vec![output],
        ));
        graph.add_output(output);
        let mut exec = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let encode = |values: &[i64]| -> Vec<u8> {
            match dtype {
                DataType::Int64 => values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                DataType::Float32 => values
                    .iter()
                    .flat_map(|&value| (value as f32).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            }
        };
        let mut retained = Vec::new();
        for (start, width, step, expected) in [
            (2, 4, 1, vec![2, 3, 4, 5]),
            (-3, 3, 1, vec![-3, -2, -1]),
            (9, 0, 1, vec![]),
            (8, -6, -2, vec![8, 6, 4]),
        ] {
            let tensors = [start, width, step]
                .map(|value| Tensor::from_raw(dtype, vec![], &encode(&[value])).unwrap());
            let inputs = ["offset", "width", "delta"]
                .into_iter()
                .zip(&tensors)
                .map(|(name, tensor)| {
                    (
                        name,
                        crate::HostTensorRef::new(dtype, &[], tensor.as_bytes()).unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let outputs = exec.run_scoped_host_inputs(&inputs).unwrap();
            assert_eq!(outputs[0].shape, [expected.len()]);
            assert_eq!(outputs[0].as_bytes(), encode(&expected));
            for value in [offset, width_input, delta] {
                assert!(
                    !exec.buffers.contains_key(&value),
                    "the regression must exercise external loans, not owned input staging"
                );
            }
            assert!(
                exec.port_storage
                    .inputs
                    .values()
                    .all(|binding| binding.ptr == 0)
            );
            retained.push((outputs, encode(&expected)));
        }
        for (outputs, expected) in retained {
            assert_eq!(outputs[0].as_bytes(), expected);
        }
    }
}

/// Stage-0 capture prerequisite: a data-dependent decode shape that
/// `resolve_soft` omits (here `Range`'s runtime-length output feeding a
/// capture-safe `Cast`) forms an *unresolved-shape* eager seam. After one
/// eager warmup, [`Executor::seed_warm_decode_capture_shapes`] seeds that
/// value's exact just-in-time shape for the identical decode binding
/// signature, and the node no longer reports an unresolved-shape seam — the
/// executor now *admits* the already-capture-safe node instead of rejecting
/// it before consulting its kernel. Non-tautological: it asserts the
/// before/after seam transition and the concrete seeded extent.
#[test]
fn warm_decode_seeding_admits_previously_unresolved_capture_safe_node() {
    use nxrt_ir::{Attribute, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    // Range(start, limit, delta) with all three supplied at run time, so
    // static shape inference cannot pin the output length: it stays symbolic
    // (data-dependent) and `resolve_soft` omits it.
    let start = graph.create_named_value("start", DataType::Int64, static_shape([]));
    let limit = graph.create_named_value("limit", DataType::Int64, static_shape([]));
    let delta = graph.create_named_value("delta", DataType::Int64, static_shape([]));
    graph.add_input(start);
    graph.add_input(limit);
    graph.add_input(delta);
    let len_sym = graph.intern_symbol("range_len");
    let r = graph.create_named_value("r", DataType::Int64, vec![len_sym.into()]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(limit), Some(delta)],
        vec![r],
    ));
    let y = graph.create_named_value("y", DataType::Float32, vec![len_sym.into()]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(r)], vec![y]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(y);

    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Exercise the capture consumer with real CPU kernels. The segmented
    // replay test separately covers negotiation through the provider.
    exec.needs_capture_warm_shapes = true;

    // This test isolates warm-decode SEEDING — the unresolved-shape → resolved
    // transition that seeding is responsible for. The central classifier veto
    // (PR #728, exercised by its own tests) is an orthogonal, additional gate:
    // under the default fail-safe classifier the Range output's untraceable
    // data-dependent length is disqualifying, which would mask the
    // unresolved-shape seam this test asserts. Clear the disqualifying set so the
    // seeding transition is the sole observable, matching the Denylist view in
    // which a non-growing, replay-guarded extent is capture-safe.
    exec.capture_growing_symbols.clear();

    let zero = Tensor::from_raw(DataType::Int64, vec![], &0i64.to_le_bytes()).unwrap();
    let four = Tensor::from_raw(DataType::Int64, vec![], &4i64.to_le_bytes()).unwrap();
    let one = Tensor::from_raw(DataType::Int64, vec![], &1i64.to_le_bytes()).unwrap();
    let inputs = [("start", &zero), ("limit", &four), ("delta", &one)];

    let cast_pi = exec
        .plan
        .iter()
        .position(|p| exec.graph.node(p.node_id).op_type == "Cast")
        .expect("plan contains the Cast node");

    // --- Before any warmup: the Cast is an unresolved-shape eager seam. ---
    let bindings = exec
        .bind_symbols(&inputs, &ExternalBindings::default())
        .unwrap();
    let pre = exec.resolve_soft(&bindings);
    assert!(
        !pre.contains_key(&r) && !pre.contains_key(&y),
        "Range's runtime-length output (and its Cast) must be data-dependent (unresolved)"
    );
    let pre_seam = exec
        .node_capture_reason(cast_pi, &pre)
        .and_then(|decline| decline.seam_reason);
    assert!(
        matches!(
            pre_seam,
            Some(SeamReason::UnresolvedInputShape) | Some(SeamReason::UnresolvedOutputShape)
        ),
        "without seeding the Cast must be an unresolved-shape seam; got {pre_seam:?}"
    );

    // --- One eager warmup records the exact just-in-time shapes. ----------
    let out = exec.run(&inputs).unwrap();
    assert_eq!(out[0].to_vec_f32(), vec![0.0, 1.0, 2.0, 3.0]);

    // --- After warmup: the identical signature seeds the warm shapes. -----
    let bindings2 = exec
        .bind_symbols(&inputs, &ExternalBindings::default())
        .unwrap();
    let mut post = exec.resolve_soft(&bindings2);
    assert!(
        !post.contains_key(&r),
        "resolve_soft alone still omits the data-dependent value"
    );
    exec.seed_warm_decode_capture_shapes(&mut post, &ExternalBindings::default());
    assert_eq!(
        post.get(&r),
        Some(&vec![4usize]),
        "warm seeding must restore Range's exact eager-resolved output shape"
    );
    assert_eq!(post.get(&y), Some(&vec![4usize]));

    // The unresolved-shape seam is gone: the executor admits the node to the
    // shape gate (any remaining decline is a kernel-capability decision, not
    // a missing-shape rejection).
    let post_seam = exec
        .node_capture_reason(cast_pi, &post)
        .and_then(|decline| decline.seam_reason);
    assert!(
        !matches!(
            post_seam,
            Some(SeamReason::UnresolvedInputShape) | Some(SeamReason::UnresolvedOutputShape)
        ),
        "warm-seeded decode shapes must clear the unresolved-shape seam; got {post_seam:?}"
    );

    // A changed decode signature must NOT seed (pointer/capacity instability):
    // a phantom persistent input binding makes the current signature differ
    // from the warmup's, so the warm shapes are withheld and the value stays
    // unresolved rather than risk baking a stale shape into a captured graph.
    let mut mismatched = exec.resolve_soft(&bindings2);
    let mut other = ExternalBindings::default();
    other.inputs.insert(
        start,
        ExternalValue {
            backing_source: None,
            dtype: DataType::Int64,
            shape: vec![],
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
            ptr: 0x1000,
            len: 8,
            alignment: 8,
            device: nxrt_ir::DeviceId::cpu(),
        },
    );
    exec.seed_warm_decode_capture_shapes(&mut mismatched, &other);
    assert!(
        !mismatched.contains_key(&r),
        "a changed persistent-binding signature must withhold the warm seed"
    );

    let scoped = inputs.map(|(name, value)| {
        (name, crate::HostTensorRef::new(DataType::Int64, &[], value.as_bytes()).unwrap())
    });
    assert!(exec.capture.capture_warm_signature.is_some());
    exec.run_scoped_host_inputs(&scoped).unwrap();
    assert!(exec.capture.capture_warm_signature.is_none());
    exec.run(&inputs).unwrap();
    assert!(exec.capture.capture_warm_signature.is_some());
}
