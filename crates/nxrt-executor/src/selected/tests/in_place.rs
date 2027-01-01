use super::*;

#[test]
fn compute_in_place_chain_is_byte_identical_and_fires() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();
    let mut enabled = crate::session_build::build(
        inplace_chain_graph(false, false),
        Arc::clone(&weights),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let enabled_output = enabled.run(&[("input", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    // One alias, not two: the graph input is bound zero-copy (its buffer
    // borrows the caller's `values` tensor), and a borrowed buffer must never
    // be written, so `Tanh` cannot run in place on it. The intermediate value
    // `first` is executor-owned and still aliases. Trading one in-place alias
    // (which saves an allocation the run makes anyway on the next step) for
    // eliminating a full host->EP copy of every graph input is the point of
    // `prepare_run_buffers`.
    assert_eq!(enabled.compute_in_place_alias_count, 1);

    let mut disabled = crate::session_build::build(
        inplace_chain_graph(false, false),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    disabled.compute_in_place_enabled = false;
    let disabled_output = disabled.run(&[("input", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    assert_eq!(disabled.compute_in_place_alias_count, 0);
    assert_eq!(enabled_output, disabled_output);
}

#[test]
fn compute_in_place_refuses_live_and_graph_output_inputs() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    for (keep_input_output, keep_input_live) in [(true, false), (false, true)] {
        let mut executor = crate::session_build::build(
            inplace_chain_graph(keep_input_output, keep_input_live),
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let outputs = executor.run(&[("input", &values)]).unwrap();
        assert_eq!(executor.compute_in_place_alias_count, 0);
        if keep_input_output {
            assert_eq!(outputs[0].as_bytes(), values.as_bytes());
        }
    }
}

#[test]
fn compute_in_place_preserves_owned_initializers_across_runs() {
    use nxrt_ir::TensorData;
    // Empty initializers (0 bytes) and overridable initializers are uploaded
    // into owned EP buffers rather than borrowed read-only slices. An in-place
    // kernel such as `CumSum` must never consume or mutate those initializer
    // buffers on run 1, otherwise run 2 either fails with a missing buffer or
    // reads corrupted weights.
    let ep = auto_detect_cpu_ep().unwrap();
    let axis = Tensor::from_i64(&[], &[0]).unwrap();

    // Case 1: Empty [0] constant initializer + runtime axis, executed twice.
    {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let init = graph.create_named_value("empty_x", DataType::Float32, static_shape([0]));
        graph.set_initializer(
            init,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![0], Vec::new()).into()),
        );
        let ax = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        graph.add_input(ax);
        let out = graph.create_named_value("y", DataType::Float32, static_shape([0]));
        graph.insert_node(Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(init), Some(ax)],
            vec![out],
        ));
        graph.add_output(out);

        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            Arc::clone(&ep),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        for run in 0..2 {
            let outputs = executor
                .run(&[("axis", &axis)])
                .unwrap_or_else(|e| panic!("empty-initializer CumSum run {run} failed: {e}"));
            assert_eq!(outputs[0].shape, vec![0]);
            assert!(outputs[0].as_bytes().is_empty());
        }
        assert_eq!(executor.compute_in_place_alias_count, 0);
    }

    // Case 2: Non-empty [4] overridable initializer + runtime axis, executed
    // twice without caller override; the second run must see the original data.
    {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let init = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        graph.add_input(init);
        graph.set_initializer(
            init,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![4],
                    [1.0f32, 2.0, 3.0, 4.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        let ax = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        graph.add_input(ax);
        let out = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(init), Some(ax)],
            vec![out],
        ));
        graph.add_output(out);

        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let expected: Vec<u8> = [1.0f32, 3.0, 6.0, 10.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        for run in 0..2 {
            let outputs = executor
                .run(&[("axis", &axis)])
                .unwrap_or_else(|e| panic!("overridable-initializer CumSum run {run} failed: {e}"));
            assert_eq!(outputs[0].as_bytes(), expected.as_slice());
        }
        assert_eq!(executor.compute_in_place_alias_count, 0);
    }
}

#[test]
fn compute_in_place_validates_external_output_shape() {
    // A dead internal producer feeding an in-place op (`ScatterElements`) must
    // still run external output binding shape validation instead of bypassing
    // `ensure_output_backings` when the caller supplies a same-byte-count,
    // wrong-shape external binding (`[4]` for a `[2, 2]` graph output).
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let idx = graph.create_named_value("idx", DataType::Int64, static_shape([2, 1]));
    let upd = graph.create_named_value("upd", DataType::Float32, static_shape([2, 1]));
    graph.add_input(x);
    graph.add_input(idx);
    graph.add_input(upd);

    let mid = graph.create_named_value("mid", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(NodeId(0), "Tanh", vec![Some(x)], vec![mid]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(mid), Some(idx), Some(upd)],
        vec![out],
    ));
    graph.add_output(out);

    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let x_val = Tensor::from_f32(&[2, 2], &[0.1, 0.2, 0.3, 0.4]).unwrap();
    let idx_val = Tensor::from_i64(&[2, 1], &[0, 1]).unwrap();
    let upd_val = Tensor::from_f32(&[2, 1], &[9.0, 8.0]).unwrap();
    let mut ext_buf = vec![-1.0f32; 4];
    let ptr = ext_buf.as_mut_ptr().cast::<core::ffi::c_void>();
    let len_bytes = std::mem::size_of_val(ext_buf.as_slice());
    let mut binding = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::output(
            "out",
            DataType::Float32,
            vec![4],
            vec![4],
            ptr,
            len_bytes,
        ))
    }
    .unwrap();

    let err = exec
        .run_with_device_bindings(
            &[("x", &x_val), ("idx", &idx_val), ("upd", &upd_val)],
            std::slice::from_mut(&mut binding),
        )
        .unwrap_err();
    drop(binding);
    assert!(
        err.to_string().contains("shape") || err.to_string().contains("[2, 2]"),
        "expected external output shape mismatch error, got: {err}"
    );
    assert_eq!(
        ext_buf,
        vec![-1.0f32; 4],
        "rejected wrong-shape external output binding must not be written"
    );
}

#[test]
fn session_child_hook_retains_capture_diagnostic_policy() {
    let mut session = session_build::build_with_policy(
        inplace_capture_if_graph(),
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        false,
        true,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(session.log_growing_symbols);

    let inputs = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    for branch in [1, 0, 1] {
        let cond = Tensor::from_raw(DataType::Bool, vec![1], &[branch]).unwrap();
        let outputs = session.run(&[("x", &inputs), ("cond", &cond)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), vec![0.0, 0.0, 0.5, 2.0]);
    }

    let children = &session.subgraph_execs;
    assert_eq!(children.len(), 2);
    for child in children.values() {
        assert_eq!(child.stats().builds, 1);
        assert!(child.compiled[0].direct().log_growing_symbols);
    }
}

/// Regression (issue #85): a value captured by an `If`/`Loop`/`Scan` body must
/// never be aliased away by an earlier in-place op, even though the capture is
/// implicit (by name) and absent from every plan node's formal `inputs`. Asserts
/// the default (enabled) path succeeds, returns `Relu(x)`, and is byte-identical
/// to the fully out-of-place reference path.
#[test]
fn compute_in_place_preserves_control_flow_captures() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let cond = Tensor::from_raw(DataType::Bool, vec![1], &[1]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();

    let mut enabled = crate::session_build::build(
        inplace_capture_if_graph(),
        Arc::clone(&weights),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let enabled_output = enabled.run(&[("x", &values), ("cond", &cond)]).unwrap()[0]
        .as_bytes()
        .to_vec();

    let mut disabled = crate::session_build::build(
        inplace_capture_if_graph(),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    disabled.compute_in_place_enabled = false;
    let disabled_output = disabled.run(&[("x", &values), ("cond", &cond)]).unwrap()[0]
        .as_bytes()
        .to_vec();

    let expected = Tensor::from_f32(&[4], &[0.0, 0.0, 0.5, 2.0]).unwrap();
    assert_eq!(enabled_output, expected.as_bytes());
    assert_eq!(enabled_output, disabled_output);
}

#[test]
fn attention_reuses_expanded_padding_without_a_dense_mask_buffer() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 24);
    let q = graph.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 1]));
    let k = graph.create_named_value("k", DataType::Float32, static_shape([1, 1, 4, 1]));
    let v = graph.create_named_value("v", DataType::Float32, static_shape([1, 1, 4, 1]));
    let keep = graph.create_named_value("keep", DataType::Bool, static_shape([4]));
    for input in [q, k, v, keep] {
        graph.add_input(input);
    }
    let shape = int64_initializer(&mut graph, "shape", vec![4], &[1, 2, 3, 4]);
    let mask = graph.create_named_value("mask", DataType::Bool, static_shape([1, 2, 3, 4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 3, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(keep), Some(shape)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![y],
    ));
    graph.add_output(y);
    let mut exec = build_main_exec(graph);
    exec.set_release_dead_values(false);
    let q = Tensor::from_f32(&[1, 2, 3, 1], &[0.; 6]).unwrap();
    let k = Tensor::from_f32(&[1, 1, 4, 1], &[1.; 4]).unwrap();
    let v = Tensor::from_f32(&[1, 1, 4, 1], &[1., 3., 7., 9.]).unwrap();
    for (bytes, expected) in [([1, 0, 1, 0], 4.), ([0, 0, 0, 0], 0.), ([0, 0, 0, 1], 9.)] {
        let padding = Tensor::from_raw(DataType::Bool, vec![4], &bytes).unwrap();
        let out = exec
            .run(&[("q", &q), ("k", &k), ("v", &v), ("keep", &padding)])
            .unwrap();
        assert_eq!(out[0].to_vec_f32(), [expected; 6]);
        let view = &exec.views[&mask];
        assert_eq!(view.source, keep);
        assert_eq!(view.strides, [0, 0, 0, 1]);
        assert!(!exec.buffers.contains_key(&mask));
    }
}

#[test]
fn attention_converts_only_stored_padding_before_expand() {
    for select in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let q = graph.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 1]));
        let k = graph.create_named_value("k", DataType::Float32, static_shape([1, 1, 4, 1]));
        let v = graph.create_named_value("v", DataType::Float32, static_shape([1, 1, 4, 1]));
        let dtype = if select {
            DataType::Bool
        } else {
            DataType::Int64
        };
        let row = graph.create_named_value("row", dtype, static_shape([4]));
        for input in [q, k, v, row] {
            graph.add_input(input);
        }
        let shape = int64_initializer(&mut graph, "shape", vec![4], &[1, 2, 3, 4]);
        let expanded = graph.create_named_value("expanded", dtype, static_shape([1, 2, 3, 4]));
        let mask = graph.create_named_value("bias", DataType::Float32, static_shape([1, 2, 3, 4]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 3, 1]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(row), Some(shape)],
            vec![expanded],
        ));
        if select {
            let yes = graph.create_named_value("yes", DataType::Float32, static_shape([]));
            let no = graph.create_named_value("no", DataType::Float32, static_shape([]));
            graph.add_input(yes);
            graph.add_input(no);
            graph.insert_node(Node::new(
                NodeId(1),
                "Where",
                vec![Some(expanded), Some(yes), Some(no)],
                vec![mask],
            ));
        } else {
            let mut cast = Node::new(NodeId(1), "Cast", vec![Some(expanded)], vec![mask]);
            cast.attributes.insert(
                "to".into(),
                nxrt_ir::Attribute::Int(DataType::Float32 as i64),
            );
            graph.insert_node(cast);
        }
        graph.insert_node(Node::new(
            NodeId(2),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(mask)],
            vec![y],
        ));
        graph.add_output(y);
        let mut exec = build_main_exec(graph);
        exec.set_release_dead_values(false);
        let q = Tensor::from_f32(&[1, 2, 3, 1], &[0.; 6]).unwrap();
        let k = Tensor::from_f32(&[1, 1, 4, 1], &[1.; 4]).unwrap();
        let v = Tensor::from_f32(&[1, 1, 4, 1], &[1., 3., 7., 9.]).unwrap();
        let yes = Tensor::from_f32(&[], &[0.]).unwrap();
        let no = Tensor::from_f32(&[], &[-1000.]).unwrap();
        for (keep, expected) in [([1, 0, 1, 0], 4.), ([0, 0, 0, 1], 9.)] {
            let padding = if select {
                Tensor::from_raw(DataType::Bool, vec![4], &keep).unwrap()
            } else {
                Tensor::from_i64(&[4], &keep.map(|v| if v == 1 { 0 } else { -1000 })).unwrap()
            };
            let mut feeds = vec![("q", &q), ("k", &k), ("v", &v), ("row", &padding)];
            if select {
                feeds.extend([("yes", &yes), ("no", &no)]);
            }
            let out = exec.run(&feeds).unwrap();
            assert_eq!(out[0].to_vec_f32(), [expected; 6]);
            assert_eq!(exec.views[&mask].strides, [0, 0, 0, 1]);
            assert!(!exec.buffers.contains_key(&mask));
        }
    }
}

#[test]
fn compute_in_place_requires_the_last_full_streaming_view() {
    for (streaming, expose_root, sibling, expected) in [
        (true, false, false, 1),
        (false, false, false, 0),
        (true, true, false, 0),
        (true, false, true, 0),
    ] {
        let (mut graph, owned, shape, view) = reshaped_activation();
        if expose_root {
            graph.add_output(owned);
        }
        if sibling {
            let other = graph.create_named_value("other", DataType::Float32, static_shape([2, 2]));
            graph.insert_node(Node::new(
                NodeId(2),
                "Reshape",
                vec![Some(owned), Some(shape)],
                vec![other],
            ));
            graph.add_output(other);
        }
        let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
        graph.insert_node(Node::new(NodeId(3), "Tanh", vec![Some(view)], vec![out]));
        graph.add_output(out);
        let mut reference = build_main_exec(graph.clone());
        reference.compute_in_place_enabled = false;
        let mut exec = build_main_exec(graph);
        exec.set_release_dead_values(streaming);
        for step in 1..=3 {
            let x = Tensor::from_f32(&[4], &[-1.0, 0.25, 0.5, step as f32]).unwrap();
            let inputs = [("x", &x)];
            let want = reference.run(&inputs).unwrap();
            let got = exec.run(&inputs).unwrap();
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
            assert_eq!(
                exec.compute_in_place_alias_count,
                step * expected,
                "streaming={streaming} expose_root={expose_root} sibling={sibling}"
            );
            assert!(exec.streaming_view_refcounts.is_empty());
            assert!(exec.streaming_dead_view_roots.is_empty());
        }
    }
}

#[test]
fn compute_in_place_rejects_a_contiguous_prefix_of_a_streaming_root() {
    let (mut graph, _, _, view) = reshaped_activation();
    let start = int64_initializer(&mut graph, "start", vec![1], &[0]);
    let end = int64_initializer(&mut graph, "end", vec![1], &[1]);
    let prefix = graph.create_value(DataType::Float32, static_shape([1, 2]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(view), Some(start), Some(end)],
        vec![prefix],
    ));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1, 2]));
    graph.insert_node(Node::new(NodeId(3), "Tanh", vec![Some(prefix)], vec![out]));
    graph.add_output(out);
    let mut exec = build_main_exec(graph);
    exec.set_release_dead_values(true);
    let x = Tensor::from_f32(&[4], &[-1.0, 0.0, 1.0, 2.0]).unwrap();
    assert_eq!(exec.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.0, 0.0]);
    assert_eq!(exec.compute_in_place_alias_count, 0);
}
