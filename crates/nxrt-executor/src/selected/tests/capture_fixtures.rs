use super::*;

pub(super) fn inplace_chain_graph(keep_input_output: bool, keep_input_live: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    let first = graph.create_named_value("first", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Tanh", vec![Some(input)], vec![first]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    if keep_input_live {
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(input), Some(first)],
            vec![output],
        ));
    } else {
        graph.insert_node(Node::new(
            NodeId(1),
            "Tanh",
            vec![Some(first)],
            vec![output],
        ));
    }
    if keep_input_output {
        graph.add_output(input);
        graph.add_output(first);
    }
    graph.add_output(output);
    graph
}

/// An `If` branch body of `branch_out = Identity(h)`, capturing the outer value
/// `h` by name (a producer-less named value bound from the enclosing scope).
pub(super) fn identity_capture_body() -> Graph {
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let captured = body.create_named_value("h", DataType::Float32, static_shape([4]));
    let out = body.create_named_value("branch_out", DataType::Float32, static_shape([4]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(captured)],
        vec![out],
    ));
    body.add_output(out);
    body
}

/// `h = Relu(x); t = Tanh(h); y = If(cond){ Identity(h) }`. The intermediate `h`
/// has exactly one *formal* consumer (the in-place-eligible `Tanh`, whose output
/// `t` is dead), but both `If` branches capture `h` by name afterwards. Liveness
/// that ignores control-flow captures would mark `h` dead at `Tanh` and alias its
/// buffer away, so the later capture would read freed memory.
pub(super) fn inplace_capture_if_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([1]));
    graph.add_input(cond);
    let h = graph.create_named_value("h", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![h]));
    let t = graph.create_named_value("t", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(1), "Tanh", vec![Some(h)], vec![t]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(2), "If", vec![Some(cond)], vec![y]));
    graph.set_subgraph(NodeId(2), "then_branch", identity_capture_body());
    graph.set_subgraph(NodeId(2), "else_branch", identity_capture_body());
    graph.add_output(y);
    graph
}

/// A multi-layer, decode-shaped graph over a length-4 activation vector,
/// mixing the two hazards a real transformer decode step combines and that a
/// single-op unit graph cannot exercise together:
///
///   * **residual reuse** — each layer computes `n = Tanh(prev)` then
///     `r = Add(prev, n)`, so `prev` is read *twice* and stays live across the
///     activation; and
///   * **a long-lived carry** (`k = Relu(x)`, a stand-in for a KV/cache value)
///     that is produced first and consumed only at the very end, staying live
///     across every intervening layer.
///
/// A pure activation chain (`t = Tanh(a); u = Tanh(t); ...`) is layered on the
/// tail so compute-in-place *does* fire (each link's input is genuinely dead),
/// while the residual and carry values above must be recognised as still-live
/// and left un-aliased. If liveness ever mis-marks a residual input or the carry
/// as dead and aliases its buffer away — the regression class issue #85 guards —
/// the enabled path reads clobbered memory and diverges from the out-of-place
/// reference, so the byte-identical assertion below fails.
pub(super) fn decode_shaped_residual_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);

    // Long-lived carry produced first, consumed last (KV/cache stand-in).
    let k = graph.create_named_value("k", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![k]));

    // Three residual layers: `prev` feeds both the activation and the add, so it
    // must stay live across `Tanh` — a naive "dead at its next single use"
    // liveness would wrongly alias it away.
    let mut prev = x;
    let mut nid = 1u32;
    for layer in 0..3 {
        let n = graph.create_named_value(format!("n{layer}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(nid), "Tanh", vec![Some(prev)], vec![n]));
        nid += 1;
        let r = graph.create_named_value(format!("r{layer}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(nid),
            "Add",
            vec![Some(prev), Some(n)],
            vec![r],
        ));
        nid += 1;
        prev = r;
    }

    // Merge the carry back in — this is `k`'s only (and therefore last) use.
    let merged = graph.create_named_value("merged", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(nid),
        "Add",
        vec![Some(prev), Some(k)],
        vec![merged],
    ));
    nid += 1;

    // Pure activation tail: each link's input is genuinely dead, so
    // compute-in-place is *expected* to fire here (proving the optimization is
    // active in this graph, not silently disabled).
    let mut cur = merged;
    for tail in 0..3 {
        let out =
            graph.create_named_value(format!("tail{tail}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(nid), "Tanh", vec![Some(cur)], vec![out]));
        nid += 1;
        cur = out;
    }
    graph.add_output(cur);
    graph
}

pub(super) fn reshaped_activation() -> (Graph, ValueId, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);

    let owned = graph.create_named_value("owned", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![owned]));

    let shape = int64_initializer(&mut graph, "shape", vec![2], &[2, 2]);
    let view = graph.create_named_value("view", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(owned), Some(shape)],
        vec![view],
    ));

    (graph, owned, shape, view)
}

pub(super) fn view_shaped_activation_graph() -> Graph {
    let (mut graph, owned, shape, view) = reshaped_activation();
    let live_use = graph.create_named_value("live_use", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Tanh",
        vec![Some(owned)],
        vec![live_use],
    ));

    let live_use_2d =
        graph.create_named_value("live_use_2d", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(live_use), Some(shape)],
        vec![live_use_2d],
    ));

    let merged = graph.create_named_value("merged", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(4),
        "Add",
        vec![Some(view), Some(live_use_2d)],
        vec![merged],
    ));
    graph.add_output(merged);
    graph
}

pub(super) struct CaptureDecliningKernel;

impl Kernel for CaptureDecliningKernel {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "requires M==1 decode GEMV without group_indices; got a prefill signature",
        )
    }
}

// Mirrors the bypass kernels Harry flagged (`UnaryMathKernel`, `NotKernel`,
// `BitwiseNotKernel`): returns `CaptureSupport::Supported` unconditionally and
// deliberately does NOT override `configure_shape_facts`, so the kernel
// alone would happily admit a classifier-disqualified growing node into capture.
pub(super) struct UnconditionalCaptureKernel;

impl Kernel for UnconditionalCaptureKernel {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::Supported
    }
}

#[cfg(test)]
pub(super) fn capture_admission_graph(nodes: usize, first_is_if: bool, first_grows: bool) -> Graph {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    for index in 0..nodes {
        let is_if = index == 0 && first_is_if;
        let dims = if index == 0 && first_grows {
            vec![Dim::Symbolic(graph.intern_symbol("growing_extent"))]
        } else {
            static_shape([1])
        };
        let input = graph.create_named_value(
            format!("input_{index}"),
            if is_if {
                DataType::Bool
            } else {
                DataType::Float32
            },
            if is_if {
                static_shape([])
            } else {
                dims.clone()
            },
        );
        let output =
            graph.create_named_value(format!("output_{index}"), DataType::Float32, dims.clone());
        graph.add_input(input);
        graph.add_output(output);
        let node = graph.insert_node(Node::new(
            NodeId(0),
            if is_if { "If" } else { "Identity" },
            vec![Some(input)],
            vec![output],
        ));
        if is_if {
            let captured = graph.create_named_value("branch_input", DataType::Float32, dims);
            graph.add_input(captured);
            for name in ["then_branch", "else_branch"] {
                let mut body = Graph::new();
                let dims = if first_grows {
                    vec![Dim::Symbolic(body.intern_symbol("growing_extent"))]
                } else {
                    static_shape([1])
                };
                let captured =
                    body.create_named_value("branch_input", DataType::Float32, dims.clone());
                let result = body.create_value(DataType::Float32, dims);
                body.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(captured)],
                    vec![result],
                ));
                body.add_output(result);
                graph.set_subgraph(node, name, body);
            }
        }
    }
    graph
}

#[cfg(test)]
pub(super) fn build_capture_admission_fixture(
    first_is_if: bool,
    first_grows: bool,
) -> (Executor, Vec<KernelKey>, FastMap<ValueId, Vec<usize>>) {
    let graph = capture_admission_graph(2, first_is_if, first_grows);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().expect("CPU EP"),
        None,
        None,
        &Default::default(),
    )
    .expect("representative static graph");
    let mut resolved = executor
        .value_shapes
        .iter()
        .filter_map(|(&value, shape)| {
            shape
                .as_ref()
                .and_then(|shape| as_static_shape(shape))
                .map(|shape| (value, shape))
        })
        .collect::<FastMap<_, _>>();
    if first_grows {
        let output = executor.plan[0].outputs[0];
        let [Dim::Symbolic(growing)] = executor.graph.value(output).shape() else {
            panic!("first capture candidate must retain a growing output axis");
        };
        executor.capture_growing_symbols.insert(*growing);
        for (&value, shape) in &executor.value_shapes {
            if let Some(shape) = shape {
                resolved
                    .entry(value)
                    .or_insert_with(|| vec![1; shape.len()]);
            }
        }
    }
    let keys = executor
        .plan
        .iter()
        .enumerate()
        .map(|(pi, plan)| {
            KernelKey::new(
                plan.node_id.0,
                plan.inputs
                    .iter()
                    .map(|input| {
                        input
                            .map(|value| resolved[&value].clone())
                            .unwrap_or_default()
                    })
                    .collect(),
                executor.kernel_shape_facts[pi],
            )
        })
        .collect::<Vec<_>>();
    (executor, keys, resolved)
}
