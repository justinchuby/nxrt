use super::*;

/// B1: A model-provided value whose name happens to start with
/// `__absent_output_` must NOT be treated as absent — only `None` slots
/// are exempt.
#[test]
fn forgeable_name_not_treated_as_absent() {
    use nxrt_ir::{Graph, Node, NodeId};
    let mut g = Graph::new();
    // Create a value with the old sentinel name prefix — simulates a
    // model that contains such a name (untrusted input).
    let forgery = g.create_named_value("__absent_output_0_1", DataType::Undefined, vec![]);
    let input = g.create_named_value("x", DataType::Float32, vec![]);
    g.add_input(input);

    let node = Node::new(NodeId(0), "Add", vec![Some(input)], vec![forgery]);
    let _nid = g.insert_node(node);
    let node = g.nodes().iter().next().unwrap().1;

    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: &[DataType::Float32],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];

    assert!(
        !super::super::node_passes_dtype_filter(node, &g, &entries),
        "a present value named '__absent_output_*' must not bypass the dtype filter"
    );

    let absent = Node::new_with_output_slots(NodeId(0), "Add", vec![Some(input)], vec![None]);
    assert!(
        super::super::node_passes_dtype_filter(&absent, &g, &entries),
        "a missing output slot has no unresolved value dtype"
    );
}

/// B2: Symbolic (dynamic) dimensions must preserve rank in shape inference.
/// A shape [None, None, Some(768)] has rank 3, and for_node must not
/// collapse it to rank 1.
#[test]
fn symbolic_dims_preserve_rank() {
    use nxrt_ir::{Node, NodeId};
    // Add with one input having symbolic dims [batch, seq, 768].
    let node = Node::new(NodeId(0), "Add", vec![None, None], vec![]);
    let shapes: Vec<Vec<Option<usize>>> = vec![
        vec![None, None, Some(768)], // rank 3 with symbolic batch, seq
        vec![Some(1), Some(1), Some(768)],
    ];
    let si = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
    // ElementwiseBroadcast — the op should not be declined just
    // because inputs have symbolic dims.
    assert!(
        matches!(si, crate::compute::ShapeInference::ElementwiseBroadcast),
        "Add with symbolic dims must not be Declined; got {si:?}"
    );
}

/// B2: Conv with all-symbolic spatial dims declines (fail-closed)
/// rather than producing a wrong answer from truncated rank.
#[test]
fn conv_declines_with_symbolic_spatial_dims() {
    use nxrt_ir::{Node, NodeId};
    let node = Node::new(NodeId(0), "Conv", vec![None, None], vec![]);
    // input[0] = [1, 3, None, None] (rank 4, but spatial dims unknown)
    // input[1] = [16, 3, None, None] (weight with unknown kernel)
    let shapes: Vec<Vec<Option<usize>>> = vec![
        vec![Some(1), Some(3), None, None],
        vec![Some(16), Some(3), None, None],
    ];
    let si = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
    // Conv should decline because kernel dims are unknown and no
    // kernel_shape attribute is provided.
    assert!(
        matches!(si, crate::compute::ShapeInference::Declined { .. }),
        "Conv with unknown spatial dims and no kernel_shape attr must Decline; got {si:?}"
    );
}

/// B2 (claim-time routability gate): a node whose inputs are all either
/// graph inputs or produced by another node is routable by the fused
/// compile path and must be admitted.
#[test]
fn routable_when_inputs_are_graph_input_or_produced() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
    let mut g = Graph::new();
    let x = g.create_named_value("x", DataType::Float32, Shape::default());
    g.add_input(x);
    // producer: p_out = Identity(x)
    let p_out = g.create_named_value("p_out", DataType::Float32, Shape::default());
    g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![p_out]));
    // consumer: y = Add(x, p_out) — both inputs routable
    let y = g.create_named_value("y", DataType::Float32, Shape::default());
    g.add_output(y);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(p_out)],
        vec![y],
    ));

    let cache = GraphViewCache::build(&g).unwrap();
    let view = GraphView::new(&g, &cache);
    let add = view
        .nodes()
        .find(|&n| view.node(n).op_type == "Add")
        .expect("Add node present");
    assert!(
        super::super::node_inputs_all_routable(&view, add),
        "a node consuming only a graph input and a produced value is routable"
    );
}

/// Constant-input flags must come from ORT's initializer list, not from
/// the producer/`is_graph_input` shape of the graph.
///
/// This is the exact shape ORT hands a fused node's subgraph over in:
/// the weight has no producer *and* is listed as a graph input of the
/// subgraph, because it is an input of the fused node. Deriving the flag
/// the way `node_inputs_all_routable` derives routability marks every
/// weight non-constant, which costs `MatMulNBits` its prepack — and, since
/// its MLAS SQNBit path is gated on the same flag, its fast kernel too.
#[test]
fn constant_initializers_are_flagged_even_when_the_subgraph_calls_them_inputs() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
    let mut g = Graph::new();
    let a = g.create_named_value("a", DataType::Float32, Shape::default());
    let w = g.create_named_value("w", DataType::Uint8, Shape::default());
    let scales = g.create_named_value("scales", DataType::Float32, Shape::default());
    let y = g.create_named_value("y", DataType::Float32, Shape::default());
    // Every input of the fused node is a graph input of the subgraph ORT
    // hands over, weights included.
    g.add_input(a);
    g.add_input(w);
    g.add_input(scales);
    g.add_output(y);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(w), Some(scales), None],
        vec![y],
    ));

    let cache = GraphViewCache::build(&g).unwrap();
    let view = GraphView::new(&g, &cache);
    let node = view.nodes().next().expect("one node");
    let constant_initializers: std::collections::HashSet<String> =
        ["w".to_owned(), "scales".to_owned()].into_iter().collect();

    assert_eq!(
        super::super::constant_input_flags(
            view.graph(),
            view.node(node).inputs(),
            &constant_initializers
        ),
        vec![false, true, true, false],
        "weights are constant, the activation is not, and an absent optional \
             input is not"
    );
}

/// With no initializers, nothing is constant — including values that have
/// no producer. A subgraph whose weights ORT kept outside it must not have
/// its activations cached as if they were weights.
#[test]
fn nothing_is_constant_without_an_initializer_list() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
    let mut g = Graph::new();
    let a = g.create_named_value("a", DataType::Float32, Shape::default());
    let b = g.create_named_value("b", DataType::Float32, Shape::default());
    let y = g.create_named_value("y", DataType::Float32, Shape::default());
    g.add_input(a);
    g.add_output(y);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));

    let cache = GraphViewCache::build(&g).unwrap();
    let view = GraphView::new(&g, &cache);
    let node = view.nodes().next().expect("one node");
    assert_eq!(
        super::super::constant_input_flags(
            view.graph(),
            view.node(node).inputs(),
            &std::collections::HashSet::new()
        ),
        vec![false, false],
        "a producerless value is only constant when ORT says it is an initializer"
    );
}

/// B2 (claim-time routability gate): a node consuming a weight initializer
/// (a value with no producer that is not a graph input) is NOT routable by
/// the fused compile path and must be declined at claim time so ORT
/// partitions around it — this is what keeps session creation from failing
/// at Compile time on real decoders.
#[test]
fn not_routable_when_input_is_initializer() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
    let mut g = Graph::new();
    let x = g.create_named_value("x", DataType::Float32, Shape::default());
    g.add_input(x);
    // w is a weight: created, but neither a graph input nor produced by any
    // node — exactly how the plugin's graph reader represents initializers.
    let w = g.create_named_value("w", DataType::Float32, Shape::default());
    let y = g.create_named_value("y", DataType::Float32, Shape::default());
    g.add_output(y);
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));

    let cache = GraphViewCache::build(&g).unwrap();
    let view = GraphView::new(&g, &cache);
    let add = view
        .nodes()
        .find(|&n| view.node(n).op_type == "Add")
        .expect("Add node present");
    assert!(
        !super::super::node_inputs_all_routable(&view, add),
        "a node consuming a weight initializer must be declined at claim time"
    );
}

#[test]
fn single_kernel_binding_preserves_boundary_order_unused_and_repeated_inputs() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
    let mut graph = Graph::new();
    let unused = graph.create_value(DataType::Float32, vec![]);
    let a = graph.create_value(DataType::Float32, vec![]);
    let b = graph.create_value(DataType::Float32, vec![]);
    for value in [unused, b, a] {
        graph.add_input(value);
    }
    let y = graph.create_value(DataType::Float32, vec![]);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Test",
        vec![Some(a), None, Some(b), Some(a)],
        vec![y],
    ));
    let cache = GraphViewCache::build(&graph).unwrap();
    let routing = super::super::build_subgraph_routing(
        &GraphView::new(&graph, &cache),
        &graph,
        &std::collections::HashMap::new(),
    )
    .unwrap();
    assert_eq!(
        routing.single_kernel_input_slots(),
        Some(vec![Some(2), None, Some(1), Some(2)])
    );
}

#[test]
fn generated_weight_operands_use_compile_owned_routing() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, static_shape};
    let mut graph = Graph::new();
    let x = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let weight = graph.create_value(DataType::Float32, static_shape([2]));
    let y = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![y],
    ));
    let cache = GraphViewCache::build(&graph).unwrap();
    let weights = std::collections::HashMap::from([(weight, 0)]);
    let routing =
        super::super::build_subgraph_routing(&GraphView::new(&graph, &cache), &graph, &weights)
            .unwrap();
    assert!(matches!(
        routing.input_sources[0][1],
        crate::compute::NodeInputSource::Weight(0)
    ));
    assert!(routing.single_kernel_input_slots().is_none());
    assert!(
        super::super::build_subgraph_routing(
            &GraphView::new(&graph, &cache),
            &graph,
            &std::collections::HashMap::new()
        )
        .is_none()
    );
}

#[test]
fn single_kernel_reordered_outputs_require_boundary_routing() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
    let mut graph = Graph::new();
    let x = graph.create_value(DataType::Float32, vec![]);
    graph.add_input(x);
    let a = graph.create_value(DataType::Float32, vec![]);
    let b = graph.create_value(DataType::Float32, vec![]);
    graph.add_output(b);
    graph.add_output(a);
    graph.insert_node(Node::new(NodeId(0), "Test", vec![Some(x)], vec![a, b]));
    let cache = GraphViewCache::build(&graph).unwrap();
    let routing = super::super::build_subgraph_routing(
        &GraphView::new(&graph, &cache),
        &graph,
        &std::collections::HashMap::new(),
    )
    .unwrap();
    assert!(routing.single_kernel_input_slots().is_none());
    assert!(matches!(
        routing.output_sinks[0][0],
        crate::compute::NodeOutputSink::Ort(1)
    ));
    assert!(matches!(
        routing.output_sinks[0][1],
        crate::compute::NodeOutputSink::Ort(0)
    ));
}

#[test]
fn internally_reused_subgraph_output_routes_from_ort_storage() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
    let mut graph = Graph::new();
    let x = graph.create_value(DataType::Float32, vec![]);
    graph.add_input(x);
    let exposed = graph.create_value(DataType::Float32, vec![]);
    graph.add_output(exposed);
    let y = graph.create_value(DataType::Float32, vec![]);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(x)],
        vec![exposed],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(exposed), Some(x)],
        vec![y],
    ));
    let cache = GraphViewCache::build(&graph).unwrap();
    let routing = super::super::build_subgraph_routing(
        &GraphView::new(&graph, &cache),
        &graph,
        &std::collections::HashMap::new(),
    )
    .unwrap();
    assert_eq!(routing.num_intermediate_buffers, 0);
    assert!(matches!(
        routing.input_sources[1][0],
        crate::compute::NodeInputSource::OrtOutput(0)
    ));
    assert!(matches!(
        routing.output_sinks[0][0],
        crate::compute::NodeOutputSink::Ort(0)
    ));
}

/// Partial-GPU-claim gate: the flag is OFF unless explicitly set to a truthy
/// value, so a GPU EP does not form an interspersed CPU/GPU partition (which
/// currently hangs, #982) by default.
#[test]
fn partial_gpu_claim_flag_parsing() {
    // Off for unset / empty / explicit falsy / unrecognized values.
    assert!(!super::super::parse_bool_flag(None), "unset must be off");
    assert!(
        !super::super::parse_bool_flag(Some("")),
        "empty must be off"
    );
    assert!(!super::super::parse_bool_flag(Some("0")), "0 must be off");
    assert!(
        !super::super::parse_bool_flag(Some("false")),
        "false must be off"
    );
    assert!(
        !super::super::parse_bool_flag(Some("maybe")),
        "unrecognized must be off"
    );
    // On for the accepted truthy spellings, case/space-insensitive.
    assert!(super::super::parse_bool_flag(Some("1")));
    assert!(super::super::parse_bool_flag(Some("true")));
    assert!(super::super::parse_bool_flag(Some("  On ")));
    assert!(super::super::parse_bool_flag(Some("YES")));
}
