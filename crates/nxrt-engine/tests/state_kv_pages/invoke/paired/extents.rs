use super::*;
use nxrt_ir::state::{KvBinding, KvRowRegion, recognize_kv};
use nxrt_ir::{Attribute::Int, TensorData, ValueId, WeightRef};

#[derive(Clone, Copy, Debug)]
enum Form {
    Slice,
    Vector,
    Scalar,
    Unsqueezed,
    Squeezed,
}

fn constant(g: &mut Graph, name: &str, value: i64, scalar: bool) -> ValueId {
    let dims = if scalar { vec![] } else { vec![1] };
    let id = g.create_named_value(name, DataType::Int64, static_shape(dims.clone()));
    g.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            dims,
            value.to_le_bytes().to_vec(),
        ))),
    );
    id
}

fn reader(form: Form) -> Graph {
    build_reader(form, true)
}

fn build_reader(form: Form, expand: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, y] = ["q", "y"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 2])));
    let [k, v] = ["k", "v"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 3, 2])));
    g.set_inputs(vec![q, k, v]);
    let mut len = g.create_named_value("len", DataType::Int64, static_shape([1]));
    let [batch, lengths] = ["batch", "lengths"]
        .map(|name| g.create_named_value(name, DataType::Int64, static_shape([1])));
    if matches!(form, Form::Vector | Form::Scalar | Form::Unsqueezed) {
        let shape = g.create_named_value("shape", DataType::Int64, static_shape([4]));
        g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(k)], vec![shape]));
        for (name, axis, out) in [("seq", -2i64, len), ("outer", 0, batch)] {
            if !expand && out == batch {
                continue;
            }
            let wrap = matches!(form, Form::Unsqueezed);
            let scalar = wrap || (out == len && matches!(form, Form::Scalar));
            let i = constant(&mut g, name, axis, scalar);
            let data = if wrap {
                g.create_named_value(format!("{name}_scalar"), DataType::Int64, static_shape([]))
            } else {
                if scalar {
                    g.value_mut(out).set_shape(static_shape([]));
                }
                out
            };
            let mut n = Node::new(NodeId(0), "Gather", vec![Some(shape), Some(i)], vec![data]);
            n.attributes.insert("axis".into(), Int(-1));
            g.insert_node(n);
            if wrap {
                let axes = constant(
                    &mut g,
                    &format!("{name}_axes"),
                    if out == len { -1 } else { 0 },
                    false,
                );
                g.insert_node(Node::new(
                    NodeId(0),
                    "Unsqueeze",
                    vec![Some(data), Some(axes)],
                    vec![out],
                ));
            }
        }
    } else {
        for (end, out) in [(-1, len), (-3, batch)] {
            if !expand && out == batch {
                continue;
            }
            let mut n = Node::new(NodeId(0), "Shape", vec![Some(k)], vec![out]);
            if out == len {
                n.attributes.insert("start".into(), Int(-2));
            }
            n.attributes.insert("end".into(), Int(end));
            g.insert_node(n);
        }
    }
    if matches!(form, Form::Squeezed) {
        let axes = constant(&mut g, "axes", -1, false);
        let scalar = g.create_named_value("scalar", DataType::Int64, static_shape([]));
        g.insert_node(Node::new(
            NodeId(0),
            "Squeeze",
            vec![Some(len), Some(axes)],
            vec![scalar],
        ));
        len = scalar;
    }
    let lengths = if expand {
        g.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(len), Some(batch)],
            vec![lengths],
        ));
        lengths
    } else {
        len
    };
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, None, None, Some(lengths)],
        vec![y],
    );
    n.attributes.insert("is_causal".into(), Int(1));
    g.insert_node(n);
    g.add_output(y);
    g
}

fn binding(g: &Graph) -> KvBinding {
    KvBinding {
        past: [g.inputs()[1], g.inputs()[2]],
        present: None,
        capacity: 8.try_into().unwrap(),
    }
}

fn check_pages(g: Graph, mask: Option<&Tensor>, expected: [f32; 2]) -> anyhow::Result<()> {
    let b = binding(&g);
    let outputs = g
        .outputs()
        .iter()
        .map(|&id| g.value(id).name.clone().unwrap())
        .collect::<Vec<_>>();
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(b.capacity, counts.observe(pool(8)?));
    let mut session = open(
        g,
        TensorKvBinding {
            input: "memory",
            past: b.past,
            present: None,
            owner,
        },
    )?;
    assert!(session.row_provider().is_some());
    let history = session.initial(
        "memory",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
            Tensor::from_f32(&[1, 1, 3, 2], &[2., 1., 4., 1., 12., 1.])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let before = counts.calls();
    let mut inputs = vec![("q", &q)];
    if let Some(mask) = mask {
        inputs.push(("mask", mask));
    }
    let out = session.invoke(&inputs, &[("memory", &history)])?;
    for name in outputs {
        assert_eq!(out.tensor(&name)?.to_vec_f32(), expected);
    }
    assert_eq!(counts.calls(), before);
    assert!(!session.has_tensor_projection());
    Ok(())
}

#[test]
fn equivalent_full_lengths_keep_end_alignment_on_pages() -> anyhow::Result<()> {
    for form in [
        Form::Vector,
        Form::Slice,
        Form::Scalar,
        Form::Unsqueezed,
        Form::Squeezed,
    ] {
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&reader(form)))?;
        let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let b = binding(&g);
        assert!(KvRowRegion::probe(&g, b).is_some(), "{form:?}");
        // Top-left causal alignment would return just [2, 1].
        check_pages(g, None, [6., 1.])?;
    }
    Ok(())
}

#[test]
fn reject_unproven_lengths_and_preserve_observable_extents() {
    let g = reader(Form::Vector);
    let b = binding(&g);
    let gather = g
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "Gather")
        .unwrap()
        .0;
    let index = g.node(gather).inputs()[1].unwrap();
    let shape = g.node(gather).inputs()[0].unwrap();
    let mut foreign = g.clone();
    // A matching shape on another history cannot prove this reader's length.
    let unrelated =
        foreign.create_named_value("other", DataType::Float32, static_shape([1, 1, 3, 2]));
    foreign.add_input(unrelated);
    foreign.replace_input(g.value(shape).producer().unwrap(), 0, Some(unrelated));
    assert!(recognize_kv(&foreign, &[b]).is_none());
    let mut variable = g.clone();
    variable.add_input(index);
    assert!(recognize_kv(&variable, &[b]).is_none());
    for i in [1i64, -5, i64::MAX] {
        let mut bad = g.clone();
        bad.set_initializer(
            index,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                i.to_le_bytes().to_vec(),
            ))),
        );
        assert!(recognize_kv(&bad, &[b]).is_none());
    }
    let mut scalar = g.clone();
    scalar.value_mut(index).set_shape(static_shape([]));
    assert!(recognize_kv(&scalar, &[b]).is_none());
    let mut wrong_width = g.clone();
    wrong_width.value_mut(shape).set_shape(static_shape([3]));
    assert!(recognize_kv(&wrong_width, &[b]).is_none());
    let mut public = g;
    public.add_output(shape);
    assert!(recognize_kv(&public, &[b]).is_some());
    assert!(KvRowRegion::probe(&public, b).is_none());
}

fn masked(form: Form) -> Graph {
    let mut g = reader(form);
    let attention = g.value(g.outputs()[0]).producer().unwrap();
    let lengths = g.node(attention).inputs()[6].unwrap();
    let len = g.node(g.value(lengths).producer().unwrap()).inputs()[0].unwrap();
    let mask = g.create_named_value("mask", DataType::Bool, static_shape([3]));
    g.add_input(mask);
    let leading = g.create_named_value("leading", DataType::Int64, static_shape([3]));
    let mut n = Node::new(NodeId(0), "Shape", vec![Some(g.inputs()[0])], vec![leading]);
    n.attributes.insert("end".into(), Int(-1));
    g.insert_node(n);
    let grid = g.create_named_value("grid", DataType::Int64, static_shape([4]));
    let mut n = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(leading), Some(len)],
        vec![grid],
    );
    n.attributes.insert("axis".into(), Int(0));
    g.insert_node(n);
    let expanded = g.create_named_value("expanded", DataType::Bool, static_shape([1, 1, 1, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(mask), Some(grid)],
        vec![expanded],
    ));
    g.replace_input(attention, 3, Some(expanded));
    // A private Shape has an operator-defined width even without value_info.
    g.value_mut(leading).clear_shape();
    g
}

#[test]
fn one_live_extent_drives_both_lengths_and_mask() -> anyhow::Result<()> {
    let mask = Tensor::from_raw(DataType::Bool, vec![3], &[0, 0, 1])?;
    for form in [Form::Vector, Form::Unsqueezed] {
        check_pages(masked(form), Some(&mask), [12., 1.])?;
    }
    Ok(())
}

#[test]
fn full_lengths_and_mask_share_the_bound_value_extent() -> anyhow::Result<()> {
    let mask = Tensor::from_raw(DataType::Bool, vec![3], &[0, 0, 1])?;
    for batch_source in 0..3 {
        let mut graph = masked(Form::Slice);
        let attention = graph.value(graph.outputs()[0]).producer().unwrap();
        let lengths = graph.node(attention).inputs()[6].unwrap();
        let expand = graph.value(lengths).producer().unwrap();
        let len = graph.node(expand).inputs()[0].unwrap();
        let batch = graph.node(expand).inputs()[1].unwrap();
        let length_source = graph.value(len).producer().unwrap();
        graph.replace_input(length_source, 0, Some(graph.inputs()[2]));
        graph.replace_input(
            graph.value(batch).producer().unwrap(),
            0,
            Some(graph.inputs()[batch_source]),
        );
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
        let reloaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        check_pages(reloaded, Some(&mask), [12., 1.])?;
        // The query supplies B but cannot supply L.
        graph.replace_input(length_source, 0, Some(graph.inputs()[0]));
        assert!(recognize_kv(&graph, &[binding(&graph)]).is_none());
    }
    Ok(())
}

#[test]
fn value_length_matches_query_batch_with_distinct_widths() -> anyhow::Result<()> {
    let mut g = reader(Form::Slice);
    let (q, k, v, y) = (g.inputs()[0], g.inputs()[1], g.inputs()[2], g.outputs()[0]);
    let attention = g.value(y).producer().unwrap();
    let lengths = g.node(attention).inputs()[6].unwrap();
    let expand = g.value(lengths).producer().unwrap();
    let len = g.node(expand).inputs()[0].unwrap();
    let batch = g.node(expand).inputs()[1].unwrap();
    g.replace_input(g.value(len).producer().unwrap(), 0, Some(v));
    g.replace_input(g.value(batch).producer().unwrap(), 0, Some(q));
    let lanes = Dim::Symbolic(g.intern_symbol("B"));
    for (id, dims) in [
        (q, [1, 2, 1, 2]),
        (k, [1, 1, 3, 2]),
        (v, [1, 1, 3, 1]),
        (y, [1, 2, 1, 1]),
    ] {
        let mut shape = static_shape(dims);
        shape[0] = lanes;
        g.value_mut(id).set_shape(shape);
    }
    g.value_mut(lengths).set_shape(vec![lanes]);
    // Expose the original helper to exercise the tensor path and check B
    // on each invocation. Hq, D and Dv do not determine the frontier.
    g.add_output(lengths);
    let b = binding(&g);
    let mut session = open(
        g,
        TensorKvBinding {
            input: "memory",
            past: b.past,
            present: None,
            owner: KvOwner::dense(b.capacity),
        },
    )?;
    for n in [1, 2] {
        let history = session.initial(
            "memory",
            [
                Tensor::zeros(DataType::Float32, vec![n, 1, 3, 2])?,
                Tensor::from_f32(&[n, 1, 3, 1], &[2., 4., 12., 1., 2., 6.][..3 * n])?,
            ],
        )?;
        let query = Tensor::zeros(DataType::Float32, vec![n, 2, 1, 2])?;
        let out = session.invoke(&[("q", &query)], &[("memory", &history)])?;
        assert_eq!(out.tensor("lengths")?.to_vec_i64(), vec![3; n]);
        assert_eq!(out.tensor("y")?.to_vec_f32(), [6., 6., 3., 3.][..2 * n]);
        let wrong = Tensor::zeros(DataType::Float32, vec![3 - n, 2, 1, 2])?;
        assert!(
            session
                .invoke(&[("q", &wrong)], &[("memory", &history)])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn unexpanded_length_requires_a_single_lane_and_a_vector() -> anyhow::Result<()> {
    for form in [Form::Slice, Form::Vector, Form::Scalar, Form::Unsqueezed] {
        let mut g = build_reader(form, false);
        if matches!(form, Form::Scalar) {
            assert!(recognize_kv(&g, &[binding(&g)]).is_none());
            continue;
        }
        check_pages(g.clone(), None, [6., 1.])?;
        let batch = Dim::Symbolic(g.intern_symbol("B"));
        for id in [g.inputs()[0], g.inputs()[1], g.inputs()[2], g.outputs()[0]] {
            let mut shape = g.value(id).tensor_shape().unwrap().clone();
            shape[0] = batch;
            g.value_mut(id).set_shape(shape);
        }
        assert!(recognize_kv(&g, &[binding(&g)]).is_none());
    }
    Ok(())
}

#[test]
fn observable_length_survives_tensor_execution() -> anyhow::Result<()> {
    let mut graph = reader(Form::Unsqueezed);
    let attention = graph.value(graph.outputs()[0]).producer().unwrap();
    let lengths = graph.node(attention).inputs()[6].unwrap();
    graph.add_output(lengths);
    let b = binding(&graph);
    let mut reader = open(
        graph,
        TensorKvBinding {
            input: "memory",
            past: b.past,
            present: None,
            owner: KvOwner::with_store(b.capacity, Arc::new(pool(8)?)),
        },
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
    let v = Tensor::from_f32(&[1, 1, 3, 2], &[2., 1., 4., 1., 12., 1.])?;
    let history = reader.initial("memory", [k, v])?;
    let out = reader.invoke(&[("q", &q)], &[("memory", &history)])?;
    assert_eq!(out.tensor("lengths")?.to_vec_i64(), [3]);
    assert_eq!(out.tensor("y")?.to_vec_f32(), [6., 1.]);
    Ok(())
}

#[test]
fn rank_changes_require_private_proven_axes_and_vector_targets() {
    let g = reader(Form::Unsqueezed);
    let b = binding(&g);
    let lengths = g.node(g.value(g.outputs()[0]).producer().unwrap()).inputs()[6].unwrap();
    let expand = g.value(lengths).producer().unwrap();
    let batch = g.node(expand).inputs()[1].unwrap();
    let view = g.node(g.value(batch).producer().unwrap());
    let scalar = view.inputs()[0].unwrap();
    let axis = view.inputs()[1].unwrap();
    let mut public = g.clone();
    public.add_output(scalar);
    assert!(recognize_kv(&public, &[b]).is_some());
    assert!(KvRowRegion::probe(&public, b).is_none());
    let mut variable = g.clone();
    variable.add_input(axis);
    assert!(recognize_kv(&variable, &[b]).is_none());
    let mut bad = g.clone();
    let wrong = constant(&mut bad, "invalid", 1, false);
    bad.replace_input(g.value(batch).producer().unwrap(), 1, Some(wrong));
    assert!(recognize_kv(&bad, &[b]).is_none());
    let mut wrong_rank = g;
    wrong_rank.replace_input(expand, 1, Some(scalar));
    assert!(recognize_kv(&wrong_rank, &[b]).is_none());
}

pub(super) fn forward(g: &mut Graph, reader: NodeId, slot: usize, name: &str) -> ValueId {
    let source = g.node(reader).inputs()[slot].unwrap();
    let shape = g.value(source).tensor_shape().unwrap().clone();
    let alias = g.create_named_value(name, DataType::Float32, shape);
    g.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(source)],
        vec![alias],
    ));
    g.replace_input(reader, slot, Some(alias));
    alias
}

#[test]
fn identity_readers_keep_the_original_history_and_length() -> anyhow::Result<()> {
    let mut g = reader(Form::Slice);
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let b = binding(&g);
    let direct = recognize_kv(&g, &[b]).unwrap();
    forward(&mut g, id, 1, "k_view");
    forward(&mut g, id, 2, "v_view");
    forward(&mut g, id, 2, "v_reader");
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
    let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert!(KvRowRegion::probe(&loaded, binding(&loaded)).is_some());
    assert_eq!(
        recognize_kv(&g, &[b]).unwrap().operations(),
        direct.operations()
    );
    check_pages(loaded, None, [6., 1.])
}

#[test]
fn identity_past_appends_and_reuses_the_successor() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let (mut g, b) = fused(
        KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?)),
        false,
    );
    let id = g.value(g.outputs()[1]).producer().unwrap();
    forward(&mut g, id, 4, "past_key");
    forward(&mut g, id, 5, "past_value");
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let binding = TensorKvBinding {
        input: "bank",
        past: [graph.inputs()[2], graph.inputs()[0]],
        present: Some(("updated", [graph.outputs()[2], graph.outputs()[0]])),
        owner: b.owner,
    };
    let mut session = open(graph, binding)?;
    assert!(session.row_provider().is_some());
    let empty = session.empty("bank")?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let v = Tensor::from_f32(&q.shape, &[2., 4.])?;
    let first = session.invoke(&[("q", &q), ("k", &q), ("v", &v)], &[("bank", &empty)])?;
    let prior = first.state("updated")?;
    let second = session.invoke(&[("q", &q), ("k", &q), ("v", &q)], &[("bank", prior)])?;
    assert_eq!(second.tensor("y")?.to_vec_f32(), [1., 2.]);
    assert_eq!(prior.history()?.length, 1);
    assert_eq!(second.state("updated")?.history()?.length, 2);
    assert_eq!(counts.calls().1, 0);
    assert!(!session.has_tensor_projection());
    Ok(())
}

#[test]
fn identity_tap_remains_an_observable_tensor() -> anyhow::Result<()> {
    let mut g = reader(Form::Slice);
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let v = forward(&mut g, id, 2, "values");
    g.add_output(v);
    let b = binding(&g);
    assert!(KvRowRegion::probe(&g, b).is_none());
    let mut session = open(
        g,
        TensorKvBinding {
            input: "memory",
            past: b.past,
            present: None,
            owner: KvOwner::with_store(b.capacity, Arc::new(pool(8)?)),
        },
    )?;
    assert!(session.row_provider().is_none());
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
    let v = Tensor::from_f32(&k.shape, &[2., 1., 4., 1., 12., 1.])?;
    let history = session.initial("memory", [k, v.clone()])?;
    let out = session.invoke(&[("q", &q)], &[("memory", &history)])?;
    assert_eq!(out.tensor("values")?.to_vec_f32(), v.to_vec_f32());
    assert_eq!(out.tensor("y")?.to_vec_f32(), [6., 1.]);
    Ok(())
}

#[test]
fn identity_requires_matching_facts_and_ordered_lanes() {
    let mut g = reader(Form::Slice);
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let b = binding(&g);
    let v = forward(&mut g, id, 2, "v_view");
    let alias = g.value(v).producer().unwrap();
    for case in 0..5 {
        let mut bad = g.clone();
        match case {
            0 => {
                bad.replace_input(alias, 0, Some(b.past[0]));
            }
            1 => bad.value_mut(v).set_shape(static_shape([1, 1, 2, 2])),
            2 => {
                bad.node_mut(alias)
                    .attributes_mut()
                    .insert("axis".into(), Int(0));
            }
            3 => bad.value_mut(v).set_dtype(DataType::Float16),
            _ => bad.set_node_inputs(alias, vec![Some(b.past[1]), None]),
        }
        assert!(recognize_kv(&bad, &[b]).is_none());
    }
}

#[test]
fn identity_shared_by_two_readers_is_claimed_once() -> anyhow::Result<()> {
    let mut g = reader(Form::Slice);
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let alias = forward(&mut g, id, 1, "shared_key");
    for node in g.topological_order().unwrap() {
        if g.node(node).op_type == "Shape" {
            g.replace_input(node, 0, Some(alias));
        }
    }
    let second = g.create_named_value("second", DataType::Float32, static_shape([1, 1, 1, 2]));
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        g.node(id).inputs().to_vec(),
        vec![second],
    );
    n.attributes.insert("is_causal".into(), Int(1));
    g.insert_node(n);
    g.add_output(second);
    let region = KvRowRegion::probe(&g, binding(&g)).unwrap();
    assert_eq!(region.readers(), 2);
    assert_eq!(region.nodes().len(), g.num_nodes());
    check_pages(g, None, [6., 1.])
}
