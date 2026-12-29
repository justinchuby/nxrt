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
    g.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(len), Some(batch)],
        vec![lengths],
    ));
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
    assert_eq!(out.tensor("y")?.to_vec_f32(), expected);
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
    // V has exactly the same dimensions, but it is not this K.
    foreign.replace_input(g.value(shape).producer().unwrap(), 0, Some(b.past[1]));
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
