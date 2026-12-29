use super::*;
use nxrt_ir::state::{KvBinding, KvRowRegion, recognize_kv};
use nxrt_ir::{Attribute::Int, TensorData, WeightRef};

fn reader(gather: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, y] = ["q", "y"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 2])));
    let [k, v] = ["k", "v"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 3, 2])));
    g.set_inputs(vec![q, k, v]);
    let [len, batch, lengths] = ["len", "batch", "lengths"]
        .map(|name| g.create_named_value(name, DataType::Int64, static_shape([1])));
    if gather {
        let shape = g.create_named_value("shape", DataType::Int64, static_shape([4]));
        g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(k)], vec![shape]));
        for (name, axis, out) in [("seq", -2i64, len), ("outer", 0, batch)] {
            let i = g.create_named_value(name, DataType::Int64, static_shape([1]));
            g.set_initializer(
                i,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    axis.to_le_bytes().to_vec(),
                ))),
            );
            let mut n = Node::new(NodeId(0), "Gather", vec![Some(shape), Some(i)], vec![out]);
            n.attributes.insert("axis".into(), Int(-1));
            g.insert_node(n);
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
    for gather in [true, false] {
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&reader(gather)))?;
        let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let b = binding(&g);
        assert!(KvRowRegion::probe(&g, b).is_some(), "gather={gather}");
        // Top-left causal alignment would return just [2, 1].
        check_pages(g, None, [6., 1.])?;
    }
    Ok(())
}

#[test]
fn reject_unproven_lengths_and_preserve_observable_extents() {
    let g = reader(true);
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

#[test]
fn one_live_extent_drives_both_lengths_and_mask() -> anyhow::Result<()> {
    let mut g = reader(true);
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
    let mask = Tensor::from_raw(DataType::Bool, vec![3], &[0, 0, 1])?;
    check_pages(g, Some(&mask), [12., 1.])
}
