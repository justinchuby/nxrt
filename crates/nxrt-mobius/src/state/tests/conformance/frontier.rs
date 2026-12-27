//! Fixed-bank graphs with a tensor expression for causal visibility.
use super::*;
use nxrt_ir::state::lower_fixed_attention_prefix;

fn causal(tap: bool, independent: bool) -> Result<Graph> {
    let mut g = builder();
    let cache = g.indexed_kv_input("kv", 0, spec(), StateAliasing::Forbidden)?;
    let t = g.symbol("tokens")?;
    let u = if independent {
        g.symbol("other_queries")?
    } else {
        t
    };
    let rows = |n| vec![1.into(), 1.into(), n, 1.into()];
    let q = g.input("q", DataType::Float32, rows(t))?;
    let other = g.input("other", DataType::Float32, rows(u))?;
    let k = g.input("k", DataType::Float32, rows(t))?;
    let v = g.input("v", DataType::Float32, rows(t))?;
    let pos = g.input("pos", DataType::Int64, vec![1.into(), t])?;
    let mut op = g.ops();
    let start = op.onnx(
        "Gather",
        &[(&pos).into(), Input::I64(0)],
        &[("axis", Attribute::Int(1))],
    )?;
    let next = op.kv_indexed_update(&cache, &k, &v, &start)?;
    let slots = op.onnx("Range", &[Input::I64(0), Input::I64(8), Input::I64(1)], &[])?;
    let positions = op.onnx("Unsqueeze", &[(&pos).into(), Input::Ints(&[1, 3])], &[])?;
    let mask = op.onnx("LessOrEqual", &[(&slots).into(), (&positions).into()], &[])?;
    let [keys, values] = next.operands();
    let mut read = |query: &Value, scale| {
        op.onnx(
            "Attention",
            &[query.into(), keys.into(), values.into(), (&mask).into()],
            &[("scale", Attribute::Float(scale))],
        )
    };
    let a = read(&q, 0.5)?;
    let b = read(&other, 1.)?;
    g.output("first", &a)?;
    g.output("second", &b)?;
    g.kv_output(&cache, &next)?;
    if tap {
        g.output("visible", &mask)?;
    }
    Ok(g.finish_component()?.into_parts().0)
}

fn run(graph: Graph, positions: &[i64], other: usize) -> Vec<Tensor> {
    let bank = [1, 1, 8, 1];
    let rows = [1, 1, positions.len(), 1];
    session(graph)
        .run(&[
            ("past_state.0.key", &float(&bank, &[0.; 8])),
            (
                "past_state.0.value",
                &float(&bank, &[2., 99., 99., 99., 99., 99., 99., 99.]),
            ),
            ("q", &float(&rows, &vec![0.; positions.len()])),
            ("other", &float(&[1, 1, other, 1], &vec![0.; other])),
            ("k", &float(&rows, &vec![1.; positions.len()])),
            ("v", &float(&rows, &[4., 6.][..positions.len()])),
            ("pos", &int(&[1, positions.len()], positions)),
        ])
        .unwrap()
}

fn compare(full: Graph, bounded: Graph, positions: &[i64], other: usize) -> Vec<Tensor> {
    bounded.validate().unwrap();
    let expected = run(full, positions, other);
    let actual = run(bounded, positions, other);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert_eq!(got.shape, want.shape);
        assert_eq!(got.as_bytes(), want.as_bytes());
    }
    actual
}

#[test]
fn aligned_queries_share_one_end_and_keep_observable_masks() -> Result<()> {
    for tap in [false, true] {
        let full = causal(tap, false)?;
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
        let nodes = bounded.nodes();
        assert_eq!(
            nodes
                .values()
                .filter(|n| n.op_type == "LessOrEqual")
                .count(),
            usize::from(tap)
        );
        assert_eq!(nodes.values().filter(|n| n.op_type == "Slice").count(), 2);
        if !tap {
            assert!(
                !nodes
                    .values()
                    .any(|n| n.op_type == "Range" || n.op_type == "Unsqueeze")
            );
        }
        let mut ends = Vec::new();
        for n in nodes.values().filter(|n| n.op_type == "Attention") {
            assert_eq!(n.attr("is_causal").and_then(Attribute::as_int), Some(1));
            assert_eq!(n.inputs()[3..6], [None; 3]);
            ends.push(n.inputs()[6].unwrap());
        }
        assert_eq!(ends.len(), 2);
        assert_eq!(ends[0], ends[1]);
        let out = compare(full, bounded, &[1, 2], 2);
        assert_eq!(out[0].to_vec_f32(), [3., 4.]);
        assert_eq!(out[3].to_vec_f32(), [2., 4., 6., 99., 99., 99., 99., 99.]);
        if tap {
            assert_eq!(out[4].shape.as_slice(), &[1, 1, 2, 8]);
        }
    }
    Ok(())
}

#[test]
fn independent_queries_compare_only_active_columns() -> Result<()> {
    let full = causal(false, true)?;
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    let compare_node = bounded
        .nodes()
        .values()
        .find(|n| n.op_type == "LessOrEqual")
        .unwrap();
    let slots = bounded.value(compare_node.inputs()[0].unwrap());
    assert_eq!(bounded.node(slots.producer().unwrap()).op_type, "Slice");
    assert_eq!(
        slots.shape(),
        &bounded.value(compare_node.outputs()[0].unwrap()).shape()[3..]
    );
    // One position broadcasts to both independent queries. Bottom-right
    // causality would instead hide key 1 from their first row.
    let out = compare(full, bounded, &[1], 2);
    assert_eq!(out[1].to_vec_f32(), [3., 3.]);
    Ok(())
}

#[test]
fn explicit_windows_keep_their_anchor_and_public_mask() -> Result<()> {
    let mut full = causal(true, false)?;
    let reader = full.value(full.outputs()[1]).producer().unwrap();
    full.node_mut(reader)
        .attributes_mut()
        .insert("left_window_size".into(), Attribute::Int(0));
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    let mask = bounded.node(reader).inputs()[3].unwrap();
    let slice = bounded.node(bounded.value(mask).producer().unwrap());
    assert_eq!(slice.op_type, "Slice");
    assert_eq!(slice.inputs()[0], Some(bounded.outputs()[4]));
    compare(full, bounded, &[1, 2], 2);
    Ok(())
}

#[test]
fn frontier_respects_local_schema_and_declines_unproven_comparisons() -> Result<()> {
    let mut full = causal(false, false)?;
    let reader = full.value(full.outputs()[0]).producer().unwrap();
    let mask = full.node(reader).inputs()[3].unwrap();
    let cmp = full.value(mask).producer().unwrap();
    let mut older = full.clone();
    older.node_mut(reader).set_version(Some(23));
    lower_fixed_attention_prefix(&mut older, 8).unwrap();
    assert_eq!(older.node(reader).inputs().len(), 4);
    assert_eq!(older.node(reader).inputs()[3], Some(mask));
    assert_eq!(older.node(cmp).op_type, "LessOrEqual");

    full.node_mut(cmp).set_overload("custom");
    let count = full.num_nodes();
    let err = lower_fixed_attention_prefix(&mut full, 8).unwrap_err();
    assert!(err.contains("causal mask"), "{err}");
    assert_eq!(full.num_nodes(), count);
    assert_eq!(full.node(reader).inputs()[3], Some(mask));
    Ok(())
}

#[test]
fn nested_consumer_retains_the_full_comparison() -> Result<()> {
    use nxrt_ir::{Node, NodeId, static_shape};
    let mut g = causal(true, false)?;
    let mask = g.outputs()[4];
    g.remove_output(4);
    let condition = g.create_named_value("condition", DataType::Bool, vec![]);
    g.add_input(condition);
    let extent = g.create_value(DataType::Int64, static_shape([4]));
    let owner = g.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![extent],
    ));
    g.add_output(extent);
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let capture =
            body.create_named_value("visible", DataType::Bool, g.value(mask).shape().to_vec());
        let output = body.create_value(DataType::Int64, static_shape([4]));
        body.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(capture)],
            vec![output],
        ));
        body.add_output(output);
        g.set_subgraph(owner, name, body);
    }
    lower_fixed_attention_prefix(&mut g, 8).unwrap();
    g.validate().unwrap();
    assert!(!g.has_uses(mask));
    assert_eq!(g.captured_inputs_by_node()[&owner], [mask]);
    assert_eq!(g.value(mask).shape()[3], Dim::Static(8));
    assert_eq!(
        g.node(g.value(mask).producer().unwrap()).op_type,
        "LessOrEqual"
    );
    Ok(())
}
