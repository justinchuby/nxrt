//! Fixed-bank graphs with a tensor expression for causal visibility.
use super::*;
use nxrt_ir::state::lower_fixed_attention_prefix;

fn causal(tap: bool, independent: bool) -> Result<Graph> {
    with_peer(tap, independent, Peer::Shared, 8)
}

enum Peer {
    Shared,
    Separate,
    OtherPositions,
    Length,
}

fn with_peer(tap: bool, independent: bool, peer: Peer, capacity: usize) -> Result<Graph> {
    let mut g = builder();
    let bank = KvSpec {
        capacity: nz(capacity),
        ..spec()
    };
    let cache = g.indexed_kv_input("kv", 0, bank, StateAliasing::Forbidden)?;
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
    let alternate = matches!(peer, Peer::OtherPositions)
        .then(|| g.input("alternate", DataType::Int64, vec![1.into(), t]))
        .transpose()?;
    let mut op = g.ops();
    let start = op.onnx(
        "Gather",
        &[(&pos).into(), Input::I64(0)],
        &[("axis", Attribute::Int(1))],
    )?;
    let next = op.kv_indexed_update(&cache, &k, &v, &start)?;
    let slots = op.onnx(
        "Range",
        &[Input::I64(0), Input::I64(capacity as i64), Input::I64(1)],
        &[],
    )?;
    let positions = op.onnx("Unsqueeze", &[(&pos).into(), Input::Ints(&[1, 3])], &[])?;
    let mask = op.onnx("LessOrEqual", &[(&slots).into(), (&positions).into()], &[])?;
    let [keys, values] = next.operands();
    let a = op.onnx(
        "Attention",
        &[(&q).into(), keys.into(), values.into(), (&mask).into()],
        &[("scale", Attribute::Float(0.5))],
    )?;
    let b = match peer {
        Peer::Length => {
            let count = op.onnx(
                "Shape",
                &[(&pos).into()],
                &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
            )?;
            let end = op.add(&start, &count)?;
            op.onnx(
                "Attention",
                &[
                    (&other).into(),
                    keys.into(),
                    values.into(),
                    Input::Missing,
                    Input::Missing,
                    Input::Missing,
                    (&end).into(),
                ],
                &[("is_causal", Attribute::Int(1))],
            )?
        }
        Peer::Shared | Peer::Separate | Peer::OtherPositions => {
            let second = if matches!(peer, Peer::Shared) {
                mask.clone()
            } else {
                let rows = if let Some(alt) = alternate {
                    op.onnx("Unsqueeze", &[(&alt).into(), Input::Ints(&[1, 3])], &[])?
                } else {
                    positions
                };
                op.onnx("LessOrEqual", &[(&slots).into(), (&rows).into()], &[])?
            };
            op.onnx(
                "Attention",
                &[
                    (&other).into(),
                    keys.into(),
                    values.into(),
                    (&second).into(),
                ],
                &[("scale", Attribute::Float(1.))],
            )?
        }
    };
    g.output("first", &a)?;
    g.output("second", &b)?;
    g.kv_output(&cache, &next)?;
    if tap {
        g.output("visible", &mask)?;
    }
    Ok(g.finish_component()?.into_parts().0)
}

fn run(graph: Graph, positions: &[i64], other: usize) -> Vec<Tensor> {
    let capacity = graph.value(graph.outputs()[2]).shape()[2]
        .as_static()
        .unwrap();
    let bank = [1, 1, capacity, 1];
    let mut values = vec![99.; capacity];
    values[0] = 2.;
    let rows = [1, 1, positions.len(), 1];
    session(graph)
        .run(&[
            ("past_state.0.key", &float(&bank, &vec![0.; capacity])),
            ("past_state.0.value", &float(&bank, &values)),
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

#[test]
fn per_layer_comparisons_and_lengths_reuse_one_proven_frontier() -> Result<()> {
    const CAPACITY: usize = 32_768;
    for peer in [Peer::Separate, Peer::Length] {
        let full = with_peer(false, false, peer, CAPACITY)?;
        let mut bounded = full.clone();
        let second = bounded.value(bounded.outputs()[1]).producer().unwrap();
        let existing = bounded.node(second).inputs().get(6).copied().flatten();
        lower_fixed_attention_prefix(&mut bounded, CAPACITY).unwrap();
        let end = bounded.node(second).inputs()[6].unwrap();
        if let Some(existing) = existing {
            assert_eq!(end, existing);
        }
        for node in bounded.nodes().values() {
            match node.op_type.as_str() {
                "Attention" => {
                    assert_eq!(node.inputs()[3], None);
                    assert_eq!(node.inputs()[6], Some(end));
                }
                "Slice" => assert_eq!(node.inputs()[2], Some(end)),
                "LessOrEqual" | "Range" | "Unsqueeze" => panic!("unneeded mask producer: {node:?}"),
                "ReduceMax" => assert!(existing.is_none()),
                _ => {}
            }
        }
        compare(full.clone(), bounded.clone(), &[1, 2], 2);
        let last = CAPACITY as i64 - 1;
        compare(full, bounded, &[last - 1, last], 2);
    }
    Ok(())
}

#[test]
fn explicit_readers_share_only_private_bounded_comparisons() -> Result<()> {
    for tap in [false, true] {
        let mut full = with_peer(tap, false, Peer::Separate, 8)?;
        let readers = [0, 1].map(|i| full.value(full.outputs()[i]).producer().unwrap());
        for reader in readers {
            full.node_mut(reader)
                .attributes_mut()
                .insert("left_window_size".into(), Attribute::Int(1));
        }
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
        let [a, b] = readers.map(|id| bounded.node(id).inputs()[3].unwrap());
        assert_eq!(a, b);
        assert!(matches!(bounded.value(a).shape()[3], Dim::Symbolic(_)));
        assert_eq!(
            bounded
                .nodes()
                .values()
                .filter(|n| n.op_type == "LessOrEqual")
                .count(),
            1 + usize::from(tap)
        );
        if tap {
            assert_eq!(
                bounded.value(bounded.outputs()[4]).shape()[3],
                Dim::Static(8)
            );
        }
        compare(full, bounded, &[1, 2], 2);
    }
    Ok(())
}

#[test]
fn equal_shapes_do_not_prove_a_shared_position_source() -> Result<()> {
    let mut graph = with_peer(false, false, Peer::OtherPositions, 8)?;
    let first = graph.value(graph.outputs()[0]).producer().unwrap();
    let mask = graph.node(first).inputs()[3].unwrap();
    let count = graph.num_nodes();
    let error = lower_fixed_attention_prefix(&mut graph, 8).unwrap_err();
    assert!(error.contains("same position tensor"), "{error}");
    assert_eq!(graph.num_nodes(), count);
    assert_eq!(graph.node(first).inputs()[3], Some(mask));
    graph.validate().unwrap();
    Ok(())
}
