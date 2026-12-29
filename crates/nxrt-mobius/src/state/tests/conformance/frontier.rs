//! Fixed-bank graphs with a tensor expression for causal visibility.
use super::*;
use nxrt_ir::state::lower_fixed_attention_prefix;

fn causal(tap: bool, independent: bool) -> Result<Graph> {
    with_peer(tap, independent, Peer::Shared, 8)
}

enum Peer {
    Shared,
    Split,
    Additive,
    Separate,
    OtherPositions,
    Length,
    Combined(Combine),
}

#[derive(Clone, Copy)]
enum Combine {
    Padding { reverse: bool },
    AdditivePadding,
    Bias { hidden: f32 },
    MaskedBias { reverse: bool },
}

fn additive(op: &mut OpBuilder<'_>, visible: &Value) -> Result<Value> {
    op.onnx(
        "Where",
        &[
            visible.into(),
            Input::F32(0.),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )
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
    let combined = match peer {
        Peer::Combined(kind) => {
            let (dtype, shape) = match kind {
                Combine::Padding { .. } | Combine::AdditivePadding => (
                    DataType::Bool,
                    vec![1.into(), 1.into(), 1.into(), capacity.into()],
                ),
                Combine::Bias { .. } | Combine::MaskedBias { .. } => {
                    (DataType::Float32, vec![capacity.into()])
                }
            };
            Some((kind, g.input("scores", dtype, shape)?))
        }
        _ => None,
    };
    let padding = matches!(peer, Peer::Combined(Combine::MaskedBias { .. }))
        .then(|| {
            g.input(
                "padding",
                DataType::Bool,
                vec![1.into(), 1.into(), 1.into(), capacity.into()],
            )
        })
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
    let positions = if matches!(peer, Peer::Split) {
        let columns = op.onnx("Unsqueeze", &[(&pos).into(), Input::Ints(&[-1])], &[])?;
        op.onnx("Unsqueeze", &[(&columns).into(), Input::Ints(&[-3])], &[])?
    } else {
        op.onnx("Unsqueeze", &[(&pos).into(), Input::Ints(&[1, 3])], &[])?
    };
    let mask = op.onnx("LessOrEqual", &[(&slots).into(), (&positions).into()], &[])?;
    let mask = match combined {
        Some((kind @ (Combine::Padding { .. } | Combine::AdditivePadding), keep)) => {
            let mut inputs = [(&mask).into(), (&keep).into()];
            if matches!(kind, Combine::Padding { reverse: true }) {
                inputs.reverse();
            }
            let visible = op.onnx("And", &inputs, &[])?;
            if matches!(kind, Combine::AdditivePadding) {
                additive(&mut op, &visible)?
            } else {
                visible
            }
        }
        Some((Combine::MaskedBias { reverse }, bias)) => {
            let keep = padding.unwrap();
            let mut inputs = [(&mask).into(), (&keep).into()];
            if reverse {
                inputs.reverse();
            }
            let visible = op.onnx("And", &inputs, &[])?;
            op.onnx(
                "Where",
                &[
                    (&visible).into(),
                    (&bias).into(),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?
        }
        Some((Combine::Bias { hidden }, bias)) => op.onnx(
            "Where",
            &[(&mask).into(), (&bias).into(), Input::F32(hidden)],
            &[],
        )?,
        None if matches!(peer, Peer::Additive) => additive(&mut op, &mask)?,
        None => mask,
    };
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
        Peer::Shared
        | Peer::Split
        | Peer::Separate
        | Peer::OtherPositions
        | Peer::Combined(_)
        | Peer::Additive => {
            let second = if matches!(peer, Peer::Shared | Peer::Combined(_) | Peer::Additive) {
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
    let padding = graph
        .inputs()
        .iter()
        .any(|&id| graph.value(id).name.as_deref() == Some("padding"))
        .then(|| {
            let mut bytes = vec![1; capacity];
            bytes[..2].fill(0);
            Tensor::from_raw(DataType::Bool, vec![1, 1, 1, capacity], &bytes).unwrap()
        });
    let extra = graph
        .inputs()
        .iter()
        .map(|&id| graph.value(id))
        .find(|v| v.name.as_deref() == Some("scores"))
        .map(|v| {
            if v.dtype() == DataType::Bool {
                let mut bytes = vec![1; capacity];
                bytes[..2].fill(0);
                Tensor::from_raw(DataType::Bool, vec![1, 1, 1, capacity], &bytes).unwrap()
            } else {
                let mut scores = vec![0.; capacity];
                scores[..2].fill(if padding.is_some() {
                    10.
                } else {
                    f32::NEG_INFINITY
                });
                scores[2] = 1.;
                float(&[capacity], &scores)
            }
        });
    let feeds = [
        ("past_state.0.key", &float(&bank, &vec![0.; capacity])),
        ("past_state.0.value", &float(&bank, &values)),
        ("q", &float(&rows, &vec![0.; positions.len()])),
        ("other", &float(&[1, 1, other, 1], &vec![0.; other])),
        ("k", &float(&rows, &vec![1.; positions.len()])),
        ("v", &float(&rows, &[4., 6.][..positions.len()])),
        ("pos", &int(&[1, positions.len()], positions)),
    ];
    let mut inputs = feeds.to_vec();
    if let Some(scores) = &extra {
        inputs.push(("scores", scores));
    }
    if let Some(keep) = &padding {
        inputs.push(("padding", keep));
    }
    session(graph).run(&inputs).unwrap()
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
fn signed_axes_keep_bounded_reads_and_both_full_banks() -> Result<()> {
    let mut full = causal(false, false)?;
    let [k, v] = [2, 3].map(|i| full.value(full.outputs()[i]).producer().unwrap());
    let start = full.node(k).inputs()[2].unwrap();
    let gather = full.value(start).producer().unwrap();
    full.node_mut(gather)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(-1));
    full.node_mut(k)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(-2));
    full.node_mut(v).attributes_mut().remove("axis");
    full.node_mut(v).attributes_mut().remove("mode");
    for (id, axis) in [(gather, -2), (k, -3), (v, -6)] {
        let mut wrong = full.clone();
        wrong
            .node_mut(id)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(axis));
        assert!(lower_fixed_attention_prefix(&mut wrong, 8).is_err());
        assert_eq!(wrong.num_nodes(), full.num_nodes());
    }
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    assert!(!bounded.nodes().values().any(|n| n.op_type == "LessOrEqual"));
    compare(full, bounded, &[1, 2], 2);
    Ok(())
}

#[test]
fn aligned_queries_share_one_end_and_keep_observable_masks() -> Result<()> {
    for (tap, peer) in [
        (false, Peer::Shared),
        (true, Peer::Shared),
        (false, Peer::Split),
        (true, Peer::Split),
        (false, Peer::Additive),
        (true, Peer::Additive),
    ] {
        let full = with_peer(tap, false, peer, 8)?;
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
                    .any(|n| matches!(n.op_type.as_str(), "Range" | "Unsqueeze" | "Where"))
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

#[test]
fn private_compositions_keep_only_one_key_vector_for_both_readers() -> Result<()> {
    const C: usize = 32_768;
    for combine in [
        Combine::Padding { reverse: false },
        Combine::AdditivePadding,
        Combine::Padding { reverse: true },
        Combine::Bias {
            hidden: f32::NEG_INFINITY,
        },
    ] {
        let full = with_peer(false, false, Peer::Combined(combine), C)?;
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, C).unwrap();
        let mut scores = Vec::new();
        for node in bounded.nodes().values() {
            match node.op_type.as_str() {
                "Attention" => {
                    assert_eq!(node.attr("is_causal").and_then(Attribute::as_int), Some(1));
                    let operand = node.inputs()[3].unwrap();
                    let slice = bounded.node(bounded.value(operand).producer().unwrap());
                    assert_eq!(slice.op_type, "Slice");
                    assert_eq!(slice.inputs()[2], node.inputs()[6]);
                    let shape = bounded.value(operand).shape();
                    assert!(matches!(shape.last(), Some(Dim::Symbolic(_))));
                    assert!(
                        shape[..shape.len() - 1]
                            .iter()
                            .all(|d| *d == Dim::Static(1))
                    );
                    scores.push(operand);
                }
                "And" | "Where" | "LessOrEqual" | "Range" | "Unsqueeze" => {
                    panic!("unexpected dense mask path: {node:?}");
                }
                _ => {}
            }
        }
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0], scores[1]);
        let out = compare(full.clone(), bounded.clone(), &[1, 2], 2);
        assert_eq!(out[0].to_vec_f32(), [0., 6.]);
        let last = C as i64 - 1;
        compare(full, bounded, &[last - 1, last], 2);
    }
    Ok(())
}

#[test]
fn masked_bias_uses_one_shared_active_vector_at_32k() -> Result<()> {
    const C: usize = 32_768;
    for reverse in [true, false] {
        let full = with_peer(
            false,
            false,
            Peer::Combined(Combine::MaskedBias { reverse }),
            C,
        )?;
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, C).unwrap();
        let mut readers = Vec::new();
        let mut selections = 0;
        for node in bounded.nodes().values() {
            match node.op_type.as_str() {
                "Attention" => {
                    assert_eq!(node.attr("is_causal").and_then(Attribute::as_int), Some(1));
                    readers.push((node.inputs()[3].unwrap(), node.inputs()[6].unwrap()));
                }
                "Where" => selections += 1,
                "And" | "LessOrEqual" | "Range" | "Unsqueeze" => {
                    panic!("dense mask remains: {node:?}")
                }
                _ => {}
            }
        }
        assert_eq!((readers.len(), selections), (2, 1));
        assert_eq!(readers[0], readers[1]);
        let (mask, end) = readers[0];
        let score = bounded.value(mask);
        assert!(matches!(
            score.shape(),
            [
                Dim::Static(1),
                Dim::Static(1),
                Dim::Static(1),
                Dim::Symbolic(_)
            ]
        ));
        let selection = bounded.node(score.producer().unwrap());
        assert_eq!(selection.op_type, "Where");
        for id in selection.inputs()[..2].iter().flatten() {
            let slice = bounded.node(bounded.value(*id).producer().unwrap());
            assert_eq!(slice.op_type, "Slice");
            assert_eq!(slice.inputs()[2], Some(end));
        }
        // Padding hides high positive scores. The first row is fully masked.
        let out = compare(full.clone(), bounded.clone(), &[1, 2], 2);
        assert_eq!(out[0].to_vec_f32(), [0., 6.]);
        let out = compare(full.clone(), bounded.clone(), &[2, 3], 2);
        let values = out[0].to_vec_f32();
        assert_eq!(values[0], 4.);
        assert!(values[1] > 4. && values[1] < 5.);
        let last = C as i64 - 1;
        compare(full, bounded, &[last - 1, last], 2);
    }
    Ok(())
}

#[test]
fn masked_bias_distinguishes_bias_sources_and_rejects_short_keys() -> Result<()> {
    let mut full = with_peer(
        false,
        false,
        Peer::Combined(Combine::MaskedBias { reverse: false }),
        8,
    )?;
    let reader = full.value(full.outputs()[1]).producer().unwrap();
    let mask = full.node(reader).inputs()[3].unwrap();
    let selection = full.value(mask).producer().unwrap();
    let mut inputs = full.node(selection).inputs().to_vec();
    let intersection = full.value(inputs[0].unwrap()).producer().unwrap();
    let padding = full.node(intersection).inputs()[1].unwrap();
    for (value, axis) in [(padding, 3), (inputs[1].unwrap(), 0)] {
        let mut invalid = full.clone();
        invalid.value_mut(value).set_dim(axis, 1.into());
        let count = invalid.num_nodes();
        let error = lower_fixed_attention_prefix(&mut invalid, 8).unwrap_err();
        assert!(error.contains("capacity 8"), "{error}");
        assert_eq!(invalid.num_nodes(), count);
    }

    // The second reader uses the same visibility with a uniform bias.
    let scalar = full.create_value(DataType::Float32, vec![]);
    full.set_initializer(
        scalar,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], 0.5f32.to_le_bytes().to_vec()).into(),
        ),
    );
    inputs[1] = Some(scalar);
    let other = full.create_value(DataType::Float32, full.value(mask).shape().to_vec());
    full.insert_node(nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "Where",
        inputs,
        vec![other],
    ));
    full.replace_input(reader, 3, Some(other));
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    let selections = bounded
        .nodes()
        .values()
        .filter(|n| n.op_type == "Where")
        .collect::<Vec<_>>();
    assert_eq!(selections.len(), 2);
    assert_eq!(selections[0].inputs()[0], selections[1].inputs()[0]);
    let out = compare(full, bounded, &[2, 3], 2);
    assert!(out[0].to_vec_f32()[1] < 5.);
    assert_eq!(out[1].to_vec_f32(), [4., 5.]);
    Ok(())
}

#[test]
fn masked_bias_keeps_visible_outputs_and_unaligned_readers() -> Result<()> {
    for tap in [false, true] {
        let full = with_peer(
            tap,
            !tap,
            Peer::Combined(Combine::MaskedBias { reverse: false }),
            8,
        )?;
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
        let selections = bounded
            .nodes()
            .values()
            .filter(|n| n.op_type == "Where")
            .count();
        assert_eq!(selections, 2);
        if tap {
            let out = compare(full, bounded, &[2, 3], 2);
            assert_eq!(out[4].shape, [1, 1, 2, 8]);
        } else {
            let out = compare(full, bounded, &[2], 2);
            assert_eq!(out[1].to_vec_f32(), [4., 4.]);
        }
    }
    Ok(())
}

#[test]
fn composed_frontier_preserves_observers_and_independent_query_anchors() -> Result<()> {
    for tap in [false, true] {
        let full = with_peer(
            tap,
            !tap,
            Peer::Combined(Combine::Padding { reverse: true }),
            8,
        )?;
        let mut bounded = full.clone();
        lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
        let and = bounded
            .nodes()
            .values()
            .find(|n| n.op_type == "And")
            .unwrap();
        let visible = and.outputs()[0].unwrap();
        assert_eq!(bounded.value(visible).shape()[3], Dim::Static(8));
        if tap {
            assert_eq!(bounded.outputs()[4], visible);
            compare(full, bounded, &[1, 2], 2);
        } else {
            let out = compare(full, bounded, &[2], 2);
            assert_eq!(out[1].to_vec_f32(), [4., 4.]);
        }
    }
    Ok(())
}

#[test]
fn a_composition_cannot_drop_broadcast_checks_or_repeat_a_short_key_axis() -> Result<()> {
    let mut full = with_peer(false, false, Peer::Combined(Combine::AdditivePadding), 8)?;
    let scores = *full
        .inputs()
        .iter()
        .find(|&&id| full.value(id).name.as_deref() == Some("scores"))
        .unwrap();
    let mut singleton = full.clone();
    singleton.value_mut(scores).set_dim(3, 1.into());
    let count = singleton.num_nodes();
    let error = lower_fixed_attention_prefix(&mut singleton, 8).unwrap_err();
    assert!(error.contains("capacity 8"), "{error}");
    assert_eq!(singleton.num_nodes(), count);

    let rows = full.create_symbol(Some("padding_rows".into()));
    full.value_mut(scores).set_dim(2, Dim::Symbolic(rows));
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    for op in ["Where", "And", "LessOrEqual"] {
        assert!(bounded.nodes().values().any(|n| n.op_type == op));
    }
    compare(full, bounded, &[1, 2], 2);
    Ok(())
}

#[test]
fn finite_negative_bias_cannot_prove_an_excluded_suffix() -> Result<()> {
    let mut graph = with_peer(
        false,
        false,
        Peer::Combined(Combine::Bias { hidden: -10000. }),
        8,
    )?;
    let count = graph.num_nodes();
    let err = lower_fixed_attention_prefix(&mut graph, 8).unwrap_err();
    assert!(err.contains("finite or dynamic fills"), "{err}");
    assert_eq!(graph.num_nodes(), count);
    graph.validate().unwrap();
    Ok(())
}
