//! Public outputs make every view observable after private graph replay.
use super::*;
use nxrt_ir::{Attribute, TensorData, static_shape};

struct View {
    op: &'static str,
    dims: &'static [usize],
    params: &'static [&'static [i64]],
    attribute: Option<(&'static str, Attribute)>,
    reference: Vec<f32>,
}

fn views() -> Vec<View> {
    let x: Vec<_> = (1..=30).map(|i| i as f32).collect();
    let mut cases = vec![];
    let mut add = |op,
                   dims: &'static [usize],
                   params: &'static [&'static [i64]],
                   attribute,
                   reference: Vec<f32>| {
        cases.push(View {
            op,
            dims,
            params,
            attribute,
            reference,
        });
    };
    add("Identity", &[1, 2, 3, 5], &[][..], None, x.clone());
    add(
        "Flatten",
        &[6, 5],
        &[],
        Some(("axis", Attribute::Int(-1))),
        x.clone(),
    );
    add("Squeeze", &[2, 3, 5], &[&[0]], None, x.clone());
    add("Squeeze", &[2, 3, 5], &[], None, x.clone());
    add("Unsqueeze", &[1, 2, 3, 1, 5], &[&[-2]], None, x.clone());
    add("Reshape", &[3, 10], &[&[3, -1]], None, x.clone());
    add(
        "Transpose",
        &[1, 3, 2, 5],
        &[],
        Some(("perm", Attribute::Ints(vec![0, 2, 1, 3]))),
        [0, 3, 1, 4, 2, 5]
            .into_iter()
            .flat_map(|i| x[i * 5..i * 5 + 5].iter().copied())
            .collect(),
    );
    add("Expand", &[2, 2, 3, 5], &[&[2, 1, 1, 1]], None, x.repeat(2));
    add(
        "Tile",
        &[1, 2, 6, 5],
        &[&[1, 1, 2, 1]],
        None,
        x.chunks(15).flat_map(|v| v.repeat(2)).collect(),
    );
    add(
        "Concat",
        &[1, 2, 3, 10],
        &[],
        Some(("axis", Attribute::Int(-1))),
        x.chunks(5).flat_map(|v| v.repeat(2)).collect(),
    );
    add(
        "Gather",
        &[1, 3, 5],
        &[&[-1]],
        Some(("axis", Attribute::Int(1))),
        x[15..].to_vec(),
    );
    add("GatherND", &[3, 5], &[&[0, 1]], None, x[15..].to_vec());
    add(
        "Slice",
        &[1, 2, 3, 2],
        &[&[1], &[5], &[-1], &[2]],
        None,
        x.chunks(5).flat_map(|v| [v[1], v[3]]).collect(),
    );
    add(
        "Pad",
        &[1, 2, 3, 6],
        &[&[0, 0, 0, 1, 0, 0, 0, 0]],
        None,
        x.chunks(5)
            .flat_map(|v| std::iter::once(0.).chain(v.iter().copied()))
            .collect(),
    );
    cases
}

fn node(g: &mut Graph, y: ValueId, case: &View) -> Node {
    let mut inputs = vec![Some(y)];
    if case.op == "Concat" {
        inputs.push(Some(y));
    }
    for param in case.params {
        let dims = if case.op == "Gather" {
            vec![]
        } else {
            vec![param.len()]
        };
        let id = g.create_value(DataType::Int64, static_shape(dims.iter().copied()));
        let raw = param
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>();
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, dims, raw).into()),
        );
        inputs.push(Some(id));
    }
    let z = g.create_value(DataType::Float32, static_shape(case.dims.iter().copied()));
    let mut n = Node::new(NodeId(0), case.op, inputs, vec![z]);
    if let Some((key, attr)) = &case.attribute {
        n.attributes.insert((*key).into(), attr.clone());
    }
    n
}

#[test]
fn replay_requires_exact_view_shapes_slots_and_immutable_parameters() -> anyhow::Result<()> {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let [x, alpha, gain, y] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 2, 3, 5])));
    for id in [x, alpha, gain] {
        g.add_input(id);
    }
    g.insert_node(
        snake::Snake {
            x,
            alpha,
            gain,
            output: y,
        }
        .into_node(),
    );
    for case in views() {
        let mut graph = g.clone();
        assert_eq!(case.reference.len(), case.dims.iter().product::<usize>());
        let mut n = node(&mut graph, y, &case);
        let mut candidate = graph.clone();
        candidate.add_output(n.outputs()[0].unwrap());
        let node_id = candidate.insert_node(n.clone());
        check_dense_ports(&mut candidate, node_id);
        assert!(plan::lowered(&candidate, true)?.is_some(), "{}", case.op);
        for (i, param) in case.params.iter().enumerate() {
            let id = n.inputs()[i + 1].unwrap();
            let mut dynamic = graph.clone();
            dynamic.add_input(id);
            assert!(plan::replay_standard(&dynamic, &n).is_none(), "{}", case.op);
            if case.op == "Gather" {
                continue;
            }
            candidate.remove_initializer(id);
            let mut literal = Node::new(NodeId(0), "Constant", vec![], vec![id]);
            literal
                .attributes
                .insert("value_ints".into(), Attribute::Ints(param.to_vec()));
            candidate.insert_node(literal);
            let mut exposed = candidate.clone();
            exposed.add_output(id);
            assert!(plan::lowered(&exposed, true)?.is_none(), "{}", case.op);
        }
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&candidate))?;
        drop(candidate);
        let restored = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        assert!(plan::lowered(&restored, true)?.is_some(), "{}", case.op);
        let mut missing = n.clone();
        missing.set_input(0, None);
        assert!(
            plan::replay_standard(&graph, &missing).is_none(),
            "{}",
            case.op
        );
        let wrong = graph.create_value(DataType::Float32, static_shape([31]));
        n.set_output(0, Some(wrong));
        assert!(plan::replay_standard(&graph, &n).is_none(), "{}", case.op);
    }
    Ok(())
}

#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
#[test]
#[ignore = "requires Metal"]
fn metal_reloaded_snake_with_static_views() -> anyhow::Result<()> {
    use crate::drift::tests::decoder_block::{host_run, snake_graph};
    let mut g = snake_graph(1);
    let y = g.remove_output(0);
    let cases = views();
    for case in &cases {
        let n = node(&mut g, y, case);
        g.add_output(n.outputs()[0].unwrap());
        g.insert_node(n);
    }
    check_replay(g, crate::fusion::Rules::DriftSnake, "Snake", |exe| {
        // Zero phase leaves the input unchanged, including its distinct row values.
        let mut data = vec![cases[0].reference.clone(), vec![0.; 5], vec![1.; 5]];
        data.extend(
            cases
                .iter()
                .map(|case| vec![f32::NAN; case.reference.len()]),
        );
        let outputs = (3..data.len()).collect::<Vec<_>>();
        host_run(exe, &mut data, &[0, 1, 2], &outputs)?;
        for (case, actual) in cases.iter().zip(&data[3..]) {
            assert_eq!(actual, &case.reference, "{}", case.op);
        }
        Ok(())
    })?;
    Ok(())
}
