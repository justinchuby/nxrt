use super::*;
use nxrt_ir::{Attribute, static_shape};

fn reload() -> anyhow::Result<Graph> {
    let bytes = {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
        let mut row =
            |name, width| g.create_named_value(name, DataType::Float32, static_shape([1, width]));
        let input = row("projection", 12);
        let residual = row("residual", 8);
        let original = row("original", 16);
        let second = row("second", 4);
        let normalized = row("normalized", 8);
        let gate = row("gate", 4);
        let block = row("block", 4);
        let output = row("y", 16);
        let indices = g.create_named_value("indices", DataType::Int64, static_shape([1, 1, 3]));
        let mask = g.create_named_value("mask", DataType::Bool, static_shape([1, 1, 4]));
        let visible = g.create_named_value("visible", DataType::Float32, static_shape([1, 1, 4]));
        for v in [input, residual, original, second, indices] {
            g.add_input(v);
        }
        let two = i64::from(2f32.to_bits());
        for (i, mut n) in [
            Slices {
                input,
                normalized,
                gate,
                divisor_bits: two,
                multiplier_bits: two,
                swish: 0,
            }
            .into_node(),
            Mix {
                projection: normalized,
                input: residual,
                output: block,
                gate_first: 1,
            }
            .into_node(),
            UpdatePorts {
                original,
                block,
                gates: gate,
                other: Some(second),
                output,
                order: 3,
            }
            .into_node(),
            Visibility { indices, mask }.into_node(),
        ]
        .into_iter()
        .enumerate()
        {
            n.set_id(NodeId(i as u32));
            g.insert_node(n);
        }
        let mut cast = Node::new(NodeId(4), "Cast", vec![Some(mask)], vec![visible]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        g.insert_node(cast);
        g.add_output(output);
        g.add_output(visible);
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?
    };
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn replay_checks_the_wire_contract() -> anyhow::Result<()> {
    let g = reload()?;
    assert!(plan::lowered(&g, true)?.is_some());
    assert!(admits_source(&g));
    for n in g
        .nodes()
        .values()
        .filter(|n| n.domain() == crate::drift::DRIFT_DOMAIN)
    {
        assert!(select(&g, n).is_some());
        for v in n.input_values().chain(n.output_values()) {
            let mut bad = g.clone();
            bad.value_mut(v)
                .set_layout(nxrt_ir::TensorLayout::strided(vec![
                    0;
                    g.value(v).shape().len()
                ]));
            assert!(
                select(&bad, bad.node(n.id())).is_none(),
                "{} {v:?}",
                n.op_type
            );
        }
    }
    for (op, key, value) in [
        ("StreamProjectionSlices", "divisor_bits", 0),
        ("StreamProjectionSlices", "swish", 2),
        ("StreamMix", "gate_first", -1),
        ("StreamWriteback", "order", 4),
        ("Cast", "to", 7),
    ] {
        let mut bad = g.clone();
        let id = g.nodes().values().find(|n| n.op_type == op).unwrap().id();
        bad.node_mut(id)
            .attributes_mut()
            .insert(key.into(), Attribute::Int(value));
        assert!(plan::lowered(&bad, true)?.is_none(), "{op}.{key}");
    }
    for (i, shape) in [
        (0, vec![1, 11]),
        (1, vec![2, 4]),
        (3, vec![1, 8]),
        (4, vec![1, 1, 5]),
    ] {
        let mut bad = g.clone();
        bad.value_mut(g.inputs()[i]).set_shape(static_shape(shape));
        assert!(plan::lowered(&bad, true)?.is_none(), "input {i}");
    }
    let mut bad = g.clone();
    bad.set_opset_import(crate::drift::DRIFT_DOMAIN, 2);
    assert!(plan::lowered(&bad, true)?.is_none());
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "fusion-ablation"))]
#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_stream_and_visibility_replay() -> anyhow::Result<()> {
    let g = reload()?;
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let device = Device::open_device(backend.primitive_api.clone(), 0)?;
    let before = plan::DISCOVERIES.with(|v| v.get());
    let exe = crate::drift::graph::compile(&device, &g)?;
    assert_eq!(plan::DISCOVERIES.with(|v| v.get()), before);
    let mut data = vec![
        vec![0.; 12],
        vec![2.; 8],
        vec![1.; 16],
        vec![3.; 4],
        [0u32, 2, 2]
            .into_iter()
            .flat_map(|i| [f32::from_bits(i), 0.])
            .collect(),
        vec![0.; 16],
        vec![0.; 4],
    ];
    crate::drift::tests::decoder_block::host_run(&exe, &mut data, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(data[5], [5.; 16]);
    assert_eq!(data[6], [1., 0., 1., 0.]);
    Ok(())
}
