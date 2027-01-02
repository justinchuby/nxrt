//! Exercise the private revision before binding. No source IDs, plan, staged
//! counters or primitive handles cross this serialization boundary.
use super::*;
mod controls;

pub(super) fn runs() -> Option<usize> {
    let n = std::env::var_os("NXRT_DRIFT_REPLAY_RUNS")?;
    let n: usize = n
        .to_str()
        .unwrap()
        .parse()
        .expect("positive replay run count");
    assert!((1..=10000).contains(&n));
    Some(n)
}

pub(in crate::drift) fn planned(source: Graph, expected: &str) -> anyhow::Result<Graph> {
    planned_with_inputs(source, expected, &[])
}

pub(in crate::drift) fn planned_with_inputs(
    source: Graph,
    expected: &str,
    feeds: &[&[u8]],
) -> anyhow::Result<Graph> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select a Metal backend for {expected} replay"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let device = Device::open_device(backend.primitive_api.clone(), 0)?;
    let limit = crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT;
    let baseline = controls::check(&backend.primitive_api, &source, expected, limit, feeds)?;
    let graph = round_trip(source, expected, &device)?;
    // Exercise the actual compiler entry. Fixture execution below uses a
    // different device and can also exercise lazy binding or row validation.
    let before = plan::DISCOVERIES.with(|n| n.get());
    controls::reload(&device, &graph, expected, limit, feeds, baseline)?;
    anyhow::ensure!(
        plan::DISCOVERIES.with(|n| n.get()) == before,
        "rediscovered {expected} after deserialization"
    );
    Ok(graph)
}

// Affine ports include packed words and odd-length narrow buffers. Execute
// the actual typed kernel in every arm instead of recasting them as f32.
pub(super) fn required(
    api: &Api,
    source: Graph,
    expected: &str,
    mut run: impl FnMut(Device, &Graph, &str) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    controls::required(api, &source, &mut run)?;
    let device = Device::open_device(api.clone(), 0)?;
    let graph = round_trip(source, expected, &device)?;
    let before = plan::DISCOVERIES.with(|n| n.get());
    run(device, &graph, "reload")?;
    if expected == "AffineProjection" {
        let mut limited = api.clone();
        limited.test_workgroup_limit = 4095;
        run(
            Device::open_device(limited, 0)?,
            &graph,
            "reload-small-slab",
        )?;
    }
    assert_eq!(
        before,
        plan::DISCOVERIES.with(|n| n.get()),
        "rediscovered {expected}"
    );
    Ok(())
}

fn round_trip(source: Graph, expected: &str, device: &Device) -> anyhow::Result<Graph> {
    let info = device.info()?;
    let subgroup = info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let bytes = {
        let api = Api {
            ablation: device.api().ablation.staged(),
            ..device.api().clone()
        };
        let prepared = prepare::prepare(&api, &info, subgroup, &source)?;
        if expected == "LinearAttention" {
            // Without the larger contraction, only private Q/K heads may
            // be normalized in the convolution shader.
            let separate = Api {
                ablation: api
                    .ablation
                    .staged()
                    .without_exact([crate::fusion::Rules::DriftConvLa]),
                ..api.clone()
            };
            let split = plan::discover(prepared.as_ref(), &info, subgroup, &[], &separate)?;
            let graph = split.program.graph();
            let call = graph
                .nodes()
                .values()
                .find(|n| n.op_type == "ConvChannelParts")
                .expect("split QKV convolution");
            let fixed::Kernel::Conv(conv) = fixed::select(graph, call).unwrap() else {
                unreachable!()
            };
            assert!(conv.paired_norms(graph, call, subgroup, &info).is_some());
            let mut observed = graph.clone();
            observed.add_output(call.outputs()[0].unwrap());
            assert!(
                conv.paired_norms(&observed, call, subgroup, &info)
                    .is_none()
            );
        }
        if expected == "PaddedTopK" {
            let mut exposed = prepared.as_ref().clone();
            let padded = exposed
                .nodes()
                .values()
                .find(|n| n.op_type == "Pad")
                .unwrap()
                .outputs()[0]
                .unwrap();
            exposed.add_output(padded);
            let mut limited = info;
            limited.max_workgroup_bytes = 0;
            for (source, target) in [(&exposed, &info), (prepared.as_ref(), &limited)] {
                let fallback = plan::discover(source, target, subgroup, &[], &api)?;
                let ops = fallback
                    .program
                    .graph()
                    .nodes()
                    .values()
                    .map(|n| n.op_type.as_str())
                    .collect::<Vec<_>>();
                assert!(
                    ops.contains(&"Pad") && ops.contains(&"TopK") && !ops.contains(&expected),
                    "{ops:?}"
                );
            }
        }
        let plan = plan::discover(prepared.as_ref(), &info, subgroup, &[], &api)?;
        // The source controls above already execute both binding paths.
        // Serialize before creating a builder for this plan. No emitter
        // callback may be necessary to complete a private signature.
        let mut graph = plan.program.finish()?.into_owned();
        DeadNodeElimination.run(&mut graph, &PassContext::new())?;
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?
    };
    drop(source);
    let mut graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let ops: Vec<_> = graph.nodes().values().map(|n| n.op_type.clone()).collect();
    anyhow::ensure!(
        graph
            .nodes()
            .values()
            .any(|n| n.domain() == crate::drift::DRIFT_DOMAIN
                && n.op_type == expected
                && n.attr("body").is_none()),
        "expected {expected} before binding, got {ops:?}"
    );
    anyhow::ensure!(admits_source(&graph), "rejected {expected}: {ops:?}");
    // Port layouts are binding facts. Recheck every position on the
    // reloaded call even though ONNX itself does not preserve strides.
    let calls: Vec<_> = graph
        .nodes()
        .values()
        .filter(|n| n.domain() == crate::drift::DRIFT_DOMAIN && n.op_type == expected)
        .map(|n| n.id())
        .collect();
    for id in calls {
        let node = graph.node(id);
        anyhow::ensure!(
            fixed::select(&graph, node).is_some(),
            "missing {expected} kernel"
        );
        let ports: Vec<_> = node.input_values().chain(node.output_values()).collect();
        for value in ports {
            let rank = graph.value(value).shape().len();
            let original = graph.value(value).layout.clone();
            graph
                .value_mut(value)
                .set_layout(nxrt_ir::TensorLayout::strided(vec![0; rank.max(1)]));
            anyhow::ensure!(
                fixed::select(&graph, graph.node(id)).is_none(),
                "{expected} accepted invalid strides on {value:?}"
            );
            graph.value_mut(value).set_layout(original);
        }
    }
    Ok(graph)
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_reloaded_conv_parts_preserve_slice_order() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let mut val = |dims| g.create_value(DataType::Float32, static_shape(dims));
    let [x, w, y, t] = [[1, 12, 1], [12, 1, 2], [1, 12, 1], [1, 1, 12]].map(&mut val);
    let state = g.create_value(DataType::Float32, static_shape([1, 12, 1]));
    g.add_input(x);
    g.add_input(w);
    g.insert_node(Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(x), Some(w)],
        vec![y, state],
    ));
    let mut transpose = Node::new(NodeId(1), "Transpose", vec![Some(y)], vec![t]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    g.insert_node(transpose);
    for (idx, start) in [8i64, 0, 4].into_iter().enumerate() {
        let mut args = vec![Some(t)];
        for i in [start, start + 4, -1] {
            let id = g.create_value(DataType::Int64, static_shape([1]));
            g.set_initializer(
                id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    i.to_le_bytes().to_vec(),
                ))),
            );
            args.push(Some(id));
        }
        let out = g.create_value(DataType::Float32, static_shape([1, 1, 4]));
        g.insert_node(Node::new(NodeId(2 + idx as u32), "Slice", args, vec![out]));
        g.add_output(out);
    }
    // Contract both boundaries around the same anchor. A device with
    // fewer buffer arguments must keep just the prefix, with no lost slices.
    let mut combined = g.clone();
    let wide = combined.create_value(DataType::Float32, static_shape([1, 1, 16]));
    let prefix = combined.create_value(DataType::Float32, static_shape([1, 1, 12]));
    combined.set_inputs(vec![wide, w]);
    let mut inputs = vec![Some(wide)];
    for i in [0i64, 12, -1] {
        let id = combined.create_value(DataType::Int64, static_shape([1]));
        combined.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                i.to_le_bytes().to_vec(),
            ))),
        );
        inputs.push(Some(id));
    }
    combined.insert_node(Node::new(NodeId(5), "Slice", inputs, vec![prefix]));
    let mut view = Node::new(NodeId(6), "Transpose", vec![Some(prefix)], vec![x]);
    view.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    combined.insert_node(view);
    let conv = combined.value(y).producer().unwrap();
    combined
        .node_mut(conv)
        .attributes_mut()
        .insert("dilation".into(), Attribute::Int(2));
    let history = combined.create_value(DataType::Float32, static_shape([1, 12, 2]));
    combined.set_node_outputs(conv, vec![Some(y), Some(history)]);
    combined.add_output(history);
    let g = planned(g, "ConvChannelParts")?;
    let backend = crate::Backend::load(std::path::Path::new(
        &std::env::var_os(crate::BACKEND_PATH).unwrap(),
    ))?;
    let device = Device::open_device(backend.primitive_api.clone(), 0)?;
    let mut limited = device.info()?;
    limited.max_buffer_arguments = 7;
    let fallback = plan::discover(&combined, &limited, true, &[], device.api())?;
    let frozen = fallback.program.graph();
    assert_eq!(
        frozen
            .nodes()
            .values()
            .filter(|n| n.op_type == "ConvInputPrefix")
            .count(),
        1
    );
    assert_eq!(
        frozen
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .count(),
        3
    );
    drop(fallback);
    let loaded = planned(combined, "ConvChannelParts")?;
    assert!(
        loaded
            .nodes()
            .values()
            .any(|n| n.op_type == "ConvChannelParts"
                && n.attr("input_prefix").and_then(|a| a.as_int()) == Some(1)
                && n.outputs().len() == 4)
    );
    let exec = compile(&device, &g)?;
    let mut values = vec![
        (1..=12).map(|i| i as f32).collect(),
        vec![1.; 24],
        vec![0.; 4],
        vec![0.; 4],
        vec![0.; 4],
    ];
    crate::drift::tests::decoder_block::host_run(&exec, &mut values, &[0, 1], &[2, 3, 4])?;
    for (part, start) in values[2..].iter().zip([8, 0, 4]) {
        assert_eq!(part, &values[0][start..start + 4]);
    }
    Ok(())
}
