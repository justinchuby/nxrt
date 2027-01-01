//! Exercise the actual post-binding revision. No source IDs, plan, staged
//! counters or primitive handles cross this serialization boundary.
use super::*;
mod controls;

pub(in crate::drift) fn bound(source: Graph, expected: &str) -> anyhow::Result<Graph> {
    bound_with_inputs(source, expected, &[])
}

pub(in crate::drift) fn bound_with_inputs(
    source: Graph,
    expected: &str,
    feeds: &[&[u8]],
) -> anyhow::Result<Graph> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select a Metal backend for {expected} replay"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let device = Device::open_device(backend.primitive_api.clone(), 0)?;
    let info = device.info()?;
    let subgroup = info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let limit = crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT;
    let baseline = controls::check(&backend.primitive_api, &source, expected, limit, feeds)?;
    let bytes = {
        let api = Api {
            ablation: device.api().ablation.staged(),
            ..device.api().clone()
        };
        let prepared = prepare::prepare(&api, &info, subgroup, &source)?;
        let plan = plan::discover(prepared.as_ref(), &info, subgroup, &[], &api)?;
        if matches!(expected, "GroupSwish" | "ResizeConv") {
            let frozen = plan.program.graph();
            anyhow::ensure!(
                frozen.nodes().values().any(|node| node.op_type == expected
                    && matches!(fixed::select(frozen, node), Some(fixed::Kernel::Spatial(_)))),
                "expected a typed {expected} before binding any Metal ports"
            );
        }
        let mut builder = device.builder()?;
        let inputs = bindings::bind(&plan.layout, &mut builder, &|_| false, limit, None)?;
        let mut graph = emission::lower(plan, inputs, builder, &info, limit, &api)?
            .revision
            .into_owned();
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
        "expected {expected} after binding, got {ops:?}"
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
    // Exercise the actual compiler entry. Fixture execution below uses a
    // different device and can also exercise lazy binding or row validation.
    let before = plan::DISCOVERIES.with(|n| n.get());
    controls::reload(&device, &graph, expected, limit, feeds, baseline)?;
    anyhow::ensure!(
        plan::DISCOVERIES.with(|n| n.get()) == before,
        "rediscovered {expected} after deserialization: {ops:?}"
    );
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
    let g = bound(g, "ConvChannelParts")?;
    let backend = crate::Backend::load(std::path::Path::new(
        &std::env::var_os(crate::BACKEND_PATH).unwrap(),
    ))?;
    let device = Device::open_device(backend.primitive_api.clone(), 0)?;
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
