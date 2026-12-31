use super::*;
use crate::recurrent_region::proof::paired_q8;
use nxrt_ir::{dequantize_packed::Format, gguf_functions};

fn projection(g: &mut Graph, x: ValueId, width: usize) -> ValueId {
    let [_, seq, Dim::Static(depth)] = *g.value(x).shape() else {
        panic!()
    };
    let bytes = depth / 32 * width * 34;
    let w = constant(g, DataType::Uint8, vec![bytes], vec![0; bytes]);
    let y = g.create_value(F32, vec![1.into(), seq, width.into()]);
    let body = gguf_functions::packed_mul_mat(Format::Q8_0, width as i64, depth as i64).unwrap();
    let f = nxrt_loader::build_model_function(&body, None, Default::default()).unwrap();
    g.model_functions.insert(f.key(), f);
    g.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
    let mut node = Node::new(NodeId(0), body.name, vec![Some(x), Some(w)], vec![y]);
    node.set_domain(&body.domain);
    node.overload = body.overload;
    g.insert_node(node);
    y
}

fn norm(g: &mut Graph, x: ValueId) -> ValueId {
    let scale = constant(g, F32, vec![32], vec![0; 128]);
    emit(
        g,
        "RMSNormalization",
        &[x, scale],
        g.value(x).shape().to_vec(),
        Some(("axis", Attribute::Int(-1))),
    )
}

fn fixture(ffn: bool) -> Graph {
    let mut g = source(false, true, 16, 16);
    let [conv, h, m, decay, beta] = *g.inputs() else {
        panic!()
    };
    let [next_m, core, next_h] = *g.outputs() else {
        panic!()
    };
    let seq = g.value(conv).shape()[2];
    let rows = |width: usize| vec![1.into(), seq, width.into()];
    let public = g.create_value(F32, rows(32));
    g.set_inputs(vec![public, h, m]);
    let x = if ffn { norm(&mut g, public) } else { public };
    let qkvz = projection(&mut g, x, 128);
    let ba = projection(&mut g, x, 4);
    let literal = |g: &mut Graph, values: &[i64]| {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let old=g.initializers().iter().find_map(|(&id,w)|matches!(w,WeightRef::Inline(t) if t.dtype==DataType::Int64 && t.data.as_ref()==bytes.as_slice()).then_some(id));
        old.unwrap_or_else(|| constant(g, DataType::Int64, vec![values.len()], bytes))
    };
    let slice = |g: &mut Graph, id, start, end| {
        let a = literal(g, &[start]);
        let b = literal(g, &[end]);
        let axis = literal(g, &[-1]);
        emit(
            g,
            "Slice",
            &[id, a, b, axis],
            rows((end - start) as usize),
            None,
        )
    };
    let qkv = slice(&mut g, qkvz, 0, 96);
    let z = slice(&mut g, qkvz, 96, 128);
    let shape = literal(&mut g, &[0, 0, 2, 16]);
    let z = emit(
        &mut g,
        "Reshape",
        &[z, shape],
        vec![1.into(), seq, 2.into(), 16.into()],
        None,
    );
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(qkv)], vec![conv]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    g.insert_node(transpose);
    let b = slice(&mut g, ba, 0, 2);
    let a = slice(&mut g, ba, 2, 4);
    g.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(b)], vec![beta]));
    let bias = constant(&mut g, F32, vec![2], vec![0; 8]);
    let negative = constant(&mut g, F32, vec![2], vec![0; 8]);
    let plus = emit(&mut g, "Add", &[a, bias], rows(2), None);
    let step = emit(&mut g, "Softplus", &[plus], rows(2), None);
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(step), Some(negative)],
        vec![decay],
    ));
    let gated = emit(
        &mut g,
        "SwiGLU",
        &[z, core],
        vec![1.into(), seq, 2.into(), 16.into()],
        None,
    );
    let shape = literal(&mut g, &[0, 0, 32]);
    let flat = emit(&mut g, "Reshape", &[gated, shape], rows(32), None);
    let y = projection(&mut g, flat, 32);
    if ffn {
        let mid = emit(&mut g, "Add", &[public, y], rows(32), None);
        let post = norm(&mut g, mid);
        let gate = projection(&mut g, post, 64);
        let up = projection(&mut g, post, 64);
        let product = emit(&mut g, "SwiGLU", &[gate, up], rows(64), None);
        let down = projection(&mut g, product, 32);
        let skip = emit(&mut g, "Add", &[mid, down], rows(32), None);
        let next = norm(&mut g, skip);
        g.set_outputs(vec![next, skip, next_h, next_m]);
    } else {
        g.set_outputs(vec![y, next_h, next_m]);
    }
    g.refresh_model_function_specializations();
    g.validate().unwrap();
    g
}

#[test]
fn paired_q8_survives_reload_and_rechecks_owned_ports() {
    for ffn in [false, true] {
        let mut g = fixture(ffn);
        let mut candidates = paired_q8::Fuse.closed_device_replacements(&g).unwrap();
        assert_eq!(candidates.len(), 1, "ffn={ffn}");
        #[cfg(feature = "fusion-ablation")]
        crate::closed::check_ablation(
            &g,
            crate::fusion::Rules::AmdgpuFusePairedRecurrentQ8,
            || Box::new(paired_q8::Fuse),
        );
        let pair = candidates.pop().unwrap();
        assert_eq!(
            pair.packed_members
                .iter()
                .map(|m| m.replacement_weight_input)
                .collect::<Vec<_>>(),
            [3, 4, 5]
        );
        let mut regions = crate::residual_rms::Fuse.closed_replacements(&g).unwrap();
        assert_eq!(regions.len(), if ffn { 2 } else { 0 });
        regions.push(pair.region);
        g.set_opset_import(DOMAIN, 1);
        for region in regions {
            let id = region.replacement.id();
            g.replace_node(id, region.replacement);
            for member in region.source_nodes.into_iter().filter(|&n| n != id) {
                g.remove_node(member);
            }
        }
        for (i, id) in g
            .values()
            .keys()
            .collect::<Vec<_>>()
            .into_iter()
            .enumerate()
        {
            g.value_mut(id).set_name(Some(format!("v{i}")));
        }
        g.validate().unwrap();
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
        drop(g);
        let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
        let n = g.nodes().values().find(|n| paired_q8::matches(n)).unwrap();
        let id = n.id();
        assert!(!n.has_runtime_artifact());
        paired_q8::check(&g, n, 1).unwrap();
        assert!(paired_q8::check(&g, n, 2).is_err());
        paired_q8::assert_plan(&g, n);
        let corridor = paired_q8::corridor(&g);
        assert_eq!(corridor.is_some(), ffn);
        if let Some(c) = corridor {
            assert_eq!(c.ffn_width, 64);
            assert_eq!(
                g.nodes()
                    .values()
                    .filter(|node| c.ingress_spec(&g, node).unwrap().is_some())
                    .count(),
                1
            );
            assert_eq!(
                g.nodes()
                    .values()
                    .filter(|node| c.residual_spec(&g, node, 1).unwrap().is_some())
                    .count(),
                2
            );
            let mut changed = g.clone();
            changed.set_outputs(vec![
                g.outputs()[1],
                g.outputs()[0],
                g.outputs()[2],
                g.outputs()[3],
            ]);
            assert!(paired_q8::check(&changed, changed.node(id), 1).is_err());
        }
        for weight in &n.inputs()[3..6] {
            let w = weight.unwrap();
            let dims = g.initializer(w).unwrap().dims().to_vec();
            let mut short = g.clone();
            short.set_initializer(
                w,
                WeightRef::Inline(TensorData::from_raw(DataType::Uint8, dims, vec![0]).into()),
            );
            assert!(paired_q8::check(&short, short.node(id), 1).is_err());
        }
        let mut wrong = g.clone();
        wrong.replace_input(id, 3, n.inputs()[4]);
        assert!(paired_q8::check(&wrong, wrong.node(id), 1).is_err());
        let mut stale = g.clone();
        stale
            .node_mut(id)
            .attributes_mut()
            .insert("scale".into(), Attribute::Float(f32::NAN));
        assert!(paired_q8::check(&stale, stale.node(id), 1).is_err());
        let first = n.inputs()[12].unwrap();
        g.set_initializer(
            first,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 999i64.to_le_bytes().to_vec())
                    .into(),
            ),
        );
        assert!(paired_q8::check(&g, g.node(id), 1).is_err());
    }
}
