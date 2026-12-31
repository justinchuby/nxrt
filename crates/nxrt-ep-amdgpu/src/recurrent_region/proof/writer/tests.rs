use super::*;
use nxrt_ir::{TensorData, static_shape};
use std::collections::HashMap;

fn constant(g: &mut Graph, dtype: DataType, dims: Vec<usize>, bytes: Vec<u8>) -> ValueId {
    let id = g.create_value(dtype, static_shape(dims.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(TensorData::from_raw(dtype, dims, bytes).into()),
    );
    id
}

fn emit(
    g: &mut Graph,
    name: &str,
    args: &[ValueId],
    dims: Vec<Dim>,
    attr: Option<(&str, Attribute)>,
) -> ValueId {
    let out = g.create_value(F32, dims);
    let mut node = Node::new(
        NodeId(0),
        name,
        args.iter().copied().map(Some).collect(),
        vec![out],
    );
    if let Some((k, v)) = attr {
        node.attributes.insert(k.into(), v);
    }
    g.insert_node(node);
    out
}
fn source(tiled: bool, rms: bool, dk: usize, dv: usize) -> Graph {
    let qwidth = 2 * dk;
    let qw = qwidth as i64;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let s = Dim::Symbolic(g.intern_symbol("seq"));
    let hv = if tiled { 4usize } else { 2usize };
    let c = 2 * qwidth + hv * dv;
    let ch = vec![1.into(), c.into(), s];
    let state = static_shape([1, hv, dk, dv]);
    let hist = static_shape([1, c, 2]);
    let gates = vec![1.into(), s, hv.into()];
    let x = g.create_value(F32, ch.clone());
    let history = g.create_value(F32, hist.clone());
    let matrix = g.create_value(F32, state.clone());
    let decay = g.create_value(F32, gates.clone());
    let beta = g.create_value(F32, gates);
    g.set_inputs(vec![x, history, matrix, decay, beta]);
    let filter = constant(&mut g, F32, vec![c, 3], vec![0; c * 3 * 4]);
    let epsilon = constant(&mut g, F32, vec![], 1e-5f32.to_le_bytes().to_vec());
    let mut shared = HashMap::new();
    let mut shape = |g: &mut Graph, dims: &[i64]| {
        *shared.entry(dims.to_vec()).or_insert_with(|| {
            constant(
                g,
                DataType::Int64,
                vec![dims.len()],
                dims.iter().flat_map(|d| d.to_le_bytes()).collect(),
            )
        })
    };
    let filter_shape = shape(&mut g, &[c as i64, 1, 3]);
    let w = g.create_value(F32, static_shape([c, 1, 3]));
    let filtered = g.create_value(F32, ch);
    let next_history = g.create_value(F32, hist);
    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(filter), Some(filter_shape)],
        vec![w],
    ));
    let mut conv = Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(x), Some(w), None, Some(history)],
        vec![filtered, next_history],
    );
    conv.attributes
        .insert("activation".into(), Attribute::String(b"silu".to_vec()));
    g.insert_node(conv);
    let token = emit(
        &mut g,
        "Transpose",
        &[filtered],
        vec![1.into(), s, c.into()],
        Some(("perm", Attribute::Ints(vec![0, 2, 1]))),
    );
    let mut norm = |g: &mut Graph, offset: i64| {
        let a = shape(g, &[offset]);
        let b = shape(g, &[offset + qw]);
        let axis = shape(g, &[-1]);
        let heads = shape(g, &[0, 0, 2, dk as i64]);
        let flat = shape(g, &[0, 0, qw]);
        let row = vec![1.into(), s, qwidth.into()];
        let split = emit(g, "Slice", &[token, a, b, axis], row.clone(), None);
        let dims = vec![1.into(), s, 2.into(), dk.into()];
        let h = emit(g, "Reshape", &[split, heads], dims.clone(), None);
        let square = emit(g, "Mul", &[h, h], dims.clone(), None);
        let reduced = vec![1.into(), s, 2.into(), 1.into()];
        let sum = emit(
            g,
            "ReduceSum",
            &[square, axis],
            reduced.clone(),
            Some(("keepdims", Attribute::Int(1))),
        );
        let add = emit(g, "Add", &[sum, epsilon], reduced.clone(), None);
        let root = emit(g, "Sqrt", &[add], reduced, None);
        let unit = emit(g, "Div", &[h, root], dims, None);
        emit(g, "Reshape", &[unit, flat], row, None)
    };
    let q = norm(&mut g, 0);
    let k = norm(&mut g, qw);
    let start = shape(&mut g, &[2 * qw]);
    let end = shape(&mut g, &[c as i64]);
    let axis = shape(&mut g, &[-1]);
    let flat = vec![1.into(), s, (hv * dv).into()];
    let mut v = emit(
        &mut g,
        "Slice",
        &[token, start, end, axis],
        flat.clone(),
        None,
    );
    if tiled {
        let tile = shape(&mut g, &[0, 0, 2, 2, dv as i64]);
        let group = shape(&mut g, &[0, 0, (hv * dv) as i64]);
        let dims = vec![1.into(), s, 2.into(), 2.into(), dv.into()];
        let vt = emit(&mut g, "Reshape", &[v, tile], dims.clone(), None);
        let vg = emit(
            &mut g,
            "Transpose",
            &[vt],
            dims,
            Some(("perm", Attribute::Ints(vec![0, 1, 3, 2, 4]))),
        );
        v = emit(&mut g, "Reshape", &[vg, group], flat.clone(), None);
    }
    let context = g.create_value(F32, flat);
    let next_matrix = g.create_value(F32, state);
    let mut core = Node::new(
        NodeId(0),
        "LinearAttention",
        [q, k, v, matrix, decay, beta].map(Some).to_vec(),
        vec![context, next_matrix],
    );
    for (k, n) in [
        ("q_num_heads", 2),
        ("kv_num_heads", 2),
        ("v_num_heads", hv as i64),
    ] {
        core.attributes.insert(k.into(), Attribute::Int(n));
    }
    core.attributes
        .insert("scale".into(), Attribute::Float(0.5));
    core.attributes.insert(
        "update_rule".into(),
        Attribute::String(b"gated_delta".to_vec()),
    );
    g.insert_node(core);
    let result_shape = shape(&mut g, &[0, 0, hv as i64, dv as i64]);
    let dims = vec![1.into(), s, hv.into(), dv.into()];
    let mut y = emit(
        &mut g,
        "Reshape",
        &[context, result_shape],
        dims.clone(),
        None,
    );
    if rms {
        let weight = constant(&mut g, F32, vec![dv], vec![0; 4 * dv]);
        y = emit(
            &mut g,
            "RMSNormalization",
            &[y, weight],
            dims,
            Some(("epsilon", Attribute::Float(0.002))),
        );
    }
    g.set_outputs(vec![next_matrix, y, next_history]);
    g.validate().unwrap();
    g
}

#[test]
fn recurrent_writers_reconstruct_state_and_shared_literals_after_reload() {
    for tiled in [false, true] {
        for rms in [false, true] {
            let mut graph = source(tiled, rms, 3, 5);
            #[cfg(feature = "fusion-ablation")]
            crate::closed::check_ablation(
                &graph,
                crate::fusion::Rules::AmdgpuFuseRecurrentRegion,
                || Box::new(Fuse),
            );
            let pair = Fuse.closed_replacements(&graph).unwrap();
            assert_eq!(pair.len(), 2, "tiled={tiled} rms={rms}");
            graph.set_opset_import(DOMAIN, 1);
            for region in pair {
                let id = region.replacement.id();
                graph.replace_node(id, region.replacement);
                for member in region.source_nodes.into_iter().filter(|&n| n != id) {
                    graph.remove_node(member);
                }
            }
            for (i, id) in graph
                .values()
                .keys()
                .collect::<Vec<_>>()
                .into_iter()
                .enumerate()
            {
                graph.value_mut(id).set_name(Some(format!("v{i}")));
            }
            graph.validate().unwrap();
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
            drop(graph);
            let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let [conv, read]: [NodeId; 2] = g.topological_order().unwrap().try_into().unwrap();
            let (c, literals) = spec(&g, g.node(conv), 1).unwrap();
            assert!(matches!(
                c,
                Spec::Conv {
                    taps: 3,
                    history: 2,
                    ..
                }
            ));
            assert_eq!(literals.len(), 1);
            let (r, literals) = spec(&g, g.node(read), 1).unwrap();
            assert_eq!(
                r,
                Spec::Readout {
                    key_heads: 2,
                    value_heads: if tiled { 4 } else { 2 },
                    d_k: 3,
                    d_v: 5,
                    scale: 0.5,
                    rms: rms.then(|| rms_norm::Spec::final_axis(0.002))
                }
            );
            assert_eq!(literals.len(), if tiled { 10 } else { 8 });
            let mut invalid = g.clone();
            invalid
                .node_mut(read)
                .attributes_mut()
                .insert("key_heads".into(), Attribute::Int(0));
            assert!(spec(&invalid, invalid.node(read), 1).is_err());
            assert!(spec(&invalid, invalid.node(conv), 1).is_err());
            let mut bad = g.clone();
            bad.node_mut(read)
                .attributes_mut()
                .insert("shape_inputs".into(), Attribute::Ints(vec![i64::MAX; 16]));
            assert!(spec(&bad, bad.node(read), 1).is_err());
            let mut escaped = g.clone();
            escaped.add_output(g.node(conv).outputs()[0].unwrap());
            assert!(spec(&escaped, escaped.node(conv), 1).is_err());
            assert!(spec(&escaped, escaped.node(read), 1).is_err());
            g.set_initializer(
                literals[0].value,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![1], 99i64.to_le_bytes().to_vec())
                        .into(),
                ),
            );
            assert!(spec(&g, g.node(read), 1).is_err());
        }
    }
}

mod packed;
