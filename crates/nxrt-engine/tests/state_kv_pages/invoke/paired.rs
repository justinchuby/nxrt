//! A hand-authored standard Attention, independent of native lowering.
use super::*;
use nxrt_ir::{Dim, Node, NodeId, static_shape};
use nxrt_session::state::{SlotBinding, StateSlots, TensorKvBinding};

fn fused(owner: KvOwner, tap: bool) -> (Graph, TensorKvBinding<'static>) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let past = Dim::Symbolic(g.intern_symbol("past"));
    let next = Dim::Symbolic(g.intern_symbol("next"));
    let t = Dim::Symbolic(g.intern_symbol("rows"));
    let mut port = |name: &str, length| {
        let mut shape = static_shape([1, 1, 1, 2]);
        shape[2] = length;
        g.create_named_value(name, DataType::Float32, shape)
    };
    let [pk, pv] = ["x", "z"].map(|n| port(n, past));
    let [nk, nv] = ["a", "b"].map(|n| port(n, next));
    let [q, k, v, y] = ["q", "k", "v", "y"].map(|n| port(n, t));
    let extra = tap.then(|| port("tap", next));
    g.set_inputs(vec![pv, q, pk, k, v]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, nk, nv],
    ));
    g.set_outputs(vec![nv, y, nk]);
    if let Some(id) = extra {
        g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(nk)], vec![id]));
        g.add_output(id);
    }
    (
        g,
        TensorKvBinding {
            input: "bank",
            past: [pk, pv],
            present: Some(("updated", [nk, nv])),
            owner,
        },
    )
}

fn open(g: Graph, b: TensorKvBinding<'_>) -> anyhow::Result<InvocationSession> {
    Ok(InvocationSession::from_tensor_kv(
        g,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[b],
    )?)
}

#[test]
fn optional_ports_preserve_standard_attention_versions() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, recognize_kv};
    let capacity = 8.try_into()?;
    let (g, binding) = fused(KvOwner::dense(capacity), false);
    let node = g.value(g.outputs()[1]).producer().unwrap();
    let past = binding.past;
    let mut feedback = KvBinding {
        past,
        present: binding.present.map(|(_, pair)| pair),
        capacity,
    };
    for append in [true, false] {
        let mut graph = g.clone();
        if !append {
            let q = graph.inputs()[1];
            let y = graph.outputs()[1];
            graph.set_node_inputs(node, vec![Some(q), Some(past[0]), Some(past[1])]);
            graph.set_node_outputs(node, vec![Some(y)]);
            graph.set_inputs(vec![q, past[0], past[1]]);
            graph.set_outputs(vec![y]);
            feedback.present = None;
        }
        let original = recognize_kv(&graph, &[feedback]).expect("compact ports");
        let inputs = graph.node(node).inputs();
        let outputs = graph.node(node).outputs();
        let pad = |ni, no| {
            let mut padded = graph.clone();
            let mut ins = inputs.to_vec();
            let mut outs = outputs.to_vec();
            ins.resize(ni, None);
            outs.resize(no, None);
            padded.set_node_inputs(node, ins);
            padded.set_node_outputs(node, outs);
            padded
        };
        for ni in inputs.len()..=7 {
            for no in outputs.len()..=4 {
                let padded = pad(ni, no);
                let proof = recognize_kv(&padded, &[feedback])
                    .unwrap_or_else(|| panic!("append={append}, {ni} inputs, {no} outputs"));
                assert_eq!(proof.operations(), original.operations());
                assert_eq!(padded.node(node).inputs().len(), ni);
                assert_eq!(padded.node(node).outputs().len(), no);
            }
        }
        for mode in -1..=4 {
            let mut padded = pad(7, 4);
            padded.node_mut(node).attributes_mut().insert(
                "qk_matmul_output_mode".into(),
                nxrt_ir::Attribute::Int(mode),
            );
            let proof = recognize_kv(&padded, &[feedback]);
            if (0..=3).contains(&mode) {
                assert_eq!(proof.unwrap().operations(), original.operations());
            } else {
                assert!(proof.is_none());
            }
        }
        for precision in [0, 1, 10, 11, 16] {
            let mut padded = pad(7, 4);
            padded.node_mut(node).attributes_mut().insert(
                "softmax_precision".into(),
                nxrt_ir::Attribute::Int(precision),
            );
            let proof = recognize_kv(&padded, &[feedback]);
            if precision == 1 {
                assert_eq!(proof.unwrap().operations(), original.operations());
            } else {
                assert!(proof.is_none());
            }
        }
        assert!(recognize_kv(&pad(8, 4), &[feedback]).is_none());
        assert!(recognize_kv(&pad(7, 5), &[feedback]).is_none());
        // A single past lane cannot denote either a read or an append.
        let mut partial = pad(7, 4);
        let mut ins = partial.node(node).inputs().to_vec();
        ins[4] = None;
        ins[5] = Some(past[1]);
        partial.set_node_inputs(node, ins);
        assert!(recognize_kv(&partial, &[feedback]).is_none());
    }
    Ok(())
}

#[test]
fn serialized_optional_ports_keep_causal_alignment_and_mask_on_pages() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(6)?));
    let (mut graph, mut binding) = fused(owner, false);
    let id = graph.value(graph.outputs()[1]).producer().unwrap();
    let mask = graph.create_named_value("mask", DataType::Bool, static_shape([1, 1, 2, 3]));
    graph.add_input(mask);
    let mut inputs = graph.node(id).inputs().to_vec();
    inputs[3] = Some(mask);
    inputs.push(None);
    graph.set_node_inputs(id, inputs);
    let mut outputs = graph.node(id).outputs().to_vec();
    outputs.push(None);
    graph.set_node_outputs(id, outputs);
    for (attr, value) in [
        ("is_causal", 1),
        ("qk_matmul_output_mode", 3),
        ("softmax_precision", 1),
    ] {
        graph
            .node_mut(id)
            .attributes_mut()
            .insert(attr.into(), nxrt_ir::Attribute::Int(value));
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let id = graph.value(graph.outputs()[1]).producer().unwrap();
    assert_eq!(graph.node(id).inputs().get(6), Some(&None));
    assert_eq!(graph.node(id).outputs().get(3), Some(&None));
    // Reloading creates a fresh ID space. Port order is the fixture contract.
    binding.past = [graph.inputs()[2], graph.inputs()[0]];
    binding.present = Some(("updated", [graph.outputs()[2], graph.outputs()[0]]));
    let mut reference = binding.clone();
    reference.owner = KvOwner::dense(8.try_into()?);
    let mut dense = open(graph.clone(), reference)?;
    let mut paged = open(graph, binding)?;
    assert!(paged.row_provider().is_some());
    for session in [&mut dense, &mut paged] {
        let prior = session.initial(
            "bank",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
                Tensor::from_f32(&[1, 1, 1, 2], &[2., 1.])?,
            ],
        )?;
        let chunk = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
        let v = Tensor::from_f32(&chunk.shape, &[4., 1., 12., 1.])?;
        let keep = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 3], &[0, 1, 1, 1, 0, 1])?;
        let result = session.invoke(
            &[("q", &chunk), ("k", &chunk), ("v", &v), ("mask", &keep)],
            &[("bank", &prior)],
        )?;
        // First query sees the middle key only. The second sees both ends.
        assert_eq!(result.tensor("y")?.to_vec_f32(), [4., 1., 7., 1.]);
        assert_eq!(result.state("updated")?.history()?.length, 3);
        assert_eq!(prior.history()?.length, 1);
    }
    assert!(!paged.has_tensor_projection());
    assert_eq!(counts.calls(), (1, 0, 1));
    Ok(())
}

#[test]
fn standard_attention_binds_one_row_per_distinct_operand() -> anyhow::Result<()> {
    for roles in [[0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 0, 0]] {
        let counts = StoreCounts::chunks();
        let (mut graph, binding) = fused(
            KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?)),
            false,
        );
        let ports = [graph.inputs()[1], graph.inputs()[3], graph.inputs()[4]];
        for (i, &role) in roles.iter().enumerate() {
            if i != role {
                graph.replace_all_uses(ports[i], ports[role]);
                graph.retain_inputs(|id| id != ports[i]);
            }
        }
        let mut reference = binding.clone();
        reference.owner = KvOwner::dense(8.try_into()?);
        let mut dense = open(graph.clone(), reference)?;
        let mut paged = open(graph, binding)?;
        assert!(paged.row_provider().is_some(), "{roles:?}");
        let a = paged.empty("bank")?;
        let b = dense.empty("bank")?;
        let tensors = [[1., 2., 3., 4.], [0., 1., -2., 1.], [7., 8., 9., -1.]]
            .map(|x| Tensor::from_f32(&[1, 1, 2, 2], &x).unwrap());
        let feeds = ["q", "k", "v"]
            .into_iter()
            .zip(&tensors)
            .enumerate()
            .filter_map(|(i, arg)| (i == roles[i]).then_some(arg))
            .collect::<Vec<_>>();
        let got = paged.invoke(&feeds, &[("bank", &a)])?;
        let want = dense.invoke(&feeds, &[("bank", &b)])?;
        assert!(!paged.has_tensor_projection());
        assert_eq!(counts.calls(), (1, 0, 1));
        for (actual, expected) in got
            .tensor("y")?
            .to_vec_f32()
            .into_iter()
            .zip(want.tensor("y")?.to_vec_f32())
        {
            assert!(
                (actual - expected).abs() < 2e-5,
                "{roles:?}: {actual} vs {expected}"
            );
        }
        let [key, value] = got.state("updated")?.export()?;
        assert_eq!(key.to_vec_f32(), tensors[roles[1]].to_vec_f32());
        assert_eq!(value.to_vec_f32(), tensors[roles[2]].to_vec_f32());
    }
    Ok(())
}

#[test]
fn fused_attention_claims_one_node_or_keeps_extra_tensor_consumers() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(2.try_into()?, counts.observe(pool(10)?));
    let (g, b) = fused(owner.clone(), false);
    let mut direct = open(g, b)?;
    assert!(direct.row_provider().is_some());
    assert_eq!(direct.inputs().len(), 4);
    assert_eq!(direct.outputs().len(), 2);
    let empty = direct.empty("bank")?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let k = Tensor::from_f32(&q.shape, &[1., 2.])?;
    let v = Tensor::from_f32(&q.shape, &[3., 4.])?;
    let feeds = [("q", &q), ("k", &k), ("v", &v)];
    let (i, e, a) = counts.calls();
    let first = direct.invoke(&feeds, &[("bank", &empty)])?;
    assert_eq!(counts.calls(), (i, e, a + 1));
    assert_eq!(first.tensor("y")?.to_vec_f32(), [3., 4.]);
    let (g, b) = fused(owner, true);
    let mut tapped = open(g, b)?;
    assert!(tapped.row_provider().is_none());
    let second = tapped.invoke(&feeds, &[("bank", first.state("updated")?)])?;
    assert_eq!(second.tensor("tap")?.to_vec_f32(), [1., 2., 1., 2.]);
    let full = second.state("updated")?;
    let [keys, values] = full.export()?;
    assert_eq!(keys.to_vec_f32(), [1., 2., 1., 2.]);
    assert_eq!(values.to_vec_f32(), [3., 4., 3., 4.]);
    let before = counts.calls();
    assert!(direct.invoke(&feeds, &[("bank", full)]).is_err());
    assert_eq!(counts.calls(), before);
    assert_eq!(empty.history()?.length, 0);
    Ok(())
}

#[test]
fn paired_slots_fork_and_publish_only_an_accepted_prefix() -> anyhow::Result<()> {
    let owner = KvOwner::with_store(4.try_into()?, Arc::new(pool(10)?));
    let (g, b) = fused(owner, false);
    let mut bound = open(g, b)?.bind_slots(&[SlotBinding {
        slot: "shared",
        input: "bank",
        successor: Some("updated"),
    }])?;
    let head = StateSlots::start(&[("shared", bound.session().empty("bank")?)])?;
    let base = head.pin()?;
    let branch = base.fork();
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let k = Tensor::from_f32(&q.shape, &[1., 2., 3., 4.])?;
    let v = Tensor::from_f32(&q.shape, &[5., 6., 7., 8.])?;
    let feeds = [("q", &q), ("k", &k), ("v", &v)];
    let version = branch.version()?;
    drop(bound.stage_append_chunk(branch.reserve(&version)?, &feeds)?);
    assert_eq!(branch.version()?, version);
    let committed = bound
        .stage_append_chunk(branch.reserve(&version)?, &feeds)?
        .publish(1.try_into()?)?;
    let [keys, values] = committed.get().get("shared")?.export()?;
    assert_eq!(keys.to_vec_f32(), [1., 2.]);
    assert_eq!(values.to_vec_f32(), [5., 6.]);
    assert_eq!(head.version()?, *base.version());
    Ok(())
}

#[test]
fn paired_bindings_require_disjoint_roles_and_unambiguous_names() -> anyhow::Result<()> {
    let (mut g, b) = fused(KvOwner::dense(4.try_into()?), false);
    for case in 0..4 {
        let mut bad = b.clone();
        match case {
            0 => bad.input = "k",
            1 => bad.present.as_mut().unwrap().0 = "y",
            2 => bad.present.as_mut().unwrap().1.swap(0, 1),
            _ => bad.past[1] = bad.past[0],
        }
        assert!(open(g.clone(), bad).is_err());
    }
    g.add_output(b.past[0]);
    assert!(open(g, b).is_err());
    Ok(())
}

#[test]
fn both_history_lanes_bind_their_original_dimensions_before_dispatch() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(4.try_into()?, counts.observe(pool(8)?));
    let (mut g, b) = fused(owner, false);
    // Only V constrains the incoming length.
    g.value_mut(b.past[1]).set_shape(static_shape([1, 1, 2, 2]));
    let mut session = open(g, b)?;
    assert!(session.empty("bank").is_err());
    let row = || Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2]);
    let short = session.initial("bank", [row()?, row()?])?;
    let x = row()?;
    let before = counts.calls();
    assert!(
        session
            .invoke(&[("q", &x), ("k", &x), ("v", &x)], &[("bank", &short)])
            .is_err()
    );
    assert_eq!(counts.calls(), before);
    Ok(())
}

#[test]
fn a_read_only_bank_can_borrow_the_result_of_another_graph() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(4.try_into()?, counts.observe(pool(2)?));
    let (g, b) = fused(owner.clone(), false);
    let mut writer = open(g, b)?;
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[3., 7.])?;
    let written = writer.invoke(
        &[("q", &x), ("k", &x), ("v", &x)],
        &[("bank", &writer.empty("bank")?)],
    )?;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, k, v, y] = ["q", "k", "v", "y"]
        .map(|n| g.create_named_value(n, DataType::Float32, static_shape([1, 1, 1, 2])));
    g.set_inputs(vec![q, v, k]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    ));
    g.add_output(y);
    let mut reader = open(
        g,
        TensorKvBinding {
            input: "memory",
            past: [k, v],
            present: None,
            owner,
        },
    )?;
    assert!(reader.empty("memory").is_err());
    assert!(reader.row_provider().is_some());
    let before = counts.calls();
    let read = reader.invoke(&[("q", &x)], &[("memory", written.state("updated")?)])?;
    assert_eq!(read.tensor("y")?.to_vec_f32(), [3., 7.]);
    assert!(read.into_parts().1.is_empty());
    assert_eq!(counts.calls(), before);
    assert_eq!(counts.reads(), 1);
    Ok(())
}

#[test]
fn standard_causal_origin_follows_the_past_not_the_query_width() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let capacity = 8.try_into()?;
    let owner = KvOwner::with_store(capacity, counts.observe(pool(8)?));
    let (mut g, b) = fused(owner, false);
    let id = g.value(g.outputs()[1]).producer().unwrap();
    let mut shape = static_shape([1, 1, 1, 2]);
    shape[2] = Dim::Symbolic(g.intern_symbol("queries"));
    for port in [g.inputs()[1], g.outputs()[1]] {
        g.value_mut(port).set_shape(shape.clone());
    }
    g.node_mut(id)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
    let mut dense = b.clone();
    dense.owner = KvOwner::dense(capacity);
    let mut reference = open(g.clone(), dense)?;
    let mut paged = open(g, b)?;
    assert!(paged.row_provider().is_some());
    let zeros = |n| Tensor::zeros(DataType::Float32, vec![1, 1, n, 2]);
    let keys = zeros(2)?;
    let values = Tensor::from_f32(&keys.shape, &[4., 1., 12., 1.])?;
    for session in [&mut reference, &mut paged] {
        let prior = session.initial(
            "bank",
            [zeros(1)?, Tensor::from_f32(&[1, 1, 1, 2], &[2., 1.])?],
        )?;
        for n in [1, 3] {
            let q = zeros(n)?;
            let result = session.invoke(
                &[("q", &q), ("k", &keys), ("v", &values)],
                &[("bank", &prior)],
            )?;
            // At position 1, query zero sees only the prior and first new value.
            assert_eq!(
                result.tensor("y")?.to_vec_f32(),
                &[3., 1., 6., 1., 6., 1.][..2 * n]
            );
            assert_eq!(result.state("updated")?.history()?.length, 3);
            assert_eq!(prior.history()?.length, 1);
        }
    }
    assert!(!paged.has_tensor_projection());
    assert_eq!(counts.calls(), (1, 0, 2));
    Ok(())
}

#[test]
fn causal_fused_chunk_uses_step_alignment_and_keeps_its_parent() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(6)?));
    let (mut g, b) = fused(owner, false);
    let id = g.value(g.outputs()[1]).producer().unwrap();
    g.node_mut(id)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
    let mut s = open(g, b)?;
    let zeros = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let prior = s.initial("bank", [zeros, Tensor::from_f32(&[1, 1, 1, 2], &[2., 1.])?])?;
    let chunk = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let v = Tensor::from_f32(&chunk.shape, &[4., 1., 12., 1.])?;
    let y = s.invoke(
        &[("q", &chunk), ("k", &chunk), ("v", &v)],
        &[("bank", &prior)],
    )?;
    // With one previous token, query 0 sees two values, query 1 all three.
    assert_eq!(y.tensor("y")?.to_vec_f32(), [3., 1., 6., 1.]);
    assert_eq!(y.state("updated")?.history()?.length, 3);
    assert_eq!(prior.history()?.length, 1);
    assert_eq!(counts.calls(), (1, 0, 1));
    assert!(!s.has_tensor_projection());
    Ok(())
}

#[path = "paired/extents.rs"]
mod extents;
#[path = "paired/replacements.rs"]
mod replacements;

fn expose(g: &mut Graph, b: &mut TensorKvBinding<'_>, lane: usize, name: &str) {
    let field = &mut b.present.as_mut().unwrap().1[lane];
    let shape = g.value(*field).tensor_shape().unwrap().clone();
    let alias = g.create_named_value(name, DataType::Float32, shape);
    g.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(*field)],
        vec![alias],
    ));
    let mut ports = g.outputs().to_vec();
    *ports.iter_mut().find(|p| **p == *field).unwrap() = alias;
    g.set_outputs(ports);
    *field = alias;
}

#[test]
fn public_history_preserves_internal_reads_across_exports() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, KvRowRegion, recognize_kv};
    for concat in [false, true] {
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?));
        let (mut g, mut b) = fused(owner, false);
        let y = g.outputs()[1];
        let attention = g.value(y).producer().unwrap();
        let raw = b.present.unwrap().1;
        if concat {
            let q = g.inputs()[1];
            g.set_node_outputs(attention, vec![Some(y)]);
            g.set_node_inputs(attention, vec![Some(q), Some(raw[0]), Some(raw[1])]);
            for (lane, &written) in raw.iter().enumerate() {
                let mut n = Node::new(
                    NodeId(0),
                    "Concat",
                    vec![Some(b.past[lane]), Some(g.inputs()[3 + lane])],
                    vec![written],
                );
                n.attributes
                    .insert("axis".into(), nxrt_ir::Attribute::Int(2));
                g.insert_node(n);
            }
        }
        let proof = |b: &TensorKvBinding<'_>| KvBinding {
            past: b.past,
            present: Some(b.present.unwrap().1),
            capacity: 8.try_into().unwrap(),
        };
        let direct = recognize_kv(&g, &[proof(&b)]).unwrap();
        expose(&mut g, &mut b, 1, "value_alias");
        expose(&mut g, &mut b, 1, "present_value");
        expose(&mut g, &mut b, 0, "present_key");
        let pair = b.present.unwrap().1;
        if concat {
            // Read the private rows but compute full lengths from the public
            // value. The past key takes a separate Identity into Concat.
            let concat_key = g.value(raw[0]).producer().unwrap();
            extents::forward(&mut g, concat_key, 0, "old_key");
            let len = g.create_named_value("length", DataType::Int64, static_shape([1]));
            let mut shape = Node::new(NodeId(0), "Shape", vec![Some(pair[1])], vec![len]);
            shape
                .attributes
                .insert("start".into(), nxrt_ir::Attribute::Int(2));
            shape
                .attributes
                .insert("end".into(), nxrt_ir::Attribute::Int(3));
            g.insert_node(shape);
            let q = g.inputs()[1];
            g.set_node_inputs(
                attention,
                vec![
                    Some(q),
                    Some(raw[0]),
                    Some(raw[1]),
                    None,
                    None,
                    None,
                    Some(len),
                ],
            );
        }
        g.set_outputs(vec![y, pair[0], pair[1]]);
        let region = KvRowRegion::probe(&g, proof(&b)).expect("one logical append and reader");
        assert_eq!(region.plan().operations(), direct.operations());
        assert_eq!(region.nodes().len(), g.num_nodes());
        region
            .plan()
            .validate_feedback(&[("x", "present_key"), ("z", "present_value")])
            .unwrap();
        assert!(
            region
                .plan()
                .validate_feedback(&[("x", "present_value"), ("z", "present_key")])
                .is_err()
        );
        // Bind the serialized graph in reversed K,V order with y in between.
        g.set_outputs(vec![pair[1], y, pair[0]]);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
        let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        b.past = [graph.inputs()[2], graph.inputs()[0]];
        b.present = Some(("updated", [graph.outputs()[2], graph.outputs()[0]]));
        let mut session = open(graph, b)?;
        assert!(session.row_provider().is_some());
        let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
        let v = Tensor::from_f32(&q.shape, &[2., 4.])?;
        let prior = session.initial("bank", [q.clone(), v])?;
        let out = session.invoke(&[("q", &q), ("k", &q), ("v", &q)], &[("bank", &prior)])?;
        assert_eq!(out.tensor("y")?.to_vec_f32(), [1., 2.]);
        assert_eq!(prior.history()?.length, 1);
        let next = out.state("updated")?;
        assert_eq!(next.history()?.length, 2);
        assert_eq!(counts.calls(), (1, 0, 1));
        assert!(!session.has_tensor_projection());
        assert_eq!(next.export()?[1].to_vec_f32(), [2., 4., 0., 0.]);
    }
    Ok(())
}

#[test]
fn public_history_keeps_extra_outputs_and_rejects_false_updates() -> anyhow::Result<()> {
    let (mut g, mut b) = fused(KvOwner::with_store(8.try_into()?, Arc::new(pool(8)?)), true);
    expose(&mut g, &mut b, 0, "export_k");
    expose(&mut g, &mut b, 1, "export_v");
    let pair = b.present.unwrap().1;
    let mut swapped = b.clone();
    swapped.present.as_mut().unwrap().1.swap(0, 1);
    assert!(open(g.clone(), swapped).is_err());
    let mut malformed = g.clone();
    malformed
        .value_mut(pair[0])
        .set_shape(static_shape([1, 1, 99, 2]));
    assert!(open(malformed, b.clone()).is_err());
    let mut old = g.clone();
    // Same symbols on both sides make this a well-typed pass-through.
    for (id, past) in pair.into_iter().zip(b.past) {
        let shape = old.value(past).tensor_shape().unwrap().clone();
        old.value_mut(id).set_shape(shape);
        old.replace_input(old.value(id).producer().unwrap(), 0, Some(past));
    }
    assert!(open(old, b.clone()).is_err());
    let mut session = open(g, b)?;
    assert!(session.row_provider().is_none());
    let empty = session.empty("bank")?;
    let k = Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?;
    let v = Tensor::from_f32(&k.shape, &[3., 5.])?;
    let out = session.invoke(&[("q", &k), ("k", &k), ("v", &v)], &[("bank", &empty)])?;
    assert_eq!(out.tensor("tap")?.to_vec_f32(), [2., 4.]);
    let [key, value] = out.state("updated")?.export()?;
    assert_eq!(key.to_vec_f32(), [2., 4.]);
    assert_eq!(value.to_vec_f32(), [3., 5.]);
    Ok(())
}

#[test]
fn bank_admission_combines_row_counts_from_either_lane() -> anyhow::Result<()> {
    for history in 0..2 {
        for step in 0..2 {
            let (mut g, b) = fused(KvOwner::dense(8.try_into()?), false);
            // A symbolic mate cannot hide a known 7 + 2 row overflow.
            let past = b.past[history];
            let update = g.inputs()[3 + step];
            g.value_mut(past).set_shape(static_shape([1, 1, 7, 2]));
            g.value_mut(update).set_shape(static_shape([1, 1, 2, 2]));
            assert!(
                open(g.clone(), b.clone()).is_err(),
                "past={history}, step={step}"
            );
            g.value_mut(update).set_shape(static_shape([1, 1, 1, 2]));
            open(g, b)?;
        }
    }
    Ok(())
}
