//! The cache consumes projections inside the graph. Only the hidden vectors,
//! visibility and the previous version cross the public boundary.
use super::*;
use crate::functional::{WeightOrientation, linear};
use nxrt_ir::{
    TensorData,
    state::{KvFeedback, expand_kv, recognize_kv},
};

fn component(encoding: StateEncoding) -> Result<ComponentArtifact> {
    let mut g = builder();
    let b = g.symbol("batch")?;
    let p = g.symbol("past")?;
    let t = g.symbol("tokens")?;
    let past = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: b,
            heads: NonZeroUsize::MIN,
            key_width: NonZeroUsize::MIN,
            value_width: NonZeroUsize::new(2).unwrap(),
            capacity: NonZeroUsize::new(4).unwrap(),
        },
        p,
    )?;
    let x = g.input("hidden", DataType::Float32, vec![b, t, 2.into()])?;
    let mut op = g.ops();
    let mut weight = |dims: &[usize], data: &[f32]| {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        ))
    };
    let wq = weight(&[2, 2], &[1., 0., 0., 1.])?;
    let wk = weight(&[2, 1], &[1., 0.])?;
    let wv = weight(&[2, 2], &[0., 1., 2., 0.])?;
    let bias = weight(&[2], &[1., -1.])?;
    let mut project = |w, bias, orientation, heads, width| -> Result<Value> {
        let z = linear(&mut op, &x, w, bias, orientation)?;
        let z = op.reshape_to(&z, &[0, 0, heads, width])?;
        op.transpose(&z, &[0, 2, 1, 3])
    };
    let q = project(&wq, None, WeightOrientation::OutputInput, 2, 1)?;
    let k = project(&wk, None, WeightOrientation::InputOutput, 1, 1)?;
    let v = project(&wv, Some(&bias), WeightOrientation::OutputInput, 1, 2)?;
    let next = op.kv_append(&past, &k, &v)?;
    let mask = g.kv_visibility_input("visible", &q, &next)?;
    let context = g.ops().kv_attention(&q, &next, Some(&mask))?;
    g.output("context", &context)?;
    g.kv_output(&past, &next)?;
    g.finish_component_with_encoding(encoding)
}

fn graph(encoding: StateEncoding) -> Result<Graph> {
    Ok(component(encoding)?.into_parts().0)
}

fn feedback(g: &Graph) -> KvFeedback {
    KvFeedback {
        past: g.inputs()[..2].try_into().unwrap(),
        present: g.outputs()[1..].try_into().unwrap(),
        capacity: NonZeroUsize::new(4).unwrap(),
    }
}

#[test]
fn projected_attention_guards_hidden_rows_across_reload_and_session_handoff() -> Result<()> {
    let portable = graph(StateEncoding::Portable)?;
    let binding = feedback(&portable);
    let explicit = graph(StateEncoding::ExperimentalV1)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&explicit)).unwrap();
    let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let weights = || Arc::new(WeightStore::new());
    let mut a = cpu().build_state_graph(loaded, weights()).unwrap();
    let mut b = cpu()
        .build_kv_graph(portable, weights(), &[binding])
        .unwrap();
    let mut plain = session(expand_kv(explicit).unwrap().0);
    let tensor = |shape: &[usize], data: &[f32]| Tensor::from_f32(shape, data).unwrap();
    let bools =
        |shape: Vec<usize>, data: &[u8]| Tensor::from_raw(DataType::Bool, shape, data).unwrap();
    let mut k = tensor(&[2, 1, 0, 1], &[]);
    let mut v = tensor(&[2, 1, 0, 2], &[]);
    for p in [0, 2] {
        let x = tensor(&[2, 2, 2], &[1., 2., 3., 4., -1., 0., 0., -2.]);
        let visible = (0..4)
            .flat_map(|i| (0..p + 2).map(move |j| u8::from(j <= p + i % 2)))
            .collect::<Vec<_>>();
        let mask = bools(vec![2, 1, 2, p + 2], &visible);
        let feeds = [
            ("past_key_values.0.key", &k),
            ("past_key_values.0.value", &v),
            ("hidden", &x),
            ("visible", &mask),
        ];
        let expected = plain.run(&feeds).unwrap();
        let results = [a.run(&feeds).unwrap(), b.run(&feeds).unwrap()];
        for y in &results {
            assert_eq!(y[0].shape, [2, 2, 2, 2]);
            for (actual, want) in y[0].to_vec_f32().iter().zip(expected[0].to_vec_f32()) {
                assert!((actual - want).abs() < 2e-5);
            }
            for i in 1..=2 {
                assert_eq!(y[i].as_bytes(), expected[i].as_bytes());
            }
            if p == 0 {
                assert_eq!(y[1].to_vec_f32(), [1., 3., -1., 0.]);
                assert_eq!(y[2].to_vec_f32(), [3., 1., 5., 5., 1., -3., -1., -1.]);
                assert_eq!(&y[0].to_vec_f32()[..2], &[3., 1.]);
            }
        }
        let bad = bools(vec![2, 1, 2, p + 2], &vec![0; visible.len()]);
        let mut invalid = feeds;
        invalid[3].1 = &bad;
        assert!(a.run(&invalid).is_err());
        let short_mask = bools(vec![2, 1, 2, 1], &[1; 4]);
        invalid[3].1 = &short_mask;
        assert!(a.run(&invalid).is_err());
        let wrong = tensor(&[2, 2, 1], &[0.; 4]);
        invalid = feeds;
        invalid[2].1 = &wrong;
        assert!(b.run(&invalid).is_err());
        k = results[p / 2][1].clone();
        v = results[p / 2][2].clone();
    }
    let x = tensor(&[2, 1, 2], &[0.; 4]);
    let mask = bools(vec![2, 1, 1, 5], &[1; 10]);
    let feeds = [
        ("past_key_values.0.key", &k),
        ("past_key_values.0.value", &v),
        ("hidden", &x),
        ("visible", &mask),
    ];
    for s in [&mut a, &mut b] {
        assert!(s.run(&feeds).unwrap_err().to_string().contains("capacity"));
    }
    Ok(())
}

#[test]
fn projection_proof_declines_stale_transpose_even_with_plausible_tensor_annotations() -> Result<()>
{
    for encoding in [StateEncoding::Portable, StateEncoding::ExperimentalV1] {
        let mut g = graph(encoding)?;
        let transpose = g
            .nodes()
            .iter()
            .find(|(_, node)| node.op_type == "Transpose")
            .unwrap()
            .0;
        g.node_mut(transpose)
            .attributes_mut()
            .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 1, 2, 3]));
        match encoding {
            StateEncoding::Portable => assert!(recognize_kv(&g, &[feedback(&g)]).is_none()),
            StateEncoding::ExperimentalV1 => {
                assert!(expand_kv(g).unwrap_err().contains("projection"))
            }
        }
    }
    Ok(())
}

#[test]
fn overridable_split_vector_cannot_prove_token_count() -> Result<()> {
    for encoding in [StateEncoding::Portable, StateEncoding::ExperimentalV1] {
        let mut g = graph(encoding)?;
        let vector = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Reshape")
            .unwrap()
            .inputs()[1]
            .unwrap();
        g.value_mut(vector).set_name(Some("runtime_split".into()));
        g.add_input(vector);
        match encoding {
            StateEncoding::Portable => assert!(recognize_kv(&g, &[feedback(&g)]).is_none()),
            StateEncoding::ExperimentalV1 => {
                assert!(expand_kv(g).unwrap_err().contains("projection"))
            }
        }
    }
    Ok(())
}

#[test]
fn mask_uses_the_same_graph_and_version_as_the_query() -> Result<()> {
    let mut g = builder();
    let past = g.symbol("past")?;
    let cache = g.kv_input("kv", 0, spec(), past)?;
    let mut foreign = builder();
    let q = foreign.input("query", DataType::Float32, vec![1.into(); 4])?;
    assert!(g.kv_visibility_input("mask", &q, &cache).is_err());
    let q = g.input("query", DataType::Float32, vec![1.into(); 4])?;
    let mask = g.kv_visibility_input("mask", &q, &cache)?;
    let next = g.ops().kv_append(&cache, &q, &q)?;
    assert!(g.ops().kv_attention(&q, &next, Some(&mask)).is_err());
    Ok(())
}

#[test]
fn projection_expansion_keeps_aliases_and_rejects_inconsistent_feedback() -> Result<()> {
    let explicit = component(StateEncoding::ExperimentalV1)?;
    let (g, mut groups) = explicit.into_parts();
    groups[0].ports.reverse();
    let explicit = ComponentArtifact::from_parts(g, groups);
    let bindings = explicit.kv_feedback()?;
    let expected = feedback(explicit.graph());
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].past, expected.past);
    assert_eq!(bindings[0].present, expected.present);
    assert_eq!(bindings[0].capacity, expected.capacity);
    let (portable, plan) = explicit.expand_kv()?;
    assert_eq!(plan.operations().len(), 3);
    assert!(recognize_kv(portable.graph(), &portable.kv_feedback()?).is_some());
    assert!(portable.expand_kv().is_err());

    for (case, reason) in [
        "capacity",
        "bounds",
        "role",
        "append semantics",
        "incomplete",
    ]
    .iter()
    .enumerate()
    {
        let (graph, mut groups) = component(StateEncoding::ExperimentalV1)?.into_parts();
        let group = &mut groups[0];
        match case {
            0 => {
                for p in &mut group.ports {
                    p.maximum_extent = Some(9);
                }
            }
            1 => group.ports[0].maximum_extent = None,
            2 => group.ports[1].role = group.ports[0].role,
            3 => group.update = Some(StateUpdate::Replace),
            _ => group.ports[1].layer = Some(1),
        }
        let err = ComponentArtifact::validate_graph("block", &graph, &groups).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
        assert!(
            ComponentArtifact::from_parts(graph, groups)
                .expand_kv()
                .is_err()
        );
    }
    Ok(())
}
