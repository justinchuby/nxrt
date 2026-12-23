use super::*;
use nxrt_ir::state::{KvRowRegion, encode_kv, expand_kv, inspect_kv, recognize_kv};

fn bank(width: usize, encoding: StateEncoding) -> Result<ComponentArtifact> {
    let mut g = builder();
    let b = g.symbol("batch")?;
    let t = g.symbol("count")?;
    let spec = KvSpec {
        batch: b,
        heads: nz(2),
        capacity: nz(4),
        value_width: nz(width),
        ..spec()
    };
    let bank = g.indexed_kv_input("bank", 0, spec, StateAliasing::Forbidden)?;
    let k = g.input("k", DataType::Float32, vec![b, 2.into(), t, 1.into()])?;
    let v = g.input("v", DataType::Float32, vec![b, 2.into(), t, width.into()])?;
    let positions = g.input("slots", DataType::Int64, vec![b, t])?;
    let next = g
        .ops()
        .kv_indexed_update_positions(&bank, &k, &v, &positions)?;
    g.kv_output(&bank, &next)?;
    g.finish_component_with_encoding(encoding)
}

fn reload(g: &Graph) -> Graph {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(g)).unwrap();
    nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap()
}

#[test]
fn positions_match_serialized_and_expanded_writes_with_distinct_widths() -> Result<()> {
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let weights = Arc::new(WeightStore::new());
    for width in [1, 3] {
        let portable = bank(width, StateEncoding::Portable)?;
        let feedback = portable.kv_feedback()?;
        let graph = portable.graph();
        let plan = recognize_kv(graph, &feedback).expect("paired whole-row scatter");
        assert!(matches!(
            plan.operations(),
            [
                KvOp::Import { .. },
                KvOp::Update {
                    write: KvWrite::Positions { .. },
                    ..
                }
            ]
        ));
        assert!(
            KvRowRegion::probe(graph, Some(feedback[0]))
                .unwrap()
                .is_none()
        );
        let explicit = bank(width, StateEncoding::ExperimentalV1)?;
        assert!(!explicit.graph().nodes().values().any(|n| matches!(
            n.op_type.as_str(),
            "Expand" | "Unsqueeze" | "Shape" | "ScatterElements"
        )));
        assert!(explicit.graph().initializers().is_empty());
        let loaded = reload(explicit.graph());
        assert!(KvRowRegion::probe(&loaded, None).unwrap().is_none());
        let (expanded, _) = explicit.expand_kv()?;
        let expanded_feedback = expanded.kv_feedback()?;
        assert_eq!(
            expanded
                .graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "Expand")
                .count(),
            if width == 1 { 1 } else { 2 }
        );
        let reloaded = reload(graph);
        let binding = nxrt_ir::state::KvFeedback {
            past: reloaded.inputs()[..2].try_into().unwrap(),
            present: reloaded.outputs().try_into().unwrap(),
            capacity: feedback[0].capacity,
        };
        let mut plain = session(reload(expanded.graph()));
        let mut guarded = [
            cpu().build_state_graph(loaded, weights.clone()).unwrap(),
            cpu()
                .build_kv_graph(reloaded, weights.clone(), &[binding])
                .unwrap(),
            cpu()
                .build_kv_graph(graph.clone(), weights.clone(), &feedback)
                .unwrap(),
            cpu()
                .build_kv_graph(
                    expanded.graph().clone(),
                    weights.clone(),
                    &expanded_feedback,
                )
                .unwrap(),
        ];
        let keys = (0..16).map(|i| i as f32).collect::<Vec<_>>();
        let values = |keys: &[f32]| {
            keys.iter()
                .flat_map(|k| (0..width).map(move |i| -k * 10. - i as f32))
                .collect::<Vec<_>>()
        };
        let pk = float(&[2, 2, 4, 1], &keys);
        let pv = float(&[2, 2, 4, width], &values(&keys));
        let delta = (20..28).map(|i| i as f32).collect::<Vec<_>>();
        let dk = float(&[2, 2, 2, 1], &delta);
        let dv = float(&[2, 2, 2, width], &values(&delta));
        for (slots, expected) in [
            (
                [3, 1, -4, -1],
                [
                    0., 21., 2., 20., 4., 23., 6., 22., 24., 9., 10., 25., 26., 13., 14., 27.,
                ],
            ),
            (
                [2, 0, 0, 2],
                [
                    21., 1., 20., 3., 23., 5., 22., 7., 24., 9., 25., 11., 26., 13., 27., 15.,
                ],
            ),
        ] {
            let indices = int(&[2, 2], &slots);
            let feeds = [
                ("past_state.0.key", &pk),
                ("past_state.0.value", &pv),
                ("k", &dk),
                ("v", &dv),
                ("slots", &indices),
            ];
            let result = plain.run(&feeds).unwrap();
            assert_eq!(result[0].to_vec_f32(), expected);
            assert_eq!(result[1].to_vec_f32(), values(&expected));
            for s in &mut guarded {
                let out = s.run(&feeds).unwrap();
                assert_eq!(out[0].as_bytes(), result[0].as_bytes());
                assert_eq!(out[1].as_bytes(), result[1].as_bytes());
            }
            for (bad, reason) in [
                (4, "outside"),
                (-5, "outside"),
                (i64::MIN, "outside"),
                (-1, "repeats slot"),
                (3, "repeats slot"),
            ] {
                let invalid = int(&[2, 2], &[0, 1, 3, bad]);
                let mut bad_feeds = feeds;
                bad_feeds[4].1 = &invalid;
                for s in &mut guarded {
                    let err = s.run(&bad_feeds).unwrap_err().to_string();
                    assert!(
                        err.contains("lane 1 row 1") && err.contains(reason),
                        "{err}"
                    );
                }
            }
            assert_eq!(pk.to_vec_f32(), keys);
            assert_eq!(pv.to_vec_f32(), values(&keys));
        }
    }
    Ok(())
}

#[test]
fn position_proof_rejects_partial_or_reducing_writes_and_preserves_grid_readers() -> Result<()> {
    let portable = bank(3, StateEncoding::Portable)?;
    let feedback = portable.kv_feedback()?;
    let f = feedback[0];
    let graph = portable.graph();
    let [a, b] = f.present.map(|id| graph.value(id).producer().unwrap());
    let [ki, vi] = [a, b].map(|id| graph.node(id).inputs()[1].unwrap());
    let expand = graph.value(ki).producer().unwrap();
    let shape = graph
        .value(graph.node(expand).inputs()[1].unwrap())
        .producer()
        .unwrap();
    let mut allowed = graph.clone();
    allowed
        .node_mut(a)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(-2));
    allowed
        .node_mut(b)
        .attributes_mut()
        .insert("reduction".into(), Attribute::String(b"none".to_vec()));
    allowed.value_mut(ki).set_name(Some("grid".into()));
    allowed.add_output(ki);
    let plan = recognize_kv(&allowed, &feedback).unwrap();
    let explicit = encode_kv(allowed, plan.operations()).unwrap();
    assert_eq!(explicit.value(ki).producer(), Some(expand));
    assert!(explicit.try_value(vi).is_none());
    let (back, _) = expand_kv(explicit).unwrap();
    assert!(back.outputs().contains(&ki));
    assert_eq!(back.value(ki).producer(), Some(expand));
    for (id, key, attr) in [
        (a, "axis", Attribute::Int(1)),
        (b, "reduction", Attribute::String(b"add".to_vec())),
        (shape, "end", Attribute::Int(3)),
        (expand, "other", Attribute::Int(0)),
    ] {
        let mut wrong = graph.clone();
        wrong.node_mut(id).attributes_mut().insert(key.into(), attr);
        assert!(recognize_kv(&wrong, &feedback).is_none());
        assert!(encode_kv(wrong, plan.operations()).is_err());
    }
    let mut wrong = graph.clone();
    let mut scatter = wrong.node(b).clone();
    scatter.set_input(1, Some(ki)); // width 1 cannot assign every column of width 3
    wrong.replace_node(b, scatter);
    assert!(recognize_kv(&wrong, &feedback).is_none());
    let mut wrong = graph.clone();
    let view = wrong.node(expand).inputs()[0].unwrap();
    let unsqueeze = wrong.value(view).producer().unwrap();
    let axes = wrong.node(unsqueeze).inputs()[1].unwrap();
    wrong.add_input(axes); // defaults on public inputs can be overridden
    wrong.value_mut(axes).set_name(Some("axes".into()));
    wrong.ir_version = Some(14);
    assert!(recognize_kv(&wrong, &feedback).is_none());

    let mut wire = bank(3, StateEncoding::ExperimentalV1)?.into_parts().0;
    let id = wire
        .nodes()
        .values()
        .find(|n| n.op_type == "KVUpdate")
        .unwrap()
        .id();
    wire.node_mut(id)
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"linear".to_vec()));
    assert!(inspect_kv(&wire).unwrap_err().contains("[B,T]"));
    Ok(())
}
