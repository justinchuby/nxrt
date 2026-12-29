use super::*;
use nxrt_ir::state::{KvOp, KvRowRegion, KvWrite, recognize_kv};

fn bank(width: usize) -> Result<ComponentArtifact> {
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
    g.finish_component()
}

fn reload(g: &Graph) -> Graph {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(g)).unwrap();
    nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap()
}

#[test]
fn positions_match_serialized_writes_with_distinct_widths() -> Result<()> {
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let weights = Arc::new(WeightStore::new());
    for width in [1, 3] {
        let portable = bank(width)?;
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
        assert!(KvRowRegion::probe(graph, feedback[0]).is_none());
        assert!(plan.has_value_guards());
        assert_eq!(plan.direct_appends().count(), 0);
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Expand")
                .count(),
            if width == 1 { 1 } else { 2 }
        );
        let reloaded = reload(graph);
        let binding = nxrt_ir::state::KvBinding {
            past: reloaded.inputs()[..2].try_into().unwrap(),
            present: Some(reloaded.outputs().try_into().unwrap()),
            capacity: feedback[0].capacity,
        };
        let mut plain = session(reloaded.clone());
        let mut guarded = [
            cpu()
                .build_kv_graph(reloaded, weights.clone(), &[binding])
                .unwrap(),
            cpu()
                .build_kv_graph(graph.clone(), weights.clone(), &feedback)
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
    let portable = bank(3)?;
    let feedback = portable.kv_feedback()?;
    let f = feedback[0];
    let graph = portable.graph();
    let [a, b] = f
        .present
        .unwrap()
        .map(|id| graph.value(id).producer().unwrap());
    let ki = graph.node(a).inputs()[1].unwrap();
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
    assert!(recognize_kv(&allowed, &feedback).is_some());
    let mut guarded = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(allowed, Arc::new(WeightStore::new()), &feedback)
        .unwrap();
    let zero = |dims| Tensor::zeros(DataType::Float32, dims).unwrap();
    let out = guarded
        .run(&[
            ("past_state.0.key", &zero(vec![1, 2, 4, 1])),
            ("past_state.0.value", &zero(vec![1, 2, 4, 3])),
            ("k", &zero(vec![1, 2, 2, 1])),
            ("v", &zero(vec![1, 2, 2, 3])),
            ("slots", &int(&[1, 2], &[-1, 0])),
        ])
        .unwrap();
    // The public grid still contains the original signed operands.
    assert_eq!(out[2].to_vec_i64(), [-1, 0, -1, 0]);
    for (id, key, attr) in [
        (a, "axis", Attribute::Int(1)),
        (b, "reduction", Attribute::String(b"add".to_vec())),
        (shape, "end", Attribute::Int(3)),
        (expand, "other", Attribute::Int(0)),
    ] {
        let mut wrong = graph.clone();
        wrong.node_mut(id).attributes_mut().insert(key.into(), attr);
        assert!(recognize_kv(&wrong, &feedback).is_none());
    }
    let mut wrong = graph.clone();
    let mut scatter = wrong.node(b).clone();
    scatter.set_input(1, Some(ki)); // width 1 cannot assign every column of width 3
    wrong.replace_node(b, scatter);
    assert!(recognize_kv(&wrong, &feedback).is_none());
    let mut wrong = graph.clone();
    let view = wrong.node(expand).inputs()[0].unwrap();
    let unsqueeze = wrong.value(view).producer().unwrap();
    let slots = wrong.node(unsqueeze).inputs()[0].unwrap();
    let axes = wrong.node(unsqueeze).inputs()[1].unwrap();
    for (values, accepted) in [
        ([-1i64, -3], true),
        ([3, 1], true),
        ([1, -1], true),
        ([1, -3], false), // duplicate after normalization
        ([1, 4], false),
        ([-5, 3], false),
        ([0, 3], false), // batch one can conceal a misplaced axis
        ([1, 2], false),
    ] {
        let mut variant = graph.clone();
        let bytes = values.into_iter().flat_map(i64::to_le_bytes).collect();
        variant.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                bytes,
            ))),
        );
        assert_eq!(
            recognize_kv(&variant, &feedback).is_some(),
            accepted,
            "{values:?}"
        );
    }
    wrong.add_input(axes); // defaults on public inputs can be overridden
    wrong.value_mut(axes).set_name(Some("axes".into()));
    wrong.ir_version = Some(14);
    assert!(recognize_kv(&wrong, &feedback).is_none());

    let mut wrong = graph.clone();
    wrong.value_mut(slots).set_dtype(DataType::Int32);
    assert!(recognize_kv(&wrong, &feedback).is_none());
    let mut wrong = graph.clone();
    wrong
        .node_mut(unsqueeze)
        .attributes_mut()
        .insert("axes".into(), Attribute::Ints(vec![1, 3]));
    assert!(recognize_kv(&wrong, &feedback).is_none());

    // Independently valid row maps must identify the very same operand.
    let mut wrong = graph.clone();
    let dims = wrong.value(slots).tensor_shape().unwrap().clone();
    let other = wrong.create_named_value("other_slots", DataType::Int64, dims);
    wrong.add_input(other);
    let copy = wrong.create_value(
        DataType::Int64,
        wrong.value(view).tensor_shape().unwrap().clone(),
    );
    wrong.insert_node(nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "Unsqueeze",
        vec![Some(other), Some(axes)],
        vec![copy],
    ));
    let mut split = wrong.node(expand).clone();
    split.set_input(0, Some(copy));
    wrong.replace_node(expand, split);
    wrong.validate().unwrap();
    assert!(recognize_kv(&wrong, &feedback).is_none());
    Ok(())
}

#[test]
fn row_map_requires_exact_concrete_geometry_and_readable_bytes() -> Result<()> {
    use nxrt_ir::state::Binding;
    let graph = bank(3)?;
    let plan = recognize_kv(graph.graph(), &graph.kv_feedback()?).unwrap();
    let bind = |shape: &[usize], data: Option<&[u8]>| {
        plan.bind(|name| {
            let shape: &[usize] = match name {
                "past_state.0.key" => &[1, 2, 4, 1],
                "past_state.0.value" => &[1, 2, 4, 3],
                "k" => &[1, 2, 2, 1],
                "v" => &[1, 2, 2, 3],
                "slots" => {
                    return Some(Binding {
                        dtype: DataType::Int64,
                        shape,
                        data,
                    });
                }
                _ => return None,
            };
            Some(Binding {
                dtype: DataType::Float32,
                shape,
                data: None,
            })
        })
    };
    let indices = int(&[1, 2], &[-4, 1]);
    let bytes = indices.as_bytes();
    bind(&[1, 2], Some(bytes)).unwrap();
    for (shape, data) in [
        (&[2, 1][..], Some(bytes)),
        (&[1, 1], Some(&bytes[..8])),
        (&[2], Some(bytes)),
        (&[1, 2], None),
        (&[1, 2], Some(&bytes[..8])),
    ] {
        assert!(bind(shape, data).unwrap_err().contains("slots"));
    }
    Ok(())
}
