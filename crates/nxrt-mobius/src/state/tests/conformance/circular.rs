use super::*;
use nxrt_ir::state::{KvOp, KvWrite};

#[test]
fn circular_kv_keeps_physical_presents_and_rotates_only_visibility() -> Result<()> {
    // More lanes than slots. Only the sequence coordinate may wrap.
    let mut g = builder();
    let geometry = KvSpec {
        batch: 4.into(),
        capacity: nz(3),
        value_width: nz(2),
        ..spec()
    };
    let ring = g.indexed_kv_input(
        "ring",
        0,
        geometry.circular_slots(),
        StateAliasing::Forbidden,
    )?;
    let time = g.symbol("time")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![4.into(), 1.into(), 2.into(), 1.into()],
    )?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![4.into(), 1.into(), time, 1.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![4.into(), 1.into(), time, 2.into()],
    )?;
    let start = g.input("start", DataType::Int64, vec![4.into()])?;
    let oldest = g.input("oldest", DataType::Int64, vec![4.into()])?;
    let length = g.input("valid", DataType::Int64, vec![4.into()])?;
    let mask = g.kv_visibility_input("mask", &q, &ring)?;
    let window = IndexedKvRead::Circular {
        options: Default::default(),
        oldest: &oldest,
        valid_lengths: &length,
    };
    let mut op = g.ops();
    assert!(
        op.kv_indexed_attention(
            &q,
            &ring,
            IndexedKvRead::Prefix {
                valid_lengths: &length,
                options: Default::default()
            },
            None
        )
        .unwrap_err()
        .to_string()
        .contains("IndexedKvRead::Circular")
    );
    assert!(
        op.kv_indexed_attention(
            &q,
            &ring,
            IndexedKvRead::Circular {
                options: Default::default(),
                oldest: &k,
                valid_lengths: &length
            },
            None
        )
        .unwrap_err()
        .to_string()
        .contains("oldest positions")
    );
    assert!(
        op.kv_indexed_attention(&q, &ring, window, Some(&v))
            .is_err()
    );
    assert!(
        op.kv_indexed_update_positions(&ring, &k, &v, &start)
            .unwrap_err()
            .to_string()
            .contains("Circular")
    );
    assert!(
        ring.check_dense_layer(&op, 0, geometry)
            .unwrap_err()
            .to_string()
            .contains("linear storage")
    );
    let old = op.kv_indexed_attention(&q, &ring, window, Some(&mask))?;
    let next = op.kv_indexed_update(&ring, &k, &v, &start)?;
    let read = op.kv_indexed_attention(&q, &next, window, Some(&mask))?;
    let all = op.kv_indexed_attention(&q, &next, window, None)?;
    g.output("read", &read)?;
    g.output("all", &all)?;
    g.kv_output(&ring, &next)?;
    g.output("old", &old)?;
    let artifact = g.finish_component()?;
    let weights = Arc::new(WeightStore::new());
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    assert!(artifact.kv_plan()?.is_some());
    let feedback = artifact.kv_feedback()?;
    let mut recognized = cpu()
        .build_kv_graph(artifact.graph().clone(), weights, &feedback)
        .unwrap();
    assert_eq!(
        artifact.state_groups()[0].update,
        Some(StateUpdate::Replace)
    );
    let graph = artifact.into_parts().0;
    let scatters = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "TensorScatter")
        .collect::<Vec<_>>();
    assert_eq!(scatters.len(), 2);
    for node in scatters {
        assert_eq!(
            node.attr("mode").and_then(Attribute::as_str),
            Some("circular")
        );
        assert_eq!(node.attr("axis").and_then(Attribute::as_int), Some(2));
    }
    crate::quality::assert_clean(&graph);
    // The same mask rotates once, while the two payload versions stay distinct.
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "GatherElements")
            .count(),
        1
    );
    let mut session = session(graph);
    let cache = (1..=12).map(|n| n as f32).collect::<Vec<_>>();
    let pairs = |values: &[f32]| values.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>();
    let pk = float(&[4, 1, 3, 1], &cache);
    let pv = float(&[4, 1, 3, 2], &pairs(&cache));
    let query = float(&[4, 1, 2, 1], &[0.; 8]);
    // First query reads just the oldest, second reads the rest. A true
    // mask bit beyond the lane's valid extent must never expose stale cells.
    let mask = Tensor::from_raw(
        DataType::Bool,
        vec![4, 1, 2, 3],
        &[1, 0, 0, 0, 1, 1].repeat(4),
    )
    .unwrap();
    let mut step = |pk: &Tensor,
                    pv: &Tensor,
                    delta: &[f32],
                    offsets: [i64; 4],
                    origins: [i64; 4],
                    lengths: [i64; 4]| {
        let inputs = [
            ("past_state.0.key", pk),
            ("past_state.0.value", pv),
            ("q", &query),
            ("k", &float(&[4, 1, delta.len() / 4, 1], delta)),
            ("v", &float(&[4, 1, delta.len() / 4, 2], &pairs(delta))),
            ("start", &int(&[4], &offsets)),
            ("oldest", &int(&[4], &origins)),
            ("valid", &int(&[4], &lengths)),
            ("mask", &mask),
        ];
        let expected = session.run(&inputs).unwrap();
        {
            let guarded = &mut recognized;
            let actual = guarded.run(&inputs).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
        }
        expected
    };
    let first = step(
        &pk,
        &pv,
        &[20., 21., 30., 31., 40., 41., 50., 51.],
        [2, 1, 4, 0],
        [2, 0, 4, 2],
        [2, 3, 2, 3],
    );
    let physical = [21., 2., 20., 4., 30., 31., 7., 40., 41., 50., 51., 12.];
    assert_eq!(
        first[4].to_vec_f32(),
        pairs(&[3., 1., 4., 5.5, 8., 9., 12., 10.5])
    );
    assert_eq!(first[2].to_vec_f32(), physical);
    assert_eq!(first[3].to_vec_f32(), pairs(&physical));
    assert_eq!(
        first[0].to_vec_f32(),
        pairs(&[20., 21., 4., 30.5, 40., 41., 12., 50.5])
    );
    let mut expected = Vec::new();
    for x in [20.5, 65. / 3., 40.5, 113. / 3.] {
        expected.extend([x, -x, x, -x]);
    }
    assert_eq!(first[1].to_vec_f32().len(), expected.len());
    for (a, b) in first[1].to_vec_f32().iter().zip(expected) {
        assert!((a - b).abs() < 1e-5);
    }
    let second = step(
        &first[2],
        &first[3],
        &[22., 32., 42., 52.],
        [4, 3, 6, 2],
        [3, 2, 5, 1],
        [3; 4],
    );
    assert_eq!(
        second[0].to_vec_f32(),
        pairs(&[21., 21., 31., 31., 41., 41., 51., 51.])
    );
    let sibling = step(
        &first[2],
        &first[3],
        &[23., 33., 43., 53.],
        [4, 3, 6, 2],
        [3, 2, 5, 1],
        [3; 4],
    );
    assert_eq!(
        sibling[0].to_vec_f32(),
        pairs(&[21., 21.5, 31., 31.5, 41., 41.5, 51., 51.5])
    );
    assert_eq!(first[3].to_vec_f32(), pairs(&physical));
    assert_eq!(pv.to_vec_f32(), pairs(&cache));
    Ok(())
}

fn bank_graph(mode: IndexedMode) -> Result<ComponentArtifact> {
    let mut g = builder();
    let spec = KvSpec {
        batch: 2.into(),
        capacity: nz(3),
        value_width: nz(2),
        ..spec()
    };
    let bank = g.indexed_kv_input(
        "bank",
        0,
        match mode {
            IndexedMode::Linear => spec.into(),
            IndexedMode::Circular => spec.circular_slots(),
        },
        StateAliasing::Forbidden,
    )?;
    let t = g.symbol("t")?;
    let key = g.input(
        "k",
        DataType::Float32,
        vec![2.into(), 1.into(), t, 1.into()],
    )?;
    let value = g.input(
        "v",
        DataType::Float32,
        vec![2.into(), 1.into(), t, 2.into()],
    )?;
    let start = g.input("start", DataType::Int64, vec![2.into()])?;
    let next = g.ops().kv_indexed_update(&bank, &key, &value, &start)?;
    g.kv_output(&bank, &next)?;
    g.finish_component()
}

#[test]
fn indexed_writes_roundtrip_and_guard_each_lane_on_every_call() -> Result<()> {
    use nxrt_ir::state::{KvRowRegion, recognize_kv};
    for mode in [IndexedMode::Linear, IndexedMode::Circular] {
        let portable = bank_graph(mode)?;
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(portable.graph())).unwrap();
        let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
        let feedback = portable.kv_feedback()?;
        assert_eq!(feedback.len(), 1);
        assert_eq!(feedback[0].capacity.get(), 3);
        let binding = nxrt_ir::state::KvBinding {
            past: loaded.inputs()[..2].try_into().unwrap(),
            present: Some(loaded.outputs().try_into().unwrap()),
            capacity: feedback[0].capacity,
        };
        assert!(KvRowRegion::probe(&loaded, binding).is_none());
        let plan = recognize_kv(portable.graph(), &feedback).unwrap();
        assert!(
            matches!(plan.operations(), [KvOp::Import {..}, KvOp::Update {write: KvWrite::Indexed {mode: m,..},..}] if *m == mode)
        );
        let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
        let weights = Arc::new(WeightStore::new());
        let mut sessions = [
            cpu()
                .build_kv_graph(loaded, weights.clone(), &[binding])
                .unwrap(),
            cpu()
                .build_kv_graph(portable.into_parts().0, weights.clone(), &feedback)
                .unwrap(),
        ];
        let pk = float(&[2, 1, 3, 1], &[1., 2., 3., 4., 5., 6.]);
        let pairs = |v: &[f32]| v.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>();
        let pv = float(&[2, 1, 3, 2], &pairs(&pk.to_vec_f32()));
        let k = float(&[2, 1, 2, 1], &[7., 8., 9., 10.]);
        let v = float(&[2, 1, 2, 2], &pairs(&k.to_vec_f32()));
        for s in &mut sessions {
            let mut run = |offsets: [i64; 2]| {
                s.run(&[
                    ("past_state.0.key", &pk),
                    ("past_state.0.value", &pv),
                    ("k", &k),
                    ("v", &v),
                    ("start", &int(&[2], &offsets)),
                ])
                .map_err(|e| e.to_string())
            };
            let first = run([0, 1]).unwrap();
            assert_eq!(first[0].to_vec_f32(), [7., 8., 3., 4., 9., 10.]);
            // Same shape and dtype. Only the last write address changed.
            let bad = if mode == IndexedMode::Linear { 2 } else { -1 };
            let err = run([0, bad]).unwrap_err();
            assert!(err.contains("KVUpdate") && err.contains("lane 1"), "{err}");
            let (offsets, expected) = match mode {
                IndexedMode::Linear => ([1, 0], [1., 7., 8., 9., 10., 6.]),
                IndexedMode::Circular => ([2, i64::MAX], [8., 2., 7., 4., 9., 10.]),
            };
            let next = run(offsets).unwrap();
            assert_eq!(next[0].to_vec_f32(), expected);
            assert_eq!(next[1].to_vec_f32(), pairs(&expected));
            assert_eq!(pk.to_vec_f32(), [1., 2., 3., 4., 5., 6.]);
            assert_eq!(first[0].to_vec_f32(), [7., 8., 3., 4., 9., 10.]);
        }
    }
    Ok(())
}

#[test]
fn indexed_recognition_requires_exact_paired_writes_and_a_full_bank() -> Result<()> {
    use nxrt_ir::state::recognize_kv;
    let portable = bank_graph(IndexedMode::Linear)?;
    let [f] = portable.kv_feedback()?[..] else {
        panic!("one bank")
    };
    let graph = portable.graph();
    let [a, b] = f
        .present
        .unwrap()
        .map(|id| graph.value(id).producer().unwrap());
    let mut canonical = graph.clone();
    canonical.node_mut(a).attributes_mut().clear();
    canonical
        .node_mut(b)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(-2));
    assert!(recognize_kv(&canonical, &[f]).is_some());
    for capacity in [2, 4] {
        assert!(
            recognize_kv(
                graph,
                &[nxrt_ir::state::KvBinding {
                    capacity: nz(capacity),
                    ..f
                }]
            )
            .is_none()
        );
    }
    for (key, attr) in [
        ("axis", Attribute::Int(1)),
        ("mode", Attribute::String(b"circular".to_vec())),
        ("other", Attribute::Int(1)),
    ] {
        let mut wrong = graph.clone();
        wrong.node_mut(a).attributes_mut().insert(key.into(), attr);
        assert!(recognize_kv(&wrong, &[f]).is_none());
    }
    let mut wrong = graph.clone();
    let other = wrong.create_value(DataType::Int64, vec![2.into()]);
    wrong.value_mut(other).set_name(Some("other".into()));
    wrong.add_input(other);
    let mut scatter = wrong.node(a).clone();
    scatter.set_input(2, Some(other));
    wrong.replace_node(a, scatter);
    assert!(recognize_kv(&wrong, &[f]).is_none());
    let circular = bank_graph(IndexedMode::Circular)?;
    let graph = circular.graph();
    let feedback = circular.kv_feedback()?;
    let id = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "TensorScatter")
        .unwrap()
        .id();
    let start = graph.node(id).inputs()[2].unwrap();
    let mut wrong = graph.clone();
    wrong.value_mut(start).set_dtype(DataType::Int32);
    assert!(recognize_kv(&wrong, &feedback).is_none());
    let mut wrong = graph.clone();
    wrong.value_mut(start).set_dim(0, 1.into());
    assert!(recognize_kv(&wrong, &feedback).is_none());
    let mut wrong = graph.clone();
    wrong
        .node_mut(id)
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"append".to_vec()));
    assert!(recognize_kv(&wrong, &feedback).is_none());
    Ok(())
}

#[test]
fn chunk_crossing_ring_end_keeps_both_causal_windows() -> Result<()> {
    // P=4, W=3, U=2. The two queries jointly need four rows. An explicit
    // bounded ring may overwrite 0 and 1 only because no reader needs them.
    for rank in 1..=4 {
        check_wrapped_queries(rank)?;
    }
    Ok(())
}

fn check_wrapped_queries(rank: usize) -> Result<()> {
    let mut g = builder();
    let ring = g.indexed_kv_input(
        "ring",
        0,
        KvSpec {
            capacity: nz(4),
            ..spec()
        }
        .circular_slots(),
        StateAliasing::Forbidden,
    )?;
    let shape = vec![1.into(), 1.into(), 2.into(), 1.into()];
    let q = g.input("q", DataType::Float32, shape.clone())?;
    let k = g.input("k", DataType::Float32, shape.clone())?;
    let v = g.input("v", DataType::Float32, shape)?;
    let start = g.input("start", DataType::Int64, vec![1.into()])?;
    let oldest = g.input("oldest", DataType::Int64, vec![1.into()])?;
    let valid = g.input("valid", DataType::Int64, vec![1.into()])?;
    let mask = g.input(
        "mask",
        DataType::Bool,
        [1.into(), 1.into(), 2.into(), 4.into()][4 - rank..].to_vec(),
    )?;
    let mut op = g.ops();
    let next = op.kv_indexed_update(&ring, &k, &v, &start)?;
    let y = op.kv_indexed_attention(
        &q,
        &next,
        IndexedKvRead::Circular {
            options: Default::default(),
            oldest: &oldest,
            valid_lengths: &valid,
        },
        Some(&mask),
    )?;
    g.output("y", &y)?;
    g.kv_output(&ring, &next)?;
    let artifact = g.finish_component()?;
    let mut recognized = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(
            artifact.graph().clone(),
            Arc::new(WeightStore::new()),
            &artifact.kv_feedback()?,
        )
        .unwrap();
    let mut plain = session(artifact.into_parts().0);

    // Slots [1,2,3,0] become [5,2,3,4]. Read in logical order [2,3,4,5].
    let inputs = [
        ("past_state.0.key", &float(&[1, 1, 4, 1], &[1., 2., 3., 0.])),
        (
            "past_state.0.value",
            &float(&[1, 1, 4, 1], &[3., 30., -3., 18.]),
        ),
        ("q", &float(&[1, 1, 2, 1], &[0., 0.])),
        ("k", &float(&[1, 1, 2, 1], &[4., 5.])),
        ("v", &float(&[1, 1, 2, 1], &[0., 12.])),
        ("start", &int(&[1], &[3])),
        ("oldest", &int(&[1], &[1])),
        ("valid", &int(&[1], &[4])),
        (
            "mask",
            &Tensor::from_raw(
                DataType::Bool,
                [1, 1, 2, 4][4 - rank..].to_vec(),
                &[1, 1, 1, 0, 0, 1, 1, 1][..if rank == 1 { 4 } else { 8 }],
            )
            .unwrap(),
        ),
    ];
    for outputs in [
        plain.run(&inputs).unwrap(),
        recognized.run(&inputs).unwrap(),
    ] {
        assert_eq!(outputs[0].shape, [1, 1, 2, 1]);
        let y = outputs[0].to_vec_f32();
        let second = if rank == 1 { 9. } else { 3. };
        assert!(
            (y[0] - 9.).abs() < 2e-5 && (y[1] - second).abs() < 2e-5,
            "{y:?}"
        );
        assert_eq!(outputs[1].to_vec_f32(), [5., 2., 3., 4.]);
        assert_eq!(outputs[2].to_vec_f32(), [12., 30., -3., 0.]);
    }
    Ok(())
}
