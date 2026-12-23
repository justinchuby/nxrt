use super::*;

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
        oldest: &oldest,
        valid_lengths: &length,
    };
    let mut op = g.ops();
    assert!(
        op.kv_indexed_attention(
            &q,
            &ring,
            IndexedKvRead::Prefix {
                valid_lengths: &length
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
    let next = op.kv_indexed_update(&ring, &k, &v, &start)?;
    let read = op.kv_indexed_attention(&q, &next, window, Some(&mask))?;
    let all = op.kv_indexed_attention(&q, &next, window, None)?;
    g.output("read", &read)?;
    g.output("all", &all)?;
    g.kv_output(&ring, &next)?;
    let artifact = g.finish_component()?;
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
        session
            .run(&[
                ("past_state.0.key", pk),
                ("past_state.0.value", pv),
                ("q", &query),
                ("k", &float(&[4, 1, delta.len() / 4, 1], delta)),
                ("v", &float(&[4, 1, delta.len() / 4, 2], &pairs(delta))),
                ("start", &int(&[4], &offsets)),
                ("oldest", &int(&[4], &origins)),
                ("valid", &int(&[4], &lengths)),
                ("mask", &mask),
            ])
            .unwrap()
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
