use super::*;

#[test]
fn constant_half_positions_support_negative_indices_before_widening() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        let table = weight(&mut g, dtype, &[3, 4], &[half_bits(dtype, 1.); 12]);
        let ids = weight(&mut g, DataType::Int64, &[2], &[-1i64, 0]);
        let (_, wide) = widened_embedding(&mut g, table, ids, &[2, 4]);
        let y = op(&mut g, "Add", &[x, wide], &[2, 4], &[]);
        g.add_output(y);
        plan(&g).unwrap();
    }
}

#[test]
fn borrowed_embedding_preserves_slots_and_requires_a_private_widening() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let f = dtype;
        let table = g.create_value(f, static_shape([4099, 8]));
        g.set_initializer(
            table,
            WeightRef::Unresolved {
                dtype: f,
                dims: vec![4099, 8],
            },
        );
        let ids = g.create_value(DataType::Int64, static_shape([2, 2]));
        g.set_inputs(vec![table, ids]);
        let shape = [2, 2, 8];
        let (selected, wide) = widened_embedding(&mut g, table, ids, &shape);
        let y = op(&mut g, "Add", &[wide, wide], &shape, &[]);
        g.add_output(y);
        let bytes = vec![0u8; 4099 * 8 * 2];
        let weights = HashMap::from([(table, bytes.as_slice())]);
        let p = borrowed_plan(&g, &weights).unwrap();
        assert!(p.inputs.values().any(|(slot, t)| *slot == 1
            && matches!(
                t,
                Some(Transform::Embedding {
                    dtype: actual,
                    table: 0,
                    rows: 4099,
                    width: 8
                }) if *actual == dtype
            )));
        assert!(borrowed_plan(&g, &HashMap::from([(table, &bytes[1..])])).is_err());
        assert!(plan(&g).is_err());
        g.add_output(selected);
        assert!(borrowed_plan(&g, &weights).is_err());
    }
}

#[test]
fn borrowed_float_embedding_stages_only_selected_rows_above_native_gather_limit() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let table = g.create_value(f, static_shape([4099, 8]));
    g.set_initializer(
        table,
        WeightRef::Unresolved {
            dtype: f,
            dims: vec![4099, 8],
        },
    );
    let ids = g.create_value(DataType::Int64, static_shape([2, 2]));
    g.set_inputs(vec![table, ids]);
    let shape = [2, 2, 8];
    let selected = op(&mut g, "Gather", &[table, ids], &shape, &[]);
    let y = op(&mut g, "Add", &[selected, selected], &shape, &[]);
    g.add_output(y);
    let values = (0..4099 * 8).map(|n| n as f32 + 0.125).collect::<Vec<_>>();
    let data = bytemuck::cast_slice(&values);
    let plan = borrowed_plan(&g, &HashMap::from([(table, data)])).unwrap();
    assert!(plan.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::Embedding {
                dtype: DataType::Float32,
                table: 0,
                rows: 4099,
                width: 8
            })
        )));
    // A second, private consumer may pool the first matching row.
    let marker = weight(&mut g, DataType::Int64, &[], &[2049i64]);
    let mask = g.create_value(DataType::Bool, static_shape([2, 2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(ids), Some(marker)],
        vec![mask],
    ));
    let scores = g.create_value(DataType::Int64, static_shape([2, 2]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![scores]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Int64.to_onnx().into()),
    );
    g.insert_node(cast);
    let index = g.create_value(DataType::Int64, static_shape([2, 1]));
    let mut arg = Node::new(NodeId(0), "ArgMax", vec![Some(scores)], vec![index]);
    arg.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(arg);
    let pooled = op(
        &mut g,
        "GatherND",
        &[y, index],
        &[2, 8],
        &[("batch_dims", Attribute::Int(1))],
    );
    g.add_output(pooled);
    let weights = HashMap::from([(table, data)]);
    let plan = borrowed_plan(&g, &weights).unwrap();
    assert!(plan.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::RowSelector {
                target: Some(2049),
                last: false
            })
        )));
    g.add_output(scores);
    assert!(borrowed_plan(&g, &weights).is_err());
    let mut dst = [0f32; 32];
    let ids = bytemuck::cast_slice(&[2049i64, 2050, -1, -4099]);
    assert!(crate::copy_embedding_rows(DataType::Float16, ids, data, [4099, 8], &mut dst).is_err());
    crate::copy_embedding_rows(f, ids, data, [4099, 8], &mut dst).unwrap();
    for (actual, row) in dst.chunks_exact(8).zip([2049, 2050, 4098, 0]) {
        assert_eq!(actual, &values[row * 8..row * 8 + 8]);
    }
}

#[test]
fn equality_selector_compares_exact_ids_and_preserves_argmax_ties() {
    // 2048 and 2049 alias in FP16. Missing targets produce all-zero scores.
    let ids = [2048i64, 2049, -1, 2049, 3000].map(i64::to_ne_bytes);
    for (last, matched, missing) in [(false, 1, 0), (true, 3, 4)] {
        assert_eq!(crate::select_row(&ids, last, Some(2049)), matched);
        assert_eq!(crate::select_row(&ids, last, Some(3001)), missing);
        assert_eq!(crate::select_row(&ids, last, Some(-1)), 2);
        assert_eq!(crate::select_row(&ids, last, None), 4);
    }
}

#[test]
fn staged_embedding_checks_all_indices_before_writing_and_keeps_large_ids_exact() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let values = (0..4099 * 8)
            .map(|i| half_bits(dtype, (i % 251) as f32))
            .collect::<Vec<_>>();
        let bytes = bytemuck::cast_slice(&values);
        let mut dst = [0f32; 32];
        for invalid in [4099i64, -4100, i64::MIN] {
            assert!(
                crate::copy_embedding_rows(
                    dtype,
                    bytemuck::cast_slice(&[2049, 2050, -1, invalid]),
                    bytes,
                    [4099, 8],
                    &mut dst
                )
                .is_err()
            );
            assert_eq!(dst, [0.; 32]);
        }
        crate::copy_embedding_rows(
            dtype,
            bytemuck::cast_slice(&[2049i64, 2050, -1, -4099]),
            bytes,
            [4099, 8],
            &mut dst,
        )
        .unwrap();
        for (out, row) in dst.chunks_exact(8).zip([2049, 2050, 4098, 0]) {
            for (i, &x) in out.iter().enumerate() {
                assert_eq!(x, ((row * 8 + i) % 251) as f32);
            }
        }
    }
}

#[test]
fn embedding_row_selection_is_private_and_batch_aligned() {
    let mut g = selected_embedding(false, 259);
    let p = plan(&g).unwrap();
    assert!(p.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::RowSelector {
                last: false,
                target: None
            })
        )));
    let gather = g.value(g.outputs()[1]).producer().unwrap();
    let index = g.node(gather).inputs()[1].unwrap();
    g.node_mut(gather).attributes_mut().clear();
    assert!(plan(&g).is_err());
    g.node_mut(gather)
        .attributes_mut()
        .insert("batch_dims".into(), Attribute::Int(1));
    g.add_output(index);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_embedding_row_selection_compares_signed_ids_before_normalizing() {
    for width in [8, 259] {
        let data = (0..8 * width).map(|i| (i % 251) as f32).collect::<Vec<_>>();
        let ids = [-1i64, 3, 3, 1, 1, -1, 2, 2];
        for (last, rows) in [(false, [1, 6]), (true, [2, 7])] {
            let y = run_native_inputs(
                selected_embedding(last, width),
                &[&data],
                Some(bytemuck::cast_slice(&ids)),
            );
            assert_eq!(y[0][0], 120.);
            assert_eq!(
                y[1],
                rows.into_iter()
                    .flat_map(|r| data[r * width..r * width + width].iter().copied())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn finite_mask_fusion_requires_private_bias_and_key_axis() {
    let mut g = masked_logits();
    plan(&g).unwrap();
    let sm = g.value(g.outputs()[0]).producer().unwrap();
    g.node_mut(sm)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    assert!(plan(&g).is_err());
    g.node_mut(sm).attributes_mut().clear();
    let add = g.value(g.node(sm).inputs()[0].unwrap()).producer().unwrap();
    g.add_output(g.node(add).inputs()[0].unwrap());
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_finite_mask_fusion_preserves_uniform_empty_rows() {
    let scores = [1., 2., 3., 4., 9., 0., 0., 7.].repeat(2);
    let y = run_native_inputs(masked_logits(), &[&scores], Some(&[0, 1, 1, 1]));
    for head in y[0].chunks_exact(8) {
        for (&v, want) in head.iter().zip([0.25, 0.25, 0.25, 0.25, 0., 0.5, 0.5, 0.]) {
            assert!((v - want).abs() < 0.002, "{head:?}");
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scalar_gather_preserves_negative_rows() {
    let data = (0..12).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native_inputs(schedule_lookup(), &[&data], Some(&(-2i64).to_ne_bytes()));
    assert_eq!(y[0], [24., 30., 36., 42.]);
}

#[test]
fn scalar_gather_and_batch_split_plan() {
    plan(&schedule_lookup()).unwrap();
    plan(&batch_split_scale()).unwrap();
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_batch_split_scale_keeps_channel_order() {
    let data = (0..120).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native(batch_split_scale(), &[&data, &[0.5]]);
    assert_eq!(y[0], &data[30..90]);
}

#[test]
fn constant_matrix_gather_accepts_vector_positions() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let table = weight(&mut g, DataType::Float32, &[3, 4], &[1f32; 12]);
    let ids = weight(&mut g, DataType::Int64, &[2], &[-1i64, 0]);
    let rows = op(&mut g, "Gather", &[table, ids], &[2, 4], &[]);
    let y = op(&mut g, "Add", &[x, rows], &[2, 4], &[]);
    g.add_output(y);
    plan(&g).unwrap();
}

#[test]
fn infinite_attention_bias_does_not_narrow_a_finite_sentinel() {
    plan(&infinite_attention_bias(f32::NEG_INFINITY)).unwrap();
    assert!(plan(&infinite_attention_bias(f32::MIN)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_infinite_attention_bias_keeps_hidden_rows_zero() {
    let values = [[2.; 8], [8.; 8], [4.; 8]].concat();
    let out = run_native_inputs(
        infinite_attention_bias(f32::NEG_INFINITY),
        &[&[0.; 32], &[0.; 24], &values],
        Some(&[1, 1, 0, 0, 0, 0]),
    );
    let e = std::f32::consts::E;
    for head in out[0].chunks_exact(16) {
        let expected = (2. + 8. * e) / (1. + e);
        assert!(
            head[..8].iter().all(|v| (v - expected).abs() < 0.01),
            "{head:?}"
        );
        assert_eq!(head[8..], [0.; 8]);
    }
}

#[test]
fn borrowed_index_table_folds_without_changing_the_partition_abi() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let table = g.create_value(DataType::Int64, static_shape([257]));
    g.set_initializer(
        table,
        WeightRef::Unresolved {
            dtype: DataType::Int64,
            dims: vec![257],
        },
    );
    g.add_input(table);
    let x = g.create_value(DataType::Float32, static_shape([3, 1, 7]));
    g.add_input(x);
    let offsets = weight(&mut g, DataType::Int64, &[3], &[-1i64, 0, 1]);
    let idx = g.create_value(DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(offsets)],
        vec![idx],
    ));
    let y = op(&mut g, "Gather", &[x, idx], &[3, 1, 7], &[]);
    g.add_output(y);
    let mut data = [0i64; 257];
    data[256] = 2;
    let check = |bytes: &[u8]| borrowed_plan(&g, &HashMap::from([(table, bytes)]));
    let plan = check(bytemuck::cast_slice(&data)).unwrap();
    assert_eq!(plan.inputs.len(), 1);
    assert_eq!(plan.inputs.values().next().unwrap().0, 1);
    assert!(matches!(
        g.initializer(table),
        Some(WeightRef::Unresolved { .. })
    ));
    assert!(check(bytemuck::cast_slice(&data[..256])).is_err());
    data[256] = 3;
    assert!(check(bytemuck::cast_slice(&data)).is_err());
}

#[test]
fn fixed_gather_bounds_runs_and_checks_indices() {
    plan(&fixed_gather(&[1, 2, -3, 1])).unwrap();
    assert!(plan(&fixed_gather(&[-4])).is_err());
    assert!(plan(&fixed_gather(&[1; 17])).is_err());
    plan(&fixed_gather(&[0, 1, 2].repeat(8))).unwrap();
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fixed_gather_preserves_run_order_and_duplicates() {
    let data = (0..21).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native(fixed_gather(&[1, 2, -3, 1]), &[&data]);
    assert_eq!(y[0], [&data[7..], &data[..14]].concat());
}

#[test]
fn scalar_visibility_compares_before_narrowing() {
    let g = scalar_visibility(-1);
    let plan = borrowed_plan(&g, &HashMap::new()).unwrap();
    let mask = plan
        .inputs
        .values()
        .find_map(|(_, transform)| match transform {
            Some(Transform::Mask(mask)) => Some(mask),
            _ => None,
        })
        .unwrap();
    for (value, expected) in [
        (1f32.next_down(), 1.),
        (1., 0.),
        (1f32.next_up(), 0.),
        (f32::NAN, 0.),
    ] {
        let mut dst = [-1.];
        mask.write(bytemuck::cast_slice(&[0f32, value]), &mut dst)
            .unwrap();
        assert_eq!(dst, [expected]);
    }
    assert!(mask.write(&[0; 4], &mut [0.]).is_err());
    for bad in [-3, 2] {
        assert!(build(&scalar_visibility(bad)).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scalar_visibility_selects_on_full_precision() {
    for (value, expected) in [(1f32.next_down(), 2.), (1., -1.)] {
        assert_eq!(
            run_native(scalar_visibility(-1), &[&[1., value]])[0],
            [expected; 4]
        );
    }
}

#[test]
fn causal_visibility_folds_privately() {
    let g = causal_visibility();
    assert_eq!(borrowed_plan(&g, &HashMap::new()).unwrap().inputs.len(), 1);
    assert_eq!(g.num_nodes(), 3);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_causal_visibility_preserves_integer_order() {
    assert_eq!(
        run_native(causal_visibility(), &[&[1.; 9]])[0],
        [0., 1., 1., 0., 0., 1., 0., 0., 0.]
    );
}

#[test]
fn group_visibility_uses_one_exact_code_per_token() {
    let g = group_visibility(4096, false);
    let plan = build(&g).unwrap();
    let mask = plan
        .inputs
        .iter()
        .find_map(|(port, (_, t))| match t {
            Some(Transform::Mask(m)) => {
                assert_eq!(port.shape(), [2, 4096]);
                Some(m)
            }
            _ => None,
        })
        .unwrap();
    let ids: Vec<i64> = (0..4096)
        .map(|n| i64::MAX - n)
        .chain(std::iter::repeat_n(i64::MIN, 4096))
        .collect();
    let mut dst = vec![0f32; 8192];
    let bytes = bytemuck::cast_slice(&ids);
    assert!(mask.write(&bytes[1..], &mut dst).is_err());
    mask.write(bytes, &mut dst).unwrap();
    let codes: HashSet<_> = dst[..4096]
        .iter()
        .map(|&x| f16::from_f32(x).to_bits())
        .collect();
    assert_eq!(codes.len(), 4096);
    assert!(dst[4096..].iter().all(|&x| x == dst[4096]));
    assert!(build(&group_visibility(4097, false)).is_err());
    let mut g = group_visibility(3, false);
    let other = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.add_input(other);
    let u = g.uses(g.inputs()[0])[0].0;
    g.replace_input(u, 0, Some(other));
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_group_visibility_compares_full_width_labels() {
    let ids = [i64::MAX, i64::MAX - 1, i64::MAX, i64::MIN, 0, 0];
    for reverse in [false, true] {
        let y = run_native_inputs(
            group_visibility(3, reverse),
            &[],
            Some(bytemuck::cast_slice(&ids)),
        );
        assert_eq!(
            y[0],
            [
                1., 0., 1., 0., 1., 0., 1., 0., 1., 1., 0., 0., 0., 1., 1., 0., 1., 1.
            ]
        );
    }
}

#[test]
fn integer_gather_promotes_only_fixed_selections() {
    let mut g = integer_gather();
    build(&g).unwrap();
    let gather = g.node(g.uses(g.inputs()[0])[0].0);
    let idx = gather.inputs()[1].unwrap();
    g.add_input(idx);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_integer_gather_keeps_duplicates() {
    let x = [4i64, 8, 16, -1, -2, -3];
    let y = run_native_inputs(integer_gather(), &[], Some(bytemuck::cast_slice(&x)));
    assert_eq!(y[0], [16., 4., 8., 8., -3., -1., -2., -2.]);
}

#[test]
fn fourier_suffix_requires_fixed_coordinates() {
    let mut g = fourier_coordinates(
        false,
        Some(false),
        2,
        false,
        None,
        CoordinateSuffix::Concat(0.375),
    );
    let count = |g: &Graph| {
        build(g)
            .unwrap()
            .inputs
            .values()
            .filter(|(_, t)| matches!(t, Some(Transform::Fourier(_))))
            .count()
    };
    assert_eq!(count(&g), 2);
    for (pads, expected) in [([0, 1], 2), ([0, 2], 2), ([1, 0], 0), ([1, 1], 0)] {
        let mut padded = fourier_coordinates(
            false,
            Some(false),
            2,
            false,
            None,
            CoordinateSuffix::Pad(pads, None),
        );
        assert_eq!(count(&padded), expected);
        let id = padded
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "Pad")
            .unwrap()
            .0;
        padded
            .node_mut(id)
            .attributes_mut()
            .insert("mode".into(), Attribute::String(b"edge".to_vec()));
        assert_eq!(count(&padded), 0);
    }
    let fixed = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Concat" && n.attr("axis").unwrap().as_int() == Some(0))
        .unwrap()
        .inputs()[1]
        .unwrap();
    g.add_input(fixed);
    assert_eq!(count(&g), 0);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fourier_suffix_bypasses_live_scale() {
    for (suffix, fill) in [
        (CoordinateSuffix::Concat(0.375), 0.375),
        (CoordinateSuffix::Pad([0, 1], None), 0.),
        (CoordinateSuffix::Pad([0, 1], Some(0.375)), 0.375),
    ] {
        let g = fourier_coordinates(false, Some(true), 2, false, None, suffix);
        let outputs = run_native(g, &[&[0.431, 0.731]]);
        for (j, x) in [0.431f32 * 1000., 0.731 * 1000., fill]
            .into_iter()
            .enumerate()
        {
            for (i, w) in [0.94537, 0.5002, -0.24433].into_iter().enumerate() {
                let (s, c) = (x * w).sin_cos();
                let k = j * 6 + i;
                for (row, a, b) in [(&outputs[0], s, c), (&outputs[1], c, s)] {
                    assert!((row[k] + a).abs() < 0.001 && (row[k + 3] + b).abs() < 0.001);
                }
            }
        }
    }
}
