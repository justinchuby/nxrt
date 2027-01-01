use super::*;

#[test]
fn prefix_visibility_requires_private_indices_and_binary_segments() {
    let mut g = prefix_visibility([0, 1, 2], 1.);
    let plan = build(&g).unwrap();
    let mask = plan
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut dst = [-1.; 6];
    mask.write(bytemuck::cast_slice(&[0f32, 0., 0., -1., 0., 0.]), &mut dst)
        .unwrap();
    assert_eq!(dst, [0., 0., 0., 1., 1., 1.]);
    for invalid in [4f32, -5., f32::NAN] {
        assert!(
            mask.write(bytemuck::cast_slice(&[invalid; 6]), &mut dst)
                .is_err()
        );
    }
    let index = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Gather")
        .unwrap()
        .inputs()[1]
        .unwrap();
    let leak = op(
        &mut g,
        "Cast",
        &[index],
        &[2, 1],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(leak);
    assert!(build(&g).is_err());
    assert!(build(&prefix_visibility([0, 2, 1], 1.)).is_err());
    assert!(build(&prefix_visibility([0, 1, 2], 0.5)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_visibility_sums_before_narrowing() {
    let out = run_native(
        prefix_visibility([0, 1, 2], 1.),
        &[&[1., 0.9999, 0., 1., 1., 1.]],
    );
    assert_eq!(out[0], [1., 0., 0., 1., 1., 1., 1., 1., 1., 1.]);
}

#[test]
fn repeated_scale_uses_distinct_mil_constants_with_one_payload() {
    let p = plan(&repeated_scale()).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32; 3])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = const(").count(), 3);
    assert_eq!(u32::from_le_bytes(mil.weights[..4].try_into().unwrap()), 1);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_repeated_scale_preserves_each_channel() {
    let out = run_native(repeated_scale(), &[&[2.; 144], &[3.; 288], &[1.; 48]]);
    for (i, values) in out.iter().enumerate() {
        for (j, &actual) in values.iter().enumerate() {
            let scale = ((j % 24) as f32 - 10.) / 32.;
            assert_eq!(actual, [2. * scale, 3. * scale, 1. + scale][i]);
        }
    }
}

#[test]
fn shared_patch_filter_only_accepts_filter_consumers() {
    let (mut g, filter) = shared_patch_filter();
    let p = plan(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32; 2])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = conv(").count(), 2);
    assert_eq!(mil.text.matches(" = const(").count(), 1);
    assert!(!mil.text.contains("reshape("));
    let leaked = op(&mut g, "Neg", &[filter], &[2, 2, 2, 3], &[]);
    g.add_output(leaked);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_shared_patch_filter_preserves_both_planes() {
    let (g, _) = shared_patch_filter();
    let out = run_native(g, &[&[1.; 48], &[2.; 12]]);
    for (i, y) in out.iter().enumerate() {
        for (channel, values) in y.chunks_exact(y.len() / 2).enumerate() {
            let expected = (66 + 144 * channel) as f32 / 32. * (i + 1) as f32;
            assert!(values.iter().all(|&v| v == expected));
        }
    }
}

#[test]
fn coordinate_bank_tiles_only_complete_rows() {
    for (tokens, expected) in [
        (1024, Some(vec![16384])),
        (1025, None),
        (2048, Some(vec![256, 128])),
    ] {
        let plan = build(&coordinate_rows(0, false, tokens)).unwrap();
        let shape = plan.inputs.iter().find_map(|(port, (_, transform))| {
            matches!(transform, Some(Transform::Coordinates(_))).then(|| port.shape().to_vec())
        });
        assert_eq!(shape, expected);
    }
}

#[test]
fn coordinate_bank_key_tracks_content_and_failed_writes() {
    let key = crate::CoordinateKey::default();
    let mut bytes = [1, 2, 3, 4];
    key.stage(&bytes, || Ok(())).unwrap();
    key.stage(&bytes, || panic!("repeated write")).unwrap();
    bytes[3] = 5;
    assert!(
        key.stage(&bytes, || Err(crate::error("incomplete")))
            .is_err()
    );
    bytes[3] = 4;
    let mut wrote = false;
    key.stage(&bytes, || {
        wrote = true;
        Ok(())
    })
    .unwrap();
    assert!(wrote);

    let large = vec![0; 256 * 1024 + 1];
    key.stage(&large, || Ok(())).unwrap();
    assert!(key.stage(&large, || Err(crate::error("uncached"))).is_err());
}

#[test]
fn coordinate_bank_reuses_only_matching_axes_within_a_batch() {
    let plan = build(&coordinate_bank(0, true)).unwrap();
    let bank = plan
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Coordinates(bank)) => Some(bank),
            _ => None,
        })
        .unwrap();
    let input = [
        1f32, 1., 3., 4., 5., 5., 0., 0., 0., 3., 2., 2., 6., 6., 7., 0., 0., 0.,
    ];
    let mut table = [f32::NAN; 60];
    bank.write(bytemuck::cast_slice(&input), &mut table)
        .unwrap();
    for (i, row) in table[..30].chunks_exact(5).enumerate() {
        let c = &table[30 + i * 5..][..5];
        assert_eq!((row[0], c[0]), (0., 1.));
        for j in 0..4 {
            let axis = j % 2;
            let value = input[i / 3 * 9 + axis * 3 + i % 3];
            let angle = (value / [12., 20.][axis] * 2. - 1.) * [1.57f32, 15707.963][j / 2];
            assert_eq!((row[j + 1], c[j + 1]), angle.sin_cos());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_tiled_coordinate_bank() {
    let tokens = 2048;
    let data = (0..6 * tokens)
        .map(|i| {
            let t = i % tokens;
            let p = if (i / tokens) % 3 == 0 {
                t / 64
            } else {
                t % 64
            };
            (p as f32 + 0.123 + (i / (3 * tokens)) as f32) * 0.031
        })
        .collect::<Vec<_>>();
    let out = run_native(coordinate_rows(0, false, tokens), &[&data]);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].len(), tokens * 8);
    assert_eq!(out[1].len(), tokens * 8);
    for (i, (&s, &c)) in out[0].iter().zip(&out[1]).enumerate() {
        let axis = i % 2;
        let x = data[(i / (tokens * 4) * 3 + axis) * tokens + i / 4 % tokens];
        let angle = (x / [12., 20.][axis] * 2. - 1.) * [1.57f32, 15707.963][i / 2 % 2];
        assert!((s + angle.sin()).abs() < 0.001);
        assert!((c + angle.cos()).abs() < 0.001);
    }
}

#[test]
fn coordinate_bank_requires_leading_axes_and_immutable_divisors() {
    for pad in [true, false] {
        let mut g = coordinate_bank(0, pad);
        let plan = build(&g).unwrap();
        let banks = plan
            .inputs
            .iter()
            .filter_map(|(port, (_, transform))| match transform {
                Some(Transform::Coordinates(bank)) => Some((port, bank)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(banks.len(), 1);
        for (port, bank) in banks {
            assert_eq!(port.shape(), [if pad { 60 } else { 48 }]);
            assert!(bank.write(&[], &mut [0.; 24]).is_err());
        }
        let divisor = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Div")
            .unwrap()
            .inputs()[1]
            .unwrap();
        g.add_input(divisor);
        for graph in [g, coordinate_bank(1, pad)] {
            if let Ok(plan) = build(&graph) {
                assert!(
                    !plan
                        .inputs
                        .values()
                        .any(|(_, t)| matches!(t, Some(Transform::Coordinates(_))))
                );
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_coordinate_bank_preserves_axis_order_and_large_phases() {
    let input: Vec<f32> = (0..18).map(|i| 0.1 + i as f32 * 0.031).collect();
    for pad in [false, true] {
        let out = run_native(coordinate_bank(0, pad), &[&input]);
        let mut phases = Vec::new();
        for batch in input.chunks_exact(9) {
            for token in 0..3 {
                if pad {
                    phases.push(0.);
                }
                for f in [1.57f32, 15707.963] {
                    phases.push((batch[token] / 12. * 2. - 1.) * f);
                    phases.push((batch[token + 3] / 20. * 2. - 1.) * f);
                }
            }
        }
        assert_eq!(out[0].len(), phases.len());
        for (i, p) in phases.iter().enumerate() {
            assert!((out[0][i] + p.sin()).abs() < 0.001);
            assert!((out[1][i] + p.cos()).abs() < 0.001);
        }
    }
}

#[test]
fn offset_tables_require_one_private_row_domain() {
    let (mut g, ids) = offset_tables(5);
    let p = build(&g).unwrap();
    let offsets = p
        .inputs
        .values()
        .filter_map(|(_, t)| match t {
            Some(Transform::Offsets(o)) => Some(o),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), 1);
    let buf = ane::TensorData::from_slice(&[0u16; 6], [2, 3]).unwrap();
    let mask = [1f32, 0.9999, 0., 1., 1., 1.];
    offsets[0].write(bytemuck::cast_slice(&mask), &buf).unwrap();
    assert_eq!(&*buf.read::<u16>().unwrap(), &[4, 0, 4, 2, 3, 4]);
    for x in [10f32, f32::INFINITY, f32::NAN] {
        assert!(
            offsets[0]
                .write(bytemuck::cast_slice(&[x; 6]), &buf)
                .is_err()
        );
    }
    let escaped = op(
        &mut g,
        "Cast",
        &[ids],
        &[2, 3],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(escaped);
    assert!(build(&g).is_err());
    assert!(build(&offset_tables(6).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_offset_tables_share_indices_without_rounding() {
    let out = run_native(offset_tables(5).0, &[&[1., 0.9999, 0., 1., 1., 1.]]);
    for (i, actual) in out.iter().enumerate() {
        let expected = [4, 0, 4, 2, 3, 4]
            .into_iter()
            .flat_map(|r| (0..4).map(move |j| (i * 32 + 4 * r + j) as f32))
            .collect::<Vec<_>>();
        assert_eq!(actual, &expected);
    }
}

#[test]
fn length_visibility_compares_before_cast_and_rejects_integer_math() {
    let (mut g, ids, selected) = length_visibility();
    let p = build(&g).unwrap();
    let mask = p
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut out = [0.; 8];
    mask.write(bytemuck::cast_slice(&[2049i64, 0]), &mut out)
        .unwrap();
    assert_eq!(out, [1., 1., 1., 0., 1., 0., 0., 0.]);
    mask.write(bytemuck::cast_slice(&[i64::MIN, i64::MAX]), &mut out)
        .unwrap();
    assert_eq!(out, [0., 0., 0., 0., 1., 1., 1., 1.]);
    let sum = op(&mut g, "Add", &[selected, ids], &[2, 4], &[]);
    g.value_mut(sum).set_dtype(DataType::Int64);
    let leaked = op(
        &mut g,
        "Cast",
        &[sum],
        &[2, 4],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(leaked);
    assert!(build(&g).is_err());
    let (mut g, ids, _) = length_visibility();
    g.add_input(ids);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_length_visibility_separates_predicates_and_positions() {
    let y = run_native_inputs(
        length_visibility().0,
        &[],
        Some(bytemuck::cast_slice(&[2049i64, 0])),
    );
    assert_eq!(y[0], [1., 1., 1., 0., 1., 0., 0., 0.]);
    // The position output is FP16 compute. The Less predicate above must
    // still distinguish 2048 from 2049 before any narrowing.
    // 2049 is exactly halfway between adjacent FP16 values.
    let rounded = y[1][0];
    assert!(rounded == 2048. || rounded == 2050.);
    assert_eq!(
        y[1],
        [rounded, 0., 2048., rounded, 7., 0., 0., 2048., 0., 8.]
    );
}

#[test]
fn bf16_round_trip_requires_private_computed_activations() {
    let mut g = round_trip_cast(1);
    let p = build(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32])
        .unwrap()
        .mil()
        .unwrap();
    assert!(mil.text.contains("floor("));
    let mid = g.node(NodeId(1)).outputs()[0].unwrap();
    g.add_output(mid);
    assert!(build(&g).is_err());

    let mut g = round_trip_cast(1);
    let x = g.inputs()[0];
    let cast = g.node(NodeId(1)).clone();
    g.replace_node(NodeId(1), cast.with_inputs(vec![Some(x)]));
    assert!(build(&g).is_err());

    let mut g = fourier_pair(false);
    let coord = g.inputs()[0];
    let input = g.create_value(DataType::Float32, static_shape([1]));
    g.set_inputs(vec![input]);
    let computed = op(&mut g, "Identity", &[input], &[1], &[]);
    let narrow = g.create_value(DataType::BFloat16, static_shape([1]));
    for (x, y, to) in [(computed, narrow, 16), (narrow, coord, 1)] {
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
        cast.attributes.insert("to".into(), Attribute::Int(to));
        g.insert_node(cast);
    }
    let plan = build(&g).unwrap();
    assert!(plan.inputs.values().all(|(_, t)| t.is_none()));
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_bf16_round_trip() {
    let data = (0..0x7c00)
        .flat_map(|i| [-1., 1.].map(|sign| sign * half::f16::from_bits(i).to_f32()))
        .collect::<Vec<_>>();
    let y = run_native(round_trip_cast(data.len() / 1024), &[&data]);
    for (&a, &v) in data.iter().zip(&y[0]) {
        let wanted = half::f16::from_f32(half::bf16::from_f32(a).to_f32()).to_f32();
        assert_eq!(v, wanted, "{a}");
    }
}

#[test]
fn truncate_before_fourier_scaling_only_on_private_branch() {
    let (mut g, integer) = truncated_coordinates(true);
    let p = build(&g).unwrap();
    assert!(p.inputs.values().any(|(slot, t)| *slot == 0 && t.is_none()));
    let mut count = 0;
    for (_, transform) in p.inputs.values() {
        if let Some(Transform::Fourier(f)) = transform {
            for (val, expected) in [(1.99999, 1f32), (-1.99999, -1.), (-0.99999, 0.)] {
                let mut dst = [0.; 6];
                f.write(val, &mut dst);
                let (s, c) = (expected * 1000. * 0.94537).sin_cos();
                assert!([(s, c), (c, s)].contains(&(dst[0], dst[3])));
            }
            count += 1;
        }
    }
    assert_eq!(count, 2);
    g.add_output(integer);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_truncation_does_not_round_or_change_siblings() {
    let (g, _) = truncated_coordinates(false);
    let out = run_native(g, &[&[1.99999, -1.99999, -0.99999, 2.5]]);
    assert_eq!(out[0], [-1., 1., 0., -2.]);
    assert_eq!(out[1], [-2., 2., 1., -2.5]);
}

#[test]
fn lifted_visibility_requires_fixed_axes() {
    let (mut g, axes) = lifted_mask();
    assert!(
        build(&g)
            .unwrap()
            .inputs
            .values()
            .any(|(_, t)| matches!(t, Some(Transform::Mask(_))))
    );
    g.add_input(axes);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_lifted_visibility_keeps_tiny_nonzero() {
    let out = run_native(lifted_mask().0, &[&[0., -1e-30, 1e-30, -0.]]);
    assert_eq!(out[0], [-1., 2., 2., -1.]);
}

#[test]
fn gathered_filter_is_one_constant_and_requires_fixed_valid_taps() {
    let (mut g, ids) = gathered_filter(1);
    let p = build(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = const(").count(), 1);
    assert!(!mil.text.contains("gather(") && !mil.text.contains("reshape("));
    g.add_input(ids);
    assert!(build(&g).is_err());
    assert!(build(&gathered_filter(2).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_gathered_filter_keeps_repeated_negative_taps() {
    let out = run_native(
        gathered_filter(1).0,
        &[&[1., 0., 0., 1., 2., 0., 0., 1., 1., 0., 0., 2.]],
    );
    assert_eq!(out[0], [9., 13., 25., 29.]);
}
