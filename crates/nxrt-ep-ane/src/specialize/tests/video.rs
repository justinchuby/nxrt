use super::*;

#[test]
fn video_input_keeps_logical_geometry_private() {
    for swap in [false, true] {
        let mut g = video_input_view(swap);
        let plan = build(&g).unwrap();
        assert_eq!(plan.inputs.keys().next().unwrap().shape(), [2, 3, 8, 8]);
        let x = g.inputs()[0];
        let z = op(&mut g, "Relu", &[x], &[2, 3, 2, 4, 8], &[]);
        g.add_output(z);
        assert!(build(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_input_keeps_frame_order() {
    let data: Vec<_> = (0..384).map(|i| i as f32).collect();
    let mut expected = Vec::new();
    for b in 0..2 {
        for t in 0..2 {
            for c in 0..3 {
                let start = ((b * 3 + c) * 2 + t) * 32;
                expected.extend_from_slice(&data[start..start + 32]);
            }
        }
    }
    assert_eq!(run_native(video_input_view(true), &[&data])[0], expected);
    assert_eq!(run_native(video_input_view(false), &[&data])[0], data);
}

#[test]
fn spatial_views_choose_shuffles_only_for_large_square_pairs() {
    for (g, expected) in [
        (shuffled_frames(), Some("depth_to_space")),
        (split_frames([2, 3, 2, 64, 100]), None),
        (
            spatial_shuffle(2, 4, 32, 64, 2, false),
            Some("pixel_shuffle"),
        ),
        (
            spatial_shuffle(2, 4, 32, 64, 2, true),
            Some("space_to_depth"),
        ),
        (
            spatial_tokens(2, 4, 32, 64, 2, true),
            Some("space_to_depth"),
        ),
        (
            spatial_tokens(2, 4, 32, 64, 2, false),
            Some("depth_to_space"),
        ),
        (video_tokens(2, 4, 32, 64, 2, false), Some("depth_to_space")),
        (video_tokens(2, 4, 32, 64, 2, true), Some("space_to_depth")),
        (spatial_tokens(1, 4, 32, 48, 2, false), None),
        (spatial_tokens(1, 4, 64, 64, 3, false), None),
        (
            shuffle_view(
                [1, 4, 128, 128],
                [1, 4, 64, 2, 64, 2],
                [0, 2, 4, 5, 3, 1],
                [1, 64, 64, 16],
            ),
            None,
        ),
    ] {
        let p = plan(&g).unwrap();
        let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
        let ops = program.operations();
        let shuffles = ops
            .iter()
            .filter(|op| {
                matches!(
                    op.as_str(),
                    "pixel_shuffle" | "space_to_depth" | "depth_to_space"
                )
            })
            .map(|s| s.as_str())
            .collect::<Vec<_>>();
        assert_eq!(shuffles, expected.as_slice(), "{ops:?}");
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_spatial_shuffle_preserves_pixel_and_channel_order() {
    for (n, c, h, w, b) in [
        (2, 4, 32, 64, 2),
        (1, 4, 32, 48, 2),
        (1, 16, 33, 35, 2),
        (1, 1, 128, 128, 2),
        (1, 3, 64, 96, 2),
    ] {
        for frames in [0, 1, 4] {
            let t = frames.max(1);
            let image = (0..n * c * t * h * w * b * b)
                .map(|i| (i % 2039) as f32)
                .collect::<Vec<_>>();
            let mut packed = vec![0.; image.len()];
            for (i, &value) in image.iter().enumerate() {
                let x = i % (w * b);
                let y = i / (w * b) % (h * b);
                let plane = i / (w * b * h * b);
                let frame = plane % t;
                let channel = plane / t % c;
                let batch = plane / (t * c);
                let tile = (y / b) * w + x / b;
                let phase = (y % b) * b + x % b;
                let index = if frames > 0 {
                    (((batch * t + frame) * h * w + tile) * b * b + phase) * c + channel
                } else {
                    (plane * b * b + phase) * h * w + tile
                };
                packed[index] = value;
            }
            if frames == 4 {
                let alternate = shuffle_view(
                    [n, t * h * w, b * b * c],
                    [n, t, h, w, b, b, 1, c],
                    [0, 7, 1, 6, 2, 4, 3, 5],
                    [n, c, t * h * b, w * b],
                );
                let out = run_native(alternate, &[&packed]);
                assert!(out[0] == image, "temporal axis after spatial axes");
            }
            let graph = match frames {
                0 => spatial_shuffle,
                1 => spatial_tokens,
                _ => video_tokens,
            };
            for (down, source, expected) in [(true, &image, &packed), (false, &packed, &image)] {
                let out = run_native(graph(n, c, h, w, b, down), &[source]);
                assert_eq!(out[0].len(), expected.len());
                for (i, (a, e)) in out[0].iter().zip(expected).enumerate() {
                    assert_eq!(a, e, "frames={frames} down={down} index={i}");
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reassembled_frames_restore_channels_after_spatial_shuffle() {
    let data = (0..6 * 40 * 40 * 8)
        .map(|i| (i % 2039) as f32)
        .collect::<Vec<_>>();
    let actual = run_native(shuffled_frames(), &[&data]);
    for (i, &value) in actual[0].iter().enumerate() {
        let x = i % 80;
        let y = i / 80 % 80;
        let plane = i / 6400;
        let c = plane / 3 % 2;
        let frame = plane / 6 * 3 + plane % 3;
        let tile = (frame * 40 + y / 2) * 40 + x / 2;
        let phase = y % 2 * 2 + x % 2;
        assert_eq!(value, data[(tile * 4 + phase) * 2 + c], "index {i}");
    }
}

#[test]
fn high_rank_shuffle_requires_a_valid_internal_permutation() {
    for (perm, valid) in [(vec![0, 3, 1, 4, 2], true), (vec![0, 3, 1, 1, 2], false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 6, 4, 2]));
        g.add_input(x);
        let shape = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 3, 4, 2]);
        let view = op(&mut g, "Reshape", &[x, shape], &[1, 2, 3, 4, 2], &[]);
        let t = op(
            &mut g,
            "Transpose",
            &[view],
            &[1, 4, 2, 2, 3],
            &[("perm", Attribute::Ints(perm))],
        );
        let flat = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, 12]);
        let y = op(&mut g, "Reshape", &[t, flat], &[1, 4, 12], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_output(t);
        assert!(build(&g).is_err());
    }
}

#[test]
fn instance_norm_checks_channel_affine_and_epsilon() {
    for (count, eps, valid) in [
        (2, 1e-5, true),
        (1, 1e-5, false),
        (2, 0., false),
        (2, f32::NAN, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 2, 16]));
        g.add_input(x);
        let scale = weight(&mut g, DataType::Float32, &[count], &vec![1f32; count]);
        let bias = weight(&mut g, DataType::Float32, &[2], &[0f32; 2]);
        let y = op(
            &mut g,
            "InstanceNormalization",
            &[x, scale, bias],
            &[1, 2, 16],
            &[("epsilon", Attribute::Float(eps))],
        );
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
    }
}

#[test]
fn constant_matrix_gather_resolves_negative_indices_and_checks_bounds() {
    for (last, valid) in [(-4i64, true), (4, false), (-5, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 2, 2]));
        g.add_input(x);
        let table = weight(&mut g, DataType::Float32, &[2, 4], &[1f32; 8]);
        let ids = weight(&mut g, DataType::Int64, &[2, 2], &[0, 1, -1, last]);
        let bias = op(
            &mut g,
            "Gather",
            &[table, ids],
            &[2, 2, 2],
            &[("axis", Attribute::Int(-1))],
        );
        let y = op(&mut g, "Add", &[x, bias], &[2, 2, 2], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(table);
        assert!(build(&g).is_err());
    }
}

#[test]
fn flattened_batch_norm_requires_immutable_statistics_through_identity() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 8]));
    g.add_input(x);
    let flat = op(
        &mut g,
        "Flatten",
        &[x],
        &[4, 8],
        &[("axis", Attribute::Int(-1))],
    );
    let zero = weight(&mut g, DataType::Float32, &[8], &[0f32; 8]);
    let one = weight(&mut g, DataType::Float32, &[8], &[1f32; 8]);
    let var = weight(&mut g, DataType::Float32, &[8], &[2f32; 8]);
    let alias = op(&mut g, "Identity", &[var], &[8], &[]);
    let y = op(
        &mut g,
        "BatchNormalization",
        &[flat, one, zero, zero, alias],
        &[4, 8],
        &[],
    );
    g.add_output(y);
    build(&g).unwrap();
    g.add_input(var);
    assert!(build(&g).is_err());
}

#[test]
fn unit_vector_fusion_requires_same_source_and_exact_l2_geometry() {
    for (power, axis, same, valid) in [
        (2f32, -1i64, true, true),
        (3., -1, true, false),
        (2., 1, true, false),
        (2., -1, false, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [1, 4, 16];
        let x = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(x);
        let a = op(&mut g, "Abs", &[x], &shape, &[]);
        let exp = weight(&mut g, DataType::Float32, &[], &[power]);
        let s = op(&mut g, "Pow", &[a, exp], &shape, &[]);
        let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
        let r = op(&mut g, "ReduceSum", &[s, axes], &[1, 4, 1], &[]);
        let half = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
        let root = op(&mut g, "Pow", &[r, half], &[1, 4, 1], &[]);
        let eps = weight(&mut g, DataType::Float32, &[], &[1e-12f32]);
        let c = op(&mut g, "Clip", &[root, eps], &[1, 4, 1], &[]);
        let target = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, 16]);
        let d = op(&mut g, "Expand", &[c, target], &shape, &[]);
        let y = op(&mut g, "Div", &[if same { x } else { a }, d], &shape, &[]);
        g.add_output(y);
        assert_eq!(
            matches!(
                Region::detect(&Source::from(&g), producer(&g, y, "Div").unwrap()).unwrap(),
                Some(Region::UnitVector(_, -1))
            ),
            valid
        );
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(eps);
        assert!(build(&g).is_err());
    }
}

#[test]
fn channel_bias_requires_complete_ordered_slices() {
    let (mut g, part) = channel_bias_graph(2);
    build(&g).unwrap();
    let bias = g.node(g.value(part).producer().unwrap()).inputs()[1].unwrap();
    g.add_input(bias);
    assert!(build(&g).is_err());
    for start in [1, 3] {
        assert!(build(&channel_bias_graph(start).0).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_channel_bias_keeps_each_axis_and_batch() {
    let (g, _) = channel_bias_graph(2);
    let x: Vec<_> = (0..120).map(|v| v as f32).collect();
    let y = run_native(g, &[&x]);
    for (i, &v) in y[0].iter().enumerate() {
        let token = i / 5 % 12;
        let c = i % 5;
        let k = if c < 2 {
            token / 6 * 2 + c
        } else {
            token % 3 * 3 + c - 2
        };
        assert_eq!(v, x[i] + (k + 1) as f32, "element {i}");
    }
}

#[test]
fn stack_keeps_both_trigonometric_sources_live() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 2, 4, 8];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let pair = ["Sin", "Cos"].map(|kind| {
        let trig = op(&mut g, kind, &[x], &shape, &[]);
        op(&mut g, "Unsqueeze", &[trig, axis], &[1, 2, 4, 8, 1], &[])
    });
    let cat = op(
        &mut g,
        "Concat",
        &pair,
        &[1, 2, 4, 8, 2],
        &[("axis", Attribute::Int(4))],
    );
    let flat = weight(&mut g, DataType::Int64, &[4], &[1i64, 2, 4, 16]);
    let y = op(&mut g, "Reshape", &[cat, flat], &[1, 2, 4, 16], &[]);
    g.add_output(y);
    build(&g).unwrap();
    g.add_output(pair[1]);
    assert!(build(&g).is_err());
}

#[test]
fn one_sided_clip_rank_expansion_and_tile_validate_constants() {
    for (repeat, valid) in [(2i64, true), (0, false), (3, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 1]));
        g.add_input(x);
        let lo = weight(&mut g, DataType::Float32, &[], &[-1f32]);
        let hi = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
        let a = op(&mut g, "Clip", &[x, lo], &[2, 1], &[]);
        let c = op(&mut g, "Clip", &[a, lo, hi], &[2, 1], &[]);
        g.set_node_inputs(
            g.value(c).producer().unwrap(),
            vec![Some(a), None, Some(hi)],
        );
        let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 2, 1]);
        let e = op(&mut g, "Expand", &[c, shape], &[2, 2, 1], &[]);
        let reps = weight(&mut g, DataType::Int64, &[3], &[1i64, repeat, 3]);
        let y = op(&mut g, "Tile", &[e, reps], &[2, 4, 3], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(hi);
        assert!(build(&g).is_err());
    }
}

#[test]
fn singleton_promotion_proves_every_consumer_before_cast() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([1]));
    g.add_input(x);
    let repeats = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let expanded = g.create_value(DataType::Int64, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(x), Some(repeats)],
        vec![expanded],
    ));
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let column = g.create_value(DataType::Int64, static_shape([2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(expanded), Some(axis)],
        vec![column],
    ));
    let cast = op(
        &mut g,
        "Cast",
        &[column],
        &[2, 1],
        &[("to", Attribute::Int(1))],
    );
    let y = op(&mut g, "Cos", &[cast], &[2, 1], &[]);
    g.add_output(y);
    let plan = build(&g).unwrap();
    assert_eq!(plan.inputs.len(), 1);
    let mut escaped = g.clone();
    escaped.add_output(column);
    assert!(build(&escaped).is_err());
    let bad = op(&mut g, "Add", &[x, cast], &[2, 1], &[]);
    g.add_output(bad);
    assert!(build(&g).is_err());
}

#[test]
fn grouped_view_preserves_spatial_dimension_and_checks_affine() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 8, 128, 128]));
    g.add_input(x);
    let shape = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, -1]);
    let view = op(&mut g, "Reshape", &[x, shape], &[1, 4, 32768], &[]);
    let scale = weight(&mut g, DataType::Float32, &[4], &[1f32; 4]);
    let bias = weight(&mut g, DataType::Float32, &[4], &[0f32; 4]);
    let norm = op(
        &mut g,
        "InstanceNormalization",
        &[view, scale, bias],
        &[1, 4, 32768],
        &[],
    );
    let restore = weight(&mut g, DataType::Int64, &[4], &[1i64, 8, 128, 128]);
    let y = op(&mut g, "Reshape", &[norm, restore], &[1, 8, 128, 128], &[]);
    g.add_output(y);
    assert!(matches!(
        Region::detect(&Source::from(&g), producer(&g, y, "Reshape").unwrap()).unwrap(),
        Some(Region::GroupView { groups: 4, .. })
    ));
    build(&g).unwrap();
    g.add_input(bias);
    assert!(build(&g).is_err());
}

#[test]
fn explicit_float_stash_matches_default_and_rejects_other_types() {
    for (stash, valid) in [(1, true), (10, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 8, 16]));
        g.add_input(x);
        let scale = weight(&mut g, DataType::Float32, &[16], &[1f32; 16]);
        let y = op(
            &mut g,
            "LayerNormalization",
            &[x, scale],
            &[1, 8, 16],
            &[
                ("axis", Attribute::Int(-1)),
                ("stash_type", Attribute::Int(stash)),
            ],
        );
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
    }
}
