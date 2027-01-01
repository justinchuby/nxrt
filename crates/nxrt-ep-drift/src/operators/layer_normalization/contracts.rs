use super::*;

#[test]
fn normalization_metadata_preserves_optional_statistic_slots() {
    let spec = Spec {
        axis: 2,
        swish: None,
        outputs: vec![true, false, true],
        kind: Kind::Layer,
        epsilon: 1e-5,
        bias: false,
    };
    for rows in [1, 9] {
        assert_eq!(
            spec.output_shapes(&[2, rows, 16, 4]).unwrap(),
            [vec![2, rows, 16, 4], vec![], vec![2, rows, 1, 1]]
        );
    }
    assert!(spec.output_shapes(&[2]).is_err());
}

#[test]
fn fp32_row_affine_requires_complete_vectors_and_private_statistics() {
    for (width, eligible) in [
        (124, false),
        (128, true),
        (130, false),
        (132, true),
        (4096, true),
        (4100, false),
    ] {
        let vector = [1, 1, 1, width];
        assert_eq!(row_affine(width, vector, None), eligible);
        assert_eq!(row_affine(width, vector, Some(vector)), eligible);
        assert_eq!(row_affine(width, [1; 4], None), eligible);
        assert_eq!(row_affine(width, vector, Some([1; 4])), eligible);
        assert!(!row_affine(width, vector, Some([1, 1, 2, width])));
        assert!(!row_affine(width, [1, 1, 1, width - 1], None));
    }
    let mut g = Descriptor {
        input: [1, 2, 3, 320],
        scale: [1, 1, 1, 320],
        bias: [1, 1, 1, 320],
        rows: 6,
        columns: 320,
        storage: 0,
        flags: 0,
        epsilon_bits: 1e-5f32.to_bits(),
        stash: 0,
        scale_storage: 0,
        swish: None,
        stat_storage: 0,
    };
    for flags in 0..8 {
        g.flags = flags;
        assert_eq!(fp32_rows(&Kind::Layer, &g), flags < 2);
    }
    g.flags = 0;
    g.storage = 1;
    assert!(!fp32_rows(&Kind::Layer, &g));
}

#[test]
fn packed_layer_keeps_only_complete_bounded_subgroup_rows() {
    for ty in ["half", "bfloat"] {
        for (width, threads, group, keep) in [
            (32, 32, None, true),
            (1280, 32, None, true),
            (4096, 32, None, true),
            (4128, 32, None, false),
            (318, 32, None, false),
            (320, 1, None, false),
            (1280, 256, Some([1, 1, 4, 320]), false),
        ] {
            let source = packed_source(ty, width, 1e-5, true, threads, group, None);
            assert_eq!(source.contains("cached["), keep);
            if keep {
                assert!(source.contains(&format!("{ty} cached[{}]", width / 32)));
                assert_eq!(source.matches("x[").count(), 1);
                assert_eq!(source.matches("float(cached[i])").count(), 3);
            }
        }
    }
}

#[test]
fn packed_affine_preserves_stash_outputs_and_broadcast_contracts() {
    let mut g = Descriptor {
        input: [1, 2, 3, 96],
        scale: [1, 1, 1, 96],
        bias: [1, 1, 1, 96],
        rows: 6,
        columns: 96,
        storage: 1,
        flags: 1,
        epsilon_bits: 1e-5f32.to_bits(),
        stash: 0,
        scale_storage: 1,
        swish: None,
        stat_storage: 0,
    };
    assert_eq!(packed_affine(&Kind::Layer, &g), Some(96));
    for flags in [2, 3, 4, 5, 7] {
        g.flags = flags;
        assert_eq!(packed_affine(&Kind::Layer, &g), None);
    }
    g.flags = 1;
    g.bias = [1, 1, 1, 1];
    assert_eq!(packed_affine(&Kind::Layer, &g), None);
    g.input = [1, 2, 6, 48];
    g.scale = [1, 1, 6, 1];
    g.bias = g.scale;
    let group = Kind::Group {
        groups: 3,
        per_channel: true,
        stash: Some(0),
    };
    assert_eq!(packed_affine(&group, &g), Some(6));
    for stash in [1, 2] {
        g.stash = stash;
        assert_eq!(packed_affine(&group, &g), None);
    }
}

#[test]
fn group_swish_only_replaces_private_supported_edges() {
    use nxrt_ir::{
        NodeId,
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let gamma = g.create_value(dtype, static_shape([4]));
        let beta = g.create_value(dtype, static_shape([4]));
        for v in [x, gamma, beta] {
            g.add_input(v);
        }
        let mid = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let y = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let mut norm = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(gamma), Some(beta)],
            vec![mid],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        g.insert_node(Node::new(NodeId(1), "Swish", vec![Some(mid)], vec![y]));
        g.add_output(y);
        for tensor_ops in [false, true] {
            let pass = FuseSwish { tensor_ops };
            let mut candidate = g.clone();
            let fused = dtype == DataType::Float16 || tensor_ops && dtype == DataType::BFloat16;
            if fused {
                crate::drift::rewrite::controlled(&pass, &mut candidate);
            } else {
                pass.run(&mut candidate, &PassContext::new()).unwrap();
            }
            assert_eq!(candidate.nodes().len(), if fused { 1 } else { 2 });
            if fused {
                let candidate = crate::drift::rewrite::reload(candidate);
                let n = candidate.nodes().values().next().unwrap();
                assert!(n.input_values().eq(candidate.inputs().iter().copied()));
                let mut invalid = n.clone();
                invalid
                    .attributes
                    .insert("residual".into(), Attribute::Int(1));
                assert!(Spec::claim_channel(&invalid, &candidate, 1).is_none());
                assert_eq!(
                    Spec::claim_channel(n, &candidate, 1)
                        .unwrap()
                        .swish
                        .map(|s| s.alpha),
                    Some(1f32.to_bits())
                );
            }
        }
        let mut visible = g.clone();
        visible.add_output(mid);
        let pass = FuseSwish { tensor_ops: true };
        pass.run(&mut visible, &PassContext::new()).unwrap();
        assert_eq!(visible.nodes().len(), 2);
        let z = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        g.insert_node(Node::new(NodeId(2), "Neg", vec![Some(mid)], vec![z]));
        g.add_output(z);
        pass.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.nodes().len(), 3);
    }
}

#[test]
fn residual_requires_private_add_and_proven_channel_geometry() {
    use nxrt_ir::{
        NodeId,
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for (rhs, visible, fused, reverse) in [
        ([2, 4, 1, 1], false, true, false),
        ([2, 4, 1, 1], false, true, true),
        ([2, 4, 9, 17], false, true, false),
        ([2, 4, 1, 1], true, false, false),
        ([2, 4, 1, 1], true, false, true),
        ([1, 4, 1, 1], false, false, false),
        ([2, 4, 9, 1], false, false, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let dtype = DataType::Float16;
        let shape = || static_shape([2, 4, 9, 17]);
        let [x, sum, mid, y] =
            ["x", "sum", "mid", "y"].map(|name| g.create_named_value(name, dtype, shape()));
        let [scale, bias] = std::array::from_fn(|_| g.create_value(dtype, static_shape([4])));
        let r = g.create_value(dtype, static_shape(rhs));
        g.set_inputs(vec![x, r, scale, bias]);
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            if reverse {
                vec![Some(r), Some(x)]
            } else {
                vec![Some(x), Some(r)]
            },
            vec![sum],
        ));
        let mut norm = Node::new(
            NodeId(1),
            "GroupNormalization",
            vec![Some(sum), Some(scale), Some(bias)],
            vec![mid],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        g.insert_node(Node::new(NodeId(2), "Swish", vec![Some(mid)], vec![y]));
        g.add_output(y);
        if visible {
            g.add_output(sum);
        }
        if fused && reverse {
            for (name, captured, expected) in [("x", x, 2), ("sum", sum, 3), ("mid", mid, 4)] {
                let mut graph = g.clone();
                let condition = graph.create_value(DataType::Bool, static_shape([]));
                graph.add_input(condition);
                let output = graph.create_value(dtype, shape());
                graph.add_output(output);
                let owner = graph.insert_node(Node::new(
                    NodeId(0),
                    "If",
                    vec![Some(condition)],
                    vec![output],
                ));
                let mut body = Graph::new();
                let read = body.create_named_value(name, dtype, shape());
                let result = body.create_value(dtype, shape());
                body.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(read)],
                    vec![result],
                ));
                body.add_output(result);
                graph.set_subgraph(owner, "then_branch", body.clone());
                graph.set_subgraph(owner, "else_branch", body);
                FuseSwish { tensor_ops: true }
                    .run(&mut graph, &PassContext::new())
                    .unwrap();
                graph.validate().unwrap();
                assert_eq!(graph.captured_inputs_by_node()[&owner], [captured]);
                assert_eq!(graph.num_nodes(), expected, "captured {name}");
                let gate = graph.node(graph.value(y).producer().unwrap());
                assert_eq!(
                    gate.op_type,
                    if captured == mid {
                        "Swish"
                    } else {
                        GROUP_SWISH
                    }
                );
                assert_eq!(gate.inputs()[0], Some(captured));
            }
        }
        FuseSwish { tensor_ops: true }
            .run(&mut g, &PassContext::new())
            .unwrap();
        g.validate().unwrap();
        let n = g.node(g.value(y).producer().unwrap());
        let spec = Spec::claim_channel(n, &g, 1).unwrap();
        assert_eq!(spec.swish.unwrap().add.is_some(), fused);
        assert_eq!(g.num_nodes(), if fused { 1 } else { 2 });
        assert_eq!(n.inputs()[0], Some(if fused { x } else { sum }));
        if fused {
            assert_eq!(n.inputs()[1], Some(r));
        }
    }
}
