mod attention_window_native;
mod compression_groups_native;
mod conditioned_ngram_native;
mod embedding_span_native;
mod gated_delta_core_native;
mod gated_delta_mixer_native;
mod grouped_projection_native;
mod grouped_selection_native;
mod indexed_sparse_attention_native;
mod ngram_lookup_native;
mod pooled_key_indexer_native;
mod rank_to_physical_native;
mod routed_with_shared_native;
mod shortconv_modules_native;
mod stream_residual_native;

#[path = "../support/quality.rs"]
mod quality;

#[test]
fn graph_quality_flags_redundancy_without_conflating_equal_shapes_and_values() {
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let shape = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![2], 2i64.to_le_bytes().repeat(2)).into(),
        ),
    );
    let emit =
        |g: &mut Graph, op: &str, inputs: Vec<_>, attr: Option<(&str, Attribute)>, public: bool| {
            let y = if op == "Shape" {
                g.create_value(DataType::Int64, static_shape([2]))
            } else {
                g.create_value(DataType::Float32, static_shape([2, 2]))
            };
            let mut node = Node::new(
                NodeId(0),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![y],
            );
            if let Some((key, value)) = attr {
                node.attributes.insert(key.into(), value);
            }
            g.insert_node(node);
            if public {
                g.add_output(y);
            }
            y
        };
    let w = g.create_named_value("proj.weight", DataType::Float32, static_shape([2, 2]));
    let b = g.create_named_value("proj.bias", DataType::Float32, static_shape([2]));
    for (id, dims, size) in [(w, vec![2, 2], 16), (b, vec![2], 8)] {
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, dims, vec![0; size]).into()),
        );
    }
    let affine = emit(&mut g, "Gemm", vec![x, w, b], None, false);
    emit(&mut g, "Add", vec![affine, x], None, true);
    // Square matrices still need a real transpose. An exported sigmoid is
    // observable, and two random draws must remain independent.
    emit(
        &mut g,
        "Transpose",
        vec![x],
        Some(("perm", Attribute::Ints(vec![1, 0]))),
        true,
    );
    let exposed = emit(&mut g, "Sigmoid", vec![x], None, true);
    emit(&mut g, "Mul", vec![exposed, x], None, true);
    for _ in 0..2 {
        emit(&mut g, "RandomNormalLike", vec![x], None, true);
    }
    let mut issues = vec![];
    quality::inspect(&g, &mut issues, false);
    assert!(issues.is_empty(), "{issues:?}");

    let product = emit(&mut g, "Gemm", vec![x, w], None, false);
    emit(&mut g, "Add", vec![b, product], None, true);
    emit(&mut g, "Neg", vec![x], None, false);
    emit(
        &mut g,
        "Cast",
        vec![x],
        Some(("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))),
        true,
    );
    emit(
        &mut g,
        "Transpose",
        vec![x],
        Some(("perm", Attribute::Ints(vec![0, 1]))),
        true,
    );
    for op in ["Expand", "Reshape"] {
        emit(&mut g, op, vec![x, shape], None, true);
    }
    emit(&mut g, "Shape", vec![x], None, true);
    let y = emit(&mut g, "Sigmoid", vec![x], None, false);
    emit(&mut g, "Mul", vec![x, y], None, true);
    let z = emit(&mut g, "Softplus", vec![x], None, false);
    let z = emit(&mut g, "Tanh", vec![z], None, false);
    emit(&mut g, "Mul", vec![z, x], None, true);
    g.validate().unwrap();
    quality::inspect(&g, &mut issues, false);
    for message in [
        "no path",
        "common expression",
        "same dtype",
        "identity Transpose",
        "Expand: reuse",
        "Reshape: reuse",
        "static Shape",
        "with Swish",
        "with Mish",
        "Gemm input C",
    ] {
        assert!(
            issues.iter().any(|s| s.contains(message)),
            "missing {message}: {issues:?}"
        );
    }
}

#[test]
fn terminal_noise_matches_a_stream_draw_without_building_unused_state() {
    use nxrt_ir::DataType;
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits},
        state::{PhiloxSeed, RngDistribution},
    };
    use nxrt_session::{InferenceSession, Tensor};

    let key = 0xa731_9b12_1fe8_8455_u64;
    let seed = Tensor::from_raw(DataType::Uint64, vec![], &key.to_le_bytes()).unwrap();
    let words = PhiloxSeed::new(key).root().map(u32::to_le_bytes).concat();
    let stream = Tensor::from_raw(DataType::Uint32, vec![6], &words).unwrap();
    for shape in [[3, 5], [2, 0]] {
        let draw = |advance: bool| {
            let mut g = GraphBuilder::new(Limits {
                max_nodes: 1000,
                max_inline_bytes: 4096,
            });
            // Check seed expansion against the host oracle for nonempty draws.
            let (root, input) = if advance || shape[1] == 0 {
                (
                    g.input("seed", DataType::Uint32, vec![6.into()]).unwrap(),
                    &stream,
                )
            } else {
                let scalar = g.input("seed", DataType::Uint64, vec![]).unwrap();
                (g.ops().philox_root(&scalar).unwrap(), &seed)
            };
            let samples = if advance {
                let (samples, next) = g
                    .ops()
                    .philox_draw(&root, &shape, RngDistribution::Normal)
                    .unwrap();
                g.output("next", &next).unwrap();
                samples
            } else {
                g.ops()
                    .philox_samples(&root, &shape, RngDistribution::Normal)
                    .unwrap()
            };
            g.output("samples", &samples).unwrap();
            let graph = quality::checked(g.finish().unwrap());
            let mut session = InferenceSession::builder()
                .model_graph_with_keyed_weights(graph, vec![])
                .build()
                .unwrap();
            session.run(&[("seed", input)]).unwrap().pop().unwrap()
        };
        let terminal = draw(false);
        assert_eq!(terminal.shape, shape);
        assert_eq!(terminal.as_bytes(), draw(true).as_bytes());
    }
}

#[test]
fn pure_noise_endpoint_requires_velocity_ddim() {
    use nxrt_mobius::builder::Limits;
    use nxrt_mobius::models::diffusion::policy::schedule::{Grid, Prediction, Solver, Spacing};
    let build = |solver, alpha| {
        Grid::Discrete {
            alpha,
            spacing: Spacing::Trailing,
            solver,
        }
        .build(
            Limits {
                max_nodes: 256,
                max_inline_bytes: 65536,
            },
            None,
        )
    };
    let velocity = Solver::Ddim {
        prediction: Prediction::Velocity,
        terminal_one: true,
    };
    quality::checked(build(velocity, vec![0.9, 0.5, 0.]).unwrap());
    for alpha in [
        vec![0.],
        vec![0.9, 0., 0.2],
        vec![0.9, 0., 0.],
        vec![0.9, -0.1],
    ] {
        assert!(build(velocity, alpha).is_err());
    }
    for solver in [
        Solver::Ddim {
            prediction: Prediction::Epsilon,
            terminal_one: true,
        },
        Solver::Euler {
            prediction: Prediction::Velocity,
        },
        Solver::Pndm { terminal_one: true },
    ] {
        assert!(build(solver, vec![0.9, 0.5, 0.]).is_err());
    }
}

#[test]
fn diffusion_schedules_build_only_the_requested_grid_and_gains() {
    use nxrt_mobius::builder::Limits;
    use nxrt_mobius::models::diffusion::policy::schedule::{
        EditStrength, FlowShift, Grid, Prediction, Solver, Spacing,
    };
    let discrete = |spacing, solver| Grid::Discrete {
        alpha: vec![0.99, 0.9, 0.8, 0.7],
        spacing,
        solver,
    };
    for (grid, edit) in [
        (
            Grid::DpmMidpoint {
                alpha: vec![0.99, 0.9, 0.8, 0.7],
            },
            Some(EditStrength::Request { default: 0.5 }),
        ),
        (
            Grid::Flow {
                shift: FlowShift::Fixed(2.),
            },
            Some(EditStrength::Request { default: 0.5 }),
        ),
        (
            discrete(
                Spacing::Trailing,
                Solver::Euler {
                    prediction: Prediction::Epsilon,
                },
            ),
            None,
        ),
        (
            discrete(
                Spacing::Linspace,
                Solver::Ddim {
                    prediction: Prediction::Velocity,
                    terminal_one: false,
                },
            ),
            None,
        ),
        (
            discrete(
                Spacing::Leading { offset: 0 },
                Solver::Pndm { terminal_one: true },
            ),
            None,
        ),
    ] {
        quality::checked(
            grid.build_with_geometry(
                Limits {
                    max_nodes: 256,
                    max_inline_bytes: 64 * 1024,
                },
                edit,
                None,
            )
            .unwrap(),
        );
    }
}

#[test]
fn graph_quality_checks_broadcast_inference_and_partial_shape_constants() {
    use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let batch = Dim::Symbolic(g.intern_symbol("batch"));
    let dims = vec![batch, 4.into()];
    let x = g.create_value(DataType::Float32, dims.clone());
    g.add_input(x);
    let shape = g.create_value(DataType::Int64, static_shape([2]));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
    for (op, values, overridable) in [
        ("Gather", vec![-1i64], false),
        ("Gather", vec![0], false),
        ("Expand", vec![1], false),
        ("Expand", vec![4], true),
        ("Reshape", vec![-1, 4], false),
        // A copied dynamic batch can be zero. Inferring the other
        // dimension is a runtime check that must not be dropped.
        ("Reshape", vec![0, -1], false),
    ] {
        let arg = g.create_value(DataType::Int64, static_shape([values.len()]));
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            arg,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![values.len()], data).into(),
            ),
        );
        if overridable {
            g.add_input(arg);
        }
        let (input, y) = if op == "Gather" {
            (shape, g.create_value(DataType::Int64, static_shape([1])))
        } else {
            (x, g.create_value(DataType::Float32, dims.clone()))
        };
        g.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(input), Some(arg)],
            vec![y],
        ));
        g.add_output(y);
    }
    let other_dim = Dim::Symbolic(g.intern_symbol("other"));
    let other = g.create_value(DataType::Float32, vec![other_dim, 4.into()]);
    g.add_input(other);
    for (op, input) in [("Reshape", x), ("Expand", x), ("Expand", other)] {
        let y = g.create_value(DataType::Float32, dims.clone());
        g.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(input), Some(shape)],
            vec![y],
        ));
        g.add_output(y);
    }
    let bias = g.create_value(DataType::Float32, static_shape([4]));
    g.add_input(bias);
    let expanded = g.create_value(DataType::Float32, dims.clone());
    g.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(bias), Some(shape)],
        vec![expanded],
    ));
    let sum = g.create_value(DataType::Float32, dims);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(expanded)],
        vec![sum],
    ));
    g.add_output(sum);
    g.validate().unwrap();
    let mut issues = vec![];
    quality::inspect(&g, &mut issues, false);
    assert_eq!(issues.len(), 6, "{issues:?}");
    for message in [
        "Expand: let the consumer broadcast",
        "Gather: use a literal",
        "Expand: reuse",
        "Reshape: reuse",
    ] {
        assert!(issues.iter().any(|s| s.contains(message)), "{issues:?}");
    }
}

#[test]
fn graph_quality_respects_lexical_uses_and_independent_comparison_outputs() {
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let emit = |g: &mut Graph, op: &str, inputs: Vec<_>| {
        let y = g.create_value(DataType::Float32, static_shape([2, 2]));
        let id = g.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![y],
        ));
        (id, y)
    };
    let (_, s) = emit(&mut g, "Sigmoid", vec![x]);
    g.value_mut(s).set_name(Some("shared".into()));
    let (_, product) = emit(&mut g, "Mul", vec![s, x]);
    g.add_output(product);
    let condition = g.create_value(DataType::Bool, static_shape([]));
    g.add_input(condition);
    let (owner, branch) = emit(&mut g, "If", vec![condition]);
    g.add_output(branch);
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        body.set_opset_import(String::new(), 29);
        let captured = body.create_named_value("shared", DataType::Float32, static_shape([2, 2]));
        let (_, y) = emit(&mut body, "Relu", vec![captured]);
        body.add_output(y);
        g.set_subgraph(owner, name, body);
    }
    for _ in 0..2 {
        let (_, a) = emit(&mut g, "Abs", vec![x]);
        let (_, b) = emit(&mut g, "Sqrt", vec![a]);
        g.add_output(b);
    }
    let mut issues = vec![];
    quality::inspect(&g, &mut issues, true);
    assert!(issues.is_empty(), "{issues:?}");
    quality::inspect(&g, &mut issues, false);
    assert_eq!(issues.len(), 2, "{issues:?}");
    for kind in ["Abs", "Sqrt"] {
        assert!(
            issues
                .iter()
                .any(|s| s.contains(&format!("{kind}: share common expression"))),
            "{issues:?}"
        );
    }
    let (_, a) = emit(&mut g, "Transpose", vec![x]);
    let (_, b) = emit(&mut g, "Transpose", vec![a]);
    g.add_output(b);
    for alpha in [1.0 / 6.0, 0.2] {
        let (id, h) = emit(&mut g, "HardSigmoid", vec![x]);
        g.node_mut(id)
            .attributes_mut()
            .insert("alpha".into(), Attribute::Float(alpha));
        let (_, y) = emit(&mut g, "Mul", vec![h, x]);
        g.add_output(y);
    }
    let body = g.subgraph_mut(owner, &"then_branch".into()).unwrap();
    let root = body.outputs()[0];
    emit(body, "Neg", vec![root]);
    issues.clear();
    quality::inspect(&g, &mut issues, true);
    assert_eq!(issues.len(), 3, "{issues:?}");
    assert!(
        issues
            .iter()
            .any(|s| s.contains("then_branch") && s.contains("Neg: no path")),
        "{issues:?}"
    );
    for message in ["inverse Transpose", "with HardSwish", "Neg: no path"] {
        assert!(issues.iter().any(|s| s.contains(message)), "{issues:?}");
    }
}
