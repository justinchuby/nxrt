use super::*;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        GatedDeltaConfig, GatedDeltaMixer, GatedDeltaMixerConfig, GatedDeltaMixerInputs,
        GatedDeltaMixerWeights, GatedDeltaOutputGate, ProjectionPairWeights, ValueHeadLayout,
    },
};

const HIDDEN: usize = 32;
const HEADS: usize = 2;
const HEAD_WIDTH: usize = 16;
const VALUES: usize = HEADS * HEAD_WIDTH;
const CHANNELS: usize = 3 * VALUES;
const TAPS: usize = 4;

fn build() -> Graph {
    let mut weights = BTreeMap::new();
    for (name, rows, discriminator) in [
        ("qkvz", CHANNELS + VALUES, 1),
        ("beta_alpha", 2 * HEADS, 2),
        ("output_weight", HIDDEN, 3),
    ] {
        let scales = [0x2400_u16, 0x2800, 0x2c00];
        let mut bytes = Vec::with_capacity(rows * 34);
        for r in 0..rows {
            bytes.extend_from_slice(&scales[(r + discriminator) % 3].to_le_bytes());
            bytes.extend(
                (0..32).map(|c| (((r * 7 + c * 11 + discriminator * 5) % 19) as i8 - 9) as u8),
            );
        }
        weights.insert(name, (DataType::Uint8, vec![bytes.len()], bytes));
    }
    let conv = (0..CHANNELS * TAPS)
        .map(|i| (i as i32 * 7 % 31 - 15) as f32 / 64.0)
        .collect::<Vec<_>>();
    let norm = (0..HEAD_WIDTH)
        .map(|i| 0.75 + i as f32 / 64.0)
        .collect::<Vec<_>>();
    for (name, dims, values) in [
        ("conv", vec![CHANNELS, TAPS], conv.as_slice()),
        ("dt", vec![HEADS], &[0.0625, -0.125]),
        ("decay", vec![HEADS], &[-0.75, -1.125]),
        ("norm", vec![HEAD_WIDTH], norm.as_slice()),
    ] {
        let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        weights.insert(name, (DataType::Float32, dims, bytes));
    }
    let parameter = |name: &str, logical_shape, packed: bool| {
        let (dtype, shape, _) = &weights[name];
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: *dtype,
            storage_shape: shape.clone(),
            logical_shape,
            packed_format: packed.then(|| nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        })
    };
    let mixer = GatedDeltaMixer::new(
        GatedDeltaMixerConfig {
            hidden: HIDDEN,
            core: GatedDeltaConfig {
                key_heads: HEADS,
                value_heads: HEADS,
                key_width: HEAD_WIDTH,
                value_width: HEAD_WIDTH,
                l2_epsilon: 1e-6,
                query_scale: 0.25,
                trajectory: false,
            },
            dtype: DataType::Float32,
            norm_epsilon: 1e-6,
            output_gate: GatedDeltaOutputGate::Silu,
            stored_value_layout: ValueHeadLayout::Tiled,
            output_value_layout: ValueHeadLayout::Tiled,
        },
        GatedDeltaMixerWeights {
            qkv_gate: ProjectionPairWeights::Concatenated(parameter(
                "qkvz",
                vec![CHANNELS + VALUES, HIDDEN],
                true,
            )),
            beta_alpha: ProjectionPairWeights::Concatenated(parameter(
                "beta_alpha",
                vec![2 * HEADS, HIDDEN],
                true,
            )),
            convolution: parameter("conv", vec![CHANNELS, TAPS], false),
            decay: parameter("decay", vec![HEADS], false),
            dt_bias: parameter("dt", vec![HEADS], false),
            norm: parameter("norm", vec![HEAD_WIDTH], false),
            output: parameter("output_weight", vec![HIDDEN, VALUES], true),
        },
    )
    .unwrap();
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 160,
        max_inline_bytes: 4096,
    });
    let query = builder.symbol("query").unwrap();
    let activation = builder
        .input(
            "normalized",
            DataType::Float32,
            vec![1.into(), query, HIDDEN.into()],
        )
        .unwrap();
    let history = builder
        .input(
            "history",
            DataType::Float32,
            nxrt_ir::static_shape([1, CHANNELS, TAPS - 1]),
        )
        .unwrap();
    let matrix = builder
        .input(
            "matrix",
            DataType::Float32,
            nxrt_ir::static_shape([1, HEADS, HEAD_WIDTH, HEAD_WIDTH]),
        )
        .unwrap();
    let result = mixer
        .forward(
            &mut builder.ops(),
            GatedDeltaMixerInputs {
                hidden: activation,
                convolution_history: Some(history),
                recurrent_state: Some(matrix),
            },
        )
        .unwrap();
    builder.output("output", &result.output).unwrap();
    builder
        .output("present_conv", &result.convolution_history)
        .unwrap();
    builder
        .output("present_state", &result.recurrent_state)
        .unwrap();
    let mut graph = builder.finish().unwrap();
    assert_eq!(gguf::package_gguf_functions(&mut graph).unwrap(), 3);
    for (name, (dtype, dims, bytes)) in weights {
        let id = graph
            .values()
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some(name)).then_some(id))
            .unwrap();
        assert!(graph.is_constant_initializer(id));
        graph.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(dtype, dims, bytes).into()),
        );
    }
    graph.validate().unwrap();
    graph
}

fn cut(graph: &Graph, external: &[ValueId], outputs: &[ValueId]) -> Graph {
    let mut boundary = external.to_vec();
    let mut members = HashSet::new();
    for &output in outputs {
        collect(graph, output, &mut boundary, &mut members);
    }
    let nodes = graph
        .topological_order()
        .unwrap()
        .into_iter()
        .filter(|node| members.contains(node))
        .collect::<Vec<_>>();
    let mut cut = graph.isolate_region(&nodes, &boundary, outputs).unwrap();
    cut.set_inputs(external.to_vec());
    cut.validate().unwrap();
    cut
}

fn cpu(graph: Graph) -> InferenceSession {
    InferenceSession::builder()
        .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap()
}

#[test]
fn authored_paired_q8_fixture_is_closed() {
    exercise(None);
}

#[test]
#[ignore = "requires a trusted real AMD plugin and an idle Linux ROCm device"]
fn authored_paired_q8_amdgpu_region() {
    exercise(Some(&open_amd_plugin()));
}

fn exercise(library: Option<&PluginLibrary>) {
    let original = build();
    let composed = cut(&original, original.inputs(), original.outputs());
    assert_eq!(composed.num_nodes(), 38);
    let &[activation, history, matrix] = composed.inputs() else {
        panic!("expected exactly the authored activation and two prior states");
    };
    let &[result, next_history, next_matrix] = composed.outputs() else {
        panic!("expected exactly the authored result and two successors");
    };
    let Dim::Symbolic(query) = composed.value(activation).shape()[1] else {
        panic!("expected the authored activation row symbol");
    };
    let core = original.node(original.value(next_matrix).producer().unwrap());
    let conv = original.node(original.value(next_history).producer().unwrap());
    let gate = original
        .nodes()
        .values()
        .find(|node| node.op_type == "SwiGLU")
        .unwrap();
    let convolved_v = core.inputs()[2].unwrap();
    assert_eq!(
        original
            .node(original.value(convolved_v).producer().unwrap())
            .op_type,
        "Slice"
    );
    let rms = gate.inputs()[1].unwrap();
    let core_in = [
        conv.inputs()[0].unwrap(),
        history,
        matrix,
        core.inputs()[4].unwrap(),
        core.inputs()[5].unwrap(),
    ];
    let equal = cut(&original, &core_in, &[rms, next_history, next_matrix]);
    assert_eq!(equal.num_nodes(), 23);
    let shape = [
        vec![1, CHANNELS, TAPS - 1],
        vec![1, HEADS, HEAD_WIDTH, HEAD_WIDTH],
    ];
    let roles = [
        RecurrentReplaceRole::ConvolutionHistory,
        RecurrentReplaceRole::GatedDeltaMatrix,
    ];
    let authored = [0, 1].map(|i| AuthoredRecurrentReplace {
        pair: ReplayStatePair {
            past: i + 1,
            present: i + 1,
        },
        role: roles[i],
        shape: &shape[i],
        dtype: DataType::Float32,
        invariant_replace: true,
        forbid_aliasing: true,
        literal_fp32_seed: Some(0.0),
    });
    let extent = |rows| [(query, rows)].into_iter().collect();
    let turns = library.map(|library| {
        let invocation = |graph: &Graph| {
            // SAFETY: the fixture enters strict Device mode with the explicitly trusted image.
            let (claim, kernel) = unsafe {
                PluginExecutionPlan::compile_with_explicit_device_extents(
                    graph,
                    None,
                    library,
                    None,
                    "AMD paired recurrent witness",
                    Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
                )
            }
            .unwrap();
            assert_eq!(claim.node_ids.len(), graph.num_nodes());
            kernel
                .prepare_device_invocation(&[
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Resident,
                    PluginOutputDisposition::Resident,
                ])
                .unwrap()
        };
        let composed = invocation(&composed);
        assert!(
            composed
                .prepare_recurrent_replace_for_turns(&extent(6), &authored, 1024 * 1024)
                .is_err()
        );
        let paired = composed
            .prepare_paired_recurrent_for_turns(&extent(6), &authored, 1024 * 1024)
            .unwrap();
        let control = invocation(&equal)
            .prepare_recurrent_replace_for_turns(&extent(6), &authored, 1024 * 1024)
            .unwrap();
        [
            DeviceReplayTurnOwner::new(paired).unwrap(),
            DeviceReplayTurnOwner::new(control).unwrap(),
        ]
    });
    let name = |id| original.value(id).name.clone().unwrap();
    let input_names = [activation, history, matrix].map(name);
    let core_names = core_in.map(name);
    let [result_name, next_history_name, next_matrix_name, rms_name] =
        [result, next_history, next_matrix, rms].map(name);
    let mut observed = original.clone();
    for value in [core_in[0], core_in[3], core_in[4], rms] {
        observed.add_output(value);
    }
    let output_names = observed
        .outputs()
        .iter()
        .map(|&id| name(id))
        .collect::<Vec<_>>();
    let mut native = cpu(observed);
    let mut equal_cpu = cpu(equal);
    let mut history = Tensor::zeros(DataType::Float32, shape[0].clone()).unwrap();
    let mut matrix = Tensor::zeros(DataType::Float32, shape[1].clone()).unwrap();
    for rows in [3, 1] {
        let values = (0..HIDDEN * rows)
            .map(|i| ((i * 11 + rows * 7) % 29) as f32 / 32.0 - 0.4375)
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&[1, rows, HIDDEN], &values).unwrap();
        let feeds = input_names
            .iter()
            .zip([&x, &history, &matrix])
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let reference = output_names
            .iter()
            .map(String::as_str)
            .zip(native.run(&feeds).unwrap())
            .collect::<BTreeMap<_, _>>();
        let core_feeds = [
            &reference[core_names[0].as_str()],
            &history,
            &matrix,
            &reference[core_names[3].as_str()],
            &reference[core_names[4].as_str()],
        ];
        let inputs = core_names
            .iter()
            .zip(core_feeds)
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let control = equal_cpu.run(&inputs).unwrap();
        near(
            &control[0].to_vec_f32(),
            &reference[rms_name.as_str()].to_vec_f32(),
            "equal-head RMS",
        );
        assert_eq!(
            control[1].as_bytes(),
            reference[next_history_name.as_str()].as_bytes()
        );
        near(
            &control[2].to_vec_f32(),
            &reference[next_matrix_name.as_str()].to_vec_f32(),
            "equal-head matrix",
        );
        if let Some([paired, equal]) = &turns {
            let x_only = [Some(x.as_bytes()), None, None];
            let cancelled = if rows == 1 {
                let mut turn = paired.begin().unwrap();
                let staged = turn.run(&x_only, &extent(rows)).unwrap();
                turn.rollback().unwrap();
                Some(staged)
            } else {
                None
            };
            let mut turn = paired.begin().unwrap();
            let actual = turn.run(&x_only, &extent(rows)).unwrap();
            if let Some(cancelled) = cancelled {
                assert_eq!(
                    actual, cancelled,
                    "the retry must use the committed predecessor"
                );
            }
            compare_public(&actual, &reference[result_name.as_str()]);
            turn.commit().unwrap();
            let mut turn = equal.begin().unwrap();
            compare_public(
                &turn
                    .run(
                        &[
                            Some(core_feeds[0].as_bytes()),
                            None,
                            None,
                            Some(core_feeds[3].as_bytes()),
                            Some(core_feeds[4].as_bytes()),
                        ],
                        &extent(rows),
                    )
                    .unwrap(),
                &control[0],
            );
            turn.commit().unwrap();
        }
        history = control[1].clone();
        matrix = control[2].clone();
        assert!(matrix.to_vec_f32().iter().any(|&v| v.abs() > 1e-8));
    }
}

fn compare_public(actual: &[Option<Vec<u8>>], expected: &Tensor) {
    let [Some(public), None, None] = actual else {
        panic!("only the result is public; replacement states must remain resident");
    };
    assert_eq!(public.len(), expected.as_bytes().len());
    let actual = public
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    near(
        &actual,
        &expected.to_vec_f32(),
        "paired recurrent public result",
    );
}

#[test]
#[ignore = "requires the driverless HIP recording shim"]
fn pinned_qwen35_q8_corridor_driverless() {
    use nxrt_ir::{Attribute, gguf_functions};
    use nxrt_mobius::nn::{Activation, GatedMlp, Linear, ProjectionPair, RmsNorm};
    const H: usize = 1024;
    const HEADS: usize = 16;
    const D: usize = 128;
    const V: usize = HEADS * D;
    const C: usize = 3 * V;
    const K: usize = 4;
    const F: usize = 3584;
    const EPS: f32 = 1e-6;
    const QKVZ: &str = "blk.2.attn_qkv_gate.weight";
    const BA: &str = "blk.2.ssm_beta_alpha.weight";
    const OUT: &str = "blk.2.ssm_out.weight";
    const GATE: &str = "blk.2.ffn_gate.weight";
    const UP: &str = "blk.2.ffn_up.weight";
    const DOWN: &str = "blk.2.ffn_down.weight";
    const PRE: &str = "blk.2.attn_norm.weight";
    const CONV: &str = "blk.2.ssm_conv1d.weight";
    const DT: &str = "blk.2.ssm_dt.bias";
    const DECAY: &str = "blk.2.ssm_a";
    const RMS: &str = "blk.2.ssm_norm.weight";
    const POST: &str = "blk.2.post_attention_norm.weight";
    const NEXT: &str = "blk.3.attn_norm.weight";
    let pairs = [
        (QKVZ, C + V, H),
        (BA, 2 * HEADS, H),
        (OUT, H, V),
        (GATE, F, H),
        (UP, F, H),
        (DOWN, H, F),
    ];
    let mut payloads = BTreeMap::new();
    for (role, (name, width, depth)) in pairs.into_iter().enumerate() {
        let blocks = depth / 32;
        let mut bytes = Vec::with_capacity(width * blocks * 34);
        for r in 0..width {
            for b in 0..blocks {
                // Genuine Q8_0: one IEEE FP16 scale, then 32 signed lanes.
                // Sparse but nontrivial independent weights keep this generated
                // case bounded through the complete FP32 graph.
                let scales = [0x1c00_u16, 0x2000, 0x2400];
                bytes.extend(scales[(r + b + role) % 3].to_le_bytes());
                bytes.extend((0..32).map(|c| {
                    if c != (r * 3 + b * 5 + role * 7) % 32 {
                        0
                    } else {
                        (((r * 11 + b * 3 + role * 7) % 17) as i8 - 8) as u8
                    }
                }));
            }
        }
        assert_eq!(bytes.len(), width * blocks * 34);
        payloads.insert(name, (DataType::Uint8, vec![bytes.len()], bytes));
    }
    for (role, (name, shape)) in [
        (PRE, vec![H]),
        (CONV, vec![C, K]),
        (DT, vec![HEADS]),
        (DECAY, vec![HEADS]),
        (RMS, vec![D]),
        (POST, vec![H]),
        (NEXT, vec![H]),
    ]
    .into_iter()
    .enumerate()
    {
        let values = (0..shape.iter().product())
            .flat_map(|i: usize| {
                let x = match name {
                    CONV => ((i * 11 % 31) as f32 - 15.) / 64.,
                    DT => ((i * 7 % 13) as f32 - 6.) / 32.,
                    DECAY => -0.75 - (i % 11) as f32 / 64.,
                    _ => 0.75 + ((i * 5 + role * 3) % 29) as f32 / 64.,
                };
                x.to_le_bytes()
            })
            .collect();
        payloads.insert(name, (DataType::Float32, shape, values));
    }
    let parameter = |name: &str, logical_shape: Vec<usize>| {
        let (dtype, shape, _) = &payloads[name];
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: *dtype,
            storage_shape: shape.clone(),
            logical_shape,
            packed_format: (*dtype == DataType::Uint8)
                .then(|| nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        })
    };
    let mixer = GatedDeltaMixer::new(
        GatedDeltaMixerConfig {
            hidden: H,
            core: GatedDeltaConfig {
                key_heads: HEADS,
                value_heads: HEADS,
                key_width: D,
                value_width: D,
                l2_epsilon: 1e-6,
                query_scale: 1. / (D as f32).sqrt(),
                trajectory: false,
            },
            dtype: DataType::Float32,
            norm_epsilon: EPS,
            output_gate: GatedDeltaOutputGate::Silu,
            stored_value_layout: ValueHeadLayout::Tiled,
            output_value_layout: ValueHeadLayout::Tiled,
        },
        GatedDeltaMixerWeights {
            qkv_gate: ProjectionPairWeights::Concatenated(parameter(QKVZ, vec![C + V, H])),
            beta_alpha: ProjectionPairWeights::Concatenated(parameter(BA, vec![2 * HEADS, H])),
            convolution: parameter(CONV, vec![C, K]),
            dt_bias: parameter(DT, vec![HEADS]),
            decay: parameter(DECAY, vec![HEADS]),
            norm: parameter(RMS, vec![D]),
            output: parameter(OUT, vec![H, V]),
        },
    )
    .unwrap();
    let ffn = GatedMlp::new(
        ProjectionPair::separate(
            Linear::new(parameter(GATE, vec![F, H]), None, DataType::Float32).unwrap(),
            Linear::new(parameter(UP, vec![F, H]), None, DataType::Float32).unwrap(),
        )
        .unwrap(),
        Linear::new(parameter(DOWN, vec![H, F]), None, DataType::Float32).unwrap(),
        Activation::Silu,
    )
    .unwrap();
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 200,
        max_inline_bytes: 4096,
    });
    let query = builder.symbol("query").unwrap();
    let x = builder
        .input(
            "public_x",
            DataType::Float32,
            vec![1.into(), query, H.into()],
        )
        .unwrap();
    let h = builder
        .input(
            "history",
            DataType::Float32,
            nxrt_ir::static_shape([1, C, K - 1]),
        )
        .unwrap();
    let s = builder
        .input(
            "matrix",
            DataType::Float32,
            nxrt_ir::static_shape([1, HEADS, D, D]),
        )
        .unwrap();
    let rms = |op: &mut nxrt_mobius::builder::OpBuilder<'_>, name, v| {
        RmsNorm::new(parameter(name, vec![H]), EPS, DataType::Float32)
            .unwrap()
            .forward(op, v)
            .unwrap()
    };
    let normal = rms(&mut builder.ops(), PRE, x.clone());
    let result = mixer
        .forward(
            &mut builder.ops(),
            GatedDeltaMixerInputs {
                hidden: normal,
                convolution_history: Some(h),
                recurrent_state: Some(s),
            },
        )
        .unwrap();
    let mid = builder.ops().add(&x, &result.output).unwrap();
    let post = rms(&mut builder.ops(), POST, mid.clone());
    let mlp = ffn.forward(&mut builder.ops(), post).unwrap();
    let skip = builder.ops().add(&mid, &mlp).unwrap();
    let next = rms(&mut builder.ops(), NEXT, skip.clone());
    builder.output("next_input", &next).unwrap();
    builder.output("next_skip", &skip).unwrap();
    builder
        .output("next_history", &result.convolution_history)
        .unwrap();
    builder
        .output("next_matrix", &result.recurrent_state)
        .unwrap();
    let mut source = builder.finish().unwrap();
    assert_eq!(gguf::package_gguf_functions(&mut source).unwrap(), 6);
    for (name, (dtype, shape, bytes)) in payloads {
        let id = source
            .values()
            .iter()
            .find(|(_, v)| v.name.as_deref() == Some(name))
            .unwrap()
            .0;
        assert!(source.is_constant_initializer(id));
        source.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(dtype, shape, bytes).into()),
        );
    }
    source.validate().unwrap();
    let at = |v| source.node(source.value(v).producer().unwrap());
    let weight_id = |name| {
        source
            .values()
            .iter()
            .find(|(_, v)| v.name.as_deref() == Some(name))
            .unwrap()
            .0
    };
    let by_weight = |name| {
        let id = weight_id(name);
        let &[(consumer, 1)] = source.uses(id).as_slice() else {
            panic!("one packed role {name}")
        };
        source.node(consumer)
    };
    for (name, width, depth) in pairs {
        let node = by_weight(name);
        let Some(gguf_functions::VerifiedGgufOp::PackedMulMat(spec)) =
            gguf_functions::parse_verified(node)
        else {
            panic!("canonical original role {name}")
        };
        assert_eq!(
            (spec.width, spec.depth, spec.format),
            (
                width as i64,
                depth as i64,
                nxrt_ir::dequantize_packed::Format::Q8_0
            )
        );
        let Some(WeightRef::Inline(t)) = source.initializer(weight_id(name)) else {
            panic!("owned Q8_0")
        };
        assert_eq!(
            (t.dtype, t.dims.as_slice(), t.data.len()),
            (
                DataType::Uint8,
                &[width * (depth / 32) * 34][..],
                width * (depth / 32) * 34
            )
        );
        eprintln!(
            "PIN ROLE {name} {:?} [{width},{depth}] Q8_0 {} bytes",
            node.id(),
            t.data.len()
        );
    }
    let [x, h, s] = source.inputs() else {
        panic!("boundary")
    };
    let [next, skip, nh, ns] = source.outputs() else {
        panic!("boundary")
    };
    let xnorm = by_weight(QKVZ).inputs()[0].unwrap();
    assert_eq!(at(xnorm).inputs(), [Some(*x), Some(weight_id(PRE))]);
    let projected = by_weight(OUT).outputs()[0].unwrap();
    let post = by_weight(GATE).inputs()[0].unwrap();
    assert_eq!(by_weight(UP).inputs()[0], Some(post));
    let first_skip = at(post).inputs()[0].unwrap();
    assert_eq!(at(first_skip).inputs(), [Some(*x), Some(projected)]);
    let down = by_weight(DOWN).outputs()[0].unwrap();
    assert_eq!(at(*skip).inputs(), [Some(first_skip), Some(down)]);
    assert_eq!(at(*next).inputs(), [Some(*skip), Some(weight_id(NEXT))]);
    let core = at(*ns);
    let heads = nxrt_ir::linear_attention::Heads::from_node(core, Some(29)).unwrap();
    assert_eq!((heads.query, heads.key, heads.state), (HEADS, HEADS, HEADS));
    assert_eq!(at(core.inputs()[2].unwrap()).op_type, "Slice");
    assert!(
        !source
            .nodes()
            .values()
            .any(|n| n.attr("perm").and_then(Attribute::as_ints) == Some(&[0, 1, 3, 2, 4][..]))
    );
    let pair = cut(&source, &[xnorm, *h, *s], &[projected, *nh, *ns]);
    assert_eq!(pair.num_nodes(), 38);
    let tail = cut(&source, &[*x, projected], &[*next, *skip]);
    assert_eq!(source.num_nodes(), 1 + pair.num_nodes() + tail.num_nodes());
    assert_eq!(tail.num_nodes(), 8);
    eprintln!(
        "PIN CUT {} nodes; real public X and both FP32 successors, both next live activations",
        source.num_nodes()
    );

    let library = open_amd_plugin();
    let compile = |g: &Graph| unsafe {
        PluginExecutionPlan::compile_with_explicit_device_extents(
            g,
            None,
            &library,
            None,
            "pinned equal-head Q8 corridor",
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
    };
    let (claims, compiled) = compile(&pair).unwrap();
    assert_eq!(claims.node_ids.len(), 38);
    let shape = [vec![1, C, K - 1], vec![1, HEADS, D, D]];
    let authored = [0, 1].map(|i| AuthoredRecurrentReplace {
        pair: ReplayStatePair {
            past: i + 1,
            present: i + 1,
        },
        role: [
            RecurrentReplaceRole::ConvolutionHistory,
            RecurrentReplaceRole::GatedDeltaMatrix,
        ][i],
        shape: &shape[i],
        dtype: DataType::Float32,
        invariant_replace: true,
        forbid_aliasing: true,
        literal_fp32_seed: Some(0.0),
    });
    let Dim::Symbolic(symbol) = pair.value(xnorm).shape()[1] else {
        panic!("symbolic extent")
    };
    let rows = [(symbol, 3)].into_iter().collect();
    let prepared = compiled
        .prepare_device_invocation(&[
            PluginOutputDisposition::Host,
            PluginOutputDisposition::Resident,
            PluginOutputDisposition::Resident,
        ])
        .unwrap();
    let _pair_owner = prepared
        .prepare_paired_recurrent_for_turns(&rows, &authored, 8 * 1024 * 1024)
        .unwrap();
    eprintln!("PIN control: real-width 38-node paired Capability/Compile/query/Prepare");
    let receipt_dir = std::env::var_os("Q8_COMPOSE_RECEIPT_DIR").map(std::path::PathBuf::from);
    let recorded = || {
        receipt_dir
            .as_ref()
            .map(|dir| {
                std::fs::read_dir(dir)
                    .unwrap()
                    .map(|e| e.unwrap().path())
                    .collect::<std::collections::BTreeSet<_>>()
            })
            .unwrap_or_default()
    };

    let before = recorded();
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    let shim_path = std::path::PathBuf::from(std::env::var_os("PIN_CORRIDOR_SHIM").unwrap());
    let shim_path = CString::new(shim_path.as_os_str().as_bytes()).unwrap();
    // SAFETY: the isolated test runner loads this exact trusted diagnostic
    // shim; no device factory, credential or arbitrary platform is involved.
    let shim = unsafe { dlopen(shim_path.as_ptr(), 2) };
    assert!(!shim.is_null());
    let find = |name: &std::ffi::CStr| {
        let address = unsafe { dlsym(shim, name.as_ptr()) };
        assert!(!address.is_null(), "missing shim probe {name:?}");
        address
    };
    let successors: unsafe extern "C" fn(*mut f32, usize, *mut f32, usize) -> c_int =
        unsafe { std::mem::transmute(find(c"nxrt_test_paired_successors")) };
    let launches: unsafe extern "C" fn() -> u32 =
        unsafe { std::mem::transmute(find(c"nxrt_test_paired_launches")) };
    let allocations: unsafe extern "C" fn() -> u32 =
        unsafe { std::mem::transmute(find(c"nxrt_test_corridor_allocations")) };
    let alias_next: unsafe extern "C" fn() =
        unsafe { std::mem::transmute(find(c"nxrt_test_paired_overlap_next")) };
    let mut joined = match compile(&source) {
        Ok((claim, compiled)) => {
            assert_eq!(claim.node_ids.len(), source.num_nodes());
            if receipt_dir.is_some() {
                let uploads = recorded()
                    .difference(&before)
                    .map(|p| std::fs::read(p).unwrap())
                    .collect::<Vec<_>>();
                for role in [QKVZ, BA, OUT, GATE, UP, DOWN, PRE, POST, NEXT] {
                    let Some(WeightRef::Inline(t)) = source.initializer(weight_id(role)) else {
                        panic!("original owned role");
                    };
                    assert_eq!(
                        uploads
                            .iter()
                            .filter(|v| v.as_slice() == t.data.as_slice())
                            .count(),
                        1,
                        "{role}"
                    );
                    eprintln!("PIN OWNED {role}: {} exact uploaded bytes", t.data.len());
                }
            }
            let invocation = compiled
                .prepare_device_invocation(&[
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Resident,
                    PluginOutputDisposition::Resident,
                ])
                .unwrap();
            let actual = [0, 1].map(|i| AuthoredRecurrentReplace {
                pair: ReplayStatePair {
                    past: i + 1,
                    present: i + 2,
                },
                role: authored[i].role,
                shape: &shape[i],
                dtype: DataType::Float32,
                invariant_replace: true,
                forbid_aliasing: true,
                literal_fp32_seed: Some(0.0),
            });
            let error = invocation
                .prepare_paired_recurrent_for_turns(&rows, &actual, 8 * 1024 * 1024)
                .err()
                .expect("old paired query must not certify this new route");
            assert!(
                error
                    .to_string()
                    .contains("does not authorize the exact paired recurrent workspace"),
                "{error}"
            );
            assert!(
                invocation
                    .prepare_recurrent_replace_for_turns(&rows, &actual, 8 * 1024 * 1024)
                    .is_err()
            );
            eprintln!(
                "PIN complete Compile: {} source members; old paired query refused: {error}",
                claim.node_ids.len()
            );
            let budget = 4_911_360;
            let before_budget = unsafe { allocations() };
            let budget_error = invocation.prepare_recurrent_ffn_for_turns(&rows,&actual,budget-1)
                .err().expect("explicit budget must include both scratch classes, all outputs and all three banks");
            assert!(
                budget_error
                    .to_string()
                    .contains(&format!("needs {budget} Device backing bytes")),
                "{budget_error}"
            );
            assert_eq!(
                unsafe { allocations() },
                before_budget,
                "insufficient backing must fail before Device allocation"
            );
            let swapped = [1, 0].map(|i| AuthoredRecurrentReplace {
                pair: actual[i].pair,
                role: actual[i].role,
                shape: actual[i].shape,
                dtype: actual[i].dtype,
                invariant_replace: true,
                forbid_aliasing: true,
                literal_fp32_seed: Some(0.0),
            });
            assert!(
                invocation
                    .prepare_recurrent_ffn_for_turns(&rows, &swapped, budget)
                    .is_err()
            );
            unsafe { alias_next() };
            let overlap = invocation
                .prepare_recurrent_ffn_for_turns(&rows, &actual, budget)
                .err()
                .expect("independently allocated partial alias must fail preparation");
            assert!(
                overlap.to_string().contains("overlaps a live port"),
                "{overlap}"
            );
            assert_eq!(unsafe { launches() }, 0);
            let joined = invocation
                .prepare_recurrent_ffn_for_turns(&rows, &actual, budget)
                .expect("exact composed route and sufficient aligned budget");
            eprintln!(
                "CORRIDOR PREPARE aligned budget={budget}, -1 and partially overlapping bank refusal; exact both carries"
            );
            joined
        }
        Err(e) => panic!("PIN complete configured Compile blocked: {e}"),
    };
    let mut missing_successor = source.clone();
    missing_successor.set_outputs(vec![*next, *skip, *nh]);
    assert!(
        compile(&missing_successor).is_err(),
        "both replacement outputs are required"
    );
    let mut wrong = source.clone();
    wrong.set_outputs(vec![*next, *nh, *ns]);
    assert!(
        compile(&wrong).is_err(),
        "no public route with the live skip discarded"
    );
    let mut wrong = source.clone();
    let gate_node = by_weight(GATE);
    wrong.add_input(weight_id(GATE));
    assert!(
        compile(&wrong).is_err(),
        "packed FFN weight cannot be overrideable"
    );
    let mut wrong = source.clone();
    wrong.add_output(gate_node.outputs()[0].unwrap());
    assert!(
        compile(&wrong).is_err(),
        "packed private gate must not escape"
    );
    let mut wrong = source.clone();
    wrong.set_outputs(vec![*skip, *next, *nh, *ns]);
    assert!(
        compile(&wrong).is_err(),
        "same-width normalized result and skip have distinct roles"
    );
    let mut wrong = source.clone();
    let up_node = by_weight(UP);
    wrong.set_node_inputs(up_node.id(), vec![Some(post), Some(weight_id(GATE))]);
    assert!(
        compile(&wrong).is_err(),
        "equal-width gate/up cannot share one packed owner"
    );
    let mut wrong = source.clone();
    wrong.set_node_inputs(at(first_skip).id(), vec![Some(xnorm), Some(projected)]);
    assert!(
        compile(&wrong).is_err(),
        "residual must consume original public X, not its same-shaped normalization"
    );
    eprintln!(
        "PIN negatives: missing or swapped live egress, escaping gate, overrideable or duplicated packed FFN owner, and wrong residual source refused"
    );

    let cpu = |g: Graph| {
        InferenceSession::builder()
            .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
    };
    let mut instrumented = source.clone();
    for id in [xnorm, projected, first_skip, post, down] {
        instrumented.add_output(id);
    }
    let mut full = cpu(instrumented);
    let mut paired = cpu(pair.clone());
    let mut finish = cpu(tail.clone());
    let name = |g: &Graph, id| g.value(id).name.clone().unwrap();
    let pair_names = pair
        .inputs()
        .iter()
        .map(|&id| name(&pair, id))
        .collect::<Vec<_>>();
    let tail_names = tail
        .inputs()
        .iter()
        .map(|&id| name(&tail, id))
        .collect::<Vec<_>>();
    let f32_data = |id| {
        let Some(WeightRef::Inline(t)) = source.initializer(id) else {
            panic!("scale")
        };
        t.data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let packed_dot = |role, width, depth, input: &[f32]| {
        let Some(WeightRef::Inline(t)) = source.initializer(weight_id(role)) else {
            panic!("weights")
        };
        let stride = depth / 32 * 34;
        assert_eq!(t.data.len(), stride * width);
        input
            .chunks_exact(depth)
            .flat_map(|row| {
                t.data.chunks_exact(stride).map(move |w| {
                    w.chunks_exact(34)
                        .zip(row.chunks_exact(32))
                        .map(|(b, x)| {
                            let scale = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]]))
                                .to_f32() as f64;
                            b[2..]
                                .iter()
                                .zip(x)
                                .map(|(&w, &x)| f64::from(w as i8) * f64::from(x) * scale)
                                .sum::<f64>()
                        })
                        .sum::<f64>() as f32
                })
            })
            .collect::<Vec<_>>()
    };
    let rms_oracle = |x: &[f32], name| {
        let scale = f32_data(weight_id(name));
        x.chunks_exact(H)
            .flat_map(|row| {
                let inv = (row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / H as f64
                    + f64::from(EPS))
                .sqrt()
                .recip();
                row.iter()
                    .zip(&scale)
                    .map(move |(&x, &w)| (f64::from(x) * inv) as f32 * w)
            })
            .collect::<Vec<_>>()
    };
    let mut h = Tensor::zeros(DataType::Float32, shape[0].clone()).unwrap();
    let mut s = Tensor::zeros(DataType::Float32, shape[1].clone()).unwrap();
    for rows in [2, 1] {
        let values = (0..rows * H)
            .map(|i| (((i * 11 + rows * 7) % 53) as f32 - 26.) / 64.)
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&[1, rows, H], &values).unwrap();
        let actual = full
            .run(&[("public_x", &x), ("history", &h), ("matrix", &s)])
            .unwrap();
        let rec = paired
            .run(&[
                (pair_names[0].as_str(), &actual[4]),
                (pair_names[1].as_str(), &h),
                (pair_names[2].as_str(), &s),
            ])
            .unwrap();
        let exited = finish
            .run(&[
                (tail_names[0].as_str(), &x),
                (tail_names[1].as_str(), &rec[0]),
            ])
            .unwrap();
        near(
            &exited[0].to_vec_f32(),
            &actual[0].to_vec_f32(),
            "normalized attention input",
        );
        near(
            &exited[1].to_vec_f32(),
            &actual[1].to_vec_f32(),
            "distinct residual skip",
        );
        assert!(
            rec[1]
                .to_vec_f32()
                .iter()
                .zip(actual[2].to_vec_f32())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        near(
            &rec[2].to_vec_f32(),
            &actual[3].to_vec_f32(),
            "matrix successor",
        );
        let seeded = &actual[6].to_vec_f32();
        assert!(
            seeded
                .iter()
                .zip(values.iter().zip(actual[5].to_vec_f32()))
                .all(|(m, (x, p))| m.to_bits() == (x + p).to_bits())
        );
        let fp = &actual[7].to_vec_f32();
        near(fp, &rms_oracle(seeded, POST), "post residual RMS");
        let gate = packed_dot(GATE, F, H, fp);
        let up = packed_dot(UP, F, H, fp);
        let gated = gate
            .iter()
            .zip(up)
            .map(|(&g, u)| g / (1. + (-g).exp()) * u)
            .collect::<Vec<_>>();
        near(
            &actual[8].to_vec_f32(),
            &packed_dot(DOWN, H, F, &gated),
            "authored packed FFN independent oracle",
        );
        let skip = actual[1].to_vec_f32();
        assert!(
            skip.iter()
                .zip(seeded.iter().zip(actual[8].to_vec_f32()))
                .all(|(r, (m, d))| r.to_bits() == (m + d).to_bits())
        );
        near(
            &actual[0].to_vec_f32(),
            &rms_oracle(&skip, NEXT),
            "next attention RMS",
        );
        let host_bytes = values
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<_>>();
        let extents = [(symbol, rows)].into_iter().collect();
        let mut turn = joined.begin_turn().unwrap();
        let gfx = turn
            .run(&[Some(&host_bytes), None, None], &extents)
            .unwrap();
        assert_eq!(gfx.len(), 4);
        for i in [0, 1] {
            let data = gfx[i]
                .as_ref()
                .expect("both activation results after the fence");
            let values = data
                .chunks_exact(4)
                .map(|p| f32::from_ne_bytes(p.try_into().unwrap()))
                .collect::<Vec<_>>();
            near(
                &values,
                &actual[i].to_vec_f32(),
                "CPU-backed graph vs authored activation",
            );
        }
        assert!(
            gfx[2].is_none() && gfx[3].is_none(),
            "successors must stay private"
        );
        let mut conv = vec![f32::NAN; C * (K - 1)];
        let mut state = vec![f32::NAN; HEADS * D * D];
        assert_eq!(
            unsafe {
                successors(
                    conv.as_mut_ptr(),
                    conv.len(),
                    state.as_mut_ptr(),
                    state.len(),
                )
            },
            1
        );
        near(
            &conv,
            &actual[2].to_vec_f32(),
            "fenced convolution diagnostic vs authored CPU",
        );
        near(
            &state,
            &actual[3].to_vec_f32(),
            "fenced matrix diagnostic vs authored CPU",
        );
        turn.commit().unwrap();
        if rows == 2 {
            let changed = values
                .iter()
                .map(|x| -x + 0.125)
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>();
            let mut cancelled = joined.begin_turn().unwrap();
            let dropped = cancelled
                .run(&[Some(&changed), None, None], &extents)
                .unwrap();
            assert_ne!(
                dropped[0], gfx[0],
                "cancelled candidate must be observable inside its turn"
            );
            drop(cancelled);
            eprintln!(
                "CORRIDOR CANCEL discarded completed provisional two rows before one-row retry"
            );
        }
        h = actual[2].clone();
        s = actual[3].clone();
        eprintln!(
            "PIN CPU rows={rows}: authored full vs paired+tail and independent Q8 FFN/RMS/residual oracle"
        );
    }
    assert_eq!(
        unsafe { launches() },
        3,
        "ordinary or eager scheduling must not duplicate launches"
    );
    drop(joined);
    assert_eq!(unsafe { dlclose(shim) }, 0);
    eprintln!("VERIFIED_PINNED_Q8_CORRIDOR_RECORD");
}
