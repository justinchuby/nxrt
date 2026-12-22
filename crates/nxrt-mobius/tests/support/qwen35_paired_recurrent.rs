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
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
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
