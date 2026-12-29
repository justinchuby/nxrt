use super::*;
use crate::{
    builder::Parameter,
    component::TensorBinding,
    nn::{CausalDepthwiseConv, ShortConvActivation},
};
use nxrt_ir::{TensorData, WeightRef};

mod circular;
mod denoising;
mod frontier;
mod iteration;
mod native_if;
mod native_loop;
mod native_scan;
mod positions;
mod readers;
mod rng_loop;
mod rng_tensor;
mod stream;

fn assert_replacement(group: &nxrt_metadata::DecoderStateGroup) {
    assert_eq!(group.kind, nxrt_metadata::StateKind::Recurrent);
    assert_eq!(group.update, Some(nxrt_metadata::StateUpdate::Replace));
    assert!(group.sequence_axis.is_none());
    assert!(group.retention.is_none() && group.compression.is_none() && group.extension.is_none());
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn float(shape: &[usize], values: &[f32]) -> Tensor {
    Tensor::from_f32(shape, values).unwrap()
}

fn int(shape: &[usize], values: &[i64]) -> Tensor {
    Tensor::from_i64(shape, values).unwrap()
}

fn boolean(value: bool) -> Tensor {
    Tensor::from_raw(DataType::Bool, vec![], &[u8::from(value)]).unwrap()
}

fn names<'a>(group: &'a str, input: &'a str, output: &'a str) -> StateNames<'a> {
    StateNames {
        group,
        input,
        output,
    }
}

fn constant(op: &mut OpBuilder<'_>, dims: &[usize], values: &[f32]) -> Value {
    op.constant(&TensorData::from_raw(
        DataType::Float32,
        dims.to_vec(),
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    ))
    .unwrap()
}

fn open_checkpoint(
    graph: &Graph,
    owner: &nxrt_session::state::BundleOwner,
) -> std::result::Result<nxrt_session::state::InvocationSession, Box<dyn std::error::Error>> {
    checkpoint_on(graph, owner, false)
}

fn checkpoint_on(
    graph: &Graph,
    owner: &nxrt_session::state::BundleOwner,
    metal: bool,
) -> std::result::Result<nxrt_session::state::InvocationSession, Box<dyn std::error::Error>> {
    use nxrt_session::{ExecutionProviderOrder, state::InvocationSession};
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(graph))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    let providers = if metal {
        ExecutionProviderOrder::new(metal_provider())
    } else {
        ExecutionProviderOrder::new(Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?))
    };
    let session =
        InvocationSession::new(graph, weights, providers, &[("checkpoint", owner.clone())])?;
    if metal {
        assert_metal(
            session
                .tensor_projection_graph()
                .expect("prepared tensor projection"),
        );
    }
    Ok(session)
}

fn metal_provider() -> Arc<nxrt_session::PluginExecutionProvider> {
    use nxrt_session::{
        PluginExecutionProvider,
        plugin_interop::{NativePluginSpec, PluginPlacement},
    };
    let path = std::env::var_os("NXRT_TEST_PLUGIN_PATH")
        .expect("set NXRT_TEST_PLUGIN_PATH to the trusted Drift plugin");
    let spec = NativePluginSpec::host(
        path.into(),
        Some("ml_drift:metal".into()),
        "ml_drift",
        "metal",
        Default::default(),
        PluginPlacement::Exclusive,
    )
    .unwrap();
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
    Arc::new(PluginExecutionProvider::new(spec, Arc::new(cpu)).unwrap())
}

fn assert_metal(graph: &Graph) {
    use nxrt_session::plugin_interop::is_plugin_fused_node;
    let nodes = graph.nodes();
    assert!(
        !nodes.is_empty() && nodes.values().all(is_plugin_fused_node),
        "expected the entire graph on the plugin, got {nodes:?}"
    );
}

fn placed_session(builder: nxrt_session::SessionBuilder, metal: bool) -> InferenceSession {
    let builder = if metal {
        builder.execution_provider(metal_provider())
    } else {
        builder.device(DevicePreference::Cpu)
    };
    let session = builder.build().unwrap();
    if metal {
        assert_metal(session.graph());
    }
    session
}

#[test]
fn linear_prefix_aligns_each_lane_and_intersects_explicit_holes() -> Result<()> {
    check_linear_prefix(false)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_linear_prefix_aligns_each_lane_and_intersects_explicit_holes() -> Result<()> {
    check_linear_prefix(true)
}

fn check_linear_prefix(metal: bool) -> Result<()> {
    use nxrt_ir::state::{KvAttentionOptions, KvVisibility};
    let mut g = builder();
    let cache = g.indexed_kv_input(
        "bank",
        0,
        KvSpec {
            batch: 2.into(),
            value_width: nz(2),
            capacity: nz(4),
            ..spec()
        },
        StateAliasing::Forbidden,
    )?;
    let shape = vec![2.into(), 1.into(), 2.into(), 1.into()];
    let q = g.input("q", DataType::Float32, shape.clone())?;
    let k = g.input("k", DataType::Float32, shape)?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![2.into(), 1.into(), 2.into(), 2.into()],
    )?;
    let start = g.input("start", DataType::Int64, vec![2.into()])?;
    let length = g.input("valid", DataType::Int64, vec![2.into()])?;
    let mask = g.kv_visibility_input("holes", &q, &cache)?;
    let mut op = g.ops();
    let next = op.kv_indexed_update(&cache, &k, &v, &start)?;
    let read = |left| IndexedKvRead::Prefix {
        valid_lengths: &length,
        options: KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left: Some(left),
                right: None,
            },
            scale: Some(0.25),
            softcap: Some(2.),
        },
    };
    assert!(
        op.kv_indexed_attention(&q, &next, read(-2), None)
            .unwrap_err()
            .to_string()
            .contains("left_window_size")
    );
    let local = op.kv_indexed_attention(&q, &next, read(1), None)?;
    let holes = op.kv_indexed_attention(&q, &next, read(1), Some(&mask))?;
    g.output("local", &local)?;
    g.output("masked", &holes)?;
    g.kv_output(&cache, &next)?;
    let graph = g.finish_component()?.into_parts().0;
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| !matches!(n.op_type.as_str(), "Less" | "Range" | "And"))
    );
    let mut s = placed_session(
        InferenceSession::builder().model_graph(graph, Arc::new(WeightStore::new())),
        metal,
    );
    let outputs = s
        .run(&[
            (
                "past_state.0.key",
                &float(&[2, 1, 4, 1], &[99., 99., 99., 99., 0., 1., 99., 99.]),
            ),
            (
                "past_state.0.value",
                &float(
                    &[2, 1, 4, 2],
                    &[99.; 8]
                        .into_iter()
                        .chain([0., 0., 1., -1., 99., 99., 99., 99.])
                        .collect::<Vec<_>>(),
                ),
            ),
            ("q", &float(&[2, 1, 2, 1], &[1.; 4])),
            ("k", &float(&[2, 1, 2, 1], &[1., 3., 3., 5.])),
            (
                "v",
                &float(&[2, 1, 2, 2], &[1., -1., 3., -3., 3., -3., 5., -5.]),
            ),
            ("start", &int(&[2], &[0, 2])),
            ("valid", &int(&[2], &[2, 4])),
            (
                "holes",
                &Tensor::from_raw(
                    DataType::Bool,
                    vec![2, 1, 2, 4],
                    &[1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0],
                )
                .unwrap(),
            ),
        ])
        .unwrap();
    let average = |a: f32, b: f32| {
        let weight = |x: f32| (2. * (x * 0.25 / 2.).tanh()).exp();
        (a * weight(a) + b * weight(b)) / (weight(a) + weight(b))
    };
    let x = average(1., 3.);
    let y = average(3., 5.);
    assert_eq!(outputs[0].shape, [2, 1, 2, 2]);
    for (got, expected) in outputs[0]
        .to_vec_f32()
        .iter()
        .zip([1., -1., x, -x, x, -x, y, -y])
    {
        assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
    }
    assert_eq!(outputs[1].to_vec_f32(), [1., -1., 1., -1., 3., -3., 0., 0.]);
    Ok(())
}

#[test]
fn indexed_kv_keeps_unwritten_rows_and_cross_attention_never_writes() {
    let mut g = builder();
    let cache = g
        .indexed_kv_input(
            "fixed",
            3,
            KvSpec {
                capacity: nz(4),
                ..spec()
            },
            StateAliasing::Permitted,
        )
        .unwrap();
    let q = g.input("q", DataType::Float32, vec![1.into(); 4]).unwrap();
    let k = g.input("k", DataType::Float32, vec![1.into(); 4]).unwrap();
    let v = g.input("v", DataType::Float32, vec![1.into(); 4]).unwrap();
    let start = g.input("start", DataType::Int64, vec![1.into()]).unwrap();
    let length = g.input("valid", DataType::Int64, vec![1.into()]).unwrap();
    let encoder = g
        .input(
            "encoder",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 1.into()],
        )
        .unwrap();
    let mut op = g.ops();
    let bank = op.read_only_kv(&encoder, &encoder).unwrap();
    assert!(
        op.kv_indexed_update(&cache, &k, &v, &q)
            .unwrap_err()
            .to_string()
            .contains("write offsets")
    );
    let next = op.kv_indexed_update(&cache, &k, &v, &start).unwrap();
    assert!(
        op.kv_attention(&q, &next, None)
            .unwrap_err()
            .to_string()
            .contains("valid lengths")
    );
    assert!(
        op.kv_indexed_attention(
            &q,
            &next,
            IndexedKvRead::Prefix {
                valid_lengths: &q,
                options: Default::default()
            },
            None
        )
        .unwrap_err()
        .to_string()
        .contains("valid lengths")
    );
    assert!(
        op.kv_indexed_attention(
            &q,
            &next,
            IndexedKvRead::Circular {
                options: Default::default(),
                oldest: &start,
                valid_lengths: &length
            },
            None
        )
        .unwrap_err()
        .to_string()
        .contains("IndexedKvRead::Prefix")
    );
    let read = op
        .kv_indexed_attention(
            &q,
            &next,
            IndexedKvRead::Prefix {
                valid_lengths: &length,
                options: Default::default(),
            },
            None,
        )
        .unwrap();
    let cross = op.kv_cross_attention(&q, &bank, None).unwrap();
    g.output("read", &read).unwrap();
    g.output("cross", &cross).unwrap();
    g.kv_output(&cache, &next).unwrap();
    let artifact = g.finish_component().unwrap();
    let [group] = artifact.state_groups() else {
        panic!("encoder bank must not create feedback")
    };
    assert_eq!(group.update, Some(StateUpdate::Replace));
    assert_eq!(group.aliasing, StateAliasing::Permitted);
    assert!(group.sequence_axis.is_none());
    let mut session = session(artifact.into_parts().0);
    let run = |s: &mut InferenceSession, k0: &Tensor, v0: &Tensor, start, len, v| {
        s.run(&[
            ("past_state.3.key", k0),
            ("past_state.3.value", v0),
            ("q", &float(&[1, 1, 1, 1], &[0.])),
            ("k", &float(&[1, 1, 1, 1], &[v + 1.])),
            ("v", &float(&[1, 1, 1, 1], &[v])),
            ("start", &int(&[1], &[start])),
            ("valid", &int(&[1], &[len])),
            ("encoder", &float(&[1, 1, 2, 1], &[8., 10.])),
        ])
        .unwrap()
    };
    let key0 = float(&[1, 1, 4, 1], &[11., 12., 13., 14.]);
    let val0 = float(&[1, 1, 4, 1], &[2., 4., 99., 100.]);
    let first = run(&mut session, &key0, &val0, 1, 2, 6.);
    assert_eq!(first[0].to_vec_f32(), [4.]);
    assert_eq!(first[1].to_vec_f32(), [9.]);
    assert_eq!(first[2].to_vec_f32(), [11., 7., 13., 14.]);
    assert_eq!(first[3].to_vec_f32(), [2., 6., 99., 100.]);
    let second = run(&mut session, &first[2], &first[3], 0, 2, 10.);
    let alternate = run(&mut session, &first[2], &first[3], 0, 2, 14.);
    assert_eq!(second[0].to_vec_f32(), [8.]);
    assert_eq!(second[1].to_vec_f32(), [9.]);
    assert_eq!(second[3].to_vec_f32(), [10., 6., 99., 100.]);
    assert_eq!(alternate[3].to_vec_f32(), [14., 6., 99., 100.]);
    assert_eq!(first[3].to_vec_f32(), [2., 6., 99., 100.]);
}

#[test]
fn indexed_kv_physical_positions_keep_unwritten_slots_and_lineage() -> Result<()> {
    let mut g = builder();
    let spec = KvSpec {
        capacity: nz(4),
        ..spec()
    };
    let cache = g.indexed_kv_input("fixed", 3, spec, StateAliasing::Permitted)?;
    let mut other = builder();
    let foreign = other.indexed_kv_input("fixed", 3, spec, StateAliasing::Permitted)?;
    let shape = vec![1.into(), 1.into(), 2.into(), 1.into()];
    let key = g.input("key", DataType::Float32, shape.clone())?;
    let value = g.input("value", DataType::Float32, shape)?;
    let positions = g.input("positions", DataType::Int64, vec![1.into(), 2.into()])?;
    let mut op = g.ops();
    assert!(
        op.kv_indexed_update_positions(&foreign, &key, &value, &positions)
            .unwrap_err()
            .to_string()
            .contains("different graph")
    );
    let next = op.kv_indexed_update_positions(&cache, &key, &value, &positions)?;
    g.kv_output(&cache, &next)?;
    let component = g.finish_component()?;
    assert_eq!(
        component.state_groups()[0].aliasing,
        StateAliasing::Permitted
    );
    let outputs = session(component.into_parts().0)
        .run(&[
            ("past_state.3.key", &float(&[1, 1, 4, 1], &[1., 2., 3., 4.])),
            (
                "past_state.3.value",
                &float(&[1, 1, 4, 1], &[5., 6., 7., 8.]),
            ),
            ("key", &float(&[1, 1, 2, 1], &[9., 10.])),
            ("value", &float(&[1, 1, 2, 1], &[11., 12.])),
            ("positions", &int(&[1, 2], &[3, 0])),
        ])
        .unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [10., 2., 3., 9.]);
    assert_eq!(outputs[1].to_vec_f32(), [12., 6., 7., 11.]);
    Ok(())
}

#[test]
fn audio_convolution_and_linear_recurrence_match_chronological_oracle() {
    let taps = [2., 3.];
    for module in [false, true] {
        let binding = TensorBinding {
            name: "taps".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![1, 1, 2],
            logical_shape: vec![1, 1, 2],
            packed_format: None,
        };
        let conv = CausalDepthwiseConv::new(
            Parameter::new(binding),
            None,
            DataType::Float32,
            ShortConvActivation::None,
            2,
        )
        .unwrap();
        let mut g = builder();
        let time = g.symbol("time").unwrap();
        let raw = g
            .input("raw", DataType::Float32, vec![1.into(), 1.into(), time])
            .unwrap();
        let query = g
            .input("q", DataType::Float32, vec![1.into(), time, 1.into()])
            .unwrap();
        let conv_names = names("conv", "history", "present_history");
        let history = if module {
            conv.tensor_history_input(&mut g, conv_names, 1.into())
                .unwrap()
        } else {
            g.tensor_conv_history_input(
                conv_names,
                ConvHistorySpec {
                    batch: 1.into(),
                    channels: nz(1),
                    kernel: nz(2),
                    dilation: nz(2),
                    dtype: DataType::Float32,
                },
            )
            .unwrap()
        };
        let state = g
            .tensor_recurrent_state_input(
                names("matrix", "matrix", "present_matrix"),
                RecurrentStateSpec {
                    batch: 1.into(),
                    heads: nz(1),
                    key_width: nz(1),
                    value_width: nz(1),
                    dtype: DataType::Float32,
                },
            )
            .unwrap();
        let mut op = g.ops();
        let (samples, next_history) = if module {
            conv.forward_with_history(&mut op, &raw, &history).unwrap()
        } else {
            let weight = constant(&mut op, &[1, 1, 2], &taps);
            op.causal_conv(&raw, &history, &weight, None, ShortConvActivation::None)
                .unwrap()
        };
        let samples = op.transpose(&samples, &[0, 2, 1]).unwrap();
        let result = op
            .linear_attention(
                LinearAttentionInputs {
                    query: &query,
                    key: &query,
                    value: &samples,
                    update: LinearAttentionUpdate::Linear,
                },
                &state,
                LinearAttentionOptions {
                    query_heads: nz(1),
                    key_heads: nz(1),
                    value_heads: None,
                    scale: 1.,
                    trajectory: !module,
                },
            )
            .unwrap();
        g.output("readout", &result.output).unwrap();
        let has_trajectory = result.trajectory.is_some();
        if let Some(trajectory) = &result.trajectory {
            g.output("trace", trajectory).unwrap();
        }
        g.tensor_conv_history_output(&history, &next_history)
            .unwrap();
        g.tensor_recurrent_state_output(&state, &result.next)
            .unwrap();
        let (mut graph, groups) = g.finish_component().unwrap().into_parts();
        assert_eq!(groups.len(), 2);
        assert_replacement(&groups[0]);
        assert_replacement(&groups[1]);
        assert_eq!(
            groups[0].ports[0].contract.shape[2],
            nxrt_metadata::TensorDimension::Fixed(2)
        );
        assert_eq!(groups[1].ports[0].contract.shape.len(), 4);
        assert!(
            groups
                .iter()
                .all(|group| group.aliasing == StateAliasing::Forbidden)
        );
        if module {
            let taps_id = *graph
                .initializers()
                .keys()
                .find(|id| graph.value(**id).name.as_deref() == Some("taps"))
                .unwrap();
            graph.set_initializer(
                taps_id,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        vec![1, 1, 2],
                        taps.iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .into(),
                ),
            );
        }
        let mut session = session(graph);
        let run = |s: &mut InferenceSession, chunk: &[f32], history: &Tensor, matrix: &Tensor| {
            s.run(&[
                ("raw", &float(&[1, 1, chunk.len()], chunk)),
                ("q", &float(&[1, chunk.len(), 1], &vec![1.; chunk.len()])),
                ("history", history),
                ("matrix", matrix),
            ])
            .unwrap()
        };
        let offset = 1 + usize::from(has_trajectory);
        let initial_history = float(&[1, 1, 2], &[4., 5.]);
        let initial_matrix = float(&[1, 1, 1, 1], &[10.]);
        let empty = run(&mut session, &[], &initial_history, &initial_matrix);
        assert_eq!(empty[0].shape, [1, 0, 1]);
        assert_eq!(empty[offset].to_vec_f32(), [4., 5.]);
        assert_eq!(empty[offset + 1].to_vec_f32(), [10.]);
        let first = run(&mut session, &[1.], &empty[offset], &empty[offset + 1]);
        let second = run(&mut session, &[2., 3.], &first[offset], &first[offset + 1]);
        let one = run(
            &mut session,
            &[1., 2., 3.],
            &initial_history,
            &initial_matrix,
        );
        let raw = [4., 5., 1., 2., 3.];
        let expected = raw
            .windows(3)
            .scan(10., |state, row| {
                *state += row[0] * taps[0] + row[2] * taps[1];
                Some(*state)
            })
            .collect::<Vec<_>>();
        assert_eq!(first[0].to_vec_f32(), expected[..1]);
        assert_eq!(second[0].to_vec_f32(), expected[1..]);
        assert_eq!(one[0].to_vec_f32(), expected);
        assert_eq!(second[offset].to_vec_f32(), [2., 3.]);
        assert_eq!(second[offset + 1].to_vec_f32(), [*expected.last().unwrap()]);
        if has_trajectory {
            assert_eq!(empty[1].shape, [1, 0, 1, 1, 1]);
            assert_eq!(one[1].to_vec_f32(), expected);
        }
    }
}

fn export_carry(g: GraphBuilder, arity: usize, prefix: &str) -> Graph {
    let graph = g.finish().unwrap();
    let root = *graph.inputs().last().unwrap();
    let flat = nxrt_ir::state::NativeStateGraph::new(graph, &[])
        .unwrap()
        .lower()
        .unwrap();
    let spec = flat.plan.schema().bundle_spec(root).unwrap();
    assert_eq!(spec.fields.len(), arity);
    let mut graph = flat.graph;
    for (&id, field) in flat.bundle_ports[&root].iter().zip(&spec.fields) {
        graph
            .value_mut(id)
            .set_name(Some(format!("{prefix}{}", field.name)));
    }
    graph
}

#[test]
fn recurrent_cells_carry_active_lanes_and_keep_lstm_tuple_atomic() {
    for cell in [RecurrentCell::Rnn, RecurrentCell::Gru, RecurrentCell::Lstm] {
        let gru = cell == RecurrentCell::Gru;
        let lstm = cell == RecurrentCell::Lstm;
        let mut g = builder();
        let time = g.symbol("time").unwrap();
        let layout = if gru {
            RecurrentLayout::BatchMajor
        } else {
            RecurrentLayout::TimeMajor
        };
        let shape = if gru {
            vec![2.into(), time, 1.into()]
        } else {
            vec![time, 2.into(), 1.into()]
        };
        let x = g.input("x", DataType::Float32, shape).unwrap();
        let lens = g.input("lens", DataType::Int32, vec![2.into()]).unwrap();
        let spec = HiddenStateSpec {
            cell,
            batch: 2.into(),
            width: nz(1),
            dtype: DataType::Float32,
            layout,
        };
        let h = g.hidden_state_input("memory", spec).unwrap();
        let mut op = g.ops();
        let gates = if lstm {
            4
        } else if gru {
            3
        } else {
            1
        };
        let w = constant(
            &mut op,
            &[1, gates, 1],
            &vec![if gates == 1 { 1. } else { 0. }; gates],
        );
        let r = constant(&mut op, &[1, gates, 1], &vec![0.; gates]);
        let inputs = || RecurrentInputs {
            sequence: &x,
            input_weights: &w,
            recurrent_weights: &r,
            bias: None,
            sequence_lens: Some(&lens),
            peepholes: None,
        };
        assert!(matches!(
            op.recurrent(
                inputs(),
                &h,
                RecurrentOptions {
                    direction: RecurrentDirection::Reverse,
                    sequence_output: false,
                    attributes: &[]
                }
            ),
            Err(MobiusError::UnsupportedStateExport(_))
        ));
        let result = op
            .recurrent(
                inputs(),
                &h,
                RecurrentOptions {
                    direction: RecurrentDirection::Forward,
                    sequence_output: !gru,
                    attributes: &[],
                },
            )
            .unwrap();
        assert!(
            g.hidden_state_output("invalid", &h)
                .unwrap_err()
                .to_string()
                .contains("successor")
        );
        if let Some(y) = &result.sequence {
            g.output("sequence", y).unwrap();
        }
        g.hidden_state_output("next", &result.next).unwrap();
        let graph = export_carry(g, if lstm { 2 } else { 1 }, "");
        let op_type = if lstm {
            "LSTM"
        } else if gru {
            "GRU"
        } else {
            "RNN"
        };
        let node = graph
            .nodes()
            .values()
            .find(|node| node.op_type == op_type)
            .unwrap();
        assert_eq!(node.outputs()[0].is_none(), gru);
        let mut session = session(graph);
        let state_shape = if gru { [2, 1, 1] } else { [1, 2, 1] };
        let run = |s: &mut InferenceSession,
                   values: &[f32],
                   lengths: [i32; 2],
                   h: &Tensor,
                   c: Option<&Tensor>| {
            let t = values.len() / 2;
            let x = float(&if gru { [2, t, 1] } else { [t, 2, 1] }, values);
            let lengths = Tensor::from_raw(
                DataType::Int32,
                vec![2],
                &lengths.map(i32::to_le_bytes).concat(),
            )
            .unwrap();
            let mut feeds = vec![("x", &x), ("lens", &lengths), ("h", h)];
            if let Some(c) = c {
                feeds.push(("c", c));
            }
            s.run(&feeds).unwrap()
        };
        let seed_h = float(&state_shape, &[0.5, 0.25]);
        let seed_c = float(&state_shape, &[0.5, 0.25]);
        let first = run(
            &mut session,
            &[0.125, 3.],
            [1, 0],
            &seed_h,
            lstm.then_some(&seed_c),
        );
        let offset = usize::from(!gru);
        let second = run(
            &mut session,
            &[0.25, 4.],
            [1, 0],
            &first[offset],
            lstm.then(|| &first[offset + 1]),
        );
        let first_h = if lstm {
            0.5 * 0.25_f32.tanh()
        } else if gru {
            0.25
        } else {
            0.125_f32.tanh()
        };
        let second_h = if lstm {
            0.5 * 0.125_f32.tanh()
        } else if gru {
            0.125
        } else {
            0.25_f32.tanh()
        };
        for (outputs, expected) in [(&first, first_h), (&second, second_h)] {
            let h = outputs[offset].to_vec_f32();
            assert!((h[0] - expected).abs() < 1e-6);
            assert_eq!(h[1], 0.25);
            if !gru {
                let seq = outputs[0].to_vec_f32();
                assert!((seq[0] - expected).abs() < 1e-6);
                assert_eq!(seq[1], 0.);
            }
        }
        if lstm {
            assert_eq!(first[offset + 1].to_vec_f32(), [0.25, 0.25]);
            assert_eq!(second[offset + 1].to_vec_f32(), [0.125, 0.25]);
        }
        let empty = run(
            &mut session,
            &[],
            [0, 0],
            &second[offset],
            lstm.then(|| &second[offset + 1]),
        );
        assert_eq!(empty[offset].as_bytes(), second[offset].as_bytes());
        if lstm {
            assert_eq!(empty[offset + 1].as_bytes(), second[offset + 1].as_bytes());
        }
    }
}

#[test]
fn window_replays_chunk_partitions_and_flush_is_distinct_from_empty_push() {
    for tail in [WindowTail::Drop, WindowTail::ZeroPad] {
        let mut g = builder();
        let time = g.symbol("chunk").unwrap();
        let chunk = g.input("audio", DataType::Float32, vec![time]).unwrap();
        let end = g.input("end", DataType::Bool, vec![]).unwrap();
        assert!(
            g.window_state_input(
                "state",
                WindowSpec {
                    width: nz(4),
                    hop: nz(5),
                    tail
                }
            )
            .unwrap_err()
            .to_string()
            .contains("hop <= width")
        );
        let state = g
            .window_state_input(
                "state",
                WindowSpec {
                    width: nz(4),
                    hop: nz(2),
                    tail,
                },
            )
            .unwrap();
        let result = g.ops().window_push(&chunk, &state, &end).unwrap();
        g.output("frames", &result.frames).unwrap();
        g.output("origins", &result.origins).unwrap();
        g.output("accepted", &result.accepted).unwrap();
        g.window_state_output("next", &result.next).unwrap();
        let mut session = session(crate::quality::checked(export_carry(g, 4, "state.")));
        let run = |s: &mut InferenceSession, samples: &[f32], flush, state: &[Tensor]| {
            s.run(&[
                ("audio", &float(&[samples.len()], samples)),
                ("end", &boolean(flush)),
                ("state.overlap", &state[0]),
                ("state.cursor", &state[1]),
                ("state.origin", &state[2]),
                ("state.ended", &state[3]),
            ])
            .unwrap()
        };
        let seed = [
            float(&[3], &[0.; 3]),
            int(&[], &[0]),
            int(&[], &[0]),
            boolean(false),
        ];
        let audio = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
        let first = run(&mut session, &audio[..3], false, &seed);
        assert!(first[0].to_vec_f32().is_empty());
        assert_eq!(first[3].to_vec_f32(), [1., 2., 3.]);
        let empty = run(&mut session, &[], false, &first[3..]);
        assert!(empty[0].to_vec_f32().is_empty());
        assert_eq!(empty[6].as_bytes(), [0]);
        let second = run(&mut session, &audio[3..5], false, &empty[3..]);
        assert_eq!(second[1].to_vec_i64(), [0]);
        let third = run(&mut session, &audio[5..], false, &second[3..]);
        assert_eq!(third[1].to_vec_i64(), [2, 4]);
        let flush = run(&mut session, &[], true, &third[3..]);
        let mut expected = audio
            .windows(4)
            .step_by(2)
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let one = run(&mut session, &audio, true, &seed);
        if matches!(tail, WindowTail::ZeroPad) {
            assert_eq!(flush[0].to_vec_f32(), [7., 8., 9., 0.]);
            assert_eq!(flush[1].to_vec_i64(), [6]);
            expected.extend([7., 8., 9., 0.]);
        } else {
            assert!(flush[0].to_vec_f32().is_empty());
        }
        assert_eq!(one[0].to_vec_f32(), expected);
        assert_eq!(
            [&second, &third, &flush]
                .into_iter()
                .flat_map(|out| out[0].to_vec_f32())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(flush[4].to_vec_i64(), [9]);
        assert_eq!(flush[5].to_vec_i64(), [9]);
        assert_eq!(flush[6].as_bytes(), [1]);
        // Every subset of the eight inter-sample boundaries, including
        // one-sample chunks. The final chunk carries EOS in this arm.
        for cuts in 0..(1 << (audio.len() - 1)) {
            let mut start = 0;
            let mut current: Option<Vec<Tensor>> = None;
            let mut frames = Vec::new();
            let mut origins = Vec::new();
            for end in 1..=audio.len() {
                let last = end == audio.len();
                if !last && cuts & (1 << (end - 1)) == 0 {
                    continue;
                }
                let prior = current.as_deref().map_or(seed.as_slice(), |out| &out[3..]);
                let out = run(&mut session, &audio[start..end], last, prior);
                assert_eq!(out[2].as_bytes(), [1]);
                frames.extend(out[0].to_vec_f32());
                origins.extend(out[1].to_vec_i64());
                let origin = if last {
                    end
                } else {
                    end.saturating_sub(2) / 2 * 2
                };
                assert_eq!(out[4].to_vec_i64(), [end as i64]);
                assert_eq!(out[5].to_vec_i64(), [origin as i64]);
                let mut overlap = [0.; 3];
                overlap[..end - origin].copy_from_slice(&audio[origin..end]);
                assert_eq!(out[3].to_vec_f32(), overlap);
                current = Some(out);
                start = end;
            }
            assert_eq!(frames, expected, "cuts {cuts:b}");
            assert_eq!(
                origins,
                (0..expected.len() as i64 / 4)
                    .map(|i| 2 * i)
                    .collect::<Vec<_>>()
            );
        }
        // Even an aligned origin cannot advance until a previous frame
        // was complete. A failed restore must not consume the new chunk.
        for (cursor, origin) in [
            (2, 2),
            (3, 2),
            (4, 1),
            (5, 0),
            (0, -1),
            (i64::MAX, i64::MAX - 3),
        ] {
            let bad = [
                float(&[3], &[7., 8., 9.]),
                int(&[], &[cursor]),
                int(&[], &[origin]),
                boolean(false),
            ];
            let out = run(&mut session, &[10.], true, &bad);
            assert_eq!(out[2].as_bytes(), [0], "cursor {cursor}, origin {origin}");
            assert!(out[0].to_vec_f32().is_empty());
            assert!(out[1].to_vec_i64().is_empty());
            for (old, new) in bad.iter().zip(&out[3..]) {
                assert_eq!(old.as_bytes(), new.as_bytes());
            }
        }
        let repeated = run(&mut session, &[], true, &flush[3..]);
        let closed = run(&mut session, &[10.], false, &flush[3..]);
        assert!(repeated[0].to_vec_f32().is_empty());
        assert_eq!(repeated[2].as_bytes(), [1]);
        assert_eq!(closed[2].as_bytes(), [0]);
        for (input, result) in flush[3..].iter().zip(&closed[3..]) {
            assert_eq!(input.as_bytes(), result.as_bytes());
        }
    }
}

#[test]
fn stochastic_denoising_advances_explicit_stream_and_replays_checkpoint() {
    let graph = |steps| {
        let mut g = builder();
        let mut latent = g
            .input("latent", DataType::Float32, vec![4.into()])
            .unwrap();
        let rng = g.rng_input("rng").unwrap();
        let mut next = rng.clone();
        let mut noise = None;
        let mut op = g.ops();
        for _ in 0..steps {
            let (bits, successor) = op.rng_draw(&next, &[4], RngDistribution::Raw).unwrap();
            next = successor;
            let (denoised, draw) = denoising::denoise(&mut op, &latent, &bits).unwrap();
            latent = denoised;
            noise = Some(draw);
        }
        g.output("denoised", &latent).unwrap();
        g.output("step_noise", &noise.unwrap()).unwrap();
        g.rng_output("next_rng", &next).unwrap();
        rng_projection(g)
    };
    let mut unrolled = session(graph(2));
    let mut session = session(graph(1));
    let seed = Tensor::from_raw(
        DataType::Uint32,
        vec![6],
        &PhiloxSeed::new(0).root().map(u32::to_le_bytes).concat(),
    )
    .unwrap();
    let latent = float(&[4], &[0., 2., 4., 6.]);
    let first = session.run(&[("latent", &latent), ("rng", &seed)]).unwrap();
    assert_eq!(first[1].to_vec_f32(), [1., 1., -1., -1.]);
    assert_eq!(first[0].to_vec_f32(), [1., 2., 1., 2.]);
    let second = session
        .run(&[("latent", &first[0]), ("rng", &first[2])])
        .unwrap();
    assert_eq!(second[1].to_vec_f32(), [-1., 1., 1., 1.]);
    assert_eq!(second[0].to_vec_f32(), [-0.5, 2., 1.5, 2.]);
    let replay = session
        .run(&[("latent", &first[0]), ("rng", &first[2])])
        .unwrap();
    let single_call = unrolled
        .run(&[("latent", &latent), ("rng", &seed)])
        .unwrap();
    for ((a, b), c) in second.iter().zip(&replay).zip(&single_call) {
        assert_eq!(a.as_bytes(), b.as_bytes());
        assert_eq!(a.as_bytes(), c.as_bytes());
    }
    assert_eq!(
        second[2].as_bytes(),
        &[2_u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
    );
}

#[test]
fn a_history_cannot_cross_tensor_and_native_bindings() -> Result<()> {
    let mut g = builder();
    let conv = CausalDepthwiseConv::new(
        Parameter::new(TensorBinding {
            name: "taps".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![1, 1, 1],
            logical_shape: vec![1, 1, 1],
            packed_format: None,
        }),
        None,
        DataType::Float32,
        ShortConvActivation::None,
        1,
    )?;
    let x = g.input(
        "chunk",
        DataType::Float32,
        vec![1.into(), 1.into(), 2.into()],
    )?;
    let history = conv.history_input(&mut g, "raw", 1.into())?;
    let explicit =
        conv.tensor_history_input(&mut g, names("external", "samples", "tail"), 1.into())?;
    let (filtered, next) = conv.forward_with_history(&mut g.ops(), &x, &history)?;
    let (_, tensor_next) = conv.forward_with_history(&mut g.ops(), &x, &explicit)?;
    assert!(g.conv_history_output("invalid", &tensor_next).is_err());
    assert!(g.tensor_conv_history_output(&explicit, &next).is_err());
    assert!(g.conv_history_output("invalid", &history).is_err());
    let (_, last) = conv.forward_with_history(&mut g.ops(), &filtered, &next)?;
    g.conv_history_output("final", &last)?;
    g.tensor_conv_history_output(&explicit, &tensor_next)?;
    let (graph, groups) = g.finish_component()?.into_parts();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].name, "external");
    let plan = nxrt_ir::state::native_schema(&graph).unwrap();
    let root = graph.inputs()[1];
    assert_eq!(plan.version(graph.outputs()[0]).unwrap().root, root);
    assert_eq!(
        plan.bundle_spec(root).unwrap().fields[0].shape,
        vec![1.into(), 1.into(), 0.into()]
    );
    Ok(())
}

#[test]
fn sequence_fields_reject_incompatible_geometry() -> Result<()> {
    let mut g = builder();
    let matrix = RecurrentStateSpec {
        batch: 1.into(),
        heads: nz(1),
        key_width: nz(1),
        value_width: nz(2),
        dtype: DataType::Float32,
    };
    assert!(
        g.recurrent_state_input(
            "matrix",
            RecurrentStateSpec {
                dtype: DataType::Int32,
                ..matrix
            }
        )
        .is_err()
    );
    let state = g.recurrent_state_input("matrix", matrix)?;
    let x = g.input("x", DataType::Float32, vec![1.into(); 3])?;
    assert!(
        g.ops()
            .linear_attention(
                LinearAttentionInputs {
                    query: &x,
                    key: &x,
                    value: &x,
                    update: LinearAttentionUpdate::Linear
                },
                &state,
                LinearAttentionOptions {
                    query_heads: nz(1),
                    key_heads: nz(1),
                    value_heads: None,
                    scale: 1.,
                    trajectory: false
                }
            )
            .is_err()
    );
    let history = ConvHistorySpec {
        batch: 1.into(),
        channels: nz(1),
        kernel: nz(3),
        dilation: nz(2),
        dtype: DataType::Float32,
    };
    assert!(
        g.conv_history_input(
            "history",
            ConvHistorySpec {
                kernel: nz(usize::MAX),
                dilation: nz(usize::MAX),
                ..history
            }
        )
        .is_err()
    );
    let history = g.conv_history_input("history", history)?;
    let wrong = constant(&mut g.ops(), &[1, 1, 2], &[1., 1.]);
    assert!(
        g.ops()
            .causal_conv(&x, &history, &wrong, None, ShortConvActivation::None)
            .is_err()
    );
    Ok(())
}

#[test]
fn narrow_linear_attention_output_does_not_round_the_recurrence_or_cut() {
    let mut g = builder();
    let time = g.symbol("time").unwrap();
    let qk = g
        .input("qk", DataType::Float32, vec![1.into(), time, 1.into()])
        .unwrap();
    let values = g
        .input("values", DataType::Float32, vec![1.into(), time, 1.into()])
        .unwrap();
    let state = g
        .recurrent_state_input(
            "matrix",
            RecurrentStateSpec {
                batch: 1.into(),
                heads: nz(1),
                key_width: nz(1),
                value_width: nz(1),
                dtype: DataType::Float32,
            },
        )
        .unwrap();
    let mut op = g.ops();
    let qk = op.cast(&qk, DataType::Float16).unwrap();
    let values = op.cast(&values, DataType::Float16).unwrap();
    let result = op
        .linear_attention(
            LinearAttentionInputs {
                query: &qk,
                key: &qk,
                value: &values,
                update: LinearAttentionUpdate::Linear,
            },
            &state,
            LinearAttentionOptions {
                query_heads: nz(1),
                key_heads: nz(1),
                value_heads: None,
                scale: 1.,
                trajectory: true,
            },
        )
        .unwrap();
    g.output("readout", &result.output).unwrap();
    g.output("cut", result.trajectory.as_ref().unwrap())
        .unwrap();
    g.recurrent_state_output("next_matrix", &result.next)
        .unwrap();
    let mut session = session(export_carry(g, 1, ""));
    let run = |s: &mut InferenceSession, n, past: &Tensor| {
        s.run(&[
            ("qk", &float(&[1, n, 1], &vec![1.; n])),
            ("values", &float(&[1, n, 1], &vec![0.25; n])),
            ("matrix", past),
        ])
        .unwrap()
    };
    let initial = float(&[1, 1, 1, 1], &[1024.]);
    let steps = run(&mut session, 3, &initial);
    assert_eq!(steps[0].dtype, DataType::Float16);
    assert_eq!(steps[1].dtype, DataType::Float32);
    assert_eq!(steps[1].to_vec_f32(), [1024.25, 1024.5, 1024.75]);
    let cut = float(&[1, 1, 1, 1], &steps[1].to_vec_f32()[..1]);
    let resumed = run(&mut session, 2, &cut);
    assert_eq!(resumed[1].to_vec_f32(), [1024.5, 1024.75]);
    assert_eq!(resumed[2].as_bytes(), steps[2].as_bytes());
}

#[test]
fn philox_distributions_advance_whole_blocks_and_abort_keeps_the_parent() {
    let mut g = builder();
    let stream = g.rng_input("rng").unwrap();
    let (uniform, second) = g
        .ops()
        .rng_draw(&stream, &[4], RngDistribution::Uniform)
        .unwrap();
    let (normal, third) = g
        .ops()
        .rng_draw(&second, &[4], RngDistribution::Normal)
        .unwrap();
    // Unused samples must not cause the live successor to lose one advance.
    let (_, end) = g
        .ops()
        .rng_draw(&third, &[4], RngDistribution::Uniform)
        .unwrap();
    g.output("uniform", &uniform).unwrap();
    g.output("normal", &normal).unwrap();
    g.rng_output("next", &end).unwrap();
    let graph = rng_projection(g);
    let mut s = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let seed = Tensor::from_raw(DataType::Uint32, vec![6], &[0; 24]).unwrap();
    let candidate = s.run(&[("rng", &seed)]).unwrap();
    // Reject the candidate instead of passing its successor. An unrelated
    // invalid request in the same session cannot advance the stream either.
    assert!(s.run(&[]).is_err());
    let retry = s.run(&[("rng", &seed)]).unwrap();
    for (a, b) in candidate.iter().zip(&retry) {
        assert_eq!(a.as_bytes(), b.as_bytes());
    }
    let first = [0x6627e8d5_u32, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8];
    assert_eq!(
        retry[0].to_vec_f32(),
        first.map(|x| ((x >> 8) as f32) / 16_777_216.)
    );
    let second = [0xf8e4cca4_u32, 0x5cb200db, 0xb1a574eb, 0x097eff67];
    let units = second.map(|x| (f64::from(x >> 9) + 0.5) / 8_388_608.);
    let samples = retry[1].to_vec_f32();
    assert_eq!(samples.len(), 4);
    for (pair, uv) in samples.chunks_exact(2).zip(units.chunks_exact(2)) {
        let r = (-2.0 * uv[0].ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * uv[1]).sin_cos();
        for (&actual, expected) in pair.iter().zip([r * cos, r * sin]) {
            assert!(
                (f64::from(actual) - expected).abs() < 2e-6,
                "{actual} vs {expected}"
            );
        }
    }
    assert_eq!(
        retry[2].as_bytes(),
        [3_u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
    );
    assert_eq!(seed.as_bytes(), [0; 24]);
}

#[test]
fn speculative_cuts_replay_hybrid_state_and_keep_the_decision_draws() -> Result<()> {
    // One graph has a growing history and a lossy recurrence. The sampler
    // belongs to the caller and draws once per check, then once for the
    // replacement (or bonus). The pending token has not entered the model.
    let mut g = builder();
    let past = g.symbol("past")?;
    let t = g.symbol("tokens")?;
    let kv = g.kv_input("kv", 0, spec(), past)?;
    let matrix = g.tensor_recurrent_state_input(
        names("linear", "m", "next_m"),
        RecurrentStateSpec {
            batch: 1.into(),
            heads: nz(1),
            key_width: nz(1),
            value_width: nz(1),
            dtype: DataType::Float32,
        },
    )?;
    let q = g.input("q", DataType::Float32, vec![1.into(); 4])?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![1.into(), 1.into(), t, 1.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![1.into(), 1.into(), t, 1.into()],
    )?;
    let mut op = g.ops();
    let next = op.kv_append(&kv, &k, &v)?;
    let context = op.kv_attention(&q, &next, None)?;
    let keys = op.reshape_to(&k, &[1, -1, 1])?;
    let values = op.reshape_to(&v, &[1, -1, 1])?;
    let linear = op.linear_attention(
        LinearAttentionInputs {
            query: &keys,
            key: &keys,
            value: &values,
            update: LinearAttentionUpdate::Linear,
        },
        &matrix,
        LinearAttentionOptions {
            query_heads: nz(1),
            key_heads: nz(1),
            value_heads: None,
            scale: 1.,
            trajectory: false,
        },
    )?;
    g.output("last_context", &context)?;
    g.output("linear_output", &linear.output)?;
    g.kv_output(&kv, &next)?;
    assert!(
        g.tensor_recurrent_state_output(&matrix, &matrix)
            .unwrap_err()
            .to_string()
            .contains("successor")
    );
    assert!(
        g.tensor_recurrent_state_output(&linear.next, &linear.next)
            .unwrap_err()
            .to_string()
            .contains("original input")
    );
    g.tensor_recurrent_state_output(&matrix, &linear.next)?;
    assert!(
        g.tensor_recurrent_state_output(&matrix, &linear.next)
            .unwrap_err()
            .to_string()
            .contains("feedback producer")
    );
    let mut model = session(g.finish_component()?.into_parts().0);
    let mut run = |state: &[Tensor], xs: &[f32]| {
        let shape = [1, 1, xs.len(), 1];
        model
            .run(&[
                ("past_key_values.0.key", &state[0]),
                ("past_key_values.0.value", &state[1]),
                ("m", &state[2]),
                ("q", &float(&[1; 4], &[0.])),
                ("k", &float(&shape, &vec![1.; xs.len()])),
                ("v", &float(&shape, xs)),
            ])
            .unwrap()
    };
    let mut g = builder();
    let rng = g.rng_input("stream")?;
    let (sample, next) = g.ops().rng_draw(&rng, &[4], RngDistribution::Raw)?;
    g.output("draw", &sample)?;
    g.rng_output("next", &next)?;
    let mut sampler = session(rng_projection(g));
    let mut draw = |stream: &Tensor| sampler.run(&[("stream", stream)]).unwrap();
    let seed = Tensor::from_raw(DataType::Uint32, vec![6], &[0; 24]).unwrap();
    let empty = || float(&[1, 1, 0, 1], &[]);
    let prefix = run(&[empty(), empty(), float(&[1; 4], &[10.])], &[2.]);
    let parent = &prefix[2..];
    let proposals = [1., 2., 4., 8.];
    let candidate = run(parent, &proposals);
    assert_eq!(candidate[4].to_vec_f32(), [27.]);
    let mut ordinary = prefix.clone();
    let mut checks = draw(&seed);
    for accepted in 0..=4 {
        let recovered = if accepted == 0 {
            prefix.clone()
        } else {
            run(parent, &proposals[..accepted])
        };
        for (a, b) in recovered[2..].iter().zip(&ordinary[2..]) {
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        // Cancel after sampling, retry from the joint checkpoint. Compare
        // against the incremental stream, including the failed check.
        let mut replay = draw(&seed);
        for _ in 0..accepted.min(3) {
            replay = draw(&replay[1]);
        }
        let pending = draw(&replay[1]);
        let expected = draw(&checks[1]);
        for (a, b) in pending.iter().zip(&expected) {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        assert_eq!(pending[1].as_bytes()[0] as usize, (accepted + 1).min(4) + 1);
        let replacement = [f32::from(pending[0].as_bytes()[0])];
        let actual = run(&recovered[2..], &replacement);
        let reference = run(&ordinary[2..], &replacement);
        for (a, b) in actual.iter().zip(reference) {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        if let Some(token) = proposals.get(accepted) {
            ordinary = run(&ordinary[2..], std::slice::from_ref(token));
            if accepted < 3 {
                checks = draw(&checks[1]);
            }
        }
    }
    Ok(())
}

#[test]
fn logical_streams_survive_worker_reordering_and_odd_sample_counts() {
    fn worker(streams: &[[u32; 6]]) -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut g = builder();
        let rng = g.rng_input("rng").unwrap();
        let mut op = g.ops();
        let (three, state) = op.rng_draw(&rng, &[3], RngDistribution::Uniform).unwrap();
        let (z, next) = op.rng_draw(&state, &[4], RngDistribution::Normal).unwrap();
        g.output("uniform", &three).unwrap();
        g.output("normal", &z).unwrap();
        g.rng_output("next", &next).unwrap();
        let mut s = session(rng_projection(g));
        streams
            .iter()
            .map(|stream| {
                let input = Tensor::from_raw(
                    DataType::Uint32,
                    vec![6],
                    &stream.map(u32::to_le_bytes).concat(),
                )
                .unwrap();
                let output = s.run(&[("rng", &input)]).unwrap();
                let mut expected = *stream;
                expected[0] = 2;
                assert!(
                    output[2].as_bytes() == expected.map(u32::to_le_bytes).concat(),
                    "Philox4x32-10 stream position mismatch"
                );
                (output[0].to_vec_f32(), output[1].to_vec_f32())
            })
            .collect()
    }
    let labels = (1..=256)
        .map(|i| NonZeroU64::new(i).unwrap())
        .collect::<Vec<_>>();
    let mut streams = PhiloxSeed::new(17).split(&labels).unwrap();
    let expected = worker(&streams);
    streams.reverse();
    let reordered = std::thread::scope(|scope| {
        let (a, b) = streams.split_at(91);
        let left = scope.spawn(|| worker(a));
        let right = worker(b);
        left.join()
            .unwrap()
            .into_iter()
            .chain(right)
            .rev()
            .collect::<Vec<_>>()
    });
    assert_eq!(expected.len(), reordered.len());
    for (a, b) in expected.iter().zip(&reordered) {
        assert_eq!(a.0.len(), 3);
        assert_eq!(a.1.len(), 4);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
    }
    // Fixed labels make these broad smoke checks deterministic. Exact
    // algorithm and lane order are pinned by the known-answer tests.
    let u = expected
        .iter()
        .flat_map(|x| x.0.iter().copied())
        .collect::<Vec<_>>();
    let z = expected
        .iter()
        .flat_map(|x| x.1.iter().copied())
        .collect::<Vec<_>>();
    assert!(u.iter().all(|x| (0.0..1.0).contains(x)));
    assert!((u.iter().sum::<f32>() / u.len() as f32 - 0.5).abs() < 0.05);
    assert!((z.iter().sum::<f32>() / z.len() as f32).abs() < 0.12);
    assert!((z.iter().map(|x| x * x).sum::<f32>() / z.len() as f32 - 1.).abs() < 0.2);
}
