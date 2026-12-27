//! Score operands use logical indices even when each query projects a
//! different slice of the final fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput, NativeStateGraph};
use nxrt_mobius::{
    builder::Module,
    nn::{
        LinearDistanceBias, PositionBiasInputs, PositionCausalMask, PositionMaskValue,
        PrefixWindowMask,
    },
};

#[derive(Clone, Copy, Debug)]
enum Rule {
    Linear,
    GlobalAndLocal,
    Independent { local: bool },
    LocalWithMaskedGlobal,
    Shared,
    Causal,
    Local,
    Masked,
    Coordinates,
}

fn region(rule: Rule, compact: bool) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 1024,
    });
    let past = g.kv_state_input("history")?;
    let mut row = |name, h: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), h.into(), 1.into(), 2.into()],
        )
    };
    let q = row("q", 2)?;
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let length = g.symbol("length")?;
    let keep = match rule {
        Rule::Masked | Rule::Coordinates | Rule::LocalWithMaskedGlobal => {
            let h = if matches!(rule, Rule::Coordinates) {
                1
            } else {
                2
            };
            let axes = [1.into(), h.into(), 1.into(), length];
            let omit = if !compact {
                0
            } else if h == 1 {
                3
            } else {
                1
            };
            Some(g.input("keep", DataType::Bool, axes[omit..].to_vec())?)
        }
        _ => None,
    };
    let coords = if matches!(rule, Rule::Coordinates | Rule::Causal) {
        let p = g.symbol("previous")?;
        let old = g.input("old", DataType::Int32, vec![1.into(), p])?;
        let step = g.input("step", DataType::Int32, vec![1.into(), 1.into()])?;
        let all = g.ops().onnx(
            "Concat",
            &[(&old).into(), (&step).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        g.output("coords", &all)?;
        Some((step, all))
    } else {
        None
    };
    let common = if matches!(rule, Rule::GlobalAndLocal | Rule::Independent { .. }) {
        Some(LinearDistanceBias::new(vec![0.125, -0.25])?.for_history(&mut g.ops(), &next)?)
    } else {
        None
    };
    for i in 0..2 {
        let mut op = g.ops();
        let mask = if let Some(bias) = &common {
            bias.clone()
        } else if let Some((step, all)) = &coords {
            let input = PositionBiasInputs {
                query_positions: step.clone(),
                key_positions: all.clone(),
            };
            if let Some(keep) = keep.clone() {
                if i == 0 {
                    let local = PrefixWindowMask::new(2, 3)?.batched(&mut op, input)?;
                    op.onnx("And", &[(&keep).into(), (&local).into()], &[])?
                } else {
                    PositionCausalMask::new(Some(vec![0., 0.25]))?
                        .forward(&mut op, input)?
                        .intersect(&mut op, keep)?
                        .into_value()
                }
            } else {
                PositionCausalMask::new((i == 1).then(|| vec![0.25]))?
                    .forward(&mut op, input)?
                    .into_value()
            }
        } else {
            let slopes = match (rule, i) {
                (Rule::Masked | Rule::Shared, 0) => vec![0.125],
                (Rule::Shared, _) => vec![-0.25],
                (_, 0) => vec![0.125, -0.25],
                _ => vec![-0.0625, 0.5],
            };
            let bias = LinearDistanceBias::new(slopes)?.for_history(&mut op, &next)?;
            let holes = keep
                .as_ref()
                .filter(|_| i != 0 || !matches!(rule, Rule::LocalWithMaskedGlobal));
            PositionMaskValue::restrict_bias(&mut op, bias, holes)?
        };
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left: match rule {
                    Rule::Linear | Rule::Shared | Rule::Independent { local: false } => None,
                    Rule::Independent { .. } if i == 1 => None,
                    Rule::GlobalAndLocal | Rule::LocalWithMaskedGlobal if i == 1 => None,
                    _ => Some(3),
                },
                right: None,
            },
            scale: Some(0.25),
            softcap: Some(0.8),
        };
        let y = next.attention_with_options(&mut op, &q, options, Some(&mask))?;
        g.output(&format!("out{i}"), &y)?;
    }
    g.kv_state_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    let plan = NativeStateGraph::new(graph, &[root]).map_err(anyhow::Error::msg)?;
    if matches!(rule, Rule::Independent { .. }) {
        // Exercise the tensor recognition path with two independent live
        // lengths over a single graph-derived bias and physical history.
        let mut graph = plan.lower().map_err(anyhow::Error::msg)?.graph;
        for (i, name) in ["a", "b"].into_iter().enumerate() {
            let end = graph.create_named_value(name, DataType::Int64, vec![1.into()]);
            graph.add_input(end);
            let id = graph.value(graph.outputs()[i]).producer().unwrap();
            let mut inputs = graph.node(id).inputs().to_vec();
            let full = inputs[6].replace(end).unwrap();
            graph.set_node_inputs(id, inputs);
            if graph.value(full).consumers().is_empty() {
                let expand = graph.value(full).producer().unwrap();
                let extents = graph.predecessors(expand);
                graph.remove_node(expand);
                graph.remove_nodes(&extents);
            }
        }
        let binding = fixture_binding(&graph, 64);
        let recognized = nxrt_ir::state::RecognizedKvGraph::new(graph, &[binding])
            .expect("linear prefix readers");
        let mut parts = recognized
            .partition_kv_rows()
            .expect("linear prefix partition");
        assert_eq!(parts.regions.len(), 1);
        return Ok(parts.regions.pop().unwrap().0);
    }
    let mut part = plan
        .partition_kv_rows()
        .expect("readers over one successor");
    assert_eq!(part.regions.len(), 1);
    Ok(part.regions.pop().unwrap().0)
}

#[test]
fn position_scores_follow_the_logical_cut() -> anyhow::Result<()> {
    exercise(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_position_scores_follow_the_logical_cut() -> anyhow::Result<()> {
    exercise(Some(metal()?))
}

fn exercise(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let source = store.start()?;
    for p in 0..31 {
        append(&cpu, &source, (p % 5) as f32)?;
    }
    let pin = source.pin()?;
    for rule in [
        Rule::Linear,
        Rule::GlobalAndLocal,
        Rule::Independent { local: true },
        Rule::Independent { local: false },
        Rule::LocalWithMaskedGlobal,
        Rule::Shared,
        Rule::Local,
        Rule::Masked,
        Rule::Coordinates,
        Rule::Causal,
    ] {
        let reference = store.bind(
            StateProgram::select(region(rule, false)?, &[&CpuExecutionProvider::new()?])?
                .program
                .unwrap(),
        );
        let layout = ReplicaLayout {
            blocks: 3,
            blocks_per_sequence: 3,
            ..LAYOUT
        };
        let mixed = matches!(rule, Rule::LocalWithMaskedGlobal);
        for (bound, tight) in [(false, false), (true, false)]
            .into_iter()
            .chain(mixed.then_some((true, true)))
        {
            let placement = || match &plugin {
                Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            };
            let mut reader = if bound {
                let limit = if matches!(rule, Rule::Linear | Rule::Shared) {
                    // Pools, table, lengths, Q, contexts and two immutable biases.
                    let heads = if matches!(rule, Rule::Shared) { 1 } else { 2 };
                    let bytes = 768 + 24 + 16 + 32 + 64 + 2 * heads * 48 * 4;
                    let error = store
                        .compile_bound_rows(
                            layout,
                            region(rule, bound)?,
                            placement(),
                            bytes - 1,
                            false,
                        )
                        .err()
                        .expect("immutable bindings count against the limit");
                    assert!(
                        error
                            .to_string()
                            .contains(&format!("{bytes} binding bytes")),
                        "{error:#}"
                    );
                    bytes
                } else if tight {
                    // One dynamic score buffer, Q and context reused serially.
                    768 + 24 + 32 + 32 + 2 * 2 * 48 * 4
                } else {
                    4096
                };
                store.compile_bound_rows(layout, region(rule, bound)?, placement(), limit, false)?
            } else {
                store
                    .host_replica(layout, &HostTensorAllocator::standalone())?
                    .compile_rows(region(rule, bound)?, placement())?
            };
            if plugin.is_some() {
                assert!(
                    reader.graph().num_nodes() > 0
                        && reader.graph().nodes().values().all(is_plugin_fused_node)
                );
            }
            // Rebind the same reader to a shorter prefix. Include holes,
            // reversed coordinates, ties, extreme distances and empty heads.
            for past in [31, 5] {
                let head = pin.get().fork_at(past)?;
                let branch = head.pin()?.fork();
                let rows = [6., -3.].map(|x| [x, 1.]);
                let values = [6., -3.].map(|x| [x, -x]);
                let inputs: [_; 2] = std::array::from_fn(|i| {
                    [
                        ("q", &[0., 0., 1., 0.][..]),
                        ("k", &rows[i]),
                        ("v", &values[i]),
                    ]
                });
                let mut positions = vec![8i32; past + 2];
                positions[past - 3..].copy_from_slice(&[i32::MIN, 6, 9, 6, i32::MAX]);
                let coords = positions
                    .into_iter()
                    .map(i32::to_le_bytes)
                    .collect::<Vec<_>>();
                let keep = [past + 1, past + 2].map(|n| {
                    let mut bits = vec![0; 2 * n];
                    bits[..n].fill(1);
                    bits[n - 2] = 0;
                    bits
                });
                let ends = [past as i64 + 1, past as i64 + 2].map(i64::to_le_bytes);
                let other = [0i64, past as i64].map(i64::to_le_bytes);
                let masks: [_; 2] = std::array::from_fn(|i| {
                    let n = past + 1 + i;
                    match rule {
                        Rule::Independent { .. } => vec![
                            ("a", KvRowMask::ValidLength(&ends[i])),
                            ("b", KvRowMask::ValidLength(&other[i])),
                        ],
                        Rule::Causal => {
                            vec![("coords", KvRowMask::Coordinates([1, 1, 1, n], &coords[..n]))]
                        }
                        Rule::Coordinates => vec![
                            ("coords", KvRowMask::Coordinates([1, 1, 1, n], &coords[..n])),
                            ("keep", KvRowMask::padding(&keep[i][..n])),
                        ],
                        Rule::Masked | Rule::LocalWithMaskedGlobal => {
                            vec![("keep", KvRowMask::Boolean([1, 2, 1, n], &keep[i]))]
                        }
                        _ => Vec::new(),
                    }
                });
                let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
                    rows: &inputs[i],
                    masks: &masks[i],
                });
                if matches!(rule, Rule::Causal) {
                    let bad = [(
                        "coords",
                        KvRowMask::Coordinates([1, 1, 1, past], &coords[..past]),
                    )];
                    let short = KvRowInputs {
                        rows: &inputs[1],
                        masks: &bad,
                    };
                    let pages = store.live_page_counts()?;
                    let err = reader
                        .stage_chunks([(reserve(&head), [feeds[0], short])])
                        .err()
                        .expect("shorter coordinates must fail before staging");
                    assert!(format!("{err:#}").contains("coords"), "{err:#}");
                    assert_eq!(store.live_page_counts()?, pages);
                }
                let (pending, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
                assert_eq!(pending[0].contexts().len(), 2);
                for (actual, feed) in pending[0].contexts().iter().zip(feeds) {
                    let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                    assert_eq!(actual.len(), 2);
                    for (got, want) in actual.iter().zip(expected) {
                        assert_eq!(got.len(), 4);
                        assert!(
                            got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 4e-5),
                            "{rule:?} {past} {got:?} vs {want:?}"
                        );
                    }
                }
            }
            if bound {
                let stats = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                match rule {
                    Rule::LocalWithMaskedGlobal if tight => {
                        assert_eq!(reader.runs_per_batch(), 2);
                        assert!(!stats.contains_key("bias"));
                        assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 2 * 2 * 48 * 4);
                    }
                    Rule::LocalWithMaskedGlobal => {
                        assert_eq!(reader.runs_per_batch(), 1);
                        assert_eq!(stats["bias"].host_upload_bytes, 2 * 48 * 4);
                        assert_eq!(stats["mask1"].host_upload_bytes, 2 * 2 * 2 * 48 * 4);
                        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 2 * 8);
                    }
                    Rule::Independent { local: false } => {
                        assert_eq!(stats["bias"].host_upload_bytes, 2 * 48 * 4);
                        assert!(!stats.contains_key("mask"));
                    }
                    Rule::Independent { local: true } => {
                        // An empty global reader leaves the local origin free to move.
                        assert_eq!(stats["mask1"].host_upload_bytes, 2 * 2 * 2 * 48 * 4);
                    }
                    Rule::GlobalAndLocal => {
                        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 2 * 8);
                        assert_eq!(stats["bias1"].host_upload_bytes, 2 * 48 * 4);
                        assert!(!stats.contains_key("mask"));
                    }
                    Rule::Linear | Rule::Shared => {
                        let heads = if matches!(rule, Rule::Shared) { 1 } else { 2 };
                        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 2 * 8);
                        for port in ["bias", "bias1"] {
                            assert_eq!(stats[port].host_upload_bytes, heads * 48 * 4);
                        }
                    }
                    Rule::Coordinates | Rule::Causal => {
                        let heads = if matches!(rule, Rule::Causal) { 1 } else { 2 };
                        assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 32);
                        assert_eq!(stats["mask1"].host_upload_bytes, 2 * 2 * heads * 32 * 4);
                    }
                    _ => assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 2 * 2 * 32 * 4),
                }
            }
        }
    }
    Ok(())
}
