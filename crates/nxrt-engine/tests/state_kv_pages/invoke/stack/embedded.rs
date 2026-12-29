//! A single artifact from integer indices through three residual blocks to
//! logits. The embedding, projections and readout share one immutable table.
use super::*;
use nxrt_ir::Attribute;
use nxrt_mobius::{
    builder::{OpBuilder, Value},
    functional::{WeightOrientation::*, silu},
};

pub(super) fn feed_forward(
    op: &mut OpBuilder<'_>,
    x: &Value,
    w: &Value,
    scale: &Value,
) -> anyhow::Result<Value> {
    let norm = op.onnx(
        "LayerNormalization",
        &[x.into(), scale.into()],
        &[
            ("axis", Attribute::Int(2)),
            ("epsilon", Attribute::Float(1e-5)),
        ],
    )?;
    let gate = linear(op, &norm, w, None, OutputInput)?;
    let activated = silu(op, &gate)?;
    let hidden = op.mul(&activated, &gate)?;
    let out = linear(op, &hidden, w, None, InputOutput)?;
    Ok(op.add(x, &out)?)
}

fn indices(dtype: DataType, words: &[i32]) -> anyhow::Result<Tensor> {
    let shape = vec![1, words.len()];
    Ok(match dtype {
        DataType::Int32 => Tensor::from_raw(
            dtype,
            shape,
            &words
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?,
        DataType::Int64 => Tensor::from_i64(
            &shape,
            &words.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(),
        )?,
        _ => unreachable!(),
    })
}

#[test]
fn token_rows_use_paged_storage_after_tensor_prefill() -> anyhow::Result<()> {
    token_rows(false, false)
}

#[test]
fn tensor_kv_and_native_sessions_exchange_paged_histories() -> anyhow::Result<()> {
    token_rows(true, false)
}

#[test]
fn grouped_chunk_crosses_native_and_tensor_sessions_without_materializing_history()
-> anyhow::Result<()> {
    token_rows(true, true)
}

fn token_rows(exchange: bool, chunks: bool) -> anyhow::Result<()> {
    for edges in [
        Edges::Embedded(DataType::Int32),
        Edges::Embedded(DataType::Int64),
        Edges::PackedRotary,
        Edges::HeadMajorRotary,
    ] {
        let dtype = if let Edges::Embedded(dtype) = edges {
            dtype
        } else {
            DataType::Int64
        };
        let rotary = matches!(edges, Edges::PackedRotary | Edges::HeadMajorRotary);
        let (g, weights) = stack(edges, 0)?;
        if rotary {
            // Each layer reads the same two phase tensors.
            let count = |op| g.nodes().values().filter(|n| n.op_type == op).count();
            assert_eq!(
                (count("RotaryEmbedding"), count("Cos"), count("Sin")),
                (6, 1, 1)
            );
        }
        let open = |owner: KvOwner| -> anyhow::Result<_> {
            Ok(InvocationSession::new(
                g.clone(),
                weights.clone(),
                cpu()?,
                &[("a", owner.clone()), ("b", owner.clone()), ("c", owner)],
            )?)
        };
        let counts = if chunks {
            StoreCounts::chunks()
        } else {
            Arc::new(StoreCounts::default())
        };
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(20)?));
        let mut direct = open(owner.clone())?;
        let mut paired = if exchange {
            Some(paired(&g, &weights, &owner)?)
        } else {
            None
        };
        let mut control = open(KvOwner::dense(8.try_into()?))?;
        assert!(direct.row_provider().is_some());
        let initial = |s: &InvocationSession| -> anyhow::Result<_> {
            Ok([s.empty("a")?, s.empty("b")?, s.empty("c")?])
        };
        let mut past = initial(&direct)?;
        let mut oracle = initial(&control)?;
        for ids in [&[2][..], &[1, 3], &[0], &[3]] {
            let p = past[0].history()?.length;
            let t = ids.len();
            let length = p + t;
            let x = indices(dtype, ids)?;
            let mask = Tensor::from_raw(
                DataType::Bool,
                vec![1, 1, t, length],
                &(0..t * length)
                    .map(|i| u8::from(i % length <= p + i / length))
                    .collect::<Vec<_>>(),
            )?;
            let pos = Tensor::from_i64(&[1, t], &[2, 7, 1, 0, 3][p..length])?;
            let mut feeds = vec![("indices", &x), ("visible", &mask)];
            if rotary {
                feeds.push(("positions", &pos));
            }
            let run =
                |s: &mut InvocationSession, [a, b, c]: &[StateValue; 3]| -> anyhow::Result<_> {
                    Ok(s.invoke(&feeds, &[("a", a), ("b", b), ("c", c)])?)
                };
            let (i, e, a) = counts.calls();
            let active = match &mut paired {
                Some(s) if p == 1 || p == 3 => s,
                _ => &mut direct,
            };
            let before = counts.exported_bytes();
            let actual = run(active, &past)?;
            if chunks {
                assert!(!active.has_tensor_projection());
                assert_eq!(counts.exported_bytes(), before);
            }
            assert_eq!(
                counts.calls(),
                if t == 1 || chunks {
                    (i, e, a + 3)
                } else {
                    (i + 3, e + 3, a)
                }
            );
            let expected = run(&mut control, &oracle)?;
            for name in ["logits", "tap"] {
                close(actual.tensor(name)?, expected.tensor(name)?);
            }
            for (index, name) in ["a_out", "b_out", "c_out"].into_iter().enumerate() {
                past[index] = actual.state(name)?.clone();
                oracle[index] = expected.state(name)?.clone();
                assert_eq!(past[index].history()?.length, length);
                for (x, y) in past[index].export()?.iter().zip(oracle[index].export()?) {
                    close(x, &y);
                }
            }
        }
    }
    Ok(())
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape, b.shape);
    for (x, y) in a.to_vec_f32().into_iter().zip(b.to_vec_f32()) {
        assert!((x - y).abs() <= 1e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn tensor_feedback_and_opaque_inputs_prove_the_same_transitions() -> anyhow::Result<()> {
    for edges in [
        Edges::Embedded(DataType::Int64),
        Edges::PackedRotary,
        Edges::HeadMajorRotary,
    ] {
        transitions(edges)?;
    }
    Ok(())
}

fn transitions(edges: Edges) -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, recognize_kv};
    let rotary = matches!(edges, Edges::PackedRotary | Edges::HeadMajorRotary);
    let (g, _) = stack(edges, 0)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let native = NativeStateGraph::new(g, &roots).map_err(anyhow::Error::msg)?;
    let src = native.graph();
    let flat = native.clone().lower().map_err(anyhow::Error::msg)?;
    let feedback = roots
        .iter()
        .map(|root| {
            let next = src
                .outputs()
                .iter()
                .find(|&&id| {
                    native
                        .plan()
                        .schema()
                        .version(id)
                        .is_some_and(|v| v.root == root.input)
                })
                .unwrap();
            KvBinding {
                past: flat.kv_ports[&root.input],
                present: Some(flat.kv_ports[next]),
                capacity: root.capacity,
            }
        })
        .collect::<Vec<_>>();
    let tensor = recognize_kv(&flat.graph, &feedback).expect("lowered graph remains recognizable");
    let expected = native.plan().kv().unwrap();
    assert_eq!(tensor.operations(), expected.operations());
    assert_eq!(tensor.direct_appends().count(), 0);
    assert_eq!(expected.direct_appends().count(), 0);
    // Only the first layer reads independent embedding rows. Deeper
    // residuals also read attention. Both rotary layouts depend on
    // synchronized positions in addition to the embedding indices.
    // Inputs are declared in reverse layer order. Check the exact source.
    let first = roots
        .iter()
        .find(|root| src.value(root.input).name.as_deref() == Some("a"))
        .unwrap()
        .input;
    for (plan, source) in [(expected, first), (&tensor, flat.kv_ports[&first][0])] {
        let mut eligible = plan.prefix_appends();
        let (past, _, inputs) = eligible.next().expect("first layer prefix");
        assert_eq!(past.anchor(), source);
        let inputs = inputs.feeds().map(|feed| (feed.name, feed.axis));
        if rotary {
            assert!(inputs.eq([("indices", 1), ("positions", 1), ("indices", 1)]));
        } else {
            assert!(inputs.eq([("indices", 1); 2]));
        }
        assert!(eligible.next().is_none());
    }

    // Keep the declared shapes intact while invalidating the producer proof.
    let mut changes = vec![
        ("Gather", "axis", 1),
        ("LayerNormalization", "axis", 1),
        ("RMSNormalization", "axis", 0),
    ];
    if rotary {
        let plan = native.partition_kv_rows().unwrap();
        for phase in src
            .nodes()
            .values()
            .filter(|n| matches!(n.op_type.as_str(), "Cos" | "Sin"))
        {
            let id = phase.outputs()[0].unwrap();
            assert!(
                plan.waves[0]
                    .projections
                    .as_ref()
                    .unwrap()
                    .outputs()
                    .contains(&id)
            );
            for wave in &plan.waves[1..] {
                assert!(wave.projections.as_ref().unwrap().input_ids().contains(&id));
            }
            assert!(!plan.waves[1].release.contains(&id));
            assert!(plan.waves[2].release.contains(&id));
        }
        changes.extend([
            ("RotaryEmbedding", "num_heads", 3),
            ("RotaryEmbedding", "rotary_embedding_dim", 1),
            ("RotaryEmbedding", "rotary_embedding_dim", 4),
            ("RotaryEmbedding", "interleaved", 2),
        ]);
    }
    for (op, attribute, value) in changes {
        let mutate = |graph: &mut Graph| {
            let id = graph
                .nodes()
                .values()
                .find(|n| n.op_type == op)
                .unwrap()
                .id();
            graph
                .node_mut(id)
                .attributes_mut()
                .insert(attribute.into(), Attribute::Int(value));
        };
        let mut bad = src.clone();
        mutate(&mut bad);
        assert!(
            NativeStateGraph::new(bad, &roots).is_err(),
            "{op} {attribute}={value}"
        );
        let mut bad = flat.graph.clone();
        mutate(&mut bad);
        assert!(
            recognize_kv(&bad, &feedback).is_none(),
            "{op} {attribute}={value}"
        );
    }
    Ok(())
}

#[test]
fn reject_wrong_index_type_and_overflow_before_the_first_layer() -> anyhow::Result<()> {
    let (g, weights) = stack(Edges::Embedded(DataType::Int32), 0)?;
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(1.try_into()?, counts.observe(pool(8)?));
    let mut session = InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("c", owner.clone()), ("b", owner.clone()), ("a", owner)],
    )?;
    let (a, b, c) = (
        session.empty("a")?,
        session.empty("b")?,
        session.empty("c")?,
    );
    let states = [("a", &a), ("b", &b), ("c", &c)];
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[1])?;
    let err = session
        .invoke(
            &[
                ("indices", &indices(DataType::Int64, &[0])?),
                ("visible", &mask),
            ],
            &states,
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("Int32"), "{err}");
    let wide = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 2], &[1, 0, 1, 1])?;
    let err = session
        .invoke(
            &[
                ("indices", &indices(DataType::Int32, &[999, 999])?),
                ("visible", &wide),
            ],
            &states,
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("new rows"), "{err}");
    assert_eq!(counts.calls(), (3, 0, 0));
    assert!(!session.has_tensor_projection());
    session.invoke(
        &[
            ("indices", &indices(DataType::Int32, &[0])?),
            ("visible", &mask),
        ],
        &states,
    )?;
    assert_eq!(counts.calls(), (3, 0, 3));
    Ok(())
}

fn paired(
    g: &Graph,
    weights: &Arc<nxrt_loader::WeightStore>,
    owner: &KvOwner,
) -> anyhow::Result<InvocationSession> {
    use nxrt_session::state::TensorKvBinding;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: owner.capacity(),
        })
        .collect::<Vec<_>>();
    let mut flat = NativeStateGraph::new(g.clone(), &roots)
        .and_then(|n| n.lower())
        .map_err(anyhow::Error::msg)?;
    // Reverse the entire output list, including V before K.
    flat.graph
        .set_outputs(flat.graph.outputs().iter().rev().copied().collect());
    let bindings = roots
        .iter()
        .map(|root| {
            let next = g
                .outputs()
                .iter()
                .find(|&&id| {
                    flat.plan
                        .schema()
                        .version(id)
                        .is_some_and(|v| v.root == root.input)
                })
                .unwrap();
            TensorKvBinding {
                input: g.value(root.input).name.as_deref().unwrap(),
                past: flat.kv_ports[&root.input],
                present: Some((g.value(*next).name.as_deref().unwrap(), flat.kv_ports[next])),
                owner: owner.clone(),
            }
        })
        .collect::<Vec<_>>();
    let session =
        InvocationSession::from_tensor_kv(flat.graph, weights.clone(), cpu()?, &bindings)?;
    assert!(session.row_provider().is_some());
    assert!(!session.has_tensor_projection());
    Ok(session)
}

#[test]
fn causal_prefix_matches_shorter_runs_across_three_layers() -> anyhow::Result<()> {
    let (g, weights) = stack(Edges::Causal { open_middle: false }, 0)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(pool(64)?));
    let bindings =
        [("a", "a_out"), ("b", "b_out"), ("c", "c_out")].map(|(name, next)| SlotBinding {
            slot: name,
            input: name,
            successor: Some(next),
        });
    let mut flat = paired(&g, &weights, &owner)?.bind_slots(&bindings)?;
    let session = InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("a", owner.clone()), ("b", owner.clone()), ("c", owner)],
    )?;
    let head = StateSlots::start(&[
        ("a", session.empty("a")?),
        ("b", session.empty("b")?),
        ("c", session.empty("c")?),
    ])?;
    let mut native = session.bind_slots(&bindings)?;
    let seed = Tensor::from_i64(&[1, 1], &[2])?;
    let next = [("indices", &seed), ("positions", &seed)];
    let pin = native.run(head.reserve(&head.version()?)?, &next)?.state;
    let rows = |n: usize| -> anyhow::Result<_> {
        Ok([
            Tensor::from_i64(&[1, n], &[1, 3, 0, 2][..n])?,
            Tensor::from_i64(&[1, n], &[7, 1, 4, 0][..n])?,
        ])
    };
    let [ids, positions] = rows(4)?;
    for reverse in [false, true] {
        let (producer, consumer) = if reverse {
            (&mut native, &mut flat)
        } else {
            (&mut flat, &mut native)
        };
        for n in 1usize..=4 {
            let branch = pin.fork();
            let serial = pin.fork();
            let chunk = producer.stage_append_chunk(
                branch.reserve(&branch.version()?)?,
                &[("indices", &ids), ("positions", &positions)],
            )?;
            let cut = chunk.publish(n.try_into()?)?;
            let [short_ids, short_positions] = rows(n)?;
            let short = consumer.run(
                serial.reserve(&serial.version()?)?,
                &[("indices", &short_ids), ("positions", &short_positions)],
            )?;
            for slot in ["a", "b", "c"] {
                let actual = cut.get().get(slot)?;
                assert_eq!(actual.history()?.length, n + 1);
                for (x, y) in actual
                    .export()?
                    .iter()
                    .zip(short.state.get().get(slot)?.export()?)
                {
                    close(x, &y);
                }
            }
            let actual = consumer.run(branch.reserve(cut.version())?, &next)?;
            let expected = consumer.run(serial.reserve(short.state.version())?, &next)?;
            close(
                actual.outputs["logits"].as_tensor().unwrap(),
                expected.outputs["logits"].as_tensor().unwrap(),
            );
        }
    }
    assert_eq!(head.version()?, *pin.version());
    Ok(())
}

#[test]
fn causal_prefix_stops_at_a_bidirectional_middle_reader() -> anyhow::Result<()> {
    let (g, _) = stack(Edges::Causal { open_middle: true }, 0)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let native = NativeStateGraph::new(g, &roots).map_err(anyhow::Error::msg)?;
    // B writes before its unrestricted read. Only C consumes that read.
    let plan = native.plan().kv().unwrap();
    let safe = plan
        .prefix_appends()
        .map(|(past, _, _)| past)
        .collect::<Vec<_>>();
    assert_eq!(safe.len(), 2);
    for root in &roots[1..] {
        assert!(safe.contains(&nxrt_ir::state::KvSource::Native(root.input)));
    }
    Ok(())
}
