use super::*;
use nxrt_ir::state::KvHistory;
use nxrt_session::{
    ExecutionProviderOrder, cpu_allocator,
    state::{InvocationSession, KvOwner, StateValue},
};
use onnx_transformers_importer::{
    DenseHistoryOptions, LogitsRows, import_dense_with_history_checkpoint,
};
use std::num::NonZeroUsize;

#[test]
fn grouped_rotary_history_branches_match_independent_causal_replays() -> anyhow::Result<()> {
    for (dtype, name) in [("F32", "float32"), ("F16", "float16"), ("BF16", "bfloat16")] {
        replay(fixture(), config(), dtype, name)?;
    }
    Ok(())
}

#[test]
fn global_and_windowed_layers_share_unmasked_inputs_across_branches() -> anyhow::Result<()> {
    let mut cfg = qwen_config(false, false);
    cfg["use_sliding_window"] = json!(true);
    cfg["sliding_window"] = json!(2);
    cfg["layer_types"] = json!(["full_attention", "sliding_attention"]);
    let mut model = oracle::qwen(false, false);
    model.layer_windows = Some(vec![None, Some(2)]);
    replay(model, cfg, "F32", "float32")
}

#[test]
fn one_padding_feed_covers_full_and_local_history_without_changing_appends() -> anyhow::Result<()> {
    let mut cfg = qwen_config(false, false);
    cfg["use_sliding_window"] = json!(true);
    cfg["sliding_window"] = json!(2);
    cfg["layer_types"] = json!(["full_attention", "sliding_attention"]);
    let mut model = oracle::qwen(false, false);
    model.layer_windows = Some(vec![None, Some(2)]);
    let dir = tempfile::tempdir()?;
    let tensors = hf_tensors(&model, !model.rotary_split_half, "F32");
    write_checkpoint(dir.path(), &cfg, &tensors, true);
    let imported = import_dense_with_history_checkpoint(
        dir.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        None,
        DenseHistoryOptions {
            attention_mask_input: Some("valid_keys"),
            ..Default::default()
        },
    )?;
    let graph = &imported.graph;
    let masks = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "KVAttention")
        .map(|n| n.inputs()[2].unwrap())
        .collect::<Vec<_>>();
    assert_eq!(masks.len(), LAYERS);
    assert!(masks.iter().all(|&id| id == masks[0]));
    assert_eq!(
        &graph.value(masks[0]).tensor_shape().unwrap()[1..3],
        &[1.into(), 1.into()]
    );
    run_left_padded(imported, &model)
}

fn run_left_padded(
    imported: onnx_transformers_importer::ImportedDenseHistory,
    model: &oracle::Fixture,
) -> anyhow::Result<()> {
    let owner = KvOwner::dense(16.try_into()?);
    let mut session = InvocationSession::new(
        imported.graph,
        imported.weights,
        ExecutionProviderOrder::new(cpu_allocator()),
        &[("past.0", owner.clone()), ("past.1", owner)],
    )?;
    let mut past = empty_history(&session, model, 1)?;
    // Ignore the first two physical keys. Logical positions of the other
    // tokens agree with a separate replay that never sees the padding.
    for (start, end) in [(0, 4), (4, 5)] {
        let ids = Tensor::from_i64(&[1, end - start], &[6, 5, 1, 3, 2][start..end])?;
        let positions = Tensor::from_i64(&[1, end - start], &[0, 0, 0, 1, 2][start..end])?;
        let mask = Tensor::from_i64(&[1, end], &[0, 0, 1, 1, 1][..end])?;
        let out = session.invoke(
            &[
                ("input_ids", &ids),
                ("position_ids", &positions),
                ("valid_keys", &mask),
            ],
            &[("past.0", &past[0]), ("past.1", &past[1])],
        )?;
        let reference = model.reference_positions(
            &[1, 3, 2][..end - 2],
            &[0, 1, 2][..end - 2],
            1.,
            DataType::Float32.to_onnx(),
        );
        let first = start.max(2);
        near(
            &out.tensor("logits")?.to_vec_f32()[(first - start) * model.vocab..],
            &reference["logits"][(first - 2) * model.vocab..],
            "unpadded logits",
        );
        past = [
            out.state("present.0")?.clone(),
            out.state("present.1")?.clone(),
        ];
        assert!(past.iter().all(|v| v.history().unwrap().length == end));
    }
    Ok(())
}

fn replay(
    mut fixture: oracle::Fixture,
    mut cfg: Value,
    dtype: &'static str,
    name: &str,
) -> anyhow::Result<()> {
    if dtype != "F32" {
        round_weights(&mut fixture, dtype);
    }
    let dir = tempfile::tempdir()?;
    let tensors = hf_tensors(&fixture, !fixture.rotary_split_half, dtype);
    cfg["torch_dtype"] = json!(name);
    let windows = write_checkpoint(dir.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let capacity = NonZeroUsize::new(16).unwrap();
    let imported = import_dense_with_history_checkpoint(
        dir.path(),
        admission.clone(),
        ImportOptions {
            context_limit: Some(capacity),
            ..Default::default()
        },
        None,
        DenseHistoryOptions {
            output_hidden_state: true,
            ..Default::default()
        },
    )?;
    assert_eq!(imported.max_sequence_length, capacity.get());
    assert_windows(&imported.weights, &tensors, &windows, &admission, 2, false);
    run_history(imported, &fixture, !fixture.rotary_split_half)
}

pub(super) fn check_key_bias(
    directory: &std::path::Path,
    options: ImportOptions,
    fixture: &oracle::Fixture,
) -> anyhow::Result<()> {
    let padded = import_dense_with_history_checkpoint(
        directory,
        Arc::new(Admission::default()),
        options,
        None,
        DenseHistoryOptions {
            attention_mask_input: Some("valid_keys"),
            ..Default::default()
        },
    )?;
    run_left_padded(padded, fixture)?;
    let imported = import_dense_with_history_checkpoint(
        directory,
        Arc::new(Admission::default()),
        options,
        None,
        DenseHistoryOptions {
            output_hidden_state: true,
            ..Default::default()
        },
    )?;
    let graph = &imported.graph;
    for reader in graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "KVAttention")
    {
        let mask = graph.value(reader.inputs()[2].unwrap());
        let shape = mask.tensor_shape().unwrap();
        assert_eq!(
            &shape[..3],
            &[
                1.into(),
                fixture.append_linear_bias.as_ref().unwrap().len().into(),
                1.into()
            ]
        );
        assert_eq!(reader.outputs().len(), 1);
    }
    run_history(imported, fixture, false)
}

fn run_history(
    imported: onnx_transformers_importer::ImportedDenseHistory,
    fixture: &oracle::Fixture,
    hf_basis: bool,
) -> anyhow::Result<()> {
    let capacity = NonZeroUsize::new(imported.max_sequence_length).unwrap();
    for op in ["KVAppend", "KVAttention"] {
        assert_eq!(
            imported
                .graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.domain() == nxrt_ir::state::DOMAIN && n.op_type == op)
                .count(),
            LAYERS
        );
    }
    assert!(
        imported
            .graph
            .inputs()
            .iter()
            .all(|&id| imported.graph.value(id).name.as_deref() != Some("attention_mask"))
    );
    let mut session = InvocationSession::new(
        imported.graph,
        imported.weights,
        ExecutionProviderOrder::new(cpu_allocator()),
        &[
            ("past.0", KvOwner::dense(capacity)),
            ("past.1", KvOwner::dense(capacity)),
        ],
    )?;
    let empty = empty_history(&session, fixture, 1)?;
    let mut run = |past: &[StateValue; 2], ids: &[i64]| -> anyhow::Result<[StateValue; 2]> {
        let start = past[0].history()?.length;
        let end = ids.len();
        let n = end - start;
        let positions = [0, 2, 5, 8, 11];
        let input = Tensor::from_i64(&[1, n], &ids[start..])?;
        let pos = Tensor::from_i64(&[1, n], &positions[start..end])?;
        let out = session.invoke(
            &[("input_ids", &input), ("position_ids", &pos)],
            &[("past.0", &past[0]), ("past.1", &past[1])],
        )?;
        let expected = fixture.reference_positions(
            &ids.iter().map(|&x| x as usize).collect::<Vec<_>>(),
            &positions[..end],
            1.,
            DataType::Float32.to_onnx(),
        );
        for (name, width) in [
            ("logits", fixture.vocab),
            ("last_hidden_state", fixture.hidden),
        ] {
            near(
                &out.tensor(name)?.to_vec_f32(),
                &expected[name][start * width..],
                name,
            );
        }
        let next = [
            out.state("present.0")?.clone(),
            out.state("present.1")?.clone(),
        ];
        for (i, state) in next.iter().enumerate() {
            assert_eq!(state.history()?.length, end);
            let [k, v] = state.export()?;
            let mut keys = k.to_vec_f32();
            if hf_basis {
                adjacent_keys(&mut keys);
            }
            near(&keys, &expected[&format!("present.{i}.key")], "key");
            near(
                &v.to_vec_f32(),
                &expected[&format!("present.{i}.value")],
                "value",
            );
        }
        Ok(next)
    };
    let prefix = run(&empty, &[1, 3])?;
    let branch = run(&prefix, &[1, 3, 2, 5])?;
    run(&prefix, &[1, 3, 6])?;
    run(&branch, &[1, 3, 2, 5, 4])?;
    Ok(())
}

fn empty_history(
    session: &InvocationSession,
    fixture: &oracle::Fixture,
    batch: usize,
) -> anyhow::Result<[StateValue; 2]> {
    let history = |i: usize| KvHistory {
        batch,
        heads: fixture.kv_heads,
        length: 0,
        key_width: fixture.head_dims[i],
        value_width: fixture.head_dims[i],
    };
    Ok([
        session.empty_with("past.0", history(0))?,
        session.empty_with("past.1", history(1))?,
    ])
}

#[test]
fn selected_logits_preserve_every_append_across_segment_sizes() -> anyhow::Result<()> {
    let model = fixture();
    let dir = tempfile::tempdir()?;
    let tensors = hf_tensors(&model, !model.rotary_split_half, "F32");
    write_checkpoint(dir.path(), &config(), &tensors, true);

    for (rows, per_lane) in [
        (LogitsRows::Shared("rows"), false),
        (LogitsRows::PerLane("rows"), true),
    ] {
        let imported = import_dense_with_history_checkpoint(
            dir.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            None,
            DenseHistoryOptions {
                logits_rows: rows,
                output_hidden_state: per_lane,
                ..Default::default()
            },
        )?;
        let graph = &imported.graph;
        quality::assert_clean(graph);
        let gather = if per_lane { "GatherND" } else { "Gather" };
        // A gather after the projection would produce identical logits but
        // still project the full segment. Check the width at the selection.
        assert!(graph.nodes().values().any(|n| {
            if n.op_type != gather {
                return false;
            }
            let mut indices = graph.value(n.inputs()[1].unwrap());
            if per_lane {
                let tuples = graph.node(indices.producer().unwrap());
                assert_eq!(tuples.op_type, "Unsqueeze");
                indices = graph.value(tuples.inputs()[0].unwrap());
            }
            indices.name.as_deref() == Some("rows")
                && graph
                    .value(n.inputs()[0].unwrap())
                    .tensor_shape()
                    .is_some_and(|s| s.len() == 3 && s[2] == model.hidden.into())
        }));
        assert_eq!(
            graph
                .outputs()
                .iter()
                .any(|&id| graph.value(id).name.as_deref() == Some("last_hidden_state")),
            per_lane
        );
        let owner = KvOwner::dense(16.try_into()?);
        let mut session = InvocationSession::new(
            imported.graph,
            imported.weights,
            ExecutionProviderOrder::new(cpu_allocator()),
            &[("past.0", owner.clone()), ("past.1", owner)],
        )?;
        let mut past = empty_history(&session, &model, 2)?;
        let tokens = [
            [1, 3, 2, 5, 4, 6, 1, 3, 2, 4],
            [4, 2, 6, 1, 5, 1, 2, 4, 3, 1],
        ];
        let positions = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        // Prompt, one token, verification, an append with no logits, next token.
        for (start, end, left, right) in [
            (0, 3, &[2][..], &[1][..]),
            (3, 4, &[0], &[0]),
            (4, 7, &[2, 0, 2], &[1, 1, 0]),
            (7, 9, &[], &[]),
            (9, 10, &[0], &[0]),
        ] {
            let n = end - start;
            let ids = Tensor::from_i64(
                &[2, n],
                &[&tokens[0][start..end], &tokens[1][start..end]].concat(),
            )?;
            let pos = Tensor::from_i64(&[2, n], &positions[start..end].repeat(2))?;
            let mut invoke = |indices: &Tensor| -> anyhow::Result<_> {
                Ok(session.invoke(
                    &[
                        ("input_ids", &ids),
                        ("position_ids", &pos),
                        ("rows", indices),
                    ],
                    &[("past.0", &past[0]), ("past.1", &past[1])],
                )?)
            };
            if start == 4 {
                if per_lane {
                    let wrong_batch = Tensor::from_i64(&[1, 1], &[0])?;
                    assert!(invoke(&wrong_batch).is_err());
                }
                // In bounds for the full prefix, out of bounds for this segment.
                let bad = if per_lane {
                    Tensor::from_i64(&[2, 1], &[0, 3])?
                } else {
                    Tensor::from_i64(&[1], &[3])?
                };
                assert!(invoke(&bad).is_err());
                assert!(past.iter().all(|v| v.history().unwrap().length == start));
            }
            let count = left.len();
            let indices = if per_lane {
                Tensor::from_i64(&[2, count], &[left, right].concat())?
            } else {
                Tensor::from_i64(&[count], left)?
            };
            let out = invoke(&indices)?;
            let logits = out.tensor("logits")?;
            assert_eq!(logits.shape, [2, count, model.vocab]);
            let logits = logits.to_vec_f32();
            past = [
                out.state("present.0")?.clone(),
                out.state("present.1")?.clone(),
            ];
            for (lane, sequence) in tokens.iter().enumerate() {
                let expected = model.reference_positions(
                    &sequence[..end]
                        .iter()
                        .map(|&t| t as usize)
                        .collect::<Vec<_>>(),
                    &positions[..end],
                    1.,
                    DataType::Float32.to_onnx(),
                );
                let selected = if per_lane && lane == 1 { right } else { left };
                for (j, &row) in selected.iter().enumerate() {
                    let offset = (lane * count + j) * model.vocab;
                    let base = (start + row as usize) * model.vocab;
                    near(
                        &logits[offset..offset + model.vocab],
                        &expected["logits"][base..base + model.vocab],
                        "selected logits",
                    );
                }
                if per_lane {
                    let width = n * model.hidden;
                    near(
                        &out.tensor("last_hidden_state")?.to_vec_f32()
                            [lane * width..(lane + 1) * width],
                        &expected["last_hidden_state"][start * model.hidden..],
                        "full segment",
                    );
                }
                check_lane_history(&model, &past, lane, end, &expected)?;
            }
        }
    }
    Ok(())
}

fn check_lane_history(
    model: &oracle::Fixture,
    past: &[StateValue],
    lane: usize,
    end: usize,
    expected: &BTreeMap<String, Vec<f32>>,
) -> anyhow::Result<()> {
    for (i, state) in past.iter().enumerate() {
        assert_eq!(state.history()?.length, end);
        for (field, tensor) in ["key", "value"].into_iter().zip(state.export()?) {
            let reference = &expected[&format!("present.{i}.{field}")];
            let width = reference.len();
            let mut values = tensor.to_vec_f32()[lane * width..(lane + 1) * width].to_vec();
            if field == "key" && !model.rotary_split_half {
                adjacent_keys(&mut values);
            }
            near(&values, reference, field);
        }
    }
    Ok(())
}

fn decoder_workflow() -> Value {
    let input = |name: &str, shape: Value| {
        json!({
            "contract":{"dtype":"int64","shape":shape},
            "role":{"kind":"opaque"},
            "source":{"kind":"application","name":name}
        })
    };
    let slots = (0..LAYERS).map(|i| (format!("kv{i}"),json!({
        "value_type":{"domain":"pkg.nxrt.state","name":"KVCache"},
        "initializer":"required",
        "bindings":{"decoder":{"input":format!("past.{i}"),"successor":format!("present.{i}")}}
    }))).collect::<serde_json::Map<_,_>>();
    json!({"schema_version":"v2","pipeline":{"workflow":{
        "inputs":{
            "ids":input("ids",json!(["batch","tokens"])),
            "positions":input("positions",json!(["batch","tokens"])),
            "rows":input("rows",json!(["batch","logits_rows"]))
        },
        "outputs":{"scores":{"contract":{"dtype":"float32","shape":["batch","logits_rows","vocab"]},"role":"tensor","stage":"pre_adapter"}},
        "components":{"decoder":{"implementation":{"kind":"onnx","artifact":"decoder.onnx"}}},
        "slot_groups":{"history":{"binding":{"slots":slots}}},
        "steps":[
            {"kind":"invoke","component":"decoder","inputs":{"input_ids":"ids","position_ids":"positions","rows":"rows"},"outputs":{"logits":"selected"}},
            {"kind":"emit","value":"selected","output":"scores","mode":"replace"}
        ]
    }}})
}

#[test]
fn moved_decoder_package_matches_explicit_segments() -> anyhow::Result<()> {
    use nxrt_engine::{
        ProcessorAllocationScope,
        managed::{ManagedLoadOptions, ManagedWorkflow},
    };
    use nxrt_model_io::{Value as Feed, WeightExport, write_model_package};
    use nxrt_session::HostTensorAllocator;
    let model = fixture();
    let source = tempfile::tempdir()?;
    let target = tempfile::tempdir()?;
    let archive = target.path().join("decoder.nxrtpackage");
    let tensors = hf_tensors(&model, !model.rotary_split_half, "F32");
    write_checkpoint(source.path(), &config(), &tensors, true);
    let imported = import_dense_with_history_checkpoint(
        source.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        None,
        DenseHistoryOptions {
            logits_rows: LogitsRows::PerLane("rows"),
            ..Default::default()
        },
    )?;
    quality::assert_clean(&imported.graph);
    let mut export = nxrt_loader::Model::new(&imported.graph).with_weights(&imported.weights);
    export.metadata.metadata_props.push((
        "nxrt.inference_metadata".into(),
        decoder_workflow().to_string(),
    ));
    write_model_package(&archive, &export, WeightExport::External)?;
    let bytes = fs::read(&archive)?;
    let preview = nxrt_model_io::PackagePreview::from_tail(&bytes, bytes.len() as u64)?;
    assert_eq!(preview.entries, 4); // one graph, one workflow, two shards
    use nxrt_loader::PackageMembers;
    let members = nxrt_loader::archive::Members::open(&archive)?;
    assert!(members.contains("decoder.onnx")?);
    assert!(members.contains("inference_metadata.json")?);
    let mut originals = [
        fs::read(source.path().join(SHARD_A))?,
        fs::read(source.path().join(SHARD_B))?,
    ];
    let mut copies = [
        members.read(Path::new("weights-0.bin"), bytes.len() as u64)?,
        members.read(Path::new("weights-1.bin"), bytes.len() as u64)?,
    ];
    originals.sort();
    copies.sort();
    assert_eq!(copies, originals);
    let owner = KvOwner::dense(16.try_into()?);
    let mut raw = InvocationSession::new(
        imported.graph,
        imported.weights,
        ExecutionProviderOrder::new(cpu_allocator()),
        &[("past.0", owner.clone()), ("past.1", owner)],
    )?;
    let mut runs = vec![];
    for batch in [1, 2] {
        let mut past = empty_history(&raw, &model, batch)?;
        let mut turns = vec![];
        for (ids, rows) in [
            (&[1, 3, 2][..], &[2][..]),
            (&[4], &[0]),
            (&[5, 6], &[]),
            (&[2, 1, 3], &[2, 0]),
            (&[1], &[0]),
        ] {
            let start = past[0].history()?.length as i64;
            let positions = (start..start + ids.len() as i64).collect::<Vec<_>>();
            let mut lane_rows = rows.repeat(batch);
            let mut tokens = ids.repeat(batch);
            if batch == 2 {
                tokens[ids.len()..].reverse();
                lane_rows[rows.len()..].reverse();
            }
            let positions = positions.repeat(batch);
            let t = |x: &[i64]| Tensor::from_i64(&[batch, x.len() / batch], x);
            let expected = raw.invoke(
                &[
                    ("input_ids", &t(&tokens)?),
                    ("position_ids", &t(&positions)?),
                    ("rows", &t(&lane_rows)?),
                ],
                &[("past.0", &past[0]), ("past.1", &past[1])],
            )?;
            for (i, slot) in past.iter_mut().enumerate() {
                *slot = expected.state(&format!("present.{i}"))?.clone();
            }
            turns.push((tokens, positions, lane_rows, expected));
        }
        runs.push((batch, turns));
    }
    drop(raw);
    source.close()?;
    let options = ManagedLoadOptions {
        resources: ExecutionProviderOrder::new(cpu_allocator()).into(),
        scope: ProcessorAllocationScope::standalone(4 * 1024 * 1024),
        allocator: HostTensorAllocator::standalone(),
        owners: Default::default(),
        capacity: 16.try_into()?,
        limits: Default::default(),
        mapping_admission: Some(Arc::new(Admission::default())),
    };
    let mut program = ManagedWorkflow::open_package(&archive, None, options)?;
    assert!(program.start(&[]).is_err());
    for (batch, turns) in runs {
        let mut state = program.start(&[
            ("kv0", program.empty_kv("kv0", batch.try_into()?)?),
            ("kv1", program.empty_kv("kv1", batch.try_into()?)?),
        ])?;
        for (turn, (tokens, positions, rows, expected)) in turns.into_iter().enumerate() {
            let feed =
                |x: &[i64]| Feed::from_slice_i64(x, &[batch as i64, (x.len() / batch) as i64]);
            let inputs = |selected: &[i64]| -> anyhow::Result<nxrt_engine::PipelineTensors> {
                Ok([
                    ("ids".into(), feed(&tokens)?),
                    ("positions".into(), feed(&positions)?),
                    ("rows".into(), feed(selected)?),
                ]
                .into())
            };
            if turn == 3 {
                assert!(
                    program
                        .run_tensors(&mut state, inputs(&vec![3; batch])?)
                        .is_err()
                );
                assert_eq!(state.turn(), 3);
            }
            let actual = program.run_tensors(&mut state, inputs(&rows)?)?;
            let scores = expected.tensor("logits")?;
            assert_eq!(
                actual["scores"].shape(),
                scores.shape.iter().map(|&x| x as i64).collect::<Vec<_>>()
            );
            near(
                &actual["scores"].to_vec_f32()?,
                &scores.to_vec_f32(),
                "packaged logits",
            );
            for i in 0..LAYERS {
                let slot = expected.state(&format!("present.{i}"))?;
                for (a, b) in state
                    .export_kv(&format!("kv{i}"))?
                    .iter()
                    .zip(slot.export()?)
                {
                    assert_eq!(a.shape, b.shape);
                    near(&a.to_vec_f32(), &b.to_vec_f32(), "packaged history");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn split_decoders_share_slots_across_rejected_suffixes() -> anyhow::Result<()> {
    use nxrt_model_io::{WeightExport, write_external_graph};
    use nxrt_session::state::{SlotBinding, StateSlots};
    let model = fixture();
    let dir = tempfile::tempdir()?;
    let tensors = hf_tensors(&model, !model.rotary_split_half, "F32");
    write_checkpoint(dir.path(), &config(), &tensors, true);
    let owner = KvOwner::dense(16.try_into()?);
    let load = |name: &str, rows: LogitsRows<'_>| -> anyhow::Result<InvocationSession> {
        let mut imported = import_dense_with_history_checkpoint(
            dir.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            None,
            DenseHistoryOptions {
                logits_rows: rows,
                ..Default::default()
            },
        )?;
        let graph = &mut imported.graph;
        for id in graph
            .inputs()
            .iter()
            .chain(graph.outputs())
            .copied()
            .collect::<Vec<_>>()
        {
            let port = graph.value(id).name.as_deref().unwrap();
            if port.starts_with("past.") || port.starts_with("present.") {
                let external = format!("{name}_{port}");
                graph.value_mut(id).set_name(Some(external));
            }
        }
        quality::assert_clean(graph);
        let path = dir.path().join(format!("{name}.onnx"));
        write_external_graph(
            &path,
            &nxrt_loader::Model::new(graph).with_weights(&imported.weights),
            WeightExport::External,
        )?;
        let (graph, weights) = nxrt_loader::load_model_with_weights(&path, &Default::default())?;
        Ok(InvocationSession::new(
            graph,
            weights,
            ExecutionProviderOrder::new(cpu_allocator()),
            &[
                (&format!("{name}_past.0"), owner.clone()),
                (&format!("{name}_past.1"), owner.clone()),
            ],
        )?)
    };
    let prompt = load("prompt", LogitsRows::Shared("tail"))?;
    let step = load("step", LogitsRows::All)?;
    let empty = |i: usize| -> anyhow::Result<StateValue> {
        Ok(prompt.empty_with(
            &format!("prompt_past.{i}"),
            KvHistory {
                batch: 1,
                heads: model.kv_heads,
                length: 0,
                key_width: model.head_dims[i],
                value_width: model.head_dims[i],
            },
        )?)
    };
    let head = StateSlots::start(&[("a", empty(0)?), ("b", empty(1)?)])?;
    let bind = |session: InvocationSession, name: &str| -> anyhow::Result<_> {
        Ok(session.bind_slots(&[
            SlotBinding {
                slot: "a",
                input: &format!("{name}_past.0"),
                successor: Some(&format!("{name}_present.0")),
            },
            SlotBinding {
                slot: "b",
                input: &format!("{name}_past.1"),
                successor: Some(&format!("{name}_present.1")),
            },
        ])?)
    };
    let mut prompt = bind(prompt, "prompt")?;
    let mut step = bind(step, "step")?;
    let t = |x: &[i64]| Tensor::from_i64(&[1, x.len()], x);
    let first = prompt.run(
        head.reserve(&head.version()?)?,
        &[
            ("input_ids", &t(&[1])?),
            ("position_ids", &t(&[0])?),
            ("tail", &Tensor::from_i64(&[1], &[0])?),
        ],
    )?;
    let positions = [0, 1, 2, 3, 4, 5, 6];
    let reference = |ids: &[usize]| {
        model.reference_positions(
            ids,
            &positions[..ids.len()],
            1.,
            DataType::Float32.to_onnx(),
        )
    };
    near(
        &first.outputs["logits"].as_tensor().unwrap().to_vec_f32(),
        &reference(&[1])["logits"],
        "prompt",
    );
    let check_history = |slots: &StateSlots, ids: &[usize]| -> anyhow::Result<()> {
        let expected = reference(ids);
        for (i, slot) in ["a", "b"].iter().enumerate() {
            let [k, v] = slots.get(slot)?.export()?;
            let mut keys = k.to_vec_f32();
            if !model.rotary_split_half {
                adjacent_keys(&mut keys);
            }
            near(&keys, &expected[&format!("present.{i}.key")], "split key");
            near(
                &v.to_vec_f32(),
                &expected[&format!("present.{i}.value")],
                "split value",
            );
        }
        Ok(())
    };
    // Exercise both sides of a four-row bucket. The fifth row uses a
    // legal dynamic shape. Never promote trailing padding or rejected rows.
    for (physical, valid, accepted) in [
        (4, 0, 0),
        (4, 3, 0),
        (4, 3, 1),
        (4, 3, 2),
        (4, 3, 3),
        (4, 4, 4),
        (5, 5, 5),
    ] {
        let branch = first.state.fork();
        let base = branch.version()?;
        let candidate = step
            .stage_append_chunk(
                branch.reserve(&base)?,
                &[
                    ("input_ids", &t(&[3, 2, 5, 6, 2][..physical])?),
                    ("position_ids", &t(&positions[1..=physical])?),
                ],
            )?
            .limit_valid_rows(valid)?;
        let proposal = &[1, 3, 2, 5, 6, 2][..=physical];
        near(
            &candidate.inspect()?["logits"]
                .as_tensor()
                .unwrap()
                .to_vec_f32(),
            &reference(proposal)["logits"][model.vocab..],
            "verification",
        );
        if let Some(count) = NonZeroUsize::new(accepted) {
            candidate.publish(count)?;
        } else {
            drop(candidate);
            assert_eq!(branch.version()?, base);
        }
        let cut = branch.pin()?;
        check_history(cut.get(), &proposal[..=accepted])?;
        let next = prompt.run(
            branch.reserve(&branch.version()?)?,
            &[
                ("input_ids", &t(&[4])?),
                ("position_ids", &t(&[positions[accepted + 1]])?),
                ("tail", &Tensor::from_i64(&[1], &[0])?),
            ],
        )?;
        let mut committed = proposal[..accepted + 1].to_vec();
        committed.push(4);
        let expected = reference(&committed);
        near(
            &next.outputs["logits"].as_tensor().unwrap().to_vec_f32(),
            &expected["logits"][(accepted + 1) * model.vocab..],
            "after rejection",
        );
        check_history(next.state.get(), &committed)?;
    }
    Ok(())
}

#[test]
fn one_source_routes_mixed_segments_by_shape_and_preserves_history() -> anyhow::Result<()> {
    use nxrt_session::{SessionResources, SharedWeightGroup, apply_dimension_overrides};
    let model = fixture();
    let dir = tempfile::tempdir()?;
    write_checkpoint(
        dir.path(),
        &config(),
        &hf_tensors(&model, !model.rotary_split_half, "F32"),
        true,
    );
    let imported = import_dense_with_history_checkpoint(
        dir.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        None,
        DenseHistoryOptions {
            logits_rows: LogitsRows::PerLane("rows"),
            ..Default::default()
        },
    )?;
    quality::assert_clean(&imported.graph);
    let owner = KvOwner::dense(16.try_into()?);
    let group = SharedWeightGroup::new("one-source");
    let resources = SessionResources::from(ExecutionProviderOrder::new(cpu_allocator()))
        .weight_sharing_group(&group);
    let prepare = |bindings: &[(String, usize, usize)]| -> anyhow::Result<InvocationSession> {
        let mut graph = imported.graph.clone();
        apply_dimension_overrides(&mut graph, bindings)?;
        Ok(InvocationSession::new(
            graph,
            imported.weights.clone(),
            resources.clone(),
            &[("past.0", owner.clone()), ("past.1", owner.clone())],
        )?)
    };
    let fixed = |batch, width| {
        prepare(&[
            ("input_ids".into(), 0, batch),
            ("input_ids".into(), 1, width),
            ("rows".into(), 1, 1),
        ])
    };
    assert!(prepare(&[("input_ids".into(), 1, 1), ("position_ids".into(), 1, 4)]).is_err());
    let mut plans = [fixed(2, 4)?, fixed(2, 1)?, fixed(1, 1)?, prepare(&[])?];
    assert!(group.stats().deduplicated_hits > 0);
    let dynamic = &plans[3];
    for invalid in ["rows", "past.0", "input_ids", "unknown"] {
        let shapes: [(&str, &[usize]); 3] = [
            ("input_ids", &[2, 4]),
            ("position_ids", &[2, 4]),
            (invalid, &[1, 1]),
        ];
        assert!(dynamic.check_tensor_shapes(&shapes).is_err());
    }
    assert!(
        dynamic
            .check_tensor_shapes(&[("input_ids", &[2, 4]), ("position_ids", &[2, 4])])
            .is_err()
    );
    assert!(
        dynamic
            .check_tensor_shapes(&[
                ("input_ids", &[2, 4]),
                ("position_ids", &[2, 4]),
                ("rows", &[2])
            ])
            .is_err()
    );
    let requests: [(&[i64], &[i64]); 4] = [
        (&[1, 3, 2, 5], &[3]),
        (&[2, 4, 1], &[2, 0]),
        (&[5, 3, 1, 6], &[1]),
        (&[4], &[0]),
    ];
    // Group only equal work and output counts. The caller owns this choice.
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (tokens, rows) in requests {
        groups
            .entry((tokens.len(), rows.len()))
            .or_default()
            .push((tokens, rows));
    }
    for ((width, count), lanes) in groups {
        let batch = lanes.len();
        let mut past = empty_history(&plans[3], &model, batch)?;
        let mut baseline = past.clone();
        for follow in [false, true] {
            let (s, l) = if follow { (1, 1) } else { (width, count) };
            let shapes: [(&str, &[usize]); 3] = [
                ("input_ids", &[batch, s]),
                ("position_ids", &[batch, s]),
                ("rows", &[batch, l]),
            ];
            let selected = plans
                .iter()
                .position(|plan| plan.check_tensor_shapes(&shapes).is_ok())
                .unwrap();
            assert_eq!(
                selected,
                match (batch, s, l) {
                    (2, 4, 1) => 0,
                    (2, 1, 1) => 1,
                    (1, 1, 1) => 2,
                    _ => 3,
                }
            );
            let mut ids = Vec::new();
            let mut rows = Vec::new();
            for &(tokens, indices) in &lanes {
                ids.extend_from_slice(if follow { &[6] } else { tokens });
                rows.extend_from_slice(if follow { &[0] } else { indices });
            }
            let start = if follow { width } else { 0 };
            let positions = (start as i64..(start + s) as i64)
                .collect::<Vec<_>>()
                .repeat(batch);
            let feeds = [
                ("input_ids", &Tensor::from_i64(&[batch, s], &ids)?),
                ("position_ids", &Tensor::from_i64(&[batch, s], &positions)?),
                ("rows", &Tensor::from_i64(&[batch, l], &rows)?),
            ];
            let invoke =
                |session: &mut InvocationSession, state: &[StateValue; 2]| -> anyhow::Result<_> {
                    Ok(session.invoke(&feeds, &[("past.0", &state[0]), ("past.1", &state[1])])?)
                };
            if follow && batch == 2 {
                assert!(invoke(&mut plans[0], &past).is_err());
            }
            let actual = invoke(&mut plans[selected], &past)?;
            let expected = invoke(&mut plans[3], &baseline)?;
            let logits = actual.tensor("logits")?;
            assert_eq!(logits.shape, [batch, l, model.vocab]);
            let logits = logits.to_vec_f32();
            near(
                &logits,
                &expected.tensor("logits")?.to_vec_f32(),
                "dynamic logits",
            );
            for (i, (a, b)) in past.iter_mut().zip(&mut baseline).enumerate() {
                *a = actual.state(&format!("present.{i}"))?.clone();
                *b = expected.state(&format!("present.{i}"))?.clone();
                assert_eq!(a.history()?.length, start + s);
                for (x, y) in a.export()?.iter().zip(b.export()?) {
                    assert_eq!(x.shape, y.shape);
                    near(&x.to_vec_f32(), &y.to_vec_f32(), "dynamic KV");
                }
            }
            for (lane, &(tokens, indices)) in lanes.iter().enumerate() {
                let mut prefix = tokens.iter().map(|&i| i as usize).collect::<Vec<_>>();
                if follow {
                    prefix.push(6);
                }
                let oracle = model.reference_positions(
                    &prefix,
                    &(0..prefix.len() as i64).collect::<Vec<_>>(),
                    1.,
                    DataType::Float32.to_onnx(),
                );
                check_lane_history(&model, &past, lane, prefix.len(), &oracle)?;
                for (j, &row) in (if follow { &[0][..] } else { indices }).iter().enumerate() {
                    let offset = (lane * l + j) * model.vocab;
                    let base = (start + row as usize) * model.vocab;
                    near(
                        &logits[offset..offset + model.vocab],
                        &oracle["logits"][base..base + model.vocab],
                        "independent logits",
                    );
                }
            }
        }
    }
    drop(plans);
    assert_eq!(group.stats().active_sessions, 0);
    Ok(())
}
