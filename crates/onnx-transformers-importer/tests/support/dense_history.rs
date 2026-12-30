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
                for (i, state) in past.iter().enumerate() {
                    assert_eq!(state.history()?.length, end);
                    for (field, tensor) in ["key", "value"].into_iter().zip(state.export()?) {
                        let reference = &expected[&format!("present.{i}.{field}")];
                        let width = reference.len();
                        let mut values =
                            tensor.to_vec_f32()[lane * width..(lane + 1) * width].to_vec();
                        if field == "key" && !model.rotary_split_half {
                            adjacent_keys(&mut values);
                        }
                        near(&values, reference, field);
                    }
                }
            }
        }
    }
    Ok(())
}
