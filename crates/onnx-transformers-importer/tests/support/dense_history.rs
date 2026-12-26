use super::*;
use nxrt_ir::state::KvHistory;
use nxrt_session::{
    ExecutionProviderOrder, cpu_allocator,
    state::{InvocationSession, KvOwner, StateValue},
};
use onnx_transformers_importer::import_dense_with_history_checkpoint;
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
    let imported = import_dense_with_history_checkpoint(
        directory,
        Arc::new(Admission::default()),
        options,
        None,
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
    let history = |i: usize| KvHistory {
        batch: 1,
        heads: fixture.kv_heads,
        length: 0,
        key_width: fixture.head_dims[i],
        value_width: fixture.head_dims[i],
    };
    let empty = [
        session.empty_with("past.0", history(0))?,
        session.empty_with("past.1", history(1))?,
    ];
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
