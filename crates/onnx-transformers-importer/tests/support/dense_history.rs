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
        replay(dtype, name)?;
    }
    Ok(())
}

fn replay(dtype: &'static str, name: &str) -> anyhow::Result<()> {
    let mut fixture = fixture();
    if dtype != "F32" {
        round_weights(&mut fixture, dtype);
    }
    let dir = tempfile::tempdir()?;
    let tensors = hf_tensors(&fixture, true, dtype);
    let mut cfg = config();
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
    let mut session = InvocationSession::new(
        imported.graph,
        imported.weights,
        ExecutionProviderOrder::new(cpu_allocator()),
        &[
            ("past.0", KvOwner::dense(capacity)),
            ("past.1", KvOwner::dense(capacity)),
        ],
    )?;
    let history = KvHistory {
        batch: 1,
        heads: fixture.kv_heads,
        length: 0,
        key_width: HEAD,
        value_width: HEAD,
    };
    let empty = [
        session.empty_with("past.0", history)?,
        session.empty_with("past.1", history)?,
    ];
    let mut run = |past: &[StateValue; 2], ids: &[i64]| -> anyhow::Result<[StateValue; 2]> {
        let start = past[0].history()?.length;
        let end = ids.len();
        let n = end - start;
        let positions = [0, 2, 5, 8, 11];
        let input = Tensor::from_i64(&[1, n], &ids[start..])?;
        let pos = Tensor::from_i64(&[1, n], &positions[start..end])?;
        let visible = (start..end)
            .flat_map(|i| (0..end).map(move |j| u8::from(j <= i)))
            .collect::<Vec<_>>();
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, n, end], &visible)?;
        let out = session.invoke(
            &[
                ("input_ids", &input),
                ("position_ids", &pos),
                ("attention_mask", &mask),
            ],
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
            adjacent_keys(&mut keys);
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
