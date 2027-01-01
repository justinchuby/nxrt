use super::*;
use crate::application::InspectedModel;
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn greedy_rows_match_materialized_selection_and_reject_nonfinite_scores() -> Result<()> {
    for dtype in [DataType::Float16, DataType::Float32] {
        let values = [-4., -1., -1., 0., -0., -1., 10., 0., f32::NAN];
        let bytes = match dtype {
            DataType::Float16 => values
                .into_iter()
                .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                .collect::<Vec<_>>(),
            _ => values.into_iter().flat_map(f32::to_le_bytes).collect(),
        };
        let logits = Tensor::from_raw(dtype, vec![1, 3, 3], &bytes)?;
        for (index, expected) in [(0, 1), (1, 0)] {
            let scores = score_row(&logits, index)?.collect::<Vec<_>>();
            assert_eq!(winner(&logits, index)?, expected);
            assert_eq!(crate::speculative::argmax(&scores), Some(expected));
        }
        assert!(
            winner(&logits, 2)
                .unwrap_err()
                .to_string()
                .contains("finite")
        );
        assert!(winner(&logits, 3).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "explicit CPU row reduction measurement"]
fn measure_speculative_row_reduction() -> Result<()> {
    use std::hint::black_box;
    use std::time::Instant;
    let width = 128 * 1024;
    let data = (0..width).map(|i| (i % 4093) as f32).collect::<Vec<_>>();
    let tensor = Tensor::from_f32(&[1, 1, width], &data)?;
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..36 {
        for index in [round % 2, 1 - round % 2] {
            let row = black_box(&tensor);
            let start = Instant::now();
            let best = if index == 0 {
                let scores = row
                    .try_as_host_bytes()?
                    .chunks_exact(4)
                    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                    .collect::<Vec<_>>();
                ensure!(
                    scores.iter().all(|n| n.is_finite()),
                    "expected finite scores"
                );
                crate::speculative::argmax(&scores).unwrap()
            } else {
                winner(row, 0)?
            };
            let elapsed = start.elapsed();
            assert_eq!(best, 4092);
            if round >= 5 {
                samples[index].push(elapsed);
            }
        }
    }
    for (name, mut times) in ["materialized", "borrowed"].into_iter().zip(samples) {
        times.sort();
        eprintln!(
            "{name} CPU FP32 width={width} n={} median={:?}",
            times.len(),
            times[times.len() / 2]
        );
    }
    Ok(())
}

const BUDGET: Budget = Budget {
    instructions: 100,
    events: 0,
    bytes: 1 << 16,
};
fn proposer(draft: [i64; 3]) -> String {
    let proposals = draft
        .repeat(10)
        .iter()
        .map(|v| format!("int64_data:{v} "))
        .collect::<String>();
    r#"ir_version:11
opset_import {version:29}
graph {
 name:"proposer"
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 initializer {name:"bank" data_type:7 dims:10 dims:3 PROPOSALS}
 initializer {name:"zero" data_type:7 int64_data:0}
 node {op_type:"Gather" input:"ids" input:"zero" output:"first" attribute {name:"axis" type:INT i:1}}
 node {op_type:"Gather" input:"bank" input:"first" output:"draft"}
 output {name:"draft" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:3}}}}}
}"#.replace("PROPOSALS",&proposals)
}
fn score_table() -> String {
    [0, 2, 3, 4, 3, 7, 0, 8, 9, 1]
        .into_iter()
        .flat_map(|winner| (0..10).map(move |i| format!("float_data:{} ", i32::from(i == winner))))
        .collect::<String>()
}
fn package(root: &Path, draft: [i64; 3]) -> Result<()> {
    fs::write(root.join("a.onnx.textproto"), proposer(draft))?;
    let scores = score_table();
    fs::write(root.join("b.onnx.textproto"),r#"ir_version:11
opset_import {version:29}
graph {
 name:"verifier"
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 input {name:"past" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"old"}}}}}
 initializer {name:"bank" data_type:1 dims:10 dims:10 SCORES}
 node {op_type:"Gather" input:"bank" input:"ids" output:"scores"}
 node {op_type:"Concat" input:"past" input:"ids" output:"present" attribute {name:"axis" type:INT i:1}}
 output {name:"scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"n"} dim {dim_value:10}}}}}
 output {name:"present" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"next"}}}}}
}"#.replace("SCORES",&scores))?;
    let ids = json!({"dtype":"int64","shape":[1,"n"]});
    let doc = json!({
        "schema_version":"v3",
        "components":{"a":{"graph":"a.onnx.textproto"},"b":{"graph":"b.onnx.textproto"}},
        "programs":{
          "guess":{"inputs":{"input_ids":ids},"outputs":{"draft_tokens":{"dtype":"int64","shape":[1,3]}},
            "body":[{"invoke":{"component":"a","inputs":{"ids":"input_ids"},"outputs":{"draft":"block"}}},{"emit":{"output":"draft_tokens","value":"block"}}]},
          "score":{"inputs":{"input_ids":ids,"memory":{"dtype":"int64","shape":[1,"old"]}},
            "outputs":{"logits":{"dtype":"float32","shape":[1,"n",10]},"updated":{"dtype":"int64","shape":[1,"next"]}},
            "body":[{"invoke":{"component":"b","inputs":{"ids":"input_ids","past":"memory"},"outputs":{"scores":"x","present":"y"}}},
              {"emit":{"output":"logits","value":"x"}},{"emit":{"output":"updated","value":"y"}}]}
        },
        "interfaces":{"decode":{"programs":{"propose":"guess","verify":"score"},"contract":"pkg.nxrt.speculation@1",
        "parameters":{"max_proposal_width":3,"vocabulary":{"kind":"identical"},"selection":"greedy","alignment":"next_token","draft":"draft_tokens",
        "feedback":{"cache":{"role":"verify","input":"memory","output":"updated"}}}}}
    });
    fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(&doc)?,
    )?;
    Ok(())
}
fn initial() -> Result<Values> {
    Ok([("memory".into(), Arc::new(Tensor::from_i64(&[1, 1], &[6])?))].into())
}
#[test]
fn split_roles_replay_only_the_accepted_cut() -> Result<()> {
    for (draft, accepted, correction) in [
        ([4, 5, 6], vec![], Some(8)),
        ([8, 4, 5], vec![8], Some(9)),
        ([8, 9, 1], vec![8, 9, 1], None),
    ] {
        let dir = tempfile::tempdir()?;
        package(dir.path(), draft)?;
        let inspect = || InspectedModel::inspect(dir.path(), Default::default());
        let mut decoder = inspect()?.prepare_speculation()?;
        let mut ordinary = inspect()?.prepare_tensors(Some("score"))?;
        let mut run = decoder.prime(&[7], initial()?, BUDGET, &|| false)?;
        assert!(run.round(0, &[], &|| false)?.consumed.is_empty());
        assert!(run.round(3, &[], &|| true).is_err());
        assert_eq!(run.history(), [7]);
        let result = run.round(3, &[], &|| false)?;
        assert_eq!(result.consumed, accepted);
        assert_eq!(result.correction, correction);
        let mut expected = vec![7];
        expected.extend(accepted);
        let mut compare = |run: &SpeculativeRun, ids: &[i64]| -> Result<()> {
            assert_eq!(run.history(), ids);
            let mut memory = Tensor::from_i64(&[1, 1], &[6])?;
            for &id in ids {
                let token = Tensor::from_i64(&[1, 1], &[id])?;
                let mut values = ordinary.run(
                    &[("input_ids", &token), ("memory", &memory)],
                    &["logits", "updated"],
                )?;
                memory = values.pop().unwrap();
                if memory.shape[1] == ids.len() + 1 {
                    assert_eq!(run.next_scores(), values[0].to_vec_f32());
                }
            }
            assert_eq!(run.cut.feedback["memory"].to_vec_i64(), memory.to_vec_i64());
            Ok(())
        };
        compare(&run, &expected)?;
        if let Some(id) = correction {
            assert!(run.round(1, &[], &|| false).is_err());
            assert!(run.consume_correction(&|| true).is_err());
            assert_eq!(run.pending_correction(), Some(id));
            compare(&run, &expected)?;
            run.consume_correction(&|| false)?;
            expected.push(id);
            compare(&run, &expected)?;
        }
        let mut run = decoder.prime(&[7], initial()?, BUDGET, &|| false)?;
        assert_eq!(run.round(3, &[8], &|| false)?.stop, Some(8));
        compare(&run, &[7])?;
        assert!(run.round(3, &[], &|| false).is_err());
    }
    Ok(())
}

fn half_values(t: &Tensor) -> Vec<f32> {
    t.as_bytes()
        .chunks_exact(2)
        .map(|v| half::f16::from_le_bytes([v[0], v[1]]).to_f32())
        .collect()
}
#[test]
fn hybrid_catalogue_replays_all_four_public_successors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let graphs = root.join("qwen3_5_hybrid");
    fs::create_dir(&graphs)?;
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../examples/inference_metadata/v3/20-qwen3_5-hybrid-speculative-decoding.yaml",
        ),
        root.join("inference_metadata.yaml"),
    )?;
    fs::write(
        graphs.join("draft_decoder.onnx.textproto"),
        proposer([8, 4, 5])
            .replace("\"ids\"", "\"input_ids\"")
            .replace("\"draft\"", "\"draft_tokens\""),
    )?;
    fs::write(graphs.join("target_decoder.onnx.textproto"),r#"ir_version:11
opset_import {version:29}
graph {
 name:"hybrid"
 input {name:"input_ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"proposal"}}}}}
 input {name:"past_key" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"sequence"} dim {dim_value:1}}}}}
 input {name:"past_value" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"sequence"} dim {dim_value:1}}}}}
 input {name:"linear_state" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:1} dim {dim_value:1}}}}}
 input {name:"conv_state" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:1}}}}}
 initializer {name:"bank" data_type:1 dims:10 dims:10 SCORES}
 initializer {name:"axes" data_type:7 dims:2 int64_data:1 int64_data:3}
 node {op_type:"Gather" input:"bank" input:"input_ids" output:"scores"}
 node {op_type:"Cast" input:"scores" output:"logits" attribute {name:"to" type:INT i:10}}
 node {op_type:"Cast" input:"input_ids" output:"tokens" attribute {name:"to" type:INT i:10}}
 node {op_type:"Unsqueeze" input:"tokens" input:"axes" output:"rows"}
 node {op_type:"Concat" input:"past_key" input:"rows" output:"present_key" attribute {name:"axis" type:INT i:2}}
 node {op_type:"Concat" input:"past_value" input:"rows" output:"present_value" attribute {name:"axis" type:INT i:2}}
 node {op_type:"Identity" input:"linear_state" output:"next_linear_state"}
 node {op_type:"Identity" input:"conv_state" output:"next_conv_state"}
 output {name:"logits" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"proposal"} dim {dim_value:10}}}}}
 output {name:"present_key" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"next_history"} dim {dim_value:1}}}}}
 output {name:"present_value" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"next_history"} dim {dim_value:1}}}}}
 output {name:"next_linear_state" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"next_conv_state" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:1}}}}}
}"#.replace("SCORES",&score_table()))?;
    let mut config = crate::EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert(nxrt_metadata::program::SPECULATION.into());
    assert!(
        InspectedModel::inspect(root, config.clone())?
            .prepare_speculation()
            .is_err()
    );
    let mut direct = InspectedModel::inspect(root, config)?.prepare_tensors(Some("propose"))?;
    let input = Tensor::from_i64(&[1, 1], &[7])?;
    assert_eq!(
        direct.run(&[("input_ids", &input)], &["draft_tokens"])?[0].to_vec_i64(),
        [8, 4, 5]
    );
    let mut model = InspectedModel::inspect(root, Default::default())?.prepare_speculation()?;
    let half = |n, v| {
        Tensor::from_raw(
            DataType::Float16,
            vec![1; n],
            &half::f16::from_f32(v).to_le_bytes(),
        )
        .map(Arc::new)
    };
    let feedback = [
        ("past_key".into(), half(4, 1.)?),
        ("past_value".into(), half(4, 2.)?),
        (
            "linear_state".into(),
            Arc::new(Tensor::from_f32(&[1; 4], &[3.])?),
        ),
        ("conv_state".into(), half(3, 4.)?),
    ]
    .into();
    let mut run = model.prime(&[7], feedback, BUDGET, &|| false)?;
    assert_eq!(
        run.round(3, &[], &|| false)?,
        Round {
            consumed: vec![8],
            correction: Some(9),
            stop: None
        }
    );
    assert_eq!(half_values(&run.cut.feedback["past_key"]), [1., 7., 8.]);
    assert_eq!(half_values(&run.cut.feedback["past_value"]), [2., 7., 8.]);
    assert_eq!(run.cut.feedback["linear_state"].to_vec_f32(), [3.]);
    assert_eq!(half_values(&run.cut.feedback["conv_state"]), [4.]);
    run.consume_correction(&|| false)?;
    assert_eq!(half_values(&run.cut.feedback["past_key"]), [1., 7., 8., 9.]);
    assert_eq!(crate::speculative::argmax(run.next_scores()), Some(1));
    Ok(())
}

#[test]
fn chained_roles_require_public_exports() -> Result<()> {
    use nxrt_metadata::program::{Limits, parse};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (path, role, port) in [
        (
            "../../examples/inference_metadata/v3/22-qwen3-chained-speculative-decoding.yaml",
            "propose",
            "draft_logits",
        ),
        (
            "../../examples/inference_metadata/v3/22-qwen3-chained-speculative-decoding.yaml",
            "verify",
            "hidden",
        ),
        (
            "../../examples/inference_metadata/v3/24-gemma4-e2b-assistant-speculative.yaml",
            "propose",
            "next_projected_state",
        ),
    ] {
        let checked = parse(&fs::read_to_string(root.join(path))?, Limits::default())?;
        let doc = checked.document();
        let view = &doc.interfaces["speculate"];
        let mut programs = doc.programs.clone();
        assert!(
            programs
                .get_mut(role)
                .unwrap()
                .outputs
                .remove(port)
                .is_some()
        );
        let problem = Roles::read(view, &programs).unwrap_err();
        assert!(problem.to_string().contains(port), "{problem:#}");
    }
    Ok(())
}

#[path = "chained_tests.rs"]
mod chained;

#[path = "acceptance_tests.rs"]
mod acceptance;
