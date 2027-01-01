//! Synthetic graphs matching the unmodified public catalogue declarations.
use super::*;
use prost::Message;
use std::fmt::Write;

const CACHE: &str = "past_key_values";
const SHARED: [&str; 6] = [
    "full_key_0",
    "full_value_0",
    "full_key_1",
    "full_value_1",
    "sliding_key_0",
    "sliding_value_0",
];
const READS: [&str; 4] = [
    "shared_kv.full_attention.key",
    "shared_kv.full_attention.value",
    "shared_kv.sliding_attention.key",
    "shared_kv.sliding_attention.value",
];

fn graph(path: &Path, body: &str) -> Result<()> {
    let text =
        format!("ir_version:11\nopset_import {{version:29}}\ngraph {{name:\"fixture\"\n{body}\n}}");
    if path.extension().unwrap() == "onnx" {
        fs::write(
            path,
            onnx_std::textproto::from_textproto(&text)?
                .to_proto()?
                .encode_to_vec(),
        )?;
    } else {
        fs::write(path, text)?;
    }
    Ok(())
}
fn append(body: &mut String, name: &str, next: &str) -> Result<()> {
    writeln!(
        body,
        r#"
 input {{name:"{name}" type {{tensor_type {{elem_type:10 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"history"}} dim {{dim_value:1}}}}}}}}}}
 node {{op_type:"Concat" input:"{name}" input:"row" output:"{next}" attribute {{name:"axis" type:INT i:2}}}}
 output {{name:"{next}" type {{tensor_type {{elem_type:10 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"next_history"}} dim {{dim_value:1}}}}}}}}}}
"#
    )?;
    Ok(())
}
fn target(path: &Path, shared: bool) -> Result<()> {
    let mut body=r#"
 input {name:"input_ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 initializer {name:"bank" data_type:1 dims:10 dims:10 SCORES}
 initializer {name:"last" data_type:7 dims:1 int64_data:2}
 initializer {name:"axis" data_type:7 dims:1 int64_data:1}
 node {op_type:"Gather" input:"bank" input:"input_ids" output:"scores"}
 node {op_type:"Cast" input:"scores" output:"logits" attribute {name:"to" type:INT i:10}}
 node {op_type:"Cast" input:"input_ids" output:"half" attribute {name:"to" type:INT i:10}}
 node {op_type:"Unsqueeze" input:"half" input:"last" output:"hidden"}
 node {op_type:"Unsqueeze" input:"hidden" input:"axis" output:"row"}
 output {name:"hidden" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"n"} dim {dim_value:1}}}}}
 output {name:"logits" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"n"} dim {dim_value:10}}}}}
"#.replace("SCORES",&score_table());
    if shared {
        for name in SHARED {
            append(&mut body, name, &format!("next_{name}"))?;
        }
    } else {
        append(&mut body, CACHE, "present_key_values")?;
    }
    graph(path, &body)
}

fn proposals(path: &Path, shared: bool) -> Result<()> {
    let mut body=r#"
 input {name:"token_ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"s"}}}}}
 initializer {name:"axis" data_type:7 dims:1 int64_data:2}
 node {op_type:"Cast" input:"token_ids" output:"token" attribute {name:"to" type:INT i:10}}
 node {op_type:"Unsqueeze" input:"token" input:"axis" output:"hidden"}
"#.to_owned();
    let (indices, width, winners) = if shared {
        body.push_str(r#"
 input {name:"context" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"s"} dim {dim_value:1}}}}}
 initializer {name:"last" data_type:7 int64_data:-1}
 initializer {name:"one" data_type:10 int32_data:15360}
 node {op_type:"Add" input:"hidden" input:"one" output:"next_projected_state"}
 node {op_type:"Add" input:"context" input:"hidden" output:"sum0"}
 output {name:"next_projected_state" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"s"} dim {dim_value:1}}}}}
"#);
        for (i, name) in READS.iter().enumerate() {
            let j = i + 1;
            writeln!(
                body,
                r#"
 input {{name:"{name}" type {{tensor_type {{elem_type:10 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"history"}} dim {{dim_value:1}}}}}}}}}}
 node {{op_type:"Gather" input:"{name}" input:"last" output:"v{i}" attribute {{name:"axis" type:INT i:2}}}}
 node {{op_type:"Add" input:"sum{i}" input:"v{i}" output:"sum{j}"}}
"#
            )?;
        }
        body.push_str(
            r#"
 node {op_type:"Squeeze" input:"sum4" input:"axis" output:"index"}
 node {op_type:"Cast" input:"index" output:"indices" attribute {name:"to" type:INT i:7}}
"#,
        );
        let mut winners = vec![0; 60];
        for (i, winner) in [(42, 8), (44, 9), (46, 1), (6, 2)] {
            winners[i] = winner;
        }
        ("indices", 10, winners)
    } else {
        body.push_str(r#"
 input {name:"fused_hidden" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"s"} dim {dim_value:1}}}}}
 input {name:"recycled_hidden" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"s"} dim {dim_value:1}}}}}
 initializer {name:"kv" data_type:7 dims:1 int64_data:1}
 node {op_type:"Unsqueeze" input:"hidden" input:"kv" output:"row"}
 node {op_type:"Add" input:"fused_hidden" input:"recycled_hidden" output:"next_hidden"}
 output {name:"next_hidden" type {tensor_type {elem_type:10 shape {dim {dim_value:1} dim {dim_param:"s"} dim {dim_value:1}}}}}
"#);
        append(&mut body, CACHE, "present_key_values")?;
        ("token_ids", 5, vec![0, 4, 0, 0, 2, 0, 0, 0, 1, 3])
    };
    let rows = winners.len();
    let data = winners
        .into_iter()
        .flat_map(|winner| {
            (0..width).map(move |i| format!("float_data:{} ", i32::from(i == winner)))
        })
        .collect::<String>();
    writeln!(
        body,
        r#"
 initializer {{name:"bank" data_type:1 dims:{rows} dims:{width} {data}}}
 node {{op_type:"Gather" input:"bank" input:"{indices}" output:"scores"}}
 node {{op_type:"Cast" input:"scores" output:"draft_logits" attribute {{name:"to" type:INT i:10}}}}
 output {{name:"draft_logits" type {{tensor_type {{elem_type:10 shape {{dim {{dim_value:1}} dim {{dim_param:"s"}} dim {{dim_value:{width}}}}}}}}}}}
"#
    )?;
    graph(path, &body)
}

fn fixture(shared: bool) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let (source, verify, weight) = if shared {
        fs::create_dir(root.join("gemma4_e2b"))?;
        (
            "../../examples/inference_metadata/v3/24-gemma4-e2b-assistant-speculative.yaml",
            "gemma4_e2b/decoder.onnx.textproto",
            "model.embed_tokens.weight",
        )
    } else {
        fs::write(
            root.join("draft_to_target.i64"),
            [8i64, 4, 5, 1, 2]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        (
            "../../examples/inference_metadata/v3/22-qwen3-chained-speculative-decoding.yaml",
            "exports/verify_with_hidden.onnx",
            "target_embedding.f32",
        )
    };
    fs::write(root.join(weight), 1f32.to_le_bytes())?;
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(source),
        root.join("inference_metadata.yaml"),
    )?;
    fs::create_dir(root.join("exports"))?;
    proposals(&root.join("exports/propose_with_embedding.onnx"), shared)?;
    target(&root.join(verify), shared)?;
    Ok(dir)
}
fn cache(token: f32) -> Result<Arc<Tensor>> {
    Ok(Arc::new(Tensor::from_raw(
        DataType::Float16,
        vec![1; 4],
        &half::f16::from_f32(token).to_le_bytes(),
    )?))
}
fn draft() -> Result<DraftState> {
    Ok(DraftState {
        feedback: [(CACHE.into(), cache(6.)?)].into(),
        zero: Some(("recycled_hidden".into(), vec![1; 3])),
    })
}
fn verify() -> Result<Values> {
    Ok([(CACHE.into(), cache(0.)?)].into())
}

#[test]
fn mapped_replay_and_correction_preserve_private_feedback() -> Result<()> {
    let dir = fixture(false)?;
    let mut decoder =
        InspectedModel::inspect(dir.path(), Default::default())?.prepare_speculation()?;
    fs::remove_dir_all(dir.path().join("exports"))?;
    fs::remove_file(dir.path().join("draft_to_target.i64"))?;
    let mut run = decoder.prime_with_draft(&[6, 7], verify()?, draft()?, BUDGET, &|| false)?;
    let (ids, staged) = run.chain(3, None, &|| false)?;
    assert_eq!(ids, [8, 4, 5]);
    assert_eq!(half_values(&staged[CACHE]), [6., 7., 8., 4.]);
    assert_eq!(half_values(&staged["recycled_hidden"]), [21.]);
    assert_eq!(
        run.round(3, &[], &|| false)?,
        Round {
            consumed: vec![8],
            correction: Some(9),
            stop: None
        }
    );
    assert_eq!(half_values(&run.draft[CACHE]), [6., 7.]);
    assert_eq!(half_values(&run.draft["recycled_hidden"]), [7.]);
    assert_eq!(half_values(&run.cut.feedback[CACHE]), [0., 6., 7., 8.]);
    assert!(run.consume_correction(&|| true).is_err());
    assert_eq!(run.pending_correction(), Some(9));
    run.consume_correction(&|| false)?;
    assert_eq!(half_values(&run.draft[CACHE]), [6., 7., 8.]);
    assert_eq!(half_values(&run.draft["recycled_hidden"]), [15.]);
    assert_eq!(run.round(2, &[], &|| false)?.consumed, [1, 2]);
    assert_eq!(run.history(), [6, 7, 8, 9, 1, 2]);
    assert_eq!(run.next_scores(), [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
    assert_eq!(half_values(&run.draft[CACHE]), [6., 7., 8., 9., 1.]);
    assert_eq!(
        half_values(&run.cut.feedback[CACHE]),
        [0., 6., 7., 8., 9., 1., 2.]
    );
    Ok(())
}
#[test]
fn projected_context_reads_one_shared_version_per_round() -> Result<()> {
    let dir = fixture(true)?;
    let mut decoder =
        InspectedModel::inspect(dir.path(), Default::default())?.prepare_speculation()?;
    let mut feedback = Names::new();
    for key in SHARED {
        feedback.insert(key.into(), cache(0.)?);
    }
    let mut run = decoder.prime(&[6, 7], feedback, BUDGET, &|| false)?;
    assert_eq!(run.round(3, &[], &|| false)?.consumed, [8, 9, 1]);
    assert_eq!(run.round(1, &[], &|| false)?.consumed, [2]);
    assert_eq!(run.next_scores(), [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
    for key in SHARED {
        assert_eq!(
            half_values(&run.cut.feedback[key]),
            [0., 6., 7., 8., 9., 1., 2.]
        );
    }
    Ok(())
}

#[test]
fn invalid_map_never_advances_the_run() -> Result<()> {
    let dir = fixture(false)?;
    let mapping = dir.path().join("draft_to_target.i64");
    let open = || InspectedModel::inspect(dir.path(), Default::default())?.prepare_speculation();
    fs::write(&mapping, [0u8; 7])?;
    let err = open().err().context("partial mapping passed")?;
    assert!(format!("{err:#}").contains("int64"), "{err:#}");
    fs::write(&mapping, (-1i64).to_le_bytes())?;
    let mut decoder = open()?;
    let err = decoder
        .prime_with_draft(&[7], verify()?, draft()?, BUDGET, &|| false)
        .err()
        .context("negative mapping passed")?;
    assert!(err.to_string().contains("invalid target ID"), "{err:#}");
    fs::write(&mapping, 8i64.to_le_bytes())?;
    let mut decoder = open()?;
    let mut run = decoder.prime_with_draft(&[7], verify()?, draft()?, BUDGET, &|| false)?;
    let err = run.round(3, &[], &|| false).unwrap_err();
    assert!(err.to_string().contains("map every"), "{err:#}");
    assert_eq!(run.history(), [7]);
    assert_eq!(half_values(&run.draft[CACHE]), [6.]);
    fs::remove_file(dir.path().join("target_embedding.f32"))?;
    let err = open().err().context("missing shared weight passed")?;
    assert!(
        format!("{err:#}").contains("target_embedding.f32"),
        "{err:#}"
    );
    Ok(())
}

#[test]
fn cancellation_before_publication_discards_both_histories() -> Result<()> {
    use std::cell::Cell;
    let dir = fixture(false)?;
    let mut decoder =
        InspectedModel::inspect(dir.path(), Default::default())?.prepare_speculation()?;
    let mut bad = draft()?;
    bad.feedback
        .insert(CACHE.into(), Arc::new(Tensor::from_i64(&[1; 4], &[1])?));
    let err = decoder
        .prime_with_draft(&[7], verify()?, bad, BUDGET, &|| false)
        .err()
        .context("invalid feedback accepted")?;
    assert!(format!("{err:#}").contains(CACHE), "{err:#}");
    let polls = Cell::new(0);
    let expected = {
        let mut run = decoder.prime_with_draft(&[7], verify()?, draft()?, BUDGET, &|| false)?;
        run.round(3, &[], &|| {
            polls.set(polls.get() + 1);
            false
        })?
    };
    let mut run = decoder.prime_with_draft(&[7], verify()?, draft()?, BUDGET, &|| false)?;
    let err = run
        .round(3, &[], &|| {
            polls.set(polls.get() - 1);
            polls.get() == 0
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("cancelled before publishing"),
        "{err:#}"
    );
    assert_eq!(run.history(), [7]);
    assert_eq!(half_values(&run.cut.feedback[CACHE]), [0., 7.]);
    assert_eq!(half_values(&run.draft[CACHE]), [6.]);
    assert_eq!(run.round(3, &[], &|| false)?, expected);
    Ok(())
}
