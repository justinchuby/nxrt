//! The proposer always offers [8,4,5]. The verifier computes its own next
//! choice from the prompt and accepts or corrects the first proposal.
use super::*;
const FILE: &str = "../../examples/inference_metadata/v3/11-speculative-proposer-verifier.yaml";
fn fixture(root: &Path) -> Result<String> {
    let doc = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE))?;
    fs::write(root.join("inference_metadata.yaml"), &doc)?;
    let graphs = root.join("speculative");
    fs::create_dir(&graphs)?;
    fs::write(
        graphs.join("proposer.onnx.textproto"),
        proposer([8, 4, 5])
            .replace("\"ids\"", "\"input_ids\"")
            .replace("\"draft\"", "\"draft_tokens\""),
    )?;
    fs::write(
        graphs.join("verifier.onnx.textproto"),
        r#"ir_version:11
opset_import {version:29}
graph {
 name:"accept"
 input {name:"prompt_tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 input {name:"draft_tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:3}}}}}
 initializer {name:"last" data_type:7 dims:1 int64_data:-1}
 initializer {name:"zero" data_type:7 dims:1 int64_data:0}
 initializer {name:"one" data_type:7 int64_data:1}
 node {op_type:"Gather" input:"prompt_tokens" input:"last" output:"previous" attribute {name:"axis" type:INT i:1}}
 node {op_type:"Gather" input:"draft_tokens" input:"zero" output:"first" attribute {name:"axis" type:INT i:1}}
 node {op_type:"Add" input:"previous" input:"one" output:"choice"}
 node {op_type:"Equal" input:"first" input:"choice" output:"same"}
 node {op_type:"Where" input:"same" input:"first" input:"choice" output:"accepted_tokens"}
 output {name:"accepted_tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
}"#,
    )?;
    Ok(doc)
}

#[test]
fn graph_acceptance_returns_committed_ids_without_selection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let inspect = || InspectedModel::inspect(dir.path(), Default::default());
    let mut typed = inspect()?.prepare_accepted_tokens()?;
    let mut dynamic = inspect()?
        .resolve(Some("speculate"), Some((ID, 1)))?
        .prepare_finite()?;
    let mut config = crate::EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert(nxrt_metadata::program::SPECULATION.into());
    let restricted = || InspectedModel::inspect(dir.path(), config.clone());
    assert!(restricted()?.prepare_accepted_tokens().is_err());
    let mut direct = restricted()?.prepare_tensors(Some("main"))?;
    for (ids, expected) in [(vec![7], 8), (vec![3, 5], 6)] {
        let prompt = Tensor::from_i64(&[1, ids.len()], &ids)?;
        let inputs = [("request.input_ids", &prompt)];
        let accepted = typed.run(&prompt)?;
        assert_eq!(accepted.to_vec_i64(), [expected]);
        assert_eq!(
            accepted.as_bytes(),
            dynamic.run(&inputs, &["tokens"])?[0].as_bytes()
        );
        assert_eq!(
            accepted.as_bytes(),
            direct.run(&inputs, &["tokens"])?[0].as_bytes()
        );
        assert!(dynamic.run(&inputs, &["draft.tokens"]).is_err());
    }
    Ok(())
}
#[test]
fn graph_acceptance_rejects_unverified_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let doc = fixture(dir.path())?;
    for (bad, why) in [
        (
            doc.replace("value: verified.tokens", "value: draft.tokens"),
            "emit tokens",
        ),
        (
            doc.replace(
                "prompt_tokens: request.input_ids, draft_tokens: draft.tokens",
                "prompt_tokens: request.input_ids, draft_tokens: request.input_ids",
            ),
            "feed the proposal",
        ),
        (
            doc.replace("max_proposal_width: 4", "max_proposal_width: 2"),
            "max_proposal_width",
        ),
        (
            doc.replace("output: accepted_tokens", "output: missing"),
            "verification.target_output",
        ),
        (
            doc.replace("value: {component: verifier", "value: {component: proposer"),
            "accepted_path",
        ),
    ] {
        fs::write(dir.path().join("inference_metadata.yaml"), bad)?;
        let err = InspectedModel::inspect(dir.path(), Default::default())
            .and_then(|m| m.prepare_accepted_tokens())
            .err()
            .context("unproven graph accepted")?;
        assert!(format!("{err:#}").contains(why), "{err:#}");
    }
    Ok(())
}

#[test]
fn dynamic_proposal_limit_belongs_only_to_selected_interface() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let graphs = dir.path().join("speculative");
    fs::write(
        graphs.join("proposer.onnx.textproto"),
        r#"ir_version:11
opset_import {version:29}
graph {
 name:"copy"
 input {name:"input_ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 node {op_type:"Identity" input:"input_ids" output:"draft_tokens"}
 output {name:"draft_tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
}"#,
    )?;
    let verifier = graphs.join("verifier.onnx.textproto");
    fs::write(
        &verifier,
        fs::read_to_string(&verifier)?
            .replace("dim {dim_value:3}", r#"dim {dim_param:"proposal"}"#),
    )?;
    let inspect = || InspectedModel::inspect(dir.path(), Default::default());
    let mut typed = inspect()?.prepare_accepted_tokens()?;
    let wide = Tensor::from_i64(&[1, 5], &[3; 5])?;
    let error = typed
        .run(&wide)
        .err()
        .context("accepted oversized proposal")?;
    assert!(
        format!("{error:#}").contains("max_proposal_width"),
        "{error:#}"
    );
    assert_eq!(
        typed
            .run(&Tensor::from_i64(&[1, 4], &[3; 4])?)?
            .to_vec_i64(),
        [4]
    );
    let mut direct = inspect()?.prepare_tensors(Some("main"))?;
    assert_eq!(
        direct.run(&[("request.input_ids", &wide)], &["tokens"])?[0].to_vec_i64(),
        [4]
    );
    Ok(())
}

#[test]
fn reject_other_result_from_the_same_verifier() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let doc = fixture(dir.path())?.replace(
        "accepted_tokens: verified.tokens",
        "accepted_tokens: verified.tokens, alternate: other",
    );
    let path = dir.path().join("speculative/verifier.onnx.textproto");
    let graph=fs::read_to_string(&path)?.replace(" output {name:\"accepted_tokens\"",r#" node {op_type:"Identity" input:"first" output:"alternate"}
 output {name:"alternate" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"accepted_tokens""#);
    fs::write(path, graph)?;
    let metadata = dir.path().join("inference_metadata.yaml");
    fs::write(&metadata, &doc)?;
    let prepare =
        || InspectedModel::inspect(dir.path(), Default::default())?.prepare_accepted_tokens();
    prepare()?;
    fs::write(
        metadata,
        doc.replace("value: verified.tokens", "value: other"),
    )?;
    let err = prepare()
        .err()
        .context("accepted a substituted verifier result")?;
    assert!(format!("{err:#}").contains("emit tokens"), "{err:#}");
    Ok(())
}
