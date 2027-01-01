use super::*;

const WORKFLOW: &str = r#"
manifest:
  {}
inputs: {}
outputs: {}
components:
  target:
    implementation: {kind: onnx, artifact: target/model.onnx}
    ports:
      inputs: {}
      outputs:
        logits: {dtype: float32, shape: [batch, sequence, vocab]}
        hidden_states.0: {dtype: float32, shape: [batch, sequence, hidden]}
  assistant:
    implementation: {kind: onnx, artifact: assistant/model.onnx}
    ports:
      inputs:
        inputs_embeds: {dtype: float32, shape: [batch, sequence, fused]}
      outputs:
        logits: {dtype: float32, shape: [batch, sequence, vocab]}
steps:
- kind: invoke
  component: assistant
  inputs: {inputs_embeds: request.inputs_embeds}
  outputs: {logits: draft.logits}
- kind: invoke
  component: target
  inputs: {}
  outputs: {logits: target.logits, hidden_states.0: target.hidden_states.0}
"#;

#[test]
fn retained_state_requires_the_final_binding_even_if_the_seed_is_present() -> anyhow::Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/gemma4_chained");
    let engine = crate::Engine::from_dir(&root, crate::EngineConfig::default())?;
    let runtime = &engine.workflow;
    let cell = runtime
        .plan
        .speculative
        .as_ref()
        .unwrap()
        .rollback_state
        .first()
        .unwrap();
    let binding = runtime.retained_binding(cell)?;
    let mut tensors = PipelineTensors::new();
    tensors.insert(cell.clone(), Value::from_slice_i64(&[1], &[1])?);
    let error = runtime.retained_state_value(&tensors, cell).err().unwrap();
    let pass = RetainedWorkflowPass {
        standalone: true,
        origin: runtime.worker.publication_origin.clone(),
        tensors,
    };
    let recovery = runtime.speculative_rollback_state(pass).err().unwrap();
    for issue in [error, recovery] {
        let message = issue.to_string();
        assert!(
            message.contains(binding) && message.contains(cell),
            "{message}"
        );
    }
    Ok(())
}

fn workflow() -> WorkflowSpec {
    serde_yaml::from_str(WORKFLOW).expect("workflow spec")
}

fn contract(execution: SpeculativeProposalExecution) -> SpeculativeContract {
    SpeculativeContract {
        identity: "onnx-genai.speculative".to_string(),
        version: "1".to_string(),
        proposer: "assistant".to_string(),
        target: "target".to_string(),
        proposal_execution: execution,
        port_bindings: Default::default(),
        target_port_bindings: Default::default(),
        shared_state: Default::default(),
        shared_weights: Default::default(),
        vocabulary: nxrt_metadata::SpeculativeVocabulary::Identical,
        max_proposal_width: 4,
        distribution_preserving: true,
        verification: nxrt_metadata::SpeculativeVerification {
            target_output: nxrt_metadata::SpeculativeValueRef {
                component: "target".to_string(),
                output: "logits".to_string(),
            },
            accepted_path: nxrt_metadata::SpeculativeAcceptedPath::Runtime {
                binding: "accepted_prefix".to_string(),
            },
            probabilities: None,
        },
        rollback_state: Default::default(),
    }
}

/// A folded carry re-enters through the fused input and owns no state cell,
/// so a package that declares one without saying where carry_0 comes from,
/// or without naming the embedding table, is rejected rather than
/// convention-inferred.
#[test]
fn a_folded_carry_must_declare_its_seed_and_embedding_table() {
    let mut incomplete = contract(SpeculativeProposalExecution::Chained {
        token_embedding_input: "inputs_embeds".to_string(),
        logits_output: "logits".to_string(),
        recurrent: Vec::new(),
        folded_carry_output: Some("projected_state".to_string()),
        folded_carry_seed: None,
        token_embedding: None,
    });
    let error = ChainedPlan::resolve(&incomplete, &workflow())
        .expect_err("a folded carry without a seed must not resolve");
    assert!(
        format!("{error:#}").contains("folded_carry_seed"),
        "{error:#}"
    );

    // With a seed but no embedding table it is still under-declared.
    if let SpeculativeProposalExecution::Chained {
        folded_carry_seed, ..
    } = &mut incomplete.proposal_execution
    {
        *folded_carry_seed = Some(nxrt_metadata::SpeculativeValueRef {
            component: "target".to_string(),
            output: "hidden_states.0".to_string(),
        });
    }
    let error = ChainedPlan::resolve(&incomplete, &workflow())
        .expect_err("a folded carry without an embedding table must not resolve");
    assert!(
        format!("{error:#}").contains("token_embedding"),
        "{error:#}"
    );
}

/// A chain that declares neither a recurrence nor a folded carry has nothing
/// to thread, so repeating the proposer would just re-emit one distribution.
#[test]
fn a_chained_proposer_must_declare_something_to_thread() {
    let empty = contract(SpeculativeProposalExecution::Chained {
        token_embedding_input: "inputs_embeds".to_string(),
        logits_output: "logits".to_string(),
        recurrent: Vec::new(),
        folded_carry_output: None,
        folded_carry_seed: None,
        token_embedding: None,
    });
    let error = ChainedPlan::resolve(&empty, &workflow())
        .expect_err("a chain with nothing to thread must not resolve");
    assert!(format!("{error:#}").contains("recurrent"), "{error:#}");
}
