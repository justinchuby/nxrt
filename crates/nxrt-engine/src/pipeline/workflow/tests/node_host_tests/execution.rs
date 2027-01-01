use super::*;

/// The registry is the single answer to "can this runtime run this step?".
///
/// A contract absent from it is a package this build cannot execute, and
/// the operator's fix is a version, not a retry. A contract present in it
/// but unhandled at runtime is a missing resource for *this request*. The
/// two errors say different things because they have different fixes.
#[test]
fn the_registry_names_exactly_the_contracts_this_runtime_implements() {
    let registry = runtime_contract_registry();
    assert!(registry.contains(nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT));
    assert!(registry.contains(nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT));
    assert!(
        !registry.contains("vendor.not-a-contract-we-implement"),
        "an unregistered contract must not be claimed; a package naming it is one this \
             build cannot run, and saying otherwise sends an operator looking for a bug that \
             is really a version mismatch"
    );
}

/// A binding whose contract no host implements is an error.
///
/// The alternative — falling through to the same-name port copy — would
/// define the outputs with the wrong tensors and let a declared step
/// silently not happen, which is indistinguishable from success at the API.
#[test]
fn an_unimplemented_contract_fails_closed() {
    let mut host = RecordingHost {
        contract: "vendor.something-else".to_string(),
        seen: Vec::new(),
    };
    let mut publication_journal = None;
    let request = WorkflowNodeRequest {
        execution: &mut Default::default(),
        contract: "onnx-genai.token-policy",
        component: "token_policy",
        inputs: &BTreeMap::new(),
        outputs: &BTreeMap::new(),
        values: &mut PipelineTensors::default(),
        publication_journal: &mut publication_journal,
    };
    assert!(
        !host.execute_contract_node(request).expect("no error"),
        "a host must decline a contract it does not implement, so the interpreter can \
             report it rather than silently doing nothing"
    );
}

/// A host that claims a contract is the implementation of that node.
#[test]
fn a_host_executor_defines_the_declared_outputs() {
    let mut values = PipelineTensors::default();
    values.insert(
        "in".to_string(),
        Value::from_slice_i64(&[7], &[1]).expect("value"),
    );
    let inputs = BTreeMap::from([("logits".to_string(), "in".to_string())]);
    let outputs = BTreeMap::from([("token".to_string(), "out".to_string())]);
    let mut host = RecordingHost {
        contract: "onnx-genai.token-policy".to_string(),
        seen: Vec::new(),
    };
    let mut publication_journal = None;

    let handled = host
        .execute_contract_node(WorkflowNodeRequest {
            execution: &mut Default::default(),
            contract: "onnx-genai.token-policy",
            component: "token_policy",
            inputs: &inputs,
            outputs: &outputs,
            values: &mut values,
            publication_journal: &mut publication_journal,
        })
        .expect("the host runs");

    assert!(handled);
    assert_eq!(host.seen, vec!["token_policy".to_string()]);
    assert!(
        values.contains_key("out"),
        "the host must define every output the invocation declares"
    );
}

#[test]
fn hosted_onnx_fails_admission_before_the_host_can_execute() {
    let workflow = batching_workflow("{ kind: onnx, artifact: encoder.onnx }");
    let runtime = test_runtime(workflow.clone());
    let mut values = over_budget_values();
    let mut host = RecordingHost {
        contract: "onnx-genai.token-policy".to_string(),
        seen: Vec::new(),
    };
    let error = {
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        run_test_node(
            &runtime,
            &workflow,
            &packed_invoke(),
            &mut values,
            &mut hosted,
        )
        .expect_err("the materialized item budget must reject the hosted invocation")
    };

    assert!(matches!(
        error.downcast_ref::<super::super::super::batching::BatchContractError>(),
        Some(super::super::super::batching::BatchContractError::Admission { .. })
    ));
    assert!(
        host.seen.is_empty(),
        "admission must run before the hosted executor"
    );
}

#[test]
fn adapter_fails_admission_before_abi_dispatch() {
    let workflow = batching_workflow(r#"{ kind: adapter, abi: "test.missing", version: "1" }"#);
    let runtime = test_runtime(workflow.clone());
    let mut values = over_budget_values();
    let mut host = None;

    let error = run_test_node(
        &runtime,
        &workflow,
        &packed_invoke(),
        &mut values,
        &mut host,
    )
    .expect_err("the materialized item budget must reject the adapter invocation");

    assert!(matches!(
        error.downcast_ref::<super::super::super::batching::BatchContractError>(),
        Some(super::super::super::batching::BatchContractError::Admission { .. })
    ));
    assert!(
        !error.to_string().contains("unsupported ABI"),
        "admission must fail before adapter dispatch"
    );
}

#[test]
fn request_aligned_hosted_invocation_needs_declared_capacity() {
    let workflow = request_aligned_workflow();
    let runtime = test_runtime(workflow.clone());
    let mut values = PipelineTensors::from([(
        "rows".to_string(),
        Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
    )]);
    let node = WorkflowNode::Invoke {
        component: "encoder".to_string(),
        inputs: BTreeMap::from([("rows".to_string(), "rows".to_string())]),
        outputs: BTreeMap::new(),
        effects: BTreeMap::new(),
    };
    let mut host = RecordingHost {
        contract: "onnx-genai.token-policy".to_string(),
        seen: Vec::new(),
    };
    let error = {
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        run_test_node(&runtime, &workflow, &node, &mut values, &mut hosted)
            .expect_err("known two-row inputs require batch_capacity")
    };

    assert!(matches!(
        error.downcast_ref::<super::super::super::batching::BatchContractError>(),
        Some(
            super::super::super::batching::BatchContractError::UndeclaredCapacity {
                request_count: 2,
                ..
            }
        )
    ));
    assert!(host.seen.is_empty());
}

#[test]
fn canonical_request_count_reaches_a_shared_input_branch() {
    let workflow = shared_branch_workflow();
    let runtime = test_runtime(workflow.clone());
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "rows",
                Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
            )
            .with_input("seed", Value::from_slice_i64(&[7], &[1]).expect("seed"))
            .with_input(
                "choose",
                Value::from_slice_i64(&[1], &[1]).expect("branch selector"),
            );
    let mut plan = WorkflowExecutionPlan::new(&runtime, request).expect("execution plan");
    assert_eq!(plan.request_count, 2);
    let mut host = WrongCardinalityHost { seen: 0 };
    let error = {
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        match plan.execute_retained_with_host(&mut hosted) {
            Ok(_) => panic!("one owner cannot represent a canonical two-request workflow"),
            Err(error) => error,
        }
    };

    assert!(matches!(
        error.downcast_ref::<super::super::super::batching::BatchContractError>(),
        Some(
            super::super::super::batching::BatchContractError::RequestExtent {
                actual: 1,
                expected: 2,
                ..
            }
        )
    ));
    assert_eq!(host.seen, 1);
    assert!(!plan.values.contains_key("branch.packed"));
    assert!(!plan.values.contains_key("branch.packed_offsets"));
    assert!(!plan.values.contains_key("branch.packed_owner"));
}

#[test]
fn generic_loop_runs_non_empty_setup_once_for_zero_trip() -> anyhow::Result<()> {
    let workflow = lifecycle_workflow();
    let runtime = test_runtime(workflow);
    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        lifecycle_request(0, 3),
        &["test.loop.lifecycle"],
    )?;
    let mut lifecycle = LifecycleHost::default();
    {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        plan.execute_retained_with_host(&mut host)?;
    }

    assert_eq!(lifecycle.setup_runs, 1);
    assert_eq!(lifecycle.body_runs, 0);
    Ok(())
}
