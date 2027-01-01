use super::*;

#[test]
fn two_turn_split_state_commits_the_true_final_writer() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  one_iteration:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 1
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: prefill
        inputs: { state: accumulator }
        outputs: { state: prefill.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: prefill.next }
  - kind: loop
    steps:
      - kind: invoke
        component: decode
        inputs: { state: accumulator }
        outputs: { state: decode.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: decode.next }
"#,
    )?;
    let runtime = test_runtime(workflow);
    let WorkflowNode::Sequence { nodes } = runtime.plan.compiled_workflow.graph() else {
        panic!("workflow lowers to a sequence");
    };
    let WorkflowNode::Loop {
        carried: prefill, ..
    } = &nodes[0]
    else {
        panic!("first phase lowers to a loop");
    };
    let WorkflowNode::Loop {
        carried: decode, ..
    } = &nodes[1]
    else {
        panic!("second phase lowers to a loop");
    };
    assert_eq!(prefill[0].current, "seed");
    assert_eq!(
        prefill[0].current_source,
        nxrt_metadata::WorkflowLoopCarrySource::Initializer
    );
    assert_eq!(decode[0].current, "accumulator");
    assert_eq!(
        decode[0].current_source,
        nxrt_metadata::WorkflowLoopCarrySource::PriorState
    );

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "seed",
                Value::from_slice_i64(&[0], &[1]).expect("external seed"),
            )
            .with_session_id("two-phase");
    let mut plan = WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
    let mut host = StateAdvanceHost;
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    plan.execute_retained_with_host(&mut hosted)?;

    let state = runtime.worker.session_state.borrow();
    let committed = state
        .get(&("two-phase".to_string(), "accumulator".to_string()))
        .context("session state was committed")?;
    assert_eq!(
        committed.to_vec_i64()?,
        vec![11],
        "the decode loop advances the prefill result and owns the committed final value"
    );
    drop(state);

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "seed",
                Value::from_slice_i64(&[100], &[1]).expect("new external seed"),
            )
            .with_session_id("two-phase");
    let mut plan = WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    plan.execute_retained_with_host(&mut hosted)?;
    let state = runtime.worker.session_state.borrow();
    let committed = state
        .get(&("two-phase".to_string(), "accumulator".to_string()))
        .context("continued session state was committed")?;
    assert_eq!(
        committed.to_vec_i64()?,
        vec![22],
        "the next turn restores once, then each sequential loop carries the preceding update"
    );
    drop(state);

    let authority = GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", Value::from_slice_i64(&[100], &[1])?)
            .with_session_id("two-phase")
            .with_generation_control(control);
    let mut cancelled =
        WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
    let error = cancelled
        .execute_retained_with_host(&mut Some(&mut host))
        .err()
        .context("cancelled session turn unexpectedly committed")?;
    assert!(error.downcast_ref::<GenerationCancelled>().is_some());
    assert_eq!(
        runtime
            .worker
            .session_state
            .borrow()
            .get(&("two-phase".to_string(), "accumulator".to_string()))
            .context("cancelled turn lost the prior committed state")?
            .to_vec_i64()?,
        vec![22]
    );
    assert_eq!(
        runtime
            .worker
            .session_turn_versions
            .borrow()
            .get("two-phase")
            .map(|stamp| stamp.value),
        Some(2)
    );
    Ok(())
}

#[test]
fn two_turn_conversion_restores_the_persisted_state_representation() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: float32, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.f32, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
  compact:
    implementation: { kind: binding }
    contract: { id: test.state.f32-to-f16, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.f16, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  restore:
    implementation: { kind: binding }
    contract: { id: test.state.f16-to-f32, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
state:
  memory:
    contract: { dtype: float32, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: memory
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        binding:
          kind: recurrent
          layout: scalar
          update: { kind: replace }
          ports:
            prefill: { memory: { input: state, output: state } }
            compact: { memory: { input: state, output: state } }
            decode: { memory: { input: state, output: state } }
            restore: { memory: { input: state, output: state } }
steps:
  - kind: invoke
    component: prefill
    inputs: { state: seed }
    outputs: { state: prefill.next }
  - kind: invoke
    component: compact
    inputs: { state: prefill.next }
    outputs: { state: compact.next }
  - kind: invoke
    component: decode
    inputs: { state: compact.next }
    outputs: { state: decode.next }
  - kind: invoke
    component: restore
    inputs: { state: decode.next }
    outputs: { state: restore.next }
"#,
    )?;
    let runtime = test_runtime(workflow);

    #[derive(Default)]
    struct ConversionHost {
        prefill_inputs: Vec<nxrt_model_io::DataType>,
        decode_inputs: Vec<nxrt_model_io::DataType>,
    }

    impl WorkflowNodeHost for ConversionHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &[
                "test.state.f32",
                "test.state.f32-to-f16",
                "test.state.f16",
                "test.state.f16-to-f32",
            ]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let input = request
                .inputs
                .get("state")
                .context("conversion state input is bound")?;
            let value = request
                .values
                .get(input)
                .context("conversion state input is available")?;
            let output = request
                .outputs
                .get("state")
                .context("conversion state output is bound")?;
            let next = match request.component {
                "prefill" => {
                    self.prefill_inputs.push(value.dtype());
                    Value::from_slice_f32(&[value.to_vec_f32()?[0] + 1.0], &[1])?
                }
                "compact" => {
                    let bits = match value.to_vec_f32()?[0] as i64 {
                        2 => 0x4000,
                        3 => 0x4200,
                        other => anyhow::bail!("unexpected compact input {other}"),
                    };
                    Value::from_vec_f16_bits(vec![bits], &[1])?
                }
                "decode" => {
                    self.decode_inputs.push(value.dtype());
                    Value::from_vec_f16_bits(value.to_vec_f16_bits()?, &[1])?
                }
                "restore" => {
                    let value = match value.to_vec_f16_bits()?[0] {
                        0x4000 => 2.0,
                        0x4200 => 3.0,
                        other => anyhow::bail!("unexpected restore input {other:#x}"),
                    };
                    Value::from_slice_f32(&[value], &[1])?
                }
                component => anyhow::bail!("unexpected conversion component '{component}'"),
            };
            request.values.insert(output.clone(), next);
            Ok(true)
        }
    }

    let mut host = ConversionHost::default();
    for (seed, expected) in [(1.0, 2.0), (99.0, 3.0)] {
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", Value::from_slice_f32(&[seed], &[1])?)
        .with_session_id("conversion-session");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, host.hosted_contracts())?;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;
        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("conversion-session".to_string(), "memory".to_string()))
            .context("converted session state commits")?;
        assert_eq!(committed.dtype(), nxrt_model_io::DataType::Float32);
        assert_eq!(committed.to_vec_f32()?, vec![expected]);
    }
    assert_eq!(
        host.prefill_inputs,
        vec![
            nxrt_model_io::DataType::Float32,
            nxrt_model_io::DataType::Float32
        ]
    );
    assert_eq!(
        host.decode_inputs,
        vec![
            nxrt_model_io::DataType::Float16,
            nxrt_model_io::DataType::Float16
        ]
    );
    Ok(())
}

#[test]
fn branch_phi_commits_the_selected_same_writer_value() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  state:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: state }
  choose:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: choose }
  add_zero:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_zero }
  add_ten:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_ten }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs: {}
components:
  writer:
    implementation: { kind: binding }
    contract: { id: test.state.branch_advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
        increment: { dtype: int64, shape: [] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: state
    recurrence: { kind: invariant }
    service_group: memory
    management: runtime
    release_boundary: session
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        binding:
          kind: recurrent
          layout: scalar
          update: { kind: replace }
          ports:
            writer:
              accumulator: { input: state, output: state }
steps:
  - kind: branch
    predicate: choose
    cases:
      "0":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_zero }
        outputs: { state: branch.next }
      "1":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_ten }
        outputs: { state: branch.next }
    outputs:
      joined.accumulator:
        cases: { "0": branch.next, "1": branch.next }
"#,
    )?;
    let runtime = test_runtime(workflow);
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "state",
                Value::from_slice_i64(&[5], &[1]).expect("initial state"),
            )
            .with_input(
                "choose",
                Value::from_slice_i64(&[1], &[]).expect("selected branch"),
            )
            .with_input(
                "add_zero",
                Value::from_slice_i64(&[0], &[]).expect("zero increment"),
            )
            .with_input(
                "add_ten",
                Value::from_slice_i64(&[10], &[]).expect("selected increment"),
            )
            .with_session_id("branch-phi");
    let mut plan =
        WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.branch_advance"])?;
    let mut host = BranchStateAdvanceHost;
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    plan.execute_retained_with_host(&mut hosted)?;

    let state = runtime.worker.session_state.borrow();
    let committed = state
        .get(&("branch-phi".to_string(), "accumulator".to_string()))
        .context("selected branch value was committed through its phi")?;
    assert_eq!(committed.to_vec_i64()?, vec![15]);
    Ok(())
}
