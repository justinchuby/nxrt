use super::*;

fn owned_external_i64(values: &[i64]) -> anyhow::Result<Value> {
    let mut backing = values.to_vec().into_boxed_slice();
    let ptr = backing.as_mut_ptr().cast::<std::ffi::c_void>();
    let bytes = std::mem::size_of_val(&*backing);
    let shape = [values.len() as i64];
    let mem = nxrt_model_io::MemoryPlacement::cpu();
    // SAFETY: `backing` is heap-allocated and kept alive by the boxed owner
    // for the full lifetime of the returned `Value`.
    Ok(unsafe {
        Value::from_external_memory_with_owner(
            ptr,
            bytes,
            &shape,
            nxrt_model_io::DataType::Int64,
            &mem,
            Box::new(backing),
        )?
    })
}

/// Verifies that an all-active loop carry whose current value is consumed
/// solely by the loop body transfers ownership without aliasing, and that a
/// carry whose current value is also read outside the loop body preserves
/// the original value intact for the outside reader.
#[test]
fn unique_loop_carry_preserves_exclusive_ownership_and_guards_outside_uses() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [4] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 3
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [4] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.exclusive_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [4] } }
      outputs: { state: { dtype: int64, shape: [4] } }
state:
  kv:
    contract: { dtype: int64, shape: [4] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    #[derive(Default)]
    struct ExclusiveStepHost {
        seen_exclusive: Vec<bool>,
    }

    impl WorkflowNodeHost for ExclusiveStepHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.exclusive_step"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let input_name = request
                .inputs
                .get("state")
                .context("step state input binding")?;
            let output_name = request
                .outputs
                .get("state")
                .context("step state output binding")?;
            let current = request
                .values
                .get(input_name)
                .context("step state value missing")?;
            self.seen_exclusive
                .push(current.is_exclusively_owned_external());
            let mut next = current.to_vec_i64()?;
            for lane in &mut next {
                *lane += 1;
            }
            request
                .values
                .insert(output_name.clone(), owned_external_i64(&next)?);
            Ok(true)
        }
    }

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", owned_external_i64(&[1, 2, 3, 4])?);
    let mut plan =
        WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.exclusive_step"])?;
    let mut host = ExclusiveStepHost::default();
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
    // Iteration 0 may still share the request input `seed`; every carried
    // iteration (1..) must observe exclusive ownership so in-place KV
    // consumers can alias the buffer without cloning.
    assert_eq!(host.seen_exclusive.len(), 3);
    assert!(
        host.seen_exclusive[1..].iter().all(|&exclusive| exclusive),
        "carried iterations lost exclusive ownership: {:?}",
        host.seen_exclusive
    );
    assert_eq!(
        values
            .get("final_state")
            .context("final_state output")?
            .to_vec_i64()?,
        vec![4, 5, 6, 7]
    );
    Ok(())
}

#[test]
fn loop_carry_retains_outer_use_when_current_name_is_also_emitted() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
  seed_echo:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.guarded_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
  - kind: emit
    output: seed_echo
    value: seed
    mode: replace
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    struct GuardedStepHost;
    impl WorkflowNodeHost for GuardedStepHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.guarded_step"]
        }
        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let current = request
                .values
                .get(request.inputs.get("state").context("state in")?)
                .context("state val")?;
            let next: Vec<i64> = current.to_vec_i64()?.into_iter().map(|v| v + 10).collect();
            request.values.insert(
                request.outputs.get("state").context("state out")?.clone(),
                Value::from_slice_i64(&next, &[2])?,
            );
            Ok(true)
        }
    }

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", Value::from_slice_i64(&[5, 6], &[2])?);
    let mut plan =
        WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.guarded_step"])?;
    let mut host = GuardedStepHost;
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
    assert_eq!(
        values
            .get("final_state")
            .context("final_state")?
            .to_vec_i64()?,
        vec![25, 26]
    );
    assert_eq!(
        values.get("seed_echo").context("seed_echo")?.to_vec_i64()?,
        vec![5, 6]
    );
    Ok(())
}

#[test]
fn multi_reader_body_pins_carry_so_first_reader_cannot_mutate_in_place() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.multi_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
  audit:
    implementation: { kind: binding }
    contract: { id: test.loop.multi_audit, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { ok: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
      - kind: invoke
        component: audit
        inputs: { state: kv }
        outputs: { ok: audit.out }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    #[derive(Default)]
    struct MultiReaderHost {
        step_saw_exclusive: Vec<bool>,
        audit_values: Vec<Vec<i64>>,
    }

    impl WorkflowNodeHost for MultiReaderHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.multi_step", "test.loop.multi_audit"]
        }
        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let current = request
                .values
                .get(request.inputs.get("state").context("state in")?)
                .context("state val")?;
            match request.component {
                "step" => {
                    self.step_saw_exclusive
                        .push(current.is_exclusively_owned_external());
                    let next: Vec<i64> = current.to_vec_i64()?.into_iter().map(|v| v + 1).collect();
                    request.values.insert(
                        request.outputs.get("state").context("state out")?.clone(),
                        owned_external_i64(&next)?,
                    );
                }
                "audit" => {
                    let vals = current.to_vec_i64()?;
                    self.audit_values.push(vals.clone());
                    request.values.insert(
                        request.outputs.get("ok").context("ok out")?.clone(),
                        owned_external_i64(&vals)?,
                    );
                }
                other => anyhow::bail!("unexpected component {other}"),
            }
            Ok(true)
        }
    }

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", owned_external_i64(&[10, 20])?);
    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        request,
        &["test.loop.multi_step", "test.loop.multi_audit"],
    )?;
    let mut host = MultiReaderHost::default();
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
    assert_eq!(host.step_saw_exclusive, vec![false, false]);
    assert_eq!(host.audit_values, vec![vec![10, 20], vec![11, 21]]);
    assert_eq!(
        values
            .get("final_state")
            .context("final_state")?
            .to_vec_i64()?,
        vec![12, 22]
    );
    Ok(())
}

#[test]
fn setup_defined_passthrough_carry_output_is_not_deleted() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  prepare:
    implementation: { kind: binding }
    contract: { id: test.loop.pt_prepare, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
  noop:
    implementation: { kind: binding }
    contract: { id: test.loop.pt_noop, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { ignored: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    setup:
      - kind: invoke
        component: prepare
        inputs: { state: seed }
        outputs: { state: prepared.kv }
    steps:
      - kind: invoke
        component: noop
        inputs: { state: kv }
        outputs: { ignored: noop.out }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: prepared.kv }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    struct PassthroughHost;
    impl WorkflowNodeHost for PassthroughHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.pt_prepare", "test.loop.pt_noop"]
        }
        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let current = request
                .values
                .get(request.inputs.get("state").context("state in")?)
                .context("state val")?;
            match request.component {
                "prepare" => {
                    let next: Vec<i64> =
                        current.to_vec_i64()?.into_iter().map(|v| v + 100).collect();
                    request.values.insert(
                        request.outputs.get("state").context("state out")?.clone(),
                        owned_external_i64(&next)?,
                    );
                }
                "noop" => {
                    request.values.insert(
                        request
                            .outputs
                            .get("ignored")
                            .context("ignored out")?
                            .clone(),
                        owned_external_i64(&[0, 0])?,
                    );
                }
                other => anyhow::bail!("unexpected component {other}"),
            }
            Ok(true)
        }
    }

    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", owned_external_i64(&[3, 4])?);
    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        request,
        &["test.loop.pt_prepare", "test.loop.pt_noop"],
    )?;
    let mut host = PassthroughHost;
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
    assert_eq!(
        values
            .get("final_state")
            .context("final_state")?
            .to_vec_i64()?,
        vec![103, 104]
    );
    Ok(())
}

#[test]
fn partially_active_iteration_pins_carry_after_all_active_iteration() -> anyhow::Result<()> {
    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [batch, 2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 3
  initial_active:
    contract: { dtype: bool, shape: [batch] }
    role: { kind: opaque }
    source: { kind: application, name: initial_active }
outputs:
  final_state:
    contract: { dtype: int64, shape: [batch, 2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.partial_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [batch, 2] } }
      outputs:
        state: { dtype: int64, shape: [batch, 2] }
        still_active: { dtype: bool, shape: [batch] }
state:
  kv:
    contract:
      dtype: int64
      shape: [batch, 2]
      batch_layout: { kind: request_aligned, axis: 0 }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
  active:
    contract:
      dtype: bool
      shape: [batch]
      batch_layout: { kind: request_aligned, axis: 0 }
    scope: invocation
    initializer: initial_active
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs:
          state: step.next
          still_active: step.active
    continue_when: active
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
      - { cell: active, next: step.active }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    #[derive(Default)]
    struct PartialStepHost {
        iter: usize,
        seen_exclusive: Vec<bool>,
    }

    impl WorkflowNodeHost for PartialStepHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.partial_step"]
        }
        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            let current = request
                .values
                .get(request.inputs.get("state").context("state in")?)
                .context("state val")?;
            self.seen_exclusive
                .push(current.is_exclusively_owned_external());
            let vals = current.to_vec_i64()?;
            let next: Vec<i64> = vals.into_iter().map(|v| v + 10).collect();
            let mut backing = next.into_boxed_slice();
            let ptr = backing.as_mut_ptr().cast::<std::ffi::c_void>();
            let bytes = std::mem::size_of_val(&*backing);
            let mem = nxrt_model_io::MemoryPlacement::cpu();
            // SAFETY: heap-allocated `backing` stays alive inside boxed owner.
            let next_val = unsafe {
                Value::from_external_memory_with_owner(
                    ptr,
                    bytes,
                    &[2, 2],
                    nxrt_model_io::DataType::Int64,
                    &mem,
                    Box::new(backing),
                )?
            };
            // Iter 0: both active -> iter 1 stays all-active (so iter 1 sees exclusive=true).
            // Iter 1: deactivate row 1 -> iter 2 is partially active (must pin -> exclusive=false).
            let next_active: Vec<u8> = match self.iter {
                0 => vec![1, 1],
                1 => vec![1, 0],
                _ => vec![0, 0],
            };
            self.iter += 1;
            request.values.insert(
                request.outputs.get("state").context("state out")?.clone(),
                next_val,
            );
            request.values.insert(
                request
                    .outputs
                    .get("still_active")
                    .context("active out")?
                    .clone(),
                Value::from_raw_bytes(next_active, &[2], nxrt_model_io::DataType::Bool)?,
            );
            Ok(true)
        }
    }

    let mut seed_backing = vec![1i64, 2, 3, 4].into_boxed_slice();
    let seed_ptr = seed_backing.as_mut_ptr().cast::<std::ffi::c_void>();
    let seed_bytes = std::mem::size_of_val(&*seed_backing);
    let mem = nxrt_model_io::MemoryPlacement::cpu();
    // SAFETY: heap-allocated `seed_backing` stays alive inside boxed owner.
    let seed_val = unsafe {
        Value::from_external_memory_with_owner(
            seed_ptr,
            seed_bytes,
            &[2, 2],
            nxrt_model_io::DataType::Int64,
            &mem,
            Box::new(seed_backing),
        )?
    };
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("seed", seed_val)
            .with_input(
                "initial_active",
                Value::from_raw_bytes(vec![1, 1], &[2], nxrt_model_io::DataType::Bool)?,
            );
    let mut plan =
        WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.partial_step"])?;
    let mut host = PartialStepHost::default();
    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
    let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
    // Iter 1 is all-active (exclusive=true); iter 2 is partially active
    // (`[true, false]`) and MUST be pinned (`exclusive=false`) so row 1's
    // prior bytes `[23, 24]` are preserved by `merge_inactive_rows`.
    assert_eq!(host.seen_exclusive.len(), 3);
    assert!(
        host.seen_exclusive[1],
        "all-active carried iter should be exclusive"
    );
    assert!(
        !host.seen_exclusive[2],
        "partially active iter must pin carry to prevent in-place overwrite of inactive rows"
    );
    assert_eq!(
        values
            .get("final_state")
            .context("final_state")?
            .to_vec_i64()?,
        vec![31, 32, 23, 24]
    );
    Ok(())
}

#[test]
fn cached_scalar_literals_share_owner_and_branch_scoping_preserves_outer_state_without_copying()
-> anyhow::Result<()> {
    let cache = std::cell::RefCell::new(ScalarLiteralCache::new());
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: float32, shape: [1, 4, 64, 16] }")?;
    let zero = LiteralValue::Scalar(ScalarValue::Float(0.0));
    let a = workflow_cached_literal_value(&cache, &zero, &contract)?;
    let b = workflow_cached_literal_value(&cache, &zero, &contract)?;
    assert_eq!(
        a.as_raw_bytes()?.as_ptr(),
        b.as_raw_bytes()?.as_ptr(),
        "identical large scalar literals must alias the same shared allocation"
    );
    let cloned = clone_value(&a)?;
    assert_eq!(
        a.as_raw_bytes()?.as_ptr(),
        cloned.as_raw_bytes()?.as_ptr(),
        "clone_value must O(1)-alias shared scalar literals without deep copy"
    );

    let workflow: WorkflowSpec = serde_yaml::from_str(
        r#"
manifest: {}
inputs:
  branch_key:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: branch_key }
  big_zero:
    contract: { dtype: float32, shape: [1, 4, 64, 16] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 0.0
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
outputs: {}
components:
  bump:
    implementation: { kind: binding }
    contract: { id: test.branch.bump, version: "1" }
    ports:
      inputs: { x: { dtype: int64, shape: [1] } }
      outputs: { y: { dtype: int64, shape: [1] } }
state: {}
steps:
  - kind: branch
    predicate: branch_key
    cases:
      "1":
        kind: sequence
        steps:
          - kind: invoke
            component: bump
            inputs: { x: seed }
            outputs: { y: local_only }
    default:
      kind: sequence
      steps: []
    outputs:
      merged:
        cases: { "1": local_only }
        default: seed
      untouched_zero:
        cases: { "1": big_zero }
        default: big_zero
"#,
    )?;
    let runtime = super::node_host_tests::test_runtime(workflow);

    struct BumpHost;
    impl WorkflowNodeHost for BumpHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.branch.bump"]
        }
        fn execute_contract_node(&mut self, call: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
            let x = call.values[&call.inputs["x"]].to_vec_i64()?[0];
            call.values.insert(
                call.outputs["y"].clone(),
                Value::from_slice_i64(&[x + 7], &[1])?,
            );
            Ok(true)
        }
    }

    let req =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input("branch_key", Value::from_slice_i64(&[1], &[])?)
            .with_input("seed", Value::from_slice_i64(&[5], &[1])?);
    let mut plan = WorkflowExecutionPlan::new_hosted(&runtime, req, &["test.branch.bump"])?;
    let mut host = BumpHost;
    let (values, _) = plan.execute_retained_with_host(&mut Some(&mut host))?;
    assert_eq!(values["merged"].to_vec_i64()?, vec![12]);
    assert_eq!(values["seed"].to_vec_i64()?, vec![5]);
    assert!(
        !values.contains_key("local_only"),
        "branch-local SSA values must not leak out of Branch"
    );
    assert_eq!(
        values["big_zero"].as_raw_bytes()?.as_ptr(),
        values["untouched_zero"].as_raw_bytes()?.as_ptr(),
        "Branch phi pass-through of untouched large tensor must stay zero-copy"
    );
    Ok(())
}
