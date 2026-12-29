//! A tensor accumulator and two opaque histories share one interpreter turn.
use super::{weights::sum_graph, *};
use nxrt_engine::{
    GeneratePrompt, GenerateRequest, GenerationBoundary, GenerationControl,
    PipelineGenerateRequest, ProcessorAllocationScope, managed::ManagedWorkflow,
};
use nxrt_model_io::Value;
use nxrt_session::HostTensorAllocator;

fn workflow() -> anyhow::Result<WorkflowSpec> {
    Ok(serde_yaml::from_str(
        r#"
inputs:
  seed:
    contract: {dtype: float32, shape: [1,1,1,2]}
    role: {kind: opaque}
    source: {kind: application, name: seed}
  increment:
    contract: {dtype: float32, shape: [1,1,1,2]}
    role: {kind: opaque}
    source: {kind: application, name: increment}
  query:
    contract: {dtype: float32, shape: [1,2,1,2]}
    role: {kind: opaque}
    source: {kind: application, name: query}
  again:
    contract: {dtype: bool, shape: []}
    role: {kind: opaque}
    source: {kind: literal}
    required: false
    default: true
  count:
    contract: {dtype: int64, shape: []}
    role: {kind: opaque}
    source: {kind: literal}
    required: false
    default: 2
outputs:
  average:
    contract: {dtype: float32, shape: [1,2,1,2]}
    role: tensor
    stage: pre_adapter
components:
  sum:
    implementation: {kind: graph}
    ports:
      inputs:
        current: {dtype: float32, shape: [1,1,1,2]}
        delta: {dtype: float32, shape: [1,1,1,2]}
      outputs: {total: {dtype: float32, shape: [1,1,1,2]}}
  populate: {implementation: {kind: graph}}
  inspect: {implementation: {kind: graph}}
state:
  accumulator:
    contract: {dtype: float32, shape: [1,1,1,2]}
    scope: session
    initializer: seed
    recurrence: {kind: invariant}
    management: runtime
    release_boundary: session
slot_groups:
  history:
    recovery: {branch_access: allowed}
    binding:
      slots:
        left:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            populate: {input: a, successor: a_out}
            inspect: {input: bank}
        right:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            populate: {input: b, successor: b_out}
steps:
  - kind: loop
    continue_when: again
    max_iterations: count
    carried: [{cell: accumulator, next: updated}]
    steps:
      - {kind: invoke, component: sum, inputs: {current: accumulator, delta: increment}, outputs: {total: updated}}
      - {kind: invoke, component: populate, inputs: {x: updated}, outputs: {z: biased}}
  - {kind: invoke, component: inspect, inputs: {query: query}, outputs: {result: observed}}
  - {kind: emit, value: observed, output: average, mode: replace}
"#,
    )?)
}

#[test]
fn managed_package_session_requires_a_successor_to_continue() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::workflow_carries_session_state;
    let mut spec = workflow()?;
    spec.state.clear();
    assert!(workflow_carries_session_state(&spec));
    for group in spec.slot_groups.values_mut() {
        for slot in group.binding.slots.values_mut() {
            for binding in slot.bindings.values_mut() {
                binding.successor = None;
            }
        }
    }
    assert!(!workflow_carries_session_state(&spec));
    Ok(())
}

#[path = "workflow/package.rs"]
mod package;

fn bind(w: &WorkflowSpec, owner: &KvOwner) -> anyhow::Result<ManagedWorkflow> {
    bind_reader(w, owner, reader_session(owner.clone())?)
}

fn bind_reader(
    w: &WorkflowSpec,
    owner: &KvOwner,
    reader: InvocationSession,
) -> anyhow::Result<ManagedWorkflow> {
    let add = InferenceSession::from_graph_with_provider(
        sum_graph()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        std::path::Path::new("."),
        Arc::new(CpuExecutionProvider::new()?),
        None,
    )?;
    ManagedWorkflow::bind(
        w.view(),
        BTreeMap::from([
            ("populate".into(), pair(owner)?),
            ("inspect".into(), reader),
        ]),
        BTreeMap::from([("sum".into(), add)]),
        HostTensorAllocator::standalone(),
        ProcessorAllocationScope::standalone(4 * 1024 * 1024),
    )
}

fn request(delta: f32) -> anyhow::Result<PipelineGenerateRequest> {
    Ok(
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
            .with_input("seed", Value::from_slice_f32(&[0.; 2], &[1, 1, 1, 2])?)
            .with_input(
                "increment",
                Value::from_slice_f32(&[delta; 2], &[1, 1, 1, 2])?,
            )
            .with_input("query", Value::from_slice_f32(&[0.; 4], &[1, 2, 1, 2])?),
    )
}

#[test]
fn tensor_workflows_can_leave_a_collection_unbound_but_cannot_route_it_as_a_tensor()
-> anyhow::Result<()> {
    let owner = KvOwner::dense(16.try_into()?);
    let mut spec = workflow()?;
    let mut program = bind_reader(&spec, &owner, collections::collection_reader(&owner)?)?;
    let mut state = program.start(&[])?;
    let first = program.run_tensors(&mut state, request(1.)?.inputs)?;
    assert_eq!(first["average"].to_vec_f32()?, [1.5; 4]);

    let nxrt_metadata::WorkflowStep::Invoke { outputs, .. } = &mut spec.steps[1] else {
        unreachable!()
    };
    let value = outputs.remove("result").unwrap();
    outputs.insert("trace".into(), value);
    let error = bind_reader(&spec, &owner, collections::collection_reader(&owner)?)
        .err()
        .unwrap();
    assert!(error.to_string().contains("trace"), "{error:#}");
    Ok(())
}

#[test]
fn mixed_workflow_runs_the_authored_loop_and_commits_once() -> anyhow::Result<()> {
    let store = pool(64)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    let spec = workflow()?;
    let mut program = bind(&spec, &owner)?;
    let mut state = program.start(&[])?;
    let first = program.run_tensors(&mut state, request(1.)?.inputs)?;
    assert_eq!(first["average"].to_vec_f32()?, [1.5; 4]);
    assert_eq!(state.turn(), 1);
    let mut branch = program.fork(&state)?;
    let live = store.live_page_counts()?;
    let control = GenerationControl::new().with_checkpoint(|at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            anyhow::bail!("test fails after both private writes")
        }
        Ok(())
    });
    let error = program
        .run(&mut state, request(10.)?.with_generation_control(control))
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("both private writes"),
        "{error:#}"
    );
    assert_eq!(state.turn(), 1);
    assert_eq!(store.live_page_counts()?, live);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let error = program
        .run(&mut state, request(10.)?.with_generation_control(control))
        .err()
        .unwrap();
    assert!(error.is::<nxrt_engine::GenerationCancelled>(), "{error:#}");
    assert_eq!(state.turn(), 1);
    assert_eq!(store.live_page_counts()?, live);
    // The aborted turn must have advanced neither the tensor carry nor KV.
    let second = program.run(&mut state, request(2.)?)?;
    assert_eq!(second["average"].to_vec_f32()?, [3.25; 4]);
    assert_eq!(state.turn(), 2);
    let forked = program.run(&mut branch, request(3.)?)?;
    assert_eq!(forked["average"].to_vec_f32()?, [4.; 4]);
    let mut separate = program.start(&[])?;
    assert_eq!(
        program.run(&mut separate, request(2.)?)?["average"].to_vec_f32()?,
        [3.; 4]
    );
    drop((state, branch, separate));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn capacity_failure_in_second_iteration_discards_private_pages() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(3.try_into()?, Arc::new(store.clone()));
    let mut program = bind(&workflow()?, &owner)?;
    let mut state = program.start(&[])?;
    program.run(&mut state, request(1.)?)?;
    let live = store.live_page_counts()?;
    let error = program.run(&mut state, request(2.)?).err().unwrap();
    assert!(format!("{error:#}").contains("capacity"), "{error:#}");
    assert_eq!(state.turn(), 1);
    assert_eq!(store.live_page_counts()?, live);
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn output_validation_failure_aborts_all_slots() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut spec = workflow()?;
    spec.outputs.get_mut("average").unwrap().contract.dtype = "int64".into();
    let mut program = bind(&spec, &owner)?;
    let mut state = program.start(&[])?;
    let error = program.run(&mut state, request(1.)?).err().unwrap();
    let reason = format!("{error:#}");
    assert!(
        reason.contains("observed") && reason.contains("expected int64"),
        "{reason}"
    );
    assert_eq!(state.turn(), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn managed_state_rejects_multiple_logical_requests() -> anyhow::Result<()> {
    let owner = KvOwner::dense(8.try_into()?);
    let mut spec = workflow()?;
    spec.inputs.get_mut("query").unwrap().contract.batch_layout =
        nxrt_metadata::BatchLayout::RequestAligned { axis: 1 };
    let mut program = bind(&spec, &owner)?;
    let mut state = program.start(&[])?;
    let error = program.run(&mut state, request(1.)?).err().unwrap();
    assert!(
        format!("{error:#}").contains("one logical request"),
        "{error:#}"
    );
    assert_eq!(state.turn(), 0);
    Ok(())
}

#[test]
fn managed_workflow_refuses_ambiguous_ownership_and_wrong_ports() -> anyhow::Result<()> {
    let owner = KvOwner::dense(16.try_into()?);
    let mut spec = workflow()?;
    spec.slot_groups
        .get_mut("history")
        .unwrap()
        .recovery
        .branch_access = nxrt_metadata::BranchAccess::Denied;
    let mut a = bind(&spec, &owner)?;
    let mut b = bind(&spec, &owner)?;
    let mut state = a.start(&[])?;
    let error = b
        .plan_handoff(&mut state)
        .err()
        .expect("missing committed carry");
    assert!(
        error
            .to_string()
            .contains("session tensor cell \"accumulator\"")
    );
    assert!(a.fork(&state).is_err());
    assert!(a.fork_for_promotion(&state).is_err());
    assert!(a.checkpoint(&state).is_err());
    let mut denied = a.start(&[])?;
    a.run(&mut denied, request(1.)?)?;
    let refusal = denied.into_checkpoint().err().unwrap();
    let (mut denied, error) = refusal.into_parts();
    assert!(error.to_string().contains("branch_access"), "{error:#}");
    assert_eq!(denied.turn(), 1);
    let next = a.run(&mut denied, request(2.)?)?;
    assert_eq!(next["average"].to_vec_f32()?, [3.25; 4]);
    assert!(a.fork(&denied).is_err());
    assert!(
        a.attempt(&mut state, NonZeroUsize::MIN, GenerationControl::new())
            .is_err()
    );
    assert!(b.run(&mut state, request(1.)?).is_err());
    assert!(
        a.run(&mut state, request(1.)?.with_session_id("other"))
            .is_err()
    );
    assert_eq!(state.turn(), 0);
    let nxrt_metadata::WorkflowStep::Invoke { outputs, .. } = &mut spec.steps[1] else {
        unreachable!()
    };
    let value = outputs.remove("result").unwrap();
    outputs.insert("missing".into(), value);
    let err = bind(&spec, &owner).err().unwrap();
    assert!(format!("{err:#}").contains("missing"), "{err:#}");
    Ok(())
}

#[path = "workflow/branch.rs"]
mod branch;

#[path = "workflow/attempt.rs"]
mod attempt;
