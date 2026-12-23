use super::*;
use crate::{
    DevicePreference, SessionError, SharedWeightGroup, Tensor,
    plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    },
    state::{StateConflict, StateExtent, StateHandle, TensorSlot, WriteOutcome},
};
use nxrt_ir::{Attribute, DataType, DeviceType, Graph, Node, NodeId, static_shape};
use std::path::Path;

// This callback fixture treats the first input as an expectation or fault
// code. The float replacement only increments inside the stream's Flush.
fn build(
    path: &Path,
    group: &SharedWeightGroup,
) -> (Arc<PluginExecutionProvider>, InferenceSession) {
    // SAFETY: this is the local stream-aware C fixture, with two one-element
    // inputs (INT64, FP32) and two one-element FP32 outputs in exactly this order.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path.to_owned(),
            Some("decoder-disposable".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let provider = Arc::new(
        PluginExecutionProvider::new(
            spec,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let control = g.create_named_value("control", DataType::Int64, static_shape([1, 1]));
    let [past, signal, next] = ["past", "signal", "next"]
        .map(|n| g.create_named_value(n, DataType::Float32, static_shape([1, 1])));
    g.add_input(control);
    g.add_input(past);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(control)], vec![signal]);
    cast.attributes.insert("to".into(), Attribute::Int(1));
    g.insert_node(cast);
    g.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(past), Some(signal)],
        vec![next],
    ));
    g.add_output(signal);
    g.add_output(next);
    let session = InferenceSession::builder()
        .model_graph(g, Default::default())
        .device(DevicePreference::Cpu)
        .execution_provider(provider.clone())
        .weight_sharing_group(group)
        .option("optimization", "none")
        .build()
        .unwrap();
    (provider, session)
}

const PORT: GraphStateBinding<'static> = GraphStateBinding {
    slot: "history",
    input: "past",
    output: "next",
};

fn schema(group: &SharedWeightGroup) -> TensorStateSpec {
    TensorStateSpec::new(
        group,
        vec![TensorSlot {
            name: "history".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(1), StateExtent::AtMost(2)],
        }],
    )
    .unwrap()
}

fn seed(spec: &TensorStateSpec) -> TensorState {
    spec.initial(vec![("history", Tensor::from_f32(&[1, 1], &[7.]).unwrap())])
        .unwrap()
}

fn check(pin: &VersionPin<ResidentState>, expected: f32) {
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("history").unwrap().to_vec_f32(), [expected]);
}

fn reserve(head: &StateHandle<ResidentState>) -> WriteTicket<ResidentState> {
    head.reserve(&head.version().unwrap()).unwrap()
}

fn loans(plan: &ResidentFeedbackSession) -> Vec<PluginDeviceAllocation> {
    (0..2).map(|_| plan.stream().allocate(4).unwrap()).collect()
}

fn submit(
    plan: &ResidentFeedbackSession,
    ticket: WriteTicket<ResidentState>,
    control: i64,
) -> PendingResidentStep {
    let input = plan.upload_input(0, &control.to_ne_bytes()).unwrap();
    let mut outputs = loans(plan);
    let mut scratch = vec![plan.stream().allocate(64).unwrap()];
    let pending = plan
        .enqueue(ticket, &[&input], &mut outputs, &mut scratch)
        .unwrap();
    assert!(outputs.is_empty() && scratch.is_empty());
    // This allocation remains in use even after the caller drops its input.
    assert!(input.try_into_allocation().is_err());
    pending
}

#[test]
fn resident_ticket_fences_before_commit_and_recycles_only_unpinned_history() {
    let (_dir, plan, head) = fixture("state");
    let old = head.pin().unwrap();
    let branch = old.fork();
    let input = plan.upload_input(0, &7_i64.to_ne_bytes()).unwrap();
    let warm = plan
        .warmup(reserve(&branch), &[&input], &mut loans(&plan), 0)
        .unwrap();
    assert!(warm.scratch.is_empty());
    drop(warm);
    check(&branch.pin().unwrap(), 7.);
    let pending = submit(&plan, reserve(&head), 7);
    assert_eq!(&head.version().unwrap(), old.version());
    assert!(matches!(
        head.reserve(old.version()),
        Err(StateConflict::Busy)
    ));
    assert!(plan.stream().allocate(4).is_err());
    let step = pending.finish().unwrap();
    assert_eq!(step.outputs().len(), 1);
    assert_eq!(
        plan.stream().readback(&step.outputs()[0]).unwrap(),
        7f32.to_ne_bytes()
    );
    assert_eq!(step.scratch[0].byte_len(), 64);
    check(&head.pin().unwrap(), 7.);
    let committed = step.publish().unwrap();
    check(&committed.state, 8.);
    assert_eq!(committed.scratch[0].byte_len(), 64);
    assert_eq!(
        plan.stream().readback(&committed.outputs[0]).unwrap(),
        7f32.to_ne_bytes()
    );
    check(&branch.pin().unwrap(), 7.);
    let old = old
        .try_into_value()
        .err()
        .expect("fork still shares this state");
    drop(branch);
    let retired = old
        .try_into_value()
        .ok()
        .unwrap()
        .into_values()
        .pop()
        .unwrap();
    let spare = retired.try_into_allocation().ok().unwrap();
    let input = plan.upload_input(0, &8_i64.to_ne_bytes()).unwrap();
    let mut outputs = vec![plan.stream().allocate(4).unwrap(), spare];
    let next = plan
        .enqueue(reserve(&head), &[&input], &mut outputs, &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    check(&next.state, 9.);
    check(&committed.state, 8.);
}

fn fixture(
    label: &str,
) -> (
    impl Drop,
    ResidentFeedbackSession,
    StateHandle<ResidentState>,
) {
    let (dir, path) = crate::plugin_provider::domain_tests::device_fixture(label);
    let group = SharedWeightGroup::new("filter");
    let (provider, session) = build(&path, &group);
    let spec = schema(&group);
    let plan = provider
        .prepare_resident_feedback(&session, &spec, &[PORT])
        .unwrap();
    let head = StateHandle::new(plan.upload(&seed(&spec)).unwrap());
    (dir, plan, head)
}

#[test]
fn cancelled_completion_cannot_abort_the_replacement_writer() {
    let (_dir, plan, head) = fixture("cancel");
    let first = head.version().unwrap();
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let pending = submit(&plan, ticket, 7);
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let replacement = reserve(&head);
    assert!(matches!(
        pending.finish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    replacement.ensure_active().unwrap();
    check(&head.pin().unwrap(), 7.);
    let cancel = replacement.cancellation();
    let ready = submit(&plan, replacement, 7).finish().unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(matches!(
        ready.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    drop(submit(&plan, reserve(&head), 7));
    drop(submit(&plan, reserve(&head), 7).finish().unwrap());
    assert_eq!(head.version().unwrap(), first);
    check(&head.pin().unwrap(), 7.);
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let step = submit(&plan, ticket, 7);
    drop(plan);
    let pin = step.finish().unwrap().publish().unwrap().state;
    check(&pin, 8.);
    assert_eq!(
        cancel.cancel(),
        WriteOutcome::Published(pin.version().clone())
    );
    assert_eq!(head.version().unwrap().epoch(), 1);
}

#[test]
fn provider_failure_fences_disposable_state_and_unproven_completion_quarantines() {
    let (_dir, plan, head) = fixture("failure");
    let version = head.version().unwrap();
    let failed = submit(&plan, reserve(&head), 13);
    assert!(plan.stream().allocate(4).is_err());
    let error = failed.finish().err().expect("Compute must fail");
    assert!(
        error
            .to_string()
            .contains("failed after writing disposable state"),
        "{error}"
    );
    assert_eq!(head.version().unwrap(), version);
    check(&head.pin().unwrap(), 7.);
    let committed = submit(&plan, reserve(&head), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    check(&committed, 8.);

    // The compute error and the fence error must survive a racing veto.
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let pending = submit(&plan, ticket, 14);
    cancel.cancel();
    let error = pending.finish().err().expect("missing fence").to_string();
    assert!(
        error.contains("failed after writing disposable state")
            && error.contains("did not submit resident output"),
        "{error}"
    );
    assert_eq!(&head.version().unwrap(), committed.version());
    let error = plan.stream().allocate(4).err().unwrap().to_string();
    assert!(error.contains("Quarantined"), "{error}");
    assert!(
        committed
            .get()
            .download(&HostTensorAllocator::standalone())
            .is_err()
    );
    drop(reserve(&head));
}

#[test]
fn resident_bindings_check_authority_before_consuming_loans() {
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("authority");
    let group = SharedWeightGroup::new("filter");
    let (provider, session) = build(&path, &group);
    let spec = schema(&group);
    let foreign = schema(&SharedWeightGroup::new("filter"));
    for ports in [
        &[][..],
        &[PORT, PORT],
        &[GraphStateBinding {
            input: "control",
            ..PORT
        }],
    ] {
        assert!(
            provider
                .prepare_resident_feedback(&session, &spec, ports)
                .is_err()
        );
    }
    assert!(
        provider
            .prepare_resident_feedback(&session, &foreign, &[PORT])
            .is_err()
    );
    let bind = || {
        provider
            .prepare_resident_feedback(&session, &spec, &[PORT])
            .unwrap()
    };
    let plan = bind();
    let other = bind();
    assert!(plan.upload(&seed(&foreign)).is_err());
    let wide = spec
        .initial(vec![(
            "history",
            Tensor::from_f32(&[1, 2], &[7., 8.]).unwrap(),
        )])
        .unwrap();
    assert!(plan.upload(&wide).is_err());
    assert!(plan.upload_input(1, &7f32.to_ne_bytes()).is_err());
    let head = StateHandle::new(plan.upload(&seed(&spec)).unwrap());
    let pin = head.pin().unwrap();
    let input = plan.upload_input(0, &7_i64.to_ne_bytes()).unwrap();
    let mut outputs = loans(&plan);
    let mut scratch = vec![plan.stream().allocate(8).unwrap()];
    let old = reserve(&head);
    old.cancellation().cancel();
    assert!(matches!(
        plan.enqueue(old, &[&input], &mut outputs, &mut scratch),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(
        other
            .enqueue(reserve(&head), &[&input], &mut outputs, &mut scratch)
            .is_err()
    );
    assert!(
        plan.enqueue(reserve(&head), &[], &mut outputs, &mut scratch)
            .is_err()
    );
    let last = outputs.pop().unwrap();
    assert!(
        plan.enqueue(reserve(&head), &[&input], &mut outputs, &mut scratch)
            .is_err()
    );
    assert_eq!((outputs.len(), scratch.len()), (1, 1));
    outputs.push(last);
    let pending = plan
        .enqueue(reserve(&head), &[&input], &mut outputs, &mut scratch)
        .unwrap();
    head.revoke();
    assert!(matches!(
        pending.finish(),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
    drop((plan, session, provider, head));
    check(&pin, 7.);
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    let imported = StateHandle::new(other.upload(&host).unwrap());
    check(&imported.pin().unwrap(), 7.);
}

// Graph inputs, outputs and slot bindings deliberately use different orders.
// Compare the same recurrence on the delayed C fixture and optional CUDA EP.
fn paired_feedback(plugin: StrictDevicePluginSpec) {
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, v, v1, x1] = ["x", "v", "v1", "x1"]
        .map(|n| graph.create_named_value(n, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, v]);
    graph.set_outputs(vec![v1, x1]);
    for (a, b, y) in [(v, x, v1), (x, v1, x1)] {
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![y]));
    }
    let group = SharedWeightGroup::new("paired-feedback");
    let spec = TensorStateSpec::new(
        &group,
        ["x", "v"]
            .map(|name| TensorSlot {
                name: name.into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(1)],
            })
            .into(),
    )
    .unwrap();
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(&group)
        .option("optimization", "none")
        .build()
        .unwrap();
    let plan = provider
        .prepare_resident_feedback(
            &session,
            &spec,
            &[
                GraphStateBinding {
                    slot: "v",
                    input: "v",
                    output: "v1",
                },
                GraphStateBinding {
                    slot: "x",
                    input: "x",
                    output: "x1",
                },
            ],
        )
        .unwrap();
    let seed = spec
        .initial(vec![
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
            ("x", Tensor::from_f32(&[1], &[1.]).unwrap()),
        ])
        .unwrap();
    let head = StateHandle::new(plan.upload(&seed).unwrap());
    let mut x = 1.;
    let mut v = 2.;
    let mut warm = plan
        .warmup(reserve(&head), &[], &mut loans(&plan), 65536)
        .unwrap();
    let mut scratch = std::mem::take(&mut warm.scratch);
    drop(warm);
    let mut outputs = loans(&plan);
    for _ in 0..8 {
        let original = head.pin().unwrap();
        let pending = plan
            .enqueue(reserve(&head), &[], &mut outputs, &mut scratch)
            .unwrap();
        let step = pending.finish().unwrap();
        assert_eq!(original.version(), &head.version().unwrap());
        assert!(step.outputs().is_empty());
        scratch = step.publish().unwrap().scratch;
        v += x;
        x += v;
        outputs.extend(
            original
                .try_into_value()
                .ok()
                .unwrap()
                .into_values()
                .into_iter()
                .rev()
                .map(|t| t.try_into_allocation().ok().unwrap()),
        );
    }
    // No Host reads between steps. The fixture rejects extra transfers.
    let pin = head.pin().unwrap();
    assert_eq!(pin.version().epoch(), 8);
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("x").unwrap().to_vec_f32(), [x]);
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [v]);
}

#[test]
fn paired_history_uses_one_ticket_across_reversed_ports() {
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("pair");
    // SAFETY: local C callback implements this exact two-scalar Device profile.
    let plugin = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some("feedback-pair".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    paired_feedback(plugin);
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_paired_history_reuses_fenced_outputs() {
    let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH").expect("set NXRT_CUDA_PLUGIN_PATH");
    // SAFETY: the hardware runner supplies the matching first-party CUDA image.
    let plugin = unsafe {
        StrictDevicePluginSpec::new(
            std::fs::canonicalize(path).unwrap(),
            None,
            "cuda_ep",
            DeviceType::Cuda,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    paired_feedback(plugin);
}
