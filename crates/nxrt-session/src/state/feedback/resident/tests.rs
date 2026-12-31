use super::*;
use crate::{
    DevicePreference, InferenceSession, PluginExecutionProvider, SessionError, SharedWeightGroup,
    Tensor,
    plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    },
    state::{StateConflict, StateExtent, TensorSlot, WriteOutcome},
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

fn check(pin: &ResidentPin, expected: f32) {
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("history").unwrap().to_vec_f32(), [expected]);
}

fn reserve(head: &ResidentHandle) -> ResidentTicket {
    head.reserve(&head.version().unwrap()).unwrap()
}

fn loans(plan: &ResidentFeedbackSession) -> Vec<PluginDeviceAllocation> {
    (0..2).map(|_| plan.stream().allocate(4).unwrap()).collect()
}

fn submit(
    plan: &ResidentFeedbackSession,
    ticket: ResidentTicket,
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
fn ordinary_uploads_share_the_feedback_stream_staging_buffer() {
    let (_dir, plan, _head) = fixture("state");
    assert_eq!(plan.stream().trim_host_staging().unwrap(), 0);
    let inputs = [7_i64, 8].map(|value| plan.upload_input(0, &value.to_ne_bytes()).unwrap());
    assert!(plan.stream().trim_host_staging().unwrap() >= 8);
    assert_eq!(plan.stream().trim_host_staging().unwrap(), 0);
    for (input, value) in inputs.iter().zip([7_i64, 8]) {
        assert_eq!(plan.stream().readback(input).unwrap(), value.to_ne_bytes());
    }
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
    assert_eq!(step.scratch[0].byte_len(), 64);
    check(&head.pin().unwrap(), 7.);
    let committed = step
        .publish_with_decision(|candidate| {
            assert_eq!(candidate.output_count(), 1);
            candidate.with_readback(0, 4, |bytes| assert_eq!(bytes, 7f32.to_ne_bytes()))?;
            assert_eq!(head.version().unwrap(), *old.version());
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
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

fn fixture(label: &str) -> (impl Drop, ResidentFeedbackSession, ResidentHandle) {
    let (dir, path) = crate::plugin_provider::domain_tests::device_fixture(label);
    let group = SharedWeightGroup::new("filter");
    let (provider, session) = build(&path, &group);
    let spec = schema(&group);
    let plan = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap()
        .prepare_feedback(&spec, &[PORT])
        .unwrap();
    let head = plan.start(seed(&spec)).unwrap();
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
    assert_eq!(
        std::thread::spawn(move || cancel.cancel()).join().unwrap(),
        WriteOutcome::Aborted
    );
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
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    for ports in [
        &[][..],
        &[PORT, PORT],
        &[GraphStateBinding {
            input: "control",
            ..PORT
        }],
    ] {
        assert!(program.prepare_feedback(&spec, ports).is_err());
    }
    assert!(program.prepare_feedback(&foreign, &[PORT]).is_err());
    let bind = || program.prepare_feedback(&spec, &[PORT]).unwrap();
    let plan = bind();
    let other = bind();
    assert!(plan.start(seed(&foreign)).is_err());
    let wide = spec
        .initial(vec![(
            "history",
            Tensor::from_f32(&[1, 2], &[7., 8.]).unwrap(),
        )])
        .unwrap();
    assert!(plan.start(wide).is_err());
    assert!(plan.upload_input(1, &7f32.to_ne_bytes()).is_err());
    let head = plan.start(seed(&spec)).unwrap();
    let pin = head.pin().unwrap();
    let unrelated = schema(&group);
    let outside = program.prepare_feedback(&unrelated, &[PORT]).unwrap();
    let reset = outside.upload_seed(seed(&unrelated)).unwrap();
    let error = reserve(&head).publish(reset).unwrap_err();
    assert!(
        error.to_string().contains("foreign resident state"),
        "{error}"
    );
    assert_eq!(head.version().unwrap(), *pin.version());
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
    let imported = other.start(host).unwrap();
    check(&imported.pin().unwrap(), 7.);
}

// Graph inputs, outputs and slot bindings deliberately use different orders.
// Compare the same recurrence on the delayed C fixture and optional CUDA EP.
fn paired_plan(
    plugin: StrictDevicePluginSpec,
    feed: bool,
) -> (ResidentFeedbackSession, ResidentHandle) {
    let (group, spec) = paired_schema(feed);
    let (provider, session) = paired_session(plugin, &group);
    let plan = bind_pair(&provider, &session, &spec, feed);
    let mut seed = vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())];
    if !feed {
        seed.insert(0, ("v", Tensor::from_f32(&[1], &[2.]).unwrap()));
    }
    let head = plan.start(spec.initial(seed).unwrap()).unwrap();
    (plan, head)
}

fn paired_session(
    plugin: StrictDevicePluginSpec,
    group: &SharedWeightGroup,
) -> (Arc<PluginExecutionProvider>, InferenceSession) {
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let session = InferenceSession::builder()
        .model_graph(paired_graph(), Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(group)
        .build()
        .unwrap();
    (provider, session)
}

fn paired_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, v, v1, x1] = ["x", "v", "v1", "x1"]
        .map(|n| graph.create_named_value(n, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, v]);
    graph.set_outputs(vec![v1, x1]);
    for (a, b, y) in [(v, x, v1), (x, v1, x1)] {
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![y]));
    }
    graph
}

fn paired_schema(feed: bool) -> (SharedWeightGroup, TensorStateSpec) {
    let group = SharedWeightGroup::new("paired-feedback");
    let spec = TensorStateSpec::new(
        &group,
        ["x", "v"]
            .into_iter()
            .take(if feed { 1 } else { 2 })
            .map(|name| TensorSlot {
                name: name.into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(1)],
            })
            .collect(),
    )
    .unwrap();
    (group, spec)
}

fn bind_pair(
    provider: &PluginExecutionProvider,
    session: &InferenceSession,
    spec: &TensorStateSpec,
    feed: bool,
) -> ResidentFeedbackSession {
    session
        .resident_program()
        .unwrap()
        .require_owner(provider)
        .unwrap()
        .prepare_feedback(
            spec,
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
            ][usize::from(feed)..],
        )
        .unwrap()
}

mod growth;
mod handoff;
mod input;
mod publication;

fn paired_feedback(plugin: StrictDevicePluginSpec) {
    let (plan, head) = paired_plan(plugin, false);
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
        let branch = original.fork();
        let pending = plan
            .enqueue(reserve(&head), &[], &mut outputs, &mut scratch)
            .unwrap();
        let step = pending.finish().unwrap();
        assert_eq!(original.version(), &head.version().unwrap());
        let published = step.publish().unwrap();
        assert!(published.outputs.is_empty());
        scratch = published.scratch;
        v += x;
        x += v;
        let original = original
            .try_into_value()
            .err()
            .expect("a branch still owns the prior pair");
        drop(branch);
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

fn pair_fixture(label: &str, name: &str) -> (impl Drop, StrictDevicePluginSpec) {
    let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        label,
        "plugin_fixed_feedback.c",
    );
    // SAFETY: local C callback implements this exact two-scalar Device profile.
    let plugin = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some(name.into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    (dir, plugin)
}

#[test]
fn captured_dispatch_pins_outputs_through_independent_work() {
    let (_dir, plugin) = pair_fixture("pending-capture", "feedback-feed");
    let (session, head) = paired_plan(plugin, true);
    let stream = session.stream();
    let pin = head.pin().unwrap();
    let feed = session.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let dispatch = session
        .plan
        .resolve_resident(None)
        .unwrap()
        .prepare_dispatch(
            stream,
            [pin.get().get("x").unwrap(), &feed].map(Ok),
            &mut vec![stream.allocate(4).unwrap(), stream.allocate(4).unwrap()],
            &mut vec![],
        )
        .unwrap();
    let mut sequence = stream.prepare_fixed_sequence(&mut [dispatch]).unwrap();
    drop(feed);
    sequence
        .run_with_recording_during(&mut nxrt_ep_api::abi::FixedRecording::Initial, || {})
        .unwrap();
    assert!(sequence.is_captured());
    sequence.refill_input(0, 1, &5f32.to_ne_bytes()).unwrap();
    let mut observed = false;
    sequence
        .run_during(|| {
            let error = stream.allocate(4).err().unwrap();
            assert!(error.to_string().contains("PendingDispatch"), "{error}");
            observed = true;
        })
        .unwrap();
    assert!(observed);
    // The second Add only completes at Flush.
    assert_eq!(sequence.readback(0, 1).unwrap(), 7f32.to_ne_bytes());
    sequence.refill_input(0, 1, &(-1f32).to_ne_bytes()).unwrap();
    let error = sequence
        .run_during(|| panic!("failed launch cannot run Host work"))
        .unwrap_err();
    assert!(
        error.to_string().contains("fixture replay error"),
        "{error}"
    );
    assert!(sequence.readback(0, 1).is_err());
    assert!(stream.allocate(4).is_ok());
}

#[test]
fn paired_history_uses_one_ticket_across_reversed_ports() {
    let (_dir, plugin) = pair_fixture("pair", "feedback-pair");
    paired_feedback(plugin);
}

fn paired_wrapper() -> Graph {
    // The fixture implements the two additions for both source and
    // cached execution. Replace the first with an embedded partition.
    let mut cached = paired_graph();
    cached.set_opset_import("com.microsoft", 1);
    let first = cached.topological_order().unwrap()[0];
    {
        let mut node = cached.node_mut(first);
        node.set_op_type("EPContext");
        node.set_domain("com.microsoft");
        node.attributes_mut()
            .insert("embed_mode".into(), Attribute::Int(1));
        node.attributes_mut()
            .insert("source".into(), Attribute::String(b"fixture".to_vec()));
        node.attributes_mut().insert(
            "ep_cache_context".into(),
            Attribute::String(b"add".to_vec()),
        );
    }
    cached
}

fn check_paired_publication(
    provider: &PluginExecutionProvider,
    session: &InferenceSession,
    spec: &TensorStateSpec,
    restored: bool,
) {
    let cover = session
        .heterogeneous_plan()
        .expect("one whole Device region");
    assert_eq!(cover.partitions.len(), 1);
    assert!(cover.partitions[0].is_compiled_device());
    assert!(cover.transfers.is_empty());
    assert_eq!(cover.partitions[0].nodes.len(), session.graph().num_nodes());
    assert_eq!(
        crate::epcontext_cache::has_context(session.graph()),
        restored
    );
    if restored {
        assert!(crate::hetero::validate_device_source(session.graph(), provider).is_err());
    }
    assert!(std::ptr::eq(
        session.resident_program().unwrap().source(),
        session.graph()
    ));
    let plan = bind_pair(provider, session, spec, false);
    let seed = spec
        .initial(vec![
            ("x", Tensor::from_f32(&[1], &[1.]).unwrap()),
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
        ])
        .unwrap();
    let head = plan.start(seed).unwrap();
    let step = plan
        .warmup(reserve(&head), &[], &mut loans(&plan), 65536)
        .unwrap();
    assert_eq!(head.version().unwrap().epoch(), 0);
    step.publish().unwrap();
    let state = head.pin().unwrap();
    assert_eq!(state.version().epoch(), 1);
    let host = state
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [3.]);
    assert_eq!(host.get("x").unwrap().to_vec_f32(), [4.]);
}

#[test]
fn embedded_feedback_requires_the_exact_target_and_source_before_publication() {
    let (_dir, plugin) = pair_fixture("embedded-pair", "validate-pair");
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let (group, spec) = paired_schema(false);
    let build = || {
        InferenceSession::builder()
            .model_graph(paired_graph(), Default::default())
            .execution_provider(provider.clone())
            .weight_sharing_group(&group)
    };
    let resources =
        crate::SessionResources::from(crate::ExecutionProviderOrder::new(provider.clone()))
            .ep_context_resolver(|_, _| {
                panic!("ambiguous configuration must not read an artifact")
            });
    let error = resources
        .builder()
        .model_graph(paired_graph(), Default::default())
        .build_with_embedded_ep_context(&[], None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("two context sources"), "{error}");
    let encode = |g: &Graph| nxrt_loader::encode_model(&nxrt_loader::Model::new(g)).unwrap();
    let bytes = encode(&paired_wrapper());
    let reject = |wrapper: &[u8], info, reason: &str| {
        let error = build()
            .build_with_embedded_ep_context(wrapper, info)
            .err()
            .expect("rejected artifact must not run the source");
        assert!(error.to_string().contains(reason), "{error}");
    };
    reject(&bytes, Some("gpu:8"), "unsupported target");
    reject(
        &bytes,
        Some("callback-error"),
        "injected validation failure",
    );
    reject(
        &bytes,
        Some("future-result"),
        "unknown compiled model compatibility verdict 99",
    );
    reject(&bytes, Some("defer"), "validator unavailable");
    reject(&bytes, Some(" "), "nonempty");
    reject(&bytes, Some("bad\0data"), "without NUL");
    let claimed = |values: &[&str]| {
        let graph = paired_wrapper();
        let mut model = nxrt_loader::Model::new(&graph);
        for value in values {
            model
                .metadata
                .metadata_props
                .push((crate::epcontext::COMPATIBILITY.into(), (*value).into()));
        }
        nxrt_loader::encode_model(&model).unwrap()
    };
    reject(&claimed(&["gpu:8"]), None, "unsupported target");
    reject(&claimed(&[" "]), None, "nonempty");
    reject(&claimed(&[" gpu:7 ", " gpu:7 "]), None, "duplicate");
    reject(&claimed(&["gpu:8"]), Some(" gpu:7 "), "conflicts");
    reject(&claimed(&[" gpu:7 "]), Some("gpu:7"), "conflicts");
    let mut reordered = paired_wrapper();
    reordered.set_outputs(reordered.outputs().iter().copied().rev().collect());
    reject(&encode(&reordered), None, "input/output contract");
    reject(&encode(&paired_graph()), None, "EPContext");
    let mut external = paired_wrapper();
    let first = external.topological_order().unwrap()[0];
    external
        .node_mut(first)
        .attributes_mut()
        .insert("embed_mode".into(), Attribute::Int(0));
    reject(&encode(&external), None, "embed_mode=1");
    external
        .node_mut(first)
        .attributes_mut()
        .insert("embed_mode".into(), Attribute::Int(2));
    reject(&encode(&external), None, "embed_mode=1");
    let mut nested = paired_wrapper();
    let parent = nested.topological_order().unwrap()[1];
    nested.set_subgraph(parent, "branch", external);
    assert!(crate::epcontext::require_embedded(&nested).is_err());
    let error = build()
        .ep_context_cache_dir(".")
        .build_with_embedded_ep_context(&bytes, None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("disk caching"), "{error}");
    // This validator rejects validation after any CreateEp call. The
    // preceding errors must leave the same plugin available for the retry.
    let session = build()
        .build_with_embedded_ep_context(&bytes, Some(" gpu:7 "))
        .unwrap();
    drop(bytes);
    check_paired_publication(&provider, &session, &spec, true);
}

#[test]
fn replan_requires_a_clean_device_decline_and_host_authorization() {
    let (_dir, plugin) = pair_fixture("replan-pair", "validate-pair");
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let (group, spec) = paired_schema(false);
    let strict =
        crate::SessionResources::from(crate::ExecutionProviderOrder::new(provider.clone()))
            .weight_sharing_group(&group);
    let resources = strict
        .clone()
        .replan_incompatible_ep_context(|_| panic!("only an explicit mismatch can replan"));
    let build = |resources: &crate::SessionResources| {
        resources
            .builder()
            .model_graph(paired_graph(), Default::default())
    };
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&paired_wrapper())).unwrap();
    let error = build(&resources)
        .build_with_embedded_ep_context(&bytes, Some("gpu:8"))
        .err()
        .unwrap();
    assert!(error.to_string().contains("unsupported target"), "{error}");
    let candidates = |policy: &crate::SessionResources, wrapper: Vec<u8>, info: &'static str| {
        policy.clone().ep_context_candidates(move |_, _| {
            let first = Ok(Some(crate::EmbeddedEpContext {
                wrapper: wrapper.clone(),
                compatibility: Some(info.to_owned()),
            }));
            Ok(Box::new(std::iter::once(first).chain(
                std::iter::once_with(|| {
                    panic!("only an approved incompatibility may read the next member")
                }),
            )))
        })
    };
    let error = build(&candidates(&strict, bytes.clone(), "gpu:8"))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("unsupported target"), "{error}");
    let select = |wrapper, info| candidates(&resources, wrapper, info);
    for (claim, reason) in [
        ("callback-error", "injected validation failure"),
        (
            "future-result",
            "unknown compiled model compatibility verdict 99",
        ),
        ("defer", "validator unavailable"),
        (" ", "nonempty"),
    ] {
        let error = build(&select(bytes.clone(), claim)).build().err().unwrap();
        assert!(error.to_string().contains(reason), "{error}");
    }
    let mut wrong = paired_wrapper();
    wrong.set_outputs(wrong.outputs().iter().copied().rev().collect());
    let error = build(&select(
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&wrong)).unwrap(),
        "gpu:8",
    ))
    .build()
    .err()
    .unwrap();
    assert!(
        error.to_string().contains("input/output contract"),
        "{error}"
    );
    let denied = resources
        .clone()
        .ep_context_resolver(|_, _| Err("untrusted wrapper".into()));
    let error = build(&denied).build().err().unwrap();
    assert!(error.to_string().contains("untrusted wrapper"), "{error}");
    let mismatch = select(bytes.clone(), "gpu:8").replan_incompatible_ep_context(|info| {
        assert_eq!(info, "gpu:8");
        Err("compiler disabled".into())
    });
    let error = build(&mismatch).build().err().unwrap();
    assert!(error.to_string().contains("compiler disabled"), "{error}");
    // After an authorized decline, a delivery failure is still fatal.
    // Exhaustion alone would allow the source to run.
    let second_denied = resources
        .clone()
        .ep_context_candidates({
            let wrapper = bytes.clone();
            move |_, _| {
                Ok(Box::new(
                    [
                        Ok(Some(crate::EmbeddedEpContext {
                            wrapper: wrapper.clone(),
                            compatibility: Some("gpu:8".into()),
                        })),
                        Err("second candidate denied".into()),
                    ]
                    .into_iter(),
                ))
            }
        })
        .replan_incompatible_ep_context(|claim| {
            assert_eq!(claim, "gpu:8");
            Ok(())
        });
    let error = build(&second_denied).build().err().unwrap();
    assert!(
        error.to_string().contains("second candidate denied"),
        "{error}"
    );
    // The same image rejects validation after any CreateEp. An advisory
    // preference to recompile is still a positive compatibility verdict.
    let session = build(&select(bytes, "prefer")).build().unwrap();
    check_paired_publication(&provider, &session, &spec, true);
}

#[test]
fn explicit_device_context_keeps_source_ports_and_exports_the_whole_claim() {
    for (label, wrapper) in [("export-pair", false), ("source-wrapper", true)] {
        let (_dir, plugin) = pair_fixture(
            label,
            if wrapper {
                "feedback-pair"
            } else {
                "emit-pair"
            },
        );
        let dir = plugin.spec().library().parent().unwrap();
        let output = dir.join("plugin_ctx.onnx");
        let spec = if wrapper {
            plugin.spec().clone()
        } else {
            plugin
                .spec()
                .with_ep_context_options(true, Some(&output))
                .unwrap()
        };
        let provider = Arc::new(
            PluginExecutionProvider::new(
                spec,
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            )
            .unwrap(),
        );
        let (group, state) = paired_schema(false);
        let graph = if wrapper {
            paired_wrapper()
        } else {
            paired_graph()
        };
        let session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(provider.clone())
            .weight_sharing_group(&group)
            .build()
            .unwrap();
        check_paired_publication(&provider, &session, &state, wrapper);
        if wrapper {
            assert!(!output.exists());
        } else {
            let bytes = std::fs::read(&output).unwrap();
            let mut cached = nxrt_loader::load_model_bytes(&bytes, &Default::default()).unwrap();
            crate::epcontext_cache::restore_boundary(&graph, &mut cached).unwrap();
            assert_eq!(cached.num_nodes(), 1);
            assert!(crate::epcontext_cache::has_context(&cached));
        }
    }
}

#[test]
fn explicit_device_context_requires_a_write_but_optional_cache_keeps_running() {
    for optional in [false, true] {
        let (_dir, plugin) = pair_fixture("failed-export", "emit-pair");
        let dir = plugin.spec().library().parent().unwrap();
        let invalid = dir.join("file").join("export.onnx");
        std::fs::write(dir.join("file"), b"not a directory").unwrap();
        let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
        let provider = Arc::new(if optional {
            PluginExecutionProvider::new(plugin, cpu)
                .unwrap()
                .with_ep_context_cache_target(&invalid)
                .unwrap()
        } else {
            PluginExecutionProvider::new(
                plugin
                    .spec()
                    .with_ep_context_options(true, Some(&invalid))
                    .unwrap(),
                cpu,
            )
            .unwrap()
        });
        let (group, state) = paired_schema(false);
        let built = InferenceSession::builder()
            .model_graph(paired_graph(), Default::default())
            .execution_provider(provider.clone())
            .weight_sharing_group(&group)
            .build();
        if optional {
            check_paired_publication(&provider, &built.unwrap(), &state, false);
        } else {
            let error = built.err().unwrap().to_string();
            assert!(error.contains("write plugin EPContext model"), "{error}");
        }
        assert!(!invalid.exists());
    }
}

#[test]
fn session_device_context_exports_serializable_source_from_a_whole_region() {
    let (_dir, plugin) = pair_fixture("session-export", "feedback-pair");
    let dir = plugin.spec().library().parent().unwrap();
    let output = dir.join("session_ctx.onnx");
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let (group, state) = paired_schema(false);
    let session = InferenceSession::builder()
        .model_graph(paired_graph(), Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(&group)
        .option("ep.context_enable", "1")
        .option("ep.context_file_path", output.to_str().unwrap())
        .build()
        .unwrap();
    check_paired_publication(&provider, &session, &state, false);
    session.export_ep_context(&output, &[]).unwrap();
    let bytes = std::fs::read(output).unwrap();
    let source = nxrt_loader::load_model_bytes(&bytes, &Default::default()).unwrap();
    assert_eq!(source.num_nodes(), 2);
    assert!(source.nodes().values().all(|node| node.op_type == "Add"));
}

#[test]
fn capture_stage_round_trips_only_accepted_device_compilation() {
    let make_provider = |plugin: StrictDevicePluginSpec| {
        Arc::new(
            PluginExecutionProvider::new(
                plugin,
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            )
            .unwrap(),
        )
    };
    let (_producer_dir, plugin) = pair_fixture("capture-source", "emit-pair");
    let producer = make_provider(plugin);
    let (group, spec) = paired_schema(false);
    let (send, recv) = std::sync::mpsc::channel();
    let configured =
        crate::SessionResources::from(crate::ExecutionProviderOrder::new(producer.clone()))
            .weight_sharing_group(&group)
            .ep_context_resolver(|_, _| Ok(None))
            .capture_ep_context(move |identity, artifact| {
                send.send((identity, artifact)).unwrap();
                Ok(())
            });
    let build = || {
        configured
            .builder()
            .model_graph(paired_graph(), Default::default())
    };
    let mut reserved = paired_graph();
    reserved.model_metadata_props = Arc::from([nxrt_ir::onnx::StringStringEntryProto {
        key: crate::epcontext::COMPATIBILITY.into(),
        value: " gpu:7 ".into(),
    }]);
    let error = configured
        .builder()
        .model_graph(reserved, Default::default())
        .build()
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("reserved EPContext key"),
        "{error}"
    );
    let error = build().ep_context_cache_dir(".").build().err().unwrap();
    assert!(error.to_string().contains("disk caching"), "{error}");
    let error = build()
        .warmup(vec![crate::WarmupShape {
            input_name: "unknown".into(),
            shape: vec![1],
        }])
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("unknown"), "{error}");
    let error = build()
        .load_limits(crate::OnnxLoadLimits {
            binary_bytes: 1.try_into().unwrap(),
            ..Default::default()
        })
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("binary_bytes"), "{error}");
    assert!(recv.try_recv().is_err());

    let session = build().build().unwrap();
    let (id, artifact) = recv.try_recv().unwrap();
    assert_eq!(
        id,
        crate::compute_stage_fingerprint(&paired_graph(), &Default::default()).unwrap()
    );
    assert_eq!(artifact.compatibility.as_deref(), Some(" gpu:7 "));
    check_paired_publication(&producer, &session, &spec, false);
    assert!(recv.try_recv().is_err());
    drop(session);

    let (_consumer_dir, plugin) = pair_fixture("capture-restore", "validate-whole-pair");
    let consumer = make_provider(plugin);
    let (fresh_group, fresh_spec) = paired_schema(false);
    let session =
        crate::SessionResources::from(crate::ExecutionProviderOrder::new(consumer.clone()))
            .weight_sharing_group(&fresh_group)
            .ep_context_resolver(move |graph, weights| {
                assert_eq!(crate::compute_stage_fingerprint(graph, weights)?, id);
                Ok(Some(crate::EmbeddedEpContext {
                    wrapper: artifact.wrapper.clone(),
                    compatibility: artifact.compatibility.clone(),
                }))
            })
            .capture_ep_context(|_, _| panic!("a restore must not emit another artifact"))
            .builder()
            .model_graph(paired_graph(), Default::default())
            .build()
            .unwrap();
    check_paired_publication(&consumer, &session, &fresh_spec, true);
}

#[test]
fn requested_capture_propagates_missing_context_and_sink_failure() {
    for (name, reason) in [
        ("feedback-pair", "did not produce"),
        ("emit-pair", "rejected export"),
    ] {
        let (_dir, plugin) = pair_fixture(name, name);
        let provider = Arc::new(
            PluginExecutionProvider::new(
                plugin,
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            )
            .unwrap(),
        );
        let error = crate::SessionResources::from(crate::ExecutionProviderOrder::new(provider))
            .capture_ep_context(|_, _| Err("rejected export".into()))
            .builder()
            .model_graph(paired_graph(), Default::default())
            .build()
            .err()
            .unwrap();
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn cold_device_region_publishes_the_accepted_context_and_exact_compatibility() {
    use crate::epcontext_cache::{EpContextDiskCache, restore_boundary};
    let (_dir, plugin) = pair_fixture("emit-context", "emit-pair");
    let cache = EpContextDiskCache::new(plugin.spec().library().parent().unwrap());
    let (group, spec) = paired_schema(false);
    let graph = paired_graph();
    let key = crate::compute_model_fingerprint(&graph, &Default::default(), plugin.spec()).unwrap();
    let entry = cache.entry(&key);
    let provider = Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
        )
        .unwrap(),
    );
    let session = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(&group)
        .ep_context_cache_dir(cache.root())
        .build()
        .unwrap();
    check_paired_publication(&provider, &session, &spec, false);
    let bytes = std::fs::read(&entry.ctx_onnx_path).unwrap();
    let mut wrapper = nxrt_loader::load_model_bytes(&bytes, &Default::default()).unwrap();
    restore_boundary(&graph, &mut wrapper).unwrap();
    assert_eq!(wrapper.num_nodes(), 1);
    assert!(crate::epcontext_cache::has_context(&wrapper));
    assert_eq!(
        std::fs::read_to_string(&entry.compat_path).unwrap(),
        " gpu:7 "
    );
    assert!(
        cache
            .load_group_manifest(group.group_id())
            .unwrap()
            .is_some()
    );
}

#[test]
fn cached_feedback_runs_on_matching_hardware_and_rebuilds_on_mismatch() {
    use crate::epcontext_cache::{EpContextDiskCache, publish_context};
    for (info, hit) in [
        (" gpu:7 ", true),
        ("gpu:8", false),
        ("callback-error", false),
    ] {
        let (_dir, plugin) = pair_fixture("context-pair", "validate-pair");
        let cache = EpContextDiskCache::new(plugin.spec().library().parent().unwrap());
        let (group, spec) = paired_schema(false);
        let graph = paired_graph();
        let key =
            crate::compute_model_fingerprint(&graph, &Default::default(), plugin.spec()).unwrap();
        let entry = cache.entry(&key);
        let cached = paired_wrapper();
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&cached)).unwrap();
        let writer = entry.try_read().unwrap().try_replace().unwrap();
        publish_context(&entry.ctx_onnx_path, &bytes, Some(info)).unwrap();
        drop(writer);

        let provider = Arc::new(
            PluginExecutionProvider::new(
                plugin,
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            )
            .unwrap(),
        );
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .weight_sharing_group(&group)
            .ep_context_cache_dir(cache.root())
            .build()
            .unwrap();
        // The fixture never emits a replacement. Only a successful reload
        // keeps the wrapper and publishes it in the shared group manifest.
        assert_eq!(entry.ctx_onnx_path.exists(), hit, "{info}");
        assert_eq!(
            cache
                .load_group_manifest(group.group_id())
                .unwrap()
                .is_some(),
            hit
        );
        check_paired_publication(&provider, &session, &spec, hit);
    }
}

fn mlx_plugin() -> StrictDevicePluginSpec {
    use crate::plugin_interop::PluginHardwareDevice;
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the trusted MLX plugin path");
    // SAFETY: the hardware runner selects a matching trusted first-party
    // image. Device mode supplies the invocation fence and owns the arrays.
    unsafe {
        StrictDevicePluginSpec::new(
            std::fs::canonicalize(&path).unwrap(),
            None,
            "mlx",
            DeviceType::Mlx,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(
                PluginHardwareDevice::new(nxrt_api::OrtHardwareDeviceType_GPU, 0x106b, 0),
            )),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap()
}

#[test]
#[ignore = "requires Metal, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_opaque_whole_program_keeps_host_io_explicit() {
    let (group, _) = paired_schema(false);
    let (provider, mut session) = paired_session(mlx_plugin(), &group);
    // The standard factory has no governed cut contract, even though
    // this hardware also supports Host-accessible array storage.
    let error = provider.with_mixed_device_placement(0).err().unwrap();
    assert!(error.to_string().contains("governed strict static"));
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(plan.partitions[0].device.device_type, DeviceType::Mlx);
    for value in [1., -3., 1.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let v = Tensor::from_f32(&[1], &[2.]).unwrap();
        let (outputs, io) = crate::plugin_interop::PluginDeviceIo::measure(|| {
            session.run(&[("x", &x), ("v", &v)]).unwrap()
        });
        assert_eq!(outputs[0].to_vec_f32(), [2. + value]);
        assert_eq!(outputs[1].to_vec_f32(), [2. + 2. * value]);
        assert_eq!((io.upload.calls, io.upload.bytes), (2, 8));
        assert_eq!((io.readback.calls, io.readback.bytes), (2, 8));
        assert_eq!(io.local.calls, 0);
        assert_eq!(io.flush.calls, 1);
    }
}

#[test]
#[ignore = "requires Metal, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_history_without_intermediate_readback() {
    // Two scalar uploads seed the state, eight publications stay resident,
    // and only the final snapshot reads the pair back.
    let (_, io) = crate::plugin_interop::PluginDeviceIo::measure(|| paired_feedback(mlx_plugin()));
    assert_eq!((io.upload.calls, io.upload.bytes), (2, 8));
    assert_eq!((io.readback.calls, io.readback.bytes), (2, 8));
    assert_eq!(io.local.calls, 0);
    // Completion at the end of a forward provides no ordering guarantee
    // between submissions sharing an unfinished stream.
    let (plan, head) = paired_plan(mlx_plugin(), false);
    let mut outputs = loans(&plan);
    let refusal = plan
        .prepare_cycle(head.pin().unwrap().get(), &[], &mut outputs, false)
        .err()
        .expect("MLX has no ordered multi-call contract");
    assert!(
        refusal.to_string().contains("certified ordered"),
        "{refusal}"
    );
    assert_eq!(outputs.len(), 2);
}

fn cuda_plugin() -> StrictDevicePluginSpec {
    let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH").expect("set NXRT_CUDA_PLUGIN_PATH");
    // SAFETY: the hardware runner supplies the matching first-party CUDA image.
    unsafe {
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
    .unwrap()
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_paired_history_reuses_fenced_outputs() {
    paired_feedback(cuda_plugin());
}

fn cycle_history(plugin: StrictDevicePluginSpec, capture: bool, expected: usize) {
    let (plan, head) = paired_plan(plugin, false);
    let seed = head.pin().unwrap();
    let fork = seed.fork();
    let mut cycle = plan
        .prepare_cycle(seed.get(), &[], &mut loans(&plan), capture)
        .unwrap();
    // A prepared reader also holds the original destination, even after
    // the fork drops and no version pin is left.
    let reader = plan
        .plan
        .resolve_resident(None)
        .unwrap()
        .prepare_dispatch(
            plan.stream(),
            [seed.get().get("x").unwrap(), seed.get().get("v").unwrap()].map(Ok),
            &mut loans(&plan),
            &mut Vec::new(),
        )
        .unwrap();
    drop(seed);
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let first = cycle.run(ticket).unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(
        cycle
            .run(reserve(&head))
            .err()
            .unwrap()
            .to_string()
            .contains("still pinned")
    );
    assert!(matches!(
        first.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    // Retry A -> B. Direction must not have advanced on the aborted call.
    cycle.run(reserve(&head)).unwrap().publish().unwrap();
    assert_eq!(head.version().unwrap().epoch(), 1);
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let ResidentCycleRun::Pinned { output: 0, ticket } = cycle.try_run(ticket).unwrap() else {
        panic!("fork must protect the first bank")
    };
    drop(fork);
    let ResidentCycleRun::Pinned { ticket, .. } = cycle.try_run(ticket).unwrap() else {
        panic!("prepared reader still owns the first bank")
    };
    assert_eq!(cycle.captured_count(), expected.min(1));
    assert_eq!(receipt.outcome(), None);
    assert!(matches!(
        head.reserve(ticket.base().version()),
        Err(StateConflict::Busy)
    ));
    drop(reader);
    cycle.run(ticket).unwrap().publish().unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(head.version().unwrap()))
    );
    let (mut x, mut v) = (11., 7.);
    for _ in 2..8 {
        cycle.run(reserve(&head)).unwrap().publish().unwrap();
        v += x;
        x += v;
    }
    assert_eq!(cycle.captured_count(), expected);
    let pin = head.pin().unwrap();
    assert_eq!(pin.version().epoch(), 8);
    drop((cycle, head, plan));
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("x").unwrap().to_vec_f32(), [x]);
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [v]);
}

#[test]
fn pinned_cycle_can_diverge_with_independent_loans_on_the_same_attempt() {
    let (_dir, plugin) = pair_fixture("branch", "feedback-pair");
    let (plan, parent) = paired_plan(plugin, false);
    let fork = parent.pin().unwrap().fork();
    let mut cycle = plan
        .prepare_cycle(parent.pin().unwrap().get(), &[], &mut loans(&plan), true)
        .unwrap();
    cycle.run(reserve(&parent)).unwrap().publish().unwrap();

    // The fork reads A. Its destination B belongs to the parent.
    let ticket = reserve(&fork);
    let receipt = ticket.receipt();
    let ResidentCycleRun::Pinned { ticket, .. } = cycle.try_run(ticket).unwrap() else {
        panic!("parent must keep its committed bank")
    };
    let ready = plan
        .enqueue(ticket, &[], &mut loans(&plan), &mut Vec::new())
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(receipt.outcome(), None);
    ready.publish().unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(fork.version().unwrap()))
    );

    // A is now free. The original cycle can run B -> A without rebinding.
    assert_eq!(cycle.captured_count(), 1);
    cycle.run(reserve(&parent)).unwrap().publish().unwrap();
    assert_eq!(cycle.captured_count(), 2);
    let host = HostTensorAllocator::standalone();
    for (head, x, v) in [(parent, 11., 7.), (fork, 4., 3.)] {
        let state = head.pin().unwrap().get().download(&host).unwrap();
        assert_eq!(state.get("x").unwrap().to_vec_f32(), [x]);
        assert_eq!(state.get("v").unwrap().to_vec_f32(), [v]);
    }
}

#[test]
fn cycle_rejects_uncertified_calls_incomplete_mappings_and_unrelated_banks() {
    let (_dir, plan, head) = fixture("uncertified");
    let mut outputs = loans(&plan);
    let input = plan.upload_input(0, &7_i64.to_ne_bytes()).unwrap();
    let error = plan
        .prepare_cycle(head.pin().unwrap().get(), &[&input], &mut outputs, true)
        .err()
        .unwrap();
    assert!(error.to_string().contains("certified ordered"));
    assert_eq!(outputs.len(), 2);
    check(&head.pin().unwrap(), 7.);

    let (_dir, plugin) = pair_fixture("pair-admission", "feedback-feed");
    let (plan, head) = paired_plan(plugin, false);
    let seed = head.pin().unwrap();
    for pairs in [
        &[][..],
        &[(0, 1), (0, 0)],
        &[(0, 1), (1, 1)],
        &[(2, 0)],
        &[(0, 2)],
    ] {
        let dispatch = plan
            .plan
            .resolve_resident(None)
            .unwrap()
            .prepare_dispatch(
                plan.stream(),
                [seed.get().get("x").unwrap(), seed.get().get("v").unwrap()].map(Ok),
                &mut loans(&plan),
                &mut Vec::new(),
            )
            .unwrap();
        assert!(
            plan.stream()
                .prepare_fixed_feedback(dispatch, pairs, true)
                .is_err()
        );
    }
    let mut cycle = plan
        .prepare_cycle(seed.get(), &[], &mut loans(&plan), true)
        .unwrap();
    // A normal dispatch on this same plan and version lineage uses fresh
    // storage. A capture must never silently reuse either stale bank.
    plan.enqueue(reserve(&head), &[], &mut loans(&plan), &mut Vec::new())
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    let error = cycle.try_run(reserve(&head)).err().unwrap();
    assert!(error.to_string().contains("complete input bank"));
    assert_eq!(cycle.captured_count(), 0);
    assert_eq!(head.version().unwrap().epoch(), 1);
}

#[test]
fn captured_banks_follow_actual_base_and_wait_for_readers() {
    let (_dir, plugin) = pair_fixture("capture", "feedback-pair");
    cycle_history(plugin, true, 2);
}

#[test]
fn retirement_preserves_snapshots_and_does_not_recapture() {
    for steps in 1..=2 {
        let (_dir, plugin) = pair_fixture("retire", "feedback-pair");
        let (plan, head) = paired_plan(plugin, false);
        let mut cycle = plan
            .prepare_cycle(head.pin().unwrap().get(), &[], &mut loans(&plan), true)
            .unwrap();
        for _ in 0..steps {
            cycle.run(reserve(&head)).unwrap().publish().unwrap();
        }
        let pin = head.pin().unwrap();
        let pending = plan
            .enqueue(reserve(&head), &[], &mut loans(&plan), &mut Vec::new())
            .unwrap();
        let error = cycle.retire_captures().unwrap_err();
        assert!(error.to_string().contains("PendingDispatch"), "{error}");
        assert_eq!(cycle.captured_count(), steps);
        drop(pending.finish().unwrap());
        assert_eq!(cycle.retire_captures().unwrap(), steps);
        assert_eq!(cycle.retire_captures().unwrap(), 0);
        cycle.run(reserve(&head)).unwrap().publish().unwrap();
        assert_eq!(cycle.captured_count(), 0);
        let host = HostTensorAllocator::standalone();
        for (state, expected) in [
            (pin, if steps == 1 { 4. } else { 11. }),
            (head.pin().unwrap(), if steps == 1 { 11. } else { 29. }),
        ] {
            let snapshot = state.get().download(&host).unwrap();
            assert_eq!(snapshot.get("x").unwrap().to_vec_f32(), [expected]);
        }
    }
}

#[test]
fn declined_and_disabled_capture_keep_fixed_feedback() {
    for (label, mode, capture) in [
        ("decline", "feedback-decline", true),
        ("disabled", "feedback-pair", false),
    ] {
        let (_dir, plugin) = pair_fixture(label, mode);
        cycle_history(plugin, capture, 0);
    }
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH with graph capture"]
fn cuda_fixed_feedback_captures_both_directions() {
    cycle_history(cuda_plugin(), true, 2);
}

#[test]
fn fixed_feedback_refill_and_submission_failure_preserve_the_head() {
    for (label, control) in [("replay-error", -1f32), ("replay-flush", -2f32)] {
        let (_dir, plugin) = pair_fixture(label, "feedback-feed");
        let (plan, head) = paired_plan(plugin, true);
        let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
        let mut cycle = plan
            .prepare_cycle(head.pin().unwrap().get(), &[&feed], &mut loans(&plan), true)
            .unwrap();
        assert!(cycle.refill_input(0, &5f32.to_ne_bytes()).is_err());
        assert!(cycle.refill_input(1, &5f32.to_ne_bytes()).is_err());
        drop(feed);
        let first = cycle.run(reserve(&head)).unwrap().publish().unwrap();
        assert_eq!(
            plan.stream().readback(&first.outputs[0]).unwrap(),
            3f32.to_ne_bytes()
        );
        // The ordinary output is common to both directions.
        let ticket = reserve(&head);
        let cancel = ticket.cancellation();
        let ResidentCycleRun::Pinned { output: 0, ticket } = cycle.try_run(ticket).unwrap() else {
            panic!("ordinary output must remain pinned")
        };
        drop(first);
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(matches!(
            cycle.try_run(ticket),
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        assert_eq!(cycle.captured_count(), 1);
        cycle.refill_input(1, &5f32.to_ne_bytes()).unwrap();
        let second = cycle.run(reserve(&head)).unwrap().publish().unwrap();
        assert_eq!(
            plan.stream().readback(&second.outputs[0]).unwrap(),
            9f32.to_ne_bytes()
        );
        drop(second);
        assert_eq!(cycle.captured_count(), 2);
        let previous = head.version().unwrap();
        // A sibling on the same runtime wants to write back to the
        // parent's current bank. A lost fence must supersede contention.
        let sibling = head.pin().unwrap().fork();
        let input = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
        let mut other = plan
            .prepare_cycle(
                sibling.pin().unwrap().get(),
                &[&input],
                &mut loans(&plan),
                false,
            )
            .unwrap();
        other.run(reserve(&sibling)).unwrap().publish().unwrap();
        cycle.refill_input(1, &control.to_ne_bytes()).unwrap();
        let ticket = reserve(&head);
        let receipt = ticket.receipt();
        let error = cycle.try_run(ticket).err().unwrap().to_string();
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert!(error.contains("fixture replay error"), "{error}");
        assert_eq!(
            error.contains("fixture replay fence failed"),
            control == -2.,
            "{error}"
        );
        assert_eq!(head.version().unwrap(), previous);
        assert!(cycle.run(reserve(&head)).is_err());
        let blocked = other.try_run(reserve(&sibling));
        // Even a sibling without a graph must not acknowledge retirement
        // after the runtime has lost proof of completion.
        let retired = other.retire_captures();
        if control == -2. {
            assert!(retired.unwrap_err().to_string().contains("Quarantined"));
            assert!(blocked.err().unwrap().to_string().contains("Quarantined"));
            assert!(plan.stream().allocate(4).is_err());
        } else {
            assert_eq!(retired.unwrap(), 0);
            assert!(matches!(
                blocked,
                Ok(ResidentCycleRun::Pinned { output: 1, .. })
            ));
            let pin = head.pin().unwrap();
            assert_eq!(
                plan.stream().readback(pin.get().get("x").unwrap()).unwrap(),
                13f32.to_ne_bytes()
            );
        }
    }
}
