//! Ordinary feed edges between independently published recurrences.
use super::*;

mod fixed;

const COPY: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 4,
    device_inputs: 4,
};

fn counter(plugin: &StrictDevicePluginSpec) -> impl Fn() -> usize + use<> {
    let stats = fixed::probe(plugin);
    move || stats().copies
}

fn produce(plan: &ResidentFeedbackSession, head: &ResidentHandle) -> PublishedResidentStep {
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    plan.warmup(reserve(head), &[&feed], &mut loans(plan), 65536)
        .unwrap()
        .publish()
        .unwrap()
}

fn consume(
    plan: &ResidentFeedbackSession,
    head: &ResidentHandle,
    feed: &PluginDeviceTensor,
    expected: f32,
) {
    let step = plan
        .warmup(reserve(head), &[feed], &mut loans(plan), 65536)
        .unwrap()
        .publish()
        .unwrap();
    // B starts at 1. Both additions must see the transferred value.
    assert_eq!(
        plan.stream().readback(&step.outputs[0]).unwrap(),
        (1. + expected).to_ne_bytes()
    );
    let x = step.state.get().get("x").unwrap();
    assert_eq!(
        plan.stream().readback(x).unwrap(),
        (2. + expected).to_ne_bytes()
    );
}

fn shared_plans(plugin: StrictDevicePluginSpec) -> [(ResidentFeedbackSession, ResidentHandle); 2] {
    let (group, spec) = paired_schema(true);
    let (provider, session) = paired_session(plugin, &group);
    std::array::from_fn(|_| {
        let plan = bind_pair(&provider, &session, &spec, true);
        let seed = spec
            .initial(vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())])
            .unwrap();
        let head = plan.start(seed).unwrap();
        (plan, head)
    })
}

#[test]
fn an_ordinary_reader_keeps_the_producers_bank_pinned_until_consumption() {
    let (_dir, plugin) = pair_fixture("edge-share", "feedback-feed");
    let copies = counter(&plugin);
    let [(a, first), (b, second)] = shared_plans(plugin);
    let feed = a.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let mut cycle = a
        .prepare_cycle(first.pin().unwrap().get(), &[&feed], &mut loans(&a), true)
        .unwrap();
    let step = cycle.run(reserve(&first)).unwrap().publish().unwrap();
    let before = copies();
    let edge = b
        .plan_input(1, ResidentFeed::Device(a.stream(), &step.outputs[0]))
        .unwrap();
    assert_eq!(edge.transfer(), ResidentTransfer::Shared { bytes: 4 });
    let staged = edge.stage(Default::default()).unwrap();
    drop(step);
    let ticket = reserve(&first);
    let receipt = ticket.receipt();
    let ResidentCycleRun::Pinned { output: 0, ticket } = cycle.try_run(ticket).unwrap() else {
        panic!("downstream stage must retain the ordinary output")
    };
    assert_eq!(receipt.outcome(), None);
    let input = staged.finish().unwrap();
    assert_eq!(copies(), before);
    consume(&b, &second, &input, 3.);
    drop(input);
    cycle.run(ticket).unwrap().publish().unwrap();
    assert_eq!(first.version().unwrap().epoch(), 2);
    assert_eq!(second.version().unwrap().epoch(), 1);
}

#[test]
fn a_bridge_can_cancel_after_readback_or_outlive_the_producer() {
    let (_a, source) = pair_fixture("edge-a", "feedback-feed");
    let (_b, dest) = pair_fixture("edge-b", "feedback-feed");
    let reads = counter(&source);
    let uploads = counter(&dest);
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(dest, true);
    let step = produce(&a, &first);
    let edge = || {
        b.plan_input(1, ResidentFeed::Device(a.stream(), &step.outputs[0]))
            .unwrap()
    };
    let before = (reads(), uploads());
    assert_eq!(
        edge().transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 4,
            peak_staging_bytes: 4
        }
    );
    for limits in [
        ResidentTransferLimits {
            host_staging: 3,
            ..COPY
        },
        ResidentTransferLimits {
            device_inputs: 3,
            ..COPY
        },
    ] {
        assert!(
            edge()
                .stage(limits)
                .err()
                .unwrap()
                .to_string()
                .contains("4 Host staging bytes")
        );
    }
    assert_eq!((reads(), uploads()), before);
    drop(edge().stage(COPY).unwrap());
    assert_eq!((reads(), uploads()), (before.0 + 1, before.1));
    let staged = edge().stage(COPY).unwrap();
    a.stream().ensure_idle().unwrap();
    b.stream().ensure_idle().unwrap();
    assert_eq!((reads(), uploads()), (before.0 + 2, before.1));
    drop((a, first, step, reads));
    assert_eq!(second.version().unwrap().epoch(), 0);
    let input = staged.finish().unwrap();
    assert_eq!(uploads(), before.1 + 1);
    consume(&b, &second, &input, 3.);
}

#[test]
fn check_compiled_port_and_provenance_before_copying() {
    let (_a, a, first) = fixture("edge-control");
    let (_b, plugin) = pair_fixture("edge-check", "feedback-feed");
    let copies = counter(&plugin);
    let (b, second) = paired_plan(plugin, true);
    let signal = submit(&a, reserve(&first), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    let vector = produce(&b, &second);
    let before = copies();
    let value = &vector.outputs[0];
    for input in [0, 2] {
        assert!(
            b.plan_input(input, ResidentFeed::Device(b.stream(), value))
                .err()
                .unwrap()
                .to_string()
                .contains("ordinary")
        );
    }
    let error = b
        .plan_input(1, ResidentFeed::Device(a.stream(), value))
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("exact source runtime"),
        "{error}"
    );
    // Same dtype and payload, different rank ([1,1] versus [1]).
    let error = b
        .plan_input(1, ResidentFeed::Device(a.stream(), &signal.outputs[0]))
        .err()
        .unwrap();
    assert!(error.to_string().contains("[1, 1]"), "{error}");
    let error = a
        .plan_input(0, ResidentFeed::Device(b.stream(), value))
        .err()
        .unwrap();
    assert!(error.to_string().contains("Int64"), "{error}");
    assert_eq!(copies(), before);
}

#[test]
fn explicit_reshape_pins_the_bank_without_copying_or_changing_the_port() {
    let (_dir, plugin) = pair_fixture("edge-view", "feedback-feed");
    let stats = fixed::probe(&plugin);
    let [(a, first), (b, second)] = shared_plans(plugin);
    let feed = a.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let mut cycle = a
        .prepare_cycle(first.pin().unwrap().get(), &[&feed], &mut loans(&a), true)
        .unwrap();
    let step = cycle.run(reserve(&first)).unwrap().publish().unwrap();
    let before = stats();
    let output = &step.outputs[0];
    for shape in [&[0][..], &[2], &[usize::MAX, 2]] {
        let error = a.stream().reshape_resident(output, shape).err().unwrap();
        assert!(error.to_string().contains("same element count"), "{error}");
    }
    let scalar = a.stream().reshape_resident(output, &[]).unwrap();
    assert!(
        b.plan_input(1, ResidentFeed::Device(a.stream(), &scalar))
            .is_err()
    );
    assert!(
        b.plan_input(1, ResidentFeed::Device(a.stream(), output))
            .is_ok()
    );
    drop(step);
    let ResidentCycleRun::Pinned { output: 0, ticket } = cycle.try_run(reserve(&first)).unwrap()
    else {
        panic!("the scalar view alone must pin the published bank")
    };
    let vector = a.stream().reshape_resident(&scalar, &[1]).unwrap();
    drop(scalar);
    let edge = b
        .plan_input(1, ResidentFeed::Device(a.stream(), &vector))
        .unwrap();
    let staged = edge.stage(Default::default()).unwrap();
    drop(vector);
    let input = staged.finish().unwrap();
    assert_eq!(stats(), before);
    consume(&b, &second, &input, 3.);
    drop(input);
    cycle.run(ticket).unwrap().publish().unwrap();
}

#[test]
fn explicit_reshape_bridges_only_the_checked_payload() {
    let (_a, a, first) = fixture("edge-rank");
    let (_b, plugin) = pair_fixture("edge-vector", "feedback-feed");
    let uploads = counter(&plugin);
    let (b, second) = paired_plan(plugin, true);
    let step = submit(&a, reserve(&first), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    let output = &step.outputs[0];
    let error = b.stream().reshape_resident(output, &[1]).err().unwrap();
    assert!(
        error.to_string().contains("exact source runtime"),
        "{error}"
    );
    assert!(
        b.plan_input(1, ResidentFeed::Device(a.stream(), output))
            .is_err()
    );
    let vector = a.stream().reshape_resident(output, &[1]).unwrap();
    let before = uploads();
    let edge = || {
        b.plan_input(1, ResidentFeed::Device(a.stream(), &vector))
            .unwrap()
    };
    assert!(edge().stage(Default::default()).is_err());
    drop(edge().stage(COPY).unwrap());
    let staged = edge().stage(COPY).unwrap();
    drop((vector, step, a, first));
    assert_eq!(uploads(), before);
    let input = staged.finish().unwrap();
    assert_eq!(uploads(), before + 1);
    consume(&b, &second, &input, 7.);
}

#[test]
fn an_ambiguous_upload_quarantines_only_the_consumer() {
    let (_a, source) = pair_fixture("edge-live", "feedback-feed");
    let (_b, target) = pair_fixture("edge-lost", "feedback-copy-failure");
    let reads = counter(&source);
    let uploads = counter(&target);
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(target, true);
    let step = produce(&a, &first);
    // Both routes pause before a different transfer loses its fence.
    let saved = second.pin().unwrap();
    let shared = b
        .plan_input(
            1,
            ResidentFeed::Device(b.stream(), saved.get().get("x").unwrap()),
        )
        .unwrap()
        .stage(Default::default())
        .unwrap();
    let bridge = || {
        b.plan_input(1, ResidentFeed::Device(a.stream(), &step.outputs[0]))
            .unwrap()
    };
    let paused = bridge().stage(COPY).unwrap();
    let staged = bridge().stage(COPY).unwrap();
    let error = staged.finish().err().unwrap();
    assert!(
        error.to_string().contains("fixture lost completion"),
        "{error}"
    );
    assert!(b.stream().ensure_not_quarantined().is_err());
    let error = b
        .stream()
        .reshape_resident(saved.get().get("x").unwrap(), &[])
        .err()
        .unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let before = (reads(), uploads());
    assert!(shared.finish().is_err());
    assert!(paused.finish().is_err());
    assert!(bridge().stage(COPY).is_err());
    assert_eq!((reads(), uploads()), before);
    assert_eq!(second.version().unwrap().epoch(), 0);
    assert_eq!(
        a.stream().readback(&step.outputs[0]).unwrap(),
        3f32.to_ne_bytes()
    );
    assert_eq!(first.version().unwrap().epoch(), 1);
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_independent_feedback_consumes_a_published_output() {
    let (a, first) = paired_plan(cuda_plugin(), true);
    let (b, second) = paired_plan(cuda_plugin(), true);
    let step = produce(&a, &first);
    let edge = b
        .plan_input(1, ResidentFeed::Device(a.stream(), &step.outputs[0]))
        .unwrap();
    assert!(matches!(edge.transfer(), ResidentTransfer::ViaHost { .. }));
    let staged = edge.stage(COPY).unwrap();
    drop((a, first, step));
    consume(&b, &second, &staged.finish().unwrap(), 3.);
}
