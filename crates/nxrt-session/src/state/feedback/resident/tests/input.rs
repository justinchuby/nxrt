//! Ordinary feed edges between independently published recurrences.
use super::*;

const COPY: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 4,
    device_inputs: 4,
};

fn counter(plugin: &StrictDevicePluginSpec) -> impl Fn() -> usize + use<> {
    // SAFETY: pair_fixture builds this image locally. Its no-argument C
    // accessor returns size_t and we retain the image for every call.
    let image = unsafe { libloading::Library::new(plugin.spec().library()).unwrap() };
    move || unsafe {
        image
            .get::<unsafe extern "C" fn() -> usize>(b"fixture_feedback_copies\0")
            .unwrap()()
    }
}

fn produce(plan: &ResidentFeedbackSession, head: &ResidentHandle) -> PublishedResidentStep {
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    plan.warmup(reserve(head), &[&feed], &mut loans(plan), 65536)
        .unwrap()
        .publish()
        .unwrap()
}

fn consume(plan: &ResidentFeedbackSession, head: &ResidentHandle, feed: &PluginDeviceTensor) {
    let step = plan
        .warmup(reserve(head), &[feed], &mut loans(plan), 65536)
        .unwrap()
        .publish()
        .unwrap();
    // A starts at 1 with feed 2 and publishes 3. B starts at 1, so
    // its ordinary result is 1 + 3 and its replacement is 1 + 4.
    assert_eq!(
        plan.stream().readback(&step.outputs[0]).unwrap(),
        4f32.to_ne_bytes()
    );
    let x = step.state.get().get("x").unwrap();
    assert_eq!(plan.stream().readback(x).unwrap(), 5f32.to_ne_bytes());
}

#[test]
fn an_ordinary_reader_keeps_the_producers_bank_pinned_until_consumption() {
    let (_dir, plugin) = pair_fixture("edge-share", "feedback-feed");
    let copies = counter(&plugin);
    let (group, spec) = paired_schema(true);
    let (provider, session) = paired_session(plugin, &group);
    let a = bind_pair(&provider, &session, &spec, true);
    let b = bind_pair(&provider, &session, &spec, true);
    let seed = spec
        .initial(vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())])
        .unwrap();
    let (first, second) = (a.start(&seed).unwrap(), b.start(&seed).unwrap());
    let feed = a.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let mut cycle = a
        .prepare_cycle(first.pin().unwrap().get(), &[&feed], &mut loans(&a), true)
        .unwrap();
    let step = cycle.run(reserve(&first)).unwrap().publish().unwrap();
    let before = copies();
    let edge = b.plan_input(1, a.stream(), &step.outputs[0]).unwrap();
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
    consume(&b, &second, &input);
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
    let edge = || b.plan_input(1, a.stream(), &step.outputs[0]).unwrap();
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
    consume(&b, &second, &input);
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
            b.plan_input(input, b.stream(), value)
                .err()
                .unwrap()
                .to_string()
                .contains("ordinary")
        );
    }
    let error = b.plan_input(1, a.stream(), value).err().unwrap();
    assert!(
        error.to_string().contains("exact source runtime"),
        "{error}"
    );
    // Same dtype and payload, different rank ([1,1] versus [1]).
    let error = b
        .plan_input(1, a.stream(), &signal.outputs[0])
        .err()
        .unwrap();
    assert!(error.to_string().contains("[1, 1]"), "{error}");
    let error = a.plan_input(0, b.stream(), value).err().unwrap();
    assert!(error.to_string().contains("Int64"), "{error}");
    assert_eq!(copies(), before);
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
        .plan_input(1, b.stream(), saved.get().get("x").unwrap())
        .unwrap()
        .stage(Default::default())
        .unwrap();
    let bridge = || b.plan_input(1, a.stream(), &step.outputs[0]).unwrap();
    let paused = bridge().stage(COPY).unwrap();
    let staged = bridge().stage(COPY).unwrap();
    let error = staged.finish().err().unwrap();
    assert!(
        error.to_string().contains("fixture lost completion"),
        "{error}"
    );
    assert!(b.stream().ensure_not_quarantined().is_err());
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
    let edge = b.plan_input(1, a.stream(), &step.outputs[0]).unwrap();
    assert!(matches!(edge.transfer(), ResidentTransfer::ViaHost { .. }));
    let staged = edge.stage(COPY).unwrap();
    drop((a, first, step));
    consume(&b, &second, &staged.finish().unwrap());
}
