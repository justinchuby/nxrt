//! Two independently captured recurrences exchange ordinary frames.
use super::*;
use crate::plugin_interop::PluginDeviceIo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) copies: usize,
    allocations: usize,
    local_copies: usize,
    from: usize,
    to: usize,
}

pub(super) fn probe(plugin: &StrictDevicePluginSpec) -> impl Fn() -> Stats + use<> {
    // SAFETY: pair_fixture builds this local image. Its accessor writes five
    // uintptr_t values and retains no pointer. No addresses are dereferenced.
    let image = unsafe { libloading::Library::new(plugin.spec().library()).unwrap() };
    move || {
        let mut data = [0usize; 5];
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_feedback_stats\0")
                .unwrap()(data.as_mut_ptr());
        }
        let [copies, allocations, from, to, local_copies] = data;
        Stats {
            copies,
            allocations,
            local_copies,
            from,
            to,
        }
    }
}

fn cycle(
    plan: &ResidentFeedbackSession,
    head: &ResidentHandle,
    value: f32,
) -> ResidentFeedbackCycle {
    let feed = plan.upload_input(1, &value.to_ne_bytes()).unwrap();
    plan.prepare_cycle(head.pin().unwrap().get(), &[&feed], &mut loans(plan), true)
        .unwrap()
}

fn pipeline(
    source: StrictDevicePluginSpec,
    target: Option<StrictDevicePluginSpec>,
    observe: impl Fn(),
) {
    let direct = target.is_none();
    let [(a, first), (b, second)] = match target {
        Some(target) => [paired_plan(source, true), paired_plan(target, true)],
        None => shared_plans(source),
    };
    let mut upstream = cycle(&a, &first, 2.);
    let mut downstream = cycle(&b, &second, 0.);
    let (mut x, mut y) = (1f32, 1f32);
    for _ in 0..8 {
        let frame = upstream.run(reserve(&first)).unwrap().publish().unwrap();
        let (copied, io) = PluginDeviceIo::measure(|| {
            downstream
                .try_refill_from_device(1, a.stream(), &frame.outputs[0])
                .unwrap()
        });
        assert_eq!(io.local.calls, u64::from(direct));
        assert_eq!(io.local.bytes, 4 * u64::from(direct));
        assert_eq!(io.upload.calls + io.readback.calls + io.local.failures, 0);
        assert_eq!(copied, direct);
        if copied {
            drop(frame);
        } else {
            let staged = downstream
                .stage_refill_via_host(1, a.stream(), &frame.outputs[0], 4)
                .unwrap();
            drop(frame);
            a.stream().ensure_idle().unwrap();
            b.stream().ensure_idle().unwrap();
            staged.finish().unwrap();
        }
        a.stream().ensure_idle().unwrap();
        b.stream().ensure_idle().unwrap();
        observe();
        let result = downstream.run(reserve(&second)).unwrap().publish().unwrap();
        let feature = x + 2.;
        x += feature;
        let expected = y + feature;
        y += expected;
        assert_eq!(
            b.stream().readback(&result.outputs[0]).unwrap(),
            expected.to_ne_bytes()
        );
    }
    assert_eq!(
        (upstream.captured_count(), downstream.captured_count()),
        (2, 2)
    );
    for (plan, head, expected) in [(&a, &first, x), (&b, &second, y)] {
        let pin = head.pin().unwrap();
        assert_eq!(pin.version().epoch(), 8);
        assert_eq!(
            plan.stream().readback(pin.get().get("x").unwrap()).unwrap(),
            expected.to_ne_bytes()
        );
    }
}

#[test]
fn scoped_decisions_share_the_feed_workspace_across_veto_and_replay() {
    let (_dir, plugin) = pair_fixture("inspect-refill", "feedback-feed");
    let stats = probe(&plugin);
    let (plan, head) = paired_plan(plugin, true);
    let mut cycle = cycle(&plan, &head, 0.);
    let mut x = 1f32;
    let mut workspace = None;
    for (feed, publish) in [(2f32, false), (2., true), (3., true), (1., true)] {
        cycle.refill_input(1, &feed.to_ne_bytes()).unwrap();
        let address = stats().from;
        assert_eq!(*workspace.get_or_insert(address), address);
        let base = head.version().unwrap();
        let expected = x + feed;
        let result = cycle
            .run(reserve(&head))
            .unwrap()
            .publish_with_decision(|candidate| {
                candidate.with_readback(0, 4, |bytes| {
                    assert_eq!(bytes.as_ptr().addr(), address);
                    assert_eq!(bytes, expected.to_ne_bytes());
                })?;
                Ok(if publish {
                    StateDecision::Publish
                } else {
                    StateDecision::Abort
                })
            })
            .unwrap();
        assert_eq!(result.is_some(), publish);
        if publish {
            x += expected;
        } else {
            assert_eq!(head.version().unwrap(), base);
        }
    }
    assert_eq!(cycle.captured_count(), 2);
    assert_eq!(head.version().unwrap().epoch(), 3);
    assert_eq!(
        plan.stream()
            .readback(head.pin().unwrap().get().get("x").unwrap())
            .unwrap(),
        x.to_ne_bytes()
    );
}

#[test]
fn repeated_refills_reuse_the_host_workspace_and_both_captured_banks() {
    use std::cell::Cell;
    let (_a, source) = pair_fixture("fixed-source", "feedback-feed");
    let (_b, target) = pair_fixture("fixed-target", "feedback-feed");
    let reads = probe(&source);
    let writes = probe(&target);
    let previous = Cell::new(None);
    pipeline(source, Some(target), || {
        let (a, b) = (reads(), writes());
        assert_eq!((a.local_copies, b.local_copies), (0, 0));
        assert_ne!(a.to, 0);
        assert_eq!(a.to, b.from, "upload directly from the readback range");
        if let Some((old_a, old_b)) = previous.replace(Some((a, b))) {
            assert_eq!(
                a,
                Stats {
                    copies: old_a.copies + 1,
                    ..old_a
                }
            );
            // One diagnostic output read and one new input upload.
            assert_eq!(
                b,
                Stats {
                    copies: old_b.copies + 2,
                    ..old_b
                }
            );
        }
    });
}

#[test]
fn one_local_copy_per_frame_reuses_both_fixed_endpoints() {
    let (_dir, plugin) = pair_fixture("fixed-local", "feedback-feed");
    let stats = probe(&plugin);
    let previous = std::cell::Cell::new(None);
    pipeline(plugin, None, || {
        let now = stats();
        assert_ne!(now.from, now.to);
        if let Some(old) = previous.replace(Some(now)) {
            // One diagnostic read and one Device copy. No new allocations.
            assert_eq!(
                now,
                Stats {
                    copies: old.copies + 2,
                    local_copies: old.local_copies + 1,
                    ..old
                }
            );
        } else {
            // Two seeds, two ordinary inputs and the first Device copy.
            assert_eq!(now.copies, 5);
            assert_eq!(now.local_copies, 1);
        }
    });
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_two_captured_cycles_exchange_frames() {
    pipeline(cuda_plugin(), Some(cuda_plugin()), || {});
    pipeline(cuda_plugin(), None, || {});
}

#[test]
fn local_decline_leaves_the_old_feed_and_allows_explicit_host_staging() {
    let (_dir, plugin) = pair_fixture("local-decline", "feedback-no-local");
    let stats = probe(&plugin);
    let [(a, first), (b, second)] = shared_plans(plugin);
    let mut cycle = cycle(&b, &second, 7.);
    let frame = produce(&a, &first);
    let value = &frame.outputs[0];
    let before = stats();
    assert!(!cycle.try_refill_from_device(1, a.stream(), value).unwrap());
    assert_eq!(stats(), before);
    let old = cycle.run(reserve(&second)).unwrap().publish().unwrap();
    assert_eq!(
        b.stream().readback(&old.outputs[0]).unwrap(),
        8f32.to_ne_bytes()
    );
    drop(old);
    cycle
        .stage_refill_via_host(1, a.stream(), value, 4)
        .unwrap()
        .finish()
        .unwrap();
    let next = cycle.run(reserve(&second)).unwrap().publish().unwrap();
    assert_eq!(
        b.stream().readback(&next.outputs[0]).unwrap(),
        12f32.to_ne_bytes()
    );
}

#[test]
fn lost_local_copy_quarantines_both_endpoints_and_never_retries() {
    let (_dir, plugin) = pair_fixture("local-fail", "feedback-read-failure");
    let stats = probe(&plugin);
    let (plan, head) = paired_plan(plugin, true);
    let mut cycle = cycle(&plan, &head, 7.);
    let source = plan.upload_input(1, &3f32.to_ne_bytes()).unwrap();
    let (err, io) = PluginDeviceIo::measure(|| {
        cycle
            .try_refill_from_device(1, plan.stream(), &source)
            .unwrap_err()
    });
    assert_eq!(
        (io.local.calls, io.local.failures, io.local.bytes),
        (1, 1, 4)
    );
    assert!(err.to_string().contains("fixture lost completion"), "{err}");
    assert_eq!(stats().copies, 4);
    assert!(
        source.try_into_allocation().is_err(),
        "quarantine retains the source"
    );
    assert!(plan.stream().ensure_not_quarantined().is_err());
    assert!(cycle.run(reserve(&head)).is_err());
    assert_eq!(head.version().unwrap().epoch(), 0);
}

#[test]
fn rejection_and_cancellation_preserve_the_old_feed_and_both_heads() {
    let (_a, source) = pair_fixture("refill-check", "feedback-feed");
    let (_b, target) = pair_fixture("refill-keep", "feedback-feed");
    let reads = probe(&source);
    let writes = probe(&target);
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(target, true);
    let frame = produce(&a, &first);
    let feature = &frame.outputs[0];
    let feed = b.upload_input(1, &8f32.to_ne_bytes()).unwrap();
    let mut cycle = b
        .prepare_cycle(second.pin().unwrap().get(), &[&feed], &mut loans(&b), true)
        .unwrap();
    let before = (reads(), writes());
    let err = cycle
        .try_refill_from_device(1, a.stream(), feature)
        .unwrap_err();
    assert!(err.to_string().contains("still owned"), "{err}");
    let err = cycle
        .stage_refill_via_host(1, a.stream(), feature, 4)
        .err()
        .unwrap();
    assert!(err.to_string().contains("still owned"), "{err}");
    drop(feed);
    for (index, stream, message) in [
        (0, a.stream(), "feedback"),
        (1, b.stream(), "exact source runtime"),
    ] {
        let err = cycle
            .try_refill_from_device(index, stream, feature)
            .unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }
    assert!(
        !cycle
            .try_refill_from_device(1, a.stream(), feature)
            .unwrap()
    );
    for (index, stream, limit, message) in [
        (0, a.stream(), 4, "feedback"),
        (1, b.stream(), 4, "exact source runtime"),
        (1, a.stream(), 3, "4 Host staging bytes"),
    ] {
        let err = cycle
            .stage_refill_via_host(index, stream, feature, limit)
            .err()
            .unwrap();
        assert!(err.to_string().contains(message), "{err}");
    }
    assert_eq!((reads(), writes()), before);
    let staged = cycle
        .stage_refill_via_host(1, a.stream(), feature, 4)
        .unwrap();
    drop(frame);
    drop((a, first));
    drop(staged);
    assert_eq!(reads().copies, before.0.copies + 1);
    assert_eq!(writes(), before.1);
    assert_eq!(second.version().unwrap().epoch(), 0);
    let old = cycle.run(reserve(&second)).unwrap().publish().unwrap();
    assert_eq!(
        b.stream().readback(&old.outputs[0]).unwrap(),
        9f32.to_ne_bytes()
    );
}

#[test]
fn lost_readback_keeps_the_consumers_previous_feed_usable() {
    let (_a, source) = pair_fixture("refill-read-fail", "feedback-read-failure");
    let (_b, target) = pair_fixture("refill-survivor", "feedback-feed");
    let writes = probe(&target);
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(target, true);
    let mut cycle = cycle(&b, &second, 7.);
    let frame = produce(&a, &first);
    // Two uploads and one diagnostic read. The fourth transfer loses completion.
    let feature = &frame.outputs[0];
    a.stream().readback(feature).unwrap();
    let before = writes();
    let err = cycle
        .stage_refill_via_host(1, a.stream(), feature, 4)
        .err()
        .unwrap();
    assert!(err.to_string().contains("fixture lost completion"), "{err}");
    assert!(a.stream().ensure_not_quarantined().is_err());
    assert_eq!(writes(), before);
    let result = cycle.run(reserve(&second)).unwrap().publish().unwrap();
    assert_eq!(
        b.stream().readback(&result.outputs[0]).unwrap(),
        8f32.to_ne_bytes()
    );
}

#[test]
fn a_lost_sibling_transfer_stops_a_paused_refill_before_upload() {
    let (_a, source) = pair_fixture("refill-a", "feedback-feed");
    let (_b, target) = pair_fixture("refill-b", "feedback-read-failure");
    let writes = probe(&target);
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(target, true);
    let mut cycle = cycle(&b, &second, 1.);
    let frame = produce(&a, &first);
    let staged = cycle
        .stage_refill_via_host(1, a.stream(), &frame.outputs[0], 4)
        .unwrap();
    // The independent submission can use the stream during the pause.
    b.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    assert!(b.upload_input(1, &3f32.to_ne_bytes()).is_err());
    let before = writes();
    let err = staged.finish().unwrap_err();
    assert!(err.to_string().contains("Quarantined"), "{err}");
    assert_eq!(writes(), before);
    assert_eq!(second.version().unwrap().epoch(), 0);
    a.stream().ensure_idle().unwrap();
}

#[test]
fn uncertain_refill_invalidates_only_the_receiving_runtime() {
    let (_a, source) = pair_fixture("refill-live", "feedback-feed");
    let (_b, target) = pair_fixture("refill-fail", "feedback-read-failure");
    let (a, first) = paired_plan(source, true);
    let (b, second) = paired_plan(target, true);
    let mut cycle = cycle(&b, &second, 1.);
    let frame = produce(&a, &first);
    let feature = &frame.outputs[0];
    // The fixture loses completion on copy four, after two initial
    // uploads, one refill and a successful capture.
    cycle
        .stage_refill_via_host(1, a.stream(), feature, 4)
        .unwrap()
        .finish()
        .unwrap();
    cycle.run(reserve(&second)).unwrap().publish().unwrap();
    assert_eq!(cycle.captured_count(), 1);
    let err = cycle
        .stage_refill_via_host(1, a.stream(), feature, 4)
        .unwrap()
        .finish()
        .unwrap_err();
    assert!(err.to_string().contains("fixture lost completion"), "{err}");
    assert!(b.stream().ensure_not_quarantined().is_err());
    assert!(cycle.run(reserve(&second)).is_err());
    assert_eq!(second.version().unwrap().epoch(), 1);
    assert_eq!(a.stream().readback(feature).unwrap(), 3f32.to_ne_bytes());
}
