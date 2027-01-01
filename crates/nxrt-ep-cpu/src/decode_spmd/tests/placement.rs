use super::*;

/// The **planner** must lay one worker out per physical core.
///
/// Scoped deliberately: this reads `worker_cpus()`, which is the assignment
/// plus what the pin call *returned*, so it tests the layout the pool asked
/// for and nothing about the layout the kernel granted. Stubbing
/// `sched_setaffinity` to a no-op that reports success leaves this green,
/// which is why it must never be described as realized placement.
/// `a_pinned_pool_is_observed_one_worker_per_physical_core` is the one that
/// asks the kernel.
#[test]
fn the_planner_lays_out_one_worker_per_physical_core() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping pinned-pool placement check: {reason}");
            return;
        }
    };
    // A single-core budget cannot express "one worker per core" as a
    // distinguishable claim. That is a host fact and a legitimate skip;
    // an unanswerable topology is not, and panics above. Stated rather than
    // silent, and fatal in a lane that requires these checks.
    if !crate::core_topology::require_two_cores_for_placement(
        cores,
        "the_planner_lays_out_one_worker_per_physical_core",
    ) {
        return;
    }
    // Two full physical cores' worth of CPUs, spread the way the placement
    // policy spreads them.
    let cpus: Vec<usize> = crate::decode_affinity::order_pin_targets_for(
        &(0..cores.logical_count()).collect::<Vec<_>>(),
        Some(cores),
        crate::decode_affinity::CorePlacement::Spread,
    );
    let workers = cores.core_count().min(4);
    if !environment_can_pin(&cpus[..workers.min(cpus.len())]) {
        return;
    }
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus,
            workers,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    let pinned: Vec<usize> = pools.worker_cpus().iter().flatten().copied().collect();
    assert_eq!(
        pinned.len(),
        workers,
        "every worker of a pinned pool must have a pin target"
    );
    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        Some(true),
        "pinned workers landed on {pinned:?}, which shares a physical core"
    );
    pools.shutdown();
}

/// The same **planner** predicate must be able to say *no*, or it is
/// decoration.
#[test]
fn the_planner_reports_a_shared_core_as_a_defect() {
    // Fails closed. Under the mutation battery this test -- the negative
    // control, the one whose whole job is to prove the detector detects --
    // passed vacuously with detection forced to `None`. A control that
    // survives the removal of the thing it controls for is not a control.
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping shared-core control: {reason}");
            return;
        }
    };
    // Find one physical core with at least two siblings, and pin two
    // workers onto it -- exactly the layout #1729 removed.
    let Some(pair) = cores.cores().iter().find(|group| group.len() >= 2) else {
        return; // non-SMT host: the bad layout is unrepresentable
    };
    if !environment_can_pin(&pair[..2]) {
        return;
    }
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: vec![pair[0], pair[1]],
            workers: 2,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        Some(false),
        "two workers on cpus {:?} share a core and must be reported as such",
        &pair[..2]
    );
    pools.shutdown();
}

/// The pool is **observed** to be one worker per physical core.
///
/// The difference from `the_planner_lays_out_one_worker_per_physical_core`
/// is the whole reason this exists. That one reads `worker_cpus()`, which
/// is the assignment plus what the pin call *returned*. This one reads what
/// each worker asked the kernel about itself after pinning, so it cannot be
/// satisfied by a pin that was accepted and not enforced --
/// `a_pin_that_reports_success_without_the_syscall_fails_the_realized_check`
/// is the proof of that, and it is the mutation this test exists to survive.
#[test]
fn a_pinned_pool_is_observed_one_worker_per_physical_core() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping observed-placement check: {reason}");
            return;
        }
    };
    if !crate::core_topology::require_two_cores_for_placement(
        cores,
        "a_pinned_pool_is_observed_one_worker_per_physical_core",
    ) {
        return; // one core cannot express "one per core" distinguishably
    }
    // Stated, not implied. Today no target can pin without also being able
    // to read a mask back, so on every real host this is decided by
    // `environment_can_pin` below -- but *that* gates on the pinning
    // capability while everything after it needs the observation
    // capability, and a guard standing in for a different capability than
    // the one it protects is the defect this whole change is about.
    if !crate::decode_affinity::affinity_observation_supported() {
        eprintln!(
            "skipping observed-placement check: this target has no per-thread affinity \
                 query, so there is no realized placement to observe"
        );
        return;
    }
    let cpus: Vec<usize> = crate::decode_affinity::order_pin_targets_for(
        &(0..cores.logical_count()).collect::<Vec<_>>(),
        Some(cores),
        crate::decode_affinity::CorePlacement::Spread,
    );
    let workers = cores.core_count().min(4);
    if !environment_can_pin(&cpus[..workers.min(cpus.len())]) {
        // A sandbox that refuses `sched_setaffinity` is a genuine
        // "unsupported here", stated rather than silent. It is *not*
        // scored as a pass of the property below.
        eprintln!(
            "skipping observed-placement check: this environment refuses to pin to \
                 {:?}",
            &cpus[..workers.min(cpus.len())]
        );
        return;
    }
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus,
            workers,
        }],
        DecodeSchedule::Fixed,
        false,
    );

    // Fail closed, per worker: a pin this pool says it applied must be a
    // pin the kernel can be seen to have applied. No `if let Some(..)`
    // anywhere in here -- an unreadable mask on a target that has the query
    // is a defect in the apparatus, and it panics.
    let mut applied = 0usize;
    let mut tids = std::collections::BTreeSet::new();
    for (index, placement) in pools.worker_placements().iter().enumerate() {
        assert_eq!(
            placement.attempt,
            PinAttempt::Applied,
            "worker {index} did not take its pin after `environment_can_pin` said this \
                 environment allows pinning ({placement:?})"
        );
        applied += 1;
        let observed = match &placement.observed {
            crate::decode_affinity::ObservedAffinity::Cpus(cpus) => cpus,
            other => panic!(
                "worker {index} pinned successfully but could not read back its own \
                     affinity on a target that has the query -- the observation is switched \
                     off, which is the exact shape of a check that cannot fail ({other:?})"
            ),
        };
        assert_eq!(
            observed.as_slice(),
            [placement
                .attempted_cpu
                .expect("an applied pin names the cpu it took")],
            "worker {index} reports a pin the kernel did not enforce ({placement:?})"
        );
        if let Some(tid) = placement.tid {
            assert!(
                tids.insert(tid),
                "two workers reported the same OS thread id {tid}, so the placement \
                     report is not per-worker"
            );
        }
    }
    assert_eq!(
        applied, workers,
        "the pool must report one placement per spawned worker"
    );
    #[cfg(target_os = "linux")]
    assert_eq!(
        tids.len(),
        workers,
        "every worker must report its own TID on Linux, or the report cannot be \
             correlated with `/proc/self/task`"
    );

    assert_eq!(
        pools.realized_placement(),
        RealizedPlacement::OneWorkerPerPhysicalCore,
        "workers observed themselves on {:?}, which is not one per physical core",
        pools
            .worker_placements()
            .iter()
            .map(WorkerPlacement::realized_cpu)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        pools.placement_report_is_honest(),
        Some(true),
        "the pool's reported CPUs and its workers' observed CPUs disagree"
    );
    pools.shutdown();
}

/// The observed predicate must be able to say *no*, or it is decoration.
///
/// Two workers pinned onto SMT siblings of one physical core -- the #1729
/// layout -- judged from the masks the workers read for themselves.
#[test]
fn an_observed_shared_core_pool_is_reported_as_a_defect() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping observed shared-core control: {reason}");
            return;
        }
    };
    let allowed: std::collections::BTreeSet<usize> = crate::decode_affinity::allowed_cpus()
        .unwrap_or_else(|| (0..cores.logical_count()).collect())
        .into_iter()
        .collect();
    // This control judges from observed masks, so it needs the observation
    // capability specifically -- see the note on the positive case above.
    if !crate::decode_affinity::affinity_observation_supported() {
        eprintln!(
            "skipping observed shared-core control: this target has no per-thread \
                 affinity query"
        );
        return;
    }
    // Pick the sibling pair from CPUs this process may actually use, or a
    // `taskset`ed runner -- the most common way this suite runs -- skips.
    let pair = cores.cores().iter().find_map(|group| {
        let mut inside = group.iter().copied().filter(|cpu| allowed.contains(cpu));
        match (inside.next(), inside.next()) {
            (Some(first), Some(second)) => Some([first, second]),
            _ => None,
        }
    });
    let Some(pair) = pair else {
        eprintln!(
            "skipping observed shared-core control: no physical core has two SMT \
                 siblings inside the allowed set {allowed:?}"
        );
        return;
    };
    if !environment_can_pin(&pair) {
        eprintln!(
            "skipping observed shared-core control: this environment refuses to pin to \
                 {pair:?}"
        );
        return;
    }
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: pair.to_vec(),
            workers: 2,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    assert_eq!(
        pools.realized_placement(),
        RealizedPlacement::SharedCore,
        "two workers observed on cpus {pair:?} share a physical core and must be \
             reported as such ({:?})",
        pools.worker_placements()
    );
    // The layout is wrong and the *report* is still honest: these are two
    // independent properties, and conflating them is how a policy change
    // would quietly delete the honesty check.
    assert_eq!(
        pools.placement_report_is_honest(),
        Some(true),
        "a badly placed pool can still report its placement truthfully"
    );
    pools.shutdown();
}

/// **The mutation.** Pinning that reports success and does nothing.
///
/// This is the falsifier for the whole apparatus, kept in-tree rather than
/// applied by hand, because the property it protects is not "the pool pins
/// correctly" but "the pool's placement label is evidence". With
/// `sched_setaffinity` removed and `Ok(())` returned in its place:
///
/// * the planner's predicate still answers `Some(true)` -- it only ever saw
///   the assignment and a return value, and both are unchanged; while
/// * the observed predicate answers something that is *not*
///   `OneWorkerPerPhysicalCore`, because the workers read their real masks.
///
/// Asserting both directions in one test is deliberate. The first half is
/// what makes the second half meaningful: it shows the two predicates
/// genuinely disagree here, so this is a demonstration that the old check
/// was a false oracle rather than merely a new check that happens to pass.
#[test]
fn a_pin_that_reports_success_without_the_syscall_fails_the_realized_check() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping pin-stub mutation: {reason}");
            return;
        }
    };
    if !crate::core_topology::require_two_cores_for_placement(
        cores,
        "a_pin_that_reports_success_without_the_syscall_fails_the_realized_check",
    ) {
        return;
    }
    let cpus: Vec<usize> = crate::decode_affinity::order_pin_targets_for(
        &(0..cores.logical_count()).collect::<Vec<_>>(),
        Some(cores),
        crate::decode_affinity::CorePlacement::Spread,
    );
    let workers = cores.core_count().min(4).min(cpus.len());
    if workers < 2 {
        return;
    }

    STUB_PIN_SYSCALL.with(|slot| slot.set(true));
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: cpus.clone(),
            workers,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    // Cleared immediately, and before any assertion, so a failure below
    // cannot leave the mutation latched for anything else this thread
    // builds.
    STUB_PIN_SYSCALL.with(|slot| slot.set(false));

    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        Some(true),
        "the mutation is supposed to be invisible to the planner's predicate; if it is \
             not, this test is no longer demonstrating what it claims ({:?})",
        pools.worker_cpus()
    );

    let realized = pools.realized_placement();
    assert!(
        !realized.is_one_worker_per_physical_core(),
        "pinning did nothing at all and the observed-placement check still reported \
             one worker per physical core, so it is reading the plan rather than the \
             machine ({realized:?}, {:?})",
        pools.worker_placements()
    );
    assert_ne!(
        pools.placement_report_is_honest(),
        Some(true),
        "the pool vouched for CPUs its workers were never put on ({:?})",
        pools.worker_placements()
    );

    // The two assertions above are the property, and they hold on every
    // target. The two below are the *sharper* claim, and it is available
    // only where a thread can read its own mask. Split rather than relaxed:
    // each branch still names one exact expected value, so neither is a
    // skip.
    //
    // The gate is `cfg!`-derived -- a property of the target -- and not
    // "did the observation happen to work", which is the thing whose
    // failure this test exists to report and so cannot be allowed to
    // decide whether the test runs.
    if crate::decode_affinity::affinity_observation_supported() {
        assert_eq!(
            realized,
            RealizedPlacement::SharedCore,
            "unpinned workers share whatever cores the scheduler picks; an \
                 `Unobservable` on a target that has the affinity query means the masks \
                 could not be read, which is a different failure ({:?})",
            pools.worker_placements()
        );
        assert_eq!(
            pools.placement_report_is_honest(),
            Some(false),
            "the pool reports CPUs its workers are not confined to, which is the #1792 \
                 shape exactly ({:?})",
            pools.worker_placements()
        );
    } else {
        // macOS arm64 reaches here: the stub makes the pin *report* success
        // on a target whose real `pin_current_thread_to_cpu` returns `Err`,
        // and there is no affinity query to catch it out. Failing closed is
        // the only correct answer, and it is worth an explicit assertion --
        // this is the one lane that proves the blind-spot path is not
        // decorative.
        assert_eq!(
            realized,
            RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryUnsupported),
            "this target has no per-thread affinity query, so the only honest verdict \
                 on a stubbed pin is that the placement is unobservable ({:?})",
            pools.worker_placements()
        );
        assert_eq!(
            pools.placement_report_is_honest(),
            None,
            "every worker claims a pin whose mask cannot be read, so the pool's report \
                 is unverified and must not be scored either way ({:?})",
            pools.worker_placements()
        );
    }
    pools.shutdown();
}

/// A blind spot is never success -- asserted on the decision itself, over
/// evidence that cannot be produced on the hosts this suite runs on.
///
/// `QueryFailed` is unreachable through a real pool anywhere in CI, and
/// `Unsupported` is reachable only on macOS, where nothing else in this
/// module can construct a pinned pool to observe. Reachable only through a
/// real pool would mean untested on most lanes, and "unanswerable must not
/// read as answered" is the single property the whole redesign turns on.
#[test]
fn an_unanswerable_placement_is_never_reported_as_placed() {
    use crate::decode_affinity::ObservedAffinity;
    let cores = crate::core_topology::host();
    let worker = |observed: ObservedAffinity| WorkerPlacement {
        tid: Some(1),
        attempted_cpu: Some(0),
        attempt: PinAttempt::Applied,
        observed,
    };

    for blind in [
        ObservedAffinity::Unsupported,
        ObservedAffinity::QueryFailed("injected".to_string()),
    ] {
        let verdict = realized_placement_of(&[worker(blind.clone())], cores);
        assert!(
            !verdict.is_one_worker_per_physical_core(),
            "an unreadable mask was reported as a realized placement: {verdict:?}"
        );
        assert!(
            matches!(verdict, RealizedPlacement::Unobservable(_)),
            "an unreadable mask must be reported as a blind spot, not as a defect and \
                 not as success: {verdict:?}"
        );
    }

    // An undetectable topology is the third blind spot, and it must not
    // collapse into either of the others.
    assert_eq!(
        realized_placement_of(&[worker(ObservedAffinity::Cpus(vec![0]))], None),
        RealizedPlacement::Unobservable(PlacementBlindSpot::TopologyUndetected)
    );

    // Every blind spot, plus the two real verdicts, checked against the one
    // predicate callers use. A future variant added without thought lands
    // in the `match` below and has to be classified deliberately.
    for placement in [
        RealizedPlacement::OneWorkerPerPhysicalCore,
        RealizedPlacement::SharedCore,
        RealizedPlacement::Unpinned,
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryUnsupported),
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryFailed),
        RealizedPlacement::Unobservable(PlacementBlindSpot::TopologyUndetected),
    ] {
        let expected = match placement {
            RealizedPlacement::OneWorkerPerPhysicalCore => true,
            RealizedPlacement::SharedCore
            | RealizedPlacement::Unpinned
            | RealizedPlacement::Unobservable(_) => false,
        };
        assert_eq!(
            placement.is_one_worker_per_physical_core(),
            expected,
            "{placement:?} is classified wrongly"
        );
    }
}

/// Some workers readable, some not -- the case a real pool cannot produce.
///
/// Readability is a property of the *target*, so every worker in a real
/// pool answers the same way and this mixture is unreachable through
/// `build`. It is also exactly where round-one review found the aggregator
/// wrong: it answered `Some(true)` on the strength of the one worker it
/// could check and threw away the unverified claim next to it. Injected as
/// evidence for that reason -- unreachable through a real pool would have
/// meant untested.
#[test]
fn an_unreadable_worker_mask_withdraws_the_whole_honesty_verdict() {
    use crate::decode_affinity::ObservedAffinity;
    let honest = WorkerPlacement {
        tid: Some(1),
        attempted_cpu: Some(0),
        attempt: PinAttempt::Applied,
        observed: ObservedAffinity::Cpus(vec![0]),
    };
    let unverifiable = WorkerPlacement {
        tid: Some(2),
        attempted_cpu: Some(1),
        attempt: PinAttempt::Applied,
        observed: ObservedAffinity::QueryFailed("injected".to_string()),
    };
    let lying = WorkerPlacement {
        tid: Some(3),
        attempted_cpu: Some(2),
        attempt: PinAttempt::Applied,
        observed: ObservedAffinity::Cpus(vec![7]),
    };
    let claims_nothing = WorkerPlacement {
        tid: Some(4),
        attempted_cpu: None,
        attempt: PinAttempt::NotRequested,
        observed: ObservedAffinity::Cpus(vec![0, 1, 2, 3]),
    };

    assert_eq!(
        placement_report_is_honest_of(std::slice::from_ref(&honest)),
        Some(true),
        "a single verified worker is a verified pool"
    );
    assert_eq!(
        placement_report_is_honest_of(&[honest.clone(), unverifiable.clone()]),
        None,
        "one worker verified and one unverifiable is not a verified pool -- this is \
             the exact shape that read as `Some(true)` before"
    );
    assert_eq!(
        placement_report_is_honest_of(&[unverifiable.clone(), honest.clone()]),
        None,
        "the verdict must not depend on which worker the loop reaches first"
    );

    // A definite contradiction outranks an unreadable mask: it stays true
    // regardless of how many peers went unchecked, so it must not be
    // downgraded to "cannot tell".
    assert_eq!(
        placement_report_is_honest_of(&[unverifiable.clone(), lying.clone()]),
        Some(false),
        "a worker demonstrably not where it claims is a dishonest report, not an \
             unanswerable one"
    );
    assert_eq!(
        placement_report_is_honest_of(&[honest.clone(), lying]),
        Some(false)
    );

    // The other direction, and the reason the two `None`s are kept apart: a
    // worker that never asked for a pin claims nothing, so it cannot
    // withdraw a verdict its peers support. Collapsing both `None`s would
    // make every partially pinned pool permanently unanswerable.
    assert_eq!(
        placement_report_is_honest_of(&[honest, claims_nothing.clone()]),
        Some(true),
        "a worker that claims no pin must not sink a verdict the pinned workers earned"
    );
    assert_eq!(
        placement_report_is_honest_of(&[claims_nothing]),
        None,
        "claiming nothing is not honest success"
    );
    assert_eq!(
        placement_report_is_honest_of(&[]),
        None,
        "no evidence is not success"
    );
    assert_eq!(
        placement_report_is_honest_of(&[unverifiable]),
        None,
        "an unverified claim on its own is unanswerable"
    );
}

/// A worker that was never asked to pin claims nothing, and "claims
/// nothing" must not be scored as honest success -- otherwise an entirely
/// unpinned pool would report a clean honesty verdict.
#[test]
fn an_unpinned_pool_is_observed_to_make_no_placement_claim() {
    let allowed = crate::decode_affinity::allowed_cpus().unwrap_or_default();
    let shards = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        2,
        allowed.len(),
        || panic!("`off` must not consult the affinity plan"),
        || Some(allowed.clone()),
    )
    .expect("`off` is an explicit request");
    let pools = SpmdDecodePools::build_with_schedule(&shards, DecodeSchedule::Fixed, false);
    let off_calls = pools.affinity_call_counts();
    eprintln!(
        "affinity-helper-calls mode=off capacity={} pin={} set={} readback={}",
        off_calls.capacity_read, off_calls.pin, off_calls.set, off_calls.readback
    );
    assert_eq!(
        off_calls,
        crate::decode_affinity::AffinityCallCounts::default(),
        "the injected shard unit must make zero capacity, pin, set-mask, and read-back \
             helper calls"
    );
    assert!(
        pools
            .worker_placements()
            .iter()
            .all(|placement| placement.attempt == PinAttempt::NotRequested),
        "an empty CPU set must attempt no pins ({:?})",
        pools.worker_placements()
    );
    assert!(
        pools.worker_placements().iter().all(|placement| matches!(
            placement.observed,
            crate::decode_affinity::ObservedAffinity::NotQueried
        )),
        "explicit `off` must make zero per-worker affinity API calls ({:?})",
        pools.worker_placements()
    );
    assert_eq!(pools.realized_placement(), RealizedPlacement::Unpinned);
    assert_eq!(
        pools.placement_report_is_honest(),
        None,
        "a pool that claims no placement has no honesty verdict to give"
    );
    #[cfg(target_os = "linux")]
    {
        assert!(
            !allowed.is_empty(),
            "Linux must expose its allowed CPU mask"
        );
        let mut tids = std::collections::BTreeSet::new();
        for placement in pools.worker_placements() {
            let tid = placement
                .tid
                .expect("every spawned Linux worker must publish its TID");
            assert!(tids.insert(tid), "worker TID {tid} was reported twice");
            assert_eq!(
                actual_mask_of_tid(tid),
                Some(allowed.clone()),
                "explicit `off` changed worker {tid}'s kernel affinity mask"
            );
        }
        assert_eq!(
            tids.len(),
            pools.worker_placements().len(),
            "the real-mask check must cover every spawned worker"
        );
    }
    pools.shutdown();

    let target = allowed.first().copied().unwrap_or(0);
    let pinned = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: vec![target],
            workers: 1,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    let pinned_calls = pinned.affinity_call_counts();
    eprintln!(
        "affinity-helper-calls mode=pinned capacity={} pin={} set={} readback={}",
        pinned_calls.capacity_read, pinned_calls.pin, pinned_calls.set, pinned_calls.readback
    );
    assert_eq!(
        pinned_calls,
        crate::decode_affinity::AffinityCallCounts {
            capacity_read: 0,
            pin: 1,
            set: 0,
            readback: 1,
        },
        "the positive control must cross both worker affinity helper boundaries"
    );

    let set_calls = Arc::new(crate::decode_affinity::AffinityCallCounter::default());
    crate::decode_affinity::with_affinity_call_counter(Arc::clone(&set_calls), || {
        let _ = crate::decode_affinity::set_current_thread_affinity(&[]);
    });
    let set_calls = set_calls.snapshot();
    eprintln!(
        "affinity-helper-calls mode=set-control capacity={} pin={} set={} readback={}",
        set_calls.capacity_read, set_calls.pin, set_calls.set, set_calls.readback
    );
    assert_eq!(
        set_calls,
        crate::decode_affinity::AffinityCallCounts {
            capacity_read: 0,
            pin: 0,
            set: 1,
            readback: 0,
        },
        "the set-mask boundary counter must move even when the setter rejects the request"
    );

    #[cfg(target_os = "linux")]
    if allowed.len() > 1 && environment_can_pin(&[target]) {
        let tid = pinned.worker_placements()[0]
            .tid
            .expect("the pinned control worker must publish its TID");
        assert_eq!(
            actual_mask_of_tid(tid),
            Some(vec![target]),
            "the TID-mask instrument did not move when a real pin was applied"
        );
        assert_ne!(
            actual_mask_of_tid(tid),
            Some(allowed),
            "the positive control cannot distinguish a pin from explicit `off`"
        );
    }
    pinned.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
fn explicit_off_reads_capacity_once_without_affinity_mutation() {
    let off = production_affinity_contract("off");
    assert!(off.valid && off.pool_built, "{off:?}");
    assert_eq!(
        off.calls,
        crate::decode_affinity::AffinityCallCounts {
            capacity_read: 1,
            pin: 0,
            set: 0,
            readback: 0,
        },
        "the real env-to-pool path may discover capacity once for width/headroom, but \
             explicit `off` must not pin, replace a mask, or read back worker affinity"
    );

    let compact = production_affinity_contract("compact");
    assert!(compact.valid && compact.pool_built, "{compact:?}");
    assert!(compact.calls.capacity_read >= 1, "{compact:?}");
    assert!(compact.calls.pin > 0, "{compact:?}");
    assert_eq!(
        compact.calls.pin, compact.calls.readback,
        "the positive control must cross both worker pin and read-back boundaries \
             ({compact:?})"
    );

    let invalid = production_affinity_contract("sideways");
    assert!(!invalid.valid && !invalid.pool_built, "{invalid:?}");
    assert_eq!(
        invalid.calls,
        crate::decode_affinity::AffinityCallCounts::default(),
        "invalid selectors must fail validation before any affinity read or mutation"
    );
}

/// Negative control against **actual TID masks**, not reported ones.
///
/// `the_planner_reports_a_shared_core_as_a_defect` above builds a pool and
/// asks it about `worker_cpus` -- the pool's own claim. That is the exact
/// quantity #1792 showed can be wrong: the EP printed
/// `requested=16 realized=16 as_requested` while running 16 workers on 8
/// physical cores, because the count was honest and placement was never
/// reported at all. A control built on the claim cannot catch a wrong claim.
///
/// This one pins real threads and reads what the kernel says about each
/// TID, then runs the same distinct-core predicate over that. Both arms are
/// present deliberately: the shared-core arm must report a defect, and the
/// distinct-core arm must not, so a predicate that simply always answers
/// `Some(false)` fails here rather than looking like a working detector.
#[test]
#[cfg(target_os = "linux")]
fn actual_thread_masks_sharing_one_core_are_reported_as_a_defect() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping actual-mask control: {reason}");
            return;
        }
    };

    // Pick the sibling pair out of the CPUs this process may actually run
    // on. Taking `cores()[0]` blindly picks CPUs the host has but a
    // `taskset`ed or containerised runner cannot use, `environment_can_pin`
    // then refuses, and the control skips -- on the *most common* way this
    // suite is run. A skip that is invisible and environment-triggered is
    // the same fail-open shape this change exists to remove.
    //
    // Selecting from the allowed set does not finish the job: a run bound
    // to one sibling per core (`taskset -c 16,18,20,22`) has no shared core
    // to build, so the control still returns green while testing nothing.
    // `placement_cpus_or_fail_closed` separates that -- a binding artifact,
    // which a lane declaring placement mandatory must fail on -- from a
    // host with no SMT at all, where the layout is genuinely unrepresentable
    // and a skip is the honest answer.
    let allowed: std::collections::BTreeSet<usize> = crate::decode_affinity::allowed_cpus()
        .unwrap_or_else(|| (0..cores.logical_count()).collect())
        .into_iter()
        .collect();
    let shared = crate::core_topology::placement_cpus_or_fail_closed(
        crate::core_topology::PlacementLayout::SharedCore,
        cores,
        &allowed,
        crate::core_topology::placement_tests_required(),
        "actual-mask control",
    );
    let Some(shared) = shared else {
        return;
    };
    if !environment_can_pin(&shared) {
        eprintln!("skipping actual-mask control: this environment refuses to pin to {shared:?}");
        return;
    }

    let observed = match actual_masks_of_threads_pinned_to(&shared) {
        Some(observed) => observed,
        // A refused pin is an environment fact, not a defect. It cannot be
        // silently tolerated further down, because an unpinned thread has a
        // wide mask and would answer `None`, so state it here.
        None => {
            eprintln!("skipping actual-mask control: threads could not be pinned");
            return;
        }
    };

    // This must be per-thread state. If `/proc/thread-self` were resolving
    // to process-wide data, every mask would equal the process mask and the
    // control would be measuring nothing -- the same "reading the wrong
    // thing" failure the control exists to catch, one level down.
    let process_mask = crate::decode_affinity::allowed_cpus().unwrap_or_default();
    for (tid, mask) in &observed {
        assert_eq!(
            mask.len(),
            1,
            "thread {tid} was pinned to a single CPU but the kernel reports mask {mask:?}"
        );
        assert_ne!(
            mask, &process_mask,
            "thread {tid} reports the process-wide mask, so this control is reading \
                 `/proc/self/status`-equivalent data and is not a per-TID check at all"
        );
    }

    assert_eq!(
        distinct_cores_from_actual_masks(&observed, cores),
        Some(false),
        "threads whose kernel-reported masks are {observed:?} occupy the SMT siblings \
             of one physical core, and the placement predicate must call that a defect"
    );

    // Positive arm: two genuinely distinct cores must not be reported as a
    // defect, otherwise the assertion above is satisfied by a predicate
    // that is simply always false. Same gate: a run bound to a single
    // physical core cannot supply this arm, and in a lane that requires
    // placement that is a defect in the lane, not a platform fact.
    let distinct = crate::core_topology::placement_cpus_or_fail_closed(
        crate::core_topology::PlacementLayout::DistinctCores,
        cores,
        &allowed,
        crate::core_topology::placement_tests_required(),
        "the positive arm of the actual-mask control",
    );
    let Some(distinct) = distinct else {
        return;
    };
    if !environment_can_pin(&distinct) {
        eprintln!(
            "skipping the positive arm of the actual-mask control: two distinct physical \
                 cores are not pinnable inside {allowed:?}"
        );
        return;
    }
    let Some(observed) = actual_masks_of_threads_pinned_to(&distinct) else {
        eprintln!(
            "skipping the positive arm of the actual-mask control: threads could not be \
                 pinned to {distinct:?}"
        );
        return;
    };
    assert_eq!(
        distinct_cores_from_actual_masks(&observed, cores),
        Some(true),
        "threads on distinct physical cores {distinct:?} were reported as sharing \
             one, so the predicate answers `false` regardless of input and the negative \
             arm above proves nothing"
    );

    // Say what was actually checked. Under `--nocapture` -- or in the
    // captured output libtest replays for a *failing* test -- every exit
    // from this test is either this line or an explicit skip line, so a run
    // with neither did not execute.
    //
    // Under CI's default capture a passing test prints nothing either way,
    // so this does **not** distinguish "ran" from "skipped" in a green CI
    // log. Nothing can: the only capture-proof anti-vacuity signal is a
    // failure, which is why the *topology* branch panics instead of
    // printing. The two skips left here are genuinely environmental -- no
    // SMT sibling inside the allowed set, or a sandbox that refuses
    // `sched_setaffinity` -- and are stated rather than silent so they are
    // recoverable from a local `--nocapture` run.
    eprintln!(
        "actual-mask control ran: shared-core arm on {shared:?}, distinct-core arm on \
             {distinct:?}"
    );
}

/// A pool that pinned only half its workers has not placed one worker per
/// core, and must not be scored on the half it did pin.
///
/// This is the `.flatten()` trap: dropping the `None` slots and judging the
/// remainder lets a pool with an entirely unplaced node report healthy --
/// count honest, placement unexamined, the exact shape of #1729.
#[test]
fn a_partially_pinned_pool_is_not_scored_on_its_pinned_half() {
    let cores = match crate::core_topology::require_host_for_placement() {
        Ok(cores) => cores,
        Err(reason) => {
            eprintln!("skipping partial-pin scoring check: {reason}");
            return;
        }
    };
    if !crate::core_topology::require_two_cores_for_placement(
        cores,
        "a_partially_pinned_pool_is_not_scored_on_its_pinned_half",
    ) {
        return;
    }
    let spread = crate::decode_affinity::order_pin_targets_for(
        &(0..cores.logical_count()).collect::<Vec<_>>(),
        Some(cores),
        crate::decode_affinity::CorePlacement::Spread,
    );
    if !environment_can_pin(&spread[..2]) {
        return;
    }
    // One shard pinned to distinct cores, one shard deliberately free.
    let pools = SpmdDecodePools::build_with_schedule(
        &[
            NodeShard {
                index: 0,
                cpus: spread[..2].to_vec(),
                workers: 2,
            },
            NodeShard {
                index: 1,
                cpus: Vec::new(),
                workers: 1,
            },
        ],
        DecodeSchedule::Fixed,
        false,
    );
    // The property under test needs a *mixed* pool. Assert that premise
    // rather than an exact pinned count: how many pins the kernel grants is
    // an environment fact, and encoding it here would make the test report
    // on the sandbox instead of on the predicate.
    let placed = pools
        .worker_cpus()
        .iter()
        .filter(|cpu| cpu.is_some())
        .count();
    assert!(
        placed > 0 && placed < pools.worker_cpus().len(),
        "this test needs a partially pinned pool, but got {:?}",
        pools.worker_cpus()
    );
    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        Some(false),
        "a pool with an unplaced worker must not report one-per-core on the \
             strength of the workers it did place"
    );
    pools.shutdown();
}

/// A pin target the kernel refuses must be retracted, not reported.
///
/// Otherwise `worker_cpus()` reports intent as achievement -- a pool that
/// failed to place a single worker would still present a tidy one-per-core
/// layout. That is the unverified-label defect this mechanism exists to
/// detect, reproduced inside the detector.
#[test]
fn a_pin_that_fails_is_retracted_rather_than_reported() {
    // A CPU id far past any plausible host: the pin call rejects it, so the
    // worker spawns and runs unpinned.
    let unpinnable = 1 << 20;
    if crate::decode_affinity::allowed_cpus().is_some_and(|cpus| cpus.contains(&unpinnable)) {
        return;
    }
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: vec![unpinnable],
            workers: 1,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    assert_eq!(
        pools.worker_cpus(),
        &[None],
        "a worker whose pin was rejected must report no placement, not the \
             cpu it failed to reach"
    );
    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        None,
        "a pool that placed nothing makes no placement claim"
    );
    pools.shutdown();
}

/// An unpinned pool has no placement claim to check, and must not be
/// reported as a defect.
#[test]
fn an_unpinned_pool_makes_no_placement_claim() {
    let pools = SpmdDecodePools::build_with_schedule(
        &[NodeShard {
            index: 0,
            cpus: Vec::new(),
            workers: 2,
        }],
        DecodeSchedule::Fixed,
        false,
    );
    assert!(
        pools.worker_cpus().iter().all(Option::is_none),
        "an empty CPU set must leave every worker unpinned"
    );
    assert_eq!(
        pools.planned_placement_is_one_worker_per_physical_core(),
        None
    );
    pools.shutdown();
}
