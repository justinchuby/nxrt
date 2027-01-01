use super::*;

/// A `t=N` label must mean N workers actually ran.
///
/// The width a benchmark asks for is not the width it gets. An explicit
/// request is clamped to the host's logical CPUs by
/// `resolve_persistent_decode_threads_with_override`, and
/// `reserve_single_group_headroom` then frees a CPU for the inline
/// dispatcher whenever the request would occupy the whole allowed cpuset.
/// Neither reduction is visible to a harness that reports the number it
/// requested, and #1746 is what that costs: for a while every explicit
/// budget silently bought `N-1` compute lanes, and at `N=2` the single
/// remaining lane tripped the serial short-circuit and made the knob
/// indistinguishable from `=1`. Nothing failed; the numbers were just
/// answering a different question than their labels claimed.
///
/// So assert the contract end to end, at the widths we actually publish,
/// against facts a child process observed about itself rather than against
/// a recomputation of the code under test.
///
/// The assertion is exact at every width, including full subscription:
/// since #1748 the dispatcher owns the shard the reservation frees, so
/// `total_workers` counts compute lanes and equals the request. Verified
/// here under `taskset` at 1, 2, 4, 8 and 32 CPUs -- the fully-subscribed
/// case is the *common* one in production, because
/// `bound_process_to_decode_budget` confines the process to exactly the
/// budgeted CPUs at EP init.
/// A placement label the pool cannot back up must be *detected*, not just
/// computed.
///
/// `every_benchmarked_decode_width_realizes_the_worker_count_it_requests`
/// asserts `honest`, but on a healthy host every pool is honest, so that
/// assertion is only ever observed passing and nothing shows it is wired to
/// anything. This drives one child with the reported placement deliberately
/// perturbed by a single CPU -- the minimum possible lie, and exactly the
/// #1792 shape of "reports one placement, runs another" -- and requires the
/// verdict to come back false.
///
/// Linux-only for the harness, not for the property: the child is driven
/// through this crate's subprocess machinery. The *cross-check* itself is
/// per-thread `sched_getaffinity`/`GetThreadGroupAffinity` and is no longer
/// a `/proc` read, so the capability it actually needs is asserted below
/// rather than assumed from the target.
#[test]
#[cfg(target_os = "linux")]
fn a_pool_that_misreports_its_placement_is_caught_end_to_end() {
    // The capability this test needs is the affinity *query*, not pinning
    // and not `/proc`. Naming it here keeps the precondition attached to
    // the mechanism: the previous version inherited its skip from the
    // target triple, which was correct only while the cross-check read
    // `/proc`.
    if !crate::decode_affinity::affinity_observation_supported() {
        eprintln!(
            "skipping placement falsification: this target has no per-thread affinity \
                 query, so a misreported placement is unobservable rather than false"
        );
        return;
    }
    let allowed = crate::decode_affinity::allowed_cpus().map_or(0, |cpus| cpus.len());
    // Fails closed on the topology: this used to skip on
    // `core_topology::host().is_none()`, so a detection regression turned
    // the end-to-end falsification into a no-op that still reported green.
    // A small cpuset is a legitimate skip (there is no second core to
    // spread onto); an unanswerable topology on a supported target is not.
    if let Err(reason) = crate::core_topology::require_host_for_placement() {
        eprintln!("skipping placement falsification: {reason}");
        return;
    }
    if allowed < 2 {
        return;
    }
    let honest = realized_width_report_with(2, false, None);
    let lying = realized_width_report_with(2, true, None);

    // A pool that did not fully pin cannot be cross-checked at all, so the
    // experiment below has no signal to read either way. Skip on the *host
    // fact* rather than on the verdict: keying this off
    // `placement_honest.is_none()` would let any defect that suppresses
    // verdicts silence this test instead of failing it, which is the exact
    // vacuity the sweep's guard exists to prevent. `fully_pinned` is
    // reported independently of the verdict, so a suppressed verdict here
    // is still a failure.
    assert!(
        honest.worker_masks_readable || parent_cannot_query_its_own_affinity(),
        "this process can read its own thread affinity but the control child could \
             not, so the cross-check is not running at all ({honest:?})"
    );
    if !honest.fully_pinned {
        return;
    }

    // The control: the same width, same host, same code path, injection
    // off. If this is not `Some(true)` the comparison below proves nothing,
    // because a verdict that is never true cannot show that a false one
    // means anything.
    assert_eq!(
        honest.placement_honest,
        Some(true),
        "the un-injected control did not produce an honest verdict, so the injected \
             arm below is not a comparison ({honest:?})"
    );
    assert_eq!(
        lying.placement_honest,
        Some(false),
        "a pool reporting a CPU it is not pinned to was not detected, so the honesty \
             cross-check cannot see the defect it exists for ({lying:?})"
    );

    // And the assertion the sweep actually runs must reject it. Going
    // through the same helper is the point: verifying the verdict alone
    // would leave the sweep's own guard untested, which is how a check ends
    // up computing the right answer and then not acting on it.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let rejected = std::panic::catch_unwind(|| assert_placement_is_honest(&lying)).is_err();
    std::panic::set_hook(previous);
    assert!(
        rejected,
        "the sweep's placement-honesty assertion accepted a pool that misreports its \
             own placement ({lying:?})"
    );
}

/// Exercise the production default width on runtime-derived masks.
///
/// The full leader mask is the one-CPU-per-core cpuset case that a logical
/// half-cap alone gets wrong. The contiguous SMT mask exercises the compact
/// ordering on the same live cores, and the sparse case prevents the
/// expectation from being fitted only to contiguous CPU ids. A one-CPU case
/// covers the flat fallback separately.
#[cfg(target_os = "linux")]
#[test]
fn a_default_width_pool_obeys_runtime_masks_and_reservations() {
    let allowed = crate::decode_affinity::allowed_cpus()
        .expect("Linux must report the CPU set used to derive affinity fixtures");
    assert!(
        !allowed.is_empty(),
        "Linux reported an empty sched_getaffinity mask"
    );
    let topology = crate::core_topology::require_host_for_placement()
        .expect("Linux topology detection must succeed for an exact placement test");
    let numa = crate::decode_affinity::NumaTopology::detect();
    let node_cpu_sets = numa_node_cpu_sets(&allowed, numa.as_ref());
    let leader_mask = topology.leaders_within(&allowed);
    assert!(
        !leader_mask.is_empty(),
        "the detected topology produced no representative CPU inside {allowed:?}"
    );

    let cases = [
        (
            "full-runtime-leader-mask",
            AffinityFixtureOutcome::Ready(leader_mask),
        ),
        (
            "contiguous-runtime-mask",
            contiguous_default_width_mask(&node_cpu_sets, topology),
        ),
        (
            "sparse-multi-node-runtime-mask",
            sparse_multi_node_default_width_mask(&node_cpu_sets, topology),
        ),
        (
            "single-cpu-flat-fallback",
            AffinityFixtureOutcome::Ready(vec![allowed[0]]),
        ),
    ];
    for (case, outcome) in cases {
        match outcome {
            AffinityFixtureOutcome::Ready(mask) => {
                assert_default_width_mask_case(case, &mask, topology, numa.as_ref());
            }
            AffinityFixtureOutcome::Skipped(skip) => {
                record_affinity_fixture_skip(case, &skip);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn four_thread_two_core_default_occupies_only_one_physical_core() {
    let allowed = crate::decode_affinity::allowed_cpus()
        .expect("Linux must report the CPU set used to derive the SMT fixture");
    let topology = crate::core_topology::require_host_for_placement()
        .expect("Linux topology detection must succeed for a physical-occupancy test");
    let mut mask = Vec::new();
    for siblings in topology.cores() {
        let available: Vec<usize> = siblings
            .iter()
            .copied()
            .filter(|cpu| allowed.contains(cpu))
            .take(2)
            .collect();
        if available.len() == 2 {
            mask.extend(available);
            if mask.len() == 4 {
                break;
            }
        }
    }
    if mask.len() != 4 {
        eprintln!(
            "skipping 2c/4t occupancy regression: the allowed mask exposes fewer than two \
                 physical cores with both SMT siblings"
        );
        return;
    }
    mask.sort_unstable();
    assert_eq!(topology.physical_cores_within(&mask), 2);

    let report = realized_default_width_report(&mask);
    assert_eq!(
        (
            report.workers,
            report.spawned_workers,
            report.active_threads
        ),
        (1, 1, 2),
        "the exact 2c/4t default must retain one worker plus the inline dispatcher \
             ({report:?})"
    );
    assert_eq!(report.cores, 2, "{report:?}");
    assert_eq!(
        report.active_physical_cores,
        Some(1),
        "worker and dispatcher kernel affinity masks must cover one physical core, leaving \
             the other core wholly available to a co-tenant ({report:?})"
    );
    assert_eq!(report.placement_honest, Some(true), "{report:?}");
}

/// The explicit dedicated-host selector restores the wider automatic pool
/// on a one-CPU-per-core cpuset; the unset selector keeps shared-host
/// headroom. This exercises the env-to-width wiring, not only the pure width
/// resolver or the explicit-width placement path.
#[cfg(target_os = "linux")]
#[test]
fn explicit_spread_restores_the_dedicated_default_width() {
    let allowed = crate::decode_affinity::allowed_cpus()
        .expect("Linux must report the CPU set used to derive the fixture");
    let topology = crate::core_topology::require_host_for_placement()
        .expect("Linux topology detection must succeed for an exact placement test");
    let leaders = topology.leaders_within(&allowed);
    if leaders.len() < 2 {
        eprintln!(
            "skipping dedicated-width comparison: the cpuset exposes only {} physical cores",
            leaders.len()
        );
        return;
    }

    let compact = realized_default_width_report(&leaders);
    let spread = realized_default_width_report_with(
        &leaders,
        Some(crate::decode_affinity::CorePlacement::Spread),
    );
    eprintln!(
        "default-width-live mask={leaders:?} compact(workers={},spawned={},active={}) \
             spread(workers={},spawned={},active={})",
        compact.workers,
        compact.spawned_workers,
        compact.active_threads,
        spread.workers,
        spread.spawned_workers,
        spread.active_threads
    );
    assert_eq!(compact.placement_policy, "compact", "{compact:?}");
    assert_eq!(spread.placement_policy, "spread", "{spread:?}");
    assert!(
        compact.workers < compact.cores,
        "the shared-host default did not leave headroom in a one-CPU-per-core cpuset \
             ({compact:?})"
    );
    assert!(
        spread.workers > compact.workers,
        "the explicit dedicated-host selector did not restore a wider automatic pool \
             ({compact:?} vs {spread:?})"
    );
    assert!(
        spread.fully_pinned
            && spread.worker_masks_readable
            && spread.placement_honest == Some(true),
        "the wider spread pool must be backed by real worker masks ({spread:?})"
    );
}

#[cfg(not(target_os = "linux"))]
#[test]
#[ignore = "process-wide CPU affinity masking is implemented only on Linux"]
fn a_default_width_pool_obeys_runtime_masks_and_reservations() {
    panic!(
        "this ignored test was forced to run on a target without process-wide CPU affinity \
             masking; no exact-mask assertion is possible here"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn runtime_mask_planner_covers_contiguous_leader_and_non_leader_cpus() {
    let topology = crate::core_topology::CoreTopology::from_sibling_groups([
        vec![0, 8],
        vec![1, 9],
        vec![2, 10],
        vec![3, 11],
        vec![20, 28],
        vec![21, 29],
        vec![22, 30],
        vec![23, 31],
    ]);
    let nodes = vec![vec![0, 1, 8, 9], vec![20, 21, 28, 29]];
    assert_eq!(
        contiguous_default_width_mask(&nodes, &topology),
        AffinityFixtureOutcome::Ready(vec![0, 1])
    );
    assert_eq!(
        sparse_multi_node_default_width_mask(&nodes, &topology),
        AffinityFixtureOutcome::Ready(vec![0, 1, 28, 29]),
        "the sparse case must use leaders where selected and remain valid when only \
             non-leader SMT siblings are chosen on another node"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn an_unrepresentable_sparse_topology_is_a_typed_skip() {
    let topology =
        crate::core_topology::CoreTopology::from_sibling_groups([vec![0, 4], vec![1, 5]]);
    let outcome = sparse_multi_node_default_width_mask(&[vec![0, 1, 4, 5]], &topology);
    let AffinityFixtureOutcome::Skipped(skip) = outcome else {
        panic!("one NUMA node cannot satisfy a multi-node fixture")
    };
    assert!(!skip.reason.trim().is_empty());
}

#[test]
fn every_benchmarked_decode_width_realizes_the_worker_count_it_requests() {
    // The published widths alone leave the interesting hole unprobed: on a
    // host with more allowed CPUs than the largest of them, every case
    // satisfies `effective < allowed`, so the dispatcher reservation is a
    // no-op and full subscription -- the shape #1746 broke, and the shape
    // production actually runs after `bound_process_to_decode_budget` --
    // is never reached. Add one probe that asks for the whole cpuset.
    let allowed_now = crate::decode_affinity::allowed_cpus().map_or(0, |cpus| cpus.len());
    let mut widths: Vec<usize> = BENCHMARKED_DECODE_WIDTHS.to_vec();
    if (2..=SPMD_WIDTH_FULL_SUBSCRIPTION_CAP).contains(&allowed_now)
        && !widths.contains(&allowed_now)
    {
        widths.push(allowed_now);
    }

    let mut saw_full_subscription = false;
    let mut saw_placement_check = false;
    let mut saw_realized_placement_check = false;
    for requested in widths {
        let report = realized_width_report(requested);
        assert_eq!(
            report.requested, requested,
            "the child echoed a width it was not asked for ({report:?})"
        );

        // A single-CPU cpuset leaves no core for the inline dispatcher
        // alongside a spinning worker, so `build_from_env` documents a
        // flat-path fallback rather than a self-starving pool.
        if report.allowed == 1 {
            assert!(
                !report.pool_built,
                "a single-CPU cpuset must fall back to the flat path, not build a \
                     pool that starves its own dispatcher ({report:?})"
            );
            continue;
        }
        assert!(
            report.pool_built,
            "requested width {requested} built no persistent pool at all, so a decode \
                 row labelled t={requested} never dispatched to one ({report:?})"
        );

        let effective = requested.min(report.available);

        if report.nodes > 1 {
            // `split_workers` + `reserve_split_headroom` rebalance per node,
            // so only the bound is contractual on a NUMA host.
            assert!(
                report.workers >= 1 && report.workers <= effective,
                "a NUMA-split pool realized {} workers, outside the contractual \
                     1..={effective} ({report:?})",
                report.workers
            );
            continue;
        }

        saw_full_subscription |= report.allowed >= 2 && effective >= report.allowed;

        // The placement half of the same label, in two parts that must not
        // be confused with each other.
        //
        // (1) POLICY-NEUTRAL, always required: the placement the pool
        // reports must be the placement actually in force. This is the
        // #1792 defect -- the only user-facing placement control was inert,
        // and a runtime that reports `realized=16 as_requested` while
        // running somewhere else is wrong under *every* policy. Nothing
        // here says where workers ought to run.
        assert_placement_is_honest(&report);

        // Anti-vacuity, per width rather than per sweep.
        // `assert_placement_is_honest` is a no-op on `None`, so a verdict
        // that stops being produced turns the check above into decoration
        // that still passes.
        //
        // The condition is `fully_pinned && worker_masks_readable`, reported by the
        // child, and deliberately *not* `distinct_cores.is_some()`. An
        // earlier version used the latter and was wrong:
        // `planned_placement_is_one_worker_per_physical_core` answers `Some(false)`
        // for a partially pinned pool, while `placement_verdict` answers
        // `None` for that same pool, so a single failed
        // `sched_setaffinity` -- a CPU offlined or dropped from the cpuset
        // between assignment and pin -- would have tripped this assertion
        // on a legitimately configured host. A false failure here is worse
        // than a missed detection, because the cheap way out of it is to
        // weaken the guard back into decoration.
        //
        // `None` remains the correct answer for an unpinned or partially
        // pinned pool, and demanding a verdict there would assert a pinning
        // policy this half of the test is specifically not allowed to
        // assert.
        //
        // An earlier version also accumulated `saw_honesty_check |= ...`
        // across the sweep and asserted it once at the end. The mutation
        // battery showed that guard was never load-bearing: its
        // precondition was identical to the skip condition of
        // `a_pool_that_misreports_its_placement_is_caught_end_to_end`,
        // whose control arm already asserts `Some(true)` at width 2 -- a
        // strictly stronger claim -- and one width contributing satisfied
        // it for all five. The per-width form catches what neither did:
        // verdicts disappearing for widths 4/8/16 while width 2 keeps
        // working.
        // Asserting mask readability rather than skipping on it is what
        // keeps "the cross-check was disabled outright" a failure instead
        // of a silent skip -- an earlier version tolerated it and the
        // mutation battery immediately showed P4 escaping through it.
        //
        // The escape hatch is the *parent's own* probe of the *same
        // mechanism*, not a tolerated `false`. It used to be a
        // `read_dir("/proc/self/task")`, which was the right cross-signal
        // while the child scanned `/proc` -- and became the wrong one the
        // moment the child switched to `sched_getaffinity`. A container
        // with `/proc` mounted normally and a seccomp policy denying
        // `sched_getaffinity` would then have failed here for a legitimate
        // host limitation. Probing the query the child actually uses keeps
        // the escape hatch tied to the capability it is excusing, and it is
        // still independent of whatever the child's cross-check does, so a
        // broken cross-check on a healthy host still fails.
        assert!(
            report.worker_masks_readable || parent_cannot_query_its_own_affinity(),
            "width {requested}: this process can read its own thread affinity but the \
                 child could not, so the failure is in the cross-check rather than the host \
                 -- the placement cross-check is not running ({report:?})"
        );

        assert!(
            !(report.fully_pinned && report.worker_masks_readable)
                || report.placement_honest.is_some(),
            "width {requested}: every worker is pinned and every mask was readable, so the \
                 cross-check was answerable, yet no honesty verdict came back -- \
                 `worker_cpus()` went unverified at this width and the #1792 class is \
                 unguarded here ({report:?})"
        );

        // The other direction, so the guard above cannot be silenced by
        // misreporting the host fact it keys off: a verdict is only
        // producible from a fully pinned pool, so one that exists while
        // `pinned=0` means the two disagree and one of them is lying.
        assert!(
            report.placement_honest.is_none()
                || (report.fully_pinned && report.worker_masks_readable),
            "width {requested}: a placement verdict was produced while the child \
                 reports it could not have produced one (pinned={}, proc={}), so the \
                 honesty check and the host facts its guard keys off disagree about the \
                 same pool ({report:?})",
            report.fully_pinned,
            report.worker_masks_readable
        );

        // (2) The pool must report *which* placement policy it applied,
        // and that report must be one the child could actually have
        // produced. This replaces an unconditional one-worker-per-physical
        // -core assertion that used to live here.
        //
        // Why it had to go: one worker per physical core is #1729's
        // *spread* policy, not a law. It measures better on a quiet host
        // and ~26% worse with a single ~90% co-tenant, because a compact
        // pool leaves half the box for the co-tenant to land on. The
        // standing user direction
        // (`.squad/decisions/inbox/copilot-cpu-shared-host-default-2026-08-23.md`,
        // via #1729) is that a policy which wins only under exclusive
        // quiet-host conditions is not a valid default -- so the default
        // sweep asserting that policy makes #1802's shared default
        // unlandable, and the path of least resistance for whoever hits it
        // is to weaken the assertion rather than fix its shape.
        //
        // The honest, policy-neutral claim -- "the pool places workers
        // where it says it places them" -- is part (1) above, and it holds
        // under every policy. Where the *spread* policy is what is being
        // asked for, it is asserted explicitly, by
        // `an_explicit_spread_policy_places_one_worker_per_physical_core`,
        // which selects it rather than assuming it.
        // Equality with the shipped default rather than membership in the
        // accepted set. Membership could not fail: the child prints
        // `CorePlacement::as_str()`, which is total over the enum, so the
        // field is always one of them. Equality is a real claim -- this arm
        // removes `DECODE_PLACEMENT_ENV` from the child, so it fails if an
        // ambient value leaks in or `from_env` reads the wrong variable,
        // and it has to be updated deliberately when #1802 flips the
        // default, which is the discipline this test is arguing for.
        assert_eq!(
            report.placement_policy,
            crate::decode_affinity::CorePlacement::default().as_str(),
            "width {requested}: the default arm removes the placement variable from \
                 the child, so the child must report the policy that ships -- it reported \
                 `{}` ({report:?})",
            report.placement_policy
        );

        // The realized placement must be a code the apparatus can act on.
        // `no-affinity-query` on a target that *has* the query means the
        // observation was switched off, which is the exact shape of a check
        // that cannot fail. Note this asserts nothing about *where* the
        // workers went.
        assert!(
            !crate::decode_affinity::affinity_observation_supported()
                || report.realized != "no-affinity-query",
            "width {requested}: this target has a per-thread affinity query, yet the \
                 child reported it had none -- the realized-placement observation is \
                 switched off, which is the exact shape of a check that cannot fail \
                 ({report:?})"
        );
        assert!(
            report.realized != "affinity-query-failed",
            "width {requested}: at least one worker could not read the affinity in \
                 force for it, so its placement is unknown rather than correct -- an \
                 unreadable mask must never be scored as a placed worker ({report:?})"
        );

        // Anti-vacuity for the honesty half, per width. `saw_placement_check`
        // used to count widths at which the *planner's* one-per-core policy
        // was asserted; there is no such assertion here any more, so it
        // counts widths at which a policy-neutral verdict was actually
        // produced. A counter that outlives the check it counted is worse
        // than no counter, because it keeps reporting coverage that stopped
        // existing.
        saw_placement_check |= report.placement_honest.is_some();
        saw_realized_placement_check |= crate::decode_affinity::affinity_observation_supported()
            && report.fully_pinned
            && report.workers <= report.cores
            && report.placement_honest == Some(true);

        assert_eq!(
            report.workers, effective,
            "requested width {requested} realized {} compute lanes, not the {effective} \
                 it asked for ({report:?}) -- a decode benchmark row labelled t={requested} \
                 would be reporting a width it never ran",
            report.workers
        );
    }

    // Say out loud when only the easy half ran. On a host with more allowed
    // CPUs than the probe cap, no swept width reaches full subscription --
    // so the dispatcher-shard path that #1746 broke goes unexercised and a
    // green run here would mean less than it appears to. Derive this from
    // what the children reported rather than from host assumptions, and
    // only require it where the probe was actually capable of firing.
    if (2..=SPMD_WIDTH_FULL_SUBSCRIPTION_CAP).contains(&allowed_now) {
        assert!(
            saw_full_subscription,
            "no swept width reached full subscription on a {allowed_now}-CPU cpuset, so \
                 the reservation path went untested and only the no-op half of the contract \
                 was checked -- the full-subscription probe is not doing its job"
        );
    }

    // Same reasoning for the placement half: if no swept width was pinned
    // and inside the core budget, every placement assertion above was
    // skipped and this test verified width only -- exactly the blind spot
    // it was extended to close. An unpinned host is a legitimate reason,
    // but it has to be stated rather than silently passed.
    //
    // The condition was `allowed_now >= 2 && core_topology::host().is_some()`
    // and that second term made the guard self-defeating: it is predicated
    // on the runtime success of the very call whose failure it exists to
    // report, so a detection regression silenced the placement checks *and*
    // this guard together, and the sweep still passed. It is now keyed on
    // `DETECTION_SUPPORTED`, a compile-time property of the target, which
    // cannot become false on a host that should have answered --
    // `require_host_for_placement` panics there instead.
    if crate::core_topology::DETECTION_SUPPORTED {
        crate::core_topology::require_host_for_placement()
            .expect("DETECTION_SUPPORTED targets must resolve a topology or panic");
    }
    if allowed_now >= 2 && crate::core_topology::DETECTION_SUPPORTED {
        assert!(
            saw_placement_check
                || !crate::decode_affinity::pinning_supported()
                || !crate::decode_affinity::affinity_observation_supported(),
            "no swept width produced a placement-honesty verdict on a \
                 {allowed_now}-CPU cpuset that supports pinning and can read affinity \
                 back, so `worker_cpus()` went unverified at every width and the sweep \
                 checked the worker count only"
        );
        // Separate counter from `saw_placement_check`, because the two can
        // diverge in exactly the direction that matters: a verdict of
        // `Some(false)` still counts as "the check ran", while this one
        // counts only widths where the check ran *and* the pool passed it
        // with room to spare. A single flag would let a sweep in which
        // every verdict was negative report the same coverage as one in
        // which every verdict was positive.
        assert!(
            saw_realized_placement_check
                || !crate::decode_affinity::pinning_supported()
                || !crate::decode_affinity::affinity_observation_supported(),
            "no swept width produced a checkable *realized* placement on a \
                 {allowed_now}-CPU cpuset that supports pinning and can read affinity \
                 back, so every assertion about where the workers actually ran was \
                 skipped and the sweep verified only what the planner intended"
        );
    }
}
