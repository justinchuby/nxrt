use super::*;

#[cfg(target_os = "linux")]
pub(super) fn active_decode_physical_cores(
    pool: &crate::decode_spmd::SpmdDecodePools,
) -> Option<usize> {
    let topology = crate::core_topology::require_host_for_placement().ok()?;
    let mut cpus = Vec::new();
    for placement in pool.worker_placements() {
        cpus.extend_from_slice(placement.observed.cpus()?);
    }
    let tid = pool.dispatcher_thread_id()?;
    let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).ok()?;
    let dispatcher = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .and_then(nxrt_hostmon::parse_cpu_list)?;
    cpus.extend(dispatcher);
    cpus.sort_unstable();
    cpus.dedup();
    Some(topology.physical_cores_within(&cpus))
}

#[cfg(target_os = "linux")]
pub(super) fn parse_test_cpu_mask(raw: &str) -> Vec<usize> {
    let cpus: Vec<usize> = raw
        .split(',')
        .map(|cpu| {
            cpu.parse()
                .unwrap_or_else(|_| panic!("`{raw}` is not a comma-separated CPU mask"))
        })
        .collect();
    assert!(!cpus.is_empty(), "the requested CPU mask must not be empty");
    assert!(
        cpus.windows(2).all(|pair| pair[0] < pair[1]),
        "the requested CPU mask must be sorted and unique: {cpus:?}"
    );
    cpus
}

/// Apply and read back the exact mask before any worker pool exists.
#[cfg(target_os = "linux")]
pub(super) fn apply_exact_test_affinity_mask(requested: &[usize]) {
    crate::decode_affinity::set_current_thread_affinity(requested)
        .unwrap_or_else(|reason| panic!("apply exact child affinity {requested:?}: {reason}"));
    let observed = crate::decode_affinity::allowed_cpus()
        .expect("Linux applied an affinity mask but could not read it back");
    assert_eq!(
        observed, requested,
        "sched_setaffinity reported success but sched_getaffinity did not return the \
             exact requested set; the pool must not be constructed on a different mask"
    );
}

#[cfg(target_os = "linux")]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct AffinityFixtureSkip {
    pub(super) reason: String,
}

#[cfg(target_os = "linux")]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum AffinityFixtureOutcome {
    Ready(Vec<usize>),
    Skipped(AffinityFixtureSkip),
}

#[cfg(target_os = "linux")]
pub(super) fn record_affinity_fixture_skip(case: &str, skip: &AffinityFixtureSkip) {
    use std::io::Write;
    assert!(
        !skip.reason.trim().is_empty(),
        "an affinity fixture skip must state its missing premise"
    );
    let mut err = std::io::stderr();
    let _ = writeln!(
        err,
        "{AFFINITY_FIXTURE_SKIP_MARKER} case={case} reason={}",
        skip.reason
    );
    let _ = err.flush();
}

#[cfg(target_os = "linux")]
pub(super) fn numa_node_cpu_sets(
    allowed: &[usize],
    numa: Option<&crate::decode_affinity::NumaTopology>,
) -> Vec<Vec<usize>> {
    numa.and_then(|numa| {
        numa.restrict_to_allowed(Some(allowed))
            .split_workers(allowed.len())
    })
    .map(|shards| shards.into_iter().map(|shard| shard.cpus).collect())
    .unwrap_or_else(|| vec![allowed.to_vec()])
}

#[cfg(target_os = "linux")]
pub(super) fn contiguous_default_width_mask(
    node_cpu_sets: &[Vec<usize>],
    topology: &crate::core_topology::CoreTopology,
) -> AffinityFixtureOutcome {
    const MAX_CPUS: usize = 8;
    for node in node_cpu_sets {
        let mut node = node.clone();
        node.sort_unstable();
        node.dedup();
        let mut start = 0;
        while start < node.len() {
            let mut end = start + 1;
            while end < node.len() && node[end] == node[end - 1] + 1 {
                end += 1;
            }
            let run = &node[start..end];
            for width in (2..=run.len().min(MAX_CPUS)).rev() {
                for mask in run.windows(width) {
                    if topology.physical_cores_within(mask) >= 2 {
                        return AffinityFixtureOutcome::Ready(mask.to_vec());
                    }
                }
            }
            start = end;
        }
    }
    AffinityFixtureOutcome::Skipped(AffinityFixtureSkip {
        reason: "the allowed set contains no numerically contiguous run spanning at least \
                     two physical cores"
            .to_string(),
    })
}

#[cfg(target_os = "linux")]
pub(super) fn one_cpu_per_core(
    allowed: &[usize],
    topology: &crate::core_topology::CoreTopology,
    prefer_non_leader: bool,
) -> Vec<usize> {
    let allowed: std::collections::BTreeSet<usize> = allowed.iter().copied().collect();
    let mut represented = std::collections::BTreeSet::new();
    let mut selected = Vec::new();
    for core in topology.cores() {
        let inside: Vec<usize> = core
            .iter()
            .copied()
            .filter(|cpu| allowed.contains(cpu))
            .collect();
        if let Some(&cpu) = if prefer_non_leader {
            inside.last()
        } else {
            inside.first()
        } {
            selected.push(cpu);
            represented.extend(inside);
        }
    }
    selected.extend(
        allowed
            .iter()
            .copied()
            .filter(|cpu| !represented.contains(cpu)),
    );
    selected.sort_unstable();
    selected
}

#[cfg(target_os = "linux")]
pub(super) fn sparse_multi_node_default_width_mask(
    node_cpu_sets: &[Vec<usize>],
    topology: &crate::core_topology::CoreTopology,
) -> AffinityFixtureOutcome {
    const MAX_NODES: usize = 4;
    let mut mask = Vec::new();
    let mut selected_nodes = 0;
    for node in node_cpu_sets {
        let representatives = one_cpu_per_core(node, topology, selected_nodes % 2 == 1);
        if representatives.len() < 2 {
            continue;
        }
        mask.push(representatives[0]);
        mask.push(*representatives.last().unwrap());
        selected_nodes += 1;
        if selected_nodes == MAX_NODES {
            break;
        }
    }
    mask.sort_unstable();
    mask.dedup();
    if selected_nodes < 2 {
        return AffinityFixtureOutcome::Skipped(AffinityFixtureSkip {
            reason: "the allowed set does not expose two NUMA nodes with at least two \
                         physical cores each"
                .to_string(),
        });
    }
    if mask.windows(2).all(|pair| pair[1] == pair[0] + 1) {
        return AffinityFixtureOutcome::Skipped(AffinityFixtureSkip {
            reason: "the available multi-node representatives form only a contiguous CPU \
                         range, so this host cannot express the sparse-mask premise"
                .to_string(),
        });
    }
    AffinityFixtureOutcome::Ready(mask)
}

pub(super) fn realized_width_report(requested: usize) -> RealizedWidth {
    realized_width_report_with(requested, false, None)
}

/// Spawn the child with **no** explicit width on an exact caller-supplied
/// CPU mask.
#[cfg(target_os = "linux")]
pub(super) fn realized_default_width_report(mask: &[usize]) -> RealizedWidth {
    realized_default_width_report_with(mask, None)
}

#[cfg(target_os = "linux")]
pub(super) fn realized_default_width_report_with(
    mask: &[usize],
    placement: Option<crate::decode_affinity::CorePlacement>,
) -> RealizedWidth {
    realized_width_report_inner(SPMD_WIDTH_CHILD_DEFAULT, None, false, placement, Some(mask))
}

/// The sweep's child, with the placement policy named rather than inherited.
///
/// `placement: None` removes [`crate::decode_affinity::DECODE_PLACEMENT_ENV`]
/// entirely, which is what "the default" means here -- the point of the
/// default arm is to measure whatever policy ships, not a policy the test
/// pinned down for its own convenience.
pub(super) fn realized_width_report_with(
    requested: usize,
    dishonest: bool,
    placement: Option<crate::decode_affinity::CorePlacement>,
) -> RealizedWidth {
    let width = requested.to_string();
    realized_width_report_inner(&width, Some(&width), dishonest, placement, None)
}

pub(super) fn realized_width_report_inner(
    child_value: &str,
    explicit_width: Option<&str>,
    dishonest: bool,
    placement: Option<crate::decode_affinity::CorePlacement>,
    affinity_mask: Option<&[usize]>,
) -> RealizedWidth {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::spmd_realized_width_subprocess")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(SPMD_WIDTH_CHILD_ENV, child_value)
        .env(crate::decode_spmd::PERSISTENT_POOL_ENV, "1")
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV)
        .env_remove(crate::decode_spmd::DECODE_SCHEDULE_ENV)
        .env_remove(SPMD_PARITY_CHILD_ENV);
    match affinity_mask {
        Some(mask) => {
            let mask = mask
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            command.env(SPMD_WIDTH_CHILD_MASK_ENV, mask);
        }
        None => {
            command.env_remove(SPMD_WIDTH_CHILD_MASK_ENV);
        }
    }
    // An explicit width bypasses the default resolver entirely, so the
    // default arm has to remove both -- inheriting either one from the
    // parent's own test environment would quietly turn the default arm
    // into a second explicit-width arm that always passes.
    match explicit_width {
        Some(width) => {
            command
                .env(DECODE_THREADS_ENV, width)
                .env("RAYON_NUM_THREADS", width);
        }
        None => {
            command
                .env_remove(DECODE_THREADS_ENV)
                .env_remove("RAYON_NUM_THREADS");
        }
    }
    match placement {
        Some(policy) => {
            command.env(
                crate::decode_affinity::DECODE_PLACEMENT_ENV,
                policy.as_str(),
            );
        }
        None => {
            command.env_remove(crate::decode_affinity::DECODE_PLACEMENT_ENV);
        }
    }
    // Never inherited: the sweep's honesty assertion would be meaningless
    // if an ambient value could switch the injection on, and unfalsifiable
    // if one could switch it off.
    if dishonest {
        command.env(PLACEMENT_DISHONEST_ENV, "1");
    } else {
        command.env_remove(PLACEMENT_DISHONEST_ENV);
    }

    // Bounded retry scoped to *exactly* the known environmental crash
    // signature, for the same reason `run_affinity_defer_child` carries one:
    // this child builds a pool of spinning workers, and on native Windows
    // ARM64 that occasionally faults the whole process with
    // `STATUS_ACCESS_VIOLATION` and empty stderr during pool build/teardown
    // (see #1745). A real assertion failure prints a Rust panic and so still
    // fails fast on the first attempt; on Linux this signature never occurs.
    let mut stdout = String::new();
    let mut attempts_used = 1;
    for attempt in 1..=SPMD_WIDTH_CHILD_MAX_ATTEMPTS {
        attempts_used = attempt;
        let output = command
            .output()
            .expect("run the realized-width child process");
        stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr);

        if is_environmental_access_violation_crash(
            output.status.success(),
            output.status.code(),
            &stdout,
            &stderr,
            SPMD_WIDTH_MARKER,
        ) && attempt < SPMD_WIDTH_CHILD_MAX_ATTEMPTS
        {
            record_environmental_retry(
                "spmd_realized_width",
                &format!("requested={child_value}"),
                attempt,
                SPMD_WIDTH_CHILD_MAX_ATTEMPTS,
            );
            std::thread::sleep(std::time::Duration::from_millis(100));
            continue;
        }

        assert!(
            output.status.success(),
            "realized-width child failed (requested={child_value}, status={}):\nstdout:\n{stdout}\n\
                 stderr:\n{stderr}",
            child_status_detail(&output.status)
        );
        break;
    }

    let report = stdout
        .lines()
        .find_map(|line| {
            line.find(SPMD_WIDTH_MARKER)
                .map(|at| &line[at + SPMD_WIDTH_MARKER.len()..])
        })
        .unwrap_or_else(|| {
            panic!("the child emitted no width report for child_value={child_value}:\n{stdout}")
        });
    let text = |key: &str| -> &str {
        let needle = format!("{key}=");
        report
            .split_whitespace()
            .find_map(|pair| pair.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("the width report is missing `{key}`: {report}"))
    };
    let field = |key: &str| -> usize {
        text(key)
            .parse()
            .unwrap_or_else(|_| panic!("`{key}` is not a decimal count: {report}"))
    };
    let tri = |key: &str| -> Option<bool> {
        match text(key) {
            "1" => Some(true),
            "0" => Some(false),
            "na" => None,
            other => panic!("`{key}` is not 1/0/na: {other}"),
        }
    };
    let report =
        RealizedWidth {
            requested: field("requested"),
            available: field("available"),
            allowed: field("allowed"),
            nodes: field("nodes"),
            workers: field("workers"),
            spawned_workers: field("spawned"),
            active_threads: field("active"),
            #[cfg(target_os = "linux")]
            active_physical_cores: match text("occupied") {
                "na" => None,
                count => Some(count.parse().unwrap_or_else(|_| {
                    panic!("`occupied` is not a physical-core count: {report}")
                })),
            },
            pool_built: field("pool") == 1,
            cores: field("cores"),
            planned_distinct_cores: tri("placement"),
            realized: text("realized").to_string(),
            placement_policy: text("policy").to_string(),
            allowed_cpus: match text("cpulist") {
                "na" => Vec::new(),
                list => list
                    .split(',')
                    .map(|cpu| {
                        cpu.parse()
                            .unwrap_or_else(|_| panic!("`cpulist` is not a CPU list: {report}"))
                    })
                    .collect(),
            },
            placement_honest: tri("honest"),
            fully_pinned: field("pinned") == 1,
            worker_masks_readable: field("proc") == 1,
            affinity_mask_applied: field("masked") == 1,
            attempts: attempts_used,
        };

    assert_eq!(
        report.active_threads,
        if report.pool_built {
            report.spawned_workers + 1
        } else {
            0
        },
        "the child report must count every resident worker plus its inline dispatcher \
             on every target ({report:?})"
    );

    // A retry is only ever consumed for an exit code of exactly
    // `STATUS_ACCESS_VIOLATION` (`0xC0000005`). A Linux exit status is
    // `0..=255`, or absent when the child was signalled, so it cannot equal
    // that NTSTATUS and the retry is structurally unreachable here. If this
    // fires, either the signature widened or something genuinely new is
    // crashing the child — both worth a red test rather than a silent
    // retry, which is the failure mode #1745 is made of.
    #[cfg(target_os = "linux")]
    assert_eq!(
        report.attempts, 1,
        "a realized-width child consumed {} attempts on Linux, where the environmental \
             STATUS_ACCESS_VIOLATION signature cannot occur ({report:?})",
        report.attempts
    );

    report
}

#[cfg(target_os = "linux")]
pub(super) fn assert_default_width_mask_case(
    case: &str,
    mask: &[usize],
    topology: &crate::core_topology::CoreTopology,
    numa: Option<&crate::decode_affinity::NumaTopology>,
) {
    let report = realized_default_width_report(mask);
    eprintln!(
        "default-width-live case={case} mask={mask:?} workers={} spawned={} \
             active={} realized={} policy={}",
        report.workers,
        report.spawned_workers,
        report.active_threads,
        report.realized,
        report.placement_policy
    );
    assert_eq!(
        report.requested, 0,
        "{case}: an explicit width leaked into the default-width child ({report:?})"
    );
    assert!(
        report.affinity_mask_applied,
        "{case}: the child did not report applying its exact affinity mask ({report:?})"
    );
    assert_eq!(
        report.allowed_cpus, mask,
        "{case}: the child constructed the pool on a different CPU set ({report:?})"
    );
    assert_eq!(
        report.allowed,
        mask.len(),
        "{case}: the reported allowed count disagrees with the exact mask ({report:?})"
    );
    let expectation = crate::persistent_pool_width::resolve_default_pool_width(
        crate::persistent_pool_width::DefaultPoolWidthInputs {
            allowed_cpus: Some(mask),
            core_topology: Some(topology),
            numa_topology: numa,
            available_parallelism: report.available,
            architecture_cap: default_persistent_architecture_cap(),
            service_cpus_per_numa_node:
                crate::persistent_pool_width::DEFAULT_SERVICE_CPUS_PER_NUMA_NODE,
            placement: crate::decode_affinity::CorePlacement::Compact,
        },
    )
    .expect("the applied non-empty mask must resolve a default pool width");
    let cores = expectation
        .physical_cores
        .expect("the integration fixture supplies a detected physical topology");
    assert_eq!(report.cores, cores, "{case}: {report:?}");
    match expectation.disposition {
        crate::persistent_pool_width::DefaultPoolDisposition::FlatSingleCpu => {
            assert!(
                !report.pool_built,
                "{case}: a single-CPU mask must take the documented flat fallback ({report:?})"
            );
            assert_eq!(
                (report.nodes, report.workers),
                (0, 0),
                "{case}: a declined pool must not report nodes or workers ({report:?})"
            );
        }
        crate::persistent_pool_width::DefaultPoolDisposition::Pool(layout) => {
            assert!(report.pool_built, "{case}: no pool was built ({report:?})");
            assert_eq!(report.nodes, layout.shards.len(), "{case}: {report:?}");
            assert_eq!(
                report.workers,
                layout.realized_workers(),
                "{case}: the observed pool must realize the shared production width plan \
                     after its global {}-worker clamp and per-node service-core reserve \
                     ({report:?})",
                expectation.global_workers
            );
            assert_eq!(
                report.active_threads,
                report.spawned_workers + 1,
                "{case}: the dispatcher was not included in the live scheduling-capacity \
                     measurement ({report:?})"
            );
            assert_eq!(
                report.placement_policy, "compact",
                "{case}: the unset selector must report the shared-host policy \
                     ({report:?})"
            );
            if report.spawned_workers == 0 {
                assert_eq!(
                    (report.workers, report.active_threads),
                    (1, 1),
                    "{case}: a dispatcher-only pool must retain one compute lane on one \
                         active thread ({report:?})"
                );
                assert_eq!(
                    (
                        report.planned_distinct_cores,
                        report.placement_honest,
                        report.fully_pinned,
                        report.worker_masks_readable,
                    ),
                    (None, None, false, false),
                    "{case}: a dispatcher-only pool must not invent worker-placement \
                         evidence ({report:?})"
                );
            } else {
                assert!(
                    report.planned_distinct_cores.is_some(),
                    "{case}: the planner did not classify the selected placement \
                         ({report:?})"
                );
                assert!(
                    report.fully_pinned && report.worker_masks_readable,
                    "{case}: every worker must be pinned and read back its own mask \
                         ({report:?})"
                );
                assert_eq!(
                    report.placement_honest,
                    Some(true),
                    "{case}: worker-observed masks must exactly match the requested \
                         placement ({report:?})"
                );
            }
            let logical_headroom = report.allowed.saturating_sub(report.active_threads);
            assert!(
                logical_headroom >= report.allowed / 2,
                "{case}: {} spawned workers plus the dispatcher consume {} of {} allowed \
                     CPUs, leaving only {logical_headroom} for co-tenants ({report:?})",
                report.spawned_workers,
                report.active_threads,
                report.allowed
            );
        }
    }
}

/// The widest swept width that can still be one-per-core on this host, or
/// `None` when the host cannot answer the question at all.
///
/// Returning `None` for an unsupported platform is a *skip with a reason*;
/// it is never conflated with a passing answer, and every caller says out
/// loud which of the two it got.
pub(super) fn placement_probe_width() -> Option<(usize, usize)> {
    if !crate::core_topology::DETECTION_SUPPORTED
        || !crate::decode_affinity::pinning_supported()
        || !crate::decode_affinity::affinity_observation_supported()
    {
        return None;
    }
    let allowed = crate::decode_affinity::allowed_cpus()?;
    let topology = crate::core_topology::require_host_for_placement()
        .expect("DETECTION_SUPPORTED targets must resolve a topology or panic");
    let cores = topology.physical_cores_within(&allowed);
    // Leave the dispatcher its reserved CPU, so the requested width is one
    // the pool can actually realize one-per-core.
    let width = cores.saturating_sub(1).min(8);
    (width >= 2).then_some((width, cores))
}
