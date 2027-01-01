use super::*;

/// If the planner cannot produce a CPU set -- no topology, an empty
/// intersection, a platform without pinning -- the default placement stays
/// in charge rather than the pool silently running unpinned.
#[test]
fn an_unresolvable_plan_falls_back_to_default_placement() {
    let no_allowed = || panic!("the allowed set is only for `off`");
    assert!(
        explicit_affinity_shards_for(ExplicitAffinity::FromPlan, 4, 0, || None, no_allowed)
            .is_none()
    );
    assert!(
        explicit_affinity_shards_for(
            ExplicitAffinity::FromPlan,
            4,
            0,
            || Some(Vec::new()),
            no_allowed
        )
        .is_none()
    );
    assert!(
        explicit_affinity_shards_for(
            ExplicitAffinity::DeferToDefault,
            4,
            0,
            || panic!("deferring must not consult the plan"),
            || panic!("deferring must not consult the allowed set"),
        )
        .is_none(),
        "deferring must consult nothing at all"
    );
}

/// The regression this fixes, stated as the property that failed: two
/// different explicit requests must not produce identical placement.
///
/// Before the fix both went through `sched_getaffinity` and were
/// byte-identical, which is why the knob could be inert without any test
/// noticing. Reverting `node_shards` to ignore the request makes this fail.
#[test]
fn different_affinity_requests_do_not_collapse_to_the_same_placement() {
    let planned = || Some(vec![16, 17, 18, 19]);
    let off =
        explicit_affinity_shards_for(ExplicitAffinity::Unpinned, 4, 0, planned, || Some(vec![16]))
            .expect("`off` is honored");
    let node =
        explicit_affinity_shards_for(ExplicitAffinity::FromPlan, 4, 0, planned, || Some(vec![16]))
            .expect("`node:<index>` is honored");
    assert_ne!(
        off[0].cpus, node[0].cpus,
        "`off` and `node:<index>` must not resolve to the same CPU set"
    );
    assert!(off[0].cpus.is_empty());
    let mut node_cpus = node[0].cpus.clone();
    node_cpus.sort_unstable();
    assert_eq!(node_cpus, vec![16, 17, 18, 19]);
}

/// The name workers are spawned with must still be recognisable after
/// Linux truncates it.
///
/// Not arch-gated: the identity being checked is string arithmetic, and the
/// drift it guards against -- someone renaming the spawn site -- happens on
/// whatever platform the rename is written on, not on the one that reads
/// `/proc`. A filter that matches nothing does not fail; it returns "no
/// threads", which is the passing answer for every caller of the scan.
#[test]
fn the_worker_name_survives_proc_truncation() {
    assert!(
        SPMD_THREAD_NAME_PREFIX.len() <= COMM_MAX_BYTES,
        "the prefix the scan filters on is itself truncated by comm, so it \
             can never match: {SPMD_THREAD_NAME_PREFIX:?}"
    );
    // Built exactly as the spawn site builds it, with a node/index pair a
    // stock 2-core runner reaches.
    let spawned = format!("{SPMD_THREAD_NAME_PREFIX}-n0-1");
    assert!(
        spawned.len() > COMM_MAX_BYTES,
        "the name is no longer truncated, so this test has stopped \
             describing what /proc holds: {spawned:?}"
    );
    assert_eq!(
        &spawned[..COMM_MAX_BYTES],
        SPMD_THREAD_NAME_PREFIX,
        "what /proc keeps of a worker's name is not what the scan looks for"
    );
}

/// A `comm` that cannot be read is blindness, never "no worker here".
#[test]
#[cfg(target_os = "linux")]
fn an_unreadable_comm_makes_the_scan_blind() {
    let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    assert!(matches!(
        classify_worker_comm(Err(denied)),
        CommRead::Blind(_)
    ));
    let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    let blind = tally_worker_comms([Ok(SPMD_THREAD_NAME_PREFIX.to_string()), Err(denied)]);
    assert!(
        blind.is_err(),
        "a scan that could not read one of its tasks reported a count \
             anyway: {blind:?}"
    );
}

/// A task that exits mid-scan is the outcome the callers want, not a fault.
///
/// Both errnos, because `read_to_string` is `open` then `read` and the task
/// can vanish between them. `ESRCH` is the one that bites: it is not in
/// Rust's errno mapping, so it arrives as `Uncategorized` and any
/// kind-based test for "vanished" misses it.
#[test]
#[cfg(target_os = "linux")]
fn a_task_that_exits_mid_scan_is_not_blindness() {
    let gone = std::io::Error::from(std::io::ErrorKind::NotFound);
    assert_eq!(classify_worker_comm(Err(gone)), CommRead::Vanished);

    let raced = std::io::Error::from_raw_os_error(libc::ESRCH);
    assert_ne!(
        raced.kind(),
        std::io::ErrorKind::NotFound,
        "ESRCH now maps to NotFound, so the raw-errno arm below is dead \
             code -- re-derive it rather than deleting either half"
    );
    assert_eq!(classify_worker_comm(Err(raced)), CommRead::Vanished);

    let gone = std::io::Error::from(std::io::ErrorKind::NotFound);
    let raced = std::io::Error::from_raw_os_error(libc::ESRCH);
    assert_eq!(
        tally_worker_comms([
            Ok(format!("{SPMD_THREAD_NAME_PREFIX}\n")),
            Err(gone),
            Err(raced),
            Ok("main\n".to_string()),
        ]),
        Ok(1),
        "a worker leaving under the scan must not stop it counting"
    );
}

/// Blindness is decided by errno, not by `ErrorKind`.
///
/// `ESRCH` and `ENXIO` are indistinguishable as kinds -- both arrive as
/// `Uncategorized` -- and they are opposite verdicts: the first is a
/// correct teardown, the second is an instrument that cannot see. A
/// kind-based rule has to be wrong about one of them. (`EIO` is also real
/// blindness even after newer Rust standard libraries categorized it as
/// `ErrorKind::InputOutputError`.)
#[test]
#[cfg(target_os = "linux")]
fn an_uncategorized_error_is_not_by_itself_a_vanished_task() {
    let unreadable = std::io::Error::from_raw_os_error(libc::ENXIO);
    assert_eq!(
        unreadable.kind(),
        std::io::Error::from_raw_os_error(libc::ESRCH).kind(),
        "this test only means something while ENXIO and ESRCH share a kind"
    );
    assert!(matches!(
        classify_worker_comm(Err(unreadable)),
        CommRead::Blind(_)
    ));
    assert!(matches!(
        classify_worker_comm(Err(std::io::Error::from_raw_os_error(libc::EIO))),
        CommRead::Blind(_)
    ));
}

/// The empty tally is blindness, not "every worker left".
///
/// This is the case that made the old scan a false oracle: `0` is the
/// passing value for [`a_failed_build_leaves_no_workers_running`], so a
/// scan that could see nothing agreed that nothing survived.
#[test]
#[cfg(target_os = "linux")]
fn a_scan_that_read_nothing_is_never_reported_as_no_survivors() {
    let empty: [std::io::Result<String>; 0] = [];
    assert!(
        tally_worker_comms(empty).is_err(),
        "a scan that read no task at all reported zero survivors, which is \
             the same answer a clean teardown gives"
    );
    let all_denied = (0..4)
        .map(|_| Err::<String, _>(std::io::Error::from(std::io::ErrorKind::PermissionDenied)));
    assert!(tally_worker_comms(all_denied).is_err());
}

/// The real scan must be able to see this process, on any host CI uses.
///
/// Fails closed: if `/proc/self/task` ever stops being readable here, that
/// is reported rather than quietly turning two teardown tests vacuous.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore = "Miri has no /proc")]
fn the_live_scan_can_see_this_process() {
    let seen = try_live_spmd_worker_threads();
    assert!(
        seen.is_ok(),
        "the surviving-worker scan cannot read this process's own threads, \
             so every count it feeds is vacuous: {seen:?}"
    );
}
