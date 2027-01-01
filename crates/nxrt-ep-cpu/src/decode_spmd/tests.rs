use super::*;

fn two_group_pool() -> SpmdDecodePools {
    let shards = vec![
        NodeShard {
            index: 0,
            cpus: vec![],
            workers: 2,
        },
        NodeShard {
            index: 1,
            cpus: vec![],
            workers: 2,
        },
    ];
    SpmdDecodePools::build_with_schedule(&shards, DecodeSchedule::Fixed, false)
}

fn single_group_pool(workers: usize) -> SpmdDecodePools {
    single_group_pool_with_schedule(workers, DecodeSchedule::Fixed)
}

fn single_group_pool_with_schedule(workers: usize, schedule: DecodeSchedule) -> SpmdDecodePools {
    let shards = vec![NodeShard {
        index: 0,
        cpus: vec![],
        workers,
    }];
    SpmdDecodePools::build_with_schedule(&shards, schedule, false)
}

/// A single group of `threads` spawned workers plus a dispatcher-owned
/// shard: the layout an explicit `NXRT_CPU_DECODE_THREADS=threads + 1`
/// budget produces once the headroom reservation has taken its CPU back.
fn dispatcher_shard_pool(threads: usize) -> SpmdDecodePools {
    let shards = vec![NodeShard {
        index: 0,
        cpus: vec![],
        workers: threads,
    }];
    SpmdDecodePools::build_with_schedule(&shards, DecodeSchedule::Fixed, true)
}

/// Whether this environment can pin a thread to every one of `cpus`.
///
/// Probes the pinning primitive *directly* rather than through the pool, so
/// it stays independent of the bookkeeping under test: a defect that made
/// `worker_cpus` report nothing must not also switch these tests off.
///
/// It probes the exact CPUs the caller will use, not a representative one.
/// Under Miri the affinity shim accepts cpu 0 and rejects the rest, so a
/// single-CPU probe reports "pinning works" and the test then fails on the
/// sandbox's virtual topology instead of on the pool.
fn environment_can_pin(cpus: &[usize]) -> bool {
    let can = !cpus.is_empty()
        && cpus.iter().all(|&cpu| {
            std::thread::spawn(move || {
                crate::decode_affinity::pin_current_thread_to_cpu(cpu).is_ok()
            })
            .join()
            .unwrap_or(false)
        });
    // Every caller treats `false` as a skip, so on a lane that declared
    // placement checks mandatory this one helper is the switch that turns
    // seven of them off at once. Refusing to pin is a real property of a
    // sandbox and a legitimate skip elsewhere; it is not a pass.
    assert!(
        can || !crate::core_topology::placement_tests_required(),
        "{}=1 but this environment refuses to pin a thread to {cpus:?}, which turns every \
             observed-placement check in this crate into a no-op that still reports success. \
             Either the lane must not require placement tests or the confinement must be lifted.",
        crate::core_topology::REQUIRE_PLACEMENT_ENV
    );
    can
}

/// Selects child mode for [`ready_leak_child`].
#[cfg(target_os = "linux")]
const READY_LEAK_CHILD_ENV: &str = "NXRT_TEST_READY_LEAK_CHILD";

/// What one `/proc/self/task/<tid>/comm` read told the scan.
///
/// Split out from the scan so the three cases can be asserted directly. The
/// distinction that matters is between the last two: a task that exited
/// mid-scan is *not* a surviving worker and must not stop the count, while
/// a name that could not be read for any other reason means the scan cannot
/// see and its count is not evidence of anything.
#[cfg(target_os = "linux")]
#[derive(Debug, PartialEq, Eq)]
enum CommRead {
    /// The name was read; `true` if it marks an SPMD decode worker.
    Named(bool),
    /// The task exited between the directory listing and the read.
    Vanished,
    /// The name is unreadable, so this scan is blind.
    Blind(String),
}

/// Classify one `comm` read. See [`CommRead`].
#[cfg(target_os = "linux")]
fn classify_worker_comm(read: std::io::Result<String>) -> CommRead {
    match read {
        Ok(comm) => CommRead::Named(comm.trim_end().starts_with(SPMD_THREAD_NAME_PREFIX)),
        // Threads come and go under a scan that is not a snapshot, and the
        // one case this races with -- a worker leaving -- is the outcome the
        // callers are hoping for. Not blindness.
        //
        // Two errnos, because `read_to_string` is `open` then `read` and a
        // task can vanish between them. Gone before the `open` is `ENOENT`;
        // gone before the first `read` makes `comm_show` fail its
        // `get_proc_task` and return `ESRCH` (`man 5 proc`: an exited
        // thread's files give "ESRCH or ENOENT"). `ESRCH` has to be matched
        // on the raw errno: Rust's `decode_error_kind` has no mapping for
        // it, so it arrives as `ErrorKind::Uncategorized`, which is *also*
        // what `EIO` arrives as -- and `EIO` is real blindness. Matching the
        // kind rather than the errno would either panic on a correct
        // teardown or excuse a broken one.
        //
        // This is not a theoretical window. `shutdown_join_child` counts
        // immediately after `shutdown_pools` joins, and this file already
        // documents that regime: "the futex that unblocks `join` is
        // signalled before the kernel unhashes the task". That is the peak
        // `ESRCH` window, entered on the *success* path.
        Err(err)
            if err.kind() == std::io::ErrorKind::NotFound
                || err.raw_os_error() == Some(libc::ESRCH) =>
        {
            CommRead::Vanished
        }
        Err(err) => CommRead::Blind(err.to_string()),
    }
}

/// Threads in this process whose name marks them as SPMD decode workers.
///
/// The 15-byte `comm` truncation is why this is a prefix test and why it is
/// only sound in a single-pool process.
///
/// Panics rather than returning a count it cannot stand behind. This reads
/// harsh for a helper, but `0` is the *passing* value for
/// [`a_failed_build_leaves_no_workers_running`], so the previous
/// `else { return 0 }` on an unlistable `/proc` made the test report success
/// exactly when it had gone blind -- a scan that can see nothing agrees that
/// nothing survived. The other caller was already guarded, by
/// `spmd_threads_before > 0` in `realized_width_child`'s parent; this puts
/// the guarantee in the instrument instead of in one of its two users.
#[cfg(target_os = "linux")]
fn live_spmd_worker_threads() -> usize {
    match try_live_spmd_worker_threads() {
        Ok(workers) => workers,
        Err(reason) => panic!(
            "the surviving-worker scan went blind, so its count is not \
                 evidence either way: {reason}"
        ),
    }
}

/// [`live_spmd_worker_threads`] with the blindness reported rather than
/// raised, so the fail-closed policy is testable.
#[cfg(target_os = "linux")]
fn try_live_spmd_worker_threads() -> Result<usize, String> {
    let entries = std::fs::read_dir("/proc/self/task")
        .map_err(|err| format!("/proc/self/task could not be listed: {err}"))?;
    tally_worker_comms(
        entries
            .filter_map(Result::ok)
            .map(|entry| std::fs::read_to_string(entry.path().join("comm"))),
    )
}

/// Count the SPMD workers among a sequence of `comm` reads, or report why
/// the sequence cannot be counted.
///
/// Takes the reads as an argument rather than performing them, so the
/// blind cases below have deterministic negative controls: `/proc` cannot
/// be made to fail on demand, and a policy that is only ever exercised by
/// the happy path is a policy nobody has tested.
#[cfg(target_os = "linux")]
fn tally_worker_comms(
    reads: impl IntoIterator<Item = std::io::Result<String>>,
) -> Result<usize, String> {
    let mut named = 0usize;
    let mut workers = 0usize;
    for read in reads {
        match classify_worker_comm(read) {
            CommRead::Named(is_worker) => {
                named += 1;
                workers += usize::from(is_worker);
            }
            CommRead::Vanished => {}
            CommRead::Blind(reason) => {
                return Err(format!("a task's comm is unreadable: {reason}"));
            }
        }
    }
    // A listable directory does not imply readable entries, and it is the
    // entries the filter depends on: a `/proc` that enumerates tasks but
    // refuses every `comm` yields the same `0` an empty process would.
    // The calling thread is always in there and cannot exit under itself,
    // so reading no name at all is impossible unless the scan is blind.
    if named == 0 {
        return Err(
            "no task's comm could be read at all, not even the calling thread's".to_string(),
        );
    }
    Ok(workers)
}

#[test]
#[ignore = "child process driven by a_failed_build_leaves_no_workers_running"]
#[cfg(target_os = "linux")]
fn ready_leak_child() {
    if std::env::var(READY_LEAK_CHILD_ENV).is_err() {
        return;
    }
    POOL_READY_TIMEOUT_MS.with(|slot| slot.set(250));
    FAIL_WORKER_BEFORE_READY.with(|slot| slot.set(3));
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = std::panic::catch_unwind(|| {
        SpmdDecodePools::build_with_schedule(
            &[NodeShard {
                index: 0,
                cpus: Vec::new(),
                workers: 6,
            }],
            DecodeSchedule::Fixed,
            false,
        )
    });
    std::panic::set_hook(previous);
    assert!(outcome.is_err(), "the injected fault must fail the build");

    // Poll rather than sleep a fixed interval: the claim is that they leave,
    // not that they leave within one arbitrary instant. A worker that is
    // parked on the futex and never woken never leaves, so this reports the
    // steady state either way.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut live = live_spmd_worker_threads();
    while live > 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
        live = live_spmd_worker_threads();
    }
    println!("spmd_threads_after={live}");
}

/// A failed build must not leave its surviving workers running.
///
/// The backstop's whole purpose is to stop holding a machine, so panicking
/// while leaving parked or spinning workers behind would only relocate the
/// defect. Runs in a child process because thread identity cannot be
/// established in-process: `/proc/<pid>/task/*/comm` truncates at 15 bytes,
/// so every worker of every pool reports the same `onnx-genai-spmd`, and a
/// concurrently-running test's pool is indistinguishable from this one's.
/// A child owns all of its threads, which makes the count exact.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore = "Miri cannot spawn the child process this needs")]
fn a_failed_build_leaves_no_workers_running() {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.arg("--exact")
        .arg("decode_spmd::tests::ready_leak_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .arg("--ignored")
        .env(READY_LEAK_CHILD_ENV, "1")
        // Park immediately. A worker still in its spin ramp would drift out
        // on the stop flag alone, which would let a build that never wakes
        // anyone pass this test; parked workers can only leave if they are
        // actually woken.
        .env(DECODE_BLOCKTIME_ENV, "0")
        .env(PERSISTENT_POOL_ENV, "1")
        .env_remove(DECODE_SCHEDULE_ENV)
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV);
    let output = cmd.output().expect("run readiness-leak child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let live: usize = stdout
        .split_once("spmd_threads_after=")
        .map(|(_, rest)| {
            rest.chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| {
            panic!(
                "child never reported its worker-thread count; \
                     stdout: {stdout}\nstderr: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    assert_eq!(
        live, 0,
        "a failed build left {live} decode worker(s) running; \
             panicking while holding threads relocates the defect rather than \
             fixing it"
    );
}

/// Selects child mode for [`shutdown_join_child`].
#[cfg(target_os = "linux")]
const SHUTDOWN_JOIN_CHILD_ENV: &str = "NXRT_TEST_SHUTDOWN_JOIN_CHILD";

/// Child half of [`shutdown_pools_is_a_barrier_not_a_request`].
#[test]
#[ignore = "child process driven by shutdown_pools_is_a_barrier_not_a_request"]
#[cfg(target_os = "linux")]
fn shutdown_join_child() {
    if std::env::var(SHUTDOWN_JOIN_CHILD_ENV).is_err() {
        return;
    }
    let built = pools().map_or(0, SpmdDecodePools::total_workers);
    let spawned = pools().map_or(0, SpmdDecodePools::spawned_workers);
    let threads_before = live_spmd_worker_threads();
    shutdown_pools();
    // Read immediately, with no polling and no sleep. Polling would test
    // "the workers leave eventually", which is a weaker claim that a
    // shutdown with no join also satisfies -- and the whole reason three
    // child tests call this at exit is that "eventually" is not soon enough
    // when the next thing the process does is tear down its C runtime.
    let exited = pools().map_or(0, SpmdDecodePools::workers_exited);
    let threads_after = live_spmd_worker_threads();
    println!(
        "spmd_built={built} spmd_spawned={spawned} spmd_exited={exited} \
             spmd_threads_before={threads_before} spmd_threads_after={threads_after} \
             spmd_avail={}",
        std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get)
    );
}

/// `shutdown_pools` must not return until the workers are gone.
///
/// Three child processes (the parity child, the realized-width child and
/// the affinity-defer child) call this as their last act, and #1745 is a
/// `STATUS_ACCESS_VIOLATION` in exactly those children on Windows ARM64.
/// The remedy assumes shutdown is a *barrier*: if it merely asked the
/// workers to stop, the child would still be racing its own runtime
/// teardown against threads parked on an `Arc<SharedState>`, and the call
/// would be decoration.
///
/// In a child process because `/proc/<pid>/task/*/comm` truncates at 15
/// bytes, so every SPMD worker of every pool reports the same name and a
/// concurrent test's pool is indistinguishable from this one's. A child owns
/// all of its threads, which makes the count exact. Same reasoning as
/// [`a_failed_build_leaves_no_workers_running`].
///
/// The reference count is [`SpmdDecodePools::spawned_workers`], not
/// [`SpmdDecodePools::total_workers`]. The latter counts the inline
/// dispatcher shard, which never runs [`worker_loop`] and so is never
/// counted out -- an earlier version of this test compared against it and
/// failed on every fully-subscribed host, which is to say on a stock 2-core
/// CI runner, while the shutdown it was accusing was entirely correct.
///
/// The assertion is on [`SpmdDecodePools::workers_exited`] rather than on a
/// thread count, and that choice was forced by evidence. The obvious
/// assertion -- zero `onnx-genai-spmd` threads left in `/proc/self/task` --
/// flaked here under load, because the futex that unblocks `join` is
/// signalled before the kernel unhashes the task, so a joined thread's
/// directory can still exist when the next statement runs. That is a race
/// in the *instrument*, and an intermittently-red teardown test would teach
/// exactly the wrong lesson about intermittently-red teardown. The counter
/// is incremented by the worker before it returns and therefore
/// happens-before the join that observes it. The thread counts are still
/// printed, but as a report, not an assertion.
///
/// Dropping the join makes this *probabilistic* rather than
/// always-failing -- the workers do leave, just not before the next
/// statement -- so it is a falsifier with a measured catch rate rather than
/// a guaranteed one: **18 of 20 runs** on this host. The thread count would
/// have caught 20 of 20 in that same batch, and it is still the wrong
/// instrument: it also fails on a *correct* implementation, and a test that
/// is red for two different reasons cannot tell you which one it is. The
/// `built` count is asserted alongside so that a pass obtained by building
/// nothing cannot masquerade as a clean teardown.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore = "Miri cannot spawn the child process this needs")]
fn shutdown_pools_is_a_barrier_not_a_request() {
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    // Two widths, because the two regimes fail differently. A width with
    // headroom to spare spawns one thread per compute participant; a width
    // that consumes the whole budget makes `reserve_single_group_headroom`
    // hand one participant's shard to the dispatching thread inline, which
    // is a participant that never enters `worker_loop` and can never be
    // joined. An earlier version of this test compared the exit count
    // against the participant count and so was wrong by exactly one in the
    // second regime -- invisible on this 32-CPU host and a hard failure on
    // a stock 2-core runner. Asking for the whole machine reproduces the
    // second regime on any host wide enough to have one.
    let mut saw_inline_shard = false;
    for width in [8, available] {
        saw_inline_shard |= shutdown_join_arm(width);
    }
    assert!(
        saw_inline_shard || available < 4,
        "no arm reached the inline-dispatcher-shard regime on a host \
             reporting {available} CPUs, so the case that broke this test the \
             first time went uncovered"
    );
}

/// One width of [`shutdown_pools_is_a_barrier_not_a_request`]. Returns
/// whether this arm reached the inline-dispatcher-shard regime.
#[cfg(target_os = "linux")]
fn shutdown_join_arm(width: usize) -> bool {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.arg("--exact")
        .arg("decode_spmd::tests::shutdown_join_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .arg("--ignored")
        .env(SHUTDOWN_JOIN_CHILD_ENV, "1")
        // Parked, not spinning. A worker still in its spin ramp would drift
        // out on the stop flag alone, which would let a shutdown that never
        // woke anyone pass; a parked worker can only leave if it is woken
        // *and* waited for.
        .env(DECODE_BLOCKTIME_ENV, "0")
        .env(PERSISTENT_POOL_ENV, "1")
        .env(
            crate::kernels::matmul_nbits::DECODE_THREADS_ENV,
            width.to_string(),
        )
        .env_remove(DECODE_SCHEDULE_ENV)
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV);
    let output = cmd.output().expect("run shutdown-join child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let field = |key: &str| -> usize {
        let needle = format!("{key}=");
        stdout
            .split_once(&needle)
            .map(|(_, rest)| {
                rest.chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
            })
            .and_then(|digits| digits.parse().ok())
            .unwrap_or_else(|| {
                panic!(
                    "child never reported `{key}` at width {width}; stdout: \
                         {stdout}\nstderr: {}",
                    String::from_utf8_lossy(&output.stderr)
                )
            })
    };
    let built = field("spmd_built");
    // Anti-vacuity: a child that spawned no worker thread would satisfy the
    // teardown assertion for the least interesting reason there is.
    let spawned = field("spmd_spawned");
    if spawned == 0 {
        // A host narrow enough to have no worker to join cannot exercise
        // this property. That is an environment limit, not a pass -- but it
        // is only allowed to be an environment limit on an environment
        // narrow enough to explain it. On anything wider, a pool that
        // spawned nothing is a defect and fails here rather than skipping.
        let host = field("spmd_avail");
        assert!(
            host <= 2,
            "width {width} spawned no worker threads on a host reporting \
                 {host} CPUs, which no cpuset or headroom reservation explains: \
                 stdout: {stdout}"
        );
        println!(
            "SKIPPED (width {width}): {host} available CPU(s) left no \
                 spawned worker to join (the child reported {built} compute \
                 participant(s), none of them a spawned thread), so there is no \
                 teardown to observe here"
        );
        return false;
    }
    assert!(
        field("spmd_threads_before") > 0,
        "width {width} spawned {spawned} worker thread(s) but none were \
             visible in /proc before shutdown: stdout: {stdout}"
    );
    assert_eq!(
        field("spmd_exited"),
        spawned,
        "shutdown_pools returned with decode workers still inside their \
             loop at width {width}, so the call three child processes make \
             before exiting does not actually wait for anything: stdout: \
             {stdout}"
    );
    built > spawned
}

/// Run `op` on its own thread under a wall-clock bound, failing loudly if
/// it does not return.
///
/// Every hang regression test in this file had the same defect, and it is
/// the defect they exist to prohibit. Each called the operation under test
/// inline and asserted the bound *afterwards*:
///
/// ```ignore
/// let started = Instant::now();
/// pools.shutdown();
/// assert!(started.elapsed() < Duration::from_secs(30));
/// ```
///
/// That assertion is unreachable in the only case it was written for. If
/// the wait under test loses its bound -- the exact regression -- then
/// `shutdown` never returns, `elapsed()` is never evaluated, and the test
/// does not go red: it hangs, at full occupancy, indistinguishable from
/// work. The red state of a hang regression test was a hang. The comments
/// on those asserts said so in as many words ("an unbounded join fails
/// this by never returning at all rather than by returning late") and
/// asserted anyway, which is how a known limitation becomes a shipped one.
///
/// So the bound cannot live on the thread whose blocking it bounds. Here
/// `op` runs on a spawned thread and the harness waits on a channel, which
/// expires on schedule whether or not `op` ever returns.
///
/// `op` keeps its own panics: they are caught, carried across the channel
/// and resumed here, so assertions inside `op` fail with their own
/// messages and libtest reports them exactly as before.
///
/// Two consequences worth stating. The fault-injection knobs in this file
/// are thread-local, so `op` must set them itself -- hoisting them into
/// the test body would configure the harness thread and silently disarm
/// the injection, leaving a test that passes because nothing was broken.
/// And when the bound does expire the spawned thread is left running,
/// because a thread wedged in an unbounded wait cannot be reclaimed; it
/// dies with the process. That leak is the price rather than an oversight:
/// one thread for the remainder of a suite, in exchange for turning an
/// unbounded CI hang into a named red test in seconds.
fn fails_loud_rather_than_hanging<T: Send + 'static>(
    what: &'static str,
    bound: Duration,
    op: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::Builder::new()
        .name("bounded-op".to_owned())
        .spawn(move || {
            let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(op)));
        })
        .expect("the harness must be able to spawn the thread whose work it bounds");

    match rx.recv_timeout(bound) {
        Ok(Ok(value)) => value,
        Ok(Err(panic)) => std::panic::resume_unwind(panic),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            // Several of these tests silence the panic hook around their
            // own injected faults and restore it on the way out. An `op`
            // that hung never reached its restore, so the hook is still
            // swallowing messages -- including the one below, which is the
            // only explanation anyone would get. `take_hook` reinstates the
            // default hook, which is all that is needed here.
            let _ = std::panic::take_hook();
            panic!(
                "{what} did not return within {bound:?}. This is a regression test \
                     for an unbounded wait, so a wait that never ends has to fail it \
                     here rather than reproduce the hang the test exists to catch."
            );
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            let _ = std::panic::take_hook();
            panic!(
                "{what} dropped its result without reporting, so the harness cannot \
                     say whether it completed"
            );
        }
    }
}

const AFFINITY_CONTRACT_CHILD_ENV: &str = "NXRT_TEST_AFFINITY_CONTRACT_CHILD";
const AFFINITY_CONTRACT_MARKER: &str = "AFFINITY_CONTRACT_RESULT=";

#[test]
fn production_affinity_contract_subprocess() {
    let Ok(_mode) = std::env::var(AFFINITY_CONTRACT_CHILD_ENV) else {
        return;
    };
    let counter = Arc::new(crate::decode_affinity::AffinityCallCounter::default());
    let (valid, pool_built) =
        crate::decode_affinity::with_affinity_call_counter(Arc::clone(&counter), || {
            if crate::decode_affinity::validate_scheduler_configuration().is_err() {
                return (false, false);
            }
            let pool_built = pools().is_some();
            (true, pool_built)
        });
    let calls = counter.snapshot();
    println!(
        "{AFFINITY_CONTRACT_MARKER}valid={} pool={} capacity={} pin={} set={} readback={}",
        u8::from(valid),
        u8::from(pool_built),
        calls.capacity_read,
        calls.pin,
        calls.set,
        calls.readback
    );
    shutdown_pools();
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct AffinityContractReport {
    valid: bool,
    pool_built: bool,
    calls: crate::decode_affinity::AffinityCallCounts,
}

#[cfg(target_os = "linux")]
fn production_affinity_contract(mode: &str) -> AffinityContractReport {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("decode_spmd::tests::production_affinity_contract_subprocess")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(AFFINITY_CONTRACT_CHILD_ENV, mode)
        .env(PERSISTENT_POOL_ENV, "1")
        .env(crate::kernels::matmul_nbits::DECODE_THREADS_ENV, "2")
        .env(crate::decode_affinity::DECODE_AFFINITY_ENV, mode)
        .env(
            crate::decode_affinity::DECODE_PLACEMENT_ENV,
            crate::decode_affinity::CorePlacement::Compact.as_str(),
        )
        .env_remove(DISPATCHER_PIN_ENV)
        .output()
        .expect("run the production affinity-contract child");
    assert!(
        output.status.success(),
        "affinity-contract child failed for {mode:?}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report = stdout
        .lines()
        .find_map(|line| {
            line.split_once(AFFINITY_CONTRACT_MARKER)
                .map(|(_, report)| report)
        })
        .unwrap_or_else(|| panic!("affinity-contract child emitted no report:\n{stdout}"));
    let field = |key: &str| -> usize {
        let prefix = format!("{key}=");
        report
            .split_whitespace()
            .find_map(|part| part.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("affinity-contract report omitted {key}: {report}"))
            .parse()
            .unwrap_or_else(|_| panic!("affinity-contract {key} is not numeric: {report}"))
    };
    AffinityContractReport {
        valid: field("valid") == 1,
        pool_built: field("pool") == 1,
        calls: crate::decode_affinity::AffinityCallCounts {
            capacity_read: field("capacity"),
            pin: field("pin"),
            set: field("set"),
            readback: field("readback"),
        },
    }
}

/// Read one live spawned worker's actual affinity mask by OS TID.
#[cfg(target_os = "linux")]
fn actual_mask_of_tid(tid: i64) -> Option<Vec<usize>> {
    let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).ok()?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    nxrt_hostmon::parse_cpu_list(list)
}

/// Read the calling *thread's* actual affinity mask from `/proc`.
///
/// `/proc/thread-self` is the calling thread's own task directory -- i.e.
/// `/proc/self/task/<tid>` -- so this is per-TID kernel state, not the
/// process-wide mask in `/proc/self/status`. The distinction is the whole
/// point of this control and is asserted below rather than assumed.
#[cfg(target_os = "linux")]
fn actual_mask_of_calling_thread() -> Option<(String, Vec<usize>)> {
    let tid = std::fs::read_link("/proc/thread-self")
        .ok()?
        .to_string_lossy()
        .into_owned();
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    Some((tid, nxrt_hostmon::parse_cpu_list(list)?))
}

/// Pin one real thread per CPU and return what the kernel says each one is
/// actually confined to.
#[cfg(target_os = "linux")]
fn actual_masks_of_threads_pinned_to(cpus: &[usize]) -> Option<Vec<(String, Vec<usize>)>> {
    let handles: Vec<_> = cpus
        .iter()
        .map(|&cpu| {
            thread::spawn(move || {
                crate::decode_affinity::pin_current_thread_to_cpu(cpu).ok()?;
                actual_mask_of_calling_thread()
            })
        })
        .collect();
    let mut observed = Vec::with_capacity(cpus.len());
    for handle in handles {
        observed.push(handle.join().ok()??);
    }
    Some(observed)
}

/// The distinct-physical-core predicate, evaluated over masks the kernel
/// reports rather than over what a pool claims. Mirrors
/// `planned_placement_is_one_worker_per_physical_core`, which reads `worker_cpus`.
#[cfg(target_os = "linux")]
fn distinct_cores_from_actual_masks(
    masks: &[(String, Vec<usize>)],
    cores: &crate::core_topology::CoreTopology,
) -> Option<bool> {
    let mut seen = std::collections::BTreeSet::new();
    for (_, mask) in masks {
        // A pinned thread is confined to exactly one CPU. Anything wider
        // means the pin did not take, and the question is unanswerable.
        let [cpu] = mask.as_slice() else {
            return None;
        };
        let core: Vec<usize> = cores
            .siblings_of(*cpu)
            .map_or_else(|| vec![*cpu], <[usize]>::to_vec);
        if !seen.insert(core) {
            return Some(false);
        }
    }
    Some(true)
}

/// Set by the parent of [`chunk_permutation_child`] to the value under test.
const CHUNK_PERM_CHILD_ENV: &str = "NXRT_TEST_CHUNK_PERMUTATION_CHILD";

/// Child half of [`the_chunk_permutation_env_string_reaches_dispatch`].
///
/// Builds a real pool in a process where `CHUNK_PERMUTATION_ENV` is set,
/// dispatches real work through it, and reports the lane->chunk map it
/// actually used together with a coverage verdict computed from the dispatch
/// itself rather than from the table.
#[test]
#[ignore = "spawned by the chunk-permutation reachability test"]
fn chunk_permutation_child() {
    if std::env::var(CHUNK_PERM_CHILD_ENV).is_err() {
        return;
    }
    let workers = 8;
    let pools = single_group_pool_with_schedule(workers, DecodeSchedule::Fixed);
    let n = 4096;
    let k = 512;

    let label = pools.chunk_permutation().label();
    let map = pools.worker_row_segments(n);
    let claims: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let claims = &claims;
    let mut result = vec![0.0f32; n];
    pools.dispatch_output_rows(&mut result, k, &|start, outputs| {
        for (offset, slot) in outputs.iter_mut().enumerate() {
            let index = start + offset;
            claims[index].fetch_add(1, Ordering::Relaxed);
            // Row value depends only on the row, exactly as a real decode
            // output row does: it is computed wholly by whichever lane owns
            // it, so a permutation cannot perturb it.
            *slot = (index % 1024) as f32 * 0.5;
        }
    });
    pools.shutdown();

    let covered_once = (0..n).all(|index| claims[index].load(Ordering::Relaxed) == 1);
    let values_ok = (0..n).all(|index| result[index] == (index % 1024) as f32 * 0.5);
    let checksum: f64 = result.iter().map(|&value| f64::from(value)).sum();
    let rendered: Vec<String> = map
        .iter()
        .map(|&(start, len)| format!("{start}:{len}"))
        .collect();
    println!(
        "CHUNK_PERM_REPORT map={} covered_once={} values_ok={} checksum={checksum:.6} \
             label={label}",
        rendered.join(","),
        usize::from(covered_once),
        usize::from(values_ok),
    );
}

fn chunk_permutation_child_report(value: Option<&str>) -> (String, f64, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.arg("--exact")
        .arg("decode_spmd::tests::chunk_permutation_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .arg("--ignored")
        .env(CHUNK_PERM_CHILD_ENV, "1")
        .env(PERSISTENT_POOL_ENV, "1")
        .env_remove(DECODE_SCHEDULE_ENV)
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV);
    match value {
        Some(value) => cmd.env(CHUNK_PERMUTATION_ENV, value),
        // The unset case must be genuinely unset, or the default would be
        // tested against itself spelled differently.
        None => cmd.env_remove(CHUNK_PERMUTATION_ENV),
    };
    let output = cmd.output().expect("run chunk-permutation child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "chunk-permutation child failed for {value:?}:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = stdout
        .lines()
        .find_map(|line| line.split_once("CHUNK_PERM_REPORT ").map(|(_, rest)| rest))
        .unwrap_or_else(|| panic!("child emitted no report for {value:?}:\n{stdout}"));
    let field = |key: &str| -> &str {
        let needle = format!("{key}=");
        report
            .split_whitespace()
            .find_map(|pair| pair.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("report is missing `{key}`: {report}"))
    };
    assert_eq!(
        field("covered_once"),
        "1",
        "{value:?}: dispatch did not cover every output row exactly once"
    );
    assert_eq!(
        field("values_ok"),
        "1",
        "{value:?}: dispatch produced wrong row values"
    );
    (
        field("map").to_string(),
        field("checksum").parse().expect("checksum"),
        field("label").to_string(),
    )
}

/// A panic in the *dispatcher's* shard must still complete the barrier
/// before unwinding.
///
/// The published `Job` borrows the closure off the dispatcher's stack frame
/// and the workers are already running against it, so unwinding straight out
/// of the inline shard would free the pointee while they still read it --
/// a use-after-free, not merely a hang. The `catch_unwind` in `dispatch`
/// exists for this; removing it makes this test fail under Miri.
#[test]
fn a_panic_in_the_dispatcher_shard_still_waits_for_the_workers() {
    let pool = dispatcher_shard_pool(2);
    let dispatcher_lane = pool.total_workers() - 1;
    let finished = Arc::new(AtomicUsize::new(0));

    let observed = {
        let finished = Arc::clone(&finished);
        let job = move |global_index: usize| {
            if global_index == dispatcher_lane {
                panic!("dispatcher shard failed");
            }
            // Give the dispatcher every chance to unwind first.
            thread::sleep(Duration::from_millis(20));
            finished.fetch_add(1, Ordering::Release);
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.dispatch(&job)))
    };

    assert!(
        observed.is_err(),
        "the dispatcher's panic must propagate to the caller"
    );
    assert_eq!(
        finished.load(Ordering::Acquire),
        dispatcher_lane,
        "every worker shard must have completed before the panic escaped"
    );
    pool.shutdown();
}

/// RAII scope for [`FORCE_WORKER_PROFILE`], restoring the previous value on
/// drop -- including on unwind.
///
/// The plain set/build/reset sequence this replaces leaks the override into
/// every later test on the same thread if anything between the set and the
/// reset panics, which is precisely the defect `EnvVarGuard` exists to
/// eliminate for environment variables. The current body happens to reset
/// before its first assertion, so the leak is unreachable *today*; that is
/// an argument for making it structurally unreachable rather than for
/// leaving a future edit to remember.
struct ForcedWorkerProfile(Option<bool>);

impl ForcedWorkerProfile {
    fn set(value: bool) -> Self {
        let previous = FORCE_WORKER_PROFILE.with(|cell| cell.replace(Some(value)));
        Self(previous)
    }

    /// Run `build` under the override and drop the guard immediately after.
    /// The gate is read once, on this thread, while the pool is built, so
    /// the override need not outlive the build.
    fn build<T>(self, build: impl FnOnce() -> T) -> T {
        build()
    }
}

impl Drop for ForcedWorkerProfile {
    fn drop(&mut self) {
        FORCE_WORKER_PROFILE.with(|cell| cell.set(self.0));
    }
}

const BUDGET_LANE_CHILD_ENV: &str = "NXRT_TEST_BUDGET_LANE_CHILD";
const BUDGET_LANE_CONFINE_ENV: &str = "NXRT_TEST_BUDGET_LANE_CONFINE";
const BUDGET_LANE_MARKER: &str = "BUDGET_LANE_RESULT=";
const BUDGET_LANE_SKIP_MARKER: &str = "BUDGET_LANE_SKIP=";

/// Total attempts for a single lane child before surfacing a failure. One
/// nominal attempt plus two retries: the environmental crash is rare, so a
/// small bound rides through it without masking a persistent problem.
const BUDGET_LANE_CHILD_MAX_ATTEMPTS: u32 = 3;

/// The one budget that is not a width: `=1` cannot build a pool on a host
/// that honours the confinement, and the read has to say so rather than
/// report a width nothing ran at.
///
/// [`an_explicit_budget_buys_its_full_width_end_to_end`] starts at 2 because
/// `bound_process_to_decode_budget` confines the process to a single CPU
/// here, and `build_from_env` then declines: one allowed CPU leaves no core
/// for the inline dispatcher alongside a spinning worker. That decline is
/// the third silent-reduction path named in [`DecodeWidth`]'s doc, and the
/// only one that changes the *path* instead of the width -- so it is exactly
/// what a `t=1` row would mislabel.
///
/// `matmul_nbits`'s `every_benchmarked_decode_width_realizes_the_worker_count_it_requests`
/// also sweeps width 1, and does assert that a single-CPU cpuset builds no
/// pool -- but against the *ambient* cpuset, so on any CI runner with more
/// than one CPU that arm is skipped and never runs. Driving the confinement
/// from inside the process reaches it on every Linux host, and it is the
/// only test that asserts the `"flat"` label `report_spmd_fallback` sets:
/// deleting that one line leaves the label `"unresolved"` and fails here
/// alone.
///
/// Keyed on the realized cpuset rather than on `cfg(target_os)`: only Linux
/// implements a process-wide affinity mask, so elsewhere the confinement does
/// not land, the group is not single-CPU, and the pool builds at width one.
/// Both outcomes are contractual, and asserting either unconditionally would
/// fail a correct implementation on half our runners. Branching on `allowed`
/// rather than on the platform also means the Linux branch is what runs under
/// an external `taskset -c 0`, which is the shape a user hits.
///
/// What holds on every host is the part worth guarding, and it is asserted
/// before the split: one lane requested, one lane realized, on a resolved
/// path -- never 0, never `"unresolved"`. A pool that declined must still
/// account for the width the caller asked for.
///
/// The non-Linux arm is an *introspection* contract and not a claim about
/// parallelism: a width-one pool has `total_workers() == 1` and therefore
/// takes the serial short-circuit on every dispatch. What it asserts is that
/// the read distinguishes that pool (`1` lane, `"spmd-pool"`) from the
/// declined one (`0` lanes, `"flat"`), which is the distinction a `t=1` row
/// depends on.
#[test]
fn a_budget_of_one_reports_one_lane_on_whichever_path_serves_it() {
    // Structural symmetry with the sibling sweep rather than a live guard:
    // children are spawned with `--exact ... budget_lane_child`, so this test
    // is never selected inside one. It is kept because the failure it
    // prevents -- a harness change that drops `--exact`, turning every child
    // into a fork bomb -- costs more than the dead line does.
    if std::env::var_os(BUDGET_LANE_CHILD_ENV).is_some() {
        return; // The child arm runs as its own test below.
    }
    let lane = run_budget_lane_child(1, None).expect("the unconfined arm never skips");
    // Asserted rather than skipped: `split_workers` needs two *populated*
    // nodes, and one worker populates one, so a budget of 1 can only produce
    // the declined pool (`nodes == 0`) or a single group. A split here would
    // mean the shard planner handed out more groups than workers.
    assert!(
        lane.nodes <= 1,
        "a budget of 1 cannot produce a {}-node split; one worker populates \
             one node ({} allowed CPUs, path {})",
        lane.nodes,
        lane.allowed,
        lane.path
    );
    assert_eq!(
        (lane.requested, lane.realized),
        (Some(1), Some(1)),
        "a budget of 1 must report one requested and one realized lane, got \
             requested={:?} realized={:?} on path {} ({} allowed CPUs)",
        lane.requested,
        lane.realized,
        lane.path,
        lane.allowed
    );
    if lane.allowed == 1 {
        assert_eq!(
            (lane.lanes, lane.path.as_str()),
            (0, "flat"),
            "a single-CPU cpuset must decline the pool and label the flat path, \
                 got {} lanes on path {}",
            lane.lanes,
            lane.path
        );
    } else {
        assert_eq!(
            (lane.lanes, lane.path.as_str()),
            (1, "spmd-pool"),
            "with {} allowed CPUs the confinement did not land, so the pool must \
                 build at the requested width, got {} lanes on path {}",
            lane.allowed,
            lane.lanes,
            lane.path
        );
    }
}

/// One decoded `BUDGET_LANE_MARKER` line from a lane child.
struct BudgetLane {
    allowed: usize,
    nodes: usize,
    threads: usize,
    lanes: usize,
    requested: Option<usize>,
    realized: Option<usize>,
    path: String,
}

/// Spawns the lane child at `budget`, optionally pre-confining it to
/// `confine` CPUs, and decodes its one result line.
/// Is this lane-child exit the known environmental Windows ARM64 crash?
///
/// The child has two completion tokens, a result and a skip, and either one
/// means it finished its work — so a fault raised after one was printed is
/// not the environmental crash. Both must therefore be absent before a retry
/// is justified, which is why this asks the shared classifier about each
/// marker and requires them to agree.
fn lane_child_crash_is_environmental(
    success: bool,
    exit_code: Option<i32>,
    stdout: &str,
    stderr: &str,
) -> bool {
    [BUDGET_LANE_MARKER, BUDGET_LANE_SKIP_MARKER]
        .iter()
        .all(|marker| {
            crate::test_support::is_environmental_access_violation_crash(
                success, exit_code, stdout, stderr, marker,
            )
        })
}

/// Locks the lane-child retry to *exactly* the known environmental Windows
/// ARM64 `STATUS_ACCESS_VIOLATION`, so a real regression can never be
/// retried into a false pass.
///
/// The retry exists because that crash failed a documentation-only PR
/// (#1772), which no amount of correct code can prevent. The risk it
/// introduces is the opposite one: a genuine assertion failure that is
/// silently re-run until it passes. Every non-signature exit below must
/// therefore be classified non-retryable.
#[test]
fn lane_child_retry_covers_only_the_environmental_crash() {
    const AV: Option<i32> = Some(crate::test_support::STATUS_ACCESS_VIOLATION);
    let result = format!("{BUDGET_LANE_MARKER}16,1,16,16,2,2,1");
    let skip = format!("{BUDGET_LANE_SKIP_MARKER}only one CPU online");

    // The signature: unsuccessful, no completion token, no panic, AV code.
    assert!(lane_child_crash_is_environmental(false, AV, "", ""));

    // A real assertion failure must fail fast even with an AV code.
    assert!(!lane_child_crash_is_environmental(
        false,
        AV,
        "",
        "thread 'main' panicked at src/foo.rs:1:1:\nassertion failed",
    ));

    // Success is never retryable, and neither is any other exit code.
    assert!(!lane_child_crash_is_environmental(true, AV, &result, ""));
    assert!(!lane_child_crash_is_environmental(false, Some(1), "", ""));
    assert!(!lane_child_crash_is_environmental(false, None, "", ""));

    // Both completion tokens mean the child finished its work, so a fault
    // after either one is not the environmental crash. This is the part the
    // shared classifier cannot express on its own: it takes a single marker,
    // and a lane child may legitimately emit either.
    assert!(!lane_child_crash_is_environmental(false, AV, &result, ""));
    assert!(!lane_child_crash_is_environmental(false, AV, &skip, ""));

    // Interleaved with the harness's own output, as `--nocapture` produces.
    let noisy = format!("running 1 test\n{skip}\ntest budget_lane_child ... ok");
    assert!(!lane_child_crash_is_environmental(false, AV, &noisy, ""));
}

fn run_budget_lane_child(budget: usize, confine: Option<usize>) -> Option<BudgetLane> {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.arg("--exact")
        .arg("decode_spmd::tests::budget_lane_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .arg("--ignored")
        .env(BUDGET_LANE_CHILD_ENV, budget.to_string())
        .env(
            crate::kernels::matmul_nbits::DECODE_THREADS_ENV,
            budget.to_string(),
        )
        .env(PERSISTENT_POOL_ENV, "1")
        // The child asserts an exact path label, so any ambient variable that
        // can change which path is chosen has to be cleared, not inherited.
        // `steal` would relabel the path "work-stealing-pool" and fail the
        // assertion for a reason unrelated to decode width.
        .env_remove(DECODE_SCHEDULE_ENV)
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV);
    if let Some(confine) = confine {
        cmd.env(BUDGET_LANE_CONFINE_ENV, confine.to_string());
    } else {
        cmd.env_remove(BUDGET_LANE_CONFINE_ENV);
    }
    let stdout = {
        // Native Windows ARM64 runners intermittently fault this child during
        // SPMD pool build/teardown with `STATUS_ACCESS_VIOLATION` and empty
        // stderr — not a Rust panic, not one of our assertions. It failed a
        // documentation-only PR (#1772), so it fails PRs that cannot possibly
        // have caused it. Retry only that exact signature; a real assertion
        // failure still fails fast on the first attempt, and on Linux the
        // signature never occurs, so behaviour there is unchanged.
        let mut attempt = 1;
        loop {
            let output = cmd.output().expect("run decode-budget lane child");
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            let environmental = lane_child_crash_is_environmental(
                output.status.success(),
                output.status.code(),
                &stdout,
                &stderr,
            );
            if environmental && attempt < BUDGET_LANE_CHILD_MAX_ATTEMPTS {
                eprintln!(
                    "note: retrying decode-budget lane child (budget={budget}) after \
                         environmental STATUS_ACCESS_VIOLATION crash, attempt {attempt}"
                );
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
            assert!(
                output.status.success(),
                "budget {budget} child failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                crate::test_support::child_status_detail(&output.status),
            );
            break stdout;
        }
    };
    if let Some(reason) = stdout.lines().find_map(|line| {
        line.split_once(BUDGET_LANE_SKIP_MARKER)
            .map(|(_, r)| r.trim())
    }) {
        eprintln!("budget {budget}: child skipped: {reason}");
        return None;
    }
    let encoded = stdout
        .lines()
        .find_map(|line| {
            line.split_once(BUDGET_LANE_MARKER)
                .map(|(_, rest)| rest.trim())
        })
        .unwrap_or_else(|| panic!("budget {budget} child emitted no result:\n{stdout}"));
    let fields: Vec<&str> = encoded.split(',').collect();
    assert_eq!(fields.len(), 7, "malformed lane result {encoded:?}");
    let num = |i: usize| fields[i].parse::<usize>().unwrap();
    // The child encodes an absent width as 0, which is never a valid width.
    let opt = |i: usize| Some(num(i)).filter(|&n| n != 0);
    Some(BudgetLane {
        allowed: num(0),
        nodes: num(1),
        threads: num(2),
        lanes: num(3),
        requested: opt(4),
        realized: opt(5),
        path: fields[6].trim().to_owned(),
    })
}

/// The counterpart to [`an_explicit_budget_buys_its_full_width_end_to_end`]:
/// when the host *cannot* honour the request, the read must say so.
///
/// This is the case that makes the introspection worth having. A published
/// `t=N` row is a label, not a measurement, and the ways a request gets
/// silently reduced -- `reserve_single_group_headroom`,
/// `reserve_split_headroom`, and the single-CPU cpuset branch that drops
/// decode to the flat path -- all report only through `report_spmd_fallback`,
/// which is `tracing::debug!`/`NXRT_CALIB_DEBUG`-gated and therefore invisible
/// in a default benchmark run.
///
/// Requesting 8 lanes inside a 2-CPU cpuset is that situation made
/// deterministic. The exact realized width is a policy detail this test
/// deliberately does not pin; what it pins is that the read never claims the
/// request was honoured when it was not.
#[test]
fn a_budget_the_host_cannot_honour_never_reports_as_requested() {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    const CONFINE: usize = 2;
    const REQUEST: usize = 8;
    if available < REQUEST {
        eprintln!("skipped: needs >= {REQUEST} CPUs, host reports {available}");
        return;
    }
    let Some(lane) = run_budget_lane_child(REQUEST, Some(CONFINE)) else {
        return; // No process-wide affinity mask on this host.
    };
    assert!(
        lane.allowed <= CONFINE,
        "the confinement must land, got {} allowed CPUs",
        lane.allowed
    );
    assert_eq!(
        lane.requested,
        Some(REQUEST),
        "the requested width must survive the reduction -- without it there is \
             nothing to compare the realized width against"
    );
    assert!(
        lane.realized.is_none_or(|r| r < REQUEST),
        "a {CONFINE}-CPU cpuset cannot deliver {REQUEST} lanes, but the read \
             reported {:?}",
        lane.realized
    );
    // The whole contract in one line: this must be false whenever the label
    // and the reality disagree.
    let width = DecodeWidth {
        requested: lane.requested,
        realized: lane.realized,
        path: "",
    };
    assert!(
        !width.is_as_requested(),
        "requested={:?} realized={:?} must not report as requested",
        lane.requested,
        lane.realized
    );
    // And the pool, if one was built, must agree with what the read said.
    if lane.path == "spmd-pool" {
        assert_eq!(
            lane.realized,
            Some(lane.lanes),
            "the read must report the pool's own lane count"
        );
    }
    eprintln!(
        "requested={REQUEST} in a {CONFINE}-CPU cpuset -> allowed={} realized={:?} path={}",
        lane.allowed, lane.realized, lane.path
    );
}

/// The child arm of [`an_explicit_budget_buys_its_full_width_end_to_end`].
/// `#[ignore]`d so only the parent's explicit `--ignored --exact` run
/// executes it; it confines the process's CPU affinity and must not run in
/// the shared runner.
#[test]
#[ignore = "spawned by an_explicit_budget_buys_its_full_width_end_to_end"]
fn budget_lane_child() {
    let Some(budget) = std::env::var_os(BUDGET_LANE_CHILD_ENV) else {
        return;
    };
    let budget: usize = budget.to_string_lossy().parse().expect("budget");
    // Optional pre-confinement, used by the reduced-width arm to make the
    // host unable to honour the request. Applied before
    // `bound_process_to_decode_budget` so the budget logic sees the smaller
    // cpuset, exactly as an external `taskset` or container limit would
    // present it.
    if let Some(confined) = std::env::var_os(BUDGET_LANE_CONFINE_ENV) {
        let confined: usize = confined.to_string_lossy().parse().expect("confine");
        let cpus: Vec<usize> = (0..confined).collect();
        if let Err(err) = crate::decode_affinity::set_current_thread_affinity(&cpus) {
            // Only Linux implements a process-wide mask, so on other hosts
            // there is no way to manufacture the reduction. Report a skip
            // rather than failing: the arm is about the read's behaviour
            // under reduction, not about affinity support.
            println!("{BUDGET_LANE_SKIP_MARKER}{err}");
            return;
        }
    }
    // `pools()` reads the budget from the environment, so confirm the env the
    // parent set agrees with the budget it asked for. Checked against the
    // *unclamped* accessor, since under confinement the resolved width is
    // deliberately smaller than the request.
    assert_eq!(
        crate::kernels::matmul_nbits::decode_thread_budget(),
        Some(budget),
        "the child's environment must carry the budget the parent requested"
    );
    // Exactly the production sequence: EP `initialize()` bounds the process,
    // then the pool is built lazily at first decode.
    crate::kernels::matmul_nbits::bound_process_to_decode_budget();
    let allowed = crate::decode_affinity::allowed_cpus().map_or(0, |c| c.len());
    // Deliberately the global `pools()` entry rather than `build_from_env`
    // directly: that is what a real decode reaches, and it is the only way
    // `decode_width` sees a resolved path -- so this arm checks the
    // introspection a harness will assert on, not a parallel construction of
    // it that could agree while production disagrees.
    let pool = pools();
    let (nodes, threads, lanes) = pool.map_or((0, 0, 0), |p| {
        (
            p.node_count(),
            p.node_thread_counts.iter().sum::<usize>(),
            p.total_workers(),
        )
    });
    let width = decode_width();
    println!(
        "{BUDGET_LANE_MARKER}{allowed},{nodes},{threads},{lanes},{},{},{}",
        width.requested.unwrap_or(0),
        width.realized.unwrap_or(0),
        width.path,
    );
    shutdown_pools();
}

/// Drive the calibrator from its current phase until it commits, feeding each
/// step the per-path time it chose. Returns once the committed phase is reached.
fn drive_to_commit(calib: &mut Calibrator, pool_ns: u64, flat_ns: u64) {
    for _ in 0..100_000 {
        if calib.phase == CalibPhase::Committed {
            return;
        }
        let path = calib.choose();
        let ns = match path {
            AutoPath::Pool => pool_ns,
            AutoPath::Flat => flat_ns,
        };
        calib.record(path, ns);
    }
    panic!("calibrator never reached the committed phase");
}

/// Fresh calibrator driven through warmup + one probe with the given per-path
/// step times; returns the committed decision.
fn run_one_probe(pool_ns: u64, flat_ns: u64) -> Calibrator {
    let mut calib = Calibrator::new();
    drive_to_commit(&mut calib, pool_ns, flat_ns);
    calib
}

/// Drive a fresh calibrator through warmup + a flat block (all `flat`) + a pool
/// block whose *stored* samples are `pool_block` (a leading discard sample is
/// fed automatically). Returns the calibrator after the single probe resolves
/// (either committed or bounced back to `ProbeFlat` by a re-probe).
fn probe_once(flat: u64, pool_block: &[u64]) -> Calibrator {
    let mut calib = Calibrator::new();
    for _ in 0..CALIB_WARMUP_STEPS {
        calib.record(AutoPath::Pool, 1_000);
    }
    while calib.phase == CalibPhase::ProbeFlat {
        calib.record(AutoPath::Flat, flat);
    }
    // The first pool record is the discarded transition sample; the rest are
    // the block's stored samples.
    let mut feed = std::iter::once(9_999u64).chain(pool_block.iter().copied());
    while calib.phase == CalibPhase::ProbePool {
        calib.record(
            AutoPath::Pool,
            feed.next().unwrap_or(pool_block[pool_block.len() - 1]),
        );
    }
    calib
}

mod affinity;
mod chunking;
mod dispatch;
mod environment;
mod lifecycle;
mod placement;
mod rows;
mod scheduling;
