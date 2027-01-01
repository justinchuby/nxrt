use super::*;

impl SpmdDecodePools {
    /// Build the pool from per-node worker shards. Global worker indices are
    /// laid out node-major (node 0's workers first) so row segments and weight
    /// placement line up with the node assignment.
    ///
    /// `dispatcher_shard` adds one compute shard, owned by the dispatcher rather
    /// than by a spawned thread. See [`SpmdDecodePools::dispatcher_shard`].
    #[cfg(test)]
    pub(super) fn build_with_schedule(
        shards: &[NodeShard],
        schedule: DecodeSchedule,
        dispatcher_shard: bool,
    ) -> Self {
        Self::build_with_schedule_and_dispatcher_pin(shards, schedule, dispatcher_shard, false)
    }

    pub(super) fn build_with_dispatcher_pin(
        shards: &[NodeShard],
        dispatcher_shard: bool,
        dispatcher_pin_required: bool,
        allowed: Option<&[usize]>,
    ) -> Self {
        Self::build_with_schedule_and_dispatcher_pin(
            shards,
            decode_schedule_with_allowed(shards.len(), allowed),
            dispatcher_shard,
            dispatcher_pin_required,
        )
    }

    pub(super) fn build_with_schedule_and_dispatcher_pin(
        shards: &[NodeShard],
        schedule: DecodeSchedule,
        dispatcher_shard: bool,
        dispatcher_pin_required: bool,
    ) -> Self {
        #[cfg(test)]
        let affinity_calls = crate::decode_affinity::current_affinity_call_counter()
            .unwrap_or_else(|| Arc::new(crate::decode_affinity::AffinityCallCounter::default()));
        let node_count = shards.len();
        let mut worker_node = Vec::new();
        let mut node_thread_counts = Vec::with_capacity(node_count);
        // Global (index, pinned cpu) assignment, node-major.
        let mut assignment: Vec<(usize, Option<usize>)> = Vec::new();
        for (node_position, shard) in shards.iter().enumerate() {
            node_thread_counts.push(shard.workers);
            for worker in 0..shard.workers {
                worker_node.push(node_position);
                let cpu = shard.cpus.get(worker % shard.cpus.len().max(1)).copied();
                assignment.push((node_position, cpu));
            }
        }
        let total_threads = assignment.len();
        // The dispatcher's shard is the last global index, so the spawned threads
        // keep the contiguous `0..total_threads` range they already had.
        let dispatcher_shard = (dispatcher_shard && node_count > 0).then_some(total_threads);
        let mut node_worker_counts = node_thread_counts.clone();
        if dispatcher_shard.is_some()
            && let Some(last) = node_worker_counts.last_mut()
        {
            *last += 1;
        }
        let total_workers = total_threads + usize::from(dispatcher_shard.is_some());
        // The CPU the headroom reservation freed. Workers take `shard.cpus` in
        // order (`worker % len`), so index `shard.workers` is the first CPU of
        // that node that no worker was pinned to -- exactly the CPU the reserve
        // exists to keep clear. The dispatcher's shard lives on the last node,
        // so that node's spare is the one it should sit on.
        let dispatcher_cpu = if dispatcher_shard.is_some() || dispatcher_pin_required {
            shards
                .last()
                .and_then(|last| last.cpus.get(last.workers))
                .copied()
        } else {
            None
        };

        let shared = Arc::new(SharedState {
            node_sense: (0..node_count)
                .map(|_| Padded(NodeSense::default()))
                .collect(),
            job: UnsafeCell::new(None),
            node_pending: (0..node_count)
                .map(|_| Padded(AtomicUsize::new(0)))
                .collect(),
            worker_node,
            ready: AtomicUsize::new(0),
            poisoned_worker: AtomicUsize::new(0),
            dispatching: Padded(AtomicBool::new(false)),
            shutdown: AtomicBool::new(false),
            workers_exited: AtomicUsize::new(0),
            workers_abandoned: AtomicUsize::new(0),
            profile_workers: worker_profile_enabled(),
            worker_counters: (0..total_threads)
                .map(|_| Padded(WorkerCounters::default()))
                .collect(),
            dispatch_counters: Padded(DispatchCounters::default()),
            completion_sense: Padded(AtomicU32::new(0)),
            dispatcher_parked: Padded(AtomicBool::new(false)),
        });

        let mut handles = Vec::with_capacity(total_threads);
        let mut worker_cpus: Vec<Option<usize>> = assignment.iter().map(|&(_, cpu)| cpu).collect();
        // A pin target is a request, and this whole change exists because a
        // request nobody verified is how #1729 and #1792 stayed invisible. Each
        // worker therefore records, about itself, what it attempted *and what
        // the kernel actually gave it* -- one `sched_getaffinity` per worker
        // that attempted a pin on the one-time build path, nothing on the
        // dispatch path. An explicit `off` performs one builder-side capacity
        // discovery but neither a worker pin nor worker read-back.
        //
        // Read-back needs no further synchronization: a worker fills its slot
        // before incrementing `ready`, and the builder below waits on `ready`
        // with `Acquire`. `OnceLock` rather than a lock because exactly one
        // writer touches each slot exactly once.
        let placements: Arc<Vec<OnceLock<WorkerPlacement>>> =
            Arc::new((0..total_threads).map(|_| OnceLock::new()).collect());
        // Latched here, on the builder thread, so the fault belongs to *this*
        // pool. Reading it inside the spawned worker would read the worker's own
        // (default) thread-local and silently never fire.
        #[cfg(test)]
        let fail_worker_before_ready = FAIL_WORKER_BEFORE_READY.with(Cell::get);
        #[cfg(test)]
        let stub_pin_syscall = STUB_PIN_SYSCALL.with(Cell::get);
        #[cfg(test)]
        let fail_pin_syscall = FAIL_PIN_SYSCALL.with(Cell::get);
        #[cfg(test)]
        let delay_worker_before_ready = DELAY_WORKER_BEFORE_READY_MS.with(Cell::get);
        #[cfg(test)]
        let wedge_worker_at_shutdown = WEDGE_WORKER_AT_SHUTDOWN.with(Cell::get);
        for (global_index, (node_position, cpu)) in assignment.into_iter().enumerate() {
            let shared = Arc::clone(&shared);
            let placements = Arc::clone(&placements);
            #[cfg(test)]
            let worker_affinity_calls = Arc::clone(&affinity_calls);
            let handle = thread::Builder::new()
                .name(format!(
                    "{SPMD_THREAD_NAME_PREFIX}-n{node_position}-{global_index}"
                ))
                .spawn(move || {
                    crate::worker_qos::configure_current_worker_qos();
                    #[cfg(test)]
                    let _affinity_call_counter =
                        crate::decode_affinity::install_affinity_call_counter(
                            worker_affinity_calls,
                        );
                    let (attempt, observed) = match cpu {
                        None => (
                            PinAttempt::NotRequested,
                            crate::decode_affinity::ObservedAffinity::NotQueried,
                        ),
                        Some(cpu) => {
                            #[cfg(test)]
                            let pinned = if fail_pin_syscall {
                                Err("injected worker pin failure".to_string())
                            } else if stub_pin_syscall {
                                // The mutation: the syscall removed, success
                                // reported. See `STUB_PIN_SYSCALL`.
                                Ok(())
                            } else {
                                crate::decode_affinity::pin_current_thread_to_cpu(cpu)
                            };
                            #[cfg(not(test))]
                            let pinned = crate::decode_affinity::pin_current_thread_to_cpu(cpu);
                            match pinned {
                                Ok(()) => (
                                    PinAttempt::Applied,
                                    crate::decode_affinity::observe_current_thread_cpus(),
                                ),
                                Err(message) => {
                                    report_spmd_fallback(&format!(
                                        "worker {global_index} could not pin to cpu {cpu}: \
                                         {message}"
                                    ));
                                    (
                                        PinAttempt::Failed,
                                        crate::decode_affinity::observe_current_thread_cpus(),
                                    )
                                }
                            }
                        }
                    };
                    let _ = placements[global_index].set(WorkerPlacement {
                        tid: current_thread_os_id(),
                        attempted_cpu: cpu,
                        attempt,
                        observed,
                    });
                    #[cfg(test)]
                    assert!(
                        fail_worker_before_ready != global_index,
                        "injected fault: worker {global_index} dies before announcing"
                    );
                    #[cfg(test)]
                    if delay_worker_before_ready > 0 {
                        thread::sleep(Duration::from_millis(delay_worker_before_ready));
                    }
                    #[cfg(test)]
                    if wedge_worker_at_shutdown == global_index {
                        WEDGE_THIS_WORKER.with(|slot| slot.set(true));
                    }
                    worker_loop(shared, global_index);
                })
                .expect("spawn persistent SPMD decode worker");
            handles.push(handle);
        }

        // Block until every worker has entered its loop and is waiting for ops.
        // Without this, a dispatch issued before a worker starts would set the
        // op's pending count for that worker, which would never arrive to
        // decrement it -- hanging the barrier. This counts spawned *threads*,
        // not compute shards: the dispatcher's shard has no thread to wait for.
        //
        // Spin briefly, then *yield*, then give up loudly. All three matter:
        //
        // * A pure `spin_loop` here waits on threads that need a core to make
        //   progress, so where the builder and its workers contend for the same
        //   CPU the spinner can starve the very workers it is waiting for. That
        //   is a livelock, not slow progress, and it is most reachable exactly
        //   where cores are scarcest -- an emulated target, a cpuset-confined
        //   process, or a test harness building several pools at once.
        // * A worker that dies before announcing readiness -- a panic anywhere
        //   in its pre-loop setup -- makes the condition permanently
        //   unsatisfiable. Spinning on it burns every core it holds forever,
        //   which is indistinguishable from work: an aarch64 suite hung this
        //   way for 5h40m at ~18 cores' worth of occupancy and was noticed only
        //   because someone went looking at `/proc`.
        //
        // The deadline is a liveness backstop, not a performance bound. Workers
        // announce readiness within microseconds of spawning, so a wait that
        // reaches it is reporting a broken pool, not a slow one.
        let ready_since = Instant::now();
        let mut spins = 0u32;
        while shared.ready.load(Ordering::Acquire) < total_threads {
            spins = spins.wrapping_add(1);
            if spins < SPIN_LOOP_BUDGET {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
                #[cfg(test)]
                slow_yield();
                // Check the clock on *every* yield, not on a stride. The stride
                // is right for the spin phase, where an iteration costs
                // nanoseconds and `Instant::now()` would dominate; it is wrong
                // here, because a yield under contention costs microseconds to
                // milliseconds and a stride of N multiplies the deadline's
                // granularity by N yields of an already-starved thread.
                //
                // Measured: with a 100ms deadline and workers delayed 300ms on
                // a contended pair of CPUs, the loop reached spin 4141 in
                // 312ms. The yield phase starts at 4096, so the only multiple
                // of 64 it ever saw was 4096 itself -- the deadline was
                // evaluated once, early, and never again, and a build that had
                // blown its deadline by 3x completed as if nothing was wrong.
                // The starvation this backstop exists to escape is exactly the
                // condition that made the check unreachable.
                if ready_since.elapsed() >= pool_ready_timeout() {
                    let ready = shared.ready.load(Ordering::Acquire);
                    // The loop condition and this load are two separate reads,
                    // so a worker can announce between them. Accept that pool
                    // rather than tearing down a healthy one and reporting the
                    // self-contradictory "N of N workers announced ... never
                    // became ready". The deadline is a backstop against a
                    // condition that can no longer be satisfied; one that just
                    // was satisfied is not that case.
                    //
                    // This `Acquire` re-load gives the break path exactly the
                    // synchronisation the normal loop exit gives, so the
                    // `Relaxed` `pin_failed` reads below are equally justified
                    // on both. Note the branch is asserted by reasoning, not by
                    // a test: reaching it requires a worker to announce inside
                    // the window between two adjacent atomic loads, which no
                    // deterministic test can force.
                    if ready >= total_threads {
                        break;
                    }
                    // Release the workers that *did* start, using the same
                    // publish-then-wake sequence as `shutdown()`: the stop flag
                    // alone is not enough, because a worker already parked on
                    // the futex never re-reads it and would linger for the life
                    // of the process. Deliberately not joined -- a build that
                    // failed this way may have a wedged worker, and blocking on
                    // it here would reintroduce exactly the unbounded wait this
                    // backstop exists to remove. Woken threads exit on their
                    // own; the panic does not wait for them.
                    //
                    // Deliberately *not* `begin_shutdown`: that first waits out
                    // `SHUTDOWN_DISPATCH_QUIESCE` for an in-flight dispatch to
                    // drain. No dispatch can be in flight here -- this pool has
                    // never been returned to a caller and no job has ever been
                    // published -- so there is nothing to quiesce, and waiting
                    // would put a fresh timed wait on the failure path whose
                    // entire purpose is to stop waiting.
                    shared.shutdown.store(true, Ordering::SeqCst);
                    for sense in &shared.node_sense {
                        // Only the wake word, matching `shutdown()`: leaving
                        // `ops` untouched is what lets a woken worker tell this
                        // from a published op.
                        sense.0.wake.fetch_add(1, Ordering::Release);
                        atomic_wait::wake_all(&sense.0.wake);
                    }
                    panic!(
                        "persistent SPMD decode pool never became ready: {ready} of \
                         {total_threads} workers announced within {:?}. \
                         A worker most likely panicked before entering its loop; \
                         failing here rather than spinning on a condition that can \
                         no longer be satisfied.",
                        pool_ready_timeout()
                    );
                }
            }
        }

        // Every worker has now recorded its placement (it does so before
        // incrementing `ready`, which the `Acquire` load above synchronizes
        // with), so retract the targets whose pin call reported failure.
        let worker_placements: Vec<WorkerPlacement> = placements
            .iter()
            .enumerate()
            .map(|(index, slot)| {
                slot.get().cloned().unwrap_or_else(|| {
                    // Unreachable while `ready` counts the same threads that
                    // fill these slots, and a placement that is missing must
                    // read as "unknown", never as a successful pin.
                    WorkerPlacement {
                        tid: None,
                        attempted_cpu: worker_cpus.get(index).copied().flatten(),
                        attempt: PinAttempt::Failed,
                        observed: crate::decode_affinity::ObservedAffinity::QueryFailed(
                            "worker never recorded its placement".to_string(),
                        ),
                    }
                })
            })
            .collect();

        if dispatcher_pin_required
            && worker_placements.iter().any(|placement| {
                let Some(target) = placement.attempted_cpu else {
                    return true;
                };
                placement.attempt != PinAttempt::Applied
                    || placement.observed
                        != crate::decode_affinity::ObservedAffinity::Cpus(vec![target])
            })
        {
            report_spmd_fallback(
                "the shared-host worker pin could not be proved; falling back to a \
                 dispatcher-only pool instead of leaving an unpinned resident worker",
            );
            shared.shutdown.store(true, Ordering::SeqCst);
            for sense in &shared.node_sense {
                sense.0.wake.fetch_add(1, Ordering::Release);
                atomic_wait::wake_all(&sense.0.wake);
            }
            for handle in handles.drain(..) {
                handle
                    .join()
                    .expect("join worker while falling back from an unproved mandatory pin");
            }
            let mut fallback_shards = shards.to_vec();
            for shard in &mut fallback_shards {
                shard.workers = 0;
            }
            return Self::build_with_schedule_and_dispatcher_pin(
                &fallback_shards,
                schedule,
                true,
                false,
            );
        }

        for (slot, placement) in worker_cpus.iter_mut().zip(worker_placements.iter()) {
            if placement.attempt != PinAttempt::Applied {
                *slot = None;
            }
        }

        // #1792 was invisible for as long as it was because nothing ever said
        // out loud that the placement had collapsed -- the width label was
        // honest and the placement label did not exist. Say it once, here, at
        // build time, off the dispatch path entirely.
        let realized = realized_placement_of(&worker_placements, crate::core_topology::host());
        if !matches!(
            realized,
            RealizedPlacement::OneWorkerPerPhysicalCore | RealizedPlacement::Unpinned
        ) {
            report_spmd_placement(&format!(
                "decode pool placement is {realized:?}: workers observed on {:?}",
                worker_placements
                    .iter()
                    .map(|placement| (placement.attempted_cpu, placement.realized_cpu()))
                    .collect::<Vec<_>>()
            ));
        }

        // Snapshot the worker `Thread`s for teardown join only; the hot dispatch
        // path wakes workers via the per-node futex, not per-thread `unpark`.
        Self {
            shared: Some(shared),
            join_handles: Mutex::new(handles),

            node_worker_counts,
            node_thread_counts,
            dispatcher_shard,
            total_workers,
            schedule,
            worker_cpus,
            chunk_permutation: chunk_permutation(),
            worker_placements,
            #[cfg(test)]
            affinity_calls,
            dispatcher_cpu,
            dispatcher_pin_required,
            dispatcher_tid: AtomicI64::new(0),
            dispatcher_observed_cpu: AtomicI64::new(-1),
            dispatcher_cpu_changes: AtomicU64::new(0),
        }
    }
}
