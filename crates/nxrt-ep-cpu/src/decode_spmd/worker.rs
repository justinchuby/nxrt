use super::*;

/// Row-major output view handed to a dispatched compute job. Disjoint per-worker
/// segments make the raw base pointer safe to share.
pub(super) struct RowTable<'a, T> {
    pub(super) base: *mut T,
    pub(super) segments: &'a [(usize, usize)],
}

// SAFETY: each global worker index writes only its own disjoint row segment.
unsafe impl<T: Send> Sync for RowTable<'_, T> {}

/// Output view for fixed-width row-block dispatch: `base` is a `[num_rows,
/// row_len]` row-major buffer, and each worker owns the disjoint row range
/// `segments[worker]`.
pub(super) struct RowBlockTable<'a> {
    pub(super) base: *mut f32,
    pub(super) row_len: usize,
    pub(super) segments: &'a [(usize, usize)],
}

// SAFETY: each global worker index writes only its own disjoint row range.
unsafe impl Sync for RowBlockTable<'_> {}

/// Source/destination view for node-local weight placement.
pub(super) struct CopyTable<'a, T> {
    pub(super) dst: *mut T,
    pub(super) src: *const T,
    pub(super) stride: usize,
    pub(super) segments: &'a [(usize, usize)],
}

// SAFETY: each worker copies only its own disjoint row range.
unsafe impl<T: Send + Sync> Sync for CopyTable<'_, T> {}

/// Ensures a worker always acknowledges the current op while making the normal
/// path no more expensive than the existing atomic decrement. `complete`
/// forgets the guard after decrementing; only unwinding executes `Drop`, which
/// poisons the pool before decrementing so the dispatcher cannot miss the panic.
pub(super) struct WorkerCompletion<'a> {
    pub(super) shared: &'a SharedState,
    pub(super) node: usize,
    pub(super) global_index: usize,
}

impl WorkerCompletion<'_> {
    pub(super) fn complete(self) {
        let shared = self.shared;
        let node = self.node;
        let global_index = self.global_index;
        std::mem::forget(self);
        if shared.node_pending[node].0.fetch_sub(1, Ordering::AcqRel) == 1 {
            // This worker retired the node's final shard, so it is the one the
            // dispatcher was still waiting on. Attributed here rather than
            // derived from timing because the barrier already knows.
            if let Some(counters) = shared.worker_counters.get(global_index) {
                counters.0.last_arrivals.fetch_add(1, Ordering::Relaxed);
            }
            shared.signal_completion();
        }
    }
}

impl Drop for WorkerCompletion<'_> {
    fn drop(&mut self) {
        self.shared
            .poisoned_worker
            .compare_exchange(
                0,
                self.global_index + 1,
                Ordering::Release,
                Ordering::Relaxed,
            )
            .ok();
        if self.shared.node_pending[self.node]
            .0
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            // Counted on this path too, so `sum(last_arrivals) == dispatches *
            // node_count` holds unconditionally rather than "except when a
            // worker panicked". An identity with an exception is not an
            // identity, and a harness that subtracts snapshots has no way to
            // learn the exception applied.
            if let Some(counters) = self.shared.worker_counters.get(self.global_index) {
                counters.0.last_arrivals.fetch_add(1, Ordering::Relaxed);
            }
            // A panicking worker still has to release a parked dispatcher, or
            // the poisoned pool would hang instead of reporting.
            self.shared.signal_completion();
        }
    }
}

/// The persistent worker main loop: wait for a published op, run this worker's
/// shard, acknowledge, repeat until shutdown.
pub(super) fn worker_loop(shared: Arc<SharedState>, global_index: usize) {
    /// Counts this worker out however it leaves -- including a panic unwind, so
    /// a worker that dies mid-shard does not leave the pool permanently looking
    /// as though it is still running one.
    struct ExitCount<'a>(&'a SharedState);
    impl Drop for ExitCount<'_> {
        fn drop(&mut self) {
            self.0.workers_exited.fetch_add(1, Ordering::Release);
        }
    }
    let _exit_count = ExitCount(&shared);
    // Declared *after* `_exit_count`, so it drops *before* it: drop order is
    // reverse of declaration. That places the injected wedge in the one state
    // teardown must survive -- worker still alive, not yet counted out -- on
    // every exit path this function has, including a panic unwind.
    #[cfg(test)]
    struct WedgeOnExit;
    #[cfg(test)]
    impl Drop for WedgeOnExit {
        fn drop(&mut self) {
            if WEDGE_THIS_WORKER.with(Cell::get) {
                wedge_until_released();
            }
        }
    }
    #[cfg(test)]
    let _wedge_on_exit = WedgeOnExit;
    let node = shared.worker_node[global_index];
    // Track this node's sense line: 0 until the first op is published. Announce
    // readiness only after establishing the baseline; the dispatcher blocks in
    // `build` until every worker has done this, so no op can be published before
    // this worker is waiting for it.
    let mut last_seen: u32 = 0;
    let mut last_op: u32 = 0;
    let blocktime = decode_blocktime();
    // Hoisted so the hot loop pays a local branch rather than a shared load,
    // and so a disabled pool never touches the timing path at all.
    let profile = shared.profile_workers;
    // The `Release` half is load-bearing: it orders this worker's pre-readiness
    // stores -- notably `pin_failed[i]`, which the builder reads `Relaxed`
    // after the barrier -- before the builder's `Acquire` load of `ready`.
    //
    // `Release` alone would suffice. A release sequence headed by a release
    // store extends through every subsequent read-modify-write on that
    // location whatever ordering those RMWs use, and every announcement here
    // is an RMW; so the final `fetch_add` that brings `ready` to
    // `total_threads` lies in the release sequence headed by *each* worker's
    // store, and the builder's `Acquire` load of that value synchronizes-with
    // all of them. The `Acquire` half is therefore not required -- no worker
    // reads another worker's pre-readiness state -- and is kept only as a
    // harmless superset. Do not read it as "Release would be a race": it would
    // not be. What must not change is that this stays a *release* operation
    // and stays sequenced after the `pin_failed` store.
    shared.ready.fetch_add(1, Ordering::AcqRel);
    loop {
        // Bounded active spin (blocktime) then futex park; returns the observed
        // sense, or an unchanged value if shutdown was seen (re-checked below).
        last_seen = shared.worker_wait(node, global_index, last_seen, blocktime);
        // Whether there is an op to run is asked of the node's `ops` word, not
        // of its wake word and not of the shutdown flag. Shutdown advances the
        // wake word to break parked workers out, so an advance does not imply work;
        // and a dispatch that lands just before a concurrent shutdown *is* work,
        // even though the flag is set by the time this worker looks. Answering
        // from the flag drops that shard and strands the dispatcher, which since
        // it parks rather than spins is a silent hang at zero CPU.
        let op = shared.node_sense[node].0.ops.load(Ordering::Acquire);
        if op != last_op {
            last_op = op;
            // Timed only when the op is actually run, so `timed_ops` counts ops
            // and not observations (a shutdown bump advances `wake` but not
            // `ops`, and must not be charged as a dispatch).
            let observed_ns = if profile {
                let published = shared.node_sense[node].0.publish_ns.load(Ordering::Relaxed);
                let now = profile_now_ns();
                if let Some(counters) = shared.worker_counters.get(global_index) {
                    counters
                        .0
                        .wake_ns
                        .fetch_add(now.saturating_sub(published), Ordering::Relaxed);
                }
                now
            } else {
                0
            };
            // Read and run the published op. The acquire above, paired with the
            // Release bump in `publish`, established visibility of the job
            // pointer and the pending counts.
            // SAFETY: the dispatcher keeps the pointee alive until every node
            // counter reaches zero, i.e. until after this worker acknowledges
            // below -- including when it is shutting down, because `wait` runs
            // before `shutdown` can join this thread.
            let job = unsafe { (*shared.job.get()).expect("published SPMD job") };
            let completion = WorkerCompletion {
                shared: &shared,
                node,
                global_index,
            };
            // SAFETY: `dispatch` keeps the closure alive until this worker
            // acknowledges through `completion`.
            unsafe { (job.call)(job.data, global_index) };
            // Before `complete`, so the shard time excludes the barrier
            // acknowledgement and the wake syscall it may issue -- this measures
            // the shard, not the protocol around it.
            if profile && let Some(counters) = shared.worker_counters.get(global_index) {
                counters.0.work_ns.fetch_add(
                    profile_now_ns().saturating_sub(observed_ns),
                    Ordering::Relaxed,
                );
                counters.0.timed_ops.fetch_add(1, Ordering::Relaxed);
            }
            completion.complete();
        }
        // Checked *after* retiring any outstanding shard, so a dispatch racing
        // shutdown is completed rather than abandoned.
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
    }
}

/// The process-wide persistent SPMD layout. `None` (once initialized) means the
/// mode opted out, the configured width opted out, or a single-CPU cpuset could
/// not safely host both a worker and the dispatcher. Held at module scope so
/// [`shutdown_pools`] can *peek* (join the workers if the pool was ever built)
/// without forcing a build.
pub(super) static POOLS: OnceLock<Option<SpmdDecodePools>> = OnceLock::new();

/// The label describing the active decode path, set once at pool build time.
/// Queryable via [`decode_path_label`] so callers can inspect which strategy is
/// active without parsing stderr or comparing throughput numbers.
pub(super) static DECODE_PATH_LABEL: OnceLock<&'static str> = OnceLock::new();
