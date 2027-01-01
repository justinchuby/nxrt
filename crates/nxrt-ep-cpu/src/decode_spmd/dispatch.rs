use super::*;

impl SpmdDecodePools {
    /// Signal every worker to stop and **join** them. Idempotent: the join
    /// handles are drained on the first call, so a second call (e.g. `Drop`
    /// after an explicit [`shutdown_pools`]) is a no-op.
    ///
    /// Reachable through a shared `&self` (the process-wide pool is handed out as
    /// a `&'static` by [`pools`]); the join handles live behind a `Mutex` so this
    /// can consume them without owning the pool. This is a teardown-only call and
    /// must not race a live decode dispatch -- after it returns the workers are
    /// gone.
    ///
    /// A dispatch that arrives afterwards no longer hangs: `dispatch` observes
    /// the stop flag and runs every shard inline on the calling thread, counting
    /// it in [`SpmdCounters::post_shutdown_dispatches`]. That is a correctness
    /// backstop, not a supported mode. This receiver is any `SpmdDecodePools`,
    /// so nothing here says the pool cannot be replaced -- but the only pool
    /// production has is the one [`pools`] holds in a `OnceLock`, and *that* one
    /// cannot be rebuilt, so in a real process decode stays serial for the rest
    /// of its life. See [`shutdown_pools`].
    pub fn shutdown(&self) {
        if self.shared.is_none() {
            return;
        }
        let Some(shared) = self.shared.as_ref() else {
            return;
        };
        // Take the handles first so concurrent callers can't double-join; if
        // another thread already drained them, there is nothing to do.
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self
                .join_handles
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.drain(..).collect()
        };
        if handles.is_empty() {
            return;
        }
        // Let any in-flight dispatch finish publishing and draining, then publish
        // the stop flag; see `await_quiescent_dispatch` for why the `ops` split
        // alone cannot cover a shutdown that lands *inside* `publish`.
        if !shared.begin_shutdown(SHUTDOWN_DISPATCH_QUIESCE) {
            // Deliberately not `report_spmd_fallback`: that latches the decode
            // path label to "flat", which would be a false statement about how
            // the pool ran, emitted at teardown purely to carry a warning.
            //
            // `warn` rather than `debug`, and ungated: reaching this means a
            // dispatcher is probably about to hang, and per #1812 the lesson of
            // this campaign is that a debug-gated diagnostic is one nobody reads.
            #[cfg(feature = "tracing")]
            tracing_crate::warn!(
                timeout = ?SHUTDOWN_DISPATCH_QUIESCE,
                "cpu decode pool shutdown proceeded with a dispatch still in flight; a \
                 dispatcher may be left waiting on a shard that will not be retired"
            );
            #[cfg(not(feature = "tracing"))]
            eprintln!(
                "nxrt: persistent SPMD decode pool: shutdown proceeded with a \
                 dispatch still in flight after {SHUTDOWN_DISPATCH_QUIESCE:?}; a dispatcher \
                 may be left waiting on a shard that will not be retired"
            );
        }
        // Bump every node's sense so spinning workers observe the change and
        // re-check `shutdown`, and futex-wake any parked worker so it leaves the
        // park. The bump-then-wake ordering (mirroring the dispatch path) wakes a
        // worker that raced into parking: it either sees the advanced sense under
        // the futex guard or is woken by `wake_all`.
        for sense in &shared.node_sense {
            // Only the wake word: `ops` stays put, so a woken worker can tell
            // this from a published op and will not re-run a retired `Job`.
            sense.0.wake.fetch_add(1, Ordering::Release);
            atomic_wait::wake_all(&sense.0.wake);
        }
        Self::join_workers_bounded(shared, handles);
    }

    /// Wait for every worker to count itself out, then join; or give up.
    ///
    /// `join` has no timeout, so joining a worker that will never leave hangs
    /// teardown forever (#2123). `workers_exited` does have a bound we can
    /// impose, and it is the right thing to wait on: its `ExitCount` guard
    /// fires however a worker leaves, including a panic unwind, and it is
    /// incremented *before* the thread's epilogue. So once the count is
    /// reached, every `join` below has only that epilogue left to wait for and
    /// completes promptly -- the wait is bounded in fact, not by hope.
    ///
    /// If the count is not reached in time we do **not** join. A worker that
    /// has not counted itself out is the exact case that hangs, and joining it
    /// would reinstate the defect at the moment it is diagnosed. Detaching is
    /// memory-safe: each worker owns an `Arc<SharedState>` (see `worker_loop`),
    /// so an abandoned worker cannot outlive the state it reads.
    ///
    /// Returns the number abandoned, which is also recorded in
    /// `workers_abandoned` so a test can assert on the branch rather than on a
    /// log line.
    pub(super) fn join_workers_bounded(
        shared: &SharedState,
        handles: Vec<JoinHandle<()>>,
    ) -> usize {
        let expected = handles.len();
        let timeout = shutdown_join_timeout();
        let started = Instant::now();
        // Yield rather than spin. The threads this waits on need a core to
        // reach their own exit, so spinning here starves the very workers whose
        // departure is the exit condition -- the same argument the readiness
        // barrier makes, and the same one that makes a busy hang worse than a
        // quiet one.
        while shared.workers_exited.load(Ordering::Acquire) < expected {
            if started.elapsed() >= timeout {
                break;
            }
            thread::yield_now();
        }
        // Re-read once, after the loop: a worker can count out between the last
        // load and the deadline check, and abandoning a pool that just became
        // joinable would report a fault that no longer exists.
        let exited = shared.workers_exited.load(Ordering::Acquire);
        if exited >= expected {
            for handle in handles {
                let _ = handle.join();
            }
            return 0;
        }
        let abandoned = expected - exited;
        shared.workers_abandoned.store(abandoned, Ordering::Release);
        // Dropped, not joined: `JoinHandle`'s `Drop` detaches.
        drop(handles);
        #[cfg(feature = "tracing")]
        tracing_crate::warn!(
            abandoned,
            expected,
            timeout = ?timeout,
            "cpu decode pool shutdown abandoned workers that never exited"
        );
        #[cfg(not(feature = "tracing"))]
        eprintln!(
            "nxrt: persistent SPMD decode pool: shutdown gave up on {abandoned} of \
             {expected} workers that did not exit within {timeout:?}; they are left running \
             and unjoined rather than hanging teardown on them. This is a bug in the pool, \
             not a tuning problem -- a healthy worker leaves within microseconds of the stop \
             flag."
        );
        abandoned
    }

    /// Run every shard of `job` on this thread, in global worker order.
    ///
    /// The shard closures partition their output into disjoint regions indexed
    /// by global worker index, so running all of them on one thread is exactly
    /// the same computation as broadcasting them -- only serial. This is the
    /// fallback when the pool's single publish/wait slot is already claimed.
    ///
    /// Releases the dispatcher pin first, and that is not a detail: the
    /// reserved CPU is one CPU, sized for a thread that publishes and then
    /// *waits*. A thread on this path computes the whole op instead, so
    /// leaving it pinned confines an entire op's arithmetic to a single CPU
    /// that another session's dispatcher is also sitting on. Measured at
    /// `PROBE_SESSIONS=2`: 0.551x against the unpinned arm, 0/10 paired runs,
    /// and 0.321x at 4 sessions -- the loss tracks 1/sessions, which is what
    /// serializing every loser onto one CPU predicts. A thread-placement
    /// census showed both session threads reading `cpu=30` in every sample
    /// with the knob on, and distinct CPUs with it off.
    pub(super) fn dispatch_inline<F>(&self, job: &F)
    where
        F: Fn(usize) + Sync,
    {
        if !self.dispatcher_pin_required {
            release_dispatcher_pin();
        }
        for global_index in 0..self.total_workers {
            job(global_index);
        }
    }

    /// Broadcast `job` to the workers and block until all have finished.
    ///
    /// `job(global_worker_index)` runs the shard owned by that worker. The
    /// dispatcher (this thread) does not compute; it only publishes and waits,
    /// mirroring an external `pool.install` where the caller blocks.
    ///
    /// The pool has one job slot and one barrier, so it can serve one
    /// dispatcher at a time. When another thread already owns them this runs
    /// the shards inline instead of waiting or racing -- see
    /// [`SharedState::dispatching`].
    /// Record this thread as the dispatcher and bind it to the CPU the headroom
    /// reserve freed when [`DISPATCHER_PIN_ENV`] is on or the exact 2-core/
    /// 4-thread shared-host default requires it. At most once per thread.
    ///
    /// The tid is recorded whether or not the pin is requested: with the knob
    /// off, "which CPU did the scheduler leave the dispatcher on" is the
    /// measurement the knob exists to answer, and it needs the same identity.
    ///
    /// The pin attempt is recorded before it is made, so a host that refuses it
    /// costs one failed syscall for the life of the thread rather than one per
    /// op.
    ///
    /// Called from [`Self::dispatch`] rather than at build time because the
    /// pool is a process-wide static built on whichever thread decodes first,
    /// which need not be the thread that goes on to dispatch.
    pub(super) fn bind_dispatcher_to_reserved_cpu(&self) {
        let tick = DISPATCHER_TICK.with(|t| {
            let seen = t.get();
            t.set(seen.wrapping_add(1));
            seen
        });
        if tick != 0 {
            if tick & DISPATCHER_CPU_SAMPLE_MASK == 0
                && DISPATCHER_IS_RECORDED.with(std::cell::Cell::get)
            {
                self.sample_dispatcher_cpu();
            }
            return;
        }
        // First dispatcher wins the identity slot: it is the one whose
        // placement is sampled from here on. Later dispatching threads still
        // take the reserved CPU below -- the point of the reserve is that
        // whoever is dispatching sits there -- they just do not report. They
        // hand it back the moment one of them has to run an op inline, which is
        // when "whoever is dispatching" stops being true of all of them; see
        // `dispatch_inline`.
        let recorded = match current_thread_os_id() {
            Some(tid) => self
                .dispatcher_tid
                .compare_exchange(0, tid, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok(),
            None => false,
        };
        DISPATCHER_IS_RECORDED.with(|flag| flag.set(recorded));
        let Some(cpu) = self.dispatcher_cpu else {
            if recorded {
                self.sample_dispatcher_cpu();
            }
            return;
        };
        if !self.dispatcher_pin_required && !dispatcher_pin_requested() {
            if recorded {
                self.sample_dispatcher_cpu();
            }
            return;
        }
        // Miri has no `sched_setaffinity` shim either, and a pin is not a
        // property Miri can check. Refuse rather than abort, so that setting
        // the knob in a Miri environment degrades to "not pinned" instead of
        // failing an unrelated test.
        if cfg!(miri) {
            return;
        }
        let pinned = acquire_dispatcher_pin(cpu);
        assert!(
            pinned || !self.dispatcher_pin_required,
            "the exact 2-core/4-thread compact default could not pin its dispatcher to cpu \
             {cpu}; refusing to run a shared-host policy that may occupy both physical cores"
        );
        // After the pin, never before: the first sample is the baseline every
        // later one is compared against, so taking it pre-pin would score the
        // pin itself as a migration and a successfully pinned dispatcher could
        // never read zero.
        if recorded {
            self.sample_dispatcher_cpu();
        }
    }

    pub(super) fn dispatch<F>(&self, job: &F)
    where
        F: Fn(usize) + Sync,
    {
        let shared = self
            .shared
            .as_ref()
            .expect("fixed SPMD dispatch requires shared worker state");
        shared.panic_if_poisoned();
        self.bind_dispatcher_to_reserved_cpu();
        unsafe fn call<F>(data: *const (), global_index: usize)
        where
            F: Fn(usize) + Sync,
        {
            // SAFETY: `data` came from a live `&F`; synchronous dispatch keeps
            // that borrow alive until every worker acknowledges this op.
            let job = unsafe { &*data.cast::<F>() };
            job(global_index);
        }
        // The pool serves one dispatcher at a time; a second one runs the same
        // shards inline rather than racing for the slot.
        let Some(claim) = DispatchClaim::try_claim(shared) else {
            shared
                .dispatch_counters
                .0
                .inline_dispatches
                .fetch_add(1, Ordering::Relaxed);
            self.dispatch_inline(job);
            return;
        };
        // A pool that has been shut down has no workers left to acknowledge a
        // published op, and `wait` has neither a timeout nor a shutdown check:
        // publishing here would leave this thread parked on `completion_sense`
        // forever, burning no CPU and printing nothing. Run the shards inline
        // instead -- the same closures in the same global-worker order, only
        // serial, which is already the established equivalent for a contended
        // slot.
        //
        // Checked *after* the claim, not before, and that ordering is the whole
        // argument: `begin_shutdown` waits for the claim to be free before it
        // stores the flag, so a dispatch that got the claim first is one the
        // teardown waits out rather than races. What this closes is the
        // sequential case -- a dispatch that starts after `shutdown` has already
        // returned -- which is deterministic, not a race. The concurrent window
        // `await_quiescent_dispatch` was built for is unchanged; see its doc.
        if shared.shutdown.load(Ordering::SeqCst) {
            // Released before running the shards: holding it would make the pool
            // look busy to a concurrent teardown for the whole inline run, and
            // nothing here touches the job slot or the barrier.
            drop(claim);
            shared
                .dispatch_counters
                .0
                .post_shutdown_dispatches
                .fetch_add(1, Ordering::Relaxed);
            report_dispatch_after_shutdown();
            self.dispatch_inline(job);
            return;
        }
        let job_ptr = Job {
            data: std::ptr::from_ref(job).cast(),
            call: call::<F>,
        };
        shared
            .dispatch_counters
            .0
            .dispatches
            .fetch_add(1, Ordering::Relaxed);
        shared.publish(job_ptr, &self.node_thread_counts);
        // Compute the dispatcher's own shard, when it has one, on the CPU the
        // headroom reservation kept free. `catch_unwind` is load-bearing rather
        // than defensive: the workers are already running against a `Job` that
        // borrows `job` off *this* stack frame, so unwinding straight out of
        // here would free the pointee while they still read it. Catch, complete
        // the barrier, then resume the panic.
        let unwind = self.dispatcher_shard.and_then(|global_index| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(global_index))).err()
        });
        shared.wait();
        drop(claim);
        if let Some(payload) = unwind {
            // A worker panic during the same op stays latched in
            // `poisoned_worker` and is reported by the next dispatch's
            // `panic_if_poisoned`, which runs before it publishes anything. The
            // dispatcher's own payload wins this frame because it is the one
            // carrying the caller's stack; neither is lost, and `wait` above
            // already guaranteed no worker is still running.
            std::panic::resume_unwind(payload);
        }
        shared.panic_if_poisoned();
    }
}
