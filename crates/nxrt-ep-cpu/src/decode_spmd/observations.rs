use super::*;

impl SpmdDecodePools {
    /// Total decode workers across all node groups.
    pub fn total_workers(&self) -> usize {
        self.total_workers
    }

    #[cfg(test)]
    pub(super) fn affinity_call_counts(&self) -> crate::decode_affinity::AffinityCallCounts {
        self.affinity_calls.snapshot()
    }

    /// How many *spawned* worker threads this pool has, excluding the inline
    /// dispatcher shard.
    ///
    /// [`Self::total_workers`] counts compute participants, and the dispatching
    /// thread is one of them whenever `reserve_single_group_headroom` keeps a
    /// CPU free -- which is the common case on a fully-subscribed host, not a
    /// corner. That participant runs its shard inline and never enters
    /// [`worker_loop`], so it is not something teardown can join and not
    /// something [`Self::workers_exited`] can ever count. This is the number to
    /// compare an exit count against.
    pub fn spawned_workers(&self) -> usize {
        self.total_workers - usize::from(self.dispatcher_shard.is_some())
    }

    /// How many workers have left their loop for good.
    ///
    /// After [`Self::shutdown`] returns this equals [`Self::spawned_workers`],
    /// because `shutdown` joins and a join happens-after the counted exit.
    /// Deliberately *not* [`Self::total_workers`]: that includes the inline
    /// dispatcher shard, which never runs [`worker_loop`] and so can never be
    /// counted here. Before shutdown this is whatever has happened so far and
    /// is only meaningful as "not all of them". Exists so that "teardown
    /// finished" is assertable rather than inferred from thread names that
    /// outlive the join.
    pub fn workers_exited(&self) -> usize {
        self.shared
            .as_ref()
            .map_or(0, |shared| shared.workers_exited.load(Ordering::Acquire))
    }

    /// How many workers [`Self::shutdown`] stopped waiting for and left
    /// unjoined. Zero for every healthy teardown.
    ///
    /// Nonzero is a pool bug, not a tuning outcome: it means a worker was still
    /// inside the pool [`SHUTDOWN_JOIN_TIMEOUT`] after the stop flag was
    /// published and futex-woken. Exposed so the give-up branch is assertable
    /// in both directions -- taken when a worker is wedged, and *not* taken
    /// otherwise, which is the half a log line cannot supply.
    pub fn workers_abandoned(&self) -> usize {
        self.shared
            .as_ref()
            .map_or(0, |shared| shared.workers_abandoned.load(Ordering::Acquire))
    }

    /// The CPU each spawned worker is *actually* pinned to, in global worker
    /// index order.
    ///
    /// `None` in a slot means that worker is unpinned -- either it was never
    /// assigned a target, or it was assigned one and the pin call failed, in
    /// which case the target is retracted here rather than reported as
    /// placement. That distinction is the point: reporting an intended pin as a
    /// realized one would reproduce, inside the very mechanism built to catch
    /// it, the unverified-label defect of #1729 and #1792.
    ///
    /// An **empty** slice means the pool makes no worker-placement claim;
    /// an **all-`None`**
    /// slice means this pool spawned workers and deliberately left them free
    /// (`NXRT_CPU_DECODE_AFFINITY=off`, or a host without pinning).
    ///
    /// See [`Self::planned_placement_is_one_worker_per_physical_core`].
    pub fn worker_cpus(&self) -> &[Option<usize>] {
        &self.worker_cpus
    }

    /// The lane->chunk permutation this pool was **built with**.
    ///
    /// Read from the pool's own field rather than from the environment on
    /// purpose: an env read would report what was *requested*, and the whole
    /// reason this is reported at all is that a knob which is requested and not
    /// honoured is the defect class of #1792 and #2014. Reporting the pool's
    /// state makes "the binary ignored the knob" a visible disagreement between
    /// the harness's env and this label, rather than an invisible one.
    pub fn chunk_permutation(&self) -> ChunkPermutation {
        self.chunk_permutation
    }

    /// The allowed CPU that the dispatcher reservation freed, if any.
    ///
    /// This is a *reservation*, not a placement: no worker is pinned here, but
    /// nothing pins the dispatcher here either unless [`DISPATCHER_PIN_ENV`] is
    /// on. Exposed so a harness can check the two independently -- which CPU
    /// was kept clear, and which CPU the dispatching thread actually ran on --
    /// rather than inferring one from the other.
    pub fn dispatcher_cpu(&self) -> Option<usize> {
        self.dispatcher_cpu
    }

    /// Hold the mandatory shared-host dispatcher pin for one decode forward.
    ///
    /// The opt-in dispatcher pin keeps its historical lifetime. Only the exact
    /// 2-core/4-thread compact default uses this scope, so prefill after decode
    /// regains the thread's inherited affinity mask without adding affinity
    /// syscalls to every projection.
    pub(crate) fn enter_dispatcher_scope(&self) -> DispatcherPinGuard {
        if !self.dispatcher_pin_required {
            return DispatcherPinGuard { release: false };
        }
        let cpu = self
            .dispatcher_cpu
            .expect("a mandatory dispatcher pin must have a reserved sibling CPU");
        if let Some(tid) = current_thread_os_id() {
            let recorded = self
                .dispatcher_tid
                .compare_exchange(0, tid, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok();
            DISPATCHER_IS_RECORDED.with(|flag| flag.set(recorded));
        }
        let already_held = DISPATCHER_PIN_HELD.with(std::cell::Cell::get);
        assert!(
            acquire_dispatcher_pin(cpu),
            "the exact 2-core/4-thread compact default could not pin its dispatcher to cpu \
             {cpu}; refusing to run a shared-host policy that may occupy both physical cores"
        );
        DispatcherPinGuard {
            release: !already_held,
        }
    }

    /// OS thread id of the thread that dispatched on this pool, once one has.
    ///
    /// `None` before the first dispatch, and on platforms with no stable
    /// per-thread id. The dispatcher is neither the pool's builder nor
    /// necessarily the process's main thread, so this is the only reliable way
    /// to ask where the dispatcher is actually running.
    pub fn dispatcher_thread_id(&self) -> Option<i64> {
        let tid = self.dispatcher_tid.load(Ordering::Relaxed);
        (tid != 0).then_some(tid)
    }

    /// The CPU the dispatcher was last sampled on, or `None` before any
    /// dispatch (and on platforms without `sched_getcpu`).
    ///
    /// A *sample*, not a residence: an unpinned dispatcher migrates, so equality
    /// with [`Self::dispatcher_cpu`] means "it was there when last looked", and
    /// only a pinned dispatcher can be said to stay.
    pub fn dispatcher_observed_cpu(&self) -> Option<usize> {
        let cpu = self.dispatcher_observed_cpu.load(Ordering::Relaxed);
        (cpu >= 0).then_some(cpu as usize)
    }

    /// Observed dispatcher CPU changes between consecutive samples.
    ///
    /// See [`Self::dispatcher_cpu_changes`]: a lower bound on migrations, and
    /// necessarily zero once the dispatcher is pinned.
    pub fn dispatcher_cpu_changes(&self) -> u64 {
        self.dispatcher_cpu_changes.load(Ordering::Relaxed)
    }

    /// Record the calling thread's current CPU as the dispatcher's placement,
    /// and count the sample as a change if it moved since the last one.
    ///
    /// Inert under Miri. Miri has no `sched_getcpu` shim, and the module's
    /// panic-safety test dispatches on a real pool under it, so an
    /// unconditional call aborts that test with an unsupported-operation
    /// error. Nothing is lost: a CPU-placement sample is meaningless under an
    /// interpreter that does not model CPUs, and the thing Miri is here to
    /// check -- that the unsafe blocks around it are sound -- is unaffected by
    /// not taking the sample.
    pub(super) fn sample_dispatcher_cpu(&self) {
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            // SAFETY: `sched_getcpu` takes no arguments and only reads the
            // calling thread's current CPU.
            let cpu = unsafe { libc::sched_getcpu() };
            if cpu < 0 {
                return;
            }
            let cpu = i64::from(cpu);
            let previous = self.dispatcher_observed_cpu.swap(cpu, Ordering::Relaxed);
            // `previous < 0` is the first sample, which has nothing to differ
            // from and must not be counted as a move.
            if previous >= 0 && previous != cpu {
                self.dispatcher_cpu_changes.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Whether the workers' **planned** CPUs occupy distinct physical cores.
    ///
    /// Reads [`Self::worker_cpus`], which is the assignment plus whatever
    /// `pin_current_thread_to_cpu` *returned*. That makes this a statement about
    /// the plan, not about the machine, and it must never be described as
    /// realized placement: it stays `Some(true)` on a build whose pinning does
    /// nothing but reports success. [`Self::realized_placement`] is the one that
    /// asks the kernel.
    ///
    /// Retained because the plan is still worth testing on its own -- a planner
    /// that scatters onto siblings is a defect even where pinning works -- and
    /// because separating the two is what makes each of them checkable.
    ///
    /// `None` only when the question is unanswerable: an unpinned pool (no plan
    /// to check) or an undiscoverable core topology. `Some(false)` states
    /// literally that at least two planned CPUs share a core's front end. It is
    /// deliberately not qualified by whether that was avoidable -- a pool asked
    /// for more workers than the host has cores must still admit that it doubled
    /// up. The caller knows the budget; this does not, and inferring it from the
    /// pinned set alone is circular, because a collapsed placement covers
    /// exactly as few cores as it landed on.
    pub fn planned_placement_is_one_worker_per_physical_core(&self) -> Option<bool> {
        let cores = crate::core_topology::host()?;
        let pinned: Vec<usize> = self.worker_cpus.iter().flatten().copied().collect();
        if pinned.is_empty() {
            return None;
        }
        // A pool that pinned only *some* of its workers has not established the
        // property, and must not be scored on its pinned subset alone: a free
        // worker is schedulable onto any core, including one a pinned worker
        // already owns. Judging the subset would let a pool with an entirely
        // unplaced node report `Some(true)` -- count honest, placement
        // unexamined, the same half-answer this predicate exists to end.
        // All-unpinned is a different case and returned `None` above: no claim,
        // rather than a broken one.
        if pinned.len() < self.worker_cpus.len() {
            return Some(false);
        }
        let mut seen = std::collections::BTreeSet::new();
        Some(pinned.iter().all(|&cpu| {
            let core: Vec<usize> = cores
                .siblings_of(cpu)
                .map_or_else(|| vec![cpu], <[usize]>::to_vec);
            seen.insert(core)
        }))
    }

    pub fn worker_placements(&self) -> &[WorkerPlacement] {
        &self.worker_placements
    }

    /// Whether the workers **are** one per physical core, as observed by the
    /// workers themselves.
    ///
    /// This is the placement counterpart to `decode_width().is_as_requested()`,
    /// and unlike [`Self::planned_placement_is_one_worker_per_physical_core`] it
    /// cannot be satisfied by a pin that did not happen. Width was always
    /// reported and asserted; placement was neither, and #1792 is what that
    /// costs -- a pool can report `realized=16 as_requested` while running on
    /// half the cores it claims.
    ///
    /// Three things have to hold for [`RealizedPlacement::OneWorkerPerPhysicalCore`]:
    /// every worker was asked to pin, every worker's *observed* mask is a single
    /// CPU, and those CPUs sit on distinct physical cores. A pool that pinned
    /// only some of its workers is `SharedCore`, not a partial pass: a free
    /// worker is schedulable onto any core, including one a pinned worker
    /// already owns, so its pinned subset establishes nothing.
    pub fn realized_placement(&self) -> RealizedPlacement {
        realized_placement_of(&self.worker_placements, crate::core_topology::host())
    }

    /// Whether every worker that reports a pin is actually on the CPU it
    /// reports.
    ///
    /// The **policy-neutral** half of the placement contract: it asserts nothing
    /// about *where* workers should run -- spread, compact, one per core, two per
    /// core are all equally acceptable to it -- only that
    /// [`Self::worker_cpus`], which benchmark rows label placement from, is not
    /// a claim the process failed to carry out.
    ///
    /// `None` when unanswerable: nothing was pinned, or a worker that claims a
    /// pin could not have that claim checked. Answered from each worker's own
    /// recorded mask rather than by scanning `/proc/self/task` for thread names,
    /// so a second pool running concurrently cannot contaminate the answer. See
    /// [`placement_report_is_honest_of`] for why the two unanswerable cases are
    /// kept apart.
    pub fn placement_report_is_honest(&self) -> Option<bool> {
        placement_report_is_honest_of(&self.worker_placements)
    }

    /// Number of node groups in the layout.
    pub fn node_count(&self) -> usize {
        self.node_worker_counts.len()
    }

    pub fn counters(&self) -> SpmdCounters {
        self.shared
            .as_ref()
            .map_or_else(SpmdCounters::default, |shared| shared.counters())
    }

    pub fn worker_profiles(&self) -> Vec<SpmdWorkerProfile> {
        self.shared
            .as_ref()
            .map_or_else(Vec::new, |shared| shared.worker_profiles(&self.worker_cpus))
    }

    pub(super) fn uses_work_stealing(&self) -> bool {
        self.schedule == DecodeSchedule::Steal
    }

    /// Tiles per worker to cut the output into when no explicit override is set.
    ///
    /// The native atomic cursor uses this coarse default. Explicit tile-grain
    /// configuration is resolved separately from the fixed/stealing schedule.
    pub(super) fn default_steal_tiles_per_worker(&self) -> usize {
        DEFAULT_STEAL_TILES_PER_WORKER_NATIVE
    }
}
