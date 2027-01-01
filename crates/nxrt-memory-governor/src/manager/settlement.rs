use super::*;

impl ChargeCell {
    pub(super) fn new(holder: HolderId, role: MemoryRole, state: ChargeState) -> Self {
        Self {
            holder,
            role,
            state: Mutex::new(state),
            wake: Condvar::new(),
            settlement_tokens: AtomicUsize::new(0),
            terminal: AtomicBool::new(false),
        }
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, ChargeState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(super) fn mark_queued(&self) {
        let mut state = self.lock();
        if state.state == ManagedAllocationState::Live {
            state.state = ManagedAllocationState::Queued;
        }
    }

    pub(super) fn mark_settlement_abandoned(&self) {
        let mut state = self.lock();
        if !matches!(
            state.state,
            ManagedAllocationState::Released
                | ManagedAllocationState::ContextTerminated
                | ManagedAllocationState::Quarantined
                | ManagedAllocationState::DeviceLost
        ) {
            state.state = ManagedAllocationState::Quarantined;
            self.wake.notify_all();
        }
    }

    pub(super) fn settle(
        &self,
        outcome: &AllocationReleaseOutcome,
        terminal: ManagedAllocationState,
    ) -> bool {
        match outcome {
            AllocationReleaseOutcome::Complete { accounting } => {
                self.settle_retained(0, accounting.unmapped_bytes, terminal, true)
            }
            AllocationReleaseOutcome::Quarantined {
                accounting,
                residual,
            } => self.settle_retained(
                residual.retained_bytes,
                accounting.unmapped_bytes,
                terminal,
                false,
            ),
            AllocationReleaseOutcome::Failed { .. } => self.settle_retained(0, 0, terminal, false),
        }
    }

    pub(super) fn settle_retained(
        &self,
        retained_bytes: u64,
        unmapped_bytes: u64,
        terminal: ManagedAllocationState,
        refund_charges: bool,
    ) -> bool {
        let (
            mut process_lease,
            mut authority_lease,
            process_refund,
            authority_refund,
            retained_process,
            retained_authority,
            prior_mapped,
        ) = {
            let mut state = self.lock();
            while state.state == ManagedAllocationState::Settling {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            if matches!(
                state.state,
                ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated
            ) {
                return false;
            }
            state.state = ManagedAllocationState::Settling;
            let retained_process = if refund_charges {
                state.process_reserved_bytes.min(retained_bytes)
            } else {
                state.process_reserved_bytes
            };
            let retained_authority = if refund_charges {
                state.charged_bytes.min(retained_bytes)
            } else {
                state.charged_bytes
            };
            (
                state.process_lease.take(),
                state.authority_lease.take(),
                state
                    .process_reserved_bytes
                    .saturating_sub(retained_process),
                state.charged_bytes.saturating_sub(retained_authority),
                retained_process,
                retained_authority,
                state.mapped_bytes,
            )
        };
        if let Some(lease) = process_lease.as_mut() {
            lease.shrink(process_refund);
        }
        if let Some(lease) = authority_lease.as_mut() {
            lease.shrink(authority_refund);
        }
        let mut state = self.lock();
        state.process_lease = (retained_process != 0).then_some(process_lease).flatten();
        state.authority_lease = (retained_authority != 0)
            .then_some(authority_lease)
            .flatten();
        state.process_reserved_bytes = retained_process;
        state.charged_bytes = retained_authority;
        if refund_charges || retained_bytes != 0 {
            state.physical_bytes = state.physical_bytes.map(|known| known.min(retained_bytes));
        }
        state.mapped_bytes = prior_mapped.map(|bytes| bytes.saturating_sub(unmapped_bytes));
        if refund_charges || retained_bytes != 0 {
            state.unattributed_bytes = state.unattributed_bytes.min(retained_bytes);
        }
        state.state = terminal;
        if matches!(
            terminal,
            ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated
        ) {
            self.terminal.store(true, Ordering::Release);
        }
        let retained = retained_bytes != 0 || retained_process != 0 || retained_authority != 0;
        self.wake.notify_all();
        retained
    }

    pub(super) fn snapshot(&self) -> ManagedAllocationSnapshot {
        let state = self.lock();
        ManagedAllocationSnapshot {
            identity: state.identity,
            binding: state.identity.binding(),
            authority: state.authority,
            authority_label: Arc::clone(&state.authority_label),
            memory_authority: state.memory_authority,
            holder: self.holder,
            holder_label: Arc::clone(&state.holder_label),
            tier: state.tier,
            role: self.role,
            charge_mode: state.mode,
            state: state.state,
            charged_bytes: state.charged_bytes,
            process_reserved_bytes: state.process_reserved_bytes,
            physical_bytes: state.physical_bytes,
            mapped_bytes: state.mapped_bytes,
            unattributed_bytes: state.unattributed_bytes,
            shared_physical: state.shared_physical,
        }
    }

    pub(super) fn settlement_status(state: ManagedAllocationState) -> AllocationSettlementStatus {
        match state {
            ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated => {
                AllocationSettlementStatus::Released
            }
            ManagedAllocationState::Quarantined | ManagedAllocationState::DeviceLost => {
                AllocationSettlementStatus::Retained(state)
            }
            ManagedAllocationState::Provisional
            | ManagedAllocationState::Live
            | ManagedAllocationState::Queued
            | ManagedAllocationState::Settling => AllocationSettlementStatus::Pending,
        }
    }

    pub(super) fn wait_for_settlement(
        &self,
        timeout: std::time::Duration,
    ) -> AllocationSettlementStatus {
        let deadline = std::time::Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            let status = Self::settlement_status(state.state);
            if status != AllocationSettlementStatus::Pending {
                return status;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return AllocationSettlementStatus::Pending;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next, wait) = self
                .wake
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
            if wait.timed_out() {
                return Self::settlement_status(state.state);
            }
        }
    }

    pub(super) fn wait_until_not_settling(&self) {
        let mut state = self.lock();
        while state.state == ManagedAllocationState::Settling {
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

impl Drop for ChargeCell {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !matches!(
            state.state,
            ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated
        ) {
            // Fail closed. If every manager/queue/token disappeared without a
            // terminal physical outcome, refunding would manufacture capacity
            // that may still be owned. Leaking the accounting token is noisy but
            // truthful and cannot permit reuse of retained bytes.
            if let Some(lease) = state.authority_lease.take() {
                std::mem::forget(lease);
            }
            if let Some(lease) = state.process_lease.take() {
                std::mem::forget(lease);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct AllocationBookState {
    pub(super) completion_unknown: u64,
    pub(super) live: HashMap<AllocationIdentity, Weak<ChargeCell>>,
    pub(super) quarantined: HashMap<AllocationIdentity, Arc<ChargeCell>>,
}

pub(super) struct SettlementBook {
    pub(super) manager: u64,
    pub(super) quota: Arc<ProcessQuota>,
    pub(super) state: Mutex<AllocationBookState>,
}

impl fmt::Debug for SettlementBook {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SettlementBook")
            .field("manager", &self.manager)
            .finish_non_exhaustive()
    }
}

impl SettlementBook {
    pub(super) fn new(manager: u64, quota: Arc<ProcessQuota>) -> Self {
        Self {
            manager,
            quota,
            state: Mutex::new(AllocationBookState::default()),
        }
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, AllocationBookState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(super) fn set_process_limit(
        &self,
        tier: Tier,
        bytes: u64,
        delegated: &HashSet<ProcessAuthorityId>,
    ) -> Result<(), MemoryError> {
        loop {
            let quota_gate = self.quota.lock(tier);
            let mut book = self.lock();
            book.live.retain(|_, charge| charge.strong_count() != 0);
            let mut charges = book
                .live
                .values()
                .filter_map(Weak::upgrade)
                .chain(book.quarantined.values().cloned())
                .collect::<Vec<_>>();
            charges.sort_by_key(|charge| format!("{:?}", charge.snapshot().identity));
            charges.dedup_by_key(|charge| charge.snapshot().identity);
            let mut states = charges
                .iter()
                .map(|charge| charge.lock())
                .collect::<Vec<_>>();

            if let Some(settling) = states
                .iter()
                .position(|state| state.state == ManagedAllocationState::Settling)
            {
                drop(states);
                drop(book);
                drop(quota_gate);
                charges[settling].wait_until_not_settling();
                continue;
            }

            let mut additions = Vec::with_capacity(states.len());
            let mut additional = 0_u64;
            for state in &states {
                let covered_by_delegation = delegated.contains(&state.authority);
                let terminal = matches!(
                    state.state,
                    ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated
                );
                let leased = state.process_lease.as_ref().map_or(0, |lease| lease.bytes);
                let uncovered = if state.tier == tier
                    && state.mode == AllocationChargeMode::AuthorityManaged
                    && !covered_by_delegation
                    && !terminal
                {
                    state.charged_bytes.saturating_sub(leased)
                } else {
                    0
                };
                additional =
                    additional
                        .checked_add(uncovered)
                        .ok_or(MemoryError::InvalidRequest {
                            tier: tier.name(),
                            requested: uncovered,
                            reason: "live authority-managed process coverage overflows its byte counter",
                        })?;
                let covered = leased
                    .checked_add(uncovered)
                    .ok_or(MemoryError::InvalidRequest {
                        tier: tier.name(),
                        requested: uncovered,
                        reason: "the allocation process lease overflows its byte counter",
                    })?;
                let reserved = state.process_reserved_bytes.checked_add(uncovered).ok_or(
                    MemoryError::InvalidRequest {
                        tier: tier.name(),
                        requested: uncovered,
                        reason: "the allocation process reservation overflows its byte counter",
                    },
                )?;
                additions.push((uncovered, covered, reserved));
            }
            let index = tier.index();
            let used = self.quota.used[index].load(Ordering::Acquire);
            let next = used
                .checked_add(additional)
                .ok_or(MemoryError::InvalidRequest {
                    tier: tier.name(),
                    requested: additional,
                    reason: "the process memory reservation overflows its byte counter",
                })?;
            if next > bytes {
                return Err(MemoryError::TierExhausted {
                    tier: tier.name(),
                    requested: 0,
                    used: next,
                    limit: bytes,
                    available: 0,
                    role: MemoryRole::Activation,
                });
            }

            for (state, (addition, covered, reserved)) in states.iter_mut().zip(additions) {
                if addition == 0 {
                    continue;
                }
                if let Some(lease) = state.process_lease.as_mut() {
                    lease.bytes = covered;
                } else {
                    state.process_lease = Some(ProcessQuotaLease {
                        quota: Arc::clone(&self.quota),
                        tier,
                        bytes: addition,
                    });
                }
                state.process_reserved_bytes = reserved;
            }
            self.quota.used[index].store(next, Ordering::Release);
            self.quota.limits[index].store(bytes, Ordering::Release);
            return Ok(());
        }
    }

    pub(super) fn publish(&self, charge: &Arc<ChargeCell>) {
        self.lock()
            .live
            .insert(charge.snapshot().identity, Arc::downgrade(charge));
    }

    pub(super) fn settle(&self, charge: &Arc<ChargeCell>, outcome: &AllocationReleaseOutcome) {
        let identity = charge.snapshot().identity;
        let terminal = match outcome.state() {
            AllocationReleaseState::Released => ManagedAllocationState::Released,
            AllocationReleaseState::DeviceLost => ManagedAllocationState::DeviceLost,
            _ => ManagedAllocationState::Quarantined,
        };
        let retained = charge.settle(outcome, terminal);
        let mut state = self.lock();
        state.live.remove(&identity);
        if outcome
            .residual()
            .is_some_and(|r| r.reason == QuarantineReason::CompletionUnknown)
        {
            state.completion_unknown = state.completion_unknown.saturating_add(1);
        }
        if retained {
            state.quarantined.insert(identity, Arc::clone(charge));
        } else {
            state.quarantined.remove(&identity);
        }
    }

    pub(super) fn retain_unsettled(&self, charge: &Arc<ChargeCell>) {
        if charge.terminal.load(Ordering::Acquire) {
            return;
        }
        let identity = charge.snapshot().identity;
        let mut state = self.lock();
        // Re-check under the book lock. Context termination publishes the
        // terminal atomic before acquiring this lock to remove the entry, so
        // either this declines insertion or termination removes what was
        // inserted first. No book->charge lock inversion is introduced.
        if charge.terminal.load(Ordering::Acquire) {
            return;
        }
        state.live.remove(&identity);
        state.quarantined.insert(identity, Arc::clone(charge));
    }

    pub(super) fn context_terminated(&self, charge: &Arc<ChargeCell>) {
        let identity = charge.snapshot().identity;
        charge.settle_retained(0, 0, ManagedAllocationState::ContextTerminated, true);
        let mut state = self.lock();
        state.live.remove(&identity);
        state.quarantined.remove(&identity);
    }

    pub(super) fn charges_for_context(
        &self,
        context: ProviderContextIdentity,
    ) -> Vec<Arc<ChargeCell>> {
        let mut state = self.lock();
        state.live.retain(|_, charge| charge.strong_count() != 0);
        let mut charges = state
            .live
            .values()
            .filter_map(Weak::upgrade)
            .filter(|charge| charge.snapshot().binding.provider_context() == context)
            .collect::<Vec<_>>();
        charges.extend(
            state
                .quarantined
                .values()
                .filter(|charge| charge.snapshot().binding.provider_context() == context)
                .cloned(),
        );
        let mut seen = HashSet::new();
        charges.retain(|charge| seen.insert(charge.snapshot().identity));
        charges
    }

    // Unregistration holds the process registration gate. Ownership is immutable,
    // so this check needs neither per-charge locks nor a sorted diagnostic snapshot.
    pub(super) fn has_holder(&self, holder: HolderId) -> bool {
        let state = self.lock();
        state
            .quarantined
            .values()
            .any(|charge| charge.holder == holder)
            || state
                .live
                .values()
                .filter_map(Weak::upgrade)
                .any(|charge| charge.holder == holder)
    }

    pub(super) fn snapshots(&self) -> Vec<ManagedAllocationSnapshot> {
        let mut state = self.lock();
        state.live.retain(|_, charge| charge.strong_count() != 0);
        let mut allocations = state
            .live
            .values()
            .filter_map(Weak::upgrade)
            .map(|charge| charge.snapshot())
            .collect::<Vec<_>>();
        allocations.extend(state.quarantined.values().map(|charge| charge.snapshot()));
        allocations.sort_by_key(|allocation| format!("{:?}", allocation.identity));
        allocations.dedup_by_key(|allocation| allocation.identity);
        allocations
    }
}

/// One-shot settlement handle retained through queued and quarantined release.
#[derive(Debug)]
pub struct AllocationSettlementToken {
    pub(super) book: Arc<SettlementBook>,
    pub(super) charge: Arc<ChargeCell>,
}

impl AllocationSettlementToken {
    pub(super) fn new(book: Arc<SettlementBook>, charge: Arc<ChargeCell>) -> Self {
        charge.settlement_tokens.fetch_add(1, Ordering::AcqRel);
        Self { book, charge }
    }

    pub fn identity(&self) -> AllocationIdentity {
        self.charge.snapshot().identity
    }

    pub fn mark_queued(&self) {
        self.charge.mark_queued();
    }

    pub(super) fn settle_verified(&self, outcome: &AllocationReleaseOutcome) {
        self.book.settle(&self.charge, outcome);
    }

    /// Settle from the exact outcome produced by this token's paired request.
    ///
    /// # Safety
    ///
    /// `outcome` must come from the [`PreparedAllocationRelease`] returned with
    /// this token by [`ManagedPreparedRelease::into_parts`]. A fabricated outcome
    /// can falsely refund physical ownership.
    #[doc(hidden)]
    pub unsafe fn settle(&self, outcome: &AllocationReleaseOutcome) {
        self.settle_verified(outcome);
    }
}

impl Clone for AllocationSettlementToken {
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.book), Arc::clone(&self.charge))
    }
}

impl Drop for AllocationSettlementToken {
    fn drop(&mut self) {
        let previous = self.charge.settlement_tokens.fetch_sub(1, Ordering::AcqRel);
        debug_assert_ne!(previous, 0, "settlement token count underflow");
        if previous == 1 {
            let snapshot = self.charge.snapshot();
            if !matches!(
                snapshot.state,
                ManagedAllocationState::Released | ManagedAllocationState::ContextTerminated
            ) {
                self.charge.mark_settlement_abandoned();
                self.book.retain_unsettled(&self.charge);
            }
        }
    }
}
