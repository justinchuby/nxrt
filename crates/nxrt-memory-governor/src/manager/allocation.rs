use super::*;

impl ScopedMemoryBinding {
    pub fn allocate(
        &self,
        request: AllocationRequest,
        publication: AllocationPublication,
    ) -> Result<ManagedAllocation, AllocationTransactionError> {
        self.allocate_with(
            request,
            |context| context.allocate_owning(),
            |_| Ok(publication),
        )
    }

    /// Coordinate reserve → allocate → provider commit/map → publish.
    ///
    /// `allocate` and `commit` run with no manager, registry, or governor lock
    /// held. A normal callback error rolls back through Phase-4 owning release.
    /// A commit panic or retained error quarantines the known owner without
    /// invoking physical release: submitted provider work may still be pending.
    /// Its funding remains until confirmed context termination.
    pub fn allocate_with(
        &self,
        request: AllocationRequest,
        allocate: impl FnOnce(
            &ScopedAllocationContext<'_>,
        ) -> Result<OwningAllocation, AllocationStepError>,
        commit: impl FnOnce(&OwningAllocation) -> Result<AllocationPublication, AllocationStepError>,
    ) -> Result<ManagedAllocation, AllocationTransactionError> {
        let _context_transaction = self.context.begin_transaction()?;
        self.validate_request(&request)?;
        let (process_lease, authority_lease) = self.reserve(&request)?;
        self.allocate_reserved(
            request,
            ReservedCapacity {
                process: process_lease,
                authority: authority_lease,
            },
            allocate,
            commit,
        )
    }

    pub(super) fn allocate_reserved(
        &self,
        request: AllocationRequest,
        reserved: ReservedCapacity,
        allocate: impl FnOnce(
            &ScopedAllocationContext<'_>,
        ) -> Result<OwningAllocation, AllocationStepError>,
        commit: impl FnOnce(&OwningAllocation) -> Result<AllocationPublication, AllocationStepError>,
    ) -> Result<ManagedAllocation, AllocationTransactionError> {
        let ReservedCapacity {
            process: process_lease,
            authority: authority_lease,
        } = reserved;
        let context = ScopedAllocationContext {
            binding: &self.binding,
            bytes: request.allocation_bytes,
            align: request.alignment,
        };
        let allocation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| allocate(&context)))
            .unwrap_or_else(|_| Err(AllocationStepError::retained("allocation callback panicked before publishing ownership; physical release is unproven")));
        let owner = match allocation {
            Ok(owner) => owner,
            Err(error) => {
                if error.retain_reservations {
                    // A retained failure may precede allocation identity
                    // publication; provisional funding alone cannot keep the
                    // allocating mechanism/context alive.
                    std::mem::forget(self.binding.clone());
                    if let Some(lease) = authority_lease {
                        std::mem::forget(lease);
                    }
                    if let Some(lease) = process_lease {
                        std::mem::forget(lease);
                    }
                    return Err(AllocationTransactionError::UnidentifiedOwnershipRetained {
                        stage: "allocate",
                        reason: error.reason,
                    });
                }
                return Err(match error.memory_cause {
                    Some(source) => AllocationTransactionError::AllocationMemory { source },
                    None => AllocationTransactionError::Step {
                        stage: "allocate",
                        reason: error.reason,
                    },
                });
            }
        };
        if owner.identity().binding() != self.binding.identity() {
            return Err(self.rollback_after_failure(
                request,
                owner,
                process_lease,
                authority_lease,
                "allocate",
                AllocationStepError::new(
                    "the allocation callback returned ownership issued by another scoped binding",
                ),
            ));
        }
        if owner.len() != request.allocation_bytes || owner.alignment() != request.alignment {
            let reason = AllocationStepError::new(
                "the allocation callback returned an owner with a different size or alignment",
            );
            return Err(self.rollback_after_failure(
                request,
                owner,
                process_lease,
                authority_lease,
                "allocate",
                reason,
            ));
        }
        let committed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| commit(&owner)))
            .unwrap_or_else(|_| Err(AllocationStepError::retained(
                "commit callback panicked; completion of provider work is unproven; retain backing and funding until confirmed context termination",
            )));
        let publication = match committed {
            Ok(publication) => publication,
            Err(error) => {
                return Err(self.rollback_after_failure(
                    request,
                    owner,
                    process_lease,
                    authority_lease,
                    "commit",
                    error,
                ));
            }
        };
        if let Err(error) = self.validate_publication(&request, &publication) {
            return Err(self.rollback_after_failure(
                request,
                owner,
                process_lease,
                authority_lease,
                "publish",
                AllocationStepError::new(error.to_string()),
            ));
        }
        let mut request = request;
        let mut process_lease = process_lease;
        let mut authority_lease = authority_lease;
        if let Some(lease) = process_lease.as_mut() {
            lease.shrink(
                request
                    .process_reserve_bytes
                    .saturating_sub(publication.process_reserved_bytes),
            );
        }
        if let Some(lease) = authority_lease.as_mut() {
            lease.shrink(
                request
                    .authority_reserve_bytes
                    .saturating_sub(publication.charged_bytes),
            );
        }
        request.process_reserve_bytes = publication.process_reserved_bytes;
        request.authority_reserve_bytes = publication.charged_bytes;

        // Close the unlimited -> finite race between final validation and
        // publication. A transition either sees this allocation in the book or
        // completes first and makes the second validation enforce finite parent
        // coverage; it can never miss an unleased authority-managed charge.
        let quota_gate = self.manager.book.quota.lock(request.tier);
        if let Err(error) = self.validate_publication(&request, &publication) {
            drop(quota_gate);
            return Err(self.rollback_after_failure(
                request,
                owner,
                process_lease,
                authority_lease,
                "publish",
                AllocationStepError::new(error.to_string()),
            ));
        }
        let shared_physical = publication
            .shared_physical
            .unwrap_or(SharedPhysicalIdentity {
                manager: self.manager.id,
                authority: self.authority.id,
                serial: self.manager.next()?,
            });
        let charge = Arc::new(ChargeCell::new(
            request.holder.record.id,
            request.role,
            ChargeState {
                identity: owner.identity(),
                authority: self.authority.id,
                authority_label: Arc::clone(&self.authority.label),
                memory_authority: self.authority.memory_authority,
                holder_label: Arc::clone(&request.holder.record.label),
                tier: request.tier,
                mode: request.charge_mode,
                state: ManagedAllocationState::Live,
                process_lease,
                authority_lease,
                charged_bytes: publication.charged_bytes,
                process_reserved_bytes: publication.process_reserved_bytes,
                physical_bytes: publication.physical_bytes,
                mapped_bytes: publication.mapped_bytes,
                unattributed_bytes: publication.unattributed_bytes,
                shared_physical,
            },
        ));
        self.manager.book.publish(&charge);
        drop(quota_gate);
        let settlement = AllocationSettlementToken::new(Arc::clone(&self.manager.book), charge);
        Ok(ManagedAllocation {
            owner: Some(owner),
            settlement,
        })
    }

    pub(super) fn validate_request(
        &self,
        request: &AllocationRequest,
    ) -> Result<(), AllocationTransactionError> {
        // A physical allocation must always match the bound device,
        // even when its governor also manages capacity on another tier.
        let expected = self.authority.registered.device().tier;
        if request.tier != expected {
            return Err(AllocationTransactionError::TierMismatch {
                expected,
                actual: request.tier,
            });
        }
        validate_capacity_request(&self.manager, &self.authority, request)
    }

    pub(super) fn validate_publication(
        &self,
        request: &AllocationRequest,
        publication: &AllocationPublication,
    ) -> Result<(), AllocationTransactionError> {
        if publication.charged_bytes > request.authority_reserve_bytes {
            return Err(AllocationTransactionError::InvalidPublication(
                "published authority charge exceeds the reserved maximum",
            ));
        }
        if publication.process_reserved_bytes > request.process_reserve_bytes {
            return Err(AllocationTransactionError::InvalidPublication(
                "published process charge exceeds the reserved maximum",
            ));
        }
        let delegated = self
            .authority
            .process_delegations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&request.tier);
        if self.manager.book.quota.limit(request.tier) != u64::MAX
            && !delegated
            && publication.process_reserved_bytes < publication.charged_bytes
        {
            return Err(AllocationTransactionError::InsufficientProcessPublication {
                authority: self.authority.id,
                tier: request.tier,
                charged: publication.charged_bytes,
                process_reserved: publication.process_reserved_bytes,
            });
        }
        if request.charge_mode == AllocationChargeMode::Compatibility
            && publication.charged_bytes != 0
        {
            return Err(AllocationTransactionError::InvalidPublication(
                "compatibility transactions must publish zero authority charge",
            ));
        }
        if let Some(shared) = publication.shared_physical
            && (shared.manager != self.manager.id || shared.authority != self.authority.id)
        {
            return Err(AllocationTransactionError::InvalidPublication(
                "shared physical identity belongs to another manager or authority",
            ));
        }
        Ok(())
    }

    pub(super) fn reserve(
        &self,
        request: &AllocationRequest,
    ) -> Result<(Option<ProcessQuotaLease>, Option<MemoryLease>), AllocationTransactionError> {
        reserve_capacity(&self.manager, &self.authority, request)
    }

    pub(super) fn rollback_after_failure(
        &self,
        request: AllocationRequest,
        owner: OwningAllocation,
        process_lease: Option<ProcessQuotaLease>,
        authority_lease: Option<MemoryLease>,
        stage: &'static str,
        failure: AllocationStepError,
    ) -> AllocationTransactionError {
        let shared_physical = SharedPhysicalIdentity {
            manager: self.manager.id,
            authority: self.authority.id,
            serial: self.manager.next().unwrap_or(u64::MAX),
        };
        let charge = Arc::new(ChargeCell::new(
            request.holder.record.id,
            request.role,
            ChargeState {
                identity: owner.identity(),
                authority: self.authority.id,
                authority_label: Arc::clone(&self.authority.label),
                memory_authority: self.authority.memory_authority,
                holder_label: Arc::clone(&request.holder.record.label),
                tier: request.tier,
                mode: request.charge_mode,
                state: ManagedAllocationState::Provisional,
                process_lease,
                authority_lease,
                charged_bytes: request.authority_reserve_bytes,
                process_reserved_bytes: request.process_reserve_bytes,
                // Virtual span length is not proof of committed physical residency.
                // The failure callback supplied no publication facts, so remain
                // unknown rather than equating address space with physical bytes.
                physical_bytes: None,
                mapped_bytes: None,
                unattributed_bytes: if request.charge_mode == AllocationChargeMode::Compatibility {
                    owner.len() as u64
                } else {
                    0
                },
                shared_physical,
            },
        ));
        let managed = ManagedAllocation {
            owner: Some(owner),
            settlement: AllocationSettlementToken::new(Arc::clone(&self.manager.book), charge),
        };
        let reason = failure.reason;
        let release = if failure.retain_reservations {
            managed
                .prepare_release()
                .map(|prepared| prepared.quarantine(QuarantineReason::CompletionUnknown))
        } else {
            managed.release_now()
        };
        match release {
            Ok(outcome) if outcome.is_complete() => {
                AllocationTransactionError::Step { stage, reason }
            }
            Ok(outcome) => AllocationTransactionError::RollbackQuarantined {
                stage,
                reason,
                outcome,
            },
            Err(error) => AllocationTransactionError::RollbackPreparation {
                stage,
                reason,
                rollback: Arc::from(error.to_string()),
            },
        }
    }
}
