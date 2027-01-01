use super::*;

impl ScopedMemoryBinding {
    /// Allocate one eager Host workspace owner with equal allocation/charge
    /// axes. Preferred bytes are best effort; only the minimum may drive normal
    /// pressure. This contract does not apply to virtual or shared residency.
    pub fn allocate_host_workspace(
        &self,
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
    ) -> Result<ManagedAllocation, AllocationTransactionError> {
        self.allocate_host_workspace_inner(capacity, alignment, role, holder, false)?
            .ok_or_else(|| AllocationTransactionError::Step {
                stage: "required Host workspace admission",
                reason: Arc::from("mandatory allocation returned no owner; required admission must reserve the minimum or report its refusal"),
            })
    }

    /// Try a complete optional Host owner without pressure or reclaiming any
    /// existing owner. Both old and candidate allocations must remain funded.
    /// `None` means capacity or known backing refusal; context and ownership
    /// errors remain errors. A governor without range admission declines.
    pub fn try_allocate_host_workspace(
        &self,
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
    ) -> Result<Option<ManagedAllocation>, AllocationTransactionError> {
        self.allocate_host_workspace_inner(capacity, alignment, role, holder, true)
    }

    pub(super) fn allocate_host_workspace_inner(
        &self,
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
        optional: bool,
    ) -> Result<Option<ManagedAllocation>, AllocationTransactionError> {
        let invalid = |reason: &str| AllocationTransactionError::Step {
            stage: "workspace range validation",
            reason: Arc::from(format!(
                "Host workspace {capacity:?}, alignment {alignment}, role {role:?}, binding device {:?}: {reason}; use nonempty addressable bounds, power-of-two alignment and a Host Workspace binding",
                self.authority.registered.device()
            )),
        };
        let minimum = usize::try_from(capacity.minimum()).ok();
        let preferred = usize::try_from(capacity.preferred()).ok();
        let (Some(minimum), Some(preferred)) = (minimum, preferred) else {
            return Err(invalid("capacity bounds exceed usize"));
        };
        if capacity.is_empty()
            || self.authority.registered.device() != DeviceKey::HOST
            || !matches!(role, MemoryRole::Workspace { .. })
            || std::alloc::Layout::from_size_align(preferred, alignment).is_err()
        {
            return Err(invalid("invalid capacity, alignment, role or device"));
        }
        let _context_transaction = self.context.begin_transaction()?;
        let delegated = self
            .authority
            .process_delegations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&Tier::Host);
        let request_for = |bytes: usize| match self.authority.governor.as_ref() {
            Some(_) => AllocationRequest::managed(
                bytes,
                alignment,
                Tier::Host,
                role,
                holder.clone(),
                bytes as u64,
            )
            .with_process_reservation(if delegated { 0 } else { bytes as u64 }),
            None => {
                AllocationRequest::compatibility(bytes, alignment, Tier::Host, role, holder.clone())
            }
        };
        let minimum_request = request_for(minimum);
        self.validate_request(&minimum_request)?;
        let negotiated = if !optional && capacity.minimum() == capacity.preferred() {
            None
        } else if let Some(governor) = self.authority.governor.as_ref() {
            self.try_workspace_range(&minimum_request, capacity, delegated, governor.as_ref())?
        } else {
            Some((
                preferred,
                ReservedCapacity {
                    process: None,
                    authority: None,
                },
            ))
        };
        let (request, reserved) = match negotiated {
            Some((bytes, reserved)) => (request_for(bytes), reserved),
            None if optional => return Ok(None),
            None => {
                // All provisional preferred reservations have already dropped.
                // Reuse the existing minimum-only bounded pressure policy.
                let (process, authority) = self.reserve(&minimum_request)?;
                (minimum_request, ReservedCapacity { process, authority })
            }
        };
        self.validate_request(&request)?;
        let bytes = request.allocation_bytes as u64;
        let mut publication = match request.charge_mode {
            AllocationChargeMode::Managed => AllocationPublication::exclusive(bytes, bytes, bytes),
            AllocationChargeMode::Compatibility => {
                AllocationPublication::compatibility(bytes, bytes)
            }
            AllocationChargeMode::AuthorityManaged => {
                unreachable!("workspace range uses eager managed or explicit ungoverned ownership")
            }
        };
        publication.process_reserved_bytes = request.process_reserve_bytes;
        match self.allocate_reserved(
            request,
            reserved,
            |context| context.allocate_owning(),
            |_| Ok(publication),
        ) {
            Ok(owner) => Ok(Some(owner)),
            Err(AllocationTransactionError::AllocationMemory { source })
                if optional && matches!(source, MemoryError::BackingAllocationRefused { .. }) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn try_workspace_range(
        &self,
        minimum: &AllocationRequest,
        capacity: CapacityRange,
        delegated: bool,
        governor: &(dyn MemoryAuthority + Send + Sync),
    ) -> Result<Option<(usize, ReservedCapacity)>, AllocationTransactionError> {
        let mut process = if delegated {
            None
        } else {
            match self
                .manager
                .book
                .quota
                .reserve_range(Tier::Host, capacity, minimum.role)
            {
                Ok(lease) => Some(lease),
                Err(error) if is_capacity_error(&error) => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        };
        let upper = process
            .as_ref()
            .map_or(capacity.preferred(), |lease| lease.bytes);
        let bounded =
            CapacityRange::new(capacity.minimum(), upper).expect("process grant covers minimum");
        let authority = match governor.try_reserve_range(
            Tier::Host,
            bounded,
            minimum.role,
            minimum.holder.id(),
        ) {
            Ok(Some(lease)) => lease,
            Ok(None) => return Ok(None),
            Err(error) if is_capacity_error(&error) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let bytes = authority.bytes();
        if bytes < capacity.minimum()
            || bytes > upper
            || authority.tier() != Tier::Host
            || authority.role() != minimum.role
            || authority.holder() != minimum.holder.id()
            || authority.authority_id() != Some(governor.authority_id(Tier::Host))
        {
            return Err(AllocationTransactionError::Step {
                stage: "workspace range admission",
                reason: Arc::from(format!(
                    "governor returned {bytes} bytes on {:?} for {:?}, holder {:?}, authority {:?}; expected {bounded:?} bytes on Host for {:?}, holder {:?}, authority {:?}; fix the governor's non-reclaiming range admission",
                    authority.tier(),
                    authority.role(),
                    authority.holder(),
                    authority.authority_id(),
                    minimum.role,
                    minimum.holder.id(),
                    governor.authority_id(Tier::Host)
                )),
            });
        }
        if let Some(lease) = process.as_mut() {
            lease.shrink(lease.bytes - bytes);
        }
        Ok(Some((
            bytes as usize,
            ReservedCapacity {
                process,
                authority: Some(authority),
            },
        )))
    }
}
