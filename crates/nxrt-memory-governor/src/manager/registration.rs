use super::*;

impl AllocationRegistry {
    pub fn register_provider_context(
        &self,
        device: DeviceKey,
        label: impl Into<Arc<str>>,
        resource: Arc<dyn BindingResource>,
    ) -> Result<RegisteredMemoryContext, BindingError> {
        let label = label.into();
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let registered = self
            .inner
            .registry
            .register_provider_context(device, resource)?;
        let record = Arc::new(ContextRecord {
            registered,
            label,
            activity: ContextActivity::default(),
        });
        self.inner
            .lock_state()
            .contexts
            .insert(registered.identity(), Arc::clone(&record));
        Ok(RegisteredMemoryContext {
            manager: self.inner.id,
            record,
        })
    }

    /// Register or recover the canonical manager authority for `governor`.
    ///
    /// Re-registering the same [`crate::MemoryAuthorityId`] returns the existing
    /// authority identity. This is how multiple sessions and UMA/shared aliases
    /// reuse one grantable capacity rather than creating independent books.
    pub fn register_authority(
        &self,
        device: DeviceKey,
        label: impl Into<Arc<str>>,
        resource: Arc<dyn BindingResource>,
        governor: Arc<dyn MemoryAuthority + Send + Sync>,
    ) -> Result<RegisteredMemoryAuthority, AllocationTransactionError> {
        let label = label.into();
        // Third-party callbacks run before the non-reentrant registration gate.
        let memory_authority = governor.authority_id(device.tier);
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if memory_authority.device() != device {
            return Err(AllocationTransactionError::AuthorityDeviceMismatch {
                expected: device,
                actual: memory_authority.device(),
            });
        }
        let (canonical, existing_view) = {
            let state = self.inner.lock_state();
            let canonical = state.governed_authorities.get(&memory_authority).cloned();
            let existing_view = canonical.as_ref().and_then(|canonical| {
                state
                    .authority_views
                    .values()
                    .find(|record| {
                        record.id == canonical.id && record.registered.device() == device
                    })
                    .cloned()
            });
            (canonical, existing_view)
        };
        if let Some(record) = existing_view {
            return Ok(RegisteredMemoryAuthority {
                manager: self.inner.id,
                record,
            });
        }
        let pin = Arc::new(AuthorityPin {
            label: Arc::clone(&label),
            _resource: resource,
            _governor: Some(Arc::clone(&governor)),
        });
        let registered = self
            .inner
            .registry
            .register_authority(device, pin)
            .map_err(AllocationTransactionError::Binding)?;
        let id = match canonical.as_ref() {
            Some(canonical) => canonical.id,
            None => ProcessAuthorityId {
                manager: self.inner.id,
                serial: self.inner.next()?,
            },
        };
        let record = Arc::new(AuthorityRecord {
            id,
            registered,
            label,
            governor: Some(governor),
            memory_authority: Some(memory_authority),
            process_delegations: canonical.as_ref().map_or_else(
                || Arc::new(Mutex::new(HashMap::new())),
                |canonical| Arc::clone(&canonical.process_delegations),
            ),
        });
        let mut state = self.inner.lock_state();
        state
            .governed_authorities
            .insert(memory_authority, Arc::clone(&record));
        state.authorities.insert(id, Arc::clone(&record));
        state
            .authority_views
            .insert(registered.identity(), Arc::clone(&record));
        Ok(RegisteredMemoryAuthority {
            manager: self.inner.id,
            record,
        })
    }

    /// Register an allocator path whose bytes are not charged by a governor.
    pub fn register_compatibility_authority(
        &self,
        device: DeviceKey,
        label: impl Into<Arc<str>>,
        resource: Arc<dyn BindingResource>,
    ) -> Result<RegisteredMemoryAuthority, AllocationTransactionError> {
        let label = label.into();
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let registered = self
            .inner
            .registry
            .register_authority(
                device,
                Arc::new(AuthorityPin {
                    label: Arc::clone(&label),
                    _resource: resource,
                    _governor: None,
                }),
            )
            .map_err(AllocationTransactionError::Binding)?;
        let id = ProcessAuthorityId {
            manager: self.inner.id,
            serial: self.inner.next()?,
        };
        let record = Arc::new(AuthorityRecord {
            id,
            registered,
            label,
            governor: None,
            memory_authority: None,
            process_delegations: Arc::new(Mutex::new(HashMap::new())),
        });
        let mut state = self.inner.lock_state();
        state.authorities.insert(id, Arc::clone(&record));
        state
            .authority_views
            .insert(registered.identity(), Arc::clone(&record));
        Ok(RegisteredMemoryAuthority {
            manager: self.inner.id,
            record,
        })
    }

    /// Register another device view of one canonical physical authority.
    ///
    /// UMA and shared-memory mechanisms can therefore use device-specific
    /// registry identities while all views retain one process authority and one
    /// governor. No independently grantable capacity is created.
    pub fn register_authority_alias(
        &self,
        canonical: &RegisteredMemoryAuthority,
        device: DeviceKey,
        label: impl Into<Arc<str>>,
        resource: Arc<dyn BindingResource>,
    ) -> Result<RegisteredMemoryAuthority, AllocationTransactionError> {
        self.ensure_manager(canonical.manager, "authority")?;
        let label = label.into();
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pin = Arc::new(AuthorityPin {
            label: Arc::clone(&label),
            _resource: resource,
            _governor: canonical.record.governor.clone(),
        });
        let registered = self
            .inner
            .registry
            .register_authority(device, pin)
            .map_err(AllocationTransactionError::Binding)?;
        let record = Arc::new(AuthorityRecord {
            id: canonical.record.id,
            registered,
            label,
            governor: canonical.record.governor.clone(),
            memory_authority: canonical.record.memory_authority,
            process_delegations: Arc::clone(&canonical.record.process_delegations),
        });
        self.inner
            .lock_state()
            .authority_views
            .insert(registered.identity(), Arc::clone(&record));
        Ok(RegisteredMemoryAuthority {
            manager: self.inner.id,
            record,
        })
    }

    pub fn register_holder(
        &self,
        authority: &RegisteredMemoryAuthority,
        label: impl Into<Arc<str>>,
        responder: Option<Arc<dyn PressureResponder>>,
    ) -> Result<RegisteredMemoryHolder, AllocationTransactionError> {
        self.ensure_manager(authority.manager, "authority")?;
        let raw = self.inner.next()?;
        let holder = HolderId::new(raw);
        let registry = if responder.is_some() {
            authority
                .pressure_registry()
                .map_err(AllocationTransactionError::Memory)?
        } else {
            None
        };
        let registration = match (&responder, registry) {
            (Some(responder), Some(registry)) => Some(
                registry
                    .register(responder)
                    .map_err(AllocationTransactionError::Memory)?,
            ),
            _ => None,
        };
        let fallback = if registration.is_none() {
            responder.as_ref().map(Arc::downgrade)
        } else {
            None
        };
        let record = Arc::new(HolderRecord {
            id: holder,
            authority: authority.record.id,
            label: label.into(),
            responder: fallback,
            _pressure_registration: registration,
        });
        self.inner
            .lock_state()
            .holders
            .insert(holder, Arc::clone(&record));
        Ok(RegisteredMemoryHolder {
            manager: self.inner.id,
            record,
        })
    }

    /// Register a weak provider/context listener for device loss.
    pub fn register_device_loss_listener(
        &self,
        device: DeviceKey,
        listener: &Arc<dyn DeviceLossListener>,
    ) -> Result<u64, AllocationTransactionError> {
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (generation, lost) = {
            let mut state = self.inner.lock_state();
            state
                .device_loss_listeners
                .entry(device)
                .or_default()
                .push(Arc::downgrade(listener));
            (
                state
                    .device_loss_generation
                    .get(&device)
                    .copied()
                    .unwrap_or(0),
                state.lost_devices.contains(&device),
            )
        };
        drop(_registration);
        if lost {
            listener.mark_device_lost("device was already lost before listener registration");
        }
        Ok(generation)
    }

    /// Validate the generation captured before a provider registration began.
    pub fn finish_device_registration(
        &self,
        device: DeviceKey,
        generation: u64,
    ) -> Result<(), AllocationTransactionError> {
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let state = self.inner.lock_state();
        let current = state
            .device_loss_generation
            .get(&device)
            .copied()
            .unwrap_or(0);
        if state.lost_devices.contains(&device) || current != generation {
            return Err(AllocationTransactionError::DeviceRegistrationLost {
                device,
                expected_generation: generation,
                actual_generation: current,
            });
        }
        Ok(())
    }

    /// Delegate a fixed slice of process quota to one local authority.
    ///
    /// Delegation is one-time per tier and consumes process capacity for the
    /// authority's lifetime. Transactions using that authority then set their
    /// per-allocation process reservation to zero: the local governor arbitrates
    /// within this already-exclusive slice, so no byte can be granted twice.
    pub fn delegate_authority_capacity(
        &self,
        authority: &RegisteredMemoryAuthority,
        tier: Tier,
        bytes: u64,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(authority.manager, "authority")?;
        let governor = authority.record.governor.as_ref().ok_or(
            AllocationTransactionError::MissingGovernor(authority.record.id),
        )?;
        let local_capacity = governor
            .used(tier)
            .checked_add(governor.available(tier))
            .ok_or(MemoryError::InvalidRequest {
                tier: tier.name(),
                requested: bytes,
                reason: "the authority capacity overflows its byte counter",
            })?;
        if local_capacity > bytes {
            return Err(AllocationTransactionError::DelegationTooSmall {
                authority: authority.record.id,
                tier,
                delegated: bytes,
                local_capacity,
            });
        }
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        {
            let delegations = authority
                .record
                .process_delegations
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if delegations.contains_key(&tier) {
                return Err(AllocationTransactionError::DelegationAlreadyExists {
                    authority: authority.record.id,
                    tier,
                });
            }
        }
        // Process quota is reserved after all validation and before publication.
        // No governor or holder callback runs under a manager state lock.
        let lease = self
            .inner
            .book
            .quota
            .reserve(tier, bytes, MemoryRole::Activation)?;
        authority
            .record
            .process_delegations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(tier, lease);
        Ok(())
    }

    pub fn register_allocator(
        &self,
        context: &RegisteredMemoryContext,
        authority: &RegisteredMemoryAuthority,
        label: impl Into<Arc<str>>,
        allocator: Arc<dyn DeviceAllocator>,
    ) -> Result<RegisteredMemoryMechanism, AllocationTransactionError> {
        self.ensure_manager(context.manager, "provider context")?;
        self.ensure_manager(authority.manager, "authority")?;
        let label = label.into();
        // Sample the third-party callback before entering the manager gate.
        let allocator_device = allocator.device();
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        context.record.ensure_active()?;
        let registered = self
            .inner
            .registry
            .register_allocator_with_device(
                context.record.registered,
                authority.record.registered,
                allocator,
                allocator_device,
            )
            .map_err(AllocationTransactionError::Binding)?;
        let record = Arc::new(MechanismRecord {
            registered,
            context: Arc::clone(&context.record),
            authority: Arc::clone(&authority.record),
            label,
        });
        Ok(RegisteredMemoryMechanism {
            manager: self.inner.id,
            record,
        })
    }
}
