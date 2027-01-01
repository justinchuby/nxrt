use super::*;

impl AllocationRegistry {
    pub fn retire(
        &self,
        mechanism: &RegisteredMemoryMechanism,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(mechanism.manager, "mechanism")?;
        self.inner
            .registry
            .retire(mechanism.record.registered)
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn remove_mechanism(
        &self,
        mechanism: &RegisteredMemoryMechanism,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(mechanism.manager, "mechanism")?;
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.inner
            .registry
            .remove(mechanism.record.registered)
            .map_err(AllocationTransactionError::Binding)?;
        Ok(())
    }

    pub fn unregister_holder(
        &self,
        holder: &RegisteredMemoryHolder,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(holder.manager, "holder")?;
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.inner.book.has_holder(holder.record.id)
            || self
                .inner
                .lock_state()
                .external_capacities
                .values()
                .any(|reservation| reservation.holder == holder.record.id)
        {
            return Err(AllocationTransactionError::HolderInUse(holder.record.id));
        }
        self.inner.lock_state().holders.remove(&holder.record.id);
        Ok(())
    }

    pub fn remove_provider_context(
        &self,
        context: &RegisteredMemoryContext,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(context.manager, "provider context")?;
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        context.record.mark_retiring();
        drop(_registration);
        context.record.wait_quiescent();
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.inner
            .registry
            .remove_provider_context(context.record.registered)
            .map_err(AllocationTransactionError::Binding)?;
        self.inner
            .lock_state()
            .contexts
            .remove(&context.record.registered.identity());
        Ok(())
    }

    /// Stop accepting new provider-context operations without waiting.
    pub fn retire_context(
        &self,
        context: &RegisteredMemoryContext,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(context.manager, "provider context")?;
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        context.record.mark_retiring();
        Ok(())
    }

    pub fn remove_authority(
        &self,
        authority: &RegisteredMemoryAuthority,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(authority.manager, "authority")?;
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self
            .inner
            .lock_state()
            .external_capacities
            .values()
            .any(|reservation| reservation.authority == authority.identity())
        {
            return Err(AllocationTransactionError::Binding(
                BindingError::AuthorityInUse(authority.binding_identity()),
            ));
        }
        self.inner
            .registry
            .remove_authority(authority.record.registered)
            .map_err(AllocationTransactionError::Binding)?;
        let removed = {
            let mut state = self.inner.lock_state();
            let removed = state
                .authority_views
                .remove(&authority.record.registered.identity());
            let remaining_view = state
                .authority_views
                .values()
                .find(|record| record.id == authority.record.id)
                .cloned();
            if let Some(remaining) = remaining_view {
                state
                    .authorities
                    .insert(authority.record.id, Arc::clone(&remaining));
                if let Some(memory_authority) = authority.record.memory_authority {
                    state
                        .governed_authorities
                        .insert(memory_authority, remaining);
                }
            } else {
                state.authorities.remove(&authority.record.id);
                if let Some(memory_authority) = authority.record.memory_authority {
                    state.governed_authorities.remove(&memory_authority);
                }
            }
            removed
        };
        drop(removed);
        Ok(())
    }

    /// Route device loss through the Phase-3 registry lifecycle.
    ///
    /// This changes no accounting. Charges remain live until a structured
    /// release outcome or confirmed context termination proves what disappeared.
    pub fn invalidate_device(
        &self,
        device: DeviceKey,
        reason: impl Into<Arc<str>>,
    ) -> Result<(), AllocationTransactionError> {
        let reason = reason.into();
        let registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (contexts, listeners) = {
            let mut state = self.inner.lock_state();
            let generation = state
                .device_loss_generation
                .get(&device)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(AllocationTransactionError::IdentityExhausted)?;
            state.device_loss_generation.insert(device, generation);
            state.lost_devices.insert(device);
            let contexts = state
                .contexts
                .values()
                .filter(|context| context.registered.device() == device)
                .cloned()
                .collect::<Vec<_>>();
            let listeners = state.device_loss_listeners.entry(device).or_default();
            listeners.retain(|listener| listener.strong_count() != 0);
            let listeners = listeners
                .iter()
                .filter_map(Weak::upgrade)
                .collect::<Vec<_>>();
            (contexts, listeners)
        };
        for context in contexts {
            context.mark_lost();
        }
        drop(registration);
        for listener in listeners {
            listener.mark_device_lost(&reason);
        }
        self.inner
            .registry
            .invalidate_device(device, reason)
            .map_err(AllocationTransactionError::Binding)
    }

    /// Confirm context termination and discharge charges only after the registry
    /// verifies every mechanism operation is quiescent.
    pub fn confirm_context_terminated(
        &self,
        context: &RegisteredMemoryContext,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(context.manager, "provider context")?;
        if !context.record.prepare_confirmation()? {
            return Ok(());
        }
        // Waiting is on the context-local transaction counter only, with no
        // manager/registry/governor lock held.
        context.record.wait_quiescent();
        if let Err(error) = self
            .inner
            .registry
            .confirm_context_terminated(context.record.registered)
        {
            return Err(AllocationTransactionError::Binding(error));
        }
        context.record.mark_terminated();
        let charges = self
            .inner
            .book
            .charges_for_context(context.record.registered.identity());
        for charge in charges {
            self.inner.book.context_terminated(&charge);
        }
        Ok(())
    }
}
