use super::*;

impl CudaRuntime {
    pub(super) fn validation_slot<'a>(
        &self,
        registration: &'a DeviceValidationRegistration,
    ) -> Result<&'a DeviceValidationSlot> {
        let key = registration
            .state::<CudaValidationRegistration>()
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep: validation owner {} was registered by a different provider",
                    registration.owner().get()
                ))
            })?;
        if key.runtime_id != self.validation_runtime_id {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation owner {} belongs to another CUDA runtime",
                registration.owner().get()
            )));
        }
        if key.retired {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation owner {} is already retired",
                registration.owner().get()
            )));
        }
        // SAFETY: the runtime owns every registered slot until consuming
        // `unregister_device_validation_owner` removes it. A live registration
        // cannot be used after that consuming call.
        let slot = unsafe { &*(key.slot as *const DeviceValidationSlot) };
        if slot.owner != registration.owner() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation registration owner {} does not match slot owner {}",
                registration.owner().get(),
                slot.owner.get()
            )));
        }
        Ok(slot)
    }

    pub(super) fn take_validation_generation(&self) -> Result<u64> {
        take_validation_generation(&self.next_validation_generation)
    }

    /// Allocate one stable owner slot during setup. The registry lock is only a
    /// storage/lifetime mechanism; warmed validation never touches it.
    pub(crate) fn register_device_validation_owner(&self) -> Result<DeviceValidationRegistration> {
        let owner = DeviceValidationOwner::new();
        let mut slot = Box::new(DeviceValidationSlot::new(owner));
        let slot_ptr = (&mut *slot) as *mut DeviceValidationSlot;
        self.validation_registry_lock_acquisitions
            .fetch_add(1, Ordering::Relaxed);
        self.validation_owners
            .lock()
            .map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep: device validation setup registry lock is poisoned".into(),
                )
            })?
            .push(slot);
        self.registered_validation_owners
            .fetch_add(1, Ordering::Relaxed);
        Ok(DeviceValidationRegistration::new(
            owner,
            CudaValidationRegistration {
                runtime_id: self.validation_runtime_id,
                slot: slot_ptr as usize,
                retired: false,
            },
        ))
    }

    /// Retire one setup slot. A pending generation is first consumed through the
    /// same state machine, so concurrent legitimate consumption converges on the
    /// sticky result instead of leaking the slot.
    pub(crate) fn unregister_device_validation_owner(
        &self,
        registration: &mut DeviceValidationRegistration,
    ) -> Result<()> {
        let slot = self.validation_slot(registration)?;
        loop {
            let current = slot.state.load(Ordering::Acquire);
            match validation_slot_phase(current) {
                ValidationSlotPhase::Pending => {
                    let token = DeviceValidationToken::new(
                        registration.owner(),
                        validation_generation(current),
                    );
                    self.consume_device_validation(registration, token)?;
                }
                ValidationSlotPhase::Idle | ValidationSlotPhase::Complete => {
                    let retired = validation_slot_word(
                        ValidationSlotPhase::Retired,
                        validation_generation(current),
                    );
                    if slot
                        .state
                        .compare_exchange(current, retired, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        break;
                    }
                }
                ValidationSlotPhase::Retired => {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep: validation owner {} is already retired",
                        registration.owner().get()
                    )));
                }
            }
        }

        let slot_ptr = slot as *const DeviceValidationSlot as usize;
        self.validation_registry_lock_acquisitions
            .fetch_add(1, Ordering::Relaxed);
        let mut owners = self.validation_owners.lock().map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep: device validation setup registry lock is poisoned".into(),
            )
        })?;
        let index = owners
            .iter()
            .position(|candidate| {
                (&**candidate as *const DeviceValidationSlot as usize) == slot_ptr
            })
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep: validation owner {} slot is absent from the setup registry",
                    registration.owner().get()
                ))
            })?;
        registration
            .state_mut::<CudaValidationRegistration>()
            .expect("CUDA registration type was checked before retirement")
            .retired = true;
        owners.swap_remove(index);
        self.registered_validation_owners
            .fetch_sub(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether no device-validation generation is open on this runtime, i.e.
    /// no caller currently owns the latch.
    /// Reserve a generation and clear its device latch before recipient
    /// attachment. `Idle -> Resetting` excludes both another begin and the
    /// isolated-test reset in one CAS protocol.
    pub(crate) fn begin_device_validation(
        &self,
        registration: &DeviceValidationRegistration,
    ) -> Result<DeviceValidationToken> {
        let slot = self.validation_slot(registration)?;
        let generation = self.take_validation_generation()?;
        let resetting = validation_word(ValidationPhase::Resetting, generation);
        if let Err(current) = self.validation_state.compare_exchange(
            validation_word(ValidationPhase::Idle, 0),
            resetting,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: previous deferred device validation is still {:?} at generation {}; \
                 consume its bound output or finish its request boundary before submitting \
                 owner={}",
                validation_phase(current),
                validation_generation(current),
                registration.owner().get()
            )));
        }
        if let Err(error) = self.reset_capture_error() {
            self.validation_state
                .store(validation_word(ValidationPhase::Idle, 0), Ordering::Release);
            return Err(error);
        }

        let pending = validation_slot_word(ValidationSlotPhase::Pending, generation);
        loop {
            let current = slot.state.load(Ordering::Acquire);
            match validation_slot_phase(current) {
                ValidationSlotPhase::Idle | ValidationSlotPhase::Complete => {
                    if slot
                        .state
                        .compare_exchange(current, pending, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        break;
                    }
                }
                ValidationSlotPhase::Pending | ValidationSlotPhase::Retired => {
                    self.validation_state
                        .store(validation_word(ValidationPhase::Idle, 0), Ordering::Release);
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep: validation owner {} cannot begin generation {generation} from \
                         slot state {:?} generation {}",
                        registration.owner().get(),
                        validation_slot_phase(current),
                        validation_generation(current)
                    )));
                }
            }
        }
        let slot_ptr = slot as *const DeviceValidationSlot as *mut DeviceValidationSlot;
        slot.next.store(std::ptr::null_mut(), Ordering::Relaxed);
        self.validation_head.store(slot_ptr, Ordering::Relaxed);
        self.validation_submitter.store(slot_ptr, Ordering::Relaxed);
        self.validation_state.store(
            validation_word(ValidationPhase::Preparing, generation),
            Ordering::Release,
        );
        self.validation_submissions.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceValidationToken::new(registration.owner(), generation))
    }

    /// Attach one setup-allocated output slot. `Preparing -> Attaching`
    /// serializes list mutation without a lock; activation succeeds only after
    /// the attachment publishes `Preparing` again.
    pub(crate) fn add_device_validation_recipient(
        &self,
        submission: DeviceValidationToken,
        recipient: &DeviceValidationRegistration,
    ) -> Result<DeviceValidationToken> {
        let generation = submission.generation();
        let preparing = validation_word(ValidationPhase::Preparing, generation);
        let attaching = validation_word(ValidationPhase::Attaching, generation);
        self.validation_state
            .compare_exchange(preparing, attaching, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|current| {
                EpError::KernelFailed(format!(
                    "cuda_ep: validation submission owner={} generation={} cannot attach owner={}; \
                     coordinator is {:?} at generation {}",
                    submission.owner().get(),
                    generation,
                    recipient.owner().get(),
                    validation_phase(current),
                    validation_generation(current)
                ))
            })?;

        let result = (|| {
            let submitter_ptr = self.validation_submitter.load(Ordering::Acquire);
            if submitter_ptr.is_null() {
                return Err(EpError::KernelFailed(
                    "cuda_ep: validation submission has no registered submitter slot".into(),
                ));
            }
            // SAFETY: the submitter slot remains registered while its submission
            // is preparing or active.
            let submitter = unsafe { &*submitter_ptr };
            if submitter.owner != submission.owner() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: validation submission owner {} is foreign to active submitter {}",
                    submission.owner().get(),
                    submitter.owner.get()
                )));
            }

            let slot = self.validation_slot(recipient)?;
            let pending = validation_slot_word(ValidationSlotPhase::Pending, generation);
            loop {
                let current = slot.state.load(Ordering::Acquire);
                match validation_slot_phase(current) {
                    ValidationSlotPhase::Idle | ValidationSlotPhase::Complete => {
                        if slot
                            .state
                            .compare_exchange(current, pending, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            break;
                        }
                    }
                    ValidationSlotPhase::Pending | ValidationSlotPhase::Retired => {
                        return Err(EpError::KernelFailed(format!(
                            "cuda_ep: validation recipient owner {} cannot attach to generation \
                             {generation} from slot state {:?} generation {}",
                            recipient.owner().get(),
                            validation_slot_phase(current),
                            validation_generation(current)
                        )));
                    }
                }
            }
            let slot_ptr = slot as *const DeviceValidationSlot as *mut DeviceValidationSlot;
            slot.next.store(
                self.validation_head.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            self.validation_head.store(slot_ptr, Ordering::Relaxed);
            Ok(DeviceValidationToken::new(recipient.owner(), generation))
        })();

        self.validation_state.store(preparing, Ordering::Release);
        result
    }

    /// Seal attachment. This release publishes the reset and complete recipient
    /// list before any thread may acquire cleanup authority.
    pub(crate) fn activate_device_validation(
        &self,
        submission: DeviceValidationToken,
    ) -> Result<()> {
        let generation = submission.generation();
        let submitter_ptr = self.validation_submitter.load(Ordering::Acquire);
        if submitter_ptr.is_null() {
            return Err(EpError::KernelFailed(
                "cuda_ep: validation submission has no registered submitter slot".into(),
            ));
        }
        // SAFETY: the submitter cannot unregister while its generation is
        // preparing.
        let submitter = unsafe { &*submitter_ptr };
        if submitter.owner != submission.owner() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation submission owner {} is foreign to active submitter {}",
                submission.owner().get(),
                submitter.owner.get()
            )));
        }
        self.validation_state
            .compare_exchange(
                validation_word(ValidationPhase::Preparing, generation),
                validation_word(ValidationPhase::Active, generation),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(|current| {
                EpError::KernelFailed(format!(
                    "cuda_ep: validation submission owner={} generation={} cannot activate; \
                     coordinator is {:?} at generation {}",
                    submission.owner().get(),
                    generation,
                    validation_phase(current),
                    validation_generation(current)
                ))
            })
    }

    pub(super) fn publish_device_validation(&self, generation: u64, flags: u32) {
        let mut slot_ptr = self.validation_head.load(Ordering::Acquire);
        while !slot_ptr.is_null() {
            // SAFETY: pending slots cannot unregister; this traversal owns the
            // generation's sole `Consuming` authority.
            let slot = unsafe { &*slot_ptr };
            let next = slot.next.load(Ordering::Relaxed);
            slot.flags.store(flags, Ordering::Release);
            let pending = validation_slot_word(ValidationSlotPhase::Pending, generation);
            let complete = validation_slot_word(ValidationSlotPhase::Complete, generation);
            // Release makes the flags payload visible to a sticky reader's
            // Acquire load of `Complete`.
            if let Err(current) =
                slot.state
                    .compare_exchange(pending, complete, Ordering::Release, Ordering::Acquire)
            {
                eprintln!(
                    "[nxrt-ep-cuda] validation owner {} changed unexpectedly while \
                     publishing generation {generation}: phase={:?} generation={}",
                    slot.owner.get(),
                    validation_slot_phase(current),
                    validation_generation(current)
                );
            }
            slot_ptr = next;
        }
        self.validation_head
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        self.validation_submitter
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        self.validation_state
            .store(validation_word(ValidationPhase::Idle, 0), Ordering::Release);
        #[cfg(feature = "gpu-tests")]
        self.validation_cleanups.fetch_add(1, Ordering::Relaxed);
    }

    /// Consume exactly `token`. `Active -> Consuming` is the linearization point
    /// that assigns latch cleanup to one caller; competitors wait for that
    /// caller's release-published sticky result.
    pub(crate) fn consume_device_validation(
        &self,
        registration: &DeviceValidationRegistration,
        token: DeviceValidationToken,
    ) -> Result<u32> {
        let slot = self.validation_slot(registration)?;
        if registration.owner() != token.owner() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation token owner={} is foreign to registration owner={}",
                token.owner().get(),
                registration.owner().get()
            )));
        }
        self.consume_device_validation_slot(slot, token)
    }

    pub(crate) fn poll_device_validation_completion(
        &self,
        registration: &DeviceValidationRegistration,
        token: DeviceValidationToken,
    ) -> Result<nxrt_ep_api::DeviceValidationCompletion> {
        let slot = self.validation_slot(registration)?;
        Ok(match completed_validation_slot(slot, token)? {
            Some(flags) => nxrt_ep_api::DeviceValidationCompletion::Complete { flags },
            None => nxrt_ep_api::DeviceValidationCompletion::Pending,
        })
    }

    pub(crate) fn abort_device_validation_submission(
        &self,
        token: DeviceValidationToken,
    ) -> Result<u32> {
        let slot_ptr = self.validation_submitter.load(Ordering::Acquire);
        if slot_ptr.is_null() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation submission owner={} generation={} has no active submitter",
                token.owner().get(),
                token.generation()
            )));
        }
        // SAFETY: a pending submitter cannot unregister before this submission
        // reaches a terminal state.
        let slot = unsafe { &*slot_ptr };
        if slot.owner != token.owner() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: validation submission owner={} is foreign to active submitter={}",
                token.owner().get(),
                slot.owner.get()
            )));
        }
        self.consume_device_validation_slot(slot, token)
    }

    pub(super) fn consume_device_validation_slot(
        &self,
        slot: &DeviceValidationSlot,
        token: DeviceValidationToken,
    ) -> Result<u32> {
        let mut spins = 0_u32;
        loop {
            if let Some(flags) = completed_validation_slot(slot, token)? {
                return Ok(flags);
            }

            let coordinator = self.validation_state.load(Ordering::Acquire);
            if validation_generation(coordinator) != token.generation() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: validation token owner={} generation={} does not belong to \
                     coordinator phase {:?} generation {}",
                    token.owner().get(),
                    token.generation(),
                    validation_phase(coordinator),
                    validation_generation(coordinator)
                )));
            }
            let phase = validation_phase(coordinator);
            match phase {
                ValidationPhase::Preparing | ValidationPhase::Active => {
                    let consuming = validation_word(ValidationPhase::Consuming, token.generation());
                    if self
                        .validation_state
                        .compare_exchange(
                            coordinator,
                            consuming,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    #[cfg(feature = "gpu-tests")]
                    if phase == ValidationPhase::Active
                        && self.validation_consumer_pause.load(Ordering::Acquire)
                    {
                        self.validation_consumer_claimed
                            .store(true, Ordering::Release);
                        while self.validation_consumer_pause.load(Ordering::Acquire) {
                            std::thread::yield_now();
                        }
                    }
                    if phase == ValidationPhase::Preparing {
                        self.publish_device_validation(token.generation(), 0);
                        return Ok(0);
                    }
                    let result = self
                        .check_capture_error()
                        .and_then(|flags| self.reset_capture_error().map(|()| flags));
                    match result {
                        Ok(flags) => {
                            self.publish_device_validation(token.generation(), flags);
                            return Ok(flags);
                        }
                        Err(error) => {
                            self.validation_state.store(
                                validation_word(ValidationPhase::Active, token.generation()),
                                Ordering::Release,
                            );
                            return Err(error);
                        }
                    }
                }
                ValidationPhase::Resetting
                | ValidationPhase::Attaching
                | ValidationPhase::Consuming => {
                    spins = spins.saturating_add(1);
                    if spins < 64 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                ValidationPhase::Idle => {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep: validation token owner={} generation={} is pending while the \
                         coordinator is idle",
                        token.owner().get(),
                        token.generation()
                    )));
                }
            }
        }
    }

    /// Clear the latching capture-error word back to the un-poisoned state.
    /// Invoked only when opening or consuming a validation generation. Graph
    /// reset must never clear an unconsumed result.
    pub(super) fn reset_capture_error(&self) -> Result<()> {
        self.require_capture_latch()?;
        self.bind()?;
        // SAFETY: `capture_error` is a live four-byte device allocation owned by
        // this runtime for its whole lifetime. The stream-ordered clear executes
        // before subsequently submitted eager or captured kernels.
        unsafe {
            cudarc::driver::result::memset_d8_async(
                self.capture_error,
                0,
                std::mem::size_of::<u32>(),
                self.stream.cu_stream(),
            )
        }
        .map_err(|error| driver_err("clear CUDA validation latch", error))
    }

    #[cfg(feature = "gpu-tests")]
    pub fn validation_submission_count(&self) -> u64 {
        self.validation_submissions.load(Ordering::Relaxed)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn registered_validation_owner_count(&self) -> usize {
        self.registered_validation_owners.load(Ordering::Relaxed)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn validation_registry_lock_acquisition_count(&self) -> u64 {
        self.validation_registry_lock_acquisitions
            .load(Ordering::Relaxed)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn validation_cleanup_count(&self) -> u64 {
        self.validation_cleanups.load(Ordering::Relaxed)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn pause_validation_consumer_for_test(&self, pause: bool) {
        if pause {
            self.validation_consumer_claimed
                .store(false, Ordering::Release);
        }
        self.validation_consumer_pause
            .store(pause, Ordering::Release);
    }

    #[cfg(feature = "gpu-tests")]
    pub fn validation_consumer_claimed_for_test(&self) -> bool {
        self.validation_consumer_claimed.load(Ordering::Acquire)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn pause_validation_reset_for_test(&self, pause: bool) {
        if pause {
            self.validation_reset_claimed
                .store(false, Ordering::Release);
        }
        self.validation_reset_pause.store(pause, Ordering::Release);
    }

    #[cfg(feature = "gpu-tests")]
    pub fn validation_reset_claimed_for_test(&self) -> bool {
        self.validation_reset_claimed.load(Ordering::Acquire)
    }

    /// Test-only raw reset for isolated kernel probes that do not use the
    /// session validation lifecycle.
    ///
    /// # Safety
    /// The caller must prove no validation generation is active.
    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub unsafe fn reset_capture_error_for_isolated_test(&self) -> Result<()> {
        let resetting = validation_word(ValidationPhase::Resetting, 0);
        self.validation_state
            .compare_exchange(
                validation_word(ValidationPhase::Idle, 0),
                resetting,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map_err(|current| {
                EpError::KernelFailed(format!(
                    "cuda_ep: isolated-test reset refused while validation phase {:?} generation \
                     {} is active",
                    validation_phase(current),
                    validation_generation(current)
                ))
            })?;
        #[cfg(feature = "gpu-tests")]
        {
            if self.validation_reset_pause.load(Ordering::Acquire) {
                self.validation_reset_claimed.store(true, Ordering::Release);
                while self.validation_reset_pause.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
        }
        let result = self.reset_capture_error();
        self.validation_state
            .store(validation_word(ValidationPhase::Idle, 0), Ordering::Release);
        result
    }
}
