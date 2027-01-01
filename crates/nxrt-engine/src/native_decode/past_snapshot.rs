use super::*;

impl NativeDecodeSession {
    pub(crate) fn supports_past_snapshots(&self) -> bool {
        // A complete host capture contains the declared record cursors and
        // partial carries too. It restores a saved boundary, not an arbitrary
        // prefix inferred from a token count.
        self.cuda.is_none() && !self.has_resident_plan()
    }

    pub(crate) fn capture_cuda_turn_checkpoint(
        &mut self,
    ) -> anyhow::Result<Option<RecurrentStateSnapshot>> {
        let Some(cuda) = self.cuda.as_mut() else {
            return Ok(None);
        };
        Ok(Some(RecurrentStateSnapshot {
            len: self.current_len,
            conditioning_identity: self.conditioning_identity,
            host: None,
            in_place_kv: Vec::new(),
            device_scratch: Some(cuda.snapshot_fixed_states_device()?),
        }))
    }

    pub(crate) fn capture_cuda_session_boundary(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<NativeCudaSessionBoundary> {
        self.ensure_logical_state(identity)?;
        anyhow::ensure!(
            !self.has_semantic_node_state()?,
            "independent CUDA checkpoints do not own semantic node state; use a host checkpoint or a CUDA decoder without mutable node participants"
        );
        let cuda = self
            .cuda
            .as_ref()
            .context("CUDA checkpoint requires native CUDA bindings")?;
        Ok(NativeCudaSessionBoundary {
            snapshot: RecurrentStateSnapshot {
                len: self.current_len,
                conditioning_identity: self.conditioning_identity,
                host: None,
                in_place_kv: Vec::new(),
                device_scratch: Some(cuda.snapshot_complete_device_state(self.current_len)?),
            },
            conditioning: self.capture_conditioning_checkpoint(),
        })
    }

    pub(crate) fn restore_cuda_session_boundary(
        &mut self,
        identity: NativeLogicalStateIdentity,
        boundary: &NativeCudaSessionBoundary,
    ) -> anyhow::Result<()> {
        self.ensure_logical_state(identity)?;
        self.restore_cuda_turn_checkpoint(&boundary.snapshot, boundary.conditioning.clone())
    }

    pub(crate) fn cuda_state_restore_poisoned(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.state_restore_poisoned())
    }

    pub(crate) fn restore_cuda_turn_checkpoint(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        conditioning: NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        self.validate_conditioning_checkpoint(&conditioning)?;
        self.restore_state_snapshot_at(snapshot, snapshot.len)?;
        self.last_conditioning = conditioning.outputs;
        Ok(())
    }

    pub(super) fn recurrent_past_names(&self) -> HashSet<String> {
        self.state_bindings.replacements().cloned().collect()
    }

    pub(super) fn compressed_state_refusal(
        &self,
        operation: NativeStateOperation,
        target_len: Option<usize>,
    ) -> Option<anyhow::Error> {
        if self.compressed_state.is_empty() {
            return None;
        }
        let mut state_inputs = self
            .compressed_state
            .state_past_names()
            .cloned()
            .collect::<Vec<_>>();
        state_inputs.sort();
        Some(anyhow::Error::new(NativeStateOperationRefusal {
            operation,
            target_len,
            state_inputs,
        }))
    }

    /// Check whether a state operation is supported by every declared state
    /// group before attempting it. Unsupported compressed-record operations
    /// return [`NativeStateOperationRefusal`], which callers may downcast.
    pub fn ensure_state_operation_supported(
        &self,
        operation: NativeStateOperation,
        target_len: Option<usize>,
    ) -> anyhow::Result<()> {
        if operation == NativeStateOperation::Rewind && target_len == Some(0) {
            return Ok(());
        }
        if let Some(error) = self.compressed_state_refusal(operation, target_len) {
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn has_recurrent_state(&self) -> bool {
        !self.compressed_state.is_empty() || self.state_bindings.replacements().next().is_some()
    }

    /// True when the decoder has destructive recurrent/sparse state beyond
    /// zero-seeded fixed-capacity attention KV (which supports O(1) in-place
    /// tail-zeroing via `rewind_in_place_fixed_kv`).
    pub(crate) fn has_non_kv_recurrent_state(&self) -> bool {
        !self.compressed_state.is_empty()
            || self.state_bindings.replacements().any(|name| {
                !self.state_bindings.get(name).is_some_and(|binding| {
                    binding.single_slot_alias
                        && binding.multi_slot_alias.is_some()
                        && binding.is_zero_seed()
                })
            })
    }

    pub(crate) fn past_snapshot_bytes(&mut self) -> anyhow::Result<u64> {
        self.past.require_host_completion()?;
        let node_bytes = self.node_state_payload_bytes()?;
        let past = self.past.values().try_fold(node_bytes, |sum, tensor| {
            sum.checked_add(u64::try_from(tensor.as_bytes().len())?)
                .context("native state snapshot byte count overflow")
        })?;
        let past = past
            .checked_add(
                self.cpu_kv
                    .as_ref()
                    .map_or(Ok(0), DecodeCpuKvState::snapshot_bytes)?,
            )
            .context("native in-place KV snapshot byte count overflow")?;
        let hidden = self
            .last_conditioning
            .as_ref()
            .map_or(Ok(0), NativeConditioningOutputs::bytes)?;
        past.checked_add(hidden)
            .context("native complete state snapshot byte count overflow")
    }

    /// Legacy non-semantic buffers/metadata still require the outer snapshot
    /// lease; each semantic codec payload already owns its exact scope grant.
    pub(crate) fn snapshot_reservation_bytes(&mut self) -> anyhow::Result<u64> {
        self.past_snapshot_bytes()?
            .checked_sub(self.node_state_payload_bytes()?)
            .context("Native semantic payload exceeds complete snapshot bytes; reload this decoder")
    }

    pub(crate) fn empty_past_snapshot(&mut self) -> anyhow::Result<NativePastSnapshot> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "empty Native snapshots require host-owned state"
        );
        let mut descriptors = self.admit_snapshot_descriptors(true)?;
        let cpu_kv = self
            .cpu_kv
            .as_ref()
            .map(|cpu| -> anyhow::Result<_> {
                let mut entries = Vec::new();
                entries
                    .try_reserve_exact(cpu.state_layout().count())
                    .context(
                        "reserve admitted empty Native CPU KV entry descriptors before copying",
                    )?;
                for (pair, shape, dtype) in cpu.state_layout() {
                    let blocks = shape[0]
                        .checked_mul(shape[1])
                        .context("empty CPU KV snapshot block count overflow")?;
                    let mut shape = shape.to_vec();
                    shape[2] = 0;
                    entries.push(cpu::CpuKvSnapshotEntry {
                        pair: pair.clone(),
                        shape,
                        dtype,
                        rows: cpu::CpuKvSnapshotRows::new(
                            &self.session.host_tensor_allocator()?,
                            blocks,
                            0,
                        )?,
                    });
                }
                Ok(cpu::CpuKvSnapshot {
                    logical_len: 0,
                    entries,
                })
            })
            .transpose()?;
        let node_states = self.capture_initial_node_states()?;
        let bytes = self.initial_node_state_payload_bytes()?;
        descriptors.audit_parts(&node_states, node_states.capacity(), cpu_kv.as_ref())?;
        let snapshot = NativePastSnapshot {
            node_states,
            past: NativePastMap::empty(),
            len: 0,
            bytes,
            last_conditioning: None,
            cpu_kv,
            conditioning_identity: self.conditioning_identity,
            snapshot_funding: None,
            snapshot_descriptors: NativeSnapshotDescriptors::Intrinsic(descriptors.into_owner()),
        };
        Ok(snapshot)
    }

    pub(super) fn uses_shared_outputs(&self) -> bool {
        (self.has_plugin_fused || self.shared_prefix_outputs)
            && self.shared_state_allocator.is_some()
    }

    /// Allocate this Host prefill session's replacement outputs in the
    /// decoder's CPU-accessible plugin allocator. Ownership stays with the
    /// prefill session until a successful prefix transfer.
    pub fn share_fixed_prefix_outputs_with(&mut self, decoder: &Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.fixed_prefix_identity.is_some()
                && self.fixed_prefix_identity == decoder.fixed_prefix_identity
                && self.fixed_attention_context.is_some()
                && self.fixed_attention_context == decoder.fixed_attention_context
                && self.session.device_id().device_type == nxrt_ir::DeviceType::Cpu
                && !self.has_plugin_fused
                && self.shared_state_allocator.is_none()
                && self.semantic_payload_scope.is_some()
                && self.current_len == 0
                && decoder.current_len == 0,
            "shared prefix outputs require a fresh Host prefill and matching fixed-attention decoder"
        );
        let allocator = decoder
            .shared_state_allocator
            .as_ref()
            .filter(|a| a.is_host_accessible())
            .context("decode plugin must provide a Host-accessible shared allocator")?;
        anyhow::ensure!(
            self.state_bindings.replacements().all(|name| self
                .state_bindings
                .get(name)
                .and_then(|state| state.shared_output_shape(0, allocator))
                .is_some()),
            "shared allocator cannot represent all fixed prefix outputs"
        );
        self.shared_state_allocator = Some(allocator.clone());
        self.shared_prefix_outputs = true;
        Ok(())
    }

    /// Transfer a committed, unpadded fixed-attention prefix into a reset
    /// decoder of the same imported program. Both sessions retain their own
    /// executors. Tensor buffers and allocation credits travel together.
    /// Use one Host funding domain or explicitly arrange destination-owned
    /// outputs with [Self::share_fixed_prefix_outputs_with] before prefill.
    pub fn transfer_fixed_prefix_to(&mut self, next: &mut Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.fixed_prefix_identity.is_some()
                && self.fixed_prefix_identity == next.fixed_prefix_identity
                && self.fixed_attention_context.is_some()
                && self.fixed_attention_context == next.fixed_attention_context
                && self.present_to_past == next.present_to_past
                && self.conditioning_outputs == next.conditioning_outputs,
            "prefix handoff requires identical fixed-attention programs, weights, ports and capacity"
        );
        anyhow::ensure!(
            self.current_len > 0 && next.current_len == 0,
            "prefix handoff requires a nonempty source and a reset destination"
        );
        if self.shared_prefix_outputs {
            anyhow::ensure!(
                self.shared_state_allocator
                    .as_ref()
                    .zip(next.shared_state_allocator.as_ref())
                    .is_some_and(|(source, destination)| Arc::ptr_eq(source, destination)),
                "transfer the prefix to the decoder that supplied its shared allocator"
            );
        } else {
            anyhow::ensure!(
                self.semantic_payload_scope
                    .as_ref()
                    .zip(next.semantic_payload_scope.as_ref())
                    .is_some_and(|(a, b)| a.shares_host_funding(b)),
                "prefix handoff requires the same Host memory authority and process manager. Open both decoders from one prepared model or explicitly bind the destination's shared allocator before prefill"
            );
        }
        for name in self.state_bindings.replacements() {
            anyhow::ensure!(
                self.state_bindings
                    .get(name)
                    .zip(next.state_bindings.get(name))
                    .is_some_and(|(a, b)| a.same_reset_image(b)),
                "fixed state '{name}' has incompatible initializer, dtype or shape. Use the same replacement contract for both decoders"
            );
        }
        for session in [&mut *self, &mut *next] {
            session.session.ensure_original_host_arena()?;
            anyhow::ensure!(
                session.requested_slot_batch <= 1
                    && session.cuda.is_none()
                    && !session.has_resident_plan(),
                "prefix handoff requires single-sequence Host storage"
            );
            anyhow::ensure!(
                session.cpu_kv.is_none()
                    && session.compact_gqa.is_empty()
                    && session.prefix_window.is_none()
                    && session.compressed_state.is_empty(),
                "prefix handoff cannot move auxiliary KV. Use only invariant replacement ports"
            );
            anyhow::ensure!(
                session.parameter_inputs.is_empty()
                    && !session.has_request_static_inputs()
                    && session.conditioning_identity.is_none(),
                "prefix handoff requires token-only input without adapters or request bindings"
            );
            anyhow::ensure!(
                !session.has_semantic_node_state()?,
                "prefix handoff cannot transfer private node state. Retain the original decoder"
            );
            session.past.require_host_completion()?;
            anyhow::ensure!(
                !session.past.is_empty()
                    && session.past.len() == session.state_bindings.replacements().count()
                    && session.past.len() == session.present_to_past.len()
                    && session.past.has_exclusive_entries(),
                "prefix handoff requires exclusive fixed replacement state. Release snapshots first"
            );
            for name in session.state_bindings.replacements() {
                let binding = session
                    .state_bindings
                    .get(name)
                    .context("missing fixed state binding")?;
                let tensor = session
                    .past
                    .get(name)
                    .context("missing fixed state payload")?;
                anyhow::ensure!(
                    tensor.dtype == binding.dtype()
                        && tensor.shape == binding.seed_shape()
                        && tensor.layout.is_contiguous(&tensor.shape)
                        && Arc::strong_count(tensor) == 1
                        && Arc::weak_count(tensor) == 0,
                    "prefix handoff requires an exclusive contiguous fixed tensor for {name}. Release snapshots and bind the original replacement shape"
                );
            }
        }
        // No fallible operation after this point. Exchange the destination's
        // empty seed for the live prefix without retaining a second tensor Arc.
        std::mem::swap(&mut self.last_conditioning, &mut next.last_conditioning);
        std::mem::swap(&mut self.past, &mut next.past);
        std::mem::swap(&mut self.current_len, &mut next.current_len);
        std::mem::swap(&mut self.kv_dirty_rows, &mut next.kv_dirty_rows);
        Ok(())
    }

    pub(crate) fn snapshot_past(&mut self) -> anyhow::Result<NativePastSnapshot> {
        self.snapshot_past_with_purpose(NativeSnapshotPurpose::Independent)
    }

    pub(crate) fn capture_replay_boundary(&mut self) -> anyhow::Result<NativeReplayBoundary> {
        Ok(NativeReplayBoundary {
            state: self.snapshot_past_with_purpose(NativeSnapshotPurpose::Retained)?,
            physical_origin: Arc::clone(self.physical_output_origin()),
            loaded_identity: self.state_identity,
        })
    }

    /// Same-decoder readers share immutable completed tensors. A temporary
    /// borrow cannot outlive the current operation. Longer-lived cuts still
    /// need a quota for any bytes without matching Host and process funding.
    pub(crate) fn snapshot_reservation_for(
        &mut self,
        purpose: NativeSnapshotPurpose,
    ) -> anyhow::Result<u64> {
        let total = self.snapshot_reservation_bytes()?;
        if purpose == NativeSnapshotPurpose::Independent {
            return Ok(total);
        }
        let scope = self.semantic_payload_scope()?;
        let mut bytes = total;
        for tensor in self.past.values() {
            if purpose == NativeSnapshotPurpose::Temporary || scope.funds_host_tensor(tensor)? {
                bytes = bytes.checked_sub(u64::try_from(tensor.as_bytes().len())?)
                    .context("shared Native Host past exceeds snapshot inventory; check the retained tensor sizes")?;
            }
        }
        Ok(bytes)
    }

    pub(crate) fn snapshot_past_with_purpose(
        &mut self,
        purpose: NativeSnapshotPurpose,
    ) -> anyhow::Result<NativePastSnapshot> {
        if !self.supports_past_snapshots() {
            bail!(
                "complete native state snapshots require host-owned state; this decoder keeps state on the device"
            );
        }
        // Validate against borrowed factory metadata without temporary cloned
        // name sets before descriptor admission.
        let complete_recurrent = self
            .recurrent_past_names()
            .iter()
            .all(|name| self.past.contains_key(name));
        if self.current_len > 0 && !complete_recurrent {
            bail!("cannot snapshot recurrent prefix before all recurrent tensors are materialized");
        }
        let mut descriptors = self.admit_snapshot_descriptors(false)?;
        let bytes = self.past_snapshot_bytes()?;
        let allocator = self.session.host_tensor_allocator()?;
        let cpu_kv = self
            .cpu_kv
            .as_mut()
            .map(|cpu| cpu.snapshot(&allocator, purpose))
            .transpose()?;
        let past = match purpose {
            NativeSnapshotPurpose::Independent => self
                .past
                .clone_admitted(Some(self.semantic_payload_scope()?))?,
            NativeSnapshotPurpose::Temporary | NativeSnapshotPurpose::Retained => self.past.clone(),
        };
        let node_states = self.capture_node_states(purpose)?;
        descriptors.audit_parts(&node_states, node_states.capacity(), cpu_kv.as_ref())?;
        let snapshot = NativePastSnapshot {
            node_states,
            past,
            len: self.current_len,
            bytes,
            last_conditioning: self.last_conditioning.clone(),
            cpu_kv,
            conditioning_identity: self.conditioning_identity,
            snapshot_funding: self.snapshot_funding.clone(),
            snapshot_descriptors: NativeSnapshotDescriptors::Intrinsic(descriptors.into_owner()),
        };
        Ok(snapshot)
    }

    pub(crate) fn validate_past_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        self.validate_past_snapshot_payload(snapshot)
    }

    pub(super) fn validate_past_snapshot_payload(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "complete native state snapshots require host-owned state; this decoder keeps state on the device"
        );
        self.validate_conditioning_snapshot(snapshot)?;
        for (name, tensor) in &snapshot.past {
            if let Some(binding) = self.state_bindings.get(name) {
                binding.validate_shape(name, tensor.dtype, &tensor.shape, snapshot.len)?;
            }
        }
        self.validate_node_states(&snapshot.node_states)?;
        match (self.cpu_kv.as_ref(), snapshot.cpu_kv.as_ref()) {
            (Some(state), Some(saved)) => {
                anyhow::ensure!(
                    saved.logical_len == snapshot.len,
                    "Native snapshot CPU cursor differs from its token prefix; restore an intact complete boundary"
                );
                state.validate_snapshot_layout(saved)?;
            }
            (None, None) => {}
            _ => bail!(
                "native state snapshot uses a different CPU KV storage mode; restore with the original decoder"
            ),
        }
        Ok(())
    }

    pub(crate) fn restore_past_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.session.ensure_original_host_arena().context(
            "restore complete Native state only after its original Host arena has returned",
        )?;
        self.validate_past_snapshot(snapshot)?;
        let restored = snapshot
            .past
            .clone_admitted(Some(self.semantic_payload_scope()?))?;
        self.restore_cpu_snapshot(snapshot.cpu_kv.as_ref())?;
        self.restore_node_states(&snapshot.node_states)?;
        self.past = restored;
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning.clone();
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = snapshot.snapshot_funding.clone();
        Ok(())
    }

    pub(crate) fn restore_replay_boundary(
        &mut self,
        boundary: &NativeReplayBoundary,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            boundary.loaded_identity == self.state_identity,
            "Native complete replay boundary belongs to another loaded decoder/provider; restore the original target owner before any CPU or kernel state writes"
        );
        self.restore_affine_host_snapshot(boundary.state(), &boundary.physical_origin)
    }

    pub(crate) fn restore_affine_host_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
        origin: &Arc<()>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(origin, self.physical_output_origin()),
            "Native state belongs to another decoder/provider; restore on the original physical owner before any CPU or kernel state writes"
        );
        self.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        self.restore_shared_host_snapshot(snapshot, snapshot.snapshot_funding.clone())
    }

    pub(crate) fn snapshot_funding(&self) -> Option<NativeSnapshotFundingOwner> {
        self.snapshot_funding.clone()
    }

    pub(crate) fn restore_pinned_turn_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
        live_funding: Option<NativeSnapshotFundingOwner>,
        authority: &crate::engine::NativeTurnOutputAuthority,
    ) -> anyhow::Result<()> {
        // A cancelled replacement may still have the new request bindings.
        // Only the aborted physical turn can reinstate the old conditioning.
        authority.ensure_rollback_native(self)?;
        self.restore_shared_host_snapshot(snapshot, live_funding)
    }

    pub(super) fn restore_shared_host_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
        funding: Option<NativeSnapshotFundingOwner>,
    ) -> anyhow::Result<()> {
        self.restore_snapshot_bindings(snapshot)?;
        self.past = snapshot.past.clone();
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning.clone();
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = funding;
        Ok(())
    }

    /// Restore a transaction-owned capture without allocating a second copy.
    pub(crate) fn restore_owned_past_snapshot(
        &mut self,
        snapshot: NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        self.restore_owned_past_snapshot_inner(snapshot)
    }

    pub(crate) fn restore_owned_turn_snapshot(
        &mut self,
        snapshot: NativePastSnapshot,
        authority: &crate::engine::NativeTurnOutputAuthority,
    ) -> anyhow::Result<()> {
        authority.ensure_rollback_native(self)?;
        self.restore_owned_past_snapshot_inner(snapshot)
    }

    pub(super) fn restore_owned_past_snapshot_inner(
        &mut self,
        snapshot: NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.restore_snapshot_bindings(&snapshot)?;
        self.past = snapshot.past;
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning;
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = snapshot.snapshot_funding;
        Ok(())
    }

    pub(super) fn restore_snapshot_bindings(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.session.ensure_original_host_arena().context(
            "restore complete Native state only after its original Host arena has returned",
        )?;
        self.validate_past_snapshot_payload(snapshot)?;
        self.restore_cpu_snapshot(snapshot.cpu_kv.as_ref())?;
        self.restore_node_states(&snapshot.node_states)?;
        #[cfg(test)]
        self.check_restore_fault()?;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn check_restore_fault(&mut self) -> anyhow::Result<()> {
        if self.fail_past_restores > 0 {
            self.fail_past_restores -= 1;
            assert!(
                !self.panic_past_restores,
                "injected native state restore panic after CPU KV writes"
            );
            bail!("injected native state restore failure after CPU KV writes");
        }
        Ok(())
    }

    pub(super) fn restore_cpu_snapshot(
        &mut self,
        snapshot: Option<&cpu::CpuKvSnapshot>,
    ) -> anyhow::Result<()> {
        match (self.cpu_kv.as_mut(), snapshot) {
            (Some(state), Some(snapshot)) => {
                state.validate_snapshot_layout(snapshot)?;
                state.grow_to(&self.session, snapshot.logical_len, self.current_len)?;
                state.restore_snapshot(snapshot)
            }
            (None, None) => Ok(()),
            _ => bail!(
                "native state snapshot uses a different CPU KV storage mode; restore with the original decoder"
            ),
        }
    }

    /// A retained fixed KV version blocks the exclusive Host write loan in
    /// decode. Verification can replace the live tensor, but cannot mutate the
    /// saved version. Other recurrent records keep their snapshot contract.
    pub(super) fn share_fixed_kv_snapshot(&self, name: &str) -> bool {
        self.state_bindings.get(name).is_some_and(|binding| {
            (self.fixed_prefix_identity.is_some() && binding.indexed_attention)
                || binding.single_slot_alias
                || matches!(
                    binding.verify_state,
                    state_bindings::VerifyState::CompactKv(..)
                )
        })
    }
}
