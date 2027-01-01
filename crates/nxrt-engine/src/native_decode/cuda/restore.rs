use super::*;

impl DecodeCudaState {
    pub(crate) fn rewind(
        &mut self,
        target_len: usize,
        session: &InferenceSession,
    ) -> anyhow::Result<()> {
        if target_len != 0 || self.snapshot_state_indices().next().is_none() {
            return self.rewind_device(target_len);
        }
        // The fixed-state zeroing below uses the default stream; the next
        // turn can checkpoint this same generation on the provider stream.
        self.sync_state_bindings("complete CUDA work before rewinding fixed state")?;
        let rewind = self.rewind_device(0);
        let completion = native_cuda_device_barrier(session)
            .context("complete zeroing before reusing the empty CUDA generation");
        let result = match (rewind, completion) {
            (Ok(()), completion) => completion,
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(completion)) => Err(error.context(format!("{completion:#}"))),
        };
        if let Err(error) = &result {
            self.poison_current_generation(format!("{error:#}; reset and replay the decoder"));
        }
        result
    }

    pub(super) fn rewind_device(&mut self, target_len: usize) -> anyhow::Result<()> {
        if let Some(mask_index) = self.mask_binding {
            if target_len < self.logical_len {
                // Clear the now-invalid mask tail on *every* row (the mask binding is
                // physically `[batch, max_len]`). A uniform batch shares one length so
                // one row would suffice, but a ragged batch (stage 3a, #750) can leave
                // per-row `1`s beyond `target_len`; zeroing every row's tail keeps a
                // reused batched session from inheriting a stale attend window.
                let zeros = vec![0u8; (self.logical_len - target_len) * std::mem::size_of::<i64>()];
                let row_stride = self.max_len * std::mem::size_of::<i64>();
                for sequence in 0..self.batch {
                    let offset = sequence * row_stride + target_len * std::mem::size_of::<i64>();
                    self.bindings[mask_index].write_bytes(offset, &zeros)?;
                }
            }
            self.bindings[mask_index].set_logical_shape(vec![self.batch, target_len])?;
        }
        // Ragged per-row lengths collapse back to the uniform rewind target
        // (stage 3a, #750): after a rewind every row shares `target_len`.
        self.row_lens.fill(target_len);
        if target_len == 0 {
            // Fixed-size recurrent/conv states are unmasked rolling caches: a
            // reused session would otherwise inherit the previous generation's
            // terminal state, corrupting generation #2+. A full reset restores
            // the declared `init: zeros`. A speculative rewind to a *non-zero*
            // length cannot prefix-slice these destructive caches, so it is
            // handled out-of-band by snapshot + accepted-token re-advance
            // (`snapshot_fixed_states` / `restore_fixed_states`, driven by
            // `NativeDecodeSession::commit_recurrent_state_to_accepted`); only
            // the reset boundary re-zeros here.
            for index in self.fixed_state_binding_range.clone() {
                let binding = &self.bindings[index];
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "fixed CUDA decoder state re-zero size overflow for binding {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
            for index in self.csa_record_binding_range.clone() {
                let binding = &self.bindings[index];
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "CSA record state re-zero size overflow for binding {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
        }
        self.set_logical_len(target_len)
    }

    pub(crate) fn snapshot_state_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.csa_record_binding_range
            .clone()
            .chain(self.fixed_state_binding_range.clone())
    }

    pub(crate) fn csa_initialization_census(&self) -> (u64, u64) {
        (self.csa_initialization_fills, self.csa_initialization_bytes)
    }

    pub(super) fn allocate_fixed_state_scratch(
        &self,
        role: &str,
        telemetry_role: CudaScratchRole,
        complete: bool,
    ) -> anyhow::Result<Vec<(usize, OwnedCudaScratch)>> {
        let mask_iter = complete.then_some(self.mask_binding).flatten().into_iter();
        let dense = mask_iter.chain(
            complete
                .then_some(self.kv_binding_range.clone())
                .into_iter()
                .flatten(),
        );
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(
                self.csa_record_binding_range.len()
                    + self.fixed_state_binding_range.len()
                    + if complete {
                        usize::from(self.mask_binding.is_some()) + self.kv_binding_range.len()
                    } else {
                        0
                    },
            )
            .with_context(|| format!("allocate fixed-state {role} journal"))?;
        for index in dense.chain(self.snapshot_state_indices()) {
            let binding = &self.bindings[index];
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder state scratch size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            let buffer = OwnedCudaScratch::allocate(
                binding,
                bytes,
                telemetry_role,
                &self.scratch_journal_telemetry,
                || format!("allocate device {role} scratch for binding {index}"),
            )?;
            scratch.push((index, buffer));
        }
        Ok(scratch)
    }

    pub(super) fn allocate_rewind_mask_undo_scratch(
        &self,
    ) -> anyhow::Result<Option<OwnedCudaScratch>> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(None);
        };
        let binding = &self.bindings[mask_index];
        let bytes =
            checked_shape_bytes(binding.physical_shape(), binding.dtype).with_context(|| {
                format!(
                    "CUDA attention-mask undo size overflow for shape {:?}",
                    binding.physical_shape()
                )
            })?;
        OwnedCudaScratch::allocate(
            binding,
            bytes,
            CudaScratchRole::MaskUndo,
            &self.scratch_journal_telemetry,
            || "allocate CUDA attention-mask restore undo scratch".to_string(),
        )
        .map(Some)
    }

    pub(in super::super) fn state_restore_poisoned(&self) -> bool {
        self.state_restore_poison.is_some()
    }

    pub(crate) fn ensure_state_restore_healthy(&self) -> anyhow::Result<()> {
        if let Some(poison) = &self.state_restore_poison {
            let logical = poison.identity.logical.map_or_else(
                || "standalone logical owner".to_string(),
                |identity| {
                    format!(
                        "logical session {} generation {}",
                        identity.session_id, identity.generation
                    )
                },
            );
            bail!(
                "native CUDA state restore transaction is poisoned for {logical}, decoder \
                 instance {} physical generation {}, after its undo failed: {}; reset that exact \
                 logical generation or close it before dispatch",
                poison.identity.instance,
                poison.identity.physical_generation,
                poison.reason
            );
        }
        Ok(())
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn scratch_journal_probe(&self) -> CudaScratchJournalProbe {
        CudaScratchJournalProbe(Arc::clone(&self.scratch_journal_telemetry))
    }

    pub(crate) fn bind_logical_state(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        match self.state_identity.logical {
            Some(current) if current == identity => Ok(()),
            Some(current) => bail!(
                "native CUDA decoder instance {} physical generation {} is still bound to \
                 logical session {} generation {}; reset it before binding logical session {} \
                 generation {}",
                self.state_identity.instance,
                self.state_identity.physical_generation,
                current.session_id,
                current.generation,
                identity.session_id,
                identity.generation
            ),
            None => {
                self.state_identity.logical = Some(identity);
                Ok(())
            }
        }
    }

    pub(crate) fn ensure_logical_state(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        self.ensure_logical_state_owner(identity)
    }

    pub(crate) fn ensure_logical_state_owner(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if self.state_identity.logical != Some(identity) {
            bail!(
                "native CUDA decoder instance {} physical generation {} is not materializing \
                 logical session {} generation {}; current owner is {:?}",
                self.state_identity.instance,
                self.state_identity.physical_generation,
                identity.session_id,
                identity.generation,
                self.state_identity.logical
            );
        }
        Ok(())
    }

    pub(crate) fn owns_logical_state(&self, identity: NativeLogicalStateIdentity) -> bool {
        self.state_identity.logical == Some(identity)
    }

    pub(super) fn poison_current_generation(&mut self, reason: impl Into<String>) {
        self.state_restore_poison = Some(CudaStateRestorePoison {
            identity: self.state_identity,
            reason: reason.into(),
        });
    }

    pub(super) fn sync_state_bindings(&self, operation: &str) -> anyhow::Result<()> {
        self.bindings
            .first()
            .context("CUDA state has no bindings to synchronize")?
            .allocator()
            .sync()
            .with_context(|| format!("{operation}: wait for CUDA state binding work to complete"))
    }

    pub(super) fn finish_fixed_state_transfer(&self, undo: bool) -> anyhow::Result<()> {
        let operation = if undo {
            "undo CUDA state restore"
        } else {
            "commit CUDA state restore"
        };
        #[cfg(all(test, feature = "native-cuda"))]
        if CUDA_FIXED_COMPLETION_FAILURE.with(|fault| {
            let (commit, rollback) = fault.get();
            if undo { rollback } else { commit }
        }) {
            bail!("{operation}: injected CUDA completion failure");
        }
        self.sync_state_bindings(operation)
    }

    pub(crate) fn reset_generation(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<()> {
        let next_generation = self
            .state_identity
            .physical_generation
            .checked_add(1)
            .context("native CUDA physical generation exhausted during reset")?;
        if self.logical_len == 0
            && self.state_identity.logical.is_none()
            && self.state_restore_poison.is_none()
        {
            self.state_identity.physical_generation = next_generation;
            return Ok(());
        }
        let reset = (|| {
            self.sync_state_bindings("reset CUDA decoder generation")?;
            self.invalidate_graph(session)
                .context("invalidate CUDA graph before resetting decoder generation")?;
            if self.verify_width.is_some() {
                session
                    .reset_program_graph(nxrt_session::ProgramTarget::Verify)
                    .context("reset verify CUDA graph before resetting decoder generation")?;
            }
            self.reset_verify_graph_phase();
            self.rewind_device(0)
                .context("zero CUDA state for the next decoder generation")?;
            // Fixed-state zeroing also uses cudart's default stream, not just
            // the binder's compute and transfer streams.
            native_cuda_device_barrier(session).context("complete CUDA decoder generation reset")
        })();
        if let Err(error) = reset {
            self.poison_current_generation(format!("{error:#}"));
            return Err(error);
        }
        self.state_identity.physical_generation = next_generation;
        self.state_identity.logical = None;
        self.state_restore_poison = None;
        Ok(())
    }

    /// Device-resident analogue of [`Self::snapshot_fixed_states`]: stage every
    /// fixed recurrent/conv binding into its device scratch buffer with a
    /// stream-ordered device→device copy, avoiding the PCIe round-trip through
    /// host memory. The snapshot is ordered on the EP stream ahead of the verify
    /// forward that overwrites the state, so no host synchronization is needed.
    /// Paired with [`Self::restore_fixed_states_device`].
    pub(crate) fn snapshot_fixed_states_device(
        &mut self,
    ) -> anyhow::Result<CudaFixedStateSnapshot> {
        self.snapshot_device_state(false)
    }

    pub(super) fn checkpoint_mapped_kv_len(&self) -> usize {
        if self.seq_major_fixed_stride() {
            self.kv_committed_len
        } else {
            self.max_len
        }
    }

    pub(in super::super) fn snapshot_complete_device_state(
        &self,
        materialized_len: usize,
    ) -> anyhow::Result<CudaFixedStateSnapshot> {
        let mapped_len = self.checkpoint_mapped_kv_len();
        anyhow::ensure!(
            self.batch == 1 && self.logical_len == materialized_len && mapped_len == self.max_len,
            "independent CUDA checkpoints require a single materialized row and fully mapped physical KV bindings; the current owner has {} of {} physical positions mapped",
            mapped_len,
            self.max_len
        );
        anyhow::ensure!(
            self.verify_width.is_none() && self.csa_selected_indices_layouts.is_empty(),
            "independent CUDA checkpoints do not own active verify bindings or compressed selected-index sidecars; finish verification or use a supported host checkpoint"
        );
        let snapshot = self.snapshot_device_state(true)?;
        self.sync_state_bindings("capture independent CUDA checkpoint")?;
        Ok(snapshot)
    }

    pub(super) fn snapshot_device_state(
        &self,
        complete: bool,
    ) -> anyhow::Result<CudaFixedStateSnapshot> {
        self.ensure_state_restore_healthy()?;
        let mut scratch =
            self.allocate_fixed_state_scratch("snapshot", CudaScratchRole::Snapshot, complete)?;
        for (index, scratch) in &mut scratch {
            let index = *index;
            let binding = &self.bindings[index];
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder state device snapshot size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            binding
                .snapshot_device_into(scratch.buffer_mut(), bytes)
                .with_context(|| {
                    format!("device snapshot of recurrent/conv state for binding {index}")
                })?;
        }
        Ok(CudaFixedStateSnapshot {
            identity: self.state_identity,
            complete: complete.then(|| CudaCheckpointGeometry {
                capacity: self.max_len,
                mask_len: self.mask_binding.map_or(self.logical_len, |index| {
                    self.bindings[index].logical_shape()[1]
                }),
                row_len: self.row_lens[0],
            }),
            buffers: scratch,
        })
    }

    /// Restore a [`Self::snapshot_fixed_states_device`] capture back into the
    /// device recurrent/conv bindings with a stream-ordered device→device copy.
    /// Leaves every binding's shape unchanged, so it never invalidates a
    /// captured decode graph.
    pub(crate) fn restore_fixed_states_device(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
    ) -> anyhow::Result<()> {
        self.restore_fixed_states_transaction(snapshot, None, None, false)
    }

    pub(crate) fn restore_fixed_states_and_rewind(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
        target_len: usize,
        session: &mut InferenceSession,
        invalidate_graph: bool,
    ) -> anyhow::Result<()> {
        self.restore_fixed_states_transaction(
            snapshot,
            Some(target_len),
            Some(session),
            invalidate_graph,
        )
    }

    pub(super) fn restore_fixed_states_transaction(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
        target_len: Option<usize>,
        session: Option<&mut InferenceSession>,
        invalidate_graph: bool,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        if snapshot.identity != self.state_identity {
            bail!(
                "CUDA recurrent snapshot belongs to decoder instance {} physical generation {} \
                 owner {:?}, but restore targets decoder instance {} physical generation {} owner \
                 {:?}; discard the stale or foreign snapshot",
                snapshot.identity.instance,
                snapshot.identity.physical_generation,
                snapshot.identity.logical,
                self.state_identity.instance,
                self.state_identity.physical_generation,
                self.state_identity.logical
            );
        }
        let complete = snapshot.complete.as_ref();
        if let Some(geometry) = complete {
            let mapped_len = self.checkpoint_mapped_kv_len();
            anyhow::ensure!(
                mapped_len == self.max_len,
                "cannot restore an independent CUDA checkpoint into partially mapped KV bindings ({} of {} physical positions mapped); fully map the binding before restoring",
                mapped_len,
                self.max_len
            );
            anyhow::ensure!(
                target_len.is_some() && geometry.capacity == self.max_len,
                "CUDA checkpoint capacity {} does not match current binding capacity {}; capture a new checkpoint after KV growth",
                geometry.capacity,
                self.max_len,
            );
            anyhow::ensure!(
                self.verify_width.is_none(),
                "cannot restore an independent CUDA checkpoint during verification; finish the active verify turn before restoring"
            );
            for (index, scratch) in &snapshot.buffers {
                let binding = &self.bindings[*index];
                anyhow::ensure!(
                    checked_shape_bytes(binding.physical_shape(), binding.dtype)
                        .is_some_and(|bytes| bytes.max(1) == scratch.bytes),
                    "CUDA checkpoint binding {index} no longer has its captured allocation extent; capture a new checkpoint after binding growth"
                );
            }
        }
        let expected = self.snapshot_state_indices().count()
            + if complete.is_some() {
                1 + self.kv_binding_range.len()
            } else {
                0
            };
        if snapshot.buffers.len() != expected {
            bail!(
                "device recurrent restore requested before a matching device snapshot (have {} scratch buffers, need {})",
                snapshot.buffers.len(),
                expected
            );
        }
        if let Some(target_len) = target_len
            && complete.is_none()
            && target_len > self.logical_len
        {
            bail!(
                "cannot restore native CUDA state forward from {} to {target_len}",
                self.logical_len
            );
        }
        let mut undo_scratch = self.allocate_fixed_state_scratch(
            "restore undo",
            CudaScratchRole::RestoreUndo,
            complete.is_some(),
        )?;
        let mut mask_undo = if target_len.is_some() && complete.is_none() {
            self.allocate_rewind_mask_undo_scratch()?
        } else {
            None
        };

        let old_logical_len = self.logical_len;
        let old_mask_len = self.mask_binding.map_or(self.logical_len, |index| {
            self.bindings[index].logical_shape()[1]
        });
        let mut old_row_lens = Vec::new();
        old_row_lens
            .try_reserve_exact(self.row_lens.len())
            .context("allocate CUDA row-length restore journal")?;
        old_row_lens.extend_from_slice(&self.row_lens);
        if let (Some(mask_index), Some(mask_undo)) = (self.mask_binding, &mut mask_undo) {
            let mask = &self.bindings[mask_index];
            let bytes = checked_shape_bytes(mask.physical_shape(), mask.dtype)
                .context("CUDA attention-mask undo byte count")?;
            mask.snapshot_device_into(mask_undo.buffer_mut(), bytes)
                .context("snapshot CUDA attention mask before state rollback")?;
        }
        for (index, undo) in &mut undo_scratch {
            let index = *index;
            let binding = self.bindings.get(index).with_context(|| {
                format!("fixed-state undo journal names out-of-range binding {index}")
            })?;
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder undo snapshot size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            binding
                .snapshot_device_into(undo.buffer_mut(), bytes)
                .with_context(|| {
                    format!("snapshot live recurrent/conv state for binding {index}")
                })?;
        }
        self.sync_state_bindings("prepare CUDA state restore journal")?;
        // A complete restore at the same cut changes bytes, not any captured
        // shape, address, or cursor. Keep the existing graph in that case.
        let same_complete_cut = complete.is_some_and(|geometry| {
            let current_mask_len = self.mask_binding.map_or(self.logical_len, |index| {
                self.bindings[index].logical_shape()[1]
            });
            target_len == Some(self.logical_len)
                && self.row_lens[0] == geometry.row_len
                && current_mask_len == geometry.mask_len
        });
        if invalidate_graph && !same_complete_cut {
            self.invalidate_graph(
                session.context("CUDA state rollback graph invalidation requires its session")?,
            )
            .context("invalidate CUDA graph before committing state rollback")?;
        }

        let attempt = (|| {
            if let Some(target_len) = target_len
                && complete.is_none()
            {
                self.rewind_dense_state_only(target_len)?;
            }
            for (slot, (index, scratch)) in snapshot.buffers.iter().enumerate() {
                let index = *index;
                check_cuda_fixed_restore_stage(slot, index)?;
                let binding = self.bindings.get_mut(index).with_context(|| {
                    format!(
                        "recurrent device snapshot names out-of-range fixed-state binding {index}"
                    )
                })?;
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "fixed CUDA decoder state device restore size overflow for binding \
                             {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                binding
                    .restore_device_from(scratch.buffer(), bytes)
                    .with_context(|| {
                        format!("device restore of recurrent/conv state for binding {index}")
                    })?;
            }
            if let Some((geometry, len)) = complete.zip(target_len) {
                if let Some(mask_index) = self.mask_binding {
                    self.bindings[mask_index]
                        .set_logical_shape(vec![self.batch, geometry.mask_len])?;
                }
                self.row_lens[0] = geometry.row_len;
                self.set_logical_len(len)?;
            }
            self.finish_fixed_state_transfer(false)
        })();
        let Err(primary) = attempt else {
            return Ok(());
        };

        let mut undo_errors = Vec::new();
        if let (Some(mask_index), Some(mask_undo)) = (self.mask_binding, &mask_undo) {
            let mask = &mut self.bindings[mask_index];
            let bytes = checked_shape_bytes(mask.physical_shape(), mask.dtype)
                .context("CUDA attention-mask undo byte count");
            match bytes {
                Ok(bytes) => {
                    if let Err(error) = mask.restore_device_from(mask_undo.buffer(), bytes) {
                        undo_errors.push(
                            anyhow::Error::from(error).context(
                                "restore CUDA attention mask after state rollback failure",
                            ),
                        );
                    }
                }
                Err(error) => undo_errors.push(error),
            }
        }
        for (slot, (index, undo)) in undo_scratch.iter().enumerate() {
            let index = *index;
            if let Err(error) = check_cuda_fixed_undo_stage(slot, index) {
                undo_errors.push(error);
                continue;
            }
            let Some(binding) = self.bindings.get_mut(index) else {
                undo_errors.push(anyhow::anyhow!(
                    "fixed-state undo journal names out-of-range binding {index}"
                ));
                continue;
            };
            let bytes = match checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder undo restore size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                }) {
                Ok(bytes) => bytes,
                Err(error) => {
                    undo_errors.push(error);
                    continue;
                }
            };
            if let Err(error) = binding.restore_device_from(undo.buffer(), bytes) {
                undo_errors.push(
                    anyhow::Error::from(error)
                        .context(format!("undo recurrent/conv state for binding {index}")),
                );
            }
        }
        if target_len.is_some() {
            if let Some(mask_index) = self.mask_binding
                && let Err(error) = self.bindings[mask_index]
                    .set_logical_shape(vec![self.batch, old_mask_len])
                    .context("restore CUDA attention-mask logical shape after rollback failure")
            {
                undo_errors.push(error);
            }
            self.row_lens = old_row_lens;
            if let Err(error) = self
                .set_logical_len(old_logical_len)
                .context("restore CUDA KV logical length after rollback failure")
            {
                undo_errors.push(error);
            }
        }
        if let Err(error) = self.finish_fixed_state_transfer(true) {
            undo_errors.push(error);
        }
        if !undo_errors.is_empty() {
            self.poison_current_generation(
                undo_errors
                    .iter()
                    .map(|error| format!("{error:#}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            );
            return Err(anyhow::Error::new(NativeStateRestoreTransactionError {
                primary,
                undo: undo_errors,
            }));
        }
        Err(primary)
    }
}
