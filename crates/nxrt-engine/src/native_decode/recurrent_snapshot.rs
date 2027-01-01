use super::*;

impl NativeDecodeSession {
    /// Snapshot native state that cannot be token-prefix-sliced as of the last
    /// committed token, so a speculative verify window or atomic turn can
    /// advance it and later restore the exact committed boundary. This includes
    /// recurrent/conv state and typed compressed-attention records/carries. See
    /// [`Self::commit_recurrent_state_to_accepted`].
    ///
    /// Host whole-replacement bindings come from the once-resolved canonical
    /// state update declarations; CUDA uses its fixed-state binding range.
    /// Growable attention KV remains prefix-sliceable. Fixed attention KV
    /// retains its immutable version alongside the recurrent snapshot.
    pub(crate) fn snapshot_recurrent_state(&mut self) -> anyhow::Result<RecurrentStateSnapshot> {
        self.past.require_host_completion()?;
        if self.cuda.is_none() && self.current_len == 0 && self.past.is_empty() {
            self.past = self.initial_replacement_map()?;
        }
        if !self.has_recurrent_state() {
            bail!("snapshot_recurrent_state requires a decoder that carries recurrent state");
        }
        let len = self.current_len;
        if let Some(checkpoint) = self.capture_cuda_turn_checkpoint()? {
            return Ok(checkpoint);
        }
        let mut snapshot_names = self.recurrent_past_names();
        if !self.compressed_state.is_empty() {
            snapshot_names.extend(self.compressed_state.state_past_names().cloned());
        }
        if let Some(cpu_kv) = &self.cpu_kv {
            for name in &snapshot_names {
                if cpu_kv.contains_past(name) {
                    bail!(
                        "recurrent-state snapshot cannot capture state '{name}' because it is bound inside the in-place cpu-kv cache; keep recurrent state in the host past map"
                    );
                }
            }
        }
        // When fixed zero-seeded KV tensors are exclusively owned on a plugin
        // session (e.g. Qwen4 Drift Metal), keep their Arcs exclusively in
        // `self.past` so verify aliases KV in place instead of copying ~320 MiB
        // out of place, and retain non-aliased recurrent states via zero-copy
        // Arc::clone (safe because non-aliased outputs are never mutated in
        // place and shared_state_pool recycles only when the last Arc drops).
        let can_in_place_kv = self.has_plugin_fused
            && !self.has_request_static_inputs()
            && !self.has_eager_step_inputs()
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX;
        let mut in_place_kv = Vec::new();
        let mut retained_names = Vec::with_capacity(snapshot_names.len());
        for name in &snapshot_names {
            let tensor = self.past.get(name).with_context(|| {
                format!("state '{name}' is not materialized yet; snapshot it after a step")
            })?;
            let is_fixed_zero_kv = can_in_place_kv
                && self
                    .state_bindings
                    .get(name)
                    .is_some_and(|binding| binding.can_checkpoint_rows(tensor));
            if is_fixed_zero_kv {
                in_place_kv.push((name.clone(), Arc::as_ptr(tensor) as usize));
            } else {
                retained_names.push(name.clone());
            }
        }
        let share_all_retained = !in_place_kv.is_empty();
        let mut host = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            retained_names.iter().map(|name| {
                let tensor = &self.past[name];
                Ok((
                    name.as_str(),
                    tensor.shape.len(),
                    !(share_all_retained || self.share_fixed_kv_snapshot(name)),
                ))
            }),
        )?;
        for name in &retained_names {
            let tensor = &self.past[name];
            if share_all_retained || self.share_fixed_kv_snapshot(name) {
                host.insert_shared(name, Arc::clone(tensor));
            } else {
                host.insert_owned(name, tensor.try_clone()?, tensor.shape.len())?;
            }
        }
        let host = host.finish()?;
        Ok(RecurrentStateSnapshot {
            len,
            conditioning_identity: self.conditioning_identity,
            host: Some(host),
            in_place_kv,
            device_scratch: None,
        })
    }

    /// Restore the bindings carried by a previously captured
    /// [`RecurrentStateSnapshot`], leaving growable attention KV and the
    /// logical length untouched. Used by [`Self::commit_recurrent_state_to_accepted`] between
    /// the KV rewind and the accepted-token re-advance.
    pub(crate) fn restore_recurrent_state(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_partial_snapshot_context(snapshot.conditioning_identity)?;
        if let Some(device_scratch) = &snapshot.device_scratch {
            let cuda = self.cuda.as_mut().context(
                "recurrent snapshot targets the CUDA fixed-state bindings but this session has no CUDA state",
            )?;
            cuda.restore_fixed_states_device(device_scratch)?;
            return Ok(());
        }
        if !snapshot.in_place_kv.is_empty() {
            self.restore_in_place_recurrent_snapshot(snapshot, snapshot.len)?;
            self.last_verify_traces = None;
            return Ok(());
        }
        if let Some(host) = &snapshot.host {
            for name in host.keys() {
                anyhow::ensure!(
                    self.past.contains_key(name),
                    "native state '{name}' is not materialized; cannot restore snapshot"
                );
            }
            let mut restored = PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                self.past.iter().map(|(name, tensor)| {
                    Ok((
                        name.as_str(),
                        tensor.shape.len(),
                        host.contains_key(name) && !self.share_fixed_kv_snapshot(name),
                    ))
                }),
            )?;
            for (name, tensor) in &self.past {
                if let Some(saved) = host.get(name) {
                    if self.share_fixed_kv_snapshot(name) {
                        restored.insert_shared(name, Arc::clone(saved));
                    } else {
                        restored.insert_owned(name, saved.try_clone()?, saved.shape.len())?;
                    }
                } else {
                    restored.insert_shared(name, Arc::clone(tensor));
                }
            }
            self.past = restored.finish()?;
            self.kv_dirty_rows = usize::MAX;
            return Ok(());
        }
        bail!("recurrent snapshot carried neither host nor device state");
    }

    pub(super) fn stage_host_state_restore(
        &self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<NativePastMap> {
        let host = snapshot
            .host
            .as_ref()
            .context("host state restore requires a host recurrent snapshot")?;
        if target_len > self.current_len {
            bail!(
                "cannot restore native state forward from {} to {target_len}",
                self.current_len
            );
        }
        let mut state_names = self.recurrent_past_names();
        if !self.compressed_state.is_empty() {
            state_names.extend(self.compressed_state.state_past_names().cloned());
        }
        let snapshot_names = host.keys().cloned().collect::<HashSet<_>>();
        if snapshot_names != state_names {
            let mut missing = state_names
                .difference(&snapshot_names)
                .cloned()
                .collect::<Vec<_>>();
            let mut extra = snapshot_names
                .difference(&state_names)
                .cloned()
                .collect::<Vec<_>>();
            missing.sort();
            extra.sort();
            bail!(
                "native state snapshot does not match the session's fixed-state bindings: \
                 missing {missing:?}, extra {extra:?}"
            );
        }

        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past
                .iter()
                .filter(|(name, _)| target_len > 0 || state_names.contains(*name))
                .map(|(name, tensor)| {
                    Ok((
                        name.as_str(),
                        tensor.shape.len(),
                        !self.share_fixed_kv_snapshot(name),
                    ))
                }),
        )?;

        if target_len > 0 {
            let mut dense_names = self
                .past
                .keys()
                .filter(|name| !state_names.contains(*name))
                .cloned()
                .collect::<Vec<_>>();
            dense_names.sort();
            for name in dense_names {
                let tensor = &self.past[&name];
                let axis = self
                    .state_bindings
                    .get(&name)
                    .and_then(|binding| binding.sequence_axis)
                    .or_else(|| tensor.shape.len().checked_sub(2))
                    .with_context(|| {
                        format!("native append state '{name}' has no declared sequence axis")
                    })?;
                let tensor = prefix_slice(
                    &tensor::host_tensors_for_session(&self.session)?,
                    tensor,
                    axis,
                    target_len,
                )
                .with_context(|| format!("stage native KV tensor '{name}' for rollback"))?;
                let rank = tensor.shape.len();
                next.insert_owned(&name, tensor, rank)?;
            }
        }

        let mut fixed_names = state_names.into_iter().collect::<Vec<_>>();
        fixed_names.sort();
        for (index, name) in fixed_names.into_iter().enumerate() {
            check_host_fixed_restore_stage(index, &name)?;
            if !self.past.contains_key(&name) {
                bail!("native state '{name}' is not materialized; cannot restore snapshot");
            }
            if self.share_fixed_kv_snapshot(&name) {
                next.insert_shared(&name, Arc::clone(&host[&name]));
                continue;
            }
            let tensor = host[&name]
                .try_clone()
                .map_err(anyhow::Error::from)
                .with_context(|| {
                    format!("stage fixed native state '{name}' for atomic rollback")
                })?;
            let rank = tensor.shape.len();
            next.insert_owned(&name, tensor, rank)?;
        }
        next.finish()
    }

    /// Restore an exact transaction boundary while bypassing the public bare
    /// rewind refusal for non-prefix-sliceable state. The caller must hold the
    /// snapshot taken at `target_len`. Host dense KV and fixed state are built
    /// into one replacement map before publication. CUDA journals the current
    /// mask, lengths, and fixed bindings, then restores that journal on any
    /// failed device operation before returning the initiating error.
    pub(crate) fn restore_state_snapshot_at(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<()> {
        self.ensure_partial_snapshot_context(snapshot.conditioning_identity)?;
        if snapshot.len != target_len {
            bail!(
                "native state snapshot length {} does not match restore target {target_len}",
                snapshot.len
            );
        }
        if let Some(device_scratch) = &snapshot.device_scratch {
            let state = self.cuda.as_mut().context(
                "recurrent snapshot targets the CUDA fixed-state bindings but this session has no CUDA state",
            )?;
            let retain = state.retain_graph_on_rewind
                || (state.retain_decode_graph_across_spec && target_len != 0);
            if target_len == 0 {
                self.session
                    .reset_program_graph(nxrt_session::ProgramTarget::Verify)?;
                state.reset_verify_graph_phase();
            }
            state.restore_fixed_states_and_rewind(
                device_scratch,
                target_len,
                &mut self.session,
                !retain,
            )?;
            self.current_len = target_len;
            return Ok(());
        }
        if !snapshot.in_place_kv.is_empty() {
            self.restore_in_place_recurrent_snapshot(snapshot, target_len)?;
            self.last_verify_traces = None;
            if target_len == 0 {
                self.last_conditioning = None;
                self.last_mtp_hidden = None;
                self.last_tap_features = None;
            }
            return Ok(());
        }
        let restored = self.stage_host_state_restore(snapshot, target_len)?;
        self.past = restored;
        self.current_len = target_len;
        self.kv_dirty_rows = usize::MAX;
        self.last_verify_traces = None;
        if target_len == 0 {
            self.last_conditioning = None;
            self.last_mtp_hidden = None;
            self.last_tap_features = None;
        }
        Ok(())
    }

    pub(super) fn zero_in_place_kv_tail(
        entries: &mut HashMap<String, Arc<past_state::NativePastTensor>>,
        in_place_kv: &[(String, usize)],
        keep_len: usize,
        dirty_rows: usize,
        cpu_kv: Option<&mut DecodeCpuKvState>,
    ) -> anyhow::Result<()> {
        for (name, expected_ptr) in in_place_kv {
            let owner = entries.get_mut(name).with_context(|| {
                format!("Native Host in-place rollback missing fixed KV '{name}'")
            })?;
            anyhow::ensure!(
                Arc::as_ptr(owner) as usize == *expected_ptr,
                "Native Host in-place KV '{name}' backing changed before rollback"
            );
            let tensor = Arc::get_mut(owner)
                .and_then(past_state::NativePastTensor::ready_mut)
                .with_context(|| {
                    format!("Native Host in-place KV '{name}' is not exclusively writable")
                })?;
            anyhow::ensure!(
                cpu::prepare_fixed_kv_clear(tensor, keep_len, dirty_rows).is_some(),
                "Native Host in-place KV '{name}' lost contiguous writable storage"
            );
        }
        // Commit the optional CPU cursor only after validating every owner
        // and before the infallible writes to the replacement map.
        if let Some(cpu) = cpu_kv {
            cpu.set_logical_len(keep_len)?;
        }
        for (name, _) in in_place_kv {
            let tensor = Arc::get_mut(entries.get_mut(name).expect("validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("validated");
            let clear = cpu::prepare_fixed_kv_clear(tensor, keep_len, dirty_rows)
                .expect("validated fixed KV");
            clear();
        }
        Ok(())
    }

    pub(super) fn restore_in_place_recurrent_snapshot(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<()> {
        let host = snapshot
            .host
            .as_ref()
            .context("in-place recurrent restore requires retained host states")?;
        anyhow::ensure!(
            target_len <= self.current_len,
            "cannot restore native state forward from {} to {target_len}",
            self.current_len
        );
        let dirty_rows = self.kv_dirty_rows;
        let entries = self
            .past
            .exclusive_entries()
            .context("Native Host in-place verify rollback requires exclusive past entries")?;
        for name in host.keys() {
            anyhow::ensure!(
                entries.contains_key(name),
                "Native Host in-place verify rollback missing state '{name}'"
            );
        }
        Self::zero_in_place_kv_tail(entries, &snapshot.in_place_kv, target_len, dirty_rows, None)?;
        for (name, saved) in host {
            entries.insert(name.clone(), Arc::clone(saved));
        }
        self.current_len = target_len;
        self.kv_dirty_rows = target_len;
        Ok(())
    }
}
