use super::*;

impl DecodeCpuKvState {
    /// Build persistent fixed-stride CPU KV bindings for every growable
    /// `pkg.nxrt._private::StorageAttention` KV pair in a pure-attention or
    /// hybrid decoder. Non-append states (recurrent ShortConv, bounded SWA
    /// caches) remain in `self.past` and continue to flow normally.
    pub(crate) fn new_storage_attention(
        session: &mut InferenceSession,
        present_to_past: &HashMap<String, String>,
        state_bindings: &state_bindings::NativeStateBindings,
        max_len: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Option<Self>> {
        let initial_cap = max_len.clamp(1, 512);
        let eligible =
            eligible_storage_attention_kv_pairs(session.graph(), present_to_past, state_bindings);
        if eligible.is_empty() {
            return Ok(None);
        }
        let mut pairs = Vec::with_capacity(eligible.len());
        for (present, past) in eligible {
            let Some(past_meta) = session.inputs().iter().find(|meta| meta.name == past) else {
                continue;
            };
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            if CpuKvBindingGeometry::resolve(past_meta, present_meta, initial_cap).is_ok() {
                pairs.push((present, past));
            }
        }
        if pairs.is_empty() {
            return Ok(None);
        }
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        let count = pairs.len();
        let names = pairs
            .iter()
            .try_fold(0usize, |sum, (present, past)| {
                sum.checked_add(present.len())?.checked_add(past.len())
            })
            .context("Native CPU StorageAttention KV name inventory overflows")?;
        let slot = std::mem::size_of::<DeviceIoBinding>()
            + std::mem::size_of::<Option<crate::ProcessorExternalAdmission>>()
            + 2 * std::mem::size_of::<(String, String)>();
        let state_bound = count
            .checked_mul(slot)
            .and_then(|v| v.checked_add(names.checked_mul(2)?))
            .context("Native CPU StorageAttention KV container inventory overflows")?;
        let mut state_metadata = admit_cpu_metadata(metadata_scope, state_bound)?;
        let mut binding_metadata = Vec::with_capacity(count);
        let mut bound_pairs = Vec::with_capacity(count);
        let mut bindings = Vec::with_capacity(count);
        for (present, past) in pairs {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            let geometry = CpuKvBindingGeometry::resolve(past_meta, present_meta, initial_cap)
                .map_err(|reason| {
                    anyhow::anyhow!(
                        "validated CPU StorageAttention KV geometry changed during binding construction ({reason})"
                    )
                })?;
            let mut descriptor = admit_cpu_metadata(
                metadata_scope,
                binding_metadata_bound(&past, &present, geometry.physical.len())?,
            )?;
            let physical_shape = geometry.physical.to_vec();
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            let binding = session.allocate_device_binding_fixed_strides(
                past.clone(),
                present.clone(),
                past_meta.dtype,
                physical_shape,
                logical_shape,
            )?;
            audit_cpu_metadata(
                &mut descriptor,
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?;
            bindings.push(binding);
            binding_metadata.push(descriptor);
            bound_pairs.push((present, past));
        }
        let actual = Self::container_descriptor_bytes(&bindings, &bound_pairs, &binding_metadata)?;
        audit_cpu_metadata(&mut state_metadata, actual)?;
        tracing::debug!(
            kv_pairs = bound_pairs.len(),
            initial_cap,
            "enabled fixed-stride in-place CPU KV cache for StorageAttention"
        );
        Ok(Some(Self {
            bindings,
            pairs: bound_pairs,
            max_len: initial_cap,
            logical_len: 0,
            binding_metadata,
            state_metadata,
            metadata_scope: metadata_scope.cloned(),
        }))
    }

    /// Build persistent CPU KV bindings, or `Ok(None)` when the model is not
    /// eligible for the in-place path (any KV input that is not rank-4
    /// f32/f16/bf16 with matching present/past dtypes, static head geometry,
    /// and exclusive `com.microsoft::GroupQueryAttention` past/present
    /// consumers). `present_to_past` must contain only growable attention KV
    /// pairs — recurrent state pairs are handled by the host copy path and
    /// their presence disables this fast path upstream.
    pub(crate) fn new(
        session: &mut InferenceSession,
        present_to_past: &HashMap<String, String>,
        max_len: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Option<Self>> {
        // Optional in-place eligibility reads the declared inventory without
        // allocating or consuming capacity for a profile that cannot be used.
        if let Err(reason) = all_pasts_consumed_by_gqa(session.graph(), present_to_past) {
            tracing::debug!(
                kv_pairs = present_to_past.len(),
                reason = %reason,
                "declining native CPU in-place KV cache"
            );
            return Ok(None);
        }
        for (present, past) in present_to_past {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| &meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| &meta.name == present);
            if let Err(reason) = CpuKvBindingGeometry::resolve(past_meta, present_meta, max_len) {
                tracing::debug!(
                    past = %past,
                    present = %present,
                    reason = %reason,
                    "declining native CPU in-place KV cache"
                );
                return Ok(None);
            }
        }
        let count = present_to_past.len();
        let names = present_to_past
            .iter()
            .try_fold(0usize, |sum, (present, past)| {
                sum.checked_add(present.len())?.checked_add(past.len())
            })
            .context("Native CPU KV name inventory overflows; reduce the binding inventory")?;
        let slot = std::mem::size_of::<DeviceIoBinding>()
            + std::mem::size_of::<Option<crate::ProcessorExternalAdmission>>()
            + 2 * std::mem::size_of::<(String, String)>();
        let state_bound = count
            .checked_mul(slot)
            .and_then(|v| v.checked_add(names.checked_mul(2)?))
            .context("Native CPU KV container inventory overflows; reduce the binding inventory")?;
        let mut state_metadata = admit_cpu_metadata(metadata_scope, state_bound)?;
        let mut pairs = present_to_past
            .iter()
            .map(|(present, past)| (present.clone(), past.clone()))
            .collect::<Vec<_>>();
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        let mut binding_metadata = Vec::with_capacity(count);
        let mut bound_pairs = Vec::with_capacity(pairs.len());
        let mut bindings = Vec::with_capacity(pairs.len());
        for (present, past) in pairs {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            let geometry = CpuKvBindingGeometry::resolve(past_meta, present_meta, max_len)
                .map_err(|reason| anyhow::anyhow!("validated CPU KV geometry changed during binding construction ({reason}); retain immutable graph I/O metadata"))?;
            let mut descriptor = admit_cpu_metadata(
                metadata_scope,
                binding_metadata_bound(&past, &present, geometry.physical.len())?,
            )?;
            let physical_shape = geometry.physical.to_vec();
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            let binding = session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                past_meta.dtype,
                physical_shape,
                logical_shape,
            )?;
            audit_cpu_metadata(
                &mut descriptor,
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?;
            bindings.push(binding);
            binding_metadata.push(descriptor);
            bound_pairs.push((present, past));
        }
        if bindings.is_empty() {
            return Ok(None);
        }
        let actual = Self::container_descriptor_bytes(&bindings, &bound_pairs, &binding_metadata)?;
        audit_cpu_metadata(&mut state_metadata, actual)?;
        Ok(Some(Self {
            bindings,
            pairs: bound_pairs,
            max_len,
            logical_len: 0,
            binding_metadata,
            state_metadata,
            metadata_scope: metadata_scope.cloned(),
        }))
    }

    /// Grow every KV binding so the cache can hold at least `needed` positions,
    /// preserving the first `live` positions already written.
    ///
    /// Capacity is the *third* axis of a `[B, H, capacity, Dh]` cache, not the
    /// outermost one, so a larger capacity relocates every head: head `i` starts
    /// at `i * capacity * Dh`. The live prefix is therefore carried over as one
    /// contiguous run per `(batch, head)` block rather than a single memcpy, and
    /// the trailing slots of each block are left untouched because only the
    /// first `logical_len` rows of a block are ever read back.
    ///
    /// Growth doubles (bounded below by `needed`), so re-binding is amortised
    /// O(1) per token and a decode that runs to length `n` copies O(n) rows in
    /// total rather than O(n) per step. Old binding, owned live-row staging
    /// and replacement coexist until the copy succeeds; all retain their owners.
    ///
    /// `live` is the caller's history length, which is expected to equal
    /// `self.logical_len`; it is passed explicitly rather than read from the
    /// field so the rows actually preserved are the caller's decision, and
    /// clamped so a stale value cannot read past the buffer it is leaving.
    ///
    /// On failure no binding is replaced and `max_len` stays at the old value,
    /// so every K/V pair keeps identical physical capacity and GQA never sees
    /// mismatched extents after a failed grow or restore.
    pub(crate) fn grow_to(
        &mut self,
        session: &InferenceSession,
        needed: usize,
        live: usize,
    ) -> anyhow::Result<()> {
        if needed <= self.max_len {
            return Ok(());
        }
        let new_max = needed.max(self.max_len.saturating_mul(2));
        let live = live.min(self.max_len);
        // Stage every replacement before publishing any of them so a mid-loop
        // allocation failure leaves all live K/V bindings at identical capacity.
        let mut staged: Vec<(
            usize,
            DeviceIoBinding,
            Option<crate::ProcessorExternalAdmission>,
        )> = Vec::with_capacity(self.bindings.len());
        for (index, binding) in self.bindings.iter_mut().enumerate() {
            if binding.physical_shape()[2] >= new_max {
                continue;
            }
            let (replacement, metadata) = Self::regrow(
                session,
                binding,
                &self.pairs[index],
                new_max,
                live,
                self.metadata_scope.as_ref(),
            )?;
            staged.push((index, replacement, metadata));
        }
        for (index, replacement, metadata) in staged {
            self.bindings[index] = replacement;
            self.binding_metadata[index] = metadata;
        }
        self.max_len = new_max;
        Ok(())
    }

    /// Re-bind one KV pair at `capacity`, carrying its first `live` rows over.
    pub(super) fn regrow(
        session: &InferenceSession,
        binding: &mut DeviceIoBinding,
        (present, past): &(String, String),
        capacity: usize,
        live: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<(DeviceIoBinding, Option<crate::ProcessorExternalAdmission>)> {
        let mut metadata = admit_cpu_metadata(
            metadata_scope,
            binding_metadata_bound(past, present, binding.physical_shape().len())?,
        )?;
        // Staging shapes and the OwnedHostArray byte shape are temporary,
        // separately admitted and retained until their backing is dropped.
        let _scratch = admit_cpu_metadata(metadata_scope, std::mem::size_of::<usize>())?;
        let physical = binding.physical_shape().to_vec();
        let dtype = binding.dtype;
        let row_bytes = physical[3] * dtype.byte_size();
        // Both the old binding and owned live-row staging remain funded
        // while the replacement is admitted and filled.
        let carried = PendingCpuKvRows::new(CpuKvSnapshotRows::capture(
            &session.host_tensor_allocator()?,
            binding,
            live,
            super::super::NativeSnapshotPurpose::Independent,
        )?);
        let mut grown_physical = physical;
        grown_physical[2] = capacity;
        let mut logical = grown_physical.clone();
        logical[2] = live;
        let mut grown = if binding.fixed_physical_strides() {
            session.allocate_device_binding_fixed_strides(
                past.clone(),
                present.clone(),
                dtype,
                grown_physical,
                logical,
            )?
        } else {
            session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                dtype,
                grown_physical,
                logical,
            )?
        };
        for (block, rows) in carried.iter().enumerate() {
            grown.write_bytes(block_offset(block, capacity, row_bytes), rows)?;
        }
        audit_cpu_metadata(
            &mut metadata,
            grown
                .descriptor_capacity_bytes()
                .context("grown Native CPU KV descriptor capacity overflows")?,
        )?;
        Ok((grown, metadata))
    }

    /// Assemble a state directly from already-allocated bindings.
    ///
    /// Test-only: [`Self::new`] additionally requires a GQA-shaped graph, and
    /// the growth logic is independent of how the bindings were obtained.
    #[cfg(test)]
    pub(crate) fn from_parts_for_test(
        bindings: Vec<DeviceIoBinding>,
        pairs: Vec<(String, String)>,
        max_len: usize,
        logical_len: usize,
    ) -> Self {
        let binding_metadata = (0..bindings.len()).map(|_| None).collect();
        Self {
            bindings,
            pairs,
            max_len,
            logical_len,
            binding_metadata,
            state_metadata: None,
            metadata_scope: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn binding_for_test(&mut self, index: usize) -> &mut DeviceIoBinding {
        &mut self.bindings[index]
    }

    /// Validate that every KV binding can adopt logical length `len` without
    /// mutating any binding.
    pub(crate) fn validate_logical_len(&self, len: usize) -> anyhow::Result<()> {
        for binding in &self.bindings {
            binding.validate_logical_axis(2, len)?;
        }
        Ok(())
    }

    /// Advance every KV binding's logical sequence length to `len`, exposing the
    /// freshly-appended rows to the next step's consumers.
    pub(crate) fn set_logical_len(&mut self, len: usize) -> anyhow::Result<()> {
        self.validate_logical_len(len)?;
        for binding in &mut self.bindings {
            binding.set_logical_axis(2, len)?;
        }
        self.logical_len = len;
        Ok(())
    }
}
