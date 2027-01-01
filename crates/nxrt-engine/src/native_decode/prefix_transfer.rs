use super::*;

impl NativeDecodeSession {
    pub(crate) fn prefill_prefix(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Prompt);
        if tokens.is_empty() {
            return Ok(());
        }
        let past_len = self.current_len;
        self.decode_argmax(tokens, past_len)?
            .context("native prefix prefill produced no argmax token")?;
        Ok(())
    }

    /// Whether this session keeps its self-attention KV as plain host tensors
    /// that can be read out for paged present-KV mirroring and re-seeded from a
    /// materialized paged prefix (GAP-3 Inc-C).
    ///
    /// True only for the host-resident *growable* CPU path: the CUDA
    /// (device-resident) and in-place CPU-KV (`GroupQueryAttention` append)
    /// stores do not expose a host present tensor here, and f16 / non-rank-4
    /// caches would not round-trip losslessly through the f32 paged store — both
    /// are deferred to Inc-D. Every declared KV past input must be a rank-4 f32
    /// cache (`[1, num_kv_heads, seq, head_dim]`).
    ///
    /// Hybrid recurrent decoders (conv/recurrent `fixed_state` alongside
    /// attention KV) are excluded: prefix mirroring restores only attention KV,
    /// but their unmasked recurrent/conv state is not reconstructed from a reused
    /// prefix, so a mirrored continuation would run a fresh-zero recurrent state
    /// against a reused attention prefix and silently emit wrong logits (#695).
    /// Gating the mirror off forces a full recompute for these models — correct,
    /// if slower — until per-prefix recurrent-state restore lands.
    #[allow(dead_code)]
    pub(crate) fn supports_host_kv_mirror(&self) -> bool {
        if self.cuda.is_some()
            || self.cpu_kv.is_some()
            || !self.compact_gqa.is_empty()
            || self.prefix_window.is_some()
            || self.kv_inputs.is_empty()
            || self.has_recurrent_state()
        {
            return false;
        }
        self.kv_inputs.iter().all(|name| {
            self.session
                .inputs()
                .iter()
                .find(|meta| &meta.name == name)
                .is_some_and(|meta| meta.dtype == DataType::Float32 && meta.shape.len() == 4)
        })
    }

    /// Whether this session keeps its self-attention KV **device-resident** in
    /// rank-4 CUDA bindings that can be read out for paged present-KV mirroring
    /// and re-seeded from a materialized paged prefix — `f32` (GAP-3 Inc-D) or
    /// `f16` (GAP-3 Inc-D.1).
    ///
    /// This is the device-resident counterpart of
    /// [`supports_host_kv_mirror`](Self::supports_host_kv_mirror): it lifts the
    /// Inc-C gate for a native CUDA decoder whose present-KV lives in device
    /// buffers, landing that KV in the *same* host f32 paged store via the same
    /// `extract_present_token` / `append_token_kv` geometry (a mechanical device
    /// read-out, [`DecodeCudaState::read_present_kv`]). f16 caches are widened to
    /// f32 with the same `half` convert ORT uses (bit-exact round-trip); `bf16`,
    /// non-rank-4, and in-place / CPU-resident caches stay gated to the non-paged
    /// fallback — no silent-wrong paged run.
    ///
    /// Hybrid recurrent decoders (conv/recurrent `fixed_state` alongside
    /// attention KV) are excluded for the same reason as the host path
    /// ([`supports_host_kv_mirror`](Self::supports_host_kv_mirror)): device
    /// prefix reuse (`DecodeCudaState::seed_prefix`) restores only attention KV,
    /// while the recurrent/conv state is reconstructed only on a full
    /// `rewind(0)`, so a mirrored continuation runs a fresh-zero recurrent state
    /// against a reused attention prefix and silently emits wrong logits (#695).
    #[allow(dead_code)]
    pub(crate) fn supports_device_kv_mirror(&self) -> bool {
        if self.kv_inputs.is_empty() || self.has_recurrent_state() {
            return false;
        }
        self.cuda
            .as_ref()
            .is_some_and(DecodeCudaState::kv_bindings_paged_rank4)
    }

    /// The most recent step's accumulated present KV for one self-attention past
    /// input, as a host f32 buffer plus the shape whose row-major strides address
    /// it, or `None` before any step ran / when the past input is unknown.
    ///
    /// Unifies the host-growable path (GAP-3 Inc-C — the growable host cache the
    /// CPU decode path leaves in `self.past`, returned with its compact
    /// `[1, num_kv_heads, total_len, head_dim]` shape) and the device-resident
    /// path (GAP-3 Inc-D — the capacity-padded CUDA binding, returned with its
    /// physical `[1, num_kv_heads, max_len, head_dim]` shape). In both cases the
    /// caller slices out the freshly-decoded tokens with the same
    /// `extract_present_token` geometry the ORT decoder uses, so all three paths
    /// mirror byte-identical pages.
    #[allow(dead_code)]
    pub(crate) fn present_kv(
        &mut self,
        past_name: &str,
    ) -> anyhow::Result<Option<(Vec<f32>, Vec<usize>)>> {
        if let Some(cuda) = self.cuda.as_mut() {
            return cuda.read_present_kv(past_name);
        }
        Ok(self.host_present_kv(past_name))
    }

    /// The most recent step's accumulated present KV for one self-attention past
    /// input, as a host f32 buffer plus its `[1, num_kv_heads, total_len,
    /// head_dim]` shape, or `None` before any step ran. Reads the growable host
    /// cache the CPU decode path leaves in `self.past` keyed by the past-input
    /// name; the caller slices out the freshly-decoded tokens with the same
    /// `extract_present_token` geometry the ORT decoder uses.
    #[allow(dead_code)]
    pub(crate) fn host_present_kv(&self, past_name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
        self.past
            .get(past_name)
            .map(|tensor| (tensor.to_vec_f32(), tensor.shape.clone()))
    }

    #[cfg(test)]
    pub(crate) fn host_state_bytes_for_test(&self, name: &str) -> anyhow::Result<&[u8]> {
        Ok(self
            .past
            .get(name)
            .with_context(|| format!("test fixture has not materialized state '{name}'"))?
            .try_as_host_bytes()?)
    }

    /// Seed the growable host KV cache from a materialized paged prefix so a
    /// later request that shares a prompt prefix resumes without recomputing it.
    ///
    /// `entries` are `(past_input_name, row_major_f32, shape)` triples the caller
    /// built from the paged cache with the same `[1, num_kv_heads, seq, head_dim]`
    /// layout the ORT decoder injects (`kv_bridge::past_shape`), so native and
    /// ORT prefix reuse are byte-identical. Only valid on the host-growable path
    /// (`supports_host_kv_mirror`).
    #[allow(dead_code)]
    pub(crate) fn seed_growable_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.compact_gqa.is_empty() && self.prefix_window.is_none(),
            "dense prefix seeding cannot restore compact Native CPU GQA; restore an exact retained window or reset and replay"
        );
        if self.cuda.is_some() || self.cpu_kv.is_some() {
            bail!(
                "native paged prefix reuse requires the host-growable KV path; this session keeps \
                 KV device-resident or in-place (Inc-D)"
            );
        }
        let allocator = tensor::host_tensors_for_session(&self.session)?;
        let mut staged = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past
                .iter()
                .filter(|(name, _)| !entries.iter().any(|(new_name, _, _)| new_name == *name))
                .map(|(name, value)| Ok((name.as_str(), value.shape.len(), false)))
                .chain(
                    entries
                        .iter()
                        .map(|(name, _, shape)| Ok((name.as_str(), shape.len(), true))),
                ),
        )?;
        for (name, value) in &self.past {
            if !entries.iter().any(|(new_name, _, _)| new_name == name) {
                staged.insert_shared(name, Arc::clone(value));
            }
        }
        for (name, data, shape) in entries {
            let tensor = allocator
                .from_f32(&shape, &data)
                .with_context(|| format!("seed native paged prefix KV '{name}'"))?;
            staged.insert_owned(&name, tensor, shape.len())?;
        }
        self.past = staged.finish()?;
        self.current_len = current_len;
        self.kv_dirty_rows = usize::MAX;
        Ok(())
    }

    /// Seed a materialized paged prefix into this session's KV state, dispatching
    /// to the host-growable path (GAP-3 Inc-C) or the device-resident CUDA path
    /// (GAP-3 Inc-D) by how the session keeps its KV. `entries` carry the same
    /// compact `[1, num_kv_heads, seq, head_dim]` layout for both paths, so
    /// native (host or device) and ORT prefix reuse stay byte-identical.
    #[allow(dead_code)]
    pub(crate) fn seed_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        if self.cuda.is_some() {
            return self.seed_device_kv(entries, current_len);
        }
        self.seed_growable_kv(entries, current_len)
    }

    /// Device-resident counterpart of [`seed_growable_kv`](Self::seed_growable_kv):
    /// write the shared prefix into the CUDA KV bindings, advance the mask/KV
    /// logical length, and commit `current_len` so the next step appends after it
    /// (GAP-3 Inc-D). The `&mut self.session` / `&mut self.cuda` split borrow lets
    /// the device seed grow the KV bucket if the prefix exceeds the current
    /// capacity, exactly as a decode step would.
    #[allow(dead_code)]
    pub(super) fn seed_device_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        let cuda = self
            .cuda
            .as_mut()
            .context("device paged prefix reuse requires a CUDA decode session")?;
        cuda.seed_prefix(&mut self.session, &entries, current_len)?;
        self.current_len = current_len;
        Ok(())
    }

    /// Build the per-step `position_ids` tensor for the half-open sequence range
    /// `[past_len, total_len)`, honoring the decoder's declared coordinate rank.
    ///
    /// A rank-1 (conventional) decoder yields `[1, S]`; a rank-N mrope decoder
    /// yields `[N, 1, S]` with every coordinate axis advancing linearly with the
    /// sequence position (the pure-text `linear_increment` continuation). The
    /// values use the same axis-major position formula as
    /// [`crate::decode::position_ids_from_starts`], written directly into admitted
    /// backing instead of first constructing an unowned payload vector.
    pub(super) fn build_step_positions(
        &self,
        past_len: usize,
        total_len: usize,
    ) -> anyhow::Result<Tensor> {
        let input_len = total_len
            .checked_sub(past_len)
            .context("position range end precedes its start")?;
        let absolute_start = i64::try_from(past_len).context("position id exceeds i64 range")?;
        let last_offset =
            i64::try_from(input_len.saturating_sub(1)).context("position offset exceeds i64")?;
        absolute_start
            .checked_add(last_offset)
            .context("position id overflow")?;
        let dims = if self.position_rank == 1 {
            vec![1, input_len]
        } else {
            vec![self.position_rank, 1, input_len]
        };
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        tensor::position_tensor_with(
            &tensor::host_tensors_for_session(&self.session)?,
            dims,
            self.position_dtype,
            name,
            absolute_start,
            absolute_start + last_offset,
            |index| absolute_start + (index % input_len) as i64,
        )
    }

    /// Routed coordinates have the same shape contract as generated positions.
    /// Preserve actual values; only a checked integer-width conversion is allowed.
    pub(super) fn build_routed_positions(
        &self,
        source: &Tensor,
        input_len: usize,
    ) -> anyhow::Result<Tensor> {
        let bytes = self.validate_routed_positions(source, input_len)?;
        if source.dtype == self.position_dtype {
            return tensor::copy_step_tensor(
                &tensor::host_tensors_for_session(&self.session)?,
                source,
            );
        }
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        let expected = source.shape.clone();
        let coordinate = |index: usize| -> i64 {
            if source.dtype == DataType::Int32 {
                i64::from(i32::from_le_bytes(
                    bytes[index * 4..index * 4 + 4]
                        .try_into()
                        .expect("validated tensor element"),
                ))
            } else {
                i64::from_le_bytes(
                    bytes[index * 8..index * 8 + 8]
                        .try_into()
                        .expect("validated tensor element"),
                )
            }
        };
        let count = nxrt_ir::checked_numel(&expected).with_context(|| {
            format!(
                "Native routed position input '{name}' shape {expected:?} element count overflows"
            )
        })?;
        // Scan the original backing before allocating conversion storage.
        let (mut lower, mut upper) = (0, 0);
        if count > 0 {
            lower = coordinate(0);
            upper = lower;
            for index in 1..count {
                let value = coordinate(index);
                lower = lower.min(value);
                upper = upper.max(value);
            }
        }
        tensor::position_tensor_with(
            &tensor::host_tensors_for_session(&self.session)?,
            expected,
            self.position_dtype,
            name,
            lower,
            upper,
            coordinate,
        )
    }
}
