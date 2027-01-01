use super::*;

impl NativeDecodeSession {
    pub(super) fn validate_routed_positions<'a>(
        &self,
        source: &'a Tensor,
        input_len: usize,
    ) -> anyhow::Result<&'a [u8]> {
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        let expected = if self.position_rank == 1 {
            vec![1, input_len]
        } else {
            vec![self.position_rank, 1, input_len]
        };
        anyhow::ensure!(
            source.shape == expected
                && source.device().is_host_accessible()
                && source.layout.is_contiguous(&source.shape)
                && matches!(source.dtype, DataType::Int32 | DataType::Int64),
            "Native routed position input '{name}' has dtype {:?}, shape {:?}, device {:?}; require contiguous Host Int32/Int64 coordinates with shape {expected:?}",
            source.dtype,
            source.shape,
            source.device()
        );
        let bytes = source.try_as_host_bytes().with_context(||
            format!("read Native routed position input '{name}' {:?} shape {expected:?}; supply complete Host coordinate backing", source.dtype))?;
        let required_bytes = nxrt_ir::checked_expected_bytes(source.dtype, &expected)
            .with_context(|| format!("Native routed position input '{name}' {:?} shape {expected:?} byte extent overflows", source.dtype))?;
        anyhow::ensure!(
            bytes.len() == required_bytes,
            "Native routed position input '{name}' {:?} shape {expected:?} has {} payload bytes, required {required_bytes}; supply complete contiguous coordinate backing",
            source.dtype,
            bytes.len()
        );
        Ok(bytes)
    }

    /// Bind exactly the requested graph outputs before the first forward.
    /// Neither model family nor layer count determines this inventory.
    pub(crate) fn declare_conditioning_outputs(&mut self, names: &[String]) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.current_len == 0 && self.last_conditioning.is_none(),
            "Native conditioning bindings cannot change after a forward; declare target feature outputs before starting a session"
        );
        let mut bindings: Vec<String> = self.hidden_output.iter().cloned().collect();
        for (index, name) in names.iter().enumerate() {
            anyhow::ensure!(
                !name.is_empty() && !names[..index].contains(name),
                "Native conditioning output '{name}' is empty or duplicated; declare each target graph output once"
            );
            anyhow::ensure!(
                name != &self.logits && !self.present_to_past.contains_key(name),
                "Native conditioning output '{name}' overlaps logits or mutable state; declare an independent graph feature output"
            );
            let output = self.session.outputs().iter().find(|output| output.name == *name)
                .with_context(|| format!("Native conditioning output '{name}' is not a declared graph output; export it explicitly"))?;
            anyhow::ensure!(
                matches!(
                    output.dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ),
                "Native conditioning output '{name}' has unsupported dtype {:?}; export floating features",
                output.dtype
            );
            if !bindings.contains(name) {
                bindings.push(name.clone());
            }
        }
        anyhow::ensure!(
            self.cuda.is_none() || bindings.len() <= 1,
            "Native CUDA conditioning currently exposes one declared auxiliary output; select Native CPU for multiple target features"
        );
        self.conditioning_outputs = bindings.into();
        Ok(())
    }

    pub(crate) fn conditioning_output(&self, name: &str) -> Option<&[f32]> {
        self.last_conditioning.as_ref()?.get(name)
    }

    pub(super) fn validate_conditioning_snapshot(
        &self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        match &snapshot.last_conditioning {
            Some(outputs) => anyhow::ensure!(
                outputs.names().as_ref() == self.conditioning_outputs.as_ref(),
                "Native conditioning snapshot binding inventory differs from this executor; restore its original target output configuration"
            ),
            None => anyhow::ensure!(
                snapshot.len == 0 || self.conditioning_outputs.is_empty(),
                "Native snapshot omitted conditioning outputs for an initialized prefix; restore an intact complete snapshot"
            ),
        }
        Ok(())
    }

    /// Last target hidden-state row produced by the most recent forward.
    pub(crate) fn primary_conditioning(&self) -> Option<&[f32]> {
        self.last_conditioning
            .as_ref()?
            .get(self.hidden_output.as_deref()?)
    }

    pub fn cuda_kv_debug_stats(&self) -> Option<CudaKvDebugStats> {
        self.cuda
            .as_ref()
            .map(|state| state.debug_stats(&self.session))
    }

    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_hard_kv_len(&self) -> Option<usize> {
        self.cuda.as_ref().map(DecodeCudaState::hard_max_len)
    }

    /// Number of captured device-graph segments installed by the most recent
    /// capture on the main decode graph slot (1 = whole-subgraph capture that
    /// reaches the zero-host-work replay fast path; >=2 = a segmented capture
    /// whose replay must interleave eager seam-node execution every step). This
    /// is the batch-decode `M>=2` cliff signal: batch=1 typically captures as a
    /// single graph while `M>=2` fragments into segments.
    pub fn captured_graph_segment_count(&self) -> usize {
        self.session.captured_graph_segment_count()
    }

    /// One `op_type[seam_reason]xN` summary per eager seam node that split the
    /// most recent segmented capture on the main decode graph slot — the root
    /// cause of a `>1`-segment graph. Empty for a whole-subgraph capture.
    pub fn captured_graph_seam_summary(&self) -> Option<String> {
        let mut counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for decline in self.session.capture_segmentation() {
            let seam = decline
                .seam_reason
                .map(|reason| format!("{reason:?}"))
                .unwrap_or_else(|| "graph".to_string());
            *counts
                .entry(format!("{}[{}]", decline.op_type, seam))
                .or_default() += 1;
        }
        if counts.is_empty() {
            None
        } else {
            Some(
                counts
                    .into_iter()
                    .map(|(key, count)| format!("{key}x{count}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        }
    }

    pub fn cuda_graph_fallback_reason(&self) -> Option<&str> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_fallback_reason.as_deref())
    }

    /// Named decode-level predicate that declined CUDA graph capture, either
    /// before the first attempt or during the runtime capture audit.
    pub fn cuda_graph_decline_reason(&self) -> Option<&str> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_decline_reason.as_deref())
    }

    /// Structural reasons, if any, why CUDA graph capture was declined at
    /// binding time because an auxiliary graph output carries an unresolved
    /// symbolic dimension (not batch or query-seq) that cannot be collapsed to
    /// a fixed persistent device binding. Empty when every auxiliary output was
    /// statically bindable. Decode still runs eagerly when this is non-empty.
    pub fn cuda_auxiliary_bind_declines(&self) -> &[String] {
        self.cuda
            .as_ref()
            .map(|state| state.auxiliary_bind_declines.as_slice())
            .unwrap_or(&[])
    }

    /// Structured reasons from the most recent CUDA graph fallback.
    pub fn cuda_graph_fallback_report(&self) -> Option<&CaptureDeclineReport> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_fallback_report.as_ref())
    }

    /// Attach the shared runtime trace context used for capture-fallback events
    /// and per-op executor spans (kernel-variant + capture-rejection reasons).
    pub fn set_trace_context(&mut self, trace: TraceContext) {
        self.session.set_trace_context(trace.clone());
        self.trace = trace;
    }

    /// Bytes of fixed-size recurrent state this decoder keeps, and the tier they
    /// live on.
    ///
    /// Zero for a decoder with no recurrent layers, which is most of them, and
    /// not a failure.
    ///
    /// One instance, not one per concurrent sequence. Native decode runs a
    /// single serialized session: other sequences retain tokens and are
    /// re-prefilled rather than each holding a live state tensor, so multiplying
    /// by the scheduler's batch size would reserve up to 32x memory that is
    /// never allocated and refuse models that fit.
    ///
    /// The tier comes from where the state actually is rather than from the
    /// caller. On the CPU backend it is built through `shared_cpu_ep()` and is
    /// host memory; a CUDA session's fixed-state bindings genuinely occupy the
    /// device. Charging the wrong one is the same class of mistake as the KV
    /// pool being charged to `Device` in the pipeline while the engine charged
    /// it to `Host`.
    /// How many recurrent-state instances physically exist at once.
    ///
    /// One: native decode runs a single serialized session, and other sequences
    /// retain tokens and are re-prefilled rather than each holding a live state
    /// tensor.
    ///
    /// Explicit rather than a bare `1` in the arithmetic, because the number
    /// that belongs here is *how many rows exist*, not *how many sequences the
    /// scheduler admits*. Reserving `max_batch_size` of them over-counts by up
    /// to 32x against memory that is never allocated, which is what the first
    /// version of this did. If native decode later keeps several rows live,
    /// this is the one place to change, and the caller's arithmetic stays right.
    pub fn concurrent_state_rows(&self) -> usize {
        1
    }

    pub fn recurrent_state_reservation(&self) -> anyhow::Result<(u64, nxrt_memory_api::Tier)> {
        let specialized = self
            .present_to_past
            .iter()
            .filter(|(_, past)| self.state_bindings.get(past).is_none())
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect();
        let per_row = self.state_bindings.payload_bytes(false, 0)?.saturating_add(
            crate::native_decode::tensor::recurrent_state_bytes_per_sequence(
                &self.session,
                &specialized,
            )?,
        );
        let bytes = per_row.saturating_mul(self.concurrent_state_rows() as u64);
        let tier = if self.session.device_id().is_host_accessible() {
            nxrt_memory_api::Tier::Host
        } else {
            nxrt_memory_api::Tier::Device
        };
        Ok((bytes, tier))
    }

    /// Whether this session's execution provider commits device memory as it
    /// is used rather than when it is requested.
    ///
    /// Decides whether a worst-case figure -- KV at the model's full context,
    /// for instance -- has to be *held* or merely *checked*.
    pub fn commits_on_demand(&self) -> bool {
        self.session.commits_on_demand()
    }

    /// Bytes of KV this session's past/present tensors hold at full context,
    /// with the tier they are actually allocated on.
    ///
    /// The native path's page table is bookkeeping only, so unlike the ONNX
    /// Runtime path there is no pool whose construction leases the KV. Without
    /// this the ledger's largest per-sequence cost is simply missing, and every
    /// consumer that reads a tier total -- admission, the profile breakdown, a
    /// third-party governor deciding whether to grant -- works from a number
    /// that is low by an unknown amount.
    pub fn kv_reservation(
        &self,
        max_context: usize,
    ) -> anyhow::Result<(u64, nxrt_memory_api::Tier)> {
        let specialized = self
            .present_to_past
            .iter()
            .filter(|(_, past)| self.state_bindings.get(past).is_none())
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect();
        let bytes = self
            .state_bindings
            .payload_bytes(true, max_context)?
            .saturating_add(crate::native_decode::tensor::kv_cache_bytes_per_sequence(
                &self.session,
                &specialized,
                &self.compressed_state,
                max_context,
            )?);
        // Same reasoning as `recurrent_state_reservation`: where these live is a
        // fact about the running system, not about the holder. A CPU EP session
        // holds them in host memory.
        let tier = if self.session.device_id().is_host_accessible() {
            nxrt_memory_api::Tier::Host
        } else {
            nxrt_memory_api::Tier::Device
        };
        Ok((bytes, tier))
    }

    /// Place any long-lived device memory this session's provider holds under
    /// `governor`.
    ///
    /// The execution provider is built before the engine's governor exists, so
    /// a provider that keeps a standing pool -- the CUDA weight-residency cache
    /// is the one that does -- sizes it for itself. Until this is called that
    /// size is a second claim on memory the governor is already dividing up, and
    /// neither side can see the other.
    ///
    /// Returns the bytes now governed; zero means the provider holds no standing
    /// pool, which is the common case and not a failure.
    pub fn adopt_memory_governor(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryAuthority,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> anyhow::Result<u64> {
        Ok(self.session.adopt_memory_governor(governor, tier, holder)?)
    }

    /// Resize a provider-owned weight-residency budget before governor adoption.
    ///
    /// The native CUDA loader initially knows only the explicit VRAM limit. Once
    /// the session has loaded, it can size KV/recurrent state and leave those
    /// bytes out of the weight budget instead of reproducing #712 by letting
    /// weights consume the whole ceiling.
    pub fn set_weight_residency_budget(&self, budget_bytes: u64) -> anyhow::Result<Option<u64>> {
        Ok(self.session.set_weight_residency_budget(budget_bytes)?)
    }

    /// Largest set of lazy weights one native executor node may need resident
    /// at the same time.
    pub fn max_lazy_weight_working_set_bytes(&self) -> u64 {
        self.session.max_lazy_weight_working_set_bytes()
    }

    /// Dormant option (c) bring-up control (WP4): arm the padded single M=maxK
    /// captured verify graph and retain the captured graph across `rewind`. No-op
    /// on non-CUDA sessions. Not wired into any live decode path yet; exercised
    /// only by the option-(c) rewind-correctness tests.
    #[cfg(test)]
    pub(crate) fn configure_padded_verify_capture(&mut self, max_query_rows: usize) {
        if let Some(state) = self.cuda.as_mut() {
            state.configure_padded_verify_capture(max_query_rows);
        }
    }

    /// Toggle the option (c) "rewind retains the captured graph" guard directly.
    /// Dormant: bring-up / correctness tests only.
    #[cfg(test)]
    pub(crate) fn set_retain_graph_on_rewind(&mut self, retain: bool) {
        if let Some(state) = self.cuda.as_mut() {
            state.set_retain_graph_on_rewind(retain);
        }
    }

    /// Fixed query-row capacity of the dormant padded verify capture, or `None`.
    #[cfg(test)]
    pub(crate) fn padded_query_capacity(&self) -> Option<usize> {
        self.cuda
            .as_ref()
            .and_then(DecodeCudaState::padded_query_capacity)
    }

    pub fn decode(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        <Self as DecodeBackend>::decode(self, token_ids, past_len)
    }

    /// Run one step for next-token sampling. A decoder with a declared logits
    /// index port evaluates only its final vocabulary projection row.
    pub fn decode_next_logits(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_next_logits_with_step_inputs(token_ids, past_len, &[])
    }

    /// Whether this decoder carries destructive recurrent/conv state (a hybrid
    /// GDN + attention model). Exposed for diagnostics (e.g. `verify_logits_probe`)
    /// so a caller that rewinds the attention KV can also restore the recurrent
    /// state to the correct committed boundary before an eager verify forward,
    /// exactly as the speculative driver does around a draft window.
    pub fn has_recurrent_state_public(&self) -> bool {
        self.has_recurrent_state()
    }

    /// Snapshot the non-prefix-sliceable state at the current committed
    /// length. The opaque handle includes recurrent state and fixed KV where
    /// declared. See [`Self::snapshot_recurrent_state`].
    pub fn snapshot_recurrent_state_public(&mut self) -> anyhow::Result<NativeRecurrentSnapshot> {
        self.ensure_state_operation_supported(NativeStateOperation::Snapshot, None)?;
        Ok(NativeRecurrentSnapshot(self.snapshot_recurrent_state()?))
    }

    /// Restore the bindings carried by a [`NativeRecurrentSnapshot`].
    /// Growable attention KV and the logical length retain their current
    /// values. See [`Self::restore_recurrent_state`].
    pub fn restore_recurrent_state_public(
        &mut self,
        snapshot: &NativeRecurrentSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_state_operation_supported(NativeStateOperation::Restore, Some(snapshot.0.len))?;
        self.restore_recurrent_state(&snapshot.0)
    }

    /// Speculative rollback for a recurrent decoder: rewind dense KV to
    /// `base_len`, restore snapshotted conv/SSM carries, then deterministically
    /// re-advance by `accepted_tokens`. Compressed-record groups that do not
    /// declare rollback support return [`NativeStateOperationRefusal`].
    pub fn rollback_recurrent_to_accepted(
        &mut self,
        snapshot: &NativeRecurrentSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        self.ensure_state_operation_supported(NativeStateOperation::Rollback, Some(base_len))?;
        self.commit_recurrent_state_to_accepted(&snapshot.0, base_len, accepted_tokens)
    }
}
