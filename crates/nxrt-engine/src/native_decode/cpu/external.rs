use super::*;

impl NativeDecodeSession {
    /// Execute a fixed-shape native plugin decoder with caller-owned KV state.
    ///
    /// All present ports must be bound. For a nonempty prefix, all past ports
    /// must also be bound. The caller advances its prefix and retains the
    /// buffers on success. This entry point leaves the decoder's internal KV
    /// history empty and can reuse the compiled executor with another prefix
    /// matching its input shape. Discard the output buffers if the step fails.
    ///
    /// # Safety
    /// All bound allocations must belong to the selected device and context.
    /// The plugin must finish accessing them before returning even on failure.
    pub unsafe fn decode_with_external_kv(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        kv: &mut [nxrt_session::ExternalTensorBinding<'_>],
    ) -> anyhow::Result<(LogitsBatch, Vec<nxrt_session::DeviceBindingTransferStats>)> {
        anyhow::ensure!(
            !token_ids.is_empty(),
            "external KV decode requires at least one token"
        );
        anyhow::ensure!(
            self.has_plugin_fused
                && self.cuda.is_none()
                && self.cpu_kv.is_none()
                && self.current_len == 0
                && self.past.is_empty()
                && !self.has_recurrent_state()
                && self.conditioning_outputs.is_empty()
                && self.request_bindings.is_none(),
            "external KV requires an idle native plugin decoder with append-only state, no conditioning outputs, and no active request bindings"
        );
        anyhow::ensure!(
            !self.has_semantic_node_state()?,
            "external KV requires a stateless plugin plan with all history in the declared cache tensors"
        );
        let total_len = past_len
            .checked_add(token_ids.len())
            .context("external KV decode sequence length overflow")?;
        let mut inputs = std::collections::HashSet::new();
        let mut outputs = std::collections::HashSet::new();
        for binding in kv.iter() {
            let (past, length) = if binding.is_output() {
                let output = binding.name();
                anyhow::ensure!(
                    outputs.insert(output),
                    "external KV output '{output}' must be output-only and bound once"
                );
                (
                    self.present_to_past
                        .get(output)
                        .with_context(|| {
                            format!("external output '{output}' is not a declared present KV port")
                        })?
                        .as_str(),
                    total_len,
                )
            } else {
                let past = binding.name();
                anyhow::ensure!(
                    self.kv_inputs.iter().any(|name| name == past) && inputs.insert(past),
                    "external KV input '{past}' must be a declared past port bound once"
                );
                (past, past_len)
            };
            self.state_bindings
                .get(past)
                .with_context(|| {
                    format!("external KV port '{past}' has no resolved append contract")
                })?
                .validate_shape(past, binding.dtype(), binding.shape(), length)?;
        }
        anyhow::ensure!(
            outputs.len() == self.present_to_past.len()
                && (if past_len == 0 {
                    inputs.is_empty()
                } else {
                    inputs.len() == self.kv_inputs.len()
                }),
            "external KV requires all present ports and, for a nonempty prefix, all past ports; received {} past and {} present bindings",
            inputs.len(),
            outputs.len()
        );

        let mut owned = self.prepare_cpu_step_inputs(token_ids, past_len, total_len, &[], false)?;
        if past_len == 0 {
            for name in &self.kv_inputs {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let step_inputs: Vec<_> = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect();
        // SAFETY: the caller guarantees affinity and synchronous completion.
        let (tensors, stats) = unsafe {
            self.session.run_with_external_tensor_bindings(
                nxrt_session::RegionInputs::Tensors(&step_inputs),
                kv,
            )
        }
        .context("run native decoder with external KV bindings")?;
        let logit_index = self
            .session
            .outputs()
            .iter()
            .position(|meta| meta.name == self.logits)
            .with_context(|| {
                format!(
                    "external KV decoder is missing logits output '{}'",
                    self.logits
                )
            })?;
        anyhow::ensure!(
            tensors
                .iter()
                .enumerate()
                .all(|(index, tensor)| index == logit_index || tensor.is_none()),
            "external KV decoder returned an unbound auxiliary output; bind only a logits and KV decoder"
        );
        let logits = tensors.into_iter().nth(logit_index).flatten();
        let (result, conditioning) = self.prepare_cpu_logits_and_hidden(
            logits,
            Default::default(),
            false,
            NativeCpuForwardPurpose::Generation,
        )?;
        self.last_conditioning = conditioning;
        match result {
            NativeCpuDecodeResult::Logits(logits) => Ok((logits, stats)),
            NativeCpuDecodeResult::Token(_) | NativeCpuDecodeResult::Verified(..) => {
                unreachable!("full logits were requested")
            }
        }
    }

    /// Single centralized release point for all per-step `StepTransient`
    /// pooled UMA outputs retained on `NativeDecodeSession`. Must be invoked
    /// before entering `run_with_shared_state` so the 1-slot-per-port pool
    /// never misses and reallocates multi-hundred-MiB UMA buffers.
    pub(in super::super) fn release_step_transient_buffers(&mut self) {
        self.last_verify_traces = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_shared_state(
        session: &mut InferenceSession,
        bindings: &[(&str, &Tensor)],
        allocator: &Arc<nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>,
        scope: &crate::ProcessorAllocationScope,
        present_to_past: &HashMap<String, String>,
        state_bindings: &state_bindings::NativeStateBindings,
        logits_name: &str,
        fixed_hidden: Option<&str>,
        logits_rows: usize,
        sequence_rows: usize,
        total_len: usize,
        pool: Option<&shared_state_pool::Pool>,
        states: &mut [(&str, &str, &mut Tensor)],
        bound_slots: &[usize],
        pipeline: Option<&mut crate::engine::fixed_stage::OnlinePipeline>,
    ) -> anyhow::Result<nxrt_session::DeviceBindingOutputs> {
        // Enforce that every previous forward's `StepTransient` pooled outputs
        // (such as `last_verify_traces`) have been dropped back into the pool
        // before acquiring buffers for this forward.
        shared_state_pool::verify_transient_buffers_released(pool)?;
        let mut scratch = Vec::new();
        for (slot, output) in session.outputs().iter().enumerate() {
            if bound_slots
                .get(slot)
                .is_some_and(|&index| index < states.len())
            {
                continue;
            }
            let (dtype, shape, fixed, lifetime, role) = if let Some(state) = present_to_past
                .get(&output.name)
                .and_then(|past| state_bindings.get(past))
            {
                let Some((dtype, shape)) = state.shared_output_shape(total_len, allocator) else {
                    continue;
                };
                let fixed = matches!(state.update, nxrt_metadata::StateUpdate::Replace);
                (
                    dtype,
                    shape,
                    fixed,
                    shared_state_pool::SlotLifetime::PersistentState,
                    crate::ProcessorAllocationRole::SemanticState,
                )
            } else if output.name == logits_name && allocator.supports_dtype(output.dtype) {
                let Some(shape) = shared_logits_shape(&output.shape, logits_rows) else {
                    continue;
                };
                (
                    output.dtype,
                    shape,
                    true,
                    shared_state_pool::SlotLifetime::CallerOwned,
                    crate::ProcessorAllocationRole::Output,
                )
            } else if fixed_hidden == Some(output.name.as_str())
                && allocator.supports_dtype(output.dtype)
                && let Some(shape) = fixed_hidden_shape(&output.shape, sequence_rows)
            {
                // The fixed decoder exports one post-norm activation per input
                // row even when only the final vocabulary row was requested.
                (
                    output.dtype,
                    shape,
                    true,
                    shared_state_pool::SlotLifetime::CallerOwned,
                    crate::ProcessorAllocationRole::Output,
                )
            } else if (2..=12).contains(&sequence_rows)
                && allocator.supports_dtype(output.dtype)
                && let Some(layer_idx) = super::super::verify_traces::parse_verify_layer(
                    &output.name,
                    super::super::verify_traces::VERIFY_GDN_TRAJECTORY_PREFIX,
                )
                && let Some(rec_state) =
                    state_bindings.get(&format!("past_state.{layer_idx}.gdn_recurrent"))
                && let &[1, h, k, v] = rec_state.seed_shape()
            {
                (
                    output.dtype,
                    vec![1, sequence_rows, h, k, v],
                    true,
                    shared_state_pool::SlotLifetime::StepTransient,
                    crate::ProcessorAllocationRole::SemanticState,
                )
            } else {
                continue;
            };
            let Some(bytes) =
                nxrt_ir::checked_expected_bytes(dtype, &shape).filter(|&bytes| bytes > 0)
            else {
                continue;
            };
            let buffer = shared_state_pool::Buffer::acquire(
                pool.filter(|_| fixed),
                slot,
                &output.name,
                lifetime,
                bytes,
                || {
                    use nxrt_ep_api::ExternalDeviceAllocation;
                    let funding = scope.reserve_external(u64::try_from(bytes)?, role)?;
                    let allocation = allocator.allocate(dtype, &shape)?;
                    // Pre-fault pages once on initial allocation so Apple
                    // Paravirtual Metal avoids per-submit page-fault stalls.
                    // SAFETY: fresh allocation is uniquely owned and `bytes` wide.
                    unsafe {
                        std::ptr::write_bytes(allocation.address().as_ptr().cast::<u8>(), 0, bytes);
                    }
                    Ok((allocation, funding))
                },
            )?;
            scratch.push((slot, output.name.clone(), dtype, shape, buffer));
        }
        if scratch.is_empty() && states.is_empty() {
            return Ok(session.run(bindings)?.into_iter().map(Some).collect());
        }
        // The split path borrows the same caller-owned logits buffer as a
        // whole-graph invocation. Publication and recycling stay in one place.
        let mut outputs = if let Some(pipeline) = pipeline {
            pipeline.run(
                sequence_rows,
                bindings,
                states,
                session.outputs(),
                &mut scratch,
            )?
        } else {
            let mut external: Vec<_> = scratch
                .iter_mut()
                .map(|(_, name, dtype, shape, buffer)| {
                    nxrt_session::ExternalTensorBinding::output(name, *dtype, shape, buffer)
                })
                .collect();
            external.extend(states.iter_mut().map(|(past, present, tensor)| {
                nxrt_session::ExternalTensorBinding::alias_host(past, present, tensor)
            }));
            // SAFETY: the allocator supplies Host-accessible memory to synchronous
            // CPU kernels or the owning plugin. Scratch is exclusively writable
            // until the session returns and the allocator retains the plugin.
            let (outputs, _) = unsafe {
                session.run_with_external_tensor_bindings(
                    nxrt_session::RegionInputs::Tensors(bindings),
                    &mut external,
                )
            }?;
            drop(external);
            outputs
        };
        let host = session.host_tensor_allocator()?;
        for (slot, name, dtype, shape, buffer) in scratch {
            let output = outputs
                .get_mut(slot)
                .with_context(|| format!("missing bound state slot '{name}'"))?;
            anyhow::ensure!(
                output.is_none(),
                "bound state '{name}' returned an owned output"
            );
            // SAFETY: successful execution initialized the whole scratch tensor.
            *output = Some(unsafe { host.adopt_plugin_output(dtype, shape, buffer, ()) }?);
        }
        Ok(outputs)
    }
}
