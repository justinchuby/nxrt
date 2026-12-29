//! Bind and submit eager or captured Device sequences.

use super::*;

// A fixed append owns its Device ports and their completion protocol.
// It cannot submit on an ordinary lane or borrow its capture workspace.
pub(super) enum DeviceSubmission<'a, 'turn> {
    Ordinary(Option<&'a mut DeviceLane>),
    Append(fixed_append::Submission<'a, 'turn>),
}

/// Binding routes are local to the cover. Output representation and
/// repeated-slot ownership are shared with a single Native region.
impl RegionRouting {
    fn device_input_bytes<'run>(
        &self,
        input: &RegionInput,
        inputs: RegionInputs<'run>,
        residents: &'run RegionValues,
        transfers: &mut usize,
    ) -> Result<&'run [u8]> {
        let RegionInput {
            value,
            name,
            source,
            ..
        } = input;
        match source {
            InputSource::Resident => Err(SessionError::Internal(format!(
                "Device input '{name}' requires a resident binding. Rebuild the region with a stream-aware plugin"
            ))),
            InputSource::External => {
                let ProducerlessSource::ExternalInput(tensor) =
                    Self::producerless_source(&self.program.graph, *value, &self.inputs, inputs)?
                else {
                    return Err(SessionError::Internal(format!(
                        "Device initializer '{name}' was projected as a runtime input; compile with owned immutable initializers"
                    )));
                };
                // TensorInputPlan checked dtype, shape and repeated symbols
                // for this feed before resolving the compiled boundary.
                Ok(tensor.host_bytes()?)
            }
            InputSource::Materialize { .. } => Err(SessionError::Internal(format!(
                "Device input '{name}' has a Native transfer instead of a Host upload. Rebuild the region plan"
            ))),
            InputSource::Upload(producer, source_slot) => {
                let Some(RegionValue::Buffer(resident)) = residents.get(*source_slot) else {
                    return Err(SessionError::Internal(format!(
                        "Device input '{name}' has no completed Host buffer on planned EpId({})",
                        producer.0,
                    )));
                };
                let bytes = self.program.layouts.get(*source_slot)?.bytes;
                let buffer = resident.buffer();
                if !buffer.device().is_host_accessible() || bytes > buffer.len() {
                    return Err(SessionError::Internal(format!(
                        "Device input '{name}' requires a contiguous completed Host buffer of {bytes} bytes for the planned upload",
                    )));
                }
                *transfers += 1;
                // SAFETY: the source partition completed this fixed-width
                // Host tensor and `resident` keeps the exact span alive.
                Ok(unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast(), bytes) })
            }
        }
    }

    /// Resolve and bind one call for eager, ordered and fixed submissions.
    /// The binder preserves the distinction between fenced dynamic scratch
    /// and an ordered call that can refer to an earlier, unpublished output.
    fn bind_device_call<T>(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
        bind: impl FnOnce(
            &nxrt_ep_api::abi::ResolvedDeviceInvocation<'_>,
            &DevicePorts,
            &[RegionInput],
            &RegionValues,
            &mut Vec<PluginDeviceAllocation>,
        ) -> Result<T>,
    ) -> Result<T> {
        let part = &self.program.steps[index];
        let call = part.device_call();
        let resolved = call.invocation.resolve_resident(
            call.invocation
                .requires_extents()
                .then_some(self.inputs.extents()),
        )?;
        let mut transfers = 0;
        for (slot, input) in part.input_feeds.iter().enumerate() {
            if matches!(input.source, InputSource::Resident) {
                continue;
            }
            let bytes =
                self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)?;
            let mut port = bindings.ports.take(bytes.len());
            let tensor = resolved.upload_input(stream, slot, bytes, &mut port)?;
            run.residents
                .insert(input.slot, RegionValue::Opaque(tensor))?;
        }
        // Keep partial loans local so an allocation or binding failure drops
        // them immediately. No in-flight storage can return via this table.
        let mut outputs = std::mem::take(&mut bindings.output_slots);
        let sizes = resolved.output_bytes();
        outputs.reserve(sizes.len());
        for bytes in sizes {
            outputs.push(match bindings.ports.take(bytes) {
                Some(port) => port,
                None => stream.allocate(bytes)?,
            });
        }
        let dispatch = bind(
            &resolved,
            &call.ports,
            &part.input_feeds,
            run.residents,
            &mut outputs,
        )?;
        debug_assert!(outputs.is_empty());
        bindings.output_slots = outputs;
        self.last_transfer_count += transfers;
        Ok(dispatch)
    }

    pub(super) fn run_device_regions(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        lane: &mut DeviceLane,
        append: Option<&mut fixed_append::Submission<'_, '_>>,
    ) -> Result<CompletedBatch> {
        if let Some(binding) = append {
            let part = &self.program.steps[index];
            let mut transfers = 0;
            let (slot, bytes) = binding.run(
                index,
                &part.input_feeds,
                self.inputs.extents(),
                self.host_output_allocator.provider(),
                |input| self.device_input_bytes(input, run.inputs, run.residents, &mut transfers),
            )?;
            self.last_transfer_count += transfers;
            run.residents
                .insert(part.output_slots[slot], RegionValue::Readback(Some(bytes)))?;
            return Ok(CompletedBatch::PrivatePorts(1));
        }
        let Some(stream) = &lane.stream else {
            use nxrt_ep_api::abi::PluginDeviceInput;
            let part = &self.program.steps[index];
            let call = part.device_call();
            let mut transfers = 0;
            let inputs = part
                .input_feeds
                .iter()
                .map(|input| {
                    self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)
                        .map(PluginDeviceInput::Host)
                })
                .collect::<Result<Vec<_>>>()?;
            let invocation = &call.invocation;
            let mut temporary = PluginDevicePorts::default();
            let ports = lane
                .workspace
                .as_mut()
                .map_or(&mut temporary, |workspace| &mut workspace.bindings.ports);
            let outputs = invocation.run_with_host_ports(
                inputs,
                invocation
                    .requires_extents()
                    .then_some(self.inputs.extents()),
                self.host_output_allocator.provider(),
                ports,
                |slot| call.ports.inline[slot].map(|dest| &self.program.providers[&dest.owner]),
            )?;
            if outputs.len() != part.output_values.len() {
                return Err(SessionError::Internal(format!(
                    "synchronous Device region {index} returned {} of {} outputs. Check the compiled port list",
                    outputs.len(),
                    part.output_values.len()
                )));
            }
            for (slot, output) in outputs.into_iter().enumerate() {
                if let Some(dest) = call.ports.inline[slot] {
                    let mirror =
                        ResidentValue::mirror(output, self.program.layouts.get(dest.slot)?, true)?;
                    run.residents
                        .insert(dest.slot, RegionValue::Buffer(mirror))?;
                    transfers += 1;
                } else {
                    run.residents
                        .insert(part.output_slots[slot], RegionValue::Readback(Some(output)))?;
                }
            }
            self.last_transfer_count += transfers;
            return Ok(CompletedBatch::Ordinary(1));
        };
        if let Some(sequences) = &mut lane.fixed_sequences
            && (sequences.policy != FixedSequencePolicy::Automatic
                || self.program.first_device() == Some(index))
        {
            match self.try_run_fixed_sequence(
                index,
                run,
                stream,
                sequences,
                lane.workspace.as_deref_mut(),
            ) {
                Ok(0) => {}
                Ok(count) => return Ok(CompletedBatch::PrivatePorts(count)),
                Err(error) => {
                    // Report the error for this run, but do not repeatedly
                    // warm or capture a sequence that failed in this lane.
                    sequences.starts.insert(index, FixedSequence::Failed);
                    return Err(error);
                }
            }
        }
        self.run_eager_device_regions(index, run, stream, lane.workspace.as_deref_mut())
    }

    fn run_eager_device_regions(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<CompletedBatch> {
        let part = &self.program.steps[index];
        let call = part.device_call();
        // The exact stream is invocation-local. Recheck the certificate at
        // every boundary and stop at the first non-certified call.
        let count = self.program.steps[index..index + call.max_calls]
            .iter()
            .take_while(|part| match &part.runner {
                RegionTarget::Device(call) => call.invocation.supports_ordered_dispatch_on(stream),
                RegionTarget::Native(_) => false,
            })
            .count();
        let mut cold = DeviceBindings::default();
        let mut batch = Vec::new();
        let (bindings, table, mut scratch) = match workspace {
            Some(cache) => (
                &mut cache.bindings,
                &mut cache.dispatches,
                (count == 0).then(|| cache.region_scratch.entry(index)),
            ),
            None => (&mut cold, &mut batch, None),
        };
        // Only a batch can have dependencies on unpublished earlier outputs.
        // Single calls share inline submission, overlap and publication, with
        // dynamic scratch available only outside ordered execution.
        if count > 1 {
            let mut dispatches = std::mem::take(table);
            self.prepare_device_sequence(index, count, run, stream, bindings, &mut dispatches)?;
            let _span = Self::sequence_span(count);
            let completed = stream.run_certified_dispatches_during(&mut dispatches, || {
                run.advance(self, index + count);
            })?;
            dispatches.clear();
            *table = dispatches;
            for (offset, result) in completed.into_iter().enumerate() {
                Self::publish_device_outputs(
                    &self.program.steps[index + offset],
                    result.outputs,
                    run.residents,
                )?;
            }
            return Ok(CompletedBatch::Ordinary(count));
        }
        let completed = if count == 1 {
            let mut dispatch = self.prepare_ordered_call(index, index, run, stream, bindings)?;
            let _span = Self::sequence_span(1);
            stream.run_certified_dispatch_during(&mut dispatch, || run.advance(self, index + 1))?
        } else {
            let mut empty = Vec::new();
            let loans = match &mut scratch {
                Some(std::collections::hash_map::Entry::Occupied(entry)) => entry.get_mut(),
                _ => &mut empty,
            };
            let limit = self.program.device_scratch_bytes;
            let mut dispatch = self.bind_device_call(
                index,
                run,
                stream,
                bindings,
                |resolved, _, feeds, residents, outputs| {
                    let inputs = feeds
                        .iter()
                        .map(|input| input.device_tensor(residents))
                        .collect::<Result<smallvec::SmallVec<_, 4>>>()?;
                    Ok(resolved
                        .prepare_budgeted_dispatch(stream, &inputs, outputs, loans, limit)?)
                },
            )?;
            dispatch.run_during(|| run.advance(self, index + 1))?
        };
        if let Some(entry) = scratch {
            if completed.scratch.is_empty() {
                if let std::collections::hash_map::Entry::Occupied(old) = entry {
                    old.remove();
                }
            } else {
                entry.insert_entry(completed.scratch);
            }
        }
        Self::publish_device_outputs(&self.program.steps[index], completed.outputs, run.residents)?;
        Ok(CompletedBatch::Ordinary(1))
    }

    fn sequence_span(count: usize) -> Option<nxrt_tracer::SpanGuard> {
        nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let mut span = trace.span("session.device_sequence", "session");
                span.set_args(nxrt_tracer::Args::new().with("calls", count as u64));
                span
            })
    }

    fn prepare_device_sequence(
        &mut self,
        first: usize,
        count: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
        dispatches: &mut Vec<nxrt_ep_api::abi::PreparedDeviceDispatch>,
    ) -> Result<()> {
        dispatches.reserve(count);
        for index in first..first + count {
            dispatches.push(self.prepare_ordered_call(first, index, run, stream, bindings)?);
        }
        Ok(())
    }

    fn prepare_ordered_call(
        &mut self,
        first: usize,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
    ) -> Result<nxrt_ep_api::abi::PreparedDeviceDispatch> {
        use nxrt_ep_api::abi::DeviceDispatchInput;
        self.bind_device_call(
            index,
            run,
            stream,
            bindings,
            |resolved, ports, feeds, residents, outputs| {
                let inputs = feeds
                    .iter()
                    .enumerate()
                    .map(|(slot, input)| {
                        if let Some((call, output)) = ports.forwarded(slot, first) {
                            return Ok(DeviceDispatchInput::EarlierOutput { call, output });
                        }
                        input
                            .device_tensor(residents)
                            .map(DeviceDispatchInput::Resident)
                    })
                    .collect::<Result<smallvec::SmallVec<_, 4>>>()?;
                Ok(
                    resolved.prepare_sequence_dispatch(
                        stream,
                        &inputs,
                        outputs,
                        &mut Vec::new(),
                    )?,
                )
            },
        )
    }

    fn plan_fixed_sequence(
        &self,
        first: usize,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        automatic: bool,
    ) -> Option<FixedSequencePlan> {
        let front = &self.program.steps[first];
        let RegionTarget::Device(front_call) = &front.runner else {
            return None;
        };
        // Automatic reuse must cover exactly one eager batch with no other
        // Device calls. Only explicit reuse may retain a larger live set.
        if (automatic
            && self.program.steps[first + front_call.max_calls..]
                .iter()
                .any(|part| matches!(part.runner, RegionTarget::Device(_))))
            || !front
                .input_feeds
                .iter()
                .all(RegionInput::can_refill_from_host)
        {
            return None;
        }
        let mut refills = Vec::new();
        let mut eligible = None;
        let mut required_last = first;
        for (offset, part) in self.program.steps[first..].iter().enumerate() {
            let RegionTarget::Device(call) = &part.runner else {
                break;
            };
            let Some(span) = call.ports.fixed else { break };
            if part.ep != front.ep
                || span.first < first
                || !call.invocation.supports_ordered_dispatch_on(stream)
            {
                break;
            }
            required_last = required_last.max(span.last);
            for (slot, input) in part.input_feeds.iter().enumerate() {
                if input.can_refill_from_host() {
                    refills.push(FixedRefill { call: offset, slot });
                }
            }
            if required_last <= first + offset {
                eligible = Some((offset + 1, refills.len()));
            }
        }
        let (calls, end) = eligible?;
        if automatic && calls != front_call.max_calls {
            return None;
        }
        // A later candidate can fail after we scanned its ingress. Never
        // stage that suffix or include it in a replay of the valid prefix.
        refills.truncate(end);
        Some(FixedSequencePlan {
            calls,
            refills: refills.into_boxed_slice(),
        })
    }

    fn try_run_fixed_sequence(
        &mut self,
        first: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        sequences: &mut FixedSequences,
        workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<usize> {
        let automatic = sequences.policy == FixedSequencePolicy::Automatic;
        let count = match sequences.starts.get_mut(&first) {
            Some(FixedSequence::Declined | FixedSequence::Failed) => return Ok(0),
            entry @ (None | Some(FixedSequence::ReleasedAfterAttempt)) => {
                let already_attempted = entry.is_some();
                let Some(plan) = self.plan_fixed_sequence(first, stream, automatic) else {
                    sequences.starts.insert(first, FixedSequence::Declined);
                    return Ok(0);
                };
                let count = plan.calls;
                let mut cold = DeviceBindings::default();
                let bindings = workspace
                    .filter(|_| automatic)
                    .map_or(&mut cold, |w| &mut w.bindings);
                let mut dispatches = Vec::new();
                self.prepare_device_sequence(first, count, run, stream, bindings, &mut dispatches)?;
                let parts = &self.program.steps[first..first + count];
                let mut sequence = stream.prepare_fixed_sequence(&mut dispatches)?;
                // The sequence now owns the uploaded ports. Their Host
                // sources keep their normal last uses, including publication.
                for refill in &plan.refills {
                    let input = &parts[refill.call].input_feeds[refill.slot];
                    run.residents.remove(input.slot);
                }
                let mut recording = match (sequences.policy, already_attempted) {
                    (_, true) => FixedRecording::Attempted,
                    (FixedSequencePolicy::Capture, false) => FixedRecording::Initial,
                    _ => FixedRecording::Unrequested,
                };
                Self::dispatch_fixed_sequence(&mut sequence, count, &mut recording, || {
                    run.advance(self, first + count);
                })?;
                sequences.starts.insert(
                    first,
                    FixedSequence::Prepared {
                        sequence,
                        plan,
                        recording,
                    },
                );
                count
            }
            Some(FixedSequence::Prepared {
                sequence,
                plan,
                recording,
            }) => {
                let mut transfers = 0;
                for refill in &plan.refills {
                    let input = &self.program.steps[first + refill.call].input_feeds[refill.slot];
                    let bytes =
                        self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)?;
                    sequence.refill_input(refill.call, refill.slot, bytes)?;
                }
                self.last_transfer_count += transfers;
                // Decide on the first recording when a warmed sequence runs.
                // Policy changes never rewrite prepared bindings or their history.
                if *recording == FixedRecording::Unrequested
                    && sequences.policy != FixedSequencePolicy::Reuse
                {
                    *recording = FixedRecording::Initial;
                }
                Self::dispatch_fixed_sequence(sequence, plan.calls, recording, || {
                    run.advance(self, first + plan.calls);
                })?;
                plan.calls
            }
        };
        for (call, part) in self.program.steps[first..first + count].iter().enumerate() {
            let region = part.device_call();
            for &output in &region.ports.fixed_readbacks {
                run.residents.insert(
                    part.output_slots[output],
                    RegionValue::FixedOutput {
                        sequence_start: first,
                        call,
                        output,
                    },
                )?;
            }
        }
        Ok(count)
    }

    fn dispatch_fixed_sequence(
        sequence: &mut nxrt_ep_api::abi::FixedDeviceSequence,
        calls: usize,
        recording: &mut FixedRecording,
        independent: impl FnOnce(),
    ) -> Result<()> {
        let attempt = *recording;
        let mut span = nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let name = if attempt.pending() {
                    "session.fixed_device_sequence_prepare"
                } else if sequence.is_captured() {
                    "session.device_sequence_replay"
                } else {
                    "session.fixed_device_sequence_run"
                };
                trace.span(name, "session")
            });
        let result = sequence.run_with_recording_during(recording, independent);
        if let Some(span) = &mut span {
            let mut args = nxrt_tracer::Args::new().with("calls", calls as u64);
            if attempt.pending() {
                args = args
                    .with("recapture", attempt == FixedRecording::Recapture)
                    .with("captured", sequence.is_captured());
            }
            span.set_args(args);
        }
        Ok(result?)
    }

    fn publish_device_outputs(
        part: &RegionStep,
        outputs: Vec<nxrt_ep_api::abi::PluginDeviceTensor>,
        residents: &mut RegionValues,
    ) -> Result<()> {
        if outputs.len() != part.output_values.len() {
            return Err(SessionError::Internal(
                "selected Device region did not produce its full output boundary".into(),
            ));
        }
        for (&slot, output) in part.output_slots.iter().zip(outputs) {
            residents.insert(slot, RegionValue::Opaque(output))?;
        }
        Ok(())
    }
}
