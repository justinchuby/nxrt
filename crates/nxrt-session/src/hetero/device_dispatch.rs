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
            InputSource::Resident(_) => Err(SessionError::Internal(format!(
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
            if matches!(input.source, InputSource::Resident(_)) {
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
        let dispatch = bind(&resolved, &part.input_feeds, run.residents, &mut outputs)?;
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
            let DevicePorts::Inline(destinations) = &call.ports else {
                unreachable!("synchronous dispatch requires inline ports")
            };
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
                |slot| destinations[slot].map(|dest| &self.program.providers[&dest.owner]),
            )?;
            if outputs.len() != part.output_slots.len() {
                return Err(SessionError::Internal(format!(
                    "synchronous Device region {index} returned {} of {} outputs. Check the compiled port list",
                    outputs.len(),
                    part.output_slots.len()
                )));
            }
            for (slot, output) in outputs.into_iter().enumerate() {
                if let Some(dest) = destinations[slot] {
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
        let mut cold = DeviceBindings::default();
        let (bindings, scratch) = match lane.workspace.as_deref_mut() {
            Some(cache) => (&mut cache.bindings, Some(&mut cache.region_scratch)),
            None => (&mut cold, None),
        };
        if let Some(sequences) = &mut lane.fixed_sequences
            && (sequences.policy != FixedSequencePolicy::Automatic
                || self.program.first_device() == Some(index))
        {
            match self.try_run_fixed_sequence(index, run, stream, sequences, bindings) {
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
        self.run_eager_device_regions(index, run, stream, bindings, scratch)
    }

    fn run_eager_device_regions(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
        scratch: Option<&mut HashMap<usize, Vec<PluginDeviceAllocation>>>,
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
        // Only a batch can have dependencies on unpublished earlier outputs.
        // Single calls share inline submission, overlap and publication, with
        // dynamic scratch available only outside ordered execution.
        if count > 1 {
            let mut dispatches =
                self.prepare_device_sequence(index, count, run, stream, bindings)?;
            let _span = Self::sequence_span(count);
            let completed = stream.run_certified_dispatches_during(&mut dispatches, || {
                run.advance(self, index + count);
            })?;
            dispatches.clear();
            bindings.dispatches = dispatches;
            for (offset, result) in completed.into_iter().enumerate() {
                Self::publish_device_outputs(
                    &self.program.steps[index + offset],
                    result.outputs,
                    run.residents,
                )?;
            }
            return Ok(CompletedBatch::Ordinary(count));
        }
        let mut scratch = scratch
            .filter(|_| count == 0)
            .map(|cache| cache.entry(index));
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
            let mut dispatch =
                self.bind_device_call(
                    index,
                    run,
                    stream,
                    bindings,
                    |resolved, feeds, residents, outputs| {
                        let inputs = feeds.iter().map(|input| input.device_tensor(residents));
                        Ok(resolved
                            .prepare_budgeted_dispatch(stream, inputs, outputs, loans, limit)?)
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
    ) -> Result<Vec<nxrt_ep_api::abi::PreparedDeviceDispatch>> {
        // A failed bind must drop all partial calls, even on unwind.
        let mut dispatches = std::mem::take(&mut bindings.dispatches);
        dispatches.reserve(count);
        for index in first..first + count {
            dispatches.push(self.prepare_ordered_call(first, index, run, stream, bindings)?);
        }
        Ok(dispatches)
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
            |resolved, feeds, residents, outputs| {
                let inputs = feeds.iter().map(|input| {
                    if let Some((call, output)) = input.source.forwarded(first) {
                        return Ok(DeviceDispatchInput::EarlierOutput { call, output });
                    }
                    input
                        .device_tensor(residents)
                        .map(DeviceDispatchInput::Resident)
                });
                Ok(resolved.prepare_dispatch(stream, inputs, outputs, &mut Vec::new())?)
            },
        )
    }

    fn plan_fixed_sequence(
        &self,
        first: usize,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        automatic: bool,
    ) -> Option<usize> {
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
        let mut eligible = None;
        let mut required_last = first;
        for (offset, part) in self.program.steps[first..].iter().enumerate() {
            let RegionTarget::Device(call) = &part.runner else {
                break;
            };
            let Some(span) = call.ports.streamed().fixed else {
                break;
            };
            if part.ep != front.ep
                || span.first < first
                || !call.invocation.supports_ordered_dispatch_on(stream)
            {
                break;
            }
            required_last = required_last.max(span.last);
            if required_last <= first + offset {
                eligible = Some(offset + 1);
            }
        }
        let calls = eligible?;
        if automatic && calls != front_call.max_calls {
            return None;
        }
        Some(calls)
    }

    fn try_run_fixed_sequence(
        &mut self,
        first: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        sequences: &mut FixedSequences,
        bindings: &mut DeviceBindings,
    ) -> Result<usize> {
        let automatic = sequences.policy == FixedSequencePolicy::Automatic;
        let mut prepared = None;
        let (sequence, count, recording) = match sequences.starts.get_mut(&first) {
            Some(FixedSequence::Declined | FixedSequence::Failed) => return Ok(0),
            entry @ (None | Some(FixedSequence::ReleasedAfterAttempt)) => {
                let already_attempted = entry.is_some();
                let Some(count) = self.plan_fixed_sequence(first, stream, automatic) else {
                    sequences.starts.insert(first, FixedSequence::Declined);
                    return Ok(0);
                };
                let sequence = if count == 1 {
                    let call = self.prepare_ordered_call(first, first, run, stream, bindings)?;
                    stream.prepare_fixed_sequence(&mut [call])?
                } else {
                    // Reuse an eager table but do not pin a second call table
                    // for the lifetime of a fixed-only lane.
                    let reusable = bindings.dispatches.capacity() >= count;
                    let mut calls =
                        self.prepare_device_sequence(first, count, run, stream, bindings)?;
                    let sequence = stream.prepare_fixed_sequence(&mut calls)?;
                    if reusable {
                        calls.clear();
                        bindings.dispatches = calls;
                    }
                    sequence
                };
                // The sequence owns the uploaded ports. Host sources keep their
                // normal last uses, including publication.
                for &(region, slot) in self.program.fixed_refills(first, count) {
                    run.residents
                        .remove(self.program.steps[region].input_feeds[slot].slot);
                }
                let recording = match (sequences.policy, already_attempted) {
                    (_, true) => FixedRecording::Attempted,
                    (FixedSequencePolicy::Capture, false) => FixedRecording::Initial,
                    _ => FixedRecording::Unrequested,
                };
                let (sequence, _, recording) = prepared.insert((sequence, count, recording));
                (sequence, count, recording)
            }
            Some(FixedSequence::Prepared {
                sequence,
                calls,
                recording,
            }) => {
                let mut transfers = 0;
                for &(region, slot) in self.program.fixed_refills(first, *calls) {
                    let input = &self.program.steps[region].input_feeds[slot];
                    let bytes =
                        self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)?;
                    sequence.refill_input(region - first, slot, bytes)?;
                }
                self.last_transfer_count += transfers;
                // Decide on the first recording when a warmed sequence runs.
                // Policy changes never rewrite prepared bindings or their history.
                if *recording == FixedRecording::Unrequested
                    && sequences.policy != FixedSequencePolicy::Reuse
                {
                    *recording = FixedRecording::Initial;
                }
                (sequence, *calls, recording)
            }
        };
        Self::dispatch_fixed_sequence(sequence, count, recording, || {
            run.advance(self, first + count);
        })?;
        for &(region, output) in self.program.fixed_readbacks(first, count) {
            run.residents.insert(
                self.program.steps[region].output_slots[output],
                RegionValue::FixedOutput {
                    sequence_start: first,
                    call: region - first,
                    output,
                },
            )?;
        }
        if let Some((sequence, calls, recording)) = prepared {
            sequences.starts.insert(
                first,
                FixedSequence::Prepared {
                    sequence,
                    calls,
                    recording,
                },
            );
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
        if outputs.len() != part.output_slots.len() {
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
