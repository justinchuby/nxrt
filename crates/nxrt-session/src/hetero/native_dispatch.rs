//! Materialize Host inputs, run a Native region and publish its outputs.

use super::*;

impl RegionRouting {
    /// Transfer directly into the unique destination allocation. The plan
    /// schedules one download per Host mirror and publishes that mirror if
    /// a consumer also needs a graph result.
    pub(super) fn device_readback(
        source: &mut RegionValue,
        lane: &mut DeviceLane,
        owner: &Arc<dyn ExecutionProvider>,
        layout: &BoundaryLayout,
        ReadbackUse {
            private,
            last_reader,
        }: ReadbackUse,
    ) -> Result<ResidentValue> {
        let ports = lane
            .workspace
            .as_mut()
            .filter(|_| private)
            .map(|w| &mut w.bindings.ports);
        let port = match source {
            RegionValue::Readback(slot) => {
                let port = slot.as_ref().ok_or_else(|| SessionError::Internal(
                    "completed download already moved to a previous reader. Rebuild the region release schedule".into()
                ))?;
                if !Arc::ptr_eq(port.provider(), owner) || !last_reader {
                    // A different allocator needs its own realization. Keep
                    // the source intact until its final planned consumer.
                    if port.len() != layout.bytes {
                        return Err(SessionError::Internal(format!(
                            "Device readback returned {} bytes for {:?} {:?}. Check the compiled output geometry",
                            port.len(),
                            layout.dtype,
                            layout.shape
                        )));
                    }
                    let mut destination = ResidentValue::allocate(layout, owner.clone())?;
                    owner.copy_from_host(port, destination.buffer_mut())?;
                    return Ok(destination);
                }
                slot.take().expect("checked live download")
            }
            RegionValue::Opaque(device) => {
                let Some(stream) = &lane.stream else {
                    return Err(SessionError::Internal(
                        "resident output lost its Device stream. Rebuild the execution lane".into(),
                    ));
                };
                stream.readback_port(device, owner, ports)?
            }
            RegionValue::FixedOutput {
                sequence_start,
                call,
                output,
            } => {
                let Some(FixedSequence::Prepared { sequence, .. }) = lane
                    .fixed_sequences
                    .as_ref()
                    .and_then(|sequences| sequences.starts.get(sequence_start))
                else {
                    return Err(SessionError::Internal(format!(
                        "fixed Device sequence starting at region #{sequence_start} has no prepared calls in its lane; rebuild the execution lane"
                    )));
                };
                let _span = nxrt_tracer::current_context()
                    .or_else(nxrt_tracer::global_context)
                    .map(|trace| {
                        trace.span(
                            if sequence.is_captured() {
                                "session.captured_device_readback"
                            } else {
                                "session.fixed_device_readback"
                            },
                            "session",
                        )
                    });
                sequence.readback_port(*call, *output, owner, ports)?
            }
            _ => unreachable!("Device readback requires a completed Device result"),
        };
        ResidentValue::mirror(port, layout, private)
    }

    fn materialize_on(
        layout: &BoundaryLayout,
        transfer: Transfer,
        source_slot: RegionSlot,
        target_slot: RegionSlot,
        batch: &mut TransferBatch<'_>,
        lane: &mut DeviceLane,
        action: Materialization,
    ) -> Result<()> {
        let value = transfer.value;
        let owner = batch.owner;
        let residents = &mut *batch.residents;
        let source = residents.get_mut(source_slot).ok_or_else(|| {
            SessionError::Internal(format!(
                "authoritative value {} on EpId({}) is not resident",
                value.0, transfer.from_ep.0
            ))
        })?;
        if let Materialization::Readback(usage) = action {
            if !owner.device_id().is_host_accessible()
                || matches!(source, RegionValue::Buffer(_) | RegionValue::Strings(_))
            {
                return Err(SessionError::Internal(format!(
                    "Device readback for value #{} needs a completed Device result and a Host destination",
                    value.0,
                )));
            }
            let destination = Self::device_readback(source, lane, owner, layout, usage)?;
            residents.insert(target_slot, RegionValue::Buffer(destination))?;
            return Ok(());
        }
        let RegionValue::Buffer(source) = source else {
            return Err(SessionError::Internal(format!(
                "planned buffer copy for value #{} requires a resident buffer",
                value.0
            )));
        };
        let logical_bytes = layout.bytes;
        if source.buffer().len() < logical_bytes {
            return Err(SessionError::Internal(format!(
                "transfer of value #{} needs {logical_bytes} source bytes, got {}. Check the compiled output layout",
                value.0,
                source.buffer().len()
            )));
        }
        let mut destination = ResidentValue::allocate(layout, Arc::clone(owner))?;
        if logical_bytes == 0 {
            // Zero-element tensors allocate a 1-byte backing placeholder; do
            // not read or transfer that uninitialized dummy byte.
        } else if matches!(action, Materialization::CopyToCpu) {
            let dst = destination.buffer_mut();
            if !dst.device().is_host_accessible() || dst.len() < logical_bytes {
                return Err(SessionError::Internal(format!(
                    "device-to-host transfer destination has {} bytes, expected at least {logical_bytes} Host-accessible bytes",
                    dst.len()
                )));
            }
            let ptr = dst.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>();
            if ptr.is_null() {
                return Err(SessionError::Internal(
                    "device-to-host transfer destination pointer is null".into(),
                ));
            }
            // SAFETY: the destination EP allocated `dst`, its device is
            // host-accessible, and the mutable borrow is exclusive for
            // `logical_bytes`. `copy_to_host_uninit` stays sound on
            // uninitialized `HostAllocator` buffers.
            let host = unsafe { std::slice::from_raw_parts_mut(ptr, logical_bytes) };
            source.owner.copy_to_host_uninit(source.buffer(), host)?;
        } else {
            return batch.submit(
                transfer,
                source_slot,
                target_slot,
                destination,
                logical_bytes,
            );
        }
        residents.insert(target_slot, RegionValue::Buffer(destination))?;
        Ok(())
    }

    pub(super) fn run_native_partition(
        &mut self,
        execution: RegionExecution<'_>,
        partition_index: usize,
        inputs: RegionInputs<'_>,
        residents: &mut RegionValues,
        mut lane: Option<&mut DeviceLane>,
        plan: Option<&mut HostBindings<'_>>,
    ) -> Result<()> {
        let part = &self.program.steps[partition_index];
        let caller = plan.and_then(|plan| plan.caller(partition_index));
        let ep = part.ep;
        let owner =
            self.program.providers.get(&ep).ok_or_else(|| {
                SessionError::Internal(format!("missing partition EpId({})", ep.0))
            })?;
        let input_feeds = &part.input_feeds;
        let consumer = Arc::clone(execution.provider());
        let mut batch = TransferBatch::new(residents, owner, &mut self.transfers);
        for input in input_feeds {
            if let InputSource::Materialize {
                transfer,
                source,
                action,
            } = input.source
            {
                let lane = lane.as_deref_mut().ok_or_else(|| SessionError::Internal(format!(
                    "region {partition_index} cannot materialize value #{} while a Device submission is pending. Fence the producer first.", transfer.value.0
                )))?;
                Self::materialize_on(
                    self.program.layouts.get(input.slot)?,
                    transfer,
                    source,
                    input.slot,
                    &mut batch,
                    lane,
                    action,
                )?;
                self.last_transfer_count += 1;
            }
        }
        batch.before_consumer(&consumer)?;
        let output_values = &part.output_values;
        let mut normal_inputs = smallvec::SmallVec::<(&str, RegionFeed<'_>), 4>::new();
        let mut loans = smallvec::SmallVec::<(&str, crate::HostTensorRef<'_>), 4>::new();
        for RegionInput {
            value,
            name,
            slot,
            source,
            ..
        } in input_feeds
        {
            if caller
                .as_ref()
                .is_some_and(|(bound, _)| bound.contains(value))
            {
                continue;
            }
            if matches!(source, InputSource::External) {
                match Self::producerless_source(&self.program.graph, *value, &self.inputs, inputs)?
                {
                    ProducerlessSource::ExternalInput(RegionFeed::Host(view))
                        if matches!(inputs, RegionInputs::ScopedHost(_)) =>
                    {
                        loans.push((name.as_str(), *view));
                    }
                    ProducerlessSource::ExternalInput(tensor) => {
                        normal_inputs.push((name.as_str(), tensor));
                    }
                    ProducerlessSource::Initializer(_) => {
                        return Err(SessionError::Internal(format!(
                            "initializer value {} was extracted as a runtime partition input \
                                 instead of being attached to the partition graph",
                            value.0
                        )));
                    }
                }
            } else if self.program.graph.value(*value).dtype() == DataType::String {
                let tensor = batch
                    .residents
                    .get(*slot)
                    .and_then(|r| match r {
                        RegionValue::Strings(t) => Some(t),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        SessionError::Internal(format!(
                            "managed string partition input '{name}' (value#{}) was not produced",
                            value.0,
                        ))
                    })?;
                normal_inputs.push((name.as_str(), RegionFeed::Tensor(tensor)));
            }
        }

        let mut managed = false;
        for (slot, &value) in output_values.iter().enumerate() {
            if self.program.graph.value(value).dtype() == DataType::String {
                managed = true;
                continue;
            }
            if caller
                .as_ref()
                .is_some_and(|(bound, _)| bound.contains(&value))
            {
                continue;
            }
            let layout = self.program.layouts.get(part.output_slots[slot])?;
            // A warmed boundary belongs to the ordinary plan. Never lend
            // its bytes to a private replay, including on a failing turn.
            let resident = if self.private_arena {
                let mut fresh = ResidentValue::allocate(layout, Arc::clone(owner))?;
                fresh.buffer_mut().require_backing_release();
                fresh
            } else {
                self.program
                    .shared
                    .resident(&mut self.leases, value, layout, Arc::clone(owner))?
            };
            batch.outputs.push((slot, value, resident));
        }

        let mut buffers = smallvec::SmallVec::<RegionBuffer<'_>, 4>::new();
        for RegionInput {
            value,
            name,
            owner: resident_ep,
            slot,
            source,
        } in input_feeds
        {
            if matches!(source, InputSource::External)
                || self.program.graph.value(*value).dtype() == DataType::String
            {
                continue;
            }
            let resident = batch
                .residents
                .get(*slot)
                .and_then(RegionValue::buffer_owner)
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "input value {} for EpId({}) is not resident on planned EpId({})",
                        value.0, ep.0, resident_ep.0,
                    ))
                })?;
            let layout = self.program.layouts.get(*slot)?;
            buffers.push(RegionBuffer::Input {
                name,
                dtype: layout.dtype,
                shape: &layout.shape,
                buffer: resident.buffer(),
                retained: resident
                    .shared
                    .as_deref()
                    .and_then(SharedBacking::registered_input)
                    .map(|owner| owner as &dyn nxrt_ep_api::RetainedInputBacking),
            });
        }
        for (slot, _, resident) in &mut batch.outputs {
            let layout = self.program.layouts.get(part.output_slots[*slot])?;
            buffers.push(RegionBuffer::Output {
                slot: *slot,
                dtype: layout.dtype,
                shape: &layout.shape,
                buffer: resident.buffer_mut(),
            });
        }
        let (bindings, regional) = match caller {
            Some((_, group)) => (group.loans.as_mut_slice(), group.persistent.as_mut_slice()),
            None => (&mut [][..], &mut [][..]),
        };
        // SAFETY: the plan proves the reader's storage access or inserted
        // a transfer above. Output slots were verified at compile time and
        // each write owns a distinct resident until scoped completion. Arm
        // recovery before submission, including for unwinding provider code.
        batch.submitted = Some(input_feeds);
        let returned = unsafe {
            if managed {
                Some(execution.run(&normal_inputs, &loans, bindings, regional, &mut buffers)?)
            } else {
                execution.run_bound(
                    &normal_inputs,
                    &loans,
                    bindings,
                    regional,
                    &mut buffers,
                    output_values.len(),
                )?;
                None
            }
        };
        drop(buffers);
        drop(normal_inputs);
        let output_residents = batch.completed();
        if let Some(returned) = returned {
            if returned.len() != output_values.len() {
                return Err(SessionError::Internal(
                    "heterogeneous partition returned the wrong number of outputs".into(),
                ));
            }
            for (slot, (value, output)) in output_values.iter().copied().zip(returned).enumerate() {
                match (self.program.graph.value(value).dtype(), output) {
                    (DataType::String, Some(tensor)) if tensor.dtype == DataType::String => {
                        residents.insert(part.output_slots[slot], RegionValue::Strings(tensor))?;
                    }
                    (dtype, None) if dtype != DataType::String => {}
                    _ => {
                        return Err(SessionError::Internal(format!(
                            "heterogeneous partition output value#{} did not match its planned storage",
                            value.0,
                        )));
                    }
                }
            }
        }
        for (slot, _, resident) in output_residents {
            residents.insert(part.output_slots[slot], RegionValue::Buffer(resident))?;
        }

        Ok(())
    }
}
