//! Bind invocation inputs, dispatch the program and retire completed values.

use super::*;

/// Exhaustive source classification for a value with no producing node.
///
/// An absent optional operand is not a value at all: it is a `None` node-input
/// slot and therefore cannot reach this classification.
pub(super) enum ProducerlessSource<'input, 'weight> {
    ExternalInput(RegionFeed<'input>),
    Initializer(&'weight WeightRef),
}

pub(super) struct Publication<'a, 'ports> {
    pub(super) bindings: Option<&'a mut HostBindings<'ports>>,
    pub(super) maps: &'a [(ValueId, &'a nxrt_tensor::map_sequence::MapValue)],
    pub(super) outputs: RegionOutputs<'a>,
}

impl RegionRouting {
    pub(super) fn producerless_source<'input, 'weight>(
        graph: &'weight Graph,
        value: ValueId,
        ports: &SuppliedHostInputs,
        inputs: RegionInputs<'input>,
    ) -> Result<ProducerlessSource<'input, 'weight>> {
        if let Some(weight) = graph.initializers().get(&value) {
            return Ok(ProducerlessSource::Initializer(weight));
        }
        if let Some(feed) = ports.feed(value, inputs) {
            return Ok(ProducerlessSource::ExternalInput(feed));
        }
        Err(SessionError::Internal(format!(
            "producer-less heterogeneous value {} ('{}') is neither a graph input nor an \
             initializer; optional absent inputs must be represented by an empty node-input slot",
            value.0,
            graph.value(value).name.as_deref().unwrap_or("<unnamed>")
        )))
    }

    fn initializer_output(&self, value: ValueId, weight: &WeightRef) -> Result<Tensor> {
        let metadata = self.program.graph.value(value);
        let shape = as_static_shape(metadata.shape()).expect("validated static shape");
        if weight.dtype() != metadata.dtype() || weight.dims() != shape {
            return Err(SessionError::Internal(format!(
                "initializer graph output value {} ('{}') metadata {:?} {:?} does not match its \
                 canonical weight {:?} {:?}",
                value.0,
                metadata.name.as_deref().unwrap_or("<unnamed>"),
                metadata.dtype(),
                shape,
                weight.dtype(),
                weight.dims(),
            )));
        }
        if metadata.dtype() == DataType::String {
            return Ok(crate::executor::host_strings::decode_string_initializer(
                value, weight,
            )?);
        }
        let bytes = self.program.weights.bytes(weight).ok_or_else(|| {
            SessionError::Internal(format!(
                "initializer graph output value {} ('{}') could not resolve its canonical weight \
                 bytes; keep the WeightStore and any external-data mapping alive for the session",
                value.0,
                metadata.name.as_deref().unwrap_or("<unnamed>")
            ))
        })?;
        self.copy_host_output_bytes(metadata.dtype(), shape, bytes)
    }

    fn copy_host_output_bytes(
        &self,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<Tensor> {
        Ok(self.host_output_allocator.from_raw(dtype, shape, bytes)?)
    }

    /// Scope applies to each direct reader. Uploads (including refills
    /// and fixed append) take logical bytes and retain only their own staging,
    /// even when completion fails and the runtime quarantines its resources.
    pub(super) fn bind_inputs(
        &mut self,
        inputs: RegionInputs<'_>,
        external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        if matches!(inputs, RegionInputs::ScopedHost(_))
            && let Some((region, value)) = self.private_feed
        {
            let name = self
                .program
                .graph
                .value(value)
                .name
                .as_deref()
                .unwrap_or("<unnamed>");
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "scoped input '{name}' requires synchronous Host access in Native executor {}. Use run_host_inputs to stage private inputs",
                    region.0
                ),
            });
        }
        Ok(self
            .program
            .inputs
            .bind(&mut self.inputs, inputs, external)?)
    }

    pub(crate) fn execute_inputs(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: Option<&mut DeviceLane>,
        outputs: RegionOutputs<'_>,
    ) -> Result<()> {
        self.bind_inputs(inputs, |_| false)?;
        self.dispatch(
            native,
            inputs,
            DeviceSubmission::Ordinary(lane),
            Publication {
                bindings: None,
                maps: &[],
                outputs,
            },
        )
    }

    pub(crate) fn run_with_maps(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        maps: &[(&str, &nxrt_tensor::map_sequence::MapValue)],
    ) -> Result<Vec<crate::SessionOutput>> {
        let maps = self.program.inputs.bind_maps(maps)?;
        let supplied = |value| maps.iter().any(|(id, _)| *id == value);
        self.bind_inputs(inputs, supplied)?;
        for step in &self.program.steps {
            if step.input_feeds.iter().any(|feed| supplied(feed.value))
                && !matches!(step.runner, RegionTarget::Native(index) if native[index.0].device_id().is_host_accessible())
            {
                return Err(SessionError::UnsupportedModel {
                    reason: format!(
                        "map input on EpId({}) requires a Host reader. Place the map consumer on CPU",
                        step.ep.0
                    ),
                });
            }
        }
        RegionOutputs::values(self.program.outputs.len(), |outputs| {
            self.dispatch(
                native,
                inputs,
                DeviceSubmission::Ordinary(None),
                Publication {
                    bindings: None,
                    maps: &maps,
                    outputs,
                },
            )
        })
    }

    pub(super) fn dispatch(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        submission: DeviceSubmission<'_, '_>,
        target: Publication<'_, '_>,
    ) -> Result<()> {
        // Only a successful ticket entry can open the common permit.
        // If even one retirement failed, refuse before any writer runs.
        if self.private_arena && !native.first().is_some_and(Executor::in_private_host_arena) {
            return Err(SessionError::Internal(
                "private Host storage is active or unsettled. Use the issuing ticket or reload after failed cleanup".into()
            ));
        }
        self.settle_submissions()?;
        let mut local = DeviceLane::default();
        let (lane, append) = match submission {
            DeviceSubmission::Ordinary(Some(lane)) => {
                if self.program.first_device().is_some() {
                    lane.workspace.get_or_insert_default();
                }
                (lane, None)
            }
            DeviceSubmission::Ordinary(None) => (&mut local, None),
            DeviceSubmission::Append(binding) => (&mut local, Some(binding)),
        };
        let result = self.execute_bound_plan(native, inputs, lane, target, append);
        if result.is_err() {
            // Submitted, unfenced loans belong to runtime quarantine.
            // Only previously completed loans can still be here.
            lane.workspace = None;
            if let Some(sequences) = &mut lane.fixed_sequences
                && sequences.policy == FixedSequencePolicy::Automatic
            {
                sequences.starts.retain(|_, entry| match entry {
                    FixedSequence::Prepared {
                        recording: FixedRecording::Attempted,
                        ..
                    } => {
                        *entry = FixedSequence::ReleasedAfterAttempt;
                        true
                    }
                    FixedSequence::Prepared { .. } => false,
                    _ => true,
                });
            }
        }
        result
    }

    pub(super) fn retire_regions(
        &mut self,
        start: usize,
        batch: CompletedBatch,
        residents: &mut RegionValues,
        mut workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<()> {
        if let Some(tracker) = &mut self.boundary_memory {
            residents.sample(&self.program.layouts, batch, tracker);
        }
        // Retire only after the entire submission has completed.
        for (index, part) in self
            .program
            .steps
            .iter()
            .enumerate()
            .skip(start)
            .take(batch.len())
        {
            for &release in &part.release_after {
                if matches!(batch, CompletedBatch::PrivatePorts(_))
                    && matches!(release, RegionRelease::DevicePort(..))
                {
                    continue;
                }
                let (value, owner) = release.key();
                let resident = residents.remove(release.slot()).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "region {index} completed without planned value #{} on EpId({})",
                        value.0, owner.0
                    ))
                })?;
                resident.release(workspace.as_deref_mut())?;
                #[cfg(test)]
                {
                    self.last_release_counts[release.slot().0] += 1;
                }
            }
        }
        Ok(())
    }

    fn execute_bound_plan(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: &mut DeviceLane,
        publication: Publication<'_, '_>,
        append: Option<fixed_append::Submission<'_, '_>>,
    ) -> Result<()> {
        if append.is_none() {
            self.ensure_device_stream(lane)?;
        }

        // Return only empty storage to this context. On unwind the entire
        // invocation drops locally, leaving a fresh table for the next run.
        if let Some(tracker) = &mut self.boundary_memory {
            tracker.current = None;
        }
        let mut residents = self.scratch_values.take(self.program.resident_count);
        let result =
            self.execute_regions(native, inputs, lane, publication, append, &mut residents);
        if result.is_ok()
            && let Some(tracker) = &mut self.boundary_memory
        {
            tracker.last = tracker.current.take();
        }
        self.scratch_values.park(residents);
        result
    }

    fn execute_regions(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: &mut DeviceLane,
        mut publication: Publication<'_, '_>,
        append: Option<fixed_append::Submission<'_, '_>>,
        residents: &mut RegionValues,
    ) -> Result<()> {
        self.last_transfer_count = 0;
        #[cfg(test)]
        {
            self.last_release_counts.clear();
            self.last_release_counts
                .resize(self.program.resident_count, 0);
        }
        native.drive(
            0..self.program.steps.len(),
            &mut RoutedPorts {
                routes: self,
                inputs,
                residents,
                lane: Some(lane),
                bindings: publication.bindings.as_deref_mut(),
                maps: publication.maps,
                append,
            },
        )?;

        if self.last_transfer_count != self.program.plan.transfers.len() {
            return Err(SessionError::Internal(format!(
                "heterogeneous execution performed {} transfer(s), but the immutable plan has {}",
                self.last_transfer_count,
                self.program.plan.transfers.len()
            )));
        }

        let mark_output = |mut tensor: Tensor| {
            if self.private_arena {
                tensor.require_backing_release();
            }
            tensor
        };
        for &slot in &self.program.outputs {
            let tensor = match slot {
                OutputSlot::Repeat(index) => {
                    publication
                        .outputs
                        .repeat(index, &self.host_output_allocator, mark_output)?;
                    continue;
                }
                OutputSlot::Forward(value) => {
                    if let Some((_, map)) = publication.maps.iter().find(|(id, _)| *id == value) {
                        publication
                            .outputs
                            .push_value(crate::SessionOutput::Map((*map).clone()))?;
                        continue;
                    }
                    match Self::producerless_source(
                        &self.program.graph,
                        value,
                        &self.inputs,
                        inputs,
                    )? {
                        ProducerlessSource::ExternalInput(RegionFeed::Host(view)) => self
                            .copy_host_output_bytes(
                                view.dtype(),
                                view.shape().to_vec(),
                                view.try_as_bytes()?,
                            )?,
                        ProducerlessSource::ExternalInput(RegionFeed::Tensor(tensor)) => {
                            let metadata = self.program.graph.value(value);
                            if metadata.dtype() == DataType::String
                                && (tensor.dtype != DataType::String
                                    || as_static_shape(metadata.shape()).as_deref()
                                        != Some(tensor.shape.as_slice()))
                            {
                                return Err(SessionError::Internal(format!(
                                    "input '{}' is returned as a managed string output and requires \
                                 tensor(string) with shape {:?}; got {:?} {:?}. Supply a matching host tensor",
                                    metadata.name.as_deref().unwrap_or("<unnamed>"),
                                    metadata.shape(),
                                    tensor.dtype,
                                    tensor.shape,
                                )));
                            }
                            RegionOutputs::copy_host_tensor(&self.host_output_allocator, tensor)?
                        }
                        ProducerlessSource::Initializer(weight) => {
                            self.initializer_output(value, weight)?
                        }
                    }
                }
                OutputSlot::Resident(value, ep, slot) => {
                    if publication
                        .bindings
                        .as_ref()
                        .is_some_and(|plan| plan.bound.contains(&value))
                    {
                        publication.outputs.push_bound()?;
                        continue;
                    }
                    let resident = residents.remove(slot).ok_or_else(|| {
                        SessionError::Internal(format!(
                            "graph output value {} was never produced on EpId({})",
                            value.0, ep.0
                        ))
                    })?;
                    #[cfg(test)]
                    {
                        self.last_release_counts[slot.0] += 1;
                    }
                    match resident {
                        mut source @ (RegionValue::Readback(_)
                        | RegionValue::Opaque(_)
                        | RegionValue::FixedOutput { .. }) => {
                            let metadata = self.program.graph.value(value);
                            let shape = metadata.shape().iter().map(|dim| match dim {
                                nxrt_ir::Dim::Static(n) => Ok(*n),
                                nxrt_ir::Dim::Symbolic(s) => self.inputs.extents().get(s).copied().ok_or_else(|| SessionError::Internal(format!(
                                    "Device output #{} requires an unbound extent {s:?}. Supply all output dimensions through a prepared resident program", value.0
                                ))),
                            }).collect::<Result<Vec<_>>>()?;
                            let layout = BoundaryLayout::new(metadata.dtype(), shape)?;
                            let output = Self::device_readback(
                                &mut source,
                                lane,
                                self.host_output_allocator.provider(),
                                &layout,
                                ReadbackUse {
                                    private: false,
                                    last_reader: true,
                                },
                            )?;
                            source.release(lane.workspace.as_deref_mut())?;
                            // SAFETY: readback completed into this private, checked
                            // Host allocation. No plugin or consumer retains it.
                            unsafe { output.publish(layout)? }
                        }
                        RegionValue::Strings(tensor) => tensor,
                        // SAFETY: all regions completed and dropped their scoped
                        // bindings. This fresh resident is published just once.
                        RegionValue::Buffer(resident) => unsafe {
                            resident.publish(self.program.layouts.get(slot)?.clone())?
                        },
                    }
                }
            };
            publication.outputs.push_tensor(mark_output(tensor))?;
        }
        for (_slot, resident) in residents.drain() {
            resident.release(lane.workspace.as_deref_mut())?;
            #[cfg(test)]
            {
                self.last_release_counts[_slot.0] += 1;
            }
        }
        Ok(())
    }
}
