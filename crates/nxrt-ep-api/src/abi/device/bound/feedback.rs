//! Two fixed calls over the same set of allocations. Swap only paired ports.
//! Keep both sequences private: neither may run without the output loan check.
use super::*;

/// A single ordered, static, scratch-free invocation and its inverse binding.
/// Each direction records independently on first use if capture was requested.
/// A returned tensor pins its backing, including through prepared readers.
pub struct FixedDeviceFeedback {
    directions: [FixedDeviceSequence; 2],
    record: [bool; 2],
    inputs: Vec<usize>,
}

fn partition(call: &BoundCall) -> &Partition {
    let Some(DeviceGeometry::Static(partition)) = call.state.shared.ports.device() else {
        unreachable!("fixed admission requires a static contract")
    };
    partition
}

fn input(call: &BoundCall, index: usize) -> &Rc<DeviceBuffer> {
    let value = call.context.device_inputs()[index]
        .as_ref()
        .expect("resident input");
    let HostOrtValueStorage::Resident(buffer) = &value.storage else {
        unreachable!("fixed resident input")
    };
    buffer
}

fn output(call: &BoundCall, index: usize) -> &Rc<DeviceBuffer> {
    let value = call
        .context
        .bound_device_output(index)
        .expect("bound output");
    let HostOrtValueStorage::BoundDeviceOutput(buffer) = &value.storage else {
        unreachable!("fixed bound output")
    };
    buffer
}

impl PluginDeviceStream {
    /// Consume a prebound call. Each (input, output) pair must have the
    /// same compiled type and shape. Unpaired inputs are common feeds and
    /// unpaired outputs share one destination across directions. Preparation
    /// never writes the initial inputs. No extra Device storage is allocated
    /// by the host for the reverse call.
    pub fn prepare_fixed_feedback(
        &self,
        dispatch: PreparedDeviceDispatch,
        pairs: &[(usize, usize)],
        try_capture: bool,
    ) -> Result<FixedDeviceFeedback> {
        let admitted = self.admit_dispatches(&mut [dispatch], SequenceAdmission::Fixed)?;
        let forward = &admitted.calls[0];
        let shared = &forward.state.shared;
        let partition = partition(forward);
        if pairs.is_empty() {
            return Err(kernel_error(
                "fixed Device feedback needs at least one (input, output) pair; use a fixed sequence for stateless calls",
            ));
        }
        let mut reads: Vec<_> = (0..partition.inputs.len())
            .map(|i| input(forward, i))
            .collect();
        let mut writes: Vec<_> = (0..partition.outputs.len())
            .map(|i| output(forward, i))
            .collect();
        let mut used_inputs = HashSet::new();
        let mut used_outputs = HashSet::new();
        for &(i, o) in pairs {
            let invalid = || {
                kernel_error(format!(
                    "invalid fixed Device feedback input {i} and output {o}; bind distinct existing ports of identical type and shape"
                ))
            };
            let a = partition.inputs.get(i).ok_or_else(invalid)?;
            let b = partition.outputs.get(o).ok_or_else(invalid)?;
            if !used_inputs.insert(i)
                || !used_outputs.insert(o)
                || a.dtype != b.dtype
                || a.shape != b.shape
            {
                return Err(invalid());
            }
            std::mem::swap(&mut reads[i], &mut writes[o]);
        }
        // Binding already checked runtime, geometry and distinct live tokens.
        // This permutation preserves the complete live set in each call.
        let inputs = partition
            .inputs
            .iter()
            .zip(reads)
            .map(|(spec, buffer)| {
                spec.value(HostOrtValueStorage::Resident(buffer.clone()))
                    .map(Some)
            })
            .collect::<Result<_>>()?;
        let outputs = partition
            .outputs
            .iter()
            .zip(writes)
            .map(|(spec, buffer)| {
                spec.value(HostOrtValueStorage::BoundDeviceOutput(buffer.clone()))
            })
            .collect::<Result<_>>()?;
        let live = forward
            .context
            .device_scratch()
            .expect("bound scratch")
            .borrow()
            .live
            .clone();
        let reverse = bind_call(
            State::create(shared)?,
            inputs,
            outputs,
            live,
            Some((self, DispatchWorkspace::Loans(&mut Vec::new()))),
            vec![],
        );
        Ok(FixedDeviceFeedback {
            directions: [
                self.fixed_sequence(admitted.calls, admitted.edges),
                self.fixed_sequence(vec![reverse], Vec::new()),
            ],
            inputs: pairs.iter().map(|&(i, _)| i).collect(),
            record: [try_capture; 2],
        })
    }
}

/// Only the destination loan check can decline before submission.
/// No capture, execution or fence error is retryable through this outcome.
#[must_use]
pub enum FixedFeedbackRun {
    Completed(CompletedDeviceDispatch),
    /// First compiled output with an outstanding reader.
    Pinned {
        output: usize,
    },
}

impl FixedDeviceFeedback {
    /// Number of directions with a live backend executable.
    pub fn captured_count(&self) -> usize {
        self.directions.iter().filter(|d| d.is_captured()).count()
    }

    /// Release recorded executables while preserving both bindings. Disable
    /// future capture attempts, including for a direction that has not run.
    pub fn retire_captures(&mut self) -> Result<usize> {
        let mut retired = 0;
        for direction in &mut self.directions {
            retired += usize::from(direction.retire_capture()?);
        }
        self.record = [false; 2];
        Ok(retired)
    }

    /// Update one ordinary feed after dropping its original owner and other
    /// readers. The same input address is stable across both executables.
    pub fn refill_input(&mut self, index: usize, bytes: &[u8]) -> Result<()> {
        self.refill_target(index, bytes.len())?.write(bytes)
    }

    fn refill_target(&mut self, index: usize, len: usize) -> Result<RefillTarget<'_>> {
        if self.inputs.contains(&index) {
            return Err(kernel_error(format!(
                "fixed Device input {index} is feedback; refill only unpaired inputs or prepare another cycle for new history"
            )));
        }
        let [first, other] = &mut self.directions;
        first.refill_target(
            0,
            index,
            len,
            other.calls.as_deref().ok_or_else(invalidated)?,
        )
    }

    fn device_refill_target(
        &mut self,
        index: usize,
        source: &PluginDeviceStream,
        tensor: &PluginDeviceTensor,
    ) -> Result<RefillTarget<'_>> {
        let target = self.refill_target(index, tensor.byte_len())?;
        let calls = target.sequence.calls.as_ref().ok_or_else(invalidated)?;
        source.check_input_source(tensor, partition(&calls[0]), index)?;
        Ok(target)
    }

    /// Synchronously copy to a fixed ordinary feed without Host staging.
    /// False means different runtimes or CanCopy declined before submission.
    /// Only then may the caller choose an explicit Host bridge.
    #[must_use = "check for a declined copy before replaying the cycle"]
    pub fn try_refill_from_device(
        &mut self,
        index: usize,
        source: &PluginDeviceStream,
        tensor: &PluginDeviceTensor,
    ) -> Result<bool> {
        self.device_refill_target(index, source, tensor)?
            .try_copy_local(source, tensor)
    }

    /// Read a completed tensor into one Host workspace for an ordinary feed.
    /// This permits cancellation even on a shared runtime. No source handle
    /// is needed after synchronous readback.
    pub fn stage_refill_via_host(
        &mut self,
        index: usize,
        source: &PluginDeviceStream,
        tensor: &PluginDeviceTensor,
        host_limit: usize,
    ) -> Result<StagedDeviceRefill<'_>> {
        let len = tensor.byte_len();
        let target = self.device_refill_target(index, source, tensor)?;
        let sequence = &target.sequence;
        if len > host_limit {
            return Err(kernel_error(format!(
                "fixed Device input {index} requires {len} Host staging bytes, limit {host_limit}. Increase the budget or use a compatible shared binding"
            )));
        }
        sequence.stream.ensure_idle()?;
        let workspace = WorkspaceReadback(&sequence.stream.transfers);
        let staging = workspace.finish(source.readback_staging(&tensor.0, workspace)?);
        Ok(StagedDeviceRefill { target, staging })
    }

    /// Select the direction by the complete ordered input bank, never by
    /// call count. The caller may abort after completion and retry the same
    /// base. Previous outputs and all readers of the destination must have
    /// retired. The returned tensors are ordered by compiled output port.
    pub fn try_run(&mut self, base: &[PluginDeviceTensor]) -> Result<FixedFeedbackRun> {
        let mut selected = None;
        for (index, direction) in self.directions.iter().enumerate() {
            let calls = direction.calls.as_ref().ok_or_else(invalidated)?;
            if base.len() == self.inputs.len() && self.inputs.iter().zip(base).all(|(&i, tensor)| {
                matches!(&tensor.0.storage, HostOrtValueStorage::Resident(buffer) if Rc::ptr_eq(input(&calls[0], i), buffer))
            }) {
                selected = Some(index);
            }
        }
        let index = selected.ok_or_else(|| kernel_error(
            "fixed Device feedback requires one complete input bank in pair order; prepare another cycle for a different history"
        ))?;
        let direction = &mut self.directions[index];
        let call = &direction.calls.as_ref().expect("live calls")[0];
        // Exactly one Rc per call: a paired destination is read by the
        // opposite direction, ordinary destinations are shared writes.
        // Nothing can acquire a new loan during this exclusive thread-local
        // call. Never release those two internal owners to the caller.
        for i in 0..partition(call).outputs.len() {
            if Rc::strong_count(output(call, i)) != 2 {
                direction.stream.ensure_not_quarantined()?;
                return Ok(FixedFeedbackRun::Pinned { output: i });
            }
        }
        if self.record[index] {
            direction.run_with_capture_attempt()?;
            self.record[index] = false;
        } else {
            direction.run()?;
        }
        let call = &direction.calls.as_ref().expect("completed calls")[0];
        let outputs = partition(call)
            .outputs
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                spec.value(HostOrtValueStorage::Resident(output(call, i).clone()))
                    .map(PluginDeviceTensor)
            })
            .collect::<Result<_>>()?;
        Ok(FixedFeedbackRun::Completed(CompletedDeviceDispatch {
            outputs,
            scratch: vec![],
        }))
    }
}

fn invalidated() -> EpError {
    kernel_error(
        "fixed Device feedback lost a direction after submission failure; prepare a new cycle from the committed state on a healthy runtime",
    )
}
