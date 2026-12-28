//! Fixed-shape, thread-local feedback on a strict Device plugin. A pending
//! call owns the actual submitted loans. The coordinator owns the write ticket.
use super::growth::{InputProfile, PrefixFill, PrefixSource, ProfileSource};
use super::{
    GraphStateBinding, PortMap, Result, StateDecision, TensorState, TensorStateSpec, VersionPin,
    WriteTicket, rejected,
};
use crate::{
    HostTensorAllocator, IoMeta, PendingHostTensor, Tensor,
    plugin_interop::{
        CompletedDeviceDispatch, PendingDeviceDispatch, PluginDeviceAllocation, PluginDeviceStream,
        PluginDeviceTensor, PluginOutputDisposition, PreparedDeviceInvocation, ResidentProgram,
    },
    state::{
        PublicationGuard, ResidentTransfer, ResidentTransferLimits, ResidentTransitionCost,
        StateHandle,
    },
};
use nxrt_ep_api::abi::{FixedFeedbackRun, ReadbackPrefix};
use std::{ops::ControlFlow, rc::Rc, sync::Arc};

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests;

mod transfer;
pub use transfer::ResidentTransferStep;
mod input;
pub use input::{ResidentInput, ResidentInputs, StagedResidentInput};
mod transition;
pub use transition::{
    HostTransition, ResidentTransition, ResidentTransitionPrefetch, StagedResidentTransition,
};
mod handoff;
pub use handoff::{
    PendingHostCheckpoint, PendingResidentCheckpoint, PendingResidentStandby, ResidentHandoff,
    ResidentPrefetch, ResidentReplica, ResidentStandby, StagedResidentCheckpoint,
    StagedResidentStandby,
};

struct Layout {
    // Keep explicit readback available to pins after the last plan drops.
    stream: PluginDeviceStream,
    spec: TensorStateSpec,
    // Graph inputs and outputs in compiled order. None means ordinary I/O.
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
    // Compiled input and shape in schema order, for explicit transfers.
    slots: Vec<(super::PortPair, Vec<usize>)>,
}

/// Completed immutable residents. Compatible forks share this whole bundle.
/// Identical ports on another compiled runtime grant no access to it.
pub struct ResidentState {
    layout: Rc<Layout>,
    values: Vec<PluginDeviceTensor>,
    recovery: Option<Recovery>,
}

// Store only the immutable backing. Fork, promotion and restore assign
// their own versions. A standby is a fresh transfer with no backup chain.
#[derive(Clone)]
enum Recovery {
    Host(Arc<TensorState>),
    Device(Arc<ResidentState>),
}

/// Device pins keep their publication checks across clones and forks.
pub type ResidentPin = VersionPin<ResidentState, ResidentPublication>;
/// A lineage with Device publication checks.
pub type ResidentHandle = StateHandle<ResidentState, ResidentPublication>;
/// Only this ticket can publish a step on a resident plan.
///
/// ```compile_fail
/// use nxrt_session::state::{ResidentState, ResidentTicket, WriteTicket};
/// fn bypass(ticket: WriteTicket<ResidentState>) -> ResidentTicket {
///     ticket
/// }
/// ```
pub type ResidentTicket = WriteTicket<ResidentState, ResidentPublication>;

pub enum ResidentPublication {}

impl PublicationGuard<ResidentState> for ResidentPublication {
    type Error = crate::SessionError;

    fn check(base: &ResidentState, candidate: &ResidentState) -> Result<()> {
        if Rc::ptr_eq(&base.layout, &candidate.layout) {
            // A fenced result can coexist with another reader of this plan.
            candidate.layout.stream.ensure_not_quarantined()?;
            candidate.check_standby(PluginDeviceStream::ensure_idle)?;
        } else {
            if !Arc::ptr_eq(&base.layout.spec.0, &candidate.layout.spec.0) {
                return Err(rejected("foreign resident state. Bind both plans with the same TensorStateSpec and weight group".into()));
            }
            candidate.ensure_installable()?;
        }
        Ok(())
    }
}

impl ProfileSource for ResidentState {
    const DEVICE: bool = true;
    fn spec(&self) -> &TensorStateSpec {
        &self.layout.spec
    }
    fn geometry(&self, index: usize) -> (&[usize], usize) {
        (&self.layout.slots[index].1, self.values[index].byte_len())
    }
}

impl ResidentState {
    // Recheck the backing that will actually be retained. The source may
    // already be lost and a previously valid replica may have lost a fence.
    fn check_standby(
        &self,
        check: fn(&PluginDeviceStream) -> nxrt_ep_api::Result<()>,
    ) -> Result<()> {
        if let Some(Recovery::Device(copy)) = &self.recovery {
            check(&copy.layout.stream)
                .map_err(|source| crate::SessionError::ResidentStandby { source })?;
        }
        Ok(())
    }

    fn ensure_installable(&self) -> Result<()> {
        self.layout.stream.ensure_idle()?;
        self.check_standby(PluginDeviceStream::ensure_idle)
    }

    pub fn get(&self, slot: &str) -> Option<&PluginDeviceTensor> {
        self.layout.spec.index(slot).ok().map(|i| &self.values[i])
    }

    /// Explicit full snapshot, preserving the Host spec and its isolation scope.
    pub fn download(&self, host: &HostTensorAllocator) -> Result<TensorState> {
        self.download_checked(host, || Ok(()))
    }

    fn download_checked(
        &self,
        host: &HostTensorAllocator,
        check: impl Fn() -> Result<()>,
    ) -> Result<TensorState> {
        let slots = self.readback(host).complete(self, check)?;
        Ok(self.finish_readback(slots))
    }

    fn readback<'a>(&self, host: &'a HostTensorAllocator) -> Readback<'a> {
        Readback {
            host,
            plan: ReadbackPlan::Exact,
            pending: Vec::with_capacity(self.values.len()),
        }
    }

    fn finish_readback(&self, slots: Vec<PendingHostTensor>) -> TensorState {
        TensorState {
            spec: self.layout.spec.clone(),
            values: slots.into_iter().map(PendingHostTensor::publish).collect(),
        }
    }

    /// Consume an exclusively retired bundle in schema order. Individual
    /// tensors may still have reader loans, checked by try_into_allocation.
    pub fn into_values(self) -> Vec<PluginDeviceTensor> {
        self.values
    }
}

// Keep completed Host allocations provisional through the last authority
// check. Dropping an incomplete readback refunds them without pooling.
struct Readback<'a> {
    host: &'a HostTensorAllocator,
    plan: ReadbackPlan<'a>,
    pending: Vec<PendingHostTensor>,
}

enum ReadbackPlan<'a> {
    Exact,
    Saved(&'a TensorState),
    Profile(&'a InputProfile<'a>),
}

impl<'a> Readback<'a> {
    // The saved representation and its allocator can outlive the Device.
    // A new checkpoint belongs to the requested allocator, even on a hit.
    fn reserve<'s>(
        &self,
        source: &'s ResidentState,
        i: usize,
    ) -> Result<impl FnOnce() -> Result<PendingHostTensor> + 's>
    where
        'a: 's,
    {
        enum SlotRead<'b, F> {
            Device(F),
            Host(&'b Tensor, PendingHostTensor),
        }
        let (host_value, fill) = match self.plan {
            ReadbackPlan::Exact => (None, None),
            ReadbackPlan::Saved(saved) => (Some(&saved.values[i]), None),
            ReadbackPlan::Profile(profile) => {
                // An empty prefix needs only the seed, even on a lost Device.
                let fill = profile.changes.get(i).and_then(Option::as_ref);
                let seed = fill
                    .filter(|f| f.readback_bytes() == 0)
                    .map(PrefixFill::seed);
                (seed, fill)
            }
        };
        let copy = match host_value {
            None => SlotRead::Device(source.reserve_slot(self.host, i, fill)?),
            Some(value) => {
                let output = match self.host.zeros(value.dtype, value.shape.clone()) {
                    Ok(tensor) => tensor,
                    Err(error) => {
                        return Err(crate::SessionError::CheckpointAllocation {
                            index: i,
                            bytes: match self.plan {
                                ReadbackPlan::Profile(profile) => profile.destination_bytes()?,
                                _ => source.checkpoint_bytes()?,
                            },
                            source: error,
                        });
                    }
                };
                SlotRead::Host(value, PendingHostTensor::new(output))
            }
        };
        Ok(move || match copy {
            SlotRead::Device(read) => read(),
            SlotRead::Host(value, mut output) => {
                output
                    .unique_host_bytes_mut()?
                    .copy_from_slice(value.try_as_host_bytes()?);
                Ok(output)
            }
        })
    }

    fn next_slot<'s>(&self, source: &'s ResidentState) -> (&'s str, usize) {
        let i = self.pending.len();
        (
            &source.layout.spec.0.slots[i].name,
            source.values[i].byte_len(),
        )
    }

    // Full snapshots retain every slot. Secure all of their final allocations
    // before starting I/O, even if the logical limit exceeds available credit.
    fn complete(
        mut self,
        source: &ResidentState,
        check: impl Fn() -> Result<()>,
    ) -> Result<Vec<PendingHostTensor>> {
        let reads = (self.pending.len()..source.values.len())
            .map(|i| {
                check()?;
                self.reserve(source, i)
            })
            .collect::<Result<Vec<_>>>()?;
        for read in reads {
            check()?;
            self.pending.push(read()?);
        }
        check()?;
        Ok(self.pending)
    }

    fn advance(
        mut self,
        source: &ResidentState,
        check: impl Fn() -> Result<()>,
    ) -> Result<ControlFlow<Vec<PendingHostTensor>, Self>> {
        // Explicit prefetch can yield indefinitely. Fund just the requested
        // slot and keep the remaining capacity available to other work.
        check()?;
        let read = self.reserve(source, self.pending.len())?;
        check()?;
        self.pending.push(read()?);
        check()?;
        if self.pending.len() < source.values.len() {
            Ok(ControlFlow::Continue(self))
        } else {
            Ok(ControlFlow::Break(self.pending))
        }
    }
}

impl ResidentState {
    fn reserve_slot<'a>(
        &'a self,
        host: &'a HostTensorAllocator,
        i: usize,
        fill: Option<&'a PrefixFill<'a>>,
    ) -> Result<impl FnOnce() -> Result<PendingHostTensor> + 'a> {
        let owner = host.provider();
        let value = &self.values[i];
        let slot = &self.layout.spec.0.slots[i];
        let dims = &self.layout.slots[i].1;
        if nxrt_ir::checked_expected_bytes(slot.dtype, dims) != Some(value.byte_len()) {
            return Err(rejected(format!(
                "resident slot {:?} has {} bytes for {:?} {dims:?}. Bind a matching Device profile before download",
                slot.name,
                value.byte_len(),
                slot.dtype
            )));
        }
        let failure = |source| crate::SessionError::ResidentHandoff {
            slot: slot.name.clone(),
            source,
        };
        let prefix = fill.map(|f| ReadbackPrefix {
            bytes: f.readback_bytes(),
            destination_bytes: f.workspace_bytes(),
        });
        let dims = fill.map_or(dims, |f| &f.seed().shape);
        let logical = nxrt_ir::checked_expected_bytes(slot.dtype, dims).ok_or_else(|| rejected(format!(
            "resident slot {:?} has an unaddressable {:?} shape {dims:?}, choose a smaller profile",
            slot.name, slot.dtype
        )))?;
        let required = fill.map_or(logical, PrefixFill::workspace_bytes);
        let read = self
            .layout
            .stream
            .reserve_readback_in(value, owner, prefix)
            .map_err(failure)?;
        Ok(move || {
            let mut bytes = read().map_err(failure)?;
            if required < logical || required != bytes.len() {
                return Err(rejected(format!(
                    "resident slot {:?} returned {} Host bytes, expected {required} for {:?} {dims:?}. Rebuild the readback with the destination profile",
                    slot.name,
                    bytes.len(),
                    slot.dtype
                )));
            }
            let compact = logical < required;
            let shape = if compact {
                vec![bytes.len() / slot.dtype.byte_size()]
            } else {
                dims.clone()
            };
            let buffer = bytes.take_allocation(owner).ok_or_else(|| rejected(format!(
                "resident slot {:?} readback lost exclusive Host ownership. Use the same allocation provider throughout the transfer",
                slot.name
            )))?;
            // SAFETY: the completed read initialized this exact, nonempty Host
            // allocation. take_allocation proves exclusive ownership by the
            // same provider. PrefixFill checks whole-element strides, so even
            // an oversized read is an exact flat array of the same dtype.
            let tensor =
                unsafe { Tensor::from_owned_buffer(owner.clone(), slot.dtype, shape, buffer) };
            let mut output = PendingHostTensor::new(tensor);
            if let Some(fill) = fill {
                fill.write(
                    PrefixSource::Staged(fill.readback_bytes()),
                    fill.seed().try_as_host_bytes()?,
                    output.unique_host_bytes_mut()?,
                )
                .map_err(|e| failure(nxrt_ep_api::EpError::KernelFailed(e.to_string())))?;
            }
            if compact {
                // The private allocation covered inter-row gaps. Expose only
                // the compact prefix to the graph and retain its full charge.
                let mut tensor = output.publish();
                tensor.shape.clone_from(dims);
                output = PendingHostTensor::new(tensor);
            }
            Ok(output)
        })
    }
}

/// One explicitly selected Device partition. Execution and readback remain
/// on the thread that opened the stream. No implicit Host fallback.
pub struct ResidentFeedbackSession {
    plan: PreparedDeviceInvocation,
    layout: Rc<Layout>,
}

fn shape(port: &IoMeta) -> Result<Vec<usize>> {
    nxrt_ir::as_static_shape(&port.shape)
        .filter(|dims| !dims.contains(&0))
        .ok_or_else(|| rejected(format!(
            "resident feedback requires a nonempty static shape for port {:?}, got {:?}. Select a fixed profile or use tensor execution",
            port.name, port.shape
        )))
}

impl ResidentProgram<'_> {
    /// Bind fixed feedback slots to this program's own session schema.
    /// The returned plan retains the compiled kernel independently.
    pub fn prepare_feedback(
        &self,
        spec: &TensorStateSpec,
        ports: &[GraphStateBinding<'_>],
    ) -> Result<ResidentFeedbackSession> {
        let session = self.session();
        let PortMap { pairs, outputs } = spec.map(session, ports)?;
        for port in session.inputs().iter().chain(session.outputs()) {
            shape(port)?;
        }
        let mut by_input = vec![None; session.inputs().len()];
        let mut slots = Vec::with_capacity(pairs.len());
        for (slot, pair) in pairs.into_iter().enumerate() {
            let source = &session.inputs()[pair.input];
            let target = &session.outputs()[pair.output];
            if source.shape != target.shape {
                return Err(rejected(format!(
                    "resident feedback {:?} changes shape from {:?} to {:?}, bind an invariant pair or use tensor execution",
                    spec.0.slots[slot].name, source.shape, target.shape
                )));
            }
            by_input[pair.input] = Some(slot);
            slots.push((pair, shape(source)?));
        }
        let plan = self.prepare(&vec![PluginOutputDisposition::Resident; outputs.len()])?;
        let stream = plan.open_device_stream()?;
        Ok(ResidentFeedbackSession {
            plan,
            layout: Rc::new(Layout {
                stream,
                spec: spec.clone(),
                inputs: by_input,
                outputs,
                slots,
            }),
        })
    }
}

impl TensorState {
    fn retained_slot(self: &Arc<Self>, index: usize) -> nxrt_ep_api::HostOutputBytes {
        struct Slot(Arc<TensorState>, usize);
        impl AsRef<[u8]> for Slot {
            fn as_ref(&self) -> &[u8] {
                // TensorState always owns validated contiguous Host tensors.
                // Its private slots cannot change while the snapshot is live.
                self.0.values[self.1].as_bytes()
            }
        }
        nxrt_ep_api::HostOutputBytes::retain(Slot(self.clone(), index))
    }
}

impl ResidentFeedbackSession {
    /// Explicit allocation and readback authority for this runtime.
    pub fn stream(&self) -> &PluginDeviceStream {
        &self.layout.stream
    }

    fn check_ordinary_input(&self, input: usize) -> Result<()> {
        if !matches!(self.layout.inputs.get(input), Some(None)) {
            return Err(rejected(format!(
                "input {input} is missing or bound to feedback, supply only ordinary graph inputs"
            )));
        }
        Ok(())
    }

    /// Upload one ordinary input by compiled graph index.
    pub fn upload_input(&self, input: usize, bytes: &[u8]) -> Result<PluginDeviceTensor> {
        self.check_ordinary_input(input)?;
        Ok(self.plan.upload_input(input, bytes, None)?)
    }

    /// Start a fresh lineage from an owned Host bundle. Each upload retains
    /// only its source tensor through completion or quarantine. To keep a
    /// reusable Host version, use [Self::upload_checkpoint] instead.
    pub fn start(&self, source: TensorState) -> Result<ResidentHandle> {
        Ok(ResidentHandle::with_guard(self.upload_seed(source)?))
    }

    fn upload_slot(
        &self,
        index: usize,
        bytes: nxrt_ep_api::HostOutputBytes,
        loan: &mut Option<PluginDeviceAllocation>,
    ) -> nxrt_ep_api::Result<PluginDeviceTensor> {
        let input = self.layout.slots[index].0.input;
        self.plan
            .resolve_resident(None)?
            .upload_retained_input(self.stream(), input, bytes, loan)
    }

    fn upload_seed(&self, source: TensorState) -> Result<ResidentState> {
        self.host_payload(&source)?;
        let inputs = self.reserve_inputs(
            |i| ResidentTransitionCost {
                upload_bytes: source.values[i].as_bytes().len(),
                ..Default::default()
            },
            || Ok(()),
        )?;
        let mut values = Vec::with_capacity(source.values.len());
        for (i, (tensor, mut loan)) in source.values.into_iter().zip(inputs.device).enumerate() {
            // A startup seed has no historical pins. Move one allocation at
            // a time so a lost fence cannot strand unrelated Host slots.
            let bytes = tensor.into_host_output_bytes()?;
            let uploaded = self.upload_slot(i, bytes, &mut loan).map_err(|source| {
                crate::SessionError::ResidentHandoff {
                    slot: self.layout.spec.0.slots[i].name.clone(),
                    source,
                }
            })?;
            values.push(uploaded);
        }
        Ok(ResidentState {
            layout: self.layout.clone(),
            values,
            recovery: None,
        })
    }

    fn check(&self, state: &ResidentState) -> Result<()> {
        if !Rc::ptr_eq(&self.layout, &state.layout) {
            return Err(rejected("foreign resident state, use its originating plan or call plan_handoff on the destination".into()));
        }
        Ok(())
    }

    fn check_feed_count(&self, count: usize) -> Result<()> {
        let expected = self.layout.inputs.len() - self.layout.slots.len();
        if count != expected {
            return Err(rejected(format!(
                "resident feedback expected {expected} ordinary inputs, got {count}. Omit feedback slots and supply the other ports in graph order"
            )));
        }
        Ok(())
    }

    fn inputs<'a>(
        &self,
        base: &'a ResidentState,
        feeds: &[&'a PluginDeviceTensor],
    ) -> Result<smallvec::SmallVec<&'a PluginDeviceTensor, 8>> {
        self.check(base)?;
        self.check_feed_count(feeds.len())?;
        let mut ordinary = feeds.iter().copied();
        Ok(self
            .layout
            .inputs
            .iter()
            .map(|slot| match slot {
                Some(i) => &base.values[*i],
                None => ordinary.next().expect("checked feed count"),
            })
            .collect())
    }

    /// Bind two alternating banks for a static, ordered call with no scratch.
    /// The initial bundle becomes a destination only after every reader is
    /// gone. Ordinary outputs use the same storage in both directions.
    /// Once bound, the cycle owns all supplied output allocations.
    pub fn prepare_cycle(
        &self,
        seed: &ResidentState,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        try_capture: bool,
    ) -> Result<ResidentFeedbackCycle> {
        let inputs = self.inputs(seed, feeds)?;
        if !self.plan.supports_ordered_dispatch_on(&self.layout.stream) {
            return Err(rejected("fixed feedback requires a certified ordered static Device call without scratch. Use enqueue with separate output loans".into()));
        }
        let dispatch = self.plan.prepare_bound_dispatch(
            &self.layout.stream,
            &inputs,
            outputs,
            &mut Vec::new(),
            None,
        )?;
        let pairs: Vec<_> = self
            .layout
            .slots
            .iter()
            .map(|(p, _)| (p.input, p.output))
            .collect();
        Ok(ResidentFeedbackCycle {
            layout: self.layout.clone(),
            cycle: self
                .layout
                .stream
                .prepare_fixed_feedback(dispatch, &pairs, try_capture)?,
        })
    }

    /// Run and fence a real first step with a scratch budget. Publish or
    /// discard it like any other step. The returned scratch describes only
    /// this invocation. A later request exceeding its loans fails closed.
    pub fn warmup(
        &self,
        ticket: ResidentTicket,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<ReadyResidentStep> {
        let done = self.warmup_from(
            &ticket,
            ticket.base().get(),
            feeds,
            outputs,
            scratch_byte_limit,
        )?;
        ReadyResidentStep::new(ticket, self.layout.clone(), done)
    }

    fn warmup_from<T, G>(
        &self,
        ticket: &WriteTicket<T, G>,
        base: &ResidentState,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<CompletedDeviceDispatch> {
        ticket.ensure_active()?;
        let mut bound = self.plan.prepare_budgeted_dispatch(
            &self.layout.stream,
            &self.inputs(base, feeds)?,
            outputs,
            &mut Vec::new(),
            scratch_byte_limit,
            None,
        )?;
        ticket.ensure_active()?;
        Ok(bound.run()?)
    }

    /// Supply only non-feedback inputs, in graph order. Supply a separate
    /// exclusive allocation for *every* graph output, plus ordered scratch.
    /// Successful binding transfers those loans to the dispatch.
    pub fn enqueue(
        &self,
        ticket: ResidentTicket,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch: &mut Vec<PluginDeviceAllocation>,
    ) -> Result<PendingResidentStep> {
        let dispatch = self.enqueue_from(&ticket, ticket.base().get(), feeds, outputs, scratch)?;
        Ok(PendingResidentStep::new(
            ticket,
            self.layout.clone(),
            dispatch,
        ))
    }

    fn enqueue_from<T, G>(
        &self,
        ticket: &WriteTicket<T, G>,
        base: &ResidentState,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch: &mut Vec<PluginDeviceAllocation>,
    ) -> Result<PendingDeviceDispatch> {
        ticket.ensure_active()?;
        let mut bound = self.plan.prepare_bound_dispatch(
            &self.layout.stream,
            &self.inputs(base, feeds)?,
            outputs,
            scratch,
            None,
        )?;
        ticket.ensure_active()?;
        Ok(bound.enqueue()?)
    }
}

/// Fixed bindings for a single stream. Direction follows the ticket's base,
/// so discarding a completed step never advances the cycle. A fork or an
/// outstanding reader can prevent reuse. Keep the ordinary plan for overflow.
pub struct ResidentFeedbackCycle {
    layout: Rc<Layout>,
    cycle: nxrt_ep_api::abi::FixedDeviceFeedback,
}

/// A fenced candidate or the original reservation before any submission.
#[must_use]
pub enum ResidentCycleRun {
    Ready(ReadyResidentStep),
    /// Release readers and retry, or use independent output loans on the
    /// originating plan. Dropping the ticket aborts this reservation.
    Pinned {
        /// First pinned output in compiled graph order, including feedback.
        output: usize,
        ticket: ResidentTicket,
    },
}

impl ResidentFeedbackCycle {
    /// Each direction may independently accept or decline graph capture.
    pub fn captured_count(&self) -> usize {
        self.cycle.captured_count()
    }

    /// Release the executable(s) and disable future recording. Current
    /// snapshots and the fixed addresses stay live for ordinary dispatch.
    pub fn retire_captures(&mut self) -> Result<usize> {
        Ok(self.cycle.retire_captures()?)
    }

    /// Refill an ordinary compiled input by graph index. First release
    /// the uploaded tensor and all other readers. Feedback is never writable here.
    pub fn refill_input(&mut self, input: usize, bytes: &[u8]) -> Result<()> {
        Ok(self.cycle.refill_input(input, bytes)?)
    }

    /// Synchronously copy into a fixed ordinary input on the same runtime.
    /// False leaves the old feed intact and permits explicit Host staging.
    /// A transfer error must propagate without retrying via another route.
    #[must_use = "check for a declined copy before replaying the cycle"]
    pub fn try_refill_from_device(
        &mut self,
        input: usize,
        source: &PluginDeviceStream,
        value: &PluginDeviceTensor,
    ) -> Result<bool> {
        Ok(self.cycle.try_refill_from_device(input, source, value)?)
    }

    /// Copy a completed Device value to an ordinary, fixed-address input
    /// through a bounded Host workspace. Drop before finish to cancel.
    /// This borrows the cycle exclusively without reserving a state writer.
    pub fn stage_refill_via_host(
        &mut self,
        input: usize,
        source: &PluginDeviceStream,
        value: &PluginDeviceTensor,
        host_limit: usize,
    ) -> Result<nxrt_ep_api::abi::StagedDeviceRefill<'_>> {
        Ok(self
            .cycle
            .stage_refill_via_host(input, source, value, host_limit)?)
    }

    /// Run and fence synchronously, leaving publication to the caller.
    /// Abort the reservation if any destination is still pinned.
    pub fn run(&mut self, ticket: ResidentTicket) -> Result<ReadyResidentStep> {
        match self.try_run(ticket)? {
            ResidentCycleRun::Ready(step) => Ok(step),
            ResidentCycleRun::Pinned { output, .. } => Err(rejected(format!(
                "fixed Device feedback output {output} is still pinned. Release snapshots, outputs and readers or use try_run with separate dispatch storage"
            ))),
        }
    }

    /// Like [Self::run], but return the original ticket on destination
    /// contention. The same receipt and cancellation handle remain valid.
    /// Invalid bindings and execution failures always consume the ticket.
    pub fn try_run(&mut self, ticket: ResidentTicket) -> Result<ResidentCycleRun> {
        ticket.ensure_active()?;
        let base = ticket.base().get();
        if !Rc::ptr_eq(&self.layout, &base.layout) {
            return Err(rejected(
                "foreign resident state. Prepare a cycle on its originating plan".into(),
            ));
        }
        match self.cycle.try_run(&base.values)? {
            FixedFeedbackRun::Completed(completed) => {
                ReadyResidentStep::new(ticket, self.layout.clone(), completed)
                    .map(ResidentCycleRun::Ready)
            }
            FixedFeedbackRun::Pinned { output } => {
                ticket.ensure_active()?;
                Ok(ResidentCycleRun::Pinned { output, ticket })
            }
        }
    }
}

/// No output or publication right is accessible until the stream fence.
/// Explicitly finish even after cancellation to surface provider failures.
/// Dropping an unfinished step cancels and synchronously drains its stream.
#[must_use = "finish the dispatch to check completion and release loans"]
pub struct PendingResidentStep<T = ResidentState, G = ResidentPublication> {
    // A transition runs on the destination, while the ticket still pins
    // the source profile until publication.
    layout: Rc<Layout>,
    submitted: Option<(WriteTicket<T, G>, PendingDeviceDispatch)>,
}

impl<T, G> PendingResidentStep<T, G> {
    fn new(ticket: WriteTicket<T, G>, layout: Rc<Layout>, dispatch: PendingDeviceDispatch) -> Self {
        Self {
            layout,
            submitted: Some((ticket, dispatch)),
        }
    }

    pub fn finish(mut self) -> Result<ReadyResidentStep<T, G>> {
        let (ticket, dispatch) = self.submitted.take().expect("pending dispatch");
        // Always settle Compute and Flush first, even after losing the ticket.
        ReadyResidentStep::new(ticket, self.layout.clone(), dispatch.finish_with_scratch()?)
    }
}

impl<T, G> ReadyResidentStep<T, G> {
    fn new(
        ticket: WriteTicket<T, G>,
        layout: Rc<Layout>,
        completed: CompletedDeviceDispatch,
    ) -> Result<Self> {
        ticket.ensure_active()?;
        if completed.outputs.len() != layout.outputs.len() {
            return Err(rejected(format!(
                "resident feedback expected {} completed outputs, got {}. Discard this step and check the compiled partition",
                layout.outputs.len(),
                completed.outputs.len()
            )));
        }
        let mut outputs = Vec::with_capacity(layout.outputs.len() - layout.slots.len());
        let mut next: Vec<_> = layout.slots.iter().map(|_| None).collect();
        for (value, slot) in completed.outputs.into_iter().zip(&layout.outputs) {
            if let Some(i) = slot {
                next[*i] = Some(value);
            } else {
                outputs.push(value);
            }
        }
        let values = next
            .into_iter()
            .map(|v| v.expect("complete feedback map"))
            .collect();
        Ok(ReadyResidentStep {
            ticket,
            state: ResidentState {
                layout,
                values,
                recovery: None,
            },
            outputs,
            scratch: completed.scratch,
        })
    }
}

impl<T, G> Drop for PendingResidentStep<T, G> {
    fn drop(&mut self) {
        if let Some((ticket, dispatch)) = self.submitted.take() {
            ticket.cancellation().cancel();
            if let Err(error) = dispatch.finish() {
                tracing::error!(
                    %error, "failed to drain abandoned resident feedback, check Device completion before reuse"
                );
            }
        }
    }
}

/// A fenced, private replacement. Only publication releases output handles.
/// Dropping this value aborts without mutating the committed state.
#[must_use = "publish or discard the completed step"]
pub struct ReadyResidentStep<T = ResidentState, G = ResidentPublication> {
    ticket: WriteTicket<T, G>,
    state: ResidentState,
    outputs: Vec<PluginDeviceTensor>,
    /// Exclusive scratch returned after completion.
    pub scratch: Vec<PluginDeviceAllocation>,
}

/// Successful commit with the exact version, ordinary outputs in graph
/// order and any scratch that was not already reclaimed after the fence.
pub struct PublishedResidentStep {
    pub state: ResidentPin,
    pub outputs: Vec<PluginDeviceTensor>,
    pub scratch: Vec<PluginDeviceAllocation>,
}

/// Temporary view of ordinary outputs in graph order, excluding feedback
/// slots. No Device handle can be retained or rebound by a decision.
///
/// ```compile_fail
/// use nxrt_session::state::ResidentCandidate;
/// fn escape<'a>(view: ResidentCandidate<'a>) -> &'a [u8] {
///     view.with_readback(0, 4, |bytes| bytes).unwrap()
/// }
/// ```
pub struct ResidentCandidate<'a, T = ResidentState, G = ResidentPublication>(
    &'a ReadyResidentStep<T, G>,
);

impl<T, G> ResidentCandidate<'_, T, G> {
    pub fn output_count(&self) -> usize {
        self.0.outputs.len()
    }

    /// Explicitly inspect one output via a synchronous Host copy. The byte
    /// limit applies to this read. Keep any derived data private until commit.
    pub fn with_readback<R>(
        &self,
        output: usize,
        byte_limit: usize,
        inspect: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        let step = self.0;
        step.ticket.ensure_active()?;
        let value = step.outputs.get(output).ok_or_else(|| {
            rejected(format!(
                "resident candidate has {} ordinary outputs, select a valid zero-based index instead of {output}",
                self.output_count()
            ))
        })?;
        if value.byte_len() > byte_limit {
            return Err(rejected(format!(
                "resident output {output} requires {} Host bytes, exceeding the {byte_limit}-byte readback limit. Increase the limit or decide without readback",
                value.byte_len()
            )));
        }
        let result = step.state.layout.stream.with_readback(value, |bytes| {
            step.ticket.ensure_active().map(|()| inspect(bytes))
        })??;
        step.ticket.ensure_active()?;
        Ok(result)
    }
}

impl ReadyResidentStep {
    /// Decide once outside coordinator locks. Returning Abort, an error or
    /// unwinding discards all candidate outputs. Do not perform external
    /// effects here. Only a successful publication authorizes delivery.
    pub fn publish_with_decision(
        self,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<PublishedResidentStep>> {
        self.accepted(decide)?.map(Self::publish).transpose()
    }

    fn accepted(
        self,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<Self>> {
        self.ticket.ensure_active()?;
        ResidentPublication::check(self.ticket.base().get(), &self.state)?;
        match decide(ResidentCandidate(&self))? {
            StateDecision::Abort => Ok(None),
            StateDecision::Publish => Ok(Some(self)),
        }
    }

    pub fn publish(self) -> Result<PublishedResidentStep> {
        self.ticket.ensure_active()?;
        Ok(PublishedResidentStep {
            state: self.ticket.publish_pinned(self.state)?,
            outputs: self.outputs,
            scratch: self.scratch,
        })
    }
}
