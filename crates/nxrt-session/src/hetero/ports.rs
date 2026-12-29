//! Bind region inputs, Device outputs and fixed sequence workspace.

use super::*;

pub(super) struct RegionInput {
    pub(super) slot: RegionSlot,
    pub(super) value: ValueId,
    pub(super) name: String,
    pub(super) owner: EpId,
    pub(super) source: InputSource,
}

#[derive(Clone, Copy)]
pub(super) enum InputSource {
    External,
    // Only a prior Device output can be forwarded within a submission.
    // All other residents, including repeated uploads, use the bound slot.
    Resident(Option<ProducerPort>),
    // The only fresh cross-provider input to an opaque Device call.
    Upload(EpId, RegionSlot),
    Materialize {
        transfer: Transfer,
        source: RegionSlot,
        action: Materialization,
    },
}

#[derive(Clone, Copy)]
pub(super) struct ReadbackUse {
    pub(super) private: bool,
    pub(super) last_reader: bool,
}

impl RegionInput {
    // Only a fresh upload can seed a private binding. Existing Device
    // realizations must stay visible to their other planned readers.
    pub(super) fn can_refill_from_host(&self) -> bool {
        matches!(self.source, InputSource::External | InputSource::Upload(..))
    }

    pub(super) fn device_tensor<'a>(
        &self,
        residents: &'a RegionValues,
    ) -> nxrt_ep_api::Result<&'a nxrt_ep_api::abi::PluginDeviceTensor> {
        match residents.get(self.slot) {
            Some(RegionValue::Opaque(tensor)) => Ok(tensor),
            _ => Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "Device input '{}' has no resident tensor on planned EpId({}). Check the producer and its planned release before binding",
                self.name, self.owner.0
            ))),
        }
    }

    /// Schedule one copy on the first consumer per destination. Subsequent
    /// consumers borrow the realization until its planned release.
    pub(super) fn plan(
        graph: &Graph,
        plan: &HeterogeneousPlan,
        transfers: &RegionTransfers,
        slots: &mut RegionSlots,
        partition: &Partition,
        value: ValueId,
        name: String,
    ) -> Result<Self> {
        let destination = partition.ep;
        let Some(node) = graph.value(value).producer() else {
            let (slot, source) = slots.external(value, destination, partition.is_compiled_device());
            return Ok(Self {
                value,
                name,
                owner: destination,
                slot,
                source,
            });
        };
        let Some(&producer) = plan.node_placement.get(&node) else {
            return Err(SessionError::Internal(format!(
                "producer node #{} of boundary value #{} has no selected provider; replan placement",
                node.0, value.0,
            )));
        };
        let owner = if plan
            .shared_host_boundaries
            .binary_search(&(producer, destination))
            .is_ok()
        {
            producer
        } else {
            destination
        };
        let (slot, fresh) = slots.bind(value, owner);
        let source = if producer == owner || !fresh {
            InputSource::Resident(None)
        } else {
            let (transfer, route) = transfers.get(value, producer, owner)?;
            let source = slots.bind(value, producer).0;
            match route {
                TransferRoute::Upload => InputSource::Upload(producer, source),
                TransferRoute::Materialize(action) => InputSource::Materialize {
                    transfer,
                    source,
                    action,
                },
            }
        };
        Ok(Self {
            value,
            name,
            owner,
            slot,
            source,
        })
    }
}

pub(super) fn resident_device_stream_requirement(graph: &Graph, value: ValueId) -> String {
    let name = graph.value(value).name.as_deref().unwrap_or("<unnamed>");
    format!(
        "Device input #{} ('{name}') requires a resident Device value. Select a stream-aware registration",
        value.0,
    )
}

pub(super) fn synchronous_device_cut_resident_input(
    plan: &HeterogeneousPlan,
    graph: &Graph,
) -> Result<Option<ValueId>> {
    let mut slots = RegionSlots::default();
    let transfers = plan.resolve_transfers(graph)?;
    // Host consumers cannot reserve an upload on the Device slot.
    for partition in &plan.partitions {
        let PartitionExecution::CompiledDevice(_, inputs) = &partition.execution else {
            continue;
        };
        for &value in inputs.values() {
            let input = RegionInput::plan(
                graph,
                plan,
                &transfers,
                &mut slots,
                partition,
                value,
                subgraph_value_name(value),
            )?;
            if matches!(input.source, InputSource::Resident(_)) {
                return Ok(Some(value));
            }
        }
    }
    Ok(None)
}

/// One step per source partition in the same order. Keep the hot owner
/// key here. Node lists and Host offers live only in the selected plan.
pub(super) struct RegionStep {
    pub(super) output_slots: Box<[RegionSlot]>,
    // Source positions, in output order. Only Native Host regions can
    // return managed values in addition to their prebound writes.
    pub(super) string_slots: Box<[usize]>,
    pub(super) ep: EpId,
    pub(super) input_feeds: Vec<RegionInput>,
    pub(super) output_values: Vec<ValueId>,
    pub(super) runner: RegionTarget,
    pub(super) release_after: Vec<RegionRelease>,
}

impl RegionStep {
    // Used only for indices admitted as Device calls by the region program.
    pub(super) fn device_call(&self) -> &DeviceCall {
        let RegionTarget::Device(call) = &self.runner else {
            unreachable!("expected a planned Device call");
        };
        call
    }
}

// A fixed submission owns uploads and internal outputs through their last
// Device reader. A later Host transfer always needs a resident entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RegionRelease {
    Resident(ValueId, EpId, RegionSlot),
    DevicePort(ValueId, EpId, RegionSlot),
}

impl RegionRelease {
    pub(super) fn slot(self) -> RegionSlot {
        match self {
            Self::Resident(_, _, slot) | Self::DevicePort(_, _, slot) => slot,
        }
    }
    pub(super) fn key(self) -> (ValueId, EpId) {
        match self {
            Self::Resident(value, ep, _) | Self::DevicePort(value, ep, _) => (value, ep),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum CompletedBatch {
    Ordinary(usize),
    PrivatePorts(usize),
}

impl CompletedBatch {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Ordinary(count) | Self::PrivatePorts(count) => count,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct NativeRegionId(pub(super) usize);

pub(super) enum RegionTarget {
    Native(NativeRegionId),
    Device(DeviceCall),
}

pub(super) struct DeviceCall {
    pub(super) invocation: nxrt_ep_api::abi::PreparedDeviceInvocation,
    pub(super) ports: DevicePorts,
    // Largest contiguous eager submission starting here, before stream certification.
    pub(super) max_calls: usize,
    // CPU-only suffix after THIS call, including when a stream declines
    // the next candidate and shortens a planned submission.
    pub(super) independent_cpu: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProducerPort {
    pub(super) region: usize,
    pub(super) output: usize,
}

// A fixed binding must contain the origin and every Device reader.
// Bounds are inclusive region indices. A Host mirror reads after the fence
// and does not extend the Device submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FixedSpan {
    pub(super) first: usize,
    pub(super) last: usize,
}

#[derive(Clone, Copy)]
pub(super) struct InlineDestination {
    pub(super) slot: RegionSlot,
    pub(super) owner: EpId,
}

pub(super) enum DevicePorts {
    Inline(Box<[Option<InlineDestination>]>),
    Streamed(StreamPorts),
}

pub(super) struct StreamPorts {
    pub(super) fixed: Option<FixedSpan>,
    pub(super) refills: std::ops::Range<usize>,
    pub(super) readbacks: std::ops::Range<usize>,
}

impl DevicePorts {
    pub(super) fn new(region: usize, disposition: PluginOutputDisposition) -> Self {
        match disposition {
            PluginOutputDisposition::Host => Self::Inline(Box::default()),
            PluginOutputDisposition::Resident => Self::Streamed(StreamPorts {
                fixed: Some(FixedSpan {
                    first: region,
                    last: region,
                }),
                refills: 0..0,
                readbacks: 0..0,
            }),
        }
    }

    pub(super) fn streamed(&self) -> &StreamPorts {
        let Self::Streamed(ports) = self else {
            unreachable!("only streamed Device regions have sequence ports")
        };
        ports
    }

    pub(super) fn streamed_mut(&mut self) -> &mut StreamPorts {
        let Self::Streamed(ports) = self else {
            unreachable!("only streamed Device regions plan fixed spans")
        };
        ports
    }
}

// Synchronous kernels download all outputs during Compute. Bind a private
// download straight to its one Host realization. Materialize occurs only
// on the first reader per destination, so later readers share that slot.
pub(super) fn plan_inline_destinations(steps: &mut [RegionStep]) {
    let mut destinations = HashMap::new();
    for (index, step) in steps.iter().enumerate() {
        for (feed, input) in step.input_feeds.iter().enumerate() {
            if let InputSource::Materialize {
                source,
                action: Materialization::Readback(usage),
                ..
            } = input.source
                && usage.private
            {
                destinations
                    .entry(source.0)
                    .and_modify(|single| *single = None)
                    .or_insert(Some((index, feed)));
            }
        }
    }
    for index in 0..steps.len() {
        let (step, later) = steps[index..].split_first_mut().expect("in bounds");
        let RegionTarget::Device(call) = &mut step.runner else {
            continue;
        };
        call.ports = DevicePorts::Inline(
            step.output_slots
                .iter()
                .map(|source| {
                    let (consumer, feed) = destinations.remove(&source.0)??;
                    let input = &mut later[consumer - index - 1].input_feeds[feed];
                    input.source = InputSource::Resident(None);
                    Some(InlineDestination {
                        slot: input.slot,
                        owner: input.owner,
                    })
                })
                .collect(),
        );
    }
}

impl InputSource {
    pub(super) fn forwarded(self, first: usize) -> Option<(usize, usize)> {
        let Self::Resident(Some(producer)) = self else {
            return None;
        };
        Some((producer.region.checked_sub(first)?, producer.output))
    }
}

#[derive(Default)]
pub(crate) struct DeviceLane {
    // Release graph handles and their resident bindings before the stream.
    pub(super) fixed_sequences: Option<FixedSequences>,
    // Only an explicitly retained lane can see the same region again.
    pub(super) workspace: Option<Box<DeviceWorkspace>>,
    pub(super) stream: Option<nxrt_ep_api::abi::PluginDeviceStream>,
}

impl DeviceLane {
    pub(crate) fn retire_captures(&mut self, only: Option<usize>) -> Result<bool> {
        let Some(FixedSequences { starts, .. }) = &mut self.fixed_sequences else {
            return Ok(false);
        };
        let mut batch = smallvec::SmallVec::<_, 4>::new();
        match only {
            Some(index) => batch.extend(starts.get_mut(&index).and_then(FixedSequence::prepared)),
            None => batch.extend(starts.values_mut().filter_map(FixedSequence::prepared)),
        }
        if batch.is_empty() {
            return Ok(false);
        }
        let stream = self.stream.as_ref().ok_or_else(|| {
            SessionError::Internal(
                "fixed Device bindings lost their recording stream. Recreate the execution lane"
                    .into(),
            )
        })?;
        Ok(stream.retire_captures(&mut batch)? != 0)
    }
}

pub(super) struct FixedSequences {
    pub(super) starts: HashMap<usize, FixedSequence>,
    pub(super) policy: FixedSequencePolicy,
}

impl FixedSequences {
    pub(super) fn new(policy: FixedSequencePolicy) -> Self {
        Self {
            starts: HashMap::new(),
            policy,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FixedSequencePolicy {
    Automatic,
    Reuse,
    Capture,
}

#[derive(Default)]
pub(super) struct DeviceWorkspace {
    pub(super) region_scratch: HashMap<usize, Vec<PluginDeviceAllocation>>,
    pub(super) bindings: DeviceBindings,
    pub(super) dispatches: Vec<nxrt_ep_api::abi::PreparedDeviceDispatch>,
}

#[derive(Default)]
pub(super) struct DeviceBindings {
    pub(super) ports: PluginDevicePorts,
    // Successful binding drains the allocations. Only capacity survives.
    pub(super) output_slots: Vec<PluginDeviceAllocation>,
}

/// Compiled once in region order. Both tables use absolute (region, port)
/// indices so different lanes can select different closed prefixes.
#[derive(Default)]
pub(super) struct FixedPorts {
    pub(super) refills: Vec<(usize, usize)>,
    pub(super) readbacks: Vec<(usize, usize)>,
}

impl RegionProgram {
    // The selected sequence is contiguous. The endpoints bound its ports
    // even when a boundary call has no ingress or no readback.
    fn fixed_bounds(&self, first: usize, calls: usize) -> (&StreamPorts, &StreamPorts) {
        let at = |index: usize| self.steps[index].device_call().ports.streamed();
        (at(first), at(first + calls - 1))
    }

    pub(super) fn fixed_refills(&self, first: usize, calls: usize) -> &[(usize, usize)] {
        let (start, end) = self.fixed_bounds(first, calls);
        &self.fixed_ports.refills[start.refills.start..end.refills.end]
    }

    pub(super) fn fixed_readbacks(&self, first: usize, calls: usize) -> &[(usize, usize)] {
        let (start, end) = self.fixed_bounds(first, calls);
        &self.fixed_ports.readbacks[start.readbacks.start..end.readbacks.end]
    }
}

pub(super) enum FixedSequence {
    Declined,
    Failed,
    ReleasedAfterAttempt,
    Prepared {
        sequence: nxrt_ep_api::abi::FixedDeviceSequence,
        calls: usize,
        recording: FixedRecording,
    },
}

impl FixedSequence {
    fn prepared(&mut self) -> Option<&mut nxrt_ep_api::abi::FixedDeviceSequence> {
        match self {
            Self::Prepared { sequence, .. } => Some(sequence),
            Self::Declined | Self::Failed | Self::ReleasedAfterAttempt => None,
        }
    }
}

/// An eager submission cannot retain a binding beyond its scheduled release.
pub(super) fn can_share_fence(
    ep: EpId,
    release_after: &[RegionRelease],
    next: &[RegionInput],
) -> bool {
    !release_after.iter().any(|release| release.key().1 == ep)
        && next.iter().all(|input| {
            input.owner == ep
                && (matches!(input.source, InputSource::Resident(_))
                    || input.can_refill_from_host())
        })
}

/// Output order and backing selection are fixed by the finalized cover.
/// Only repeated positions need an independent copy of an earlier result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OutputSlot {
    Forward(ValueId),
    Resident(ValueId, EpId, RegionSlot),
    Repeat(usize),
}

/// A Native producer publishes through its own provider. Only forwarding
/// and repetition need a separate allocation from the Host output owner.
pub(super) fn host_output_copy(
    graph: &Graph,
    positions: &OutputPositions,
    index: usize,
    value: ValueId,
) -> Option<OutputSlot> {
    if let Some(slot) = positions.repeated_from(index, value) {
        return Some(OutputSlot::Repeat(slot));
    }
    graph
        .try_value(value)
        .and_then(|port| port.producer())
        .is_none()
        .then_some(OutputSlot::Forward(value))
}

pub(crate) fn host_regions_publish_all_outputs(graph: &Graph) -> bool {
    let positions = OutputPositions::new(graph, |_| false);
    graph
        .outputs()
        .iter()
        .enumerate()
        .all(|(index, &value)| host_output_copy(graph, &positions, index, value).is_none())
}
