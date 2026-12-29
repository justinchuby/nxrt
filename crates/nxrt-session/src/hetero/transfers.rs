//! One completion scope for a region's transfers and execution. A queue
//! wait orders a consumer. The Host needs completion before freeing either
//! end, including borrowed interior inputs and unpublished outputs.
use super::*;
use smallvec::SmallVec;

#[derive(Clone, Copy)]
pub(super) enum Materialization {
    Readback(ReadbackUse),
    CopyToCpu,
    Submit,
}

#[derive(Clone, Copy)]
pub(super) enum TransferRoute {
    Upload,
    Materialize(Materialization),
}

impl Transfer {
    pub(super) fn buffer_copy(&self) -> std::result::Result<Materialization, String> {
        if self.to.device_type == DeviceType::Cpu && self.from != self.to {
            Ok(Materialization::CopyToCpu)
        } else if self.from.device_type == DeviceType::Cpu
            || (self.from.is_host_accessible() && self.to.is_host_accessible())
        {
            Ok(Materialization::Submit)
        } else {
            Err(format!(
                "unsupported standalone transfer of value #{} from EpId({}) on {:?} to EpId({}) on {:?}. Use a CPU region or a compiled cover with explicit transfer ports",
                self.value.0, self.from_ep.0, self.from, self.to_ep.0, self.to,
            ))
        }
    }
}

/// Temporary index for input binding. Execution keeps only the selected
/// action on the first consumer of each realization.
pub(super) struct RegionTransfers(HashMap<(ValueId, EpId), (Transfer, TransferRoute)>);

impl RegionTransfers {
    pub(super) fn get(
        &self,
        value: ValueId,
        producer: EpId,
        owner: EpId,
    ) -> Result<(Transfer, TransferRoute)> {
        self.0
            .get(&(value, owner))
            .copied()
            .filter(|(edge, _)| edge.from_ep == producer)
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "missing planned transfer for value {} from EpId({}) to EpId({})",
                    value.0, producer.0, owner.0
                ))
            })
    }
}

impl HeterogeneousPlan {
    pub(super) fn resolve_transfers(&self, graph: &Graph) -> Result<RegionTransfers> {
        let mut routes = HashMap::with_capacity(self.transfers.len());
        self.visit_transfers(graph, |_, edge, route| {
            if routes.insert(edge.realization(), (edge, route)).is_some() {
                return Err(SessionError::Internal(format!(
                    "duplicate transfer for value #{} to EpId({}). Plan one copy per destination",
                    edge.value.0, edge.to_ep.0,
                )));
            }
            Ok(())
        })?;
        Ok(RegionTransfers(routes))
    }

    /// Pricing visits the same routes in plan order without building a binding index.
    pub(crate) fn visit_boundary_copies(
        &self,
        graph: &Graph,
        mut visit: impl FnMut(&nxrt_ir::Value, &Transfer, bool),
    ) -> Result<()> {
        self.visit_transfers(graph, |value, edge, route| {
            let device_port = matches!(
                route,
                TransferRoute::Upload | TransferRoute::Materialize(Materialization::Readback(_))
            );
            visit(value, &edge, device_port);
            Ok(())
        })
    }

    fn visit_transfers(
        &self,
        graph: &Graph,
        mut visit: impl FnMut(&nxrt_ir::Value, Transfer, TransferRoute) -> Result<()>,
    ) -> Result<()> {
        if self.transfers.is_empty() && self.partitions.len() <= 1 {
            return Ok(());
        }
        let mut devices = HashMap::new();
        for part in &self.partitions {
            let binding = (part.device, part.is_compiled_device());
            if devices
                .insert(part.ep, binding)
                .is_some_and(|previous| previous != binding)
            {
                return Err(SessionError::Internal(format!(
                    "EpId({}) has inconsistent execution devices or region kinds. Rebuild the placement cover",
                    part.ep.0,
                )));
            }
        }
        for &edge in &self.transfers {
            let value = graph.try_value(edge.value).ok_or_else(|| SessionError::Internal(format!(
                "planned transfer value #{} is absent from the source graph. Rebuild the placement cover",
                edge.value.0,
            )))?;
            let device_port = |ep: EpId, device: DeviceId| match devices.get(&ep) {
                Some(&(selected, compiled_device)) if selected == device => Ok(compiled_device),
                _ => Err(SessionError::Internal(format!(
                    "transfer for value #{} on EpId({}) does not match the selected device {:?}. Rebuild the placement cover",
                    edge.value.0, ep.0, device,
                ))),
            };
            let route = match (
                device_port(edge.from_ep, edge.from)?,
                device_port(edge.to_ep, edge.to)?,
            ) {
                (false, true) if edge.from.is_host_accessible() => TransferRoute::Upload,
                (true, false) if edge.to.is_host_accessible() => {
                    TransferRoute::Materialize(Materialization::Readback(ReadbackUse {
                        private: !value.is_graph_output(),
                        last_reader: false,
                    }))
                }
                (false, false) => {
                    TransferRoute::Materialize(edge.buffer_copy().map_err(|placement_summary| {
                        SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    })?)
                }
                _ => {
                    return Err(SessionError::Internal(format!(
                        "opaque transfer for value #{} requires a Host endpoint. Rebuild the placement cover",
                        edge.value.0,
                    )));
                }
            };
            visit(value, edge, route)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct TransferRecovery(Option<Box<Unfinished>>);

struct Unfinished {
    owner: Arc<dyn ExecutionProvider>,
    buffers: Vec<ResidentValue>,
}

fn drain(owner: &dyn ExecutionProvider) -> Result<()> {
    nxrt_executor::cleanup_provider_call(owner, "draining region work", || owner.sync())
        .map_err(|error| SessionError::Internal(format!(
            "provider '{}' could not complete region work: {error}. The session quarantined the buffers. Restore provider completion before retrying.",
            owner.name(),
        )))
}

impl TransferRecovery {
    pub(super) fn settle(&mut self) -> Result<()> {
        if let Some(batch) = &self.0 {
            drain(batch.owner.as_ref())?;
            self.0 = None;
        }
        Ok(())
    }
}

impl Drop for TransferRecovery {
    fn drop(&mut self) {
        if let Err(error) = self.settle() {
            // This is the last owner. Never return possibly live allocations
            // or their budget grants to a pool without a completion proof.
            std::mem::forget(self.0.take());
            tracing::error!(%error, "retained unresolved region transfer owners at session teardown");
        }
    }
}

type PendingOutputs = SmallVec<(usize, ValueId, ResidentValue), 2>;

pub(super) struct TransferBatch<'a> {
    pub(super) outputs: PendingOutputs,
    pub(super) submitted: Option<&'a [RegionInput]>,
    pub(super) residents: &'a mut RegionValues,
    pub(super) owner: &'a Arc<dyn ExecutionProvider>,
    recovery: &'a mut TransferRecovery,
    pending: SmallVec<RegionSlot, 4>,
}

impl<'a> TransferBatch<'a> {
    pub(super) fn new(
        residents: &'a mut RegionValues,
        owner: &'a Arc<dyn ExecutionProvider>,
        recovery: &'a mut TransferRecovery,
    ) -> Self {
        Self {
            residents,
            owner,
            recovery,
            pending: SmallVec::new(),
            outputs: SmallVec::new(),
            submitted: None,
        }
    }

    pub(super) fn submit(
        &mut self,
        transfer: Transfer,
        source_key: RegionSlot,
        target_key: RegionSlot,
        destination: ResidentValue,
        bytes: usize,
    ) -> Result<()> {
        if source_key == target_key || self.residents.get(target_key).is_some() {
            return Err(SessionError::Internal(format!(
                "duplicate transfer for value #{} to EpId({}). Rebuild the region plan with one copy per destination.",
                transfer.value.0, transfer.to_ep.0
            )));
        }
        self.residents
            .insert(target_key, RegionValue::Buffer(destination))?;
        let Some((RegionValue::Buffer(source), RegionValue::Buffer(target))) =
            self.residents.pair_mut(source_key, target_key)
        else {
            return Err(SessionError::Internal(format!(
                "transfer of value #{} requires two resident buffers. Check the planned source and destination.",
                transfer.value.0
            )));
        };
        // A provider can enqueue DMA and subsequently fail to record its
        // event. Arm before calling it, including for the unwind path.
        self.pending.extend([source_key, target_key]);
        let fence = self
            .owner
            .copy_async(source.buffer(), target.buffer_mut(), bytes)?;
        if fence.is_signalled() {
            self.pending.truncate(self.pending.len() - 2);
        } else {
            self.owner.wait_fence(&fence)?;
        }
        Ok(())
    }

    pub(super) fn before_consumer(
        &mut self,
        consumer: &'a Arc<dyn ExecutionProvider>,
    ) -> Result<()> {
        // Only the exact destination's compute stream inherits its waits.
        // A Host reader or another provider needs actual completion first.
        if !self.pending.is_empty()
            && (self.owner.device_id().is_host_accessible() || !Arc::ptr_eq(self.owner, consumer))
        {
            self.finish()?;
        }
        // Any outstanding copies now share this consumer's completion.
        // A failed kernel must drain the actual executor, even if it differs
        // from the provider that supplied the destination allocation.
        self.owner = consumer;
        Ok(())
    }

    /// A successful scoped region has completed work on its own provider.
    pub(super) fn completed(mut self) -> PendingOutputs {
        self.pending.clear();
        self.submitted = None;
        std::mem::take(&mut self.outputs)
    }

    fn finish(&mut self) -> Result<()> {
        if self.pending.is_empty() && self.submitted.is_none() {
            return Ok(());
        }
        if let Err(error) = drain(self.owner.as_ref()) {
            let mut batch = Box::new(Unfinished {
                owner: Arc::clone(self.owner),
                buffers: Vec::with_capacity(self.pending.len()),
            });
            if let Some(inputs) = self.submitted.take() {
                for input in inputs {
                    if !matches!(input.source, InputSource::External)
                        && let Some(RegionValue::Buffer(buffer)) = self.residents.remove(input.slot)
                    {
                        if let Some(owner) = buffer
                            .shared
                            .as_deref()
                            .and_then(SharedBacking::registered_input)
                        {
                            owner.invalidate_completion();
                        }
                        batch.buffers.push(buffer);
                    }
                }
                batch
                    .buffers
                    .extend(self.outputs.drain(..).map(|(_, _, buffer)| buffer));
            }
            for key in self.pending.drain(..) {
                if let Some(RegionValue::Buffer(buffer)) = self.residents.remove(key) {
                    batch.buffers.push(buffer);
                }
            }
            self.recovery.0 = Some(batch);
            return Err(error);
        }
        self.pending.clear();
        Ok(())
    }
}

impl Drop for TransferBatch<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.finish() {
            tracing::error!(%error, "region cleanup failed during error recovery");
        }
    }
}
