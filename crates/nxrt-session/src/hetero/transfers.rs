//! One completion scope for a region's transfers and execution. A queue
//! wait orders a consumer. The Host needs completion before freeing either
//! end, including borrowed interior inputs and unpublished outputs.
use super::*;
use smallvec::SmallVec;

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

type PendingOutputs = SmallVec<[(usize, ValueId, ResidentValue); 2]>;

pub(super) struct TransferBatch<'a> {
    pub(super) outputs: PendingOutputs,
    pub(super) submitted: Option<&'a [RegionInput]>,
    pub(super) residents: &'a mut RegionValues,
    owner: &'a Arc<dyn ExecutionProvider>,
    recovery: &'a mut TransferRecovery,
    pending: SmallVec<[(ValueId, EpId); 4]>,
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
        destination: ResidentValue,
        bytes: usize,
    ) -> Result<()> {
        let source_key = (transfer.value, transfer.from_ep);
        let target_key = (transfer.value, transfer.to_ep);
        if source_key == target_key || self.residents.contains_key(&target_key) {
            return Err(SessionError::Internal(format!(
                "duplicate transfer for value #{} to EpId({}). Rebuild the region plan with one copy per destination.",
                transfer.value.0, transfer.to_ep.0
            )));
        }
        self.residents
            .insert(target_key, RegionValue::Buffer(destination));
        let [
            Some(RegionValue::Buffer(source)),
            Some(RegionValue::Buffer(target)),
        ] = self.residents.get_disjoint_mut([&source_key, &target_key])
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
                        && let Some(RegionValue::Buffer(buffer)) =
                            self.residents.remove(&(input.value, input.owner))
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
                if let Some(RegionValue::Buffer(buffer)) = self.residents.remove(&key) {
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
