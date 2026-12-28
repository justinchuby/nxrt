//! Host-visible invocation with one opportunistic, exact Device replica.
//! A miss always restarts from the caller's entire immutable input tuple.
use super::*;
use crate::state::{ResidentTransferLimits, StateValue, invoke::SnapshotIdentity};

struct Replica {
    keys: Vec<SnapshotIdentity>,
    bank: Box<dyn FeedbackSnapshot + Send>,
}

pub(in crate::state) struct FixedInvocation {
    origin: Arc<Origin>,
    kernel: Box<dyn FixedBundleKernel + Send>,
    storage: FeedbackStorage,
    replica: Option<Replica>,
}

impl FixedInvocation {
    pub(in crate::state) fn new(
        plan: FixedBundleProgram,
        limits: ResidentTransferLimits,
    ) -> Result<Self> {
        let inputs = plan.origin.inputs.layout("input")?.bytes;
        let cold = inputs
            .checked_add(plan.storage.state_bytes)
            .ok_or_else(|| {
                rejected("fixed invocation input bytes overflow. Select a smaller profile".into())
            })?;
        limits.check("fixed invocation", plan.host_return_bytes()?, cold)?;
        let kernel = plan.kernel.into_movable().ok_or_else(|| rejected(format!(
            "{} only offers thread-local fixed feedback. Use FixedBundleProgram directly or select a movable provider", plan.origin.provider
        )))?;
        Ok(Self {
            origin: plan.origin,
            kernel,
            storage: plan.storage,
            replica: None,
        })
    }

    pub(in crate::state) fn placement(&self) -> (&str, FeedbackStorage) {
        (&self.origin.provider, self.storage)
    }

    pub(in crate::state) fn run<'a, 'b>(
        &mut self,
        host: &HostTensorAllocator,
        feeds: impl Iterator<Item = Result<(&'a str, crate::HostTensorRef<'a>)>>,
        roots: impl ExactSizeIterator<Item = &'b StateValue> + Clone,
    ) -> Result<(HashMap<String, crate::SessionOutput>, StateSlots)> {
        let origin = &self.origin;
        let layout = origin.bindings()?;
        let inputs = origin.inputs.layout("input")?.host_views(feeds)?;
        let mut outputs = FixedOutputReadback::reserve(origin.outputs.layout("output")?, host)?;
        let fields = layout.reserve(host)?;
        // Sizes are fixed and checked at admission. Host staging must
        // succeed before even a cold upload touches provider state.
        if roots.len() != layout.slots.len() {
            return Err(rejected(format!(
                "fixed invocation expected {} bound states, received {}. Rebind every source input",
                layout.slots.len(),
                roots.len()
            )));
        }
        let cached = self.replica.take().filter(|r| {
            roots
                .clone()
                .zip(&r.keys)
                .all(|(value, key)| key.matches(value))
        });
        // On a miss the stale bank must be free before seed (two banks suffice).
        let base: Box<dyn FeedbackSnapshot> = match cached {
            Some(replica) => replica.bank,
            None => {
                let values = layout
                    .slots
                    .iter()
                    .zip(roots)
                    .map(|(slot, value)| (slot.name.as_str(), value.clone()))
                    .collect::<Vec<_>>();
                origin.upload(
                    &mut *self.kernel,
                    &StateSlots::new(&values)?,
                    self.storage.state_bytes,
                )?
            }
        };
        let mut views = outputs.views()?;
        origin.check_backing(&inputs)?;
        let next = self
            .kernel
            .stage(&*base, &inputs, &mut views)
            .map_err(|e| origin.error("stage", e))?;
        let candidate = origin.version(next);
        let result = candidate.read_reserved(layout, fields)?;
        if let Some(bank) = candidate.value.into_movable() {
            let keys = layout
                .slots
                .iter()
                .map(|s| Ok(result.get(&s.name)?.identity()))
                .collect::<Result<_>>()?;
            self.replica = Some(Replica { keys, bank });
        }
        Ok((outputs.into_map(), result))
    }
}
