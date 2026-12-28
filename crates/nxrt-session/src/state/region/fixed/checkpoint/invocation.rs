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

// The last completed bank and one reservation for the eventual Host cut.
// Neither a submission nor a borrowed input survives synchronous dispatch.
pub(in crate::state) struct FixedStep {
    candidate: FixedBundleVersion,
    fields: Vec<PendingHostTensor>,
}

pub(in crate::state) enum FixedBase<R> {
    Roots(R),
    Step(FixedStep),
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

    // Binding consumes the raw invocation session. No private step can
    // escape that session, and the optional replica keeps no Origin.
    pub(in crate::state) fn bind_slots(&mut self, names: &HashMap<&str, &str>) {
        let layout = Arc::get_mut(&mut self.origin)
            .expect("exclusive invocation before binding")
            .slots
            .as_mut()
            .expect("named invocation");
        for slot in &mut layout.slots {
            slot.name = names[slot.input.as_str()].to_owned();
        }
    }

    pub(in crate::state) fn slot_names(&self) -> impl Iterator<Item = &str> {
        self.origin
            .slots
            .as_ref()
            .expect("named invocation")
            .slots
            .iter()
            .map(|slot| slot.name.as_str())
    }

    /// Declining leaves the source intact for ordinary Host handoff.
    /// A failure after acceptance consumes the outer frame without replay.
    pub(in crate::state) fn try_share(
        &self,
        step: &mut FixedStep,
        from: &HostTensorAllocator,
        to: &HostTensorAllocator,
    ) -> Result<bool> {
        let layout = self.origin.bindings()?;
        let Some(order) = layout.match_order(step.candidate.origin.bindings()?)? else {
            return Ok(false);
        };
        let Some(candidate) = self
            .origin
            .import_bank(&*self.kernel, &step.candidate, &order)
        else {
            return Ok(false);
        };
        // The result destinations are still empty. Honor the destination
        // allocator even when both programs can share the Device bank.
        if !Arc::ptr_eq(from.provider(), to.provider()) {
            step.fields.clear();
            step.fields = layout.reserve(to)?;
        } else {
            reorder_fields(&mut step.fields, &order);
        }
        step.candidate = candidate;
        Ok(true)
    }

    pub(in crate::state) fn placement(&self) -> (&str, FeedbackStorage) {
        (&self.origin.provider, self.storage)
    }

    pub(in crate::state) fn stage<'a, 'b>(
        &mut self,
        host: &HostTensorAllocator,
        feeds: impl Iterator<Item = Result<(&'a str, crate::HostTensorRef<'a>)>>,
        base: FixedBase<impl ExactSizeIterator<Item = &'b StateValue> + Clone>,
    ) -> Result<(HashMap<String, crate::SessionOutput>, FixedStep)> {
        let origin = &self.origin;
        let layout = origin.bindings()?;
        let inputs = origin.inputs.layout("input")?.host_views(feeds)?;
        let mut outputs = FixedOutputReadback::reserve(origin.outputs.layout("output")?, host)?;
        let (base, fields) = match base {
            FixedBase::Step(previous) => {
                self.check(&previous)?;
                // A borrowed input supersedes any old local replica.
                self.replica = None;
                (previous.candidate.value, previous.fields)
            }
            FixedBase::Roots(roots) => {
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
                (base, fields)
            }
        };
        let mut views = outputs.views()?;
        origin.check_backing(&inputs)?;
        let next = self
            .kernel
            .stage(&*base, &inputs, &mut views)
            .map_err(|e| origin.error("stage", e))?;
        let candidate = origin.version(next);
        Ok((outputs.into_map(), FixedStep { candidate, fields }))
    }

    fn check(&self, step: &FixedStep) -> Result<()> {
        if !Arc::ptr_eq(&self.origin, &step.candidate.origin) {
            return Err(rejected(
                "foreign fixed step. Finish it on its original component before changing programs"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(in crate::state) fn finish(&mut self, step: FixedStep) -> Result<StateSlots> {
        self.check(&step)?;
        let FixedStep { candidate, fields } = step;
        let layout = self.origin.bindings()?;
        let result = candidate.read_reserved(layout, fields)?;
        if let Some(bank) = candidate.value.into_movable() {
            let keys = layout
                .slots
                .iter()
                .map(|s| Ok(result.get(&s.name)?.identity()))
                .collect::<Result<_>>()?;
            self.replica = Some(Replica { keys, bank });
        }
        Ok(result)
    }
}
