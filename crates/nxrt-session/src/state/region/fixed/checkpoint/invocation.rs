//! Host-visible invocation with one opportunistic, exact Device replica.
//! A miss always restarts from the caller's entire immutable input tuple.
use super::*;
use crate::state::{
    FixedFeedbackStatus, FixedPoolAllocation, StateValue, invoke::SnapshotIdentity,
};

struct Replica {
    keys: Vec<SnapshotIdentity>,
    bank: Box<dyn FeedbackSnapshot + Send>,
}

impl Replica {
    fn matches<'a>(&self, values: impl ExactSizeIterator<Item = Option<&'a StateValue>>) -> bool {
        self.keys.len() == values.len()
            && values
                .zip(&self.keys)
                .all(|(value, key)| value.is_some_and(|v| key.matches(v)))
    }
}

pub(in crate::state) struct FixedInvocation {
    origin: Arc<Origin>,
    capacity: FeedbackCapacity,
    state_bytes: usize,
    pool: Pool,
}

enum Pool {
    Live {
        storage: FeedbackStorage,
        factory: Option<Arc<dyn FixedBundleFactory>>,
        kernel: Box<dyn FixedBundleKernel + Send>,
        replica: Option<Replica>,
    },
    Parked(Arc<dyn FixedBundleFactory>),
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
    pub(in crate::state) fn select(
        source: &NativeStateGraph,
        providers: &[&dyn ExecutionProvider],
        options: &crate::FixedFeedbackOptions,
        bindings: &[FixedBundleBinding<'_>],
    ) -> Result<StateSelection<Self>> {
        let capacity = options.capacity;
        let selection = match options.allocation {
            FixedPoolAllocation::Eager => {
                let selected = FixedBundleProgram::select(source, providers, capacity, bindings)?;
                StateSelection {
                    declines: selected.declines,
                    program: selected
                        .program
                        .map(|plan| Self::live(plan, capacity, None))
                        .transpose()?,
                }
            }
            FixedPoolAllocation::OnDemand => FixedBundleProgram::choose(
                source,
                providers.iter().map(|&ep| (ep, ep.fixed_bundle_compiler())),
                capacity,
                bindings,
                |compiler, graph| compiler.prepare_movable(graph, capacity),
                |origin, factory, state_bytes| {
                    Ok(Self {
                        origin,
                        capacity,
                        state_bytes,
                        pool: Pool::Parked(factory),
                    })
                },
            )?,
        };
        if let Some(plan) = &selection.program {
            let inputs = plan.origin.inputs.layout("input")?.bytes;
            let cold = inputs.checked_add(plan.state_bytes).ok_or_else(|| {
                rejected("fixed invocation input bytes overflow. Select a smaller profile".into())
            })?;
            options
                .limits
                .check("fixed invocation", plan.origin.host_return()?.2, cold)?;
        }
        Ok(selection)
    }

    fn live(
        plan: FixedBundleProgram,
        capacity: FeedbackCapacity,
        factory: Option<Arc<dyn FixedBundleFactory>>,
    ) -> Result<Self> {
        let kernel = plan.kernel.into_movable().ok_or_else(|| rejected(format!(
            "{} only offers thread-local fixed feedback. Use FixedBundleProgram directly or select a movable provider", plan.origin.provider
        )))?;
        Ok(Self {
            origin: plan.origin,
            capacity,
            state_bytes: plan.storage.state_bytes,
            pool: Pool::Live {
                storage: plan.storage,
                factory,
                kernel,
                replica: None,
            },
        })
    }

    // All published states already have a Host cut. Discard the replica
    // and private buffers together, only if the EP can provision them again.
    pub(in crate::state) fn park(&mut self) -> Option<FeedbackStorage> {
        let Pool::Live {
            kernel,
            storage,
            factory,
            ..
        } = &self.pool
        else {
            return None;
        };
        let released = *storage;
        self.pool = Pool::Parked(factory.clone().or_else(|| kernel.factory())?);
        Some(released)
    }

    pub(in crate::state) fn activate(&mut self) -> Result<()> {
        let Pool::Parked(factory) = &self.pool else {
            return Ok(());
        };
        let kernel = factory
            .clone()
            .bind(self.capacity)
            .map_err(|e| self.origin.error("bind fixed feedback", e))?;
        // Same graph, ports and logical bytes keep the original transfer
        // proof. Validate the new physical pool against the original cap.
        let plan = FixedBundleProgram::checked(
            self.origin.clone(),
            kernel,
            self.capacity,
            self.state_bytes,
        )?;
        // Keep the factory for a later retry on any admission failure.
        *self = Self::live(plan, self.capacity, Some(factory.clone()))?;
        Ok(())
    }

    pub(in crate::state) fn is_parked(&self) -> bool {
        matches!(self.pool, Pool::Parked(_))
    }

    fn kernel(&self) -> &dyn FixedBundleKernel {
        let Pool::Live { kernel, .. } = &self.pool else {
            unreachable!("only an active receiver can import a bank")
        };
        &**kernel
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

    pub(in crate::state) fn slot_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.origin
            .slots
            .as_ref()
            .expect("named invocation")
            .slots
            .iter()
            .map(|slot| slot.name.as_str())
    }

    fn exact_replica(&self, slots: &StateSlots) -> Option<&Replica> {
        // Match in producer order even when the receiver reverses ports.
        let Pool::Live { replica, .. } = &self.pool else {
            return None;
        };
        replica
            .as_ref()
            .filter(|r| r.matches(self.slot_names().map(|name| slots.lookup(name))))
    }

    /// Borrow a peer's completed replica for one synchronous forward.
    /// Only the supplied Host cut authorizes reuse. An abandoned child
    /// can never authorize itself through component or branch identity.
    pub(in crate::state) fn resume<'a>(
        &self,
        slots: &StateSlots,
        peers: impl Iterator<Item = &'a Self>,
        host: &HostTensorAllocator,
    ) -> Result<Option<FixedStep>> {
        // stage consumes an exact local hit without consulting any EP.
        if self.exact_replica(slots).is_some() {
            return Ok(None);
        }
        let layout = self.origin.bindings()?;
        for peer in peers {
            let Some(replica) = peer.exact_replica(slots) else {
                continue;
            };
            let Some(order) = layout.match_order(peer.origin.bindings()?)? else {
                continue;
            };
            if let Some(candidate) =
                self.origin
                    .import_bank(self.kernel(), &peer.origin, &*replica.bank, &order)
            {
                return Ok(Some(FixedStep {
                    candidate,
                    fields: layout.reserve(host)?,
                }));
            }
        }
        Ok(None)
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
        let Some(candidate) = self.origin.import_bank(
            self.kernel(),
            &step.candidate.origin,
            &*step.candidate.value,
            &order,
        ) else {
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

    pub(in crate::state) fn status(&self) -> FixedFeedbackStatus<'_> {
        FixedFeedbackStatus {
            provider: &self.origin.provider,
            capacity: self.capacity,
            state_bytes: self.state_bytes,
            resident: match &self.pool {
                Pool::Live { storage, .. } => Some(*storage),
                Pool::Parked(_) => None,
            },
        }
    }

    pub(in crate::state) fn stage<'a, 'b>(
        &mut self,
        host: &HostTensorAllocator,
        feeds: impl Iterator<Item = Result<(&'a str, crate::HostTensorRef<'a>)>>,
        base: FixedBase<impl ExactSizeIterator<Item = &'b StateValue> + Clone>,
    ) -> Result<(HashMap<String, crate::SessionOutput>, FixedStep)> {
        self.activate()?;
        let origin = &self.origin;
        let layout = origin.bindings()?;
        let inputs = origin.inputs.layout("input")?.host_views(feeds)?;
        let mut outputs = FixedOutputReadback::reserve(origin.outputs.layout("output")?, host)?;
        if let FixedBase::Step(previous) = &base {
            self.check(previous)?;
        }
        let Pool::Live {
            kernel, replica, ..
        } = &mut self.pool
        else {
            unreachable!("activated before dispatch")
        };
        let (base, fields) = match base {
            FixedBase::Step(previous) => {
                // A borrowed input supersedes any old local replica.
                *replica = None;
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
                let cached = replica
                    .take()
                    .filter(|r| r.matches(roots.clone().map(Some)));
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
                            &mut **kernel,
                            &StateSlots::new(&values)?,
                            self.state_bytes,
                        )?
                    }
                };
                (base, fields)
            }
        };
        let mut views = outputs.views()?;
        origin.check_backing(&inputs)?;
        let next = kernel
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
        if let Pool::Live { replica, .. } = &mut self.pool
            && let Some(bank) = candidate.value.into_movable()
        {
            let keys = layout
                .slots
                .iter()
                .map(|s| Ok(result.get(&s.name)?.identity()))
                .collect::<Result<_>>()?;
            *replica = Some(Replica { keys, bank });
        }
        Ok(result)
    }
}
