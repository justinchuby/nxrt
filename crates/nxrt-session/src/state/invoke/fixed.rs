//! Resolve each fixed successor once, by its admitted source lineage.
//! Local names never choose the caller's outer workflow slots.
use super::*;
use crate::{
    FixedFeedbackOptions, HostTensorAllocator,
    state::{
        FixedBundleBinding, FixedBundleProgram,
        region::{FixedBase, FixedInvocation, FixedStep},
    },
};

struct Link {
    root: ValueId,
    output: String,
}

pub(super) struct Fixed {
    program: FixedInvocation,
    links: Vec<Link>,
}

impl Fixed {
    pub(super) fn prepare(
        graph: &state::NativeStateGraph,
        resources: &SessionResources,
        options: &FixedFeedbackOptions,
        in_ports: &[InvocationPort],
        out_ports: &[InvocationPort],
        owners: &HashMap<ValueId, StateOwner>,
    ) -> Result<Self> {
        let order = &resources.providers;
        // The compiler receives the graph alone. Never reopen an external
        // reference outside the weight store or bypass package admission.
        if let Some((id, _)) = graph
            .graph()
            .initializers()
            .iter()
            .find(|(_, w)| !matches!(w, nxrt_ir::WeightRef::Inline(_)))
        {
            return Err(rejected(format!(
                "fixed feedback requires inline constants. Use tensor invocation to bind initializer {id:?} through the weight store"
            )));
        }

        if resources.resolve_context.is_some() || resources.capture_context.is_some() {
            return Err(rejected("fixed bundle feedback uses a whole native program. Select it without tensor EPContext resolution or capture for this component".into()));
        }
        let providers = std::iter::once(&order.primary)
            .chain(&order.additional)
            .map(AsRef::as_ref)
            .collect::<Vec<_>>();
        let slots = in_ports
            .iter()
            .filter_map(|p| {
                let StateOwner::Bundle(owner) = owners.get(&p.id)? else {
                    return None;
                };
                Some(FixedBundleBinding {
                    input: &p.name,
                    slot: &p.name,
                    owner,
                })
            })
            .collect::<Vec<_>>();
        let selection = FixedBundleProgram::select(graph, &providers, options.capacity, &slots)?;
        let plan = selection.program.ok_or_else(|| {
            rejected(format!(
                "no provider accepted required fixed bundle feedback: {:?}. Check the static profile and buffer budget or omit fixed_bundle_feedback",
                selection.declines
            ))
        })?;

        // lower_fixed_feedback proved one terminal successor per root.
        let successors = out_ports
            .iter()
            .filter_map(|p| Some((p.lineage?.root, &p.name)))
            .collect::<HashMap<_, _>>();
        let links = in_ports
            .iter()
            .filter(|p| p.lineage.is_some())
            .map(|p| Link {
                root: p.id,
                output: successors[&p.id].clone(),
            })
            .collect();
        Ok(Self {
            program: FixedInvocation::new(plan, options.limits)?,
            links,
        })
    }

    pub(super) fn bind_slots(&mut self, bindings: &[SlotBinding<'_>]) {
        let names = bindings.iter().map(|b| (b.input, b.slot)).collect();
        self.program.bind_slots(&names);
    }

    pub(super) fn try_share(
        &self,
        step: &mut FixedStep,
        from: &HostTensorAllocator,
        to: &HostTensorAllocator,
    ) -> Result<bool> {
        self.program.try_share(step, from, to)
    }

    pub(super) fn placement(&self) -> (&str, nxrt_ep_api::state_region::FeedbackStorage) {
        self.program.placement()
    }

    pub(super) fn invoke(
        &mut self,
        host: &HostTensorAllocator,
        tensors: StateInputs<'_>,
        values: &HashMap<ValueId, &StateValue>,
    ) -> Result<InvocationOutputs> {
        let (outputs, step) = self.stage(host, tensors, FixedBase::Roots(values))?;
        let states = self.finish(step)?;
        Ok(InvocationOutputs { outputs, states })
    }

    pub(super) fn stage(
        &mut self,
        host: &HostTensorAllocator,
        tensors: StateInputs<'_>,
        source: FixedBase<&HashMap<ValueId, &StateValue>>,
    ) -> Result<(HashMap<String, SessionOutput>, FixedStep)> {
        let feeds = tensors
            .iter()
            .map(|(name, input)| Ok((name, input.host()?)));
        let base = match source {
            FixedBase::Step(step) => FixedBase::Step(step),
            FixedBase::Roots(values) => {
                FixedBase::Roots(self.links.iter().map(|link| values[&link.root]))
            }
        };
        self.program.stage(host, feeds, base)
    }

    pub(super) fn finish(&mut self, step: FixedStep) -> Result<HashMap<String, StateValue>> {
        let next = self.program.finish(step)?;
        self.links
            .iter()
            .zip(self.program.slot_names())
            .map(|(link, slot)| Ok((link.output.clone(), next.get(slot)?.clone())))
            .collect()
    }
}
