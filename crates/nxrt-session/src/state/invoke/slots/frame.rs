//! A private sequence of bound calls. Only a complete Host cut can leave it.
use super::*;
use crate::state::region::{FixedBase, FixedInvocation, FixedStep};
use std::collections::BTreeMap;

/// Borrow the component set exclusively while advancing one private cut.
/// A completed fixed forward may feed another program directly when the
/// whole logical group matches and its provider authorizes the bank.
/// Other consumers receive a Host checkpoint. Drop to discard progress.
pub struct SlotFrame<'a> {
    components: &'a mut BTreeMap<String, BoundInvocation>,
    slots: Arc<StateSlots>,
    pending: Option<(String, FixedStep)>,
}

impl<'a> SlotFrame<'a> {
    pub fn new(
        components: &'a mut BTreeMap<String, BoundInvocation>,
        slots: Arc<StateSlots>,
    ) -> Self {
        Self {
            components,
            slots,
            pending: None,
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.components.contains_key(name)
    }

    fn switch(&mut self, name: &str) -> Result<()> {
        if self
            .pending
            .as_ref()
            .is_some_and(|(prior, _)| prior == name)
        {
            return Ok(());
        }
        let target = self.components.get(name).ok_or_else(|| unknown(name))?;
        let Some(program) = target.fixed_writer() else {
            return self.flush();
        };
        // A scoped chain must release its bank and kernel before a peer
        // binds. The Host tuple remains private to this frame.
        if program.requires_host_cut(self.pending.as_ref().map(|(_, step)| step))? {
            return self.flush();
        }
        // Wake only the selected receiver. Probing peers never allocates.
        let (target, program) = if program.is_parked() {
            let target = self.components.get_mut(name).expect("resolved component");
            let Execution::Fixed(plan) = &mut target.session.execution else {
                unreachable!("fixed writer")
            };
            plan.program.activate()?;
            let target = &self.components[name];
            (target, target.fixed_writer().expect("fixed writer"))
        } else {
            (target, program)
        };
        if let Some((prior, step)) = self.pending.as_mut() {
            if !program.try_share(
                step,
                self.components[prior.as_str()].fixed_allocator(),
                target.fixed_allocator(),
            )? {
                return self.flush();
            }
            name.clone_into(prior);
        } else if self.components.len() > 1 {
            let peers = self
                .components
                .values()
                .filter_map(BoundInvocation::fixed_writer);
            if let Some(step) = program.resume(&self.slots, peers, target.fixed_allocator())? {
                self.pending = Some((name.to_owned(), step));
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let Some((name, step)) = self.pending.take() else {
            return Ok(());
        };
        let call = self
            .components
            .get_mut(&name)
            .expect("exclusively borrowed component");
        let Execution::Fixed(plan) = &mut call.session.execution else {
            unreachable!("only fixed programs defer a result")
        };
        let states = plan.finish(step)?;
        let mut result = InvocationOutputs {
            states,
            ..Default::default()
        };
        call.replace(Arc::make_mut(&mut self.slots), &mut result);
        Ok(())
    }

    /// Ordinary outputs are available immediately. The caller must keep
    /// them provisional until finish and outer publication both succeed.
    /// A failed call consumes the entire private frame.
    pub fn apply<'b>(
        mut self,
        name: &str,
        tensors: impl Into<StateInputs<'b>>,
    ) -> Result<(Self, HashMap<String, SessionOutput>)> {
        self.switch(name)?;
        let call = self.components.get_mut(name).ok_or_else(|| unknown(name))?;
        // Only a whole replacement can be fed back without merging
        // the previous Host cut. Fixed admission proves the source links.
        let complete = call.replaces_all();
        let outputs = if let Execution::Fixed(plan) = &mut call.session.execution
            && complete
        {
            let roots;
            let (key, source) = match self.pending.take() {
                Some((key, step)) => (key, FixedBase::Step(step)),
                None => {
                    roots = plan
                        .program
                        .slot_names()
                        .map(|slot| self.slots.get(slot))
                        .collect::<Result<Vec<_>>>()?;
                    (name.to_owned(), FixedBase::Roots(roots.iter().copied()))
                }
            };
            let allocator = call
                .session
                .state_allocator
                .as_ref()
                .expect("fixed Host allocator");
            let (outputs, step) =
                plan.program
                    .stage(allocator, fixed::feeds(tensors.into()), source)?;
            self.pending = Some((key, step));
            outputs
        } else {
            call.apply(&mut self.slots, tensors)?
        };
        Ok((self, outputs))
    }

    /// Read the last tuple before entering an infallible commit section.
    pub fn finish(mut self) -> Result<Arc<StateSlots>> {
        self.flush()?;
        Ok(self.slots)
    }
}

impl BoundInvocation {
    fn replaces_all(&self) -> bool {
        self.selected.len() == self.bindings.len()
    }

    fn fixed_writer(&self) -> Option<&FixedInvocation> {
        match &self.session.execution {
            Execution::Fixed(plan) if self.replaces_all() => Some(&plan.program),
            _ => None,
        }
    }

    fn fixed_allocator(&self) -> &crate::HostTensorAllocator {
        self.session
            .state_allocator
            .as_ref()
            .expect("fixed Host allocator")
    }
}

fn unknown(name: &str) -> crate::SessionError {
    rejected(format!(
        "unknown slot component {name:?}, bind it before starting a private frame"
    ))
}
