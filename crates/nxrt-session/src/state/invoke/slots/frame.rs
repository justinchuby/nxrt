//! A private sequence of bound calls. Only a complete Host cut can leave it.
use super::*;
use crate::state::region::{FixedBase, FixedStep};
use std::collections::BTreeMap;

/// Borrow the component set exclusively while advancing one private cut.
/// A completed fixed forward can feed the same component again without
/// copying its fields to Host. A different state consumer sees a complete
/// Host checkpoint. Dropping the frame discards all unpublished progress.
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
        if self
            .pending
            .as_ref()
            .is_some_and(|(prior, _)| prior != name)
        {
            self.flush()?;
        }
        let call = self.components.get_mut(name).ok_or_else(|| {
            rejected(format!(
                "unknown slot component {name:?}, bind it before starting a private frame"
            ))
        })?;
        // Only a whole replacement can be fed back without merging
        // the previous Host cut. Fixed admission proves the source links.
        let outputs = if let Execution::Fixed(plan) = &mut call.session.execution
            && call.selected.len() == call.bindings.len()
        {
            let mut values = HashMap::new();
            let (key, source) = match self.pending.take() {
                Some((key, step)) => (key, FixedBase::Step(step)),
                None => {
                    for b in &call.bindings {
                        let input = &call.session.inputs[call.session.by_name[&b.input]];
                        let value = self.slots.get(&b.slot)?;
                        values.insert(input.id, value);
                    }
                    (name.to_owned(), FixedBase::Roots(&values))
                }
            };
            let allocator = call
                .session
                .state_allocator
                .as_ref()
                .expect("fixed Host allocator");
            let (outputs, step) = plan.stage(allocator, tensors.into(), source)?;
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
