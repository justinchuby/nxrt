//! Recovery keeps immutable versions of just the directed closure. A pin
//! is valid only on the runtime whose graph owners issued it.
use super::*;

#[derive(Clone)]
pub struct Checkpoint {
    owner: Arc<()>,
    root: String,
    pub(super) slots: Arc<StateSlots>,
}
/// Cloning a fork-authorized branch shares the immutable cut. Each
/// subsequent call publishes only to its destination branch.
#[derive(Clone)]
pub struct BranchState(pub(super) Checkpoint);
impl BranchState {
    pub fn state(&self, slot: &str) -> Result<&StateValue> {
        Ok(self.0.slots.get(slot)?)
    }
}
impl ProgramRuntime {
    fn recovery_value<'a>(&self, slots: &'a StateSlots, key: &str) -> Result<&'a StateValue> {
        let input = self.state.inputs.get(key).with_context(|| {
            format!("state.{key}: prepare the entire recovery group before taking a cut")
        })?;
        let value = slots
            .get(key)
            .with_context(|| format!("state.{key}: supply a complete recovery snapshot"))?;
        input.validate(value).with_context(|| {
            format!("state.{key}: incompatible recovery value, use the original owner and schema")
        })?;
        Ok(value)
    }
    fn cut(&self, root: &str, fork: bool) -> Result<Checkpoint> {
        let scope = self.resolved.declaration().recovery_slots(root, fork)?;
        let slots = self
            .state
            .slots
            .as_deref()
            .context("bind the recovery group before checkpointing")?;
        let values = scope
            .into_iter()
            .map(|k| Ok((k, self.recovery_value(slots, k)?.clone())))
            .collect::<Result<Vec<_>>>()?;
        Ok(Checkpoint {
            owner: self.owner.clone(),
            root: root.into(),
            slots: Arc::new(StateSlots::new(&values)?),
        })
    }
    pub fn checkpoint(&self, slot: &str) -> Result<Checkpoint> {
        self.cut(slot, false)
    }
    pub fn fork(&self, slot: &str) -> Result<BranchState> {
        self.cut(slot, true).map(BranchState)
    }
    pub fn restore(&mut self, snapshot: &Checkpoint) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&snapshot.owner, &self.owner),
            "checkpoint belongs to another runtime, restore it on its original owner"
        );
        let closure = self
            .resolved
            .declaration()
            .recovery_slots(&snapshot.root, false)?;
        // Stage every participant before swapping the committed bundle. A
        // missing dependency must fail even if it has no prepared consumer.
        let mut next = Vec::with_capacity(self.state.inputs.len());
        for key in &closure {
            next.push((*key, self.recovery_value(&snapshot.slots, key)?.clone()));
        }
        for key in self.state.inputs.keys() {
            if !closure.contains(key.as_str()) {
                next.push((key.as_str(), self.state(key)?.clone()));
            }
        }
        self.state.slots = Some(Arc::new(StateSlots::new(&next)?));
        Ok(())
    }
    pub fn run_branch(
        &mut self,
        branch: &mut BranchState,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        self.run_branch_shared(
            branch,
            key,
            inputs.into_iter().map(|(k, v)| (k, Arc::new(v))).collect(),
            budget,
            cancelled,
        )
    }

    pub fn run_branch_shared(
        &mut self,
        branch: &mut BranchState,
        key: &str,
        inputs: Names<Arc<Tensor>>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        ensure!(
            Arc::ptr_eq(&branch.0.owner, &self.owner),
            "branch belongs to another runtime, run it on its original owner"
        );
        let plan = self.resolved.program(key)?;
        for id in &plan.components {
            let name = &self.resolved.components()[id.0].0;
            for slot in self.resolved.declaration().document().components[name]
                .slots()
                .keys()
            {
                branch.0.slots.get(slot).with_context(||format!("program {key} requires slot {slot} outside this branch, fork the complete authorized group"))?;
            }
        }
        self.execute(
            key,
            None,
            inputs,
            budget,
            cancelled,
            Some(super::Destination::Branch(branch)),
        )
    }
}
