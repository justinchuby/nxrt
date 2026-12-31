//! Recovery keeps immutable versions of just the directed closure. A pin
//! is valid only on the runtime whose graph owners issued it.
use super::*;

pub struct Checkpoint {
    owner: Arc<()>,
    root: String,
    pub(super) slots: Arc<StateSlots>,
}
pub struct BranchState(pub(super) Checkpoint);
impl BranchState {
    pub fn state(&self, slot: &str) -> Result<&StateValue> {
        Ok(self.0.slots.get(slot)?)
    }
}
impl ProgramRuntime {
    fn cut(&self, root: &str, fork: bool) -> Result<Checkpoint> {
        let scope = self.resolved.declaration().recovery_slots(root, fork)?;
        let values = scope
            .into_iter()
            .map(|k| Ok((k, self.state(k)?.clone())))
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
        let mut next = vec![];
        for k in self.resolved.declaration().document().state.keys() {
            let value = if closure.contains(k.as_str()) {
                snapshot.slots.get(k)?
            } else if let Ok(t) = self.state(k) {
                t
            } else {
                continue;
            };
            next.push((k.as_str(), value.clone()));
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
