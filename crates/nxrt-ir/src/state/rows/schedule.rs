//! Contract each private append with all its readers. An acyclic tensor
//! graph may still have a cycle after contraction. Decline that claim.
use super::*;
use group::RowGroup;

/// Run the tensor stage once. Bind every region in the range before
/// dispatching any of them. Every successor remains private.
pub struct KvRowWave {
    pub regions: std::ops::Range<usize>,
    pub projections: Option<KvTensorStage>,
    /// Last uses of source tensors, excluding public and terminal results.
    pub release: Vec<ValueId>,
}

pub(super) fn batches(g: &Graph, groups: Vec<RowGroup>) -> Option<Vec<Vec<RowGroup>>> {
    let mut writers = HashMap::new();
    for (index, group) in groups.iter().enumerate() {
        for &id in &group.contexts {
            writers.insert(id, index);
        }
    }
    let mut dependents = vec![Vec::new(); groups.len()];
    let mut remaining = Vec::with_capacity(groups.len());
    let mut ready = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let mut pending = group.inputs.clone();
        let mut seen = HashSet::new();
        let mut parents = HashSet::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value) {
                continue;
            }
            if let Some(&parent) = writers.get(&value) {
                if parents.insert(parent) {
                    dependents[parent].push(index);
                }
            } else if let Some(node) = g.value(value).producer() {
                // StateRead is an immutable input field. Any other
                // uncovered state operation will fail the extraction.
                if g.node(node).is_default_domain() {
                    pending.extend(g.node(node).input_values());
                }
            }
        }
        remaining.push(parents.len());
        if parents.is_empty() {
            ready.push(index);
        }
    }
    let mut groups = groups.into_iter().map(Some).collect::<Vec<_>>();
    let mut batches = Vec::new();
    while !ready.is_empty() {
        let mut batch = Vec::with_capacity(ready.len());
        for index in std::mem::take(&mut ready) {
            batch.push(groups[index].take()?);
            for &child in &dependents[index] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready.push(child);
                }
            }
        }
        batches.push(batch);
    }
    groups.iter().all(Option::is_none).then_some(batches)
}

impl KvRowPartition {
    /// Compute liveness once. Private versions outlive temporary tensor
    /// programs. Intermediate contexts and residuals need not do so.
    pub(super) fn plan_releases(&mut self, public: &HashSet<ValueId>) {
        if self.waves.len() == 1 {
            return;
        }
        let mut last = HashMap::new();
        for (index, wave) in self.waves.iter().enumerate() {
            if let Some(stage) = &wave.projections {
                for input in &stage.inputs {
                    if let KvRowOperand::Computed(id) = input {
                        last.insert(*id, index);
                    }
                }
            }
            for (_, wiring) in &self.regions[wave.regions.clone()] {
                for &(_, id) in &wiring.projections {
                    last.insert(id, index);
                }
                for &id in &wiring.contexts {
                    last.insert(id, index);
                }
            }
        }
        for op in self
            .consumers
            .iter()
            .flat_map(|s| &s.inputs)
            .chain(self.replacements.values().flatten())
        {
            if let KvRowOperand::Computed(id) = op {
                last.remove(id);
            }
        }
        for (id, index) in last {
            if !public.contains(&id) {
                self.waves[index].release.push(id);
            }
        }
    }
}
