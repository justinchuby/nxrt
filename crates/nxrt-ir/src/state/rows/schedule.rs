//! Contract each private append with all its readers. An acyclic tensor
//! graph may still have a cycle after contraction. Decline that claim.
use super::*;
use group::RowGroup;

/// Run the tensor stage once. Bind every region in the range before
/// dispatching any of them. Every successor remains private.
pub struct KvRowWave<'g> {
    pub regions: std::ops::Range<usize>,
    pub projections: Option<KvTensorStage<'g>>,
    /// Last uses of source tensors, excluding public and terminal results.
    pub release: Vec<ValueId>,
}

pub(super) fn batches(
    g: &Graph,
    groups: Vec<RowGroup>,
    region_outputs: &HashSet<ValueId>,
) -> Option<Vec<Vec<RowGroup>>> {
    // Contract only the row programs. Keep ordinary tensor nodes in the
    // dependency graph so a residual chain is traversed once, even if
    // every later group uses the previous hidden input as a skip.
    let count = groups.len();
    let tensors = g
        .nodes()
        .values()
        .filter(|n| {
            n.is_default_domain() && !n.output_values().any(|id| region_outputs.contains(&id))
        })
        .collect::<Vec<_>>();
    let mut writers = HashMap::new();
    for (index, group) in groups.iter().enumerate() {
        for &id in &group.contexts {
            writers.insert(id, index);
        }
    }
    for (index, node) in tensors.iter().enumerate() {
        for id in node.output_values() {
            writers.insert(id, count + index);
        }
    }
    let size = count + tensors.len();
    let mut dependents = vec![Vec::new(); size];
    let mut remaining = vec![0usize; size];
    let mut link = |child: usize, value: ValueId| {
        // Count and retire the same edge per input slot, including Add(x,x).
        // Feeds, weights and incoming tuple fields are ready at entry.
        if let Some(&parent) = writers.get(&value) {
            dependents[parent].push(child);
            remaining[child] += 1;
        }
    };
    for (index, group) in groups.iter().enumerate() {
        for &id in &group.inputs {
            link(index, id);
        }
    }
    for (index, node) in tensors.iter().enumerate() {
        for id in node.input_values() {
            link(count + index, id);
        }
    }

    // Only crossing a row dispatch starts a new batch. Propagate the
    // latest prerequisite at joins, independently of worklist ordering.
    let mut batch = vec![0; size];
    let mut ready = (0..size).filter(|&i| remaining[i] == 0).collect::<Vec<_>>();
    while let Some(index) = ready.pop() {
        let next = batch[index] + usize::from(index < count);
        for &child in &dependents[index] {
            batch[child] = batch[child].max(next);
            remaining[child] -= 1;
            if remaining[child] == 0 {
                ready.push(child);
            }
        }
    }
    if remaining.iter().any(|&n| n != 0) {
        return None;
    }
    let mut batches = Vec::new();
    for (group, index) in groups.into_iter().zip(batch) {
        if index >= batches.len() {
            batches.resize_with(index + 1, Vec::new);
        }
        batches[index].push(group);
    }
    Some(batches)
}

impl KvRowPartition<'_> {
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
