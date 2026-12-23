//! Physical scratch for serial Native regions. Each provider retains its own
//! pressure registration. Metadata and validation stay local to each executor.
use super::*;

pub(super) struct WorkspaceReservation {
    pub(super) bounds: WorkspaceBounds,
    pub(super) context: nxrt_ep_api::WorkspaceContextKey,
    pub(super) candidate: Option<WorkspaceCollectionCandidate>,
}

/// Indexed by Native execution order. The first region of a synchronous
/// provider owns both lifetime peaks. All other providers keep private lanes.
pub struct RegionWorkspaces {
    assignments: Box<[WorkspaceAssignment]>,
}

struct WorkspaceAssignment {
    instance: ExecutorInstanceId,
    owner: usize,
}

impl Executor {
    fn shareable_workspace(&self) -> bool {
        self.supports_synchronous_host_storage()
            && !self.ep.defers_device_validation()
            && self.parent_workspace_policy.is_none()
            && (self.temporary_host_arena.is_none() || self.in_private_host_arena())
            && !self.pin_workspace_lane
            && matches!(self.workspace_replacement(), WorkspaceReplacement::Allowed)
            && self.workspace_completion != WorkspaceCompletion::AwaitingValidation
    }
}

impl RegionWorkspaces {
    pub fn plan(regions: &[Executor]) -> Self {
        let mut first = HashMap::new();
        let assignments = regions
            .iter()
            .enumerate()
            .map(|(i, region)| {
                let owner = if !region.workspace_node_locations().is_empty()
                    && region.shareable_workspace()
                {
                    // Allocation and funding identities must both agree. Neither
                    // the logical device nor a common EP type proves this.
                    let context = (
                        Arc::as_ptr(&region.ep),
                        region.execution_resources.as_ref().map(Arc::as_ptr),
                    );
                    *first.entry(context).or_insert(i)
                } else {
                    i
                };
                WorkspaceAssignment {
                    instance: region.instance_id(),
                    owner,
                }
            })
            .collect();
        Self { assignments }
    }

    fn check(&self, regions: &[Executor], i: usize) -> Result<usize> {
        let matches = |index: usize| {
            regions
                .get(index)
                .zip(self.assignments.get(index))
                .is_some_and(|(region, assignment)| region.instance_id() == assignment.instance)
        };
        if !matches(i) {
            return Err(RuntimeError::Internal(format!(
                "region {i} has no matching workspace plan. Rebuild placement"
            )));
        };
        let owner = self.assignments[i].owner;
        if owner != i
            && (!matches(owner)
                || !regions[i].same_host_arena(&regions[owner])
                || !regions[i].shareable_workspace()
                || !regions[owner].shareable_workspace())
        {
            return Err(RuntimeError::UnsupportedModel {
                reason: format!(
                    "region {i} cannot borrow workspace from region {owner}. Use the same synchronous provider and retire captures, pins and private loans first"
                ),
            });
        }
        Ok(owner)
    }

    /// Collect all demands before reserving the serial peak of each lane.
    /// Source bindings were checked against the fixed region ports by the
    /// scheduler. Private symbolic intermediates can still defer individual sites.
    pub fn prepare(&self, regions: &mut [Executor]) -> Result<WorkspacePreparationReport> {
        if regions.len() != self.assignments.len() {
            return Err(RuntimeError::Internal(
                "workspace region count changed. Rebuild placement".into(),
            ));
        }
        let mut peaks = vec![WorkspaceBounds::NONE; regions.len()];
        let mut requests = Vec::with_capacity(regions.len());
        let external = ExternalBindings::default();
        for i in 0..regions.len() {
            let owner = self.check(regions, i)?;
            let region = &mut regions[i];
            region.resolve_awaiting_validation()?;
            let symbols = region.bind_symbols::<&Tensor>(&[], &external)?;
            let request = region.workspace_reservation(&symbols, &external)?;
            peaks[owner] = peaks[owner].serial_peak(request.bounds);
            requests.push(request);
        }
        let known = peaks
            .iter()
            .copied()
            .try_fold(WorkspaceBounds::NONE, WorkspaceBounds::checked_sum)?;
        for (i, peak) in peaks.into_iter().enumerate() {
            if self.assignments[i].owner == i {
                regions[i].reserve_prepared_workspaces(peak.persistent(), peak.step())?;
            }
        }
        let mut pending = Vec::new();
        let mut deferred = false;
        for (region, request) in regions.iter_mut().zip(requests) {
            if let WorkspacePreparationReport::Deferred { pending: sites, .. } =
                region.finish_workspace_reservation(&external, request)?
            {
                deferred = true;
                let id = region.instance_id().get();
                pending.extend(
                    sites
                        .into_iter()
                        .map(|site| format!("executor {id}: {site}")),
                );
            }
        }
        Ok(if deferred {
            WorkspacePreparationReport::Deferred { known, pending }
        } else {
            WorkspacePreparationReport::Complete(known)
        })
    }

    /// Loan the entire lane, including the pressure-reclaimable idle cell.
    /// The region still performs its ordinary completion and release protocol.
    pub fn activate<'a>(
        &self,
        regions: &'a mut [Executor],
        index: usize,
    ) -> Result<RegionExecution<'a>> {
        let owner = self.check(regions, index)?;
        let (before, current) = regions.split_at_mut(index);
        let mut execution = RegionExecution {
            executor: &mut current[0],
            owner: (owner != index).then(|| &mut before[owner]),
        };
        execution.exchange();
        Ok(execution)
    }
}

/// Exclusive execution rights for one region. Only the workspace moves.
/// Even on early return or unwind, its issuer receives the final backing.
pub struct RegionExecution<'a> {
    executor: &'a mut Executor,
    owner: Option<&'a mut Executor>,
}

impl RegionExecution<'_> {
    fn exchange(&mut self) {
        if let Some(owner) = &mut self.owner {
            std::mem::swap(&mut self.executor.workspaces, &mut owner.workspaces);
            std::mem::swap(
                &mut self.executor.workspace_completion,
                &mut owner.workspace_completion,
            );
        }
    }

    pub fn run(
        self,
        inputs: &[(&str, RegionFeed<'_>)],
        loans: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        regional: &mut [RegionBinding<'_>],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.executor.run_region(inputs, loans, bindings, regional)
    }
}

impl Drop for RegionExecution<'_> {
    fn drop(&mut self) {
        self.exchange();
    }
}
