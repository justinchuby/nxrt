//! Physical scratch for serial Native regions. Each provider retains its own
//! pressure registration. Metadata and validation stay local to each executor.
use super::*;

struct WorkspaceReservation {
    bounds: WorkspaceBounds,
    update: Option<WorkspaceUpdate>,
}

struct WorkspaceUpdate {
    context: nxrt_ep_api::WorkspaceContextKey,
    candidate: WorkspaceCollectionCandidate,
}

/// Indexed by Native execution order. The first region of a synchronous
/// provider owns both lifetime peaks. All other providers keep private lanes.
pub struct RegionWorkspaces {
    assignments: smallvec::SmallVec<WorkspaceAssignment, 1>,
    // Refilled at preparation. Never retain a candidate or a grant here.
    peaks: Vec<WorkspaceBounds>,
}

struct WorkspaceAssignment {
    instance: ExecutorInstanceId,
    owner: usize,
}

impl Executor {
    /// Resolve concrete metadata and reserve kernel workspace without executing
    /// any graph node.
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        bindings
            .iter()
            .try_for_each(|binding| self.validate_binding_domain(binding))?;
        self.resolve_awaiting_validation()?;
        let scope = BindingScope::persistent(self, bindings, PortGeometry::Capacity)?;
        scope
            .executor
            .prepare_single_workspace(inputs, &scope.bindings, None)
    }

    // A sole Native region owns both workspace lifetimes, including when
    // opaque Device calls surround it. No cross-region peak or staged list
    // is needed. The caller has settled validation and supplied the ports.
    fn prepare_single_workspace(
        &mut self,
        inputs: &[(&str, &Tensor)],
        external: &ExternalBindings<'_>,
        label: Option<ExecutorInstanceId>,
    ) -> Result<WorkspacePreparationReport> {
        let request = self.workspace_reservation(inputs, external)?;
        self.reserve_prepared_workspaces(request.bounds.persistent(), request.bounds.step())?;
        Ok(self
            .finish_workspace_reservation(external, request.update)?
            .report(label))
    }

    fn workspace_reservation(
        &mut self,
        inputs: &[(&str, &Tensor)],
        external: &ExternalBindings<'_>,
    ) -> Result<WorkspaceReservation> {
        let symbols = self.bind_symbols(inputs, external)?;
        let workspace_context = self.ep.workspace_preparation_context().read();
        let candidate = self.workspace_collection_candidate(
            &symbols,
            external,
            workspace_context,
            WorkspaceCollectionPolicy::ReservationBounds,
        );
        self.supplied_host_inputs.restore_extents(symbols);
        let candidate = candidate?;
        let (persistent, step) = candidate
            .as_ref()
            .map(WorkspaceCollectionCandidate::bounds)
            .unwrap_or_else(|| {
                let collected = &self
                    .workspace_collection_memo
                    .as_ref()
                    .expect("memo hit has a collected plan")
                    .collected;
                (collected.persistent, collected.step)
            });
        Ok(WorkspaceReservation {
            bounds: WorkspaceBounds::from_requirements([persistent, step]),
            update: candidate.map(|candidate| WorkspaceUpdate {
                context: workspace_context,
                candidate,
            }),
        })
    }

    // Metadata hits never prove physical ownership. Publish only after
    // admission of the physical lane, including on a metadata hit.
    fn finish_workspace_reservation(
        &mut self,
        external: &ExternalBindings<'_>,
        update: Option<WorkspaceUpdate>,
    ) -> Result<&CollectedWorkspaceRequirements> {
        self.persistent_workspace_upgrades.reset();
        self.step_workspace_upgrades.reset();
        if let Some(update) = update {
            self.publish_workspace_candidate(external, update.context, update.candidate)?;
        }
        Ok(&self
            .workspace_collection_memo
            .as_ref()
            .expect("successful collection was published")
            .collected)
    }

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
                let owner = if regions.len() > 1
                    && !region.workspace_node_locations().is_empty()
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
        Self {
            assignments,
            peaks: Vec::new(),
        }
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
    pub fn prepare(&mut self, regions: &mut [Executor]) -> Result<WorkspacePreparationReport> {
        if regions.len() != self.assignments.len() {
            return Err(RuntimeError::Internal(
                "workspace region count changed. Rebuild placement".into(),
            ));
        }
        let external = ExternalBindings::default();
        if regions.len() == 1 {
            self.check(regions, 0)?;
            let region = &mut regions[0];
            region.resolve_awaiting_validation()?;
            return region.prepare_single_workspace(&[], &external, Some(region.instance_id()));
        }
        self.peaks.clear();
        self.peaks.resize(regions.len(), WorkspaceBounds::NONE);
        // Stage only actual changes until every owner admits its peak.
        // A failed preparation drops all pending metadata on return.
        let mut updates = Vec::new();
        for i in 0..regions.len() {
            let owner = self.check(regions, i)?;
            let region = &mut regions[i];
            region.resolve_awaiting_validation()?;
            let request = region.workspace_reservation(&[], &external)?;
            self.peaks[owner] = self.peaks[owner].serial_peak(request.bounds);
            if let Some(update) = request.update {
                updates.push((i, update));
            }
        }
        let known = self
            .peaks
            .iter()
            .copied()
            .try_fold(WorkspaceBounds::NONE, WorkspaceBounds::checked_sum)?;
        for (i, peak) in self.peaks.iter().enumerate() {
            if self.assignments[i].owner == i {
                regions[i].reserve_prepared_workspaces(peak.persistent(), peak.step())?;
            }
        }
        let mut updates = updates.into_iter().peekable();
        let mut pending = Vec::new();
        let mut deferred = false;
        for (i, region) in regions.iter_mut().enumerate() {
            let update = updates
                .next_if(|(index, _)| *index == i)
                .map(|(_, update)| update);
            let id = region.instance_id();
            let collected = region.finish_workspace_reservation(&external, update)?;
            deferred |= collected.append_pending(Some(id), &mut pending);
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
    /// Identity ports may use the executor's ordinary binding operations.
    /// A borrowed scratch lane must stay inside the scoped region protocol.
    pub fn private_executor(&mut self) -> Result<&mut Executor> {
        if self.owner.is_some() {
            return Err(RuntimeError::Internal(
                "a borrowed workspace requires scoped region bindings".into(),
            ));
        }
        Ok(self.executor)
    }

    pub fn provider(&self) -> &Arc<dyn ExecutionProvider> {
        self.executor.provider()
    }

    fn exchange(&mut self) {
        if let Some(owner) = &mut self.owner {
            std::mem::swap(&mut self.executor.workspaces, &mut owner.workspaces);
            std::mem::swap(
                &mut self.executor.workspace_completion,
                &mut owner.workspace_completion,
            );
        }
    }

    /// Execute one region, synchronously validating every borrowed output.
    ///
    /// # Safety
    /// The planner must prove each interior buffer is accessible by this
    /// executor, inputs are initialized in queue order, and writes are exclusive.
    /// Output slots must match the compiled graph. Keep owners alive through
    /// completion, including recovery after failed submission or unwind.
    pub unsafe fn run(
        self,
        inputs: &[(&str, RegionFeed<'_>)],
        loans: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        regional: &mut [RegionBinding<'_>],
        buffers: &mut [RegionBuffer<'_>],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.executor
            .run_region(inputs, loans, bindings, regional, buffers)
    }

    /// Execute a region whose outputs already have destinations. The graph
    /// still publishes every output, including producerless values, and must
    /// complete validation before the caller can consume its buffers.
    ///
    /// # Safety
    /// The buffer and lifetime requirements of [`Self::run`] apply.
    pub unsafe fn run_bound(
        self,
        inputs: &[(&str, RegionFeed<'_>)],
        loans: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        regional: &mut [RegionBinding<'_>],
        buffers: &mut [RegionBuffer<'_>],
        output_count: usize,
    ) -> Result<()> {
        if self.executor.graph.outputs().len() != output_count {
            return Err(RuntimeError::Internal(
                "routed region output count changed. Rebuild its port assignments".into(),
            ));
        }
        self.executor.execute_scoped_region(
            scoped_bindings::ScopedFeeds::Region(inputs),
            loans,
            bindings,
            regional,
            buffers,
            RegionOutputs::all_bound(),
        )
    }
}

impl Drop for RegionExecution<'_> {
    fn drop(&mut self) {
        self.exchange();
    }
}
