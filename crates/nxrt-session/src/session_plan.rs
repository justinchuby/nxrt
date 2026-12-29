use crate::RegionInputs;
use crate::executor::{Executor, HostWriter, RegionOutputs, bind_kv_tails};
use crate::hetero::{DeviceLane, RegionRouting};
use crate::{
    CacheStats, ControlFlowStats, DeviceBindingOutputs, DeviceGraphCaptureResult,
    DeviceGraphReplayResult, DeviceIoBinding, HostTensorRef, Result, SessionError, SessionOutput,
    Tensor,
};
use nxrt_executor::RegionStateAccess;

use nxrt_ep_api::{ExecutionProvider, executor_artifacts::ExecutorInstanceId};
use std::sync::Arc;

/// The region order and its workspace assignments are fixed together.
/// Consumers may borrow the executors as a slice but cannot resize the plan.
pub(crate) struct NativeRegions {
    executors: smallvec::SmallVec<Executor, 1>,
    workspaces: nxrt_executor::selected::RegionWorkspaces,
}

impl NativeRegions {
    fn new(executors: smallvec::SmallVec<Executor, 1>) -> Self {
        let workspaces = nxrt_executor::selected::RegionWorkspaces::plan(&executors);
        Self {
            executors,
            workspaces,
        }
    }

    pub(crate) fn activate(
        &mut self,
        index: usize,
    ) -> Result<nxrt_executor::selected::RegionExecution<'_>> {
        Ok(self.workspaces.activate(&mut self.executors, index)?)
    }

    pub(crate) fn prepare(&mut self) -> Result<crate::WorkspacePreparationReport> {
        Ok(self.workspaces.prepare(&mut self.executors)?)
    }
}

impl std::ops::Deref for NativeRegions {
    type Target = [Executor];

    fn deref(&self) -> &Self::Target {
        &self.executors
    }
}

impl std::ops::DerefMut for NativeRegions {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.executors
    }
}

/// A session recording uses the identity scheduler. A lane recording
/// cannot be detached from the thread that owns its bindings and stream.
pub(super) enum RecordingOwner<'a> {
    Session(&'a mut NativeRegions),
    Lane(&'a RegionRouting),
}

impl RecordingOwner<'_> {
    /// Reset exactly one owner. A routed session without a retained lane
    /// cannot reach a recording on a different thread.
    pub(super) fn reset(self, lane: Option<&mut DeviceLane>) -> Result<bool> {
        match self {
            Self::Session(native) => Ok(native[0].reset_device_graph()?),
            Self::Lane(_) => lane.map_or(Ok(false), DeviceLane::retire_captures),
        }
    }
}

/// One store for every Native region, in execution order. Direct ports need
/// neither a routing table nor a second allocation for the sole executor.
/// A routed cover may have zero Native regions when all calls are opaque.
pub(crate) struct SessionPlan {
    routes: Option<Box<RegionRouting>>,
    native: NativeRegions,
    // The session owns this authority even when a compiler supplies a
    // private executor or the cover contains only opaque Device calls.
    memory_owner: Arc<dyn ExecutionProvider>,
}

impl SessionPlan {
    pub(crate) fn direct(exec: Executor) -> Self {
        let owner = exec.provider().clone();
        Self {
            memory_owner: owner,
            native: NativeRegions::new(smallvec::SmallVec::from([exec])),
            routes: None,
        }
    }

    pub(crate) fn routed(native: smallvec::SmallVec<Executor, 1>, routes: RegionRouting) -> Self {
        Self {
            // Retain the owner through teardown of both routes and executors.
            memory_owner: routes.host_output_allocator.provider().clone(),
            native: NativeRegions::new(native),
            routes: Some(Box::new(routes)),
        }
    }

    pub(crate) fn bind_host_owner(&mut self, owner: Arc<dyn ExecutionProvider>) -> Result<()> {
        let allocator = crate::HostTensorAllocator::new(owner.clone())?;
        match &mut self.routes {
            Some(routes) => routes.host_output_allocator = allocator,
            None => self.native[0].bind_host_outputs(allocator)?,
        }
        self.memory_owner = owner;
        Ok(())
    }

    pub(crate) fn routing(&self) -> Option<&RegionRouting> {
        self.routes.as_deref()
    }

    // Borrow the store together with the table that issued its indices.
    // No caller may resize or replace the store after construction.
    pub(crate) fn routed_mut(&mut self) -> Option<(&mut RegionRouting, &mut NativeRegions)> {
        Some((self.routes.as_deref_mut()?, &mut self.native))
    }

    pub(crate) fn instance_id(&self) -> ExecutorInstanceId {
        self.routes
            .as_ref()
            .map_or_else(|| self.native[0].instance_id(), |r| r.instance)
    }

    pub(crate) fn weights(&self) -> &Arc<nxrt_loader::WeightStore> {
        self.routes
            .as_ref()
            .map_or_else(|| self.native[0].weights(), |r| r.weights())
    }

    // Session grants belong to the selected owner even when a region or
    // whole Host program executes through the provider's private leaf.
    pub(crate) fn allocation_provider(&self) -> &Arc<dyn ExecutionProvider> {
        &self.memory_owner
    }

    pub(crate) fn memory_owner(&self) -> &dyn ExecutionProvider {
        self.allocation_provider().as_ref()
    }

    pub(crate) fn workspace_node_locations(&self) -> &[String] {
        let Some(routes) = &self.routes else {
            return self.native[0].workspace_node_locations();
        };
        routes.workspace_locations.get_or_init(|| {
            self.native_regions()
                .flat_map(|region| {
                    region
                        .workspace_node_locations()
                        .iter()
                        .map(move |location| {
                            format!("executor {}: {location}", region.instance_id().get())
                        })
                })
                .collect()
        })
    }

    // A one-partition cover can still remap ports or need publication work.
    // Only a direct program can hand its executor to a standalone caller.
    pub(crate) fn single(&self) -> Option<&Executor> {
        self.routes.is_none().then(|| &self.native[0])
    }

    pub(crate) fn single_mut(&mut self) -> Option<&mut Executor> {
        self.routes.is_none().then(|| &mut self.native[0])
    }

    #[cfg(test)]
    pub(crate) fn native_regions_inline(&self) -> bool {
        !self.native.executors.spilled()
    }

    #[cfg(test)]
    pub(crate) fn adopted_native_host_program(&self) -> bool {
        self.single()
            .is_some_and(Executor::adopted_native_host_program)
    }

    /// Every opaque Device call already proved an empty inventory in
    /// prepare_device_invocation. Check all remaining participants before
    /// granting retry. A portable codec alone does not grant rollback.
    pub(crate) fn require_stateless_regions(&self) -> Result<()> {
        for (index, executor) in self.native.iter().enumerate() {
            executor.require_stateless_inventory().map_err(|error| {
                SessionError::UnsupportedExecutionState {
                    reason: format!(
                        "Native executor {index} cannot certify stateless execution: {error}"
                    ),
                }
            })?;
        }
        Ok(())
    }

    pub(crate) fn visit_initial_node_execution_states(
        &self,
        visitor: &mut nxrt_executor::StateVisitor<'_>,
    ) -> Result<()> {
        RegionRouting::visit_region_states(
            self.routes.as_deref(),
            self.native.iter().map(RegionStateAccess::Initial),
            visitor,
        )
    }

    pub(crate) fn visit_node_execution_states(
        &mut self,
        visitor: &mut nxrt_executor::StateVisitor<'_>,
    ) -> Result<()> {
        RegionRouting::visit_region_states(
            self.routes.as_deref(),
            self.native.iter_mut().map(RegionStateAccess::Live),
            visitor,
        )
    }

    pub(crate) fn has_host_partitions(&self) -> bool {
        self.routes.is_some() && !self.native.is_empty()
    }

    pub(crate) fn into_selected(
        mut self,
        error: impl FnOnce() -> SessionError,
    ) -> Result<Executor> {
        if self.routes.is_some() {
            return Err(error());
        }
        // An executor alone cannot carry a different allocation authority.
        self.native
            .executors
            .pop()
            .filter(|exec| Arc::ptr_eq(exec.provider(), &self.memory_owner))
            .ok_or_else(error)
    }

    pub(crate) fn into_control_flow_child(self) -> Result<Executor> {
        self.into_selected(|| crate::executor::child_workspace_provider_error().into())
    }

    pub(crate) fn require_selected(
        &self,
        error: impl FnOnce() -> SessionError,
    ) -> Result<&Executor> {
        self.single().ok_or_else(error)
    }

    pub(crate) fn require_selected_mut(
        &mut self,
        error: impl FnOnce() -> SessionError,
    ) -> Result<&mut Executor> {
        self.single_mut().ok_or_else(error)
    }

    fn persistent_error(operation: &str) -> SessionError {
        SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "{operation} requires one direct executor. Use per-region bindings for a routed plan"
            ),
        }
    }

    pub(crate) fn require_persistent(&self, operation: &str) -> Result<&Executor> {
        self.require_selected(|| Self::persistent_error(operation))
    }

    pub(crate) fn require_persistent_mut(&mut self, operation: &str) -> Result<&mut Executor> {
        self.require_selected_mut(|| Self::persistent_error(operation))
    }

    pub(crate) fn graph(&self) -> &nxrt_ir::Graph {
        self.routes
            .as_ref()
            .map_or_else(|| self.native[0].graph(), |r| r.graph())
    }

    pub(crate) fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        self.single_mut()
            .map_or(0, Executor::pin_fixed_capacity_kv_capture_symbols)
    }

    pub(crate) fn heterogeneous_placement_report(&self) -> Option<&str> {
        self.routes.as_deref().map(RegionRouting::placement_report)
    }

    pub(crate) fn device_id(&self) -> nxrt_ir::DeviceId {
        self.routes
            .as_ref()
            .map_or_else(|| self.native[0].device_id(), |r| r.primary_device())
    }

    pub(crate) fn native_regions(&self) -> std::slice::Iter<'_, Executor> {
        self.native.iter()
    }

    pub(crate) fn native_regions_mut(&mut self) -> std::slice::IterMut<'_, Executor> {
        self.native.iter_mut()
    }

    pub(crate) fn validate_temporary_host_arena(
        &self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        for region in self.native.iter() {
            region.validate_temporary_host_arena_funding(funding)?;
        }
        if let Some(routes) = &self.routes {
            routes.validate_private_outputs(&self.native, funding)?;
        }
        Ok(())
    }

    pub(crate) fn begin_temporary_host_arena(
        &mut self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
        maximum_runs: usize,
    ) -> Result<crate::HostArenaTicket> {
        self.validate_temporary_host_arena(funding)?;
        let ticket = crate::executor::HostArenaTicket::begin(
            self.instance_id(),
            &mut self.native,
            funding,
            maximum_runs,
        )?;
        if let Some(routes) = &mut self.routes {
            routes.private_arena = true;
        }
        Ok(crate::HostArenaTicket(ticket))
    }

    pub(crate) fn finish_temporary_host_arena(
        &mut self,
        ticket: crate::HostArenaTicket,
    ) -> Result<()> {
        ticket.0.finish(self.instance_id(), &mut self.native)?;
        if let Some(routes) = &mut self.routes {
            routes.private_arena = false;
        }
        Ok(())
    }

    pub(crate) fn ensure_original_host_arena(&self) -> Result<()> {
        self.native
            .iter()
            .try_for_each(Executor::ensure_original_host_arena)?;
        Ok(())
    }

    // Rebuilding or warming compiler products must not overtake a
    // previous step's validation, even for a single direct region.
    fn prepare_context(&mut self) -> Result<()> {
        self.ensure_original_host_arena()?;
        if let RecordingOwner::Session(native) = self.recording_owner()? {
            native[0].finish_pending_device_validation()?;
        }
        Ok(())
    }

    // A retryable context may discard a step. Settle the previous owner
    // before inspecting live state or reserving private replay storage.
    pub(crate) fn prepare_stateless_context(&mut self) -> Result<()> {
        self.prepare_context()?;
        self.require_stateless_regions()
    }

    pub(crate) fn warmup(&mut self, verify: Option<&mut Self>) -> Result<()> {
        self.prepare_context()?;
        let sibling = if let Some(verify) = verify {
            verify.prepare_context()?;
            if self.routes.is_some() != verify.routes.is_some() {
                return Err(SessionError::Internal(
                    "the session and verification context must use the same region schedule".into(),
                ));
            }
            verify.routes.as_deref_mut()
        } else {
            None
        };
        for region in self.native_regions_mut() {
            region.warmup()?;
        }
        if let Some(routes) = &mut self.routes {
            routes.warmup_boundaries(sibling)?;
        }
        Ok(())
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        let mut total = CacheStats::default();
        for region in self.native_regions() {
            let stats = region.cache_stats();
            total.entries += stats.entries;
            total.hits += stats.hits;
            total.misses += stats.misses;
            total.prebind_hits += stats.prebind_hits;
            total.evictions += stats.evictions;
        }
        total
    }

    pub(crate) fn control_flow_stats(&self) -> ControlFlowStats {
        let mut total = ControlFlowStats::default();
        for region in self.native_regions() {
            let stats = region.control_flow_stats();
            total.subgraph_builds += stats.subgraph_builds;
            total.subgraph_runs += stats.subgraph_runs;
        }
        total
    }

    pub(crate) fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        for region in self.native_regions_mut() {
            region.set_trace_context(trace.clone());
        }
    }

    fn execute_inputs(
        &mut self,
        inputs: RegionInputs<'_>,
        lane: Option<&mut DeviceLane>,
        outputs: RegionOutputs<'_>,
    ) -> Result<()> {
        match &mut self.routes {
            None => self
                .native
                .run_identity(|region| Ok(region.execute_inputs(inputs, outputs)?)),
            Some(routes) => routes.execute_inputs(&mut self.native, inputs, lane, outputs),
        }
    }

    pub(crate) fn run_identity<T>(
        &mut self,
        operation: &str,
        bind: impl FnOnce(&mut Executor) -> Result<T>,
    ) -> Result<T> {
        self.require_persistent(operation)?;
        self.native.run_identity(bind)
    }

    pub(crate) fn run_inputs(
        &mut self,
        inputs: RegionInputs<'_>,
        lane: Option<&mut DeviceLane>,
    ) -> Result<Vec<Tensor>> {
        RegionOutputs::tensors(
            self.graph().outputs().len(),
            inputs.operation(),
            |outputs| self.execute_inputs(inputs, lane, outputs),
        )
    }

    pub(crate) fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.run_inputs(RegionInputs::Tensors(inputs), None)
    }

    pub(crate) fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        self.run_input_values(RegionInputs::Tensors(inputs))
    }

    pub(crate) fn run_input_values(
        &mut self,
        inputs: RegionInputs<'_>,
    ) -> Result<Vec<SessionOutput>> {
        RegionOutputs::values(self.graph().outputs().len(), |outputs| {
            self.execute_inputs(inputs, None, outputs)
        })
    }

    pub(crate) fn run_outputs_with_maps(
        &mut self,
        inputs: &[(&str, &Tensor)],
        maps: &[(&str, &nxrt_tensor::map_sequence::MapValue)],
    ) -> Result<Vec<SessionOutput>> {
        if maps.is_empty() {
            return self.run_outputs(inputs);
        }
        self.require_selected(|| SessionError::UnsupportedModel {
            reason:
                "map inputs require a selected native executor; build a single-provider session"
                    .into(),
        })?;
        self.native
            .run_identity(|exec| Ok(exec.run_outputs_with_maps(inputs, maps)?))
    }

    pub(crate) fn run_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.run_inputs(RegionInputs::Host(inputs), None)
    }

    pub(crate) fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.run_inputs(RegionInputs::ScopedHost(inputs), None)
    }

    pub(crate) fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
        lane: Option<&mut DeviceLane>,
    ) -> Result<crate::WorkspacePreparationReport> {
        self.ensure_original_host_arena()?;
        match &mut self.routes {
            Some(routes) => routes.prepare_workspaces(&mut self.native, inputs, bindings, lane),
            None => Ok(self
                .native
                .activate(0)?
                .private_executor()?
                .prepare_with_device_bindings(inputs, bindings)?),
        }
    }

    pub(crate) fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.run_bound(RegionInputs::Tensors(inputs), bindings, None)
    }

    pub(crate) fn run_scoped_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.run_bound(RegionInputs::ScopedHost(inputs), bindings, None)
    }

    pub(crate) fn run_bound(
        &mut self,
        inputs: RegionInputs<'_>,
        bindings: &mut [DeviceIoBinding],
        lane: Option<&mut DeviceLane>,
    ) -> Result<DeviceBindingOutputs> {
        if let Some(routes) = &mut self.routes {
            return routes.run_projected(&mut self.native, inputs, bindings, lane, None);
        }
        self.native.run_identity(|child| {
            Ok(match inputs {
                RegionInputs::Tensors(feeds) => child.run_with_device_bindings(feeds, bindings)?,
                _ => child.run_with_scoped_device_bindings(inputs, bindings)?,
            })
        })
    }

    pub(crate) fn host_writer(
        &self,
        input: &str,
        output: &str,
        slot: &str,
    ) -> Option<HostWriter<'_>> {
        match &self.routes {
            Some(routes) => routes.host_alias_writer(&self.native, input, output, slot),
            None => self.native[0].host_writer(input, output, slot),
        }
    }

    pub(crate) fn run_with_caller_sized_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
        require_retained: bool,
        lane: Option<&mut DeviceLane>,
    ) -> Result<DeviceBindingOutputs> {
        let call = bind_kv_tails(
            self.graph(),
            |past, present, slot| self.host_writer(past, present, slot),
            inputs,
            bindings,
            pairs,
            positions,
            require_retained,
        )?;
        match &mut self.routes {
            None => self.native.run_identity(|region| Ok(call.execute(region)?)),
            Some(routes) => call.project(|inputs, bindings, tails| {
                routes.run_projected(&mut self.native, inputs, bindings, lane, Some(tails))
            }),
        }
    }

    /// Settle the routed program before interpreting recording capabilities,
    /// including a decline, absent graph or no-op retirement. An identity
    /// executor validates the caller's binding ownership before touching its
    /// own installation and consumes its own completion receipt.
    pub(super) fn recording_owner(&mut self) -> Result<RecordingOwner<'_>> {
        let Some(routes) = &mut self.routes else {
            return Ok(RecordingOwner::Session(&mut self.native));
        };
        routes.finish_graph_boundary(&mut self.native)?;
        Ok(RecordingOwner::Lane(routes))
    }

    pub(crate) fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        match self.recording_owner()? {
            RecordingOwner::Session(native) => native
                .run_identity(|exec| Ok(exec.try_capture_with_device_bindings(inputs, bindings)?)),
            RecordingOwner::Lane(routes) => Ok(DeviceGraphCaptureResult::NotCapturable(
                routes.capture_decline(),
            )),
        }
    }

    pub(crate) fn replay_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        match self.recording_owner()? {
            RecordingOwner::Session(native) => native
                .run_identity(|exec| Ok(exec.replay_device_graph(bindings)?)),
            RecordingOwner::Lane(_) => Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "No session graph is installed for this routed plan. Run with current feeds and bindings on its execution lane or execute eagerly".into(),
            }),
        }
    }

    pub(crate) fn reset_device_graph(&mut self) -> Result<bool> {
        self.recording_owner()?.reset(None)
    }
}

#[cfg(test)]
impl std::ops::Deref for SessionPlan {
    type Target = Executor;

    fn deref(&self) -> &Self::Target {
        self.single().expect("test requires direct ports")
    }
}

#[cfg(test)]
impl std::ops::DerefMut for SessionPlan {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.single_mut().expect("test requires direct ports")
    }
}
