use crate::RegionInputs;
use crate::executor::RegionOutputs;
use crate::executor::{Executor, caller_sized_kv_tail_shapes, scoped_device_binding_error};
use crate::hetero::{DeviceLane, HeterogeneousExecutor};
use crate::{
    CacheStats, ControlFlowStats, DeviceBindingOutputs, DeviceGraphCaptureResult, DeviceIoBinding,
    HostTensorRef, Result, SessionError, SessionOutput, Tensor,
};

use nxrt_ep_api::{ExecutionProvider, executor_artifacts::ExecutorInstanceId};
use std::sync::{Arc, OnceLock};

#[allow(
    clippy::large_enum_variant,
    reason = "Keep the single-region executor inline without another allocation or indirection."
)]
pub(crate) enum SessionPlan {
    Selected(Executor),
    Mixed {
        execution: Box<HeterogeneousExecutor>,
        instance: ExecutorInstanceId,
        memory_owner: Arc<dyn ExecutionProvider>,
        workspace_locations: OnceLock<Box<[String]>>,
    },
}

impl SessionPlan {
    pub(crate) fn mixed(
        execution: HeterogeneousExecutor,
        memory_owner: &Arc<dyn ExecutionProvider>,
    ) -> Result<Self> {
        let instance = nxrt_executor::issue_executor_instance_id()?;
        eprintln!(
            "[onnx-genai-info] heterogeneous placement: {}",
            execution.placement_report()
        );
        Ok(Self::Mixed {
            execution: Box::new(execution),
            instance,
            memory_owner: Arc::clone(memory_owner),
            workspace_locations: OnceLock::new(),
        })
    }

    pub(crate) fn instance_id(&self) -> ExecutorInstanceId {
        match self {
            Self::Selected(exec) => exec.instance_id(),
            Self::Mixed { instance, .. } => *instance,
        }
    }

    pub(crate) fn weights(&self) -> &Arc<nxrt_loader::WeightStore> {
        match self {
            Self::Selected(exec) => exec.weights(),
            Self::Mixed { execution, .. } => execution.weights(),
        }
    }

    // Session-level grants belong to the original allocation domain. A region
    // may use a different provider or a fork with a different allocation pool.
    pub(crate) fn allocation_provider(&self) -> &Arc<dyn ExecutionProvider> {
        match self {
            Self::Selected(exec) => exec.provider(),
            Self::Mixed { memory_owner, .. } => memory_owner,
        }
    }

    pub(crate) fn memory_owner(&self) -> &dyn ExecutionProvider {
        self.allocation_provider().as_ref()
    }

    pub(crate) fn workspace_node_locations(&self) -> &[String] {
        match self {
            Self::Selected(exec) => exec.workspace_node_locations(),
            Self::Mixed {
                execution,
                workspace_locations,
                ..
            } => workspace_locations.get_or_init(|| {
                execution
                    .native_regions()
                    .flat_map(|region| {
                        region
                            .workspace_node_locations()
                            .iter()
                            .map(move |location| {
                                format!("executor {}: {location}", region.instance_id().get())
                            })
                    })
                    .collect()
            }),
        }
    }

    pub(crate) fn single(&self) -> Option<&Executor> {
        match self {
            Self::Selected(exec) => Some(exec),
            Self::Mixed { .. } => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn adopted_native_host_program(&self) -> bool {
        self.single()
            .is_some_and(Executor::adopted_native_host_program)
    }

    /// Independent Device invocations require a complete stateless inventory
    /// at preparation. There can be no other participants on this boundary.
    pub(crate) fn is_stateless_device_program(&self) -> bool {
        matches!(self, Self::Mixed { execution, .. } if execution.whole_device_kernel().is_some())
    }

    pub(crate) fn has_host_partitions(&self) -> bool {
        matches!(self, Self::Mixed { execution, .. } if execution.native_regions().next().is_some())
    }

    pub(crate) fn into_selected(self, error: impl FnOnce() -> SessionError) -> Result<Executor> {
        match self {
            Self::Selected(exec) => Ok(exec),
            Self::Mixed { .. } => Err(error()),
        }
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
        match self {
            Self::Selected(exec) => Ok(exec),
            Self::Mixed { .. } => Err(error()),
        }
    }

    fn persistent_error(operation: &str) -> SessionError {
        SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "{operation} requires persistent external state or device-graph capture, which this mixed plan does not support"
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
        match self {
            Self::Selected(exec) => exec.graph(),
            Self::Mixed { execution, .. } => execution.graph(),
        }
    }

    pub(crate) fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        match self {
            Self::Selected(exec) => exec.pin_fixed_capacity_kv_capture_symbols(),
            // Static region boundaries need no symbol pins for lane capture.
            Self::Mixed { .. } => 0,
        }
    }

    pub(crate) fn heterogeneous_placement_report(&self) -> Option<&str> {
        match self {
            Self::Selected(_) => None,
            Self::Mixed { execution, .. } => Some(execution.placement_report()),
        }
    }

    pub(crate) fn device_id(&self) -> nxrt_ir::DeviceId {
        match self {
            Self::Selected(exec) => exec.device_id(),
            Self::Mixed { execution, .. } => execution.primary_device(),
        }
    }

    // A selected executor contributes exactly one Native region. Mixed
    // plans contribute one per Native partition.
    // Opaque dispatches have private caches and no Native kernel counters.
    pub(crate) fn native_regions(&self) -> impl Iterator<Item = &Executor> {
        let (one, many) = match self {
            Self::Selected(exec) => (Some(exec), None),
            Self::Mixed { execution, .. } => (None, Some(execution)),
        };
        one.into_iter()
            .chain(many.into_iter().flat_map(|plan| plan.native_regions()))
    }

    pub(crate) fn native_regions_mut(&mut self) -> impl Iterator<Item = &mut Executor> {
        let (one, many) = match self {
            Self::Selected(exec) => (Some(exec), None),
            Self::Mixed { execution, .. } => (None, Some(execution)),
        };
        one.into_iter()
            .chain(many.into_iter().flat_map(|plan| plan.native_regions_mut()))
    }

    pub(crate) fn warmup(&mut self) -> Result<()> {
        for region in self.native_regions_mut() {
            region.warmup()?;
        }
        if let Self::Mixed { execution, .. } = self {
            execution.warmup_boundaries()?;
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
        match self {
            Self::Selected(exec) => Ok(exec.execute_inputs(inputs, outputs)?),
            Self::Mixed { execution, .. } => execution.execute_inputs(inputs, lane, outputs),
        }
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
        RegionOutputs::values(self.graph().outputs().len(), |outputs| {
            self.execute_inputs(RegionInputs::Tensors(inputs), None, outputs)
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
        let exec = self.require_selected_mut(|| SessionError::UnsupportedModel {
            reason:
                "map inputs require a selected native executor; build a single-provider session"
                    .into(),
        })?;
        Ok(exec.run_outputs_with_maps(inputs, maps)?)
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

    pub(crate) fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec =
            self.require_persistent_mut("execution with persistent device bindings/state")?;
        Ok(exec.run_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn run_scoped_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.require_selected_mut(|| scoped_device_binding_error().into())?;
        Ok(exec.run_scoped_host_inputs_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn run_with_caller_sized_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
        require_retained: bool,
    ) -> Result<DeviceBindingOutputs> {
        match self {
            Self::Selected(exec) => Ok(exec.run_with_caller_sized_kv_tails(
                inputs,
                bindings,
                pairs,
                positions,
                require_retained,
            )?),
            Self::Mixed { execution, .. } => {
                caller_sized_kv_tail_shapes(
                    execution.graph(),
                    None,
                    inputs,
                    bindings,
                    pairs,
                    positions,
                    require_retained,
                )?;
                Err(scoped_device_binding_error().into())
            }
        }
    }

    pub(crate) fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        let exec = self.require_persistent_mut("mixed-provider device-graph capture")?;
        Ok(exec.try_capture_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn replay_device_graph(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<bool> {
        let exec = self.require_persistent_mut("mixed-provider device-graph replay")?;
        Ok(exec.replay_device_graph(bindings)?)
    }

    pub(crate) fn reset_device_graph(&mut self) -> Result<bool> {
        let exec = self.require_persistent_mut("mixed-provider device-graph reset")?;
        Ok(exec.reset_device_graph()?)
    }
}

#[cfg(test)]
impl std::ops::Deref for SessionPlan {
    type Target = Executor;

    fn deref(&self) -> &Self::Target {
        let Self::Selected(exec) = self else {
            panic!("test must inspect mixed execution through the session plan");
        };
        exec
    }
}

#[cfg(test)]
impl std::ops::DerefMut for SessionPlan {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let Self::Selected(exec) = self else {
            panic!("test must inspect mixed execution through the session plan");
        };
        exec
    }
}
