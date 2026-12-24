//! Tests for heterogeneous multi-provider partitioning and execution (#65).
//!
//! The correctness oracle is byte-identical output between a graph executed
//! heterogeneously (nodes split across two providers on two logical devices)
//! and the same graph executed entirely on a single reference provider. Both
//! providers are CPU-backed here so CI can run the placement / partition /
//! transfer-insertion logic without a GPU; the "accelerator" provider reports a
//! distinct, host-accessible logical device ([`DeviceType::Mlx`]) and a
//! restricted capability set, which is exactly the two-logical-CPU-provider
//! shape the design sanctions for CPU testing. A real CUDA end-to-end check is
//! gated separately (GPU-only) and is not part of CI.

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[path = "region_resources_tests.rs"]
mod region_resources_tests;

#[path = "workspace_tests.rs"]
mod workspace_tests;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use nxrt_cost_model::{
    Cost as PlacementCost, DeviceKey, DeviceProfile, EpHardwareProfile, KernelStructure,
    MemoryBandwidth, PlacementCostModel, TransferProfile,
};
use nxrt_ir::ModelFunctionKey;
use prost::Message;

use nxrt_ep_api::executor_artifacts::{
    ExecutorArtifactGeneration, ExecutorArtifactProviderId, ExecutorInstanceId, ExecutorKernelScope,
};
use nxrt_ep_api::{
    Cost, DeviceBuffer, DeviceId, DeviceType, EpConfig, EpId, ExecutionProvider, Fence, Kernel,
    KernelMatch, KernelSizedOutputPolicy, Result as EpResult, TensorMut, TensorView,
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, ModelFunction, Node, NodeId, Shape, TensorData, TensorLayout,
    WeightRef, static_shape,
};
use nxrt_loader::WeightStore;
use nxrt_loader::proto::onnx;

use super::*;

#[derive(Default)]
struct RegionAudit {
    compiled: Mutex<Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)>>,
    drained: Mutex<Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)>>,
    allocations: AtomicUsize,
}

type ProbeLog = Arc<Mutex<Vec<(DeviceId, NodeId)>>>;
type ModelPathLog = Arc<Mutex<Vec<Option<PathBuf>>>>;

/// A host-backed "accelerator" provider: it executes on the CPU but advertises a
/// distinct, host-accessible logical device and only supports a fixed op set, so
/// a graph must be split across it and the CPU EP.
struct AcceleratorEp {
    inner: CpuExecutionProvider,
    audit: Option<Arc<RegionAudit>>,
    frees: AtomicUsize,
    syncs: AtomicUsize,
    uploads: AtomicUsize,
    allowed: Vec<&'static str>,
    must_not_probe: Vec<&'static str>,
    probes: Option<ProbeLog>,
    host_model_paths: Option<ModelPathLog>,
    host_source_addresses: Option<Mutex<Vec<usize>>>,
    handles_ep_context: bool,
    host_buffer_fallback: Option<Arc<dyn ExecutionProvider>>,
    automatic_host_fallback: Option<Arc<dyn ExecutionProvider>>,
    automatic_self_fallback: Option<Weak<Self>>,
    host_root_probes: Option<Arc<AtomicUsize>>,
    host_root_rewrite_limits: Mutex<Vec<(bool, bool)>>,
    host_root_output_arities: Mutex<Vec<Vec<usize>>>,
    host_root_failure: Option<&'static str>,
    host_root_drop_resources: bool,
    host_root_input_graph: Option<Arc<Graph>>,
    reject_initializer_defaults: bool,
    host_compiler_forks: Option<Arc<AtomicUsize>>,
    host_compiler_fork_failure: Option<&'static str>,
    host_lowered_work: Option<Arc<[KernelStructure]>>,
    host_required_work: Option<Arc<[KernelStructure]>>,
    host_work_queries: AtomicUsize,
    host_work_failure: Option<&'static str>,
    host_work_failure_for: Option<Vec<NodeId>>,
    hardware_profile: Option<EpHardwareProfile>,
    host_offers: Option<Vec<SourceRegionClaim>>,
    host_retained_offers: Option<Vec<SourceRegionClaim>>,
    exclusive_host: bool,
    compiled_host_claims: Mutex<Vec<SourceRegionClaim>>,
    compiled_host_folding_only: Mutex<Vec<bool>>,
    compiled_host_required_only: Mutex<Vec<bool>>,
    return_host_artifact: bool,
    graph_claims: Vec<&'static str>,
    claim_only: Vec<&'static str>,
    device_sized: Vec<&'static str>,
    unavailable_kernel: bool,
    missing_leaf_handler: bool,
    device: DeviceId,
    reported_device_type: Option<DeviceType>,
    resident_plugin: Option<crate::PluginExecutionProvider>,
    legacy_default_domain: Option<&'static str>,
    legacy_optimizer_decline: Option<&'static str>,
    host_rollback_failure: bool,
}

impl AcceleratorEp {
    fn new(allowed: Vec<&'static str>) -> Self {
        let mut inner = CpuExecutionProvider::new().unwrap();
        inner.initialize(&EpConfig::default()).unwrap();
        Self {
            inner,
            audit: None,
            frees: AtomicUsize::new(0),
            syncs: AtomicUsize::new(0),
            uploads: AtomicUsize::new(0),
            allowed,
            must_not_probe: Vec::new(),
            probes: None,
            host_model_paths: None,
            host_source_addresses: None,
            handles_ep_context: false,
            host_buffer_fallback: None,
            automatic_host_fallback: None,
            automatic_self_fallback: None,
            host_root_probes: None,
            host_root_rewrite_limits: Mutex::default(),
            host_root_output_arities: Mutex::default(),
            host_root_failure: None,
            host_root_drop_resources: false,
            host_root_input_graph: None,
            reject_initializer_defaults: false,
            host_compiler_forks: None,
            host_compiler_fork_failure: None,
            host_lowered_work: None,
            host_required_work: None,
            host_work_queries: AtomicUsize::new(0),
            host_work_failure: None,
            host_work_failure_for: None,
            hardware_profile: None,
            host_offers: None,
            host_retained_offers: None,
            exclusive_host: false,
            compiled_host_claims: Mutex::default(),
            compiled_host_folding_only: Mutex::default(),
            compiled_host_required_only: Mutex::default(),
            return_host_artifact: false,
            graph_claims: Vec::new(),
            claim_only: Vec::new(),
            device_sized: Vec::new(),
            unavailable_kernel: false,
            missing_leaf_handler: false,
            // Mlx is host-accessible, so the CPU execution path stays valid while
            // the device id differs from CPU:0 for transfer planning.
            device: DeviceId::new(DeviceType::Mlx, 0),
            reported_device_type: None,
            resident_plugin: None,
            legacy_default_domain: None,
            legacy_optimizer_decline: None,
            host_rollback_failure: false,
        }
    }

    fn claim_only(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.claim_only = allowed;
        ep
    }

    fn device_sized(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.device_sized = allowed;
        ep
    }
}

impl ExecutionProvider for AcceleratorEp {
    fn claim_graph(&self, graph: &Graph) -> EpResult<Vec<NodeId>> {
        Ok(graph
            .nodes()
            .iter()
            .filter(|(_, node)| self.graph_claims.contains(&node.op_type.as_str()))
            .map(|(id, _)| id)
            .collect())
    }

    fn fork_with_host_region_compiler(
        &self,
        compiler: Arc<dyn nxrt_ep_api::GraphKernelCompiler>,
    ) -> EpResult<Option<Arc<dyn ExecutionProvider>>> {
        let Some(forks) = &self.host_compiler_forks else {
            return Ok(None);
        };
        forks.fetch_add(1, Ordering::Relaxed);
        if let Some(message) = self.host_compiler_fork_failure {
            return Err(nxrt_ep_api::EpError::KernelFailed(message.into()));
        }
        self.inner.fork_with_host_region_compiler(compiler)
    }

    fn resource_domain(&self) -> Option<&nxrt_ep_api::resources::ResourceDomain> {
        self.inner.resource_domain()
    }

    fn try_compile_host_root(
        &self,
        graph: &Graph,
        compiler: &dyn nxrt_ep_api::GraphKernelCompiler,
        context: &nxrt_ir::graph_rewrite::PassContext,
        execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
    ) -> nxrt_ep_api::HostRootBuildResult {
        let Some(probes) = &self.host_root_probes else {
            return Ok(None);
        };
        probes.fetch_add(1, Ordering::Relaxed);
        self.host_root_rewrite_limits
            .lock()
            .unwrap()
            .push((context.required_only(), context.folding_only()));
        self.host_root_output_arities.lock().unwrap().push(
            graph
                .nodes()
                .values()
                .map(|node| node.outputs().len())
                .collect(),
        );
        if !graph
            .nodes()
            .values()
            .all(|node| self.allowed.contains(&node.op_type.as_str()))
        {
            return Ok(None);
        }
        if let Some(reason) = self.host_root_failure {
            return Err(nxrt_ep_api::EpError::KernelFailed(reason.into()).into());
        }
        self.inner.try_compile_host_root(
            self.host_root_input_graph.as_deref().unwrap_or(graph),
            compiler,
            context,
            execution_resources.filter(|_| !self.host_root_drop_resources),
        )
    }

    fn host_region_compiler(&self) -> Option<&dyn nxrt_ep_api::HostRegionCompiler> {
        self.host_model_paths
            .as_ref()
            .map(|_| self as &dyn nxrt_ep_api::HostRegionCompiler)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.resident_plugin
            .as_ref()
            .map(|plugin| plugin as &dyn std::any::Any)
    }

    fn handles_ep_context_in_custom_passes(&self) -> bool {
        self.handles_ep_context
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        self.exclusive_host
    }

    fn claim_source_regions(
        &self,
        graph: &Graph,
        _: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
    ) -> EpResult<Vec<SourceRegionClaim>> {
        let Some(paths) = &self.host_model_paths else {
            return Ok(Vec::new());
        };
        if let Some(addresses) = &self.host_source_addresses {
            addresses
                .lock()
                .unwrap()
                .push(std::ptr::from_ref(graph).addr());
        }
        paths
            .lock()
            .unwrap()
            .push(model_path.map(Path::to_path_buf));
        if !retained.is_empty()
            && let Some(offers) = &self.host_retained_offers
        {
            return Ok(offers.clone());
        }
        if let Some(offers) = &self.host_offers {
            return Ok(offers.clone());
        }
        let cache = GraphViewCache::build(graph).unwrap();
        let view = nxrt_ir::GraphView::new(graph, &cache);
        Ok(OrtGraphView::new(&view)
            .partition_selected_nodes(|index| {
                self.allowed.contains(&view.node(index).op_type.as_str())
            })
            .into_iter()
            .map(|claim| SourceRegionClaim {
                lowered_work: self.host_lowered_work.clone(),
                ..claim.into()
            })
            .collect())
    }

    fn name(&self) -> &str {
        "accel_ep"
    }
    fn hardware_profile(&self) -> Option<EpHardwareProfile> {
        self.hardware_profile.clone()
    }
    fn device_type(&self) -> DeviceType {
        self.reported_device_type.unwrap_or(self.device.device_type)
    }
    fn device_id(&self) -> DeviceId {
        self.device
    }
    fn optimize_graph(
        &self,
        graph: &mut Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
        _: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
        _: nxrt_ep_api::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        if let Some(reason) = self.legacy_optimizer_decline
            && !graph.nodes().values().any(Node::has_runtime_artifact)
        {
            return Err(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
                provider: self.name().into(),
                reason: reason.into(),
            });
        }
        if let Some(domain) = self.legacy_default_domain {
            for mut node in graph.nodes_mut().filter(|node| node.domain() == domain) {
                node.set_domain("");
            }
        }
        Ok(())
    }
    fn supports_overridable_initializer_inputs(&self) -> bool {
        !self.reject_initializer_defaults && self.inner.supports_overridable_initializer_inputs()
    }
    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }
    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if let Some(probes) = &self.probes {
            probes.lock().unwrap().push((self.device, op.id()));
        }
        assert!(
            !self.must_not_probe.contains(&op.op_type.as_str()),
            "lower-priority provider was asked about already selected {}",
            op.op_type,
        );
        if self.claim_only.contains(&op.op_type.as_str())
            || self.device_sized.contains(&op.op_type.as_str())
        {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
            };
        }
        if self.host_compiler_forks.is_some()
            || (self.return_host_artifact && op.has_runtime_artifact())
            || self.allowed.contains(&op.op_type.as_str())
        {
            self.inner
                .supports_op(op, opset, shapes, input_dtypes, layouts)
        } else {
            KernelMatch::unsupported("accelerator does not support this op")
        }
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        assert!(self.audit.is_none(), "unscoped region kernel construction");
        if self.unavailable_kernel {
            return Err(nxrt_ep_api::EpError::NotInitialized);
        }
        if self.missing_leaf_handler {
            return Err(nxrt_ep_api::EpError::NoEpForOp {
                domain: op.domain().into(),
                op_type: op.op_type.clone(),
                opset,
            });
        }
        if self.device_sized.contains(&op.op_type.as_str()) {
            return Ok(Box::new(DeviceSizedKernel));
        }
        self.inner.get_kernel(op, shapes, opset)
    }
    fn executor_kernel_scope(&self, _: &Node) -> ExecutorKernelScope {
        if self.audit.is_some() {
            ExecutorKernelScope::Required
        } else {
            ExecutorKernelScope::Unscoped
        }
    }

    fn get_kernel_for_executor(
        &self,
        _: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        let Some(audit) = &self.audit else {
            return self.get_kernel(op, shapes, opset);
        };
        audit.compiled.lock().unwrap().push((executor, generation));
        if self.device_sized.contains(&op.op_type.as_str()) {
            return Ok(Box::new(DeviceSizedKernel));
        }
        self.inner.get_kernel(op, shapes, opset)
    }

    fn drain_executor_artifacts(
        &self,
        _: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> EpResult<()> {
        if self.host_rollback_failure {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "injected whole Host rollback failure".into(),
            ));
        }
        if let Some(audit) = &self.audit {
            audit.drained.lock().unwrap().push((executor, generation));
        }
        Ok(())
    }

    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        if let Some(audit) = &self.audit {
            audit.allocations.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        self.frees.fetch_add(1, Ordering::Relaxed);
        self.inner.deallocate(buffer)
    }
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> EpResult<()> {
        self.uploads.fetch_add(src.len(), Ordering::Relaxed);
        self.inner.copy_from_host(src, dst)
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> EpResult<()> {
        self.syncs.fetch_add(1, Ordering::Relaxed);
        self.inner.sync()
    }
}

impl nxrt_ep_api::HostRegionCompiler for AcceleratorEp {
    fn required_host_work(
        &self,
        _: &Graph,
        claim: &SourceRegionClaim,
    ) -> EpResult<Option<Arc<[KernelStructure]>>> {
        self.host_work_queries.fetch_add(1, Ordering::Relaxed);
        match self.host_work_failure {
            Some(message)
                if self
                    .host_work_failure_for
                    .as_ref()
                    .is_none_or(|members| *members == claim.node_ids) =>
            {
                Err(nxrt_ep_api::EpError::KernelFailed(message.into()))
            }
            _ => Ok(self.host_required_work.clone()),
        }
    }

    fn automatic_host_fallback(&self) -> Option<Arc<dyn ExecutionProvider>> {
        self.automatic_host_fallback.clone().or_else(|| {
            self.automatic_self_fallback
                .as_ref()
                .and_then(Weak::upgrade)
                .map(|provider| -> Arc<dyn ExecutionProvider> { provider })
        })
    }

    fn shares_host_buffers_with(&self, fallback: &Arc<dyn ExecutionProvider>) -> bool {
        self.host_buffer_fallback
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, fallback))
    }

    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        context: &nxrt_ir::graph_rewrite::PassContext,
        resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
    ) -> EpResult<Node> {
        if let Some(addresses) = &self.host_source_addresses {
            addresses
                .lock()
                .unwrap()
                .push(std::ptr::from_ref(graph).addr());
        }
        self.compiled_host_claims
            .lock()
            .unwrap()
            .push(claim.clone());
        self.compiled_host_folding_only
            .lock()
            .unwrap()
            .push(context.folding_only());
        self.compiled_host_required_only
            .lock()
            .unwrap()
            .push(context.required_only());
        self.host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .push(context.model_path().map(Path::to_path_buf));
        if let Some(compiler) = self.inner.host_region_compiler() {
            return compiler.compile_selected_host_region(graph, claim, context, resources);
        }
        if let [member] = claim.node_ids.as_slice()
            && (self.return_host_artifact
                || self
                    .device_sized
                    .contains(&graph.node(*member).op_type.as_str()))
        {
            let mut node = graph.node(*member).clone();
            node.set_runtime_artifact(Arc::new(()));
            return Ok(node);
        }
        Err(nxrt_ep_api::EpError::KernelFailed(
            "recorded model source path".into(),
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyFault {
    Submission,
    SecondSubmission,
    Consumer,
    Wait,
    Unwind,
    Completion,
}

struct AsyncAcceleratorEp {
    inner: AcceleratorEp,
    pending: Mutex<Vec<(Vec<u8>, usize)>>,
    fault: Mutex<Option<CopyFault>>,
    waits: Arc<AtomicUsize>,
    drains: AtomicUsize,
}

struct DeviceSizedKernel;

impl Kernel for DeviceSizedKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> EpResult<()> {
        unreachable!("heterogeneous build must reject this kernel before execution")
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn kernel_sized_output_policy(&self) -> KernelSizedOutputPolicy {
        KernelSizedOutputPolicy::DeviceWorkspace
    }
}

impl AsyncAcceleratorEp {
    fn new(allowed: Vec<&'static str>, waits: Arc<AtomicUsize>) -> Self {
        Self {
            inner: AcceleratorEp::new(allowed),
            pending: Mutex::default(),
            fault: Mutex::default(),
            drains: AtomicUsize::new(0),
            waits,
        }
    }
}

impl ExecutionProvider for AsyncAcceleratorEp {
    fn name(&self) -> &str {
        "async_accel_ep"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn device_id(&self) -> DeviceId {
        self.inner.device_id()
    }

    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }

    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        self.inner.get_kernel(op, shapes, opset)
    }

    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        let mut buffer = self.inner.allocate(size, alignment)?;
        self.inner.copy_from_host(&vec![0; size], &mut buffer)?;
        Ok(buffer)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        if !buffer.is_borrowed() {
            let address = buffer.as_ptr() as usize;
            self.pending
                .lock()
                .unwrap()
                .retain(|(_, dst)| *dst != address);
        }
        self.inner.deallocate(buffer)
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        // SAFETY: the CPU-backed producer initialized the logical range.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size) }.to_vec();
        let mut pending = self.pending.lock().unwrap();
        pending.push((bytes, dst.as_mut_ptr() as usize));
        let fault = *self.fault.lock().unwrap();
        if fault == Some(CopyFault::Submission)
            || (fault == Some(CopyFault::SecondSubmission) && pending.len() == 2)
        {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "injected event recording failure".into(),
            ));
        }
        Ok(Fence::new(1))
    }

    fn wait_fence(&self, fence: &Fence) -> EpResult<()> {
        if fence.is_signalled() {
            return Ok(());
        }
        self.waits.fetch_add(1, Ordering::SeqCst);
        // A stream wait does not make the data visible to the Host.
        let fault = *self.fault.lock().unwrap();
        match fault {
            Some(CopyFault::Wait) => Err(nxrt_ep_api::EpError::KernelFailed(
                "injected wait failure".into(),
            )),
            Some(CopyFault::Unwind) => panic!("injected wait unwind"),
            _ => Ok(()),
        }
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> EpResult<()> {
        self.inner.copy_to_host(src, dst)
    }

    fn sync(&self) -> EpResult<()> {
        let mut pending = self.pending.lock().unwrap();
        let fault = *self.fault.lock().unwrap();
        if pending.is_empty() && fault == Some(CopyFault::Consumer) {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "injected consumer completion failure".into(),
            ));
        }
        if !pending.is_empty() {
            self.drains.fetch_add(1, Ordering::Relaxed);
            if fault.is_some() && fault != Some(CopyFault::Consumer) {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "injected incomplete transfer".into(),
                ));
            }
        }
        for (bytes, destination) in pending.drain(..) {
            // SAFETY: destinations remain owned until sync. Deallocation
            // removes a pending write before it can reach freed storage.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination as *mut u8, bytes.len());
            }
        }
        self.inner.sync()
    }
}

fn cpu_slot(ep: u32) -> ProviderPlacement {
    let mut inner = CpuExecutionProvider::new().unwrap();
    inner.initialize(&EpConfig::default()).unwrap();
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(inner),
    }
}

fn accel_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::new(allowed)),
    }
}

fn async_accel_slot(
    ep: u32,
    allowed: Vec<&'static str>,
    waits: Arc<AtomicUsize>,
) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AsyncAcceleratorEp::new(allowed, waits)),
    }
}

fn claim_only_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::claim_only(allowed)),
    }
}

fn device_sized_slot(ep: u32) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::device_sized(vec!["RuntimeSized"])),
    }
}

fn weights() -> Arc<WeightStore> {
    Arc::new(WeightStore::new())
}

/// Build a unary op chain `x -> op0 -> op1 -> ... -> out`.
fn build_chain(ops: &[&str]) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let mut current = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(current);
    for (i, op) in ops.iter().enumerate() {
        let out = graph.create_named_value(format!("t{i}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(0), *op, vec![Some(current)], vec![out]));
        current = out;
    }
    graph.add_output(current);
    graph
}

fn unique_chain_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let relu = graph.create_named_value("relu", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]));
    let unique = graph.create_named_value("unique", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unique",
        vec![Some(relu)],
        vec![unique],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(unique)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

/// Reference execution: the whole graph on a single CPU EP.
fn reference(graph: &Graph, inputs: &[(&str, &Tensor)]) -> Vec<Tensor> {
    let ep = cpu_slot(0).provider;
    let mut exec = crate::session_build::build(
        graph.clone(),
        weights(),
        ep,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    exec.run(inputs).unwrap()
}

fn assert_byte_identical(a: &[Tensor], b: &[Tensor]) {
    assert_eq!(a.len(), b.len(), "output arity differs");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.as_bytes(),
            y.as_bytes(),
            "output {i} is not byte-identical (f32 bits differ)"
        );
    }
}

fn inline_f32(dims: &[usize], data: &[f32]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

fn inline_i64(dims: &[usize], data: &[i64]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Int64,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

fn add_relu_body(name: &str, inner_call: Option<&str>) -> ModelFunction {
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let x = body.create_named_value("X", DataType::Float32, static_shape([4]));
    let b = body.create_named_value("B", DataType::Float32, static_shape([4]));
    body.add_input(x);
    body.add_input(b);
    let y = body.create_named_value("Y", DataType::Float32, static_shape([4]));
    match inner_call {
        Some(inner) => {
            let mut call = Node::new(NodeId(0), inner, vec![Some(x), Some(b)], vec![y]);
            call.set_domain("custom.domain");
            body.insert_node(call);
        }
        None => {
            let sum = body.create_named_value("sum", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(b)],
                vec![sum],
            ));
            body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
        }
    }
    body.add_output(y);
    ModelFunction {
        declaration: onnx::FunctionProto {
            domain: "custom.domain".to_string(),
            name: name.to_string(),
            input: vec!["X".to_string(), "B".to_string()],
            output: vec!["Y".to_string()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            ..Default::default()
        },
        body,
    }
}

fn kept_fused_add_relu_graph(nested: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("custom.domain", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let op = if nested {
        "OuterFusedAddRelu"
    } else {
        "FusedAddRelu"
    };
    let mut fused = Node::new(NodeId(0), op, vec![Some(x), Some(b)], vec![y]);
    fused.set_domain("custom.domain");
    graph.insert_node(fused);
    graph.add_output(y);
    if nested {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "OuterFusedAddRelu", ""),
            add_relu_body("OuterFusedAddRelu", Some("InnerFusedAddRelu")),
        );
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "InnerFusedAddRelu", ""),
            add_relu_body("InnerFusedAddRelu", None),
        );
    } else {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "FusedAddRelu", ""),
            add_relu_body("FusedAddRelu", None),
        );
    }
    graph
}

fn primitive_add_relu_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(b)],
        vec![sum],
    ));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
    graph.add_output(y);
    graph
}

fn linked_compile_only_cpu(
    weights: &Arc<WeightStore>,
    limits: OnnxLoadLimits,
) -> Arc<CpuExecutionProvider> {
    Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    )
}

#[test]
fn dormant_function_catalog_does_not_trigger_leaf_legalization() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.set_opset_import("custom.domain", 1);
    graph.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    let probes = ProbeLog::default();
    provider.probes = Some(probes.clone());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(provider),
    }];
    let limits = OnnxLoadLimits::default();
    let (source, changed) =
        nxrt_executor::legalize_for_placement(&graph, &providers, &limits, executor_owns_node)
            .unwrap();
    assert!(!changed);
    assert_eq!(source.model_functions.len(), 2);
    assert!(probes.lock().unwrap().is_empty());

    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(graph.num_nodes()).unwrap(),
        ..limits
    };
    assert!(matches!(
        nxrt_executor::legalize_for_placement(&graph, &providers, &limited, executor_owns_node),
        Err(nxrt_executor::PreparationError::Load(
            nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            }
        ))
    ));
}

#[test]
fn dormant_function_catalog_keeps_compile_only_regions_eligible() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.set_opset_import("custom.domain", 1);
    graph.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .placement_control(PlacementControl::new())
        .build()
        .expect("declarations alone must not force compile-only providers onto a leaf path");
    let plan = session.heterogeneous_plan().unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("expected one closed CPU region");
    };
    assert_eq!(region.ep, EpId(0));
    assert!(plan.is_compiled_host_cover());
    assert_eq!(session.graph().model_functions.len(), 2);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn region_legalization_counts_inherited_calls_in_nested_graphs() {
    let wrap = |then_branch, public_inputs| {
        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        if public_inputs {
            graph.set_inputs(vec![x, condition]);
        }
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        graph.set_outputs(vec![y]);
        let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
        let mut else_branch = build_chain(&["Identity"]);
        else_branch.set_inputs(Vec::new());
        graph.set_subgraph(node, "then_branch", then_branch);
        graph.set_subgraph(node, "else_branch", else_branch);
        (graph, node)
    };
    let mut grandchild = kept_fused_add_relu_graph(true);
    grandchild.set_inputs(Vec::new());
    let catalog = std::mem::take(&mut grandchild.model_functions);
    let (mut child, inner) = wrap(grandchild, false);
    child.model_functions = catalog;
    let (graph, outer) = wrap(child, true);
    let providers = [cpu_slot(0)];
    let (source, changed) = nxrt_executor::legalize_for_placement(
        &graph,
        &providers,
        &OnnxLoadLimits::default(),
        executor_owns_node,
    )
    .unwrap();
    assert!(changed);
    assert!(source.model_functions.is_empty());
    let child = &source.subgraphs()[&(outer, "then_branch".into())];
    let grandchild = &child.subgraphs()[&(inner, "then_branch".into())];
    assert_eq!(grandchild.model_functions.len(), 2);
    assert_eq!(op_count(grandchild, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(grandchild, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(grandchild, "Add"), 1);
    assert_eq!(op_count(grandchild, "Relu"), 1);
}

#[test]
fn live_function_legalization_only_probes_function_calls() {
    let mut graph = kept_fused_add_relu_graph(true);
    let result = graph.outputs()[0];
    let absolute = graph.create_named_value("absolute", DataType::Float32, static_shape([4]));
    graph.set_outputs(vec![absolute]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(result)],
        vec![absolute],
    ));
    let probes = ProbeLog::default();
    let mut provider = AcceleratorEp::new(vec![]);
    provider.must_not_probe = vec!["Add", "Relu", "Abs"];
    provider.probes = Some(probes.clone());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(provider),
    }];

    let (source, changed) = nxrt_executor::legalize_for_placement(
        &graph,
        &providers,
        &OnnxLoadLimits::default(),
        executor_owns_node,
    )
    .expect("leaf admission of neighboring operators belongs to placement");
    assert!(changed);
    assert_eq!(probes.lock().unwrap().len(), 2);
    assert_eq!(op_count(&source, "Add"), 1);
    assert_eq!(op_count(&source, "Relu"), 1);
    assert_eq!(op_count(&source, "Abs"), 1);
    assert!(!nxrt_executor::contains_model_function_calls(&source));
}

#[test]
fn selected_device_rejects_symbolic_strings_introduced_by_function_expansion() {
    let name = "StringRoundTrip";
    let domain = "fixture.functions";
    let mut body = Graph::new();
    body.set_opset_import("", 29);
    body.set_opset_import("ai.onnx.ml", 1);
    let body_shape = vec![nxrt_ir::Dim::Symbolic(body.intern_symbol("count"))];
    let x = body.create_named_value("X", DataType::Int64, body_shape.clone());
    let text = body.create_named_value("text", DataType::String, body_shape.clone());
    let y = body.create_named_value("Y", DataType::Int64, body_shape);
    body.set_inputs(vec![x]);
    body.set_outputs(vec![y]);
    for (input, output) in [(x, text), (text, y)] {
        let mut mapper = Node::new(NodeId(0), "CategoryMapper", vec![Some(input)], vec![output]);
        mapper.set_domain("ai.onnx.ml");
        mapper
            .attributes
            .insert("cats_int64s".into(), Attribute::Ints(vec![-1, 2]));
        mapper.attributes.insert(
            "cats_strings".into(),
            Attribute::Strings(vec![b"negative".to_vec(), b"positive".to_vec()]),
        );
        body.insert_node(mapper);
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 1);
    graph.set_opset_import(domain, 1);
    let shape = vec![nxrt_ir::Dim::Symbolic(graph.intern_symbol("count"))];
    let input = graph.create_named_value("x", DataType::Int64, shape.clone());
    let output = graph.create_named_value("y", DataType::Int64, shape);
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![output]);
    let mut call = Node::new(NodeId(0), name, vec![Some(input)], vec![output]);
    call.set_domain(domain);
    graph.insert_node(call);
    graph.model_functions.insert(
        ModelFunctionKey::new(domain, name, ""),
        ModelFunction {
            declaration: onnx::FunctionProto {
                name: name.into(),
                domain: domain.into(),
                input: vec!["X".into()],
                output: vec!["Y".into()],
                opset_import: vec![
                    onnx::OperatorSetIdProto {
                        domain: String::new(),
                        version: 29,
                    },
                    onnx::OperatorSetIdProto {
                        domain: "ai.onnx.ml".into(),
                        version: 1,
                    },
                ],
                ..Default::default()
            },
            body,
        },
    );
    let weights = weights();
    let mut host = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(cpu_slot(0).provider)
        .build()
        .unwrap();
    let x = Tensor::from_i64(&[2], &[-1, 2]).unwrap();
    assert_eq!(host.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [-1, 2]);

    let mut then_branch = graph.clone();
    then_branch.set_inputs(Vec::new());
    let mut conditional = Graph::new();
    for (domain, opset) in graph.opset_imports() {
        conditional.set_opset_import(domain.clone(), *opset);
    }
    conditional.model_functions = std::mem::take(&mut then_branch.model_functions);
    let shape = vec![nxrt_ir::Dim::Symbolic(conditional.intern_symbol("count"))];
    let x = conditional.create_named_value("x", DataType::Int64, shape.clone());
    let y = conditional.create_named_value("y", DataType::Int64, shape);
    let condition = conditional.create_named_value("condition", DataType::Bool, static_shape([]));
    conditional.set_inputs(vec![x, condition]);
    conditional.set_outputs(vec![y]);
    let owner = conditional.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    let mut else_branch = Graph::new();
    else_branch.set_opset_import("", 29);
    let shape = vec![nxrt_ir::Dim::Symbolic(else_branch.intern_symbol("count"))];
    let x = else_branch.create_named_value("x", DataType::Int64, shape.clone());
    let y = else_branch.create_named_value("y", DataType::Int64, shape);
    else_branch.set_outputs(vec![y]);
    else_branch.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
    conditional.set_subgraph(owner, "then_branch", then_branch);
    conditional.set_subgraph(owner, "else_branch", else_branch);

    for source in [graph, conditional] {
        let mut device = AcceleratorEp::new(vec!["CategoryMapper", "Identity"]);
        device.device = DeviceId::new(DeviceType::Custom(42), 0);
        let error = crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_provider(Arc::new(device))
            .build()
            .err()
            .expect("symbolic managed strings cannot run on the selected Device");
        assert!(
            matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                if op_type == "CategoryMapper" && reason.contains("managed tensor(string)")),
            "{error}"
        );
    }
}

#[test]
fn closed_host_regions_expand_portable_functions_privately() {
    let graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = || {
        [(0, 1.0e6), (1, 2.0e6)]
            .into_iter()
            .map(|(ep, rate)| {
                let mut profile = DeviceProfile::new("synthetic host profile");
                profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, rate)]);
                profile.compute_throughput.set(DataType::Float32, rate);
                EpCandidate::new(
                    EpId(ep),
                    linked_compile_only_cpu(&weights, limits),
                    EpHardwareProfile::from_device_profile(profile)
                        .with_dispatch_overhead(Duration::ZERO),
                )
            })
            .collect()
    };
    let offers =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates(), &limits).unwrap();
    assert_eq!(offers.offers().len(), 2);
    for offer in offers.offers() {
        assert_eq!(offer.claim().node_ids, [call]);
        assert_eq!(offer.claim().output_values, graph.outputs());
        let [add, relu] = offer
            .claim()
            .lowered_work
            .as_deref()
            .expect("price the two lowered kernels, not the source call")
        else {
            panic!("expected exactly Add and Relu work");
        };
        assert_eq!((add.bytes_moved, relu.bytes_moved), (48, 32));
        assert_eq!((add.flops, relu.flops), (Some(4), Some(4)));
        assert_eq!((add.launch_count, relu.launch_count), (0, 0));
    }
    let selected = offers
        .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
            Ok(true)
        })
        .unwrap();
    assert_eq!(selected.plan().partitions[0].ep, EpId(1));
    let mut session = selected.into_session().unwrap();
    assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 1);
    assert_eq!(session.graph().opset_import(""), Some(17));
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., 1., 5., 80.]
    );

    let mut random = kept_fused_add_relu_graph(false);
    let function = random.model_functions.values_mut().next().unwrap();
    let relu = function.body.topological_order().unwrap()[1];
    function
        .body
        .node_mut(relu)
        .set_op_type("RandomUniformLike");
    let offers =
        HostRegionOffers::query(&random, weights.clone(), None, candidates(), &limits).unwrap();
    assert!(
        offers.offers().is_empty(),
        "function expansion must not hide stateful random work in a stateless region"
    );
}

#[test]
fn compile_only_host_placement_accepts_a_closed_offer_for_a_live_function() {
    let graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut profile = DeviceProfile::new("synthetic host profile");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.compute_throughput.set(DataType::Float32, 1.0e6);
    profile.launch_overhead = Some(Duration::ZERO);
    let mut cost_model = PlacementCostModel::new();
    cost_model.set_hardware_profile(
        DeviceKey::cpu(),
        EpHardwareProfile::from_device_profile(profile)
            .with_dispatch_overhead(Duration::from_micros(3)),
    );
    for (model, expected) in [
        (None, None),
        (Some(cost_model), Some(Duration::from_micros(83))),
    ] {
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                    .then(linked_compile_only_cpu(&weights, limits)),
            )
            .option("optimization", "none")
            .placement_control(PlacementControl::new());
        if let Some(model) = model {
            builder = builder.placement_cost_model(model);
        }
        let mut session = builder
            .build()
            .expect("compile-only Host placement must try the original function's closed offer");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("expected a closed Host cover of the original call");
        };
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.nodes, [call]);
        assert!(plan.is_compiled_host_cover());
        assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 1);
        let report = session.placement_plan().unwrap();
        assert_eq!(report.total_estimated_time, expected);
        assert!(!report.selected_by_region_cost);
        let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 1., 5., 80.]
        );
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .placement_control(PlacementControl::new().pin_region(
            crate::RegionSelector::TopologicalSlice { start: 1, end: 2 },
            EpId(1),
        ))
        .build();
    assert!(
        matches!(result, Err(SessionError::UnsupportedOp { .. })),
        "a pin that only matches after expansion must not be silently ignored"
    );
}

#[test]
fn live_function_host_placement_checks_the_cumulative_session_expansion_budget() {
    let graph = kept_fused_add_relu_graph(false);
    let weights = weights();
    let compiler_limits = OnnxLoadLimits::default();
    let build = |source, providers, max_nodes| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(providers)
            .load_limits(OnnxLoadLimits {
                expanded_nodes: std::num::NonZeroUsize::new(max_nodes).unwrap(),
                ..compiler_limits
            })
            .placement_control(PlacementControl::new())
            .build()
    };
    let single =
        || crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, compiler_limits));
    assert!(matches!(
        build(graph.clone(), single(), 8),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert!(build(graph.clone(), single(), 17).is_ok());

    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let mut multi = graph;
    let first = multi.nodes().keys().next().unwrap();
    let input = multi.outputs()[0];
    let bias = multi.node(first).inputs()[1];
    let output = multi.create_named_value("second", DataType::Float32, static_shape([4]));
    let mut call = Node::new(NodeId(0), "Second", vec![Some(input), bias], vec![output]);
    call.set_domain("custom.domain");
    let second = multi.insert_node(call);
    multi.set_outputs(vec![output]);
    multi.model_functions.insert(
        ModelFunctionKey::new("custom.domain", "Second", ""),
        add_relu_body("Second", None),
    );
    let provider = |op| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        compiler_limits,
                    ),
                    op,
                    requires_retained: false,
                    compiled: Arc::new(Default::default()),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order =
        || crate::ExecutionProviderOrder::new(provider("FusedAddRelu")).then(provider("Second"));
    assert!(matches!(
        build(multi.clone(), order(), 17),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 17,
            ..
        }))
    ));
    let mut session = build(multi, order(), 30).unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    let [prefix, tail] = plan.partitions.as_slice() else {
        panic!("expected two disjoint compile-only Host offers");
    };
    assert_eq!(
        (prefix.ep, prefix.nodes.as_slice()),
        (EpId(0), &[first][..])
    );
    assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[second][..]));
    let x = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 15., 60.]
    );
}

#[test]
fn closed_host_work_does_not_price_a_live_function_as_a_standard_kernel() {
    let mut graph = build_chain(&["Relu"]);
    let call = graph.nodes().keys().next().unwrap();
    graph.node_mut(call).set_overload("local");
    let body = build_chain(&["Neg"]);
    graph.model_functions.insert(
        ModelFunctionKey::new("", "Relu", "local"),
        ModelFunction {
            declaration: onnx::FunctionProto {
                name: "Relu".into(),
                overload: "local".into(),
                input: vec![body.value(body.inputs()[0]).name.clone().unwrap()],
                output: vec![body.value(body.outputs()[0]).name.clone().unwrap()],
                opset_import: vec![onnx::OperatorSetIdProto {
                    domain: String::new(),
                    version: 17,
                }],
                ..Default::default()
            },
            body,
        },
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let query = |source: &Graph| {
        HostRegionOffers::query(
            source,
            weights.clone(),
            None,
            vec![EpCandidate::from_provider(
                EpId(0),
                linked_compile_only_cpu(&weights, limits),
            )],
            &limits,
        )
        .unwrap()
    };
    let offers = query(&graph);
    let [offer] = offers.offers() else {
        panic!("expected a closed offer containing the retained call");
    };
    assert_eq!(offer.claim().node_ids, [call]);
    assert!(offer.claim().lowered_work.is_none());

    graph.node_mut(call).set_overload("");
    let offers = query(&graph);
    let [offer] = offers.offers() else {
        panic!("expected a closed offer containing the standard Relu");
    };
    let [relu] = offer.claim().lowered_work.as_deref().unwrap() else {
        panic!("an unused overload must not obscure the live Relu's work");
    };
    assert_eq!(relu.bytes_moved, 32);
}

#[test]
fn closed_host_regions_reject_malformed_calls_and_decline_graph_bodies() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let query = |graph: &Graph| {
        HostRegionOffers::query(
            graph,
            weights.clone(),
            None,
            vec![EpCandidate::from_provider(
                EpId(0),
                linked_compile_only_cpu(&weights, limits),
            )],
            &limits,
        )
    };
    for kind in ["input", "output"] {
        let mut graph = kept_fused_add_relu_graph(false);
        let call = graph.nodes().keys().next().unwrap();
        let extra = graph.create_named_value("extra", DataType::Float32, static_shape([4]));
        if kind == "input" {
            graph.add_input(extra);
            graph.push_input(call, Some(extra));
        } else {
            graph.add_output(extra);
            graph.push_output(call, Some(extra));
        }
        let error = query(&graph)
            .err()
            .expect("excess actuals must not produce an offer");
        assert!(
            error
                .to_string()
                .contains(&format!("remove the extra {kind}(s)")),
            "{error}"
        );
    }

    let mut nested = kept_fused_add_relu_graph(false);
    let body = &mut nested.model_functions.values_mut().next().unwrap().body;
    let [add, relu] = body.topological_order().unwrap().try_into().unwrap();
    let captured = body.node(add).outputs()[0].unwrap();
    let captured_name = body.value(captured).name.clone().unwrap();
    let bias_name = body.value(body.inputs()[1]).name.clone().unwrap();
    let result = body.outputs()[0];
    body.remove_node(relu);
    let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
    body.set_initializer(
        condition,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Bool,
            vec![],
            vec![1],
        ))),
    );
    let owner = body.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![result],
    ));
    for attribute in ["then_branch", "else_branch"] {
        let mut branch = Graph::new();
        branch.set_opset_import("", 17);
        branch.set_opset_import("custom.domain", 1);
        let x =
            branch.create_named_value(captured_name.clone(), DataType::Float32, static_shape([4]));
        let y = branch.create_named_value("branch_result", DataType::Float32, static_shape([4]));
        branch.set_outputs(vec![y]);
        let mut node = if attribute == "then_branch" {
            let bias =
                branch.create_named_value(bias_name.clone(), DataType::Float32, static_shape([4]));
            Node::new(
                NodeId(0),
                "FusedAddRelu",
                vec![Some(x), Some(bias), Some(x)],
                vec![y],
            )
        } else {
            Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y])
        };
        if attribute == "then_branch" {
            node.set_domain("custom.domain");
        }
        branch.insert_node(node);
        body.set_subgraph(owner, attribute, branch);
    }
    let offers = query(&nested).expect("decline before trying the unsupported graph body");
    assert!(offers.offers().is_empty());

    use onnx::attribute_proto::AttributeType;
    for default_kind in [AttributeType::Graph, AttributeType::Undefined] {
        let mut graph = kept_fused_add_relu_graph(false);
        let function = graph.model_functions.values_mut().next().unwrap();
        let relu = function.body.topological_order().unwrap()[1];
        function.body.node_mut(relu).attributes_mut().insert(
            "body".into(),
            Attribute::Ref {
                name: "body".into(),
                kind: AttributeType::Undefined,
            },
        );
        function
            .declaration
            .attribute_proto
            .push(onnx::AttributeProto {
                name: "body".into(),
                r#type: default_kind as i32,
                g: Some(onnx::GraphProto {
                    node: vec![onnx::NodeProto {
                        op_type: "FusedAddRelu".into(),
                        domain: "custom.domain".into(),
                        input: vec!["X".into(), "B".into(), "X".into()],
                        output: vec!["branch_result".into()],
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            });
        let offers = query(&graph).expect("decline before binding a graph-valued default");
        assert!(offers.offers().is_empty());
    }
}

#[test]
fn linked_compile_only_cpu_executes_a_privately_upgraded_source_region() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: cpu.clone(),
    }];
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 4]));
    let abs = graph.create_named_value("abs", DataType::Float32, static_shape([1, 4]));
    let offset = graph.create_named_value("offset", DataType::Float32, static_shape([4]));
    let result = graph.create_named_value("result", DataType::Float32, static_shape([1, 4]));
    graph.add_input(input);
    graph.add_output(result);
    graph.set_initializer(offset, inline_f32(&[4], &[1., 2., 3., 4.]));
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(input)], vec![expanded]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    let first = graph.insert_node(expand);
    let second = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(expanded)], vec![abs]));
    let third = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(abs), Some(offset)],
        vec![result],
    ));
    assert!(
        cpu.get_kernel(graph.node(second), &[vec![1, 4]], 11)
            .is_err()
    );
    assert!(
        !cpu.supports_op(
            graph.node(second),
            11,
            &[static_shape([1, 4])],
            &[DataType::Float32],
            &[]
        )
        .is_supported()
    );
    assert!(cpu.fork_for_native_execution().is_err());
    assert!(cpu.registry().is_none());

    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("linked compile-only CPU must offer the whole numeric region");
    };
    assert!(matches!(
        region.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(region.nodes, [first, second, third]);
    assert_eq!(region.inputs, [input, offset]);
    assert!(plan.transfers.is_empty());

    let mut session = crate::InferenceSession::from_graph_with_provider(
        graph.clone(),
        weights.clone(),
        Path::new("."),
        cpu.clone(),
        None,
    )
    .unwrap();
    assert!(session.heterogeneous_placement_report().is_none());
    assert_eq!(session.graph().nodes().len(), 1);
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .all(Node::has_runtime_artifact)
    );
    let encoded = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(session.graph()));
    assert!(matches!(encoded, Err(error) if error.to_string().contains("runtime-only artifact")));
    assert!(nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&graph)).is_ok());

    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for (input, expected) in [
        ([-1., 2., -3., 4.], [2., 4., 6., 8.]),
        ([5., -4., 3., -2.], [6., 6., 6., 6.]),
    ] {
        let x = Tensor::from_f32(&[4], &input).unwrap();
        let feeds = [("input", &x)];
        let actual = executor.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [1, 4]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&actual, &reference(&graph, &feeds));
        let loan = crate::HostTensorRef::new(DataType::Float32, &x.shape, x.as_bytes()).unwrap();
        let selected = session.run_scoped_host_inputs(&[("input", loan)]).unwrap();
        assert_byte_identical(&selected, &actual);
    }
    assert_eq!(graph.effective_opset(graph.node(first)), Some(11));
    assert_eq!(
        graph.node(first).input_values().collect::<Vec<_>>(),
        [input]
    );
    assert!(graph.node(first).attr("axes").is_some());

    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let claim = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None)
        .unwrap()
        .pop()
        .unwrap();
    let artifact = cpu
        .host_region_compiler()
        .unwrap()
        .compile_selected_host_region(
            &graph,
            &claim,
            &crate::PreparationOptions::DISABLED.pass_context(&weights, false),
            None,
        )
        .unwrap();
    assert!(cpu.get_kernel(&artifact, &[], 1).is_err());
    let mut carrier = graph.clone();
    let retained = carrier.outputs().iter().copied().collect();
    let ids = carrier.replace_node_groups(vec![(claim.node_ids.clone(), artifact)], &retained);
    let mut artifact = carrier.node(ids[0]).clone();
    let other = linked_compile_only_cpu(&weights, limits);
    let Err(error) = other.get_kernel(&artifact, &[], 1) else {
        panic!("another CPU instance must not execute this region artifact");
    };
    assert!(error.to_string().contains("original provider context"));
    artifact.set_inputs(vec![
        Some(claim.input_values[1]),
        Some(claim.input_values[0]),
    ]);
    let Err(error) = cpu.get_kernel(&artifact, &[], 1) else {
        panic!("reordering compiled inputs must not reuse the artifact");
    };
    assert!(error.to_string().contains("ordered ports"));
}

#[test]
fn compile_only_cpu_declines_incomplete_or_serializable_covers_without_replacing_source() {
    use nxrt_ep_api::{GraphKernelCompiler, GraphKernelRequest, TensorBodyRequest};

    struct CountedCompiler {
        native: nxrt_executor::NativeGraphCompiler,
        attempts: Arc<AtomicUsize>,
    }

    impl GraphKernelCompiler for CountedCompiler {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Vec<NodeId>> {
            self.native.claim_graph(graph, leaf)
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            output_storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
            search: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            self.native
                .claim_host_regions(graph, leaf, retained, output_storage, scope, search)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            pass_context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            if self.attempts.fetch_add(1, Ordering::SeqCst) == 1 {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "second CPU region failed to compile".into(),
                ));
            }
            self.native.compile_host_region(request, leaf, pass_context)
        }
    }

    let weights = weights();
    let attempts = Arc::new(AtomicUsize::new(0));
    let cpu = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(CountedCompiler {
            native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), Default::default()),
            attempts: attempts.clone(),
        }));
    let preparation =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(Arc::new(
            nxrt_executor::WeightStoreInitializerResolver(weights.clone()),
        ));
    for (ops, preparation, reason) in [
        (
            ["Relu", "RandomUniformLike"],
            preparation.clone(),
            "is not covered",
        ),
        (
            ["Relu", "Abs"],
            preparation.clone().with_serializable_graph(),
            "not serializable",
        ),
    ] {
        let mut graph = build_chain(&ops);
        let error = cpu
            .optimize_graph(&mut graph, &preparation, None, Default::default())
            .unwrap_err();
        let nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
            reason: message, ..
        } = error
        else {
            panic!("expected an explicit CPU region decline, got {error}");
        };
        assert!(message.contains(reason), "{message}");
        assert_eq!(graph.nodes().len(), 2);
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| !node.has_runtime_artifact())
        );
    }
    assert_eq!(attempts.load(Ordering::SeqCst), 0);

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    for (name, op) in [("a", "Abs"), ("b", "Neg")] {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2]));
        let output =
            graph.create_named_value(format!("{name}_out"), DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let error = cpu
        .optimize_graph(&mut graph, &preparation, None, Default::default())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("second CPU region failed to compile")
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(graph.nodes().len(), 2);
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !node.has_runtime_artifact())
    );

    attempts.store(0, Ordering::SeqCst);
    let providers = crate::ExecutionProviderOrder::new(Arc::new(cpu))
        .then(crate::session_build::auto_detect_cpu_ep().unwrap());
    let mut strings = Graph::new();
    strings.set_opset_import("", 29);
    let input = strings.create_named_value("text", DataType::String, static_shape([1]));
    let output = strings.create_named_value("result", DataType::String, static_shape([1]));
    strings.add_input(input);
    strings.add_output(output);
    strings.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![output],
    ));
    let mut fallback = crate::InferenceSession::builder()
        .model_graph(strings, weights.clone())
        .execution_providers(providers.clone())
        .build()
        .unwrap();
    let text = Tensor::from_strings(vec![1], vec!["coverage decline".into()]).unwrap();
    let outputs = fallback.run(&[("text", &text)]).unwrap();
    assert_eq!(
        outputs[0].as_strings().unwrap(),
        ["coverage declinecoverage decline"]
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 0);

    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(providers)
        .build();
    let Err(error) = result else {
        panic!("failure compiling an accepted region must not fall through to the next provider");
    };
    assert!(
        matches!(
            &error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderOperationFailed {
                operation, source, ..
            }) if operation.contains("compiling selected Host nodes")
                && matches!(source.downcast_ref::<nxrt_ep_api::EpError>(),
                    Some(nxrt_ep_api::EpError::KernelFailed(message))
                        if message == "second CPU region failed to compile")
        ),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("second CPU region failed to compile"),
        "{error}"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

#[test]
fn selected_host_root_uses_provider_offer_without_concrete_type_dispatch() {
    let graph = build_chain(&["Relu"]);
    let probes = Arc::new(AtomicUsize::new(0));
    let mut wrapped = AcceleratorEp::new(vec!["Relu"]);
    wrapped.device = DeviceId::cpu();
    wrapped.host_root_probes = Some(probes.clone());
    let wrapped = Arc::new(wrapped);
    let builder = || crate::InferenceSession::builder().model_graph(graph.clone(), weights());
    let mut single = builder()
        .execution_provider(wrapped.clone())
        .build()
        .unwrap();
    assert!(single.exec.adopted_native_host_program());
    assert_eq!(probes.load(Ordering::Relaxed), 1);
    let order = crate::ExecutionProviderOrder::new(wrapped.clone())
        .then(accel_slot(1, vec!["Relu"]).provider);
    let mut ordered = builder()
        .execution_providers(order.clone())
        .build()
        .unwrap();
    assert!(ordered.exec.adopted_native_host_program());
    assert_eq!(probes.load(Ordering::Relaxed), 2);

    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for session in [&mut single, &mut ordered] {
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    for level in ["none", "basic"] {
        let mut session = builder()
            .execution_providers(order.clone())
            .option("optimization", level)
            .build()
            .unwrap();
        assert!(session.exec.adopted_native_host_program(), "{level}");
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    assert_eq!(probes.load(Ordering::Relaxed), 4);
    assert_eq!(
        *wrapped.host_root_rewrite_limits.lock().unwrap(),
        [(false, false), (false, false), (true, false), (false, true)]
    );

    let mut failing = AcceleratorEp::new(vec!["Relu"]);
    failing.device = DeviceId::cpu();
    failing.host_root_probes = Some(probes.clone());
    failing.host_root_failure = Some("test root compilation failed");
    let Err(error) = builder().execution_provider(Arc::new(failing)).build() else {
        panic!("a failed Host root compilation must not retry ordinary execution");
    };
    assert!(error.to_string().contains("test root compilation failed"));
    assert_eq!(probes.load(Ordering::Relaxed), 5);
}

#[test]
fn exclusive_host_placement_uses_declared_regions_without_leaf_admission() {
    let graph = build_chain(&["Neg", "Relu"]);
    let offers: Vec<_> = graph
        .nodes()
        .iter()
        .map(|(id, node)| SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: None,
        })
        .collect();
    let mut chosen = AcceleratorEp::new(vec![]);
    chosen.device = DeviceId::cpu();
    chosen.host_model_paths = Some(ModelPathLog::default());
    chosen.host_source_addresses = Some(Mutex::default());
    chosen.host_offers = Some(offers.clone());
    chosen.return_host_artifact = true;
    let chosen = Arc::new(chosen);
    let control = PlacementControl::new().require_exclusive(EpId(1));
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(chosen.clone()),
        )
        .placement_control(control.clone())
        .build()
        .unwrap();
    let saved = session.placement_plan().unwrap();
    assert!(saved.total_estimated_time.is_none());
    assert_eq!(saved.heterogeneous.partitions.len(), offers.len());
    let executed = session.heterogeneous_plan().unwrap();
    for (part, offer) in saved.heterogeneous.partitions.iter().zip(&offers) {
        assert_eq!(part.ep, EpId(1));
        assert_eq!(part.nodes, offer.node_ids);
        assert!(matches!(
            part.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    assert_eq!(executed.node_placement, saved.heterogeneous.node_placement);
    let source = saved.heterogeneous.legalized_graph.as_deref().unwrap();
    assert_eq!(
        *chosen
            .host_source_addresses
            .as_ref()
            .unwrap()
            .lock()
            .unwrap(),
        [std::ptr::from_ref(source).addr(); 3],
        "discovery and both Compiles must see the same saved graph",
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let slots = [ProviderPlacement {
        ep: EpId(1),
        provider: chosen.clone(),
    }];
    let limits = OnnxLoadLimits::default();
    let error = execute(
        &saved.heterogeneous,
        &graph,
        &weights(),
        &slots,
        &[("x", &x)],
        &limits,
    )
    .expect_err("the saved offer must keep its discovery initializer store");
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery"),
        "{error}"
    );
    let mut changed = saved.heterogeneous.clone();
    changed.legalized_graph = Some(Arc::new(graph.clone()));
    let error = execute(
        &changed,
        &graph,
        session.initializer_store(),
        &slots,
        &[("x", &x)],
        &limits,
    )
    .expect_err("a cloned source is not the selected claim snapshot");
    assert!(error.to_string().contains("discovery source"), "{error}");
    assert_eq!(*chosen.compiled_host_claims.lock().unwrap(), offers);
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );

    let mut budgeted = AcceleratorEp::new(vec!["Neg", "Relu"]);
    budgeted.device = DeviceId::cpu();
    let queries = ModelPathLog::default();
    budgeted.host_model_paths = Some(queries.clone());
    budgeted.host_offers = Some(offers);
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(budgeted)),
        )
        .placement_control(control.max_device_bytes(EpId(1), 0))
        .build()
        .err()
        .expect("declared regions must not bypass a finite placement ceiling");
    assert!(error.to_string().contains("exceeds its budget"), "{error}");
    assert!(queries.lock().unwrap().is_empty());
}

#[test]
fn exclusive_host_placement_reports_only_lowered_work_matching_compile_policy() {
    let graph = build_chain(&["Neg", "Relu"]);
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile);
    for (level, tail_work, total_micros) in [
        ("none", Some(57), Some(180)),
        ("none", None, None),
        ("basic", Some(57), None),
        ("all", Some(57), None),
    ] {
        let bytes = [Some(123), tail_work];
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.return_host_artifact = true;
        provider.host_offers = Some(
            graph
                .nodes()
                .iter()
                .zip(bytes)
                .map(|((id, node), work)| SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: work.map(|bytes| {
                        Arc::from([KernelStructure::from_bytes(bytes)
                            .with_flops(0)
                            .with_launch_count(0)])
                    }),
                })
                .collect(),
        );
        let session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider)),
            )
            .option("optimization", level)
            .placement_cost_model(model.clone())
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|record| record.estimated_compute_cost)
                .collect::<Vec<_>>(),
            bytes.map(|work| work
                .filter(|_| level == "none")
                .map(|bytes| PlacementCost::lower_bound(Duration::from_micros(bytes), bytes))),
            "{level}, tail work {tail_work:?}"
        );
        assert_eq!(
            plan.total_estimated_time,
            total_micros.map(Duration::from_micros),
            "{level}, tail work {tail_work:?}"
        );
        assert_eq!(plan.has_lower_bound_estimates, level == "none", "{level}");
    }
}

#[test]
fn exclusive_host_placement_applies_a_phase_pin_without_splitting_an_offer() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let compiler = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let control = PlacementControl::new()
        .require_exclusive(EpId(1))
        .phase_override(
            crate::PhaseKind::General,
            crate::PhasePlacementOverride {
                pinned_regions: vec![(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1))],
                ..Default::default()
            },
        );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(compiler),
        )
        .placement_control(control)
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    let [region] = plan.heterogeneous.partitions.as_slice() else {
        panic!("a pin to the exclusive provider must not split its complete offer");
    };
    assert_eq!(region.ep, EpId(1));
    assert_eq!(region.nodes, nodes);
    assert!(matches!(
        region.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert!(matches!(
        &plan.partitions[0].rationale,
        crate::PlacementRationale::PinnedByCaller { selector } if selector == "Nodes(1 nodes)"
    ));
    assert!(plan.partitions[0].estimated_compute_cost.is_none());

    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn exclusive_host_placement_checks_pins_before_trying_an_incomplete_cover() {
    let graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let node = graph.node(neg);
    let queries = ModelPathLog::default();
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(queries.clone());
    provider.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![neg],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    }]);
    let providers =
        crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider));
    let build = |node, ep| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(providers.clone())
            .placement_control(
                PlacementControl::new()
                    .require_exclusive(EpId(1))
                    .pin_region(crate::RegionSelector::Nodes([node].into()), ep),
            )
            .build()
    };
    for (node, ep, reason) in [
        (NodeId(relu.0 + 1), EpId(1), "stale or missing node"),
        (neg, EpId(0), "while require_exclusive demands EpId(1)"),
    ] {
        let error = build(node, ep)
            .err()
            .expect("an invalid pin must not reach offer discovery");
        assert!(error.to_string().contains(reason), "{error}");
        assert!(queries.lock().unwrap().is_empty());
    }

    let mut session = build(neg, EpId(1)).unwrap();
    assert_eq!(queries.lock().unwrap().len(), 1);
    let plan = session.placement_plan().unwrap();
    assert!(!plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.node_placement[&neg], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fully_pinned_mixed_host_placement_uses_closed_offers_and_prices_the_real_copy() {
    use nxrt_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };

    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let offered = |id, bytes| {
        let node = graph.node(id);
        SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)])),
        }
    };
    let neg = offered(nodes[0], 123);
    let expensive_neg = offered(nodes[0], 300);
    let relu = offered(nodes[1], 57);
    let whole = SourceRegionClaim {
        node_ids: nodes.clone(),
        input_values: graph.inputs().to_vec(),
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile.clone());
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (complete, governed_owner, fail_compile) in [
        (true, false, false),
        (false, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        let compiled = complete && enabled && !governed_owner;
        let provider = |op, offers, fail: bool| {
            let mut provider = AcceleratorEp::new(if compiled && !fail_compile {
                vec![]
            } else {
                vec![op]
            });
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            provider.return_host_artifact = !fail;
            provider.hardware_profile = Some(
                EpHardwareProfile::from_device_profile(profile.clone())
                    .with_dispatch_overhead(Duration::ZERO),
            );
            provider.host_work_failure = Some("work was requested for an incompatible offer");
            Arc::new(provider)
        };
        let unused = provider("Relu", vec![whole.clone()], false);
        let first = provider(
            "Neg",
            vec![whole.clone(), expensive_neg.clone(), neg.clone()],
            false,
        );
        let mut crossing = whole.clone();
        crossing.output_values.clear();
        let mut second = provider("Relu", vec![crossing], fail_compile);
        if complete {
            Arc::get_mut(&mut second).unwrap().host_retained_offers = Some(vec![relu.clone()]);
        }
        let owner: Arc<dyn ExecutionProvider> = if governed_owner {
            let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                1 << 20,
                0,
            )));
            let pool = HostWorkspacePool::governed(&ProcessMemoryManager::new().unwrap(), governor)
                .unwrap();
            let memory = nxrt_ep_cpu::CpuMemoryResources::default()
                .with_workspace_pool(pool)
                .unwrap();
            Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap())
        } else {
            unused.clone()
        };
        let control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(2));
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(owner)
                    .then(first.clone())
                    .then(second.clone()),
            )
            .option("optimization", "none")
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build();
        if compiled && fail_compile {
            let error = result
                .err()
                .expect("a failed selected Compile must not retry with leaf kernels");
            assert!(
                matches!(
                    &error,
                    SessionError::RegionBuild { provider, region, source: nxrt_ep_api::EpError::KernelFailed(message) }
                        if provider == "accel_ep" && region.contains("ai.onnx::Relu@17")
                            && message == "recorded model source path"
                ),
                "{error}"
            );
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&neg)
            );
            assert_eq!(
                second.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&relu)
            );
            continue;
        }
        let mut session = result.unwrap();
        let saved = session.placement_plan().unwrap();
        assert_eq!(saved.heterogeneous.is_compiled_host_cover(), compiled);
        assert_eq!(saved.heterogeneous.node_placement[&nodes[0]], EpId(1));
        assert_eq!(saved.heterogeneous.node_placement[&nodes[1]], EpId(2));
        assert_eq!(saved.heterogeneous.transfers.len(), 1);
        assert!(
            unused
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
        if compiled {
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&neg)
            );
            assert_eq!(
                second.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&relu)
            );
            assert_eq!(
                second
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                3
            );
            assert_eq!(
                saved.partitions[1].estimated_transfer_in_cost,
                Some(PlacementCost::estimate(Duration::from_micros(19), 16))
            );
            assert_eq!(saved.total_estimated_time, Some(Duration::from_micros(199)));
            assert!(!saved.has_lower_bound_estimates);
        } else {
            assert!(first.compiled_host_claims.lock().unwrap().is_empty());
            assert!(second.compiled_host_claims.lock().unwrap().is_empty());
            assert_eq!(
                first
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                usize::from(enabled && !governed_owner),
            );
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn pinned_host_placement_does_not_estimate_offers_after_an_unpriced_winner() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let mut offers: Vec<_> = members
        .iter()
        .map(|&id| SourceRegionClaim::from_membership(&view, &[id], |n| n == id))
        .collect();
    offers.push(SourceRegionClaim::from_membership(&view, &members, |_| {
        true
    }));

    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(offers);
    provider.host_work_failure = Some("unvisited whole alternative was estimated");
    provider.host_work_failure_for = Some(nodes.clone());
    provider.return_host_artifact = true;
    let provider = Arc::new(provider);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(provider.clone())
        .option("optimization", "none")
        .placement_control(PlacementControl::new().pin_region(
            crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
            EpId(0),
        ))
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.partitions.len(), 2);
    assert!(plan.total_estimated_time.is_none());
    assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 2);
    let compiled = provider.compiled_host_claims.lock().unwrap();
    assert_eq!(compiled.len(), 2);
    assert_eq!(compiled[0].node_ids, nodes[..1]);
    assert_eq!(compiled[1].node_ids, nodes[1..]);
    drop(compiled);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn pinned_host_placement_reports_deferred_work_and_propagates_reached_work_errors() {
    let graph = build_chain(&["Relu"]);
    let node = graph.topological_order().unwrap()[0];
    let mut profile = DeviceProfile::new("deferred pinned Host work");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile.clone());
    for failure in [None, Some("work estimation failed for the reached offer")] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_work_failure = failure;
        provider.host_required_work = Some(Arc::from([KernelStructure::from_bytes(16)
            .with_flops(0)
            .with_launch_count(0)]));
        provider.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO),
        );
        provider.return_host_artifact = true;
        let provider = Arc::new(provider);
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(provider.clone())
            .option("optimization", "none")
            .placement_cost_model(model.clone())
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([node].into()), EpId(0)),
            )
            .build();
        assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 1);
        let compiled = provider.compiled_host_claims.lock().unwrap();
        if let Some(message) = failure {
            let Err(error) = result else {
                panic!("a reached work error must not retry legacy placement");
            };
            assert!(matches!(
                error,
                SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(actual)) if actual == message
            ));
            assert!(compiled.is_empty());
        } else {
            let session = result.unwrap();
            let plan = session.placement_plan().unwrap();
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(16)));
            assert!(!plan.has_lower_bound_estimates);
            assert_eq!(compiled.len(), 1);
            assert_eq!(
                compiled[0].lowered_work.as_deref().unwrap()[0].bytes_moved,
                16
            );
        }
    }
}

#[test]
fn partially_pinned_host_placement_keeps_unpinned_work_open_to_compatible_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (limit_cheap, exclude_legacy, unclosed) in [
        (false, true, false),
        (true, true, false),
        (false, false, false),
        (false, true, true),
    ] {
        let compiled = enabled && exclude_legacy && !unclosed;
        let make_offer = |id, bytes: Option<u64>, closed: bool| {
            let node = graph.node(id);
            SourceRegionClaim {
                node_ids: vec![id],
                input_values: node.input_values().collect(),
                output_values: if closed {
                    node.output_values().collect()
                } else {
                    vec![]
                },
                lowered_work: bytes.map(|bytes| {
                    Arc::from([KernelStructure::from_bytes(bytes)
                        .with_flops(0)
                        .with_launch_count(0)])
                }),
            }
        };
        let provider = |ops, offers, limited| {
            let mut provider = AcceleratorEp::new(if compiled { vec![] } else { ops });
            let hw = EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO);
            provider.hardware_profile = Some(if limited {
                hw.with_max_tensor_rank(0)
            } else {
                hw
            });
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.host_work_failure = Some("work requested before the required coverage proof");
            provider.host_offers = Some(offers);
            Arc::new(provider)
        };
        let neg = provider(
            vec!["Neg", "Relu"],
            vec![
                make_offer(nodes[0], Some(50), true),
                make_offer(nodes[1], Some(300), true),
            ],
            false,
        );
        let expensive = provider(
            vec!["Relu"],
            vec![make_offer(nodes[1], (!unclosed).then_some(100), true)],
            false,
        );
        let cheap = provider(
            vec!["Relu"],
            vec![make_offer(
                nodes[1],
                (!limit_cheap && !unclosed).then_some(5),
                !unclosed,
            )],
            limit_cheap,
        );
        let legacy = cpu_slot(3).provider;
        let mut control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0));
        if exclude_legacy {
            control = control.exclude_ep(EpId(3));
        }
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(neg.clone())
                    .then(expensive.clone())
                    .then(cheap.clone())
                    .then(legacy),
            )
            .option("optimization", "none")
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        assert_eq!(plan.heterogeneous.is_compiled_host_cover(), compiled);
        assert_eq!(plan.heterogeneous.node_placement[&nodes[0]], EpId(0));
        if compiled {
            let (winner, micros) = if limit_cheap {
                (EpId(1), 169)
            } else {
                (EpId(2), 74)
            };
            assert_eq!(plan.heterogeneous.node_placement[&nodes[1]], winner);
            assert!(plan.selected_by_region_cost);
            assert!(matches!(
                plan.partitions[0].rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
            assert_eq!(
                plan.partitions[1].rationale,
                crate::PlacementRationale::CheaperRegionCover
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(
                expensive.compiled_host_claims.lock().unwrap().len(),
                usize::from(limit_cheap)
            );
            assert_eq!(
                cheap.compiled_host_claims.lock().unwrap().len(),
                usize::from(!limit_cheap)
            );
        } else {
            for provider in [neg, expensive, cheap] {
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(enabled && exclude_legacy && unclosed)
                );
                assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
            }
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn partially_pinned_host_placement_keeps_pinned_regions_intact() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let offer = |members: &[nxrt_ir::NodeIndex], bytes| {
        let mut offer =
            SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
        offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        offer
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let control = PlacementControl::new().pin_region(
        crate::RegionSelector::Nodes(nodes[..2].iter().copied().collect()),
        EpId(0),
    );
    for (pinned, independent, priced, can_compare) in [
        (true, true, true, true),
        (true, false, true, false),
        (false, true, true, false),
        (true, true, false, false),
    ] {
        let provider = |offers| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            Arc::new(provider)
        };
        let prefix = if pinned { &members[..2] } else { &members };
        let mut prefix = offer(prefix, 40);
        if !priced {
            prefix.lowered_work = None;
        }
        let mut primary_offers = vec![prefix];
        if independent {
            primary_offers.push(offer(&members[2..], 100));
        }
        let first = provider(primary_offers);
        let second = provider(vec![offer(&members[2..], 5)]);
        let plan = PlacementPlanner::new(vec![
            EpCandidate::new(EpId(0), first.clone(), hardware.clone()),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ])
        .with_control(control.clone())
        .with_cost_model(model.clone())
        .plan_for_session(
            &graph,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                weights: &weights,
                compare_unpinned_covers: true,
            }),
        );
        if can_compare && crate::session_build::hetero_placement_env_enabled(true) {
            let plan = plan.expect("the closed pinned region leaves unpinned alternatives open");
            let [prefix, tail] = plan.heterogeneous.partitions.as_slice() else {
                panic!("expected the pinned region and the selected unpinned offer");
            };
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(prefix.nodes, nodes[..2]);
            assert_eq!(prefix.ep, EpId(0));
            assert_eq!(tail.nodes, nodes[2..]);
            assert_eq!(tail.ep, EpId(1));
            assert_eq!(plan.heterogeneous.transfers.len(), 1);
            assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(64)));
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn fixed_host_placement_applies_pins_and_exclusions_to_whole_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let exclude_in_phase = PlacementControl::new().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            excluded_eps: [EpId(0)].into(),
            ..Default::default()
        },
    );
    let partially_pinned = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1))
        .exclude_ep(EpId(0));
    let fully_pinned = PlacementControl::new().pin_region(
        crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
        EpId(1),
    );
    for (control, has_pin) in [
        (exclude_in_phase, false),
        (partially_pinned, true),
        (fully_pinned, true),
    ] {
        let weights = weights();
        let compiler = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let mut unused = AcceleratorEp::new(vec!["Neg", "Relu"]);
        unused.device = DeviceId::cpu();
        unused.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(DeviceProfile::new("unused bounded CPU"))
                .with_memory_capacity_bytes(1 << 20),
        );
        unused.must_not_probe = vec!["Neg", "Relu"];
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights)
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(unused)).then(compiler),
            )
            .placement_control(control)
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        let [region] = plan.heterogeneous.partitions.as_slice() else {
            panic!("one eligible Host provider can keep its whole offer");
        };
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, nodes);
        assert!(matches!(
            region.execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert_eq!(
            matches!(
                plan.partitions[0].rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ),
            has_pin
        );
        assert!(!matches!(
            plan.partitions[0].rationale,
            crate::PlacementRationale::ExclusiveRequirement
        ));
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn fixed_host_placement_can_select_a_cheaper_cover_on_the_same_provider() {
    let graph = build_chain(&["Neg", "Relu"]);
    let work = |bytes| {
        Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]))
    };
    let mut offers = vec![SourceRegionClaim {
        node_ids: graph.topological_order().unwrap(),
        input_values: graph.inputs().to_vec(),
        output_values: graph.outputs().to_vec(),
        lowered_work: work(1000),
    }];
    offers.extend(graph.nodes().iter().map(|(id, node)| SourceRegionClaim {
        node_ids: vec![id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: work(50),
    }));
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(offers);
    provider.return_host_artifact = true;
    provider.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(Arc::new(provider)).then(cpu_slot(1).provider),
        )
        .option("optimization", "none")
        .placement_control(PlacementControl::new().exclude_ep(EpId(1)))
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.partitions.len(), 2);
    assert!(plan.heterogeneous.transfers.is_empty());
    assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(100)));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fixed_host_placement_keeps_a_partial_pin_on_a_lone_provider_on_its_previous_path() {
    let graph = build_chain(&["Neg", "Relu"]);
    let node = graph.topological_order().unwrap()[0];
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.return_host_artifact = true;
    provider.host_offers = Some(
        graph
            .nodes()
            .iter()
            .map(|(id, node)| SourceRegionClaim {
                node_ids: vec![id],
                input_values: node.input_values().collect(),
                output_values: node.output_values().collect(),
                lowered_work: None,
            })
            .collect(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(Arc::new(provider))
        .placement_control(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([node].into()), EpId(0)),
        )
        .build()
        .unwrap();
    assert_eq!(
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover(),
        crate::session_build::hetero_placement_env_enabled(true),
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fixed_host_placement_keeps_post_expansion_pins_when_competing_is_unavailable() {
    let graph = kept_fused_add_relu_graph(false);
    let cpu = cpu_slot(0).provider;
    let weights = weights();
    let baseline = PlacementPlanner::new(vec![EpCandidate::from_provider(EpId(0), cpu.clone())])
        .plan(&graph, Some(&weights), &OnnxLoadLimits::default())
        .unwrap();
    let expanded = baseline.heterogeneous.legalized_graph.as_ref().unwrap();
    let added = expanded
        .nodes()
        .keys()
        .find(|&id| graph.try_node(id).is_none())
        .unwrap();
    let stale = NodeId(expanded.nodes().keys().map(|id| id.0).max().unwrap() + 1);
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    for budgeted_owner in [false, true] {
        let (providers, control, owner) = if budgeted_owner {
            let mut bounded = AcceleratorEp::new(vec![]);
            bounded.device = DeviceId::cpu();
            bounded.hardware_profile = Some(
                EpHardwareProfile::from_device_profile(DeviceProfile::new("bounded CPU"))
                    .with_memory_capacity_bytes(1 << 20),
            );
            (
                crate::ExecutionProviderOrder::new(Arc::new(bounded)).then(cpu.clone()),
                PlacementControl::new().exclude_ep(EpId(0)),
                EpId(1),
            )
        } else {
            (
                crate::ExecutionProviderOrder::new(cpu.clone()),
                PlacementControl::new(),
                EpId(0),
            )
        };
        for (node, should_build) in [(added, !mixed || budgeted_owner), (stale, false)] {
            let result = crate::InferenceSession::builder()
                .model_graph(graph.clone(), weights.clone())
                .execution_providers(providers.clone())
                .placement_control(
                    control
                        .clone()
                        .pin_region(crate::RegionSelector::Nodes([node].into()), owner),
                )
                .build();
            if should_build {
                let mut session = result.unwrap();
                let placement = session.placement_plan().unwrap();
                assert!(!placement.heterogeneous.is_compiled_host_cover());
                assert_eq!(placement.heterogeneous.node_placement[&node], owner);
                let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
                assert_eq!(
                    session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                    [0., 0., 7., 0.]
                );
            } else {
                let error = result.err().expect("a stale pin must fail");
                assert!(
                    error.to_string().contains("stale or missing node"),
                    "{error}"
                );
            }
        }
    }
}

#[test]
fn fixed_host_placement_does_not_retry_a_selected_compile_failure() {
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    let provider = Arc::new(provider);
    let result = crate::InferenceSession::builder()
        .model_graph(build_chain(&["Relu"]), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(provider.clone()).then(cpu_slot(1).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(1)))
        .build();
    let error = result
        .err()
        .expect("a selected Compile failure must not retry a leaf");
    assert!(
        matches!(&error, SessionError::RegionBuild {
        provider, source: nxrt_ep_api::EpError::KernelFailed(message), ..
    } if provider == "accel_ep" && message == "recorded model source path"),
        "{error}"
    );
    assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 1);
}

#[test]
fn default_explicit_placement_keeps_single_owner_closed_regions() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let [x, positive, negated] = ["x", "positive", "negated"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![positive, negated]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let tail = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    let builder = |provider: Arc<CpuExecutionProvider>| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(provider)
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let order = crate::ExecutionProviderOrder::new(cpu.clone());
    for order in [
        order.clone(),
        order.then(linked_compile_only_cpu(&weights, limits)),
    ] {
        let mut session = builder(cpu.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("one provider can cover the graph with multiple compiled regions");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.as_slice()))
                .collect::<Vec<_>>(),
            [(EpId(0), &[head][..]), (EpId(0), &[tail])]
        );
        assert!(plan.transfers.is_empty());
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 4.]);
        assert_eq!(outputs[1].to_vec_f32(), [1., -2., 3., -4.]);
    }

    if !crate::session_build::hetero_placement_env_enabled(true) {
        let pin = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(1));
        for (control, expected) in [
            (
                pin.clone(),
                crate::PlacementRationale::HomogeneousPinRequirement,
            ),
            (
                pin.exclude_ep(EpId(0)),
                crate::PlacementRationale::DeclaredHostCover,
            ),
        ] {
            let session = builder(cpu.clone())
                .execution_providers(
                    crate::ExecutionProviderOrder::new(cpu.clone())
                        .then(linked_compile_only_cpu(&weights, limits)),
                )
                .placement_control(control)
                .build()
                .expect("an effective Host pin selects the complete same-provider cover");
            let report = session.placement_plan().unwrap();
            let remainder = report
                .partitions
                .iter()
                .find(|p| p.nodes == [head])
                .unwrap();
            let pinned = report
                .partitions
                .iter()
                .find(|p| p.nodes == [tail])
                .unwrap();
            assert_eq!((remainder.ep, pinned.ep), (EpId(1), EpId(1)));
            assert_eq!(remainder.rationale, expected);
            assert!(matches!(
                pinned.rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
        }
    }

    let costed = builder(cpu.clone())
        .option("optimization", "none")
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build()
        .unwrap();
    let costed_plan = costed.placement_plan().unwrap();
    assert!(costed_plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(costed_plan.total_estimated_time, None);

    let budgeted = builder(cpu)
        .placement_control(PlacementControl::new().max_device_bytes(EpId(0), 1 << 20))
        .build();
    assert!(matches!(budgeted, Err(SessionError::UnsupportedOp { .. })));

    let manager = ProcessMemoryManager::new().unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, governor).unwrap())
        .unwrap();
    let governed = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    assert!(matches!(
        builder(governed)
            .placement_control(PlacementControl::new())
            .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
}

fn ml_scaler(input: ValueId, output: ValueId) -> Node {
    let mut scaler = Node::new(NodeId(0), "Scaler", vec![Some(input)], vec![output]);
    scaler.set_domain("ai.onnx.ml");
    scaler
        .attributes
        .insert("offset".into(), nxrt_ir::Attribute::Floats(vec![1.]));
    scaler
        .attributes
        .insert("scale".into(), nxrt_ir::Attribute::Floats(vec![2.]));
    scaler
}

#[test]
fn default_explicit_placement_prefers_closed_regions_for_standard_onnx_ml() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    graph.set_opset_import("ai.onnx.ml", 1);
    let [x, scaled, y] = ["x", "scaled", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1, 4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let scale = graph.insert_node(ml_scaler(x, scaled));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(scaled)], vec![y]));

    let input = Tensor::from_f32(&[1, 4], &[-1., 1., 2., 4.]).unwrap();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for candidate_count in [1, 2] {
        let mut order =
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits));
        if candidate_count == 2 {
            order = order.then(linked_compile_only_cpu(&weights, limits));
        }
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("standard ONNX-ML should use the first complete closed cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.node_placement[&scale], EpId(0));
        assert_eq!(plan.node_placement[&relu], EpId(0));
        assert!(plan.transfers.is_empty());
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(1));
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 0., 2., 6.]
        );
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn standard_onnx_ml_keeps_the_ordered_managed_output_path() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 2]));
    let maps = graph.create_named_value("maps", DataType::Undefined, vec![]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![maps]);
    graph.insert_node(ml_scaler(x, scores));
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes.insert(
        "classlabels_int64s".into(),
        nxrt_ir::Attribute::Ints(vec![0, 1]),
    );
    graph.insert_node(zip);

    let legacy = cpu_slot(1).provider;
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
                &weights,
                OnnxLoadLimits::default(),
            ))
            .then(legacy.clone()),
        )
        .build()
        .expect("the ordinary CPU alternative must retain the managed output");
    assert!(session.heterogeneous_plan().is_none());
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &legacy));
    let input = Tensor::from_f32(&[1, 2], &[0., 4.]).unwrap();
    let outputs = session.run_outputs(&[("x", &input)]).unwrap();
    let maps = outputs[0].as_map_sequence().unwrap();
    assert_eq!(maps.values_at(0).unwrap(), [-2., 6.]);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn partially_pinned_device_cover_allows_a_standard_onnx_ml_host_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-onnx-ml-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    graph.set_opset_import("ai.onnx.ml", 1);
    let [x, negated, y] = ["x", "negated", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    let scale = graph.insert_node(ml_scaler(negated, y));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(crate::ExecutionProviderOrder::new(device).then(host))
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0)),
        )
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(result.is_err(), "opting out still forbids mixed execution");
        assert_eq!(stats()[3], 0);
        return;
    }

    let mut session = result.expect("the unpinned Scaler should use the compiled Host remainder");
    let plan = session.heterogeneous_plan().unwrap();
    let [first, second] = plan.partitions.as_slice() else {
        panic!("expected exactly one Device and one Host region");
    };
    assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &[neg][..]));
    assert!(first.is_compiled_device());
    assert_eq!(
        (second.ep, second.nodes.as_slice()),
        (EpId(1), &[scale][..])
    );
    assert!(matches!(
        second.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, negated);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-8.]
    );
    assert_eq!(stats()[3], 1);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn legacy_placement_keeps_executor_owned_ops_for_a_sole_compile_only_provider() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let slots = [ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights, limits),
    }];
    let mut structural = Graph::new();
    structural.set_opset_import("", 17);
    let sequence = structural.create_named_value("sequence", DataType::Undefined, vec![]);
    let length = structural.create_named_value("length", DataType::Int64, static_shape([]));
    structural.insert_node(Node::new(
        NodeId(0),
        "SequenceEmpty",
        vec![],
        vec![sequence],
    ));
    structural.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![length],
    ));
    structural.set_outputs(vec![length]);
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_placement(&structural, &slots, &limits),
        Ok(PlacementDecision::SingleProvider(EpId(0)))
    ));
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    let planner = PlacementPlanner::new(vec![EpCandidate::from_provider(
        EpId(0),
        slots[0].provider.clone(),
    )]);
    let structural_plan = planner
        .plan(&structural, Some(&weights), &limits)
        .expect("executor-owned operators do not require provider leaf support");
    assert_eq!(
        structural_plan.heterogeneous.node_placement,
        structural.nodes().keys().map(|id| (id, EpId(0))).collect()
    );

    let input = structural.create_named_value("x", DataType::Float32, static_shape([1]));
    let output = structural.create_named_value("y", DataType::Float32, static_shape([1]));
    structural.add_input(input);
    structural.add_output(output);
    structural.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for error in [
        classify_placement(&structural, &slots, &limits).unwrap_err(),
        planner
            .plan(&structural, Some(&weights), &limits)
            .unwrap_err(),
    ] {
        assert!(
            matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                if op_type == "Relu" && reason.contains("requires a closed source region")),
            "{error}"
        );
    }
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        scored_before
    );
}

#[test]
fn legacy_placement_distinguishes_custom_source_from_runtime_markers() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        accel_slot(1, vec![]),
    ];
    let planner = PlacementPlanner::new(
        slots
            .iter()
            .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
            .collect(),
    );
    for (domain, op, expected_reason, expected_probes) in [
        (
            "fixture.custom",
            "CustomSource",
            CLOSED_SOURCE_REGION_REQUIRED,
            1,
        ),
        (
            nxrt_ir::RUNTIME_DOMAIN,
            "CompiledCpuRegion",
            "compiled CPU region has no in-process artifact",
            2,
        ),
    ] {
        let mut graph = build_chain(&[op]);
        graph.set_opset_import(domain, 1);
        let node = graph.nodes().keys().next().unwrap();
        graph.node_mut(node).set_domain(domain);
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        for error in [
            classify_ordered_mixed_placement(&graph, &slots, &limits).unwrap_err(),
            planner.plan(&graph, None, &limits).unwrap_err(),
        ] {
            assert!(
                matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                    if op_type == op && reason.contains(expected_reason)),
                "{error}"
            );
        }
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - before, expected_probes);
        assert_eq!(
            crate::placement::SCORED_SOURCE_LEAF_PROBES.get() - scored_before,
            expected_probes
        );
    }
}

fn custom_inverse_negation_graph() -> (Graph, [NodeId; 2]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import(nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let inverse = graph.create_named_value("inverse", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut inv = Node::new(NodeId(0), "linalg_inv", vec![Some(x)], vec![inverse]);
    inv.set_domain(nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN);
    let inv = graph.insert_node(inv);
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(inverse)], vec![y]));
    (graph, [inv, neg])
}

#[test]
fn controlled_compile_only_hosts_select_closed_custom_source_offers() {
    let (graph, [inv, neg]) = custom_inverse_negation_graph();
    let inverse = graph.node(inv).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled = Arc::new(AtomicUsize::new(0));
    let provider = |op| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(provider("linalg_inv")).then(provider("Neg"));
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .option("optimization", "none")
            .placement_control(control)
            .build()
    };
    let assert_closed_region_decline = |result| {
        assert!(matches!(
            result,
            Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
                if domain == nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN
                    && op_type == "linalg_inv"
                    && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
        ));
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert_closed_region_decline(build(PlacementControl::new()));
        assert_eq!(compiled.load(Ordering::SeqCst), 0);

        let all_host = linked_compile_only_cpu(&weights, limits);
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(provider("Neg")).then(all_host.clone()),
            )
            .option("optimization", "none")
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(1)),
            )
            .build()
            .expect("one pinned Host can compile the complete custom source under opt-out");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.node_placement[&inv], EpId(1));
        assert_eq!(plan.node_placement[&neg], EpId(1));
        assert!(plan.transfers.is_empty());
        assert_eq!(compiled.load(Ordering::SeqCst), 0);
        let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        return;
    }

    for (run, control) in [
        PlacementControl::new(),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut session =
            build(control).expect("a custom source operator can enter a closed Host cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [head, tail] = plan.partitions.as_slice() else {
            panic!("expected closed inverse and negation regions");
        };
        assert!(plan.is_compiled_host_cover());
        assert_eq!((head.ep, head.nodes.as_slice()), (EpId(0), &[inv][..]));
        assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[neg][..]));
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the inverse can cross the Host region boundary");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (inverse, EpId(0), EpId(1))
        );
        assert_eq!(
            session.graph().node(inv).domain(),
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN
        );
        let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(compiled.load(Ordering::SeqCst), 2 * (run + 1));
    }

    assert_closed_region_decline(build(
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(1)),
    ));
    assert_eq!(compiled.load(Ordering::SeqCst), 4);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn costed_compile_only_hosts_select_unpriced_fused_offers_by_priority() {
    let graph = build_chain(&["Relu", "Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let compiles = [
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    ];
    let work_requests = Arc::new(AtomicUsize::new(0));
    let make_host = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: Some(work_requests.clone()),
                })),
        )
    };
    let preferred = make_host("Relu", &compiles[0]);
    let alternate = make_host("Relu", &compiles[1]);
    let tail = make_host("Neg", &compiles[2]);
    let order = crate::ExecutionProviderOrder::new(preferred.clone())
        .then(alternate.clone())
        .then(tail.clone());
    let builder = |order, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .option("optimization", "none")
            .placement_control(control)
    };
    let build = |order, control| {
        builder(order, control)
            .placement_cost_model(PlacementCostModel::new())
            .build()
    };
    let counts = || {
        compiles
            .each_ref()
            .map(|count| count.load(Ordering::SeqCst))
    };
    let result = build(order.clone(), PlacementControl::new());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let unpriced = builder(order, PlacementControl::new()).build();
        for result in [result, unpriced] {
            let error = result.err().expect("a split-only cover must decline");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains("forbids mixed covers")),
                "{error}"
            );
        }
        assert_eq!(counts(), [0; 3]);
        assert_eq!(work_requests.load(Ordering::SeqCst), 0);
        return;
    }
    let mut session =
        result.expect("a compiled cohort can place closed offers without a leaf baseline");
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    let [first, second] = plan.heterogeneous.partitions.as_slice() else {
        panic!("keep the preferred fused offer and the tail closed");
    };
    assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &nodes[..2]));
    assert_eq!((second.ep, second.nodes.as_slice()), (EpId(2), &nodes[2..]));
    assert_eq!(plan.total_estimated_time, None);
    assert_eq!(counts(), [1, 0, 1]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );

    let reversed = crate::ExecutionProviderOrder::new(alternate)
        .then(preferred)
        .then(tail);
    let priced_requests = work_requests.load(Ordering::SeqCst);
    assert!(priced_requests > 0);
    for level in ["basic", "none"] {
        let reversed = builder(reversed.clone(), PlacementControl::new())
            .option("optimization", level)
            .build()
            .expect(
                "an explicit default control should use closed-cover priority without a cost model",
            );
        let plan = reversed.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        let [first, second] = plan.heterogeneous.partitions.as_slice() else {
            panic!("priority should retain the two closed offers");
        };
        assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &nodes[..2]));
        assert_eq!((second.ep, second.nodes.as_slice()), (EpId(2), &nodes[2..]));
        assert_eq!(plan.total_estimated_time, None);
        assert_eq!(work_requests.load(Ordering::SeqCst), priced_requests);
    }
    assert_eq!(counts(), [1, 2, 3]);

    let pin = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1));
    let full_pin = pin
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([nodes[2]].into()), EpId(2));
    for (control, compare) in [(pin.clone(), false), (full_pin, false), (pin.clone(), true)] {
        let requests_before = work_requests.load(Ordering::SeqCst);
        let before = counts();
        let result = if compare {
            build(order.clone(), control)
        } else {
            builder(order.clone(), control).build()
        };
        let mut pinned = result.expect("the closed offer can satisfy the pins");
        let plan = pinned.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(plan.heterogeneous.partitions[0].nodes, nodes[..2]);
        assert_eq!(plan.heterogeneous.partitions[0].ep, EpId(1));
        assert!(matches!(
            plan.partitions[0].rationale,
            crate::PlacementRationale::PinnedByCaller { .. }
        ));
        assert_eq!(plan.total_estimated_time, None);
        assert_eq!(counts(), [before[0], before[1] + 1, before[2] + 1]);
        let requests = work_requests.load(Ordering::SeqCst);
        if compare {
            assert!(requests > requests_before);
        } else {
            assert_eq!(
                requests, requests_before,
                "priority does not need lowered work"
            );
        }
        assert_eq!(
            pinned.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., -2., 0., -4.]
        );
    }

    let before = counts();
    let split_pin = pin
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0));
    let error = build(order.clone(), split_pin).err().unwrap();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("no compatible closed Host offer covers source node")
                && placement_summary.contains("Relu")),
        "{error}"
    );
    for control in [
        PlacementControl::new().max_device_bytes(EpId(0), 1 << 20),
        pin.clone().max_device_bytes(EpId(1), 1 << 20),
    ] {
        assert!(matches!(
            build(order.clone(), control.clone()),
            Err(SessionError::UnsupportedOp { .. })
        ));
        assert!(matches!(
            builder(order.clone(), control).build(),
            Err(SessionError::UnsupportedOp { .. })
        ));
    }

    let mut legacy = AcceleratorEp::new(vec!["Relu", "Neg"]);
    legacy.device = DeviceId::cpu();
    legacy.host_model_paths = Some(ModelPathLog::default());
    let order = order.then(Arc::new(legacy));
    let pinned_error = build(order.clone(), pin).err().unwrap();
    assert!(
        pinned_error
            .to_string()
            .contains("cannot satisfy PlacementControl::pin_region")
    );
    let default = builder(order.clone(), PlacementControl::new())
        .option("optimization", "basic")
        .build()
        .unwrap();
    assert!(
        !default
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );
    let fallback = build(order, PlacementControl::new()).unwrap();
    let plan = fallback.placement_plan().unwrap();
    assert!(!plan.heterogeneous.is_compiled_host_cover());
    assert!(
        nodes
            .iter()
            .all(|node| plan.heterogeneous.node_placement[node] == EpId(3))
    );
    assert_eq!(counts(), before);
}

#[test]
fn unpinned_host_placement_uses_closed_covers_only_for_comparable_requested_costs() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    #[derive(Debug, PartialEq, Eq)]
    enum Case {
        Calibrated,
        Tied,
        LowerBound,
        Unknown,
        NoModel,
        Basic,
        Budgeted,
        MissingOffer,
    }
    for case in [
        Case::Calibrated,
        Case::Tied,
        Case::LowerBound,
        Case::Unknown,
        Case::NoModel,
        Case::Basic,
        Case::Budgeted,
        Case::MissingOffer,
    ] {
        let query = enabled && !matches!(case, Case::NoModel | Case::Basic | Case::Budgeted);
        let compiled = query && matches!(case, Case::Calibrated | Case::Tied);
        let provider = |bytes: [u64; 2], first: bool| {
            let mut provider = AcceleratorEp::new(if compiled {
                vec![]
            } else {
                vec!["Neg", "Relu"]
            });
            let mut profile = EpHardwareProfile::from_device_profile(if case == Case::Unknown {
                DeviceProfile::new("uncalibrated Host memory")
            } else {
                profile.clone()
            });
            if case != Case::LowerBound {
                profile = profile.with_dispatch_overhead(Duration::ZERO);
            }
            if case == Case::Budgeted && !first {
                profile = profile.with_memory_capacity_bytes(1 << 20);
            }
            provider.hardware_profile = Some(profile);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.host_work_failure =
                Some("work requested without complete independent coverage");
            provider.host_offers = Some(
                nodes
                    .iter()
                    .zip(bytes)
                    .filter(|&(id, _)| case != Case::MissingOffer || !first || *id == nodes[0])
                    .map(|(&id, bytes)| {
                        let node = graph.node(id);
                        SourceRegionClaim {
                            node_ids: vec![id],
                            input_values: node.input_values().collect(),
                            output_values: node.output_values().collect(),
                            lowered_work: (case != Case::MissingOffer || first).then(|| {
                                Arc::from([KernelStructure::from_bytes(bytes)
                                    .with_flops(0)
                                    .with_launch_count(0)])
                            }),
                        }
                    })
                    .collect(),
            );
            Arc::new(provider)
        };
        let neg = provider(
            if case == Case::Tied {
                [10, 15]
            } else {
                [10, 200]
            },
            true,
        );
        let relu = provider(
            if case == Case::Tied {
                [10, 15]
            } else {
                [200, 15]
            },
            false,
        );
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(crate::ExecutionProviderOrder::new(neg.clone()).then(relu.clone()))
            .option(
                "optimization",
                if case == Case::Basic { "basic" } else { "none" },
            )
            .placement_control(PlacementControl::new());
        if case != Case::NoModel {
            builder = builder.placement_cost_model(model.clone());
        }
        let mut session = builder.build().unwrap();
        let plan = session.placement_plan().unwrap();
        assert_eq!(
            plan.heterogeneous.is_compiled_host_cover(),
            compiled,
            "{case:?}"
        );
        if compiled {
            let ranked = case == Case::Calibrated;
            assert_eq!(plan.heterogeneous.node_placement[&nodes[0]], EpId(0));
            assert_eq!(
                plan.heterogeneous.node_placement[&nodes[1]],
                EpId(u32::from(ranked))
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(if ranked { 44 } else { 25 }))
            );
            assert!(!plan.has_lower_bound_estimates);
            assert_eq!(plan.selected_by_region_cost, ranked);
            assert!(plan.partitions.iter().all(|partition| {
                partition.rationale
                    == if ranked {
                        crate::PlacementRationale::CheaperRegionCover
                    } else {
                        crate::PlacementRationale::DeclaredHostCover
                    }
            }));
        } else {
            for provider in [neg, relu] {
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(query),
                );
                assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
            }
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn exclusive_host_program_competes_with_mixed_covers_without_donating_regions() {
    let provider = |offers, exclusive| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.exclusive_host = exclusive;
        Arc::new(provider)
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (len, whole_bytes, expected) in [
        (2, Some(10), Some(([EpId(2), EpId(2)], 10))),
        (2, Some(300), Some(([EpId(0), EpId(1)], 79))),
        (2, None, None),
        (12, Some(10), Some(([EpId(2), EpId(2)], 10))),
    ] {
        let mut ops = vec!["Relu"; len];
        ops[0] = "Neg";
        let graph = build_chain(&ops);
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let members: Vec<_> = view.nodes().collect();
        let nodes = graph.topological_order().unwrap();
        let offer = |members: &[nxrt_ir::NodeIndex], bytes| {
            let mut offer =
                SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
            offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)]));
            offer
        };
        let independent = |head, rest| {
            members
                .iter()
                .enumerate()
                .map(|(i, member)| {
                    offer(
                        std::slice::from_ref(member),
                        if i == 0 { head } else { rest },
                    )
                })
                .collect()
        };
        let first = provider(independent(30, 200), false);
        let second = provider(independent(200, 30), false);
        let mut extra_output = offer(&members, 2);
        extra_output
            .output_values
            .extend(graph.node(nodes[0]).output_values());
        let mut exclusive_offers = vec![offer(&members[1..], 1), extra_output];
        if let Some(bytes) = whole_bytes {
            exclusive_offers.push(offer(&members, bytes));
        }
        let exclusive = provider(exclusive_offers, true);
        let candidates = [first, second, exclusive]
            .into_iter()
            .enumerate()
            .map(|(i, provider)| EpCandidate::new(EpId(i as u32), provider, hardware.clone()))
            .collect();
        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model.clone())
            .plan_for_session(
                &graph,
                Some(&weights),
                &limits,
                Some(crate::placement::SessionRegionPlanning {
                    model_path: None,
                    preparation: crate::PreparationOptions::DISABLED,
                    weights: &weights,
                    compare_unpinned_covers: true,
                }),
            );
        if let Some((owners, micros)) =
            expected.filter(|_| crate::session_build::hetero_placement_env_enabled(true))
        {
            let plan =
                plan.expect("the complete exclusive program can compete without leaf probes");
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(
                nodes
                    .iter()
                    .map(|node| plan.heterogeneous.node_placement[node])
                    .collect::<Vec<_>>(),
                std::iter::once(owners[0])
                    .chain(std::iter::repeat_n(owners[1], len - 1))
                    .collect::<Vec<_>>(),
                "owner selection on the {len}-node graph"
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(
                plan.heterogeneous.transfers.len(),
                usize::from(owners[0] != owners[1])
            );
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn compile_only_host_placement_preserves_covers_without_exclusive_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-host-declines-whole",
        "plugin_device_profile.c",
    );
    // SAFETY: this test owns the fixture and the counter callback fills
    // the three supplied slots without retaining the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut counters = [0; 3];
        unsafe { stats(counters.as_mut_ptr()) };
        (counters[1], counters[2])
    };
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let exclusive = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path,
                Some("host-add".into()),
                "fixture",
                "cpu",
                Default::default(),
                crate::plugin_interop::PluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    assert!(exclusive.requires_exclusive_graph_claim());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (graph, private_body, calibrated) in [
        (primitive_add_relu_graph(), false, false),
        (primitive_add_relu_graph(), false, true),
        (fixed_private_if_graph(), true, false),
        (fixed_private_if_graph(), true, true),
    ] {
        let (capabilities, compiles) = counts();
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(exclusive.clone()).then(cpu.clone()),
            )
            .option("optimization", "none")
            .placement_control(PlacementControl::new());
        if calibrated {
            builder = builder.placement_cost_model(PlacementCostModel::new());
        }
        let mut session = builder
            .build()
            .expect("a declined exclusive offer cannot block a single-provider Host cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
        assert!(plan.transfers.is_empty());
        let actual = if private_body {
            assert_eq!(plan.partitions.len(), 1);
            session
                .run(&[("x", &input), ("condition", &condition)])
                .unwrap()
        } else {
            session.run(&[("x", &input)]).unwrap()
        };
        assert_eq!(
            actual[0].to_vec_f32(),
            if private_body {
                [0., 2., 0., 4.]
            } else {
                [0., 0., 7., 0.]
            }
        );
        assert!(counts().0 > capabilities);
        assert_eq!(
            counts().1,
            compiles,
            "never compile partial exclusive claims"
        );
    }

    let graph = primitive_add_relu_graph();
    let [add, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let compiled_add = Arc::new(AtomicUsize::new(0));
    let add_host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Add",
                requires_retained: false,
                compiled: compiled_add.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let counts_before_pin = counts();
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(
            crate::ExecutionProviderOrder::new(exclusive)
                .then(add_host)
                .then(cpu),
        )
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([add].into()), EpId(1)),
        )
        .build();
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut session = result.expect("a pin rules out the exclusive provider, not the cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            [(add, EpId(1)), (relu, EpId(2))].into()
        );
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 0., 7., 0.]
        );
        assert_eq!(compiled_add.load(Ordering::SeqCst), 1);
    } else {
        let error = result
            .err()
            .expect("the pinned provider lacks a complete cover");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("no compatible closed Host offer") && placement_summary.contains("Relu")),
            "{error}"
        );
        assert_eq!(compiled_add.load(Ordering::SeqCst), 0);
    }
    assert_eq!(
        counts(),
        counts_before_pin,
        "the pin excludes the whole-only EP"
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
}

#[test]
fn partial_pins_respect_exclusive_host_ownership() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let pin = |index| crate::RegionSelector::Nodes([nodes[index]].into());
    let ordinary_pin = PlacementControl::new().pin_region(pin(0), EpId(0));
    let exclusive_pin = ordinary_pin.clone().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            pinned_regions: vec![(pin(0), EpId(2))],
            ..Default::default()
        },
    );
    let conflicting = ordinary_pin.clone().pin_region(pin(1), EpId(2));
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    for (control, priced, budgeted, expected) in [
        (
            ordinary_pin.clone(),
            true,
            None,
            mixed.then_some([EpId(0), EpId(1)]),
        ),
        (exclusive_pin.clone(), true, None, Some([EpId(2), EpId(2)])),
        (conflicting, true, None, None),
        (ordinary_pin.clone(), false, None, None),
        (exclusive_pin, true, Some(EpId(0)), None),
        (ordinary_pin.exclude_ep(EpId(1)), true, Some(EpId(2)), None),
    ] {
        let provider = |ep, bytes: [u64; 2], exclusive| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.hardware_profile = Some(if budgeted == Some(ep) {
                hardware.clone().with_memory_capacity_bytes(1 << 20)
            } else {
                hardware.clone()
            });
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.exclusive_host = exclusive;
            provider.host_offers = Some(
                nodes
                    .iter()
                    .zip(bytes)
                    .map(|(&id, bytes)| {
                        let node = graph.node(id);
                        SourceRegionClaim {
                            node_ids: vec![id],
                            input_values: node.input_values().collect(),
                            output_values: node.output_values().collect(),
                            lowered_work: priced.then(|| {
                                Arc::from([KernelStructure::from_bytes(bytes)
                                    .with_flops(0)
                                    .with_launch_count(0)])
                            }),
                        }
                    })
                    .collect(),
            );
            Arc::new(provider)
        };
        let first = provider(EpId(0), [40, 300], false);
        let second = provider(EpId(1), [300, 20], false);
        let exclusive = provider(EpId(2), [5, 5], true);
        let built = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(first.clone())
                    .then(second.clone())
                    .then(exclusive.clone()),
            )
            .option("optimization", "none")
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build();
        if let Some(expected) = expected {
            let mut session = built.expect("effective pins determine legal Host cover owners");
            let plan = session.heterogeneous_plan().unwrap();
            assert!(plan.is_compiled_host_cover());
            assert_eq!(
                nodes
                    .iter()
                    .map(|id| plan.node_placement[id])
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                plan.transfers.len(),
                usize::from(expected[0] != expected[1])
            );
            let report = session.placement_plan().unwrap();
            assert_eq!(report.selected_by_region_cost, expected[0] != expected[1]);
            let pinned = report
                .partitions
                .iter()
                .find(|region| region.nodes.contains(&nodes[0]))
                .unwrap();
            assert!(matches!(
                pinned.rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
            for (index, provider) in [first, second, exclusive].into_iter().enumerate() {
                let ep = EpId(index as u32);
                assert_eq!(
                    provider.compiled_host_claims.lock().unwrap().len(),
                    expected.iter().filter(|&&owner| owner == ep).count()
                );
                if !expected.contains(&ep) {
                    assert!(
                        provider
                            .host_model_paths
                            .as_ref()
                            .unwrap()
                            .lock()
                            .unwrap()
                            .is_empty()
                    );
                }
            }
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [1., 0., 3., 0.]
            );
        } else {
            assert!(matches!(built, Err(SessionError::UnsupportedOp { .. })));
            for (index, provider) in [first, second, exclusive].into_iter().enumerate() {
                assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(!priced && mixed && index < 2)
                );
            }
        }
    }
}

#[test]
fn unpinned_host_placement_keeps_required_provider_preparation_for_ineligible_candidates() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![y]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    graph.insert_node(expand);
    let mut primary = AcceleratorEp::new(vec!["Unsqueeze"]);
    primary.device = DeviceId::cpu();
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let primary = Arc::new(primary);
    let mut other = AcceleratorEp::new(vec![]);
    other.device = DeviceId::cpu();
    other.host_model_paths = Some(ModelPathLog::default());
    other.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(DeviceProfile::new("bounded Host compiler"))
            .with_memory_capacity_bytes(1 << 20),
    );
    let other = Arc::new(other);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(primary.clone()).then(other.clone()),
        )
        .option("optimization", "none")
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build()
        .unwrap();
    assert!(session.exec.adopted_native_host_program());
    assert_eq!(
        *primary.host_root_rewrite_limits.lock().unwrap(),
        [(true, false)]
    );
    for provider in [primary, other] {
        assert!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
    }
    let x = Tensor::from_f32(&[2], &[-1., 3.]).unwrap();
    let output = session.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].shape, [1, 2]);
    assert_eq!(output[0].to_vec_f32(), [-1., 3.]);
}

#[test]
fn unpinned_host_placement_rejects_malformed_source_before_offer_discovery() {
    let mut graph = build_chain(&["Relu"]);
    let id = graph.nodes().keys().next().unwrap();
    graph.node_mut(id).set_domain("missing.import");
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    let provider = Arc::new(provider);
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(provider.clone()).then(provider.clone()),
        )
        .option("optimization", "none")
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build();
    let error = result.err().expect("a node must declare its domain import");
    if crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            error.to_string().contains("no corresponding opset_import"),
            "{error}"
        );
    }
    assert!(
        provider
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn exclusive_host_placement_preserves_export_and_reports_selected_compile_failure() {
    let graph = build_chain(&["Relu"]);
    for handles_ep_context in [true, false] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.handles_ep_context = handles_ep_context;
        let queries = ModelPathLog::default();
        provider.host_model_paths = Some(queries.clone());
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider)),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build();
        if handles_ep_context {
            let mut session = result.unwrap();
            assert!(
                !session
                    .placement_plan()
                    .unwrap()
                    .heterogeneous
                    .is_compiled_host_cover()
            );
            assert!(queries.lock().unwrap().is_empty());
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        } else {
            let error = result
                .err()
                .expect("a failed selected Compile must not use leaf kernels");
            assert!(
                matches!(
                    &error,
                    SessionError::RegionBuild {
                        provider, region, source: nxrt_ep_api::EpError::KernelFailed(message),
                    } if provider == "accel_ep"
                        && region.contains("ai.onnx::Relu@17")
                        && message == "recorded model source path"
                ),
                "{error}"
            );
            assert_eq!(queries.lock().unwrap().len(), 2);
        }
    }
}

#[test]
fn explicit_host_placement_probes_only_the_assigned_root() {
    let graph = build_chain(&["Relu"]);
    let node = graph.nodes().keys().next().unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (decline, fail_compile) in [(false, false), (true, false), (false, true)] {
        let unused_probes = Arc::new(AtomicUsize::new(0));
        let mut unused = AcceleratorEp::new(vec!["Relu"]);
        unused.device = DeviceId::cpu();
        unused.host_root_probes = Some(unused_probes.clone());
        unused.host_root_failure = Some("unassigned Host root was probed");
        unused.unavailable_kernel = true;

        let chosen_probes = Arc::new(AtomicUsize::new(0));
        let mut chosen = AcceleratorEp::new(if decline { vec![] } else { vec!["Relu"] });
        if decline {
            chosen.claim_only.push("Relu");
        }
        chosen.device = DeviceId::cpu();
        chosen.host_root_probes = Some(chosen_probes.clone());
        chosen.host_root_failure = fail_compile.then_some("assigned Host root failed to compile");
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(unused)).then(Arc::new(chosen)),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build();
        assert_eq!(unused_probes.load(Ordering::Relaxed), 0);
        assert_eq!(chosen_probes.load(Ordering::Relaxed), 1);
        if fail_compile {
            let error = result.err().expect("an accepted failure must be terminal");
            assert!(
                error
                    .to_string()
                    .contains("assigned Host root failed to compile"),
                "{error}"
            );
            continue;
        }
        let mut session = result.unwrap();
        assert_eq!(session.exec.adopted_native_host_program(), !decline);
        assert_eq!(
            session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .node_placement[&node],
            EpId(1)
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
}

#[test]
fn forwarding_only_placement_does_not_probe_an_unassigned_root() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let value = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(value);
    graph.add_output(value);
    let probes = Arc::new(AtomicUsize::new(0));
    let mut excluded = AcceleratorEp::new(vec![]);
    excluded.device = DeviceId::cpu();
    excluded.host_root_probes = Some(probes.clone());
    excluded.host_root_failure = Some("a forwarding-only plan did not assign this provider");
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(Arc::new(excluded)).then(cpu_slot(1).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
        .build()
        .unwrap();
    assert!(
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement
            .is_empty()
    );
    assert_eq!(probes.load(Ordering::Relaxed), 0);
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);

    let weights = weights();
    let mut exclusive = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .unwrap();
    assert_eq!(exclusive.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
}

#[test]
fn assigned_host_root_prepares_the_expanded_plan_without_changing_it() {
    let mut graph = build_chain(&["DropBody"]);
    graph.set_opset_import("custom.domain", 1);
    let call = graph.nodes().keys().next().unwrap();
    graph.node_mut(call).set_domain("custom.domain");
    let mut body = build_chain(&["Dropout"]);
    let dropout = body.nodes().keys().next().unwrap();
    body.set_node_outputs(dropout, vec![Some(body.outputs()[0]), None]);
    let function = ModelFunction {
        declaration: onnx::FunctionProto {
            domain: "custom.domain".into(),
            name: "DropBody".into(),
            input: vec!["x".into()],
            output: vec!["t0".into()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            ..Default::default()
        },
        body,
    };
    graph.model_functions.insert(function.key(), function);
    let mut provider = AcceleratorEp::new(vec!["Dropout"]);
    provider.device = DeviceId::cpu();
    provider.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let provider = Arc::new(provider);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let plan = PlacementPlanner::new(vec![EpCandidate::from_provider(EpId(0), provider.clone())])
        .with_control(PlacementControl::new().require_exclusive(EpId(0)))
        .plan(&graph, Some(weights.as_ref()), &limits)
        .unwrap();
    let expanded = plan
        .heterogeneous
        .legalized_graph
        .as_ref()
        .expect("planner expands DropBody");
    let expanded_node = expanded.nodes().values().next().unwrap();
    assert_eq!(expanded_node.op_type, "Dropout");
    assert_eq!(expanded_node.outputs().len(), 2);
    assert!(expanded_node.outputs()[1].is_none());
    let mut session = crate::session_build::build_ordered(
        graph,
        weights,
        crate::ExecutionProviderOrder::new(provider.clone()),
        None,
        None,
        crate::SessionRuntimePolicy::default(),
        Default::default(),
        false,
        &limits,
        None,
        None,
        Some(plan.heterogeneous.clone()),
        true,
    )
    .unwrap();
    assert!(session.adopted_native_host_program());
    assert_eq!(
        *provider.host_root_output_arities.lock().unwrap(),
        [vec![1]]
    );
    assert!(expanded_node.outputs()[1].is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [-1., 2., -3., 4.]
    );
}

#[test]
fn private_host_root_retains_the_exact_prepared_resource_envelope() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, ledger).unwrap())
        .unwrap();
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap());
    let resources =
        Arc::new(ExecutionResources::new(cpu.resource_domain().unwrap().clone(), vec![]).unwrap());
    let graph = build_chain(&["Relu"]);
    let build = |provider: Arc<dyn ExecutionProvider>, resources| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(provider)
            .execution_resources(resources)
            .build()
    };
    let mut session = build(cpu.clone(), resources.clone()).unwrap();
    assert!(session.exec.adopted_native_host_program());
    let actual = session
        .exec
        .single()
        .unwrap()
        .execution_resources()
        .unwrap();
    assert!(Arc::ptr_eq(actual, &resources));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 4.]);
    assert!(outputs[0].managed_allocation_identity().is_some());

    let foreign = Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let error = build(cpu, foreign)
        .err()
        .expect("a foreign domain must be rejected");
    assert!(
        error.to_string().contains("different model domains"),
        "{error}"
    );

    let mut wrapped = AcceleratorEp::new(vec!["Relu"]);
    wrapped.inner = CpuExecutionProvider::initialized_with_resources(memory).unwrap();
    wrapped.device = DeviceId::cpu();
    wrapped.host_compiler_forks = Some(Arc::new(AtomicUsize::new(0)));
    wrapped.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    wrapped.host_root_drop_resources = true;
    let error = build(Arc::new(wrapped), resources)
        .err()
        .expect("a root cannot discard a prepared envelope");
    assert!(
        matches!(
            error,
            SessionError::Ep(EpError::KernelFailed(ref reason))
                if reason.contains("changed the resource envelope")
        ),
        "{error}"
    );
}

#[test]
fn private_host_root_cannot_drop_or_detach_declared_varying_axes() {
    let graph = build_chain(&["Relu"]);
    for (rename, expected) in [
        (false, "lost declared varying boundary extents"),
        (true, "changed ordered input ports"),
    ] {
        let mut compiled_source = graph.clone();
        if rename {
            compiled_source.declare_varying_boundary_extent("x", 0);
            compiled_source
                .value_mut(graph.inputs()[0])
                .set_name(Some("renamed".into()));
        }
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
        provider.host_root_input_graph = Some(Arc::new(compiled_source));
        let error = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(Arc::new(provider))
            .varying_boundary_extent("x", 0)
            .build()
            .err()
            .expect("an accepted Host root must keep declared axes even when currently static");
        assert!(
            matches!(
                error,
                SessionError::Internal(ref reason) if reason.contains(expected)
            ),
            "{error}"
        );
    }
}

#[test]
fn private_host_root_honors_the_optional_rewrite_limit() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, sum, y] = ["x", "a", "b", "sum", "y"]
        .map(|name| graph.create_named_value(name, DataType::Int64, static_shape([2])));
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(a, inline_i64(&[2], &[1, -2]));
    graph.set_initializer(b, inline_i64(&[2], &[3, 5]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(sum)],
        vec![y],
    ));
    let input = Tensor::from_i64(&[2], &[2, -5]).unwrap();
    for (level, folds) in [("none", false), ("basic", true)] {
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .option("optimization", level)
            .build()
            .unwrap();
        assert!(session.exec.adopted_native_host_program(), "{level}");
        assert_eq!(session.graph().is_initializer(sum), folds, "{level}");
        assert_eq!(
            session.graph().num_nodes(),
            if folds { 1 } else { 2 },
            "{level}"
        );
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [6, -2]
        );
    }
}

#[test]
fn ordered_host_root_uses_next_candidate_after_decline_but_not_after_failure() {
    let graph = build_chain(&["Relu"]);
    for (legacy_wins, failure) in [
        (false, None),
        (false, Some("accepted ordered Host root failed to compile")),
        (true, None),
    ] {
        let probes: [_; 3] = std::array::from_fn(|_| Arc::new(AtomicUsize::new(0)));
        let mut first = if legacy_wins {
            AcceleratorEp::claim_only(vec!["Relu"])
        } else {
            AcceleratorEp::new(vec!["Neg"])
        };
        let first_device = first.device_id();
        first.host_root_probes = Some(probes[0].clone());
        let mut second = AcceleratorEp::new(vec!["Relu"]);
        second.device = DeviceId::cpu();
        second.host_root_probes = Some(probes[1].clone());
        second.host_root_failure = failure;
        second.must_not_probe.push("Relu");
        let mut last = AcceleratorEp::new(vec!["Relu"]);
        last.host_root_probes = Some(probes[2].clone());
        last.must_not_probe.push("Relu");
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(first))
                    .then(Arc::new(second))
                    .then(Arc::new(last)),
            )
            .build();
        if let Some(reason) = failure {
            let Err(error) = result else {
                panic!("an accepted Host root failure must not try another provider");
            };
            assert!(error.to_string().contains(reason), "{error}");
        } else {
            let mut session = result.unwrap();
            assert_eq!(session.exec.adopted_native_host_program(), !legacy_wins);
            assert_eq!(
                session.device_id(),
                if legacy_wins {
                    first_device
                } else {
                    DeviceId::cpu()
                }
            );
            let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        }
        assert_eq!(
            probes.map(|probe| probe.load(Ordering::Relaxed)),
            [1, usize::from(!legacy_wins), 0],
        );
    }
}

#[test]
fn ordered_host_root_does_not_bypass_the_candidates_port_or_device_contract() {
    for mutable_default in [false, true] {
        let mut graph = build_chain(&["Relu"]);
        let probes = Arc::new(AtomicUsize::new(0));
        let mut candidate = AcceleratorEp::new(vec!["Relu"]);
        candidate.host_root_probes = Some(probes.clone());
        if mutable_default {
            graph.set_initializer(graph.inputs()[0], inline_f32(&[4], &[1.; 4]));
            candidate.device = DeviceId::cpu();
            candidate.reject_initializer_defaults = true;
        }
        let Err(error) = crate::InferenceSession::builder()
            .model_graph(graph, weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(candidate)).then(cpu_slot(1).provider),
            )
            .build()
        else {
            panic!("an ordered Host root must respect the selected candidate's admission");
        };
        let reason = if mutable_default {
            "does not declare overridable initializer input support"
        } else {
            "returned a compiled Host root on"
        };
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(
            probes.load(Ordering::Relaxed),
            usize::from(!mutable_default)
        );
    }
}

#[test]
fn automatic_memory_cpu_compiles_complete_roots_without_changing_defaults() {
    let mut graph = Graph::new();
    graph.ir_version = Some(8);
    graph.set_opset_import("", 13);
    let n = graph.intern_symbol("rows");
    let [x, weight, sum] = ["x", "weight", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![n.into()]));
    graph.set_inputs(vec![x, weight]);
    graph.add_output(sum);
    graph.set_initializer(weight, inline_f32(&[2], &[2., 3.]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![sum],
    ));
    let mut split = graph.clone();
    let neg = split.create_named_value("neg", DataType::Float32, vec![n.into()]);
    split.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![neg]));
    split.add_output(neg);
    let mut forwarding = graph.clone();
    let constant = forwarding.create_named_value("constant", DataType::Float32, static_shape([1]));
    forwarding.set_initializer(constant, inline_f32(&[1], &[11.]));
    forwarding.set_outputs(vec![x, sum, weight, constant]);

    let short = Tensor::from_f32(&[2], &[0., 1.]).unwrap();
    let long = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
    let override_weight = Tensor::from_f32(&[3], &[1., 10., 100.]).unwrap();
    let cpu_builder = || crate::InferenceSession::builder().device(crate::DevicePreference::Cpu);
    for (graph, forwards) in [(graph, false), (split, false), (forwarding, true)] {
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        let weights = Arc::new(nxrt_loader::WeightStore::new());
        let bound = cpu_builder()
            .model_graph(graph.clone(), weights.clone())
            .build()
            .unwrap();
        assert!(Arc::ptr_eq(bound.initializer_store(), &weights));
        let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
        let configured = crate::InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights.clone(),
            Path::new("."),
            cpu.clone(),
            None,
        )
        .unwrap();
        fn linked_cpu(provider: &dyn ExecutionProvider) -> &CpuExecutionProvider {
            provider
                .as_any()
                .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
                .unwrap()
        }
        let configured_from_bytes = cpu_builder()
            .model_bytes(bytes.clone())
            .execution_provider(cpu.clone())
            .build()
            .unwrap();
        let direct_with_fallback = crate::InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights.clone(),
            Path::new("."),
            cpu.clone(),
            Some(cpu.clone()),
        )
        .unwrap();
        let uninitialized = Arc::new(CpuExecutionProvider::new().unwrap());
        let uninitialized_direct = crate::InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights,
            Path::new("."),
            uninitialized.clone(),
            None,
        )
        .unwrap();
        assert!(
            linked_cpu(configured.exec.memory_owner())
                .shares_host_allocation_context(linked_cpu(cpu.as_ref()))
        );
        assert!(
            linked_cpu(configured_from_bytes.exec.memory_owner())
                .shares_host_allocation_context(linked_cpu(cpu.as_ref()))
        );
        let modes = [
            (crate::InferenceSession::from_graph(graph).unwrap(), true),
            (
                cpu_builder().model_bytes(bytes.clone()).build().unwrap(),
                true,
            ),
            (bound, true),
            (configured, true),
            (configured_from_bytes, true),
            (direct_with_fallback, false),
            (uninitialized_direct, false),
            (
                cpu_builder()
                    .model_bytes(bytes)
                    .execution_provider(uninitialized)
                    .build()
                    .unwrap(),
                false,
            ),
        ];
        for (mut session, expected_root) in modes {
            assert_eq!(session.exec.adopted_native_host_program(), expected_root);
            let defaults = [("x", &short)];
            let overridden = [("x", &long), ("weight", &override_weight)];
            for (inputs, expected_sum, expected_weight) in [
                (defaults.as_slice(), &[2., 4.][..], &[2., 3.][..]),
                (overridden.as_slice(), &[5., 15., 106.], &[1., 10., 100.]),
                (defaults.as_slice(), &[2., 4.], &[2., 3.]),
            ] {
                let outputs = session.run(inputs).unwrap();
                assert_eq!(outputs[usize::from(forwards)].to_vec_f32(), expected_sum,);
                if forwards {
                    assert_eq!(outputs.len(), 4);
                    assert_eq!(outputs[0].to_vec_f32(), inputs[0].1.to_vec_f32());
                    assert_eq!(outputs[2].to_vec_f32(), expected_weight);
                    assert_eq!(outputs[3].to_vec_f32(), [11.]);
                }
            }
        }
    }
}

#[test]
fn automatic_cpu_root_rebinds_unknown_rank_without_changing_initializer_defaults() {
    let mut graph = Graph::new();
    graph.ir_version = Some(8);
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    graph.value_mut(x).clear_shape();
    graph.value_mut(y).clear_shape();
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(x, inline_f32(&[2], &[2., -3.]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));

    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    assert!(session.exec.adopted_native_host_program());
    let original = session.run(&[]).unwrap();
    assert_eq!(original[0].shape, [2]);
    let override_input = Tensor::from_f32(&[1, 2], &[-4., 5.]).unwrap();
    let changed = session.run(&[("x", &override_input)]).unwrap();
    assert_eq!(changed[0].shape, [1, 2]);
    assert_eq!(changed[0].to_vec_f32(), [4., -5.]);
    let restored = session.run(&[]).unwrap();
    assert_eq!(restored[0].shape, [2]);
    assert_eq!(restored[0].to_vec_f32(), [-2., 3.]);
    assert_eq!(original[0].to_vec_f32(), [-2., 3.]);
    assert_eq!(changed[0].to_vec_f32(), [4., -5.]);
}

#[test]
fn automatic_file_cpu_prefers_one_owned_region_without_losing_alias_bindings() {
    struct Models(std::path::PathBuf);
    impl Drop for Models {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0.join("whole.onnx"));
            let _ = std::fs::remove_file(self.0.join("split.onnx"));
            let _ = std::fs::remove_file(self.0.join("managed.onnx"));
            let _ = std::fs::remove_file(self.0.join("string_ports.onnx"));
            let _ = std::fs::remove_file(self.0.join("dynamic.onnx"));
            let _ = std::fs::remove_file(self.0.join("dynamic_split.onnx"));
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    let dir = Models(std::env::temp_dir().join(format!(
        "nxrt-default-host-region-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    std::fs::create_dir(&dir.0).unwrap();
    let whole = dir.0.join("whole.onnx");
    let split = dir.0.join("split.onnx");
    let managed = dir.0.join("managed.onnx");
    let string_ports = dir.0.join("string_ports.onnx");
    let dynamic = dir.0.join("dynamic.onnx");
    let dynamic_split = dir.0.join("dynamic_split.onnx");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let neg = graph.create_named_value("neg", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![neg]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(neg)], vec![y]));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &whole).unwrap();
    let extra = graph.create_named_value("extra", DataType::Float32, static_shape([2]));
    let abs = graph.create_named_value("abs", DataType::Float32, static_shape([2]));
    graph.add_input(extra);
    graph.set_outputs(vec![abs, y]);
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(extra)], vec![abs]));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &split).unwrap();
    let mut labels = Graph::new();
    labels.set_opset_import("", 29);
    labels.set_opset_import("ai.onnx.ml", 1);
    let input = labels.create_named_value("input", DataType::Int64, static_shape([2]));
    let text = labels.create_named_value("text", DataType::String, static_shape([2]));
    let output = labels.create_named_value("output", DataType::Int64, static_shape([2]));
    labels.add_input(input);
    labels.add_output(output);
    for (from, to) in [(input, text), (text, output)] {
        let mut mapper = Node::new(NodeId(0), "CategoryMapper", vec![Some(from)], vec![to]);
        mapper.set_domain("ai.onnx.ml");
        mapper
            .attributes
            .insert("cats_int64s".into(), nxrt_ir::Attribute::Ints(vec![1, 2]));
        mapper.attributes.insert(
            "cats_strings".into(),
            nxrt_ir::Attribute::Strings(vec![b"one".to_vec(), b"two".to_vec()]),
        );
        labels.insert_node(mapper);
    }
    nxrt_loader::write_model(&nxrt_loader::Model::new(&labels), &managed).unwrap();
    let mut strings = Graph::new();
    strings.ir_version = Some(8);
    strings.set_opset_import("", 20);
    let input = strings.create_named_value("text", DataType::String, static_shape([2]));
    let output = strings.create_named_value("joined", DataType::String, static_shape([2]));
    strings.add_input(input);
    strings.add_output(output);
    strings.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: Some("text".into()),
            dtype: DataType::String,
            dims: vec![2],
            data: Vec::new().into(),
            strings: vec![b"red".to_vec(), b"blue".to_vec()].into(),
        })),
    );
    strings.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![output],
    ));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&strings), &string_ports).unwrap();
    let mut symbolic = Graph::new();
    symbolic.ir_version = Some(8);
    symbolic.set_opset_import("", 29);
    let rows = symbolic.intern_symbol("rows");
    let [x, weight, sum] = ["x", "weight", "sum"]
        .map(|name| symbolic.create_named_value(name, DataType::Float32, vec![rows.into()]));
    symbolic.set_inputs(vec![x, weight]);
    symbolic.add_output(sum);
    symbolic.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [2_f32, 3.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    symbolic.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![sum],
    ));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&symbolic), &dynamic).unwrap();
    let extra = symbolic.create_named_value("extra", DataType::Float32, vec![rows.into()]);
    symbolic.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![extra]));
    symbolic.add_output(extra);
    nxrt_loader::write_model(&nxrt_loader::Model::new(&symbolic), &dynamic_split).unwrap();

    let mut selected = crate::InferenceSession::builder()
        .model(&whole)
        .build()
        .unwrap();
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(selected.exec.adopted_native_host_program());
    assert!(nxrt_loader::encode_model(&nxrt_loader::Model::new(selected.graph())).is_ok());
    selected.set_release_dead_values(true);
    let mut state = Tensor::from_f32(&[2, 2], &[1., -2., 3., -4.]).unwrap();
    let alias = crate::ExternalTensorBinding::alias_host("x", "y", &mut state);
    // SAFETY: this exclusive Host tensor stays live through the synchronous
    // CPU call, which must read x before publishing y to the same storage.
    let (outputs, _) = unsafe {
        selected.run_with_external_tensor_bindings(crate::RegionInputs::Tensors(&[]), &mut [alias])
    }
    .unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(state.to_vec_f32(), [0., 2., 0., 4.]);

    let mut padded = selected
        .allocate_device_binding_fixed_strides("", "y", DataType::Float32, vec![2, 3], vec![2, 2])
        .unwrap();
    let initialized: Vec<_> = [91_f32, 91., 79., 91., 91., 83.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    padded.write_bytes(0, &initialized).unwrap();
    assert!(selected.enable_verify_sibling().unwrap());
    let input = Tensor::from_f32(&[2, 2], &[-1., 2., -3., 4.]).unwrap();
    let outputs = selected
        .run_verify_sibling_with_device_bindings(
            &[("x", &input)],
            std::slice::from_mut(&mut padded),
        )
        .unwrap();
    assert!(outputs[0].is_none());
    let physical: Vec<_> = padded
        .read_bytes()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(physical, [1., 0., 79., 3., 0., 83.]);

    let custom = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_graph_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
            weights(),
            OnnxLoadLimits::default(),
        )));
    for session in [
        crate::InferenceSession::builder()
            .model(&whole)
            .execution_provider(Arc::new(custom))
            .build()
            .unwrap(),
        crate::InferenceSession::builder()
            .model(&whole)
            .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .build()
            .unwrap(),
        crate::InferenceSession::builder()
            .model(&whole)
            .option("ep.context_enable", "1")
            .build()
            .unwrap(),
    ] {
        assert!(!session.exec.adopted_native_host_program());
    }
    let mut split = crate::InferenceSession::builder()
        .model(&split)
        .build()
        .unwrap();
    assert!(split.exec.adopted_native_host_program());
    let extra = Tensor::from_f32(&[2], &[-5., 6.]).unwrap();
    let outputs = split.run(&[("extra", &extra), ("x", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [5., 6.]);
    assert_eq!(outputs[1].to_vec_f32(), [1., 0., 3., 0.]);
    let mut managed = crate::InferenceSession::builder()
        .model(managed)
        .build()
        .unwrap();
    assert!(managed.exec.adopted_native_host_program());
    let input = Tensor::from_i64(&[2], &[1, 2]).unwrap();
    assert_eq!(
        managed.run(&[("input", &input)]).unwrap()[0].to_vec_i64(),
        [1, 2]
    );
    let mut strings = crate::InferenceSession::builder()
        .model(&string_ports)
        .build()
        .unwrap();
    let mut ordinary_strings = crate::InferenceSession::builder()
        .model(&string_ports)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(strings.exec.adopted_native_host_program());
    assert!(!ordinary_strings.exec.adopted_native_host_program());
    let first = strings.run(&[]).unwrap().pop().unwrap();
    let text = Tensor::from_strings(vec![2], vec!["".into(), "violet".into()]).unwrap();
    let borrowed = [("text", &text)];
    for (feeds, expected) in [
        (borrowed.as_slice(), ["", "violetviolet"]),
        (&[][..], ["redred", "blueblue"]),
    ] {
        let actual = strings.run(feeds).unwrap();
        let reference = ordinary_strings.run(feeds).unwrap();
        assert_eq!(actual[0].as_strings().unwrap(), expected);
        assert_eq!(actual[0].as_strings(), reference[0].as_strings());
    }
    assert_eq!(first.as_strings().unwrap(), ["redred", "blueblue"]);

    let short = Tensor::from_f32(&[2], &[0., 1.]).unwrap();
    let long = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
    let replacement = Tensor::from_f32(&[3], &[1., 10., 100.]).unwrap();
    for model in [dynamic, dynamic_split] {
        let mut dynamic = crate::InferenceSession::builder()
            .model(model)
            .build()
            .unwrap();
        assert!(dynamic.exec.adopted_native_host_program());
        assert_eq!(dynamic.graph().overridable_initializer_inputs().count(), 1);
        let retained = dynamic.run(&[("x", &short)]).unwrap();
        assert_eq!(retained[0].to_vec_f32(), [2., 4.]);
        let updated = dynamic
            .run(&[("x", &long), ("weight", &replacement)])
            .unwrap();
        assert_eq!(updated[0].to_vec_f32(), [5., 15., 106.]);
        assert!(matches!(
            dynamic.run(&[("x", &long)]),
            Err(SessionError::SymbolConflict { symbol, first: 3, second: 2 }) if symbol == "rows"
        ));
        assert_eq!(
            dynamic.run(&[("x", &short)]).unwrap()[0].to_vec_f32(),
            [2., 4.]
        );
        assert_eq!(retained[0].to_vec_f32(), [2., 4.]);
    }
}

#[test]
fn automatic_file_cpu_preserves_portable_random_state() {
    struct ModelFile(std::path::PathBuf);
    impl Drop for ModelFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = ModelFile(std::env::temp_dir().join(format!(
        "nxrt-default-host-random-{}-{}.onnx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let [x, sample] = ["x", "sample"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![rows.into()]));
    graph.add_input(x);
    graph.add_output(sample);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![sample]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(42.0));
    graph.insert_node(random);
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &path.0).unwrap();
    let mut adopted = crate::InferenceSession::builder()
        .model(&path.0)
        .build()
        .unwrap();
    let mut ordinary = crate::InferenceSession::builder()
        .model(&path.0)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(adopted.exec.adopted_native_host_program());
    assert!(!ordinary.exec.adopted_native_host_program());
    let capture = |session: &mut crate::InferenceSession| {
        let mut states = Vec::new();
        session
            .visit_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                states.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(states.len(), 1);
        states.pop().unwrap()
    };
    let run = |session: &mut crate::InferenceSession, len| {
        let input = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        session.run(&[("x", &input)]).unwrap()
    };
    let initial = capture(&mut adopted);
    assert!(
        adopted
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    assert!(
        ordinary
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    assert_eq!(initial, capture(&mut ordinary));
    assert_byte_identical(&run(&mut adopted, 2), &run(&mut ordinary, 2));
    let advanced = capture(&mut ordinary);
    assert_eq!(advanced, capture(&mut adopted));
    let expected = run(&mut ordinary, 5);
    assert_byte_identical(&run(&mut adopted, 5), &expected);

    adopted
        .visit_node_execution_states(|path, state| {
            assert_eq!(path, &advanced.0);
            assert_eq!(state.portable_schema(), advanced.1);
            state.restore_portable(&advanced.2)?;
            Ok(())
        })
        .unwrap();
    assert_byte_identical(&run(&mut adopted, 5), &expected);
    for session in [&adopted, &ordinary] {
        let mut codecs = Vec::new();
        session
            .visit_initial_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                codecs.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(codecs, std::slice::from_ref(&initial));
    }
    assert_eq!(capture(&mut adopted), capture(&mut ordinary));
}

#[test]
fn automatic_file_cpu_preserves_nested_portable_state() {
    struct ModelFile(std::path::PathBuf);
    impl Drop for ModelFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = ModelFile(std::env::temp_dir().join(format!(
        "nxrt-default-host-nested-{}-{}.onnx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let x = graph.create_named_value("x", DataType::Float32, vec![rows.into()]);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let sample = graph.create_named_value("sample", DataType::Float32, vec![rows.into()]);
    graph.set_inputs(vec![x, condition]);
    graph.add_output(sample);
    let branch = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![sample],
    ));
    for (name, seed) in [("then_branch", 42.), ("else_branch", 7.)] {
        let mut body = Graph::new();
        let rows = body.intern_symbol("rows");
        let x = body.create_named_value("x", DataType::Float32, vec![rows.into()]);
        let result = body.create_named_value("result", DataType::Float32, vec![rows.into()]);
        let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![result]);
        random
            .attributes
            .insert("seed".into(), nxrt_ir::Attribute::Float(seed));
        body.insert_node(random);
        body.add_output(result);
        graph.set_subgraph(branch, name, body);
    }
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &path.0).unwrap();
    let mut adopted = crate::InferenceSession::builder()
        .model(&path.0)
        .build()
        .unwrap();
    let mut ordinary = crate::InferenceSession::builder()
        .model(&path.0)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(adopted.exec.adopted_native_host_program());
    assert!(!ordinary.exec.adopted_native_host_program());

    let snapshot = |session: &mut crate::InferenceSession| {
        let mut states = Vec::new();
        session
            .visit_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                states.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(states.len(), 2);
        states
    };
    let run = |session: &mut crate::InferenceSession, choice, len| {
        let x = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(choice)]).unwrap();
        session
            .run(&[("x", &x), ("condition", &condition)])
            .unwrap()
    };
    assert_eq!(snapshot(&mut adopted), snapshot(&mut ordinary));
    assert_byte_identical(&run(&mut adopted, true, 2), &run(&mut ordinary, true, 2));
    let saved = snapshot(&mut ordinary);
    assert_eq!(snapshot(&mut adopted), saved);
    let turns = [(true, 5), (false, 7), (true, 2)];
    let expected: Vec<_> = turns
        .into_iter()
        .map(|(choice, len)| {
            let expected = run(&mut ordinary, choice, len);
            assert_byte_identical(&run(&mut adopted, choice, len), &expected);
            assert_eq!(snapshot(&mut adopted), snapshot(&mut ordinary));
            expected
        })
        .collect();
    adopted
        .visit_node_execution_states(|path, state| {
            let (_, schema, bytes) = saved
                .iter()
                .find(|(saved_path, _, _)| saved_path == path)
                .unwrap();
            assert_eq!(state.portable_schema(), *schema);
            state.restore_portable(bytes)?;
            Ok(())
        })
        .unwrap();
    for ((choice, len), expected) in turns.into_iter().zip(&expected) {
        assert_byte_identical(&run(&mut adopted, choice, len), expected);
    }
    assert_eq!(snapshot(&mut adopted), snapshot(&mut ordinary));
}

#[test]
fn compile_only_cpu_rejects_malformed_artifacts_before_declining_the_owner() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    for (name, op) in [("a", "Abs"), ("b", "Neg")] {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2]));
        let output = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let selected = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_provider(cpu.clone())
        .build()
        .unwrap();
    let provider_order = crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
        &weights,
        OnnxLoadLimits::default(),
    ))
    .then(cpu);
    for missing in [false, true] {
        let mut malformed = selected.graph().clone();
        let nodes: Vec<_> = malformed.nodes().keys().collect();
        if missing {
            for id in nodes {
                let old = malformed.node(id);
                let mut stripped = Node::new(
                    id,
                    old.op_type.clone(),
                    old.inputs().to_vec(),
                    old.output_values().collect(),
                );
                stripped.set_domain(old.domain());
                stripped.version = old.version;
                malformed.replace_node(id, stripped);
            }
        } else {
            let id = *nodes.last().unwrap();
            let mut changed = malformed.node(id).clone();
            changed.set_inputs(vec![]);
            malformed.replace_node(id, changed);
        }
        let Err(error) = crate::InferenceSession::builder()
            .model_graph(malformed, weights.clone())
            .execution_providers(provider_order.clone())
            .build()
        else {
            panic!("a malformed CPU artifact cannot enter ordered placement");
        };
        assert!(
            matches!(
                &error,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderOperationFailed { .. }
                )
            ),
            "{error}"
        );
        let expected = if missing {
            "no in-process artifact"
        } else {
            "original ordered ports"
        };
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn selected_linked_cpu_rebinds_data_dependent_numeric_outputs() {
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};

    let weights = weights();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let resources = Arc::new(
        ExecutionResources::new(cpu.resource_domain().unwrap().clone(), Vec::new()).unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([6]));
    let active = graph.create_named_value("active", DataType::Float32, static_shape([6]));
    let mask = graph.create_named_value("mask", DataType::Bool, static_shape([6]));
    let count = graph.intern_symbol("count");
    let filtered = graph.create_named_value(
        "filtered",
        DataType::Float32,
        vec![nxrt_ir::Dim::Symbolic(count)],
    );
    let size = graph.create_named_value("size", DataType::Int64, static_shape([]));
    graph.add_input(x);
    graph.add_input(mask);
    graph.set_outputs(vec![filtered, size]);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![active]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Compress",
        vec![Some(active), Some(mask)],
        vec![filtered],
    ));
    let size_node = graph.insert_node(Node::new(
        NodeId(0),
        "Size",
        vec![Some(filtered)],
        vec![size],
    ));

    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let mixed = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
    assert_eq!(
        mixed
            .into_iter()
            .flat_map(|claim| claim.node_ids)
            .collect::<Vec<_>>(),
        [relu, size_node],
        "mixed execution only offers caller-sized regions"
    );

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights)
        .execution_provider(cpu.clone())
        .execution_resources(resources)
        .build()
        .unwrap();
    assert!(selected.heterogeneous_placement_report().is_none());
    assert_eq!(selected.graph().nodes().len(), 3);
    for node in selected.graph().nodes().values() {
        assert!(node.requires_runtime_artifact());
        let body = cpu.get_kernel(node, &[], 1).unwrap();
        assert_eq!(
            body.has_kernel_sized_outputs(),
            node.output_values().any(|id| id == filtered)
        );
    }

    let cases: [([u8; 6], &[f32]); 4] = [
        ([0, 1, 1, 1, 0, 1], &[2., 3., 4., 6.]),
        ([0; 6], &[]),
        ([1, 0, 0, 0, 0, 1], &[0., 6.]),
        ([1; 6], &[0., 2., 3., 4., 0., 6.]),
    ];
    let x = Tensor::from_f32(&[6], &[-1., 2., 3., 4., -5., 6.]).unwrap();
    for (selection, expected) in cases {
        let mask = Tensor::from_raw(DataType::Bool, vec![6], &selection).unwrap();
        let feeds = [("x", &x), ("mask", &mask)];
        let actual = selected.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [expected.len()]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_eq!(actual[1].to_vec_i64(), [expected.len() as i64]);
        assert_byte_identical(&actual, &reference(&graph, &feeds));
    }
    drop(selected);
    drop(cpu);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn selected_linked_cpu_preserves_kernel_owned_mode_when_shape_resolution_succeeds() {
    for lengths in [&[0][..], &[2, 5, 0][..]] {
        let weights = weights();
        let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let shape = if lengths.len() == 1 {
            static_shape([0])
        } else {
            vec![nxrt_ir::Dim::Symbolic(graph.intern_symbol("length"))]
        };
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_provider(cpu.clone())
            .build()
            .unwrap();
        let node = selected.graph().nodes().values().next().unwrap();
        assert!(
            cpu.get_kernel(node, &[], 1)
                .unwrap()
                .has_kernel_sized_outputs()
        );
        for &len in lengths {
            let input = Tensor::from_f32(&[len], &vec![2.; len]).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, [len]);
            assert_eq!(actual[0].to_vec_f32(), vec![-2.; len]);
        }
    }
}

fn fixed_private_if_graph() -> Graph {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("", 11);
    let captured = graph.outputs()[0];
    graph.value_mut(captured).set_name(Some("captured".into()));
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.add_input(condition);
    graph.set_outputs(vec![output]);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for (name, op) in [("then_branch", "Identity"), ("else_branch", "Neg")] {
        let mut body = Graph::new();
        let capture = body.create_named_value("captured", DataType::Float32, static_shape([4]));
        let result = body.create_named_value("result", DataType::Float32, static_shape([4]));
        let expanded = body.create_named_value("expanded", DataType::Float32, static_shape([4, 1]));
        let squeezed = body.create_named_value("squeezed", DataType::Float32, static_shape([4]));
        for (op, from, to) in [
            ("Unsqueeze", capture, expanded),
            ("Squeeze", expanded, squeezed),
        ] {
            let mut node = Node::new(NodeId(0), op, vec![Some(from)], vec![to]);
            node.attributes
                .insert("axes".into(), Attribute::Ints(vec![1]));
            body.insert_node(node);
        }
        body.insert_node(Node::new(NodeId(0), op, vec![Some(squeezed)], vec![result]));
        body.add_output(result);
        graph.set_subgraph(owner, name, body);
    }
    graph
}

#[test]
fn ordered_host_cover_can_keep_private_control_flow_after_whole_probes_decline() {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, HostRegionSearch,
        TensorBodyOutputStorage, TensorBodyRequest,
    };

    struct CallerBoundCompiler(nxrt_executor::NativeGraphCompiler);

    impl GraphKernelCompiler for CallerBoundCompiler {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
            search: HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if scope != GraphKernelScope::Unscoped {
                return Ok(Vec::new());
            }
            self.0
                .claim_host_regions(graph, leaf, retained, storage, scope, search)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile(request, leaf, shapes, opset)
        }
    }

    let graph = fixed_private_if_graph();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let nodes = graph.topological_order().unwrap();
    let partial = SourceRegionClaim::from_membership(&view, &members[..1], |n| n == members[0]);
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(CallerBoundCompiler(
                nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
            ))),
    );
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();

    for (hetero_enabled, fallback, fail_compile, partial_only) in [
        (false, None, false, false),
        (true, None, false, false),
        (true, Some(cpu_slot(2).provider), false, false),
        (true, None, true, false),
        (true, None, false, true),
    ] {
        let queries = ModelPathLog::default();
        let mut first = AcceleratorEp::new(vec![]);
        first.host_model_paths = Some(queries.clone());
        first.host_offers = Some(vec![if fail_compile {
            whole.clone()
        } else {
            partial.clone()
        }]);
        let first = Arc::new(first);
        let secondary: Arc<dyn ExecutionProvider> = if partial_only {
            Arc::new(AcceleratorEp::new(vec![]))
        } else {
            cpu.clone()
        };
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(first.clone()).then(secondary),
            false,
            hetero_enabled,
            fallback.clone(),
            None,
            &limits,
        );
        if fail_compile {
            let error = built
                .err()
                .expect("an accepted whole Host Compile is terminal");
            assert!(
                error.to_string().contains("recorded model source path"),
                "{error}"
            );
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&whole)
            );
            continue;
        }

        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        if partial_only {
            let error = built
                .err()
                .expect("private bodies require an exact whole offer");
            assert!(
                matches!(&error, SessionError::OrderedProviderDeclined { reason }
                if reason.contains("ai.onnx::Relu")),
                "{error}"
            );
            assert_eq!(queries.lock().unwrap().len(), 1);
            continue;
        }
        let mut session = built.expect("an exact Host offer can own both private branches");
        if let Some(fallback) = &fallback {
            assert!(queries.lock().unwrap().is_empty());
            assert!(Arc::ptr_eq(session.allocation_provider(), fallback));
        } else {
            assert_eq!(queries.lock().unwrap().len(), 1);
            let routing = session.routing().expect("bind the admitted Host region");
            let [region] = routing.program.plan.partitions.as_slice() else {
                panic!("private bodies must stay in one Host region");
            };
            assert_eq!(region.ep, EpId(1));
            assert_eq!(region.nodes, nodes);
            assert!(matches!(
                region.execution,
                PartitionExecution::CompiledHost(_)
            ));
            let source = routing.program.plan.legalized_graph.as_deref().unwrap();
            assert_eq!(source.opset_import(""), Some(11));
            assert_eq!(source.subgraphs().len(), 2);
        }
        for (then, expected) in [(1, [1., 0., 3., 0.]), (0, [-1., 0., -3., 0.])] {
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[then]).unwrap();
            assert_eq!(
                session
                    .run(&[("x", &input), ("condition", &condition)])
                    .unwrap()[0]
                    .to_vec_f32(),
                expected
            );
        }
    }
}

#[test]
fn fixed_host_assignments_keep_control_flow_private() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut unused = AcceleratorEp::new(vec![]);
    unused.device = DeviceId::cpu();
    unused.host_model_paths = Some(ModelPathLog::default());
    unused.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(DeviceProfile::new("unused bounded CPU"))
            .with_memory_capacity_bytes(1 << 20),
    );
    unused.must_not_probe = vec!["Relu", "If"];
    let unused = Arc::new(unused);
    let slots = crate::ExecutionProviderOrder::new(unused.clone()).then(cpu.clone());
    let order = graph.topological_order().unwrap();
    let all_nodes = || crate::RegionSelector::Nodes(order.iter().copied().collect());
    let pin_one = || crate::RegionSelector::Nodes([order[1]].into());
    for (policy, control, owner) in [
        (
            "exclusive",
            PlacementControl::new().require_exclusive(EpId(1)),
            EpId(1),
        ),
        (
            "pinned",
            PlacementControl::new().pin_region(all_nodes(), EpId(1)),
            EpId(1),
        ),
        (
            "partial pin on the region prefix",
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([order[0]].into()), EpId(1)),
            EpId(1),
        ),
        (
            "partial pin with only one provider",
            PlacementControl::new().pin_region(pin_one(), EpId(0)),
            EpId(0),
        ),
        (
            "partial phase pin",
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(pin_one(), EpId(1))],
                    ..Default::default()
                },
            ),
            EpId(1),
        ),
        (
            "phase pin overrides base pin",
            PlacementControl::new()
                .pin_region(all_nodes(), EpId(0))
                .phase_override(
                    crate::PhaseKind::General,
                    crate::PhasePlacementOverride {
                        pinned_regions: vec![(all_nodes(), EpId(1))],
                        ..Default::default()
                    },
                ),
            EpId(1),
        ),
        (
            "phase exclusion",
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ),
            EpId(1),
        ),
        (
            "excluded",
            PlacementControl::new().exclude_ep(EpId(0)),
            EpId(1),
        ),
    ] {
        let providers = if owner == EpId(0) {
            crate::ExecutionProviderOrder::new(cpu.clone())
        } else {
            slots.clone()
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(providers)
            .placement_control(control)
            .build()
            .unwrap_or_else(|error| panic!("{policy} Host assignment: {error}"));
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(plan.partitions[0].ep, owner);
        assert_eq!(plan.partitions[0].nodes, order);
        assert!(plan.transfers.is_empty());
        let source = plan.legalized_graph.as_deref().unwrap();
        assert_eq!(source.opset_import(""), Some(11));
        assert!(source.subgraphs().values().all(|body| {
            body.nodes().values().any(|node| {
                node.op_type == "Unsqueeze"
                    && node.inputs().len() == 1
                    && node.attributes.contains_key("axes")
            })
        }));

        let mut retained_output = None;
        for (take_then, values) in [
            (true, [-2., 3., -7., 8.]),
            (true, [2., -3., 7., -8.]),
            (false, [4., -1., 5., -9.]),
            (true, [-3., 2., 9., 7.]),
        ] {
            let condition =
                Tensor::from_raw(DataType::Bool, vec![], &[u8::from(take_then)]).unwrap();
            let x = Tensor::from_f32(&[4], &values).unwrap();
            let inputs = [("condition", &condition), ("x", &x)];
            let actual = session.run(&inputs).unwrap();
            assert_byte_identical(&actual, &reference(&graph, &inputs));
            if retained_output.is_none() {
                retained_output = actual.into_iter().next();
            }
        }
        assert_eq!(retained_output.unwrap().to_vec_f32(), [0., 3., 0., 8.]);
    }
    assert!(
        unused
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn controlled_host_competition_skips_implicit_or_split_private_body_comparisons() {
    let graph = fixed_private_if_graph();
    let candidate = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        Arc::new(provider)
    };
    let first = candidate();
    let second = candidate();
    let nodes = graph.topological_order().unwrap();
    let split = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0))
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1));
    for (control, compare) in [(PlacementControl::new(), false), (split, true)] {
        let builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(first.clone()).then(second.clone()),
            )
            .option("optimization", "none")
            .placement_control(control);
        let builder = if compare {
            builder.placement_cost_model(PlacementCostModel::new())
        } else {
            builder
        };
        let Err(error) = builder.build() else {
            panic!("implicit and split comparisons must still reject unsupported leaves");
        };
        assert!(matches!(error, SessionError::UnsupportedOp { .. }));
    }
    for provider in [first, second] {
        assert!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
        assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn private_control_flow_resource_admission_compares_only_exact_whole_offers() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let single = |member| {
        SourceRegionClaim::from_membership(&view, std::slice::from_ref(&member), |n| n == member)
    };
    let head = single(members[0]);
    let tail = single(members[1]);
    let mut extra_port = whole.clone();
    extra_port.output_values.extend(&head.output_values);
    let mut invalid = AcceleratorEp::new(vec![]);
    invalid.host_model_paths = Some(ModelPathLog::default());
    invalid.host_offers = Some(vec![head, tail, extra_port]);
    invalid.host_work_failure = Some("unusable control-flow offer was priced");

    let mut denied = AcceleratorEp::new(vec![]);
    denied.host_model_paths = Some(ModelPathLog::default());
    denied.host_offers = Some(vec![whole]);
    denied.host_work_failure = Some("resource-declined control-flow offer was priced");
    let denied = Arc::new(denied);
    let visits = Arc::new(Mutex::new(Vec::new()));
    let admissions = visits.clone();
    let slots = crate::ExecutionProviderOrder::new(Arc::new(invalid))
        .then(denied.clone())
        .then(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()));
    let builder = || {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(slots.clone())
            .option("optimization", "none")
    };
    let split = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(2));
    let Err(error) = builder()
        .placement_control(split)
        .compiled_host_placement(|_| {
            panic!("resource admission cannot authorize a control-flow cut")
        })
        .build()
    else {
        panic!("pins across providers cannot select an exact whole offer");
    };
    assert!(matches!(
        error,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    assert!(
        denied
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );

    let Err(error) = builder()
        .compiled_host_placement(|_| Err(SessionError::Internal("resource check failed".into())))
        .build()
    else {
        panic!("resource admission errors must stop Host cover selection");
    };
    assert!(matches!(error, SessionError::Internal(message) if message == "resource check failed"));

    let outputs = graph.outputs().to_vec();
    let mut session = builder()
        .compiled_host_placement(move |cover| {
            let [region] = cover.partitions.as_slice() else {
                panic!("private control flow must remain in one region");
            };
            assert_eq!(region.nodes, nodes);
            assert_eq!(region.outputs, outputs);
            assert!(cover.transfers.is_empty());
            admissions.lock().unwrap().push(region.ep);
            Ok(region.ep == EpId(2))
        })
        .build()
        .unwrap();
    assert_eq!(*visits.lock().unwrap(), [EpId(1), EpId(2)]);
    assert_eq!(denied.host_work_queries.load(Ordering::Relaxed), 0);
    assert!(denied.compiled_host_claims.lock().unwrap().is_empty());
    assert!(
        session
            .heterogeneous_plan()
            .unwrap()
            .is_compiled_host_cover()
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let actual = session
        .run(&[("condition", &condition), ("x", &x)])
        .unwrap();
    assert_eq!(actual[0].to_vec_f32(), [0., 2., 0., 4.]);

    let Err(error) = builder().compiled_host_placement(|_| Ok(true)).build() else {
        panic!("a failed estimation for an admitted offer must not retry a different cover");
    };
    assert!(matches!(
        error,
        SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(message))
            if message == "resource-declined control-flow offer was priced"
    ));
    assert_eq!(denied.host_work_queries.load(Ordering::Relaxed), 1);
    assert!(denied.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn controlled_host_placement_prices_only_complete_private_body_programs() {
    let graph = fixed_private_if_graph();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let partial = SourceRegionClaim::from_membership(&view, &members[..1], |n| n == members[0]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut profile = DeviceProfile::new("calibrated Host");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dispatch_overhead(Duration::from_micros(7));

    for (second_is_whole, first_bytes, second_bytes, winner) in [
        (true, Some(100), Some(20), Some((EpId(1), 27))),
        (true, Some(10), Some(20), Some((EpId(0), 17))),
        (true, Some(100), None, Some((EpId(0), 107))),
        (false, Some(100), Some(20), None),
        (true, None, Some(20), None),
    ] {
        let provider = |offer, bytes: Option<u64>| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![offer]);
            provider.host_required_work = bytes.map(|bytes| {
                Arc::from([KernelStructure::from_bytes(bytes)
                    .with_flops(0)
                    .with_launch_count(0)])
            });
            Arc::new(provider)
        };
        let first = provider(whole.clone(), first_bytes);
        let second = provider(
            if second_is_whole {
                whole.clone()
            } else {
                partial.clone()
            },
            second_bytes,
        );
        let planner = PlacementPlanner::new(vec![
            EpCandidate::new(EpId(0), first.clone(), hardware.clone()),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ]);
        let plan = planner.plan_for_session(
            &graph,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                weights: &weights,
                compare_unpinned_covers: true,
            }),
        );
        if let Some((ep, micros)) = winner {
            let plan = plan.expect("comparable closed programs do not need source leaf kernels");
            let [region] = plan.heterogeneous.partitions.as_slice() else {
                panic!("private control-flow bodies belong to one region");
            };
            assert_eq!(region.ep, ep);
            assert!(matches!(
                region.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert!(plan.heterogeneous.transfers.is_empty());
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(first.host_work_queries.load(Ordering::Relaxed), 1);
            assert_eq!(second.host_work_queries.load(Ordering::Relaxed), 1);
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
            assert_eq!(
                first.host_work_queries.load(Ordering::Relaxed),
                usize::from(second_is_whole)
            );
            assert_eq!(second.host_work_queries.load(Ordering::Relaxed), 0);
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn caller_bound_host_offers_decline_partial_or_stateful_control_flow() {
    let mut graph = fixed_private_if_graph();
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = SourceRegionClaim::query_with_retained_regions(
        cpu.as_ref(),
        &graph,
        &resolver,
        None,
        &[&nodes[..1]],
    )
    .unwrap();
    assert!(
        offers
            .iter()
            .all(|offer| !offer.node_ids.contains(&nodes[1]))
    );

    let mut body = graph.subgraphs()[&(nodes[1], "then_branch".into())].clone();
    let output = body.outputs()[0];
    let result = body.value(output).producer().unwrap();
    body.node_mut(result).set_op_type("RandomUniformLike");
    graph.set_subgraph(nodes[1], "then_branch", body);
    let offers = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
    assert!(
        offers
            .iter()
            .all(|offer| !offer.node_ids.contains(&nodes[1]))
    );
}

#[test]
fn selected_linked_cpu_compiles_control_flow_with_private_legacy_bodies() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let capture = graph.create_named_value("capture", DataType::Float32, static_shape([2]));
    let len = graph.intern_symbol("result_len");
    let y = graph.create_named_value("y", DataType::Float32, vec![len.into()]);
    graph.add_input(condition);
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![capture]));
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    for (name, shorter) in [("then_branch", true), ("else_branch", false)] {
        let mut branch = Graph::new();
        let value = branch.create_named_value("capture", DataType::Float32, static_shape([2]));
        let result = branch.create_named_value(
            "result",
            DataType::Float32,
            static_shape([if shorter { 2 } else { 4 }]),
        );
        if shorter {
            let expanded =
                branch.create_named_value("expanded", DataType::Float32, static_shape([2, 1]));
            for (op, input, output) in [
                ("Unsqueeze", value, expanded),
                ("Squeeze", expanded, result),
            ] {
                let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
                node.attributes
                    .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1]));
                branch.insert_node(node);
            }
        } else {
            let mut concat = Node::new(
                NodeId(0),
                "Concat",
                vec![Some(value), Some(value)],
                vec![result],
            );
            concat
                .attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(0));
            branch.insert_node(concat);
        }
        branch.add_output(result);
        graph.set_subgraph(owner, name, branch);
    }

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .build()
        .unwrap();
    assert_eq!(selected.graph().opset_import(""), Some(11));
    assert!(selected.graph().subgraphs().is_empty());
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let compiled = selected
        .graph()
        .node(selected.graph().value(y).producer().unwrap());
    assert_eq!(compiled.inputs(), &[Some(condition), Some(capture)]);

    let mut first = None;
    for (step, (choose_short, data)) in [(true, [-2., 3.]), (false, [4., 7.]), (true, [8., 1.])]
        .into_iter()
        .enumerate()
    {
        let condition =
            Tensor::from_raw(DataType::Bool, vec![], &[u8::from(choose_short)]).unwrap();
        let x = Tensor::from_f32(&[2], &data).unwrap();
        let inputs = [("condition", &condition), ("x", &x)];
        let actual = selected.run(&inputs).unwrap();
        let captured = data.map(|value| value.max(0.));
        let expected = if choose_short {
            captured.to_vec()
        } else {
            [captured, captured].concat()
        };
        assert_eq!(actual[0].shape, [expected.len()]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&actual, &reference(&graph, &inputs));
        if step == 0 {
            first = actual.into_iter().next();
        }
    }
    assert_eq!(first.unwrap().to_vec_f32(), [0., 3.]);
}

#[test]
fn selected_linked_cpu_random_streams_belong_to_one_executor() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let [x, sample] = ["x", "sample"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![rows.into()]));
    graph.add_input(x);
    graph.add_output(sample);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![sample]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(42.0));
    graph.insert_node(random);

    let build = |model| {
        crate::InferenceSession::builder()
            .model_graph(model, weights.clone())
            .execution_provider(cpu.clone())
            .build()
    };
    let mut first = build(graph.clone()).unwrap();
    let mut second = build(graph.clone()).unwrap();
    let Err(inherited) = crate::session_build::build_logical_child_with_heterogeneous_enabled(
        graph.clone(),
        weights.clone(),
        cpu.clone(),
        &OnnxLoadLimits::default(),
    ) else {
        panic!("private random streams cannot borrow the parent graph's logical state inventory");
    };
    assert!(
        inherited
            .to_string()
            .contains("inherited logical state inventory"),
        "{inherited}"
    );
    let mut reference = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .build()
        .unwrap();
    assert_eq!(first.graph().num_nodes(), 1);
    assert!(
        first
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    assert!(
        first
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    let error = first
        .visit_initial_node_execution_states(|_, _| {
            panic!("a freshly compiled private stream has no portable inventory")
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("portable execution state is not available"),
        "{error}"
    );
    let Err(error) = build(first.graph().clone()) else {
        panic!("one executor's already compiled random body must not enter another executor");
    };
    assert!(
        error.to_string().contains("different executor scope"),
        "{error}"
    );

    let mut previous = Vec::new();
    for len in [2, 5, 2] {
        let input = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        let feeds = [("x", &input)];
        let expected = reference.run(&feeds).unwrap();
        assert_byte_identical(&first.run(&feeds).unwrap(), &expected);
        assert_byte_identical(&second.run(&feeds).unwrap(), &expected);
        let samples = expected[0].to_vec_f32();
        assert_ne!(&samples[..2], &previous[..previous.len().min(2)]);
        previous = samples;
    }

    let error = first
        .visit_node_execution_states(|_, _| {
            panic!("the opaque private stream has no portable inventory")
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("portable execution state is not available"),
        "{error}"
    );
}

#[test]
fn selected_linked_cpu_splits_private_optional_work_from_control_flow() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let flip = graph.create_named_value("flip", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let bridge = graph.create_named_value("bridge", DataType::Float32, static_shape([2]));
    let optional = graph.create_named_value("optional", DataType::Undefined, vec![]);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![flip, x]);
    graph.add_output(y);
    let add_if = |graph: &mut Graph, cond, capture, output, then, otherwise| {
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
        for (name, op) in [("then_branch", then), ("else_branch", otherwise)] {
            let mut branch = Graph::new();
            let captured = branch.create_named_value(capture, DataType::Float32, static_shape([2]));
            let result = branch.create_named_value("result", DataType::Float32, static_shape([2]));
            branch.insert_node(Node::new(NodeId(0), op, vec![Some(captured)], vec![result]));
            branch.add_output(result);
            graph.set_subgraph(owner, name, branch);
        }
    };
    add_if(&mut graph, flip, "x", bridge, "Neg", "Abs");
    graph.insert_node(Node::new(
        NodeId(0),
        "Optional",
        vec![Some(bridge)],
        vec![optional],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "OptionalHasElement",
        vec![Some(optional)],
        vec![condition],
    ));
    // The capture directly connects the two If nodes, but the path through
    // the Optional group makes merging them non-convex.
    add_if(&mut graph, condition, "bridge", y, "Neg", "Relu");

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .build()
        .unwrap();
    let prepared = selected.graph();
    assert_eq!(prepared.num_nodes(), 3);
    assert!(
        prepared
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let first = prepared.node(prepared.value(bridge).producer().unwrap());
    assert_eq!(first.inputs(), &[Some(flip), Some(x)]);
    let predicate = prepared.node(prepared.value(condition).producer().unwrap());
    assert_eq!(predicate.inputs(), &[Some(bridge)]);
    let conditional = prepared.node(prepared.value(y).producer().unwrap());
    assert_eq!(conditional.inputs(), &[Some(condition), Some(bridge)]);
    for (flip, data, expected) in [(true, [-2., 3.], [-2., 3.]), (false, [8., -9.], [-8., -9.])] {
        let flip = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(flip)]).unwrap();
        let input = Tensor::from_f32(&[2], &data).unwrap();
        let result = selected.run(&[("flip", &flip), ("x", &input)]).unwrap();
        assert_eq!(result[0].to_vec_f32(), expected);
    }
}

#[test]
fn linked_cpu_keeps_tensor_sequences_and_optionals_private() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3]));
    let index = graph.create_named_value("index", DataType::Int64, static_shape([]));
    let extent = graph.intern_symbol("selected_extent");
    let y = graph.create_named_value("y", DataType::Float32, vec![extent.into()]);
    let sequence = graph.create_named_value("sequence", DataType::Float32, vec![]);
    let optional = graph.create_named_value("optional", DataType::Undefined, vec![]);
    let unwrapped = graph.create_named_value("unwrapped", DataType::Float32, vec![]);
    graph.set_inputs(vec![a, b, index]);
    graph.add_output(y);
    for (op, inputs, output) in [
        ("SequenceConstruct", vec![Some(a), Some(b)], sequence),
        ("Optional", vec![Some(sequence)], optional),
        ("OptionalGetElement", vec![Some(optional)], unwrapped),
        ("SequenceAt", vec![Some(unwrapped), Some(index)], y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
    }

    let builder = |model| {
        crate::InferenceSession::builder()
            .model_graph(model, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
    };
    let build = |model| builder(model).build();
    let mut selected = build(graph.clone()).unwrap();
    assert_eq!(selected.graph().num_nodes(), 1);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let run = |session: &mut crate::InferenceSession, index, a: [f32; 2], b: [f32; 3]| {
        let a = Tensor::from_f32(&[2], &a).unwrap();
        let b = Tensor::from_f32(&[3], &b).unwrap();
        let index = Tensor::from_i64(&[], &[index]).unwrap();
        session.run(&[("a", &a), ("b", &b), ("index", &index)])
    };
    let mut automatic = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    assert!(automatic.exec.adopted_native_host_program());
    let mut controlled = builder(graph.clone())
        .placement_control(PlacementControl::new())
        .build()
        .expect("fixed ownership must preserve executor-owned structural operations");
    let mut exclusive = builder(graph.clone())
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .expect("exclusive ownership must preserve executor-owned structural operations");
    for session in [
        &mut automatic,
        &mut selected,
        &mut controlled,
        &mut exclusive,
    ] {
        let retained = run(session, 0, [1., 2.], [3., 4., 5.]).unwrap();
        assert_eq!(retained[0].to_vec_f32(), [1., 2.]);
        assert!(
            run(session, 2, [-1., -2.], [-3., -4., -5.])
                .unwrap_err()
                .to_string()
                .contains("SequenceAt")
        );
        let next = run(session, 1, [6., 7.], [8., 9., 10.]).unwrap();
        assert_eq!(next[0].shape, [3]);
        assert_eq!(next[0].to_vec_f32(), [8., 9., 10.]);
        assert_eq!(retained[0].to_vec_f32(), [1., 2.]);
    }

    let mut shared_dimension = graph.clone();
    shared_dimension.value_mut(a).set_shape(vec![extent.into()]);
    let mut constrained = build(shared_dimension).unwrap();
    let Err(error) = run(&mut constrained, 1, [1., 2.], [3., 4., 5.]) else {
        panic!("SequenceAt must preserve the published output's shared source dimension");
    };
    assert!(
        error.to_string().contains("violates source shape"),
        "{error}"
    );
    let valid = run(&mut constrained, 0, [1., 2.], [3., 4., 5.]).unwrap();
    assert_eq!(valid[0].shape, [2]);

    graph.add_output(unwrapped);
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    let declines_root = |graph: &Graph| {
        crate::session_build::try_compile_host_root(
            graph,
            &weights,
            cpu.as_ref(),
            crate::PreparationOptions::default(),
            &OnnxLoadLimits::default(),
            None,
            None,
        )
        .unwrap()
        .is_none()
    };
    assert!(
        declines_root(&graph),
        "a managed output cannot escape through a whole Host offer"
    );
    let Err(error) = build(graph) else {
        panic!("managed output cannot escape through a tensor-only compiled region");
    };
    assert!(error.to_string().contains("is not covered"), "{error}");

    let mut strings = Graph::new();
    strings.set_opset_import("", 29);
    let sequence = strings.create_named_value("strings", DataType::Undefined, vec![]);
    let len = strings.create_named_value("len", DataType::Int64, static_shape([]));
    strings.add_output(len);
    let mut empty = Node::new(NodeId(0), "SequenceEmpty", vec![], vec![sequence]);
    empty.attributes.insert(
        "dtype".into(),
        nxrt_ir::Attribute::Int(i64::from(DataType::String.to_onnx())),
    );
    strings.insert_node(empty);
    strings.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![len],
    ));
    assert!(
        declines_root(&strings),
        "whole Host offers do not admit string-element sequences"
    );
}

#[test]
fn selected_linked_cpu_rebinds_overridable_initializer_defaults() {
    let weights = weights();
    for dynamic in [false, true] {
        let mut graph = Graph::new();
        graph.ir_version = Some(8);
        graph.set_opset_import("", 29);
        let shape = if dynamic {
            vec![graph.intern_symbol("rows").into()]
        } else {
            static_shape([2])
        };
        let [x, weight, y] = ["x", "weight", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, shape.clone()));
        graph.set_inputs(vec![x, weight]);
        graph.set_outputs(vec![y, weight]);
        graph.set_initializer(
            weight,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2_f32, 3.].into_iter().flat_map(f32::to_le_bytes).collect(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(weight)],
            vec![y],
        ));
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .option("optimization", "all")
            .build()
            .unwrap();
        let compiled = selected.graph().nodes().values().next().unwrap();
        assert!(compiled.requires_runtime_artifact());
        assert_eq!(compiled.inputs(), &[Some(x), Some(weight)]);
        assert_eq!(
            selected
                .graph()
                .overridable_initializer_inputs()
                .collect::<Vec<_>>(),
            [weight]
        );

        let input = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
        let first = selected.run(&[("x", &input)]).unwrap();
        assert_eq!(first[0].to_vec_f32(), [3., 5.]);
        assert_eq!(first[1].to_vec_f32(), [2., 3.]);

        let override_data = if dynamic {
            vec![10., -4., 7.]
        } else {
            vec![10., -4.]
        };
        let len = override_data.len();
        let input = Tensor::from_f32(&[len], &vec![1.; len]).unwrap();
        let replacement = Tensor::from_f32(&[len], &override_data).unwrap();
        let overridden = selected
            .run(&[("x", &input), ("weight", &replacement)])
            .unwrap();
        assert_eq!(
            overridden[0].to_vec_f32(),
            override_data
                .iter()
                .map(|value| value + 1.)
                .collect::<Vec<_>>()
        );
        assert_eq!(overridden[1].to_vec_f32(), override_data);
        if dynamic {
            assert!(matches!(
                selected.run(&[("x", &input)]),
                Err(SessionError::SymbolConflict { symbol, first: 3, second: 2 })
                    if symbol == "rows"
            ));
        }

        let input = Tensor::from_f32(&[2], &[-1., -2.]).unwrap();
        let restored = selected.run(&[("x", &input)]).unwrap();
        assert_eq!(restored[0].to_vec_f32(), [1., 1.]);
        assert_eq!(restored[1].to_vec_f32(), [2., 3.]);
        assert_eq!(first[0].to_vec_f32(), [3., 5.]);
        assert_eq!(first[1].to_vec_f32(), [2., 3.]);
        assert_eq!(overridden[1].to_vec_f32(), override_data);
    }
}

#[test]
fn selected_linked_cpu_retains_initializer_backing_without_runtime_weight_slots() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, constants, sum] = ["x", "a", "b", "constants", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Uint8, static_shape([2])));
    graph.add_input(x);
    graph.add_output(constants);
    graph.add_output(sum);
    for (id, bytes) in [(a, vec![1, 2]), (b, vec![3, 4])] {
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Uint8,
                vec![2],
                bytes,
            ))),
        );
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![constants],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(constants)],
        vec![sum],
    ));
    for (level, public_weight) in [("none", false), ("basic", false), ("all", true)] {
        let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let build = |model| {
            crate::InferenceSession::builder()
                .model_graph(model, weights.clone())
                .execution_provider(cpu.clone())
                .option("optimization", level)
                .build()
        };
        let mut source = graph.clone();
        if public_weight {
            source.add_output(b);
        }
        let mut selected = build(source).unwrap();
        let prepared = selected.graph();
        assert_eq!(prepared.num_nodes(), 1);
        let node = prepared.nodes().values().next().unwrap();
        assert!(node.requires_runtime_artifact());
        assert_eq!(node.input_values().count(), 1 + usize::from(public_weight));
        assert!(node.input_values().any(|id| id == x));
        assert_eq!(node.input_values().any(|id| id == b), public_weight);
        assert!(prepared.try_value(a).is_none());
        assert_eq!(prepared.is_initializer(b), public_weight);
        assert!(prepared.required_outer_names().is_empty());
        for data in [[10_u8, 20], [2, 1]] {
            let input = Tensor::from_raw(DataType::Uint8, vec![2], &data).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].as_bytes(), [4, 6]);
            assert_eq!(actual[1].as_bytes(), [data[0] + 4, data[1] + 6]);
            if public_weight {
                assert_eq!(actual[2].as_bytes(), [3, 4]);
            }
        }
        if public_weight {
            let mut reused = selected.graph().clone();
            let weight = |bytes| {
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                    DataType::Uint8,
                    vec![2],
                    bytes,
                )))
            };
            reused.set_initializer(b, weight(vec![30, 40]));
            let unrelated =
                reused.create_named_value("unrelated", DataType::Uint8, static_shape([2]));
            assert_eq!(unrelated, a, "exercise reuse of the retired arena slot");
            reused.set_initializer(unrelated, weight(vec![100, 101]));
            reused.add_output(unrelated);
            let input = Tensor::from_raw(DataType::Uint8, vec![2], &[10, 20]).unwrap();
            let order = crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
                &weights,
                OnnxLoadLimits::default(),
            ))
            .then(cpu.clone());
            let actual = crate::InferenceSession::builder()
                .model_graph(reused.clone(), weights.clone())
                .execution_providers(order)
                .option("optimization", level)
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            assert_eq!(actual[0].as_bytes(), [31, 42]);
            assert_eq!(actual[1].as_bytes(), [41, 62]);
            assert_eq!(actual[2].as_bytes(), [30, 40]);
            assert_eq!(actual[3].as_bytes(), [100, 101]);

            let reintroduced = reused.create_named_value("a", DataType::Uint8, static_shape([2]));
            assert_ne!(reintroduced, a);
            reused.set_initializer(reintroduced, weight(vec![11, 12]));
            reused.set_outputs(vec![constants, sum, b, reintroduced]);
            reused.remove_initializer(unrelated);
            reused.gc_value_if_orphan(unrelated);
            let Err(error) = build(reused) else {
                panic!("reintroducing a retired weight name cannot reuse the compiled artifact");
            };
            assert!(
                error.to_string().contains("private initializer 'a'"),
                "{error}"
            );
        }
    }
}

#[test]
fn selected_linked_cpu_publishes_constant_outputs_used_inside_region() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([2]));
    let extent = graph.create_named_value("extent", DataType::Int64, static_shape([1]));
    let sum = graph.create_named_value("sum", DataType::Int64, static_shape([2]));
    graph.add_input(x);
    graph.add_output(extent);
    graph.add_output(sum);
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![extent]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(extent)],
        vec![sum],
    ));
    for level in ["none", "basic", "all"] {
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .option("optimization", level)
            .build()
            .unwrap();
        assert_eq!(selected.graph().num_nodes(), 1);
        assert!(
            selected
                .graph()
                .nodes()
                .values()
                .all(Node::requires_runtime_artifact)
        );
        for data in [[15_i64, -20], [-1, 21]] {
            let input = Tensor::from_i64(&[2], &data).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].to_vec_i64(), [2]);
            assert_eq!(actual[1].to_vec_i64(), data.map(|value| value + 2));
        }
    }

    let limits = OnnxLoadLimits::default();
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights, limits),
    }];
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let mut wrapped = SessionPlan::build_with_logging(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        false,
        crate::PreparationOptions {
            level: crate::OptimizationLevel::Basic,
            ..Default::default()
        },
        &limits,
        None,
        None,
    )
    .unwrap();
    let input = Tensor::from_i64(&[2], &[15, -20]).unwrap();
    let actual = wrapped.run(&[("x", &input)]).unwrap();
    assert_eq!(actual[0].to_vec_i64(), [2]);
    assert_eq!(actual[1].to_vec_i64(), [17, -18]);
}

#[test]
fn selected_linked_cpu_resizes_nonzero_coordinate_outputs() {
    for opset in [13, 29] {
        check_linked_cpu_nonzero(opset);
    }
}

fn check_linked_cpu_nonzero(opset: u64) {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", opset);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let count = graph.intern_symbol("count");
    let y = graph.create_named_value(
        "y",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(2), nxrt_ir::Dim::Symbolic(count)],
    );
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![y]));
    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights)
        .execution_provider(cpu)
        .build()
        .unwrap();
    assert_eq!(selected.graph().opset_import(""), Some(opset));
    assert_eq!(
        selected.graph().value(y).tensor_shape(),
        graph.value(y).tensor_shape()
    );
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );

    let cases: [([f32; 6], &[i64]); 3] = [
        ([0., -2., 3., 4., 0., -6.], &[0, 0, 1, 1, 1, 2, 0, 2]),
        ([-0.; 6], &[]),
        ([0., 0., 3., 0., 0., -6.], &[0, 1, 2, 2]),
    ];
    let mut retained = None;
    for (iteration, (input, coordinates)) in cases.into_iter().enumerate() {
        let input = Tensor::from_f32(&[2, 3], &input).unwrap();
        let feeds = [("x", &input)];
        let actual = selected.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [2, coordinates.len() / 2]);
        assert_eq!(actual[0].to_vec_i64(), coordinates);
        assert_byte_identical(&actual, &reference(&graph, &feeds));
        if iteration == 0 {
            retained = actual.into_iter().next();
        }
    }
    let retained = retained.unwrap();
    assert_eq!(retained.shape, [2, 4]);
    assert_eq!(retained.to_vec_i64(), cases[0].1);
}

#[test]
fn selected_linked_cpu_declines_unchecked_symbols_across_regions() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let counts = [
        graph.intern_symbol("count_x"),
        graph.intern_symbol("count_y"),
    ];
    let mut outputs = Vec::new();
    for (name, count) in ["x", "y"].into_iter().zip(counts) {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value(
            format!("{name}_indices"),
            DataType::Int64,
            vec![2.into(), count.into()],
        );
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(input)],
            vec![output],
        ));
        outputs.push(output);
    }
    let build = |graph| {
        crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .build()
    };
    let mut selected = build(graph.clone()).unwrap();
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let x = Tensor::from_f32(&[2, 3], &[1., 0., 0., 0., 0., 0.]).unwrap();
    let y = Tensor::from_f32(&[2, 3], &[1., 2., 3., 0., 0., 0.]).unwrap();
    let actual = selected.run(&[("x", &x), ("y", &y)]).unwrap();
    assert_eq!(actual[0].shape, [2, 1]);
    assert_eq!(actual[1].shape, [2, 3]);

    graph
        .value_mut(outputs[1])
        .set_shape(vec![2.into(), counts[0].into()]);
    let Err(error) = build(graph) else {
        panic!("one region must not validate a symbol shared with another region");
    };
    assert!(error.to_string().contains("is not covered"), "{error}");
}

#[test]
fn linked_cpu_offers_regions_around_retained_and_unconvertible_nodes() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mut graph = build_chain(&["Relu", "Neg", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let slots = [
        accel_slot(0, vec!["Neg"]),
        ProviderPlacement {
            ep: EpId(1),
            provider: cpu.clone(),
        },
    ];
    let plan = plan_with_host_region_discovery(&graph, &slots, &weights, &limits).unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| part.ep)
            .collect::<Vec<_>>(),
        [EpId(1), EpId(0), EpId(1)],
    );
    assert_eq!(plan.transfers.len(), 2);
    let x = Tensor::from_f32(&[4], &[-3., 1., -2., 5.]).unwrap();
    let feeds = [("x", &x)];
    let actual = execute(&plan, &graph, &weights, &slots, &feeds, &limits).unwrap();
    assert_byte_identical(&actual, &reference(&graph, &feeds));

    graph.set_opset_import("", 11);
    for outside_region in ["UnregisteredOperator", "RandomUniformLike"] {
        let mut unsupported = graph.node(nodes[1]).clone();
        unsupported.op_type = outside_region.into();
        graph.replace_node(nodes[1], unsupported);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let claims = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
        assert_eq!(
            claims
                .iter()
                .flat_map(|claim| claim.node_ids.iter().copied())
                .collect::<Vec<_>>(),
            [nodes[0], nodes[2]],
        );
    }
}

#[test]
fn linked_cpu_host_body_uses_the_callers_governed_resource_envelope() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };

    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap()
        .with_workspace_pool(HostWorkspacePool::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let domain = cpu.resource_domain().unwrap().clone();
    let scopes = Arc::new(ExecutionResources::new(domain.clone(), Vec::new()).unwrap());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: cpu,
    }];
    let graph = primitive_add_relu_graph();
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert!(matches!(
        plan.partitions[0].execution,
        PartitionExecution::CompiledHost(_)
    ));
    let wrong =
        Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), Vec::new()).unwrap());
    let Err(error) = SessionPlan::build(
        plan.clone(),
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        Some(wrong),
        &limits,
    ) else {
        panic!("governed Host region must reject a foreign resource domain");
    };
    assert!(error.to_string().contains("different model domains"));

    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        Some(scopes.clone()),
        &limits,
    )
    .unwrap();
    let provider = providers[0].provider.clone();
    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(provider.clone())
        .execution_resources(scopes.clone())
        .build()
        .unwrap();
    let wrong_envelope = Arc::new(ExecutionResources::new(domain, Vec::new()).unwrap());
    let Err(error) = crate::InferenceSession::builder()
        .model_graph(selected.graph().clone(), weights.clone())
        .execution_provider(provider)
        .execution_resources(wrong_envelope)
        .build()
    else {
        panic!("same-domain replacement must not reuse a selected CPU artifact");
    };
    assert!(
        error
            .to_string()
            .contains("original prepared resource envelope"),
        "{error}"
    );
    for (input, expected) in [
        ([-1., 2., -3., 5.], [0., 0., 7., 0.]),
        ([2., 4., 0., 21.], [3., 1., 10., 1.]),
    ] {
        let input = Tensor::from_f32(&[4], &input).unwrap();
        let actual = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&selected.run(&[("x", &input)]).unwrap(), &actual);
    }
    drop(selected);
    drop(executor);
    drop(providers);
    drop(scopes);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn admitted_host_cover_comparison_accounts_for_the_boundary_and_keeps_priority() {
    fn host(ops: Vec<&'static str>, bytes: Option<u64>) -> Arc<AcceleratorEp> {
        let mut provider = AcceleratorEp::new(ops);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_lowered_work = bytes.map(|bytes| {
            Arc::from([KernelStructure::from_bytes(bytes)
                .with_launch_count(0)
                .with_flops(0)])
        });
        Arc::new(provider)
    }

    let graph = primitive_add_relu_graph();
    let whole = host(vec!["Add", "Relu"], Some(200));
    let add = host(vec!["Add"], Some(40));
    let relu = host(vec!["Relu"], Some(10));
    let unknown = host(vec!["Add", "Relu"], None);
    let providers: Vec<_> = [&whole, &add, &relu, &unknown]
        .into_iter()
        .enumerate()
        .map(|(index, provider)| ProviderPlacement {
            ep: EpId(index as u32),
            provider: provider.clone(),
        })
        .collect();
    let weights = weights();
    let candidates: Vec<_> = providers
        .iter()
        .map(|slot| {
            let mut profile = DeviceProfile::new("cpu-test");
            if slot.ep == EpId(2) {
                profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 2.0e6)]);
            }
            EpCandidate::new(
                slot.ep,
                slot.provider.clone(),
                EpHardwareProfile::from_device_profile(profile)
                    .with_dispatch_overhead(Duration::from_micros(10)),
            )
        })
        .collect();
    let limits = OnnxLoadLimits::default();
    let model_path = std::path::absolute("host-cover-comparison.onnx").unwrap();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        Some(&model_path),
        candidates.clone(),
        &limits,
    )
    .unwrap();
    let offer = |id| {
        offers
            .offers()
            .iter()
            .find(|offer| offer.ep() == EpId(id))
            .unwrap()
    };
    let priority = vec![offer(0)];
    let split = vec![offer(1), offer(2)];
    let alternatives = [priority, split.clone()];
    let choose = |model| {
        offers
            .plan(alternatives.clone(), model, PlacementControl::default())
            .unwrap()
            .plan()
            .clone()
    };

    let mut profile = DeviceProfile::new("cpu-test");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile);
    assert_eq!(choose(model.clone()).partitions[0].ep, EpId(0));
    // The full region costs 210 us. The split costs 81 us plus link latency.
    for (latency, expected) in [(None, 0), (Some(200), 0), (Some(129), 0), (Some(3), 1)] {
        model.set_transfer_profile(
            DeviceKey::cpu(),
            DeviceKey::cpu(),
            TransferProfile {
                latency_base: latency.map(Duration::from_micros),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
        assert_eq!(choose(model.clone()).partitions[0].ep, EpId(expected));
        if latency.is_none() {
            let plan = offers
                .plan(
                    [split.clone(), vec![offer(0)]],
                    model.clone(),
                    PlacementControl::default(),
                )
                .unwrap();
            assert_eq!(plan.plan().partitions[0].ep, EpId(1));
            let bound = nxrt_cost_model::Cost::lower_bound(Duration::from_micros(81), 66);
            assert_eq!(plan.estimated_cost(), Some(bound));
            let breakdown = plan.cost_breakdown();
            assert_eq!(
                breakdown.regions,
                [
                    Some(PlacementCost::estimate(Duration::from_micros(50), 40)),
                    Some(PlacementCost::estimate(Duration::from_micros(15), 10)),
                ],
            );
            assert_eq!(
                breakdown.transfers,
                [Some(PlacementCost::lower_bound(
                    Duration::from_micros(16),
                    16
                ))],
            );
            let mut visits = 0;
            let searched = offers
                .search(
                    model.clone(),
                    PlacementControl::new().exclude_ep(EpId(0)),
                    |_| {
                        visits += 1;
                        Ok(true)
                    },
                )
                .unwrap();
            assert_eq!(searched.estimated_cost(), Some(bound));
            assert_eq!(searched.cost_breakdown(), breakdown);
            assert_eq!(visits, 1, "a lower-bound winner keeps priority");
        }
    }
    let no_baseline_price = offers
        .plan(
            [vec![offer(3)], split.clone()],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap();
    assert_eq!(no_baseline_price.plan().partitions[0].ep, EpId(3));
    assert_eq!(no_baseline_price.estimated_cost(), None);
    assert_eq!(no_baseline_price.cost_breakdown().regions, [None]);
    assert!(no_baseline_price.cost_breakdown().transfers.is_empty());
    let incomplete = offers
        .plan(
            [vec![offer(3)], vec![offer(1)]],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap_err();
    assert!(
        incomplete
            .to_string()
            .contains("Host cover alternative #1:")
    );
    assert!(incomplete.to_string().contains("no selected region covers"));
    let add_node = offer(1).claim().node_ids[0];
    let pin = crate::RegionSelector::Nodes([add_node].into());
    let forced_whole = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new()
                .pin_region(pin.clone(), EpId(1))
                .phase(nxrt_cost_model::ExecutionPhase::Decode { batch_size: 1 })
                .phase_override(
                    nxrt_cost_model::PhaseKind::Decode,
                    crate::PhasePlacementOverride {
                        pinned_regions: vec![(pin, EpId(0))],
                        ..Default::default()
                    },
                ),
        )
        .unwrap();
    assert_eq!(forced_whole.plan().partitions.len(), 1);
    assert_eq!(
        forced_whole.plan().partitions[0].nodes,
        offer(0).claim().node_ids
    );

    let forced_split = offers
        .plan(
            alternatives.clone(),
            PlacementCostModel::new(),
            PlacementControl::new().exclude_ep(EpId(0)),
        )
        .unwrap();
    assert_eq!(forced_split.plan().partitions.len(), 2);
    assert_eq!(forced_split.plan().node_placement[&add_node], EpId(1));
    let impossible = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new().require_exclusive(EpId(1)),
        )
        .unwrap_err();
    assert!(impossible.to_string().contains("no complete Host cover"));
    assert!(
        impossible
            .to_string()
            .contains("require_exclusive demands EpId(1)")
    );
    let unsupported = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new().max_device_bytes(EpId(0), 1024),
        )
        .unwrap_err();
    assert!(unsupported.to_string().contains("not memory ceilings"));
    let mut visited = Vec::new();
    let automatic = offers
        .search(model.clone(), PlacementControl::default(), |cover| {
            visited.push(
                cover
                    .partitions
                    .iter()
                    .map(|part| part.ep)
                    .collect::<Vec<_>>(),
            );
            Ok(true)
        })
        .unwrap();
    assert_eq!(automatic.plan().node_placement[&add_node], EpId(1));
    assert_eq!(
        automatic.estimated_cost(),
        Some(nxrt_cost_model::Cost::estimate(
            Duration::from_micros(84),
            66
        ))
    );
    assert_eq!(
        visited,
        [vec![EpId(0)], vec![EpId(1), EpId(2)], vec![EpId(3)]]
    );
    let mut visited = 0;
    let unknown_choice = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| {
                visited += 1;
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(unknown_choice.plan().partitions[0].ep, EpId(0));
    assert_eq!(unknown_choice.estimated_cost(), None);
    assert_eq!(visited, 1, "an unpriced winner cannot be displaced");
    let admitted_split = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |cover| Ok(cover.partitions.len() == 2),
        )
        .unwrap();
    assert_eq!(admitted_split.plan().node_placement[&add_node], EpId(1));
    let pinned = offers
        .search(
            model.clone(),
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([add_node].into()), EpId(0)),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(pinned.plan().partitions.len(), 1);
    assert_eq!(pinned.plan().partitions[0].nodes, offer(0).claim().node_ids);
    let mut revision = graph.clone();
    revision.set_opset_import("", 29);
    let other = HostRegionOffers::query(
        &revision,
        weights.clone(),
        Some(&model_path),
        candidates,
        &limits,
    )
    .unwrap();
    let other_whole = other
        .offers()
        .iter()
        .find(|offer| offer.ep() == EpId(0))
        .unwrap();
    assert_eq!(other_whole.claim(), offer(0).claim());
    let foreign = offers
        .plan(
            [vec![other_whole]],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap_err();
    assert!(foreign.to_string().contains("different discovery snapshot"));

    let selected = choose(model);
    assert_eq!(selected.partitions.len(), 2);
    assert_eq!(selected.transfers.len(), 1);
    for provider in [&whole, &add, &relu, &unknown] {
        assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            *provider.host_model_paths.as_ref().unwrap().lock().unwrap(),
            [Some(model_path.clone()), Some(model_path.clone())]
        );
    }
    let mut changed_plan = selected.clone();
    changed_plan.legalized_graph = Some(Arc::new(revision));
    let error = execute(&changed_plan, &graph, &weights, &providers, &[], &limits)
        .expect_err("a modified plan must not compile a discovered offer on another graph");
    assert!(error.to_string().contains("discovery source"));
    let replaced_weights = Arc::new(WeightStore::new());
    let error = execute(
        &selected,
        &graph,
        &replaced_weights,
        &providers,
        &[],
        &limits,
    )
    .expect_err("an unrelated store must not be used to compile a discovered offer");
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery")
    );
    let error = execute(&selected, &graph, &weights, &providers, &[], &limits)
        .expect_err("the fixture must stop at the first winning region's compile");
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(
        *add.compiled_host_claims.lock().unwrap(),
        [split[0].claim().clone()]
    );
    assert_eq!(
        *add.host_model_paths.as_ref().unwrap().lock().unwrap(),
        [
            Some(model_path.clone()),
            Some(model_path.clone()),
            Some(model_path)
        ]
    );
    assert!(whole.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn host_cover_breakdown_keeps_components_when_the_total_overflows() {
    let candidates = [
        (vec!["Add"], u64::MAX),
        (vec!["Relu"], 1),
        (vec!["Add", "Relu"], 1),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (ops, bytes))| {
        let mut provider = AcceleratorEp::new(ops);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        let mut profile = DeviceProfile::new("cover overflow");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        EpCandidate::new(
            EpId(index as u32),
            Arc::new(provider),
            EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO),
        )
    })
    .collect();
    let graph = primitive_add_relu_graph();
    let snapshot =
        HostRegionOffers::query(&graph, weights(), None, candidates, &Default::default()).unwrap();
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::ZERO),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let selected = snapshot
        .search(model, PlacementControl::default(), |_| Ok(true))
        .unwrap();
    assert_eq!(
        selected.plan().partitions.len(),
        2,
        "an unpriced priority cover cannot be displaced"
    );
    let breakdown = selected.cost_breakdown();
    assert_eq!(
        breakdown
            .regions
            .iter()
            .map(|price| price.unwrap().memory_bytes)
            .collect::<Vec<_>>(),
        [u64::MAX, 1],
    );
    assert_eq!(
        breakdown.transfers,
        [Some(PlacementCost::estimate(Duration::from_micros(16), 16))]
    );
    assert_eq!(selected.estimated_cost(), None);
}

#[test]
fn host_cover_search_prices_linked_cpu_completion_against_its_whole_offer() {
    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut accelerator = AcceleratorEp::new(vec!["Add"]);
    accelerator.device = DeviceId::cpu();
    accelerator.host_model_paths = Some(ModelPathLog::default());
    accelerator.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(8)
        .with_flops(0)
        .with_launch_count(0)]));
    accelerator.return_host_artifact = true;
    let accelerator = Arc::new(accelerator);
    let profile = |name, rate| {
        let mut profile = DeviceProfile::new(name);
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, rate)]);
        profile.compute_throughput.set(DataType::Float32, rate);
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO)
    };
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::new(EpId(0), accelerator.clone(), profile("accelerator", 2.0e6)),
            EpCandidate::new(
                EpId(1),
                linked_compile_only_cpu(&weights, limits),
                profile("CPU", 1.0e6),
            ),
        ],
        &limits,
    )
    .unwrap();
    let order = graph.topological_order().unwrap();
    let cpu_offers: Vec<_> = snapshot
        .offers()
        .iter()
        .filter(|offer| offer.ep() == EpId(1))
        .map(|offer| offer.claim().node_ids.as_slice())
        .collect();
    assert_eq!(cpu_offers, [&order[..], &order[1..]]);
    for (latency, expected) in [(200, &[EpId(1)][..]), (1, &[EpId(0), EpId(1)][..])] {
        let mut model = PlacementCostModel::new();
        model.set_transfer_profile(
            DeviceKey::cpu(),
            DeviceKey::cpu(),
            TransferProfile {
                latency_base: Some(Duration::from_micros(latency)),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
        let selected = snapshot
            .search(model, PlacementControl::default(), |_| Ok(true))
            .unwrap();
        assert_eq!(
            selected
                .plan()
                .partitions
                .iter()
                .map(|region| region.ep)
                .collect::<Vec<_>>(),
            expected,
        );
        assert_eq!(selected.plan().transfers.len(), expected.len() - 1);
        assert!(
            selected
                .estimated_cost()
                .is_some_and(|cost| !cost.is_lower_bound)
        );
        assert!(accelerator.compiled_host_claims.lock().unwrap().is_empty());
        let mut session = selected.into_session().unwrap();
        let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }
    let compiles = accelerator.compiled_host_claims.lock().unwrap();
    assert_eq!(compiles.len(), 1);
    assert_eq!(compiles[0].node_ids, order[..1]);
}

#[test]
fn whole_host_search_skips_mixed_prefixes_before_spending_trials() {
    let graph = build_chain(&["Relu", "Abs"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let tail = SourceRegionClaim::from_membership(&view, &nodes[1..], |node| node == nodes[1]);
    let mut first = AcceleratorEp::new(vec!["Relu"]);
    first.host_model_paths = Some(ModelPathLog::default());
    let mut second = AcceleratorEp::new(vec!["Abs"]);
    second.host_model_paths = Some(ModelPathLog::default());
    second.host_offers = Some(vec![tail; 70]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), Arc::new(first)),
            EpCandidate::from_provider(EpId(1), Arc::new(second)),
            EpCandidate::from_provider(EpId(2), linked_compile_only_cpu(&weights, limits)),
        ],
        &limits,
    )
    .unwrap();
    let selected = snapshot
        .search_with_policy(
            PlacementCostModel::new(),
            PlacementControl::default(),
            false,
            |cover| {
                assert_eq!(cover.partitions.len(), 1);
                assert_eq!(cover.partitions[0].ep, EpId(2));
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(selected.plan().partitions[0].ep, EpId(2));
}

#[test]
fn session_builder_reuses_work_for_an_offer_in_multiple_admitted_covers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let mut profile = DeviceProfile::new("admitted Host covers");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::ZERO),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let provider = |op, bytes| {
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_required_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        provider.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO),
        );
        provider.return_host_artifact = true;
        Arc::new(provider)
    };
    let prefix = provider("Neg", 16);
    let slow = provider("Relu", 1_000);
    let fast = provider("Relu", 8);
    let slots = crate::ExecutionProviderOrder::new(prefix.clone())
        .then(slow.clone())
        .then(fast.clone());
    let providers = [prefix.clone(), slow.clone(), fast.clone()];
    let mut trials = 0;
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(slots)
        .option("optimization", "none")
        .placement_cost_model(model)
        .compiled_host_placement(move |plan| {
            let [first, second] = plan.partitions.as_slice() else {
                panic!("expected the common prefix and one suffix");
            };
            assert_eq!(first.ep, EpId(0));
            assert_eq!(second.ep, EpId(1 + trials));
            assert_eq!(
                providers[0].host_work_queries.load(Ordering::Relaxed),
                trials as usize
            );
            assert_eq!(
                providers[1].host_work_queries.load(Ordering::Relaxed),
                trials as usize
            );
            assert_eq!(providers[2].host_work_queries.load(Ordering::Relaxed), 0);
            assert!(
                providers
                    .iter()
                    .all(|provider| { provider.compiled_host_claims.lock().unwrap().is_empty() })
            );
            trials += 1;
            Ok(true)
        })
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = result else {
            panic!("disabled mixed placement must not split");
        };
        assert!(error.to_string().contains("NXRT_HETERO=0"), "{error}");
        for provider in [prefix, slow, fast] {
            assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 0);
        }
        return;
    }

    let mut session = result.unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions[1].ep, EpId(2));
    assert!(
        session
            .lowered_cover_cost()
            .unwrap()
            .total
            .is_some_and(|cost| !cost.is_lower_bound)
    );
    for provider in [&prefix, &slow, &fast] {
        assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 1);
    }
    assert!(slow.compiled_host_claims.lock().unwrap().is_empty());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn session_builder_executes_a_compiled_host_cover_with_caller_policy_and_metadata() {
    let graph = primitive_add_relu_graph();
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let mut add = AcceleratorEp::new(vec!["Add"]);
    add.device = DeviceId::cpu();
    add.host_model_paths = Some(ModelPathLog::default());
    add.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(8)
        .with_flops(0)
        .with_launch_count(0)]));
    add.return_host_artifact = true;
    let add = Arc::new(add);
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    assert!(
        cpu.host_region_compiler().is_none(),
        "test provider starts without a compiler"
    );
    let order = crate::ExecutionProviderOrder::new(add.clone()).then(cpu);
    let prepared = crate::PreparedSessionModel {
        graph,
        weights,
        model_dir: PathBuf::from("."),
        model_path: None,
        metadata: nxrt_loader::ModelMetadata {
            producer_name: "compiled host builder fixture".into(),
            ..Default::default()
        },
    };
    let mut model = PlacementCostModel::new();
    let mut profile = DeviceProfile::new("compiled Host fixture");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.compute_throughput.set(DataType::Float32, 1.0e6);
    model.set_device_profile(DeviceKey::cpu(), profile);
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(5)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let builder = || {
        crate::InferenceSession::builder()
            .prepared_model(prepared.clone())
            .execution_providers(order.clone())
            .compiled_host_placement(|_| Ok(true))
            .placement_cost_model(model.clone())
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1)),
            )
    };
    let Err(error) = builder()
        .runtime_policy(crate::SessionRuntimePolicy::default().with_require_cuda(true))
        .build()
    else {
        panic!("compiled Host placement must reject a strict CUDA policy");
    };
    assert!(
        error.to_string().contains("disable require_cuda"),
        "{error}"
    );
    assert!(
        add.host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );

    if crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = builder()
            .compiled_host_placement(|cover| {
                assert_eq!(cover.partitions.len(), 2);
                Ok(false)
            })
            .option("optimization", "none")
            .build()
        else {
            panic!("a resource decline must prevent compilation");
        };
        assert!(error.to_string().contains("resource-admitted"), "{error}");
        assert!(add.compiled_host_claims.lock().unwrap().is_empty());
    }

    if !crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = builder().build() else {
            panic!("disabled mixed placement must not split");
        };
        assert!(error.to_string().contains("NXRT_HETERO=0"), "{error}");
        assert!(add.compiled_host_claims.lock().unwrap().is_empty());
        return;
    }
    let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
    for level in ["none", "basic", "all"] {
        let mut session = builder().option("optimization", level).build().unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&nodes[0]], EpId(0));
        assert_eq!(plan.node_placement[&nodes[1]], EpId(1));
        assert!(session.placement_plan().is_none());
        assert_eq!(
            session.model_metadata().producer_name,
            "compiled host builder fixture"
        );
        let cost = session.lowered_cover_cost().unwrap();
        assert_eq!(cost.regions.len(), 2);
        assert!(
            cost.regions
                .iter()
                .all(|cost| cost.is_some() == (level == "none"))
        );
        assert_eq!(
            cost.transfers,
            [Some(PlacementCost::estimate(Duration::from_micros(21), 16))]
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }
    assert_eq!(
        *add.compiled_host_folding_only.lock().unwrap(),
        [false, true, false]
    );
    assert_eq!(
        *add.compiled_host_required_only.lock().unwrap(),
        [true, false, false]
    );
    assert!(
        add.compiled_host_claims
            .lock()
            .unwrap()
            .iter()
            .all(|claim| claim.lowered_work.is_some()),
        "the provider's offer stays intact even when its estimate is not used",
    );
}

#[test]
fn strict_host_cover_conversion_uses_a_complete_cover_not_excluded_leaf_probes() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![0]));
    graph.insert_node(unsqueeze);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(expanded)], vec![y]));

    let mut excluded = AcceleratorEp::new(Vec::new());
    excluded.exclusive_host = true;
    excluded.must_not_probe.push("Unsqueeze");
    let paths = ModelPathLog::default();
    excluded.host_model_paths = Some(paths.clone());
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(crate::ExecutionProviderOrder::new(Arc::new(excluded)).then(cpu))
        .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
        .compiled_host_placement(|_| Ok(true))
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    let source = session.graph();
    let converted = source
        .nodes()
        .values()
        .find(|node| node.op_type == "Unsqueeze")
        .unwrap();
    assert_eq!(source.effective_opset(converted), Some(29));
    assert_eq!(converted.inputs().len(), 2);
    assert!(paths.lock().unwrap().is_empty());
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].ep,
        EpId(1)
    );
    let x = Tensor::from_f32(&[2], &[-1., 3.]).unwrap();
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].shape, [1, 2]);
    assert_eq!(outputs[0].to_vec_f32(), [0., 3.]);
}

#[test]
fn host_offer_discovery_rejects_a_fork_that_weakens_provider_policy() {
    let forks = Arc::new(AtomicUsize::new(0));
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_compiler_forks = Some(forks.clone());
    provider.exclusive_host = true;
    let Err(error) = HostRegionOffers::query(
        &build_chain(&["Relu"]),
        weights(),
        None,
        vec![EpCandidate::from_provider(EpId(0), Arc::new(provider))],
        &Default::default(),
    ) else {
        panic!("a compiling fork must preserve exclusive graph ownership");
    };
    assert!(
        error
            .to_string()
            .contains("the fork changed graph exclusivity"),
        "{error}"
    );
    assert_eq!(forks.load(Ordering::Relaxed), 1);
}

#[test]
fn host_cover_discovery_honors_hard_controls_when_retaining_hints() {
    use nxrt_cost_model::{ExecutionPhase, PhaseKind};

    let graph = primitive_add_relu_graph();
    let order = graph.topological_order().unwrap();
    let [add, relu] = order.as_slice() else {
        panic!("expected Add and Relu");
    };
    let paths = ModelPathLog::default();
    let mut whole = AcceleratorEp::new(vec!["Add", "Relu"]);
    whole.host_model_paths = Some(paths.clone());
    let mut accelerator = AcceleratorEp::new(vec!["Add"]);
    accelerator.host_model_paths = Some(ModelPathLog::default());
    accelerator.return_host_artifact = true;
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = vec![
        EpCandidate::from_provider(EpId(0), Arc::new(whole)),
        EpCandidate::from_provider(EpId(1), Arc::new(accelerator)),
        EpCandidate::from_provider(EpId(2), linked_compile_only_cpu(&weights, limits)),
    ];
    let selector = |id| crate::RegionSelector::Nodes([id].into());
    let pinned = PlacementControl::new()
        .pin_region(selector(*add), EpId(0))
        .phase(ExecutionPhase::Decode { batch_size: 1 })
        .phase_override(
            PhaseKind::Decode,
            crate::PhasePlacementOverride {
                pinned_regions: vec![(selector(*add), EpId(1)), (selector(*relu), EpId(2))],
                ..Default::default()
            },
        );
    let unseeded =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    assert!(
        unseeded
            .search(PlacementCostModel::new(), pinned.clone(), |_| Ok(true))
            .is_err()
    );
    assert_eq!(paths.lock().unwrap().len(), 1);
    for (control, expected_queries) in [
        (pinned, 2),
        (PlacementControl::new().exclude_ep(EpId(0)), 2),
    ] {
        let snapshot = HostRegionOffers::query_with_control(
            &graph,
            weights.clone(),
            None,
            candidates.clone(),
            &limits,
            control.clone(),
        )
        .unwrap();
        assert_eq!(paths.lock().unwrap().len(), expected_queries);
        let selected = snapshot
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        assert_eq!(selected.plan().partitions.len(), 2);
        assert_eq!(selected.plan().node_placement[add], EpId(1));
        assert_eq!(selected.plan().node_placement[relu], EpId(2));
        let mut session = selected.into_session().unwrap();
        let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }

    let forks = Arc::new(AtomicUsize::new(0));
    let mut no_compiler = AcceleratorEp::new(vec!["Relu"]);
    no_compiler.device = DeviceId::cpu();
    no_compiler.host_compiler_forks = Some(forks.clone());
    let no_compiler = Arc::new(no_compiler);
    assert!(no_compiler.host_region_compiler().is_none());
    for control in [
        PlacementControl::new().exclude_ep(EpId(0)),
        PlacementControl::new().require_exclusive(EpId(2)),
    ] {
        let snapshot = HostRegionOffers::query_with_control(
            &graph,
            weights.clone(),
            None,
            vec![
                EpCandidate::from_provider(EpId(0), no_compiler.clone()),
                candidates[2].clone(),
            ],
            &limits,
            control.clone(),
        )
        .unwrap();
        let selected = snapshot
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        assert_eq!(selected.plan().partitions.len(), 1);
        assert_eq!(selected.plan().partitions[0].ep, EpId(2));
    }
    assert_eq!(forks.load(Ordering::Relaxed), 0);
}

#[test]
fn host_cover_discovery_keeps_one_residual_for_identical_members_and_ports() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let tail =
        SourceRegionClaim::from_membership(&view, &nodes[1..], |node| nodes[1..].contains(&node));
    let mut reversed = tail.clone();
    reversed.node_ids.reverse();
    let mut first = AcceleratorEp::new(vec!["Relu"]);
    first.host_model_paths = Some(ModelPathLog::default());
    let mut fallback = AcceleratorEp::new(vec!["Relu", "Abs", "Neg"]);
    fallback.host_model_paths = Some(ModelPathLog::default());
    fallback.host_retained_offers = Some(vec![reversed.clone(), tail]);
    let snapshot = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), Arc::new(first)),
            EpCandidate::from_provider(EpId(1), Arc::new(fallback)),
        ],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let [_, whole, residual] = snapshot.offers() else {
        panic!("keep one residual and the original offers");
    };
    assert_eq!(whole.claim().node_ids.len(), 3);
    assert_eq!(residual.claim(), &reversed);
}

#[test]
fn linked_cpu_host_work_prices_dense_unary_arithmetic() {
    let graph = build_chain(&["Abs", "Relu", "Sqrt", "Neg"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let [offer] = offers.offers() else {
        panic!("one closed CPU offer should cover Abs, ReLU, Sqrt, and Neg");
    };
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .expect("all CPU unary kernels report work");
    assert_eq!(work.len(), 4);
    for kernel in work {
        assert_eq!(kernel.bytes_moved, 32);
        assert_eq!(kernel.flops, Some(4));
        assert_eq!(kernel.launch_count, 0);
    }
    let chosen = offers
        .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
            Ok(true)
        })
        .unwrap();
    let mut session = chosen.into_session().unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 0., 4., 9.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0]
            .to_vec_f32()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        [-1., -0., -2., -3.].map(f32::to_bits)
    );
}

#[test]
fn linked_cpu_host_work_prices_dense_binary_arithmetic() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, doubled, difference, y] = ["x", "doubled", "difference", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    for (op, inputs, output) in [
        ("Add", [x, x], doubled),
        ("Sub", [doubled, x], difference),
        ("Mul", [difference, doubled], y),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.map(Some).to_vec(),
            vec![output],
        ));
    }
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let [offer] = offers.offers() else {
        panic!("one closed CPU offer should cover Add, Sub, and Mul");
    };
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .expect("all CPU binary kernels report work");
    assert_eq!(work.len(), 3);
    for kernel in work {
        assert_eq!(kernel.bytes_moved, 48);
        assert_eq!(kernel.flops, Some(4));
        assert_eq!(kernel.launch_count, 0);
    }
}

#[test]
fn linked_cpu_host_work_prices_only_supported_private_bodies() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let shape = static_shape([4]);
    let [a, b, sum] = ["a", "b", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Float32, shape.clone()));
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![sum]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates: Vec<_> = [(0, 1.0e6), (1, 2.0e6)]
        .into_iter()
        .map(|(ep, rate)| {
            let mut profile = DeviceProfile::new("synthetic host profile");
            profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, rate)]);
            profile.compute_throughput.set(DataType::Float32, rate);
            EpCandidate::new(
                EpId(ep),
                linked_compile_only_cpu(&weights, limits),
                EpHardwareProfile::from_device_profile(profile)
                    .with_dispatch_overhead(Duration::ZERO),
            )
        })
        .collect();
    let snapshot =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    for offer in snapshot.offers() {
        let [work] = offer
            .claim()
            .lowered_work
            .as_deref()
            .expect("dense FP32 CPU Add work")
        else {
            panic!("expected exactly one modeled kernel");
        };
        assert_eq!(work.bytes_moved, 48);
        assert_eq!(work.flops, Some(4));
        assert_eq!(work.launch_count, 0);
    }
    let fast = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(fast.plan().partitions[0].ep, EpId(1));
    let mut session = fast.into_session().unwrap();
    let left = Tensor::from_f32(&[4], &[1., -2., 3., 4.]).unwrap();
    let right = Tensor::from_f32(&[4], &[2., 2., -2., 1.]).unwrap();
    assert_eq!(
        session.run(&[("a", &left), ("b", &right)]).unwrap()[0].to_vec_f32(),
        [3., 0., 1., 5.]
    );
    assert_eq!(session.graph().opset_import(""), Some(13));

    graph.value_mut(b).set_shape(static_shape([1]));
    let broadcast =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    assert!(
        broadcast
            .offers()
            .iter()
            .all(|offer| offer.claim().lowered_work.is_none())
    );
    let chosen = broadcast
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(chosen.plan().partitions[0].ep, EpId(0));
    let relu = HostRegionOffers::query(
        &build_chain(&["Relu"]),
        weights.clone(),
        None,
        candidates.clone(),
        &limits,
    )
    .unwrap();
    let work = relu.offers()[0].claim().lowered_work.as_deref().unwrap();
    assert_eq!(work[0].bytes_moved, 32);
    assert_eq!(work[0].flops, Some(4));
    graph.value_mut(b).set_shape(static_shape([4]));
    let activated = graph.create_named_value("activated", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(sum)],
        vec![activated],
    ));
    graph.set_outputs(vec![activated]);
    let block = HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
        .unwrap();
    assert_eq!(block.offers().len(), 2);
    for offer in block.offers() {
        assert_eq!(offer.claim().node_ids.len(), 2);
        let [add, relu] = offer.claim().lowered_work.as_deref().unwrap() else {
            panic!("the complete block must describe both kernels");
        };
        assert_eq!((add.bytes_moved, relu.bytes_moved), (48, 32));
        assert_eq!((add.flops, relu.flops), (Some(4), Some(4)));
        assert_eq!((add.launch_count, relu.launch_count), (0, 0));
    }
    let fast = block
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(fast.plan().partitions.len(), 1);
    assert_eq!(fast.plan().partitions[0].ep, EpId(1));
    let mut session = fast.into_session().unwrap();
    let right = Tensor::from_f32(&[4], &[2., -2., -2., 1.]).unwrap();
    assert_eq!(
        session.run(&[("a", &left), ("b", &right)]).unwrap()[0].to_vec_f32(),
        [3., 0., 1., 5.]
    );
    assert_eq!(session.graph().opset_import(""), Some(13));

    let mut wide = build_chain(&["Neg"]);
    for id in wide.values().keys().collect::<Vec<_>>() {
        wide.value_mut(id).set_dtype(DataType::Float64);
    }
    for source in [build_chain(&["Relu", "Tanh"]), wide] {
        let unmodeled =
            HostRegionOffers::query(&source, weights.clone(), None, candidates.clone(), &limits)
                .unwrap();
        assert_eq!(unmodeled.offers().len(), 2);
        assert!(unmodeled.offers().iter().all(|offer| {
            offer.claim().node_ids.len() == source.num_nodes()
                && offer.claim().lowered_work.is_none()
        }));
    }
}

#[test]
fn host_cover_search_skips_mixed_offers_from_an_exclusive_provider() {
    let graph = build_chain(&["Relu", "Abs"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let mut exclusive = AcceleratorEp::new(vec!["Relu", "Abs"]);
    exclusive.host_model_paths = Some(ModelPathLog::default());
    exclusive.host_offers = Some(vec![offer(&nodes[..1]), offer(&nodes)]);
    exclusive.exclusive_host = true;
    let exclusive = Arc::new(exclusive);
    let mut tail = AcceleratorEp::new(vec!["Abs"]);
    tail.host_model_paths = Some(ModelPathLog::default());
    // These incompatible tails must not consume the bounded cover trials.
    tail.host_offers = Some(vec![offer(&nodes[1..]); 70]);
    let tail = Arc::new(tail);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: exclusive.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: tail.clone(),
        },
    ];
    let candidates = providers
        .iter()
        .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
        .collect();
    let snapshot =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates, &limits).unwrap();
    let [first, whole, last, ..] = snapshot.offers() else {
        panic!("expected a partial and complete exclusive offer and ordinary alternatives");
    };
    let priority = vec![first, last];
    let model = PlacementCostModel::new();
    let control = PlacementControl::default();
    let plan = snapshot
        .plan(
            [priority.clone(), vec![whole]],
            model.clone(),
            control.clone(),
        )
        .unwrap();
    assert_eq!(plan.plan().partitions.len(), 1);
    assert_eq!(plan.plan().partitions[0].nodes, whole.claim.node_ids);
    let mut admitted = 0;
    let searched = snapshot
        .search(model.clone(), control.clone(), |candidate| {
            assert_eq!(
                candidate.partitions.len(),
                1,
                "exclusive admission must precede the resource callback"
            );
            assert_eq!(candidate.partitions[0].ep, EpId(0));
            admitted += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(admitted, 1);
    assert_eq!(searched.plan().partitions[0].nodes, whole.claim.node_ids);

    let pinned = control.clone().pin_region(
        crate::RegionSelector::Nodes(last.claim.node_ids.iter().copied().collect()),
        EpId(1),
    );
    let rejected = [
        snapshot
            .plan([priority], model.clone(), control)
            .unwrap_err(),
        snapshot
            .search(model, pinned, |_| {
                panic!("incompatible cover reached resource admission")
            })
            .unwrap_err(),
        plan_with_selected_host_regions(
            &graph,
            &providers,
            vec![
                (first.ep(), first.claim().clone()),
                (last.ep(), last.claim().clone()),
            ],
            &weights,
            None,
            &limits,
        )
        .unwrap_err(),
    ];
    for error in rejected {
        assert!(
            error
                .to_string()
                .contains("requires exclusive graph ownership"),
            "{error}"
        );
    }
    assert!(exclusive.compiled_host_claims.lock().unwrap().is_empty());
    assert!(tail.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn forwarding_only_host_cover_has_no_scoped_allocation_owner() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
    use nxrt_memory_governor::ProcessMemoryManager;

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(x);
    graph.add_output(x);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let select = || {
        snapshot
            .search(
                PlacementCostModel::new(),
                PlacementControl::default(),
                |_| Ok(true),
            )
            .unwrap()
    };
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(
        select().into_session().unwrap().run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [3.],
    );
    let manager = ProcessMemoryManager::new().unwrap();
    let resources =
        Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let Err(error) = select().into_session_with_resources(resources) else {
        panic!("a scoped cover needs a selected allocation provider");
    };
    assert!(
        error.to_string().contains("select a nonempty cover"),
        "{error}"
    );
}

#[test]
fn host_cover_search_limits_resource_admission_trials() {
    let graph = primitive_add_relu_graph();
    let mut host = AcceleratorEp::new(vec!["Add", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host: Arc<dyn ExecutionProvider> = Arc::new(host);
    let candidates = (0..80)
        .map(|index| EpCandidate::from_provider(EpId(index), host.clone()))
        .collect();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        candidates,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut attempts = 0;
    let failure = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| {
                attempts += 1;
                Ok(false)
            },
        )
        .unwrap_err();
    assert_eq!(attempts, graph.num_nodes() + 64);
    assert!(
        failure.to_string().contains("within its trial limit"),
        "{failure}"
    );
}

#[test]
fn host_cover_search_backtracks_without_splitting_an_unschedulable_offer() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, c, d] = ["x", "a", "b", "c", "d"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.add_input(x);
    graph.set_outputs(vec![c, d]);
    let [a, b, c, d] = [("Abs", x, a), ("Neg", x, b), ("Relu", b, c), ("Relu", a, d)].map(
        |(op, input, output)| {
            graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]))
        },
    );
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let mut host = AcceleratorEp::new(vec!["Abs", "Neg", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host: Arc<dyn ExecutionProvider> = Arc::new(host);
    let (candidates, offers) = [vec![a, c], vec![b, d], vec![a, b, c, d]]
        .into_iter()
        .enumerate()
        .map(|(index, members)| {
            let ep = EpId(index as u32);
            let nodes: Vec<_> = members
                .iter()
                .map(|&id| view.node_index(id).unwrap())
                .collect();
            let claim =
                SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node));
            let provider = ProviderPlacement {
                ep,
                provider: host.clone(),
            };
            (
                EpCandidate::from_provider(ep, host.clone()),
                HostRegionOffer {
                    provider,
                    closed: OrtGraphView::new(&view).closed_source_ports(&claim),
                    claim: Arc::new(claim),
                },
            )
        })
        .unzip();
    let snapshot = HostRegionOffers {
        source: Arc::new(graph),
        weights: weights(),
        model_path: None,
        candidates,
        offers,
        limits: OnnxLoadLimits::default(),
        preparation: crate::PreparationOptions::DISABLED,
        required_work_collected: true,
    };
    let mut admitted = 0;
    let plan = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |cover| {
                assert_eq!(cover.partitions[0].ep, EpId(2));
                admitted += 1;
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(admitted, 1);
    assert_eq!(plan.plan().partitions.len(), 1);
    assert_eq!(plan.plan().partitions[0].nodes, [a, b, c, d]);
}

#[test]
fn ordered_host_completion_backtracks_without_replacing_priority_regions() {
    let graph = build_chain(&["Neg", "Relu", "Sigmoid", "Abs", "Tanh"]);
    let order = graph.topological_order().unwrap();
    let &[neg, relu, sigmoid, abs, tanh] = order.as_slice() else {
        panic!("expected five source nodes");
    };
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node))
    };
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(ModelPathLog::default());
    let primary = Arc::new(primary);
    let weights = weights();
    let limits = OnnxLoadLimits::default();

    for (symbolic, compatible_alternative) in [(false, false), (true, true), (true, false)] {
        let mut graph = graph.clone();
        if symbolic {
            let value = graph.node(relu).output_values().next().unwrap();
            let rows = graph.intern_symbol("rows");
            graph.value_mut(value).set_shape(vec![rows.into()]);
        }
        let mut tail = AcceleratorEp::new(vec!["Relu", "Sigmoid", "Abs", "Tanh"]);
        tail.host_model_paths = Some(ModelPathLog::default());
        let mut offers = vec![
            offer(&[relu, sigmoid, abs]),
            offer(&[relu]),
            offer(&[sigmoid, abs, tanh]),
        ];
        if compatible_alternative {
            offers.extend([offer(&[relu, sigmoid]), offer(&[abs, tanh])]);
        }
        tail.host_offers = Some(offers);
        let tail = Arc::new(tail);
        let mut providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: primary.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: tail.clone(),
            },
        ];
        let plan = plan_ordered_host_cover(
            &Arc::new(graph.clone()),
            &mut providers,
            &weights,
            &limits,
            None,
            Default::default(),
            None,
        );
        if !symbolic || compatible_alternative {
            let plan = plan.unwrap().expect("complete Host cover");
            let selected: Vec<_> = plan
                .partitions
                .iter()
                .map(|part| {
                    assert!(matches!(
                        part.execution,
                        PartitionExecution::CompiledHost(_)
                    ));
                    (part.ep, part.nodes.as_slice())
                })
                .collect();
            let (first, last) = if symbolic {
                (&[relu, sigmoid][..], &[abs, tanh][..])
            } else {
                (&[relu][..], &[sigmoid, abs, tanh][..])
            };
            assert_eq!(
                selected,
                [(EpId(0), &[neg][..]), (EpId(1), first), (EpId(1), last)]
            );
            assert_eq!(plan.transfers.len(), 1);
            assert_eq!(
                plan.transfers[0].value,
                graph.node(neg).output_values().next().unwrap()
            );
        } else {
            let error = plan.unwrap_err();
            assert!(error.to_string().contains("Tanh"), "{error}");
        }
        assert_eq!(
            tail.host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            1
        );
        assert!(tail.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn selected_host_offers_keep_their_lowered_work_after_topological_ordering() {
    use crate::placement::{EpCandidate, PlacementPlanner};

    fn slot(
        id: u32,
        op: &'static str,
        work_bytes: Option<u64>,
        shared_with: Option<Arc<dyn ExecutionProvider>>,
    ) -> ProviderPlacement {
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_buffer_fallback = shared_with;
        provider.host_lowered_work = work_bytes.map(|bytes| {
            Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)])
        });
        ProviderPlacement {
            ep: EpId(id),
            provider: Arc::new(provider),
        }
    }

    let graph = primitive_add_relu_graph();
    let add = slot(0, "Add", Some(100), None);
    let relu = slot(1, "Relu", Some(50), None);
    // Discover the consumer first, then order the cover for execution.
    let providers = [relu, add.clone()];
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights(), &Default::default())
        .unwrap();
    assert_eq!(plan.partitions[0].ep, add.ep);
    assert_eq!(plan.transfers.len(), 1);
    let candidates = |providers: &[ProviderPlacement]| {
        providers
            .iter()
            .map(|slot| {
                let (bandwidth, dispatch) = if slot.ep == EpId(0) {
                    (2.0e6, 7)
                } else {
                    (1.0e6, 9)
                };
                let mut profile = DeviceProfile::new(slot.provider.name());
                profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
                EpCandidate::new(
                    slot.ep,
                    slot.provider.clone(),
                    EpHardwareProfile::from_device_profile(profile)
                        .with_dispatch_overhead(Duration::from_micros(dispatch)),
                )
            })
            .collect()
    };
    let uncalibrated = PlacementPlanner::new(candidates(&providers));
    let unpriced_copy = uncalibrated.lowered_cover_cost(&graph, &plan).unwrap();
    assert!(unpriced_copy.regions.iter().all(Option::is_some));
    assert_eq!(unpriced_copy.transfers, [None]);
    assert_eq!(unpriced_copy.total, None);

    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let calibrated = PlacementPlanner::new(candidates(&providers)).with_cost_model(model.clone());
    assert_eq!(
        calibrated.estimate_lowered_cover(&graph, &plan).unwrap(),
        Some(PlacementCost::estimate(Duration::from_micros(135), 166)),
    );

    let sharing = [
        slot(1, "Relu", Some(50), Some(add.provider.clone())),
        add.clone(),
    ];
    let candidates_with_sharing = candidates(&sharing);
    let offers = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        candidates_with_sharing.clone(),
        &Default::default(),
    )
    .unwrap();
    let selected = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |plan| Ok(plan.transfers.is_empty()),
        )
        .unwrap();
    let shared = selected.plan();
    assert!(shared.transfers.is_empty());
    assert!(selected.cost_breakdown().transfers.is_empty());
    assert_eq!(
        PlacementPlanner::new(candidates_with_sharing)
            .estimate_lowered_cover(&graph, shared)
            .unwrap(),
        Some(PlacementCost::estimate(Duration::from_micros(116), 150)),
    );

    let unknown = [slot(1, "Relu", None, None), add];
    let replaced = PlacementPlanner::new(candidates(&unknown)).with_cost_model(model.clone());
    let error = replaced.estimate_lowered_cover(&graph, &plan).unwrap_err();
    assert!(error.to_string().contains("offering provider"));
    let error = execute(
        &plan,
        &graph,
        &weights(),
        &unknown,
        &[],
        &Default::default(),
    )
    .expect_err("reject the replacement before compiling the first partition");
    assert!(error.to_string().contains("offering provider"));

    let plan =
        plan_with_host_region_discovery(&graph, &unknown, &weights(), &Default::default()).unwrap();
    let calibrated = PlacementPlanner::new(candidates(&unknown)).with_cost_model(model);
    assert_eq!(
        calibrated.estimate_lowered_cover(&graph, &plan).unwrap(),
        None
    );
}

#[test]
fn compiled_host_partition_passes_the_original_offer_to_compile() {
    let graph = primitive_add_relu_graph();
    let mut host = AcceleratorEp::new(vec!["Add", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host = Arc::new(host);
    let slot = ProviderPlacement {
        ep: EpId(0),
        provider: host.clone(),
    };
    let nodes = graph.topological_order().unwrap();
    let bias = graph.node(nodes[0]).inputs()[1].unwrap();
    let claim = SourceRegionClaim {
        node_ids: vec![nodes[1], nodes[0]],
        input_values: vec![bias, graph.inputs()[0]],
        output_values: graph.outputs().to_vec(),
        lowered_work: Some(Arc::from([
            KernelStructure::from_bytes(48).with_launch_count(0),
            KernelStructure::from_bytes(32).with_launch_count(0),
        ])),
    };
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let plan = plan_with_selected_host_regions(
        &graph,
        std::slice::from_ref(&slot),
        vec![(slot.ep, claim.clone())],
        &weights,
        None,
        &limits,
    )
    .unwrap();
    let mut changed = plan.clone();
    changed.partitions[0].inputs.swap(0, 1);
    let error = execute(
        &changed,
        &graph,
        &weights,
        std::slice::from_ref(&slot),
        &[],
        &limits,
    )
    .expect_err("a modified partition must not reach compilation");
    assert!(
        error
            .to_string()
            .contains("offered members or ordered ports")
    );
    assert!(host.compiled_host_claims.lock().unwrap().is_empty());

    let error = execute(&plan, &graph, &weights, &[slot], &[], &limits)
        .expect_err("the fixture must stop at compilation");
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(*host.compiled_host_claims.lock().unwrap(), [claim]);
}

#[test]
fn selected_host_regions_discover_compiled_fallback_without_reassigning_the_seed() {
    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let path = std::path::absolute("selected-host-source.onnx").unwrap();
    let providers = [
        ProviderPlacement {
            ep: EpId(17),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(9),
            provider: linked_compile_only_cpu(&weights, limits),
        },
    ];
    let nodes = graph.topological_order().unwrap();
    let [add, relu] = nodes.as_slice() else {
        panic!("fixture requires Add followed by Relu");
    };
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let seed = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        Some(&path),
        &[&[*relu]],
    )
    .unwrap()
    .pop()
    .unwrap();
    assert_eq!(seed.node_ids, [*add]);
    let relative_path = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, seed.clone())],
        &weights,
        Some(Path::new("relative.onnx")),
        &limits,
    )
    .unwrap_err();
    assert!(
        relative_path
            .to_string()
            .contains("absolute source model path")
    );
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, seed.clone())],
        &weights,
        Some(&path),
        &limits,
    )
    .unwrap();
    assert_eq!(plan.host_model_path.as_deref(), Some(path.as_path()));
    assert_eq!(plan.partitions.len(), 2);
    for (index, part) in plan.partitions.iter().enumerate() {
        assert_eq!(part.ep, providers[index].ep);
        assert_eq!(part.nodes, [nodes[index]]);
        assert!(matches!(
            part.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    let source = plan.legalized_graph.as_deref().unwrap();
    assert_eq!(
        plan.partitions[0]
            .selected_source_offer(source, &providers[0].provider)
            .unwrap(),
        Some(&seed),
    );
    let x = Tensor::from_f32(&[4], &[-5., 4., -12., 30.]).unwrap();
    let inputs = [("x", &x)];
    let unrelated = Arc::new(WeightStore::new());
    let wrong_weights =
        execute(&plan, &graph, &unrelated, &providers, &inputs, &limits).unwrap_err();
    assert!(
        wrong_weights
            .to_string()
            .contains("initializer store from discovery")
    );
    let outputs = execute(&plan, &graph, &weights, &providers, &inputs, &limits).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 1., 0., 10.]);

    let tail = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        Some(&path),
        &[&[*add]],
    )
    .unwrap()
    .pop()
    .unwrap();
    assert_eq!(tail.node_ids, [*relu]);
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, tail)],
        &weights,
        Some(&path),
        &limits,
    )
    .expect("a retained input may come from an unassigned producer");
    assert_eq!(plan.node_placement[add], providers[1].ep);
    assert_eq!(plan.node_placement[relu], providers[0].ep);
    let outputs = execute(&plan, &graph, &weights, &providers, &inputs, &limits).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 1., 0., 10.]);
}

#[test]
fn malformed_selected_host_regions_fail_before_querying_fallback() {
    let graph = build_chain(&["Neg", "Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let queries = ModelPathLog::default();
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.host_model_paths = Some(queries.clone());
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(fallback),
        },
    ];
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |ids: &[NodeId]| {
        let members: Vec<_> = ids.iter().map(|&id| view.node_index(id).unwrap()).collect();
        (
            EpId(0),
            SourceRegionClaim::from_membership(&view, &members, |node| members.contains(&node)),
        )
    };
    let mut missing_output = offer(&nodes[..1]);
    let escaping = missing_output.1.output_values.pop().unwrap();
    let mut missing_input = offer(&nodes[..1]);
    let external = missing_input.1.input_values.pop().unwrap();
    for (selected, reason) in [
        (
            vec![offer(&nodes[..1]), offer(&nodes[..1])],
            format!("overlap at source node #{} in claim #1", nodes[0].0),
        ),
        (
            vec![offer(&[nodes[0], nodes[2]])],
            "form a cyclic partition graph".into(),
        ),
        (
            vec![missing_output],
            format!(
                "escaping value #{} is missing from the output ports",
                escaping.0
            ),
        ),
        (
            vec![missing_input],
            format!(
                "external value #{} that is missing from the input ports",
                external.0
            ),
        ),
    ] {
        let error =
            plan_with_selected_host_regions(&graph, &providers, selected, &weights, None, &limits)
                .unwrap_err();
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains(&reason)),
            "{error}"
        );
        assert!(queries.lock().unwrap().is_empty());
    }
}

#[test]
fn compiled_host_split_passes_the_source_path_and_optimization_limit() {
    let paths = ModelPathLog::default();
    let mut host = AcceleratorEp::new(vec!["Add"]);
    host.host_model_paths = Some(paths.clone());
    let host = Arc::new(host);
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: host.clone(),
        },
        cpu_slot(1),
    ];
    let mut graph = primitive_add_relu_graph();
    graph.set_opset_import("", 29);
    let weights = Arc::new(WeightStore::new());
    let limits = OnnxLoadLimits::default();
    let model_path = std::path::absolute("selected-host-source.onnx").unwrap();
    let preparation = crate::PreparationOptions {
        level: crate::OptimizationLevel::Basic,
        ..Default::default()
    };
    let plan = plan_automatic_host_split(
        &Arc::new(graph.clone()),
        &mut providers,
        &weights,
        &limits,
        Some(&model_path),
        preparation,
        None,
    )
    .unwrap()
    .into_split()
    .expect("a compiled Add followed by a CPU Relu must split");
    let Err(error) = SessionPlan::build_with_logging(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        false,
        crate::PreparationOptions::DISABLED,
        &limits,
        None,
        None,
    ) else {
        panic!("the path probe must stop during compilation");
    };
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(
        *paths.lock().unwrap(),
        [Some(model_path.clone()), Some(model_path)],
    );
    assert_eq!(*host.compiled_host_folding_only.lock().unwrap(), [true]);
}

fn private_symbolic_host_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![coords]));
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(coords)], vec![y]));
    graph
}

#[test]
fn costed_host_placement_keeps_private_shapes_in_a_multi_region_single_owner_cover() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut graph = private_symbolic_host_graph();
    let x = graph.inputs()[0];
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    graph.add_output(negated);

    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .option("optimization", "none")
        .placement_cost_model(PlacementCostModel::new())
        .placement_control(PlacementControl::new())
        .build()
        .expect("pricing cannot require a whole offer when one owner covers both branches");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(plan.partitions.len(), 2);
    assert!(plan.partitions.iter().all(|region| region.ep == EpId(0)));
    assert!(plan.transfers.is_empty());
    let input = Tensor::from_f32(&[4], &[-1., 0., 2., 0.]).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_i64(), [1, 2]);
    assert_eq!(output[1].to_vec_f32(), [1., 0., -2., 0.]);
}

#[test]
fn homogeneous_host_search_reserves_a_later_whole_offer() {
    if crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }

    struct PrefixOffers(Option<nxrt_executor::NativeGraphCompiler>);
    impl nxrt_ep_api::GraphKernelCompiler for PrefixOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
            search: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let prefix = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "Neg")
                .unwrap();
            let offer = SourceRegionClaim {
                node_ids: vec![prefix.id()],
                input_values: prefix.input_values().collect(),
                output_values: prefix.output_values().collect(),
                lowered_work: None,
            };
            let mut offers = vec![offer; 80];
            if let Some(native) = &self.0 {
                offers.extend(
                    native
                        .claim_host_regions(graph, leaf, retained, storage, scope, search)?
                        .into_iter()
                        .filter(|claim| claim.node_ids.len() == graph.num_nodes()),
                );
            }
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            assert_eq!(request.nodes.len(), request.graph.num_nodes());
            self.0
                .as_ref()
                .expect("an incomplete provider must not compile")
                .compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("an incomplete provider must not compile");
        }
    }

    let (graph, [_, _, shape]) = private_symbolic_host_graph_with_negation();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host = |native| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(PrefixOffers(native))),
        )
    };
    let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
    for pinned in [false, true] {
        let first = host(None);
        let (second, control) = if pinned {
            (
                host(Some(nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    limits,
                ))),
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(1)),
            )
        } else {
            (
                linked_compile_only_cpu(&weights, limits),
                PlacementControl::new(),
            )
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(first).then(second))
            .option("optimization", "none")
            .placement_cost_model(PlacementCostModel::new())
            .placement_control(control)
            .build()
            .expect("incomplete prefixes must not hide an exact whole offer");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("the later provider offered a whole program");
        };
        assert_eq!(region.ep, EpId(1));
        assert!(plan.is_compiled_host_cover());
        assert!(plan.transfers.is_empty());
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, 1]
        );
    }
}

#[test]
fn compile_only_host_placement_keeps_private_symbols_inside_selected_regions() {
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let negated = graph.node(neg).output_values().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled_neg = Arc::new(AtomicUsize::new(0));
    let prefix = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Neg",
                requires_retained: false,
                compiled: compiled_neg.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let full = linked_compile_only_cpu(&weights, limits);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    if crate::session_build::hetero_placement_env_enabled(true) {
        let fixed_ports = EpHardwareProfile::new("fixed Host region ports")
            .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly);
        for fully_pinned in [false, true] {
            let mut candidates = vec![
                EpCandidate::new(EpId(0), prefix.clone(), fixed_ports.clone()),
                EpCandidate::new(EpId(1), full.clone(), fixed_ports.clone()),
            ];
            let mut control = PlacementControl::new();
            if fully_pinned {
                candidates.push(EpCandidate::from_provider(EpId(2), cpu_slot(2).provider));
                control = control
                    .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0))
                    .pin_region(
                        crate::RegionSelector::Nodes([nonzero, shape].into()),
                        EpId(1),
                    );
            }
            let plan = PlacementPlanner::new(candidates)
                .with_control(control)
                .plan_for_session(
                    &graph,
                    Some(&weights),
                    &limits,
                    Some(crate::placement::SessionRegionPlanning {
                        model_path: None,
                        preparation: crate::PreparationOptions::DISABLED,
                        weights: &weights,
                        compare_unpinned_covers: false,
                    }),
                )
                .expect("fixed shape applies to region ports, not a private tensor");
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(plan.heterogeneous.node_placement[&neg], EpId(0));
            assert_eq!(plan.heterogeneous.node_placement[&nonzero], EpId(1));
        }
    }
    for (optimization, pin, exposed, related) in [
        ("all", false, false, false),
        ("none", false, false, false),
        ("all", true, false, false),
        ("none", true, false, false),
        ("none", false, true, false),
        ("all", false, false, true),
    ] {
        let mut graph = graph.clone();
        if exposed {
            graph.add_output(coords);
        }
        if related {
            let nxrt_ir::Dim::Symbolic(count) = graph.value(coords).shape()[1] else {
                panic!("expected a private count symbol");
            };
            let outside = graph.intern_symbol("outside");
            graph.symbol_unifications.push((count, outside));
        }
        let control = if pin {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(1))
        } else {
            PlacementControl::new()
        };
        let previously_compiled = compiled_neg.load(Ordering::SeqCst);
        let result = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(prefix.clone()).then(full.clone()),
            )
            .option("optimization", optimization)
            .placement_cost_model(PlacementCostModel::new())
            .placement_control(control)
            .build();
        let mixed = crate::session_build::hetero_placement_env_enabled(true);
        if !mixed && !exposed && !related {
            let mut session =
                result.expect("opting out still permits a complete cover on the pinned Host");
            let plan = session.heterogeneous_plan().unwrap();
            assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
            assert!(
                plan.partitions
                    .iter()
                    .any(|region| region.nodes.contains(&nonzero) && region.nodes.contains(&shape))
            );
            assert!(plan.is_compiled_host_cover());
            assert!(plan.transfers.is_empty());
            if pin {
                let pinned = session
                    .placement_plan()
                    .unwrap()
                    .partitions
                    .iter()
                    .find(|region| region.nodes.contains(&shape))
                    .unwrap();
                assert!(matches!(
                    pinned.rationale,
                    crate::PlacementRationale::PinnedByCaller { .. }
                ));
            }
            let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
                [1, 1]
            );
            assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled);
            continue;
        }
        if exposed || related {
            let error = result
                .err()
                .expect("invalid Host geometry must reject the cover");
            let expected = if exposed {
                "(coords) has unknown rank or symbolic shape"
            } else {
                "is not private to one Host region"
            };
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains(expected)),
                "{error}"
            );
            assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled);
            continue;
        }
        let mut session = result.expect("the intermediate is private to the Host region");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.as_slice()))
                .collect::<Vec<_>>(),
            [(EpId(0), &[neg][..]), (EpId(1), &[nonzero, shape])]
        );
        let [transfer] = plan.transfers.as_slice() else {
            panic!("only the fixed Neg result crosses the Host boundary");
        };
        assert_eq!(transfer.value, negated);
        let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, 1]
        );
        assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled + 1);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn compile_only_host_placement_names_required_hardware_limits() {
    let graph = build_chain(&["Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let unrestricted =
        EpCandidate::from_provider(EpId(0), linked_compile_only_cpu(&weights, limits));
    let restricted = EpCandidate::new(
        EpId(1),
        linked_compile_only_cpu(&weights, limits),
        EpHardwareProfile::new("scalar-only Host").with_max_tensor_rank(0),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let partial = if crate::session_build::hetero_placement_env_enabled(true) {
        nodes[1]
    } else {
        nodes[0]
    };
    for (slots, control, expected_node) in [
        (vec![restricted.clone()], PlacementControl::new(), nodes[0]),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new().exclude_ep(EpId(0)),
            nodes[0],
        ),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new().pin_region(
                crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
                EpId(1),
            ),
            nodes[0],
        ),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1)),
            partial,
        ),
    ] {
        let error = PlacementPlanner::new(slots)
            .with_control(control)
            .plan_for_session(
                &graph,
                Some(&weights),
                &limits,
                Some(crate::placement::SessionRegionPlanning {
                    model_path: None,
                    preparation: crate::PreparationOptions::DISABLED,
                    weights: &weights,
                    compare_unpinned_covers: false,
                }),
            )
            .expect_err("the required Host owner cannot admit rank-one tensors");
        let expected = format!(
            "source node #{} ({})",
            expected_node.0,
            graph.node(expected_node).op_type,
        );
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains(&expected)
                    && placement_summary.contains("EpId(1)")
                    && placement_summary.contains("tensor rank 1")
                    && placement_summary.contains("limit of 0")),
            "{error}"
        );
    }
    let plan = PlacementPlanner::new(vec![restricted, unrestricted])
        .plan_for_session(
            &graph,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                weights: &weights,
                compare_unpinned_covers: false,
            }),
        )
        .expect("an unpinned hardware decline must leave the complete alternative available");
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert!(
        plan.heterogeneous
            .partitions
            .iter()
            .all(|region| region.ep == EpId(0))
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn fixed_compile_only_host_placement_preserves_region_boundary_errors() {
    let mut graph = private_symbolic_host_graph();
    let [nonzero, _] = graph.topological_order().unwrap().try_into().unwrap();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    graph.add_output(coords);
    let (mut custom, _) = custom_inverse_negation_graph();
    let rows = nxrt_ir::Dim::Symbolic(custom.intern_symbol("rows"));
    custom
        .value_mut(custom.inputs()[0])
        .set_shape(vec![rows, rows]);
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (source, value) in [(graph, "coords"), (custom, "x")] {
        for (providers, control) in [
            (
                crate::ExecutionProviderOrder::new(cpu.clone()),
                PlacementControl::new(),
            ),
            (
                crate::ExecutionProviderOrder::new(cpu.clone()).then(cpu_slot(1).provider),
                PlacementControl::new().exclude_ep(EpId(1)),
            ),
            (
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu.clone()),
                PlacementControl::new().require_exclusive(EpId(1)),
            ),
        ] {
            let error = crate::InferenceSession::builder()
                .model_graph(source.clone(), weights.clone())
                .execution_providers(providers)
                .placement_control(control)
                .build()
                .err()
                .expect("an exposed symbolic port cannot bind a fixed Host cover");
            let expected = format!("({value}) has unknown rank or symbolic shape");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains(&expected)),
                "{error}"
            );
        }
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn exclusive_compile_only_host_placement_explains_incomplete_offers() {
    let weights = weights();
    let compiled = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Relu",
                requires_retained: false,
                compiled: compiled.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (graph, reason) in [
        (primitive_add_relu_graph(), "Add"),
        (
            custom_inverse_negation_graph().0,
            "pkg.torch.aten::linalg_inv",
        ),
        (fixed_private_if_graph(), "no exact whole Host offer"),
    ] {
        let error = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu.clone()),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build()
            .err()
            .expect("an incomplete cover cannot be selected");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("EpId(1)") && placement_summary.contains(reason)),
            "{error}"
        );
    }
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn exclusive_custom_host_placement_names_a_rejected_internal_cut() {
    struct SingletonOffers;

    impl nxrt_ep_api::GraphKernelCompiler for SingletonOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            _: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            _: nxrt_ep_api::GraphKernelScope,
            _: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let cache = GraphViewCache::build(graph).unwrap();
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let mut offers: Vec<_> = view
                .nodes()
                .map(|node| {
                    SourceRegionClaim::from_membership(&view, &[node], |other| node == other)
                })
                .collect();
            let mut incomplete = offers[0].clone();
            incomplete.output_values.clear();
            offers.push(incomplete);
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            _: nxrt_ep_api::TensorBodyRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("a rejected symbolic cut must not reach Compile");
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("a rejected symbolic cut must not reach Compile");
        }
    }

    let mut graph = private_symbolic_host_graph();
    let nonzero = graph.topological_order().unwrap()[0];
    graph.set_opset_import("fixture.custom", 1);
    graph.node_mut(nonzero).set_domain("fixture.custom");
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SingletonOffers)),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu))
        .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
        .build()
        .err()
        .expect("symbolic coordinates cannot cross the offered region boundary");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("EpId(1)")
                && placement_summary.contains("(coords) has unknown rank or symbolic shape")),
        "{error}"
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn cost_aware_host_placement_compares_private_symbolic_programs() {
    let graph = private_symbolic_host_graph();
    let nodes = graph.topological_order().unwrap();
    let intermediate = graph.node(nodes[0]).output_values().next().unwrap();
    let mut profile = DeviceProfile::new("calibrated fixed Host ports");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly)
        .with_dispatch_overhead(Duration::from_micros(7));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (exposed, complete, exclusive, first_bytes, second_bytes, expected) in [
        (false, true, false, Some(100), Some(20), Some((EpId(1), 27))),
        (false, true, false, Some(10), Some(20), Some((EpId(0), 17))),
        (false, true, false, Some(20), Some(20), Some((EpId(0), 27))),
        (false, true, false, Some(10), None, Some((EpId(0), 17))),
        (true, true, false, Some(100), Some(20), None),
        (false, false, false, Some(100), Some(20), None),
        (false, true, false, None, Some(20), None),
        (
            false,
            false,
            true,
            Some(100),
            Some(20),
            Some((EpId(0), 107)),
        ),
    ] {
        let mut graph = graph.clone();
        if exposed {
            graph.add_output(intermediate);
        }
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let members: Vec<_> = view.nodes().collect();
        let provider = |members: &[nxrt_ir::NodeIndex], bytes: Option<u64>, exclusive| {
            let mut offer =
                SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
            offer.lowered_work = bytes.map(|bytes| {
                Arc::from([KernelStructure::from_bytes(bytes)
                    .with_flops(0)
                    .with_launch_count(0)])
            });
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.exclusive_host = exclusive;
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![offer]);
            Arc::new(provider)
        };
        let first = provider(&members, first_bytes, exclusive);
        let second = provider(
            if complete { &members } else { &members[1..] },
            second_bytes,
            false,
        );
        let plan = PlacementPlanner::new(vec![
            EpCandidate::new(
                EpId(0),
                first.clone(),
                if exclusive {
                    hardware
                        .clone()
                        .with_dynamic_shape_support(crate::DynamicShapeSupport::Full)
                } else {
                    hardware.clone()
                },
            ),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ])
        .plan_for_session(
            &graph,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                weights: &weights,
                compare_unpinned_covers: true,
            }),
        );
        if let Some((ep, micros)) = expected
            .filter(|_| !exclusive || crate::session_build::hetero_placement_env_enabled(true))
        {
            let plan = plan.expect("the private symbolic value is not a Host boundary");
            let [region] = plan.heterogeneous.partitions.as_slice() else {
                panic!("expected an exact whole Host program");
            };
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(region.ep, ep);
            assert_eq!(region.nodes, nodes);
            assert!(plan.heterogeneous.transfers.is_empty());
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn cost_aware_host_placement_keeps_split_offers_with_a_dead_symbolic_result() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 1, 4]));
    let pooled = graph.create_named_value("pooled", DataType::Float32, static_shape([1, 1, 3]));
    let extent = graph.intern_symbol("dead_extent");
    let indices = graph.create_named_value(
        "unused_indices",
        DataType::Int64,
        vec![1.into(), 1.into(), extent.into()],
    );
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 1, 3]));
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![output]);
    let mut pool = Node::new(
        NodeId(0),
        "MaxPool",
        vec![Some(input)],
        vec![pooled, indices],
    );
    pool.attributes
        .insert("kernel_shape".into(), Attribute::Ints(vec![2]));
    let pool = graph.insert_node(pool);
    let relu = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(pooled)],
        vec![output],
    ));
    let make_offer = |id, from, to, bytes| SourceRegionClaim {
        node_ids: vec![id],
        input_values: vec![from],
        output_values: vec![to],
        lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)])),
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let candidates = [(10, 300), (300, 10)]
        .into_iter()
        .enumerate()
        .map(|(i, (head, tail))| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![
                make_offer(pool, input, pooled, head),
                make_offer(relu, pooled, output, tail),
            ]);
            EpCandidate::new(EpId(i as u32), Arc::new(provider), hardware.clone())
        })
        .collect();
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let weights = weights();
    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .plan_for_session(
            &graph,
            Some(&weights),
            &OnnxLoadLimits::default(),
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                weights: &weights,
                compare_unpinned_covers: true,
            }),
        );
    if crate::session_build::hetero_placement_env_enabled(true) {
        let plan = plan.expect("the unused symbolic result never needs an independent boundary");
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(plan.heterogeneous.node_placement[&pool], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
        assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(35)));
    } else {
        assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
    }
}

#[test]
fn fixed_host_placement_keeps_symbolic_intermediates_inside_static_ports() {
    let mut graph = private_symbolic_host_graph();
    let nodes = graph.topological_order().unwrap();
    let (nonzero, shape) = (nodes[0], nodes[1]);
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let y = graph.outputs()[0];
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let providers = [
        cpu_slot(0),
        ProviderPlacement {
            ep: EpId(1),
            provider: linked_compile_only_cpu(&weights, limits),
        },
    ];
    let hardware = EpHardwareProfile::from_device_profile(DeviceProfile::new("fixed Host ports"))
        .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly);
    let mut legacy_capable = AcceleratorEp::new(vec!["NonZero", "Shape"]);
    legacy_capable.device = DeviceId::cpu();
    legacy_capable.host_model_paths = Some(ModelPathLog::default());
    let legacy_capable = Arc::new(legacy_capable);
    let context = || crate::placement::SessionRegionPlanning {
        model_path: None,
        preparation: crate::PreparationOptions::DISABLED,
        weights: &weights,
        compare_unpinned_covers: false,
    };
    for control in [
        PlacementControl::new().require_exclusive(EpId(1)),
        PlacementControl::new().exclude_ep(EpId(0)),
    ] {
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), providers[0].provider.clone()),
            EpCandidate::new(EpId(1), providers[1].provider.clone(), hardware.clone()),
        ])
        .with_control(control.clone());
        let plan = planner
            .plan_for_session(&graph, Some(&weights), &limits, Some(context()))
            .unwrap();
        let [region] = plan.heterogeneous.partitions.as_slice() else {
            panic!("the selected region must own the symbolic intermediate");
        };
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, [nonzero, shape]);
        assert!(plan.heterogeneous.is_compiled_host_cover());
        let mut executor = SessionPlan::build(
            plan.heterogeneous,
            &graph,
            &weights,
            &providers,
            &providers[1].provider,
            None,
            &limits,
        )
        .unwrap();
        for (values, count) in [([1., 0., 3., 0.], 2_i64), ([1.; 4], 4)] {
            let x = Tensor::from_f32(&[4], &values).unwrap();
            let output = executor.run(&[("x", &x)]).unwrap();
            assert_eq!(
                output[0].as_bytes(),
                [1, count].map(i64::to_ne_bytes).concat()
            );
        }

        let mut exposed = graph.clone();
        exposed.add_output(coords);
        let error = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), providers[0].provider.clone()),
            EpCandidate::new(EpId(1), legacy_capable.clone(), hardware.clone()),
        ])
        .with_control(control)
        .plan_for_session(&exposed, Some(&weights), &limits, Some(context()))
        .unwrap_err();
        assert!(error.to_string().contains("FixedOnly"), "{error}");
    }

    let z = graph.create_named_value("z", DataType::Int64, static_shape([2]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
    graph.set_outputs(vec![z]);
    let mut competing = AcceleratorEp::new(vec!["Neg"]);
    competing.device = DeviceId::cpu();
    competing.host_model_paths = Some(ModelPathLog::default());
    let error = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), Arc::new(competing)),
        EpCandidate::new(EpId(1), legacy_capable, hardware),
    ])
    .with_control(
        PlacementControl::new()
            .pin_region(
                crate::RegionSelector::Nodes([nonzero, shape].into()),
                EpId(1),
            )
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0)),
    )
    .plan_for_session(&graph, Some(&weights), &limits, Some(context()))
    .unwrap_err();
    assert!(error.to_string().contains("FixedOnly"), "{error}");
}

#[test]
fn host_cover_skips_costing_unaddressable_ports_and_keeps_a_private_alternative() {
    let element_bytes = std::mem::size_of::<f32>();
    for (extent, case) in [
        (usize::MAX / element_bytes + 1, "byte count"),
        (isize::MAX as usize / element_bytes, "padded layout"),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let target = graph.create_named_value("target", DataType::Int64, static_shape([1]));
        graph.set_initializer(target, inline_i64(&[1], &[i64::try_from(extent).unwrap()]));
        let huge = graph.create_named_value("huge", DataType::Float32, static_shape([extent]));
        let y = graph.create_named_value("y", DataType::Int64, static_shape([1]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let expand = graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(x), Some(target)],
            vec![huge],
        ));
        let shape = graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(huge)], vec![y]));
        let provider = |id, ops, refuse_cost: bool| {
            let mut provider = AcceleratorEp::new(ops);
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_work_failure =
                refuse_cost.then_some("unaddressable Host port was priced");
            EpCandidate::from_provider(EpId(id), Arc::new(provider))
        };
        let control = PlacementControl::new();
        let offers = HostRegionOffers::query_for_preparation(
            &graph,
            weights(),
            None,
            vec![
                provider(0, vec!["Expand"], true),
                provider(1, vec!["Shape"], true),
                provider(2, vec!["Expand", "Shape"], false),
            ],
            &OnnxLoadLimits::default(),
            control.clone(),
            crate::PreparationOptions::DISABLED,
        )
        .unwrap_or_else(|error| panic!("{case} overflow: {error}"));
        let cover = offers
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        let [region] = cover.plan().partitions.as_slice() else {
            panic!("the unaddressable intermediate must stay private");
        };
        assert_eq!(region.ep, EpId(2));
        assert_eq!(region.nodes, [expand, shape]);
    }
}

#[test]
fn malformed_retained_host_geometry_fails_before_querying_fallback() {
    let (mut graph, [_, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let queries = ModelPathLog::default();
    let mut fallback = AcceleratorEp::new(vec!["Neg", "NonZero", "Shape"]);
    fallback.host_model_paths = Some(queries.clone());
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(fallback),
        },
    ];
    let plan = |graph: &Graph, members: &[NodeId]| {
        let cache = source_view_cache(graph).unwrap();
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        let offer = SourceRegionClaim::from_membership(&view, &nodes, |id| nodes.contains(&id));
        plan_with_selected_host_regions(
            graph,
            &providers,
            vec![(EpId(0), offer)],
            &weights,
            None,
            &limits,
        )
    };

    let error = plan(&graph, &[nonzero]).unwrap_err();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("(coords)") && placement_summary.contains("fixed shapes")),
        "{error}"
    );
    assert!(queries.lock().unwrap().is_empty());

    let other_coords = graph.create_named_value(
        "other_coords",
        DataType::Int64,
        graph.value(coords).shape().to_vec(),
    );
    let dims = graph.create_named_value("other_dims", DataType::Int64, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(graph.inputs()[0])],
        vec![other_coords],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(other_coords)],
        vec![dims],
    ));
    graph.add_output(dims);
    let error = plan(&graph, &[nonzero, shape]).unwrap_err();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("spans Host regions")),
        "{error}"
    );
    assert!(queries.lock().unwrap().is_empty());
}

#[test]
fn compiled_host_cover_keeps_data_dependent_shapes_inside_the_offer() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("nonzero_count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let dimensions = graph.create_named_value("dimensions", DataType::Int64, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let nonzero = graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![coords]));
    let shape = graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(coords)],
        vec![dimensions],
    ));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(dimensions)], vec![y]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let providers = [EpId(0), EpId(1)].map(|ep| ProviderPlacement {
        ep,
        provider: linked_compile_only_cpu(&weights, limits),
    });
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let mut seeds = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        None,
        &[&[neg]],
    )
    .unwrap();
    assert_eq!(seeds.len(), 1);
    let seed = seeds.pop().unwrap();
    assert_eq!(seed.node_ids, [nonzero, shape]);
    let mut bad_hint = AcceleratorEp::new(vec!["NonZero"]);
    bad_hint.host_model_paths = Some(ModelPathLog::default());
    bad_hint.host_work_failure = Some("a symbolic Host port is not eligible for costing");
    let mut hint = AcceleratorEp::new(vec!["NonZero", "Shape"]);
    hint.host_model_paths = Some(ModelPathLog::default());
    let snapshot = HostRegionOffers::query_for_preparation(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), Arc::new(bad_hint)),
            EpCandidate::from_provider(EpId(1), Arc::new(hint)),
            EpCandidate::from_provider(EpId(2), providers[1].provider.clone()),
        ],
        &limits,
        PlacementControl::default(),
        crate::PreparationOptions::DISABLED,
    )
    .unwrap();
    assert_eq!(snapshot.offers()[0].claim().node_ids, [nonzero]);
    let ranked = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(ranked.plan().partitions.len(), 2);
    assert_eq!(ranked.plan().partitions[0].nodes, [nonzero, shape]);
    assert_eq!(ranked.plan().partitions[0].ep, EpId(1));
    assert_eq!(ranked.plan().partitions[1].nodes, [neg]);
    assert_eq!(ranked.plan().partitions[1].ep, EpId(2));
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), seed)],
        &weights,
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, dimensions);
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for (input, expected) in [([1., 0., 3., 0.], [-1_i64, -2]), ([1.; 4], [-1, -4])] {
        let x = Tensor::from_f32(&[4], &input).unwrap();
        let outputs = executor.run(&[("x", &x)]).unwrap();
        assert_eq!(
            outputs[0].as_bytes(),
            expected.map(i64::to_ne_bytes).concat(),
        );
    }

    let plan_split = |graph: &Graph, members: [&[NodeId]; 2]| {
        let cache = source_view_cache(graph).unwrap();
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let claims = members
            .into_iter()
            .zip(&providers)
            .map(|(nodes, slot)| {
                let nodes: Vec<_> = nodes
                    .iter()
                    .map(|&id| view.node_index(id).unwrap())
                    .collect();
                let claim =
                    SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node));
                (slot.ep, claim)
            })
            .collect();
        plan_with_selected_host_regions(graph, &providers, claims, &weights, None, &limits)
    };
    // The same coordinates need a fixed shape if the cover exposes them.
    let error = plan_split(&graph, [&[nonzero], &[shape, neg]]).unwrap_err();
    assert!(error.to_string().contains("(coords)"), "{error}");
    assert!(error.to_string().contains("fixed shapes"), "{error}");

    let other_coords = graph.create_named_value(
        "other_coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let other_output = graph.create_named_value("other_output", DataType::Int64, static_shape([2]));
    let other_nonzero = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(x)],
        vec![other_coords],
    ));
    let other_shape = graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(other_coords)],
        vec![other_output],
    ));
    graph.add_output(other_output);
    let error = plan_split(
        &graph,
        [&[nonzero, shape, neg], &[other_nonzero, other_shape]],
    )
    .unwrap_err();
    assert!(error.to_string().contains("spans Host regions"), "{error}");

    let total = graph.create_named_value("total", DataType::Int64, static_shape([2]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(y), Some(other_output)],
        vec![total],
    ));
    graph.set_outputs(vec![total]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node))
    };
    let joined = [nonzero, shape, neg, other_nonzero, other_shape];
    let mut snapshot_candidates: Vec<_> = [&joined[..3], &joined[..]]
        .into_iter()
        .enumerate()
        .map(|(index, members)| {
            let mut host = AcceleratorEp::new(vec!["NonZero", "Shape", "Neg"]);
            host.host_model_paths = Some(ModelPathLog::default());
            host.host_offers = Some(vec![offer(members)]);
            EpCandidate::from_provider(EpId(index as u32), Arc::new(host))
        })
        .collect();
    snapshot_candidates.push(EpCandidate::from_provider(
        EpId(2),
        providers[1].provider.clone(),
    ));
    let snapshot =
        HostRegionOffers::query(&graph, weights, None, snapshot_candidates, &limits).unwrap();
    assert_eq!(snapshot.offers()[0].claim().node_ids, joined[..3]);
    let compared = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(compared.plan().partitions.len(), 2);
    assert_eq!(compared.plan().partitions[0].nodes, joined);
    assert_eq!(compared.plan().partitions[0].ep, EpId(1));
    assert_eq!(compared.plan().partitions[1].nodes, [add]);
    assert_eq!(compared.plan().partitions[1].ep, EpId(2));
}

#[test]
fn shared_host_boundary_requires_the_same_fallback_instance_at_build() {
    let cpu = cpu_slot(1);
    let mut host = AcceleratorEp::new(vec!["Add"]);
    host.device = cpu.provider.device_id();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_buffer_fallback = Some(cpu.provider.clone());
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let mut graph = primitive_add_relu_graph();
    graph.set_opset_import("", 29);
    let weights = Arc::new(WeightStore::new());
    let limits = OnnxLoadLimits::default();
    let shared = plan_automatic_host_split(
        &Arc::new(graph.clone()),
        &mut [host.clone(), cpu.clone()],
        &weights,
        &limits,
        None,
        Default::default(),
        None,
    )
    .unwrap()
    .into_split()
    .unwrap();
    assert!(shared.transfers.is_empty());

    let sum = shared.partitions[0].outputs[0];
    assert_eq!(
        shared::private_edges(&graph, &shared).get(&sum),
        Some(&(host.ep, cpu.ep))
    );
    let mut escaping = graph.clone();
    escaping.add_output(sum);
    assert!(shared::private_edges(&escaping, &shared).is_empty());
    let mut fanout = shared.clone();
    let mut extra = fanout.partitions[1].clone();
    extra.ep = EpId(2);
    fanout.partitions.push(extra);
    assert!(shared::private_edges(&graph, &fanout).is_empty());

    let replacement = cpu_slot(1);
    assert_eq!(replacement.provider.device_id(), cpu.provider.device_id());
    assert!(!Arc::ptr_eq(&replacement.provider, &cpu.provider));
    let mut providers = [host, replacement];
    let copied = plan_automatic_host_split(
        &Arc::new(graph.clone()),
        &mut providers,
        &weights,
        &limits,
        None,
        Default::default(),
        None,
    )
    .unwrap()
    .into_split()
    .unwrap();
    assert!(shared::private_edges(&graph, &copied).is_empty());
    assert_eq!(copied.transfers.len(), 1);
    let Err(error) = execute(&shared, &graph, &weights, &providers, &[], &limits) else {
        panic!("replacing a provider must invalidate the old Host allocator proof");
    };
    assert!(error.to_string().contains("lost its allocator proof"));
}

fn op_count(graph: &Graph, op: &str) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.op_type == op)
        .count()
}

fn onnx_tensor_type(dims: &[i64]) -> onnx::TypeProto {
    use onnx::tensor_shape_proto::{Dimension, dimension::Value as DV};
    onnx::TypeProto {
        value: Some(onnx::type_proto::Value::TensorType(
            onnx::type_proto::Tensor {
                elem_type: 1,
                shape: Some(onnx::TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&n| Dimension {
                            value: Some(DV::DimValue(n)),
                            ..Default::default()
                        })
                        .collect(),
                }),
            },
        )),
        ..Default::default()
    }
}

fn onnx_value_info(name: &str, dims: &[i64]) -> onnx::ValueInfoProto {
    onnx::ValueInfoProto {
        name: name.to_string(),
        r#type: Some(onnx_tensor_type(dims)),
        ..Default::default()
    }
}

fn onnx_f32_initializer(name: &str, data: &[f32]) -> onnx::TensorProto {
    onnx::TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![data.len() as i64],
        raw_data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ..Default::default()
    }
}

fn onnx_node(op: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn onnx_call(op: &str, domain: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    let mut node = onnx_node(op, inputs, outputs);
    node.domain = domain.to_string();
    node
}

fn onnx_float_attr(name: &str, value: f32) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        f: Some(value),
        ..Default::default()
    }
}

fn onnx_ref_attr(name: &str, ref_attr_name: &str) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        ref_attr_name: ref_attr_name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        ..Default::default()
    }
}

fn onnx_call_with_attrs(
    op: &str,
    domain: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: Vec<onnx::AttributeProto>,
) -> onnx::NodeProto {
    let mut node = onnx_call(op, domain, inputs, outputs);
    node.attribute = attributes;
    node
}

fn attributed_leaky_relu_model_bytes() -> Vec<u8> {
    let mut body = onnx_node("LeakyRelu", &["X"], &["Y"]);
    body.attribute = vec![onnx_ref_attr("alpha", "alpha")];
    let func = onnx::FunctionProto {
        name: "ParamLeakyRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string()],
        output: vec!["Y".to_string()],
        attribute: vec!["alpha".to_string()],
        node: vec![body],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        node: vec![onnx_call_with_attrs(
            "ParamLeakyRelu",
            "custom.domain",
            &["x"],
            &["y"],
            vec![onnx_float_attr("alpha", 0.25)],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

fn fused_add_relu_model_bytes() -> Vec<u8> {
    let func = onnx::FunctionProto {
        name: "FusedAddRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string(), "B".to_string()],
        output: vec!["Y".to_string()],
        node: vec![
            onnx_node("Add", &["X", "B"], &["sum"]),
            onnx_node("Relu", &["sum"], &["Y"]),
        ],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        initializer: vec![onnx_f32_initializer("b", &[1.0, -3.0, 10.0, -20.0])],
        node: vec![onnx_call(
            "FusedAddRelu",
            "custom.domain",
            &["x", "b"],
            &["y"],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
fn partition_assembly_keeps_assignments_without_leaf_admission() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let boundary = graph.node(nodes[1]).output_values().next().unwrap();
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let placement = HashMap::from([
        (nodes[0], EpId(0)),
        (nodes[1], EpId(0)),
        (nodes[2], EpId(1)),
    ]);

    let plan = plan_assigned(graph, false, &providers, placement).unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, nodes[..2]);
    assert_eq!(plan.partitions[0].outputs, [boundary]);
    assert_eq!(plan.partitions[1].nodes, nodes[2..]);
    assert_eq!(plan.partitions[1].inputs, [boundary]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, boundary);
}

#[test]
fn priority_placement_selects_provider_offers_before_querying_fallback() {
    let graph = build_chain(&["Neg", "Relu", "Abs", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let probes = Arc::new(Mutex::new(Vec::new()));
    let mut primary = AcceleratorEp::new(vec!["Relu", "Abs"]);
    primary.probes = Some(probes.clone());
    let primary_device = primary.device;
    let mut fallback = AcceleratorEp::new(vec!["Relu", "Abs", "Neg"]);
    fallback.device.index = 1;
    fallback.probes = Some(probes.clone());
    fallback.must_not_probe = vec!["Relu", "Abs"];
    let fallback_device = fallback.device;
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(primary),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(fallback),
        },
    ];
    let PlacementDecision::Heterogeneous(plan) =
        classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap()
    else {
        panic!("expected the uncovered Neg to be assigned to the fallback");
    };
    assert_eq!(plan.partitions[0].nodes, nodes[..1]);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert_eq!(plan.partitions[1].nodes, nodes[1..3]);
    assert_eq!(plan.partitions[1].ep, EpId(0));
    assert_eq!(plan.partitions[2].nodes, nodes[3..]);
    assert_eq!(plan.partitions[2].ep, EpId(1));
    assert_eq!(
        *probes.lock().unwrap(),
        [
            (primary_device, nodes[0]),
            (primary_device, nodes[1]),
            (primary_device, nodes[2]),
            (primary_device, nodes[3]),
            (fallback_device, nodes[0]),
            (fallback_device, nodes[3]),
        ],
    );
}

#[test]
fn priority_offers_preserve_earlier_regions_without_closing_a_cycle() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([4]));
    let (x, a, b, sum, product) = (
        value("x"),
        value("a"),
        value("b"),
        value("sum"),
        value("product"),
    );
    graph.add_input(x);
    graph.add_output(sum);
    graph.add_output(product);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![a]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![b]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    let mul = graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(a), Some(b)],
        vec![product],
    ));
    let providers = vec![accel_slot(0, vec!["Relu", "Add"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let actual: Vec<_> = plan
        .partitions
        .iter()
        .map(|part| (part.ep, part.nodes.as_slice()))
        .collect();
    assert_eq!(
        actual,
        [
            (EpId(1), &[neg][..]),
            (EpId(0), &[relu, add][..]),
            (EpId(1), &[mul][..])
        ],
    );
    assert_eq!(plan.partitions[1].inputs, [x, b]);
    assert_eq!(plan.partitions[1].outputs, [a, sum]);

    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let view = OrtGraphView::new(&view);
    let offers = [
        SourceRegionClaim {
            node_ids: vec![neg, mul],
            input_values: vec![x, a],
            output_values: vec![b, product],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: Vec::new(),
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: vec![x],
            output_values: Vec::new(),
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: vec![x],
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![mul],
            input_values: vec![a, b],
            output_values: vec![product],
            lowered_work: None,
        },
    ];
    let selected = select_host_offers(
        &view,
        &plan.partitions[1..2],
        &HashSet::from([relu, add]),
        offers.iter(),
        None,
    )
    .unwrap();
    assert_eq!(
        selected
            .iter()
            .map(|offer| offer.node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&[neg][..], &[mul][..]],
    );
    assert_eq!(selected[0].output_values, [b]);

    let tensor = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    let actual = execute(&plan, &graph, &weights(), &providers, &inputs, &limits).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
}

#[test]
fn exact_device_claims_reject_invalid_indivisible_cuts() {
    let graph = build_chain(&["Neg", "Relu", "Tanh"]);
    let topo = graph.topological_order().unwrap();
    let [first, middle, last] = topo.as_slice() else {
        panic!("expected three source nodes");
    };
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let host: &[&[NodeId]] = &[&[*middle]];
    let claims =
        crate::InferenceSession::exact_device_claims(&view, host, &[&[*first], &[*last]]).unwrap();
    assert_eq!(claims[0].node_ids, [*first]);
    assert_eq!(claims[1].node_ids, [*last]);

    let invalid: &[(&[&[NodeId]], &str)] = &[
        (&[], "at least one Device region"),
        (&[&[*first], &[]], "Device region #1 has no source nodes"),
        (
            &[&[*first], &[NodeId(u32::MAX)]],
            "Device region #1 names absent source node",
        ),
        (&[&[*first], &[*first]], "appears more than once"),
        (&[&[*first]], "does not cover source node"),
        (&[&[*first, *last]], "form a cycle"),
    ];
    for (device, reason) in invalid {
        let error = crate::InferenceSession::exact_device_claims(&view, host, device)
            .expect_err("an invalid exact cover must not reach Device offer discovery");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn selected_regions_must_cover_each_source_node_once() {
    let graph = build_chain(&["Relu", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let first_output = graph.node(nodes[0]).output_values().next().unwrap();
    let first = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(0),
        device: DeviceId::cpu(),
        nodes: vec![nodes[0]],
        inputs: graph.inputs().to_vec(),
        outputs: vec![first_output],
    };
    let second = Partition {
        nodes: vec![nodes[1]],
        inputs: vec![first_output],
        outputs: graph.outputs().to_vec(),
        ..first.clone()
    };

    let plan = plan_selected_regions(graph.clone(), false, vec![first.clone(), second]).unwrap();
    assert_eq!(plan.partitions.len(), 2, "do not re-group selected regions");
    let incomplete = plan_selected_regions(graph.clone(), false, vec![first.clone()]).unwrap_err();
    assert!(incomplete.to_string().contains("no selected region covers"));
    let conflicting = Partition {
        ep: EpId(1),
        ..first.clone()
    };
    let overlap = plan_selected_regions(graph, false, vec![first, conflicting]).unwrap_err();
    assert!(overlap.to_string().contains("more than once"));
}

#[test]
fn selected_regions_cannot_hide_cross_provider_edges() {
    let graph = build_chain(&["Relu", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let boundary = graph.node(nodes[0]).output_values().next().unwrap();
    let producer = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(0),
        device: DeviceId::cpu(),
        nodes: vec![nodes[0]],
        inputs: graph.inputs().to_vec(),
        outputs: vec![boundary],
    };
    let consumer = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(1),
        device: DeviceId::new(DeviceType::Mlx, 0),
        nodes: vec![nodes[1]],
        inputs: vec![boundary],
        outputs: graph.outputs().to_vec(),
    };

    let valid = plan_selected_regions(
        graph.clone(),
        false,
        vec![consumer.clone(), producer.clone()],
    )
    .unwrap();
    assert_eq!(valid.transfers.len(), 1);
    assert_eq!(valid.transfers[0].value, boundary);
    let omitted_input = Partition {
        inputs: vec![],
        ..consumer.clone()
    };
    let error = plan_selected_regions(graph.clone(), false, vec![producer.clone(), omitted_input])
        .unwrap_err();
    assert!(error.to_string().contains("missing from the input ports"));
    let extra_input = Partition {
        inputs: vec![boundary, graph.inputs()[0]],
        ..consumer.clone()
    };
    let error = plan_selected_regions(graph.clone(), false, vec![producer.clone(), extra_input])
        .unwrap_err();
    assert!(error.to_string().contains("not read by this region"));
    let omitted_graph_output = Partition {
        outputs: vec![],
        ..consumer.clone()
    };
    let error = plan_selected_regions(
        graph.clone(),
        false,
        vec![producer.clone(), omitted_graph_output],
    )
    .unwrap_err();
    assert!(error.to_string().contains("region #1 on EpId(1)"));
    assert!(error.to_string().contains("missing from the output ports"));
    let omitted_output = Partition {
        outputs: vec![],
        ..producer
    };
    let error = plan_selected_regions(graph, false, vec![omitted_output, consumer]).unwrap_err();
    assert!(error.to_string().contains("missing from the output ports"));
}

#[test]
fn pure_cpu_single_partition() {
    // Accelerator supports nothing; every node lands on the CPU EP as one
    // partition, with no cross-device transfers.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn kept_function_declined_by_assignment_ep_is_inlined_and_runs() {
    let bytes = fused_add_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "FusedAddRelu";
    let (graph, store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic fused function");
    assert_eq!(
        op_count(&graph, "FusedAddRelu"),
        1,
        "load-time keep predicate should leave the fused function call in the graph"
    );
    let (reference_graph, reference_store) = nxrt_loader::load_model_bytes_with_weights(
        &bytes,
        ".",
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("unfiltered load inlines function body");
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("fused function should be legalized");

    assert_eq!(op_count(legalized, "FusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert!(
        plan.node_placement
            .iter()
            .any(|(&node, &ep)| legalized.node(node).op_type == "Relu" && ep == EpId(0)),
        "primitive body ops should be repartitioned after legalization"
    );

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &store,
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut reference_exec = crate::session_build::build(
        reference_graph,
        reference_store,
        cpu_slot(0).provider,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference_exec.run(&[("x", &x)]).unwrap();
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn attribute_parameterized_kept_function_binds_during_legalization() {
    let bytes = attributed_leaky_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "ParamLeakyRelu";
    let (graph, _store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic attributed function");
    assert_eq!(op_count(&graph, "ParamLeakyRelu"), 1);
    let function = graph
        .model_functions
        .get(&ModelFunctionKey::new(
            "custom.domain",
            "ParamLeakyRelu",
            "",
        ))
        .expect("model-local function catalog should retain metadata");
    assert_eq!(function.declaration.attribute, vec!["alpha".to_string()]);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default())
        .expect("formal attributes should bind during legalization");
    let legalized = plan.legalized_graph.as_ref().unwrap();
    let leaky = legalized
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "LeakyRelu")
        .map(|(_, node)| node)
        .expect("function body should be present");
    assert_eq!(
        leaky.attr("alpha").and_then(Attribute::as_float),
        Some(0.25)
    );
}

#[test]
fn nested_kept_functions_legalize_to_fixpoint() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("nested fused functions should be legalized");

    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&primitive_add_relu_graph(), &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn mixed_session_owns_its_identity_and_borrows_no_region_for_bookkeeping() {
    use nxrt_ep_api::executor_artifacts::ExecutorInstanceId;

    let graph = build_chain(&["Relu", "Abs"]);
    let weights = weights();
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let owner = cpu_slot(2).provider;
    let limits = OnnxLoadLimits::default();
    let build = || {
        SessionPlan::build(
            plan(&graph, &providers, &limits).unwrap(),
            &graph,
            &weights,
            &providers,
            &owner,
            None,
            &limits,
        )
        .unwrap()
    };
    let mut first = build();
    let second = build();
    let id = first.instance_id();
    assert_ne!(id, ExecutorInstanceId::UNSCOPED);
    assert_ne!(id, second.instance_id());
    assert_eq!(first.native_regions().count(), 2);
    for region in first.native_regions().chain(second.native_regions()) {
        assert_ne!(id, region.instance_id());
        assert_ne!(second.instance_id(), region.instance_id());
    }
    assert!(Arc::ptr_eq(first.weights(), &weights));
    assert!(std::ptr::addr_eq(first.memory_owner(), owner.as_ref()));
    let mut session = crate::InferenceSession::from_region_plan(second);
    assert!(!session.main_exec_workspace_lane_pinned());
    session.set_main_exec_pin_workspace_lane(true);
    assert!(session.main_exec_workspace_lane_pinned());
    assert!(
        session
            .exec
            .native_regions()
            .all(|r| r.workspace_lane_pinned())
    );
    assert!(first.native_regions().all(|r| !r.workspace_lane_pinned()));
    session.set_main_exec_pin_workspace_lane(false);
    assert!(
        session
            .exec
            .native_regions()
            .all(|r| !r.workspace_lane_pinned())
    );
    let owners = Arc::strong_count(&owner);
    let allocator = session.host_tensor_allocator().unwrap();
    assert_eq!(Arc::strong_count(&owner), owners + 1);
    drop(session);
    let payload = allocator.from_f32(&[1], &[7.]).unwrap();
    drop(allocator);
    assert_eq!(payload.to_vec_f32(), [7.]);
    assert!(first.require_persistent_mut("test").is_err());
    assert!(!first.reset_device_graph().unwrap());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        first.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 2., 0., 4.]
    );
    assert_eq!(first.instance_id(), id);
}

#[test]
fn mixed_plan_uses_one_legalized_graph_for_metadata_and_binding_diagnostics() {
    let graph = kept_fused_add_relu_graph(true);
    let mut plan = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accel_slot(0, vec!["Relu"]).provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let Some(execution) = plan.routing() else {
        panic!("Add should stay on Host while Relu runs on the other provider");
    };
    assert!(std::ptr::eq(plan.graph(), execution.graph()));
    assert!(plan.single().is_none());
    assert!(
        plan.native_regions()
            .any(|region| region.device_id().is_host_accessible())
    );
    assert!(
        plan.native_regions()
            .all(|region| region.graph().num_nodes() > 0)
    );
    assert_eq!(op_count(plan.graph(), "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(plan.graph(), "Relu"), 1);
    assert_eq!(plan.pin_fixed_capacity_kv_capture_symbols(), 0);

    let mut binding = plan
        .native_regions()
        .find(|region| region.device_id().is_host_accessible())
        .unwrap()
        .allocate_device_binding_fixed_strides(
            String::new(),
            "y".into(),
            DataType::Float32,
            vec![1, 1, 1, 1],
            vec![1, 1, 1, 1],
        )
        .unwrap();
    let unchanged = 1f32.to_le_bytes();
    binding.write_bytes(0, &unchanged).unwrap();
    let positions = 0_i64.to_le_bytes();
    let inputs = [
        (
            "past",
            crate::HostTensorRef::new(DataType::Float32, &[1, 1, 2, 1], &[0; 8]).unwrap(),
        ),
        (
            "positions",
            crate::HostTensorRef::new(DataType::Int64, &[1, 1], &positions).unwrap(),
        ),
    ];
    let error = plan
        .run_with_caller_sized_kv_tails(
            &inputs,
            std::slice::from_mut(&mut binding),
            &[("past", "y")],
            "positions",
            false,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("terminal output 'y' from 'past' has no caller-sized compact declaration"),
        "{error}"
    );
    assert_eq!(binding.read_bytes_range(0, 4).unwrap(), unchanged);
}

#[test]
fn overloaded_model_function_legalizes_by_exact_identity() {
    let mut graph = kept_fused_add_relu_graph(false);
    let mut selected = graph.model_functions.values().next().unwrap().clone();
    graph.model_functions.clear();

    let mut other = selected.clone();
    other.declaration.overload = "other".to_string();
    let other_nodes: Vec<_> = other.body.nodes().keys().collect();
    for node_id in other_nodes {
        let mut node = other.body.node_mut(node_id);
        if node.op_type == "Relu" {
            node.set_op_type("Abs".to_string());
        }
    }
    selected.declaration.overload = "selected".to_string();
    let graph_nodes: Vec<_> = graph.nodes().keys().collect();
    for node_id in graph_nodes {
        let mut node = graph.node_mut(node_id);
        if node.op_type == "FusedAddRelu" {
            node.set_overload("selected".to_string());
        }
    }
    graph.model_functions.insert(other.key(), other);
    graph.model_functions.insert(selected.key(), selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert_eq!(op_count(legalized, "Abs"), 0);
}

#[test]
fn claimed_function_stays_kept_when_assigned_provider_supports_it() {
    let graph = kept_fused_add_relu_graph(false);
    let providers = vec![claim_only_slot(0, vec!["FusedAddRelu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert!(
        plan.legalized_graph.is_none(),
        "single-provider-supported fused function should not be decomposed"
    );
    assert_eq!(plan.partitions.len(), 1);
    let fused_node = plan.partitions[0].nodes[0];
    assert_eq!(graph.node(fused_node).op_type, "FusedAddRelu");
    assert_eq!(plan.partitions[0].ep, EpId(0));
}

#[test]
fn fully_accelerator_single_partition() {
    // Accelerator supports every op; one partition on the Mlx device. Only the
    // graph input must be staged host->Mlx.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(0));
    assert_eq!(plan.partitions[0].device, DeviceId::new(DeviceType::Mlx, 0));
    // Graph-input staging belongs to the partition executor, not the
    // cross-provider transfer plan.
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn mixed_multiple_partition_boundaries() {
    // Relu(accel) -> Abs(cpu) -> Sqrt(accel) -> Neg(cpu): four partitions and
    // three device crossings, plus the host->accel input transfer.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 4, "each op is its own partition");
    let eps: Vec<_> = plan.partitions.iter().map(|p| p.ep).collect();
    assert_eq!(eps, vec![EpId(0), EpId(1), EpId(0), EpId(1)]);

    let x = Tensor::from_f32(&[4], &[1.0, 4.0, 9.0, 16.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&graph, &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);

    // --- Mutation probe 1: misplace execution order (drop the topological
    // guarantee). Running a consumer partition before its producer leaves a
    // boundary input unmaterialized, so execution must fail. ---------------
    let mut misordered = plan.clone();
    misordered.partitions.reverse();
    let broken = execute(
        &misordered,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken.is_err(),
        "reversing partition order must break execution (topological order is load-bearing)"
    );

    // --- Mutation probe 2: drop a boundary transfer by clearing a producer
    // partition's outputs, so the downstream partition never receives it. ---
    let mut dropped = plan.clone();
    dropped.partitions[0].outputs.clear();
    let broken2 = execute(
        &dropped,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken2.is_err(),
        "dropping a boundary transfer must break execution"
    );

    // --- Restore: the unmutated plan is byte-identical again. --------------
    let restored = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&restored, &reference);

    // --- Oracle self-check: a single flipped bit is detected. --------------
    let mut corrupted = reference.clone();
    let mut bytes = corrupted[0].as_bytes().to_vec();
    bytes[0] ^= 0x01;
    corrupted[0] = Tensor::from_raw(DataType::Float32, vec![4], &bytes).unwrap();
    assert_ne!(
        hetero[0].as_bytes(),
        corrupted[0].as_bytes(),
        "oracle must detect a one-bit difference"
    );
}

#[test]
fn fan_out_boundary_transfer_is_deduplicated() {
    // Relu(accel) produces `y`; `y` fans out to Abs(cpu) and Neg(cpu), which are
    // two separate CPU partitions on the same device. The Mlx->CPU transfer of
    // `y` must be materialized exactly once, not once per consumer.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(y)], vec![a]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![b]));
    graph.add_output(a);
    graph.add_output(b);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    // Three partitions: {Relu}@Mlx, {Abs}@cpu, {Neg}@cpu.
    assert_eq!(plan.partitions.len(), 3);
    let cpu_dev = DeviceId::cpu();
    let mlx = DeviceId::new(DeviceType::Mlx, 0);
    // Exactly one transfer of `y` onto the CPU device (fan-out dedup), plus one
    // host->Mlx transfer of `x`.
    let y_to_cpu: Vec<_> = plan
        .transfers
        .iter()
        .filter(|t| t.value == y && t.to == cpu_dev)
        .collect();
    assert_eq!(
        y_to_cpu.len(),
        1,
        "fan-out value must be transferred to CPU exactly once"
    );
    assert_eq!(y_to_cpu[0].from, mlx);
    assert_eq!(plan.transfers.iter().filter(|t| t.value == x).count(), 0);

    let mut missing_transfer = plan.clone();
    missing_transfer.transfers.clear();
    let mut missing_owner = plan.clone();
    missing_owner
        .node_placement
        .remove(&graph.value(y).producer().unwrap());
    for (invalid, problem) in [
        (missing_transfer, "missing planned transfer"),
        (missing_owner, "has no selected provider"),
    ] {
        let error = SessionPlan::build(
            invalid,
            &graph,
            &weights(),
            &providers,
            &providers[0].provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .err()
        .expect("invalid boundary rejected at preparation");
        assert!(error.to_string().contains(problem), "{error}");
    }
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(
        executor.routing().unwrap().program.steps[1].release_after,
        [RegionRelease::Resident(y, EpId(0))]
    );
    assert_eq!(
        executor.routing().unwrap().program.steps[2].release_after,
        [RegionRelease::Resident(y, EpId(1))]
    );
    for data in [[-1., 2., -3., 4.], [7., -5., 3., 0.]] {
        let x_val = Tensor::from_f32(&[4], &data).unwrap();
        let out = executor.run(&[("x", &x_val)]).unwrap();
        assert_byte_identical(&out, &reference(&graph, &[("x", &x_val)]));
        assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
        for owner in [EpId(0), EpId(1)] {
            assert_eq!(executor.routing().unwrap().last_release_count(y, owner), 1);
        }
    }
}

#[test]
fn device_ports_forward_only_same_owner_outputs_in_the_submitted_prefix() {
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3]));
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2]));
    let ep = EpId(1);
    let mut produced = HashMap::new();
    let first = DevicePorts::plan(5, ep, &[x], &[a, b], &mut produced);
    let next = DevicePorts::plan(6, ep, &[b], &[c], &mut produced);
    let last = DevicePorts::plan(7, ep, &[a, c], &[], &mut produced);
    let other = DevicePorts::plan(8, EpId(2), &[a], &[], &mut produced);
    assert_eq!(first.forwarded(0, 5), None);
    assert_eq!(next.forwarded(0, 5), Some((0, 1)));
    assert_eq!(last.forwarded(0, 5), Some((0, 0)));
    assert_eq!(last.forwarded(1, 5), Some((1, 0)));
    // A shorter submission must bind earlier results as residents.
    assert_eq!(last.forwarded(0, 6), None);
    assert_eq!(last.forwarded(1, 6), Some((0, 0)));
    assert_eq!(last.forwarded(1, 7), None);
    assert_eq!(other.forwarded(0, 5), None);
}

#[test]
fn ordered_dispatch_needs_resident_inputs_and_no_early_device_release() {
    let device = EpId(1);
    let mut input = RegionInput {
        name: "x".into(),
        owner: device,
        value: ValueId(0),
        source: InputSource::Resident,
    };
    let check = |input: &RegionInput, releases: &[RegionRelease]| {
        can_share_fence(device, releases, std::slice::from_ref(input), |_| false)
    };
    assert!(check(&input, &[]));
    assert!(check(
        &input,
        &[RegionRelease::Resident(ValueId(1), EpId(0))]
    ));
    assert!(!check(&input, &[RegionRelease::Upload(ValueId(1), device)]));
    let private = RegionRelease::Upload(ValueId(1), device);
    let next = std::slice::from_ref(&input);
    assert!(can_share_fence(device, &[private], next, |key| key == private.key()));
    assert!(!can_share_fence(
        device,
        &[private, RegionRelease::Resident(ValueId(2), device)],
        next,
        |key| key == private.key()
    ));
    input.source = InputSource::External;
    assert!(!check(&input, &[]));
    input.source = InputSource::Resident;
    input.owner = EpId(0);
    assert!(!check(&input, &[]));
}

#[test]
fn mixed_inputs_fail_before_first_dispatch_and_remain_replaceable() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let late = graph.create_named_value("late", DataType::Float32, static_shape([4]));
    graph.add_input(late);
    graph.add_output(late);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let other = Tensor::from_f32(&[4], &[8., 7., 6., 5.]).unwrap();
    let short = Tensor::from_f32(&[1], &[0.]).unwrap();
    let integer = Tensor::from_i64(&[4], &[0; 4]).unwrap();
    let initial: Vec<_> = executor
        .native_regions()
        .map(|e| e.cache_stats().misses)
        .collect();
    for (feeds, reason) in [
        (vec![("x", &x)], "missing required"),
        (vec![("x", &x), ("late", &short)], "shape mismatch"),
        (vec![("x", &x), ("late", &integer)], "dtype mismatch"),
        (
            vec![("x", &x), ("late", &other), ("x", &other)],
            "more than once",
        ),
        (vec![("x", &x), ("late", &other), ("typo", &other)], "typo"),
    ] {
        let error = executor.run(&feeds).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
        let views = feeds
            .iter()
            .map(|&(name, tensor)| (name, tensor.borrow_host().unwrap()))
            .collect::<Vec<_>>();
        let error = executor.run_host_inputs(&views).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
        let error = executor
            .run_scoped_host_inputs(&views)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
        assert!(
            executor
                .native_regions()
                .map(|e| e.cache_stats().misses)
                .eq(initial.iter().copied())
        );
    }
    for feeds in [[("x", &x), ("late", &other)], [("late", &x), ("x", &other)]] {
        let expected = reference(&graph, &feeds);
        let returned = {
            let mut padded = feeds[1].1.as_bytes().to_vec();
            padded.extend_from_slice(&[0xab; 16]);
            let view = crate::HostTensorRef::new(DataType::Float32, &[4], &padded).unwrap();
            let views = [
                (feeds[0].0, feeds[0].1.borrow_host().unwrap()),
                (feeds[1].0, view),
            ];
            assert_byte_identical(&executor.run_host_inputs(&views).unwrap(), &expected);
            let outputs = executor.run_scoped_host_inputs(&views).unwrap();
            padded.fill(0);
            outputs
        };
        assert_byte_identical(&returned, &expected);
        assert_byte_identical(&executor.run(&feeds).unwrap(), &expected);
    }
}

#[test]
fn completed_host_output_moves_its_exact_buffer_and_retires_once() {
    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    let owner = Arc::new(provider);
    let mut value = ResidentValue::allocate(DataType::Float32, vec![1], owner.clone()).unwrap();
    owner
        .copy_from_host(&3.5f32.to_le_bytes(), value.buffer_mut())
        .unwrap();
    let ptr = value.buffer().as_ptr();
    // SAFETY: the synchronous copy initialized the only element, with no other bindings.
    let output = unsafe { value.publish() }.unwrap();
    assert_eq!(output.device_ptr(), ptr);
    assert_eq!(output.to_vec_f32(), [3.5]);
    assert_eq!(owner.frees.load(Ordering::Relaxed), 0);
    drop(output);
    assert_eq!(owner.frees.load(Ordering::Relaxed), 1);
}

#[test]
fn borrowed_host_output_is_copied_before_publication() {
    let mut bytes = 9.5f32.to_le_bytes();
    let owner = cpu_slot(0).provider;
    // SAFETY: the initialized bytes outlive the borrowed handle and remain read-only.
    let borrowed = unsafe {
        DeviceBuffer::from_borrowed_parts(
            bytes.as_mut_ptr().cast(),
            owner.device_id(),
            bytes.len(),
            1,
        )
    };
    let value = ResidentValue {
        owner,
        buffer: Some(borrowed),
        shared: None,
        dtype: DataType::Float32,
        shape: vec![1],
    };
    // SAFETY: no producers or consumers remain in flight.
    let output = unsafe { value.publish() }.unwrap();
    assert_ne!(output.device_ptr(), bytes.as_ptr().cast());
    bytes.fill(0);
    assert_eq!(output.to_vec_f32(), [9.5]);
}

#[test]
fn repeated_string_results_match_across_whole_and_mixed_plans() {
    let mut graph = string_then_numeric_graph();
    let [number, text] = [graph.outputs()[0], graph.outputs()[1]];
    graph.set_outputs(vec![text, number, text, number, text]);
    let mut whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let providers = [accel_slot(0, vec!["Neg"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let mut mixed = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();

    for (value, word) in [(3., "a"), (-2., "b")] {
        let x = Tensor::from_f32(&[4], &[value; 4]).unwrap();
        let strings = Tensor::from_strings(vec![4], vec![word.to_owned(); 4]).unwrap();
        let feeds = [("x", &x), ("text", &strings)];
        for outputs in [
            whole.run_outputs(&feeds).unwrap(),
            mixed.run_outputs(&feeds).unwrap(),
            mixed.run_outputs_with_maps(&feeds, &[]).unwrap(),
        ] {
            assert_eq!(outputs[3].as_tensor().unwrap().to_vec_f32(), [-value; 4]);
            assert_eq!(
                outputs[4].as_tensor().unwrap().as_strings().unwrap(),
                vec![word.repeat(2); 4]
            );
        }
        for mut result in [whole.run(&feeds).unwrap(), mixed.run(&feeds).unwrap()] {
            assert_eq!(result.len(), 5);
            for slot in [0, 2, 4] {
                assert_eq!(result[slot].as_strings().unwrap(), vec![word.repeat(2); 4]);
            }
            assert_eq!(result[1].to_vec_f32(), [-value; 4]);
            result[1].unique_host_bytes_mut().unwrap().fill(0);
            assert_eq!(result[3].to_vec_f32(), [-value; 4]);
        }
    }
}

fn state_graph() -> (Graph, ValueId, ValueId) {
    let mut graph = build_chain(&["Relu"]);
    let activated = graph.outputs()[0];
    let past = graph.create_named_value("past", DataType::Float32, static_shape([4]));
    let present = graph.create_named_value("present", DataType::Float32, static_shape([4]));
    graph.add_input(past);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(activated), Some(past)],
        vec![present],
    ));
    (graph, present, activated)
}

fn persistent_state_sessions() -> [crate::InferenceSession; 2] {
    let (mut graph, present, activated) = state_graph();
    graph.set_outputs(vec![present, activated, present]);
    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    // The fixture delegates allocation to CPU. Match that device for
    // persistent bindings, while retaining two independent allocators.
    let mut first = AcceleratorEp::new(vec!["Relu"]);
    first.device = DeviceId::cpu();
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(first),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let regions = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let mixed = crate::InferenceSession::from_region_plan(regions);
    assert!(mixed.heterogeneous_plan().is_some());
    [whole, mixed]
}

#[test]
fn persistent_region_state_keeps_original_names_addresses_and_output_order() {
    for mut session in persistent_state_sessions() {
        let state = session
            .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
            .unwrap();
        let feed = session
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap();
        let past = session
            .allocate_device_binding("past", None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap();
        let mut bindings = [state, past, feed];
        let addresses = bindings.each_ref().map(|binding| binding.device_ptr());
        let tensor = |values: [f32; 4]| Tensor::from_f32(&[4], &values).unwrap();
        bindings[1]
            .write_bytes(0, tensor([7.; 4]).as_bytes())
            .unwrap();
        bindings[2]
            .write_bytes(0, tensor([1., -2., 3., 4.]).as_bytes())
            .unwrap();
        let before = bindings.each_ref().map(|binding| binding.transfer_stats());
        let outputs = session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [1., 0., 3., 4.]);
        assert_eq!(
            bindings.each_ref().map(|binding| binding.transfer_stats()),
            before
        );
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([8., 7., 10., 11.]).as_bytes()
        );
        let x = tensor([2.; 4]);
        session
            .run_host_inputs_with_device_bindings(
                &[("x", x.borrow_host().unwrap())],
                &mut bindings[..2],
            )
            .unwrap();
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([9.; 4]).as_bytes()
        );
        bindings[2]
            .write_bytes(0, tensor([3.; 4]).as_bytes())
            .unwrap();
        let outputs = session
            .execution_lane()
            .run_with_device_bindings(RegionInputs::Tensors(&[]), &mut bindings)
            .unwrap();
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [3.; 4]);
        assert_eq!(
            bindings[0].read_bytes().unwrap(),
            tensor([10.; 4]).as_bytes()
        );
        assert_eq!(bindings[1].input_name(), "past");
        assert_eq!(bindings[0].output_name(), Some("present"));
        assert_eq!(bindings[2].input_name(), "x");
        assert_eq!(
            bindings.each_ref().map(|binding| binding.device_ptr()),
            addresses
        );
    }
}

#[test]
fn persistent_region_reservation_and_dispatch_reclaim_ports_after_failure() {
    let [whole, mut mixed] = persistent_state_sessions();
    let allocate = |session: &crate::InferenceSession, name: &str| {
        session
            .allocate_device_binding(name, None::<String>, DataType::Float32, vec![4], vec![4])
            .unwrap()
    };
    let mut bindings = [
        mixed
            .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
            .unwrap(),
        allocate(&mixed, "past"),
        allocate(&mixed, "x"),
    ];
    let tensor = |n| Tensor::from_f32(&[4], &[n; 4]).unwrap();
    bindings[0].write_bytes(0, tensor(77.).as_bytes()).unwrap();
    bindings[1].write_bytes(0, tensor(2.).as_bytes()).unwrap();
    bindings[2].write_bytes(0, tensor(3.).as_bytes()).unwrap();
    let capacity = |session: &crate::InferenceSession| {
        let scratch = &session.exec.routing().unwrap().scratch_bindings.bound;
        assert!(scratch.is_empty());
        scratch.capacity()
    };
    mixed
        .prepare_with_device_bindings(&[], &mut bindings)
        .unwrap()
        .require_complete()
        .unwrap();
    let warm = capacity(&mixed);
    assert!(warm >= bindings.len());
    for (mut bad, expected) in [
        (allocate(&mixed, "past"), "duplicate binding"),
        (allocate(&whole, "x"), "allocation domain"),
    ] {
        std::mem::swap(&mut bad, &mut bindings[2]);
        let error = mixed
            .prepare_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(capacity(&mixed), warm);
        let error = mixed
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(capacity(&mixed), warm);
        std::mem::swap(&mut bad, &mut bindings[2]);
    }
    let missing = mixed
        .prepare_with_device_bindings(&[], &mut bindings[..2])
        .unwrap_err();
    assert!(
        missing
            .to_string()
            .contains("missing required graph input 'x'"),
        "{missing}"
    );
    assert_eq!(bindings[0].read_bytes().unwrap(), tensor(77.).as_bytes());
    for step in 0..4 {
        bindings.rotate_left(1);
        mixed
            .prepare_with_device_bindings(&[], &mut bindings)
            .unwrap()
            .require_complete()
            .unwrap();
        let outputs = mixed.run_with_device_bindings(&[], &mut bindings).unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(capacity(&mixed), warm);
        let present = bindings
            .iter_mut()
            .find(|b| b.output_name() == Some("present"))
            .unwrap();
        assert_eq!(
            present.read_bytes().unwrap(),
            tensor(5.).as_bytes(),
            "step {step}"
        );
    }
    let outputs = mixed
        .run_with_device_bindings(&[("x", &tensor(4.)), ("past", &tensor(7.))], &mut [])
        .unwrap();
    assert_eq!(
        outputs[0].as_ref().unwrap().as_bytes(),
        tensor(11.).as_bytes()
    );
    assert_eq!(capacity(&mixed), warm);
}

#[test]
fn persistent_region_groups_release_callers_and_reuse_only_capacity() {
    use crate::{ExternalTensorBinding, RegionInputs};
    let [_, mut session] = persistent_state_sessions();
    let tensor = |n| Tensor::from_f32(&[4], &[n; 4]).unwrap();
    let mut x = session
        .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![4])
        .unwrap();
    x.write_bytes(0, tensor(2.).as_bytes()).unwrap();
    let mut y = session
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let parked =
        |s: &crate::InferenceSession| s.exec.routing().unwrap().scratch_bindings.parked_groups();
    let mut out = tensor(71.);
    for step in 0..2 {
        // Partial projection on an error must leave no borrowed ports.
        let mut bindings = [x, y];
        let err = session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("missing required graph input 'past'"),
            "{err}"
        );
        let groups = parked(&session);
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|g| g.0 > 0));
        [x, y] = bindings;

        let past = tensor(3.);
        let outputs = session
            .run_with_device_bindings(&[("past", &past)], std::slice::from_mut(&mut x))
            .unwrap();
        assert_eq!(
            outputs[0].as_ref().unwrap().as_bytes(),
            tensor(5.).as_bytes()
        );
        assert_eq!(parked(&session), groups);

        let input = tensor(6. + step as f32);
        let feeds = [("past", &past), ("x", &input)];
        // SAFETY: the terminal synchronous writer exclusively borrows out.
        let (outputs, stats) = unsafe {
            session.run_with_external_tensor_bindings(
                RegionInputs::Tensors(&feeds),
                &mut [ExternalTensorBinding::output_host("present", &mut out)],
            )
        }
        .unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(out.as_bytes(), tensor(9. + step as f32).as_bytes());
        assert_eq!(stats.len(), 1);
        let after = parked(&session);
        assert_eq!(after[0], groups[0]);
        assert_eq!(after[1].0, groups[1].0);
        assert!(after[1].1 > 0 && after[1].2 > 0);
        if step == 1 {
            assert_eq!(after, groups);
        }
        session
            .run_with_device_bindings(
                &[("x", &past), ("past", &past)],
                std::slice::from_mut(&mut y),
            )
            .unwrap();
        assert_eq!(y.read_bytes().unwrap(), tensor(6.).as_bytes());
        assert_eq!(out.as_bytes(), tensor(9. + step as f32).as_bytes());
        assert_eq!(parked(&session), after);
    }
}

#[test]
fn persistent_region_rejects_ambiguous_ports_and_foreign_allocators_before_writing() {
    let [whole, mut mixed] = persistent_state_sessions();
    let allocate = |session: &crate::InferenceSession, input, output| {
        session.allocate_device_binding(input, output, DataType::Float32, vec![4], vec![4])
    };
    assert!(
        allocate(&mixed, "x", Some("present"))
            .unwrap_err()
            .to_string()
            .contains("exclusively")
    );
    assert!(
        mixed
            .allocate_device_output_binding("t0", DataType::Float32, vec![4], vec![4])
            .is_err()
    );
    assert!(
        mixed
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![4], vec![3])
            .is_err()
    );
    assert!(
        mixed
            .prepare_host_alias("past", "present", "x", 0, 1)
            .is_err()
    );
    assert!(
        allocate(&mixed, "past", Some("present"))
            .unwrap_err()
            .to_string()
            .contains("prepare_host_alias")
    );
    let state = mixed
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let foreign = allocate(&whole, "x", None).unwrap();
    let mut bindings = [state, foreign];
    let sentinel = Tensor::from_f32(&[4], &[7.; 4]).unwrap();
    bindings[0].write_bytes(0, sentinel.as_bytes()).unwrap();
    let err = mixed
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap_err();
    assert!(err.to_string().contains("allocation domain"), "{err}");
    bindings[1] = mixed
        .allocate_device_output_binding("present", DataType::Float32, vec![4], vec![4])
        .unwrap();
    let err = mixed
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap_err();
    assert!(err.to_string().contains("duplicate binding"), "{err}");
    assert_eq!(bindings[0].read_bytes().unwrap(), sentinel.as_bytes());
}

#[test]
fn scoped_views_and_aliased_state_share_one_invocation() {
    let (mut graph, present, _) = state_graph();
    graph.set_outputs(vec![present]);

    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let first = Arc::new(AcceleratorEp::new(vec!["Relu"]));
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            first.clone(),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert!(mixed.heterogeneous_plan().is_some());
    for mut session in [whole, mixed] {
        let mut state = Tensor::from_f32(&[4], &[7.; 4]).unwrap();
        let original = state.as_bytes().as_ptr();
        let run = |session: &mut crate::InferenceSession,
                   inputs: RegionInputs<'_>,
                   state: &mut Tensor| {
            let alias = crate::ExternalTensorBinding::alias_host("past", "present", state);
            // SAFETY: state is exclusively borrowed. The synchronous Add reads
            // each past element before publishing the result in that slot.
            unsafe { session.run_with_external_tensor_bindings(inputs, &mut [alias]) }
        };
        let x = Tensor::from_f32(&[4], &[1., -2., 3., 4.]).unwrap();
        let view = x.borrow_host().unwrap();
        let error = run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", view), ("past", view)]),
            &mut state,
        )
        .unwrap_err();
        assert!(error.to_string().contains("past"), "{error}");
        assert_eq!(state.to_vec_f32(), [7.; 4]);
        let (outputs, stats) = run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", view)]),
            &mut state,
        )
        .unwrap();
        assert!(matches!(outputs.as_slice(), [None]));
        assert_eq!(stats, [crate::DeviceBindingTransferStats::default()]);
        assert_eq!(state.to_vec_f32(), [8., 7., 10., 11.]);
        assert_eq!(first.uploads.load(Ordering::Relaxed), 0);

        // The next call reuses the same state and changes both the input
        // address and alignment. An unaligned view requires an owned copy.
        let mut bytes = [0u8; 20];
        let offset = 1 + bytes.as_ptr().align_offset(4);
        bytes[offset..offset + 16].copy_from_slice(x.as_bytes());
        let unaligned =
            crate::HostTensorRef::new(DataType::Float32, &[4], &bytes[offset..]).unwrap();
        run(
            &mut session,
            RegionInputs::ScopedHost(&[("x", unaligned)]),
            &mut state,
        )
        .unwrap();
        assert_eq!(state.to_vec_f32(), [9., 7., 13., 15.]);
        if session.heterogeneous_plan().is_some() {
            assert_eq!(first.uploads.load(Ordering::Relaxed), 16);
        }
        let replacement = Tensor::from_f32(&[4], &[0., 5., -1., 1.]).unwrap();
        run(
            &mut session,
            RegionInputs::Host(&[("x", replacement.borrow_host().unwrap())]),
            &mut state,
        )
        .unwrap();
        assert_eq!(state.to_vec_f32(), [9., 12., 13., 16.]);
        assert_eq!(state.as_bytes().as_ptr(), original);
    }
}

#[test]
fn repeated_terminal_bindings_keep_original_positions_on_whole_and_mixed_plans() {
    let mut graph = build_chain(&["Relu", "Neg"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    // Exercise both inline and spilled result positions with one bound value.
    graph.set_outputs([y, x].repeat(12));
    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu"]).provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert!(mixed.heterogeneous_plan().is_some());
    for mut session in [whole, mixed] {
        let mut output = Tensor::from_f32(&[4], &[99.; 4]).unwrap();
        let mut lane = session.execution_lane();
        for value in [7., 4.] {
            let x = Tensor::from_f32(&[4], &[value; 4]).unwrap();
            let binding = crate::ExternalTensorBinding::output_host("t1", &mut output);
            // SAFETY: the synchronous Host writer owns this distinct terminal destination.
            let (results, stats) = unsafe {
                lane.run_with_external_tensor_bindings(
                    crate::RegionInputs::Tensors(&[("x", &x)]),
                    &mut [binding],
                )
            }
            .unwrap();
            assert_eq!(output.to_vec_f32(), [-value; 4]);
            assert_eq!(stats.len(), 1);
            assert_eq!(results.len(), 24);
            for pair in results.chunks_exact(2) {
                assert!(pair[0].is_none());
                assert_eq!(pair[1].as_ref().unwrap().to_vec_f32(), [value; 4]);
            }
        }
    }
}

#[test]
fn repeated_map_results_keep_typed_rows_after_a_later_run() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 5);
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 2]));
    let maps = graph.create_named_value("maps", DataType::Undefined, vec![]);
    graph.add_input(scores);
    graph.set_outputs(vec![maps, scores, maps]);
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes
        .insert("classlabels_int64s".into(), Attribute::Ints(vec![1, 0]));
    graph.insert_node(zip);
    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    let x = Tensor::from_f32(&[1, 2], &[5., 6.]).unwrap();
    let feeds = [("scores", &x)];
    let before = session.cache_stats();
    let error = session.run(&feeds).unwrap_err().to_string();
    assert!(
        error.contains("maps") && error.contains("run_outputs"),
        "{error}"
    );
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = session
        .try_capture_with_device_bindings(&feeds, &mut [])
        .unwrap()
    else {
        panic!("a map output must decline capture before recording");
    };
    assert!(report.to_string().contains("maps"), "{report}");
    let after = session.cache_stats();
    assert_eq!((before.hits, before.misses), (after.hits, after.misses));
    let mut run = |values: [f32; 2]| {
        let x = Tensor::from_f32(&[1, 2], &values).unwrap();
        session.run_outputs(&[("scores", &x)]).unwrap()
    };
    let first = run([1., 2.]);
    let second = run([3., 4.]);
    for (outputs, values) in [(first, [1., 2.]), (second, [3., 4.])] {
        assert_eq!(outputs[1].as_tensor().unwrap().to_vec_f32(), values);
        for slot in [0, 2] {
            let maps = outputs[slot].as_map_sequence().unwrap();
            assert_eq!(maps.values_at(0).unwrap(), [values[1], values[0]]);
        }
    }
}

#[test]
fn repeated_results_are_independent_and_keep_the_first_output_position() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    graph.set_outputs(vec![y, x, y, y, x]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(
        &*executor.routing().unwrap().program.outputs,
        &[
            OutputSlot::Resident(y, EpId(1)),
            OutputSlot::Forward(x),
            OutputSlot::Repeat(0),
            OutputSlot::Repeat(0),
            OutputSlot::Repeat(1)
        ]
    );
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let mut outputs = executor.run(&[("x", &input)]).unwrap();
    let next = Tensor::from_f32(&[4], &[5., 6., 7., 8.]).unwrap();
    let second = executor.run(&[("x", &next)]).unwrap();
    drop(executor);
    outputs[0].unique_host_bytes_mut().unwrap().fill(0);
    outputs[1].unique_host_bytes_mut().unwrap().fill(0);
    assert_eq!(outputs[2].to_vec_f32(), [0., 2., 0., 4.]);
    assert_eq!(outputs[3].to_vec_f32(), [0., 2., 0., 4.]);
    assert_eq!(outputs[4].to_vec_f32(), [-1., 2., -3., 4.]);
    assert_eq!(input.to_vec_f32(), [-1., 2., -3., 4.]);
    assert_eq!(second[0].to_vec_f32(), [5., 6., 7., 8.]);
}

#[test]
fn returned_boundary_survives_its_last_consumer_and_failed_invocations() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let y = graph
        .values()
        .iter()
        .find_map(|(id, value)| (value.name.as_deref() == Some("t0")).then_some(id))
        .unwrap();
    graph.add_output(y);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    // Only the original result is published. Its CPU copy can be
    // released as soon as the consuming region has completed.
    assert!(
        executor
            .routing()
            .unwrap()
            .program
            .outputs
            .contains(&OutputSlot::Resident(y, EpId(0)))
    );
    assert!(
        executor.routing().unwrap().program.steps[0]
            .release_after
            .is_empty()
    );
    assert_eq!(
        executor.routing().unwrap().program.steps[1].release_after,
        [RegionRelease::Resident(y, EpId(1))]
    );
    for data in [[-1., 2., -3., 4.], [7., -5., 3., 0.]] {
        let missing = executor.run(&[]).unwrap_err();
        assert!(
            missing.to_string().contains("missing required"),
            "{missing}"
        );
        let x = Tensor::from_f32(&[4], &data).unwrap();
        let feeds = [("x", &x)];
        assert_byte_identical(&executor.run(&feeds).unwrap(), &reference(&graph, &feeds));
        for owner in [EpId(0), EpId(1)] {
            assert_eq!(executor.routing().unwrap().last_release_count(y, owner), 1);
        }
    }
}

#[test]
fn topological_order_preserved() {
    // Every producing partition precedes its consumers in the plan order.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    let mut produced_by: std::collections::HashMap<ValueId, usize> = Default::default();
    for (i, part) in plan.partitions.iter().enumerate() {
        for &node in &part.nodes {
            for out in graph.node(node).output_values() {
                produced_by.insert(out, i);
            }
        }
    }
    for (j, part) in plan.partitions.iter().enumerate() {
        for &input in &part.inputs {
            if let Some(&i) = produced_by.get(&input) {
                assert!(i < j, "partition {j} consumes a value produced by {i}");
            }
        }
    }
}

#[test]
fn empty_graph_has_no_partitions() {
    // A graph with a single pass-through value (input == output) and no nodes:
    // no partitions, no transfers; execution returns the input unchanged.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let v = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    graph.add_input(v);
    graph.add_output(v);

    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[3], &[7.0, 8.0, 9.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_bytes(), x.as_bytes());
}

#[test]
fn initializer_only_outputs_use_canonical_bytes_including_zero_size() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let values = graph.create_named_value("values", DataType::Int64, static_shape([3]));
    graph.set_initializer(values, inline_i64(&[3], &[7, -2, 99]));
    graph.add_output(values);
    let empty = graph.create_named_value("empty", DataType::Float32, static_shape([0]));
    graph.set_initializer(empty, inline_f32(&[0], &[]));
    graph.add_output(empty);

    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let output = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0].dtype, DataType::Int64);
    assert_eq!(output[0].shape, [3]);
    assert_eq!(output[0].device(), DeviceId::cpu());
    assert_eq!(
        output[0].as_bytes(),
        [7i64, -2, 99]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(output[1].dtype, DataType::Float32);
    assert_eq!(output[1].shape, [0]);
    assert_eq!(output[1].device(), DeviceId::cpu());
    assert!(output[1].as_bytes().is_empty());
}

#[test]
fn initializer_consumed_by_partition_and_returned_as_output_is_not_a_transfer() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([4]));
    let bias_values = [1.0f32, -3.0, 10.0, -20.0];
    graph.set_initializer(bias, inline_f32(&[4], &bias_values));
    graph.add_output(bias);
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(sum)], vec![output]));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Add"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.transfers.len(),
        1,
        "the initializer is attached to its partition, not planned as a transfer"
    );
    let mut missing_bias = plan.partitions.clone();
    missing_bias[0].inputs.retain(|&id| id != bias);
    let error = plan_selected_regions(graph.clone(), false, missing_bias).unwrap_err();
    assert!(
        error
            .to_string()
            .contains(&format!("external value #{}", bias.0))
    );
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[4], &[2.0, 4.0, -5.0, 8.0]).unwrap();
    let outputs = executor.run(&[("x", &input)]).unwrap();

    let bias_bytes = bias_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(outputs[0].as_bytes(), bias_bytes);
    assert_eq!(outputs[0].device(), DeviceId::cpu());
    assert_eq!(outputs[1].to_vec_f32(), vec![3.0, 1.0, 5.0, 12.0]);
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
    assert_eq!(
        executor.routing().unwrap().last_release_count(sum, EpId(0)),
        1
    );
    assert_eq!(
        executor.routing().unwrap().last_release_count(sum, EpId(1)),
        1
    );
    assert_eq!(
        executor
            .routing()
            .unwrap()
            .last_release_count(bias, EpId(0)),
        0,
        "canonical initializer storage is owned by the child executor/WeightStore, not duplicated \
         as a heterogeneous resident"
    );
}

#[test]
fn unknown_producerless_output_fails_with_source_classification() {
    let mut graph = Graph::new();
    let orphan = graph.create_named_value("orphan", DataType::Float32, static_shape([1]));
    graph.add_output(orphan);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[],
        &OnnxLoadLimits::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("orphan"), "{error}");
    assert!(
        error.contains("neither a graph input nor an initializer"),
        "{error}"
    );
    assert!(error.contains("optional absent"), "{error}");
}

#[test]
fn node_unsupported_by_all_providers_fails_before_execution() {
    // No provider supports Sqrt (both slots only advertise Relu), so planning
    // must fail with an actionable error before any execution.
    let graph = build_chain(&["Relu", "Sqrt"]);
    let providers = vec![accel_slot(0, vec!["Relu"]), accel_slot(1, vec!["Relu"])];
    let err = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Sqrt"),
        "error should name the unsupported op: {msg}"
    );
    assert_eq!(
        msg.matches("accelerator does not support this op").count(),
        2,
        "the error must preserve both provider decline reasons: {msg}"
    );
    assert!(msg.contains("ai.onnx::Sqrt"), "{msg}");
    assert!(msg.contains("opset 17"), "{msg}");
}

#[test]
fn placement_is_deterministic_across_runs() {
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let a = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let b = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(a.node_placement, b.node_placement);
    assert_eq!(a.partitions, b.partitions);
    assert_eq!(a.transfers, b.transfers);
}

// ---------------------------------------------------------------------------
// Thread-3 Phase 3: default-path classification + fail-closed execution guard.
// ---------------------------------------------------------------------------

#[test]
fn classify_homogeneous_graph_is_single_provider() {
    // The accelerator claims every op, so the whole graph collapses onto ep#0
    // with no cross-device transfers: the caller keeps its single-EP path.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(0)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_whole_session_cpu_fallback_is_single_provider() {
    // The accelerator claims nothing, so every node lands on the CPU EP: this is
    // the existing whole-session fallback shape, and it must NOT be flagged as
    // heterogeneous (so the guard lets the byte-identical fallback proceed).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(1)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_mixed_graph_is_heterogeneous() {
    // Relu/Neg on the accelerator, Abs on CPU: a genuine per-op split.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::Heterogeneous(plan) => {
            assert!(!plan.transfers.is_empty(), "a split needs transfers");
            let eps: std::collections::HashSet<_> = plan.node_placement.values().copied().collect();
            assert_eq!(eps.len(), 2, "nodes must span both providers");
        }
        other => panic!("expected Heterogeneous, got {other:?}"),
    }
}

#[test]
fn ordered_session_prefers_first_whole_graph_provider() {
    use crate::{ExecutionProviderOrder, InferenceSession};

    let graph = build_chain(&["Relu", "Abs"]);
    let order = || {
        let mut whole = AcceleratorEp::new(vec!["Relu", "Abs"]);
        whole.device.index = 1;
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(Arc::new(whole))
            .then(cpu_slot(2).provider)
    };
    let ir_session = InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        order(),
        None,
    )
    .unwrap();
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let bytes_session = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .execution_providers(order())
        .build()
        .unwrap();
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    for mut session in [ir_session, bytes_session] {
        assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
        assert!(session.heterogeneous_placement_report().is_none());
        assert_eq!(
            session.run(&inputs).unwrap()[0].as_bytes(),
            expected[0].as_bytes()
        );
    }
}

#[test]
fn ordered_session_can_select_a_whole_provider_for_symbolic_shapes() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let n = graph.create_symbol(Some("n".into()));
    let values = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
    for id in values {
        graph
            .value_mut(id)
            .set_shape(vec![nxrt_ir::Dim::Symbolic(n)]);
    }
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
        .then(cpu_slot(1).provider);
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::cpu());
    assert!(session.heterogeneous_placement_report().is_none());
    let input = Tensor::from_f32(&[3], &[-1.0, 3.0, 2.0]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        &[0.0, 3.0, 2.0]
    );
}

#[test]
fn ordered_session_selects_a_host_provider_for_the_whole_string_graph() {
    let mut secondary = AcceleratorEp::new(vec!["Neg", "StringConcat"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        string_then_numeric_graph(),
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(2).provider),
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let text =
        Tensor::from_strings(vec![4], ["a", "b", "", "z"].map(String::from).to_vec()).unwrap();
    let output = session.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-1., -2., -3., -4.]);
    assert_eq!(output[1].as_strings().unwrap(), &["aa", "bb", "", "zz"]);
}

#[test]
fn ordered_executor_keeps_automatic_cuda_string_split_but_not_in_strict_mode() {
    let order = || {
        let mut cuda = AcceleratorEp::new(vec!["Neg"]);
        cuda.device = DeviceId::new(DeviceType::Cuda, 0);
        crate::ExecutionProviderOrder::new(Arc::new(cuda))
            .then(accel_slot(1, vec!["StringConcat"]).provider)
    };
    let graph = string_then_numeric_graph();
    let exec = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = exec.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject managed strings instead of probing host providers");
    assert!(matches!(
        error,
        crate::error::SessionError::HeterogeneousPlacementRequired { .. }
    ));
}

fn if_with_captured_inputs(cond_name: &str, then_branch: Graph, else_branch: Graph) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let cond = graph.create_named_value(cond_name, DataType::Bool, vec![]);
    let output = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_input(cond);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    for (attribute, mut branch) in [("then_branch", then_branch), ("else_branch", else_branch)] {
        branch.set_inputs(vec![]);
        branch.clear_opset_imports();
        graph.set_subgraph(node, attribute, branch);
    }
    graph
}

#[test]
fn ordered_session_probes_even_the_unselected_nested_branch() {
    let mut graph = if_with_captured_inputs(
        "outer",
        if_with_captured_inputs("inner", build_chain(&["Abs"]), build_chain(&["Neg"])),
        build_chain(&["Abs"]),
    );
    let inner = graph.create_named_value("inner", DataType::Bool, vec![]);
    graph.add_input(inner);
    let mut secondary = AcceleratorEp::new(vec!["Abs", "Neg"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Abs"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outer = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for (inner, expected) in [(1, [1., 2., 3., 4.]), (0, [1., -2., 3., -4.])] {
        let inner = Tensor::from_raw(DataType::Bool, vec![], &[inner]).unwrap();
        let output = session
            .run(&[("x", &x), ("outer", &outer), ("inner", &inner)])
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), expected);
    }
}

#[test]
fn ordered_executor_uses_explicit_fallback_for_an_unsplittable_sequence_graph() {
    let mut graph = build_chain(&["Neg"]);
    let value = graph.outputs()[0];
    let sequence = graph.create_value(DataType::Float32, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(value)],
        vec![sequence],
    ));
    let output = graph.create_named_value("len", DataType::Int64, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![output],
    ));
    graph.set_outputs(vec![output]);
    let order = || {
        crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
            .then(accel_slot(1, vec![]).provider)
    };
    let error = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an ineligible split must not introduce an implicit CPU provider");
    assert!(matches!(
        error,
        crate::error::SessionError::OrderedProviderDeclined { .. }
    ));
    let mut executor = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(executor.device_id(), DeviceId::cpu());
    assert!(executor.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].as_bytes(),
        &1_i64.to_ne_bytes()
    );
}

#[test]
fn ordered_session_uses_compiled_host_offers_after_whole_provider_declines() {
    check_ordered_host_offers(None, Default::default());
}

#[test]
fn ordered_session_keeps_host_region_cover_after_discrete_decline() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (fallback, fail_compile) in [
        (None, false),
        (None, true),
        (Some(cpu_slot(3).provider), false),
    ] {
        let mut device = AcceleratorEp::new(vec![]);
        device.device = DeviceId::new(DeviceType::Custom(42), 0);
        let host_providers: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let node = graph.node(id);
                let mut host = AcceleratorEp::new(vec![]);
                host.host_model_paths = Some(ModelPathLog::default());
                host.host_offers = Some(vec![SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: None,
                }]);
                host.return_host_artifact = !fail_compile || i == 0;
                Arc::new(host)
            })
            .collect();
        let order = host_providers.iter().fold(
            crate::ExecutionProviderOrder::new(Arc::new(device)),
            |order, host| order.then(host.clone()),
        );
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            fallback.clone(),
            None,
            &OnnxLoadLimits::default(),
        );
        if fail_compile {
            let error = built
                .err()
                .expect("an accepted Host Compile failure is terminal");
            assert!(
                error.to_string().contains("recorded model source path"),
                "{error}"
            );
            assert_eq!(
                host_providers[1].compiled_host_claims.lock().unwrap().len(),
                1
            );
            continue;
        }
        let mut session = built
            .expect("a declined discrete candidate must not hide a complete Host region cover");
        if let Some(fallback) = &fallback {
            assert!(Arc::ptr_eq(session.allocation_provider(), fallback));
            assert!(session.routing().is_none());
            for host in &host_providers {
                assert!(
                    host.host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .is_empty()
                );
            }
        } else {
            let routes = session.routing().expect("retain the declared Host regions");
            let [first, second] = routes.program.plan.partitions.as_slice() else {
                panic!("expected exactly two Host regions");
            };
            for (i, region) in [first, second].into_iter().enumerate() {
                assert_eq!(region.ep, EpId(i as u32 + 1));
                assert_eq!(region.nodes, [nodes[i]]);
                assert!(matches!(
                    region.execution,
                    PartitionExecution::CompiledHost(_)
                ));
                assert_eq!(
                    host_providers[i].compiled_host_claims.lock().unwrap().len(),
                    1
                );
            }
        }
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_cover_prefers_a_valid_whole_offer_over_its_fragments() {
    let mut graph = build_chain(&["Neg", "Relu", "Tanh"]);
    let nodes = graph.topological_order().unwrap();
    let intermediate = graph.node(nodes[0]).output_values().next().unwrap();
    let rows = graph.intern_symbol("private_rows");
    graph.value_mut(intermediate).set_shape(vec![rows.into()]);
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    let [head, tail] = [offer(&nodes[..2]), offer(&nodes[2..])];
    let provider = |slot, offers| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        ProviderPlacement {
            ep: EpId(slot),
            provider: Arc::new(provider),
        }
    };
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    for (symbolic_port, earlier_region) in [(false, false), (true, false), (false, true)] {
        let mut whole = offer(&nodes);
        if symbolic_port {
            whole.output_values.push(intermediate);
        }
        let mut providers = Vec::new();
        if earlier_region {
            providers.push(provider(0, vec![head.clone()]));
        }
        let offers = if symbolic_port {
            vec![whole, head.clone(), tail.clone()]
        } else {
            vec![head.clone(), tail.clone(), whole]
        };
        providers.push(provider(1, offers));
        let plan = plan_ordered_host_cover(
            &Arc::new(graph.clone()),
            &mut providers,
            &weights,
            &limits,
            None,
            Default::default(),
            None,
        )
        .unwrap()
        .expect("complete Host cover");
        let selected: Vec<_> = plan
            .partitions
            .iter()
            .map(|region| (region.ep, region.nodes.as_slice()))
            .collect();
        let expected = if symbolic_port || earlier_region {
            vec![
                (EpId(u32::from(!earlier_region)), &nodes[..2]),
                (EpId(1), &nodes[2..]),
            ]
        } else {
            vec![(EpId(1), nodes.as_slice())]
        };
        assert_eq!(
            selected, expected,
            "symbolic_port={symbolic_port}, earlier_region={earlier_region}"
        );
    }
}

#[test]
fn priority_host_covers_skip_unusable_overlapping_offers() {
    #[derive(Debug)]
    enum Cut {
        SymbolicPort,
        OverflowingPort,
        RepeatedSymbol,
        Unification,
        Derivation,
    }

    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for cut in [
        Cut::SymbolicPort,
        Cut::OverflowingPort,
        Cut::RepeatedSymbol,
        Cut::Unification,
        Cut::Derivation,
    ] {
        let mut graph = build_chain(&["Neg", "Relu", "Tanh", "Abs", "Relu"]);
        let nodes = graph.topological_order().unwrap();
        let rows = graph.intern_symbol("private_rows");
        let value = graph.node(nodes[0]).output_values().next().unwrap();
        graph.value_mut(value).set_shape(match cut {
            Cut::OverflowingPort => static_shape([usize::MAX / size_of::<f32>() + 1]),
            _ => vec![rows.into()],
        });
        let splits_relation = !matches!(cut, Cut::SymbolicPort | Cut::OverflowingPort);
        if splits_relation {
            let other = if matches!(cut, Cut::RepeatedSymbol) {
                rows
            } else {
                graph.intern_symbol("related_rows")
            };
            let value = graph.node(nodes[2]).output_values().next().unwrap();
            graph.value_mut(value).set_shape(vec![other.into()]);
            match cut {
                Cut::Unification => graph.symbol_unifications.push((rows, other)),
                Cut::Derivation => graph.symbol_derivations.push((rows, other)),
                _ => {}
            }
        }
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let offer = |members: &[NodeId]| {
            let indices: Vec<_> = members
                .iter()
                .map(|&id| view.node_index(id).unwrap())
                .collect();
            SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
        };
        let head_len = if splits_relation { 4 } else { 2 };
        let bad = offer(&nodes[..if splits_relation { 2 } else { 1 }]);
        let head = offer(&nodes[..head_len]);
        let tail = nodes[head_len..]
            .iter()
            .map(|id| offer(std::slice::from_ref(id)))
            .collect();
        let provider = |slot, offers| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            ProviderPlacement {
                ep: EpId(slot),
                provider: Arc::new(provider),
            }
        };
        let providers = [provider(0, vec![bad.clone(), head]), provider(1, tail)];
        let graph = Arc::new(graph);
        for ordered in [true, false] {
            let mut providers = providers.clone();
            let plan = if ordered {
                plan_ordered_host_cover(
                    &graph,
                    &mut providers,
                    &weights,
                    &limits,
                    None,
                    Default::default(),
                    None,
                )
            } else {
                plan_automatic_host_split(
                    &graph,
                    &mut providers,
                    &weights,
                    &limits,
                    None,
                    Default::default(),
                    None,
                )
                .map(AutomaticHostCover::into_split)
            }
            .unwrap_or_else(|error| panic!("ordered={ordered}, cut={cut:?}: {error}"))
            .expect("complete compiled Host cover");
            assert!(plan.is_compiled_host_cover());
            assert_eq!(plan.partitions[0].nodes, nodes[..head_len]);
            assert!(
                nodes[head_len..]
                    .iter()
                    .all(|id| plan.node_placement[id] == EpId(1))
            );
        }
        let mut providers = [provider(0, vec![bad]), providers[1].clone()];
        let prepare = || panic!("a rejected {cut:?} offer cannot request fallback preparation");
        assert!(matches!(
            plan_automatic_host_split(
                &graph,
                &mut providers,
                &weights,
                &limits,
                None,
                Default::default(),
                Some(&prepare),
            )
            .unwrap(),
            AutomaticHostCover::NoRetainedRegion
        ));
    }
}

#[test]
fn priority_host_cover_recovers_from_an_incomplete_greedy_prefix() {
    let graph = Arc::new(build_chain(&["Neg", "Relu", "Tanh", "Abs"]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let order = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    for (ordered, alternate, exclusive, independent_tail) in [
        (true, Some(0), false, true),
        (false, Some(0), false, true),
        (true, Some(1), false, true),
        (false, Some(1), false, true),
        (true, Some(2), false, true),
        (true, None, false, true),
        (true, Some(0), true, true),
        (false, Some(0), true, true),
        (true, Some(0), false, false),
    ] {
        let mut primary = AcceleratorEp::new(vec![]);
        let primary_queries = ModelPathLog::default();
        primary.host_model_paths = Some(primary_queries.clone());
        let mut first = vec![offer(&order[..2])];
        if let Some(alternate) = alternate {
            first.push(offer(&order[alternate..=alternate]));
        }
        primary.host_offers = Some(first);

        let mut terminal = AcceleratorEp::new(vec![]);
        terminal.device = DeviceId::cpu();
        let terminal_queries = ModelPathLog::default();
        terminal.host_model_paths = Some(terminal_queries.clone());
        // The residual Abs is valid only for the retained query. Recovery
        // must not use it to complete a different set of source cuts.
        terminal.host_retained_offers = Some(if alternate == Some(2) {
            Vec::new()
        } else {
            vec![offer(&order[3..])]
        });
        terminal.host_offers = Some(if independent_tail {
            vec![offer(&order[1..]), offer(&order), offer(&order[..1])]
        } else {
            vec![offer(&order[1..3]), offer(&order[..1])]
        });
        terminal.exclusive_host = exclusive;
        let terminal = Arc::new(terminal);
        let calls = std::cell::Cell::new(0);
        let prepare = || -> Result<Option<Arc<dyn ExecutionProvider>>> {
            calls.set(calls.get() + 1);
            Ok(Some(terminal.clone()))
        };
        let mut providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: Arc::new(primary),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: terminal.clone(),
            },
        ];
        let result = if ordered {
            plan_ordered_host_cover(
                &graph,
                &mut providers,
                &weights,
                &limits,
                None,
                Default::default(),
                Some(&prepare),
            )
        } else {
            plan_automatic_host_split(
                &graph,
                &mut providers,
                &weights,
                &limits,
                None,
                Default::default(),
                Some(&prepare),
            )
            .map(AutomaticHostCover::into_split)
        };
        if alternate == Some(0) && !exclusive && independent_tail {
            let plan = result
                .unwrap()
                .expect("the issued offers form a mixed cover");
            let [head, tail] = plan.partitions.as_slice() else {
                panic!("recovery must preserve the earliest provider's contribution");
            };
            assert_eq!(head.ep, EpId(0));
            assert_eq!(head.nodes, order[..1]);
            assert_eq!(tail.ep, EpId(1));
            assert_eq!(tail.nodes, order[1..]);
            assert!(plan.is_compiled_host_cover());
            assert!(Arc::ptr_eq(plan.legalized_graph.as_ref().unwrap(), &graph));
        } else {
            assert!(matches!(result, Err(SessionError::UnsupportedOp { .. })));
        }
        assert_eq!(calls.get(), 1);
        assert_eq!(primary_queries.lock().unwrap().len(), 1);
        assert_eq!(
            terminal_queries.lock().unwrap().len(),
            1 + usize::from(matches!(alternate, Some(0 | 1)) && !exclusive),
        );
        assert!(terminal.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn priority_host_recovery_tries_the_gap_before_optional_cuts() {
    let graph = Arc::new(build_chain(&["Relu"; 19]));
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    let mut primary = AcceleratorEp::new(vec![]);
    primary.host_model_paths = Some(ModelPathLog::default());
    let mut offers = vec![offer(&nodes[..2]), offer(&nodes[..1])];
    for pair in nodes[2..nodes.len() - 1].chunks_exact(2) {
        offers.extend([offer(pair), offer(&pair[..1]), offer(&pair[1..])]);
    }
    primary.host_offers = Some(offers);

    let mut terminal = AcceleratorEp::new(vec![]);
    terminal.host_model_paths = Some(ModelPathLog::default());
    terminal.host_retained_offers = Some(vec![]);
    terminal.host_offers = Some(vec![offer(&nodes[1..])]);
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(primary),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(terminal),
        },
    ];
    let plan = plan_ordered_host_cover(
        &graph,
        &mut providers,
        &weights(),
        &OnnxLoadLimits::default(),
        None,
        Default::default(),
        None,
    )
    .unwrap()
    .expect("recovery must try the only offer for the gap within the trial limit");
    let [head, tail] = plan.partitions.as_slice() else {
        panic!("the unique complete cover uses both providers");
    };
    assert_eq!(head.ep, EpId(0));
    assert_eq!(head.nodes, nodes[..1]);
    assert_eq!(tail.ep, EpId(1));
    assert_eq!(tail.nodes, nodes[1..]);
}

#[test]
fn later_whole_provider_wins_without_discovering_earlier_partial_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let id = graph.nodes().keys().next().unwrap();
    let mut provider = AcceleratorEp::new(vec![]);
    let queries = ModelPathLog::default();
    provider.host_model_paths = Some(queries.clone());
    provider.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![id, id],
        input_values: Vec::new(),
        output_values: Vec::new(),
        lowered_work: None,
    }]);
    let whole = cpu_slot(1).provider;
    let plan = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        crate::ExecutionProviderOrder::new(Arc::new(provider)).then(whole.clone()),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(plan.single().is_some());
    assert!(Arc::ptr_eq(plan.allocation_provider(), &whole));
    assert!(queries.lock().unwrap().is_empty());
}

#[test]
fn ordered_session_accepts_a_whole_host_offer_after_legacy_probes_decline() {
    let graph = build_chain(&["Neg"]);
    let (id, node) = graph.nodes().iter().next().unwrap();
    let offer = SourceRegionClaim {
        node_ids: vec![id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    };
    let limits = OnnxLoadLimits::default();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (hetero_enabled, fail_compile) in [(false, false), (true, false), (true, true)] {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(vec![offer.clone()]);
        provider.return_host_artifact = !fail_compile;
        let provider = Arc::new(provider);
        let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
            .then(provider.clone());
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            hetero_enabled,
            Some(cpu_slot(2).provider),
            None,
            &limits,
        );
        assert_eq!(
            provider.compiled_host_claims.lock().unwrap().as_slice(),
            std::slice::from_ref(&offer)
        );
        if fail_compile {
            let error = result
                .err()
                .expect("an accepted compile failure is terminal");
            assert!(error.to_string().contains("recorded model source path"));
            continue;
        }
        let mut plan = result.unwrap();
        let routes = plan
            .routing()
            .expect("retain the declared whole Host offer");
        let [region] = routes.program.plan.partitions.as_slice() else {
            panic!("expected exactly one compiled Host region");
        };
        assert_eq!(region.ep, EpId(1));
        assert!(matches!(
            region.execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert!(routes.program.plan.transfers.is_empty());
        assert_eq!(
            plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., -2., 3., -4.]
        );
    }

    let mut fallback = AcceleratorEp::new(vec!["Neg"]);
    fallback.device = DeviceId::cpu();
    fallback.host_model_paths = Some(ModelPathLog::default());
    fallback.host_offers = Some(vec![offer]);
    let fallback = Arc::new(fallback);
    let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(Arc::new(AcceleratorEp::new(vec![])));
    let mut plan = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order,
        false,
        true,
        Some(fallback.clone()),
        None,
        &limits,
    )
    .unwrap();
    assert!(
        plan.single().is_some(),
        "an appended-only offer must not win"
    );
    assert!(
        fallback
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty(),
        "the fallback cannot supply the first offer"
    );
    assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., -2., 3., -4.]
    );
}

#[test]
fn automatic_whole_host_offer_is_kept_for_a_clean_whole_provider_decline() {
    enum Attempt {
        CoverageDecline,
        PreparationDecline,
        OrdinarySuccess,
        KernelError(&'static str),
        OfferCompileError,
        RollbackError,
    }

    let graph = build_chain(&["Neg"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let (node_id, node) = graph.nodes().iter().next().unwrap();
    let offer = SourceRegionClaim {
        node_ids: vec![node_id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for hetero_enabled in [true, false] {
        for attempt in [
            Attempt::CoverageDecline,
            Attempt::PreparationDecline,
            Attempt::OrdinarySuccess,
            Attempt::KernelError("not initialized"),
            Attempt::KernelError("no handler"),
            Attempt::OfferCompileError,
            Attempt::RollbackError,
        ] {
            let forks = Arc::new(AtomicUsize::new(0));
            let mut fallback = AcceleratorEp::new(vec!["Neg"]);
            fallback.device = DeviceId::cpu();
            fallback.host_compiler_forks = Some(forks.clone());

            let mut provider = AcceleratorEp::new(
                if matches!(
                    attempt,
                    Attempt::OrdinarySuccess
                        | Attempt::PreparationDecline
                        | Attempt::KernelError(_)
                ) {
                    vec!["Neg"]
                } else {
                    vec![]
                },
            );
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_source_addresses = Some(Mutex::default());
            provider.host_offers = Some(vec![offer.clone()]);
            provider.return_host_artifact = !matches!(attempt, Attempt::OfferCompileError);
            provider.unavailable_kernel =
                matches!(attempt, Attempt::KernelError("not initialized"));
            provider.missing_leaf_handler = matches!(attempt, Attempt::KernelError("no handler"));
            provider.legacy_optimizer_decline = matches!(
                attempt,
                Attempt::PreparationDecline | Attempt::RollbackError
            )
            .then_some("provider cannot prepare the whole source");
            provider.host_rollback_failure = matches!(attempt, Attempt::RollbackError);
            provider.automatic_host_fallback = Some(Arc::new(fallback));
            let provider = Arc::new(provider);
            let result = crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider.clone()),
                false,
                hetero_enabled,
                None,
                None,
                &limits,
            );
            assert_eq!(forks.load(Ordering::Relaxed), 0);
            let use_offer = matches!(
                attempt,
                Attempt::CoverageDecline | Attempt::PreparationDecline | Attempt::OfferCompileError
            );
            assert_eq!(
                provider
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                1 + usize::from(use_offer),
            );
            assert_eq!(
                provider.compiled_host_claims.lock().unwrap().len(),
                usize::from(use_offer),
            );
            if matches!(attempt, Attempt::RollbackError) {
                let Err(SessionError::ExecutionProviderArtifactRollbackFailed { build, rollback }) =
                    result
                else {
                    panic!("a failed rollback must not authorize the reserved Host offer");
                };
                assert!(matches!(
                    *build,
                    SessionError::Optimize(
                        nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                    )
                ));
                assert!(
                    rollback
                        .to_string()
                        .contains("injected whole Host rollback failure")
                );
                continue;
            }
            let expected_error = match attempt {
                Attempt::KernelError(reason) => Some(reason),
                Attempt::OfferCompileError => Some("recorded model source path"),
                _ => None,
            };
            if let Some(reason) = expected_error {
                let error = result
                    .err()
                    .expect("a failed accepted compilation is terminal");
                assert!(error.to_string().contains(reason), "{error}");
                continue;
            }
            let mut plan = result.unwrap();
            let owner: Arc<dyn ExecutionProvider> = provider.clone();
            assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
            if !use_offer {
                assert!(
                    plan.single().is_some(),
                    "keep the ordinary whole-provider executor"
                );
            } else {
                let routes = plan.routing().expect("reuse the complete Host offer");
                let source = routes.program.plan.legalized_graph.as_ref().unwrap();
                let address = std::ptr::from_ref(source.as_ref()).addr();
                assert_eq!(
                    *provider
                        .host_source_addresses
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap(),
                    [address, address],
                );
                assert_eq!(routes.program.plan.partitions.len(), 1);
                assert_eq!(routes.program.plan.partitions[0].ep, EpId(0));
                assert!(routes.program.plan.transfers.is_empty());
            }
            assert_eq!(
                plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [1., -2., 3., -4.]
            );
        }
    }
}

#[test]
fn session_keeps_a_complete_multi_region_host_cover_on_one_provider() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, ledger).unwrap())
        .unwrap();
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.add_output(graph.inputs()[0]);
    let offers: Vec<_> = graph
        .nodes()
        .iter()
        .map(|(id, node)| SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: None,
        })
        .collect();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for ordered in [false, true] {
        let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
        fallback.device = DeviceId::cpu();
        let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
        // This provider can compile the two source offers, but does not
        // accept them as a whole graph or as standalone leaf kernels.
        let mut provider = AcceleratorEp::new(vec![]);
        provider.inner = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_source_addresses = Some(Mutex::default());
        provider.host_offers = Some(offers.clone());
        provider.return_host_artifact = true;
        provider.automatic_host_fallback = Some(fallback.clone());
        let provider = Arc::new(provider);
        let order = if ordered {
            let mut declined = AcceleratorEp::new(vec![]);
            declined.device = DeviceId::new(DeviceType::Mlx, 1);
            crate::ExecutionProviderOrder::new(Arc::new(declined)).then(provider.clone())
        } else {
            crate::ExecutionProviderOrder::new(provider.clone())
        };
        let build = |hetero_enabled| {
            crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                order.clone(),
                false,
                hetero_enabled,
                Some(fallback.clone()),
                None,
                &limits,
            )
        };
        let owner: Arc<dyn ExecutionProvider> = provider.clone();
        if ordered {
            let whole = cpu_slot(1).provider;
            let plan = crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider.clone()).then(whole.clone()),
                false,
                false,
                None,
                None,
                &limits,
            )
            .unwrap();
            assert!(plan.single().is_some());
            assert!(Arc::ptr_eq(plan.allocation_provider(), &whole));
            assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
        }
        for hetero_enabled in [false, true] {
            let source_addresses = provider.host_source_addresses.as_ref().unwrap();
            source_addresses.lock().unwrap().clear();
            let mut plan = build(hetero_enabled).unwrap_or_else(|error| {
                panic!("ordered={ordered}, hetero={hetero_enabled}: {error}")
            });
            let routes = plan.routing().expect("retain the selected Host regions");
            let source = routes.program.plan.legalized_graph.as_deref().unwrap();
            assert_eq!(
                *source_addresses.lock().unwrap(),
                [std::ptr::from_ref(source).addr(); 3],
                "the selected offer and both Compiles must use the exact discovery graph",
            );
            assert_eq!(routes.program.plan.partitions.len(), 2);
            assert!(routes.program.plan.transfers.is_empty());
            assert!(routes.program.plan.partitions.iter().all(|region| {
                region.ep == EpId(u32::from(ordered))
                    && matches!(region.execution, PartitionExecution::CompiledHost(_))
            }));
            assert_eq!(plan.device_id(), provider.device_id());
            assert_eq!(
                std::mem::take(&mut *provider.compiled_host_claims.lock().unwrap()),
                offers
            );
            assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
            let slot = ProviderPlacement {
                ep: EpId(u32::from(ordered)),
                provider: provider.clone(),
            };
            let error = execute(
                &routes.program.plan,
                &graph,
                &Arc::new(WeightStore::new()),
                &[slot],
                &[("x", &input)],
                &limits,
            )
            .expect_err("ordinary placement must retain the initializer store used for discovery");
            assert!(
                error
                    .to_string()
                    .contains("initializer store from discovery"),
                "{error}"
            );
            let output = plan.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].to_vec_f32(), [1., 0., 3., 0.]);
            assert_eq!(output[1].to_vec_f32(), input.to_vec_f32());
            assert!(output[1].managed_allocation_identity().is_some());
        }
    }

    // The appended fallback's own offers must not win the ordered split
    // search by themselves; the ordinary whole-session fallback still works.
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.host_model_paths = Some(ModelPathLog::default());
    fallback.host_offers = Some(offers);
    fallback.automatic_host_fallback = Some(cpu_slot(3).provider);
    let fallback = Arc::new(fallback);
    let ordered = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(Arc::new(AcceleratorEp::new(vec![])));
    for hetero_enabled in [false, true] {
        let mut plan = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            ordered.clone(),
            false,
            hetero_enabled,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap();
        assert!(plan.single().is_some());
        assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            fallback
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            0,
            "a completion-only fallback cannot offer the first region"
        );
        assert_eq!(
            plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_resources_allow_compiled_offers_without_funding_an_unused_fallback() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
    let resources = nxrt_ep_api::resources::ExecutionResources::new(
        cpu.resource_domain().unwrap().clone(),
        Vec::new(),
    )
    .unwrap();
    check_ordered_host_offers(Some(Arc::new(resources)), memory);
    drop(cpu);
    assert_eq!(books.used(Tier::Host), 0);
}

struct SubsetCompiler {
    native: nxrt_executor::NativeGraphCompiler,
    op: &'static str,
    requires_retained: bool,
    compiled: Arc<AtomicUsize>,
    fail_compile: Arc<std::sync::atomic::AtomicBool>,
    work_requests: Option<Arc<AtomicUsize>>,
}

impl nxrt_ep_api::GraphKernelCompiler for SubsetCompiler {
    fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
        Ok(Vec::new())
    }

    fn prepare_required_host_work(
        &self,
        _: nxrt_ep_api::TensorBodyRequest<'_>,
        _: &dyn ExecutionProvider,
    ) -> EpResult<Option<Graph>> {
        if let Some(count) = &self.work_requests {
            count.fetch_add(1, Ordering::SeqCst);
        }
        Ok(None)
    }

    fn claim_host_regions(
        &self,
        graph: &Graph,
        leaf: &dyn ExecutionProvider,
        retained: &[&[NodeId]],
        storage: nxrt_ep_api::TensorBodyOutputStorage,
        scope: nxrt_ep_api::GraphKernelScope,
        search: nxrt_ep_api::HostRegionSearch,
    ) -> EpResult<Vec<SourceRegionClaim>> {
        if self.requires_retained && retained.is_empty() {
            return Ok(Vec::new());
        }
        let blocked: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(id, node)| {
                node.op_type != self.op && !retained.iter().any(|region| region.contains(id))
            })
            .map(|(id, _)| [id])
            .collect();
        let retained: Vec<_> = retained
            .iter()
            .copied()
            .chain(blocked.iter().map(|one| one.as_slice()))
            .collect();
        self.native
            .claim_host_regions(graph, leaf, &retained, storage, scope, search)
    }

    fn compile_host_region(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
        leaf: Arc<dyn ExecutionProvider>,
        context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> EpResult<Box<dyn Kernel>> {
        assert!(
            request
                .nodes
                .iter()
                .all(|&id| request.graph.node(id).op_type == self.op)
        );
        self.compiled.fetch_add(1, Ordering::SeqCst);
        if self.fail_compile.load(Ordering::SeqCst) {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "fixture accepted a region but its compiler failed".into(),
            ));
        }
        self.native.compile_host_region(request, leaf, context)
    }

    fn compile(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        leaf: Arc<dyn ExecutionProvider>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        self.native.compile(request, leaf, shapes, opset)
    }
}

fn check_ordered_host_offers(
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    memory: nxrt_ep_cpu::CpuMemoryResources,
) {
    use std::sync::atomic::AtomicBool;

    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let fail_compile = Arc::new(AtomicBool::new(false));
    let provider = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(memory.clone())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: if op == "Relu" {
                        fail_compile.clone()
                    } else {
                        Arc::new(AtomicBool::new(false))
                    },
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(provider("Add", &compiles[0]))
        .then(provider("Relu", &compiles[1]));
    let build = |hetero_enabled| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            hetero_enabled,
            None,
            resources.clone(),
            &limits,
        )
    };
    assert!(matches!(
        build(false),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));
    let whole = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        order
            .clone()
            .then(crate::session_build::auto_detect_cpu_ep().unwrap()),
        false,
        true,
        None,
        None,
        &limits,
    )
    .unwrap();
    assert!(whole.single().is_some());
    assert!(whole.native_regions_inline());
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 0)
    );
    let mut plan = build(true).unwrap();
    if let Some(resources) = &resources {
        resources.validate_provider(plan.memory_owner()).unwrap();
        for region in plan.native_regions() {
            assert!(Arc::ptr_eq(
                region.execution_resources().unwrap(),
                resources
            ));
        }
    }
    let Some(execution) = plan.routing() else {
        panic!("ordered Host offers should form a complete compiled mix");
    };
    assert_eq!(execution.program.plan.partitions.len(), 2);
    for (index, partition) in execution.program.plan.partitions.iter().enumerate() {
        assert_eq!(partition.ep, EpId(index as u32));
        assert!(matches!(
            partition.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    let x = Tensor::from_f32(&[4], &[-5., 4., -12., 30.]).unwrap();
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );
    fail_compile.store(true, Ordering::SeqCst);
    let error = build(true)
        .err()
        .expect("an accepted Compile failure is terminal");
    assert!(
        error
            .to_string()
            .contains("fixture accepted a region but its compiler failed")
    );
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 2)
    );
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );

    let forks = Arc::new(AtomicUsize::new(0));
    let mut wrapped_fallback = AcceleratorEp::new(vec![]);
    wrapped_fallback.device = DeviceId::cpu();
    wrapped_fallback.host_compiler_forks = Some(forks.clone());
    let wrapped_fallback = Arc::new(wrapped_fallback);
    let mut plan = crate::session_build::build_ordered_with_mode(
        graph,
        weights.clone(),
        crate::ExecutionProviderOrder::new(provider("Add", &compiles[0]))
            .then(provider("Abs", &Arc::new(AtomicUsize::new(0)))),
        false,
        true,
        Some(wrapped_fallback.clone()),
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(forks.load(Ordering::Relaxed), 1);
    let Some(execution) = plan.routing() else {
        panic!("a wrapped fallback should supply a compiled Host region");
    };
    assert_eq!(execution.program.plan.partitions.len(), 2);
    assert!(
        execution
            .program
            .plan
            .partitions
            .iter()
            .all(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
    );
    let fallback = execution.program.providers[&EpId(2)]
        .as_any()
        .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
        .unwrap();
    assert!(fallback.shares_host_allocation_context(&wrapped_fallback.inner));
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );
}

#[test]
fn ordered_graph_claims_only_restrict_the_selected_extracted_regions() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    for (compiled, graph_claim, mixed) in [
        (true, "Relu", true),
        (true, "Neg", false),
        (false, "Relu", true),
        (false, "Neg", false),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Neg"]);
        legacy.graph_claims.push(graph_claim);
        let mut host = AcceleratorEp::new(vec!["Relu"]);
        host.host_model_paths = compiled.then(|| Arc::new(Mutex::new(Vec::new())));
        host.return_host_artifact = compiled;
        let host = Arc::new(host);
        let order = crate::ExecutionProviderOrder::new(Arc::new(legacy)).then(host.clone());
        let fallback = if compiled {
            cpu_slot(2).provider
        } else {
            Arc::new(CpuExecutionProvider::new().unwrap())
        };
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            Some(fallback),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        assert_eq!(
            session.heterogeneous_placement_report().is_some(),
            mixed,
            "compiled={compiled}, graph_claim={graph_claim}"
        );
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(compiled && mixed)
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn costed_split_rejects_graph_claims_only_on_its_assigned_extracted_nodes() {
    let graph = build_chain(&["Neg", "Relu"]);
    let order = graph.topological_order().unwrap();
    let [neg, relu] = order.as_slice() else {
        panic!("expected two source nodes");
    };
    let limits = OnnxLoadLimits::default();
    for (graph_claim, exclusive, admitted) in [
        ("Relu", false, true),
        ("Neg", false, false),
        ("Neg", true, true),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Neg", "Relu"]);
        legacy.graph_claims.push(graph_claim);
        let controls = if exclusive {
            PlacementControl::new().require_exclusive(EpId(0))
        } else {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([*neg].into()), EpId(0))
                .pin_region(crate::RegionSelector::Nodes([*relu].into()), EpId(1))
        };
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), Arc::new(legacy)),
            EpCandidate::from_provider(EpId(1), cpu_slot(1).provider),
        ])
        .with_control(controls);
        let plan = planner.plan(&graph, None, &limits);
        if admitted {
            let plan = plan.unwrap().heterogeneous;
            assert_eq!(plan.node_placement[neg], EpId(0));
            assert_eq!(plan.node_placement[relu], EpId(u32::from(!exclusive)));
        } else {
            assert!(matches!(
                plan,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains(&format!("graph-backed claim for selected source node #{} (Neg)", neg.0))
            ));
        }
    }
}

#[test]
fn automatic_host_cover_prepares_only_a_needed_compiling_fallback() {
    let graph = build_chain(&["Neg", "Relu"]);
    let offers: Vec<_> = graph
        .nodes()
        .iter()
        .map(|(id, node)| SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: None,
        })
        .collect();
    let fork_error = "test fallback compiler setup failed";
    for (primary_count, fail_fork) in [(0, true), (1, false), (1, true), (2, true)] {
        let forks = Arc::new(AtomicUsize::new(0));
        let mut fallback = AcceleratorEp::new(vec![]);
        fallback.device = DeviceId::cpu();
        fallback.host_compiler_forks = Some(forks.clone());
        fallback.host_compiler_fork_failure = fail_fork.then_some(fork_error);
        let fallback = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(if primary_count == 0 {
            vec!["Neg", "Relu"]
        } else {
            vec![]
        });
        primary.host_model_paths = Some(ModelPathLog::default());
        primary.host_offers = Some(offers[..primary_count].to_vec());
        primary.return_host_artifact = true;
        primary.automatic_host_fallback = Some(fallback.clone());
        let primary = Arc::new(primary);
        let session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            true,
            Some(fallback.clone()),
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(
            forks.load(Ordering::Relaxed),
            usize::from(primary_count == 1)
        );
        if primary_count == 1 && fail_fork {
            let error = session.err().expect("a needed fork failure is terminal");
            assert!(
                matches!(
                    &error,
                    SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(message)) if message == fork_error
                ),
                "{error}"
            );
            assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
            continue;
        }
        let mut session = session.unwrap();
        assert_eq!(
            primary.compiled_host_claims.lock().unwrap().as_slice(),
            &offers[..primary_count],
        );
        let owner: Arc<dyn ExecutionProvider> = if primary_count == 1 {
            fallback.clone()
        } else {
            primary.clone()
        };
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        if primary_count == 0 {
            assert!(session.routing().is_none());
        } else {
            let routing = session.routing().expect("the automatic cover must execute");
            assert!(routing.program.plan.is_compiled_host_cover());
            if primary_count == 1 {
                let compiler = routing.program.providers[&EpId(1)]
                    .as_any()
                    .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
                    .expect("the selected fallback must be the compiling CPU fork");
                assert!(compiler.shares_host_allocation_context(&fallback.inner));
            } else {
                assert!(
                    routing
                        .program
                        .plan
                        .partitions
                        .iter()
                        .all(|region| region.ep == EpId(0))
                );
            }
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn automatic_host_cover_keeps_whole_cpu_preparation_after_no_region_is_retained() {
    for unseen_source in [true, false] {
        let graph = if unseen_source {
            let mut graph = build_chain(&["Relu"]);
            graph.set_opset_import("fixture.relu", 1);
            let node = graph.nodes().keys().next().unwrap();
            graph.node_mut(node).set_domain("fixture.relu");
            graph
        } else {
            build_chain(&["Neg", "Relu"])
        };
        let forks = Arc::new(AtomicUsize::new(0));
        let mut fallback = AcceleratorEp::new(vec!["Relu"]);
        fallback.device = DeviceId::cpu();
        fallback.host_compiler_forks = Some(forks.clone());
        fallback.host_compiler_fork_failure =
            Some("unclaimed Host discovery must not fork the CPU");
        fallback.legacy_default_domain = Some("fixture.relu");
        let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(if unseen_source { vec![] } else { vec!["Neg"] });
        primary.reported_device_type = Some(DeviceType::Cuda);
        primary.device = DeviceId::cpu();
        primary.host_model_paths = Some(ModelPathLog::default());
        primary.host_offers = Some(vec![]);
        primary.automatic_host_fallback = Some(fallback.clone());
        let result = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            crate::ExecutionProviderOrder::new(Arc::new(primary)),
            false,
            true,
            Some(fallback.clone()),
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(forks.load(Ordering::Relaxed), 0);
        if unseen_source {
            let mut session = result.unwrap();
            assert!(session.single().is_some());
            assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        } else {
            let error = result
                .err()
                .expect("a viable mixed split must not silently become whole CPU");
            assert!(
                matches!(
                    error,
                    SessionError::HeterogeneousExecutionUnsupported { .. }
                ),
                "{error}"
            );
        }
    }
}

#[test]
fn ordered_host_cover_leaves_an_unclaimed_graph_to_the_terminal_fallback() {
    let decline = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        Arc::new(provider)
    };
    let first = decline();
    let second = decline();
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.host_compiler_forks = Some(forks.clone());
    fallback.host_compiler_fork_failure =
        Some("the terminal fallback must not fork a region compiler");
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        crate::ExecutionProviderOrder::new(first.clone()).then(second.clone()),
        false,
        true,
        Some(fallback.clone()),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    for provider in [first, second] {
        assert_eq!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            1
        );
    }
    assert_eq!(forks.load(Ordering::Relaxed), 0);
    assert!(session.routing().is_none());
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn homogeneous_host_retry_can_complete_a_cover_with_a_live_function() {
    use std::sync::atomic::AtomicBool;

    struct OverlappingOffers {
        native: nxrt_executor::NativeGraphCompiler,
        discovered: Arc<AtomicUsize>,
        compiled: Arc<AtomicUsize>,
        whole_prepares: Arc<AtomicBool>,
        fail_compile: Arc<AtomicBool>,
        partial_only: bool,
    }

    impl nxrt_ep_api::GraphKernelCompiler for OverlappingOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
            _: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if matches!(scope, nxrt_ep_api::GraphKernelScope::Unscoped) {
                self.discovered.fetch_add(1, Ordering::SeqCst);
            }
            if !retained.is_empty() || !nxrt_executor::contains_model_function_calls(graph) {
                return Ok(Vec::new());
            }
            let cache = GraphViewCache::build(graph).unwrap();
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let nodes: Vec<_> = view.nodes().collect();
            assert_eq!(nodes.len(), 3);
            let mut candidates = [&nodes[..2], &nodes[..1], &nodes[1..]];
            if self.whole_prepares.load(Ordering::SeqCst) {
                candidates.swap(0, 1);
            }
            let candidates = if self.partial_only {
                &candidates[..1]
            } else {
                &candidates[..]
            };
            Ok(candidates
                .iter()
                .map(|members| {
                    SourceRegionClaim::from_membership(&view, members, |node| {
                        members.contains(&node)
                    })
                })
                .collect())
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.compiled.fetch_add(1, Ordering::SeqCst);
            if self.fail_compile.load(Ordering::SeqCst) {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "fixture failed compiling its accepted Host offer".into(),
                ));
            }
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let negative = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let magnitude = graph.create_named_value("magnitude", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(activated)],
        vec![negative],
    ));
    let abs = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(negative)],
        vec![magnitude],
    ));
    graph.set_outputs(vec![magnitude]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let discovered = Arc::new(AtomicUsize::new(0));
    let compiled = Arc::new(AtomicUsize::new(0));
    let whole_prepares = Arc::new(AtomicBool::new(false));
    let fail_compile = Arc::new(AtomicBool::new(false));
    let make_provider = |partial_only, discovered, compiled| -> Arc<dyn ExecutionProvider> {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(OverlappingOffers {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    discovered,
                    compiled,
                    whole_prepares: whole_prepares.clone(),
                    fail_compile: fail_compile.clone(),
                    partial_only,
                })),
        )
    };
    let declined_discovery = Arc::new(AtomicUsize::new(0));
    let declined_compile = Arc::new(AtomicUsize::new(0));
    let first = make_provider(true, declined_discovery.clone(), declined_compile.clone());
    let cpu = make_provider(false, discovered.clone(), compiled.clone());
    let build = |ordered, hetero, limits| {
        let order = if ordered {
            crate::ExecutionProviderOrder::new(first.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone())
        };
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            hetero,
            None,
            None,
            limits,
        )
    };
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    let x = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    for (ordered, hetero) in [(false, true), (false, false), (true, false)] {
        let before_audits = PORTABLE_HOST_SOURCE_AUDITS.get();
        let before_declined_discovery = declined_discovery.load(Ordering::SeqCst);
        let before_discovery = discovered.load(Ordering::SeqCst);
        let before = compiled.load(Ordering::SeqCst);
        let mut session = build(ordered, hetero, &limits)
            .expect("homogeneous placement may select multiple closed regions");
        let plan = &session.routing().unwrap().program.plan;
        let [prefix, tail] = plan.partitions.as_slice() else {
            panic!("expected the schedulable same-provider cover");
        };
        let owner = EpId(u32::from(ordered));
        assert_eq!((prefix.ep, prefix.nodes.as_slice()), (owner, &[call][..]));
        assert_eq!((tail.ep, tail.nodes.as_slice()), (owner, &[neg, abs][..]));
        assert!(plan.transfers.is_empty());
        assert!(Arc::ptr_eq(session.allocation_provider(), &cpu));
        assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 1);
        assert_eq!(
            declined_discovery.load(Ordering::SeqCst),
            before_declined_discovery + usize::from(ordered)
        );
        assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits + 1);
        assert_eq!(compiled.load(Ordering::SeqCst), before + 2);
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 1., 5., 80.]
        );
        let decline = build(ordered, hetero, &limited);
        if ordered {
            assert!(matches!(
                decline,
                Err(SessionError::OrderedProviderDeclined { .. })
            ));
        } else {
            assert!(matches!(
                decline,
                Err(SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                ))
            ));
        }
        assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 1);
        assert_eq!(
            declined_discovery.load(Ordering::SeqCst),
            before_declined_discovery + usize::from(ordered)
        );
        assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits + 2);
        assert_eq!(compiled.load(Ordering::SeqCst), before + 2);
    }
    assert_eq!(declined_compile.load(Ordering::SeqCst), 0);

    let mut legacy = AcceleratorEp::new(vec![]);
    legacy.device = DeviceId::cpu();
    legacy.legacy_optimizer_decline = Some("fixture legacy provider declines the whole graph");
    let legacy_offers = ModelPathLog::default();
    legacy.host_model_paths = Some(legacy_offers.clone());
    let before_audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let decline = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        crate::ExecutionProviderOrder::new(Arc::new(legacy)).then(accel_slot(1, vec![]).provider),
        false,
        false,
        None,
        None,
        &limits,
    );
    assert!(matches!(
        decline,
        Err(SessionError::OrderedProviderDeclined { .. })
    ));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits);
    assert!(legacy_offers.lock().unwrap().is_empty());

    whole_prepares.store(true, Ordering::SeqCst);
    let before_discovery = discovered.load(Ordering::SeqCst);
    let before = compiled.load(Ordering::SeqCst);
    let mut session = build(false, true, &limits).unwrap();
    assert!(
        session.single().is_some(),
        "keep the ordinary successful program"
    );
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 5., 80.]
    );
    assert_eq!(discovered.load(Ordering::SeqCst), before_discovery);
    assert_eq!(compiled.load(Ordering::SeqCst), before + 2);

    fail_compile.store(true, Ordering::SeqCst);
    let Err(error) = build(false, true, &limits) else {
        panic!("an accepted Compile failure must not trigger cover recovery");
    };
    assert!(
        error
            .to_string()
            .contains("fixture failed compiling its accepted Host offer")
    );
    assert_eq!(discovered.load(Ordering::SeqCst), before_discovery);
    assert_eq!(compiled.load(Ordering::SeqCst), before + 3);
}

#[test]
fn ordered_compile_only_hosts_keep_live_functions_in_a_closed_split() {
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let negative = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(activated)],
        vec![negative],
    ));
    graph.set_outputs(vec![negative]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let provider = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(provider("OuterFusedAddRelu", &compiles[0]))
        .then(provider("Neg", &compiles[1]));
    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let mut session = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        order.clone(),
        false,
        true,
        None,
        None,
        &limits,
    )
    .expect("ordered Host covers can contain privately expanded live functions");
    let plan = &session.routing().unwrap().program.plan;
    let [prefix, tail] = plan.partitions.as_slice() else {
        panic!("expected two disjoint closed Host regions");
    };
    assert_eq!((prefix.ep, prefix.nodes.as_slice()), (EpId(0), &[call][..]));
    assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[neg][..]));
    assert_eq!(
        op_count(
            plan.legalized_graph.as_deref().unwrap(),
            "OuterFusedAddRelu"
        ),
        1
    );
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            false,
            None,
            None,
            &limits,
        ),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));

    let mut device = AcceleratorEp::new(vec![]);
    device.device = DeviceId::new(DeviceType::Custom(42), 0);
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone().then(Arc::new(device)),
            false,
            true,
            None,
            None,
            &limits,
        ),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));

    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph, weights, order, false, true, None, None, &limited,
        ),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
}

#[test]
fn ordered_compile_only_hosts_keep_the_configured_fallback_without_leaf_discovery() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (retain, compiling_fallback) in [(false, false), (false, true), (true, false)] {
        let compiled = Arc::new(AtomicUsize::new(0));
        let provider = |op, requires_retained| {
            Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default())
                    .unwrap()
                    .with_host_region_compiler(Arc::new(SubsetCompiler {
                        native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                        op,
                        requires_retained,
                        compiled: compiled.clone(),
                        fail_compile: Arc::new(Default::default()),
                        work_requests: None,
                    })),
            )
        };
        let order = crate::ExecutionProviderOrder::new(provider("Neg", !retain))
            .then(provider("Abs", true));
        let fallback: Arc<dyn ExecutionProvider> = if compiling_fallback {
            linked_compile_only_cpu(&weights, limits)
        } else {
            cpu_slot(2).provider
        };
        let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap();
        assert_eq!(
            ORDERED_LEGACY_DISCOVERY_CALLS.get(),
            before,
            "a fallback-only standalone assignment cannot produce a split"
        );
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(compiled.load(Ordering::SeqCst), usize::from(retain));
        if retain {
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(
                plan.partitions
                    .iter()
                    .map(|region| region.ep)
                    .collect::<Vec<_>>(),
                [EpId(0), EpId(2)]
            );
            assert!(plan.is_compiled_host_cover());
        } else {
            assert!(session.single().is_some());
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_compile_only_hosts_send_custom_source_to_the_terminal_fallback() {
    let (graph, _) = custom_inverse_negation_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled = Arc::new(AtomicUsize::new(0));
    let make_host = || {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: "Neg",
                    requires_retained: true,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(make_host()).then(make_host());
    let build = |fallback, limits| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback),
            None,
            limits,
        )
    };
    let x = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let compiling_fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    for fallback in [cpu_slot(2).provider, compiling_fallback] {
        let mut session = build(fallback.clone(), &limits).unwrap();
        assert!(
            session.single().is_some(),
            "the fallback owns the entire source"
        );
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
    }
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(cpu_slot(2).provider, &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
}

#[test]
fn ordered_terminal_fallback_prepares_an_operator_without_a_raw_source_offer() {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("fixture.relu", 1);
    let id = graph.nodes().keys().next().unwrap();
    graph.node_mut(id).set_domain("fixture.relu");
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec!["Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.legacy_default_domain = Some("fixture.relu");
    fallback.host_compiler_forks = Some(forks.clone());
    fallback.host_compiler_fork_failure =
        Some("the terminal fallback must not fork a region compiler");
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let build = |hetero_enabled, cuda_primary, fallback| {
        let mut primary = AcceleratorEp::new(vec![]);
        if cuda_primary {
            primary.device = DeviceId::cpu();
            primary.reported_device_type = Some(DeviceType::Cuda);
            primary.legacy_optimizer_decline = Some("CUDA cannot prepare the whole source");
        }
        let ordered = crate::ExecutionProviderOrder::new(Arc::new(primary))
            .then(Arc::new(AcceleratorEp::new(vec![])));
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            ordered,
            false,
            hetero_enabled,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        )
    };
    for (hetero_enabled, cuda_primary) in [(false, false), (true, false), (true, true)] {
        let mut session = build(hetero_enabled, cuda_primary, Some(fallback.clone())).unwrap();
        assert!(session.single().is_some());
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(forks.load(Ordering::Relaxed), 0);
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    let error = build(true, false, None)
        .err()
        .expect("no terminal fallback was configured");
    assert!(
        matches!(error, SessionError::UnsupportedOp { .. }),
        "{error}"
    );
}

#[test]
fn ordered_terminal_fallback_does_not_mask_a_selected_region_with_a_missing_handler() {
    let mut first = AcceleratorEp::new(vec!["Neg"]);
    first.missing_leaf_handler = true;
    let other = AcceleratorEp::new(vec!["Relu"]);
    let ordered = crate::ExecutionProviderOrder::new(Arc::new(first)).then(Arc::new(other));
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        ordered,
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an accepted mixed assignment must not retry with the terminal CPU");
    assert!(
        matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
        if op_type == "Neg" && reason.contains("no handler")),
        "{error}"
    );
}

#[test]
fn automatic_host_placement_reuses_the_configured_compiling_cpu() {
    let mut graph = build_chain(&["Neg"]);
    let neg = graph.topological_order().unwrap()[0];
    let negated = graph.outputs()[0];
    let offset = graph.create_named_value("offset", DataType::Float32, static_shape([4]));
    graph.set_initializer(offset, inline_f32(&[4], &[10., 20., 30., 40.]));
    let y = graph.create_named_value("out", DataType::Float32, static_shape([4]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(negated), Some(offset)],
        vec![y],
    ));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let other_cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    assert!(cpu.host_region_compiler().is_some());

    for (enabled, configured, expect_cover) in [
        (true, Some(cpu.clone()), true),
        (true, None, true),
        (true, Some(other_cpu), false),
        (false, Some(cpu.clone()), false),
    ] {
        let mut primary = AcceleratorEp::new(vec![]);
        let queries = ModelPathLog::default();
        primary.host_model_paths = Some(queries.clone());
        primary.host_offers = Some(vec![SourceRegionClaim {
            node_ids: vec![neg],
            input_values: graph.node(neg).input_values().collect(),
            output_values: vec![negated],
            lowered_work: None,
        }]);
        primary.return_host_artifact = true;
        primary.automatic_host_fallback = Some(cpu.clone());
        let primary = Arc::new(primary);
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            enabled,
            configured,
            None,
            &limits,
        );
        if !expect_cover {
            assert!(matches!(result, Err(SessionError::UnsupportedOp { .. })));
            assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
            if enabled {
                assert!(
                    queries.lock().unwrap().is_empty(),
                    "a different CPU is not authorized"
                );
            }
            continue;
        }

        let mut plan = result.unwrap();
        assert!(Arc::ptr_eq(plan.allocation_provider(), &cpu));
        let plan_view = &plan.routing().unwrap().program.plan;
        assert!(plan_view.is_compiled_host_cover());
        assert_eq!(plan_view.partitions.len(), 2);
        assert_eq!(plan_view.partitions[0].nodes, [neg]);
        let cpu_region = &plan_view.partitions[1];
        assert_eq!(cpu_region.ep, EpId(1));
        assert_eq!(cpu_region.nodes, [add]);
        let source = plan_view.legalized_graph.as_deref().unwrap();
        assert!(
            cpu_region
                .selected_source_offer(source, &cpu)
                .unwrap()
                .is_some(),
            "compile with the exact installed CPU compiler, not a fork"
        );
        assert!(cpu_region.inputs.contains(&offset));
        assert_eq!(plan_view.transfers.len(), 1);
        assert_eq!(
            queries.lock().unwrap().len(),
            2,
            "one discovery and one compile"
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [11., 18., 33., 36.]
        );
    }
}

#[test]
fn automatic_host_placement_does_not_discover_a_self_fallback() {
    let queries = ModelPathLog::default();
    let provider = Arc::new_cyclic(|this| {
        let mut provider = AcceleratorEp::new(vec!["Neg"]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(queries.clone());
        provider.automatic_self_fallback = Some(this.clone());
        provider
    });
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg"]),
        weights(),
        crate::ExecutionProviderOrder::new(provider.clone()),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(session.single().is_some());
    assert!(queries.lock().unwrap().is_empty());
    assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [1., -2., 3., -4.]
    );
}

#[test]
fn installed_cpu_compiler_decline_preserves_the_legacy_split() {
    let graph = build_chain(&["Neg", "RandomUniformLike"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for opt_in in [false, true] {
        let mut fallback = AcceleratorEp::new(vec!["RandomUniformLike"]);
        fallback.device = DeviceId::cpu();
        let fallback_queries = ModelPathLog::default();
        fallback.host_model_paths = Some(fallback_queries.clone());
        fallback.host_offers = Some(vec![]);
        let fallback = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(vec!["Neg"]);
        let primary_queries = ModelPathLog::default();
        primary.host_model_paths = Some(primary_queries.clone());
        primary.return_host_artifact = true;
        if opt_in {
            primary.automatic_host_fallback = Some(fallback.clone());
        }
        let primary = Arc::new(primary);
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap_or_else(|error| panic!("compiler opt-in={opt_in}: {error}"));
        let plan = &session.routing().unwrap().program.plan;
        assert_eq!(plan.partitions.len(), 2);
        assert!(
            plan.partitions
                .iter()
                .all(|region| region.execution == PartitionExecution::Extracted)
        );
        assert_eq!(primary_queries.lock().unwrap().len(), usize::from(opt_in));
        assert_eq!(fallback_queries.lock().unwrap().len(), usize::from(opt_in));
        assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
        assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
        let owner: Arc<dyn ExecutionProvider> = fallback;
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].shape, [4]);
        assert!(
            outputs[0]
                .to_vec_f32()
                .iter()
                .all(|sample| (0.0..1.0).contains(sample))
        );
    }
}

#[test]
fn automatic_host_discovery_retries_a_declining_fork_with_the_original_cpu() {
    let graph = build_chain(&["Neg", "RandomUniformLike"]);
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec![]);
    fallback.device = DeviceId::cpu();
    fallback.host_compiler_forks = Some(forks.clone());
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.return_host_artifact = true;
    primary.automatic_host_fallback = Some(fallback.clone());
    let mut session = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        crate::ExecutionProviderOrder::new(Arc::new(primary)),
        false,
        true,
        Some(fallback.clone()),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(forks.load(Ordering::Relaxed), 1);
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let routing = session
        .routing()
        .expect("the original CPU can complete the Host cover");
    assert!(matches!(
        routing.program.plan.partitions[0].execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert!(matches!(
        routing.program.plan.partitions[1].execution,
        PartitionExecution::Extracted
    ));
    assert!(Arc::ptr_eq(&routing.program.providers[&EpId(1)], &fallback));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].shape, [4]);
    assert!(
        outputs[0]
            .to_vec_f32()
            .iter()
            .all(|sample| (0.0..1.0).contains(sample))
    );
}

#[test]
fn host_cover_checks_graph_claims_on_its_selected_legacy_members() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let relu = graph.value(graph.outputs()[0]).producer().unwrap();
    for (legacy_claim, host_claim, mixed) in [
        (Some("Neg"), None, true),
        (Some("Relu"), None, false),
        (None, Some("Relu"), true),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Relu"]);
        legacy.device = DeviceId::cpu();
        legacy.graph_claims.extend(legacy_claim);
        let legacy = Arc::new(legacy);
        let mut host = AcceleratorEp::new(vec!["Neg"]);
        host.claim_only.push("Relu");
        host.graph_claims.extend(host_claim);
        host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        host.return_host_artifact = true;
        host.automatic_host_fallback = Some(legacy.clone());
        let host = Arc::new(host);
        let slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: host.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: legacy.clone(),
            },
        ];
        let offers = SourceRegionClaim::query(host.as_ref(), &graph, &resolver, None).unwrap();
        let [offer] = offers.as_slice() else {
            panic!("expected exactly one compiled Neg offer");
        };
        let explicit = plan_with_selected_host_regions(
            &graph,
            &slots,
            vec![(EpId(0), offer.clone())],
            &weights,
            None,
            &limits,
        );
        if mixed {
            let plan = explicit.unwrap();
            assert!(matches!(
                plan.partitions[1].execution,
                PartitionExecution::Extracted
            ));
        } else {
            assert!(matches!(
                explicit,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains(&format!("graph-backed claim for selected source node #{} (Relu)", relu.0))
            ));
        }

        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(host.clone()),
            false,
            true,
            Some(legacy),
            None,
            &limits,
        )
        .unwrap();
        assert_eq!(
            session.heterogeneous_placement_report().is_some(),
            mixed,
            "legacy_claim={legacy_claim:?}, host_claim={host_claim:?}"
        );
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(mixed)
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn compiled_host_boundary_failure_does_not_retry_placement() {
    let graph = build_chain(&["Neg", "Relu"]);
    for ordered in [true, false] {
        let fallback = cpu_slot(2).provider;
        let mut invalid_host = AcceleratorEp::device_sized(vec!["Relu"]);
        invalid_host.allowed = vec!["Relu"];
        invalid_host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        invalid_host.automatic_host_fallback = Some(Arc::clone(&fallback));
        let invalid_host = Arc::new(invalid_host);
        let order = if ordered {
            crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
                .then(invalid_host.clone())
        } else {
            crate::ExecutionProviderOrder::new(invalid_host.clone())
        };
        let error = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            Some(fallback),
            None,
            &OnnxLoadLimits::default(),
        )
        .err()
        .expect("an accepted Host artifact with an incompatible boundary must fail");
        assert!(
            matches!(
                error,
                SessionError::HeterogeneousExecutionUnsupported { .. }
            ) && error.to_string().contains("DeviceWorkspace"),
            "ordered={ordered}: {error}"
        );
        assert_eq!(invalid_host.compiled_host_claims.lock().unwrap().len(), 1);
    }
}

#[test]
fn legacy_boundary_decline_precedes_compiled_host_work() {
    let graph = build_chain(&["Neg", "Relu"]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for ordered in [true, false] {
        let mut host = AcceleratorEp::new(vec!["Neg"]);
        host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        let mut legacy = AcceleratorEp::device_sized(vec!["Relu"]);
        let audit = Arc::new(RegionAudit::default());
        legacy.audit = Some(audit.clone());
        let (fallback, second): (Arc<dyn ExecutionProvider>, _) = if ordered {
            (cpu_slot(2).provider, Some(Arc::new(legacy)))
        } else {
            legacy.device = DeviceId::cpu();
            let legacy = Arc::new(legacy);
            host.automatic_host_fallback = Some(legacy.clone());
            // Whole-provider execution can run Relu even though the Host
            // compiler offers only Neg.
            host.claim_only.push("Relu");
            (legacy, None)
        };
        let host = Arc::new(host);
        let mut order = crate::ExecutionProviderOrder::new(host.clone());
        if let Some(second) = second {
            order = order.then(second);
        }
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            Some(fallback),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        assert!(session.heterogeneous_placement_report().is_none());
        assert!(!audit.compiled.lock().unwrap().is_empty());
        assert!(host.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_executor_splits_across_explicit_providers_and_cpu_only_when_enabled() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let order = || {
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(async_accel_slot(1, vec!["Relu", "Abs"], Arc::clone(&waits)).provider)
    };
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    let mut mixed = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = mixed.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"));
    assert!(report.contains("1 node(s) on async_accel_ep"));
    assert!(report.contains("1 node(s) on cpu_ep"));
    assert!(report.contains("2 cross-provider transfer(s)"));
    let Some(execution) = mixed.routing() else {
        panic!("ordered providers and CPU fallback should form a mixed plan");
    };
    let [first, second, fallback] = execution.program.plan.partitions.as_slice() else {
        panic!("expected two legacy regions and one compiled CPU fallback region");
    };
    assert!(matches!(first.execution, PartitionExecution::Extracted));
    assert!(matches!(second.execution, PartitionExecution::Extracted));
    assert_eq!(fallback.ep, EpId(2));
    assert!(matches!(
        fallback.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(
        mixed.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    assert_eq!(waits.load(Ordering::Relaxed), 1);

    let mut legacy_fallback = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        Some(Arc::new(CpuExecutionProvider::new().unwrap())),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let Some(execution) = legacy_fallback.routing() else {
        panic!("a fallback without a compiled context should retain ordinary mixed placement");
    };
    let fallback = execution
        .program
        .plan
        .partitions
        .iter()
        .find(|part| part.ep == EpId(2))
        .expect("an ordinary CPU fallback region");
    assert!(matches!(fallback.execution, PartitionExecution::Extracted));
    assert_byte_identical(&legacy_fallback.run(&inputs).unwrap(), &expected);

    let mut single = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    assert_eq!(single.device_id(), DeviceId::cpu());
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires spawning a subprocess with an isolated environment"
)]
fn automatic_numeric_split_defaults_on_and_can_be_disabled() {
    for setting in [None, Some("0")] {
        run_placement_child("hetero::tests::automatic_numeric_split_child", setting);
    }
}

fn run_placement_child(test: &str, hetero: Option<&str>) {
    let exe =
        std::env::current_exe().expect("resolve the test runner for isolated placement tests");
    let mut command = std::process::Command::new(exe);
    command.args(["--exact", test, "--ignored"]);
    if let Some(hetero) = hetero {
        command.env("NXRT_HETERO", hetero);
    } else {
        command.env_remove("NXRT_HETERO");
    }
    let output = command.output().unwrap_or_else(|error| {
        panic!("could not run placement subprocess {test} with NXRT_HETERO={hetero:?}: {error}")
    });
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed;"),
        "placement subprocess {test} with NXRT_HETERO={hetero:?} exited with {}: {stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires spawning a subprocess with an isolated environment"
)]
fn compile_only_host_covers_respect_heterogeneous_opt_out() {
    run_placement_child(
        "hetero::tests::compile_only_host_covers_opt_out_child",
        Some("0"),
    );
}

#[test]
#[ignore = "run in an isolated environment by compile_only_host_covers_respect_heterogeneous_opt_out"]
fn compile_only_host_covers_opt_out_child() {
    assert!(!crate::session_build::hetero_placement_env_enabled(true));
    default_explicit_placement_keeps_single_owner_closed_regions();
    default_explicit_placement_prefers_closed_regions_for_standard_onnx_ml();
    controlled_compile_only_hosts_select_closed_custom_source_offers();
    compile_only_host_placement_names_required_hardware_limits();
    costed_compile_only_hosts_select_unpriced_fused_offers_by_priority();
    costed_host_placement_keeps_private_shapes_in_a_multi_region_single_owner_cover();
    compile_only_host_placement_keeps_private_symbols_inside_selected_regions();
    homogeneous_host_search_reserves_a_later_whole_offer();
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        controlled_device_host_cover_accepts_custom_source_offers();
        compile_only_host_placement_preserves_covers_without_exclusive_offers();
        partially_pinned_host_placement_can_select_a_whole_or_mixed_closed_cover();
        partially_pinned_device_cover_allows_a_standard_onnx_ml_host_region();
        partially_pinned_device_placement_does_not_require_a_host_pin();
        unpinned_device_host_placement_can_select_a_calibrated_whole_cover();
        unpinned_governed_devices_keep_whole_cover_priority();
        unpinned_device_host_placement_compares_splits_with_whole_covers();
        unpinned_priority_device_cover_recovers_only_after_a_host_first_miss();
        partially_pinned_priority_device_cover_can_recover_after_a_host_first_miss();
    }
}

#[test]
#[ignore = "run in an isolated environment by automatic_numeric_split_defaults_on_and_can_be_disabled"]
fn automatic_numeric_split_child() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
        .then(accel_slot(1, vec!["Abs"]).provider);
    let tensor = Tensor::from_f32(&[4], &[-2., 1., -3., 4.]).unwrap();
    let expected = reference(&graph, &[("x", &tensor)]);
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(2).provider),
    )
    .unwrap();
    if std::env::var_os("NXRT_HETERO").is_none() {
        let report = session.heterogeneous_placement_report().unwrap();
        assert!(report.contains("3 partition(s)"));
        assert!(report.contains("2 cross-provider transfer(s)"));
    } else {
        assert!(session.heterogeneous_placement_report().is_none());
    }
    let actual = session.run(&[("x", &tensor)]).unwrap();
    assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());

    // Neither a kernel-sized boundary nor an overridable initializer can
    // enter a split. The caller must still be able to run the whole CPU graph.
    let mut mutable = graph.clone();
    mutable.ir_version = Some(10);
    mutable.set_initializer(
        mutable.inputs()[0],
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![4],
            vec![0; 16],
        ))),
    );
    for (graph, mut cuda) in [
        (graph, AcceleratorEp::device_sized(vec!["Relu"])),
        (mutable, AcceleratorEp::new(vec!["Relu"])),
    ] {
        cuda.device = DeviceId::cuda(0);
        let mut session = crate::InferenceSession::from_graph_with_provider(
            graph,
            weights(),
            Path::new("."),
            Arc::new(cuda),
            Some(cpu_slot(1).provider),
        )
        .unwrap();
        assert!(session.heterogeneous_placement_report().is_none());
        assert_eq!(session.device_id(), DeviceId::cpu());
        let actual = session.run(&[("x", &tensor)]).unwrap();
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
    }
}

#[test]
fn ordered_executor_uses_single_fallback_for_ineligible_split_and_preserves_strict_cuda() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let order = || {
        ExecutionProviderOrder::new(Arc::new(AcceleratorEp::device_sized(vec!["Relu"])))
            .then(accel_slot(1, vec![]).provider)
    };
    let mut single = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    let tensor = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        reference(&graph, &inputs)[0].as_bytes()
    );
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject this non-CUDA primary");
    assert!(
        error
            .to_string()
            .contains("SessionRuntimePolicy::require_cuda")
    );
}

#[test]
fn ordered_executor_keeps_mixed_kernel_errors_visible() {
    let mut failing = AcceleratorEp::new(vec!["Relu"]);
    failing.unavailable_kernel = true;
    let order = crate::ExecutionProviderOrder::new(Arc::new(failing))
        .then(accel_slot(1, vec!["Abs"]).provider);
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Relu", "Abs", "Neg"]),
        weights(),
        order,
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an accepted claim that cannot compile is not mixed ineligibility");
    let message = error.to_string();
    assert!(
        message.contains("Relu") && message.contains("not initialized"),
        "{message}"
    );
}

#[test]
fn classified_heterogeneous_plan_still_executes_byte_identically() {
    // De-latenting proof: a classified mixed plan, executed per-op via the
    // standalone host-staged executor, is byte-identical to the single-EP
    // reference.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(17, vec!["Relu", "Neg"]), cpu_slot(9)];
    let limits = OnnxLoadLimits::default();
    let plan = match classify_placement(&graph, &providers, &limits).unwrap() {
        PlacementDecision::Heterogeneous(plan) => *plan,
        other => panic!("expected Heterogeneous, got {other:?}"),
    };
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(
        executor.routing().unwrap().primary_device(),
        providers[0].provider.device_id()
    );
    let hetero = executor.run(&[("x", &x)]).unwrap();
    assert_byte_identical(&hetero, &reference(&graph, &[("x", &x)]));
}

#[test]
fn accel_cpu_accel_executes_with_two_planned_transfers_and_owned_lifetimes() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let accel_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(0))
        .count();
    let cpu_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(1))
        .count();
    assert_eq!((accel_nodes, cpu_nodes), (2, 1));
    assert_eq!(
        plan.transfers.len(),
        2,
        "only Accel->CPU and CPU->Accel edges are transfers"
    );

    let boundary = |name| {
        graph
            .values()
            .iter()
            .find_map(|(id, value)| (value.name.as_deref() == Some(name)).then_some(id))
            .unwrap()
    };
    let first_boundary = boundary("t0");
    let second_boundary = boundary("t1");
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-0.0, -2.0, -0.0, -4.0]);
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 2);
    for (value, source, destination) in [
        (first_boundary, EpId(0), EpId(1)),
        (second_boundary, EpId(1), EpId(0)),
    ] {
        assert_eq!(
            executor
                .routing()
                .unwrap()
                .last_release_count(value, source),
            1
        );
        assert_eq!(
            executor
                .routing()
                .unwrap()
                .last_release_count(value, destination),
            1
        );
    }
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("2 node(s) on accel_ep")
    );
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("1 node(s) on cpu_ep")
    );
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("2 cross-provider transfer(s)")
    );
}

#[test]
fn default_executor_opt_in_uses_mixed_plan_instead_of_whole_cpu_fallback() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let accelerator: Arc<dyn ExecutionProvider> = Arc::new(AcceleratorEp::new(vec!["Relu", "Neg"]));
    let mut executor = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accelerator,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(
        executor
            .single()
            .and_then(|exec| exec.execution_provider_fallback_report())
            .is_none(),
        "mixed execution must not retain a whole-session CPU fallback report"
    );
    let report = executor
        .heterogeneous_placement_report()
        .expect("the opt-in executor must expose placement");
    assert!(report.contains("2 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("2 cross-provider transfer(s)"), "{report}");

    executor.warmup(None).unwrap();
    let warmed = executor.cache_stats();
    assert_eq!(
        warmed.entries, 3,
        "each Native region owns one cached kernel"
    );
    assert_eq!(executor.native_regions_mut().count(), 3);
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        vec![-0.0, -2.0, -0.0, -4.0]
    );

    let ran = executor.cache_stats();
    assert_eq!(ran.entries, warmed.entries);
    assert_eq!(ran.misses, warmed.misses);
    assert!(ran.hits + ran.prebind_hits > warmed.hits + warmed.prebind_hits);
    let unbound = executor
        .run_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap();
    assert_eq!(
        unbound[0].as_ref().unwrap().to_vec_f32(),
        [-0., -2., -0., -4.]
    );
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = executor
        .try_capture_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap()
    else {
        panic!("a routed plan cannot install a session graph");
    };
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].node_id, None);
    assert!(executor.replay_device_graph(&mut []).is_err());
}

#[test]
fn strict_cuda_declines_text_before_partition_execution() {
    let graph = string_then_numeric_graph();
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        Arc::new(cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a graph with managed string nodes");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(
        unsupported_nodes.contains("StringConcat"),
        "{unsupported_nodes}"
    );
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );
}

#[test]
fn equal_string_strict_cuda_declines_and_hetero_transfers_only_bool() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 19);
    let lhs = graph.create_named_value("lhs", DataType::String, static_shape([2, 1]));
    let rhs = graph.create_named_value("rhs", DataType::String, static_shape([3]));
    graph.add_input(lhs);
    graph.add_input(rhs);
    let equal = graph.create_named_value("matches", DataType::Bool, static_shape([2, 3]));
    let eq_node = graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(lhs), Some(rhs)],
        vec![equal],
    ));
    let negated = graph.create_named_value("negated", DataType::Bool, static_shape([2, 3]));
    let not_node = graph.insert_node(Node::new(
        NodeId(0),
        "Not",
        vec![Some(equal)],
        vec![negated],
    ));
    graph.add_output(negated);

    // A CUDA-labelled capability oracle: plan only, no driver or GPU needed.
    let mut cuda = AcceleratorEp::new(vec!["Equal", "Not"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let error = crate::session_build::build_with_mode(
        graph.clone(),
        weights(),
        Arc::clone(&cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject Equal with managed strings");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(unsupported_nodes.contains("Equal"), "{unsupported_nodes}");
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cuda,
        },
        cpu_slot(1),
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&eq_node], EpId(1));
    assert_eq!(placed.node_placement[&not_node], EpId(0));
    assert_eq!(placed.transfers.len(), 1);
    assert_eq!(placed.transfers[0].value, equal);
    assert_eq!(placed.transfers[0].from_ep, EpId(1));
    assert_eq!(placed.transfers[0].to_ep, EpId(0));
}

#[test]
fn producerless_string_output_keeps_cuda_nodes_and_declines_strict_cuda() {
    let mut graph = build_chain(&["Neg"]);
    let text = graph.create_named_value("passthrough", DataType::String, static_shape([4]));
    graph.add_input(text);
    graph.add_output(text);
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(&cuda),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg"])),
        },
    ];
    let PlacementDecision::Heterogeneous(placement) =
        classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap()
    else {
        panic!("a CUDA node and a host string output need separate storage");
    };
    assert_eq!(placement.partitions.len(), 1);
    assert_eq!(placement.partitions[0].ep, EpId(0));
    assert!(placement.transfers.is_empty());
    assert!(
        placement_summary(&placement, &graph, &providers)
            .contains("1 producerless string output(s) kept on host")
    );
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        cuda,
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a host string output")
    .to_string();
    assert!(error.contains("graph output 'passthrough'"), "{error}");
    assert!(error.contains("no device representation"), "{error}");
}

fn string_then_numeric_graph() -> Graph {
    let mut graph = build_chain(&["Neg"]);
    graph.set_opset_import(String::new(), 20);
    let input = graph.create_named_value("text", DataType::String, static_shape([4]));
    graph.add_input(input);
    let joined = graph.create_named_value("joined", DataType::String, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![joined],
    ));
    graph.add_output(joined);
    graph
}

#[test]
fn planner_declines_device_string_claims_and_rejects_cross_provider_string_transfer() {
    let mut graph = string_then_numeric_graph();
    let joined = *graph.outputs().last().unwrap();
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    let regex = graph.insert_node(regex);
    graph.add_output(matches);

    // Even an EP whose declared kernel capability accepts a string op cannot
    // claim it on a device with no representation for the operand.
    let mut device = AcceleratorEp::new(vec!["RegexFullMatch", "Neg"]);
    device.device = DeviceId::new(DeviceType::Cuda, 0);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(device),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&regex], EpId(1));
    assert!(placed.transfers.is_empty());

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["RegexFullMatch", "Neg"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat"])),
        },
    ];
    let error = plan(&graph, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("tensor(string) 'joined'"), "{error}");
    assert!(error.contains("crosses EpId(1) -> EpId(0)"), "{error}");
    assert!(matches!(
        classify_ordered_mixed_placement(&graph, &providers, &OnnxLoadLimits::default()),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("tensor(string) 'joined'")
    ));
}

#[test]
fn mixed_string_outputs_stay_host_owned_and_keep_graph_order() {
    let mut graph = string_then_numeric_graph();
    let joined = graph.remove_output(graph.outputs().len() - 1);
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    graph.insert_node(regex);
    let mask = graph.create_named_value("mask", DataType::Float32, static_shape([4]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(matches)], vec![mask]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(mask);
    graph.add_output(joined);

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg", "Cast"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let text = Tensor::from_strings(
        vec![4],
        ["a", "b", "a", ""].into_iter().map(String::from).collect(),
    )
    .unwrap();
    let outputs = executor.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
    assert_eq!(outputs[0].to_vec_f32(), vec![-1.0, -2.0, -3.0, -4.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![1.0, 0.0, 1.0, 0.0]);
    assert_eq!(outputs[2].as_strings().unwrap(), &["aa", "bb", "aa", ""]);
    assert!(outputs[2].device().is_host_accessible());
    assert!(outputs[2].device_ptr().is_null());
}

fn transfer_fixture(graph: &Graph) -> (SessionPlan, Arc<AcceleratorEp>, Arc<AsyncAcceleratorEp>) {
    let mut source = AcceleratorEp::new(vec!["Relu", "Abs"]);
    source.device = DeviceId::cpu();
    let source = Arc::new(source);
    let dest = Arc::new(AsyncAcceleratorEp::new(vec!["Neg", "Add"], Arc::default()));
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: source.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: dest.clone(),
        },
    ];
    let limits = OnnxLoadLimits::default();
    let placement = plan(graph, &providers, &limits).unwrap();
    assert_eq!(placement.partitions.len(), 2);
    let executor = SessionPlan::build(
        placement,
        graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    (executor, source, dest)
}

#[test]
fn region_buffer_loans_complete_once_and_recover_both_sides_of_a_failed_kernel() {
    let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    let retry = Tensor::from_f32(&[4], &[-5., 6., -7., 8.]).unwrap();
    let syncs = || {
        (
            source.syncs.load(Ordering::Relaxed),
            dest.inner.syncs.load(Ordering::Relaxed),
        )
    };
    let _ = executor.run(&[("x", &x)]).unwrap();
    let before = syncs();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [-1., 0., -3., 0.]);
    let after = syncs();
    // One producer completion, one transfer drain, one consumer completion.
    assert_eq!((after.0 - before.0, after.1 - before.1), (1, 2));
    let frees = || dest.inner.frees.load(Ordering::Relaxed);
    let baseline = frees();
    *dest.fault.lock().unwrap() = Some(CopyFault::Consumer);
    let error = executor.run(&[("x", &x)]).unwrap_err();
    assert!(error.to_string().contains("consumer completion"), "{error}");
    assert!(dest.pending.lock().unwrap().is_empty());
    assert_eq!(frees(), baseline);
    let blocked = executor.run(&[("x", &retry)]).unwrap_err();
    assert!(blocked.to_string().contains("quarantined"), "{blocked}");
    assert_eq!(frees(), baseline);
    *dest.fault.lock().unwrap() = None;
    let result = executor.run(&[("x", &retry)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), [0., -6., 0., -8.]);
    assert!(frees() >= baseline + 2);
    assert_eq!(output[0].to_vec_f32(), [-1., 0., -3., 0.]);
}

#[test]
fn async_transfer_failures_retain_both_endpoints_until_retry() {
    let (mut sibling, _, _) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let retry = Tensor::from_f32(&[4], &[7., -6., 5., -4.]).unwrap();
    for fault in [
        CopyFault::Submission,
        CopyFault::Wait,
        CopyFault::Completion,
        CopyFault::Unwind,
    ] {
        let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
        let frees = || {
            (
                source.frees.load(Ordering::Relaxed),
                dest.inner.frees.load(Ordering::Relaxed),
            )
        };
        let baseline = frees();
        *dest.fault.lock().unwrap() = Some(fault);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run(&[("x", &input)])
        }));
        match fault {
            CopyFault::Unwind => assert!(result.is_err()),
            _ => assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("injected")
            ),
        }
        assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
        assert_eq!(dest.pending.lock().unwrap().len(), 1);
        assert_eq!(frees(), baseline, "{fault:?}");
        let error = executor.run(&[("x", &retry)]).unwrap_err();
        assert!(error.to_string().contains("quarantined"), "{error}");
        assert_eq!(dest.pending.lock().unwrap().len(), 1);
        assert_eq!(frees(), baseline);
        assert_eq!(
            sibling.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0., -2., -0., -4.]
        );

        *dest.fault.lock().unwrap() = None;
        let result = executor.run(&[("x", &retry)]).unwrap();
        assert!(dest.pending.lock().unwrap().is_empty());
        assert_eq!(result[0].to_vec_f32(), [-7., -0., -5., -0.]);
        let after = frees();
        assert!(after.0 > baseline.0 && after.1 > baseline.1);
    }
}

#[test]
fn region_capture_awaits_transfer_recovery_before_allowing_eager_retry() {
    let (mut plan, _, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let x = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::Completion);
    assert!(plan.run(&[("x", &x)]).is_err());
    let Err(error) = plan.try_capture_with_device_bindings(&[("x", &x)], &mut []) else {
        panic!("a transfer with unknown completion must block eager retry");
    };
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert!(plan.reset_device_graph().is_err());
    assert_eq!(dest.pending.lock().unwrap().len(), 1);
    *dest.fault.lock().unwrap() = None;
    assert!(!plan.reset_device_graph().unwrap());
    assert!(dest.pending.lock().unwrap().is_empty());
    let drains = dest.drains.load(Ordering::Relaxed);
    assert!(matches!(
        plan.try_capture_with_device_bindings(&[("x", &x)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(dest.drains.load(Ordering::Relaxed), drains);
    assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.; 4]);
}

#[test]
fn async_transfer_teardown_drains_before_releasing_owners() {
    let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let input = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::Wait);
    assert!(executor.run(&[("x", &input)]).is_err());
    assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
    let source_frees = source.frees.load(Ordering::Relaxed);
    let target_frees = dest.inner.frees.load(Ordering::Relaxed);
    *dest.fault.lock().unwrap() = None;
    drop(executor);
    assert_eq!(dest.drains.load(Ordering::Relaxed), 2);
    assert!(dest.pending.lock().unwrap().is_empty());
    assert!(source.frees.load(Ordering::Relaxed) > source_frees);
    assert!(dest.inner.frees.load(Ordering::Relaxed) > target_frees);
}

#[test]
fn async_transfer_batch_keeps_earlier_copies_on_partial_submission() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let b = graph.outputs()[0];
    let a = graph.node(graph.value(b).producer().unwrap()).inputs()[0].unwrap();
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.set_outputs(vec![sum]);
    let (mut executor, source, dest) = transfer_fixture(&graph);
    assert_eq!(executor.routing().unwrap().program.plan.transfers.len(), 2);
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::SecondSubmission);
    let error = executor.run(&[("x", &input)]).unwrap_err();
    assert!(error.to_string().contains("event recording"), "{error}");
    assert_eq!(dest.waits.load(Ordering::Relaxed), 1);
    assert_eq!(dest.pending.lock().unwrap().len(), 2);
    assert_eq!(source.frees.load(Ordering::Relaxed), 0);
    assert_eq!(dest.inner.frees.load(Ordering::Relaxed), 0);
    assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
    *dest.fault.lock().unwrap() = None;
    let result = executor.run(&[("x", &input)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), [2., 0., 6., 0.]);
    // One recovery drain, then one Host visibility boundary for both inputs.
    assert_eq!(dest.drains.load(Ordering::Relaxed), 3);
    assert_eq!(dest.waits.load(Ordering::Relaxed), 3);
}

#[test]
fn async_transfer_only_the_submitting_provider_inherits_stream_order() {
    let private = || {
        let mut ep = AsyncAcceleratorEp::new(vec![], Arc::default());
        ep.inner.device = DeviceId::new(DeviceType::Cuda, 0);
        Arc::new(ep)
    };
    let dest = private();
    let owner: Arc<dyn ExecutionProvider> = dest.clone();
    let other: Arc<dyn ExecutionProvider> = private();
    let cpu = cpu_slot(0).provider;
    let transfer = Transfer {
        value: ValueId(0),
        from_ep: EpId(0),
        to_ep: EpId(1),
        from: cpu.device_id(),
        to: owner.device_id(),
    };
    assert_eq!(owner.device_id(), other.device_id());
    for consumer in [&owner, &other] {
        let mut source = ResidentValue::allocate(DataType::Uint8, vec![4], cpu.clone()).unwrap();
        cpu.copy_from_host(&[1, 2, 3, 4], source.buffer_mut())
            .unwrap();
        let mut values = RegionValues::from([(
            (transfer.value, transfer.from_ep),
            RegionValue::Buffer(source),
        )]);
        let mut recovery = TransferRecovery::default();
        let mut batch = TransferBatch::new(&mut values, &owner, &mut recovery);
        let target = ResidentValue::allocate(DataType::Uint8, vec![4], owner.clone()).unwrap();
        batch.submit(transfer, target, 4).unwrap();
        let initial = dest.drains.load(Ordering::Relaxed);
        batch.before_consumer(consumer).unwrap();
        assert_eq!(
            dest.drains.load(Ordering::Relaxed) - initial,
            usize::from(!Arc::ptr_eq(consumer, &owner))
        );
        // A successful scoped consumer has synchronized its own provider.
        consumer.sync().unwrap();
        batch.completed();
        assert_eq!(dest.drains.load(Ordering::Relaxed), initial + 1);
        assert!(dest.pending.lock().unwrap().is_empty());
    }
}

#[test]
fn async_destination_waits_for_transfer_before_consumer_runs() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let providers = vec![
        async_accel_slot(0, vec!["Relu", "Neg"], Arc::clone(&waits)),
        cpu_slot(1),
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-0.0, -2.0, -0.0, -4.0]);
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the CPU->accelerator copy fence must be awaited exactly once"
    );
}

#[test]
fn control_flow_and_sequence_fail_during_planning() {
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];

    let control_flow = build_chain(&["If"]);
    let error = plan(&control_flow, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("control flow"), "{error}");
    assert!(error.contains("If"), "{error}");

    let sequence = build_chain(&["SequenceEmpty"]);
    let error = plan(&sequence, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("structural container operator"), "{error}");
    assert!(error.contains("SequenceEmpty"), "{error}");
}

#[test]
fn mixed_region_uses_one_live_generation_and_rolls_back_only_the_rejected_build() {
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device_sized.push("Abs");
    provider.audit = Some(audit.clone());
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(provider),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let build = |op| {
        let graph = build_chain(&[op, "Neg"]);
        let plan = plan(&graph, &providers, &limits).unwrap();
        SessionPlan::build(
            plan,
            &graph,
            &weights(),
            &providers,
            &providers[0].provider,
            None,
            &limits,
        )
    };
    let mut live = build("Relu").unwrap();
    let original = audit.compiled.lock().unwrap()[0];
    assert_ne!(original.0, ExecutorInstanceId::UNSCOPED);
    assert_ne!(original.1.get(), 0);
    assert_eq!(
        original.0,
        live.native_regions().next().unwrap().instance_id()
    );
    // The only ports of this one-node region are supplied at invocation.
    assert_eq!(audit.allocations.load(Ordering::Relaxed), 0);
    let error = build("Abs")
        .err()
        .expect("scoped kernel chooses a dynamic output");
    assert!(matches!(
        error,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    assert!(error.to_string().contains("DeviceWorkspace"), "{error}");
    let rejected = audit.compiled.lock().unwrap()[1];
    assert_ne!(rejected.0, original.0);
    assert_ne!(rejected.1, original.1);
    assert_eq!(*audit.drained.lock().unwrap(), [rejected]);
    for values in [[-1., 2., -3., 4.], [1., -3., 2., 5.]] {
        let x = Tensor::from_f32(&[4], &values).unwrap();
        let outputs = live.run(&[("x", &x)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), values.map(|x| -x.max(0.)));
    }
    assert_eq!(*audit.compiled.lock().unwrap(), [original, rejected]);
    drop(live);
    assert_eq!(*audit.drained.lock().unwrap(), [rejected, original]);
}

#[test]
fn assigned_region_does_not_probe_a_second_cuda_factory_before_compilation() {
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::new(DeviceType::Cuda, 0);
    provider.audit = Some(audit.clone());
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(provider),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let graph = build_chain(&["Relu", "Neg"]);
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();
    let initial = executor
        .native_regions()
        .map(|e| e.cache_stats().misses)
        .collect::<Vec<_>>();
    let x = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    let error = executor
        .run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scoped input 'x'")
            && error.contains("synchronous Host access in Native executor 0"),
        "{error}"
    );
    assert!(error.contains("run_host_inputs"), "{error}");
    assert!(
        executor
            .native_regions()
            .map(|e| e.cache_stats().misses)
            .eq(initial)
    );
    let compiled = audit.compiled.lock().unwrap().clone();
    assert_eq!(compiled.len(), 1);
    assert_eq!(
        compiled[0].0,
        executor.native_regions().next().unwrap().instance_id()
    );
    drop(executor);
    assert_eq!(*audit.drained.lock().unwrap(), compiled);
}

#[test]
fn a_private_view_uses_the_region_executor_without_escaping_its_binding() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let transposed =
        graph.create_named_value("transposed", DataType::Float32, static_shape([3, 2]));
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    for (op, input, output) in [
        ("Transpose", x, transposed),
        ("Neg", transposed, negated),
        ("Relu", negated, y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let providers = [accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].outputs, [negated]);
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for values in [[-1., 2., 3., -4., 5., -6.], [7., -8., -9., 10., -11., 12.]] {
        let input = Tensor::from_f32(&[2, 3], &values).unwrap();
        let feeds = [("x", &input)];
        assert_byte_identical(&executor.run(&feeds).unwrap(), &reference(&graph, &feeds));
    }
    graph.add_output(transposed);
    let plan = super::plan(&graph, &providers, &limits).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .err()
    .expect("an escaping view requires a materializing kernel");
    assert!(error.to_string().contains("aliased/view output"), "{error}");
}

#[test]
fn view_producing_kernel_is_rejected_before_partition_execution() {
    let graph = build_chain(&["Transpose"]);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("view-producing boundary must fail closed")
    .to_string();
    assert!(error.contains("Transpose"), "{error}");
    assert!(error.contains("aliased/view output"), "{error}");
}

#[test]
fn transpose_packed_cpu_is_admitted_by_heterogeneous_preflight() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 25);
    let x = graph.create_named_value("x", DataType::Uint2, static_shape([3, 5]));
    let y = graph.create_named_value("y", DataType::Uint2, static_shape([5, 3]));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]));
    graph.add_output(y);
    let providers = vec![cpu_slot(0)];
    let packed = Tensor::from_raw(DataType::Uint2, vec![3, 5], &[0xac, 0xc1, 0x1a, 0xec]).unwrap();
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let outputs = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &packed)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(outputs[0].as_bytes(), &[0xd0, 0xe0, 0xe8, 0x29]);
}

#[test]
fn host_kernel_sized_unique_is_rejected_before_partition_execution() {
    let graph = unique_chain_graph();
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.node_placement
            .values()
            .copied()
            .collect::<HashSet<_>>(),
        HashSet::from([EpId(0), EpId(1)])
    );
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared static shape must not admit runtime-sized Unique")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
    assert!(error.contains("runtime cardinality may differ"), "{error}");
}

#[cfg(feature = "cuda")]
#[test]
fn real_cuda_device_workspace_unique_hits_the_generic_gate() {
    let Ok(mut cuda) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping heterogeneous CUDA Unique gate: CUDA runtime unavailable");
        return;
    };
    ExecutionProvider::initialize(&mut cuda, &EpConfig::default()).unwrap();
    let graph = unique_chain_graph();
    let providers = vec![
        accel_slot(0, vec!["Relu", "Neg"]),
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(cuda),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("real CUDA Unique must hit the kernel-sized output gate")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cuda_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn host_kernel_sized_nms_is_rejected_despite_static_declared_output() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let boxes = graph.create_named_value("boxes", DataType::Float32, static_shape([1, 3, 4]));
    graph.add_input(boxes);
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.add_input(scores);
    let relu_scores =
        graph.create_named_value("relu_scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(scores)],
        vec![relu_scores],
    ));
    let limit = graph.create_named_value("limit", DataType::Int64, static_shape([]));
    graph.set_initializer(limit, inline_i64(&[], &[1]));
    let selected = graph.create_named_value("selected", DataType::Int64, static_shape([3, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "NonMaxSuppression",
        vec![Some(boxes), Some(relu_scores), Some(limit)],
        vec![selected],
    ));
    graph.add_output(selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared [3,3] must not preallocate a data-dependent NMS output")
    .to_string();
    assert!(error.contains("ai.onnx::NonMaxSuppression@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
}

#[test]
fn device_workspace_kernel_sized_policy_hits_the_same_capability_gate() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("test.dynamic", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let dynamic = graph.create_named_value("dynamic", DataType::Float32, static_shape([4]));
    let mut node = Node::new(NodeId(0), "RuntimeSized", vec![Some(x)], vec![dynamic]);
    node.set_domain("test.dynamic");
    graph.insert_node(node);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(dynamic)],
        vec![output],
    ));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Relu"]), device_sized_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("device-workspace runtime cardinality must fail the generic kernel gate")
    .to_string();
    assert!(error.contains("test.dynamic::RuntimeSized@1"), "{error}");
    assert!(error.contains("accel_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn placement_summary_names_the_fallback_op() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let summary = placement_summary(&plan, &graph, &providers);
    assert!(
        summary.contains("Abs"),
        "summary should name Abs: {summary}"
    );
    assert!(
        summary.contains("transfer"),
        "summary should report transfers: {summary}"
    );
}

#[test]
fn guard_disabled_is_a_noop() {
    // With the opt-in flag off, even a genuinely mixed graph is a no-op: the
    // caller's whole-session fallback proceeds unchanged (byte-identical).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, false, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_homogeneous_is_ok() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_mixed_fails_closed() {
    // With the flag on and a genuine split, fail closed with an actionable
    // error naming the fallback op instead of silently dropping the session.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let err = guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default())
        .unwrap_err();
    assert!(matches!(
        err,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    let msg = err.to_string();
    assert!(
        msg.contains("Abs"),
        "error should name the fallback op: {msg}"
    );
    assert!(
        msg.contains("#603"),
        "error should point at the deferred issue: {msg}"
    );
}

#[test]
fn session_lanes_validate_and_rebind_without_device_resources_on_host() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let cpu = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    assert!(cpu.heterogeneous_plan().is_none());
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu", "Neg"]).provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert_eq!(mixed.heterogeneous_plan().unwrap().partitions.len(), 3);
    for mut session in [cpu, mixed] {
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        let expected = session.run(&[("x", &input)]).unwrap();
        {
            let mut lane = session.execution_lane();
            assert!(matches!(
                lane.enable_fixed_sequence_capture(),
                Err(SessionError::HeterogeneousExecutionUnsupported { .. })
            ));
            assert!(lane.run(&[]).is_err());
            assert_byte_identical(&lane.run(&[("x", &input)]).unwrap(), &expected);
            let changed = Tensor::from_f32(&[4], &[7., -5., 3., 0.]).unwrap();
            let outputs = lane
                .run_host_inputs(&[("x", changed.borrow_host().unwrap())])
                .unwrap();
            assert_eq!(outputs[0].to_vec_f32(), [-7., -0., -3., -0.]);
            let scoped = lane
                .run_scoped_host_inputs(&[("x", input.borrow_host().unwrap())])
                .unwrap();
            assert_byte_identical(&scoped, &expected);
            assert!(lane.device.stream.is_none());
            assert!(lane.device.workspace.is_none());
            assert!(lane.device.fixed_sequences.is_none());
        }
        let result = std::thread::spawn(move || session.run(&[("x", &input)]).unwrap())
            .join()
            .unwrap();
        assert_byte_identical(&result, &expected);
    }
}

#[test]
fn mixed_host_views_rebind_without_enabling_capture() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let accelerator: Arc<dyn ExecutionProvider> = Arc::new(AcceleratorEp::new(vec!["Relu", "Neg"]));
    let mut executor = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accelerator,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(executor.heterogeneous_placement_report().is_some());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let view = crate::HostTensorRef::new(DataType::Float32, &[4], input.as_bytes()).unwrap();
    let first = executor.run_host_inputs(&[("x", view)]).unwrap();
    let scoped = executor.run_scoped_host_inputs(&[("x", view)]).unwrap();
    assert_byte_identical(&scoped, &first);
    let next = {
        let changed = Tensor::from_f32(&[4], &[7., -5., 3., 0.]).unwrap();
        executor
            .run_scoped_host_inputs(&[("x", changed.borrow_host().unwrap())])
            .unwrap()
    };
    assert_eq!(first[0].to_vec_f32(), [-0., -2., -0., -4.]);
    assert_eq!(next[0].to_vec_f32(), [-7., -0., -3., -0.]);
    assert!(matches!(
        executor.try_capture_with_device_bindings(&[("x", &input)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(
        executor.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -2., -0., -4.]
    );
}

#[test]
fn logical_child_mixed_execution_preserves_outputs_but_invalidates_parent_portability() {
    let graph = build_chain(&["Relu", "Abs"]);
    let input = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &input)];
    let expected = reference(&graph, &inputs);
    let (mut child, parent_inventory) =
        crate::session_build::build_logical_child_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu"]).provider,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
    let report = child.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert_eq!(
        child.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    let child_error = child.into_control_flow_child().err().unwrap().to_string();
    assert!(
        child_error.contains("identical provider instance"),
        "{child_error}"
    );
    let error = parent_inventory.unwrap_err().to_string();
    assert!(error.contains("then_branch"), "{error}");
    assert!(
        error.contains("executed across multiple providers"),
        "{error}"
    );
    assert!(
        error.contains("before portable capture or restore"),
        "{error}"
    );
}

#[test]
fn preserved_function_legalization_obeys_shared_load_limits_and_can_retry() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    let error = plan(&graph, &providers, &limits).unwrap_err().to_string();
    assert!(error.contains("expanded_nodes"), "{error}");
    assert_eq!(op_count(&graph, "OuterFusedAddRelu"), 1);
    let planned = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = planned.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
}

#[test]
fn expand_model_function_nodes_inlines_declined_call_and_refreshes_shapes() {
    let mut graph = kept_fused_add_relu_graph(false);
    let call_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "FusedAddRelu").then_some(id))
        .expect("preserved model-local function call");
    assert!(contains_model_function_calls(&graph));

    let changed = expand_model_function_nodes(&mut graph, &[call_id], &OnnxLoadLimits::default())
        .expect("expand declined model-local function node");
    assert!(changed);
    assert!(!contains_model_function_calls(&graph));
    assert_eq!(op_count(&graph, "FusedAddRelu"), 0);
    assert_eq!(op_count(&graph, "Add"), 1);
    assert_eq!(op_count(&graph, "Relu"), 1);

    // Non-function nodes are ignored without mutating the graph.
    let add_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "Add").then_some(id))
        .expect("inlined Add node");
    assert!(
        !expand_model_function_nodes(&mut graph, &[add_id], &OnnxLoadLimits::default()).unwrap()
    );
}

#[test]
fn private_partition_upgrades_keep_transfer_ids_and_source_versions() {
    let mut graph = build_chain(&["Relu", "Abs", "Neg"]);
    graph.ir_version = Some(9);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let feeds = [("x", &x)];
    let expected = reference(&graph, &feeds);
    for conversion in [
        crate::OpsetConversionPolicy::Auto,
        crate::OpsetConversionPolicy::None,
    ] {
        let plan = plan(&graph, &providers, &limits).unwrap();
        let mut exec = SessionPlan::build_with_logging(
            plan,
            &graph,
            &weights(),
            &providers,
            &providers[0].provider,
            None,
            false,
            crate::PreparationOptions {
                conversion,
                ..Default::default()
            },
            &limits,
            None,
            None,
        )
        .unwrap();
        assert_eq!(exec.graph().opset_import(""), Some(17));
        assert_eq!(exec.routing().unwrap().program.steps.len(), 3);
        for partition in &exec.routing().unwrap().program.steps {
            let RegionTarget::Native(index) = &partition.runner else {
                panic!("expected an ordinary partition executor");
            };
            let candidate = exec.native_regions().as_slice()[index.0].graph();
            let version = if partition.ep == EpId(1) { 29 } else { 17 };
            assert_eq!(candidate.opset_import(""), Some(version));
            assert_eq!(candidate.ir_version, Some(9));
        }
        assert_byte_identical(&exec.run(&feeds).unwrap(), &expected);
        assert_eq!(exec.routing().unwrap().last_transfer_count, 2);
    }
}

fn two_region_session(graph: &Graph, providers: [ProviderPlacement; 2]) -> crate::InferenceSession {
    let parts = graph
        .nodes()
        .iter()
        .zip(&providers)
        .map(|((id, node), provider)| {
            partition_from_offer(
                provider,
                SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: None,
                },
            )
        })
        .collect();
    let plan = plan_selected_regions(graph.clone(), false, parts).unwrap();
    let regions = SessionPlan::build(
        plan,
        graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    crate::InferenceSession::from_region_plan(regions)
}

#[test]
fn scoped_device_admission_checks_direct_readers_before_a_host_prefix() {
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let views = [("x", input.borrow_host().unwrap())];
    for reads_input in [true, false] {
        let mut graph = build_chain(&["Relu"]);
        let middle = graph.outputs()[0];
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let mut inputs = vec![Some(middle)];
        if reads_input {
            inputs.push(Some(graph.inputs()[0]));
        }
        let op = if reads_input { "Add" } else { "Neg" };
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![y]));
        graph.set_outputs(vec![y]);
        // Stop at the transfer boundary. The CPU-backed fixture cannot
        // execute a kernel on the private destination.
        let mut device = AsyncAcceleratorEp::new(vec![op], Arc::default());
        device.inner.device = DeviceId::new(DeviceType::Cuda, 0);
        *device.fault.lock().unwrap() = Some(CopyFault::Submission);
        let device = Arc::new(device);
        let slot = ProviderPlacement {
            ep: EpId(1),
            provider: device.clone(),
        };
        let mut session = two_region_session(&graph, [cpu_slot(0), slot]);
        let before = session.exec.cache_stats();
        let error = session
            .run_scoped_host_inputs(&views)
            .unwrap_err()
            .to_string();
        if reads_input {
            assert!(
                error.contains("scoped input 'x'") && error.contains("Native executor 1"),
                "{error}"
            );
            assert_eq!(session.exec.cache_stats().misses, before.misses);
            assert!(device.pending.lock().unwrap().is_empty());
        } else {
            assert!(error.contains("event recording failure"), "{error}");
            let expected = Tensor::from_f32(&[4], &[0., 2., 0., 4.]).unwrap();
            assert_eq!(device.pending.lock().unwrap()[0].0, expected.as_bytes());
        }
        *device.fault.lock().unwrap() = None;
    }
}

#[test]
fn region_inventory_refuses_unknown_suffix_before_lending_a_mutable_prefix() {
    let graph = build_chain(&["RandomUniformLike", "Neg"]);
    let mut session = two_region_session(&graph, [cpu_slot(0), accel_slot(1, vec!["Neg"])]);
    for error in [
        session.visit_initial_node_execution_states(|_, _| panic!("partial initial inventory")),
        session.visit_node_execution_states(|_, _| panic!("partial live inventory")),
    ] {
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("Native executor 1")
                && error.contains("no portable semantic-state inventory"),
            "{error}"
        );
    }
    let input = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    session.run(&[("x", &input)]).unwrap();
}

#[test]
fn region_node_state_restores_colliding_local_ids_in_source_order() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let [x, a, b] = ["x", "a", "b"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.add_input(x);
    // Both executors see local node zero. The producer runs first despite
    // its larger source ID, and both streams must survive independently.
    for (input, output, seed) in [(a, b, 27.), (x, a, 42.)] {
        let mut node = Node::new(
            NodeId(0),
            "RandomUniformLike",
            vec![Some(input)],
            vec![output],
        );
        node.attributes
            .insert("seed".into(), Attribute::Float(seed));
        graph.insert_node(node);
    }
    graph.set_outputs(vec![a, b]);
    let mut split = two_region_session(&graph, [cpu_slot(0), cpu_slot(1)]);
    let mut direct = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(cpu_slot(0).provider)
        .build()
        .unwrap();
    let capture = |session: &mut crate::InferenceSession, initial| {
        let mut states = Vec::new();
        let mut save = |path: &crate::NodeExecutionStatePath,
                        state: &dyn nxrt_ep_api::NodeRunState|
         -> crate::NodeStateVisitResult {
            let mut payload = vec![0; state.portable_len()];
            state.write_portable(&mut payload)?;
            states.push((path.clone(), state.portable_schema(), payload));
            Ok(())
        };
        if initial {
            session
                .visit_initial_node_execution_states(&mut save)
                .unwrap();
        } else {
            session.visit_node_execution_states(&mut save).unwrap();
        }
        states
    };
    let input = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    let run = |session: &mut crate::InferenceSession| session.run(&[("x", &input)]).unwrap();
    let initial = capture(&mut direct, true);
    assert_eq!(initial.len(), 2);
    assert_eq!(initial[0].0.node, NodeId(0));
    assert_eq!(initial[1].0.node, NodeId(1));
    assert_eq!(capture(&mut split, false), initial);
    assert!(
        split
            .exec
            .require_stateless_regions()
            .unwrap_err()
            .to_string()
            .contains("implicit node state")
    );
    let error = split.enable_verify_sibling().unwrap_err();
    assert!(error.to_string().contains("implicit node state"), "{error}");
    assert!(!split.verify_sibling_ready());
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = split
        .try_capture_with_device_bindings(&[("x", &input)], &mut [])
        .unwrap()
    else {
        panic!("routed random generators require eager execution");
    };
    assert!(report.entries[0].reason.contains("per-call binding"));
    assert!(!split.reset_device_graph().unwrap());
    assert_eq!(capture(&mut split, false), initial);
    let first = run(&mut split);
    assert_ne!(first[0].as_bytes(), first[1].as_bytes());
    assert_eq!(capture(&mut direct, false), initial);
    assert_byte_identical(&first, &run(&mut direct));
    let saved = capture(&mut direct, false);
    assert_ne!(saved, initial);
    assert_eq!(capture(&mut split, true), initial);
    assert_eq!(capture(&mut split, false), saved);
    let second = run(&mut direct);
    assert_byte_identical(&run(&mut split), &second);
    for (snapshot, expected) in [(&saved, &second), (&initial, &first)] {
        let mut entries = snapshot.iter();
        split
            .visit_node_execution_states(|path, state| {
                let (id, schema, payload) = entries.next().unwrap();
                assert_eq!(path, id);
                assert_eq!(state.portable_schema(), *schema);
                state.restore_portable(payload)?;
                Ok(())
            })
            .unwrap();
        assert!(entries.next().is_none());
        assert_byte_identical(&run(&mut split), expected);
    }
}

#[test]
fn region_node_state_rejects_reused_slots_without_source_results() {
    let graph = build_chain(&["RandomUniformLike", "RandomUniformLike"]);
    let mut split = two_region_session(&graph, [cpu_slot(0), cpu_slot(1)]);
    let (routes, _) = split.exec.routed_mut().unwrap();
    Arc::get_mut(&mut routes.program).unwrap().plan.partitions[1].nodes[0] = NodeId(0);
    for error in [
        split.visit_initial_node_execution_states(|_, _| panic!("partial initial inventory")),
        split.visit_node_execution_states(|_, _| panic!("partial live inventory")),
    ] {
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("Native executor 1") && error.contains("no proven source"),
            "{error}"
        );
    }
}

#[test]
fn extracted_partitions_keep_port_order_and_model_metadata() {
    let mut graph = build_chain(&["Relu"]);
    let x = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![y]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
    graph.set_outputs(vec![z, y]);
    nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8.stamp_model_metadata(&mut graph);
    let providers = vec![accel_slot(0, vec!["Abs", "Neg"]), cpu_slot(1)];
    let placement = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let partition = placement
        .partitions
        .iter()
        .find(|partition| partition.ep == EpId(0))
        .unwrap();
    assert_eq!(partition.outputs, [y, z]);
    let extraction = extract_subgraph(&graph, partition);
    assert_eq!(extraction.output_values, [y, z]);
    let extracted = &extraction.graph;
    let output_names: Vec<_> = extracted
        .outputs()
        .iter()
        .map(|&id| extracted.value(id).name.as_deref().unwrap())
        .collect();
    assert_eq!(
        output_names,
        [subgraph_value_name(y), subgraph_value_name(z)]
    );
    assert_eq!(
        nxrt_ir::packed_arithmetic::ArithmeticPreference::from_model_metadata(
            &extraction.graph.model_metadata_props
        )
        .unwrap(),
        nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8
    );
}

#[test]
fn mixed_host_output_uses_terminal_owner_and_preserves_unbound_order() {
    use crate::{ExternalTensorBinding, InferenceSession};
    let mut graph = build_chain(&["Relu", "Neg"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    let relu = graph.node(graph.value(y).producer().unwrap()).inputs()[0].unwrap();
    graph.set_outputs(vec![y, x, relu, x, y, relu]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let regions = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let mut session = InferenceSession::from_region_plan(regions);
    let mut out = Tensor::from_f32(&[4], &[99.; 4]).unwrap();
    let address = out.as_bytes().as_ptr();
    let mut second = Tensor::from_f32(&[4], &[77.; 4]).unwrap();
    let mut wrong = Tensor::from_f32(&[2], &[3.; 2]).unwrap();
    let input = Tensor::from_f32(&[4], &[-2., 1., 0., 4.]).unwrap();
    let mut run = |feeds: &[(&str, &Tensor)], bindings: &mut [ExternalTensorBinding<'_>]| {
        // SAFETY: independent exclusive Host tensors and synchronous CPU kernels.
        unsafe {
            session.run_with_external_tensor_bindings(crate::RegionInputs::Tensors(feeds), bindings)
        }
    };
    for (mut rejected, reason) in [
        (
            ExternalTensorBinding::output_host("t0", &mut second),
            "consuming region",
        ),
        (
            ExternalTensorBinding::output_host("t1", &mut wrong),
            "expects",
        ),
    ] {
        let error = run(&[("x", &input)], std::slice::from_mut(&mut rejected)).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
    assert_eq!(second.to_vec_f32(), [77.; 4]);
    let error = run(
        &[("x", &input)],
        &mut [
            ExternalTensorBinding::output_host("t1", &mut out),
            ExternalTensorBinding::output_host("t1", &mut second),
        ],
    )
    .unwrap_err();
    assert!(error.to_string().contains("duplicate"), "{error}");
    let error = run(
        &[],
        &mut [ExternalTensorBinding::output_host("t1", &mut out)],
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("missing required graph input"),
        "{error}"
    );
    assert_eq!(out.to_vec_f32(), [99.; 4]);
    for values in [[-2., 1., 0., 4.], [5., -7., 3., -1.]] {
        let input = Tensor::from_f32(&[4], &values).unwrap();
        let (outputs, stats) = run(
            &[("x", &input)],
            &mut [ExternalTensorBinding::output_host("t1", &mut out)],
        )
        .unwrap();
        assert_eq!(stats, [crate::DeviceBindingTransferStats::default()]);
        assert_eq!(outputs.len(), 6);
        assert!(outputs[0].is_none() && outputs[4].is_none());
        assert_eq!(out.as_bytes().as_ptr(), address);
        assert_eq!(out.to_vec_f32(), values.map(|v| -v.max(0.)));
        for i in [1, 3] {
            assert_eq!(outputs[i].as_ref().unwrap().to_vec_f32(), values);
        }
        for i in [2, 5] {
            assert_eq!(
                outputs[i].as_ref().unwrap().to_vec_f32(),
                values.map(|v| v.max(0.))
            );
        }
    }
}

#[test]
fn mixed_host_alias_rejects_cross_region_mutation_before_dispatch() {
    let graph = build_chain(&["Relu", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let mut regions = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let initial = regions
        .native_regions()
        .map(|region| region.cache_stats().misses)
        .collect::<Vec<_>>();
    let mut state = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    assert!(
        regions
            .routing()
            .unwrap()
            .host_alias_writer(regions.native_regions().as_slice(), "x", "t1", "x")
            .is_none()
    );
    let binding = crate::ExternalTensorBinding::alias_host("x", "t1", &mut state);
    // SAFETY: exclusive synchronous Host state. The requested writer is
    // distinct from the reader and must be rejected during admission.
    let error = unsafe { regions.run_external(RegionInputs::Tensors(&[]), &mut [binding], None) }
        .unwrap_err();
    assert!(error.to_string().contains("read exclusively"), "{error}");
    assert_eq!(state.to_vec_f32(), [3.; 4]);
    assert!(
        regions
            .native_regions()
            .map(|region| region.cache_stats().misses)
            .eq(initial)
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn deferred_region_provider(
    path: std::path::PathBuf,
    profile: &str,
) -> (
    Arc<crate::PluginExecutionProvider>,
    Arc<nxrt_memory_governor::LeaseLedger>,
    impl Fn() -> [usize; 4],
) {
    use crate::{
        PluginExecutionProvider,
        plugin_interop::{PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec},
    };
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
    let memory =
        GovernedDeviceMemory::new(7, Arc::new(LedgerGovernor::new(ledger.clone()))).unwrap();
    // SAFETY: this test owns the fixture. Its callback synchronously
    // writes four counts and cannot outlive the library.
    let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats = move || {
        let mut counts = [0; 4];
        unsafe {
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_append_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        counts
    };
    // SAFETY: the local fixture completes writes before returning or at
    // Flush and certifies ordered dispatch only for its scratch-free stream.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some(
                if profile == "symbolic" {
                    "ordered"
                } else {
                    profile
                }
                .into(),
            ),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Governed(memory),
            if profile == "symbolic" {
                PluginDeviceGeometry::Symbolic
            } else {
                PluginDeviceGeometry::Static
            },
        )
    }
    .unwrap();
    let provider = Arc::new(
        PluginExecutionProvider::new(spec, Arc::new(CpuExecutionProvider::new().unwrap())).unwrap(),
    );
    (provider, ledger, stats)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn deferred_region_session(
    path: std::path::PathBuf,
    profile: &str,
    host_reads_y: bool,
) -> (
    crate::InferenceSession,
    Arc<nxrt_memory_governor::LeaseLedger>,
    impl Fn() -> [usize; 4],
) {
    use crate::InferenceSession;
    let (provider, ledger, stats) = deferred_region_provider(path, profile);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, a, y, b, z] = ["x", "a", "y", "b", "z"]
        .map(|n| graph.create_named_value(n, DataType::Float32, static_shape([1])));
    let idx = graph.create_named_value("idx", DataType::Int64, static_shape([1]));
    graph.set_inputs(vec![x, a, idx]);
    graph.set_outputs(vec![z, y, b]);
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(x)], vec![y]);
    node.set_domain("fixture");
    let writer = graph.insert_node(node);
    let independent = graph.insert_node(Node::new(
        NodeId(1),
        "Gather",
        vec![Some(a), Some(idx)],
        vec![b],
    ));
    let addend = if host_reads_y {
        y
    } else {
        let past = graph.create_named_value("past", DataType::Float32, static_shape([1]));
        graph.add_input(past);
        past
    };
    let dependent = graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(addend), Some(b)],
        vec![z],
    ));
    let limits = OnnxLoadLimits::default();
    let weights = Arc::new(WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let offers = vec![
        SourceRegionClaim {
            node_ids: vec![independent],
            input_values: vec![a, idx],
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![dependent],
            input_values: vec![addend, b],
            output_values: vec![z],
            lowered_work: None,
        },
    ];
    // SAFETY: the image owns one immutable ComputeInfo for this exact writer.
    let session = unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host,
            offers,
            provider,
            Some(&[&[writer]]),
            64 << 10,
            &limits,
        )
    }
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|p| p.nodes[0])
            .collect::<Vec<_>>(),
        [writer, independent, dependent]
    );
    let Some(execution) = session.exec.routing() else {
        panic!("expected the Device writer and two Host regions");
    };
    let device = plan.partitions[0].ep;
    let host = plan.partitions[2].ep;
    let published = if host_reads_y { host } else { device };
    if !host_reads_y {
        let RegionTarget::Device(writer) = &execution.program.steps[0].runner else {
            panic!("expected the ordered Device fixture");
        };
        assert_eq!(writer.independent_cpu, 2);
    }
    assert_eq!(
        execution.program.outputs[1],
        OutputSlot::Resident(y, published)
    );
    assert_eq!(
        execution.program.steps[0].release_after,
        [RegionRelease::Upload(x, device)]
    );
    assert!(execution.program.steps[1].release_after.is_empty());
    if host_reads_y {
        // The Host mirror serves both the Add and publication.
        assert_eq!(
            execution.program.steps[2].release_after,
            [RegionRelease::Resident(y, device)]
        );
    } else {
        assert!(execution.program.steps[2].release_after.is_empty());
    }
    (session, ledger, stats)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn deferred_device_graph() -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, y] =
        ["x", "y"].map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(x)], vec![y]);
    node.set_domain("fixture");
    let writer = graph.insert_node(node);

    (graph, writer)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn deferred_device_host_relu_graph() -> (Graph, [NodeId; 2]) {
    let (mut graph, writer) = deferred_device_graph();
    let deferred = graph.outputs()[0];
    let y = graph.create_named_value("relu", DataType::Float32, static_shape([1]));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(deferred)], vec![y]));
    graph.set_outputs(vec![y]);
    (graph, [writer, relu])
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_device_region_forwards_unpublished_outputs_across_certified_queues() {
    use nxrt_ep_api::abi::{DeviceDispatchInput, PluginOutputDisposition};
    use nxrt_memory_api::Tier;

    for profile in ["ordered", "queues"] {
        let label = format!("queue-edge-{profile}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (provider, ledger, stats) = deferred_region_provider(path, profile);
        let (graph, _) = deferred_device_graph();
        let session = crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider)
            .build()
            .unwrap();
        let invocation = session
            .prepare_resident_invocation(&[PluginOutputDisposition::Resident])
            .unwrap();
        let producer = invocation.open_device_stream().unwrap();
        let consumer = invocation.open_device_stream().unwrap();
        for (x, cancel) in [(3f32, false), (4., true), (-7., false)] {
            if cancel && profile != "queues" {
                continue;
            }
            let seed = invocation.upload_input(0, &x.to_ne_bytes(), None).unwrap();
            let mut calls = [
                invocation
                    .prepare_bound_dispatch(
                        &producer,
                        &[&seed],
                        &mut vec![producer.allocate(4).unwrap()],
                        &mut vec![],
                        None,
                    )
                    .unwrap(),
                invocation
                    .prepare_sequence_dispatch(
                        &consumer,
                        &[DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }],
                        &mut vec![consumer.allocate(4).unwrap()],
                        &mut vec![],
                        None,
                    )
                    .unwrap(),
            ];
            let before = stats();
            if cancel {
                let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = producer.run_certified_dispatches_during(&mut calls, || {
                        panic!("independent Host work cancelled");
                    });
                }));
                assert!(unwind.is_err());
                producer.ensure_idle().unwrap();
                assert_eq!(stats(), before);
                assert_eq!(ledger.used(Tier::Device), 4, "only the seed remains");
                continue;
            }
            let results = producer.run_certified_dispatches(&mut calls);
            assert_eq!(
                stats(),
                before,
                "the edge allocates and copies no tensor payloads"
            );
            if profile == "ordered" {
                let error = results.err().unwrap().to_string();
                assert!(error.contains("certified queue transition"), "{error}");
                let result = calls[0].enqueue().unwrap().finish().unwrap();
                assert_eq!(
                    producer.readback(&result[0]).unwrap(),
                    (x + 1.).to_ne_bytes()
                );
            } else {
                let results = results.unwrap();
                assert_eq!(
                    consumer.readback(&results[1].outputs[0]).unwrap(),
                    (x + 2.).to_ne_bytes()
                );
                assert_eq!(
                    producer.readback(&results[0].outputs[0]).unwrap(),
                    (x + 1.).to_ne_bytes()
                );
            }
        }
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_provider_owned_factory_only_probes_for_uncovered_nodes() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
        PluginOutputDisposition, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    for (profile, ordinal, suffix, hetero_enabled, ordered_selection, scoped) in [
        ("ordered", 7, None, false, false, false),
        ("ordered", 6, None, false, false, false),
        ("fail-compile", 7, None, false, false, false),
        ("duplicate-claim", 7, None, false, false, false),
        ("ordered", 7, Some("Relu"), false, false, false),
        ("ordered", 7, Some("Relu"), true, false, false),
        ("ordered", 7, Some("Deferred"), false, false, false),
        ("ordered", 7, Some("Deferred"), true, false, false),
        ("ordered", 7, None, false, true, false),
        ("ordered", 7, Some("Deferred"), false, true, false),
        ("ordered", 7, Some("Deferred"), true, true, false),
        ("ordered", 7, Some("Deferred"), false, true, true),
        ("ordered", 7, Some("Relu"), false, true, false),
        ("ordered", 7, Some("Relu"), true, true, false),
        ("ordered", 6, Some("Deferred"), false, true, false),
        ("fail-compile", 7, Some("Deferred"), true, true, false),
        ("no-free-memory", 7, Some("Deferred"), false, false, false),
        ("no-free-memory", 7, Some("Deferred"), true, true, false),
    ] {
        let label = format!(
            "provider-owned-{profile}-{ordinal}-{hetero_enabled}-{ordered_selection}-{scoped}-{}",
            suffix.unwrap_or("root")
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        // SAFETY: this test owns the image and keeps the counter function
        // borrowed only until its library is dropped.
        let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
        let probes =
            unsafe { fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_memory_probes\0") }
                .unwrap();
        // SAFETY: the fixture owns its allocations, uses the supplied stream
        // and completes each Deferred call on Flush.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path,
                Some(profile.into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
        }
        .unwrap();
        let memory = if scoped {
            let manager = ProcessMemoryManager::new().unwrap();
            let ledger = LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1 << 20, 0);
            CpuMemoryResources::default()
                .with_buffer_memory(
                    CpuBufferMemory::governed(&manager, Arc::new(LedgerGovernor::new(ledger)))
                        .unwrap(),
                )
                .unwrap()
        } else {
            CpuMemoryResources::default()
        };
        let scoped_primary = scoped.then(|| {
            let mut primary = AcceleratorEp::new(vec![]);
            primary.inner =
                CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
            primary.host_compiler_forks = Some(Default::default());
            Arc::new(primary)
        });
        let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap());
        let resources = scoped.then(|| {
            Arc::new(
                ExecutionResources::new(cpu.resource_domain().unwrap().clone(), vec![]).unwrap(),
            )
        });
        let device = Arc::new(
            crate::PluginExecutionProvider::new(spec, cpu.clone())
                .unwrap()
                .prefer_probed_mixed_device_placement(ordinal),
        );
        let (mut graph, writer) = deferred_device_graph();
        if let Some(op) = suffix {
            let y = graph.outputs()[0];
            let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
            let mut node = Node::new(NodeId(0), op, vec![Some(y)], vec![z]);
            if op == "Deferred" {
                node.set_domain("fixture");
            }
            graph.insert_node(node);
            graph.set_outputs(vec![z]);
        }
        let next_candidate = if ordered_selection && profile == "no-free-memory" {
            let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
                "provider-owned-next-device",
                "plugin_ordered_regions.c",
            );
            let (provider, _, _) = deferred_region_provider(path, "dynamic");
            Some((
                dir,
                Arc::new(provider.with_mixed_device_placement(8).unwrap()),
            ))
        } else {
            None
        };
        let mut order = if let Some(primary) = scoped_primary {
            crate::ExecutionProviderOrder::new(primary).then(device)
        } else if ordered_selection {
            crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
                .then(Arc::new(AcceleratorEp::new(vec![])))
                .then(device)
        } else {
            crate::ExecutionProviderOrder::new(device)
        };
        if let Some((_, provider)) = &next_candidate {
            order = order.then(provider.clone());
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            order,
            false,
            hetero_enabled,
            None,
            resources,
            &OnnxLoadLimits::default(),
        )
        .map(crate::InferenceSession::from_region_plan);
        // SAFETY: the fixture synchronously fills three counters in this array.
        let mut counts = [0usize; 3];
        unsafe {
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        if profile == "duplicate-claim" {
            let error = built.err().expect("malformed membership must fail");
            assert!(
                matches!(
                    error,
                    SessionError::Ep(EpError::KernelFailed(ref reason))
                        if reason.contains("repeats source node")
                ),
                "{error}"
            );
            assert_eq!(counts, [1, 1, 0]);
            assert_eq!(unsafe { probes() }, 0);
            continue;
        }
        if suffix.is_none() {
            assert_eq!(counts, [1, 1, 1], "one factory, capability and Compile");
        }
        assert_eq!(
            unsafe { probes() },
            usize::from(suffix.is_some() && !scoped),
            "{label}"
        );
        if scoped {
            let error = built
                .err()
                .expect("the caller scope forbids factory replacement");
            assert!(
                matches!(error, SessionError::OrderedProviderDeclined { .. }),
                "{label}: {error}"
            );
            assert_eq!(counts, [1, 1, 0], "{label}");
            continue;
        }
        if ordinal != 7 && suffix.is_some() {
            let error = built
                .err()
                .expect("an operational probe failure must propagate");
            assert!(
                matches!(&error, SessionError::ExecutionProviderUnavailable(reason)
                if reason.contains("could not fund Device regions on ordinal 6")),
                "{label}: {error}"
            );
            assert_eq!(counts[2], 0);
            continue;
        }
        if profile == "no-free-memory" {
            assert_eq!(counts[2], 0, "an unfunded retry must not Compile");
            if ordered_selection {
                let mut session = built.unwrap();
                let plan = session.heterogeneous_plan().unwrap();
                assert_eq!(plan.partitions.len(), 2);
                assert!(
                    plan.partitions
                        .iter()
                        .all(|region| region.ep == EpId(3) && region.is_compiled_device())
                );
                let input = Tensor::from_f32(&[1], &[5.]).unwrap();
                assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [7.]);
            } else {
                assert!(matches!(
                    built,
                    Err(SessionError::ExecutionProviderUnavailable(reason))
                        if reason.contains("no free memory on Device ordinal 7")
                ));
            }
            continue;
        }
        if suffix == Some("Relu") && (!hetero_enabled || ordered_selection) {
            if ordered_selection {
                let error = built
                    .err()
                    .expect("the ordered retry cannot use Host completion");
                // With mixed placement enabled, the subsequent compatibility
                // search reports the unclaimed source op.
                let expected = if hetero_enabled {
                    matches!(error, SessionError::UnsupportedOp { .. })
                } else {
                    matches!(error, SessionError::OrderedProviderDeclined { .. })
                };
                assert!(expected, "{label}: {error}");
            } else {
                assert!(matches!(
                    built,
                    Err(SessionError::Optimize(
                        nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                    ))
                ));
            }
            assert_eq!(
                counts[2], 0,
                "an incomplete Device-only cover never compiles"
            );
        } else if ordinal != 7 || profile == "fail-compile" {
            let error = built
                .err()
                .expect("bad ordinal and failed Compile must propagate");
            let expected = if ordinal != 7 {
                "different Device ordinal"
            } else {
                "injected Deferred Compile failure"
            };
            assert!(error.to_string().contains(expected), "{error}");
        } else {
            let mut session = built.unwrap();
            let plan = session.heterogeneous_plan().unwrap();
            assert_eq!(plan.partitions.len(), 1 + usize::from(suffix.is_some()));
            assert_eq!(plan.partitions[0].nodes, [writer]);
            assert_eq!(
                plan.partitions[0].device,
                DeviceId::new(DeviceType::Custom(42), 7)
            );
            if suffix == Some("Deferred") {
                assert_eq!(counts[2], 2);
                assert!(plan.partitions.iter().all(Partition::is_compiled_device));
                assert!(plan.transfers.is_empty());
            }
            if ordered_selection {
                assert!(plan.partitions.iter().all(|region| region.ep == EpId(2)));
            }
            let value = if suffix == Some("Deferred") { -4. } else { -3. };
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            let direct = session.prepare_resident_invocation(&[PluginOutputDisposition::Host]);
            if suffix.is_some() {
                assert!(direct.is_err(), "a suffix cannot be skipped");
            } else {
                use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput};
                let result = direct
                    .unwrap()
                    .run(vec![PluginDeviceInput::Host(input.as_bytes())], None)
                    .unwrap();
                let [PluginDeviceOutput::Host(bytes)] = result.as_slice() else {
                    panic!("expected one explicit readback");
                };
                assert_eq!(&bytes[..], &(-2.0f32).to_ne_bytes());
            }
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [match suffix {
                    Some("Relu") => 0.,
                    _ => -2.,
                }]
            );
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn strict_device_verifies_retained_functions_before_compiling_a_source_region() {
    use crate::plugin_interop::PluginOutputDisposition;
    use nxrt_ir::{dequantize_packed::Format, gguf_functions};
    let graph = |tamper: bool| {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        g.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 32]));
        let w = g.create_named_value("packed", DataType::Uint8, static_shape([34]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 1]));
        g.add_input(x);
        g.add_output(y);
        let mut bytes = vec![0, 0x3c];
        bytes.extend([2; 32]);
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![34],
                bytes,
            ))),
        );
        let f = gguf_functions::packed_mul_mat(Format::Q8_0, 1, 32).unwrap();
        let mut node = Node::new(NodeId(0), &f.name, vec![Some(x), Some(w)], vec![y]);
        node.set_domain(&f.domain);
        node.overload.clone_from(&f.overload);
        node.version = Some(gguf_functions::VERSION);
        let id = g.insert_node(node);
        let mut body = f.clone();
        if tamper {
            body.node.last_mut().unwrap().output[0] = "product".into();
            body.node.push(onnx::NodeProto {
                op_type: "Identity".into(),
                input: vec!["product".into()],
                output: vec!["Y".into()],
                ..Default::default()
            });
        }
        let mut function =
            nxrt_loader::build_model_function(&body, Some(12), Arc::from([])).unwrap();
        function.declaration = f;
        g.model_functions.insert(function.key(), function);
        (g, id)
    };
    // The base image has the same capability and Compile callbacks but
    // no retention hook. A loader-verified tag must not grant permission.
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("no-retention");
    let (provider, _, stats) = deferred_region_provider(path, "ordered");
    let (mut source, id) = graph(false);
    source.refresh_model_function_specializations();
    assert!(source.node(id).verified_function_specialization().is_some());
    let error = crate::InferenceSession::builder()
        .model_graph(source, Default::default())
        .execution_provider(provider)
        .build()
        .err()
        .expect("missing retention hook");
    assert!(
        error
            .to_string()
            .contains("verified canonical packed operation"),
        "{error}"
    );
    assert_eq!(stats()[3], 0);
    for profile in ["ordered", "symbolic"] {
        let label = format!("retained-projection-{profile}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (provider, _, stats) = deferred_region_provider(path, profile);
        let build = |g| {
            crate::InferenceSession::builder()
                .model_graph(g, Default::default())
                .execution_provider(provider.clone())
                .build()
        };
        let error = build(graph(true).0)
            .err()
            .expect("mismatched function body");
        assert!(
            error
                .to_string()
                .contains("verified canonical packed operation"),
            "{error}"
        );
        assert_eq!(stats()[3], 0);
        let (g, id) = graph(false);
        let mut session = build(g).unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(plan.partitions[0].nodes, [id]);
        assert!(plan.transfers.is_empty());
        assert_eq!(session.inputs().len(), 1);
        let source = provider.resident_program_source(&session).unwrap();
        assert_eq!(source.initializers().len(), 1);
        assert_eq!(source.node(id).op_type, gguf_functions::PACKED_MUL_MAT);
        assert!(!source.node(id).has_runtime_artifact());
        let invocation = session
            .prepare_resident_invocation(&[PluginOutputDisposition::Host])
            .unwrap();
        assert_eq!(invocation.requires_extents(), profile == "symbolic");
        let mut lane = session.execution_lane();
        for value in [1., -2.] {
            let x = Tensor::from_f32(&[1, 32], &[value; 32]).unwrap();
            assert_eq!(
                lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [64. * value]
            );
        }
        assert_eq!(&stats()[1..], &[256, 8, 1]);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_symbolic_device_binds_current_rows_before_upload() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-symbolic",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "symbolic");
    let (mut graph, writer) = deferred_device_graph();
    let rows = nxrt_ir::Dim::Symbolic(graph.intern_symbol("rows"));
    for id in [graph.inputs()[0], graph.outputs()[0]] {
        graph.value_mut(id).set_shape(vec![rows]);
    }
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider)
        .build()
        .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.transfers.is_empty());
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut previous = None;
    for (i, n) in [2, 2, 1, 1, 3].into_iter().enumerate() {
        let mut data = vec![i as f32 + 2.; n];
        let x = Tensor::from_f32(&[n], &data).unwrap();
        let y = if i % 2 == 1 {
            lane.run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
                .unwrap()
        } else {
            lane.run(&[("x", &x)]).unwrap()
        };
        data[0] += 1.;
        assert_eq!(&y[0].shape[..], &[n]);
        assert_eq!(y[0].to_vec_f32(), data);
        assert_eq!(lane.captured_device_sequence_count(), 0);
        let allocations = stats()[0];
        if let Some((last, count)) = previous
            && last == n
        {
            assert_eq!(allocations, count);
        }
        previous = Some((n, allocations));
    }
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (36, 36));
    assert_eq!(after[3], 1);
    // A zero-size output cannot be published. Resolve it before uploading.
    let x = Tensor::from_f32(&[0], &[]).unwrap();
    assert!(lane.run(&[("x", &x)]).is_err());
    assert_eq!(stats(), after);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn routed_verify_retiring_one_recording_keeps_the_other_lane_replaying() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-recordings",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "record", true);
    let before = stats();
    let (mut primary, mut verify) = session.execution_lanes_with_verify().unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &x), ("a", &a), ("idx", &idx)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 5.]);
        assert_eq!(outputs[1].to_vec_f32(), [value + 1.]);
    };
    for lane in [&mut primary, &mut verify] {
        lane.enable_fixed_sequence_capture().unwrap();
    }
    step(&mut primary, 1.);
    step(&mut verify, 9.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(verify.captured_device_sequence_count(), 1);
    let warm = stats();
    assert_eq!(warm[0] - before[0], 4);
    assert_eq!(ledger.used(Tier::Device), 16);
    step(&mut verify, 3.);
    step(&mut primary, 6.);
    assert!(verify.retire_fixed_sequence_capture(0).unwrap());
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    step(&mut primary, 4.);
    drop(verify);
    assert_eq!(ledger.used(Tier::Device), 8);
    step(&mut primary, 7.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    drop(primary);
    assert_eq!(ledger.used(Tier::Device), 0);
    let after = stats();
    assert_eq!(after[0], warm[0]);
    assert_eq!(after[3], before[3]);
    assert_eq!((after[1] - before[1], after[2] - before[2]), (24, 24));
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn declined_verify_recording_keeps_primary_replay_and_allows_explicit_retry() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-recording-decline",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path.clone(), "record", true);
    // SAFETY: this test owns the fixture image. The synchronous callback
    // only changes whether the next recording is admitted.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let allow_recording = |allowed| unsafe {
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_allow_recording\0")
            .unwrap()(u8::from(allowed));
    };
    let recording_stats = || {
        let mut counts = [0; 2];
        // SAFETY: the fixture writes exactly two size_t counts without retaining the slice.
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_recording_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        counts
    };

    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.verify_recording_decline", "test");
    let (mut primary, mut verify) = session.execution_lanes_with_verify().unwrap();
    for lane in [&mut primary, &mut verify] {
        lane.enable_fixed_sequence_capture().unwrap();
    }
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &x), ("a", &a), ("idx", &idx)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 5.]);
        assert_eq!(outputs[1].to_vec_f32(), [value + 1.]);
        outputs
    };

    let primary_snapshot = step(&mut primary, 1.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    allow_recording(false);
    let verify_snapshot = step(&mut verify, 8.);
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(recording_stats(), [1, 1]);
    step(&mut primary, 2.);
    assert_eq!(recording_stats(), [1, 2]);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(ledger.used(Tier::Device), 16);
    let warm = stats();

    allow_recording(true);
    step(&mut verify, 3.);
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(recording_stats(), [1, 2]);
    assert!(verify.request_fixed_sequence_recapture(0).unwrap());
    step(&mut verify, 4.);
    assert_eq!(verify.captured_device_sequence_count(), 1);
    assert_eq!(recording_stats(), [1, 3]);
    step(&mut primary, 5.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(stats()[0], warm[0], "retry must reuse the prepared ports");
    assert_eq!(stats()[3], warm[3], "retry must not recompile either lane");
    assert_eq!(
        events
            .events()
            .iter()
            .filter(|event| event.name == "session.fixed_device_sequence_prepare")
            .map(|event| {
                let args = event.args.as_ref().unwrap();
                (
                    args["captured"].as_bool().unwrap(),
                    args["recapture"].as_bool().unwrap(),
                )
            })
            .collect::<Vec<_>>(),
        [(true, false), (false, false), (true, true)]
    );
    assert!(verify.retire_fixed_sequence_capture(0).unwrap());
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(ledger.used(Tier::Device), 16);
    drop(verify);
    assert_eq!(ledger.used(Tier::Device), 8);
    step(&mut primary, 6.);
    assert_eq!(recording_stats(), [1, 5]);
    drop(primary);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(primary_snapshot[0].to_vec_f32(), [6.]);
    assert_eq!(primary_snapshot[1].to_vec_f32(), [2.]);
    assert_eq!(verify_snapshot[0].to_vec_f32(), [13.]);
    assert_eq!(verify_snapshot[1].to_vec_f32(), [9.]);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn routed_verify_shares_device_program_and_isolates_execution_resources() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "ordered", true);
    let mut out = session
        .allocate_device_output_binding("z", DataType::Float32, vec![1], vec![1])
        .unwrap();
    let before = stats();
    assert!(session.enable_verify_sibling().unwrap());
    let verify = session.verify_exec.as_deref().unwrap();
    assert_ne!(verify.instance_id(), session.exec.instance_id());
    let instance = verify.instance_id();
    assert!(std::ptr::eq(
        session.exec.routing().unwrap().boundary_ports(),
        verify.routing().unwrap().boundary_ports()
    ));
    assert!(Arc::ptr_eq(
        &session.exec.routing().unwrap().program,
        &verify.routing().unwrap().program,
    ));
    assert_eq!(verify.native_regions().len(), 2);
    for (primary, other) in session.exec.native_regions().zip(verify.native_regions()) {
        assert_ne!(primary.instance_id(), other.instance_id());
        assert!(Arc::ptr_eq(primary.provider(), other.provider()));
        assert!(Arc::ptr_eq(primary.weights(), other.weights()));
    }
    assert!(session.enable_verify_sibling().unwrap());
    assert_eq!(
        session.verify_exec.as_deref().unwrap().instance_id(),
        instance
    );
    assert_eq!(stats(), before, "no Device recompile or new Device storage");
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let address = out.device_ptr();
    let sentinel = 91f32.to_ne_bytes();
    out.write_bytes(0, &sentinel).unwrap();
    for (verify, value) in [(true, -1.), (false, 2.), (true, 7.), (false, 5.)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let feeds = [("x", &x), ("a", &a), ("idx", &idx)];
        let ports = std::slice::from_mut(&mut out);
        if value < 0. {
            assert!(matches!(
                session.try_capture_verify_sibling_with_device_bindings(&feeds, ports),
                Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
            ));
            assert_eq!(stats(), before);
            let err = session
                .run_verify_sibling_with_device_bindings(&feeds, ports)
                .unwrap_err();
            assert!(err.to_string().contains("failed after enqueue"), "{err}");
            assert_eq!(out.read_bytes().unwrap(), sentinel);
            assert!(!session.reset_verify_sibling_device_graph().unwrap());
            continue;
        }
        let outputs = if verify {
            session.run_verify_sibling_with_device_bindings(&feeds, ports)
        } else {
            session.run_with_device_bindings(&feeds, ports)
        }
        .unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [value + 1.]);
        assert_eq!(outputs[2].as_ref().unwrap().to_vec_f32(), [4.]);
        assert_eq!(out.device_ptr(), address);
        assert_eq!(out.read_bytes().unwrap(), (value + 5.).to_ne_bytes());
        assert_eq!(ledger.used(Tier::Device), 0);
    }
    assert_eq!(stats()[3], before[3]);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn ordinary_governed_session_records_one_complete_device_region() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-record",
        "plugin_ordered_regions.c",
    );
    let (graph, writer) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(device)
        .build()
        .unwrap();
    assert!(session.exec.single().is_none());
    assert_eq!(session.exec.native_regions().len(), 0);
    session.set_main_exec_pin_workspace_lane(true);
    assert!(!session.main_exec_workspace_lane_pinned());
    let plan = session
        .heterogeneous_plan()
        .expect("ordinary whole Device placement");
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(
        plan.partitions[0].device,
        DeviceId::new(DeviceType::Custom(42), 7)
    );
    assert!(plan.transfers.is_empty());
    assert!(session.execution_provider_fallback_report().is_none());
    let before = stats();
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert!(matches!(
        session.try_capture_with_device_bindings(&[("x", &x)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(stats(), before);
    assert!(session.enable_verify_sibling().unwrap());
    assert_eq!(stats(), before);
    let verify = session
        .run_verify_sibling_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap();
    assert_eq!(verify[0].as_ref().unwrap().to_vec_f32(), [4.]);
    assert_eq!(stats()[3], before[3]);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut warm = None;
    for value in [3., 8., 3.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(*warm.get_or_insert(stats()[0]), stats()[0]);
    }
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (12, 12));
    assert_eq!(after[3], 1);
    drop(lane);
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(stats(), after);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn scoped_device_replay_stages_only_current_bytes_and_preserves_capture_on_invalid_feeds() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "scoped-device-replay",
        "plugin_ordered_regions.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider)
        .build()
        .unwrap();
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut outputs = Vec::new();
    let mut buffers = [[0xcd; 12]; 3];
    for (bytes, value) in buffers.iter_mut().zip([3f32, 8., 5.]) {
        let offset = usize::from(bytes.as_ptr().addr().is_multiple_of(4));
        bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        let view = crate::HostTensorRef::new(DataType::Float32, &[1], &bytes[offset..]).unwrap();
        outputs.push(lane.run_scoped_host_inputs(&[("x", view)]).unwrap());
        bytes.fill(0);
        let warm = stats();
        assert_eq!(warm[0] - before[0], 2);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        let wrong = crate::HostTensorRef::new(DataType::Float32, &[2], bytes).unwrap();
        let error = lane.run_scoped_host_inputs(&[("x", wrong)]).unwrap_err();
        assert!(error.to_string().contains("shape mismatch"), "{error}");
        assert_eq!(stats(), warm);
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    assert_eq!(
        outputs
            .iter()
            .map(|y| y[0].to_vec_f32()[0])
            .collect::<Vec<_>>(),
        [4., 9., 6.]
    );
    assert_eq!((stats()[1] - before[1], stats()[2] - before[2]), (12, 12));
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_device_region_keeps_the_winning_slot_and_replays() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-device-slot",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "record");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
        .then(accel_slot(1, vec![]).provider)
        .then(device.clone());
    let (graph, writer) = deferred_device_graph();
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(3).provider),
    )
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&writer], EpId(2));
    assert_eq!(plan.partitions.len(), 1);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(
        plan.partitions[0].device,
        DeviceId::new(DeviceType::Custom(42), 7)
    );
    assert!(plan.transfers.is_empty());
    assert!(session.execution_provider_fallback_report().is_none());
    device.resident_program_source(&session).unwrap();
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    for value in [3., 8.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    assert_eq!(stats()[3], 1);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_device_region_only_advances_on_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-device-errors",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "fail-compile");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |graph| {
        let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
            .then(device.clone())
            .then(cpu_slot(2).provider);
        crate::InferenceSession::from_graph_with_providers(
            graph,
            weights(),
            Path::new("."),
            order,
            None,
        )
    };
    let mut session = build(build_chain(&["Relu"])).unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 0., 1., 2.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 0., 1., 2.]
    );
    let error = build(build_chain(&["Relu"; 5]))
        .err()
        .expect("capability failure");
    assert!(
        error
            .to_string()
            .contains("fixture received the wrong graph node count"),
        "{error}"
    );
    assert_eq!(stats(), [0; 4]);
    let error = build(deferred_device_graph().0)
        .err()
        .expect("compile failure");
    assert!(
        error
            .to_string()
            .contains("injected Deferred Compile failure"),
        "{error}"
    );
    assert_eq!(stats(), [0, 0, 0, 1]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn assigned_device_region_owns_slot_zero_and_cannot_advance() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "assigned-device-slot",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |device: &Arc<crate::PluginExecutionProvider>, graph: Graph| {
        let slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: device.clone(),
            },
            cpu_slot(1),
        ];
        let placement = graph.nodes().keys().map(|id| (id, EpId(0))).collect();
        let plan = plan_assigned(graph.clone(), false, &slots, placement).unwrap();
        let order =
            crate::ExecutionProviderOrder::new(device.clone()).then(slots[1].provider.clone());
        crate::session_build::build_ordered(
            graph,
            weights(),
            order,
            None,
            None,
            Default::default(),
            Default::default(),
            false,
            &Default::default(),
            None,
            None,
            Some(plan),
            true, // Explicit placement must win even when Host root probing is enabled.
        )
    };
    let (graph, writer) = deferred_device_graph();
    let compiled = build(&device, graph).unwrap();
    let Some(execution) = compiled.routing() else {
        panic!("assigned slot must use the region plan");
    };
    assert_eq!(execution.program.plan.node_placement[&writer], EpId(0));
    assert!(execution.program.plan.partitions[0].is_compiled_device());
    assert_eq!(stats()[3], 1);
    drop(compiled);

    let (mut chain, head) = deferred_device_graph();
    let intermediate = chain.outputs()[0];
    let output = chain.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut node = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(intermediate)],
        vec![output],
    );
    node.set_domain("fixture");
    let tail = chain.insert_node(node);
    chain.set_outputs(vec![output]);
    let mut incomplete = chain.clone();
    incomplete.node_mut(tail).set_op_type("Relu");
    incomplete.node_mut(tail).set_domain("");

    assert!(matches!(
        build(&provider, chain.clone()),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 1, "assignment alone does not authorize cuts");

    let mut compiled =
        build(&device, chain).expect("a complete Device cover honors the assigned owner");
    let plan = &compiled.routing().unwrap().program.plan;
    let [first, second] = plan.partitions.as_slice() else {
        panic!("the provider offers each node as a separate Device region");
    };
    for (region, id) in [(first, head), (second, tail)] {
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.nodes, [id]);
        assert_eq!(region.device, DeviceId::new(DeviceType::Custom(42), 7));
        assert!(region.is_compiled_device());
    }
    assert!(plan.transfers.is_empty());
    for value in [-4., 7.] {
        let before = stats();
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            compiled.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [value + 2.]
        );
        let after = stats();
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
    }
    assert_eq!(stats()[3], 3);
    drop(compiled);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    assert!(matches!(
        build(&device, incomplete),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert!(matches!(
        build(&device, build_chain(&["Relu"])),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 3, "an incomplete assignment must not Compile");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn fixed_device_policy_defers_admission_to_assigned_regions() {
    use crate::PlacementRationale;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-device-cover",
        "plugin_ordered_regions.c",
    );
    let (plugin, ledger, stats) = deferred_region_provider(path, "ordered");
    let plugin = Arc::new(plugin.with_mixed_device_placement(0).unwrap());
    let probes = ProbeLog::default();
    let mut earlier = AcceleratorEp::new(vec!["Relu"]);
    earlier.probes = Some(probes.clone());
    let order = crate::ExecutionProviderOrder::new(Arc::new(earlier)).then(plugin);
    let build = |graph, control| {
        crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let (mut graph, first) = deferred_device_graph();
    let intermediate = graph.outputs()[0];
    let output = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut node = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(intermediate)],
        vec![output],
    );
    node.set_domain("fixture");
    let second = graph.insert_node(node);
    graph.set_outputs(vec![output]);

    let slot = EpId(1);
    let exclusive = PlacementControl::new().require_exclusive(slot);
    let pins = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, second].into()), slot);
    let split = pins
        .clone()
        .pin_region(crate::RegionSelector::Nodes([second].into()), EpId(0));
    for unfixed in [
        PlacementControl::new(),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([first].into()), slot),
        split.clone(),
    ] {
        let undecided = build(graph.clone(), unfixed);
        assert!(matches!(undecided, Err(SessionError::UnsupportedOp { .. })));
        assert!(
            !probes.lock().unwrap().is_empty(),
            "partial or split Device pins still require the existing placement path"
        );
        probes.lock().unwrap().clear();
    }
    let rejected = build(graph.clone(), exclusive.clone().max_device_bytes(slot, 1));
    assert!(
        rejected.is_err(),
        "the deferred route cannot bypass a finite budget"
    );
    assert_eq!(stats()[3], 0);

    let mut incomplete = graph.clone();
    incomplete.node_mut(second).set_op_type("Relu");
    incomplete.node_mut(second).set_domain("");
    let device = DeviceId::new(DeviceType::Custom(42), 7);
    for (control, rationale) in [
        (exclusive, PlacementRationale::ExclusiveRequirement),
        (
            PlacementControl::new().exclude_ep(EpId(0)),
            PlacementRationale::ExcludedEpFallback {
                excluded_ep: EpId(0),
            },
        ),
        (
            pins,
            PlacementRationale::PinnedByCaller {
                selector: "Nodes(2 nodes)".into(),
            },
        ),
        (
            split.phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(
                        crate::RegionSelector::TopologicalSlice { start: 0, end: 2 },
                        slot,
                    )],
                    ..Default::default()
                },
            ),
            PlacementRationale::PinnedByCaller {
                selector: "TopologicalSlice(0..2)".into(),
            },
        ),
        (
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ),
            PlacementRationale::ExcludedEpFallback {
                excluded_ep: EpId(0),
            },
        ),
    ] {
        let before = stats()[3];
        let mut session = build(graph.clone(), control.clone())
            .expect("a hard Device owner owns region admission");
        let report = session.placement_plan().unwrap();
        assert!(report.total_estimated_time.is_none());
        assert!(!report.has_lower_bound_estimates);
        assert_eq!(report.partitions.len(), 1);
        assert_eq!(report.partitions[0].device, device);
        assert_eq!(report.partitions[0].rationale, rationale);
        assert_eq!(
            report
                .ep_summaries
                .iter()
                .find(|summary| summary.ep == slot)
                .unwrap()
                .device,
            device
        );
        for node in [first, second] {
            assert_eq!(report.heterogeneous.node_placement[&node], slot);
        }
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.partitions.len(), 2);
        assert!(
            cover
                .partitions
                .iter()
                .all(|region| region.ep == slot && region.is_compiled_device())
        );
        assert!(cover.transfers.is_empty());
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

        let error = build(incomplete.clone(), control)
            .err()
            .expect("an incomplete cover must not advance to the earlier provider");
        assert!(
            matches!(
                error,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                )
            ),
            "{error}"
        );
        assert_eq!(stats()[3] - before, 2);
        assert!(probes.lock().unwrap().is_empty());
    }
}

fn private_symbolic_host_graph_with_negation() -> (Graph, [NodeId; 3]) {
    let mut graph = private_symbolic_host_graph();
    let input = graph.inputs()[0];
    graph.value_mut(input).set_shape(static_shape([1]));
    let [nonzero, shape] = graph.topological_order().unwrap().try_into().unwrap();
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([1]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(input)],
        vec![negated],
    ));
    graph.replace_input(nonzero, 0, Some(negated));
    (graph, [neg, nonzero, shape])
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn controlled_device_host_cover_accepts_custom_source_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-device-host-custom-source",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(host.clone()).then(device.clone()),
            )
            .option("optimization", "none")
            .placement_control(control)
            .build()
    };
    let pin = |node, ep| {
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(graph.clone(), PlacementControl::new());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(matches!(
            built,
            Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
                if domain == "fixture" && op_type == "Deferred"
                    && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
        ));
        let mut all_device = graph.clone();
        all_device.node_mut(relu).set_op_type("Deferred");
        all_device.node_mut(relu).set_domain("fixture");
        let mut session = build(all_device, pin(writer, EpId(1)))
            .expect("one pinned Device can compile the complete custom source under opt-out");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.transfers.is_empty());
        assert_eq!(plan.partitions.len(), 2);
        for (partition, node) in plan.partitions.iter().zip([writer, relu]) {
            assert_eq!(partition.ep, EpId(1));
            assert_eq!(partition.nodes, [node]);
            assert!(partition.is_compiled_device());
        }
        let input = Tensor::from_f32(&[1], &[2.]).unwrap();
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [4.]);
        drop(session);
        assert_eq!(stats()[3], 2);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

        assert!(matches!(
            build(graph, pin(writer, EpId(1))),
            Err(SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }))
                if reason.contains("No permitted region cover was found")
        ));
        assert_eq!(stats()[3], 2);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        return;
    }

    let mut session = built.expect("the exact Device offer can cover the custom source node");
    let plan = session.heterogeneous_plan().unwrap();
    let [prefix, tail] = plan.partitions.as_slice() else {
        panic!("expected closed Device and Host regions");
    };
    assert_eq!(
        (prefix.ep, prefix.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert_eq!(prefix.device, DeviceId::new(DeviceType::Custom(42), 7));
    assert!(prefix.is_compiled_device());
    assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(0), &[relu][..]));
    assert_eq!(tail.device, DeviceId::cpu());
    assert_eq!(session.graph().node(writer).domain(), "fixture");
    let [edge] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (deferred, EpId(1), EpId(0))
    );
    assert_eq!(stats()[3], 1);
    for (value, expected) in [(-3., 0.), (3., 4.)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let (mut symbolic, [writer, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    symbolic.set_opset_import("fixture", 1);
    symbolic.node_mut(writer).set_op_type("Deferred");
    symbolic.node_mut(writer).set_domain("fixture");
    let deferred = symbolic.node(writer).outputs()[0].unwrap();
    symbolic
        .value_mut(symbolic.inputs()[0])
        .set_shape(static_shape([2]));
    symbolic.value_mut(deferred).set_shape(static_shape([2]));
    let coords = symbolic.node(nonzero).outputs()[0].unwrap();
    let fully_pinned = pin(writer, EpId(1)).pin_region(
        crate::RegionSelector::Nodes([nonzero, shape].into()),
        EpId(0),
    );
    for (run, control) in [pin(shape, EpId(0)), pin(writer, EpId(1)), fully_pinned]
        .into_iter()
        .enumerate()
    {
        let mut session = build(symbolic.clone(), control)
            .expect("a partial pin must allow completion of the custom source cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected Device computation and private Host coordinates");
        };
        assert_eq!(
            (device.ep, device.nodes.as_slice()),
            (EpId(1), &[writer][..])
        );
        assert_eq!(
            (host.ep, host.nodes.as_slice()),
            (EpId(0), &[nonzero, shape][..])
        );
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the fixed Device result may cross to Host");
        };
        assert_eq!(edge.value, deferred);
        assert_eq!(
            session.graph().value(coords).shape(),
            symbolic.value(coords).shape()
        );
        for (values, count) in [([0., 0.], 1), ([3., 1.], 2)] {
            let x = Tensor::from_f32(&[2], &values).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
                [1, count]
            );
        }
        drop(session);
        assert_eq!(stats()[3], run + 2);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }

    let conflicting =
        pin(shape, EpId(0)).pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1));
    let result = build(symbolic.clone(), conflicting.clone());
    assert!(matches!(
        result,
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("pins would split non-fixed source value")
                && placement_summary.contains("(coords)")
    ));
    let exact_conflict = build(
        symbolic,
        conflicting.pin_region(crate::RegionSelector::Nodes([writer].into()), EpId(1)),
    );
    assert!(matches!(
        exact_conflict,
        Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
            if domain == "fixture" && op_type == "Deferred"
                && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
    ));
    assert_eq!(stats()[3], 4, "the conflicting pins must not reach Compile");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn automatic_governed_cover_keeps_private_symbols_and_rejects_unproved_relations() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-private-symbolic-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let host = cpu_slot(0).provider;
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(device.clone())
            .build()
    };
    let built = build(graph.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(built.is_err(), "opting out still forbids Host completion");
        assert_eq!(stats()[3], 0);
        return;
    }
    let mut session = built.expect("the visible Device/Host cut is fixed");
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &host));
    let plan = session.heterogeneous_plan().unwrap();
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("expected one Device and one Host region");
    };
    assert_eq!(device_region.nodes, [neg]);
    assert!(device_region.is_compiled_device());
    assert_eq!(host_region.nodes, [nonzero, shape]);
    assert_eq!(plan.transfers.len(), 1);
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    assert_eq!(stats()[3], 1);
    drop(session);

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("the Host coordinates must have a private symbol");
    };
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    let error = build(related.clone())
        .err()
        .expect("fixed ports do not prove that the private relation is local");
    assert!(
        matches!(
            &error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("shape relation") && reason.contains("is not private")
        ),
        "{error}"
    );
    assert_eq!(
        stats()[3],
        1,
        "reject the mixed cover before a second Device Compile"
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiler = linked_compile_only_cpu(&weights, limits);
    // SAFETY: this test owns the governed fixture that certifies independent ComputeInfos.
    let declined = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &related, &weights, compiler, device, 0, &limits,
        )
    }
    .expect("an optional cover treats the failed cut proof as a clean decline");
    assert!(declined.is_none());
    assert_eq!(stats()[3], 1);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_governed_cover_can_keep_symbols_private_when_legacy_cannot_split() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-private-symbolic-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut host = AcceleratorEp::new(vec![]);
    host.device = DeviceId::cpu();
    host.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
            weights.clone(),
            limits,
        )));
    host.legacy_optimizer_decline = Some("fixture Host compiler needs a retained Device region");
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_retained_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![nonzero, shape],
        input_values: graph.node(neg).output_values().collect(),
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    }]);
    host.return_host_artifact = true;
    let host = Arc::new(host);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, mixed, fallback| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            crate::ExecutionProviderOrder::new(host.clone()).then(device.clone()),
            false,
            mixed,
            fallback,
            None,
            &limits,
        )
    };
    let primary_declined = |result| {
        assert!(matches!(
            result,
            Err(SessionError::OrderedProviderDeclined { reason })
                if reason.contains("fixture Host compiler needs a retained Device region")
        ));
    };
    primary_declined(build(graph.clone(), false, None));
    let fallback = cpu_slot(2).provider;
    let selected = build(graph.clone(), true, Some(fallback.clone())).unwrap();
    assert!(Arc::ptr_eq(selected.allocation_provider(), &fallback));
    assert!(selected.single().is_some());
    assert!(matches!(
        build(graph.clone(), true, Some(host.clone())),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }
        )) if reason.contains("fixture Host compiler needs a retained Device region")
    ));
    assert_eq!(stats()[3], 0);

    let mut session = build(graph.clone(), true, None).expect("the visible cut is fixed");
    let plan = &session.routing().unwrap().program.plan;
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("expected one Device and one Host region");
    };
    assert_eq!(device_region.ep, EpId(1));
    assert_eq!(device_region.nodes, [neg]);
    assert!(device_region.is_compiled_device());
    assert_eq!(host_region.ep, EpId(0));
    assert_eq!(host_region.nodes, [nonzero, shape]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(
        plan.transfers[0].value,
        graph.node(neg).outputs()[0].unwrap()
    );
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("the Host coordinates must have a private symbol");
    };
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    primary_declined(build(related, true, None));
    assert_eq!(
        stats()[3],
        1,
        "an unproved cut must not reach Device Compile"
    );
    assert_eq!(host.compiled_host_claims.lock().unwrap().len(), 1);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn exact_device_host_cover_keeps_private_symbolic_tensors_inside_their_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exact-device-host-private-symbol",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the synchronous counter callback
    // writes three values without retaining the supplied pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let stats = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let (device, ledger, _) = deferred_region_provider(path, "negating");
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let input = graph.inputs()[0];
    let coords = graph.node(nonzero).outputs()[0].unwrap();
    let negated = graph.node(neg).outputs()[0].unwrap();
    let output = graph.outputs()[0];
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host = linked_compile_only_cpu(&weights, limits);
    let build = |source: &Graph, host_offer, device_regions: Option<&[&[NodeId]]>| {
        // SAFETY: this fixture certifies independent ComputeInfos, and the
        // governed registration remains the same throughout compilation.
        unsafe {
            crate::InferenceSession::from_selected_device_regions(
                source,
                &weights,
                host.clone(),
                vec![host_offer],
                device.clone(),
                device_regions,
                0,
                &limits,
            )
        }
    };
    let host_offer = SourceRegionClaim {
        node_ids: vec![nonzero, shape],
        input_values: vec![negated],
        output_values: vec![output],
        lowered_work: None,
    };
    let cuts: &[&[NodeId]] = &[&[neg]];
    for requested in [Some(cuts), None] {
        let before = stats();
        let mut session = build(&graph, host_offer.clone(), requested)
            .expect("the Host region owns its private symbolic coordinates");
        let plan = session.heterogeneous_plan().unwrap();
        let [device_region, host_region] = plan.partitions.as_slice() else {
            panic!("keep the selected Device and Host regions");
        };
        assert!(device_region.is_compiled_device());
        assert_eq!(device_region.nodes, [neg]);
        assert_eq!(host_region.nodes, [nonzero, shape]);
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, negated);
        for (value, count) in [(0., 0), (3., 1)] {
            let x = Tensor::from_f32(&[1], &[value]).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            assert_eq!(outputs[0].to_vec_i64(), [1, count]);
        }
        assert_eq!(stats()[2], before[2] + 1);
    }

    let before = stats();
    let cuts: &[&[NodeId]] = &[&[neg, nonzero]];
    for requested in [Some(cuts), None] {
        let error = build(
            &graph,
            SourceRegionClaim {
                node_ids: vec![shape],
                input_values: vec![coords],
                output_values: vec![output],
                lowered_work: None,
            },
            requested,
        )
        .err()
        .expect("the same coordinates cannot become a cross-provider port");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("coords") && placement_summary.contains("symbolic shape")
        ));
    }
    assert_eq!(stats(), before, "reject the cut before querying the Device");

    let mut shared_symbol = graph.clone();
    let temporary = shared_symbol.create_named_value(
        "temporary",
        DataType::Float32,
        vec![graph.value(coords).shape()[1]],
    );
    let identity = shared_symbol.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(input)],
        vec![temporary],
    ));
    shared_symbol.replace_input(neg, 0, Some(temporary));
    let cuts: &[&[NodeId]] = &[&[identity, neg]];
    for requested in [Some(cuts), None] {
        let error = build(&shared_symbol, host_offer.clone(), requested)
            .err()
            .expect("fixed ports do not make a shared shape symbol private");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("spans selected regions")
        ));
    }
    assert_eq!(stats(), before);

    let error = build(
        &shared_symbol,
        host_offer.clone(),
        Some(&[&[identity], &[neg]]),
    )
    .err()
    .expect("a symbolic Device-to-Device port must also be rejected");
    assert!(matches!(
        &error,
        SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("temporary") && placement_summary.contains("symbolic shape")
    ));

    let mut unknown_rank = graph.clone();
    unknown_rank.value_mut(coords).clear_shape();
    let cuts: &[&[NodeId]] = &[&[neg]];
    for requested in [Some(cuts), None] {
        let error = build(&unknown_rank, host_offer.clone(), requested)
            .err()
            .expect("the mixed cover still requires known-rank private tensors");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("coords") && placement_summary.contains("must be a tensor with known rank")
        ));
    }
    assert_eq!(stats(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn fully_pinned_device_host_placement_uses_closed_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fully-pinned-device-host-cover",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the callback writes exactly
    // three counters during the call.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut stats = [0; 3];
        unsafe { counters(stats.as_mut_ptr()) };
        stats
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = graph.topological_order().unwrap().try_into().unwrap();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, last].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0));
    let build = |host, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device.clone()))
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = build(cpu.clone(), control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            result.is_err(),
            "opting out still forbids a mixed assignment"
        );
        assert_eq!(stats()[3], 0);
        return;
    }
    let before_rejection = counts();
    let restricted = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), cpu.clone()),
        EpCandidate::new(
            EpId(1),
            device.clone(),
            EpHardwareProfile::new("scalar-only Device").with_max_tensor_rank(0),
        ),
    ])
    .with_control(control.clone())
    .plan_for_session(
        &graph,
        Some(&weights),
        &limits,
        Some(crate::placement::SessionRegionPlanning {
            model_path: None,
            weights: &weights,
            preparation: crate::PreparationOptions::DISABLED,
            compare_unpinned_covers: false,
        }),
    )
    .expect_err("the pinned Device cannot bind rank-one tensors");
    assert!(
        matches!(&restricted, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("Neg") && placement_summary.contains("EpId(1)")
                && placement_summary.contains("tensor rank 1") && placement_summary.contains("limit of 0")),
        "{restricted}"
    );
    assert_eq!(
        counts(),
        before_rejection,
        "hardware rejection precedes discovery"
    );
    let mut session = result.expect("hard pins can be satisfied by closed Device and Host offers");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = session.placement_plan().unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(report.heterogeneous.node_placement, plan.node_placement);
    assert_eq!(report.heterogeneous.transfers, plan.transfers);
    assert_eq!(
        report
            .heterogeneous
            .partitions
            .iter()
            .map(|part| (part.ep, part.device, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.device, part.nodes.as_slice()))
            .collect::<Vec<_>>()
    );
    assert!(report.partitions.iter().all(|part| matches!(
        part.rationale,
        crate::PlacementRationale::PinnedByCaller { .. }
    )));
    let [head, middle, tail] = plan.partitions.as_slice() else {
        panic!("expected Device/Host/Device placement");
    };
    assert_eq!([head.ep, middle.ep, tail.ep], [EpId(1), EpId(0), EpId(1)]);
    assert!(head.is_compiled_device() && tail.is_compiled_device());
    assert!(matches!(
        middle.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 2);
    assert_eq!(report.total_estimated_time, None);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let other = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    assert!(matches!(
        build(other, control.clone()),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert!(
        build(
            cpu.clone(),
            control.clone().max_device_bytes(EpId(1), 1 << 20)
        )
        .is_err()
    );
    let incompatible = control
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([last].into()), EpId(0));
    let error = build(cpu.clone(), incompatible)
        .err()
        .expect("a Device decline cannot move the pinned Relu");
    assert!(
        matches!(&error, SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(reason))
            if reason.contains("fixture") && reason.contains("declined proposed Device region")),
        "{error}"
    );
    assert_eq!(stats()[3], 2, "rejected assignments must not compile");
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_placement_does_not_require_a_host_pin() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-device-pins",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_control(control)
            .build()
    };
    let mut mixed = build_chain(&["Neg", "Relu", "Neg"]);
    for id in mixed.values().keys().collect::<Vec<_>>() {
        mixed.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = mixed.topological_order().unwrap().try_into().unwrap();
    let mixed_control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, last].into()), EpId(0));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(mixed.clone(), mixed_control.clone());
    let mixed_enabled = crate::session_build::hetero_placement_env_enabled(true);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    if mixed_enabled {
        let mut session = built.expect("the exact compiling Host can cover the unpinned bridge");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&first], EpId(0));
        assert_eq!(plan.node_placement[&bridge], EpId(1));
        assert_eq!(plan.node_placement[&last], EpId(0));
        assert_eq!(plan.transfers.len(), 2);
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
        drop(session);
        assert_eq!(stats()[3], 2);
        assert!(build(mixed.clone(), mixed_control.clone().exclude_ep(EpId(1))).is_err());
        assert_eq!(stats()[3], 2, "an excluded Host cannot complete the pins");
    } else {
        assert!(built.is_err());
        assert_eq!(stats()[3], 0);
    }

    let mut all_device = Graph::new();
    all_device.set_opset_import("", 29);
    let input = all_device.create_named_value("x", DataType::Float32, static_shape([1]));
    all_device.set_inputs(vec![input]);
    let [first, second] = ["first", "second"].map(|name| {
        let output = all_device.create_named_value(name, DataType::Float32, static_shape([1]));
        all_device.add_output(output);
        all_device.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![output]))
    });
    let before_compile = stats()[3];
    let selector = crate::RegionSelector::Nodes([first].into());
    let device_pin = PlacementControl::new().pin_region(selector.clone(), EpId(0));
    let control = if mixed_enabled {
        device_pin.clone()
    } else {
        PlacementControl::new()
            .pin_region(selector.clone(), EpId(1))
            .phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(selector, EpId(0))],
                    ..Default::default()
                },
            )
    };
    let mut session = build(all_device.clone(), control)
        .expect("an all-Device closed cover does not need a Host region");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&first], EpId(0));
    assert_eq!(plan.node_placement[&second], EpId(0));
    assert_eq!(plan.partitions.len(), 2);
    assert!(plan.partitions.iter().all(Partition::is_compiled_device));
    assert!(plan.transfers.is_empty());
    assert_eq!(
        plan.node_placement,
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement
    );
    if !mixed_enabled {
        let report = session.placement_plan().unwrap();
        let pinned = report
            .partitions
            .iter()
            .find(|p| p.nodes == [first])
            .unwrap();
        let remainder = report
            .partitions
            .iter()
            .find(|p| p.nodes == [second])
            .unwrap();
        assert!(matches!(
            pinned.rationale,
            crate::PlacementRationale::PinnedByCaller { .. }
        ));
        assert_eq!(
            remainder.rationale,
            crate::PlacementRationale::HomogeneousPinRequirement
        );
    }
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [3.]);
    assert_eq!(outputs[1].to_vec_f32(), [3.]);
    drop(session);
    assert_eq!(stats()[3] - before_compile, 2);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    if !mixed_enabled {
        let before_compile = stats()[3];
        let conflicting = device_pin
            .clone()
            .pin_region(crate::RegionSelector::Nodes([second].into()), EpId(1));
        assert!(build(all_device.clone(), conflicting).is_err());
        let limits = OnnxLoadLimits::default();
        let profiled = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), device.clone()),
            EpCandidate::from_provider(EpId(1), cpu.clone()).with_remaining_device_bytes(1 << 20),
        ])
        .with_control(device_pin.clone())
        .plan_for_session(
            &all_device,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                weights: &weights,
                model_path: None,
                preparation: crate::PreparationOptions::DISABLED,
                compare_unpinned_covers: false,
            }),
        );
        assert!(matches!(profiled, Err(SessionError::UnsupportedOp { .. })));
        assert!(build(all_device, device_pin.max_device_bytes(EpId(0), 1 << 20)).is_err());
        assert_eq!(stats()[3], before_compile);
        return;
    }

    let competitor = Arc::new(AcceleratorEp::new(vec!["Relu"]));
    let build_with_competitor = |control| {
        crate::InferenceSession::builder()
            .model_graph(mixed.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone())
                    .then(cpu.clone())
                    .then(competitor.clone()),
            )
            .placement_control(control)
            .build()
    };
    assert!(matches!(
        build_with_competitor(mixed_control.clone()),
        Err(SessionError::UnsupportedOp { .. })
    ));
    let after_legacy = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    assert!(
        after_legacy > before,
        "the additional eligible provider keeps the legacy path"
    );
    assert_eq!(stats()[3], 4);
    let mut session = build_with_competitor(mixed_control.exclude_ep(EpId(2)))
        .expect("excluding the standalone competitor restores exact two-provider coverage");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&bridge], EpId(1));
    assert_eq!(plan.transfers.len(), 2);
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(stats()[3], 6);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        after_legacy
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_host_placement_can_select_a_whole_or_mixed_closed_cover() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-host-pins",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture; the callback writes exactly three
    // counters during the call without retaining the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let capability_calls = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result[1]
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = graph.topological_order().unwrap().try_into().unwrap();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for device_first in [false, true] {
        let host_ep = EpId(u32::from(device_first));
        let device_ep = EpId(u32::from(!device_first));
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([bridge].into()), host_ep),
            )
            .build();
        let choose_device_regions =
            device_first && crate::session_build::hetero_placement_env_enabled(true);
        let mut session = result.expect("Host pins preserve both valid closed placements");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .node_placement
        );
        assert_eq!(plan.node_placement[&bridge], host_ep);
        for node in [first, last] {
            assert_eq!(
                plan.node_placement[&node],
                if choose_device_regions {
                    device_ep
                } else {
                    host_ep
                }
            );
        }
        assert_eq!(
            plan.transfers.len(),
            if choose_device_regions { 2 } else { 0 }
        );
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
        drop(session);
        if !choose_device_regions {
            assert_eq!(
                capability_calls(),
                before_caps,
                "a winning Host cover needs no Device probe"
            );
        }
        assert_eq!(
            stats()[3] - before_compile,
            if choose_device_regions { 2 } else { 0 }
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, positive, doubled, y] = ["x", "positive", "doubled", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
        let add = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(positive), Some(positive)],
            vec![doubled],
        ));
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(doubled)], vec![y]));
        let mut profile = DeviceProfile::new("fixture-calibrated CPU");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e6);
        profile.launch_overhead = Some(Duration::ZERO);
        let mut model = PlacementCostModel::new();
        model.set_hardware_profile(
            DeviceKey::cpu(),
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(3)),
        );
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_providers(crate::ExecutionProviderOrder::new(cpu).then(device))
            .option("optimization", "none")
            .placement_cost_model(model)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([add].into()), EpId(0)),
            )
            .build()
            .expect("an empty split complement must leave the calibrated Host cover intact");
        let report = session.placement_plan().unwrap();
        assert_eq!(report.total_estimated_time, Some(Duration::from_micros(31)));
        assert!(!report.selected_by_region_cost);
        assert_eq!(
            capability_calls() - before_caps,
            1,
            "only the proposed Device remainder is probed"
        );
        assert_eq!(stats()[3], before_compile);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [6.]);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_selects_a_complete_remainder() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-pins-competing-remainder",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let host_id = DeviceId::cpu();
    let device_id = DeviceId::new(DeviceType::Custom(42), 7);
    let mut model = PlacementCostModel::new();
    for (from, to) in [(host_id, device_id), (device_id, host_id)] {
        model.set_transfer_profile(
            DeviceKey::from(from),
            DeviceKey::from(to),
            TransferProfile {
                latency_base: Some(Duration::from_micros(3)),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
    }
    for (device_first, tail_op, tail_on_device, expected) in [
        (false, "Neg", false, -3.),
        (true, "Neg", true, -3.),
        (true, "Relu", false, 3.),
    ] {
        let mut graph = build_chain(&["Neg", "Relu", tail_op]);
        for id in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(id).set_shape(static_shape([1]));
        }
        let [first, bridge, tail] = graph.topological_order().unwrap().try_into().unwrap();
        let device_ep = EpId(u32::from(!device_first));
        let host_ep = EpId(u32::from(device_first));
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([first].into()), device_ep)
            .pin_region(crate::RegionSelector::Nodes([bridge].into()), host_ep);
        let compiled_before = stats()[3];
        let builder = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(order)
            .placement_control(control);
        let result = if device_first {
            builder
                .option("optimization", "none")
                .placement_cost_model(model.clone())
                .build()
        } else {
            builder.build()
        };
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("a valid complete remainder must not need leaf scoring");
        let report = session.placement_plan().unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(plan.transfers, report.heterogeneous.transfers);
        assert_eq!(plan.node_placement[&first], device_ep);
        assert_eq!(plan.node_placement[&bridge], host_ep);
        assert_eq!(
            plan.node_placement[&tail],
            if tail_on_device { device_ep } else { host_ep }
        );
        assert_eq!(plan.transfers.len(), 1 + usize::from(tail_on_device));
        assert_eq!(report.total_estimated_time, None);
        if tail_on_device {
            assert!(matches!(
                report.partitions[2].rationale,
                crate::PlacementRationale::PriorityFallback
            ));
            for record in &report.partitions[1..] {
                assert_eq!(
                    record.estimated_transfer_in_cost,
                    Some(PlacementCost::estimate(Duration::from_micros(7), 4))
                );
            }
        }
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
        drop(session);
        assert_eq!(
            stats()[3] - compiled_before,
            1 + usize::from(tail_on_device)
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn relu_cover_calibration() -> (PlacementCostModel, PlacementCostModel) {
    let host_key = DeviceKey::cpu();
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth) in [(host_key.clone(), 1.0e3), (device_key.clone(), 1.0e9)] {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(1)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(1)),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    (incomplete, model)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn unpinned_priority_device_cover_recovers_only_after_a_host_first_miss() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-priority-device-first-recovery",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (run, requires_retained) in [false, true].into_iter().enumerate() {
        let compiled = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    op: "Relu",
                    requires_retained,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        );
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
        let host_first = HOST_FIRST_SPLIT_QUERIES.get();
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device))
            .option("optimization", "none")
            .placement_control(PlacementControl::new())
            .build();
        if !enabled {
            assert!(matches!(
                result,
                Err(SessionError::UnsupportedOp { domain, op_type, .. })
                    if domain == "fixture" && op_type == "Deferred"
            ));
            assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before);
            assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), host_first);
            assert_eq!(compiled.load(Ordering::SeqCst), 0);
            assert_eq!(stats()[3], 0);
            continue;
        }

        let mut session =
            result.expect("priority can select a complete cover without calibrated costs");
        let report = session.placement_plan().unwrap();
        assert!(!report.selected_by_region_cost);
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected confirmed Device and Host offers");
        };
        assert_eq!(
            (device.ep, device.nodes.as_slice()),
            (EpId(1), &[writer][..])
        );
        assert!(device.is_compiled_device());
        assert_eq!((host.ep, host.nodes.as_slice()), (EpId(0), &[relu][..]));
        let [edge] = plan.transfers.as_slice() else {
            panic!("expected one fixed cross-provider transfer");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (deferred, EpId(1), EpId(0))
        );
        assert_eq!(
            OPTIONAL_DEVICE_FIRST_PROBES.get(),
            before + usize::from(requires_retained)
        );
        assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), host_first + 1);
        assert_eq!(compiled.load(Ordering::SeqCst), 1);
        assert_eq!(stats()[3], run + 1);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_priority_device_cover_can_recover_after_a_host_first_miss() {
    struct RetainedPair {
        inner: SubsetCompiler,
        writers: [NodeId; 2],
    }

    impl nxrt_ep_api::GraphKernelCompiler for RetainedPair {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
            search: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if !self
                .writers
                .iter()
                .all(|id| retained.iter().any(|region| region.contains(id)))
            {
                return Ok(Vec::new());
            }
            self.inner
                .claim_host_regions(graph, leaf, retained, storage, scope, search)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.inner.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.inner.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partially-pinned-priority-device-first-recovery",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the callback only sets its offer flag.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_deferred\0")
            .unwrap()();
    }
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, [first, relu]) = deferred_device_host_relu_graph();
    let first_output = graph.node(first).outputs()[0].unwrap();
    let second_output = graph.create_named_value("second", DataType::Float32, static_shape([1]));
    let mut second = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(first_output)],
        vec![second_output],
    );
    second.set_domain("fixture");
    let second = graph.insert_node(second);
    graph.replace_input(relu, 0, Some(second_output));
    let weights = weights();
    let compiles = Arc::new(AtomicUsize::new(0));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(RetainedPair {
                inner: SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    op: "Relu",
                    requires_retained: false,
                    compiled: compiles.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                },
                writers: [first, second],
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let order = crate::ExecutionProviderOrder::new(host).then(device);
    let pin = |node, ep| {
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
    };
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .option("optimization", "none")
            .placement_control(control)
            .build()
    };
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    let before_raw = OPTIONAL_DEVICE_FIRST_PROBES.get();
    let before_host = HOST_FIRST_SPLIT_QUERIES.get();
    for (run, control) in [pin(relu, EpId(0)), pin(first, EpId(1))]
        .into_iter()
        .enumerate()
    {
        let built = build(control);
        if !enabled {
            assert!(
                built.is_err(),
                "opt-out cannot split a partially pinned graph"
            );
            assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw);
            assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host);
            assert_eq!(compiles.load(Ordering::SeqCst), 0);
            assert_eq!(stats()[3], 0);
            continue;
        }
        let mut session =
            built.expect("priority recovery can complete the pinned Host or Device remainder");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&first], EpId(1));
        assert_eq!(plan.node_placement[&second], EpId(1));
        assert_eq!(plan.node_placement[&relu], EpId(0));
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the completed Device prefix output crosses to Host");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (second_output, EpId(1), EpId(0))
        );
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(compiles.load(Ordering::SeqCst), run + 1);
        assert_eq!(stats()[3], 2 * (run + 1));
    }
    if enabled {
        assert!(
            build(pin(second, EpId(0))).is_err(),
            "the Device proposal cannot absorb a Host pin"
        );
        assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw + 3);
        assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host + 3);
        assert_eq!(compiles.load(Ordering::SeqCst), 2);
        assert_eq!(stats()[3], 4);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn priority_device_recovery_waits_for_later_host_first_offers() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }

    struct RetainedRemainder {
        native: nxrt_executor::NativeGraphCompiler,
        unseeded_gap: [NodeId; 1],
    }

    impl nxrt_ep_api::GraphKernelCompiler for RetainedRemainder {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
            search: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let gap = [self.unseeded_gap.as_slice()];
            let retained = if retained.is_empty() { &gap } else { retained };
            self.native
                .claim_host_regions(graph, leaf, retained, storage, scope, search)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    let (_release_dir, release_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priority-later-host-first-relu",
        "plugin_ordered_regions.c",
    );
    let (_neg_dir, neg_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priority-later-host-first-neg",
        "plugin_ordered_regions.c",
    );
    let (release, release_ledger, release_stats) =
        deferred_region_provider(release_path, "priced-relu");
    let (negating, neg_ledger, neg_stats) = deferred_region_provider(neg_path, "negating");
    let mut graph = build_chain(&["Relu", "Neg", "Abs"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [relu, neg, abs] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(RetainedRemainder {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                unseeded_gap: [neg],
            })),
    );
    let device = |fixture: &crate::PluginExecutionProvider| {
        Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        )
    };
    let order = crate::ExecutionProviderOrder::new(host.clone())
        .then(device(&release))
        .then(device(&negating));
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    for (run, control) in [
        PlacementControl::new(),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([abs].into()), EpId(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .option("optimization", "none")
            .placement_control(control)
            .build()
            .expect("the later Device admits the Host-first remainder");
        assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before);
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&relu], EpId(0));
        assert_eq!(plan.node_placement[&neg], EpId(2));
        assert_eq!(plan.node_placement[&abs], EpId(0));
        assert_eq!((release_stats()[3], neg_stats()[3]), (0, run + 1));
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
        drop(session);
        assert_eq!(release_ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(neg_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn unpinned_device_host_placement_can_select_a_calibrated_whole_cover() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-unpinned-device-host",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture; the callback fills three counters
    // and does not retain the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let capability_calls = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result[1]
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let (incomplete, model) = relu_cover_calibration();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (calibration, on_device) in [(incomplete, false), (model.clone(), true)] {
        let compiled_before = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .option("optimization", "none")
            .placement_cost_model(calibration)
            .placement_control(PlacementControl::new())
            .build();
        let mut session = result.expect("the unpinned cohort can choose a complete region");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        let [part] = plan.partitions.as_slice() else {
            panic!("expected one compiled whole region");
        };
        assert_eq!(part.ep, EpId(u32::from(on_device)));
        assert_eq!(part.is_compiled_device(), on_device);
        assert!(plan.transfers.is_empty());
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(report.selected_by_region_cost, on_device);
        assert_eq!(
            report.public_device_copies.len(),
            if on_device { 2 } else { 0 }
        );
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
        drop(session);
        assert_eq!(stats()[3] - compiled_before, usize::from(on_device));
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    for (optimization, calibration, device_first) in [
        ("none", None, false),
        ("all", Some(model), false),
        ("all", None, true),
    ] {
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .option("optimization", optimization)
            .placement_control(PlacementControl::new());
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        let session = builder
            .build()
            .expect("without cost comparison, the first valid closed cover still runs");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.has_compiled_device_regions(), device_first);
        assert_eq!(plan.is_compiled_host_cover(), !device_first);
        assert!(!session.placement_plan().unwrap().selected_by_region_cost);
        if !device_first {
            assert_eq!(capability_calls(), before_caps);
        }
        assert_eq!(stats()[3] - before_compile, usize::from(device_first));
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn device_first_proposals_distinguish_no_claim_from_a_malformed_empty_claim() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-first-empty-claim",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    let graph = build_chain(&["Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let discover = || {
        let claims = plugin.source_device_candidates(&graph, &resolver, None)?;
        checked_device_proposal_members(&ports, plugin.name(), &claims)
    };
    assert!(discover().unwrap().is_empty());
    // SAFETY: this test owns the image and enables its synchronous fixture mode.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_empty_claim\0")
            .unwrap()();
    }
    assert!(matches!(
        discover(),
        Err(SessionError::Ep(EpError::KernelFailed(reason)))
            if reason.contains("inexact source boundary for Device nodes []")
    ));
    assert_eq!(stats()[3], 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn pinned_trial_reuses_device_confirmation_without_losing_a_host_completion() {
    struct HostOffers;

    impl nxrt_ep_api::GraphKernelCompiler for HostOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            _: nxrt_ep_api::GraphKernelScope,
            _: nxrt_ep_api::HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let cache = GraphViewCache::build(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let nodes: Vec<_> = view.nodes().collect();
            let members = |range: &[nxrt_ir::NodeIndex]| {
                SourceRegionClaim::from_membership(&view, range, |node| range.contains(&node))
            };
            Ok(match retained {
                [[_]] => vec![members(&nodes[2..3]), members(&nodes[3..])],
                [[_, _]] => vec![members(&nodes[2..])],
                _ => panic!("expected the Device pin or the confirmed Device cut"),
            })
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("offer discovery must not compile")
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-confirmation-reuse",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the image, and these callbacks access only fixture counters.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair\0")
            .unwrap()();
    }
    let confirmations = unsafe {
        image.get::<unsafe extern "C" fn() -> usize>(b"fixture_neg_pair_confirmations\0")
    }
    .unwrap();
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(HostOffers)),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: cpu.clone(),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu)
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let graph = Arc::new(build_chain(&["Neg", "Neg", "Relu", "Abs"]));
    let [a, b, c, d] = graph.topological_order().unwrap().try_into().unwrap();
    let owners = HashMap::from([(a, device.ep), (c, host.ep), (d, host.ep)]);
    let mut covers = Vec::new();
    let limits = OnnxLoadLimits::default();
    let mut remaining = crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES;
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        PinnedDeviceHostAssignment::Trial {
            owners: &owners,
            order: DeviceHostTrialOrder::HostThenDevice,
        },
        &DeviceBuild {
            shared_weights: None,
            limits: &limits,
            model_path: None,
            preparation: crate::PreparationOptions::DISABLED,
            log_growing_symbols: false,
            resources: None,
        },
        &mut remaining,
        |_, _| true,
        |plan| {
            covers.push(
                plan.partitions
                    .into_iter()
                    .map(|part| part.nodes)
                    .collect::<Vec<_>>(),
            );
            Ok(true)
        },
    )
    .unwrap();
    assert_eq!(
        covers,
        [
            vec![vec![a, b], vec![c], vec![d]],
            vec![vec![a, b], vec![c, d]]
        ]
    );
    assert_eq!(unsafe { confirmations() }, 1);
    assert_eq!(stats()[3], 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn unpinned_governed_devices_keep_whole_cover_priority() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let make_device = |label, profile| {
        let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path.clone(), profile);
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        (dir, path, device, ledger, stats)
    };
    let (_neg_dir, neg_path, neg, neg_ledger, neg_stats) =
        make_device("cohort-neg", "priced-negating");
    let (_relu_dir, _, relu, relu_ledger, relu_stats) = make_device("cohort-relu", "priced-relu");
    let mut graph = build_chain(&["Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let (_, model) = relu_cover_calibration();
    let whole_only_device =
        Arc::new(crate::PluginExecutionProvider::new(neg.spec().clone(), cpu.clone()).unwrap());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (first_device, exclude_first, host_before_relu, calibrated, winner, on_device) in [
        (neg.clone(), false, false, false, EpId(1), true),
        (neg.clone(), false, true, false, EpId(1), false),
        (whole_only_device, true, false, false, EpId(1), true),
        (neg.clone(), false, true, true, EpId(2), true),
    ] {
        let compiled_before = relu_stats()[3];
        let order = crate::ExecutionProviderOrder::new(first_device);
        let order = if host_before_relu {
            order.then(cpu.clone()).then(relu.clone())
        } else {
            order.then(relu.clone()).then(cpu.clone())
        };
        let control = if exclude_first {
            PlacementControl::new().exclude_ep(EpId(0))
        } else {
            PlacementControl::new()
        };
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .option("optimization", "none")
            .placement_control(control);
        if calibrated {
            builder = builder.placement_cost_model(model.clone());
        }
        let mut session = builder.build().expect("the cohort has a closed Relu cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [part] = plan.partitions.as_slice() else {
            panic!("expected one compiled whole region");
        };
        assert_eq!(part.ep, winner);
        assert_eq!(part.is_compiled_device(), on_device);
        assert!(plan.transfers.is_empty());
        assert_eq!(
            session.placement_plan().unwrap().selected_by_region_cost,
            calibrated
        );
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
        assert_eq!(neg_stats()[3], 0);
        assert_eq!(relu_stats()[3] - compiled_before, usize::from(on_device));
        assert_eq!(neg_ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);

    let (_uncertified_dir, path, uncertified, _, uncertified_stats) =
        make_device("cohort-uncertified", "priced-relu");
    // SAFETY: this test owns the image; this setter changes only its
    // independent Compile certification and retains no external data.
    let image = unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_disable_independent_compute_infos\0")
            .unwrap()();
        image
    };
    // SAFETY: this test owns both images; the callbacks read or copy
    // synchronous counters and retain no pointer.
    let neg_image = unsafe { libloading::Library::new(&neg_path) }.unwrap();
    let capability_calls = |image: &libloading::Library| {
        let mut counters = [0; 3];
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counters.as_mut_ptr());
        }
        counters[1]
    };
    let uncertified_queries = unsafe {
        image.get::<unsafe extern "C" fn() -> usize>(b"fixture_independent_compute_info_queries\0")
    }
    .unwrap();
    let before_certification = unsafe { uncertified_queries() };
    for device_first in [false, true] {
        let compiled_before = relu_stats()[3];
        let order = if device_first {
            crate::ExecutionProviderOrder::new(relu.clone())
                .then(uncertified.clone())
                .then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone())
                .then(uncertified.clone())
                .then(relu.clone())
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("an admitted priority cover does not need later Device certification");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("the preceding provider offered a whole program");
        };
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.is_compiled_device(), device_first);
        assert!(plan.transfers.is_empty());
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
        assert_eq!(relu_stats()[3] - compiled_before, usize::from(device_first));
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(
        unsafe { uncertified_queries() },
        before_certification,
        "accepted priority covers must not consult later Device certification"
    );

    let before_uncertified = |order| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
    };
    let before_neg = capability_calls(&neg_image);
    assert!(matches!(
        before_uncertified(
            crate::ExecutionProviderOrder::new(neg.clone())
                .then(uncertified.clone())
                .then(cpu.clone()),
        )
        .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert!(capability_calls(&neg_image) > before_neg);
    let before_neg = capability_calls(&neg_image);
    assert!(matches!(
        before_uncertified(
            crate::ExecutionProviderOrder::new(neg)
                .then(uncertified.clone())
                .then(cpu.clone()),
        )
        .option("optimization", "none")
        .placement_cost_model(model)
        .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(
        capability_calls(&neg_image),
        before_neg,
        "calibrated search must certify the cohort before discovering offers"
    );
    assert!(matches!(
        crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_providers(
                crate::ExecutionProviderOrder::new(uncertified)
                    .then(cpu)
                    .then(relu),
            )
            .placement_control(PlacementControl::new())
            .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(uncertified_stats()[3], 0);
    assert_eq!(
        capability_calls(&image),
        0,
        "uncertified Device received a region probe"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_ranks_only_complete_costs() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-mixed-remainders",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, positive, doubled, y] = ["x", "positive", "doubled", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let bridge = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(positive), Some(positive)],
        vec![doubled],
    ));
    let tail = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(doubled)], vec![y]));
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for key in [host_key.clone(), device_key.clone()] {
        let mut profile = DeviceProfile::new("fixture-calibrated device");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e6);
        profile.launch_overhead = Some(Duration::from_micros(2));
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(3)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(10)),
        pageable_bandwidth: Some(1.0e6),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (model, host_end, optimization, ranked, total_us) in [
        (incomplete, true, "none", false, None),
        (model.clone(), false, "none", true, Some(88)),
        (model.clone(), true, "none", true, Some(96)),
        (model, false, "all", false, None),
    ] {
        let compiled_before = stats()[3];
        let mut source = graph.clone();
        let mut host_nodes = vec![bridge];
        let mirrored_output = host_end && !ranked;
        if host_end {
            let output = source.create_named_value("public", DataType::Float32, static_shape([1]));
            host_nodes.push(source.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(y)],
                vec![output],
            )));
            source.set_outputs(if mirrored_output {
                vec![output, y, y]
            } else {
                vec![output]
            });
        }
        let result = crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .option("optimization", optimization)
            .placement_cost_model(model)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(0))
                    .pin_region(
                        crate::RegionSelector::Nodes(host_nodes.into_iter().collect()),
                        EpId(1),
                    ),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("either ranking or priority yields a closed cover");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(plan.node_placement[&tail], EpId(u32::from(ranked)));
        assert_eq!(
            report.total_estimated_time,
            total_us.map(Duration::from_micros)
        );
        assert_eq!(report.selected_by_region_cost, ranked);
        assert_eq!(
            report
                .summary()
                .contains("lower calibrated region-cover cost"),
            ranked
        );
        if ranked {
            assert!(report.partitions.iter().any(|part| {
                part.nodes.contains(&tail)
                    && matches!(
                        part.rationale,
                        crate::PlacementRationale::PinnedByCaller { .. }
                    )
            }));
        }
        let host_id = DeviceId::cpu();
        let device_id = DeviceId::new(DeviceType::Custom(42), 7);
        let upload = crate::PublicDeviceCopyCost {
            value: x,
            device_ep: EpId(0),
            from: host_id,
            to: device_id,
            cost: (!mirrored_output)
                .then_some(PlacementCost::estimate(Duration::from_micros(14), 4)),
        };
        let mut public_copies = vec![upload];
        if !host_end && !ranked {
            public_copies.push(crate::PublicDeviceCopyCost {
                value: y,
                device_ep: EpId(0),
                from: device_id,
                to: host_id,
                cost: Some(PlacementCost::estimate(Duration::from_micros(14), 4)),
            });
        }
        assert_eq!(report.public_device_copies, public_copies);
        let before_io = stats();
        for (input, expected) in [(3., 6.), (-3., 0.)] {
            let x = Tensor::from_f32(&[1], &[input]).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            assert_eq!(outputs.len(), if mirrored_output { 3 } else { 1 });
            for output in outputs {
                assert_eq!(output.to_vec_f32(), [expected]);
            }
        }
        drop(session);
        let after_io = stats();
        let bytes = if ranked { 8 } else { 16 };
        assert_eq!(after_io[1] - before_io[1], bytes);
        assert_eq!(after_io[2] - before_io[2], bytes);
        assert_eq!(after_io[3] - compiled_before, if ranked { 1 } else { 2 });
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_can_rank_public_io_alone() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-public-device-io",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, z, positive, doubled, y, echoed] = ["x", "z", "positive", "doubled", "y", "echoed"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, z]);
    graph.set_outputs(vec![doubled, y, echoed]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let bridge = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(positive), Some(positive)],
        vec![doubled],
    ));
    let optional = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(z)], vec![y]));
    let echo = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![echoed]));
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth, dispatch) in [
        (host_key.clone(), 1.0e6, Duration::from_micros(3)),
        (device_key.clone(), 1.0e7, Duration::from_micros(1)),
    ] {
        let mut profile = DeviceProfile::new("fixture-calibrated device");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(dispatch),
        );
    }
    let link = |latency| TransferProfile {
        latency_base: Some(latency),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link(Duration::ZERO));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (upload_latency, host_wins) in [
        (Some(Duration::ZERO), false),
        (Some(Duration::from_micros(20)), true),
        (None, false),
    ] {
        let mut calibration = model.clone();
        if let Some(latency) = upload_latency {
            calibration.set_transfer_profile(host_key.clone(), device_key.clone(), link(latency));
        }
        let compiled_before = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .option("optimization", "none")
            .placement_cost_model(calibration)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head, echo].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1)),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("public I/O changes the cost but not cover admissibility");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, positive);
        assert_eq!(plan.node_placement[&optional], EpId(u32::from(host_wins)));
        assert_eq!(report.selected_by_region_cost, host_wins);
        assert_eq!(
            report.total_estimated_time.is_some(),
            upload_latency.is_some()
        );
        assert_eq!(
            report.public_device_copies.len(),
            if host_wins { 2 } else { 4 }
        );
        let before_io = stats();
        let inputs = [
            Tensor::from_f32(&[1], &[3.]).unwrap(),
            Tensor::from_f32(&[1], &[-1.]).unwrap(),
        ];
        let outputs = session
            .run(&[("x", &inputs[0]), ("z", &inputs[1])])
            .unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [6.]);
        assert_eq!(outputs[1].to_vec_f32(), [0.]);
        assert_eq!(outputs[2].to_vec_f32(), [3.]);
        drop(session);
        let after_io = stats();
        let bytes = if host_wins { 4 } else { 8 };
        assert_eq!(after_io[1] - before_io[1], bytes);
        assert_eq!(after_io[2] - before_io[2], bytes + 4);
        assert_eq!(after_io[3] - compiled_before, if host_wins { 2 } else { 3 });
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_ranks_calibrated_split_covers() {
    check_calibrated_split_covers(true, true);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_compares_splits_with_whole_remainders() {
    check_calibrated_split_covers(false, true);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn unpinned_device_host_placement_compares_splits_with_whole_covers() {
    check_calibrated_split_covers(false, false);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_calibrated_split_covers(require_split: bool, with_pins: bool) {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, HostRegionSearch,
        TensorBodyOutputStorage, TensorBodyRequest,
    };

    struct SplitCostCompiler {
        native: nxrt_executor::NativeGraphCompiler,
        denied: Option<[NodeId; 1]>,
        optional: [NodeId; 1],
        work_requests: Arc<AtomicUsize>,
        compiles: Arc<AtomicUsize>,
    }

    impl GraphKernelCompiler for SplitCostCompiler {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Vec<NodeId>> {
            self.native.claim_graph(graph, leaf)
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
            search: HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let mut retained = retained.to_vec();
            if let Some(denied) = &self.denied
                && !retained.iter().any(|region| region.contains(&denied[0]))
            {
                retained.push(denied);
            }
            let mut offers = self
                .native
                .claim_host_regions(graph, leaf, &retained, storage, scope, search)?;
            if !retained
                .iter()
                .any(|region| region.contains(&self.optional[0]))
            {
                retained.push(&self.optional);
                let alternate = self
                    .native
                    .claim_host_regions(graph, leaf, &retained, storage, scope, search)?;
                for offer in alternate {
                    if !offers.contains(&offer) {
                        offers.push(offer);
                    }
                }
            }
            Ok(offers)
        }

        fn prepare_required_host_work(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Option<Graph>> {
            self.work_requests.fetch_add(1, Ordering::SeqCst);
            self.native.prepare_required_host_work(request, leaf)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.compiles.fetch_add(1, Ordering::SeqCst);
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        if !with_pins {
            "priced-unpinned-whole-and-split"
        } else if require_split {
            "priced-mixed-split-covers"
        } else {
            "priced-mixed-whole-and-split"
        },
        "plugin_ordered_regions.c",
    );
    // SAFETY: the test owns this fixture. These callbacks access only its
    // split-only counter and fault flag.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let claims =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"fixture_priced_split_claims\0") }
            .unwrap();
    let fail =
        unsafe { image.get::<unsafe extern "C" fn(u8)>(b"fixture_fail_priced_split\0") }.unwrap();
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(x);
    let mut input = x;
    let [head, bridge, denied, _, optional, end] = ["Relu", "Add", "Relu", "Add", "Relu", "Add"]
        .map(|op| {
            let output = graph.create_named_value(
                format!("edge_{}", input.0),
                DataType::Float32,
                static_shape([1]),
            );
            let inputs = vec![Some(input); if op == "Add" { 2 } else { 1 }];
            let node = graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
            input = output;
            node
        });
    graph.add_output(input);
    graph.node_mut(optional).set_name("split_only");
    let weights = weights();
    let requests = Arc::new(AtomicUsize::new(0));
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SplitCostCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                denied: require_split.then_some([denied]),
                optional: [optional],
                work_requests: requests.clone(),
                compiles: host_compiles.clone(),
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth) in [(host_key.clone(), 1.0e3), (device_key.clone(), 1.0e9)] {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(1)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(1)),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let build = |calibration| {
        let control = if with_pins {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(0))
                .pin_region(crate::RegionSelector::Nodes([bridge, end].into()), EpId(1))
        } else {
            PlacementControl::new()
        };
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .option("optimization", "none")
            .placement_control(control);
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        builder.build()
    };
    for (calibration, ranked) in [
        (None, false),
        (Some(incomplete), false),
        (Some(model.clone()), true),
    ] {
        if !with_pins && calibration.is_none() {
            continue;
        }
        let compares_from_whole_host = !with_pins && calibration.is_some();
        let before_compile = stats()[3];
        let before_host_compile = host_compiles.load(Ordering::SeqCst);
        let before_claims = unsafe { claims() };
        let before_work = requests.load(Ordering::SeqCst);
        let built = build(calibration);
        if !crate::session_build::hetero_placement_env_enabled(true) {
            if with_pins {
                assert!(built.is_err());
                assert_eq!(host_compiles.load(Ordering::SeqCst), before_host_compile);
            } else {
                let mut session = built.expect("opt-out can still choose the complete Host cover");
                let plan = session.heterogeneous_plan().unwrap();
                assert!(plan.is_compiled_host_cover());
                assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
                assert!(plan.transfers.is_empty());
                assert!(!session.placement_plan().unwrap().selected_by_region_cost);
                let x = Tensor::from_f32(&[1], &[2.]).unwrap();
                assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [16.]);
            }
            assert_eq!(stats()[3], before_compile);
            assert_eq!(
                unsafe { claims() },
                before_claims,
                "opt-out must not query split offers"
            );
            continue;
        }
        let mut session = built.expect("both candidates split the work into closed regions");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(
            plan.node_placement[&denied],
            EpId(u32::from(!require_split))
        );
        assert_eq!(plan.node_placement[&optional], EpId(u32::from(!ranked)));
        assert_eq!(report.selected_by_region_cost, ranked);
        assert_eq!(
            report.total_estimated_time.is_some(),
            ranked || compares_from_whole_host
        );
        assert_eq!(
            requests.load(Ordering::SeqCst) - before_work,
            if ranked {
                if require_split { 4 } else { 3 }
            } else if compares_from_whole_host {
                1
            } else {
                0
            }
        );
        let x = Tensor::from_f32(&[1], &[2.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [16.]);
        drop(session);
        let expected_device_regions =
            usize::from(with_pins) + usize::from(require_split) + usize::from(ranked);
        assert_eq!(stats()[3] - before_compile, expected_device_regions);
        assert_eq!(
            host_compiles.load(Ordering::SeqCst) - before_host_compile,
            1 + usize::from(require_split) + usize::from(ranked),
        );
        assert_eq!(
            unsafe { claims() } > before_claims,
            ranked || compares_from_whole_host
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    if with_pins && !require_split && crate::session_build::hetero_placement_env_enabled(true) {
        let before_compile = stats()[3];
        let before_host_compile = host_compiles.load(Ordering::SeqCst);
        unsafe { fail(1) };
        let result = build(Some(model));
        unsafe { fail(0) };
        assert!(
            result
                .err()
                .expect("a hard alternative discovery error is terminal")
                .to_string()
                .contains("fixture split-only capability failure")
        );
        assert_eq!(stats()[3], before_compile);
        assert_eq!(host_compiles.load(Ordering::SeqCst), before_host_compile);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_can_split_the_remainder() {
    check_one_sided_split_recovery(true);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_host_placement_can_split_the_remainder_without_device_hints() {
    check_one_sided_split_recovery(false);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_one_sided_split_recovery(requires_retained: bool) {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        if requires_retained {
            "split-remainder-with-retained"
        } else {
            "split-remainder-host-only"
        },
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Relu",
                requires_retained,
                compiled: host_compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg", "Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, middle, tail] = graph.topological_order().unwrap().try_into().unwrap();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0));
    let builder = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(control)
    };
    let build = |control| builder(control).build();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = build(control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(result.is_err());
        assert_eq!(stats()[3], 0);
        assert_eq!(host_compiles.load(Ordering::SeqCst), 0);
        return;
    }
    let mut session = result.expect("partial pins allow complementary closed offers");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = &session.placement_plan().unwrap().heterogeneous;
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement, report.node_placement);
    assert_eq!(plan.transfers, report.transfers);
    assert_eq!(plan.transfers.len(), 3);
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (EpId(1), &[first][..]),
            (EpId(0), &[bridge][..]),
            (EpId(1), &[middle][..]),
            (EpId(0), &[tail][..])
        ]
    );
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 2);
    assert!(matches!(
        build(control.pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(1))),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(stats()[3], 2, "cannot move pinned work to Host");
    assert_eq!(host_compiles.load(Ordering::SeqCst), 2);
    let missing_host = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([middle].into()), EpId(1))
        .pin_region(
            crate::RegionSelector::Nodes([first, bridge, tail].into()),
            EpId(0),
        );
    let error = build(missing_host)
        .err()
        .expect("the pinned Host cannot complete the required cover");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("cpu_ep") && placement_summary.contains("EpId(0)")
                && placement_summary.contains("no complete closed cover")),
        "{error}"
    );
    assert_eq!(stats()[3], 2);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    let (pinned, owner) = if requires_retained {
        (first, EpId(1))
    } else {
        (bridge, EpId(0))
    };
    let extra_device = (!requires_retained).then(|| {
        let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            "split-remainder-extra-device",
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        (dir, device, ledger, stats)
    });
    for (pin, extra) in [
        (Some((pinned, owner)), None),
        (None, None),
        (None, extra_device.as_ref()),
        (Some((first, EpId(2))), extra_device.as_ref()),
    ]
    .into_iter()
    .take(if requires_retained { 1 } else { 4 })
    {
        let control = if let Some((node, ep)) = pin {
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
        } else {
            PlacementControl::new()
        };
        let (builder, device_ep) = if let Some((_, extra, _, _)) = extra {
            (
                builder(control).execution_providers(
                    crate::ExecutionProviderOrder::new(cpu.clone())
                        .then(extra.clone())
                        .then(device.clone()),
                ),
                EpId(2),
            )
        } else {
            (builder(control), EpId(1))
        };
        let leaf_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = builder
            .build()
            .expect("split recovery discovers complementary claims");
        assert_eq!(
            crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
            leaf_before
        );
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            [
                (first, device_ep),
                (bridge, EpId(0)),
                (middle, device_ep),
                (tail, EpId(0))
            ]
            .into()
        );
        assert_eq!(plan.transfers.len(), 3);
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
    }
    if let Some((_, _, extra_ledger, extra_stats)) = extra_device {
        assert_eq!(extra_stats()[3], 0);
        assert_eq!(extra_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    let expected = if requires_retained { 4 } else { 10 };
    assert_eq!(stats()[3], expected);
    assert_eq!(host_compiles.load(Ordering::SeqCst), expected);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn split_remainder_host_selection_honors_pins_and_can_defer_optional_work() {
    let graph = build_chain(&["Neg", "Relu", "Relu", "Neg"]);
    let [device, optional, pinned, _] = graph.topological_order().unwrap().try_into().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let claim = |nodes: &[NodeId]| {
        let members: Vec<_> = nodes
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &members, |index| members.contains(&index))
    };
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights(), OnnxLoadLimits::default()),
    };
    let mut selected = None;
    visit_pinned_host_cuts(
        &ports,
        &host,
        &HashSet::from([device]),
        &[pinned],
        &[claim(&[optional]), claim(&[optional, pinned])],
        |regions| {
            selected = Some(regions);
            Ok(false)
        },
    )
    .unwrap();
    let selected = selected.unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].nodes, [optional, pinned]);

    let mut attempts = Vec::new();
    visit_pinned_host_cuts(
        &ports,
        &host,
        &HashSet::from([device]),
        &[pinned],
        &[claim(&[optional]), claim(&[pinned])],
        |regions| {
            let mut selected: Vec<_> = regions.into_iter().flat_map(|part| part.nodes).collect();
            selected.sort_unstable();
            let keep_searching = selected != [pinned];
            attempts.push(selected);
            Ok(keep_searching)
        },
    )
    .unwrap();
    assert_eq!(attempts, [vec![optional, pinned], vec![pinned]]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_tries_another_host_cut_after_device_declines() {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, HostRegionSearch,
        TensorBodyOutputStorage, TensorBodyRequest,
    };

    struct PrefixFirst(SubsetCompiler);

    impl GraphKernelCompiler for PrefixFirst {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Vec<NodeId>> {
            self.0.claim_graph(graph, leaf)
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
            search: HostRegionSearch,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let mut offers = self
                .0
                .claim_host_regions(graph, leaf, retained, storage, scope, search)?;
            if let Some(pair) = offers.iter().find(|claim| claim.node_ids.len() == 2) {
                let first = pair.node_ids[0];
                let cache = source_view_cache(graph).unwrap();
                let view = nxrt_ir::GraphView::new(graph, &cache);
                let index = view.node_index(first).unwrap();
                let prefix = SourceRegionClaim::from_membership(&view, &[index], |id| id == index);
                offers.insert(0, prefix);
            }
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-pins-alternative-host-cuts",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(PrefixFirst(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Relu",
                requires_retained: true,
                compiled: host_compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            }))),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (ops, expected_regions, expected) in [
        (
            &["Neg", "Relu", "Relu", "Neg"][..],
            &[&[0][..], &[1, 2][..], &[3][..]][..],
            -3.,
        ),
        (
            &["Neg", "Relu", "Neg", "Relu", "Relu", "Neg"][..],
            &[&[0][..], &[1][..], &[2][..], &[3, 4][..], &[5][..]][..],
            0.,
        ),
    ] {
        let mut graph = build_chain(ops);
        for id in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(id).set_shape(static_shape([1]));
        }
        let nodes = graph.topological_order().unwrap();
        let device_before = stats()[3];
        let host_before = host_compiles.load(Ordering::SeqCst);
        let built = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
                    .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(0)),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(built.is_err());
            assert_eq!(stats()[3], device_before);
            assert_eq!(host_compiles.load(Ordering::SeqCst), host_before);
            continue;
        }
        let mut session = built.expect("the second Host offer leaves a complete Device complement");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.transfers.len(), expected_regions.len() - 1);
        assert_eq!(plan.partitions.len(), expected_regions.len());
        for (index, (part, region)) in plan.partitions.iter().zip(expected_regions).enumerate() {
            assert_eq!(
                part.nodes,
                region.iter().map(|&id| nodes[id]).collect::<Vec<_>>()
            );
            assert_eq!(part.is_compiled_device(), index % 2 == 0);
            assert_eq!(part.ep, EpId(u32::from(index % 2 == 0)));
        }
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
        drop(session);
        assert_eq!(
            stats()[3] - device_before,
            expected_regions.len().div_ceil(2)
        );
        assert_eq!(
            host_compiles.load(Ordering::SeqCst) - host_before,
            expected_regions.len() / 2
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn fully_pinned_device_host_placement_keeps_private_symbolic_geometry() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-host-private-symbol",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture, and the callback writes three
    // counters synchronously without retaining their address.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let stats = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let (fixture, ledger, _) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
        .pin_region(
            crate::RegionSelector::Nodes([nonzero, shape].into()),
            EpId(0),
        );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(graph.clone(), control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(built.is_err());
        assert_eq!(stats(), [0; 3]);
        return;
    }
    let mut session = built.expect("all pinned cuts have fixed ports");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = &session.placement_plan().unwrap().heterogeneous;
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement, report.node_placement);
    assert_eq!(plan.transfers, report.transfers);
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("keep the requested Device/Host cover");
    };
    assert_eq!(
        (device_region.ep, device_region.nodes.as_slice()),
        (EpId(1), &[neg][..])
    );
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[nonzero, shape][..])
    );
    assert_eq!(plan.transfers.len(), 1);
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(stats()[2], 1);
    for pinned_host in [nonzero, shape] {
        let partial = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([pinned_host].into()), EpId(0));
        let mut session = build(graph.clone(), partial)
            .expect("a symbolic edge must keep its producer and consumer on the same provider");
        let report = &session.placement_plan().unwrap().heterogeneous;
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement, report.node_placement);
        assert_eq!(plan.node_placement[&neg], EpId(1));
        assert_eq!(plan.node_placement[&nonzero], EpId(0));
        assert_eq!(plan.node_placement[&shape], EpId(0));
        assert_eq!(plan.transfers.len(), 1);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [1, 1]);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(stats()[2], 3);
    let before = stats();
    let conflicting = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(0));
    let assert_pin_cut_error = |result: Result<crate::InferenceSession>| {
        let error = result
            .err()
            .expect("a symbolic tensor cannot cross a pinned cut");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("(coords)") && placement_summary.contains("EpId(0)")
                    && placement_summary.contains("EpId(1)") && placement_summary.contains("specialize")),
            "{error}"
        );
    };
    assert_pin_cut_error(build(graph.clone(), conflicting));
    assert_eq!(
        stats(),
        before,
        "conflicting pins must not query the factory"
    );
    let exposed = control
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1));
    assert_pin_cut_error(build(graph.clone(), exposed));
    assert_eq!(
        stats(),
        before,
        "reject a symbolic Device cut before querying the factory"
    );

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("expected private symbolic coordinates");
    };
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    let inferred = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(0));
    for control in [control, inferred] {
        let error = build(related.clone(), control)
            .err()
            .expect("an unproved shape relation cannot cross a fixed assignment");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("source shape relation")
                    && placement_summary.contains("is not private to one selected region")),
            "{error}"
        );
    }
    assert_eq!(
        stats()[2],
        before[2],
        "reject an unproved shape relation before Compile"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn static_whole_device_accepts_private_symbolic_geometry_but_not_symbolic_ports() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-private-symbolic-edge",
        "plugin_device_profile.c",
    );
    // SAFETY: this test owns the fixture and the synchronous counter callback
    // writes three values without retaining the supplied pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats = |image: &libloading::Library| {
        let counts =
            unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }
                .unwrap();
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    // SAFETY: the fixture owns its Device allocations and completes writes on Flush.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path.clone(),
            Some("whole".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let device = Arc::new(crate::PluginExecutionProvider::new(spec, cpu_slot(1).provider).unwrap());
    let mut graph = build_chain(&["Deferred", "Deferred"]);
    graph.set_opset_import("fixture", 1);
    let nodes = graph.topological_order().unwrap();
    for &node in &nodes {
        graph.node_mut(node).set_domain("fixture");
    }
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([2]));
    }
    let private = graph.node(nodes[0]).outputs()[0].unwrap();
    let dynamic = nxrt_ir::Dim::Symbolic(graph.intern_symbol("private_rows"));
    graph.value_mut(private).set_shape(vec![dynamic]);
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(device.clone())
            .placement_control(PlacementControl::new())
            .build()
    };
    let mut session = build(graph.clone())
        .expect("static public ports can enclose provider-owned dynamic geometry");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(plan.partitions[0].nodes, nodes);
    assert_eq!(session.graph().value(private).shape(), [dynamic]);
    let input = Tensor::from_f32(&[2], &[5., 2.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [6., 2.]
    );
    assert_eq!(stats(&image), [1, 1, 1]);
    drop(session);

    for port in [graph.inputs()[0], graph.outputs()[0]] {
        let mut exposed = graph.clone();
        exposed.value_mut(port).set_shape(vec![dynamic]);
        assert!(matches!(
            validate_device_source(&exposed, &device),
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains(exposed.value(port).name.as_ref().unwrap())
        ));
        assert!(build(exposed).is_err());
    }

    let mut unknown_rank = graph.clone();
    unknown_rank.value_mut(private).clear_shape();
    let mut container = graph.clone();
    container
        .value_mut(private)
        .set_declared_type(Some(nxrt_ir::onnx::TypeProto {
            value: Some(nxrt_ir::onnx::type_proto::Value::SequenceType(
                Default::default(),
            )),
            ..Default::default()
        }));
    for invalid in [unknown_rank, container] {
        assert!(matches!(
            validate_device_source(&invalid, &device),
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains("must be a tensor with known rank")
        ));
        assert!(build(invalid).is_err());
    }
    let mut unknown_weight = graph.clone();
    let weight = unknown_weight.create_named_value("weight", DataType::Float32, static_shape([2]));
    unknown_weight.set_initializer(weight, inline_f32(&[2], &[0., 0.]));
    unknown_weight.value_mut(weight).set_shape(vec![dynamic]);
    assert!(matches!(
        validate_device_source(&unknown_weight, &device),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("weight")
    ));
    assert!(build(unknown_weight).is_err());
    assert_eq!(
        stats(&image),
        [1, 1, 1],
        "invalid boundaries do not reach the factory"
    );

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-private-symbolic-edge-cuts",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the separate fixture for governed cuts.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let (governed, ledger, _) = deferred_region_provider(path, "ordered");
    let (mut partial, _) = deferred_device_graph();
    let private = partial.outputs()[0];
    let dynamic = nxrt_ir::Dim::Symbolic(partial.intern_symbol("private_rows"));
    partial.value_mut(private).set_shape(vec![dynamic]);
    let output = partial.create_named_value("public", DataType::Float32, static_shape([1]));
    partial.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(private)],
        vec![output],
    ));
    partial.set_outputs(vec![output]);
    let governed = Arc::new(governed.with_mixed_device_placement(0).unwrap());
    let builder = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(governed.clone())
    };
    for assigned in [false, true] {
        let before = stats(&image);
        let builder = builder(partial.clone());
        let result = if assigned {
            builder.placement_control(PlacementControl::new()).build()
        } else {
            builder.build()
        };
        let error = result
            .err()
            .expect("private symbolic geometry cannot become a cut");
        assert!(matches!(
            &error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("No permitted region cover was found")
        ));
        assert_eq!(
            stats(&image)[2],
            before[2],
            "never compile across an unproved cut"
        );
    }
    partial.value_mut(private).set_shape(static_shape([1]));
    let before = stats(&image);
    assert!(
        builder(partial)
            .placement_control(PlacementControl::new())
            .build()
            .is_err()
    );
    assert!(
        stats(&image)[1] > before[1] + 1,
        "fixed geometry still allows cut probes"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn exclusive_standard_device_keeps_its_factory_and_reports_the_compiled_ordinal() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::abi::PluginHardwareDevice;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-standard-device",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the fixture is owned by this test, and both counter callbacks
    // stay borrowed from the loaded image.
    let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
    let (counts, probes) = unsafe {
        (
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap(),
            fixture
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_memory_probes\0")
                .unwrap(),
        )
    };
    let stats = || {
        let mut result = [0; 3];
        // SAFETY: the fixture writes exactly three counters before returning.
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let cpu =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let plugin_with_geometry = |enumeration, geometry, ordinal| {
        // SAFETY: the fixture allocates its own ports and completes writes on Flush.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                Some("ordered".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(enumeration),
                geometry,
            )
        }
        .unwrap();
        let ep = crate::PluginExecutionProvider::new(spec, cpu.clone()).unwrap();
        Arc::new(if let Some(ordinal) = ordinal {
            ep.prefer_probed_mixed_device_placement(ordinal)
        } else {
            ep
        })
    };
    let plugin = |enumeration, ordinal| {
        plugin_with_geometry(enumeration, PluginDeviceGeometry::Static, ordinal)
    };
    let slot = EpId(1);
    let build_with_control = |graph, plugin, control| {
        crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(plugin))
            .placement_control(control)
            .build()
    };
    let build = |graph, plugin| {
        build_with_control(
            graph,
            plugin,
            PlacementControl::new().require_exclusive(slot),
        )
    };

    let (graph, writer) = deferred_device_graph();
    for mut invalid in [build_chain(&["Relu", "Relu"]), graph.clone()] {
        let rows = invalid.intern_symbol("rows");
        let input_id = invalid.inputs()[0];
        invalid.value_mut(input_id).set_shape(vec![rows.into()]);
        let all_nodes = invalid.nodes().keys().collect();
        for control in [
            PlacementControl::new().require_exclusive(slot),
            PlacementControl::new().exclude_ep(EpId(0)),
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes(all_nodes), slot),
        ] {
            let error = build_with_control(
                invalid.clone(),
                plugin(PluginDeviceEnumeration::Plugin, None),
                control,
            )
            .err()
            .expect("static Device cannot bind a symbolic public input");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains("(x) has unknown rank or symbolic shape")
                        && placement_summary.contains("Specialize this value")),
                "{error}"
            );
        }
        let stale = build_with_control(
            invalid,
            plugin(PluginDeviceEnumeration::Plugin, None),
            PlacementControl::new()
                .require_exclusive(slot)
                .pin_region(crate::RegionSelector::Nodes([NodeId(99)].into()), slot),
        )
        .err()
        .expect("pin validation must precede the fixed-port error");
        assert!(
            stale.to_string().contains("stale or missing node"),
            "{stale}"
        );
    }
    assert_eq!(
        stats(),
        [0; 3],
        "invalid boundaries do not reach the factory"
    );

    let self_enumerated = PluginDeviceEnumeration::Plugin;
    let device = DeviceId::new(DeviceType::Custom(42), 7);
    let input = Tensor::from_f32(&[1], &[4.]).unwrap();
    for hint in [None, Some(7)] {
        let before = stats();
        let mut session = build(graph.clone(), plugin(self_enumerated, hint))
            .expect("an assigned standard Device does not need a caller-bound ordinal");
        let report = session.placement_plan().unwrap();
        assert_eq!(report.heterogeneous.node_placement[&writer], slot);
        assert_eq!(report.heterogeneous.partitions[0].device, device);
        assert_eq!(report.partitions[0].device, device);
        assert_eq!(
            report
                .ep_summaries
                .iter()
                .find(|summary| summary.ep == slot)
                .unwrap()
                .device,
            device
        );
        assert!(report.total_estimated_time.is_none());
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.partitions[0].device, device);
        assert_eq!(cover.partitions.len(), 1);
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(stats(), before.map(|count| count + 1));
    }

    let mut chain = graph.clone();
    let y = chain.outputs()[0];
    let z = chain.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut tail = Node::new(NodeId(0), "Deferred", vec![Some(y)], vec![z]);
    tail.set_domain("fixture");
    chain.insert_node(tail);
    chain.set_outputs(vec![z]);
    let before = stats();
    for (source, control) in [
        (
            graph.clone(),
            PlacementControl::new()
                .require_exclusive(slot)
                .max_device_bytes(slot, 1 << 20),
        ),
        (
            chain.clone(),
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([writer].into()), slot),
        ),
    ] {
        assert!(matches!(
            build_with_control(source, plugin(self_enumerated, None), control),
            Err(SessionError::UnsupportedOp { .. })
        ));
    }
    assert_eq!(
        stats(),
        before,
        "a memory ceiling or partial pin cannot admit whole compilation"
    );
    for hint in [None, Some(7)] {
        let before = stats();
        let decline = build(chain.clone(), plugin(self_enumerated, hint))
            .err()
            .expect("assignment does not authorize a new factory");
        assert!(
            matches!(
                decline,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                )
            ),
            "{decline}"
        );
        assert_eq!(
            stats(),
            [before[0] + 1, before[1] + 1, before[2]],
            "a partial whole claim must not Compile"
        );
    }

    let wrong = build(graph.clone(), plugin(self_enumerated, Some(6)))
        .err()
        .expect("a compile on a different ordinal cannot satisfy the assignment");
    assert!(
        wrong.to_string().contains("different Device ordinal"),
        "{wrong}"
    );
    assert_eq!(stats(), [5, 5, 3]);

    let hardware = |ordinal| {
        PluginDeviceEnumeration::Explicit(PluginHardwareDevice::new(
            nxrt_api::OrtHardwareDeviceType_GPU,
            42,
            ordinal,
        ))
    };
    let explicit = |ordinal| plugin(hardware(ordinal), None);
    let mut session = build(graph.clone(), explicit(7))
        .expect("an explicit hardware candidate authorizes whole-region admission");
    let report = session.placement_plan().unwrap();
    assert_eq!(report.heterogeneous.node_placement[&writer], slot);
    assert_eq!(report.partitions[0].device, device);
    let cover = session.heterogeneous_plan().unwrap();
    assert_eq!(cover.partitions[0].device, device);
    assert_eq!(cover.partitions.len(), 1);
    assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [5.]);
    drop(session);
    assert_eq!(stats(), [6, 6, 4]);
    assert!(matches!(
        build(chain.clone(), explicit(7)),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(
        stats(),
        [7, 7, 4],
        "an explicit candidate cannot Compile a partial claim"
    );
    let tagged = plugin(hardware(7), Some(7));
    let strict = crate::session_build::build_ordered_with_mode(
        chain,
        weights(),
        crate::ExecutionProviderOrder::new(tagged),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    );
    assert!(matches!(
        strict,
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(
        stats(),
        [8, 8, 4],
        "an explicit candidate does not opt into a replacement factory"
    );
    let error = build(graph.clone(), explicit(6))
        .err()
        .expect("the factory must reject the wrong explicit candidate");
    assert!(
        error
            .to_string()
            .contains("explicit GPU candidate for vendor 42 at ordinal 7"),
        "{error}"
    );
    assert_eq!(
        stats(),
        [9, 8, 4],
        "a rejected candidate cannot reach GetCapability or Compile"
    );
    let mut symbolic = graph;
    let extent = nxrt_ir::Dim::Symbolic(symbolic.intern_symbol("rows"));
    for id in [symbolic.inputs()[0], symbolic.outputs()[0]] {
        symbolic.value_mut(id).set_shape(vec![extent]);
    }
    let symbolic_plugin =
        plugin_with_geometry(hardware(7), PluginDeviceGeometry::Symbolic, Some(6));
    let mut session = build(symbolic, symbolic_plugin)
        .expect("symbolic geometry must preserve the explicit ordinal, not the probe hint");
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].device,
        device
    );
    for values in [&[2., 4.][..], &[5.][..]] {
        let input = Tensor::from_f32(&[values.len()], values).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        let mut expected = values.to_vec();
        expected[0] += 1.;
        assert_eq!(output[0].shape, [values.len()]);
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    // SAFETY: this callback only reads a fixture-global counter.
    assert_eq!(
        unsafe { probes() },
        0,
        "assignment must not probe or replace the factory"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_compile_failure_never_retries_or_falls_back() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-failure",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "fail-compile");
    let error = crate::InferenceSession::builder()
        .model_graph(deferred_device_graph().0, Default::default())
        .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
        .build()
        .err()
        .expect("Compile failure must reach the caller");
    assert!(
        error
            .to_string()
            .contains("injected Deferred Compile failure"),
        "{error}"
    );
    assert_eq!(stats(), [0, 0, 0, 1]);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_distinct_fallback_authorizes_only_a_complete_program() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "distinct-device-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "ordered");
    let host = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
    let provider =
        crate::PluginExecutionProvider::new(fixture.spec().clone(), Arc::new(host)).unwrap();
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |graph| {
        crate::InferenceSession::from_graph_with_providers(
            graph,
            weights(),
            Path::new("."),
            crate::ExecutionProviderOrder::new(device.clone()),
            Some(cpu_slot(1).provider),
        )
    };
    let (mut graph, _) = deferred_device_graph();
    let session = build(graph.clone()).unwrap();
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    device.resident_program_source(&session).unwrap();
    let middle = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(middle)], vec![z]));
    graph.set_outputs(vec![z]);
    assert!(matches!(
        build(graph),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 1);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_governed_cover_reuses_the_configured_host_context_after_whole_declines() {
    let (mut graph, head) = deferred_device_graph();
    let y = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    let bridge = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(z)], vec![out]);
    node.set_domain("fixture");
    let tail = graph.insert_node(node);
    graph.set_outputs(vec![out]);
    for (profile, hetero_enabled, listed_host, fallback_matches, expected_host_slot) in [
        ("ordered", true, false, Some(true), Some(4)),
        ("ordered", false, false, Some(true), None),
        ("ordered", true, false, Some(false), None),
        ("ordered", true, true, Some(false), None),
        ("ordered", true, true, Some(true), Some(4)),
        ("fail-compile", true, false, Some(true), Some(4)),
        ("ordered", true, true, None, Some(3)),
        ("fail-compile", true, true, None, Some(3)),
        ("ordered", true, false, None, None),
    ] {
        let label = format!(
            "ordered-host-completion-{profile}-{hetero_enabled}-{listed_host}-{fallback_matches:?}"
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, profile);
        let host = cpu_slot(4).provider;
        let provider =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone()).unwrap();
        let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
        let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
            .then(Arc::new(AcceleratorEp::new(vec![])))
            .then(device)
            .then(if listed_host {
                host.clone()
            } else {
                Arc::new(AcceleratorEp::new(vec![]))
            });
        let fallback = fallback_matches.map(|matching| {
            if matching {
                host.clone()
            } else {
                cpu_slot(4).provider
            }
        });
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            hetero_enabled,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        );
        if let Some(host_slot) = expected_host_slot {
            let host_slot = EpId(host_slot);
            if profile == "fail-compile" {
                let error = built
                    .err()
                    .expect("an accepted mixed Compile failure is terminal");
                assert!(
                    error
                        .to_string()
                        .contains("injected Deferred Compile failure"),
                    "{error}"
                );
                assert_eq!(stats()[3], 1);
                assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
                continue;
            }
            let mut session =
                built.expect("the configured Host can complete the ordered Device cover");
            assert!(Arc::ptr_eq(session.allocation_provider(), &host));
            let plan = &session.routing().unwrap().program.plan;
            let [first, middle, last] = plan.partitions.as_slice() else {
                panic!("expected Device/Host/Device placement");
            };
            for (region, id) in [(first, head), (last, tail)] {
                assert_eq!(region.ep, EpId(2));
                assert_eq!(region.nodes, [id]);
                assert!(region.is_compiled_device());
            }
            assert_eq!(middle.ep, host_slot);
            assert_eq!(middle.nodes, [bridge]);
            assert!(matches!(
                middle.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert_eq!(
                plan.transfers
                    .iter()
                    .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
                    .collect::<Vec<_>>(),
                [(y, EpId(2), host_slot), (z, host_slot, EpId(2))]
            );
            for (value, expected) in [(-4., 1.), (3., 5.)] {
                let input = Tensor::from_f32(&[1], &[value]).unwrap();
                assert_eq!(
                    session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                    [expected]
                );
            }
            assert_eq!(stats()[3], 2);
            drop(session);
        } else {
            let error = built
                .err()
                .expect("an unauthorized Host context must not complete the Device cover");
            assert!(
                matches!(&error, SessionError::UnsupportedOp { op_type, .. }
                if op_type == "Deferred"),
                "{label}: {error}"
            );
            assert_eq!(stats()[3], 0, "{label}");
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn selected_device_cover_prices_only_reported_lowered_work() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "lowered-device-work",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "priced-negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut profile = DeviceProfile::new("fixture Device calibration");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.launch_overhead = Some(Duration::from_micros(2));
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dispatch_overhead(Duration::from_micros(3));
    let mut graph = build_chain(&["Neg", "Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let planner = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), cpu),
        EpCandidate::new(EpId(1), device, hardware),
    ])
    .with_control(
        PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(0)),
    );
    for (level, expected) in [
        (
            crate::OptimizationLevel::None,
            Some(PlacementCost::estimate(Duration::from_micros(37), 28)),
        ),
        (crate::OptimizationLevel::All, None),
    ] {
        let report = planner.plan_for_session(
            &graph,
            Some(&weights),
            &limits,
            Some(crate::placement::SessionRegionPlanning {
                model_path: None,
                preparation: crate::PreparationOptions {
                    level,
                    ..crate::PreparationOptions::DISABLED
                },
                weights: &weights,
                compare_unpinned_covers: true,
            }),
        );
        if crate::session_build::hetero_placement_env_enabled(true) {
            let report = report.unwrap();
            let [device, host] = report.partitions.as_slice() else {
                panic!("expected the original pinned Device and Host claims");
            };
            assert_eq!(device.ep, EpId(1));
            assert_eq!(device.estimated_compute_cost, expected);
            assert_eq!(host.estimated_compute_cost, None);
            assert_eq!(report.total_estimated_time, None);
        } else {
            assert!(report.is_err());
        }
        assert_eq!(stats()[3], 0, "work reporting must not call Compile");
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn selected_device_cover_prices_physical_transfers_without_inventing_work() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "physical-device-cover-cost",
        "plugin_ordered_regions.c",
    );
    let (session, _, stats) = deferred_region_session(path, "ordered", true);
    let routing = session.exec.routing().unwrap();
    let plan = &routing.program.plan;
    let graph = &routing.program.graph;
    let [edge] = plan.transfers.as_slice() else {
        panic!("one Device-to-Host copy should appear in the cover");
    };
    assert_eq!(edge.from, DeviceId::new(DeviceType::Custom(42), 7));
    assert_eq!(edge.to, DeviceId::cpu());
    let device = &routing.program.providers[&edge.from_ep];
    assert_eq!(device.device_id(), DeviceId::cpu());
    let candidates = || {
        routing
            .program
            .providers
            .iter()
            .map(|(&ep, provider)| EpCandidate::from_provider(ep, provider.clone()))
            .collect::<Vec<_>>()
    };
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::from(edge.from),
        DeviceKey::from(edge.to),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pinned_bandwidth: Some(2.0e6),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let planner = PlacementPlanner::new(candidates()).with_cost_model(model);
    let breakdown = planner.lowered_cover_cost(graph, plan).unwrap();
    assert_eq!(breakdown.regions, [None, None, None]);
    assert_eq!(
        breakdown.transfers,
        [Some(PlacementCost::estimate(Duration::from_micros(7), 4))]
    );
    assert_eq!(breakdown.total, None);

    let mut wrong_device = plan.clone();
    wrong_device
        .partitions
        .iter_mut()
        .find(|region| region.ep == edge.from_ep)
        .unwrap()
        .device = DeviceId::new(DeviceType::Custom(42), 8);
    assert!(planner.lowered_cover_cost(graph, &wrong_device).is_err());

    let mut wrong_transfer = plan.clone();
    wrong_transfer.transfers[0].from = DeviceId::new(DeviceType::Custom(42), 8);
    let error = planner
        .lowered_cover_cost(graph, &wrong_transfer)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match the selected device")
    );

    let replacement = device
        .as_any()
        .unwrap()
        .downcast_ref::<crate::PluginExecutionProvider>()
        .unwrap()
        .with_mixed_device_placement(0)
        .unwrap();
    let mut replaced = candidates();
    replaced
        .iter_mut()
        .find(|candidate| candidate.ep == edge.from_ep)
        .unwrap()
        .provider = Arc::new(replacement);
    let error = PlacementPlanner::new(replaced)
        .lowered_cover_cost(graph, plan)
        .unwrap_err();
    assert!(error.to_string().contains("offering provider"), "{error}");
    assert_eq!(stats()[3], 1, "pricing must not recompile a region");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_unexecutable_legacy_splits_allow_a_closed_device_host_cover() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    let bridge = graph.node(nodes[1]);
    let offer = SourceRegionClaim {
        node_ids: vec![bridge.id()],
        input_values: bridge.input_values().collect(),
        output_values: bridge.output_values().collect(),
        lowered_work: None,
    };
    for (device_peer, graph_claim, fallback, governed_cuts) in [
        (true, false, false, true),
        (false, true, false, true),
        (false, false, false, true),
        (true, false, true, true),
        (false, true, true, true),
        (true, false, false, false),
        (false, true, false, false),
    ] {
        let label = format!(
            "ordered-ineligible-split-{device_peer}-{graph_claim}-{fallback}-{governed_cuts}"
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let mut host = AcceleratorEp::new(vec![]);
        host.device = DeviceId::cpu();
        host.host_model_paths = Some(ModelPathLog::default());
        host.host_offers = Some(Vec::new());
        host.host_retained_offers = Some(vec![offer.clone()]);
        host.return_host_artifact = true;
        let host = Arc::new(host);
        let completion = cpu_slot(4);
        let context: Arc<dyn ExecutionProvider> = if fallback {
            completion.provider.clone()
        } else {
            host.clone()
        };
        let device = crate::PluginExecutionProvider::new(fixture.spec().clone(), context).unwrap();
        let device = Arc::new(if governed_cuts {
            device.with_mixed_device_placement(0).unwrap()
        } else {
            device
        });
        let mut head = AcceleratorEp::new(vec!["Neg"]);
        if graph_claim {
            head.graph_claims.push("Neg");
        }
        head.device = DeviceId::new(
            if device_peer {
                DeviceType::Custom(24)
            } else {
                DeviceType::Mlx
            },
            0,
        );
        let mut middle = AcceleratorEp::new(vec!["Relu"]);
        middle.device = if device_peer {
            DeviceId::new(DeviceType::Custom(25), 0)
        } else {
            DeviceId::cpu()
        };
        let head = Arc::new(head);
        let middle = Arc::new(middle);
        let limits = OnnxLoadLimits::default();
        let providers: [Arc<dyn ExecutionProvider>; 4] =
            [head.clone(), middle.clone(), device.clone(), host.clone()];
        let slots: Vec<_> = providers
            .into_iter()
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                provider,
                ep: EpId(id),
            })
            .chain(std::iter::once(completion.clone()))
            .collect();
        let PlacementDecision::Heterogeneous(legacy) =
            classify_placement(&graph, &slots, &limits).unwrap()
        else {
            panic!("the legacy providers must cover the source");
        };
        assert_eq!(legacy.transfers.len(), 2);
        assert_eq!(
            legacy
                .transfers
                .iter()
                .all(|edge| !edge.from.is_host_accessible() && !edge.to.is_host_accessible()),
            device_peer
        );
        if graph_claim {
            let discovery = classify_ordered_mixed_placement(&graph, &slots, &limits).unwrap();
            assert!(
                matches!(discovery, OrderedMixedPlacement::GraphClaimConflict { placement_summary }
                    if placement_summary.contains("graph-backed claim")),
                "{label}: a standalone kernel cannot execute the selected graph claim"
            );
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(head)
                .then(middle)
                .then(device)
                .then(host.clone()),
            false,
            true,
            fallback.then(|| completion.provider.clone()),
            None,
            &limits,
        );
        if !governed_cuts {
            assert!(
                matches!(built, Err(SessionError::OrderedProviderDeclined { reason })
                    if reason.contains("unsupported operator ai.onnx::Relu")),
                "{label}: keep the original primary decline without a certified cover"
            );
            assert_eq!(stats()[3], 0);
            continue;
        }
        let mut session = built.unwrap_or_else(|error| panic!("{label}: {error}"));
        let plan = session.routing().map(|routes| &routes.program.plan);
        if fallback {
            assert!(plan.is_none());
            assert!(Arc::ptr_eq(
                session.allocation_provider(),
                &completion.provider
            ));
        } else {
            let plan = plan.unwrap();
            let [first, middle, last] = plan.partitions.as_slice() else {
                panic!("{label}: expected three regions");
            };
            let owners = if device_peer || graph_claim {
                [EpId(2), EpId(3), EpId(2)]
            } else {
                [EpId(0), EpId(1), EpId(0)]
            };
            assert_eq!([first.ep, middle.ep, last.ep], owners);
            assert_eq!(plan.transfers.len(), 2);
        }
        let expect_device_cover = (device_peer || graph_claim) && !fallback;
        assert_eq!(stats()[3], if expect_device_cover { 2 } else { 0 });
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(expect_device_cover)
        );
        for value in [-4., 3.] {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [value.min(0.)]
            );
        }
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_host_cover_recovers_across_a_declined_strict_device_slot() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, second, third] = graph.topological_order().unwrap().try_into().unwrap();
    let offer = |node_ids: Vec<NodeId>| SourceRegionClaim {
        input_values: graph.node(node_ids[0]).input_values().collect(),
        output_values: graph
            .node(*node_ids.last().unwrap())
            .output_values()
            .collect(),
        node_ids,
        lowered_work: None,
    };
    for allow_cuts in [false, true] {
        let label = format!("strict-device-between-host-offers-{allow_cuts}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let mut head = AcceleratorEp::new(vec![]);
        head.host_model_paths = Some(ModelPathLog::default());
        head.host_offers = Some(vec![offer(vec![first, second]), offer(vec![first])]);
        head.return_host_artifact = true;
        let mut completion = AcceleratorEp::new(vec![]);
        completion.device = DeviceId::cpu();
        completion.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            )));
        completion.host_model_paths = Some(ModelPathLog::default());
        completion.host_retained_offers = Some(vec![offer(vec![second])]);
        completion.host_offers = Some(vec![offer(vec![second, third])]);
        completion.return_host_artifact = true;
        let head = Arc::new(head);
        let completion = Arc::new(completion);
        let device =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), completion.clone())
                .unwrap();
        assert!(device.device_id().is_host_accessible());
        let device = Arc::new(if allow_cuts {
            device.with_mixed_device_placement(0).unwrap()
        } else {
            device
        });
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights,
            crate::ExecutionProviderOrder::new(head.clone()).then(device),
            false,
            true,
            Some(completion.clone()),
            None,
            &limits,
        )
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        let plan = &session.routing().unwrap().program.plan;
        let expected = if allow_cuts {
            vec![
                (EpId(1), vec![first]),
                (EpId(2), vec![second]),
                (EpId(1), vec![third]),
            ]
        } else {
            vec![(EpId(0), vec![first]), (EpId(2), vec![second, third])]
        };
        assert_eq!(plan.is_compiled_host_cover(), !allow_cuts);
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.clone()))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            head.compiled_host_claims.lock().unwrap().len(),
            usize::from(!allow_cuts)
        );
        assert_eq!(completion.compiled_host_claims.lock().unwrap().len(), 1);
        assert_eq!(stats()[3], if allow_cuts { 2 } else { 0 });
        for value in [-1., 2.] {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [value.min(0.)]
            );
        }
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_custom_device_cover_can_win_without_a_terminal_fallback() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-custom-device-without-terminal-fallback",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let order = crate::ExecutionProviderOrder::new(host.clone()).then(device);
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            None,
            None,
            &limits,
        )
    };
    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
    let mut session = build(graph.clone()).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &host));
    let plan = &session.routing().unwrap().program.plan;
    let [device, host_region] = plan.partitions.as_slice() else {
        panic!("expected Device and listed Host regions");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[relu][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(0), deferred)
    );
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 1);

    let mut uncovered = graph;
    uncovered.node_mut(writer).set_op_type("Unclaimed");
    assert!(matches!(
        build(uncovered),
        Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
            if domain == "fixture" && op_type == "Unclaimed"
                && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
    ));
    assert_eq!(stats()[3], 1, "an unclaimed source must not reach Compile");
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before + 1);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 2);

    let (mut symbolic, [writer, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    symbolic.set_opset_import("fixture", 1);
    symbolic.node_mut(writer).set_op_type("Deferred");
    symbolic.node_mut(writer).set_domain("fixture");
    let deferred = symbolic.node(writer).outputs()[0].unwrap();
    symbolic
        .value_mut(symbolic.inputs()[0])
        .set_shape(static_shape([2]));
    symbolic.value_mut(deferred).set_shape(static_shape([2]));
    let coords = symbolic.node(nonzero).outputs()[0].unwrap();
    let mut session =
        build(symbolic.clone()).expect("the symbolic coordinates stay private to Host");
    let plan = &session.routing().unwrap().program.plan;
    let [device, host_region] = plan.partitions.as_slice() else {
        panic!("expected Device computation and private Host coordinates");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("only the fixed Device result may cross to Host");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(0), deferred)
    );
    assert!(!nxrt_ir::is_fully_static(
        plan.legalized_graph
            .as_deref()
            .unwrap()
            .value(coords)
            .shape()
    ));
    for (input, count) in [([0., 0.], 1), ([3., 1.], 2)] {
        let x = Tensor::from_f32(&[2], &input).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before + 1);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 3);

    let mut container = symbolic.clone();
    let sequence = container.create_named_value("unused_sequence", DataType::Undefined, vec![]);
    container
        .value_mut(sequence)
        .set_declared_type(Some(nxrt_ir::onnx::TypeProto {
            value: Some(nxrt_ir::onnx::type_proto::Value::SequenceType(
                Default::default(),
            )),
            ..Default::default()
        }));
    let rows = symbolic.intern_symbol("unproved_cut");
    symbolic.value_mut(deferred).set_shape(vec![rows.into()]);
    assert!(matches!(
        build(symbolic),
        Err(SessionError::OrderedProviderDeclined { reason })
            if reason.contains("cpu_ep") && reason.contains("Deferred")
    ));
    assert_eq!(
        stats()[3],
        2,
        "a symbolic cut must not reach Device Compile"
    );
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before + 2);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 4);

    let Err(error) = build(container) else {
        panic!("source with a declared container unexpectedly built");
    };
    assert!(
        matches!(&error, SessionError::OrderedProviderDeclined { reason }
            if reason.contains("cpu_ep") && reason.contains("Deferred")),
        "{error}"
    );
    assert_eq!(stats()[3], 2);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before + 3);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 5);
    assert_eq!(
        ORDERED_LEGACY_DISCOVERY_AT_DEVICE_ATTEMPT.get(),
        before + 3,
        "a declared container must keep legacy discovery before its Device retry"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_compile_only_fallback_completes_custom_device_cover_without_leaf_discovery() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-custom-device-with-fallback",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), fallback.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let requested = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Abs",
                requires_retained: true,
                compiled: Arc::new(Default::default()),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let order = crate::ExecutionProviderOrder::new(requested).then(device);
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
    };
    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let mut session = build(graph).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected Device and terminal Host fallback regions");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!((host.ep, host.nodes.as_slice()), (EpId(2), &[relu][..]));
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(2), deferred)
    );
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);

    // The Device/Host cut is fixed; only the Host's NonZero output is symbolic.
    let (mut symbolic, [writer, ..]) = private_symbolic_host_graph_with_negation();
    symbolic.set_opset_import("fixture", 1);
    symbolic.node_mut(writer).set_op_type("Deferred");
    symbolic.node_mut(writer).set_domain("fixture");
    assert!(matches!(
        build(symbolic),
        Err(SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { provider, reason }))
            if provider == "cpu_ep" && reason.contains("Deferred")
    ));
    assert_eq!(
        stats()[3],
        1,
        "symbolic geometry must not add another Device Compile"
    );
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_host_compiler_does_not_shadow_a_resident_device_retry() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-host-wrapper-with-resident-device",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let plugin = crate::PluginExecutionProvider::new(fixture.spec().clone(), fallback.clone())
        .unwrap()
        .with_mixed_device_placement(0)
        .unwrap();
    let mut wrapper = AcceleratorEp::new(vec![]);
    wrapper.device = plugin.device_id();
    wrapper.reported_device_type = Some(plugin.device_type());
    wrapper.resident_plugin = Some(plugin);
    wrapper.host_model_paths = Some(ModelPathLog::default());
    let other = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(SubsetCompiler {
            native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
            op: "Abs",
            requires_retained: true,
            compiled: Arc::new(Default::default()),
            fail_compile: Arc::new(Default::default()),
            work_requests: None,
        }));
    let order = crate::ExecutionProviderOrder::new(Arc::new(wrapper)).then(Arc::new(other));
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
    };
    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let (private, _) = private_symbolic_host_graph_with_negation();
    let mut session = build(private).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    assert!(session.single().is_some());
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    assert_eq!(stats()[3], 0);
    drop(session);

    let mut session = build(graph).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert_eq!(
        plan.partitions
            .iter()
            .map(|region| (region.ep, region.is_compiled_device()))
            .collect::<Vec<_>>(),
        [(EpId(0), true), (EpId(2), false), (EpId(0), true)]
    );
    assert_eq!(stats()[3], 2);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_compile_only_retry_checks_source_budget_after_whole_only_probes() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-whole-only-source-budget",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "negating");
    let mut context = AcceleratorEp::new(vec![]);
    context.device = DeviceId::new(DeviceType::Custom(42), 7);
    context.reported_device_type = Some(DeviceType::Cpu);
    let context = Arc::new(context);
    let wrapper = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.resident_plugin = Some(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), context.clone()).unwrap(),
        );
        Arc::new(provider)
    };
    let order = crate::ExecutionProviderOrder::new(wrapper()).then(wrapper());
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let build = |source, fallback, limits| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            fallback,
            None,
            limits,
        )
    };

    let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(graph.clone(), Some(fallback.clone()), &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            requested: 2,
            maximum: 1,
        }))
    ));
    let session = build(graph.clone(), Some(fallback.clone()), &limits).unwrap();
    assert!(session.single().is_some());
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let mut dormant = graph;
    dormant.set_opset_import("custom.domain", 1);
    dormant.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(dormant.num_nodes()).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(dormant, None, &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(stats()[3], 0);
    assert_eq!(ORDERED_LEGACY_DISCOVERY_CALLS.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_compile_only_candidates_can_select_a_cover_without_legacy_discovery() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let mut decline_builds = None;
    for (host_op, legacy_candidate) in [
        ("Relu", false),
        ("Relu", true),
        ("Abs", true),
        ("Abs", false),
    ] {
        let label = format!("ordered-compiled-only-{host_op}-{legacy_candidate}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
        let compiled = Arc::new(AtomicUsize::new(0));
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: host_op,
                    requires_retained: true,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        );
        let plugin =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone()).unwrap();
        let device = Arc::new(plugin.with_mixed_device_placement(0).unwrap());
        let mut order = crate::ExecutionProviderOrder::new(cpu.clone()).then(device);
        if legacy_candidate {
            order = order.then(Arc::new(AcceleratorEp::new(vec![])));
        }
        let before = ORDERED_LEGACY_DISCOVERY_CALLS.get();
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            None,
            None,
            &limits,
        );
        let complete_cover = host_op == "Relu";
        assert_eq!(
            ORDERED_LEGACY_DISCOVERY_CALLS.get() - before,
            usize::from(legacy_candidate),
            "{label}: compile-only cohorts must not run legacy discovery, even after a decline"
        );
        if complete_cover {
            let mut session = built.unwrap_or_else(|error| panic!("{label}: {error}"));
            let owner: Arc<dyn ExecutionProvider> = cpu;
            assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(plan.transfers.len(), 2);
            assert_eq!(
                plan.partitions.iter().map(|p| p.ep).collect::<Vec<_>>(),
                [EpId(1), EpId(0), EpId(1)]
            );
            assert_eq!(compiled.load(Ordering::SeqCst), 1);
            assert_eq!(stats()[3], 2);
            let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [-3.]
            );
        } else {
            assert!(matches!(
                built,
                Err(SessionError::OrderedProviderDeclined { .. })
            ));
            assert_eq!(stats()[3], 0);
            // SAFETY: this test owns the fixture and the synchronous
            // callback fills exactly three counts while the image is live.
            let image = unsafe { libloading::Library::new(&path) }.unwrap();
            let mut builds = [0; 3];
            unsafe {
                image
                    .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                    .unwrap()(builds.as_mut_ptr());
            }
            if legacy_candidate {
                assert!(builds[1] > 0);
                decline_builds = Some(builds);
            } else {
                assert_eq!(
                    Some(builds),
                    decline_builds,
                    "the compile-only cohort must not retry the Device decline"
                );
            }
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn legacy_mixed_discovery_does_not_probe_compile_only_source_leaves() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "closed-source-leaf-discovery",
        "plugin_ordered_regions.c",
    );
    let (device, _, stats) = deferred_region_provider(path, "negating");
    let graph = build_chain(&["Neg", "Relu"]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let mut slots = [
        ProviderPlacement {
            ep: EpId(4),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(2),
            provider: device,
        },
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg", "Relu"])),
        },
    ];
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_ordered_mixed_placement(&graph, &slots, &limits),
        Ok(OrderedMixedPlacement::Admitted(
            PlacementDecision::SingleProvider(EpId(0))
        ))
    ));
    assert_eq!(
        SOURCE_LEAF_DISCOVERY_CALLS.get() - before,
        1,
        "only the legacy provider can make a standalone claim"
    );

    for (available, uncovered) in [(vec![], "Neg"), (vec!["Neg"], "Relu")] {
        slots[2].provider = Arc::new(AcceleratorEp::new(available));
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let error = classify_ordered_mixed_placement(&graph, &slots, &limits).unwrap_err();
        let SessionError::UnsupportedOp {
            op_type,
            execution_providers,
            reason,
            ..
        } = error
        else {
            panic!("keep the unsupported source diagnostic: {error}");
        };
        assert_eq!(op_type, uncovered);
        assert_eq!(execution_providers, "cpu_ep, fixture, accel_ep");
        assert!(reason.contains("cpu_ep: requires a closed source region"));
        assert!(reason.contains("fixture: requires a closed source region"));
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - before, 1);
    }

    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let first = view
        .node_index(graph.topological_order().unwrap()[0])
        .unwrap();
    let seed = SourceRegionClaim::from_membership(&view, &[first], |node| node == first);
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let error = plan_with_selected_host_regions(
        &graph,
        &slots[..2],
        vec![(slots[0].ep, seed)],
        &weights,
        None,
        &limits,
    )
    .unwrap_err();
    assert!(
        matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
            if op_type == "Relu" && reason.contains("requires a closed source region")),
        "{error}"
    );
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);

    let (custom_source, _) = deferred_device_graph();
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_ordered_mixed_placement(&custom_source, &slots, &limits),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(
        SOURCE_LEAF_DISCOVERY_CALLS.get() - before,
        1,
        "only the legacy provider inspects custom source operators"
    );
    assert_eq!(stats()[3], 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_implicit_cpu_nomination_does_not_hide_device_host_coverage() {
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    let values: Vec<_> = graph.values().keys().collect();
    for id in values {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    let bridge = graph.node(nodes[1]);
    let bridge_offer = SourceRegionClaim {
        node_ids: vec![bridge.id()],
        input_values: bridge.input_values().collect(),
        output_values: bridge.output_values().collect(),
        lowered_work: None,
    };
    let make_host = |memory: Option<&CpuMemoryResources>| {
        let mut host = AcceleratorEp::new(vec![]);
        host.device = DeviceId::cpu();
        host.host_model_paths = Some(ModelPathLog::default());
        host.host_offers = Some(Vec::new());
        host.host_retained_offers = Some(vec![bridge_offer.clone()]);
        host.return_host_artifact = true;
        if let Some(memory) = memory {
            host.inner = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
        }
        Arc::new(host)
    };
    for (hetero, same_host, whole_fallback, scoped) in [
        (true, true, false, false),
        (false, true, false, false),
        (true, false, false, false),
        (true, true, true, false),
        (true, true, false, true),
        (true, false, false, true),
        (true, true, true, true),
    ] {
        let label = format!("ordered-implicit-cpu-{hetero}-{same_host}-{whole_fallback}-{scoped}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let memory = scoped.then(|| {
            let manager = ProcessMemoryManager::new().unwrap();
            let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                1 << 20,
                0,
            )));
            CpuMemoryResources::default()
                .with_buffer_memory(CpuBufferMemory::governed(&manager, governor).unwrap())
                .unwrap()
        });
        let context = make_host(memory.as_ref());
        let listed = if same_host {
            context.clone()
        } else {
            make_host(memory.as_ref())
        };
        let resources = scoped.then(|| {
            Arc::new(
                ExecutionResources::new(context.resource_domain().unwrap().clone(), Vec::new())
                    .unwrap(),
            )
        });
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), context.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let fallback = whole_fallback.then(|| -> Arc<dyn ExecutionProvider> {
            if let Some(memory) = &memory {
                Arc::new(CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap())
            } else {
                cpu_slot(2).provider
            }
        });
        if hetero && same_host && !whole_fallback {
            let slots = [
                ProviderPlacement {
                    ep: EpId(0),
                    provider: listed.clone(),
                },
                ProviderPlacement {
                    ep: EpId(1),
                    provider: plugin.clone(),
                },
                cpu_slot(2),
            ];
            assert!(matches!(
                classify_ordered_mixed_placement(&graph, &slots, &OnnxLoadLimits::default()),
                Ok(OrderedMixedPlacement::Admitted(
                    PlacementDecision::SingleProvider(EpId(2))
                ))
            ));
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(listed.clone()).then(plugin),
            false,
            hetero,
            fallback.clone(),
            resources.clone(),
            &OnnxLoadLimits::default(),
        );
        if hetero && same_host && !whole_fallback {
            let mut session = built.expect("the implicit CPU cannot mask a listed closed cover");
            let owner: Arc<dyn ExecutionProvider> = context.clone();
            assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
            if let Some(resources) = &resources {
                let host = session.native_regions().next().unwrap();
                assert!(
                    host.execution_resources()
                        .is_some_and(|bound| Arc::ptr_eq(bound, resources))
                );
            }
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(plan.partitions.len(), 3);
            assert_eq!(
                plan.transfers
                    .iter()
                    .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
                    .collect::<Vec<_>>(),
                [
                    (bridge_offer.input_values[0], EpId(1), EpId(0)),
                    (bridge_offer.output_values[0], EpId(0), EpId(1)),
                ]
            );
            for (index, region) in plan.partitions.iter().enumerate() {
                assert_eq!(region.nodes, [nodes[index]]);
                assert_eq!(region.ep, EpId(u32::from(index != 1)));
                if index == 1 {
                    assert!(matches!(
                        region.execution,
                        PartitionExecution::CompiledHost(_)
                    ));
                } else {
                    assert!(region.is_compiled_device());
                }
            }
            assert_eq!(
                context.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&bridge_offer)
            );
            for (value, expected) in [(3., 0.), (-1., -1.), (-2., -2.)] {
                let input = Tensor::from_f32(&[1], &[value]).unwrap();
                assert_eq!(
                    session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                    [expected]
                );
            }
            drop(session);
            assert_eq!(stats()[3], 2);
        } else {
            if let Some(fallback) = &fallback {
                let session = built.expect("the explicit whole fallback keeps its priority");
                assert!(Arc::ptr_eq(session.allocation_provider(), fallback));
                assert!(session.routing().is_none());
            } else {
                assert!(
                    matches!(built, Err(SessionError::OrderedProviderDeclined { .. })),
                    "{label}"
                );
            }
            assert!(context.compiled_host_claims.lock().unwrap().is_empty());
            assert!(listed.compiled_host_claims.lock().unwrap().is_empty());
            assert_eq!(stats()[3], 0);
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn region_inventory_compiles_only_uncovered_host_suffix_and_publishes_feedback() {
    use crate::state::{
        GraphStateBinding, StateDecision, StateExtent, TensorSlot, TensorStateSpec,
    };
    let group = crate::SharedWeightGroup::new("mixed-feedback");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-split",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "ordered");
    let host: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let provider =
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone()).unwrap();
    let (mut graph, writer) = deferred_device_graph();
    let middle = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let suffix = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(middle)], vec![z]));
    graph.set_outputs(vec![z]);
    let built = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .weight_sharing_group(&group)
        .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(matches!(
            built,
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
            ))
        ));
        assert_eq!(stats(), [0; 4]);
        return;
    }
    let mut session = built.unwrap();
    assert!(
        Arc::ptr_eq(session.exec.allocation_provider(), &host),
        "the compiler fork must not replace the original session allocation owner"
    );
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(plan.partitions[1].nodes, [suffix]);
    assert!(matches!(
        plan.partitions[1].execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 1);
    session
        .visit_initial_node_execution_states(|_, _| panic!("hidden initial state"))
        .unwrap();
    session
        .visit_node_execution_states(|_, _| panic!("hidden live state"))
        .unwrap();
    for (value, expected) in [(-4., 0.), (4., 5.)] {
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
    }
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "counter".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(1)],
        }],
    )
    .unwrap();
    let mut feedback = session
        .bind_state(
            &spec,
            &[GraphStateBinding {
                slot: "counter",
                input: "x",
                output: "z",
            }],
        )
        .unwrap();
    let start = |value| {
        spec.start(vec![("counter", Tensor::from_f32(&[1], &[value]).unwrap())])
            .unwrap()
    };
    let head = start(-4.);
    let version = head.version().unwrap();
    let aborted = feedback
        .run_with_decision(head.reserve(&version).unwrap(), &[], |outputs| {
            assert_eq!(outputs[0].to_vec_f32(), [0.]);
            Ok(StateDecision::Abort)
        })
        .unwrap();
    assert!(aborted.is_none());
    assert_eq!(head.version().unwrap(), version);
    for expected in [0., 1.] {
        let step = feedback
            .run(head.reserve(&head.version().unwrap()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            step.state.get().get("counter").unwrap().to_vec_f32(),
            [expected]
        );
    }
    // Both failures occur after enqueue. Neither can publish a candidate.
    for (value, reason) in [
        (-1., "failed after enqueue"),
        (-2., "fixture replay fence failed"),
    ] {
        let failed = start(value);
        let before = failed.version().unwrap();
        let Err(error) = feedback.run(failed.reserve(&before).unwrap(), &[]) else {
            panic!("expected {reason}");
        };
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(failed.version().unwrap(), before);
        let pin = failed.pin().unwrap();
        assert_eq!(pin.get().get("counter").unwrap().to_vec_f32(), [value]);
        assert!(failed.reserve(&before).is_ok());
    }
    assert_eq!(stats()[3], 1);
    assert_eq!(group.stats().active_sessions, 1);
    drop(feedback);
    assert_eq!(group.stats().active_sessions, 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_rejects_cpu_only_and_propagates_capability_failure() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-decline",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "ordered");
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, Default::default())
            .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
            .build()
            .err()
            .expect("expected strict refusal")
    };
    let error = build(build_chain(&["Relu"]));
    assert!(
        matches!(
            error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
        ),
        "{error}"
    );
    // The fixture rejects any capability query for more than four nodes.
    // A callback error must not start singleton discovery.
    let error = build(build_chain(&["Relu"; 5]));
    assert!(
        error
            .to_string()
            .contains("fixture received the wrong graph node count"),
        "{error}"
    );
    assert_eq!(stats(), [0; 4]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_feedback_preserves_group_and_publication() {
    use crate::state::{GraphStateBinding, StateExtent, StateHandle, TensorSlot, TensorStateSpec};
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-feedback",
        "plugin_ordered_regions.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let group = crate::SharedWeightGroup::new("counter");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let mut forwarded = graph.clone();
    forwarded.set_outputs(vec![graph.outputs()[0], graph.inputs()[0]]);
    // The routed session can forward an input, but its independent Device
    // invocation has only the computed output. Do not grant it the extra port.
    let mut routed = crate::InferenceSession::builder()
        .model_graph(forwarded, Default::default())
        .execution_provider(device.clone())
        .weight_sharing_group(&group)
        .build()
        .unwrap();
    assert!(provider.resident_program_source(&routed).is_err());
    routed
        .visit_initial_node_execution_states(|_, _| panic!("hidden state"))
        .unwrap();
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    let outputs = routed.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].to_vec_f32(), [4.]);
    assert_eq!(outputs[1].to_vec_f32(), [3.]);
    drop((outputs, routed));
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(device)
        .weight_sharing_group(&group)
        .build()
        .unwrap();
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    session
        .visit_node_execution_states(|_, _| panic!("hidden state"))
        .unwrap();
    let spec = |owner: &crate::SharedWeightGroup| {
        TensorStateSpec::new(
            owner,
            vec![TensorSlot {
                name: "counter".into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(1)],
            }],
        )
        .unwrap()
    };
    let ports = [GraphStateBinding {
        slot: "counter",
        input: "x",
        output: "y",
    }];
    assert!(
        provider
            .prepare_resident_feedback(
                &session,
                &spec(&crate::SharedWeightGroup::new("counter")),
                &ports,
            )
            .is_err()
    );
    let spec = spec(&group);
    let feedback = provider
        .prepare_resident_feedback(&session, &spec, &ports)
        .unwrap();
    let seed = spec
        .initial(vec![("counter", Tensor::from_f32(&[1], &[4.]).unwrap())])
        .unwrap();
    let head = StateHandle::new(feedback.upload(&seed).unwrap());
    let version = head.version().unwrap();
    let before = stats();
    let step = || {
        let mut loans = vec![feedback.stream().allocate(4).unwrap()];
        feedback
            .enqueue(
                head.reserve(&head.version().unwrap()).unwrap(),
                &[],
                &mut loans,
                &mut vec![],
            )
            .unwrap()
            .finish()
            .unwrap()
    };
    drop(step());
    assert_eq!(head.version().unwrap(), version);
    let first = step().publish().unwrap();
    let second = step().publish().unwrap();
    assert_eq!(&stats()[1..3], &before[1..3]);
    for (pin, value) in [(first.state, 5f32), (second.state, 6f32)] {
        let resident = pin.get().get("counter").unwrap();
        assert_eq!(
            feedback.stream().readback(resident).unwrap(),
            value.to_ne_bytes()
        );
    }
    drop((head, feedback, session));
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn synchronous_device_regions_bind_all_ports_and_publish_only_after_readback() {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginOutputDisposition};
    use nxrt_memory_api::Tier;
    for (mixed, fail) in [(false, false), (true, false), (true, true)] {
        let label = format!("sync-ports-{mixed}-{fail}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let address = crate::plugin_provider::domain_tests::readback_address(&path);
        let (provider, ledger, stats) = deferred_region_provider(
            path,
            if fail {
                "synchronous-failure"
            } else {
                "synchronous"
            },
        );
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import("fixture", 1);
        let [x, a, y, w, z] = ["x", "a", "y", "w", "z"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x]);
        let mut offers = Vec::new();
        let mut neg = |graph: &mut Graph, input, output| {
            let id =
                graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![output]));
            offers.push(SourceRegionClaim {
                node_ids: vec![id],
                input_values: vec![input],
                output_values: vec![output],
                lowered_work: None,
            });
        };
        if mixed {
            neg(&mut graph, x, a);
        }
        let mut node = Node::new(
            NodeId(1),
            "Deferred",
            vec![Some(if mixed { a } else { x })],
            vec![y, w],
        );
        node.set_domain("fixture");
        let writer = graph.insert_node(node);
        if mixed {
            neg(&mut graph, y, z);
            graph.set_outputs(vec![x, y, z, w]);
        } else {
            graph.set_outputs(vec![y, w]);
        }
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    limits,
                ))),
        );
        // SAFETY: the test owns this image. Its synchronous Compute initializes
        // every declared output and its copy routine never retains Host borrows.
        let mut session = unsafe {
            crate::InferenceSession::from_selected_device_regions(
                &graph,
                &weights,
                host,
                offers,
                provider,
                Some(&[&[writer]]),
                0,
                &limits,
            )
        }
        .unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), if mixed { 3 } else { 1 });
        assert_eq!(plan.transfers.len(), if mixed { 2 } else { 0 });
        assert_eq!(plan.partitions[usize::from(mixed)].nodes, [writer]);
        if !mixed {
            let invocation = session
                .prepare_resident_invocation(&[
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Resident,
                ])
                .unwrap();
            let error = invocation
                .run(vec![PluginDeviceInput::Host(&3f32.to_ne_bytes())], None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("request every output on Host"), "{error}");
            assert_eq!(stats()[1..], [0, 0, 1]);
        }
        let mut lane = session.execution_lane();
        for (step, x) in [3., -7., 5.].into_iter().enumerate() {
            let input = Tensor::from_f32(&[1], &[x]).unwrap();
            let inputs = [("x", &input)];
            if fail && step > 0 {
                let mut sentinel = Tensor::from_f32(&[1], &[91.]).unwrap();
                // SAFETY: the terminal CPU result has exclusive access to this
                // independent destination until the synchronous run returns.
                let error = unsafe {
                    lane.run_with_external_tensor_bindings(
                        RegionInputs::ScopedHost(&[("x", input.borrow_host().unwrap())]),
                        &mut [crate::ExternalTensorBinding::output_host(
                            "z",
                            &mut sentinel,
                        )],
                    )
                }
                .unwrap_err()
                .to_string();
                assert_eq!(sentinel.to_vec_f32(), [91.]);
                assert!(
                    error.contains(if step == 1 {
                        "second slot"
                    } else {
                        "Quarantined"
                    }),
                    "{error}"
                );
                assert_eq!(stats(), [3, 8, 16, 1]);
                assert!(lane.device.workspace.is_none());
                assert_eq!(ledger.used(Tier::Device), 12);
                continue;
            }
            let results = if step == 1 {
                lane.run_scoped_host_inputs(&[("x", input.borrow_host().unwrap())])
                    .unwrap()
            } else {
                lane.run(&inputs).unwrap()
            };
            if mixed {
                assert_ne!(results[0].device_ptr(), input.device_ptr());
            }
            drop(input);
            assert_eq!(results[usize::from(mixed)].device_ptr().addr(), address(1));
            assert_eq!(results.last().unwrap().device_ptr().addr(), address(0));
            let values = results
                .iter()
                .map(|t| t.to_vec_f32()[0])
                .collect::<Vec<_>>();
            let workspace = lane.device.workspace.as_ref().unwrap();
            assert_eq!(workspace.ports.len(), 3);
            assert!(workspace.region_scratch.is_empty());
            if mixed {
                assert_eq!(values, [x, 1. - x, x - 1., 2. - x]);
            } else {
                assert_eq!(values, [x + 1., x + 2.]);
            }
            assert_eq!(stats(), [3, 4 * (step + 1), 8 * (step + 1), 1]);
            assert_eq!(ledger.used(Tier::Device), 12);
        }
        drop(lane);
        if !fail {
            assert_eq!(ledger.used(Tier::Device), 0);
            let input = Tensor::from_f32(&[1], &[4.]).unwrap();
            let results = session.run(&[("x", &input)]).unwrap();
            assert_eq!(
                results.last().unwrap().to_vec_f32(),
                [if mixed { -2. } else { 6. }]
            );
            assert_eq!(stats(), [6, 16, 32, 1]);
            assert_eq!(ledger.used(Tier::Device), 0);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn resident_ports_reuse_the_whole_device_region_after_session_drop() {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "resident-ports",
        "plugin_device_profile.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let host = provider.host_context().clone();
    let foreign =
        crate::PluginExecutionProvider::new(provider.spec().clone(), host.clone()).unwrap();
    // SAFETY: the fixture preserves every returned ComputeInfo and fences on Flush.
    let session = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &graph,
            &weights(),
            host,
            provider.clone(),
            0,
            &OnnxLoadLimits::default(),
        )
    }
    .unwrap()
    .unwrap();
    let before = stats();
    let policy = [PluginOutputDisposition::Resident];
    assert!(
        foreign
            .prepare_resident_invocation(&session, &policy)
            .is_err()
    );
    assert!(
        foreign
            .prepare_external_device_invocation(&session, "x")
            .is_err()
    );
    assert!(
        provider
            .prepare_external_device_invocation(&session, "missing")
            .is_err()
    );
    assert!(provider.prepare_resident_invocation(&session, &[]).is_err());
    let resident = provider
        .prepare_resident_invocation(&session, &policy)
        .unwrap();
    let external = provider
        .prepare_external_device_invocation(&session, "x")
        .unwrap();
    assert_eq!(before, stats());
    drop(session);
    drop(provider);

    let payload = Box::new([5.0_f32]);
    // SAFETY: the fixture reads one aligned float synchronously. The producer
    // owns that range until retirement and never aliases an output.
    let first = unsafe {
        external.run(move |stream| {
            assert_ne!(stream, 0);
            Ok(payload.as_ptr() as usize)
        })
    }
    .unwrap();
    let results = resident
        .run(vec![PluginDeviceInput::Resident(&first)], None)
        .unwrap();
    let [PluginDeviceOutput::Resident(second)] = results.as_slice() else {
        panic!("expected a resident output");
    };
    let after = stats();
    assert_eq!(&after[1..3], &before[1..3]);
    let stream = resident.open_device_stream().unwrap();
    assert_eq!(stream.readback(second).unwrap(), 7.0_f32.to_ne_bytes());
    drop((stream, results, first, resident, external));
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn resident_ports_reject_a_forwarded_output_outside_the_only_device_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "resident-forwarded",
        "plugin_device_profile.c",
    );
    let (mut graph, writer) = deferred_device_graph();
    graph.set_outputs(vec![graph.outputs()[0], graph.inputs()[0]]);
    let (provider, _, _) = deferred_region_provider(path, "ordered");
    // SAFETY: the single Deferred region has one input and one output.
    // The session forwards the second output outside that region.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights(),
            provider.host_context().clone(),
            vec![],
            provider.clone(),
            Some(&[&[writer]]),
            0,
            &OnnxLoadLimits::default(),
        )
    }
    .unwrap();
    assert!(
        provider
            .prepare_external_device_invocation(&session, "x")
            .is_err()
    );
    assert!(
        provider
            .prepare_resident_invocation(
                &session,
                &[nxrt_ep_api::abi::PluginOutputDisposition::Resident],
            )
            .is_err()
    );
    let x = Tensor::from_f32(&[1], &[4.]).unwrap();
    let outputs = session.execution_lane().run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [5.]);
    assert_eq!(outputs[1].to_vec_f32(), [4.]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn whole_device_cover_uses_the_same_fenced_lane_without_a_host_compiler() {
    use crate::InferenceSession;
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "whole-regions",
        "plugin_ordered_regions.c",
    );
    let address = crate::plugin_provider::domain_tests::readback_address(&path);
    let (graph, writer) = deferred_device_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for automatic in [true, false] {
        let (provider, ledger, stats) = deferred_region_provider(path.clone(), "record");
        let host = provider.host_context().clone();
        assert!(host.host_region_compiler().is_none());
        // SAFETY: this image retains one immutable ComputeInfo throughout.
        let mut session = unsafe {
            if automatic {
                InferenceSession::try_from_device_regions(
                    &graph,
                    &weights,
                    host,
                    provider.clone(),
                    0,
                    &limits,
                )
                .unwrap()
                .expect("complete Device offer")
            } else {
                InferenceSession::from_selected_device_regions(
                    &graph,
                    &weights,
                    host,
                    vec![],
                    provider.clone(),
                    Some(&[&[writer]]),
                    0,
                    &limits,
                )
                .unwrap()
            }
        };
        // The versioned table deliberately omits external validation. The
        // legacy symbol in the same image must not override that table.
        let error = provider
            .prepare_external_device_invocation(&session, "x")
            .err()
            .expect("missing range validator");
        assert!(
            error
                .to_string()
                .contains("external device range validation"),
            "{error}"
        );
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), 1);
        assert!(plan.partitions[0].is_compiled_device());
        assert_eq!(
            plan.partitions[0].device,
            DeviceId::new(DeviceType::Custom(42), 7)
        );
        assert_eq!(plan.partitions[0].nodes, [writer]);
        assert!(plan.transfers.is_empty());
        assert_eq!(session.exec.native_regions().count(), 0);
        let first = Tensor::from_f32(&[1], &[3.]).unwrap();
        let second = Tensor::from_f32(&[1], &[8.]).unwrap();
        let reference = session.run(&[("x", &first)]).unwrap();
        assert_eq!(reference[0].device_ptr().addr(), address(0));
        assert_eq!(reference[0].to_vec_f32(), [4.]);
        assert_eq!(ledger.used(Tier::Device), 0);

        {
            let mut lane = session.execution_lane();
            assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
            assert!(matches!(
                lane.device.fixed_sequences.as_ref().unwrap().starts.get(&0),
                Some(FixedSequence::Prepared { calls: 1, .. })
            ));
            assert_eq!(
                lane.captured_device_sequence_count(),
                0,
                "the first run warms"
            );
            if !automatic {
                lane.enable_fixed_sequence_reuse().unwrap();
            }
            assert!(!lane.request_fixed_sequence_recapture(0).unwrap());
            assert_eq!(lane.run(&[("x", &second)]).unwrap()[0].to_vec_f32(), [9.]);
            assert_eq!(
                lane.captured_device_sequence_count(),
                usize::from(automatic)
            );
            if automatic {
                assert!(lane.retire_fixed_sequence_capture(0).unwrap());
                assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
                assert_eq!(
                    lane.captured_device_sequence_count(),
                    0,
                    "retirement stays in effect"
                );
            }
            assert!(ledger.used(Tier::Device) > 0);
        }
        assert_eq!(ledger.used(Tier::Device), 0);

        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture().unwrap();
        let before = stats();
        let snapshot = lane.run(&[("x", &first)]).unwrap();
        assert_eq!(snapshot[0].device_ptr().addr(), address(0));
        assert!(matches!(
            lane.device.fixed_sequences.as_ref().unwrap().starts.get(&0),
            Some(FixedSequence::Prepared { calls: 1, .. })
        ));
        assert_eq!(lane.captured_device_sequence_count(), 1);
        let outputs = lane
            .run_host_inputs(&[("x", second.borrow_host().unwrap())])
            .unwrap();
        assert_eq!(outputs[0].device_ptr().addr(), address(0));
        assert_ne!(outputs[0].device_ptr(), snapshot[0].device_ptr());
        assert_eq!(outputs[0].to_vec_f32(), [9.]);
        assert_byte_identical(&snapshot, &reference);
        let after = stats();
        assert_eq!(after[0] - before[0], 2);
        assert_eq!((after[1] - before[1], after[2] - before[2]), (8, 8));
        assert!(lane.retire_fixed_sequence_capture(0).unwrap());
        assert_eq!(lane.captured_device_sequence_count(), 0);
        assert!(lane.request_fixed_sequence_recapture(0).unwrap());
        assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(stats()[0], after[0]);
        drop(lane);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn retained_device_lane_does_not_repeat_a_default_capture_decline() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "default-capture-decline",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, _) = deferred_region_session(path, "ordered", false);
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.default_capture_decline", "test");
    let mut lane = session.execution_lane();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let past = Tensor::from_f32(&[1], &[5.]).unwrap();
    let run = |lane: &mut SessionExecutionLane<'_>, value, index| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let idx = Tensor::from_i64(&[1], &[index]).unwrap();
        lane.run(&[("x", &x), ("a", &a), ("idx", &idx), ("past", &past)])
    };
    for value in [3., 8.] {
        assert_eq!(
            run(&mut lane, value, 0).unwrap()[1].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    assert!(ledger.used(Tier::Device) > 0);
    let error = run(&mut lane, 1., 1).unwrap_err().to_string();
    assert!(error.contains("out of"), "{error}");
    assert_eq!(ledger.used(Tier::Device), 0);
    let fixed_runs = || {
        events
            .events()
            .iter()
            .filter(|entry| entry.name == "session.fixed_device_sequence_run")
            .count()
    };
    let before_recovery = fixed_runs();
    for (step, value) in [5., 6., 7.].into_iter().enumerate() {
        if step == 2 {
            lane.enable_fixed_sequence_capture().unwrap();
        }
        assert_eq!(
            run(&mut lane, value, 0).unwrap()[1].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    assert_eq!(fixed_runs() - before_recovery, 3);
    let events = events.events();
    assert_eq!(
        events
            .iter()
            .filter(|entry| entry.name == "session.fixed_device_sequence_prepare")
            .map(|entry| entry.args.as_ref().unwrap()["captured"].as_bool().unwrap())
            .collect::<Vec<_>>(),
        [false]
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn device_only_cuts_preserve_resident_edges_and_refuse_incomplete_placement() {
    use crate::InferenceSession;
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "dynamic");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, y, z] = ["x", "y", "z"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![z]);
    let [first, second] = [(x, y), (y, z)].map(|(input, output)| {
        let mut node = Node::new(NodeId(0), "Deferred", vec![Some(input)], vec![output]);
        node.set_domain("fixture");
        graph.insert_node(node)
    });
    let weights = weights();
    // A Host-only result cannot satisfy the second cut's resident port.
    let (_sync_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "synchronous-cuts",
        "plugin_ordered_regions.c",
    );
    let (sync, _, counters) = deferred_region_provider(path, "synchronous");
    let mut fanout = graph.clone();
    fanout.set_node_inputs(second, vec![Some(x)]);
    fanout.add_output(y);
    for rejected in [&graph, &fanout] {
        // SAFETY: the fixture synchronously completes all Host-only bindings.
        let error = unsafe {
            InferenceSession::from_selected_device_regions(
                rejected,
                &weights,
                sync.host_context().clone(),
                vec![],
                sync.clone(),
                Some(&[&[first], &[second]]),
                8,
                &OnnxLoadLimits::default(),
            )
        }
        .err()
        .expect("resident Device input requires a stream");
        assert!(
            matches!(
                error,
                SessionError::HeterogeneousExecutionUnsupported { ref placement_summary }
                    if placement_summary.contains("requires a resident Device value")
            ),
            "{error}"
        );
    }
    assert_eq!(counters(), [0; 4], "residency is checked before Compile");
    let (_changed_dir, changed_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "changed-stream-capability",
        "plugin_ordered_regions.c",
    );
    let (changed, _, changed_stats) = deferred_region_provider(changed_path, "stream-change");
    // SAFETY: this fixture retains each ComputeInfo; only the third factory
    // stops advertising streams, after the two discovery factories agreed.
    let error = unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            changed.host_context().clone(),
            vec![],
            changed,
            Some(&[&[first], &[second]]),
            8,
            &OnnxLoadLimits::default(),
        )
    }
    .err()
    .expect("the batch factory must agree with the discovery factories");
    assert!(
        matches!(
            error,
            SessionError::Ep(EpError::EpLoadFailed { ref reason, .. })
                if reason.contains("changed stream capability")
        ),
        "{error}"
    );
    assert_eq!(changed_stats(), [0; 4]);
    // SAFETY: each Compile returns the same immutable callbacks, with
    // separate state and a fence before any subsequent submission.
    let build = |cuts: &[&[NodeId]]| unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            provider.host_context().clone(),
            vec![],
            provider.clone(),
            Some(cuts),
            8,
            &OnnxLoadLimits::default(),
        )
    };
    let before = stats();
    let error = build(&[&[first]]).err().expect("missing region");
    assert!(
        error.to_string().contains("does not cover source node"),
        "{error}"
    );
    assert_eq!(stats(), before);

    let mut session = build(&[&[second], &[first]]).unwrap();
    assert!(
        provider
            .prepare_resident_invocation(
                &session,
                &[nxrt_ep_api::abi::PluginOutputDisposition::Resident],
            )
            .is_err()
    );
    assert!(
        provider
            .prepare_external_device_invocation(&session, "x")
            .is_err()
    );
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, [first]);
    assert_eq!(plan.partitions[1].nodes, [second]);
    assert!(plan.transfers.is_empty());
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    for value in [2., 5.] {
        let before = stats();
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 2.]);
        let after = stats();
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(after[0] - before[0], if value == 2. { 4 } else { 0 });
        assert_eq!(ledger.used(Tier::Device), 24);
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn governed_device_cuts_cover_a_graph_without_host_placement() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "dynamic");
    let mut graph = build_chain(&["Deferred", "Deferred"]);
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let values: Vec<_> = graph.values().keys().collect();
    for value in values {
        graph.value_mut(value).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    for &id in &nodes {
        graph.node_mut(id).set_domain("fixture");
    }
    let build = |graph, order| {
        crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            order,
            false,
            false,
            None,
            None,
            &OnnxLoadLimits::default(),
        )
    };
    let compile_count = stats()[3];
    let decline = build(
        graph.clone(),
        crate::ExecutionProviderOrder::new(provider.clone()),
    )
    .err()
    .expect("without a scratch budget, Device cuts must not be compiled");
    assert!(matches!(
        decline,
        SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
    ));
    assert_eq!(stats()[3], compile_count);

    let provider = Arc::new(provider.with_mixed_device_placement(8).unwrap());
    let mut incomplete = graph.clone();
    incomplete.node_mut(nodes[1]).set_op_type("Relu");
    incomplete.node_mut(nodes[1]).set_domain("");
    let decline = build(
        incomplete,
        crate::ExecutionProviderOrder::new(provider.clone()),
    )
    .err()
    .expect("an incomplete Device-only cover must decline");
    assert!(matches!(
        decline,
        SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
    ));
    assert_eq!(stats()[3], compile_count);

    let (_sync_dir, sync_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "non-streaming-device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (sync, _, sync_stats) = deferred_region_provider(sync_path, "synchronous");
    let sync = Arc::new(sync.with_mixed_device_placement(8).unwrap());
    for ordered in [false, true] {
        let order = if ordered {
            crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
                .then(sync.clone())
                .then(provider.clone())
        } else {
            crate::ExecutionProviderOrder::new(provider.clone())
        };
        let before = stats();
        let mut plan = build(graph.clone(), order).unwrap();
        let routes = plan.routing().expect("retain the declared Device cuts");
        assert!(routes.program.plan.transfers.is_empty());
        assert_eq!(routes.program.plan.partitions.len(), 2);
        for (region, node) in routes.program.plan.partitions.iter().zip(&nodes) {
            assert_eq!(region.ep, EpId(1 + u32::from(ordered)));
            assert_eq!(region.nodes, [*node]);
            assert!(region.is_compiled_device());
        }
        assert_eq!(stats()[3] - before[3], 2);
        let x = Tensor::from_f32(&[1], &[5.]).unwrap();
        assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [7.]);
    }
    assert_eq!(
        sync_stats()[3],
        0,
        "an unusable resident edge must decline before Compile"
    );
    let mut fanout = graph.clone();
    fanout.set_node_inputs(nodes[1], vec![Some(graph.inputs()[0])]);
    fanout.add_output(graph.node(nodes[0]).output_values().next().unwrap());
    let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(sync)
        .then(provider);
    let mut plan = build(fanout, order).unwrap();
    assert!(
        plan.routing()
            .unwrap()
            .program
            .plan
            .partitions
            .iter()
            .all(|region| region.ep == EpId(2))
    );
    assert_eq!(
        sync_stats()[3],
        0,
        "a reused upload also requires residency"
    );
    let x = Tensor::from_f32(&[1], &[5.]).unwrap();
    let outputs = plan.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [6.]);
    assert_eq!(outputs[1].to_vec_f32(), [6.]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn synchronous_automatic_mixed_covers_require_host_boundaries_before_compile() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "synchronous-automatic-mixed",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "synchronous");
    let host =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let provider = crate::PluginExecutionProvider::new(fixture.spec().clone(), host).unwrap();
    let provider = Arc::new(provider.with_mixed_device_placement(8).unwrap());
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let graph = |ops: &[&str]| {
        let mut graph = build_chain(ops);
        graph.set_opset_import("", 29);
        graph.set_opset_import("fixture", 1);
        for value in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(value).set_shape(static_shape([1]));
        }
        for mut node in graph.nodes_mut().filter(|node| node.op_type == "Deferred") {
            node.set_domain("fixture");
        }
        graph
    };
    let build = |graph| {
        crate::session_build::build_ordered_with_mode(
            graph,
            weights.clone(),
            crate::ExecutionProviderOrder::new(provider.clone()),
            false,
            true,
            None,
            None,
            &limits,
        )
    };
    let resident_edge = graph(&["Deferred", "Deferred", "Relu"]);
    let mut shared_upload = graph(&["Relu", "Deferred", "Deferred"]);
    let nodes = shared_upload.topological_order().unwrap();
    let host_output = shared_upload.node(nodes[0]).output_values().next().unwrap();
    let first_output = shared_upload.node(nodes[1]).output_values().next().unwrap();
    shared_upload.set_node_inputs(nodes[2], vec![Some(host_output)]);
    shared_upload.add_output(first_output);
    let before = stats();
    for rejected in [resident_edge, shared_upload] {
        let error = build(rejected.clone())
            .err()
            .expect("requires Device residency");
        assert!(
            matches!(
                error,
                SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { ref reason, .. })
                    if reason.contains("requires a resident Device value")
            ),
            "{error}"
        );
        // SAFETY: this fixture returns immutable ComputeInfos for independent Compile.
        let candidate = unsafe {
            crate::InferenceSession::try_from_device_regions(
                &rejected,
                &weights,
                linked_compile_only_cpu(&weights, limits),
                provider.clone(),
                8,
                &limits,
            )
        };
        assert!(candidate.unwrap().is_none());
    }
    assert_eq!(
        stats(),
        before,
        "a rejected plan must not reach Device Compile"
    );

    let mut plan = build(graph(&["Deferred", "Relu", "Deferred"])).unwrap();
    let routes = plan.routing().unwrap();
    assert_eq!(routes.program.plan.transfers.len(), 2);
    assert_eq!(stats()[3] - before[3], 2);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [1.]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn pinned_synchronous_device_covers_report_required_resident_inputs() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-synchronous-resident-input",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "synchronous-relu");
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [input, a, b] = ["x", "a", "b"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![a, b]);
    let first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![a]));
    let second = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![b]));
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(host.clone()),
            )
            .placement_control(control)
            .build()
    };
    let one_pin =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([first].into()), EpId(0));
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(build(one_pin).is_err());
        assert_eq!(stats()[3], 0);
        return;
    }

    // Both Device offers would share the upload in the first trial. The
    // unpinned second region can instead run on Host.
    let mut session = build(one_pin).expect("a trial can decline in favor of a Host remainder");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.node_placement,
        [(first, EpId(0)), (second, EpId(1))].into()
    );
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0.]);
    assert_eq!(outputs[1].to_vec_f32(), [0.]);
    drop(session);
    assert_eq!(stats()[3], 1);

    // Keep an actual Host assignment so the explicit Device/Host path,
    // not the whole-Device path, must reject the shared upload.
    let host_out = graph.create_named_value("host_out", DataType::Float32, static_shape([1]));
    let host_node = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(input)],
        vec![host_out],
    ));
    graph.add_output(host_out);
    let control = PlacementControl::new()
        .pin_region(
            crate::RegionSelector::Nodes([first, second].into()),
            EpId(0),
        )
        .pin_region(crate::RegionSelector::Nodes([host_node].into()), EpId(1));
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(crate::ExecutionProviderOrder::new(device).then(host))
        .placement_control(control)
        .build()
        .err()
        .expect("the fixed cover cannot share a Device upload without a stream");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("'x'") && placement_summary.contains("requires a resident Device value")
                && placement_summary.contains("stream-aware registration")),
        "{error}"
    );
    assert_eq!(
        stats()[3],
        1,
        "reject the fixed cover before Device Compile"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn fixed_sequence_refills_from_the_current_host_region_before_replay() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-fed-replay",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, a, b, y] = ["x", "a", "b", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.add_input(x);
    let head = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(a)], vec![b]);
    node.set_domain("fixture");
    let device = graph.insert_node(node);
    let tail = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(b)], vec![y]));
    graph.set_outputs(vec![y]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, limits);
    let offers = [(head, x, a), (tail, b, y)].map(|(node, input, output)| SourceRegionClaim {
        node_ids: vec![node],
        input_values: vec![input],
        output_values: vec![output],
        lowered_work: None,
    });
    // SAFETY: the local fixture certifies one Deferred compute info. The
    // recorder stores the private Device pointers until lane teardown.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host,
            offers.into(),
            provider,
            Some(&[&[device]]),
            64 << 10,
            &limits,
        )
    }
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 3);
    assert_eq!(plan.transfers.len(), 2);
    let host = plan.partitions[0].ep;
    let device = plan.partitions[1].ep;
    let mut bound = [
        session
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![1], vec![1])
            .unwrap(),
        session
            .allocate_device_output_binding("y", DataType::Float32, vec![1], vec![1])
            .unwrap(),
    ];
    bound[0].write_bytes(0, &(-5f32).to_ne_bytes()).unwrap();
    let sentinel = 91f32.to_ne_bytes();
    bound[1].write_bytes(0, &sentinel).unwrap();
    let before = stats();
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = session
        .try_capture_with_device_bindings(&[], &mut bound)
        .unwrap()
    else {
        panic!("session capture cannot own a thread-bound Device lane");
    };
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].node_id, None);
    assert!(report.entries[0].reason.contains("execution_lane"));
    assert_eq!(session.captured_graph_segment_count(), 0);
    assert!(session.capture_segmentation().is_empty());
    assert!(session.replay_device_graph(&mut bound).is_err());
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(stats(), before);
    assert_eq!(bound[1].read_bytes().unwrap(), sentinel);
    let outputs = session.run_with_device_bindings(&[], &mut bound).unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(bound[1].read_bytes().unwrap(), (-6f32).to_ne_bytes());
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
    let mut lane = session.execution_lane();
    lane.prepare_with_device_bindings(&[], &mut bound)
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);
    for (round, value) in [-3., -7., -4., -9., -6., -8.].into_iter().enumerate() {
        let before = stats();
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        if round == 1 || round == 3 {
            // Change Host addresses during recording and again after replay.
            bound[0].write_bytes(0, x.as_bytes()).unwrap();
            let outputs = lane
                .run_with_device_bindings(RegionInputs::Tensors(&[]), &mut bound)
                .unwrap();
            assert!(outputs[0].is_none());
            assert_eq!(bound[1].read_bytes().unwrap(), (value - 1.).to_ne_bytes());
        } else {
            let out = if round == 2 {
                lane.run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
                    .unwrap()
            } else if round % 2 == 0 {
                lane.run(&[("x", &x)]).unwrap()
            } else {
                lane.run_host_inputs(&[("x", x.borrow_host().unwrap())])
                    .unwrap()
            };
            assert_eq!(out[0].to_vec_f32(), [value - 1.]);
        }
        let after = stats();
        assert_eq!(after[0] - before[0], if round == 0 { 2 } else { 0 });
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(ledger.used(Tier::Device), 8);
        assert!(matches!(
            lane.fixed_sequence_at(1).unwrap(),
            Some(FixedSequence::Prepared { .. })
        ));
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(round > 0)
        );
        let routes = lane.plan.routing().unwrap();
        assert_eq!(routes.last_transfer_count(), 2);
        assert_eq!(routes.last_release_count(a, host), 1);
        assert_eq!(routes.last_release_count(b, device), 1);
    }
    drop(lane);
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn mixed_lane_reclaims_direct_outputs_only_after_readback() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "direct-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "ordered", false);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let first = Tensor::from_f32(&[1], &[2.]).unwrap();
    let second = Tensor::from_f32(&[1], &[9.]).unwrap();
    let inputs = [("a", &a), ("x", &first), ("idx", &idx), ("past", &a)];
    let reference = session.run(&inputs).unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);

    let mut lane = session.execution_lane();
    lane.disable_fixed_sequences();
    let snapshot = lane.run(&inputs).unwrap();
    let before = stats();
    let changed = lane
        .run(&[("a", &a), ("x", &second), ("idx", &idx), ("past", &a)])
        .unwrap();
    assert_eq!(changed[1].to_vec_f32(), [10.]);
    assert_eq!(snapshot[1].to_vec_f32(), [3.]);
    assert_byte_identical(&reference, &snapshot);
    assert_eq!(stats()[0], before[0]);
    assert_eq!(ledger.used(Tier::Device), 8);

    lane.enable_fixed_sequence_capture().unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);
    // The plugin declines graph recording but the certified singleton
    // keeps private bindings and refills them on the next run.
    assert_byte_identical(&lane.run(&inputs).unwrap(), &reference);
    assert_eq!(lane.captured_device_sequence_count(), 0);
    assert_eq!(stats()[0] - before[0], 2);
    assert_eq!(ledger.used(Tier::Device), 8);
    assert!(lane.device.workspace.as_ref().unwrap().ports.is_empty());
    assert_byte_identical(&lane.run(&inputs).unwrap(), &reference);
    assert_eq!(stats()[0] - before[0], 2);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn mixed_device_plan_routes_only_terminal_host_writers() {
    check_terminal_host_writers("ordered");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn budgeted_mixed_device_plan_routes_only_terminal_host_writers() {
    check_terminal_host_writers("dynamic");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_terminal_host_writers(profile: &str) {
    use crate::ExternalTensorBinding;
    use nxrt_memory_api::Tier;
    let label = format!("bound-regions-{profile}");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        &label,
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, profile, false);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let x = Tensor::from_f32(&[1], &[2.]).unwrap();
    let past = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [("a", &a), ("x", &x), ("idx", &idx), ("past", &past)];
    let mut out = Tensor::from_f32(&[1], &[91.]).unwrap();
    let mut invalid = Tensor::from_f32(&[1], &[92.]).unwrap();

    let before = stats();
    // SAFETY: exclusive, disjoint outputs. A private Device writer must
    // fail admission before the first upload or any external writes.
    let error = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&inputs),
            &mut [
                ExternalTensorBinding::output_host("z", &mut out),
                ExternalTensorBinding::output_host("y", &mut invalid),
            ],
        )
    }
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("output 'y' belongs to region #0"),
        "{error}"
    );
    assert_eq!(stats(), before);
    assert_eq!(out.to_vec_f32(), [91.]);
    assert_eq!(invalid.to_vec_f32(), [92.]);

    // SAFETY: the terminal Add has exclusive access to this output.
    let (outputs, transfers) = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&inputs),
            &mut [ExternalTensorBinding::output_host("z", &mut out)],
        )
    }
    .unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [3.]);
    assert_eq!(out.to_vec_f32(), [11.]);
    assert_eq!(transfers, [crate::DeviceBindingTransferStats::default()]);
    assert_eq!(ledger.used(Tier::Device), 0);

    let before = stats();
    assert!(
        session
            .allocate_device_output_binding("y", DataType::Float32, vec![1], vec![1])
            .is_err()
    );
    assert_eq!(stats(), before);
    {
        let mut z = session
            .allocate_device_output_binding("z", DataType::Float32, vec![1], vec![1])
            .unwrap();
        let before = stats();
        let report = session
            .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut z))
            .unwrap();
        assert!(
            report
                .require_complete()
                .unwrap_err()
                .to_string()
                .contains("Device region #0")
        );
        assert_eq!(stats(), before);
        assert_eq!(ledger.used(Tier::Device), 0);
        let sentinel = 91f32.to_ne_bytes();
        z.write_bytes(0, &sentinel).unwrap();
        let mut lane = session.execution_lane();
        let report = lane
            .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut z))
            .unwrap();
        assert_eq!(report.require_complete().is_ok(), profile == "ordered");
        assert_eq!(ledger.used(Tier::Device), 0);
        assert_eq!(z.read_bytes().unwrap(), sentinel);
        let failed = Tensor::from_f32(&[1], &[-1.]).unwrap();
        let bad = [("a", &a), ("x", &failed), ("idx", &idx), ("past", &past)];
        let error = lane
            .run_with_device_bindings(RegionInputs::Tensors(&bad), std::slice::from_mut(&mut z))
            .unwrap_err();
        assert!(
            error.to_string().contains("failed after enqueue"),
            "{error}"
        );
        assert_eq!(z.read_bytes().unwrap(), sentinel);
        let outputs = lane
            .run_with_device_bindings(RegionInputs::Tensors(&inputs), std::slice::from_mut(&mut z))
            .unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(z.read_bytes().unwrap(), 11f32.to_ne_bytes());
    }
    assert_eq!(ledger.used(Tier::Device), 0);

    let mut lane = session.execution_lane();
    // This plan could run Gather and Add before Flush with ordinary
    // outputs. A caller-owned write must wait for that receipt.
    let mut step = |x: f32, prior: &Tensor, next: &mut Tensor| {
        let input = Tensor::from_f32(&[1], &[x]).unwrap();
        let views = [
            ("a", a.borrow_host().unwrap()),
            ("idx", idx.borrow_host().unwrap()),
            ("x", input.borrow_host().unwrap()),
            ("past", prior.borrow_host().unwrap()),
        ];
        // SAFETY: the synchronous CPU region receives a separate next state.
        let output = ExternalTensorBinding::output_host("z", next);
        let feeds = if profile == "ordered" {
            RegionInputs::Host(&views)
        } else {
            RegionInputs::ScopedHost(&views)
        };
        unsafe { lane.run_with_external_tensor_bindings(feeds, &mut [output]) }
    };
    let mut state = Tensor::from_f32(&[1], &[5.]).unwrap();
    let mut other = Tensor::from_f32(&[1], &[8.]).unwrap();
    let (outputs, _) = step(1., &other, &mut state).unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(state.to_vec_f32(), [12.]);
    let warmed = stats();
    let (outputs, _) = step(7., &state, &mut other).unwrap();
    assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [8.]);
    assert_eq!(outputs[2].as_ref().unwrap().to_vec_f32(), [4.]);
    assert_eq!(other.to_vec_f32(), [16.]);
    assert_eq!(state.to_vec_f32(), [12.]);
    assert_eq!(stats()[0], warmed[0]);

    let error = step(-1., &other, &mut state).unwrap_err().to_string();
    assert!(error.contains("failed after enqueue"), "{error}");
    assert_eq!(state.to_vec_f32(), [12.]);
    assert_eq!(ledger.used(Tier::Device), 0);
    step(1., &other, &mut state).unwrap();
    assert_eq!(state.to_vec_f32(), [20.]);
    let error = step(-2., &state, &mut other).unwrap_err().to_string();
    assert!(error.contains("fixture replay fence failed"), "{error}");
    assert_eq!(other.to_vec_f32(), [16.]);
    drop(lane);
    let before = stats();
    let error = session.warmup(&[]).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let error = session.enable_verify_sibling().unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert!(!session.verify_sibling_ready());
    let error = session.reset_device_graph().unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let Err(error) = session.try_capture_with_device_bindings(&inputs, &mut []) else {
        panic!("an unproven fence must never authorize eager retry");
    };
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(stats(), before);
    assert!(ledger.used(Tier::Device) >= 8);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn mixed_lane_reuses_fenced_scratch_and_rechecks_each_request() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "dynamic-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "dynamic", true);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let mut lane = session.execution_lane();
    let mut run = |n: f32| {
        let x = Tensor::from_f32(&[1], &[n]).unwrap();
        lane.run(&[("a", &a), ("x", &x), ("idx", &idx)])
            .map(|out| out.iter().map(|v| v.to_vec_f32()[0]).collect::<Vec<_>>())
    };
    // Two four-byte ports stay live. Only a new scratch extent needs
    // another allocation, even when an invocation skips scratch entirely.
    for (x, bytes, expected) in [
        (2., 16, 3),
        (5., 16, 0),
        (10., 24, 1),
        (11., 24, 0),
        (0., 8, 0),
        (3., 16, 1),
    ] {
        let before = stats();
        assert_eq!(run(x).unwrap(), [x + 5., x + 1., 4.]);
        let after = stats();
        assert_eq!(after[0] - before[0], expected, "input {x}");
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(ledger.used(Tier::Device), bytes);
    }
    assert!(
        run(-1.)
            .unwrap_err()
            .to_string()
            .contains("failed after enqueue")
    );
    assert_eq!(ledger.used(Tier::Device), 0);
    let before = stats();
    assert_eq!(run(7.).unwrap(), [12., 8., 4.]);
    assert_eq!(stats()[0] - before[0], 3);
    assert_eq!(ledger.used(Tier::Device), 16);
    let workspace = lane.device.workspace.as_deref_mut().unwrap();
    assert!(workspace.ports.take(16).is_none());
    assert_eq!(ledger.used(Tier::Device), 8);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_device_fence_follows_independent_cpu_and_precedes_dependent_cpu() {
    check_device_fence("ordered");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn budgeted_device_fence_follows_independent_cpu_and_precedes_dependent_cpu() {
    check_device_fence("dynamic");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_device_fence(profile: &str) {
    use nxrt_memory_api::Tier;
    let label = format!("ordered-regions-{profile}");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        &label,
        "plugin_ordered_regions.c",
    );
    let address = crate::plugin_provider::domain_tests::readback_address(&path);
    let (mut session, ledger, stats) = deferred_region_session(path, profile, true);
    let routes = session.exec.routing().unwrap();
    let native_ids: Vec<_> = routes
        .program
        .steps
        .iter()
        .filter_map(|part| match part.runner {
            RegionTarget::Native(index) => Some(index.0),
            RegionTarget::Device(_) => None,
        })
        .collect();
    assert!(matches!(
        routes.program.steps[0].runner,
        RegionTarget::Device(_)
    ));
    assert_eq!(
        native_ids,
        (0..session.exec.native_regions().len()).collect::<Vec<_>>()
    );
    assert!(!native_ids.is_empty());
    let mut lane = session.execution_lane();
    let mut run = |x: f32, idx: i64| {
        let x = Tensor::from_f32(&[1], &[x]).unwrap();
        let a = Tensor::from_f32(&[1], &[4.]).unwrap();
        let idx = Tensor::from_i64(&[1], &[idx]).unwrap();
        lane.run(&[("a", &a), ("x", &x), ("idx", &idx)]).map(|out| {
            assert_eq!(out[1].device_ptr().addr(), address(0));
            out.iter().map(|v| v.to_vec_f32()[0]).collect::<Vec<_>>()
        })
    };
    assert_eq!(run(2., 0).unwrap(), [7., 3., 4.]);
    let live_bytes = if profile == "dynamic" { 16 } else { 8 };
    assert_eq!(ledger.used(Tier::Device), live_bytes);
    let before = stats();
    assert_eq!(run(3., 0).unwrap(), [8., 4., 4.]);
    assert_eq!(stats()[0], before[0]);
    let error = run(5., 1).unwrap_err().to_string();
    assert!(error.contains("out of"), "{error}");
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(run(6., 0).unwrap(), [11., 7., 4.]);
    // A failed launch must skip even independent work and still drain the stream.
    let error = run(-1., 1).unwrap_err().to_string();
    assert!(
        error.contains("failed after enqueue") && !error.contains("out of"),
        "{error}"
    );
    assert_eq!(run(8., 0).unwrap(), [13., 9., 4.]);
    // Both errors prove Gather ran before the failing fence. Nothing is
    // published and the unfenced buffers remain charged after teardown.
    let before_failed_fence = stats();
    let error = run(-2., 1).unwrap_err().to_string();
    assert!(
        error.contains("fixture replay fence failed") && error.contains("out of"),
        "{error}"
    );
    assert_eq!(stats()[2], before_failed_fence[2], "no failed readback");
    let retained = ledger.used(Tier::Device);
    assert!(retained >= live_bytes);
    assert!(run(1., 0).is_err());
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), retained);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn first_fixed_reuse_run_fences_before_releasing_failed_submissions() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fixed-reuse-fence",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, _) = deferred_region_session(path, "ordered", true);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_reuse().unwrap();
    let x = Tensor::from_f32(&[1], &[-2.]).unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[1]).unwrap();
    let error = lane
        .run(&[("a", &a), ("x", &x), ("idx", &idx)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("fixture replay fence failed") && error.contains("out of"),
        "{error}"
    );
    let retained = ledger.used(Tier::Device);
    assert!(
        retained >= 8,
        "the failed fence must not release the still-live backing"
    );
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), retained);
}
