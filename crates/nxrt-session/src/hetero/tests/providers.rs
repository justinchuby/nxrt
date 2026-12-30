use super::*;

pub(super) type TestKernelWrapper = fn(Box<dyn Kernel>) -> Box<dyn Kernel>;

#[derive(Default)]
pub(super) struct RegionAudit {
    pub(super) initializer_owners: AtomicUsize,
    pub(super) compiled: Mutex<Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)>>,
    pub(super) drained: Mutex<Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)>>,
    pub(super) allocations: AtomicUsize,
}

pub(super) type ProbeLog = Arc<Mutex<Vec<(DeviceId, NodeId)>>>;
pub(super) type ModelPathLog = Arc<Mutex<Vec<Option<PathBuf>>>>;

/// A host-backed "accelerator" provider: it executes on the CPU but advertises a
/// distinct, host-accessible logical device and only supports a fixed op set, so
/// a graph must be split across it and the CPU EP.
pub(super) struct AcceleratorEp {
    pub(super) cpu_inventory: bool,
    pub(super) inner: CpuExecutionProvider,
    pub(super) audit: Option<Arc<RegionAudit>>,
    pub(super) allocations: AtomicUsize,
    pub(super) frees: AtomicUsize,
    pub(super) syncs: AtomicUsize,
    pub(super) reject_completion: std::sync::atomic::AtomicBool,
    pub(super) uploads: AtomicUsize,
    pub(super) allowed: Vec<&'static str>,
    pub(super) compiled_regions_only: bool,
    pub(super) must_not_probe: Vec<&'static str>,
    pub(super) probes: Option<ProbeLog>,
    pub(super) required_leaf_opset: Option<u64>,
    pub(super) host_model_paths: Option<ModelPathLog>,
    pub(super) host_source_addresses: Option<Mutex<Vec<usize>>>,
    pub(super) handles_ep_context: bool,
    pub(super) host_buffer_fallback: Option<Arc<dyn ExecutionProvider>>,
    pub(super) automatic_host_fallback: Option<Arc<dyn ExecutionProvider>>,
    pub(super) automatic_self_fallback: Option<Weak<Self>>,
    pub(super) host_search_events: Option<Mutex<Vec<&'static str>>>,
    pub(super) host_group_failure: Option<&'static str>,
    pub(super) host_root_probes: Option<Arc<AtomicUsize>>,
    pub(super) host_root_rewrite_limits: Mutex<Vec<(bool, bool)>>,
    pub(super) host_root_output_arities: Mutex<Vec<Vec<usize>>>,
    pub(super) host_root_failure: Option<&'static str>,
    pub(super) host_root_foreign_leaf: bool,
    pub(super) reject_initializer_defaults: bool,
    pub(super) host_compiler_forks: Option<Arc<AtomicUsize>>,
    pub(super) host_compiler_fork_failure: Option<&'static str>,
    pub(super) host_compiler_fork_result: Option<Arc<dyn ExecutionProvider>>,
    pub(super) host_lowered_work: Option<Arc<[KernelStructure]>>,
    pub(super) host_required_work: Option<Arc<[KernelStructure]>>,
    pub(super) host_work_queries: AtomicUsize,
    pub(super) host_work_failure: Option<&'static str>,
    pub(super) host_work_failure_for: Option<Vec<NodeId>>,
    pub(super) hardware_profile: Option<EpHardwareProfile>,
    pub(super) host_offers: Option<Vec<SourceRegionClaim>>,
    pub(super) host_tree_offers: Option<Vec<SourceRegionClaim>>,
    pub(super) required_tree_body_opset: Option<u64>,
    pub(super) host_retained_offers: Option<Vec<SourceRegionClaim>>,
    pub(super) exclusive_host: bool,
    pub(super) compiled_host_claims: Mutex<Vec<SourceRegionClaim>>,
    pub(super) compiled_host_folding_only: Mutex<Vec<bool>>,
    pub(super) compiled_host_required_only: Mutex<Vec<bool>>,
    pub(super) return_host_artifact: bool,
    pub(super) graph_claims: Vec<&'static str>,
    pub(super) claim_only: Vec<&'static str>,
    pub(super) device_sized: Vec<&'static str>,
    pub(super) wrap_kernel: Option<TestKernelWrapper>,
    pub(super) unavailable_kernel: bool,
    pub(super) missing_leaf_handler: bool,
    pub(super) device: DeviceId,
    pub(super) reported_device_type: Option<DeviceType>,
    pub(super) probe_kernels: bool,
    pub(super) implicit_cpu_retry: bool,
    pub(super) resident_plugin: Option<crate::PluginExecutionProvider>,
    pub(super) legacy_default_domain: Option<&'static str>,
    pub(super) compiled_host_source_domain: Option<&'static str>,
    pub(super) legacy_optimizer_decline: Option<&'static str>,
    pub(super) legacy_optimizer_decline_min_nodes: usize,
    pub(super) prepared_host_decline: Option<&'static str>,
    pub(super) host_rollback_failure: bool,
}

impl AcceleratorEp {
    pub(super) fn new(allowed: Vec<&'static str>) -> Self {
        let mut inner = CpuExecutionProvider::new().unwrap();
        inner.initialize(&EpConfig::default()).unwrap();
        Self {
            inner,
            cpu_inventory: false,
            audit: None,
            allocations: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
            syncs: AtomicUsize::new(0),
            reject_completion: Default::default(),
            uploads: AtomicUsize::new(0),
            allowed,
            compiled_regions_only: false,
            must_not_probe: Vec::new(),
            probes: None,
            required_leaf_opset: None,
            host_model_paths: None,
            host_source_addresses: None,
            handles_ep_context: false,
            host_buffer_fallback: None,
            automatic_host_fallback: None,
            automatic_self_fallback: None,
            host_search_events: None,
            host_group_failure: None,
            host_root_probes: None,
            host_root_rewrite_limits: Mutex::default(),
            host_root_output_arities: Mutex::default(),
            host_root_failure: None,
            host_root_foreign_leaf: false,
            reject_initializer_defaults: false,
            host_compiler_forks: None,
            host_compiler_fork_failure: None,
            host_compiler_fork_result: None,
            host_lowered_work: None,
            host_required_work: None,
            host_work_queries: AtomicUsize::new(0),
            host_work_failure: None,
            host_work_failure_for: None,
            hardware_profile: None,
            host_offers: None,
            host_tree_offers: None,
            required_tree_body_opset: None,
            host_retained_offers: None,
            exclusive_host: false,
            compiled_host_claims: Mutex::default(),
            compiled_host_folding_only: Mutex::default(),
            compiled_host_required_only: Mutex::default(),
            return_host_artifact: false,
            graph_claims: Vec::new(),
            claim_only: Vec::new(),
            device_sized: Vec::new(),
            wrap_kernel: None,
            unavailable_kernel: false,
            missing_leaf_handler: false,
            // Mlx is host-accessible, so the CPU execution path stays valid while
            // the device id differs from CPU:0 for transfer planning.
            device: DeviceId::new(DeviceType::Mlx, 0),
            reported_device_type: None,
            probe_kernels: false,
            implicit_cpu_retry: false,
            resident_plugin: None,
            legacy_default_domain: None,
            compiled_host_source_domain: None,
            legacy_optimizer_decline: None,
            legacy_optimizer_decline_min_nodes: 0,
            prepared_host_decline: None,
            host_rollback_failure: false,
        }
    }

    pub(super) fn claim_only(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.claim_only = allowed;
        ep
    }

    pub(super) fn enable_candidate_recovery(&mut self) {
        self.probe_kernels = true;
        self.implicit_cpu_retry = true;
    }

    pub(super) fn device_sized(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.device_sized = allowed;
        ep
    }
}

impl ExecutionProvider for AcceleratorEp {
    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> EpResult<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        if self.cpu_inventory {
            self.inner.create_node_run_state(node, opset)
        } else {
            Err(EpError::KernelFailed(format!(
                "provider '{}' has no portable semantic-state inventory for node '{}' ({})",
                self.name(),
                node.name,
                node.op_type
            )))
        }
    }

    fn attach_shared_weight_group(&self, _: &crate::SharedWeightGroup) -> EpResult<()> {
        if let Some(events) = &self.host_search_events {
            events.lock().unwrap().push("group");
        }
        if let Some(reason) = self.host_group_failure {
            return Err(nxrt_ep_api::EpError::KernelFailed(reason.into()));
        }
        Ok(())
    }

    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        if self.compiled_regions_only {
            return None;
        }
        if let Some(plugin) = &self.resident_plugin {
            plugin.independent_regions()?;
        }
        Some(nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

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
        if let Some(provider) = &self.host_compiler_fork_result {
            return Ok(Some(provider.clone()));
        }
        self.inner.fork_with_host_region_compiler(compiler)
    }

    fn resource_domain(&self) -> Option<&nxrt_ep_api::resources::ResourceDomain> {
        self.inner.resource_domain()
    }

    fn select_host_root(
        self: Arc<Self>,
        graph: &Graph,
        compiler: &dyn nxrt_ep_api::GraphKernelCompiler,
        context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ep_api::Result<Option<nxrt_ep_api::HostRootOffer>> {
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
            return Err(nxrt_ep_api::EpError::KernelFailed(reason.into()));
        }
        let leaf = if self.host_root_foreign_leaf {
            Arc::new(CpuExecutionProvider::initialized_with_resources(
                Default::default(),
            )?)
        } else {
            self.inner.fork_for_native_execution()?
        };
        compiler.offer_host_root(graph, leaf)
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

    fn allows_implicit_cpu_retry(&self) -> bool {
        self.implicit_cpu_retry
    }

    fn requires_candidate_kernel_probe(&self) -> bool {
        self.probe_kernels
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
        if let Some(events) = &self.host_search_events {
            events.lock().unwrap().push(if retained.is_empty() {
                "offers"
            } else {
                "retained"
            });
        }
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
        if !graph.subgraphs().is_empty()
            && let Some(offers) = &self.host_tree_offers
        {
            if let Some(opset) = self.required_tree_body_opset
                && graph
                    .subgraphs()
                    .values()
                    .any(|body| body.opset_import("") != Some(opset))
            {
                return Ok(Vec::new());
            }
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
        if let Some(audit) = &self.audit
            && let Some(WeightRef::Inline(tensor)) = graph.initializers().values().next()
        {
            audit
                .initializer_owners
                .store(Arc::strong_count(tensor), Ordering::Relaxed);
        }
        if let Some(reason) = self.prepared_host_decline
            && graph.nodes().values().any(Node::has_runtime_artifact)
        {
            return Err(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
                provider: self.name().into(),
                reason: reason.into(),
            });
        }
        if let Some(reason) = self.legacy_optimizer_decline
            && graph.num_nodes() >= self.legacy_optimizer_decline_min_nodes
            && !graph.nodes().values().any(Node::has_runtime_artifact)
        {
            if let Some(events) = &self.host_search_events {
                events.lock().unwrap().push("whole decline");
            }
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
        if let Some(required) = self.required_leaf_opset
            && opset != required
        {
            return KernelMatch::unsupported(format!(
                "fixture requires opset {required}, got {opset}"
            ));
        }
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
        let kernel = self.inner.get_kernel(op, shapes, opset)?;
        Ok(match self.wrap_kernel {
            Some(wrap) => wrap(kernel),
            None => kernel,
        })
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
        self.allocations.fetch_add(1, Ordering::Relaxed);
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
        if self.reject_completion.load(Ordering::Relaxed) {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "injected Host completion failure".into(),
            ));
        }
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
        if let Some(events) = &self.host_search_events {
            events.lock().unwrap().push("automatic fallback");
        }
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
    ) -> EpResult<nxrt_ep_api::PreparedHostRegion> {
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
            if let Some(domain) = self.compiled_host_source_domain {
                assert_eq!(node.domain(), domain);
                node.set_domain("");
            }
            node.set_runtime_artifact(Arc::new(()));
            return Ok(nxrt_ep_api::PreparedHostRegion::Artifact(Box::new(node)));
        }
        Err(nxrt_ep_api::EpError::KernelFailed(
            "recorded model source path".into(),
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyFault {
    Submission,
    SecondSubmission,
    Consumer,
    Wait,
    Unwind,
    Completion,
}

pub(super) struct AsyncAcceleratorEp {
    pub(super) inner: AcceleratorEp,
    pub(super) pending: Mutex<Vec<(Vec<u8>, usize)>>,
    pub(super) fault: Mutex<Option<CopyFault>>,
    pub(super) waits: Arc<AtomicUsize>,
    pub(super) drains: AtomicUsize,
}

pub(super) struct DeviceSizedKernel;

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
    pub(super) fn new(allowed: Vec<&'static str>, waits: Arc<AtomicUsize>) -> Self {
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
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        Some(nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn name(&self) -> &str {
        "async_accel_ep"
    }

    fn allows_implicit_cpu_retry(&self) -> bool {
        self.inner.allows_implicit_cpu_retry()
    }

    fn requires_candidate_kernel_probe(&self) -> bool {
        self.inner.requires_candidate_kernel_probe()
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

pub(super) struct SubsetCompiler {
    pub(super) native: nxrt_executor::NativeGraphCompiler,
    pub(super) op: &'static str,
    pub(super) requires_retained: bool,
    pub(super) compiled: Arc<AtomicUsize>,
    pub(super) fail_compile: Arc<std::sync::atomic::AtomicBool>,
    pub(super) work_requests: Option<Arc<AtomicUsize>>,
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
            .claim_host_regions(graph, leaf, &retained, storage, scope)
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
