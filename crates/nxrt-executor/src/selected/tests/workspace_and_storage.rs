fn int64_initializer(graph: &mut Graph, name: &str, dims: Vec<usize>, values: &[i64]) -> ValueId {
    use nxrt_ir::{TensorData, WeightRef};

    let value = graph.create_named_value(name, DataType::Int64, static_shape(dims.clone()));
    graph.set_initializer(
        value,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                dims,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .into(),
        ),
    );
    value
}

fn f32_scalar_initializer(graph: &mut Graph, name: &str, value: f32) -> ValueId {
    use nxrt_ir::{TensorData, WeightRef};

    let tensor = graph.create_named_value(name, DataType::Float32, static_shape([]));
    graph.set_initializer(
        tensor,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], value.to_le_bytes().to_vec()).into(),
        ),
    );
    tensor
}

/// Shape-specialized kernels must be planned from their implementation promise,
/// including compressed projections absent from the old runtime op inventory.
fn streamed_workspace_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(35)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(13)],
    );
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([13, 2, 17]));
    let mut packed = vec![0x22; 13 * 2 * 17];
    for block in packed.chunks_exact_mut(17) {
        block[0] = 127;
    }
    graph.set_initializer(
        b,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Uint8, vec![13, 2, 17], packed).into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMatMul",
        vec![Some(a), Some(b)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes
        .insert("K".into(), nxrt_ir::Attribute::Int(35));
    node.attributes
        .insert("N".into(), nxrt_ir::Attribute::Int(13));
    node.attributes.insert(
        "format".into(),
        nxrt_ir::Attribute::String(b"mxfp4".to_vec()),
    );
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    graph
}

fn zero_retention_cpu() -> CpuExecutionProvider {
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        Default::default(),
        nxrt_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap();
    CpuExecutionProvider::initialized_with_resources(resources).unwrap()
}

struct WorkspaceDeclarationEp {
    capability_queries: AtomicUsize,
    cpu: CpuExecutionProvider,
    declares_none: bool,
}
impl ExecutionProvider for WorkspaceDeclarationEp {
    fn name(&self) -> &str {
        "workspace_declaration_test_ep"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        nxrt_ir::DeviceType::Cpu
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        self.cpu.shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.capability_queries.fetch_add(1, Ordering::Relaxed);
        if !self.declares_none
            && shapes
                .iter()
                .flatten()
                .any(|dim| matches!(dim, Dim::Symbolic(_)))
        {
            return KernelMatch::unsupported(
                "test EP requires concrete shape for this claim; prepare a specialization",
            );
        }
        let mut result = self.cpu.supports_op(op, opset, shapes, dtypes, layouts);
        if self.declares_none
            && let KernelMatch::Supported {
                workspace_planning, ..
            } = &mut result
        {
            *workspace_planning = nxrt_ep_api::WorkspacePlanning::None;
        }
        result
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn copy(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(source, target, bytes)
    }
    fn copy_async(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        self.cpu.copy_async(source, target, bytes)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
    fn allocate(&self, bytes: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(bytes, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)
    }
}

#[derive(Debug)]
struct WorkspaceAccounting {
    inner: nxrt_memory_governor::MemoryLedger,
    claims: AtomicUsize,
    returns: AtomicUsize,
}

#[derive(Debug)]
struct WorkspaceCountingAuthority(Arc<WorkspaceAccounting>);

impl WorkspaceCountingAuthority {
    fn callbacks(&self) -> (usize, usize) {
        (
            self.0.claims.load(Ordering::Relaxed),
            self.0.returns.load(Ordering::Relaxed),
        )
    }
}

impl nxrt_memory_governor::LeaseAccounting for WorkspaceAccounting {
    fn authority_id(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
        Some(self.inner.authority_id(Tier::Host))
    }
    fn try_claim(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
    ) -> std::result::Result<(), nxrt_memory_api::MemoryError> {
        self.claims.fetch_add(1, Ordering::Relaxed);
        nxrt_memory_governor::LeaseAccounting::try_claim(
            self.inner.ledger().as_ref(),
            tier,
            bytes,
            role,
        )
    }
    fn release(&self, tier: Tier, bytes: u64) {
        self.returns.fetch_add(1, Ordering::Relaxed);
        nxrt_memory_governor::LeaseAccounting::release(self.inner.ledger().as_ref(), tier, bytes);
    }
}

/// Test-only observer around the real lease, without a second claim or a
/// forgotten inner owner. Warm assertions must observe range releases too.
#[derive(Debug)]
struct CountedWorkspaceRange {
    granted: std::sync::Mutex<nxrt_memory_governor::MemoryLease>,
    books: Arc<WorkspaceAccounting>,
}
impl nxrt_memory_governor::LeaseAccounting for CountedWorkspaceRange {
    fn authority_id(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
        Some(self.books.inner.authority_id(Tier::Host))
    }
    fn try_claim(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
    ) -> std::result::Result<(), nxrt_memory_api::MemoryError> {
        self.books.claims.fetch_add(1, Ordering::Relaxed);
        let mut granted = self.granted.lock().unwrap();
        assert_eq!(granted.tier(), tier);
        assert_eq!(granted.role(), role);
        granted.grow(bytes)
    }
    fn release(&self, tier: Tier, bytes: u64) {
        self.books.returns.fetch_add(1, Ordering::Relaxed);
        let mut granted = self.granted.lock().unwrap();
        assert_eq!(granted.tier(), tier);
        assert_eq!(granted.shrink(bytes), bytes);
    }
}

impl MemoryAuthority for WorkspaceCountingAuthority {
    fn authority_id(&self, tier: Tier) -> nxrt_memory_governor::MemoryAuthorityId {
        self.0.inner.authority_id(tier)
    }
    fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.0.inner.pressure_registry(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: nxrt_memory_governor::HolderId,
    ) -> std::result::Result<nxrt_memory_governor::MemoryLease, nxrt_memory_api::MemoryError> {
        nxrt_memory_governor::LeaseAccounting::try_claim(self.0.as_ref(), tier, bytes, role)?;
        Ok(nxrt_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            self.0.clone(),
        ))
    }
    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: nxrt_memory_governor::CapacityRange,
        role: MemoryRole,
        holder: nxrt_memory_governor::HolderId,
    ) -> std::result::Result<Option<nxrt_memory_governor::MemoryLease>, nxrt_memory_api::MemoryError>
    {
        self.0.claims.fetch_add(1, Ordering::Relaxed);
        let granted = self
            .0
            .inner
            .try_reserve_range(tier, capacity, role, holder)?
            .expect("reference ledger supports atomic ranges");
        let bytes = granted.bytes();
        Ok(Some(nxrt_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            Arc::new(CountedWorkspaceRange {
                granted: std::sync::Mutex::new(granted),
                books: self.0.clone(),
            }),
        )))
    }
    fn available(&self, tier: Tier) -> u64 {
        self.0.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.0.inner.used(tier)
    }
}

fn completed_workspace_fixture(
    expose_registry: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    nxrt_memory_governor::AllocationRegistry,
) {
    completed_workspace_fixture_with_demand(expose_registry, false)
}
fn completed_dynamic_workspace_fixture(
    expose_registry: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    nxrt_memory_governor::AllocationRegistry,
) {
    completed_workspace_fixture_with_demand(expose_registry, true)
}
fn completed_workspace_fixture_with_demand(
    expose_registry: bool,
    runtime_workspace_demand: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    nxrt_memory_governor::AllocationRegistry,
) {
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 4096, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(19)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool)
    .unwrap();
    let mut ep = DeferredValidationEp::new();
    ep.runtime_workspace_demand = runtime_workspace_demand;
    ep.cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    ep.workspace_bytes.store(32, Ordering::Relaxed);
    ep.workspace_registry = expose_registry.then(|| books.pressure_registry(Tier::Host).unwrap());
    ep.fail_next.store(false, Ordering::Relaxed);
    let ep = Arc::new(ep);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let elements = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(elements)]);
    let output =
        graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(elements)]);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, ep, books, manager)
}

fn completed_workspace_input(elements: usize) -> Tensor {
    Tensor::from_raw(
        DataType::Float32,
        vec![elements],
        &vec![3.0f32; elements]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

struct OutputWorkspaceProbeEp {
    deferred: bool,
    failure: Arc<AtomicU8>,
    cpu: CpuExecutionProvider,
    plans: Arc<std::sync::Mutex<Vec<Vec<OutputMetadata<'static>>>>>,
}
struct OutputWorkspaceProbeKernel {
    deferred: bool,
    failure: Arc<AtomicU8>,
    origin: AtomicUsize,
    slots: Vec<bool>,
    plans: Arc<std::sync::Mutex<Vec<Vec<OutputMetadata<'static>>>>>,
}
impl OutputWorkspaceProbeKernel {
    fn bytes(&self, outputs: &[OutputMetadata<'_>]) -> nxrt_ep_api::Result<u64> {
        if outputs.len() != self.slots.len() {
            return Err(EpError::KernelFailed(
                "workspace output positions were compressed".into(),
            ));
        }
        let mut bytes = 0;
        for (index, (present, output)) in self.slots.iter().zip(outputs).enumerate() {
            match (present, output) {
                (false, OutputMetadata::Absent) => {}
                (true, OutputMetadata::Tensor { shape, .. }) => {
                    bytes += shape.iter().product::<usize>() as u64 * 8
                }
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "workspace output #{index}: expected presence {present}, received {output:?}; slots={:?}; bind an exact output extent before preparation",
                        self.slots
                    )));
                }
            }
        }
        Ok(bytes)
    }
}
impl Kernel for OutputWorkspaceProbeKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        if self.deferred {
            return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
        }
        let bytes = self.bytes(outputs)?;
        self.plans.lock().unwrap().push(
            outputs
                .iter()
                .cloned()
                .map(OutputMetadata::into_owned)
                .collect(),
        );
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(bytes),
                alignment: 8,
                ..WorkspaceRequirement::NONE
            },
        ))
    }
    fn workspace_requirement_for_execution(
        &self,
        _: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        if self
            .failure
            .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output workspace planning failure; retry with valid bindings".into(),
            ));
        }
        if !self.deferred {
            return match cached {
                Some(preparation) => preparation,
                None => self.workspace_requirement(metadata, facts)?,
            }
            .require_ready()
            .map(nxrt_ep_api::WorkspaceExecutionPreparation::Ready);
        }
        assert!(
            !outputs.is_empty(),
            "deferred native planner must receive actual output storage"
        );
        let actual = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<Vec<_>>();
        assert_eq!(actual, facts);
        let output = outputs.iter().find(|output| !output.is_absent()).unwrap();
        self.origin.store(
            output.data.0 as usize + output.byte_offset,
            Ordering::Relaxed,
        );
        self.plans.lock().unwrap().push(
            actual
                .iter()
                .cloned()
                .map(OutputMetadata::into_owned)
                .collect(),
        );
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(self.bytes(&actual)?),
                alignment: 8,
                ..WorkspaceRequirement::NONE
            },
        ))
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "output-bound probe requires prepared workspace".into(),
        ))
    }
    fn execute_in_context(
        &self,
        _: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        if self
            .failure
            .compare_exchange(2, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output kernel execution failure; retry the request".into(),
            ));
        }
        if self
            .failure
            .compare_exchange(3, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            panic!("forced output kernel panic");
        }
        if self.deferred {
            let output = outputs.iter().find(|output| !output.is_absent()).unwrap();
            assert_eq!(
                self.origin.load(Ordering::Relaxed),
                output.data.0 as usize + output.byte_offset
            );
        }
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<Vec<_>>();
        let bytes = self.bytes(&facts)?;
        assert!(workspace.is_some_and(|workspace| workspace.bytes() as u64 >= bytes));
        for output in outputs.iter_mut().filter(|output| !output.is_absent()) {
            let bytes = output.byte_size();
            // SAFETY: this fixture receives exclusive, contiguous Host outputs.
            unsafe { std::ptr::write_bytes(output.data_ptr_mut::<u8>(), 0x5A, bytes) };
        }
        Ok(())
    }
}
struct PrefixBoundOutputKernel {
    inner: OutputWorkspaceProbeKernel,
    final_requirement: std::sync::Mutex<Option<WorkspaceRequirement>>,
    warmed: AtomicBool,
}
impl Kernel for PrefixBoundOutputKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        Ok(nxrt_ep_api::WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let requirement = self
            .inner
            .workspace_requirement_for_execution(inputs, outputs, metadata, facts, cached)?
            .require_ready()?;
        if self.warmed.load(Ordering::Relaxed) {
            return Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
                requirement,
            ));
        }
        *self.final_requirement.lock().unwrap() = Some(requirement);
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Bind(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(requirement.capacity.minimum() / 2),
                ..requirement
            },
        ))
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        binding: Option<WorkspaceView>,
    ) -> nxrt_ep_api::Result<WorkspaceRequirement> {
        let final_requirement = self.final_requirement.lock().unwrap().unwrap();
        assert!(binding.is_some_and(|view| view.bytes() as u64 >= final_requirement.capacity.minimum() / 2));
        if self
            .inner
            .failure
            .compare_exchange(7, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced bound workspace planning failure; retry preparation".into(),
            ));
        }
        // Ask the existing allocator injection to reject the second admission.
        let _ = self
            .inner
            .failure
            .compare_exchange(8, 4, Ordering::SeqCst, Ordering::SeqCst);
        Ok(final_requirement)
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        panic!("bound probe requires caller workspace")
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.inner.execute_in_context(
            inputs,
            outputs,
            kernel_execution_context.for_workspace(workspace),
        )?;
        self.warmed.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl ExecutionProvider for OutputWorkspaceProbeEp {
    fn name(&self) -> &str {
        "output_workspace_probe"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        self.cpu.shutdown()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if matches!(node.op_type.as_str(), "Attention" | "OutputWorkspaceProbe") {
            KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); node.output_values().count()],
            }
        } else {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if matches!(node.op_type.as_str(), "Attention" | "OutputWorkspaceProbe") {
            let kernel = OutputWorkspaceProbeKernel {
                deferred: self.deferred
                    && node.attr("workspace_known").and_then(Attribute::as_int) != Some(1),
                failure: self.failure.clone(),
                origin: AtomicUsize::new(0),
                slots: node.outputs().iter().map(Option::is_some).collect(),
                plans: self.plans.clone(),
            };
            if node.attr("bound_workspace").and_then(Attribute::as_int) == Some(1) {
                Ok(Box::new(PrefixBoundOutputKernel {
                    inner: kernel,
                    final_requirement: Default::default(),
                    warmed: AtomicBool::new(false),
                }))
            } else {
                Ok(Box::new(kernel))
            }
        } else {
            self.cpu.get_kernel(node, shapes, opset)
        }
    }
    fn allocate(&self, bytes: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(bytes, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)?;
        if self
            .failure
            .compare_exchange(9, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced parked buffer deallocation error".into(),
            ));
        }
        Ok(())
    }
    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> nxrt_ep_api::Result<WorkspaceAllocation> {
        if self
            .failure
            .compare_exchange(4, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output workspace admission failure; retry with available capacity".into(),
            ));
        }
        self.cpu.allocate_workspace(capacity, alignment, role)
    }
    fn deallocate_workspace(&self, owner: WorkspaceAllocation) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate_workspace(owner)
    }
    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, bytes)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, bytes)
    }
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if self
            .failure
            .compare_exchange(5, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced input upload failure; retry the request".into(),
            ));
        }
        if self
            .failure
            .compare_exchange(6, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            panic!("forced input upload panic");
        }
        self.cpu.copy_from_host(src, dst)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}

fn run_storage_fixture(stage: u8) -> (Executor, Arc<OutputWorkspaceProbeEp>, ValueId, ValueId) {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: false,
        failure: Arc::new(AtomicU8::new(stage)),
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let first = graph.create_named_value("first", DataType::Float32, static_shape([64]));
    let second = graph.create_named_value("second", DataType::Float32, static_shape([64]));
    graph.add_input(first);
    graph.add_input(second);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![Some(first)],
        vec![output],
    ));
    graph.add_output(output);
    // Graph outputs cannot borrow read-only caller storage, so this input must
    // take the upload path after `first` qualified for zero-copy borrowing.
    graph.add_output(second);
    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, ep, first, second)
}

#[path = "../workspace_loan_tests.rs"]
mod workspace_loan_tests;

#[path = "../workspace_report_tests.rs"]
mod workspace_report_tests;

#[path = "../workspace_completion_tests.rs"]
mod workspace_completion_tests;

#[path = "../workspace_lane_tests.rs"]
mod workspace_lane_tests;

#[path = "../workspace_context_tests.rs"]
mod workspace_context_tests;

#[path = "../half_projection_workspace_tests.rs"]
mod half_projection_workspace_tests;

#[path = "../optional_workspace_tests.rs"]
mod optional_workspace_tests;

#[path = "../block_constant_state_tests.rs"]
mod block_constant_state_tests;

#[path = "workspace_and_storage/accounting.rs"]
mod accounting;
#[path = "workspace_and_storage/backing.rs"]
mod backing;
#[path = "workspace_and_storage/captured.rs"]
mod captured;
#[path = "workspace_and_storage/external.rs"]
mod external;
#[path = "workspace_and_storage/preparation.rs"]
mod preparation;
#[path = "workspace_and_storage/retirement.rs"]
mod retirement;
#[path = "workspace_and_storage/sharing.rs"]
mod sharing;
