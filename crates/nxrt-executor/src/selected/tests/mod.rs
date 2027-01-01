use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use nxrt_ep_api::{
    CaptureSupport, Cost, EpConfig, EpError, ExecutionProviderCapabilities, Fence, Kernel,
    NegotiatedWeight, executor_artifacts::ExecutorArtifactPolicy,
    executor_artifacts::ExecutorArtifactReport, executor_artifacts::ExecutorArtifactState,
    executor_artifacts::ExecutorRouteResidencyConfig,
};
use nxrt_memory_api::{MemoryRole, Tier};
use nxrt_memory_governor::MemoryAuthority;

use super::*;

fn build_main_exec(graph: Graph) -> Executor {
    session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

#[track_caller]
fn assert_deferred_collection(executor: &Executor) {
    let report = executor
        .workspace_collection_memo
        .as_ref()
        .expect("successful Deferred metadata collection is cached without claiming backing")
        .collected
        .report(None);
    assert!(
        matches!(report, WorkspacePreparationReport::Deferred { .. }),
        "live execution or an admission failure must not turn Deferred metadata into a complete report: {report:?}"
    );
}

struct CountingAllocator;

thread_local! {
    static COUNT_HOST_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    static HOST_ALLOCATION_COUNT: Cell<u64> = const { Cell::new(0) };
    static HOST_ALLOCATION_SIZES: Cell<[usize; 8]> = const { Cell::new([0; 8]) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| {
                    let index = count.get() as usize;
                    count.set(count.get() + 1);
                    HOST_ALLOCATION_SIZES.with(|sizes| {
                        let mut values = sizes.get();
                        if index < values.len() {
                            values[index] = layout.size();
                            sizes.set(values);
                        }
                    });
                });
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_host_allocations<T>(operation: impl FnOnce() -> T) -> (T, u64) {
    HOST_ALLOCATION_COUNT.with(|count| count.set(0));
    HOST_ALLOCATION_SIZES.with(|sizes| sizes.set([0; 8]));
    COUNT_HOST_ALLOCATIONS.with(|enabled| enabled.set(true));
    let result = operation();
    COUNT_HOST_ALLOCATIONS.with(|enabled| enabled.set(false));
    (result, HOST_ALLOCATION_COUNT.with(Cell::get))
}

#[derive(Clone, Copy)]
enum TestWorkspaceDemand {
    FixedBound(usize),
    Runtime,
}
struct DeferredValidationKernel {
    independent_region: Option<fn()>,
    workspace_demand: TestWorkspaceDemand,
    workspace_lifetime: WorkspaceLifetime,
    workspace_scale: usize,
    workspace_bytes: Arc<AtomicUsize>,
    fail_next: Arc<AtomicBool>,
    panic_next: Arc<AtomicBool>,
    host_failure_next: Arc<AtomicBool>,
    validation_latch: Arc<AtomicU32>,
    executions: Arc<AtomicUsize>,
}

impl Kernel for DeferredValidationKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        let bytes = match self.workspace_demand {
            TestWorkspaceDemand::Runtime => {
                return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
            }
            TestWorkspaceDemand::FixedBound(bytes) => bytes,
        };
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(
                    (bytes
                        * inputs
                            .first()
                            .map_or(0, |input| input.shape.iter().product::<usize>())
                        * self.workspace_scale) as u64,
                ),
                alignment: 64,
                lifetime: self.workspace_lifetime,
            },
        ))
    }

    fn workspace_requirement_for_execution(
        &self,
        _inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _facts: &[OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let bytes = self.workspace_bytes.load(Ordering::Relaxed);
        if let TestWorkspaceDemand::FixedBound(bound) = self.workspace_demand
            && bytes > bound
        {
            return Err(EpError::KernelFailed(format!(
                "test workspace demand {bytes} exceeds static bound {bound}; use the runtime-demand fixture for same-shape growth"
            )));
        }
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(
                    (bytes
                        * metadata
                            .first()
                            .map_or(0, |input| input.shape.iter().product::<usize>())
                        * self.workspace_scale) as u64,
                ),
                alignment: 64,
                lifetime: self.workspace_lifetime,
            },
        ))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let required = self.workspace_bytes.load(Ordering::Relaxed)
            * inputs
                .first()
                .map_or(0, |input| input.shape.iter().product::<usize>())
            * self.workspace_scale;
        if required != 0 {
            let scratch =
                workspace.ok_or_else(|| EpError::KernelFailed("test workspace missing".into()))?;
            assert!(scratch.bytes() >= required);
            // SAFETY: this Host fixture exclusively borrows the checked scratch extent.
            unsafe { std::ptr::write_bytes(scratch.ptr().0.cast::<u8>(), 0xA5, required) };
        }
        self.execute(inputs, outputs)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        if inputs.len() != 1
            || outputs.len() != 1
            || inputs[0].byte_size() != outputs[0].byte_size()
        {
            return Err(EpError::KernelFailed(
                "deferred validation test kernel received invalid I/O".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                inputs[0].data.0.cast::<u8>(),
                outputs[0].data.0.cast::<u8>(),
                inputs[0].byte_size(),
            );
        }
        self.executions.fetch_add(1, Ordering::Relaxed);
        if let Some(run) = self.independent_region {
            run();
        }
        if self.host_failure_next.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced host kernel failure without device flags".into(),
            ));
        }
        if self.fail_next.swap(false, Ordering::Relaxed) {
            self.validation_latch.store(0x40, Ordering::Relaxed);
        }
        if self.panic_next.swap(false, Ordering::Relaxed) {
            panic!("forced deferred validation kernel panic");
        }
        Ok(())
    }
}

type WorkspaceReleaseHook = Arc<dyn Fn(usize) + Send + Sync>;

struct DeferredValidationEp {
    independent_region: Option<fn()>,
    runtime_workspace_demand: bool,
    workspace_bytes: Arc<AtomicUsize>,
    workspace_registry: Option<nxrt_memory_governor::PressureRegistry>,
    workspace_allocations: AtomicUsize,
    workspace_releases: AtomicUsize,
    workspace_registry_calls: AtomicUsize,
    fail_workspace_registry: AtomicBool,
    workspace_release_hook: std::sync::Mutex<Option<WorkspaceReleaseHook>>,
    completion_observation_enabled: AtomicBool,
    completion_observations: AtomicUsize,
    fail_workspace_release: AtomicBool,
    fail_workspace_sync: AtomicBool,
    panic_workspace_sync: AtomicBool,
    cpu: CpuExecutionProvider,
    fail_next: Arc<AtomicBool>,
    validation_latch: Arc<AtomicU32>,
    executions: Arc<AtomicUsize>,
    synchronized_executions: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    reset_failure_at: Arc<AtomicUsize>,
    validation_state: Arc<std::sync::Mutex<DeferredValidationState>>,
    next_validation_generation: Arc<AtomicU64>,
    validation_consume_attempts: Arc<AtomicUsize>,
    sync_calls: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
    host_failure_next: Arc<AtomicBool>,
    graph_reset_failure: Arc<AtomicBool>,
    graph_reset_calls: Arc<AtomicUsize>,
    retired_graphs: std::sync::Mutex<Vec<DeviceGraphToken>>,
    binding_releases: AtomicUsize,
    route_boundary_calls: Arc<AtomicUsize>,
    route_boundary_before_sync: Arc<AtomicBool>,
    route_boundary_before_validation: Arc<AtomicBool>,
    route_boundary_required: Arc<AtomicBool>,
    return_foreign_config_device: Arc<AtomicBool>,
    return_foreign_artifact_finalization: Arc<AtomicBool>,
    replay_artifact_finalization: Arc<AtomicBool>,
    panic_artifact_inspection: AtomicBool,
    artifact_drains: AtomicUsize,
    fail_artifact_drain: AtomicBool,
    artifact_finalization_cache: Arc<std::sync::Mutex<Option<ExecutorArtifactReport>>>,
    route_boundary_executors: Arc<std::sync::Mutex<Vec<ExecutorInstanceId>>>,
    route_lifecycle_events: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

#[derive(Default)]
struct DeferredValidationState {
    active: Option<nxrt_ep_api::DeviceValidationToken>,
    recipients: Vec<nxrt_ep_api::DeviceValidationOwner>,
    owners: HashMap<nxrt_ep_api::DeviceValidationOwner, Option<(u64, u32)>>,
}

struct TestArtifactUseGuard(Arc<std::sync::Mutex<Vec<&'static str>>>);

impl Drop for TestArtifactUseGuard {
    fn drop(&mut self) {
        self.0.lock().unwrap().push("release");
    }
}

impl nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard for TestArtifactUseGuard {}

struct TestArtifactRequirement(Arc<std::sync::Mutex<Vec<&'static str>>>);

impl nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState for TestArtifactRequirement {
    fn acquire_use(
        &self,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard>>
    {
        self.0.lock().unwrap().push("lease");
        Ok(Box::new(TestArtifactUseGuard(self.0.clone())))
    }
}

impl DeferredValidationEp {
    fn new() -> Self {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        Self {
            cpu,
            workspace_bytes: Arc::new(AtomicUsize::new(0)),
            workspace_registry: None,
            runtime_workspace_demand: false,
            workspace_allocations: AtomicUsize::new(0),
            workspace_releases: AtomicUsize::new(0),
            workspace_registry_calls: AtomicUsize::new(0),
            fail_workspace_registry: AtomicBool::new(false),
            workspace_release_hook: std::sync::Mutex::new(None),
            independent_region: None,
            completion_observation_enabled: AtomicBool::new(false),
            completion_observations: AtomicUsize::new(0),
            fail_workspace_release: AtomicBool::new(false),
            fail_workspace_sync: AtomicBool::new(false),
            panic_workspace_sync: AtomicBool::new(false),
            fail_next: Arc::new(AtomicBool::new(true)),
            validation_latch: Arc::new(AtomicU32::new(0)),
            executions: Arc::new(AtomicUsize::new(0)),
            synchronized_executions: Arc::new(AtomicUsize::new(0)),
            resets: Arc::new(AtomicUsize::new(0)),
            reset_failure_at: Arc::new(AtomicUsize::new(0)),
            validation_state: Arc::new(std::sync::Mutex::new(DeferredValidationState::default())),
            next_validation_generation: Arc::new(AtomicU64::new(1)),
            validation_consume_attempts: Arc::new(AtomicUsize::new(0)),
            sync_calls: Arc::new(AtomicUsize::new(0)),
            panic_next: Arc::new(AtomicBool::new(false)),
            host_failure_next: Arc::new(AtomicBool::new(false)),
            graph_reset_failure: Arc::new(AtomicBool::new(false)),
            graph_reset_calls: Arc::new(AtomicUsize::new(0)),
            retired_graphs: std::sync::Mutex::new(Vec::new()),
            binding_releases: AtomicUsize::new(0),
            route_boundary_calls: Arc::new(AtomicUsize::new(0)),
            route_boundary_before_sync: Arc::new(AtomicBool::new(false)),
            route_boundary_before_validation: Arc::new(AtomicBool::new(false)),
            route_boundary_required: Arc::new(AtomicBool::new(false)),
            return_foreign_config_device: Arc::new(AtomicBool::new(false)),
            return_foreign_artifact_finalization: Arc::new(AtomicBool::new(false)),
            replay_artifact_finalization: Arc::new(AtomicBool::new(false)),
            panic_artifact_inspection: AtomicBool::new(false),
            artifact_drains: AtomicUsize::new(0),
            fail_artifact_drain: AtomicBool::new(false),
            artifact_finalization_cache: Arc::new(std::sync::Mutex::new(None)),
            route_boundary_executors: Arc::new(std::sync::Mutex::new(Vec::new())),
            route_lifecycle_events: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    fn consume_validation_token(
        &self,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        self.validation_consume_attempts
            .fetch_add(1, Ordering::Relaxed);
        self.route_lifecycle_events.lock().unwrap().push("receipt");
        let mut state = self.validation_state.lock().unwrap();
        if let Some(Some((generation, flags))) = state.owners.get(&token.owner())
            && *generation == token.generation()
        {
            return Ok(*flags);
        }
        match state.active {
            Some(expected)
                if expected.generation() == token.generation()
                    && state.recipients.contains(&token.owner()) => {}
            Some(expected) => {
                return Err(EpError::KernelFailed(format!(
                    "validation token owner={} generation={} cannot consume active owner={} \
                     generation={}",
                    token.owner().get(),
                    token.generation(),
                    expected.owner().get(),
                    expected.generation()
                )));
            }
            None => {
                return Err(EpError::KernelFailed(format!(
                    "validation token owner={} generation={} is stale",
                    token.owner().get(),
                    token.generation()
                )));
            }
        }
        let result = self
            .check_validation_latch()
            .and_then(|flags| self.reset_validation_latch().map(|()| flags));
        if let Ok(flags) = &result {
            let generation = token.generation();
            for owner in state.recipients.clone() {
                state.owners.insert(owner, Some((generation, *flags)));
            }
            state.active = None;
            state.recipients.clear();
        }
        result
    }
}

impl ExecutionProvider for DeferredValidationEp {
    fn name(&self) -> &str {
        "deferred_validation_test_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        if op.op_type == "DeferredValidation" {
            KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            }
        } else {
            KernelMatch::unsupported("test EP only supports DeferredValidation")
        }
    }

    fn get_kernel(
        &self,
        op: &Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(DeferredValidationKernel {
            independent_region: self.independent_region,
            workspace_demand: if self.runtime_workspace_demand {
                TestWorkspaceDemand::Runtime
            } else {
                TestWorkspaceDemand::FixedBound(self.workspace_bytes.load(Ordering::Relaxed))
            },
            workspace_lifetime: if op.attr("persistent_workspace").and_then(Attribute::as_int)
                == Some(1)
            {
                WorkspaceLifetime::SessionPersistent
            } else {
                WorkspaceLifetime::StepScoped
            },
            workspace_scale: op
                .attr("workspace_scale")
                .and_then(Attribute::as_int)
                .map_or(1, |scale| scale as usize),
            workspace_bytes: Arc::clone(&self.workspace_bytes),
            fail_next: Arc::clone(&self.fail_next),
            panic_next: Arc::clone(&self.panic_next),
            host_failure_next: Arc::clone(&self.host_failure_next),
            validation_latch: Arc::clone(&self.validation_latch),
            executions: Arc::clone(&self.executions),
        }))
    }

    fn workspace_pressure_registry(
        &self,
    ) -> nxrt_ep_api::Result<Option<nxrt_memory_governor::PressureRegistry>> {
        self.workspace_registry_calls
            .fetch_add(1, Ordering::Relaxed);
        if self.fail_workspace_registry.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced pressure registry failure; retry after restoring workspace authority"
                    .into(),
            ));
        }
        Ok(self.workspace_registry.clone())
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> nxrt_ep_api::Result<WorkspaceAllocation> {
        self.workspace_allocations.fetch_add(1, Ordering::Relaxed);
        self.cpu.allocate_workspace(capacity, alignment, role)
    }

    fn deallocate_workspace(&self, workspace: WorkspaceAllocation) -> nxrt_ep_api::Result<()> {
        let release = self.workspace_releases.fetch_add(1, Ordering::Relaxed) + 1;
        let hook = self.workspace_release_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(release);
        }
        if self.fail_workspace_release.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced workspace release failure; ownership remains quarantined".into(),
            ));
        }

        if self.workspace_registry.is_none() {
            return self.cpu.deallocate_workspace(workspace);
        }
        let nxrt_ep_api::BoundBufferOwnership::Managed(owner) = workspace
            .into_buffer()
            .into_bound_ownership()
            .expect("managed test workspace")
        else {
            panic!("managed test workspace");
        };
        let outcome = (*owner)
            .release_now()
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        assert!(outcome.is_complete());
        Ok(())
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.binding_releases.fetch_add(1, Ordering::Relaxed);
        self.cpu.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        self.sync()?;
        self.cpu.copy_to_host(src, dst)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.sync_calls.fetch_add(1, Ordering::Relaxed);
        if self.panic_workspace_sync.swap(false, Ordering::Relaxed) {
            panic!("forced workspace preflight sync panic");
        }
        if self.fail_workspace_sync.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed("forced workspace preflight sync failure; restore completion before replacing workspace".into()));
        }
        self.synchronized_executions
            .store(self.executions.load(Ordering::Relaxed), Ordering::Relaxed);
        self.route_lifecycle_events.lock().unwrap().push("sync");
        Ok(())
    }

    fn register_device_validation_owner(
        &self,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationRegistration> {
        let owner = nxrt_ep_api::DeviceValidationOwner::new();
        let mut state = self.validation_state.lock().unwrap();
        if state.owners.insert(owner, None).is_some() {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} already registered",
                owner.get()
            )));
        }
        Ok(nxrt_ep_api::DeviceValidationRegistration::new(owner, ()))
    }

    fn unregister_device_validation_owner(
        &self,
        registration: &mut nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<()> {
        let owner = registration.owner();
        let mut state = self.validation_state.lock().unwrap();
        if state.active.is_some() && state.recipients.contains(&owner) {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} still pending",
                owner.get()
            )));
        }
        state.owners.remove(&owner);
        Ok(())
    }

    fn begin_device_validation(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationToken> {
        let owner = registration.owner();
        let mut state = self.validation_state.lock().unwrap();
        if let Some(token) = state.active {
            return Err(EpError::KernelFailed(format!(
                "previous deferred device validation is still pending (owner={} generation={})",
                token.owner().get(),
                token.generation()
            )));
        }
        if !state.owners.contains_key(&owner) {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} is unregistered",
                owner.get()
            )));
        }
        self.reset_validation_latch()?;
        let generation = self
            .next_validation_generation
            .fetch_add(1, Ordering::Relaxed);
        let token = nxrt_ep_api::DeviceValidationToken::new(owner, generation);
        state.active = Some(token);
        state.recipients.clear();
        state.recipients.push(owner);
        state.owners.insert(owner, None);
        Ok(token)
    }

    fn add_device_validation_recipient(
        &self,
        submission: nxrt_ep_api::DeviceValidationToken,
        recipient: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationToken> {
        let recipient = recipient.owner();
        let mut state = self.validation_state.lock().unwrap();
        if state.active != Some(submission) || !state.owners.contains_key(&recipient) {
            return Err(EpError::KernelFailed(
                "validation recipient does not belong to the active submission".into(),
            ));
        }
        state.recipients.push(recipient);
        state.owners.insert(recipient, None);
        Ok(nxrt_ep_api::DeviceValidationToken::new(
            recipient,
            submission.generation(),
        ))
    }

    fn defers_device_validation(&self) -> bool {
        true
    }

    fn abort_device_validation_submission(
        &self,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        self.consume_validation_token(token)
    }

    fn poll_device_validation_completion(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationCompletion> {
        use nxrt_ep_api::DeviceValidationCompletion as Completion;
        self.completion_observations.fetch_add(1, Ordering::Relaxed);
        if !self.completion_observation_enabled.load(Ordering::Relaxed) {
            return Ok(Completion::Unavailable);
        }
        if token.owner() != registration.owner() {
            return Err(EpError::KernelFailed(
                "foreign completion token owner".into(),
            ));
        }
        let state = self.validation_state.lock().unwrap();
        if let Some(Some((generation, flags))) = state.owners.get(&token.owner())
            && *generation == token.generation()
        {
            return Ok(Completion::Complete { flags: *flags });
        }
        if state
            .active
            .is_some_and(|active| active.generation() == token.generation())
            && state.recipients.contains(&token.owner())
        {
            return Ok(Completion::Pending);
        }
        Err(EpError::KernelFailed(
            "stale completion generation; retain the original token".into(),
        ))
    }

    fn consume_device_validation_error(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        if registration.owner() != token.owner() {
            return Err(EpError::KernelFailed(format!(
                "validation token owner={} is foreign to registration owner={}",
                token.owner().get(),
                registration.owner().get()
            )));
        }
        self.consume_validation_token(token)
    }

    fn reset_owned_device_graph(
        &self,
        token: nxrt_ep_api::DeviceGraphToken,
    ) -> nxrt_ep_api::Result<bool> {
        self.retired_graphs.lock().unwrap().push(token);
        self.graph_reset_calls.fetch_add(1, Ordering::Relaxed);
        if self.graph_reset_failure.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced device graph reset failure".into(),
            ));
        }
        Ok(true)
    }

    fn consume_route_residency_at_boundary_for_executor(
        &self,
        executor: ExecutorInstanceId,
    ) -> nxrt_ep_api::Result<()> {
        if self.synchronized_executions.load(Ordering::Relaxed)
            != self.executions.load(Ordering::Relaxed)
        {
            self.route_boundary_before_sync
                .store(true, Ordering::Relaxed);
        }
        let mut events = self.route_lifecycle_events.lock().unwrap();
        if !events.ends_with(&["sync", "release", "receipt"]) {
            self.route_boundary_before_validation
                .store(true, Ordering::Relaxed);
        }
        events.push("boundary");
        drop(events);
        self.route_boundary_executors.lock().unwrap().push(executor);
        self.route_boundary_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn executor_artifact_policy(&self) -> nxrt_ep_api::Result<ExecutorArtifactPolicy> {
        Ok(ExecutorArtifactPolicy::new(
            nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::UNSCOPED,
            if self.return_foreign_config_device.load(Ordering::Relaxed) {
                nxrt_ir::DeviceId::cuda(0)
            } else {
                self.device_id()
            },
            if self.route_boundary_required.load(Ordering::Relaxed) {
                ExecutorRouteResidencyConfig::Enabled
            } else {
                ExecutorRouteResidencyConfig::Disabled
            },
        ))
    }

    fn inspect_executor_artifacts(
        &self,
        _provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        _banks: &[nxrt_ep_api::FinalizedExpertBank],
    ) -> nxrt_ep_api::Result<ExecutorArtifactReport> {
        assert!(
            !self.panic_artifact_inspection.load(Ordering::Relaxed),
            "injected panic during artifact inspection"
        );
        if self
            .return_foreign_artifact_finalization
            .load(Ordering::Relaxed)
        {
            return Ok(ExecutorArtifactReport::observed(
                nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(1),
                ExecutorInstanceId::from_raw(executor.get().saturating_add(1)),
                generation,
                readiness,
                ExecutorArtifactState::Required,
            ));
        }
        if self.replay_artifact_finalization.load(Ordering::Relaxed)
            && let Some(cached) = self.artifact_finalization_cache.lock().unwrap().clone()
        {
            return Ok(cached);
        }
        let report = ExecutorArtifactReport::observed(
            nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::UNSCOPED,
            executor,
            generation,
            readiness,
            if self.route_boundary_required.load(Ordering::Relaxed) {
                ExecutorArtifactState::Required
            } else {
                ExecutorArtifactState::Disabled
            },
        );
        *self.artifact_finalization_cache.lock().unwrap() = Some(report.clone());
        Ok(report)
    }

    fn executor_artifact_requirement(
        &self,
        _provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        _executor: ExecutorInstanceId,
        _generation: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<
        Option<Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>>,
    > {
        Ok(self
            .route_boundary_required
            .load(Ordering::Relaxed)
            .then(|| {
                Arc::new(TestArtifactRequirement(self.route_lifecycle_events.clone()))
                    as Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>
            }))
    }

    fn drain_executor_artifacts(
        &self,
        _: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        _: ExecutorInstanceId,
        _: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<()> {
        self.artifact_drains.fetch_add(1, Ordering::Relaxed);
        if self.fail_artifact_drain.load(Ordering::Relaxed) {
            Err(EpError::KernelFailed(
                "injected artifact drain failure".into(),
            ))
        } else {
            Ok(())
        }
    }
}

impl DeferredValidationEp {
    fn reset_validation_latch(&self) -> nxrt_ep_api::Result<()> {
        let call = self.resets.fetch_add(1, Ordering::Relaxed) + 1;
        if self.reset_failure_at.load(Ordering::Relaxed) == call {
            return Err(EpError::KernelFailed(
                "forced device validation reset failure".into(),
            ));
        }
        self.validation_latch.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn check_validation_latch(&self) -> nxrt_ep_api::Result<u32> {
        if self.synchronized_executions.load(Ordering::Relaxed)
            != self.executions.load(Ordering::Relaxed)
        {
            return Err(EpError::KernelFailed(
                "device validation latch checked before synchronization".into(),
            ));
        }
        Ok(self.validation_latch.load(Ordering::Relaxed))
    }
}

fn deferred_validation_bound_fixture_for_provider(
    ep: Arc<DeferredValidationEp>,
) -> (Executor, Vec<DeviceIoBinding>) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut bindings = vec![
        executor
            .allocate_device_binding("input".into(), None, DataType::Float32, vec![2], vec![2])
            .unwrap(),
        executor
            .allocate_device_output_binding("output".into(), DataType::Float32, vec![2], vec![2])
            .unwrap(),
    ];
    bindings[0]
        .write_bytes(
            0,
            &[3.0f32, 7.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    (executor, bindings)
}

fn deferred_validation_bound_fixture() -> (Executor, Arc<DeferredValidationEp>, Vec<DeviceIoBinding>)
{
    let ep = Arc::new(DeferredValidationEp::new());
    let (executor, bindings) = deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    (executor, ep, bindings)
}

// Exercise the same activated workspace and scoped bindings as session routing.
fn listed_region_outputs(
    executor: &mut Executor,
    feeds: &[(&str, RegionFeed<'_>)],
    loans: &[(&str, crate::HostTensorRef<'_>)],
    bindings: &mut [DeviceIoBinding],
    regional: &mut [RegionBinding<'_>],
    buffers: &mut [RegionBuffer<'_>],
) -> Result<crate::DeviceBindingOutputs> {
    let count = executor.graph.outputs().len();
    let regions = std::slice::from_mut(executor);
    let lanes = RegionWorkspaces::plan(regions);
    let region = lanes.activate(regions, 0)?;
    // SAFETY: test fixtures own all buffers through synchronous completion.
    RegionOutputs::bound(count, |outputs| unsafe {
        region.run(feeds, &[], loans, bindings, regional, buffers, outputs)
    })
}

fn check_routed_allocations(with_text: bool) {
    const COUNT: usize = 32;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
    let mut ids = vec![y; COUNT];
    let strings = if with_text {
        let text = graph.create_named_value("text", DataType::String, static_shape([1]));
        graph.add_input(text);
        ids[7] = text;
        &[7_usize][..]
    } else {
        &[]
    };
    graph.set_outputs(ids);
    let word = Tensor::from_strings(vec![1], vec!["a".into()]).unwrap();
    let mut regions = [build_main_exec(graph)];
    let lanes = RegionWorkspaces::plan(&regions);
    let mut ports = [regions[0]
        .allocate_device_output_binding("y".into(), DataType::Float32, vec![2], vec![2])
        .unwrap()];
    for value in [1., 2., 3.] {
        let input = Tensor::from_f32(&[2], &[value, -value]).unwrap();
        let feeds = [
            ("x", RegionFeed::Tensor(&input)),
            ("text", RegionFeed::Tensor(&word)),
        ];
        let feeds = &feeds[..1 + strings.len()];
        let mut run = |publish| {
            let region = lanes.activate(&mut regions, 0).unwrap();
            // SAFETY: no interior buffer is borrowed.
            let submit = |outputs: RegionOutputs<'_>| unsafe {
                region.run(feeds, &[], &[], &mut ports, &mut [], &mut [], outputs)
            };
            if publish {
                let outputs = RegionOutputs::bound(COUNT, submit).unwrap();
                assert_eq!(outputs.len(), COUNT);
                for (index, output) in outputs.iter().enumerate() {
                    assert_eq!(output.is_some(), strings.contains(&index));
                }
            } else {
                let outputs = RegionOutputs::routed(COUNT, strings, submit).unwrap();
                assert_eq!(outputs.len(), strings.len());
                assert!(!outputs.spilled());
            }
        };
        run(false);
        let ((), listed) = count_host_allocations(|| run(true));
        let ((), bound) = count_host_allocations(|| run(false));
        assert_eq!(
            listed,
            bound + 1,
            "only the caller-visible list should allocate"
        );
        assert_eq!(
            ports[0].read_bytes().unwrap(),
            Tensor::from_f32(&[2], &[-value, value]).unwrap().as_bytes()
        );
    }
}

#[test]
fn phase_probe_does_not_run_the_activation_planner() {
    // Both gates are process-wide. Start a fresh test process for each pair.
    const CHILD: &str = "NXRT_TEST_PHASE_PROBE_CHILD";
    if let Ok(expected) = std::env::var(CHILD) {
        assert_eq!(phase_profile::enabled(), expected.starts_with('1'));
        assert_eq!(
            phase_profile::activation_plan_enabled(),
            expected.ends_with('1')
        );
        return;
    }
    for (profile, plan, expected) in [
        ("1", "0", "00"),
        ("phases", "0", "10"),
        ("ops", "1", "01"),
        ("1,phases", "1", "11"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "selected::tests::phase_probe_does_not_run_the_activation_planner",
            ])
            .env(CHILD, expected)
            .env("NXRT_PROFILE", profile)
            .env("NXRT_ACTIVATION_MEMORY_PLAN", plan)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{profile}/{plan}: {stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

struct WeightDeliveryKernel {
    deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
    workspace_bytes: u64,
    workspace_bytes_per_row: u64,
}

impl WeightDeliveryKernel {
    fn copy_bytes(bytes: &[u8], output: &mut TensorMut<'_>) -> nxrt_ep_api::Result<()> {
        if bytes.len() != output.byte_size() {
            return Err(EpError::KernelFailed(
                "test output byte count mismatch".into(),
            ));
        }
        // SAFETY: the executor bounds-checked and exclusively borrowed the
        // output allocation, which is exactly `output.byte_size()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), output.data.0.cast::<u8>(), bytes.len());
        }
        Ok(())
    }
}

impl Kernel for WeightDeliveryKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        let rows = inputs
            .first()
            .and_then(|input| input.shape.first())
            .copied()
            .unwrap_or(1) as u64;
        let bytes = if self.workspace_bytes_per_row == 0 {
            self.workspace_bytes
        } else {
            self.workspace_bytes_per_row
                .checked_mul(rows)
                .ok_or_else(|| EpError::KernelFailed("test workspace overflow".into()))?
        };
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(bytes),
                alignment: if rows >= 4 { 512 } else { 256 },
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.deliveries.lock().unwrap().push("resident");
        let bytes = unsafe {
            std::slice::from_raw_parts(inputs[0].data_ptr::<u8>(), inputs[0].byte_size())
        };
        Self::copy_bytes(bytes, &mut outputs[0])
    }

    fn execute_with_inputs(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        match &inputs[0] {
            KernelInput::Tensor(view) => self.execute(std::slice::from_ref(view), outputs),
            KernelInput::Weight(handle) => {
                self.deliveries.lock().unwrap().push("lazy");
                let NegotiatedWeight::Lazy(lazy) =
                    handle.negotiate(&ExecutionProviderCapabilities::nxrt_weight_paging())?
                else {
                    return Err(EpError::KernelFailed(
                        "nxrt test EP expected a lazy WeightHandle".into(),
                    ));
                };
                let resident = lazy.materialize()?;
                let rows = resident.shape.first().copied().unwrap_or(1) as u64;
                let required = if self.workspace_bytes_per_row == 0 {
                    self.workspace_bytes
                } else {
                    rows.checked_mul(self.workspace_bytes_per_row).unwrap()
                } as usize;
                if required != 0 {
                    let workspace = workspace.ok_or_else(|| {
                        EpError::KernelFailed(
                            "lazy test kernel requires its prepared workspace".into(),
                        )
                    })?;
                    if workspace.bytes() < required || resident.bytes().len() > required {
                        return Err(EpError::KernelFailed(format!(
                            "lazy test kernel needs {required} workspace bytes, received {}",
                            workspace.bytes()
                        )));
                    }
                    // SAFETY: the enclosing executor exclusively lends this Host
                    // workspace; both the source and output extents are checked.
                    let scratch = unsafe {
                        std::slice::from_raw_parts_mut(workspace.ptr().0.cast::<u8>(), required)
                    };
                    scratch[..resident.bytes().len()].copy_from_slice(resident.bytes());
                    return Self::copy_bytes(&scratch[..resident.bytes().len()], &mut outputs[0]);
                }
                assert!(workspace.is_none());
                Self::copy_bytes(resident.bytes(), &mut outputs[0])
            }
        }
    }
}

struct WorkspaceOnlyKernel {
    bytes: u64,
}

impl Kernel for WorkspaceOnlyKernel {
    fn workspace_requirement(
        &self,
        _inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(self.bytes),
                alignment: 256,
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
        ))
    }

    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "test workspace-only kernel requires prepared workspace".into(),
        ))
    }

    fn execute_in_context(
        &self,
        _inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let workspace =
            workspace.ok_or_else(|| EpError::KernelFailed("missing test workspace".into()))?;
        if workspace.bytes() < self.bytes as usize {
            return Err(EpError::KernelFailed(
                "test workspace was undersized".into(),
            ));
        }
        unsafe {
            std::ptr::write_bytes(outputs[0].data.0.cast::<u8>(), 0, outputs[0].byte_size());
        }
        Ok(())
    }
}

fn test_selected_node_contracts(
    graph: &Graph,
    provider: &dyn ExecutionProvider,
) -> HashMap<NodeId, super::build::SelectedNodeContract> {
    super::build::resolve_selected_node_contracts(graph, provider, None).unwrap()
}

type NativeDeliveryQuery = (String, String, u64, usize);

#[derive(Clone, Copy)]
struct GraphMappingWitness {
    region: nxrt_ep_api::ExternalMmapRegion,
    pointer: usize,
}

/// The graph adapter must receive the same live host view as the leaf kernel.
/// Actual numerical work and workspace planning remain with the real CPU kernel.
struct MappedGraphKernel {
    inner: Box<dyn Kernel>,
    source: GraphMappingWitness,
    observations: Arc<std::sync::Mutex<Vec<&'static str>>>,
}
impl Kernel for MappedGraphKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        self.inner.workspace_requirement(inputs, outputs)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        self.inner.workspace_requirement_for_execution(
            inputs,
            outputs,
            metadata,
            output_metadata,
            cached,
        )
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.check_mapping(inputs);
        self.inner.execute(inputs, outputs)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        self.check_mapping(inputs);
        self.inner.execute_in_context(inputs, outputs, context)
    }
}
impl MappedGraphKernel {
    fn check_mapping(&self, inputs: &[TensorView]) {
        assert_eq!(inputs.len(), 2);
        assert_eq!(
            inputs[1].backing,
            nxrt_ep_api::TensorBacking::ExternalMmap(self.source.region)
        );
        assert_eq!(inputs[1].data_ptr::<u8>() as usize, self.source.pointer);
        assert_eq!(inputs[1].byte_size(), self.source.region.len);
        self.observations
            .lock()
            .unwrap()
            .push("graph.mapped.execute");
    }
}

struct WeightDeliveryEp {
    probe_kernels: bool,
    cpu: CpuExecutionProvider,
    lazy: bool,
    // Some runs real CPU kernels; bool controls only cold metadata observation.
    native_metadata_observer: Option<bool>,
    graph_mapping: Option<GraphMappingWitness>,
    native_delivery_queries: Arc<std::sync::Mutex<Vec<NativeDeliveryQuery>>>,
    optional_input_contract: bool,
    host_mapping_slots: Vec<(NodeId, usize)>,
    deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
    device: nxrt_ir::DeviceId,
    allocations: Arc<AtomicUsize>,
    host_uploads: Arc<AtomicUsize>,
    workspace_bytes: u64,
    workspace_bytes_per_row: u64,
    support_index_share_workspace: bool,
    fail_next_allocation: Arc<AtomicBool>,
    fail_allocation_size: Arc<AtomicUsize>,
    /// Count of `acquire_routed_residency` calls, for the dispatch-site
    /// integration tests below (issue #82 slice 5): proves the executor
    /// gates guard acquisition on QMoE-family boundary nodes only.
    routed_residency_calls: Arc<AtomicUsize>,
}

impl WeightDeliveryEp {
    fn with_candidate_recovery(mut self) -> Self {
        self.probe_kernels = true;
        self
    }

    fn new(lazy: bool, deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>) -> Self {
        Self::with_device(
            lazy,
            deliveries,
            nxrt_ir::DeviceId::cpu(),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
    }

    fn non_host(
        lazy: bool,
        deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
        allocations: Arc<AtomicUsize>,
        host_uploads: Arc<AtomicUsize>,
    ) -> Self {
        Self::with_device(
            lazy,
            deliveries,
            nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Custom(7), 0),
            allocations,
            host_uploads,
        )
    }

    fn with_device(
        lazy: bool,
        deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
        device: nxrt_ir::DeviceId,
        allocations: Arc<AtomicUsize>,
        host_uploads: Arc<AtomicUsize>,
    ) -> Self {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        Self {
            cpu,
            lazy,
            probe_kernels: false,
            native_metadata_observer: None,
            graph_mapping: None,
            native_delivery_queries: Arc::new(std::sync::Mutex::new(Vec::new())),
            optional_input_contract: false,
            host_mapping_slots: Vec::new(),
            deliveries,
            device,
            allocations,
            host_uploads,
            workspace_bytes: 0,
            workspace_bytes_per_row: 0,
            support_index_share_workspace: false,
            fail_next_allocation: Arc::new(AtomicBool::new(false)),
            fail_allocation_size: Arc::new(AtomicUsize::new(0)),
            routed_residency_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn copy_bytes(&self, src: *const u8, dst: *mut u8, size: usize) -> nxrt_ep_api::Result<()> {
        if size != 0 {
            // The test EP tags host allocations as a non-host custom device
            // so executor placement is realistic while bytes stay inspectable.
            unsafe { std::ptr::copy_nonoverlapping(src, dst, size) };
        }
        Ok(())
    }
}

impl ExecutionProvider for WeightDeliveryEp {
    fn requires_candidate_kernel_probe(&self) -> bool {
        self.probe_kernels
    }

    fn allows_implicit_cpu_retry(&self) -> bool {
        self.probe_kernels
    }

    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        if let Some(enabled) = self.native_metadata_observer {
            return if enabled {
                self.cpu.expert_bank_metadata(graph, node)
            } else {
                Ok(Vec::new())
            };
        }
        if nxrt_ep_api::LazyWeightBoundary::QMoe.matches(node.domain(), &node.op_type) {
            Ok(nxrt_ep_api::expert_banks::qmoe_metadata(graph, node))
        } else {
            Ok(Vec::new())
        }
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        if self.graph_mapping.is_some() {
            return nxrt_ep_api::NodeWeightDelivery::Independent(vec![(
                1,
                nxrt_ep_api::LazyWeightDelivery::BorrowHostMapping {
                    boundary: LazyWeightBoundary::MatMul,
                },
            )]);
        }
        if self.native_metadata_observer.is_some() {
            let declaration = self.cpu.weight_delivery(node, opset);
            // Observation remains per-slot for existing assertions; only one
            // actual selected-factory query is performed for this node.
            for slot in 0..node.inputs().len() {
                self.native_delivery_queries.lock().unwrap().push((
                    node.name.clone(),
                    node.op_type.clone(),
                    opset,
                    slot,
                ));
            }
            return declaration;
        }
        // A transport-only mock has one independent weight operand. It does
        // not advertise an incomplete expert bank as an atomic MoE operation.
        if node.domain() == "test.weight_delivery" && node.op_type == "CopyWeight" {
            return nxrt_ep_api::NodeWeightDelivery::Independent(vec![(
                0,
                nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                    boundary: LazyWeightBoundary::MatMulNBits,
                    prefetch: true,
                },
            )]);
        }
        let Some(boundary) = LazyWeightBoundary::for_op(node.domain(), &node.op_type) else {
            return nxrt_ep_api::NodeWeightDelivery::Resident;
        };
        if matches!(
            boundary,
            LazyWeightBoundary::QMoe | LazyWeightBoundary::BlockQuantizedMoe
        ) {
            return nxrt_ep_api::NodeWeightDelivery::Atomic(nxrt_ep_api::AtomicWeightBank::new(
                (2..node.inputs().len()).collect(),
                nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                    boundary,
                    prefetch: boundary == LazyWeightBoundary::BlockQuantizedMoe,
                },
            ));
        }
        nxrt_ep_api::NodeWeightDelivery::Independent(
            (0..node.inputs().len())
                .map(|slot| {
                    (
                        slot,
                        if self.host_mapping_slots.contains(&(node.id(), slot)) {
                            nxrt_ep_api::LazyWeightDelivery::BorrowHostMapping { boundary }
                        } else {
                            nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                                boundary,
                                prefetch: true,
                            }
                        },
                    )
                })
                .collect(),
        )
    }

    fn name(&self) -> &str {
        if self.lazy {
            "nxrt_test_ep"
        } else {
            "stock_test_ep"
        }
    }

    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.device.device_type
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.device
    }

    fn capabilities(&self) -> ExecutionProviderCapabilities {
        if self.lazy {
            ExecutionProviderCapabilities::nxrt_weight_paging()
        } else {
            ExecutionProviderCapabilities::stock()
        }
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        _shapes: &[Shape],
        input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        if self.native_metadata_observer.is_some() {
            return self
                .cpu
                .supports_op(op, opset, _shapes, input_dtypes, _layouts);
        }
        if self.optional_input_contract && op.op_type == "OptionalContract" {
            let expected: Vec<_> = op
                .inputs()
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    if input.is_none() {
                        DataType::Undefined
                    } else if index == 0 {
                        DataType::Float32
                    } else {
                        assert_eq!(index, 2);
                        DataType::Bool
                    }
                })
                .collect();
            if input_dtypes == expected && _shapes.len() == op.inputs().len() {
                self.deliveries.lock().unwrap().push("optional.claim");
                return KernelMatch::Supported {
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                    cost: Cost::ZERO,
                    required_input_layouts: None,
                    output_layouts: vec![TensorLayout::contiguous()],
                };
            }
            return KernelMatch::unsupported(format!(
                "OptionalContract requires {expected:?} positional dtypes and matching shapes, got {input_dtypes:?} and {_shapes:?}"
            ));
        }
        if self.support_index_share_workspace
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && op.op_type == "IndexShare"
        {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if (op.domain() == "test.weight_delivery" && op.op_type == "CopyWeight")
            || LazyWeightBoundary::BlockQuantizedMoe.matches(op.domain(), &op.op_type)
            || LazyWeightBoundary::MatMulNBits.matches(op.domain(), &op.op_type)
            || LazyWeightBoundary::QMoe.matches(op.domain(), &op.op_type)
            || (op.is_default_domain() && op.op_type == "Identity")
        {
            KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            }
        } else {
            KernelMatch::unsupported(format!(
                "no handler for {}::{} at opset {opset} — test EP intentionally declines this op",
                canonical_domain(op),
                op.op_type
            ))
        }
    }

    fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        if self.graph_mapping.is_none() {
            return Ok(Vec::new());
        }
        assert_eq!(graph.num_nodes(), 1);
        self.deliveries.lock().unwrap().push("graph.mapped.claim");
        Ok(graph.nodes().iter().map(|(id, _)| id).collect())
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        let source = self
            .graph_mapping
            .expect("only the mapped graph witness claims nodes");
        assert_eq!(request.node.op_type, "MatMul");
        assert_eq!(request.inputs, request.node.inputs());
        assert!(matches!(
            request.scope,
            nxrt_ep_api::GraphKernelScope::Executor { .. }
        ));
        self.deliveries.lock().unwrap().push("graph.mapped.compile");
        Ok(Box::new(MappedGraphKernel {
            inner: self.cpu.get_kernel(request.node, shapes, opset)?,
            source,
            observations: self.deliveries.clone(),
        }))
    }

    fn page_lazy_weight(
        &self,
        _: u64,
        _: &nxrt_ep_api::LazyWeight,
        _: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> nxrt_ep_api::Result<Option<nxrt_ep_api::PagedWeight>> {
        if self.graph_mapping.is_some() {
            self.deliveries
                .lock()
                .unwrap()
                .push("graph.mapped.forbidden_page");
            return Err(EpError::KernelFailed("host-mapped graph provider rejects paging: preserve its selected BorrowHostMapping declaration and original mmap source".into()));
        }
        Ok(None)
    }

    fn get_kernel(
        &self,
        op: &Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if self.graph_mapping.is_some() {
            return Err(EpError::KernelFailed("mapped graph witness forbids ordinary-kernel fallback; dispatch its accepted graph claim".into()));
        }
        if self.native_metadata_observer.is_some() {
            return self.cpu.get_kernel(op, _shapes, _opset);
        }
        if self.optional_input_contract && op.op_type == "OptionalContract" {
            assert_eq!(
                _shapes.len(),
                op.inputs().len(),
                "compilation must preserve every optional slot"
            );
            assert_eq!(_shapes[0], [1]);
            assert!(_shapes[1..].iter().all(Vec::is_empty));
            self.deliveries.lock().unwrap().push("optional.compile");
            return Ok(Box::new(OptionalSlotContractKernel {
                arity: op.inputs().len(),
                deliveries: Arc::clone(&self.deliveries),
            }));
        }
        if self.support_index_share_workspace
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && op.op_type == "IndexShare"
        {
            return Ok(Box::new(WorkspaceOnlyKernel {
                bytes: self.workspace_bytes,
            }));
        }
        Ok(Box::new(WeightDeliveryKernel {
            deliveries: Arc::clone(&self.deliveries),
            workspace_bytes: self.workspace_bytes,
            workspace_bytes_per_row: self.workspace_bytes_per_row,
        }))
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        if self.fail_next_allocation.swap(false, Ordering::Relaxed) {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        if self
            .fail_allocation_size
            .compare_exchange(size, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        self.allocations.fetch_add(1, Ordering::Relaxed);
        if self.device.is_host_accessible() {
            return self.cpu.allocate(size, alignment);
        }
        let layout = std::alloc::Layout::from_size_align(size.max(1), alignment)
            .map_err(|_| EpError::AlignmentError)?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.cast(), self.device, size, alignment) })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if self.device.is_host_accessible() {
            return self.cpu.deallocate(buffer);
        }
        let size = buffer.len();
        let alignment = buffer.alignment();
        let ptr = buffer.into_raw().cast::<u8>();
        let layout = std::alloc::Layout::from_size_align(size.max(1), alignment)
            .expect("test EP allocated this layout");
        unsafe { std::alloc::dealloc(ptr, layout) };
        Ok(())
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed("test EP copy out of bounds".into()));
        }
        self.copy_bytes(src.as_ptr().cast(), dst.as_mut_ptr().cast(), size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(
                "test EP host upload out of bounds".into(),
            ));
        }
        self.host_uploads.fetch_add(1, Ordering::Relaxed);
        self.copy_bytes(src.as_ptr(), dst.as_mut_ptr().cast(), src.len())
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(
                "test EP host download out of bounds".into(),
            ));
        }
        self.copy_bytes(src.as_ptr().cast(), dst.as_mut_ptr(), dst.len())
    }

    fn prefetch_lazy_weight(
        &self,
        _key: u64,
        _weight: &nxrt_ep_api::LazyWeight,
        _source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> nxrt_ep_api::Result<bool> {
        self.deliveries.lock().unwrap().push("prefetch");
        Ok(true)
    }

    fn acquire_routed_residency(
        &self,
        _key: u64,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> nxrt_ep_api::Result<Option<Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>>> {
        self.routed_residency_calls.fetch_add(1, Ordering::Relaxed);
        if self.native_metadata_observer.is_some() {
            return Err(EpError::KernelFailed(
                "metadata-only CPU execution must not request residency".into(),
            ));
        }
        let proof = nxrt_ep_api::prove_routed_residency(requirement, catalog);
        struct TestGuardHandle(nxrt_ep_api::RoutedResidencyProof);
        impl nxrt_ep_api::RoutedResidencyGuardHandle for TestGuardHandle {
            fn proof(&self) -> &nxrt_ep_api::RoutedResidencyProof {
                &self.0
            }
        }
        Ok(Some(Box::new(TestGuardHandle(proof))))
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        if self.native_metadata_observer.is_some() {
            self.deliveries.lock().unwrap().push("allocate_workspace");
            return self.cpu.allocate_workspace(capacity, alignment, role);
        }
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        let bytes = size as u64;
        assert_eq!(role, MemoryRole::Workspace { step_scoped: false });
        self.deliveries.lock().unwrap().push("allocate_workspace");
        // Static-bytes fixtures allocate exactly `workspace_bytes`. The per-row
        // fixture (`workspace_bytes_per_row != 0`, e.g.
        // `inference_session_fallback_workspace_grows_retries_and_reuses`)
        // allocates `rows * per_row`, so the workspace allocation legitimately
        // scales with the input row count — 2048 for 2 rows, 4096 for 4. This
        // method has no row count to recompute the exact figure, so it asserts
        // the non-vacuous invariant that the allocation is a positive multiple
        // of the per-row size (the exact bytes are separately pinned at each
        // call site). A zero or mis-sized allocation still fails here.
        if self.workspace_bytes_per_row == 0 {
            assert_eq!(bytes, self.workspace_bytes);
        } else {
            assert!(
                bytes != 0 && bytes.is_multiple_of(self.workspace_bytes_per_row),
                "per-row workspace allocation {bytes} must be a positive multiple of {}",
                self.workspace_bytes_per_row
            );
        }
        self.allocate(size, alignment)
            .map(nxrt_ep_api::WorkspaceAllocation::new)
    }
    fn deallocate_workspace(
        &self,
        workspace: nxrt_ep_api::WorkspaceAllocation,
    ) -> nxrt_ep_api::Result<()> {
        if self.native_metadata_observer.is_some() {
            self.cpu.deallocate_workspace(workspace)
        } else {
            self.deallocate(workspace.into_buffer())
        }
    }
}

fn weight_delivery_fixture() -> (Graph, Arc<WeightStore>, std::path::PathBuf) {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap().join("target"))
        .join("weight-handle-tests");
    std::fs::create_dir_all(&root).unwrap();
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = root.join(format!(
        "independent-weight-copy-{}-{id}.bin",
        std::process::id()
    ));
    std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("test.weight_delivery", 1);
    let weight = graph.create_named_value("weight", DataType::Uint8, static_shape([4]));
    graph.set_initializer(
        weight,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        },
    );
    let output = graph.create_named_value("output", DataType::Uint8, static_shape([4]));
    let mut node = Node::new(NodeId(0), "CopyWeight", vec![Some(weight)], vec![output]);
    node.set_domain("test.weight_delivery");
    graph.insert_node(node);
    graph.add_output(output);

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    (graph, Arc::new(store), path)
}

mod stateless;

include!("qmoe_and_lazy_weights.rs");
include!("decode_memo_and_capture.rs");
include!("workspace_and_storage.rs");

mod attention;
mod buffers;
mod capacity;
mod capture_shapes;
mod decode_chain;
mod growth;
mod in_place;
mod masking;
mod reset;
mod symbols;
mod transactions;
mod weight_delivery;

mod capture_fixtures;
use capture_fixtures::*;

mod capacity_fixtures;
use capacity_fixtures::*;
