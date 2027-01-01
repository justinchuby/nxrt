//! The [`CpuExecutionProvider`]: a host execution provider backed by pure-Rust
//! reference kernels.
//!
//! # Memory & safety invariants (ep-api safety review)
//!
//! This EP is the allocator/deallocator for every buffer it hands out. It
//! upholds the five must-hold invariants from the ep-api safety review:
//!
//! 1. **View bounds** — kernels only read/write within the extent a
//!    [`TensorView`](nxrt_ep_api::TensorView)'s shape/strides/offset
//!    describe; the caller that owns the backing buffer verifies storage bounds
//!    via [`nxrt_ep_api::tensor::view_in_bounds`] before dispatch (a `TensorView`
//!    cannot see its allocation size).
//! 2. **Single-free** — every [`allocate`](CpuExecutionProvider::allocate)
//!    pairs with exactly one [`deallocate`](CpuExecutionProvider::deallocate);
//!    `DeviceBuffer` has no `Drop`, so a dropped handle leaks but never
//!    double-frees.
//! 3. **No cross-EP free** — `deallocate`/`copy` assert the buffer's device
//!    matches this EP's device.
//! 4. **`copy` size** — `copy`/`copy_async` reject `size` larger than either
//!    endpoint.
//! 5. **Thread-affine allocators** — N/A: host `malloc` addresses are portable,
//!    so `DeviceBuffer` is soundly `Send`/`Sync` (documented in ep-api).

use nxrt_ep_api::{
    Cost, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch,
    OpRegistry, Result, deny, structural_input_bytes,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};

use crate::CpuMemoryResources;
use crate::kernels::build_cpu_registry_with_resources;
use crate::optimizer::{
    cpu_compute_optimization_passes, cpu_routed_preparation_passes, cpu_sparse_preparation_passes,
};

mod compiled_regions;

/// CPU execution provider. Always available; the fallback EP for any op.
///
/// Holds the CPU op → kernel-factory registry, built once at construction. The
/// registry is also exposed to the session (Track D) so placement and kernel
/// instantiation share one source of truth.
pub struct CpuExecutionProvider {
    #[cfg(feature = "fusion-ablation")]
    pub(crate) ablation: nxrt_optimizer::ablation::Ablation,
    standalone: bool,
    device: DeviceId,
    initialized: bool,
    context: std::sync::Arc<CpuExecutionContext>,
    graph_compiler: Option<std::sync::Arc<dyn nxrt_ep_api::GraphKernelCompiler>>,
    compile_host_regions: bool,
    skip_optional_passes: bool,
    expert_target: Option<std::sync::Arc<ExpertBodyTarget>>,
}

struct ExpertBodyTarget {
    provider: std::sync::Arc<dyn ExecutionProvider>,
    eligible_experts: ExpertEligibility,
    placement: nxrt_ep_api::ExpertPlacementPolicy,
}

#[derive(Debug)]
enum ExpertEligibility {
    All,
    Ids(Vec<usize>),
}
impl ExpertEligibility {
    fn last(&self) -> Option<&usize> {
        match self {
            Self::All => None,
            Self::Ids(ids) => ids.last(),
        }
    }
    fn resolve(&self, count: usize) -> Vec<usize> {
        match self {
            Self::All => (0..count).collect(),
            Self::Ids(ids) => ids.clone(),
        }
    }
}

/// One immutable resource family shared by the facade and every native leaf.
/// In particular the lazy local workspace belongs here, not to each fork.
struct CpuExecutionContext {
    backend: crate::CpuBackend,
    registry: OpRegistry,
    resources: CpuMemoryResources,
    local_workspace: std::sync::OnceLock<
        std::result::Result<
            nxrt_memory_governor::HostWorkspacePool,
            std::sync::Arc<nxrt_memory_governor::HostPoolError>,
        >,
    >,
    /// Where this EP's buffers come from.
    ///
    /// The same `DeviceAllocator` contract the ONNX Runtime side uses, so an
    /// allocator a caller writes serves both backends instead of having to be
    /// written twice. Defaults to `HostAllocator`, which is the `std::alloc`
    /// code this EP used to inline.
    memory: std::sync::Arc<dyn nxrt_memory_api::DeviceAllocator>,
}

impl std::fmt::Debug for CpuExecutionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuExecutionProvider")
            .field("device", &self.device)
            .field("backend", &self.context.backend)
            .field("initialized", &self.initialized)
            .field("registered_ops", &self.context.registry.len())
            .finish()
    }
}

/// The allocator every CPU EP uses unless a caller installs another.
///
/// # Why this is not `HostAllocator`
///
/// Graph outputs are handed to the caller by *moving* the produced buffer out of
/// the executor, which is zero-copy but forfeits that value's cross-run buffer
/// reuse: the next run allocates the output afresh. For an output large enough
/// that glibc serves it with `mmap` — every attention activation and every
/// present-KV tensor in a real model — that means a fresh, demand-zeroed mapping
/// per run, so each page traps and is zeroed by the kernel before the first
/// store to it can retire. Measured on a Whisper cross-attention graph with a
/// 180 MB output, this was exactly one `mmap`/`munmap` pair and 511 minor faults
/// **per run**, against an ONNX Runtime arm that pays neither because its CPU
/// allocator reuses memory it already owns.
///
/// [`LargeAllocCache`] recycles exactly that band and delegates everything
/// smaller to `HostAllocator` untouched, so the small-allocation path this
/// project already measured as best-served-by-the-system-allocator is unchanged.
///
/// Set `NXRT_HOST_ALLOC_CACHE_BYTES=0` to get the old behaviour back.
///
/// # Why one cache per EP rather than one per process
///
/// The executor allocates a moved-out output through its own EP and hands that
/// same EP to the resulting tensor, so the matching free comes back to the EP
/// that made the allocation. Scoping the cache to the EP therefore loses no
/// reuse, and it bounds retention by the session's life instead of the
/// process's.
fn default_cpu_memory() -> std::sync::Arc<dyn nxrt_memory_api::DeviceAllocator> {
    std::sync::Arc::new(nxrt_memory_governor::LargeAllocCache::default())
}

impl CpuExecutionProvider {
    #[cfg(feature = "fusion-ablation")]
    pub fn with_ablation(mut self, policy: nxrt_optimizer::ablation::Ablation) -> Self {
        self.ablation = policy.with_registry(crate::fusion::Rules::RULES);
        self
    }

    /// The explicit expert target determines which boundaries must survive an
    /// enclosing device claim. Ordinary CPU/plugin placement retains its prior
    /// optimization order and does not preempt standard grouped device kernels.
    fn expert_boundary_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let cached_experts = self.expert_target.as_ref().is_some_and(|target| {
            matches!(
                target.placement,
                nxrt_ep_api::ExpertPlacementPolicy::Cached(_)
            )
        });
        let mut passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> = Vec::new();
        if cached_experts {
            passes.push(Box::new(
                nxrt_optimizer::routed_moe::softmax_first_expand::Expand,
            ));
        }
        passes.extend(cpu_routed_preparation_passes());
        if self.context.registry.supports(
            nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ) {
            // Source arithmetic must be recognized before CPU SiLU/identity
            // rewrites; this remains immediately after grouped normalization.
            let fusion = nxrt_optimizer::routed_moe::softmax_first::Fusion::new(
                crate::kernels::routed_moe::softmax_first::admits,
            );
            // Independent projection placement already owns bounded encoded
            // caches. Keep source routing and the complete activation barrier
            // when both projection programs can use that configured driver.
            let fusion = if cached_experts {
                fusion.preserve_placeable_projections()
            } else {
                fusion
            };
            // Routed source arithmetic must see all earlier grouped boundary
            // normalizations, regardless of how many preparatory passes exist.
            passes.push(Box::new(fusion));
        }
        passes
    }

    fn direct_revision_error(&self, op: &Node, opset: u64) -> Option<String> {
        let target = nxrt_ir::TARGET_ONNX_OPSET;
        if !self.standalone || !op.is_default_domain() {
            return None;
        }
        let local = op.local_opset();
        if opset == target && local.is_none_or(|v| v == target) {
            return None;
        }
        Some(format!(
            "Native CPU direct dispatch of ai.onnx::{} requires opset {target}, got {opset} (local revision {local:?}). Load the model through graph preparation to convert earlier revisions",
            op.op_type
        ))
    }

    /// Construct a CPU EP bound to `CPU:0` with all Phase-1 kernels registered.
    pub fn new() -> Result<Self> {
        Self::with_resources(CpuMemoryResources::default())
    }

    /// CPU baseline for differential tests. Keep required version conversion
    /// and kernel preparation, without optional portable rewrites.
    pub fn without_optional_passes(mut self) -> Self {
        self.skip_optional_passes = true;
        self
    }

    /// Create an initialized CPU baseline with default memory resources.
    /// Provider kernel selection still applies, including required lowering.
    pub fn unfused() -> Result<std::sync::Arc<Self>> {
        Ok(std::sync::Arc::new(
            Self::initialized_with_resources(Default::default())?.without_optional_passes(),
        ))
    }

    /// Construct all CPU factories with the same immutable session resources.
    pub fn with_resources(resources: CpuMemoryResources) -> Result<Self> {
        Ok(Self::with_resources_and_backend(
            resources,
            crate::CpuBackend::from_env()?,
        ))
    }

    /// Construct an explicitly configured CPU EP without reading process settings.
    pub fn with_resources_and_backend(
        resources: CpuMemoryResources,
        backend: crate::CpuBackend,
    ) -> Self {
        Self::shared_kernels(resources, true, backend)
    }

    /// CPU provider for ORT: retain legacy Celu and omit standalone-only kernels and passes.
    pub fn for_ort_plugin() -> Result<Self> {
        Ok(Self::for_ort_plugin_with_backend(
            crate::CpuBackend::from_env()?,
        ))
    }

    /// Construct an ORT CPU EP with an already resolved immutable backend.
    pub fn for_ort_plugin_with_backend(backend: crate::CpuBackend) -> Self {
        Self::shared_kernels(CpuMemoryResources::default(), false, backend)
    }

    /// The immutable backend used by this provider and its native forks.
    pub fn backend(&self) -> crate::CpuBackend {
        self.context.backend
    }

    fn shared_kernels(
        resources: CpuMemoryResources,
        standalone: bool,
        backend: crate::CpuBackend,
    ) -> Self {
        Self {
            standalone,
            device: DeviceId::cpu(),
            initialized: false,
            context: std::sync::Arc::new(CpuExecutionContext {
                registry: build_cpu_registry_with_resources(resources.clone(), standalone, backend),
                backend,
                resources,
                local_workspace: std::sync::OnceLock::new(),
                memory: default_cpu_memory(),
            }),
            graph_compiler: None,
            compile_host_regions: false,
            #[cfg(feature = "fusion-ablation")]
            ablation: Default::default(),
            skip_optional_passes: false,
            expert_target: None,
        }
    }

    /// Take ordinary tensor buffers from `memory` instead of the system allocator.
    /// Workspace backing is explicitly supplied by CpuMemoryResources; its pool
    /// owns the managed charge and must not stack on this allocator's idle cache.
    ///
    /// The same `DeviceAllocator` a caller installs on the ONNX Runtime side.
    /// That is the point of the contract living in a crate both backends
    /// depend on: an allocator is written once, not once per backend.
    pub fn with_memory(
        mut self,
        memory: std::sync::Arc<dyn nxrt_memory_api::DeviceAllocator>,
    ) -> Result<Self> {
        self.context_mut()?.memory = memory;
        Ok(self)
    }

    fn raw_host_allocator(&self) -> &std::sync::Arc<dyn nxrt_memory_api::DeviceAllocator> {
        &self.context.memory
    }

    fn context_mut(&mut self) -> Result<&mut CpuExecutionContext> {
        std::sync::Arc::get_mut(&mut self.context).ok_or_else(|| EpError::KernelFailed(
            "CPU execution context is already shared with a native graph; configure its allocator before publishing or forking the provider, rather than splitting its workspace and memory authorities".into()
        ))
    }

    /// Install the host runtime's graph compiler. Native leaf forks omit this
    /// hook so compiling a control-flow graph cannot recursively compile itself.
    pub fn with_graph_compiler(
        mut self,
        compiler: std::sync::Arc<dyn nxrt_ep_api::GraphKernelCompiler>,
    ) -> Self {
        self.graph_compiler = Some(compiler);
        self
    }

    /// Opt in to compile-only CPU region placement. The host must select a
    /// source region before execution; the private leaf fork still owns the
    /// unchanged CPU registry, workers, and allocation context.
    pub fn with_host_region_compiler(
        mut self,
        compiler: std::sync::Arc<dyn nxrt_ep_api::GraphKernelCompiler>,
    ) -> Self {
        self.graph_compiler = Some(compiler);
        self.compile_host_regions = true;
        self
    }

    /// Prove that two initialized CPU facades allocate through the exact
    /// same context. A matching CPU device ID alone is not sufficient.
    pub fn shares_host_allocation_context(&self, other: &Self) -> bool {
        self.initialized
            && other.initialized
            && self.device == other.device
            && std::sync::Arc::ptr_eq(&self.context, &other.context)
    }

    /// Explicit expert eligibility and placement policy for factories that
    /// export complete programs. StaticEligible preserves fixed placement;
    /// EstimatedCosts selects once per complete routed group. All other
    /// factories retain their ordinary CPU execution.
    /// The target must compile caller-provided Host tensor boundaries. Native
    /// leaf forks retain this policy without retaining the control-flow hook.
    /// If an exporting factory rejects this source encoding, configuration
    /// fails with its reason instead of silently changing requested placement.
    pub fn fork_with_expert_body_provider(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        mut eligible_experts: Vec<usize>,
        placement: nxrt_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        if !self.initialized {
            return Err(EpError::KernelFailed("initialize the CPU provider before forking an expert placement context; this fork must share the original initialized memory/workspace authorities".into()));
        }
        eligible_experts.sort_unstable();
        if eligible_experts.is_empty() || eligible_experts.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(EpError::KernelFailed("eligible expert placement requires a nonempty set of distinct global expert IDs; supply each target expert once".into()));
        }
        self.fork_expert_target(
            provider,
            ExpertEligibility::Ids(eligible_experts),
            placement,
        )
    }

    /// Select every expert independently for each exporting operator's actual bank.
    /// Unlike an explicit ID list, this supports different expert counts per node.
    pub fn fork_with_all_expert_body_provider(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        placement: nxrt_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        self.fork_expert_target(provider, ExpertEligibility::All, placement)
    }

    fn fork_expert_target(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        eligible_experts: ExpertEligibility,
        placement: nxrt_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        if !self.initialized {
            return Err(EpError::KernelFailed("initialize the CPU provider before forking expert placement; retain the original memory/workspace authorities".into()));
        }
        Ok(std::sync::Arc::new(Self {
            standalone: self.standalone,
            device: self.device,
            initialized: true,
            context: self.context.clone(),
            graph_compiler: self.graph_compiler.clone(),
            compile_host_regions: self.compile_host_regions,
            #[cfg(feature = "fusion-ablation")]
            ablation: self.ablation.clone(),
            skip_optional_passes: self.skip_optional_passes,
            expert_target: Some(std::sync::Arc::new(ExpertBodyTarget {
                provider,
                eligible_experts,
                placement,
            })),
        }))
    }

    fn expert_builder(
        &self,
        graph: &nxrt_ir::Graph,
        node: &Node,
    ) -> Result<Option<Box<dyn nxrt_ep_api::ExpertProgramBuilder>>> {
        let Some(opset) = graph.effective_opset(node) else {
            return Ok(None);
        };
        let Some(factory) = self.context.registry.lookup_node(node, opset) else {
            return Ok(None);
        };
        let builder = factory.expert_program(graph, node).map_err(|source| {
            EpError::KernelFailed(format!(
                "expert program export for node #{} {}::{}: {source}",
                node.id().0,
                node.domain(),
                node.op_type
            ))
        })?;
        if let (Some(builder), Some(target)) = (&builder, &self.expert_target)
            && target
                .eligible_experts
                .last()
                .is_some_and(|&id| id >= builder.experts())
        {
            return Err(EpError::KernelFailed(format!(
                "node #{} expert placement {:?} is outside 0..{}; select global expert IDs valid for this node",
                node.id().0,
                target.eligible_experts,
                builder.experts()
            )));
        }
        Ok(builder)
    }

    pub fn fork_for_native_execution(&self) -> Result<std::sync::Arc<Self>> {
        if self.compile_host_regions {
            return Err(EpError::KernelFailed(
                "compile-only CPU keeps its leaf context private; query and compile source Host regions instead of requesting a leaf fork".into(),
            ));
        }
        self.compiler_leaf()
    }

    fn compiler_leaf(&self) -> Result<std::sync::Arc<Self>> {
        Ok(std::sync::Arc::new(self.compiler_context()?))
    }

    fn compiler_context(&self) -> Result<Self> {
        if !self.initialized {
            return Err(EpError::KernelFailed("cannot fork an uninitialized CPU execution context; initialize the provider before compiling native graphs".into()));
        }
        Ok(Self {
            standalone: self.standalone,
            device: self.device,
            initialized: true,
            context: std::sync::Arc::clone(&self.context),
            graph_compiler: None,
            compile_host_regions: false,
            #[cfg(feature = "fusion-ablation")]
            ablation: self.ablation.clone(),
            skip_optional_passes: self.skip_optional_passes,
            expert_target: self.expert_target.clone(),
        })
    }

    /// Construct and initialize a CPU EP with explicit session memory resources.
    pub fn initialized_with_resources(resources: CpuMemoryResources) -> Result<Self> {
        let mut ep = Self::with_resources(resources)?;
        ep.initialize(&Default::default())?;
        Ok(ep)
    }

    fn workspace_pool(&self) -> Result<&nxrt_memory_governor::HostWorkspacePool> {
        if let Some(pool) = self.context.resources.workspace_pool() {
            return Ok(pool);
        }
        if self.context.resources.has_governed_weights() {
            return Err(EpError::KernelFailed("CPU workspace has governed weights but no Host workspace resource domain; supply CpuMemoryResources::with_workspace_pool from the same model governor before constructing the provider".into()));
        }
        self.context
            .local_workspace
            .get_or_init(|| {
                nxrt_memory_governor::HostWorkspacePool::ungoverned().map_err(std::sync::Arc::new)
            })
            .as_ref()
            .map_err(|source| EpError::Backend {
                operation: "construct ungoverned CPU execution workspace",
                source: Box::new(source.clone()),
            })
    }

    /// Borrow the registry of a leaf CPU provider, not a compile-only facade.
    pub fn registry(&self) -> Option<&OpRegistry> {
        (!self.compile_host_regions).then_some(&self.context.registry)
    }
}

/// Smallest host copy worth splitting across threads.
///
/// Calibrated **in the session**, not in a micro-benchmark. A loop that copies
/// the same buffer repeatedly measures an L3-resident copy and says the
/// crossover is tens of MiB; the session copies a graph input that the previous
/// run's output and intermediates have already evicted, so the read comes from
/// DRAM and parallelises far earlier. Trusting the micro-benchmark set this
/// threshold 6x too high and left a 3.3x win on the floor.
///
/// Measured with `bench_generic --phase-profile`, `run_scoped.bind_inputs`
/// microseconds per run, 25 runs after 10 warmups, 16-thread decode budget,
/// median of 3 interleaved repetitions on an AMD EPYC 9V74 (16C/32T, 32 MiB L3)
/// shared with other tenants:
///
/// `input` is the total over a graph's inputs; the `kvcat_*` rows take two large
/// past-KV tensors each, so the per-tensor size that actually decides the path
/// is half the figure shown.
///
/// | graph | input | serial | parallel | parallel/serial |
/// |---|--:|--:|--:|--:|
/// | `sm_decode_h32_kv1024` | 0.125 MiB | **4.8 us** | 108.5 | 22.6x worse |
/// | `sm_decode_h32_kv4096` | 0.5 MiB | **15.6** | 134.9 | 8.6x worse |
/// | `sm_decode_h32_kv8192` | 1 MiB | **31.5** | 130.4 | 4.1x worse |
/// | `rope_llama3_s1` | 2 MiB | **62.2** | 231.4 | 3.7x worse |
/// | `tr_bert_b8_s128` | 3 MiB | 372.6 | **120.9** | 3.1x better |
/// | `rope_llama3_s128` | 4 MiB | 353.4 | **255.9** | 1.4x better |
/// | `sm_bert_b8_s128` | 6 MiB | 391.8 | **126.1** | 3.1x better |
/// | `tr_llama3_s512` | 8 MiB | 589.8 | **178.3** | 3.3x better |
/// | `rope_llama3_s512` | 10 MiB | 718.0 | **314.9** | 2.3x better |
/// | `kvcat_llama3_p2047` | 16 MiB | 698.8 | **645.6** | 1.08x better |
/// | `kvcat_llama3_p4095` | 32 MiB | 1714.9 | **1525.6** | 1.12x better |
/// | `kvcat_llama3_p8191` | 64 MiB | 3501.3 | **3032.9** | 1.15x better |
/// | `kvcat_llama3_b8_p2047` | 128 MiB | 7377.6 | **7188.5** | 1.03x better |
///
/// Two honest caveats about that table:
///
/// * The cliff between 2 MiB (3.7x worse) and 3 MiB (3.1x better) is not really
///   a *size* effect. Below it the serial copy runs at 33-34 GB/s, which is a
///   cache-resident rate; above it, at 8-12 GB/s, which is a DRAM rate. What the
///   threshold actually separates is "the input survives in L3 between runs"
///   from "it does not", and byte count is only a proxy for that. A model whose
///   working set happens to stay resident above the threshold would pay the
///   fan-out for nothing.
/// * That fan-out is ~110 us here, which is large for Rayon and reflects a
///   contended host where waking eight sleeping workers waits on the OS
///   scheduler. On an idle machine it is smaller and the threshold could be
///   lower; it is not tuned for the idle case because production hosts are not
///   idle.
///
/// So the threshold sits at 4 MiB: above every measured loss, at or below every
/// measured win, and one whole step clear of the 2 MiB cliff rather than
/// balanced on it. The 3 MiB win is knowingly left on the floor to buy that
/// margin.
const HOST_COPY_PARALLEL_MIN_BYTES: usize = 4 << 20;

#[cfg(test)]
thread_local! {
    /// Per-thread threshold override for tests.
    static TEST_HOST_COPY_THRESHOLD: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Active parallel host-copy threshold.
fn host_copy_parallel_min_bytes() -> usize {
    #[cfg(test)]
    if let Some(forced) = TEST_HOST_COPY_THRESHOLD.with(std::cell::Cell::get) {
        return forced;
    }
    HOST_COPY_PARALLEL_MIN_BYTES
}

/// Workers available to a host copy: the decode budget, never the raw machine.
///
/// Only call this once a copy is known to be over the threshold:
/// `rayon::current_num_threads()` initialises the global Rayon pool, so calling
/// it on the small-copy path would spawn worker threads in processes that never
/// run a parallel kernel.
///
/// `rayon::current_num_threads()` is the whole machine unless something bounded
/// the global pool. `--native-threads` / `NXRT_CPU_DECODE_THREADS` does
/// bound it (`bound_process_to_decode_budget`), so reading the pool here
/// respects an explicit budget while still capping at 8. The cap is an a priori
/// choice, not a measured optimum - a host copy is bandwidth-bound, so widening
/// the fan-out should only add workers to wake for the same DRAM - and the whole
/// ladder above was measured at this cap. No width sweep is included, so 8 is
/// not demonstrated to beat 16.
fn host_copy_workers() -> usize {
    rayon::current_num_threads().clamp(1, 8)
}

#[cfg(test)]
thread_local! {
    /// Test-only count of copies that actually took the parallel path, per
    /// thread.
    ///
    /// Without it a test that sets the threshold to 1 proves nothing on a
    /// machine whose Rayon pool is one worker wide - it would silently measure
    /// the serial path twice and pass. CI runners are exactly such machines. It
    /// is thread-local, not a global atomic, so a concurrently running test
    /// cannot bump another test's count and make its non-vacuity check pass
    /// spuriously.
    static PARALLEL_HOST_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `dst.copy_from_slice(src)`, split across the decode budget when that is
/// faster and byte-for-byte identical either way.
///
/// May be called from inside a Rayon worker. The nested `par_chunks` then runs
/// on the same global pool, which Rayon supports - the outer worker
/// participates rather than blocking - so there is no deadlock, only a wider
/// split than the caller may expect.
fn copy_host_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    // Size first, and *only* size: this is a cached atomic load, whereas
    // `host_copy_workers` calls `rayon::current_num_threads()`, which
    // initialises the global Rayon pool on first use. Asking it here would
    // spawn a thread pool in every process that binds a graph input, including
    // ones that never run a parallel kernel. Below the threshold nothing may
    // touch Rayon.
    let threshold = host_copy_parallel_min_bytes();
    if threshold == 0 || src.len() < threshold {
        dst.copy_from_slice(src);
        return;
    }
    let workers = host_copy_workers();
    if workers < 2 {
        dst.copy_from_slice(src);
        return;
    }
    // Equal contiguous chunks, so no worker straddles the boundary and the
    // union is exactly `src`. `par_chunks_mut`/`par_chunks` walk the same
    // split, so chunk `i` of the destination receives chunk `i` of the source.
    #[cfg(test)]
    PARALLEL_HOST_COPIES.with(|n| n.set(n.get() + 1));
    let chunk = src.len().div_ceil(workers);
    use rayon::prelude::*;
    dst.par_chunks_mut(chunk)
        .zip(src.par_chunks(chunk))
        .for_each(|(d, s)| d.copy_from_slice(s));
}

fn current_workspace_context() -> nxrt_ep_api::WorkspaceContextKey {
    // Outside a worker, kernels use Rayon's lazy, immutable global pool.
    // Do not initialize that pool for graphs that need no Rayon workspace.
    if rayon::current_thread_index().is_none() {
        nxrt_ep_api::WorkspaceContextKey::STABLE
    } else {
        nxrt_ep_api::WorkspaceContextKey::new(rayon::current_num_threads() as u64)
    }
}

// Restore whichever owner remains on refusal, error or unwind. Tight retirement
// consumes the old owner; optional upgrade may leave its funded successor.
struct ManagedHostWorkspaceSlot<'a> {
    slot: &'a mut Option<nxrt_ep_api::WorkspaceAllocation>,
    owner: Option<Box<nxrt_memory_governor::ManagedAllocation>>,
    device: DeviceId,
}
impl Drop for ManagedHostWorkspaceSlot<'_> {
    fn drop(&mut self) {
        *self.slot = self.owner.take().map(|owner| {
            nxrt_ep_api::WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
                owner,
                self.device,
            ))
        });
    }
}

impl<'a> ManagedHostWorkspaceSlot<'a> {
    fn take(
        slot: &'a mut Option<nxrt_ep_api::WorkspaceAllocation>,
        device: DeviceId,
    ) -> Result<Self> {
        // This adapter reconstructs a reusable descriptor after optional growth.
        // A one-way retirement request cannot be weakened by that transfer.
        if slot
            .as_ref()
            .is_some_and(|workspace| workspace.buffer().requires_backing_release())
        {
            return Err(EpError::KernelFailed(
                "CPU Host workspace is marked for backing release and cannot be reused or upgraded; retire this exact owner before allocating another workspace".into(),
            ));
        }
        if let Some(previous) = slot.as_ref()
            && (previous.device() != device || previous.managed_owner().is_none())
        {
            return Err(EpError::KernelFailed(format!(
                "CPU Host workspace operation requires its own managed Host allocation on {:?}, got {:?} with managed ownership={}; retain and return the original provider owner",
                device,
                previous.device(),
                previous.managed_owner().is_some()
            )));
        }
        let owner = slot.take().map(|workspace| {
            let Ok(nxrt_ep_api::BoundBufferOwnership::Managed(owner)) =
                workspace.into_buffer().into_bound_ownership()
            else {
                unreachable!("exclusive preflight proved managed workspace ownership")
            };
            owner
        });
        Ok(Self {
            slot,
            owner,
            device,
        })
    }
}

impl nxrt_ep_api::SynchronousHostWorkspace for CpuExecutionProvider {
    fn try_upgrade(
        &self,
        current: &mut Option<nxrt_ep_api::WorkspaceAllocation>,
        preferred: u64,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<bool> {
        let target = nxrt_memory_governor::TightWorkspaceRequest::new(preferred, alignment, role)
            .map_err(|source| EpError::Backend {
            operation: "validate optional CPU Host workspace upgrade",
            source: Box::new(source),
        })?;
        let pool = self.workspace_pool()?;
        let mut restore = ManagedHostWorkspaceSlot::take(current, self.device)?;
        pool.try_upgrade(&mut restore.owner, target)
            .map_err(|source| EpError::Backend {
                operation: "upgrade optional CPU Host workspace",
                source: Box::new(source),
            })
    }

    fn replace_tight(
        &self,
        old: &mut Option<nxrt_ep_api::WorkspaceAllocation>,
        minimum: u64,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<nxrt_ep_api::WorkspaceAllocation> {
        let request = nxrt_memory_governor::TightWorkspaceRequest::new(minimum, alignment, role)
            .map_err(|source| EpError::Backend {
                operation: "validate CPU cold workspace replacement",
                source: Box::new(source),
            })?;
        let pool = self.workspace_pool()?;
        let mut restore = ManagedHostWorkspaceSlot::take(old, self.device)?;
        let owner = pool
            .replace_tight(&mut restore.owner, request)
            .map_err(|source| EpError::Backend {
                operation: "replace CPU cold Host workspace",
                source: Box::new(source),
            })?;
        Ok(nxrt_ep_api::WorkspaceAllocation::new(
            DeviceBuffer::from_managed_allocation(owner, self.device),
        ))
    }
}

fn specialized_gguf_node(op: &Node) -> Option<(Node, u64)> {
    let specialized = nxrt_ep_ops::gguf::specialize_verified(op)?;
    let opset = if specialized.is_default_domain() {
        29
    } else {
        1
    };
    Some((specialized, opset))
}

impl ExecutionProvider for CpuExecutionProvider {
    fn kv_row_compiler(
        &self,
    ) -> Option<&dyn nxrt_ep_api::state_region::StateCompiler<nxrt_ir::state::KvRowRegion>> {
        self.standalone.then_some(self)
    }

    /// Opt into uniform, batch-one KV chunks on a claimed dynamic region.
    /// The compiled kernel must consume head-major inputs and apply each
    /// query mask to the complete observed version.
    fn supports_kv_chunks(&self, _region: &nxrt_ir::state::KvRowRegion) -> bool {
        self.standalone
    }

    /// Synchronous FP32 causal convolution over borrowed raw history.
    fn conv_chunk_compiler(
        &self,
    ) -> Option<&dyn nxrt_ep_api::state_region::StateCompiler<nxrt_ir::state::ConvRegion>> {
        self.standalone.then_some(self)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn host_region_compiler(&self) -> Option<&dyn nxrt_ep_api::HostRegionCompiler> {
        self.compile_host_regions.then_some(self)
    }

    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        (!self.compile_host_regions)
            .then(|| nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn fork_with_host_region_compiler(
        &self,
        compiler: std::sync::Arc<dyn nxrt_ep_api::GraphKernelCompiler>,
    ) -> Result<Option<std::sync::Arc<dyn ExecutionProvider>>> {
        if !self.initialized || self.expert_target.is_some() {
            return Ok(None);
        }
        Ok(Some(std::sync::Arc::new(
            self.compiler_context()?.with_host_region_compiler(compiler),
        )))
    }

    fn can_share_prepared_host_graph(&self) -> bool {
        self.initialized && self.graph_compiler.is_none() && self.expert_target.is_none()
    }

    fn select_host_root(
        self: std::sync::Arc<Self>,
        graph: &nxrt_ir::Graph,
        compiler: &dyn nxrt_ep_api::GraphKernelCompiler,
        _context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> Result<Option<nxrt_ep_api::HostRootOffer>> {
        if !self.initialized || self.graph_compiler.is_some() || self.expert_target.is_some() {
            return Ok(None);
        }
        compiler.offer_host_root(graph, self.fork_for_native_execution()?)
    }

    fn claim_source_regions(
        &self,
        graph: &nxrt_ir::Graph,
        _: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        _: Option<&std::path::Path>,
        retained: &[&[nxrt_ir::NodeId]],
    ) -> Result<Vec<nxrt_ep_api::SourceRegionClaim>> {
        if self.compile_host_regions {
            return self.discover_compiled_regions(
                graph,
                retained,
                nxrt_ep_api::TensorBodyOutputStorage::CallerProvided,
                nxrt_ep_api::GraphKernelScope::Unscoped,
            );
        }
        nxrt_ep_api::SourceRegionClaim::from_graph_kernels(self, graph)
    }

    fn lower_closed_region(
        &self,
        source: &nxrt_ir::Graph,
    ) -> nxrt_ir::graph_rewrite::Result<Option<nxrt_ir::Graph>> {
        Ok(
            match nxrt_ep_ops::optimize::current_opset(source, self.name())?.into_graph() {
                std::borrow::Cow::Owned(graph) => Some(graph),
                std::borrow::Cow::Borrowed(_) => None,
            },
        )
    }

    fn optimize_graph(
        &self,
        graph: &mut nxrt_ir::Graph,
        ctx: &nxrt_ir::graph_rewrite::PassContext,
        execution_resources: Option<&std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
        preparation: nxrt_ep_api::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        if self.compile_host_regions {
            return self.prepare_compiled_host_graph(graph, ctx, execution_resources, preparation);
        }
        nxrt_ep_ops::optimize::require_current_opset(graph, self.name())?;
        // Expert partition preparation needs original bank views and physical
        // transposes. Generic folding can materialize an entire expert bank.
        if self.skip_optional_passes || self.expert_target.is_some() {
            return Ok(());
        }
        // Select on the full lowered graph before folding constant heads,
        // pruning unused attention results or simplifying expert routing.
        // Retry on the ordinary compute path for patterns exposed by folding.
        if !ctx.required_only()
            && !ctx.folding_only()
            && !ctx.preserves_opsets()
            && graph.nodes().values().any(|n| {
                n.is_default_domain() && matches!(n.op_type.as_str(), "TensorScatter" | "TopK")
            })
            && graph.validate().is_ok()
        {
            let passes = crate::optimizer::cpu_recovery_passes();
            #[cfg(feature = "fusion-ablation")]
            let passes = {
                let mut passes = passes;
                self.ablation.register(&mut passes);
                passes
            };
            nxrt_optimizer::run_passes(graph, &passes, ctx)?;
        }
        // MatMul+Add can be part of a larger activation fusion or an
        // observable packed base. Keep it for the CPU projection passes.
        nxrt_ep_ops::optimize::standard_with_rules(graph, ctx, self, |rules| {
            #[cfg(feature = "fusion-ablation")]
            let rules = rules.with_ablation(self.ablation.clone());
            rules.defer_matmul_bias()
        })
    }

    fn resource_domain(&self) -> Option<&nxrt_ep_api::resources::ResourceDomain> {
        self.context.resources.resource_domain()
    }

    fn supports_overridable_initializer_inputs(&self) -> bool {
        self.graph_compiler.is_none() || self.compile_host_regions
    }

    fn executor_kernel_scope(
        &self,
        node: &Node,
    ) -> nxrt_ep_api::executor_artifacts::ExecutorKernelScope {
        use nxrt_ep_api::executor_artifacts::ExecutorKernelScope;

        if node
            .runtime_artifact::<compiled_regions::CompiledRegion>()
            .is_some_and(compiled_regions::CompiledRegion::has_local_state)
        {
            ExecutorKernelScope::Required
        } else {
            ExecutorKernelScope::Unscoped
        }
    }

    fn nested_graph_policy(&self) -> nxrt_ep_api::NestedGraphPolicy {
        self.graph_compiler.as_ref().map_or(
            nxrt_ep_api::NestedGraphPolicy::PartitionIndependently,
            |compiler| compiler.nested_graph_policy(),
        )
    }

    fn claim_graph(&self, graph: &nxrt_ir::Graph) -> Result<Vec<nxrt_ir::NodeId>> {
        if self.compile_host_regions {
            // Graph-kernel dispatch honors output ownership even when shape
            // inference happens to resolve every output before the call.
            let mut claims = Vec::new();
            for (id, node) in graph.nodes().iter() {
                if self
                    .compiled_region(node)?
                    .is_some_and(Kernel::has_kernel_sized_outputs)
                {
                    claims.push(id);
                }
            }
            return Ok(claims);
        }
        let mut claims = match &self.graph_compiler {
            Some(compiler) => {
                // Borrow a hook-free facade during discovery: no executor or
                // workspace is built, and recursive capability queries terminate.
                let leaf = Self {
                    standalone: self.standalone,
                    device: self.device,
                    initialized: self.initialized,
                    context: std::sync::Arc::clone(&self.context),
                    graph_compiler: None,
                    compile_host_regions: false,
                    #[cfg(feature = "fusion-ablation")]
                    ablation: self.ablation.clone(),
                    skip_optional_passes: self.skip_optional_passes,
                    expert_target: self.expert_target.clone(),
                };
                compiler.claim_graph(graph, &leaf)
            }
            None => Ok(Vec::new()),
        }?;
        if self.expert_target.is_some() {
            for (id, node) in graph.nodes().iter() {
                if self.expert_builder(graph, node)?.is_some() && !claims.contains(&id) {
                    claims.push(id);
                }
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if self.compile_host_regions {
            if let Some(region) = self.compiled_region(request.node)? {
                region.check_scope(request.scope)?;
                return Ok(Box::new(region.clone()));
            }
            return self.get_kernel(request.node, shapes, opset);
        }
        if let Some(target) = &self.expert_target
            && let Some(builder) = self.expert_builder(request.graph, request.node)?
        {
            if request.inputs != request.node.inputs() || shapes.len() != request.inputs.len() {
                return Err(EpError::KernelFailed(format!(
                    "expert node #{} requires its original positional input boundary and matching shapes; preserve the selected factory's input slots",
                    request.node.id().0
                )));
            }
            let graph = builder.graph();
            let nodes = graph
                .topological_order()
                .map_err(|error| EpError::KernelFailed(format!("expert body topology: {error}")))?;
            let body = target
                .provider
                .get_tensor_body_kernel(nxrt_ep_api::TensorBodyRequest {
                    initializer_resolver: request.initializer_resolver,
                    execution_resources: request.execution_resources,
                    output_storage: nxrt_ep_api::TensorBodyOutputStorage::CallerProvided,
                    scope: request.scope,
                    graph,
                    nodes: &nodes,
                    inputs: graph.inputs(),
                    outputs: graph.outputs(),
                })?;
            let eligible = target.eligible_experts.resolve(builder.experts());
            return builder.finish(
                body,
                target.provider.clone(),
                &eligible,
                target.placement,
                nxrt_ep_api::ExpertProgramContext {
                    scope: request.scope,
                    resources: request.execution_resources.cloned(),
                },
            );
        }
        let compiler = self.graph_compiler.as_ref().ok_or_else(|| EpError::KernelFailed(format!(
            "CPU graph node #{} has no compiler; install a GraphKernelCompiler before claiming graph-backed nodes", request.node.id().0
        )))?;
        compiler.compile(request, self.fork_for_native_execution()?, shapes, opset)
    }

    fn get_tensor_body_kernel(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
    ) -> Result<Box<dyn Kernel>> {
        let compiler = self.graph_compiler.as_ref().ok_or_else(|| EpError::KernelFailed(format!(
            "CPU tensor body nodes {:?} has no compiler; install a GraphKernelCompiler supporting tensor bodies", request.nodes
        )))?;
        compiler.compile_tensor_body(request, self.fork_for_native_execution()?)
    }

    fn workspace_preparation_context(&self) -> nxrt_ep_api::WorkspaceContextReader {
        nxrt_ep_api::WorkspaceContextReader::new(current_workspace_context)
    }

    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> Result<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        if let Some(region) = self.compiled_region(node)? {
            if region.has_local_state() {
                return Err(EpError::KernelFailed(
                    "portable execution state is not available for compiled CPU regions with a private random stream; use ordinary Native CPU for state capture or restore".into(),
                ));
            }
            return Ok(None);
        }
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        let factory = self.context.registry.lookup_node(node, opset)
            .ok_or_else(|| EpError::KernelFailed(format!(
                "CPU semantic-state inventory has no factory for node '{}' ({} opset{}); use a supported registered operator",
                node.name, node.op_type, opset
            )))?;
        factory.create_node_run_state(node)
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        self.context
            .registry
            .lookup_node(node, opset)
            .map_or(nxrt_ep_api::NodeWeightDelivery::Resident, |factory| {
                factory.weight_delivery(node)
            })
    }

    fn prepare_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        self.context
            .registry
            .lookup_node(node, opset)
            .map_or(Ok(None), |factory| {
                factory.prepare_static_constants(node, constant_inputs, constants)
            })
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        if !has_local_calls
            && let Some(specialized) = nxrt_ep_ops::gguf::specialize_for_function(node, function)
        {
            let specialized_opset = if specialized.is_default_domain() {
                29
            } else {
                1
            };
            return self
                .supports_op(&specialized, specialized_opset, &[], dtypes, &[])
                .is_supported();
        }
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    fn name(&self) -> &str {
        "cpu_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        // Pure-Rust kernels need no device resources or external libraries. This
        // is the earliest per-session hook that runs before any GEMM, so it is
        // where the explicit decode budget is turned into a process-wide bound
        // on native prefill Rayon parallelism (and, on Linux, CPU affinity) -- a
        // no-op unless a budget is set.
        crate::kernels::matmul_nbits::try_bound_process_to_decode_budget()
            .map_err(EpError::KernelFailed)?;
        self.initialized = true;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        self.initialized = false;
        Ok(())
    }

    /// This EP never hands a node back to the host.
    ///
    /// # Why there is no performance-based decline
    ///
    /// An earlier design measured each op against ORT's CPU kernel and
    /// declined the shape/dtype ranges it lost, so ORT's CPU EP ran those
    /// nodes instead. That is withdrawn as an architectural rule: when this EP
    /// is selected it owns every node it supports, and a range where it is
    /// slower than ORT is a kernel to optimize, not a node to give away.
    ///
    /// The reasons are structural rather than about any single ratio. A
    /// deferral splits the graph, so the session pays a partition boundary and
    /// loses the fusion, prepack and buffer reuse that only hold inside one
    /// partition — and mixed ownership makes latency depend on which side won a
    /// microbenchmark on the machine the thresholds were tuned on. Selecting
    /// this EP is a request for this EP.
    ///
    /// There is no longer a routing-preference hook to override: the
    /// `ClaimPreference` type and the `claim_preference`/`claim_preference_node`
    /// trait methods were deleted from `nxrt-ep-api`, so
    /// [`ExecutionProvider::supports_op`] is the only claim-time answer and a
    /// deferral cannot be reintroduced by overriding a default.
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        match self.compiled_region(op) {
            Ok(Some(_)) => {
                return KernelMatch::Supported {
                    cost: Cost::ZERO,
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::None,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        op.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
                };
            }
            Err(error) => return KernelMatch::unsupported(error.to_string()),
            Ok(None) if self.compile_host_regions => {
                return KernelMatch::unsupported(
                    "compile-only CPU requires a selected Host region; query and compile source offers before execution",
                );
            }
            Ok(None) => {}
        }
        let specialized = specialized_gguf_node(op);
        let (op, opset) = specialized.as_ref().map_or((op, opset), |(s, o)| (s, *o));
        if let Some(reason) = self.direct_revision_error(op, opset) {
            return KernelMatch::unsupported(reason);
        }
        // Use the registry for both standard and private operators. Legacy
        // source names must have been expanded before provider selection.
        let domain = if op.domain().is_empty() {
            "ai.onnx"
        } else {
            op.domain()
        };
        let Some(factory) = self.context.registry.lookup_node(op, opset) else {
            if let Some(reason) = self.context.registry.call_mismatch(op, opset) {
                return KernelMatch::unsupported(reason);
            }
            if let Some(since) = self
                .context
                .registry
                .earliest_since_version(&op.op_type, op.domain())
            {
                deny!(
                    "no handler for {}::{} at opset {} — this EP registers {} since opset {} (or: add a claim+handler)",
                    domain,
                    op.op_type,
                    opset,
                    op.op_type,
                    since
                );
            }
            deny!(
                "no handler for {}::{} at opset {} — add a claim+handler",
                domain,
                op.op_type,
                opset
            );
        };
        if op.is_default_domain()
            && op.op_type == "Transpose"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = nxrt_ir::transpose::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Err(reason) = nxrt_ir::pooling::validate_dtype_at_opset(op, opset, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::random::unsupported_reason(op, opset, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::packed_routed::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = input_dtypes.first().and_then(|&dtype| {
            nxrt_ir::trig::bf16_unsupported_reason(&op.op_type, op.domain(), opset, dtype)
        }) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::standard_math::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && op.op_type == "Celu"
            && nxrt_ir::is_default_domain(op.domain())
            && let Some(&dtype) = input_dtypes.first()
        {
            let allowed = crate::kernels::supported_dtypes_for_op("Celu", "");
            if !allowed.contains(&dtype) {
                deny!("Celu at opset {opset}: X dtype {dtype:?} is unsupported; use {allowed:?}");
            }
        }
        if let Some(reason) = nxrt_ep_api::det::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.is_default_domain()
            && op.op_type == "MaxUnpool"
            && let Err(reason) = nxrt_ir::max_unpool::validate_claim(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && op.op_type == "Mod"
            && nxrt_ir::is_default_domain(op.domain())
            && let Err(reason) = nxrt_ir::modulo::ModMode::parse(op).and_then(|mode| {
                input_dtypes
                    .first()
                    .map_or(Ok(()), |&dtype| mode.validate_dtype(opset, dtype))
            })
        {
            deny!("Mod: {reason}");
        }
        if op.op_type == "Equal"
            && nxrt_ir::is_default_domain(op.domain())
            && input_dtypes.contains(&DataType::String)
        {
            let since = crate::kernels::logical::EQUAL_STRING_SINCE;
            if opset < since {
                deny!(
                    "Equal does not accept tensor(string) at opset {opset}; export at opset {since} or later, or supply matching non-string operands"
                );
            }
            if input_dtypes != [DataType::String, DataType::String] {
                deny!(
                    "Equal requires two tensor(string) operands when either operand is String; got {input_dtypes:?}"
                );
            }
        }
        if let Some(reason) = nxrt_ep_api::rnn::unsupported_reason(op, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::standard_activation::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::mean_variance_normalization::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ir::roi_align::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DequantizePacked"
            && nxrt_ir::is_default_domain(op.domain())
            && let Err(reason) =
                nxrt_ir::dequantize_packed::validate_claim(op, shapes, input_dtypes)
        {
            deny!("DequantizePacked: {reason}");
        }
        if op.op_type == "Dropout"
            && nxrt_ir::is_default_domain(op.domain())
            && let Err(reason) = nxrt_ir::dropout::validate_claim(op, opset, shapes, input_dtypes)
        {
            deny!("Dropout: {reason}");
        }
        if op.op_type == "InstanceNormalization"
            && nxrt_ir::is_default_domain(op.domain())
            && opset < 22
            && input_dtypes.first() == Some(&DataType::BFloat16)
        {
            deny!(
                "InstanceNormalization input dtype BFloat16 requires ONNX opset 22 or later; export this node at opset 22+, or use Float16, Float32, or Float64 at opset {opset}"
            );
        }
        if op.op_type == "OneHot"
            && nxrt_ir::is_default_domain(op.domain())
            && let Err(reason) = nxrt_ep_api::one_hot::validate_values_dtype(opset, input_dtypes)
        {
            deny!("OneHot: {reason}");
        }
        if op.op_type == "EyeLike"
            && nxrt_ir::is_default_domain(op.domain())
            && let Err(reason) = nxrt_ir::eye_like::validate_claim(op, opset, shapes, input_dtypes)
        {
            deny!("EyeLike: {reason}");
        }
        // The numeric extrema kernel predates BOOL, which entered both schemas in opset 20.
        if opset < 20
            && nxrt_ir::is_default_domain(op.domain())
            && matches!(op.op_type.as_str(), "ReduceMax" | "ReduceMin")
            && input_dtypes.first() == Some(&DataType::Bool)
        {
            deny!(
                "{} does not accept BOOL data at opset {opset}; export at opset 20 or later, or supply a numeric tensor",
                op.op_type
            );
        }
        if opset >= 28
            && nxrt_ir::is_default_domain(op.domain())
            && matches!(op.op_type.as_str(), "ReduceLogSum" | "ReduceLogSumExp")
            && let Some(&dtype) = input_dtypes.first()
            && !matches!(
                dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
            )
        {
            deny!(
                "{} does not accept {dtype:?} data at opset {opset}; the opset-28 schema is float-only, so cast the data input to Float16, BFloat16, Float32, or Float64",
                op.op_type
            );
        }
        if op.op_type == "LpPool"
            && domain == "ai.onnx"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = nxrt_ir::lp_pool::validate_dtype(opset, dtype)
        {
            return KernelMatch::unsupported(format!("LpPool: {reason}"));
        }
        // Structural kernel limits belong to the versioned factory selected
        // above, alongside the parser that creation uses. No operator-name
        // dispatch table is needed here to keep those two boundaries aligned.
        if let Some(reason) = factory.unsupported_reason(op, opset, shapes, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && nxrt_ir::space_depth::Direction::from_node(op).is_some()
            && let Err(reason) =
                nxrt_ir::space_depth::SpaceDepth::validate_claim(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(format!("{}: {reason}", op.op_type));
        }
        if op.op_type == "Pad"
            && op.is_default_domain()
            && let Some(&dtype) = input_dtypes.first().filter(|&&t| t != DataType::Undefined)
            && let Err(reason) = nxrt_ir::pad::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::reverse_sequence::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::negative_log_likelihood_loss::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "GatherND"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(&dtype) = input_dtypes.get(1)
            && let Err(reason) = nxrt_ir::scatter::validate_nd_index_type("GatherND", opset, dtype)
        {
            return KernelMatch::unsupported(reason);
        }
        // The reference kernels produce contiguous row-major outputs and accept
        // strided inputs, so no input layout is required.
        let output_layouts = vec![TensorLayout::contiguous(); op.outputs().len()];
        // Report *structure only*, never a machine rate (issue #995). The EP
        // knows how many bytes this node reads from its real dtypes and shapes;
        // it does NOT know this host's memory bandwidth, FLOP/s, or launch
        // latency, so it must not invent a per-element time. The old
        // `Cost::new(elems, elems, 0.0).with_bytes_moved(elems*4)` fabricated
        // both: a CPU-is-100×-slower-than-CUDA constant and an f32 byte count
        // (wrong by 8× for int4 weights). Time components are left zero — the
        // placement cost model (`nxrt-cost-model`) divides this
        // structural `bytes_moved` by the host's *measured* rate. `bytes_moved`
        // stays monotonic in problem size so any interim consumer still prefers
        // a smaller op over a larger one.
        let bytes_moved = structural_input_bytes(shapes, input_dtypes);
        let cost = Cost::ZERO.with_bytes_moved(bytes_moved);
        KernelMatch::Supported {
            workspace_planning: self
                .context
                .registry
                .workspace_planning(&op.op_type, op.domain(), opset)
                .expect("supported kernel has a versioned registration"),
            cost,
            required_input_layouts: None,
            output_layouts,
        }
    }

    fn expert_bank_metadata(
        &self,
        graph: &nxrt_ir::Graph,
        node: &Node,
    ) -> Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = match specialized.as_ref() {
            Some((s, o)) => (s, *o),
            None => {
                let Some(opset) = graph.effective_opset(node) else {
                    return Ok(Vec::new());
                };
                (node, opset)
            }
        };
        let Some(factory) = self.context.registry.lookup_node(node, opset) else {
            return Ok(Vec::new());
        };
        factory.expert_bank_metadata(graph, node)
    }

    fn get_kernel(&self, op: &Node, shapes: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>> {
        if let Some(region) = self.compiled_region(op)? {
            if region.has_local_state() {
                return Err(EpError::KernelFailed(
                    "compiled CPU region owns executor-local state; build its scoped graph kernel instead of using unscoped leaf dispatch".into(),
                ));
            }
            return Ok(Box::new(region.clone()));
        }
        if self.compile_host_regions {
            return Err(EpError::KernelFailed(format!(
                "compile-only CPU cannot create a leaf kernel for '{}'; select and compile a source Host region",
                op.op_type,
            )));
        }
        let specialized = specialized_gguf_node(op);
        let (op, opset) = specialized.as_ref().map_or((op, opset), |(s, o)| (s, *o));
        if let Some(reason) = self.direct_revision_error(op, opset) {
            return Err(EpError::KernelFailed(reason));
        }
        let factory = self
            .context
            .registry
            .lookup_node(op, opset)
            .ok_or_else(|| EpError::NoEpForOp {
                domain: if op.domain().is_empty() {
                    "ai.onnx".to_string()
                } else {
                    op.domain().to_owned()
                },
                op_type: op.op_type.clone(),
                opset,
            })?;
        let mut versioned = op.clone();
        if versioned.version.is_none() {
            versioned.version = i64::try_from(opset).ok();
        }
        factory.create(&versioned, shapes)
    }

    fn partition_preparation_passes(
        &self,
    ) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let mut passes = if self.expert_target.is_some() {
            self.expert_boundary_passes()
        } else {
            Vec::new()
        };
        // A sparse Gather's exclusive decoded producer cannot simultaneously
        // be the directly decoded bank of a GroupedMatMul. Shared/escaping
        // decoded values are deliberately not fused by either recognizer.
        passes.extend(cpu_sparse_preparation_passes());
        // Sparse reads are selected before ordinary compute passes.
        #[cfg(feature = "fusion-ablation")]
        self.ablation.register(&mut passes);
        passes
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        // Specialize verified `pkg.gguf` calls early EXCEPT Float32 packed
        // projections whose format is handled by `BlockQuantizedMatMul`: leave
        // those in `pkg.gguf::MulMat` form so `AffineMatMulFusion` lowers
        // constant-weight projections to `BlockQuantizedMatMul` (unlocking
        // SIMD/multi-threaded execution, downstream Bias/ShortConv/SwiGLU/
        // Sibling/Epilogue fusions, and GGUF LoRA streaming proofs).
        let mut passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> = vec![Box::new(
            nxrt_ep_ops::gguf::SpecializeGgufFunctions::selecting_with_dtypes(
                |node, input_dtypes| {
                    let is_cpu_bqmm_candidate = node.domain() == nxrt_ir::RUNTIME_DOMAIN
                        && node.op_type == nxrt_ir::packed_matmul::OP
                        && input_dtypes.first() == Some(&DataType::Float32)
                        && node.attr("output_dtype").is_none()
                        && node
                            .attr("format")
                            .and_then(nxrt_ir::Attribute::as_str)
                            .is_some_and(|f| {
                                crate::kernels::block_quantized_matmul::packed_matmul_layout(f)
                                    .is_some()
                            });
                    !is_cpu_bqmm_candidate
                        && (node.domain() == nxrt_ir::RUNTIME_DOMAIN
                            || (node.is_default_domain() && node.op_type == "DequantizePacked"))
                },
            ),
        )];
        if self.expert_target.is_none() {
            passes.extend(self.expert_boundary_passes());
        }
        passes.extend(cpu_compute_optimization_passes(self.standalone));
        // Any remaining `pkg.gguf::MulMat` declined by `AffineMatMulFusion`
        // (e.g. dynamic non-initializer weights) specializes to `PackedMatMul`.
        passes.push(Box::new(
            nxrt_ep_ops::gguf::SpecializeGgufFunctions::selecting(|node| {
                node.domain() == nxrt_ir::RUNTIME_DOMAIN
                    && node.op_type == nxrt_ir::packed_matmul::OP
            }),
        ));
        if self
            .context
            .registry
            .supports(nxrt_ir::routed_moe::OP, nxrt_ir::RUNTIME_DOMAIN, 1)
        {
            // This consumes the earlier grouped rewrite and CPU compute
            // normalizations. Keep its established position after those passes.
            passes.push(Box::new(nxrt_optimizer::routed_moe::RoutedMoeFusion));
        }
        #[cfg(feature = "fusion-ablation")]
        self.ablation.register(&mut passes);
        passes
    }

    fn host_output_domain(self: std::sync::Arc<Self>) -> Option<nxrt_ep_api::HostOutputDomain> {
        if !self.initialized {
            return None;
        }
        let context = self.context.clone();
        // SAFETY: compiler forks share this immutable CPU execution context,
        // including the exact managed resources or raw backing used by both
        // allocate and deallocate. The consumer checks the device separately.
        Some(unsafe { nxrt_ep_api::HostOutputDomain::new(self, context) })
    }

    fn host_payload_funding(&self) -> Option<nxrt_ep_api::HostPayloadFunding> {
        self.context
            .resources
            .buffer_memory()
            .map(crate::CpuBufferMemory::host_payload_funding)
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        if let Some(memory) = self.context.resources.buffer_memory() {
            return memory.allocate(size, alignment, self.device);
        }

        // SAFETY: The provider owns this backing across every use; its raw
        // deallocation path returns the original pointer and layout to it.
        unsafe {
            nxrt_ep_api::host_buffer::allocate(
                self.raw_host_allocator().as_ref(),
                self.device,
                size,
                alignment,
            )
        }
    }

    #[cfg(unix)]
    fn host_input_granularity(&self) -> Option<usize> {
        self.context.resources.buffer_memory()?;
        // SAFETY: sysconf reads the Host mapping granularity without any pointers.
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|page| page.is_power_of_two())
    }

    fn stable_input_backing<'a>(
        &self,
        buffer: &'a DeviceBuffer,
    ) -> Option<nxrt_ep_api::StableInputBacking<'a>> {
        let memory = self.context.resources.buffer_memory()?;
        let owner = buffer.managed_owner()?;
        if buffer.device() != self.device || !memory.owns(owner) {
            return None;
        }
        // SAFETY: this exact managed owner belongs to CpuBufferMemory's
        // private HostAllocator mechanism. It has no remap/decommit capability;
        // funded reuse is possible only after the actual owner is returned.
        Some(unsafe { nxrt_ep_api::StableInputBacking::new(buffer) })
    }

    fn synchronous_host_workspace(&self) -> Option<&dyn nxrt_ep_api::SynchronousHostWorkspace> {
        Some(self)
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<nxrt_ep_api::WorkspaceAllocation> {
        let owner = self
            .workspace_pool()?
            .checkout(capacity, alignment, role)
            .map_err(|source| EpError::Backend {
                operation: "borrow CPU execution workspace",
                source: Box::new(source),
            })?;
        Ok(nxrt_ep_api::WorkspaceAllocation::new(
            DeviceBuffer::from_managed_allocation(owner, self.device),
        ))
    }
    fn deallocate_workspace(&self, workspace: nxrt_ep_api::WorkspaceAllocation) -> Result<()> {
        let buffer = workspace.into_buffer();
        if buffer.requires_backing_release() {
            return self.deallocate(buffer);
        }
        let pool = self.workspace_pool()?;
        let nxrt_ep_api::BoundBufferOwnership::Managed(owner)=buffer.into_bound_ownership().map_err(|_|EpError::KernelFailed("CPU workspace is missing managed backing ownership; use this provider's allocate_workspace".into()))? else {
            return Err(EpError::KernelFailed("CPU workspace must retain its managed backing owner; return workspace obtained from this provider's allocate_workspace".into()));
        };
        pool.recycle_completed(owner)
            .map_err(|source| EpError::Backend {
                operation: "return completed CPU execution workspace",
                source: Box::new(source),
            })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        // Invariant #3: never free a buffer that belongs to another EP/device.
        assert_eq!(
            buffer.device(),
            self.device,
            "cpu_ep: refusing to deallocate a buffer from device {:?}",
            buffer.device()
        );
        // Borrowed buffers alias foreign memory (e.g. an mmap'd weight file)
        // that this EP never allocated — freeing it would be undefined
        // behavior. The real owner outlives the buffer and frees it itself.
        if buffer.is_borrowed() {
            return Ok(());
        }
        let require_backing_release = buffer.requires_backing_release();
        let buffer = match buffer.into_bound_ownership() {
            Ok(nxrt_ep_api::BoundBufferOwnership::Managed(owner)) => {
                if !require_backing_release
                    && let Some(memory) = self.context.resources.buffer_memory()
                    && memory.owns(owner.as_ref())
                {
                    return memory.recycle_completed(owner);
                }
                return nxrt_ep_api::host_buffer::release_bound(
                    nxrt_ep_api::BoundBufferOwnership::Managed(owner),
                );
            }
            Ok(ownership) => return nxrt_ep_api::host_buffer::release_bound(ownership),
            Err(buffer) => buffer,
        };
        // SAFETY: CPU execution completes before retirement and its raw lane
        // allocated this buffer from the same immutable provider backing.
        unsafe {
            nxrt_ep_api::host_buffer::release_raw(self.raw_host_allocator(), self.device, buffer)
        }
    }

    /// Host upload, parallelised above a calibrated size.
    ///
    /// The session copies every graph input through here once per run, so for
    /// a large activation or KV-cache input this is the single biggest item in
    /// a run - measured at 3.6 ms of a 7.3 ms `Concat` benchmark, moving 64 MiB
    /// at 18.5 GB/s on one core. Splitting the copy across the decode budget
    /// reaches roughly 37 GB/s on this host.
    ///
    /// It is *only* a win once the copy is large enough to pay for the
    /// fan-out - below a few MiB the input is still cache-resident and one core
    /// already saturates it, so splitting costs up to 22x. Hence the threshold,
    /// and hence the base implementation stays exactly as it was below it. See
    /// [`HOST_COPY_PARALLEL_MIN_BYTES`] for the measured ladder.
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        if !dst.device().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload is not implemented for device {:?}",
                self.name(),
                dst.device()
            )));
        }
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload of {} bytes exceeds destination {} bytes",
                self.name(),
                src.len(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: host accessibility and `src.len() <= dst.len()` are checked
        // above, and `dst` is uniquely borrowed, so this names a live host
        // allocation of at least `src.len()` bytes that nothing else aliases.
        //
        // The default implementation this overrides writes through the raw
        // pointer instead of forming a slice, which avoids naming
        // possibly-uninitialised memory as `&mut [u8]`. That distinction is
        // immaterial for `u8`: it has no invalid bit patterns and no niche, so
        // every byte of a fresh allocation is a valid `u8` whatever it holds,
        // and the reference is only written through.
        let out =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), src.len()) };
        copy_host_bytes(src, out);
        Ok(())
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        // SAFETY: CPU copies run synchronously against the provider's Host
        // buffers. The helper checks device, bounds and write permission.
        unsafe { dst.copy_from_host_buffer(self.device, src, size) }
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        // Host copies are synchronous; perform it and return a signaled fence.
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod host_copy_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod graph_execution_context_tests;

#[cfg(test)]
#[path = "provider/partition_tests.rs"]
mod partition_tests;
