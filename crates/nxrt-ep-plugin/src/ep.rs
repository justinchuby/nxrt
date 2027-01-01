//! `ExportedEp` — the heap object behind an opaque `OrtEp*`.
//!
//! Implements `GetCapability`, `Compile`, `ReleaseNodeComputeInfos`, and
//! `GetKernelRegistry` by delegating to the Rust `ExecutionProvider` trait.

use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_api as ort;
use nxrt_ep_api::provider::ExecutionProvider;
use nxrt_ir::{DataType, DeviceType, NodeIndex};

/// Shared lifetime of a facade-owned provider. Final release, rather than any
/// particular ORT callback, owns shutdown. Compiled info/state can outlive a facade.
pub struct OwnedEp {
    provider: Box<dyn ExecutionProvider>,
    name: String,
}

impl OwnedEp {
    fn new(provider: Box<dyn ExecutionProvider>) -> Self {
        Self {
            name: provider.name().to_owned(),
            provider,
        }
    }
}

impl Drop for OwnedEp {
    fn drop(&mut self) {
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| self.provider.shutdown()));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!(
                "nxrt ep plugin: provider '{}' final shutdown failed: {error}; resources will be dropped; inspect provider shutdown and deferred-release diagnostics",
                self.name
            ),
            Err(_) => eprintln!(
                "nxrt ep plugin: provider '{}' panicked during final shutdown; resources will be dropped; inspect its shutdown implementation",
                self.name
            ),
        }
    }
}

/// A real provider keepalive shared by ORT facades, compiled info and states.
/// Device providers retain their existing factory-owned shared teardown policy.
#[derive(Clone)]
pub enum EpHandle {
    Owned(Arc<OwnedEp>),
    Shared(Arc<Mutex<Box<dyn ExecutionProvider + Send>>>),
}

impl EpHandle {
    /// Shared-provider locking is confined to this call; never re-enter ORT
    /// allocator/stream callbacks while holding it.
    pub fn with<R>(&self, f: impl FnOnce(&dyn ExecutionProvider) -> R) -> R {
        match self {
            EpHandle::Owned(owner) => f(owner.provider.as_ref()),
            EpHandle::Shared(shared) => {
                let guard = shared.lock().unwrap_or_else(|p| p.into_inner());
                f(guard.as_ref())
            }
        }
    }

    pub fn name(&self) -> String {
        self.with(|ep| ep.name().to_string())
    }
}

/// Global counter of nodes compiled by this EP (across all subgraphs).
/// Incremented in `ep_compile` for each kernel entry. Used for test
/// observability: confirms our EP actually compiled nodes (not just that
/// ORT's built-in fallback produced correct output).
static COMPILED_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);
static COMPILED_GRAPH_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global counter of C-ABI `GetCapability` callback invocations.
///
/// Session-creation tests read this through the plugin cdylib to prove that a
/// rejection happened inside the real ORT capability path rather than during
/// model parsing before the EP was consulted.
static GET_CAPABILITY_CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Returns the number of C-ABI `GetCapability` callback invocations.
pub fn get_capability_call_count() -> usize {
    GET_CAPABILITY_CALL_COUNT.load(Ordering::Relaxed)
}

/// Resets the C-ABI `GetCapability` callback counter.
pub fn reset_get_capability_call_count() {
    GET_CAPABILITY_CALL_COUNT.store(0, Ordering::Relaxed);
}

/// Returns the total number of nodes compiled by our EP since process start.
/// Reset with [`reset_compiled_node_count`] before a test session.
pub fn compiled_node_count() -> usize {
    COMPILED_NODE_COUNT.load(Ordering::Relaxed)
}

/// Number of compiled graph kernels, excluding ordinary leaf kernels.
/// Updated only during compilation; observing control-flow placement adds no
/// counter or synchronization to inference.
pub fn compiled_graph_node_count() -> usize {
    COMPILED_GRAPH_NODE_COUNT.load(Ordering::Relaxed)
}

/// Resets the compiled-node counters to zero.
pub fn reset_compiled_node_count() {
    COMPILED_NODE_COUNT.store(0, Ordering::Relaxed);
    COMPILED_GRAPH_NODE_COUNT.store(0, Ordering::Relaxed);
}

/// Global counter of node inputs this EP told a kernel to treat as
/// session-lifetime constants (see [`constant_input_flags`]).
///
/// A weight that is not reported constant is not a correctness bug, which is
/// exactly why it needs a counter: the kernel still computes the right answer,
/// it just rebuilds its prepack on every `Run` — and `MatMulNBits` also drops
/// to a slower kernel, because its MLAS SQNBit path is gated on the same flag.
/// Nothing in an output comparison can see that, so the wiring is observed
/// here instead.
static CONSTANT_WEIGHT_INPUTS: AtomicUsize = AtomicUsize::new(0);

/// Number of node inputs reported to kernels as constant since process start.
pub fn constant_weight_inputs() -> usize {
    CONSTANT_WEIGHT_INPUTS.load(Ordering::Relaxed)
}

/// Resets the constant-weight-input counter to zero.
pub fn reset_constant_weight_inputs() {
    CONSTANT_WEIGHT_INPUTS.store(0, Ordering::Relaxed);
}

use crate::compute::ExportedComputeInfo;
use crate::graph_reader::OutboundGraphReader;
use crate::status::{fail_status, invalid_arg_status, ok_status};

// ─── Kernel registry entry type ─────────────────────────────────────────────

/// Describes a single operator kernel for ORT's `GetKernelRegistry` type-constraint
/// advertisement. Sourced from the Rust EP's real registry — do not hand-maintain.
#[derive(Clone, Debug)]
pub struct KernelRegistryEntry {
    /// ONNX operator type (e.g. `"Add"`, `"MatMul"`).
    pub op_type: &'static str,
    /// ONNX domain (empty string = default `ai.onnx`; or `"com.microsoft"` etc.).
    pub domain: &'static str,
    /// Starting opset version that is supported.
    pub since_version: i32,
    /// Ending opset version (inclusive). Set equal to `since_version` for single version.
    pub end_version: i32,
    /// Supported element types for the `"T"` type-constraint parameter.
    /// Import from `kernel_ctx::CPU_EP_SUPPORTED_DTYPES` to keep in sync.
    pub supported_dtypes: &'static [DataType],
    /// Per-input-slot dtype constraints, for ops whose edges are not uniform.
    ///
    /// `supported_dtypes` is a union, so on a mixed-dtype op it admits
    /// combinations no kernel accepts — a `MatMulNBits` with `float16`
    /// `zero_points` passes because both `float16` and `uint8` are somewhere in
    /// the union. Each `(slot, dtypes)` entry here overrides the union for that
    /// input position; unlisted and absent inputs keep the union rule. Empty
    /// means "the union is exact", which is true for every uniform op.
    pub input_dtype_constraints: &'static [(usize, &'static [DataType])],
    /// Per-output-slot dtype constraints for mixed-dtype ops.
    ///
    /// Each listed output position overrides `supported_dtypes`, exactly like
    /// `input_dtype_constraints`. This keeps capability admission aligned with
    /// kernels whose outputs have a narrower contract than their input union.
    pub output_dtype_constraints: &'static [(usize, &'static [DataType])],
}

/// Exclude an operator starting at a particular schema revision (inclusive).
#[derive(Clone, Copy, Debug)]
pub struct OperatorExclusion {
    pub domain: &'static str,
    pub op_type: &'static str,
    /// Zero excludes every revision.
    pub since_version: u32,
}

pub type OperatorExclusions = &'static [OperatorExclusion];

/// Tensor-state convolution with dilated history is currently standalone only.
pub const STANDALONE_CAUSAL_CONV: OperatorExclusions = &[OperatorExclusion {
    domain: "",
    op_type: "CausalConvWithState",
    since_version: 29,
}];

/// Native RNN support is standalone-only; ORT retains its existing RNN placement.
pub const STANDALONE_RNN_EXCLUSION: OperatorExclusions = &[OperatorExclusion {
    domain: "",
    op_type: "RNN",
    since_version: 0,
}];

/// Apply both standalone-only rules with a single factory update.
pub const STANDALONE_CAUSAL_CONV_AND_RNN: OperatorExclusions =
    &[STANDALONE_CAUSAL_CONV[0], STANDALONE_RNN_EXCLUSION[0]];

/// Native RNG needs node-owned run state, which the ORT plugin does not bind.
pub const NATIVE_RANDOM_EXCLUSIONS: OperatorExclusions = &{
    use nxrt_ep_api::random::OPS;
    let mut rules = [OperatorExclusion {
        domain: "",
        op_type: "",
        since_version: 0,
    }; OPS.len()];
    let mut i = 0;
    while i < OPS.len() {
        rules[i].op_type = OPS[i];
        i += 1;
    }
    rules
};

/// Apply the CPU and CUDA factory exclusions together; updates replace the slice.
pub const STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM: OperatorExclusions = &{
    let existing = STANDALONE_CAUSAL_CONV_AND_RNN;
    let mut rules =
        [existing[0]; STANDALONE_CAUSAL_CONV_AND_RNN.len() + NATIVE_RANDOM_EXCLUSIONS.len()];
    let mut i = 0;
    while i < existing.len() {
        rules[i] = existing[i];
        i += 1;
    }
    let mut j = 0;
    while j < NATIVE_RANDOM_EXCLUSIONS.len() {
        rules[i + j] = NATIVE_RANDOM_EXCLUSIONS[j];
        j += 1;
    }
    rules
};

/// Standalone kernel revisions not exposed by the shipped ORT factories.
pub const SHIPPED_ORT_EXCLUSIONS: OperatorExclusions = &{
    let existing = STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM;
    let mut rules = [OperatorExclusion {
        domain: "",
        op_type: "ReverseSequence",
        since_version: 0,
    }; STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM.len() + 2];
    let mut i = 0;
    while i < existing.len() {
        rules[i] = existing[i];
        i += 1;
    }
    // The Native binder owns the retained KV suffix and absolute positions;
    // ORT does not bind that private state/candidate-output contract.
    rules[i + 1] = OperatorExclusion {
        domain: "nxrt.internal",
        op_type: "CompactGroupQueryAttention",
        since_version: 0,
    };
    rules
};

/// Earliest excluded schema revision for the normalized operator name.
pub fn first_excluded_revision(
    exclusions: OperatorExclusions,
    domain: &str,
    op_type: &str,
) -> Option<u32> {
    let domain = nxrt_ir::normalize_domain(domain);
    exclusions
        .iter()
        .filter(|rule| nxrt_ir::normalize_domain(rule.domain) == domain && rule.op_type == op_type)
        .map(|rule| rule.since_version)
        .min()
}

pub(crate) fn excludes_schema_revision(
    exclusions: OperatorExclusions,
    node: &nxrt_ir::Node,
) -> bool {
    first_excluded_revision(exclusions, node.domain(), &node.op_type).is_some_and(|since| {
        // ORT's Node_GetSinceVersion is authoritative, not the graph import.
        node.version
            .is_none_or(|version| version <= 0 || version >= i64::from(since))
    })
}

/// A heap-allocated EP whose raw pointer is returned as `OrtEp*`.
///
/// The first field is `OrtEp` so the pointer can be cast directly.
#[repr(C)]
pub struct ExportedEp {
    /// The vtable ORT reads through the `OrtEp*` pointer.
    pub vtable: ort::OrtEp,
    /// The Rust EP instance (owned for CPU, shared for CUDA device EPs).
    pub ep: EpHandle,
    /// EP name kept alive for `GetName` callback.
    pub name_cstr: std::ffi::CString,
    /// ORT kernel registry built from [`KernelRegistryEntry`] slices.
    /// Remains valid for the lifetime of this EP (ORT requirement).
    /// `None` means the EP uses compile-only mode (no type-constraint metadata).
    pub kernel_registry: Option<OrtKernelRegistryHolder>,
    /// The same registry entries used to build `kernel_registry`, kept here so
    /// that `GetCapability` can dtype-filter claims against the same source of
    /// truth. Empty when no registry entries were provided.
    pub registry_entries: Vec<KernelRegistryEntry>,
    pub(crate) operator_exclusions: OperatorExclusions,
    /// Whether ORT places this EP's tensors in host-accessible memory, copied
    /// from the factory's `DeviceSupport::host_accessible` in `CreateEp`.
    ///
    /// `Compile` hands it to each [`ExportedComputeInfo`] so `Compute` can tell
    /// host placement from device placement without querying ORT per `Run`.
    /// Defaults to `false` ("assume device"), the conservative direction: an EP
    /// built by a path that does not set it keeps the full memory-info scan.
    pub host_accessible: bool,
    pub(crate) workspace_execution: Option<crate::workspace::OrderedWorkspace>,
    pub(crate) inventories_node_run_state: bool,
    pub(crate) device_initializer_ownership: crate::factory::DeviceInitializerOwnership,
    pub(crate) device_initializer_rewrites: bool,
    #[cfg(feature = "fusion-ablation")]
    pub(crate) device_fusion: Option<(
        nxrt_optimizer::ablation::Registration,
        nxrt_optimizer::ablation::Ablation,
    )>,
    pub(crate) staged_device_partitions: bool,
    pub(crate) device_region_proposals_only: bool,
}

/// Owns an `OrtKernelRegistry*` allocated via ORT's EP API.
///
/// Releases it on drop via `ReleaseKernelRegistry`.
#[derive(Debug)]
pub struct OrtKernelRegistryHolder {
    ptr: *mut ort::OrtKernelRegistry,
}

// SAFETY: The kernel registry is read-only after construction.
unsafe impl Send for OrtKernelRegistryHolder {}
unsafe impl Sync for OrtKernelRegistryHolder {}

impl Drop for OrtKernelRegistryHolder {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let api = crate::status::host_api();
        if api.is_null() {
            return;
        }
        let ep_api = unsafe {
            let Some(get_ep_api) = (*api).GetEpApi else {
                return;
            };
            get_ep_api()
        };
        if ep_api.is_null() {
            return;
        }
        if let Some(release) = unsafe { (*ep_api).ReleaseKernelRegistry } {
            unsafe { release(self.ptr) };
        }
    }
}

impl ExportedEp {
    fn device_lowering_source<'a>(
        &self,
        source: &'a nxrt_ir::Graph,
        shape_metadata: Option<&std::collections::HashMap<String, Arc<nxrt_ir::TensorData>>>,
    ) -> std::borrow::Cow<'a, nxrt_ir::Graph> {
        if let Some(metadata) = shape_metadata.filter(|metadata| !metadata.is_empty())
            && self.ep.with(|ep| {
                source.nodes().values().any(|node| {
                    ep.can_lower_with_owned_shape_operand(
                        node,
                        source.effective_opset(node).unwrap_or(0),
                    )
                })
            })
        {
            return crate::initializer_metadata::seed_metadata(source, metadata);
        }
        std::borrow::Cow::Borrowed(source)
    }

    fn lower_device_region(
        &self,
        source: &nxrt_ir::Graph,
        owned: &[nxrt_ir::ValueId],
    ) -> Result<Option<nxrt_ir::Graph>, String> {
        if self.host_accessible
            || self.staged_device_partitions
            || !self.inventories_node_run_state
            || self.device_initializer_ownership
                != crate::factory::DeviceInitializerOwnership::Governed
        {
            return Ok(None);
        }
        self.ep.with(|provider| {
            crate::compile_optimizer::lower_device_region(
                source,
                owned,
                provider,
                &self.registry_entries,
                self.operator_exclusions,
            )
        })
    }

    /// Wrap compiled kernel entries with this provider's lifetime, registered
    /// execution ordering and tensor placement. The compiler attaches optional
    /// routing and boundary-input staging before publishing the compute info.
    pub fn wrap_compiled_kernels(
        &self,
        entries: Vec<crate::compute::CompiledKernelEntry>,
    ) -> ExportedComputeInfo {
        let mut info = ExportedComputeInfo::new(entries, Some(self.ep.clone()));
        info.workspace_execution = self.workspace_execution.clone();
        info.set_host_accessible(self.host_accessible);
        if self.inventories_node_run_state {
            info.inventory_node_run_state();
        }
        info
    }

    pub fn new(ep: Box<dyn ExecutionProvider>) -> Self {
        Self::new_with_registry(ep, None)
    }

    /// Construct with an optional pre-built kernel registry.
    ///
    /// When `registry` is `Some`, ORT uses its type constraints to validate
    /// node→EP routing (enables f16/bf16). When `None`, the EP is compile-only
    /// and ORT assumes all types are handled (per header: "If set to NULL, ORT
    /// assumes the EP compiles nodes").
    pub fn new_with_registry(
        ep: Box<dyn ExecutionProvider>,
        registry: Option<OrtKernelRegistryHolder>,
    ) -> Self {
        Self::new_with_registry_and_entries(ep, registry, Vec::new())
    }

    /// Construct with an optional pre-built kernel registry AND the source
    /// entries for dtype-aware claim filtering in `GetCapability`.
    ///
    /// `entries` are the same descriptors used to build `registry`. Keeping
    /// them here ensures the claim predicate and the advertised type constraints
    /// agree **by construction** — no independently maintained list to drift.
    pub fn new_with_registry_and_entries(
        ep: Box<dyn ExecutionProvider>,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        let name = ep.name().to_string();
        Self::from_handle(
            EpHandle::Owned(Arc::new(OwnedEp::new(ep))),
            &name,
            registry,
            entries,
        )
    }

    /// Construct an `ExportedEp` that reuses a *shared* EP (device/CUDA path).
    ///
    /// The shared EP is the same instance the factory hands to its allocator,
    /// stream, and data-transfer, so a graph compiled here allocates and runs
    /// on the exact context ORT already uses for memory transfers.
    pub fn new_shared(
        ep: Arc<Mutex<Box<dyn ExecutionProvider + Send>>>,
        name: &str,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        Self::from_handle(EpHandle::Shared(ep), name, registry, entries)
    }

    fn from_handle(
        ep: EpHandle,
        name: &str,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        let name_cstr = std::ffi::CString::new(name)
            .unwrap_or_else(|_| std::ffi::CString::new("nxrt_ep").unwrap());
        let has_registry = registry.is_some();
        Self {
            vtable: ort::OrtEp {
                ort_version_supported: ort::ORT_API_VERSION,
                GetName: Some(ep_get_name),
                GetCapability: Some(ep_get_capability),
                Compile: Some(ep_compile),
                ReleaseNodeComputeInfos: Some(ep_release_node_compute_infos),
                GetKernelRegistry: if has_registry {
                    Some(ep_get_kernel_registry)
                } else {
                    None
                },
                GetPreferredDataLayout: None,
                ShouldConvertDataLayoutForOp: None,
                SetDynamicOptions: None,
                OnRunStart: None,
                OnRunEnd: None,
                CreateAllocator: None,
                CreateSyncStreamForDevice: None,
                GetCompiledModelCompatibilityInfo: None,
                ..Default::default()
            },
            ep,
            name_cstr,
            kernel_registry: registry,
            registry_entries: entries,
            operator_exclusions: &[],
            host_accessible: false,
            workspace_execution: None,
            device_initializer_ownership: crate::factory::DeviceInitializerOwnership::None,
            device_initializer_rewrites: false,
            #[cfg(feature = "fusion-ablation")]
            device_fusion: None,
            inventories_node_run_state: false,
            staged_device_partitions: false,
            device_region_proposals_only: false,
        }
    }
}

// ─── OrtEp callbacks ────────────────────────────────────────────────────────

/// GetName: return the EP name as a C string.
unsafe extern "C" fn ep_get_name(ep: *const ort::OrtEp) -> *const std::ffi::c_char {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ep.is_null() {
            return c"unknown".as_ptr();
        }
        let exported = unsafe { &*(ep.cast::<ExportedEp>()) };
        exported.name_cstr.as_ptr()
    }));
    result.unwrap_or(c"unknown".as_ptr())
}

// ─── OrtEp callbacks ────────────────────────────────────────────────────────

/// GetCapability: read ORT's graph, ask our EP which nodes it supports, report
/// via `OrtEpApi.EpGraphSupportInfo_AddNodesToFuse`.
unsafe extern "C" fn ep_get_capability(
    ep: *mut ort::OrtEp,
    graph: *const ort::OrtGraph,
    support: *mut ort::OrtEpGraphSupportInfo,
) -> *mut ort::OrtStatus {
    GET_CAPABILITY_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        ep_get_capability_inner(ep, graph, support)
    }));
    result.unwrap_or_else(|_| fail_status("GetCapability: internal panic"))
}

mod capability;
use capability::*;

mod eligibility;
pub(crate) use eligibility::*;

mod compile;
use compile::*;

mod operands;
pub(super) use operands::*;

/// Release compiled kernel infos.
unsafe extern "C" fn ep_release_node_compute_infos(
    _ep: *mut ort::OrtEp,
    infos: *mut *mut ort::OrtNodeComputeInfo,
    count: usize,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if infos.is_null() {
            return;
        }
        for i in 0..count {
            let ptr = unsafe { *infos.add(i) };
            if !ptr.is_null() {
                unsafe { drop(Box::from_raw(ptr.cast::<ExportedComputeInfo>())) };
            }
        }
    }));
}

/// Free already-written `out_infos[0..written]` and null them out on compile
/// failure. This is safe under both possible ORT behaviors on a failed Compile:
///
/// 1. ORT calls `ReleaseNodeComputeInfos` on the partial array → all slots are
///    null → no double-free (our release callback skips nulls).
/// 2. ORT does NOT call `ReleaseNodeComputeInfos` → no leak because we freed.
///
/// Evidence: ORT header lines 2179 ("ORT calls ReleaseNodeComputeInfos() to
/// release multiple instances in a batch") and 2203–2207 do NOT specify whether
/// this applies on Compile failure. This cleanup-and-null strategy is safe under
/// both interpretations.
fn cleanup_partial_infos(out_infos: *mut *mut ort::OrtNodeComputeInfo, written: usize) {
    for j in 0..written {
        let ptr = unsafe { *out_infos.add(j) };
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr.cast::<ExportedComputeInfo>())) };
            unsafe { *out_infos.add(j) = ptr::null_mut() };
        }
    }
}

mod registry;
pub use registry::*;

#[cfg(test)]
mod tests;
