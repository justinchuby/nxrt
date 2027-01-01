//! Native nxrt adapter for the engine's existing decode loop.

use crate::logits_batch::{LogitsBatch, LogitsRow};

use crate::config::{GenerateOptions, GenerateResult, GenerateTokenCallback, SessionId};
use crate::decode::DecodeBackend;
use crate::decode_loop::{DecodeLoopBackend, DecodeLoopState, PreparedPrompt};
use crate::logits::{ProcessorChain, TokenId};
use crate::pipeline::generation::GenerationRequest;
use crate::sampling::sample_greedy;
use anyhow::{Context, bail};
use nxrt_ir::{DataType, DeviceType, Dim, SymbolId};
use nxrt_metadata::{DecoderAbi, KvOwnership, SequenceInputKind};
use nxrt_model_io::Tokenizer;
use nxrt_session::{
    CaptureDeclineReport, DecodePrecision, DeviceAllocationCounts, DeviceBindingTransferStats,
    DeviceBuffer, DeviceGraphCaptureResult, DeviceIoBinding, DevicePreference, InferenceSession,
    Tensor,
};
use nxrt_tracer::{Args, TraceContext, capture_rejected};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

mod workflow_plugins;
pub use workflow_plugins::{WorkflowPlugin, WorkflowPlugins};

/// Build a per-owner provider around the decoder's funded host executor.
/// The placement may share immutable programs, never mutable decoder state.
pub trait HostPlacement: std::any::Any + std::fmt::Debug + Send + Sync {
    /// Check the loaded component names before creating any owners.
    fn validate_components(&self, _names: &[&str]) -> anyhow::Result<()> {
        Ok(())
    }

    /// Prepare an independent graph owner. Static kernels can bind during
    /// session construction, before the optimized graph reaches commit.
    /// Return None to keep the requested component on the supplied CPU owner.
    fn for_component(
        &self,
        _name: &str,
        _scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Arc<dyn HostPlacement>>> {
        anyhow::bail!(
            "this Host placement only supports a decoder. Select a policy with independent component funding or omit Host placement"
        )
    }
    /// Bind named input or output axes on this component's private session.
    /// Returned by the owner from `for_component` or its worker policy.
    /// Other components may use the same port names with different extents.
    fn component_dimensions(&self) -> &[(String, usize, usize)] {
        &[]
    }

    fn attach(
        &self,
        cpu: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> anyhow::Result<(
        Arc<dyn nxrt_ep_api::ExecutionProvider>,
        Box<dyn HostPlacementRun>,
    )>;
}

pub(crate) fn attach_host_placement(
    policy: &dyn HostPlacement,
    cpu: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<(
    Arc<dyn nxrt_ep_api::ExecutionProvider>,
    Box<dyn HostPlacementRun>,
)> {
    let (provider, run) = policy.attach(cpu)?;
    let funding = scope.host_resource_funding()?;
    anyhow::ensure!(
        provider.device_id().is_host_accessible()
            && provider
                .host_payload_funding()
                .is_some_and(|proof| funding.matches_host_payload(&proof)),
        "provider '{}' must retain the supplied CPU owner and its Host allocation authority",
        provider.name()
    );
    Ok((provider, run))
}

/// A placement whose lifetime includes every execution using its reservations.
pub trait HostPlacementRun: Send + Sync {
    /// Offer the selected plugin for compilation of a pure program graph.
    fn program_plugin(&self) -> Option<Arc<nxrt_session::PluginExecutionProvider>> {
        None
    }

    /// Name of an attached component provider for placement diagnostics.
    fn component_provider_name(&self) -> Option<&str> {
        None
    }

    /// Reduce one dense FP32 row on its producing provider. Return the
    /// lowest maximal token, rejecting any nonfinite score. Decline with
    /// None if unavailable. Never modify the input or advance model state.
    fn greedy_token(&self, _logits: &nxrt_session::Tensor) -> anyhow::Result<Option<u32>> {
        Ok(None)
    }

    /// Optional shared occupancy for placements combining concurrent rows.
    fn active_decoders(&self) -> Option<&std::sync::atomic::AtomicUsize> {
        None
    }
    /// Successful cross-worker dispatches performed by this owner.
    fn paired_dispatches(&self) -> usize {
        0
    }

    /// Admit selected regions after optimization, before the first forward.
    fn commit(
        &self,
        graph: &nxrt_ir::Graph,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()>;
    /// Check the optimized graph before an adaptive trial. A Host route
    /// with no admitted work at this row count would only run fallback.
    fn has_prefill_work(&self, graph: &nxrt_ir::Graph, rows: NonZeroUsize) -> anyhow::Result<bool>;
    /// Freeze the primary owner's placement for independently loaded workers.
    fn worker_policy(&self) -> Arc<dyn HostPlacement>;
}

mod backend;
mod cpu;
pub(crate) use cpu::NativeCpuDecodeResult as VerifyForward;
pub(crate) use cpu::NativeCpuVerifyTail;
#[cfg(all(test, unix))]
pub(crate) use state_bindings::fixed_slot_tests::compact_hybrid_verify_fixture;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use state_bindings::fixed_slot_tests::compact_retained_verify_fixture;
mod bound_graph;
mod csa;
mod cuda;
mod cuda_policy;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use cuda::fail_cuda_fixed_completion;
mod device_sampler;
pub(crate) use device_sampler::verify::visit_prefixes;
mod external_kv;
pub(crate) use external_kv::ExternalKvLoop;
pub use external_kv::{NativeDecodeExtent, NativeExternalKvDecoder};
mod hidden;
mod io;
mod shared_state_pool;
pub(crate) mod split_prefill;
pub use split_prefill::{HostPrefill, PrefillCost, PrefillLoad, PrefillParticipant};
mod slot_batch;
#[cfg(test)]
mod state_binding_tests;
mod state_bindings;
pub(crate) use state_bindings::{
    FixedKvAccess, FixedStageSeed, MultiSlotAlias, fixed_kv_access, fixed_multi_slot_partition,
    fixed_stage_seeds,
};
mod connector;
mod tiered_prefix;
pub(crate) use tiered_prefix::{StagedPrefixBlock, TieredPrefixIdentity};
mod verify_traces;
use hidden::NativeConditioningOutputs;
pub(crate) use slot_batch::NativeSlotState;
mod contiguous_kv;
mod fixed_capacity_import;
mod kv_commit;
mod load;
mod paged_gqa;
pub use contiguous_kv::ContiguousKvStore;
mod paged_state;
pub use paged_state::{
    BoundPagedBatch, PagedBatchOutputs, PagedBundle, PagedChunk, PagedChunkOutcome, PagedForkCost,
    PagedHistory, PagedKvSession, PagedKvStep, PagedKvStore, PagedLayerStep, PagedLayers,
    PagedReplica, PagedRowOutputs, PagedStepResult, PagedStoreBusy, PendingPagedChunk,
    PendingPagedLayers, PendingPagedStep, RecoveredPrefix, ReplicaInput, ReplicaLayout,
    ReplicaRowGroup, ReplicaRowSession, ReplicaView, ReplicaWrites, SparsePagedLayers,
    StagedKvStep,
};
mod parameter_bindings;
mod prefix_window;
mod recovery;
pub use recovery::{RecoveryCuts, RecoveryPlan};
mod request_bindings;
pub(crate) mod resident;
pub(crate) mod sequence_state;
pub mod static_kv_dual;
pub use fixed_capacity_import::FixedCapacityHostDecoder;
pub(crate) use parameter_bindings::{
    NativeLowRankFactors, NativeParameterResolver, NativeParameterTarget,
};
pub(crate) use request_bindings::NativeParameterBindingCheckpoint;
pub use request_bindings::{
    NativeConditioningIdentity, NativeRequestBindingScope, NativeRequestBindings,
    NativeRequestInputValues,
};
pub use static_kv_dual::{
    StaticKvDualGraphConfig, StaticKvDualGraphDecoder, StaticKvDualStats, StaticKvModelSource,
};
pub(crate) mod node_state;
pub(crate) use node_state::NativeNodeState;
mod past_state;
use past_state::{NativePastMap, PendingPastMap};
mod snapshot_descriptors;
mod state_file;
mod stream_cursor;
pub(crate) use state_file::NativePastPortableLayout;
pub use state_file::NativeStateFileLimits;
pub(crate) use stream_cursor::{
    NativeGenerationCursor, NativeQuantumContinuation, PendingNativeQuantum, StreamPrompt,
};
mod tensor;
pub use csa::{
    CompressedStateLoadRefusal, CompressedStateTensorPhase, CompressedStateTransitionRefusal,
    compressed_state_map_lookups,
};
pub(crate) use tensor::host_tensors_for_session;
#[cfg(feature = "native-cuda")]
pub(crate) use tensor::recurrent_state_bytes_from_graph;
pub(crate) use tensor::{StochasticVerifyOutcome, sample_slice_f32, verify_draft_stochastic_f32};
#[cfg(test)]
mod hidden_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::state_coupled_hybrid_decoder;

#[cfg(all(test, feature = "native-cuda"))]
mod leverb_phase0_probe;

pub(crate) use backend::{NativeLoopAdapter, NativeLoopState};
use cpu::DecodeCpuKvState;
use cpu::*;
use cuda::DecodeCudaState;
use cuda::*;
pub use cuda::{CudaGraphDebugStats, CudaKvDebugStats, RaggedLogitsStep};

pub(crate) fn configured_cuda_kv_max_len() -> anyhow::Result<Option<usize>> {
    cuda_policy::cuda_kv_max_len_from_env()
}
use io::*;
pub(crate) use load::NativeDecodeLoadOptions;
pub use load::{NativeDecodeMetadataRefusal, native_cuda_provider_construction_attempts};
pub use paged_gqa::{
    GQA_PRESENT_ALLOCATIONS, PagedGqaConfig, flat_gqa_decode_step, gqa_present_allocations,
    paged_gqa_decode_step,
};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use tensor::*;

/// Process-global count of decode steps that took the Inc3c captured
/// per-step-input branch (as opposed to the eager owned branch). This is a test
/// instrumentation seam only: it lets a parity test prove *non-tautologically*
/// that enabling the flag genuinely routes the `inputs_embeds`/routed decode
/// step through the captured graph path instead of silently declining to eager.
/// The captured and eager branches are distinct functions, so a non-zero delta
/// here after a run with the flag on — and a zero delta with it off — is direct
/// evidence the intended path executed.
pub static NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES: AtomicU64 = AtomicU64::new(0);
/// Process-wide incremental prefill count for integration probes.
pub static NATIVE_SESSION_INCREMENTAL_PREFILL_TEST_HITS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    // Synchronous unit tests need exact deltas even when other sessions run in parallel.
    pub(crate) static LOCAL_INCREMENTAL_PREFILLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Device requested for a native decode session.
///
/// Defined outside this module so ungated code can name it; re-exported here so
/// every existing `native_decode::NativeDecodeDevice` path still resolves.
pub use crate::native_decode_device::NativeDecodeDevice;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeDecodeCudaOptions {
    pub kv_max_len: Option<usize>,
    pub metadata_max_len: Option<usize>,
    pub graph_capture: Option<bool>,
    pub weight_offload_enabled: Option<bool>,
    /// Whether live weight offload runs on the **stable virtual address** VMM
    /// paging path (issue #716). When `Some(true)`, every retained weight is
    /// served from a reserved-once device VA whose physical granules are
    /// mapped/unmapped underneath, so a captured CUDA graph that baked a weight
    /// pointer stays valid across evict→repage — which is what lets whole-step
    /// graph capture stay ON while offload is active. `Some(false)`/`None` means
    /// the pointer-unstable `alloc_raw`/`free_raw` path, so offload keeps forcing
    /// capture OFF as before.
    pub weight_offload_stable_va: Option<bool>,

    /// Persistent decode batch extent, i.e. how many sequences one fused forward
    /// advances (#750). `None` defers to `NXRT_NATIVE_DECODE_BATCH`, which
    /// itself defaults to `1`.
    ///
    /// This exists so batch-N can be *requested* rather than only enabled by an
    /// environment variable: `--max-batch N` on the server is a supported option
    /// that failed at startup because the capability was derived from a session
    /// nobody had asked to build in batch shape (#1064). An explicit value wins
    /// over the environment, so a caller who asks for a batch extent gets it or
    /// gets an error, never a silent 1.
    pub decode_batch: Option<usize>,
}

/// Stateful decoder-with-past adapter over the pure-Rust native runtime.
pub struct NativeDecodeSession {
    program_context: Option<crate::native_model_source::NativeExecutorContext>,
    target_verification: nxrt_metadata::TargetVerification,
    physical_output_origin: Arc<()>,
    cpu_owner_isolation: bool,
    /// The importer built a standalone token decoder, without authored
    /// producer graphs, auxiliary publication or workflow state.
    pub(crate) standalone_token_decoder: bool,
    semantic_payload_scope: Option<crate::ProcessorAllocationScope>,
    shared_state_allocator:
        Option<Arc<nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>>,
    shared_state_pool: Option<shared_state_pool::Pool>,
    shared_prefix_outputs: bool,
    device_sampler: Option<device_sampler::DeviceLogitsSampler>,
    prefill_progress: Option<crate::decode_loop::PrefillProgressScope>,
    kv_dirty_rows: usize,
    /// Explicit multi-slot interleaved continuous batch capacity requested on
    /// non-CUDA (CPU / Drift Metal / hybrid) decoders via `--max-batch N` /
    /// `EngineConfig.native_decode_batch`.
    requested_slot_batch: usize,
    session: InferenceSession,
    // Release reservations after the session and its bound programs.
    pub(crate) placement_run: Option<Box<dyn HostPlacementRun>>,
    prefill_worker: Option<Box<split_prefill::Worker>>,
    pub(crate) prefill_load: Option<Arc<PrefillParticipant>>,
    pub(crate) fixed_pipeline: Option<Box<crate::engine::fixed_stage::OnlinePipeline>>,
    resident_plan: Option<resident::ResidentPlan>,
    pub(crate) state_identity: Option<[u8; 32]>,
    // Pre-optimization identity, independent of EP-specific graph rewrites.
    pub(crate) fixed_prefix_identity: Option<[u8; 32]>,
    step_inputs: Vec<NativeStepInputBinding>,
    request_bindings: Option<NativeRequestBindings>,
    // These ports are factory-created alongside this exact lowered graph.
    // Their names alone never grant public routed-input override permission.
    parameter_inputs: Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    conditioning_identity: Option<NativeConditioningIdentity>,
    exact_source_ports: Vec<String>,
    logits: String,
    hidden_output: Option<String>,
    conditioning_outputs: Arc<[String]>,
    kv_inputs: Vec<String>,
    present_to_past: HashMap<String, String>,
    state_bindings: state_bindings::NativeStateBindings,
    compact_gqa: Vec<paged_gqa::CompactGqaBinding>,
    prefix_window: Option<prefix_window::Binding>,
    fixed_attention_context: Option<usize>,
    /// Resolved CSA/HCA record transitions whose growth axis is a
    /// backend-owned compressed-record cursor, not the token count.
    ///
    /// A growable KV cache present output has its sequence axis equal to the
    /// running token length (`past_len + tokens`), which the CPU decode path
    /// asserts to catch a mis-bound cache. A CompressedSparseAttention record
    /// buffer (`compressed_kv`, `index_key`) instead grows by roughly
    /// `tokens / compression_ratio` records — a cursor the op owns and the ABI
    /// declares is not inferable from the token count. These sets are classified
    /// from the canonical [`nxrt_metadata::StatePortRole`] and
    /// [`nxrt_metadata::CompressedRecordContract`] at load time (never from
    /// tensor shape).
    ///
    /// The plan owns one descriptor per property-typed input→output transition
    /// plus name indexes. Runtime validation, accounting, state reporting, and
    /// operation refusals all consume this same authority.
    compressed_state: csa::CompressedStatePlan,
    compressed_state_stats: CompressedStatePathStats,
    past: NativePastMap,
    cuda: Option<DecodeCudaState>,
    cpu_kv: Option<DecodeCpuKvState>,
    cpu_step_cache: cpu::CpuStepInputCache,
    trace: TraceContext,
    pub(crate) current_len: usize,
    last_conditioning: Option<NativeConditioningOutputs>,
    /// Bounded step-state traces captured during the most recent `2 <= S <= 12`
    /// verify forward for zero-replay partial acceptance rollback.
    last_verify_traces: Option<verify_traces::VerifyStepTraces>,
    /// Last committed row of `mtp_hidden_state` (`[streams * hidden]`) for GGUF MTP / DMTP.
    last_mtp_hidden: Option<Vec<f32>>,
    /// All committed rows `(row_count, flat_f32)` of `mtp_hidden_state` from the
    /// most recent prefill or verify forward (used to sync MTP sidecar KV).
    last_mtp_hidden_rows: Option<(usize, Vec<f32>)>,
    /// Last committed prefix rows `(row_count, flat_f32)` of `hidden_tap_features`
    /// for DFlash2 / DMTP / EAGLE-3.
    last_tap_features: Option<(usize, Vec<f32>)>,
    /// Cumulative zero-replay verify commits (diagnostic counter for tests & benchmarks).
    verify_trace_commits: u64,
    uses_decode_pool: bool,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    #[cfg(target_os = "macos")]
    retained_host_kv_allocator: Option<nxrt_session::HostTensorAllocator>,
    /// Coordinate rank of the `position_ids` input, derived from the graph's
    /// declared physical shape (`1` = conventional `[1, S]`; `N > 1` = multi-axis
    /// mrope `[N, 1, S]`). All position tensors this session builds honor it, so
    /// a rank-3 mrope decoder gets rank-3 coordinates while a rank-2 decoder is
    /// byte-identical to before.
    position_rank: usize,
    position_dtype: DataType,
    /// Inc-1b PR-2 decode-inline plan state. Graph-property gated: the sibling
    /// is built (and single-token decode steps routed to it) automatically iff
    /// the model's decode graph has an inlineable single-trip (extent==1)
    /// recurrent `Scan` that `inline_single_trip_scan_bodies` can lower. For a
    /// model with no such `Scan` this latches `Disabled` and every decode step
    /// uses today's Scan child-session executor unchanged (no sibling built).
    decode_inline: DecodeInlineState,
    /// Prompt tokens per prefill forward, from
    /// `model.runtime_configurable.chunked_prefill.chunk_size`.
    ///
    /// A prefill forward's activations scale with the number of tokens in it,
    /// while decode's do not. Feeding a whole prompt in one forward therefore
    /// makes peak device memory a function of prompt length: measured on a 30B
    /// INT4 model, a 469-token prompt peaked at 38 GiB and a 2757-token prompt
    /// at 72 GiB, which is the combined mapped ceiling on an 80 GiB card, after
    /// which unrelated requests began failing (#1362). Chunking bounds that peak
    /// at a constant independent of prompt length.
    ///
    /// The flat ORT pipeline has honored this metadata since it was introduced;
    /// this backend did not, so a model that declared `chunk_size` got chunked
    /// prefill on one backend and not the other. `None` preserves the old
    /// whole-prompt behaviour for models that declare nothing.
    prefill_chunk_size: Option<NonZeroUsize>,
    /// Optional interactive plugin/Metal prefill chunk cap applied only when
    /// `prefill_chunk_size` is `None` and clamped against long-context scratch
    /// caps so model metadata and 1M-context safety bounds are never bypassed.
    interactive_prefill_chunk_cap: Option<NonZeroUsize>,
    /// Whether this decoder's multi-row forwards may be padded on the query
    /// axis. Cleared the first time a padded forward comes back with fewer
    /// logits rows than it was given query rows: such a graph reduces the query
    /// axis internally, so its rows cannot be mapped back to input positions and
    /// padding would silently answer with a padded row.
    prefill_query_padding: bool,
    #[cfg(test)]
    fail_next_reset: bool,
    #[cfg(test)]
    panic_next_reset: bool,
    #[cfg(test)]
    fail_past_restores: usize,
    #[cfg(test)]
    panic_past_restores: bool,
    #[cfg(test)]
    fail_rewind_after: Option<usize>,
    // Last: imported maps/conditioning and executor backing release before grants.
    snapshot_funding: Option<NativeSnapshotFundingOwner>,
    #[cfg(feature = "native-cuda")]
    cuda_owner_recipe: Option<load::CudaOwnerLoadRecipe>,
    #[cfg(feature = "native-cuda")]
    cuda_owner_leases: Option<crate::engine::memory_plan::CudaOwnerLeases>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeStateOperation {
    Snapshot,
    Restore,
    Rollback,
    Rewind,
    Fork,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStateOperationRefusal {
    pub operation: NativeStateOperation,
    pub target_len: Option<usize>,
    pub state_inputs: Vec<String>,
}

impl std::fmt::Display for NativeStateOperationRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let operation = match self.operation {
            NativeStateOperation::Snapshot => "snapshot",
            NativeStateOperation::Restore => "restore",
            NativeStateOperation::Rollback => "rollback",
            NativeStateOperation::Rewind => "rewind",
            NativeStateOperation::Fork => "fork",
        };
        write!(
            formatter,
            "native compressed-attention state does not support {operation}"
        )?;
        if let Some(target) = self.target_len {
            write!(formatter, " to token length {target}")?;
        }
        write!(
            formatter,
            ": record cursors and partial compressor carries cannot be reconstructed at an \
             arbitrary token boundary; reset to zero is supported. State inputs: {:?}",
            self.state_inputs
        )
    }
}

impl std::error::Error for NativeStateOperationRefusal {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedRecordStateInfo {
    pub group: String,
    pub layer: usize,
    pub role: nxrt_metadata::StatePortRole,
    pub input: String,
    pub ratio: nxrt_metadata::CompressionRatio,
    pub dtype: DataType,
    pub batch: usize,
    pub records: usize,
    pub record_width_bytes: usize,
}

/// Deterministic process-local accounting for the host compressed-state path.
///
/// Each committed record output is one executor-allocated host tensor replacing
/// the corresponding past binding. The root PR deliberately exposes these
/// counts rather than implying device residency: a future device loader must
/// drive both fields to zero during warmed decode and use the session's device
/// allocation/transfer/synchronization counters for its positive proof.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressedStatePathStats {
    /// Canonical compressed-state manifest plans admitted at setup. This is one
    /// for an enabled plan and zero when compressed state is absent.
    pub manifest_lookups: u64,
    /// External state-source opens. The v1.8 native loader accepts no path/URI
    /// source, so supported plans keep this at zero.
    pub source_opens: u64,
    /// External state-source read operations.
    pub source_reads: u64,
    /// External state-source bytes read.
    pub source_bytes_read: u64,
    /// External state-source memory mappings.
    pub source_mmaps: u64,
    /// Hash-map probes made against the enabled compressed-state transition
    /// index. A disabled plan owns no index, so this remains exactly zero.
    pub state_map_lookups: u64,
    /// Successful typed record/carry contract validations.
    pub transitions_validated: u64,
    /// Host tensors allocated for compressed-state outputs.
    pub host_output_allocations: u64,
    /// Logical compressed-state output bytes materialized on the host.
    pub host_output_bytes: u64,
    /// Device allocations owned exclusively by compressed-state handling.
    pub device_allocations: u64,
    /// One-time device zero-fill operations used to initialize governed state.
    pub device_zero_fills: u64,
    /// Bytes initialized by one-time governed-state device zero fills.
    pub device_zero_fill_bytes: u64,
    /// Host-to-device copies requested by compressed-state handling.
    pub host_to_device_copies: u64,
    /// Device-to-host copies requested by compressed-state handling.
    pub device_to_host_copies: u64,
    /// Device-to-device copies requested by compressed-state handling.
    pub device_to_device_copies: u64,
    /// Host-visible device synchronizations requested by compressed-state handling.
    pub synchronizations: u64,
    /// Device events recorded solely for compressed-state setup or decode.
    pub device_events: u64,
    /// Compressed-state telemetry updates.
    pub telemetry_updates: u64,
    /// Metadata clones performed solely to serve compressed-state handling.
    pub metadata_clones: u64,
    /// Environment-variable reads performed solely to configure compressed state.
    pub environment_reads: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeSnapshotPurpose {
    /// An owned capture can be installed independently of the original tensors.
    Independent,
    /// Share the live past only within this operation (file write or rollback).
    Temporary,
    /// A same-decoder checkpoint can outlive the currently active history.
    Retained,
}

/// Complete Host state at a prefix or transaction boundary. Same-decoder
/// readers share completed, immutable tensors. Mutable bindings and node
/// state always have independent snapshots.
///
/// Host-native state includes the `past` tensor map and optional in-place CPU
/// KV bindings. The snapshot retains both, together with hidden conditioning,
/// so restoring a boundary restores executable state rather than just lengths.
/// Its input-conditioning identity follows that complete state. An active
/// request must match it; otherwise a later conditioned forward must bind its
/// own matching input owners before reuse. The snapshot does not retain those
/// potentially large input payloads merely to keep an address-based cache key.
pub(crate) struct NativePastSnapshot {
    node_states: Vec<node_state::NativeNodeState>,
    past: NativePastMap,
    len: usize,
    bytes: u64,
    last_conditioning: Option<NativeConditioningOutputs>,
    cpu_kv: Option<cpu::CpuKvSnapshot>,
    conditioning_identity: Option<NativeConditioningIdentity>,
    snapshot_descriptors: NativeSnapshotDescriptors,
    // Last: every parsed descriptor and payload owner precedes its grants.
    snapshot_funding: Option<NativeSnapshotFundingOwner>,
}

/// Complete same-decoder historical boundary. Its immutable Host past shares
/// the original map, tensor and funding owners; mutable CPU bindings and typed
/// kernel/RNG state remain independently captured. Restoration still validates
/// the complete state contract.
pub(crate) struct NativeReplayBoundary {
    state: NativePastSnapshot,
    // Inline references are funded by the complete enclosing anchor's actual
    // sizeof difference; both retain their original owner, not a new payload.
    physical_origin: Arc<()>,
    loaded_identity: Option<[u8; 32]>,
}
impl NativeReplayBoundary {
    pub(crate) fn state(&self) -> &NativePastSnapshot {
        &self.state
    }
    pub(crate) fn copied_reservation_bytes(&self) -> anyhow::Result<u64> {
        let shared = self.state.past.values().try_fold(0_u64, |sum, tensor| {
            sum.checked_add(u64::try_from(tensor.as_bytes().len())?)
                .context("Native replay shared past byte count overflows")
        })?;
        self.state
            .reservation_bytes()?
            .checked_sub(shared)
            .context("Native replay shared past exceeds its complete legacy payload inventory")
    }
}

#[derive(Clone)]
enum NativeSnapshotDescriptors {
    Intrinsic(Arc<crate::ProcessorExternalAdmission>),
    Imported { _funding: Arc<NativeReadFunding> },
}
impl NativeSnapshotDescriptors {
    fn bytes(&self) -> u64 {
        match self {
            Self::Intrinsic(owner) => owner.bytes(),
            Self::Imported { .. } => 0,
        }
    }
}

pub(crate) struct NativeReadFunding {
    publication: crate::native_file_publication::NativeFileReadLease,
    // This mandatory read-container allowance is not a replaceable capture quota.
    _container: Arc<nxrt_memory_governor::MemoryLease>,
    _canonical_metadata: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    _generated_metadata: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    _parsed_metadata: Arc<nxrt_memory_governor::MemoryLease>,
}
pub(crate) struct NativeSnapshotFunding {
    _legacy_snapshot_quota: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    // Shared imported backing keeps this single original read owner, never an
    // operation-history chain. Further read-quota reconciliation is explicit.
    _read: Option<Arc<NativeReadFunding>>,
}

/// Shared lifetime for the major snapshot lease and original imported backing.
/// Small Arc/wrapper overhead needs no separate capacity token.
#[derive(Clone)]
pub(crate) struct NativeSnapshotFundingOwner {
    backing: Arc<NativeSnapshotFunding>,
}
impl std::ops::Deref for NativeSnapshotFundingOwner {
    type Target = NativeSnapshotFunding;
    fn deref(&self) -> &Self::Target {
        &self.backing
    }
}
impl NativeSnapshotFundingOwner {
    fn imported(read: Arc<NativeReadFunding>) -> Self {
        Self {
            backing: Arc::new(NativeSnapshotFunding {
                _legacy_snapshot_quota: None,
                _read: Some(read),
            }),
        }
    }
}

impl NativePastSnapshot {
    /// Keep the major capture lease with the shared snapshot funding owner.
    pub(crate) fn retain_snapshot_lease(&mut self, lease: nxrt_memory_governor::MemoryLease) {
        let read = self
            .snapshot_funding
            .as_ref()
            .and_then(|funding| funding._read.clone());
        self.snapshot_funding = Some(NativeSnapshotFundingOwner {
            backing: Arc::new(NativeSnapshotFunding {
                _legacy_snapshot_quota: Some(Arc::new(lease)),
                _read: read,
            }),
        });
    }

    /// A restored decoder or another snapshot may still hold this quota.
    /// Imported backing and allocator grants have independent owners.
    pub(crate) fn exclusive_snapshot_quota(&self) -> u64 {
        self.snapshot_funding
            .as_ref()
            .filter(|owner| Arc::strong_count(&owner.backing) == 1)
            .and_then(|owner| owner._legacy_snapshot_quota.as_ref())
            .map_or(0, |lease| lease.bytes())
    }

    pub(crate) fn tensor_state_entries(&self) -> usize {
        self.past.len() + self.cpu_kv.as_ref().map_or(0, |state| state.entries.len())
    }
    pub(crate) fn semantic_state_entries(&self) -> usize {
        self.node_states.len()
    }
    pub(crate) fn hidden_state_elements(&self) -> usize {
        self.last_conditioning
            .as_ref()
            .map_or(0, |hidden| hidden.values().len())
    }
    pub(crate) fn conditioning_identity(&self) -> Option<NativeConditioningIdentity> {
        self.conditioning_identity
    }
    #[cfg(test)]
    pub(crate) fn shares_past_with(&self, decoder: &NativeDecodeSession) -> bool {
        self.past
            .version()
            .is_some_and(|v| v.matches(&decoder.past))
    }

    #[cfg(test)]
    pub(crate) fn snapshot_header_bytes(&self) -> u64 {
        self.snapshot_descriptors.bytes()
    }

    #[cfg(test)]
    pub(crate) fn host_contents(
        &self,
    ) -> std::collections::BTreeMap<String, (Vec<usize>, DataType, Vec<u8>)> {
        self.past
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    (
                        tensor.shape.clone(),
                        tensor.dtype,
                        tensor.as_bytes().to_vec(),
                    ),
                )
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn semantic_contents(&self) -> Vec<(String, Vec<u8>)> {
        self.node_states
            .iter()
            .map(|state| (state.schema.clone(), state.payload.to_vec()))
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn cpu_kv_snapshot(&self) -> Option<&cpu::CpuKvSnapshot> {
        self.cpu_kv.as_ref()
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Per-capsule payload plus its newly copied intrinsic descriptor owner.
    /// Shared imported metadata/legacy quotas are not unique process RSS.
    pub(crate) fn retained_bytes(&self) -> anyhow::Result<u64> {
        let past_descriptors = self.past.descriptor_bytes()?;
        self.bytes
            .checked_add(self.snapshot_descriptors.bytes())
            .and_then(|bytes| bytes.checked_add(past_descriptors))
            .context("Native retained payload/descriptor bytes overflow; reduce the retained state")
    }
    pub(crate) fn reservation_bytes(&self) -> anyhow::Result<u64> {
        let semantic = self.node_states.iter().try_fold(0_u64, |sum, state| {
            sum.checked_add(u64::try_from(state.payload.len())?)
                .context("Native semantic payload byte accounting overflow")
        })?;
        self.bytes
            .checked_sub(semantic)
            .context("Native semantic payload exceeds complete retained snapshot bytes")
    }
}

/// Pre-draft snapshot of native state that cannot be prefix-sliced.
///
/// Unlike [`NativePastSnapshot`] (which clones the whole host past for prefix
/// caching), this captures only destructive recurrent/conv bindings plus typed
/// compressed-attention record/carry groups. Dense KV remains prefix-sliceable.
/// Exactly one of `host` (host tensors keyed by past-input name) or
/// `device_scratch` (owned device bindings staged into scratch) indicates where the
/// captured state lives, depending on which decode backend produced it.
/// `len` is the committed length the snapshot was taken at, asserted against the
/// commit's `base_len`. Its conditioning must match both the materialized dense
/// KV and any active input scope: unlike a complete snapshot, partial carries
/// cannot establish a different conditioning context by themselves.
pub(crate) struct RecurrentStateSnapshot {
    len: usize,
    conditioning_identity: Option<NativeConditioningIdentity>,
    host: Option<NativePastMap>,
    /// Fixed zero-seeded KV tensors left exclusively owned in `self.past`
    /// during speculative verify so fixed KV keeps aliasing in place instead
    /// of copying out-of-place. On rollback, dirty rows past the committed
    /// boundary are zeroed in place.
    in_place_kv: Vec<(String, usize)>,
    /// CUDA fixed-state bindings staged by device→device copies. The snapshot
    /// owns the allocations and their exact providers, so dropping the handle
    /// submits every allocation to provider-fenced deferred release.
    device_scratch: Option<CudaFixedStateSnapshot>,
}

pub(crate) struct NativeCudaSessionBoundary {
    snapshot: RecurrentStateSnapshot,
    conditioning: NativeConditioningCheckpoint,
}

impl NativeCudaSessionBoundary {
    pub(crate) fn len(&self) -> usize {
        self.snapshot.len
    }
}

/// Exact logical owner of one materialized native decoder generation.
///
/// Session ids are never reused within an engine, while `generation` advances
/// when reset keeps the same public id but starts a clean conversation. The
/// pair prevents a stale snapshot or poison record from authorizing a later
/// generation of the same logical session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeLogicalStateIdentity {
    pub(crate) session_id: SessionId,
    pub(crate) generation: u64,
}

impl RecurrentStateSnapshot {
    #[cfg(test)]
    pub(crate) fn committed_len(&self) -> usize {
        self.len
    }
}

/// Opaque public handle wrapping a [`RecurrentStateSnapshot`], returned by
/// [`NativeDecodeSession::snapshot_recurrent_state_public`] so out-of-crate
/// diagnostics can restore recurrent/conv state around an eager verify forward
/// without exposing the snapshot internals.
pub struct NativeRecurrentSnapshot(RecurrentStateSnapshot);

#[derive(Debug)]
struct NativeStateRestoreTransactionError {
    primary: anyhow::Error,
    undo: Vec<anyhow::Error>,
}

impl std::fmt::Display for NativeStateRestoreTransactionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "native state rollback failed: {}", self.primary)?;
        if !self.undo.is_empty() {
            write!(formatter, "; restoring the pre-attempt state also failed")?;
            for (index, error) in self.undo.iter().enumerate() {
                write!(formatter, " [undo {index}: {error}]")?;
            }
            write!(
                formatter,
                "; the session is poisoned and refuses further dispatch"
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for NativeStateRestoreTransactionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.primary.as_ref())
    }
}

#[cfg(test)]
thread_local! {
    static HOST_FIXED_RESTORE_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct HostFixedRestoreFailureGuard;

#[cfg(test)]
impl Drop for HostFixedRestoreFailureGuard {
    fn drop(&mut self) {
        HOST_FIXED_RESTORE_FAILURE.set(None);
    }
}

#[cfg(test)]
fn fail_host_fixed_restore_at(index: usize) -> HostFixedRestoreFailureGuard {
    HOST_FIXED_RESTORE_FAILURE.set(Some(index));
    HostFixedRestoreFailureGuard
}

fn check_host_fixed_restore_stage(index: usize, name: &str) -> anyhow::Result<()> {
    #[cfg(test)]
    if HOST_FIXED_RESTORE_FAILURE.get() == Some(index) {
        bail!("injected host fixed-state restore failure at slot {index} ('{name}')");
    }
    let _ = (index, name);
    Ok(())
}

/// State of the Inc-1b PR-2 decode-specialized inlined-body plan for a session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecodeInlineState {
    /// Not yet probed (the sibling build is lazy, at first decode step).
    Untried,
    /// The model has no single-trip-eligible `Scan` (a dense / non-hybrid
    /// decoder): use the main (Scan child-session) executor for every step.
    Disabled,
    /// A decode-inline sibling executor is built; route single-token decode
    /// steps to it (extent≠1 steps still fall back to the main executor).
    Enabled,
}

/// Pure decision for whether a decode step routes to the decode-inline sibling
/// exec (Inc-1b PR-2/PR-3). Encapsulates guard #2: the decode-inline plan is a
/// single-iteration (scan-axis extent 1) specialization, so it is used only for
/// a single-token step and only when a sibling was actually built; every
/// multi-token (extent≠1) step falls back to the main Scan executor.
///
/// `has_eager_step_inputs` is the PR-3 scope-lock (Harry #588 rec #4): a decoder
/// with `inputs_embeds`/routed ports is never routed to the sibling regardless of
/// state/readiness/token-count, because those per-step ports are served by the
/// eager/captured step-input paths, not the token fast path the sibling
/// specializes. This keeps the author's stated scope locked by construction.
fn route_decode_inline_decision(
    state: DecodeInlineState,
    sibling_ready: bool,
    token_count: usize,
    has_eager_step_inputs: bool,
) -> bool {
    !has_eager_step_inputs
        && state == DecodeInlineState::Enabled
        && sibling_ready
        && token_count == 1
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeStepInputSource {
    TokenIds,
    InputsEmbeds,
    AttentionMask,
    PositionIds,
    LogitsIndices,
    ValidTokens,
    CacheWriteStart,
    CacheValidLength,
    Routed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NativeStepInputBinding {
    name: String,
    source: NativeStepInputSource,
    has_default: bool,
}

impl NativeDecodeSession {
    /// Load a decoder-with-past ONNX model on the requested native device.
    pub fn load(path: impl AsRef<Path>, device: NativeDecodeDevice) -> anyhow::Result<Self> {
        Self::load_with_cuda_options(path, device, NativeDecodeCudaOptions::default())
    }
}

mod batch_rows;
mod forward;
mod generation;
mod past_snapshot;
mod position_binding;
mod prefix_transfer;
mod recurrent_snapshot;
mod verify_commit;
impl NativeDecodeSession {
    pub(crate) fn is_cpu_executor(&self) -> bool {
        self.cpu_owner_isolation && self.session.device_id().device_type == DeviceType::Cpu
    }

    pub(crate) fn physical_output_origin(&self) -> &Arc<()> {
        &self.physical_output_origin
    }

    pub(crate) fn logits_output_name(&self) -> &str {
        &self.logits
    }
    /// Immutable graph actually compiled by the selected Native provider.
    /// Inspect fusion and placement before forwarding inputs without exposing
    /// mutable executor or weight ownership.
    pub fn compiled_graph(&self) -> &nxrt_ir::Graph {
        self.session.graph()
    }

    pub(crate) fn inference_session(&self) -> &InferenceSession {
        &self.session
    }

    pub(crate) fn bind_logical_state(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &mut self.cuda {
            cuda.bind_logical_state(identity)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_logical_state(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_logical_state(identity)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_logical_state_owner(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_logical_state_owner(identity)?;
        }
        Ok(())
    }

    pub(crate) fn owns_logical_state(&self, identity: NativeLogicalStateIdentity) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.owns_logical_state(identity))
    }

    #[cfg(test)]
    pub(crate) fn fail_past_restores_for_test(&mut self, count: usize) {
        self.fail_past_restores = count;
        self.panic_past_restores = false;
    }

    #[cfg(test)]
    pub(crate) fn panic_past_restores_for_test(&mut self, count: usize) {
        self.fail_past_restores = count;
        self.panic_past_restores = true;
    }

    #[cfg(test)]
    pub(crate) fn fail_next_reset_for_test(&mut self) {
        self.fail_next_reset = true;
        self.panic_next_reset = false;
    }

    #[cfg(test)]
    pub(crate) fn panic_next_reset_for_test(&mut self) {
        self.fail_next_reset = true;
        self.panic_next_reset = true;
    }

    #[cfg(test)]
    pub(crate) fn fail_rewind_after_for_test(&mut self, successful_rewinds: usize) {
        self.fail_rewind_after = Some(successful_rewinds);
    }

    #[cfg(test)]
    fn check_rewind_failure_for_test(&mut self) -> anyhow::Result<()> {
        if let Some(remaining) = self.fail_rewind_after.as_mut() {
            if *remaining == 0 {
                self.fail_rewind_after = None;
                bail!("injected native decoder rewind failure");
            }
            *remaining -= 1;
        }
        Ok(())
    }

    pub fn current_len(&self) -> usize {
        self.current_len
    }

    /// Actual graph-visible compressed-record extents currently carried by the
    /// CPU session. Empty before the first step or for a decoder without
    /// compressed-attention state.
    pub fn compressed_record_state(&self) -> anyhow::Result<Vec<CompressedRecordStateInfo>> {
        let mut state = Vec::with_capacity(self.compressed_state.len());
        for spec in self.compressed_state.records() {
            let Some(tensor) = self.past.get(&spec.input) else {
                continue;
            };
            let records = *tensor.shape.get(spec.sequence_axis).with_context(|| {
                format!(
                    "compressed state '{}' record axis {} is outside shape {:?}",
                    spec.input, spec.sequence_axis, tensor.shape
                )
            })?;
            state.push(CompressedRecordStateInfo {
                group: spec.group.clone(),
                layer: spec.layer,
                role: spec.role,
                input: spec.input.clone(),
                ratio: spec.ratio,
                dtype: tensor.dtype,
                batch: tensor.shape[0],
                records,
                record_width_bytes: spec.record_width_bytes,
            });
        }
        state.sort_by(|left, right| left.input.cmp(&right.input));
        Ok(state)
    }

    pub fn compressed_state_path_stats(&self) -> CompressedStatePathStats {
        CompressedStatePathStats {
            state_map_lookups: self.compressed_state.map_lookups(),
            ..self.compressed_state_stats
        }
    }

    pub fn kv_layer_count(&self) -> usize {
        let compressed_state_enabled = !self.compressed_state.is_empty();
        self.kv_inputs
            .iter()
            .filter(|name| !compressed_state_enabled || !self.compressed_state.contains_past(name))
            .filter(|name| {
                self.session
                    .inputs()
                    .iter()
                    .find(|meta| &meta.name == *name)
                    .is_some_and(|meta| !is_recurrent_state_shape(&meta.shape))
            })
            .count()
            / 2
    }

    /// Stage 2a (#750): run **one fused forward** over `token_ids.len()`
    /// independent single-token rows on the batch axis, with an **empty past**,
    /// returning one `[vocab]` logits row per batch row.
    ///
    /// This is the batch-N *input binding + fused forward* validated in isolation
    /// from the batched KV *layout* (stage 2b). Every row is a fresh length-1
    /// sequence at position 0: `input_ids [N,1]`, `attention_mask [N,1]`,
    /// `position_ids [N,1]` (or `[rank,N,1]` for multi-axis mrope) and empty
    /// `past_key_values.* [N, heads, 0, head_dim]`. Because the past is empty
    /// there is no KV row addressing to change, and the present-KV outputs are
    /// materialized and discarded. The rows are genuinely independent (no
    /// cross-row attention), so row `i` is byte-identical to a batch-1 forward of
    /// `token_ids[i]` — the guard `native_fused_batch_prefill_row_identical`
    /// asserts exactly this.
    ///
    /// The point being measured is **weight-streaming amortization**: the CUDA
    /// weight-offload residency is keyed purely by weight identity with no batch
    /// dimension, so this single forward pages each weight in at most once and
    /// emits `N` rows — `htod_bytes` is (near-)batch-invariant, so
    /// `htod_bytes / N` falls ~`1/N`.
    ///
    /// This is a stateless probe: it runs a plain eager `session.run` with owned
    /// inputs and does **not** touch the persistent decode state (`self.past`,
    /// `self.current_len`, the CUDA persistent bindings), so it never engages
    /// CUDA-graph capture (an eager forward is not captured) and leaves an
    /// in-progress decode untouched. Decoders with `inputs_embeds`/routed
    /// per-step ports are rejected — the probe only binds token ids.
    pub fn run_fused_batch_prefill(
        &mut self,
        token_ids: &[TokenId],
    ) -> anyhow::Result<LogitsBatch> {
        self.run_fused_batch_forward(token_ids, 0)
    }

    /// Stage 2b (#750): the stage 2a fused forward generalized to a **non-empty
    /// batched KV past** of `past_len` positions per row.
    ///
    /// Every row is a single new token at position `past_len` attending over
    /// `past_len` zero-seeded past-KV positions: `input_ids [N,1]`,
    /// `attention_mask [N, past_len + 1]` (all valid), `position_ids [N,1] =
    /// past_len` (or `[rank,N,1]` for mrope) and `past_key_values.* [N, heads,
    /// past_len, head_dim]`. Unlike stage 2a's empty past, this drives the ONNX
    /// attention **batch coupling across QKV / mask / past-KV** at `N > 1` with
    /// real past content — the coupling `persistent_state_shapes` pins to batch 1
    /// in the persistent decode path — and commits `N × past_len` of KV so the
    /// weight-residency reclaim under the elastic budget (#866) is observable as
    /// `htod_bytes_per_token` rising with `N` and `past_len`.
    ///
    /// Still a **stateless** probe: it never touches `self.past`,
    /// `self.current_len`, or the CUDA persistent bindings, so `cuda.rs` KV
    /// governance is untouched and CUDA-graph capture is not engaged (`past_len =
    /// 0` is byte-identical to [`run_fused_batch_prefill`]). Row `i` is
    /// byte-identical to a batch-1 forward of `token_ids[i]` at the same
    /// `past_len` (the rows are independent; zero past is identical per row).
    pub fn run_fused_batch_forward(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        if token_ids.is_empty() {
            bail!("run_fused_batch_forward requires at least one token");
        }
        self.check_fixed_attention_context(past_len, 1)?;
        let batch = token_ids.len();
        if self.has_eager_step_inputs() {
            bail!(
                "run_fused_batch_forward supports token-id decoders only; this decoder declares inputs_embeds/routed per-step ports"
            );
        }
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native decoder has no token input binding")?
            .to_owned();
        let mask_input = self
            .step_input_name(NativeStepInputSource::AttentionMask)
            .map(str::to_owned);
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);

        let allocator = tensor::host_tensors_for_session(&self.session)?;
        let mut owned: Vec<(String, Tensor)> = Vec::with_capacity(3 + self.kv_inputs.len());
        owned.push((
            token_input,
            tensor::i64_tensor_with(&allocator, vec![batch, 1], |index| {
                i64::from(token_ids[index])
            })?,
        ));
        if let Some(mask) = mask_input {
            let mask_len = past_len
                .checked_add(1)
                .context("native batched attention-mask length overflow")?;
            owned.push((
                mask,
                tensor::i64_tensor_with(&allocator, vec![batch, mask_len], |_| 1)?,
            ));
        }
        if let Some(position) = position_input {
            let pos = i64::try_from(past_len).context("past_len exceeds i64 range")?;
            let shape = if self.position_rank <= 1 {
                vec![batch, 1]
            } else {
                vec![self.position_rank, batch, 1]
            };
            owned.push((
                position.clone(),
                tensor::position_tensor_with(
                    &allocator,
                    shape,
                    self.position_dtype,
                    &position,
                    pos,
                    pos,
                    |_| pos,
                )?,
            ));
        }
        // Length-`past_len` batched past for every KV / recurrent-state input,
        // batch axis = N.
        for name in &self.kv_inputs {
            let logical_len = if self.compressed_state.is_empty() {
                past_len
            } else {
                self.compressed_state
                    .record_for_past(name)
                    .map(|spec| past_len / spec.ratio.tokens_per_record())
                    .unwrap_or(past_len)
            };
            let tensor = make_past_input_tensor_batched(&self.session, name, batch, logical_len)?;
            owned.push((name.clone(), tensor));
        }

        let bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let outputs = match self.session.run(&bindings) {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                bail!("native fused batch forward failed{diagnosis}: {error}");
            }
        };
        let logits = self
            .session
            .outputs()
            .iter()
            .zip(outputs)
            .find(|(meta, _)| meta.name == self.logits)
            .map(|(_, tensor)| tensor)
            .with_context(|| format!("native decoder omitted logits output '{}'", self.logits))?;
        let rows = tensor::extract_owned_batch_row_logits(
            logits,
            batch,
            &tensor::host_tensors_for_session(&self.session)?,
        )?;
        if rows.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native fused batch forward produced non-finite logits");
        }
        Ok(rows)
    }

    /// Rewind by prefix-slicing every carried host KV tensor.
    ///
    /// A CSA/HCA compressed-record cache cannot be prefix-sliced to an
    /// arbitrary non-zero token boundary (its cursor advances at the per-layer
    /// compression rate and its compressor carry is not reconstructible mid
    /// block), so a bare rewind to a non-zero length with CSA state present is
    /// a typed refusal rather than a silent corruption. `rewind(0)` (a full
    /// teardown via [`Self::reset`]) always clears it. Snapshot and rollback
    /// likewise refuse unless the declared group capabilities can support them.
    pub fn rewind(&mut self, target_len: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.has_resident_plan() || target_len == self.current_len,
            "trusted Device decoder cannot rewind resident state; reload the model"
        );
        self.session.ensure_original_host_arena().context("reset/rewind cannot reuse an active or poisoned historical storage owner; complete its original cleanup or reload the decoder")?;
        if target_len > 0
            && let Some(error) =
                self.compressed_state_refusal(NativeStateOperation::Rewind, Some(target_len))
        {
            return Err(error);
        }
        if target_len > 0
            && target_len < self.current_len
            && self.state_bindings.replacements().next().is_some()
        {
            bail!(
                "nonzero partial rewind cannot reconstruct whole replacement state; restore an exact state snapshot at that prefix or replay accepted tokens from a saved boundary"
            );
        }
        self.rewind_inner(target_len)
    }

    /// Return a `BoundGraph` sharing this session's immutable `WeightStore`
    /// with a sibling worker only when none of its external mappings carry a
    /// `ResourceDomain`-bound admission lease. Mappings governed by a
    /// `ResourceMappingAdmission` belong exclusively to this worker's domain
    /// and must be mapped independently under each sibling worker's domain.
    pub(crate) fn shareable_bound_model_source(
        &self,
    ) -> Option<crate::native_model_source::NativeModelSource> {
        // An adapted graph already has extra inputs and provider-private
        // consumers. Each sibling must bind overlays on the original graph.
        if !self.parameter_inputs.is_empty() {
            return None;
        }
        let weights = self.session.initializer_store();
        if weights
            .retained_external_mappings()
            .any(|mapping| mapping.admission_lease().is_some())
        {
            return None;
        }
        Some(crate::native_model_source::NativeModelSource::BoundGraph {
            graph: Box::new(self.session.graph().clone()),
            weights: Arc::clone(weights),
        })
    }

    pub fn reset(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.has_resident_plan() || self.current_len == 0,
            "trusted Device decoder cannot reset a committed conversation; reload the model"
        );
        self.session.ensure_original_host_arena().context("reset/rewind cannot reuse an active or poisoned historical storage owner; complete its original cleanup or reload the decoder")?;
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_reset) {
            assert!(
                !std::mem::take(&mut self.panic_next_reset),
                "injected native decoder reset panic"
            );
            bail!("injected native decoder reset failure");
        }
        if let Some(state) = &mut self.cuda {
            state.reset_generation(&mut self.session)?;
            self.current_len = 0;
            self.last_conditioning = None;
            return Ok(());
        }
        self.rewind(0)?;
        self.prefill_progress = None;
        self.last_verify_traces = None;
        self.last_mtp_hidden = None;
        self.last_mtp_hidden_rows = None;
        self.last_tap_features = None;
        if !self.uses_shared_outputs() {
            self.shared_state_pool = None;
        }
        self.cpu_step_cache.clear();
        Ok(())
    }

    fn make_empty_past(&self, name: &str) -> anyhow::Result<Tensor> {
        if let Some(binding) = self.state_bindings.get(name) {
            return binding
                .seed(&self.session, 1)
                .with_context(|| format!("materialize actual initial Native state '{name}'"));
        }
        make_empty_input_tensor(&self.session, name)
    }

    fn step_input_name(&self, source: NativeStepInputSource) -> Option<&str> {
        self.step_inputs
            .iter()
            .find(|binding| binding.source == source)
            .map(|binding| binding.name.as_str())
    }
}

/// Rows along a step input's sequence axis, when it has one.
///
/// A pipeline step input is laid out `[1, sequence, ...]` (e.g. `inputs_embeds`
/// is `[1, tokens, hidden]`). Anything else — a scalar, a rank-1 tensor, or a
/// batch dimension the decode path does not use — has no sequence axis to slice.
fn sequence_aligned_rows(tensor: &Tensor) -> Option<usize> {
    match tensor.shape.as_slice() {
        [1, sequence, ..] => Some(*sequence),
        _ => None,
    }
}

/// Take rows `[offset, offset + len)` of each step input's sequence axis.
///
/// The tensors are row-major and contiguous, so a row range is a contiguous byte
/// range; the slice is copied into a fresh tensor because the callee binds owned
/// inputs.
fn slice_step_inputs(
    step_inputs: &[(String, Tensor)],
    offset: usize,
    len: usize,
    allocator: &nxrt_session::HostTensorAllocator,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut sliced = Vec::with_capacity(step_inputs.len());
    for (port, tensor) in step_inputs {
        let rows = sequence_aligned_rows(tensor)
            .with_context(|| format!("step input '{port}' has no sequence axis to chunk"))?;
        if offset.checked_add(len).is_none_or(|end| end > rows) {
            bail!("step input '{port}' holds {rows} rows, cannot take {len} from offset {offset}");
        }
        let mut shape = tensor.shape.clone();
        shape[1] = len;
        let bytes = tensor.as_bytes();
        let row_bytes = if rows == 0 {
            0
        } else {
            bytes.len() / rows.max(1)
        };
        debug_assert_eq!(row_bytes * rows, bytes.len());
        let start = offset * row_bytes;
        let end = start + len * row_bytes;
        let slice = allocator
            .from_raw(tensor.dtype, shape, &bytes[start..end])
            .map_err(|error| anyhow::anyhow!("failed to slice step input '{port}': {error}"))?;
        sliced.push((port.clone(), slice));
    }
    Ok(sliced)
}

/// Scheduler admission is not a proof that all workspace has been reserved.
/// Exact deferred demands remain governed at eager dispatch, and failures use
/// the existing turn-abort path rather than becoming preparation success.
pub(crate) fn accept_eager_workspace_preparation(report: nxrt_session::WorkspacePreparationReport) {
    use nxrt_session::WorkspacePreparationReport;
    match report {
        WorkspacePreparationReport::Complete(known) => {
            tracing::debug!(
                persistent_bytes = known.persistent().capacity.minimum(),
                step_bytes = known.step().capacity.minimum(),
                "native metadata workspace bounds reserved"
            );
        }
        WorkspacePreparationReport::Deferred { known, pending } => {
            tracing::debug!(persistent_bytes = known.persistent().capacity.minimum(), step_bytes = known.step().capacity.minimum(),
                pending_nodes = ?pending, "native workspace preparation deferred; exact demands will be admitted at eager dispatch");
        }
    }
}

/// Whole-graph plugin sessions keep intermediate activations resident across layers.
/// live across the partition. Above 2560 prompt tokens (or at long fixed
/// contexts), chunk prefill so scratch stays bounded and below `i32::MAX`:
/// - Sparse-indexed QSA partitions eliminate the `[1, 1, chunk, ctx]` i32 bool
///   mask, leaving `[1, chunk, ctx/4]` f32 indexer scores (`chunk * ctx` bytes),
///   bounded to 512 MiB (`512` at 768K/1M, `1024` at 512K, `2048` at <=256K).
/// - Dense fixed-attention partitions retain the conservative 256 MiB dense
///   `[1, 1, chunk, ctx]` mask cap (`chunk * ctx * 4` bytes).
const DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE: usize = 2048;
const DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD: usize = 2560;
const DEFAULT_PLUGIN_DENSE_MASK_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_PLUGIN_INDEXER_SCRATCH_BYTES: usize = 512 * 1024 * 1024;

/// Canonical power-of-two chunk widths used to decompose variable-length
/// whole-graph plugin prompts when right-padded buckets are unavailable.
const PLUGIN_PREFILL_LADDER: &[usize] = &[2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 1];

/// Canonical right-padded prefill bucket widths (13 entries, <= `MAX_CACHED_PREFILL_SHAPES`).
/// Any prompt chunk up to `DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD` (2560) executes
/// in ONE GPU forward with at most 1.5x padding overhead and zero shader/pipeline
/// recompilation on unseen lengths.
const PLUGIN_PADDED_PREFILL_BUCKETS: &[usize] = &[
    16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560,
];

fn plugin_prefill_ladder_enabled() -> bool {
    std::env::var_os("NXRT_PREFILL_LADDER").is_none_or(|value| value != "0")
}

pub(super) fn padded_prefill_bucket(
    valid_len: usize,
    past_len: usize,
    fixed_attention_context: Option<usize>,
    cap: usize,
) -> Option<usize> {
    if valid_len <= 3 || valid_len > cap {
        return None;
    }
    let bucket = PLUGIN_PADDED_PREFILL_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= valid_len && b <= cap)?;
    if let Some(limit) = fixed_attention_context
        && past_len.saturating_add(bucket) > limit
    {
        return None;
    }
    Some(bucket)
}

fn decompose_prefill_ladder(mut remaining: usize, cap: usize) -> Vec<usize> {
    let mut plan = Vec::new();
    for &width in PLUGIN_PREFILL_LADDER {
        if width > cap {
            continue;
        }
        while remaining >= width {
            plan.push(width);
            remaining -= width;
        }
        if remaining == 0 {
            break;
        }
    }
    while remaining > 0 {
        let take = remaining.min(cap.max(1));
        plan.push(take);
        remaining -= take;
    }
    plan
}

fn plugin_prefill_cap(scratch: Option<usize>, interactive: Option<NonZeroUsize>) -> Option<usize> {
    scratch
        .into_iter()
        .chain(interactive.map(NonZeroUsize::get))
        .min()
}

fn plugin_prefill_scratch_cap(
    has_sparse_indexed_attention: bool,
    fixed_attention_context: Option<usize>,
) -> Option<usize> {
    if has_sparse_indexed_attention {
        fixed_attention_context
            .filter(|&ctx| ctx > 262_144)
            .map(|ctx| {
                // `[1, chunk, ctx / 4]` f32 indexer scores = `chunk * ctx` bytes.
                let rows = DEFAULT_PLUGIN_INDEXER_SCRATCH_BYTES / ctx.max(1);
                (rows.clamp(64, DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE) / 64) * 64
            })
    } else {
        fixed_attention_context
            .filter(|&ctx| ctx > 32_768)
            .map(|ctx| {
                // Dense `[1, 1, chunk, ctx]` i32 bool mask = `chunk * ctx * 4` bytes.
                let rows = DEFAULT_PLUGIN_DENSE_MASK_SCRATCH_BYTES / ctx.saturating_mul(4).max(1);
                (rows.clamp(64, DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE) / 64) * 64
            })
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prefill_chunk_plan(
    explicit: Option<NonZeroUsize>,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    can_pad_bucket: bool,
    is_historical_replay: bool,
    fixed_attention_context: Option<usize>,
    past_len: usize,
    prompt_len: usize,
) -> Option<Vec<usize>> {
    prefill_chunk_plan_with_interactive_cap(
        explicit,
        None,
        has_plugin_fused,
        has_sparse_indexed_attention,
        can_pad_bucket,
        is_historical_replay,
        fixed_attention_context,
        past_len,
        prompt_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_chunk_plan_with_interactive_cap(
    explicit: Option<NonZeroUsize>,
    interactive_cap: Option<NonZeroUsize>,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    can_pad_bucket: bool,
    is_historical_replay: bool,
    fixed_attention_context: Option<usize>,
    past_len: usize,
    prompt_len: usize,
) -> Option<Vec<usize>> {
    if prompt_len <= 1 {
        return None;
    }
    if let Some(chunk) = explicit.map(NonZeroUsize::get) {
        if prompt_len <= chunk {
            return None;
        }
        let mut plan = Vec::with_capacity(prompt_len.div_ceil(chunk));
        let mut remaining = prompt_len;
        while remaining > 0 {
            let take = remaining.min(chunk);
            plan.push(take);
            remaining -= take;
        }
        return Some(plan);
    }
    if !has_plugin_fused || is_historical_replay {
        return None;
    }
    let scratch_cap =
        plugin_prefill_scratch_cap(has_sparse_indexed_attention, fixed_attention_context);
    if plugin_prefill_ladder_enabled() {
        let effective_cap = plugin_prefill_cap(scratch_cap, interactive_cap);
        let cap = effective_cap.unwrap_or(DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE);
        if can_pad_bucket {
            let single_cap = effective_cap.unwrap_or(DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD);
            let mut plan = Vec::new();
            let mut remaining = prompt_len;
            let mut cursor = past_len;
            while remaining > single_cap {
                plan.push(cap);
                remaining -= cap;
                cursor = cursor.saturating_add(cap);
            }
            if remaining > 0 {
                if remaining <= 3 {
                    plan.extend(std::iter::repeat_n(1, remaining));
                } else if padded_prefill_bucket(
                    remaining,
                    cursor,
                    fixed_attention_context,
                    single_cap,
                )
                .is_some()
                {
                    plan.push(remaining);
                } else {
                    plan.extend(decompose_prefill_ladder(remaining, cap));
                }
            }
            return (plan.len() > 1).then_some(plan);
        }
        let plan = decompose_prefill_ladder(prompt_len, cap);
        return (plan.len() > 1).then_some(plan);
    }
    let chunk = match scratch_cap {
        Some(cap) => Some(cap),
        None if prompt_len > DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD => {
            Some(DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE)
        }
        None => None,
    }
    .filter(|&chunk| prompt_len > chunk)?;
    let mut plan = Vec::with_capacity(prompt_len.div_ceil(chunk));
    let mut remaining = prompt_len;
    while remaining > 0 {
        let take = remaining.min(chunk);
        plan.push(take);
        remaining -= take;
    }
    Some(plan)
}

#[cfg(test)]
mod prefill_chunk_tests;

#[cfg(test)]
mod owned_payload_tests;
#[cfg(test)]
mod plugin_integration_tests;

impl NativeDecodeSession {
    pub(crate) fn declare_target_verification(
        &mut self,
        verification: nxrt_metadata::TargetVerification,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.current_len() == 0,
            "cannot change target verification semantics after materialization; load the original package's declared capability before forwarding"
        );
        self.target_verification = verification;
        Ok(())
    }

    pub(crate) fn batch_verification_is_admitted(&mut self) -> anyhow::Result<bool> {
        Ok(
            self.target_verification == nxrt_metadata::TargetVerification::PrefixEquivalent
                && !self.has_semantic_node_state()?,
        )
    }

    pub(crate) fn gguf_mtp_target_is_admitted(&mut self) -> anyhow::Result<bool> {
        Ok(self.has_mtp_hidden_output()
            && (self.has_verify_trajectories() || self.supports_past_snapshots())
            && self.batch_verification_is_admitted()?)
    }
}

enum HostPastCheckpointState {
    Full(NativePastMap),
    /// Keeps `self.past` uniquely owned so fixed-slot zero-seeded KV tensors
    /// continue aliasing in place during append/streaming turns while non-aliased
    /// entries (e.g. recurrent/conv state) retain their exact prior owners for
    /// zero-allocation rollback.
    InPlaceAppend {
        saved_entries: HashMap<String, Arc<past_state::NativePastTensor>>,
        in_place_kv: Vec<(String, usize)>,
    },
}

/// Immutable Host map/tensor owners retained before a turn mutates physical
/// state. Restoring this proof never allocates a replacement past map under
/// pressure. Dense in-place CPU buffers preserve prefix rows independently.
pub(crate) struct NativeHostPastCheckpoint {
    state: HostPastCheckpointState,
    // Ordinary appends preserve the old rows. A tiered restore swaps banks
    // and retains the original bindings here until the turn commits.
    replaced_cpu: Option<Box<DecodeCpuKvState>>,
    origin: Arc<()>,
    len: usize,
    // A peer checkpoint brings its own funding. Keep the original grant
    // alive until the old map is either restored or released at commit.
    funding: Option<NativeSnapshotFundingOwner>,
}
impl NativeHostPastCheckpoint {
    /// A complete immutable map can undo a map exchange. A cursor or
    /// addresses into mutable bindings cannot undo overwritten rows.
    pub(crate) fn covers_map_replacement(&self, native: &NativeDecodeSession) -> bool {
        native.cpu_kv.is_none()
            && self.replaced_cpu.is_none()
            && Arc::ptr_eq(&self.origin, native.physical_output_origin())
            && self.len == native.current_len()
            && self
                .full_past()
                .and_then(NativePastMap::version)
                .is_some_and(|version| version.matches(&native.past))
    }

    pub(in crate::native_decode) fn full_past(&self) -> Option<&NativePastMap> {
        match &self.state {
            HostPastCheckpointState::Full(past) => Some(past),
            HostPastCheckpointState::InPlaceAppend { .. } => None,
        }
    }
}
impl NativeDecodeSession {
    pub(crate) fn capture_host_past_checkpoint(&self) -> Option<NativeHostPastCheckpoint> {
        if self.cuda.is_some() {
            return None;
        }
        let state = if self.has_plugin_fused
            && !self.has_request_static_inputs()
            && !self.has_eager_step_inputs()
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX
        {
            let mut saved_entries = HashMap::new();
            let mut in_place_kv = Vec::new();
            for (name, owner) in &self.past {
                let is_fixed_zero_kv = self
                    .state_bindings
                    .get(name)
                    .is_some_and(|binding| binding.can_checkpoint_rows(owner));
                if is_fixed_zero_kv {
                    in_place_kv.push((name.clone(), Arc::as_ptr(owner) as usize));
                } else {
                    saved_entries.insert(name.clone(), Arc::clone(owner));
                }
            }
            if in_place_kv.is_empty() {
                HostPastCheckpointState::Full(self.past.clone())
            } else {
                HostPastCheckpointState::InPlaceAppend {
                    saved_entries,
                    in_place_kv,
                }
            }
        } else {
            HostPastCheckpointState::Full(self.past.clone())
        };
        Some(NativeHostPastCheckpoint {
            state,
            replaced_cpu: None,
            origin: Arc::clone(&self.physical_output_origin),
            len: self.current_len,
            funding: self.snapshot_funding(),
        })
    }
    pub(crate) fn restore_host_past_checkpoint(
        &mut self,
        checkpoint: NativeHostPastCheckpoint,
    ) -> anyhow::Result<()> {
        use sequence_state::StateGroup as _;
        anyhow::ensure!(
            Arc::ptr_eq(&checkpoint.origin, &self.physical_output_origin) && self.cuda.is_none(),
            "Native Host past checkpoint belongs to another executor; retain its original physical owner"
        );
        match checkpoint.state {
            HostPastCheckpointState::Full(past) => {
                let past = past.prepare_restore(self)?;
                #[cfg(test)]
                self.check_rewind_failure_for_test()?;
                anyhow::ensure!(
                    checkpoint.len <= self.current_len,
                    "Native Host append rollback cannot restore forward from {} to {}; restore the complete original boundary",
                    self.current_len,
                    checkpoint.len
                );
                if let Some(original) = checkpoint.replaced_cpu {
                    self.cpu_kv = Some(*original);
                } else if let Some(cpu) = &mut self.cpu_kv {
                    cpu.set_logical_len(checkpoint.len)?;
                }
                self.past = past;
                self.snapshot_funding = checkpoint.funding;
                self.current_len = checkpoint.len;
                self.kv_dirty_rows = usize::MAX;
                Ok(())
            }
            HostPastCheckpointState::InPlaceAppend {
                saved_entries,
                in_place_kv,
            } => {
                #[cfg(test)]
                self.check_rewind_failure_for_test()?;
                anyhow::ensure!(
                    checkpoint.len <= self.current_len,
                    "Native Host append rollback cannot restore forward from {} to {}; restore the complete original boundary",
                    self.current_len,
                    checkpoint.len
                );
                let expected_count = saved_entries.len() + in_place_kv.len();
                anyhow::ensure!(
                    self.past.has_exclusive_entries() && self.past.len() == expected_count,
                    "Native Host in-place append rollback lost exclusive state ownership; restore the complete original boundary"
                );
                let dirty_rows = self.kv_dirty_rows;
                let entries = self.past.exclusive_entries().context(
                    "Native Host in-place append rollback requires exclusive past entries",
                )?;
                for name in saved_entries.keys() {
                    anyhow::ensure!(
                        entries.contains_key(name),
                        "Native Host in-place rollback missing saved state '{name}'"
                    );
                }
                Self::zero_in_place_kv_tail(
                    entries,
                    &in_place_kv,
                    checkpoint.len,
                    dirty_rows,
                    self.cpu_kv.as_mut(),
                )?;
                for (name, saved) in saved_entries {
                    entries.insert(name, saved);
                }
                self.current_len = checkpoint.len;
                self.kv_dirty_rows = checkpoint.len;
                Ok(())
            }
        }
    }
}

/// Read-only target features retained with their original allocator lifetime.
/// Prefix KV undo must restore this exact row owner too, not a later forward's
/// features or a replay-generated approximation.
#[derive(Clone)]
pub(crate) struct NativeConditioningCheckpoint {
    origin: Arc<()>,
    outputs: Option<NativeConditioningOutputs>,
}
impl NativeDecodeSession {
    pub(crate) fn capture_conditioning_checkpoint(&self) -> NativeConditioningCheckpoint {
        NativeConditioningCheckpoint {
            origin: self.physical_output_origin.clone(),
            outputs: self.last_conditioning.clone(),
        }
    }
    pub(crate) fn validate_conditioning_checkpoint(
        &self,
        checkpoint: &NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&checkpoint.origin, &self.physical_output_origin),
            "Native conditioning undo belongs to another decoder/provider; restore the actual owning executable boundary"
        );
        if let Some(outputs) = &checkpoint.outputs {
            anyhow::ensure!(
                outputs.names().as_ref() == self.conditioning_outputs.as_ref(),
                "Native conditioning undo binding inventory changed; reload the original target configuration before rollback"
            );
        }
        Ok(())
    }
    pub(crate) fn restore_conditioning_checkpoint(
        &mut self,
        checkpoint: &NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        use sequence_state::StateGroup as _;
        self.last_conditioning = checkpoint.prepare_restore(self)?;
        Ok(())
    }
}

impl NativeDecodeSession {
    pub(crate) fn named_program_sources(
        &self,
        component: &str,
    ) -> anyhow::Result<crate::pipeline::NativeProgramSources> {
        let context = self.program_context.clone().context(
            "this Native decoder has no recorded source load context for an independent program executor; load it through Engine::prepare_model_source and Engine::from_prepared")?;
        // The generic component constructor currently has the same complete
        // resource/placement contract for CPU. Other decoder placements have
        // additional offload/capture configuration and must not be guessed.
        anyhow::ensure!(
            matches!(&context.device, NativeDecodeDevice::Cpu),
            "hosted named-program source cannot reproduce this decoder placement {:?}; an admitted executor sibling must carry its complete device/offload context",
            context.device
        );
        Ok(crate::pipeline::NativeProgramSources::from_loaded_session(
            component,
            &self.session,
            context,
            self.semantic_payload_scope.clone(),
        ))
    }
}
pub(crate) use cpu::connected;
