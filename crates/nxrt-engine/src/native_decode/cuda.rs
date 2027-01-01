use super::bound_graph::{GraphPhase, Submission};
use super::*;
use nxrt_session::ProgramTarget;

pub(crate) use super::cuda_policy::{
    CudaDeviceMemorySnapshot, CudaKvCapacity, GraphCaptureDecision, GraphCaptureStructuralSafety,
    checked_shape_bytes, cuda_kv_capacity_exceeded_message, cuda_kv_max_len_from_env,
    prefill_query_width, resolve_cuda_kv_capacity, resolve_cuda_kv_layout,
    resolve_graph_capture_decision, widen_query_last, widen_query_seq,
};
#[cfg(test)]
pub(crate) use super::cuda_policy::{PREFILL_QUERY_WIDTH_STEPS, resolve_graph_capture_enabled};
use super::kv_commit::{self, KvBindingGeometry, KvCommitLayout};
use crate::config::resolve_native_decode_batch;

static CUDA_STATE_INSTANCE_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

mod kv_growth;
mod scratch;
#[cfg(test)]
mod tests;
mod verify_capture;

pub(crate) use kv_growth::cuda_device_memory_snapshot;
#[cfg(test)]
pub(crate) use kv_growth::kv_growth_byte_layout;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use kv_growth::{InPlaceCopyRoute, in_place_copy_route};
use kv_growth::{
    device_present_kv_view, native_cuda_device_barrier, native_cuda_memset_zero,
    read_aux_hidden_last_row,
};
#[cfg(all(test, feature = "native-cuda"))]
use scratch::CUDA_FIXED_COMPLETION_FAILURE;
pub(crate) use scratch::{
    CsaCarryBindingSpec, CsaRecordBindingSpec, CudaFixedStateSnapshot, OwnedCudaScratch,
};
use scratch::{
    CsaRecordLayout, CsaSelectedIndicesLayout, CudaCheckpointGeometry, CudaScratchJournalTelemetry,
    CudaScratchRole, CudaStateIdentity, CudaStateRestorePoison, check_cuda_fixed_restore_stage,
    check_cuda_fixed_undo_stage,
};
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use scratch::{
    CudaScratchJournalProbe, fail_cuda_fixed_completion, fail_cuda_fixed_restore_and_undo_at,
    fail_cuda_fixed_restore_at, fail_cuda_scratch_allocation_at,
};

/// Upper bound on the device-token-loop chain depth `k`, matching the scratch
/// token-log capacity. A small `k` keeps the host stop/EOS checks cheap (at most
/// `k - 1` speculatively-run replays are discarded when generation stops
/// mid-chain) while still amortizing the host token round-trip across the chain.
pub(crate) const DEVICE_TOKEN_LOOP_MAX_K: usize = 16;
/// Default chain depth when `NXRT_DEVICE_TOKEN_LOOP` is set to an enabling
/// value without an explicit count (e.g. `1`/`true`/`on`).
const DEVICE_TOKEN_LOOP_DEFAULT_K: usize = 4;

/// Parse the requested device-token-loop chain depth from
/// `NXRT_DEVICE_TOKEN_LOOP`. `0`/unset/`false`/`off` disable it; a bare
/// enabling value (`1`/`true`/`yes`/`on`) selects [`DEVICE_TOKEN_LOOP_DEFAULT_K`];
/// an explicit integer `>= 2` selects that depth, clamped to
/// [`DEVICE_TOKEN_LOOP_MAX_K`].
fn device_token_loop_k_from_env() -> usize {
    let Some(value) = std::env::var_os("NXRT_DEVICE_TOKEN_LOOP") else {
        return 0;
    };
    let value = value.to_string_lossy();
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "0" | "false" | "no" | "off" => 0,
        "1" | "true" | "yes" | "on" => DEVICE_TOKEN_LOOP_DEFAULT_K,
        other => match other.parse::<usize>() {
            Ok(0) => 0,
            Ok(1) => DEVICE_TOKEN_LOOP_DEFAULT_K,
            Ok(k) => k.min(DEVICE_TOKEN_LOOP_MAX_K),
            Err(_) => 0,
        },
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct StepOffloadSnapshot {
    materialize_ns: u64,
    htod_ns: u64,
    admit_sync_ns: u64,
    page_ins: u64,
    staging_fill_bytes: u64,
    staging_fill_regions: u64,
    staging_fill_calls: u64,
    materialize_fallback_calls: u64,
    htod_bytes: u64,
    vram_alloc_ns: u64,
    vram_free_ns: u64,
    vram_free_sync_ns: u64,
}

impl StepOffloadSnapshot {
    fn read() -> Self {
        #[cfg(feature = "native-cuda")]
        {
            let stats =
                nxrt_session::plugin_interop::cuda::loaded_cuda_offload_stats().unwrap_or_default();
            Self {
                materialize_ns: stats.materialize_ns,
                htod_ns: stats.htod_ns,
                admit_sync_ns: stats.admit_sync_ns,
                page_ins: stats.page_ins,
                staging_fill_bytes: stats.staging_fill_bytes,
                staging_fill_regions: stats.staging_fill_regions,
                staging_fill_calls: stats.staging_fill_calls,
                materialize_fallback_calls: stats.materialize_fallback_calls,
                htod_bytes: stats.htod_bytes,
                vram_alloc_ns: stats.vram_alloc_ns,
                vram_free_ns: stats.vram_free_ns,
                vram_free_sync_ns: stats.vram_free_sync_ns,
            }
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            Self::default()
        }
    }

    fn delta(self, before: Self) -> Self {
        Self {
            materialize_ns: self.materialize_ns.saturating_sub(before.materialize_ns),
            htod_ns: self.htod_ns.saturating_sub(before.htod_ns),
            admit_sync_ns: self.admit_sync_ns.saturating_sub(before.admit_sync_ns),
            page_ins: self.page_ins.saturating_sub(before.page_ins),
            staging_fill_bytes: self
                .staging_fill_bytes
                .saturating_sub(before.staging_fill_bytes),
            staging_fill_regions: self
                .staging_fill_regions
                .saturating_sub(before.staging_fill_regions),
            staging_fill_calls: self
                .staging_fill_calls
                .saturating_sub(before.staging_fill_calls),
            materialize_fallback_calls: self
                .materialize_fallback_calls
                .saturating_sub(before.materialize_fallback_calls),
            htod_bytes: self.htod_bytes.saturating_sub(before.htod_bytes),
            vram_alloc_ns: self.vram_alloc_ns.saturating_sub(before.vram_alloc_ns),
            vram_free_ns: self.vram_free_ns.saturating_sub(before.vram_free_ns),
            vram_free_sync_ns: self
                .vram_free_sync_ns
                .saturating_sub(before.vram_free_sync_ns),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CudaStepWallBreakdown {
    run_ms: f64,
    logits_read_ms: f64,
    capture_check_ms: f64,
    finite_check_ms: f64,
}

struct CudaStepProfile {
    past_len: usize,
    total_len: usize,
    before: StepOffloadSnapshot,
    start: std::time::Instant,
}

impl CudaStepProfile {
    fn begin(past_len: usize, total_len: usize) -> Option<Self> {
        if !nxrt_tracer::profile::probes().cuda_steps {
            return None;
        }
        // Phase accounting only. This deliberately does not switch on the
        // activation-memory planner, which used to come along with it: the
        // planner re-plans every activation on every run, so it taxed the very
        // decode steps this profiler exists to time. A caller that wants its
        // stats asks for them with `enable_activation_memory_plan_for_process`
        // or `NXRT_ACTIVATION_MEMORY_PLAN=1`.
        nxrt_session::diagnostics::enable_exec_phase_profile_for_process();
        nxrt_session::diagnostics::reset_exec_phase_profile();
        Some(Self {
            past_len,
            total_len,
            before: StepOffloadSnapshot::read(),
            start: std::time::Instant::now(),
        })
    }

    fn finish(self, path: &'static str, wall: CudaStepWallBreakdown) {
        let total_ms = self.start.elapsed().as_secs_f64() * 1_000.0;
        let delta = StepOffloadSnapshot::read().delta(self.before);
        let staging_ms = ns_to_ms(delta.materialize_ns);
        let h2d_ms = ns_to_ms(delta.htod_ns);
        let admit_sync_ms = ns_to_ms(delta.admit_sync_ns);
        let vram_alloc_ms = ns_to_ms(delta.vram_alloc_ns);
        let vram_free_ms = ns_to_ms(delta.vram_free_ns);
        let vram_free_sync_ms = ns_to_ms(delta.vram_free_sync_ns);
        let phase_stats = nxrt_session::diagnostics::exec_phase_stats();
        let phase_ms = |phase: &str| -> f64 {
            phase_stats
                .iter()
                .find_map(|(name, total_ns, _)| (*name == phase).then_some(*total_ns))
                .map(|ns| ns as f64 / 1_000_000.0)
                .unwrap_or(0.0)
        };
        let kernel_host_ms = phase_ms("exec_kernel.compute");
        let build_inputs_ms = phase_ms("exec_kernel.build_inputs");
        let build_inputs_attributed_ms =
            staging_ms + h2d_ms + admit_sync_ms + vram_alloc_ms + vram_free_ms + vram_free_sync_ms;
        let build_inputs_unattributed_ms = (build_inputs_ms - build_inputs_attributed_ms).max(0.0);
        let executor_other_ms = wall.run_ms - build_inputs_ms - kernel_host_ms;
        let run_unattributed_ms = build_inputs_unattributed_ms + executor_other_ms;
        let residual_ms = total_ms
            - staging_ms
            - h2d_ms
            - admit_sync_ms
            - vram_alloc_ms
            - vram_free_ms
            - vram_free_sync_ms
            - kernel_host_ms
            - build_inputs_unattributed_ms
            - executor_other_ms
            - wall.logits_read_ms
            - wall.capture_check_ms
            - wall.finite_check_ms;
        static HEADER: std::sync::Once = std::sync::Once::new();
        HEADER.call_once(|| {
            eprintln!(
                "[onnx-genai-cuda-step] path,past_len,total_len,total_ms,staging_fill_ms,h2d_copy_ms,kernel_host_dispatch_ms,admit_sync_ms,vram_alloc_ms,vram_free_ms,vram_free_sync_ms,build_inputs_unattributed_ms,executor_other_ms,run_unattributed_ms,logits_read_sync_ms,capture_check_ms,finite_check_ms,residual_ms,page_ins,staging_fill_bytes,staging_fill_regions,staging_fill_calls,materialize_fallback_calls,h2d_bytes"
            );
        });
        eprintln!(
            "[onnx-genai-cuda-step] {path},{},{},{total_ms:.3},{staging_ms:.3},{h2d_ms:.3},{kernel_host_ms:.3},{admit_sync_ms:.3},{vram_alloc_ms:.3},{vram_free_ms:.3},{vram_free_sync_ms:.3},{build_inputs_unattributed_ms:.3},{executor_other_ms:.3},{run_unattributed_ms:.3},{:.3},{:.3},{:.3},{residual_ms:.3},{},{},{},{},{},{}",
            self.past_len,
            self.total_len,
            wall.logits_read_ms,
            wall.capture_check_ms,
            wall.finite_check_ms,
            delta.page_ins,
            delta.staging_fill_bytes,
            delta.staging_fill_regions,
            delta.staging_fill_calls,
            delta.materialize_fallback_calls,
            delta.htod_bytes
        );
    }
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

/// Result of one [`NativeDecodeSession::leverb_phase0_capture_attempt`] call —
/// a THROWAWAY Lever-B Phase-0 probe (leverb-phase0), not part of any shipping
/// contract.
#[cfg(all(test, feature = "native-cuda"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct LeverBPhase0CaptureAttempt {
    /// Query rows in the attempted forward (`k_max` for M=K, `1` for M=1).
    pub rows: usize,
    /// Committed past length the forward attended.
    pub past_len: usize,
    /// Physical KV bucket (`max_len`) the capture was frozen to.
    pub bucket: usize,
    /// Whether `try_capture_with_device_bindings` instantiated a device graph.
    pub captured: bool,
    /// Installed captured segment count (`1` = whole-subgraph, `>=2` = seamed).
    pub segments: usize,
    /// Decline reason when not captured, or a note when captured-with-caveat.
    pub decline: Option<String>,
    /// Device (allocations, frees) observed across the capture run — Phase-0
    /// pass criterion (a) requires zero alloc/free inside the captured region.
    pub alloc_delta: Option<(u64, u64)>,
    /// Device (allocations, frees) observed across the Increment-0 pre-capture
    /// warm forward at the M=K shape (grows the capture-safe scratch arena so
    /// the captured region itself stays alloc-free). `None` for the raw Phase-0
    /// probe, which performs no warm pass.
    pub warm_alloc_delta: Option<(u64, u64)>,
    /// Per-replay wall (ns), GPU-inclusive (synchronized by a logits read).
    pub replay_walls_ns: Vec<u64>,
    /// Increment-0 only: a compact summary of the eager seam nodes that split a
    /// segmented M=K capture (`op_type[seam_reason] × count`), the root cause of
    /// a >1-segment capture that never reaches the whole-graph replay fast path.
    pub seam_summary: Option<String>,
    /// Captured-vs-eager token parity (only populated when the attempt is asked
    /// to `collect_parity` with real token inputs): the per-row greedy argmax of
    /// the EAGER pre-capture warm forward. Empty when parity was not collected.
    pub warm_argmax: Vec<i64>,
    /// Captured-vs-eager token parity: the per-row greedy argmax of the last
    /// CAPTURED-graph replay over the identical device bindings. Empty when
    /// parity was not collected. Compared against [`Self::warm_argmax`] this is
    /// the "captured M=K matches eager M=K" token-equality cell.
    pub replay_argmax: Vec<i64>,
    /// Whether the raw logits bytes of the eager warm forward and the captured
    /// replay were byte-for-byte identical (the strongest captured-vs-eager
    /// statement). `None` when parity was not collected or capture declined.
    pub logits_byte_identical: Option<bool>,
}

/// Per-row greedy argmax over a `[rows, vocab]` logits buffer of raw device
/// bytes. Supports the three logits dtypes the decoder emits (f32/f16/bf16). Ties
/// resolve to the lowest index (matching the decoder's argmax tie-break).
#[cfg(all(test, feature = "native-cuda"))]
fn logits_rows_argmax(bytes: &[u8], dtype: DataType, rows: usize, vocab: usize) -> Vec<i64> {
    let mut out = Vec::with_capacity(rows);
    let decode = |b: &[u8]| -> f32 {
        match dtype {
            DataType::Float16 => half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32(),
            DataType::BFloat16 => {
                let bits = (u32::from(u16::from_le_bytes([b[0], b[1]]))) << 16;
                f32::from_bits(bits)
            }
            _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        }
    };
    let width = match dtype {
        DataType::Float16 | DataType::BFloat16 => 2,
        _ => 4,
    };
    for row in 0..rows {
        let base = row * vocab * width;
        let mut best_idx: i64 = 0;
        let mut best_val = f32::NEG_INFINITY;
        for col in 0..vocab {
            let off = base + col * width;
            if off + width > bytes.len() {
                break;
            }
            let val = decode(&bytes[off..off + width]);
            if val > best_val {
                best_val = val;
                best_idx = col as i64;
            }
        }
        out.push(best_idx);
    }
    out
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaKvDebugStats {
    pub logical_len: usize,
    pub max_len: usize,
    pub kv_committed_len: usize,
    pub hard_max_len: usize,
    pub max_len_source: String,
    pub device_ptrs: Vec<usize>,
    pub kv_committed_bytes: usize,
    pub kv_physical_bytes_by_binding: Vec<usize>,
    pub kv_transfers: DeviceBindingTransferStats,
    pub kv_growth_events: u64,
    pub kv_growth_d2d_copy_bytes: u64,
    /// Successful single-token CUDA decode submissions. This counts eager
    /// warmup, capture execution, and graph replay exactly once each.
    pub cuda_decode_submissions: u64,
    pub csa_record_device_ptrs: Vec<usize>,
    pub csa_record_logical_shapes: Vec<Vec<usize>>,
    pub csa_record_physical_shapes: Vec<Vec<usize>>,
    pub csa_record_growth_events: u64,
    /// `true` when the KV bindings are stored seq-major (BSNH) and the binding
    /// layer accounts residency by the dense live-prefix rule; `false` for the
    /// default head-major (BNSH) flat-bucket accounting. Surfaced so the
    /// committed-bytes measurement can attribute a residency number to the
    /// layout that produced it.
    pub kv_layout_seq_major: bool,
    pub graph: CudaGraphDebugStats,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CudaGraphDebugStats {
    pub enabled: bool,
    pub captures: u64,
    pub replays: u64,
    pub fallbacks: u64,
    pub invalidations: u64,
    /// Number of KV-cache growth events that **kept** the captured graph instead
    /// of invalidating it, because the growth provably changed none of the
    /// captured graph's baked dependencies (seq-major fixed full-context stride:
    /// stable device pointers, unchanged physical shapes, capacity-independent
    /// addressing). Head-major and the legacy realloc path never keep — they are
    /// counted under `invalidations`. Surfaced so an operator can attribute why a
    /// graph survived a growth (#804-style named reporting).
    pub growth_keeps: u64,
    pub allocation_counts: DeviceAllocationCounts,
    /// Opt-in source attribution for eager allocations outside DeviceAllocator.
    pub raw_allocation_sites: Vec<nxrt_ep_api::RawDeviceAllocationSiteStats>,
    /// Named decode-level predicate that declined capture, whether before the
    /// first attempt or during the runtime capture audit.
    pub decline_reason: Option<String>,
    /// The most recent KV-growth capture decision (kept vs invalidated) with the
    /// named predicate that produced it, so an operator can see *why* a graph was
    /// kept or invalidated across a growth — a silent "kept" is as dangerous as a
    /// silent capture decline.
    pub growth_decision: Option<String>,
    /// Structured reasons from the most recent capture fallback.
    pub fallback_report: Option<CaptureDeclineReport>,
    /// Configured device-token-loop chain depth (`0` = disabled/not armed).
    pub device_token_loop_k: usize,
    /// Chained device-token-loop replays run this session (each advanced the
    /// device one token without a host argmax→next-token round-trip).
    pub device_token_loop_steps: u64,
    /// Verify-slot (fixed-M option-c MTP verify) CUDA-graph captures.
    pub verify_captures: u64,
    /// Verify-slot replays — the proof the M=K verify graph is reused across
    /// steps instead of recaptured every verify (the pre-#1650 replays=0 pin).
    pub verify_replays: u64,
    /// Verify forwards run eagerly after capture decline or pre-submit retirement.
    pub verify_fallbacks: u64,
    /// Verify recordings retired before submission or after completing a step.
    pub verify_invalidations: u64,
}

/// Result of a host-logits ragged batch step (stage 3b, #750): one `[vocab]` f32
/// row per batch slot plus the device→host transfer cost of reading them, so a
/// caller can report the D2H price of the host-logits sampler seam instead of
/// hiding it.
pub struct RaggedLogitsStep {
    /// Per-row host logits (`logits[r]` is row `r`'s `[vocab]` distribution).
    pub logits: Vec<Vec<f32>>,
    /// Bytes transferred device→host for this step's logits read.
    pub d2h_bytes: usize,
    /// Wall time of the logits device→host copy.
    pub d2h_time: std::time::Duration,
}

pub(crate) struct DecodeCudaState {
    /// Number of sequences the persistent decode bindings are shaped for (KV /
    /// mask / input / position / logits batch axis). **Constructor-fixed to `1`
    /// today** (stage 2b-impl-1, #750): the value is threaded through the shape
    /// and IO-binding layer so the batch extent is no longer a hard-coded `1`
    /// literal at those sites, but every current entry point still constructs
    /// the state at batch 1, so decode remains byte-identical. The token-writer,
    /// KV growth/commit geometry, device argmax and batch-symbol capture pinning
    /// that a real batch-N step also needs are owned by later increments
    /// (2b-impl-2..4) and are *not* generalized here.
    batch: usize,
    logical_len: usize,
    /// Per-row logical KV length (stage 3a, #750): `row_lens[r]` is the number of
    /// tokens sequence `r` has committed to its KV slice. In a *uniform* batch
    /// every entry equals `logical_len`; a *ragged* batch lets rows sit at
    /// genuinely different lengths (some admitted/advanced more than others). The
    /// per-row length drives that row's attention-mask window (which keys it may
    /// attend) and its `position_ids` value; the model derives each row's
    /// `seqlens_k` from its own mask window and writes present KV at its own
    /// offset, so a shared physical KV buffer carries rows of different lengths.
    /// `logical_len` remains the shared *physical* extent (`max(row_lens)`) used
    /// for capacity/KV-shape bookkeeping. Length `batch`, reset to `0` on
    /// `rewind(0)`.
    row_lens: Vec<usize>,
    /// Per-row admission state (stage 3b, #750). `row_active[r]` is `true` while
    /// row `r` holds a live sequence and `false` once it has been retired by
    /// [`Self::deactivate_row`] and is available for backfill by
    /// [`Self::assign_row`]. Every row starts `true` so the uniform/ragged batch
    /// entry points (which never call assign/deactivate) behave exactly as before
    /// — the whole batch is active from construction. Only the continuous-batch
    /// seam toggles this to swap a finished row's occupant mid-flight while its
    /// peers keep their captured graph. This is host-side bookkeeping; it changes
    /// no device binding shape, so toggling it never invalidates the captured
    /// decode graph.
    row_active: Vec<bool>,
    /// Current physical KV bucket for the native CUDA decode session. The hard
    /// maximum lives in `capacity.max_len`; this bucket grows on demand via the
    /// shared `nxrt_kv::kv_capacity_bucket` policy. Growth is a capture
    /// boundary: reallocation invalidates the old graph, then the normal
    /// warm-up/capture/replay state machine captures the new bucket.
    pub(crate) max_len: usize,
    pub(crate) bindings: Vec<DeviceIoBinding>,
    pub(crate) base_binding_count: usize,
    pub(crate) kv_binding_range: std::ops::Range<usize>,
    csa_record_binding_range: std::ops::Range<usize>,
    csa_record_layouts: Vec<CsaRecordLayout>,
    csa_selected_indices_layouts: Vec<CsaSelectedIndicesLayout>,
    csa_record_growth_events: u64,
    csa_initialization_fills: u64,
    csa_initialization_bytes: u64,
    /// Bindings for fixed-size recurrent/conv states (hybrid linear-attention
    /// `conv_state`/`recurrent_state`). Unlike growable KV — which is masked and
    /// tracked by `logical_len`, so stale slots are inert — these are wholesale
    /// rolling caches with no masking. They are zero-initialized once in `new()`;
    /// `rewind(0)` must re-zero them so a reused session starts every generation
    /// from the declared `init: zeros` state (see `rewind`). Empty for pure-KV
    /// decoders.
    pub(crate) fixed_state_binding_range: std::ops::Range<usize>,
    /// Set only when restoring the undo journal itself fails. A possibly mixed
    /// session must never dispatch or replay again.
    state_restore_poison: Option<CudaStateRestorePoison>,
    /// Exact physical decoder generation and optional logical owner.
    state_identity: CudaStateIdentity,
    scratch_journal_telemetry: Arc<CudaScratchJournalTelemetry>,
    pub(crate) auxiliary_binding_range: std::ops::Range<usize>,
    pub(crate) mask_binding: Option<usize>,
    pub(crate) input_ids_binding: usize,
    pub(crate) position_ids_binding: Option<usize>,
    pub(crate) logits_indices_binding: Option<usize>,
    /// Coordinate rank of the `position_ids` device binding (`1` = `[1, 1]`
    /// conventional; `N > 1` = `[N, 1, 1]` multi-axis mrope). The captured step
    /// writes `position_rank` copies of the current position, one per axis.
    position_rank: usize,
    /// Persistent per-step input bindings (embeds + routed ports) written each
    /// step then replayed by the captured decode graph (Inc3c). Empty unless the
    /// capture-step-inputs path is active.
    captured_step_inputs: Vec<CapturedStepInputBinding>,
    /// When `true`, single-token decode with `inputs_embeds`/routed ports writes
    /// those ports into their persistent bindings and drives the captured
    /// `run_bound_step` state machine (Inc3c) instead of the eager owned path.
    /// Gated by `NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS` (default off) and
    /// only enabled when graph capture is structurally available.
    capture_step_inputs: bool,
    logits_binding: usize,
    logits_shape: Vec<usize>,
    logits_dtype: DataType,
    greedy_result: DeviceIoBinding,
    pub(crate) graph_enabled: bool,
    /// `true` when the attention-mask binding exposes its *logical* valid length
    /// (not the padded physical capacity) to at least one consumer that is not a
    /// capacity-aware kernel — e.g. GLM-5.2's `indexer` arithmetic branch, which
    /// combines a logical-width score with the mask and would break if the mask
    /// leaked at physical `max_len`. When set, single-token decode must expose the
    /// mask at the growing logical length rather than freezing it to `max_len`,
    /// which also forfeits CUDA-graph capture (mirroring the eager prefill path).
    mask_exposes_logical: bool,
    /// `true` when the attention-mask binding, though it [`mask_exposes_logical`]
    /// for multi-token prefill, is *decode-freeze-safe*: on a single-token decode
    /// step its causal-window arithmetic saturates (`q_seq == 1`), so freezing the
    /// mask to physical `max_len` yields a byte-identical additive bias and keeps
    /// `logical == physical`, restoring CUDA-graph capture eligibility. Set for
    /// masks that feed only the additive causal-mask builder cone (e.g.
    /// DeepSeek-V2-Lite); clear for logical-width combiners like GLM-5.2's indexer.
    ///
    /// [`mask_exposes_logical`]: Self::mask_exposes_logical
    mask_decode_freeze_safe: bool,
    graph_phase: GraphPhase,
    /// Inc-1b PR-3: capture phase of the **decode-inline sibling** graph, tracked
    /// separately from `graph_phase` because the sibling executor owns its own
    /// capture schedule. Only advanced on the routed single-token decode path
    /// (a model with an inlineable single-trip `Scan`); `NeedsWarmup` and
    /// dormant otherwise.
    /// The sibling shares the main executor's EP (one graph slot + one latch), so
    /// this and `graph_phase` are never both past `NeedsWarmup` in one generation.
    inline_graph_phase: GraphPhase,
    graph_captures: u64,
    graph_replays: u64,
    graph_fallbacks: u64,
    graph_invalidations: u64,
    cuda_decode_submissions: u64,
    kv_growth_events: u64,
    workspace_growth: WorkspaceGrowth,
    kv_growth_d2d_copy_bytes: u64,
    /// Count of KV-growth events that kept the captured graph (seq-major
    /// fixed-stride commit-on-demand path). Mutually exclusive with the
    /// growth-attributable slice of `graph_invalidations`.
    graph_growth_keeps: u64,
    /// Highest committed KV sequence length, in tokens. For the seq-major
    /// fixed-stride path this is the commit high-water mark that advances on
    /// growth **without** changing the reported physical shape; for head-major
    /// and legacy realloc it tracks the reported physical capacity.
    kv_committed_len: usize,
    /// Named rationale for the most recent KV-growth capture decision.
    graph_growth_decision: Option<String>,
    pub(crate) capacity: CudaKvCapacity,
    /// The KV bindings reserve their full context address range while the CUDA
    /// VMM allocator maps only the token stripes reached so far.
    kv_commits_on_demand: bool,
    /// The physical KV-cache layout this session's bindings are stored in,
    /// resolved from [`DecoderAbi::kv_layout`] (absent = head-major, exactly
    /// the historical behavior). Consumed by the residency accounting and the
    /// commit-geometry decision so the binding layer is no longer layout-blind:
    /// seq-major's live prefix is one dense contiguous run, so its committed
    /// windows follow `ceil(live_bytes / granule)` rather than a flat bucket.
    kv_layout: KvCommitLayout,
    pub(crate) graph_decline_reason: Option<String>,
    pub(crate) graph_fallback_reason: Option<String>,
    pub(crate) graph_fallback_report: Option<CaptureDeclineReport>,
    /// Structural reasons, recorded at binding time, why one or more auxiliary
    /// graph outputs could not be persistently bound (an unresolved symbolic
    /// dimension that is not batch or query-seq). Non-empty here means CUDA
    /// graph capture was declined up front and the eager device path is in
    /// force for this generation. Empty when every auxiliary output was
    /// statically bindable.
    pub(crate) auxiliary_bind_declines: Vec<String>,
    /// When `false` (today's default), `NativeDecodeSession::rewind` invalidates
    /// the captured decode graph before rolling the device KV back — correct for
    /// the eager M=K verify path (option (b)), which captures nothing.
    ///
    /// When `true`, rewind performs a *contents-only* mutation (zero the mask
    /// tail + truncate the KV logical length) and **retains** the captured graph.
    /// This is the option (c) invariant: a single fixed-topology M=maxK graph
    /// whose device-binding pointers stay invariant while only buffer contents /
    /// logical shapes change across steps — exactly the data-driven mutation the
    /// captured graph already tolerates on the M=1 replay path. Kept dormant
    /// (default `false`) until WP4 graduates verify to the captured path.
    pub(crate) retain_graph_on_rewind: bool,
    /// **Dormant seam (default `false`).** When `true`, the captured M=1 decode
    /// graph would be retained across a speculative verify+commit cycle instead
    /// of being torn down twice per step (once by the eager M>1 verify forward,
    /// once by the commit rewind), the two invalidations that pin MTP at
    /// `replays=0` (empirically 30 verify + 21 rewind invalidations over 10
    /// verify steps).
    ///
    /// Kept OFF because enabling it is **not capture-safe** as-is: the eager M>1
    /// verify reserves a larger StepScoped `step_workspace` that is freed after
    /// the run, so a later M=1 replay reads the captured graph's now-stale
    /// workspace pointer and yields non-finite logits (GPU-verified; the finite
    /// guard catches it — no silent corruption). Retaining across the rewind
    /// alone, or across the verify alone, is safe but useless (the other site
    /// still tears the graph down, so `replays` stays 0); retaining across both —
    /// the only config that actually replays — is what corrupts. A real speedup
    /// requires the M=K verify itself captured into a fixed-shape replayable
    /// graph with a pinned workspace (option-c padded verify capture), since the
    /// eager verify otherwise pays the full per-op launch overhead that graphed
    /// greedy avoids. See the decision note for the GPU evidence and plan.
    pub(crate) retain_decode_graph_across_spec: bool,
    /// Dormant option (c) scaffolding: the fixed query-row capacity (M=maxK) a
    /// padded single-capture verify graph would be captured at. `None` today —
    /// the eager verify path (option (b)) captures nothing. Set only by the
    /// dormant `configure_padded_verify_capture` switch (not on the hot path).
    #[cfg(test)]
    pub(crate) padded_query_capacity: Option<usize>,
    /// Device-resident token-feedback loop (opt-in via `NXRT_DEVICE_TOKEN_LOOP`).
    /// `0` disables it; `k > 0` chains `k` captured decode replays back-to-back
    /// with a device token-writer stitched between them, so the host leaves the
    /// per-step critical path and drains `k` selected token ids in one D2H read.
    /// Only armed when the topology is device-loopable (see `device_token_loop_ready`).
    device_token_loop_k: usize,
    /// `true` when the persistent-decode topology supports the device token loop:
    /// batch 1, graph capture engaged, the attention-mask frozen to physical
    /// `max_len` (not logical-exposed), an i64 `input_ids`/mask, and — when the
    /// model exposes a `position_ids` binding — a rank-1 i64 one. When `false`
    /// the loop stays off regardless of `device_token_loop_k`.
    device_token_loop_ready: bool,
    /// `true` when the model exposes a persistent `position_ids` binding that the
    /// device token-writer must advance each step; `false` when position is
    /// derived from the attention mask alone (no position binding — e.g. GLM-4),
    /// in which case the writer only folds the token id and mask bit.
    device_token_loop_write_position: bool,
    /// Scratch device binding for the token loop: `k` u32 token-log slots
    /// followed by one u32 capture-error accumulator word (index `k`). The
    /// device token-writer appends each step's selected token and ORs the shared
    /// capture-error word here; the host drains all `k + 1` words in one D2H per
    /// chain. `None` unless the loop is armed.
    device_token_loop_scratch: Option<DeviceIoBinding>,
    /// Count of device-token-loop chained replays actually run (each advances the
    /// device one token without a host round-trip). A diagnostics counter.
    device_token_loop_steps: u64,
    /// Option-c native MTP verify capture (WP4). `Some(M)` once the fixed
    /// verify width M = k+1 (num_speculative_tokens + 1) is configured; the
    /// padded verify bindings below are allocated at that width and the M=K
    /// verify forward captures into the main executor's Verify graph slot.
    /// `None` keeps the eager verify path (byte-identical legacy behavior).
    verify_width: Option<usize>,
    /// Capture phase of the fixed-M verify graph, driven independently of the
    /// M=1 `graph_phase`/`inline_graph_phase` because it lives in a *separate* EP
    /// graph slot (Verify) on the main executor. `NeedsWarmup` and dormant until
    /// `verify_width` is configured.
    verify_graph_phase: GraphPhase,
    /// Persistent padded `[1, M]` token-id binding for the verify forward. Its
    /// device pointer is stable across steps so the captured Verify graph replays
    /// against a fixed address. `None` until verify capture is configured.
    verify_token_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M]` position-ids binding for the verify forward
    /// (present only when the decoder declares a position input). Stable pointer.
    verify_position_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M, vocab]` logits binding for the verify forward.
    /// The production logits binding is single-token `[1, 1, vocab]`, so an M=K
    /// forward's `[1, M, vocab]` logits would materialize to host (vetoing
    /// capture); a device-resident padded binding lands them on-device with a
    /// stable pointer. `None` until configured.
    verify_logits_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M, ...]` bindings for every auxiliary graph output
    /// (e.g. the MTP hidden seed `hidden_states.63`), in `auxiliary_binding_range`
    /// order. An M=K forward produces `[1, M, ...]` aux outputs that do not fit
    /// the `[1, 1, ...]` decode aux bindings; without a padded device binding
    /// they materialize to host and veto capture. The verify discards these
    /// (the proposer reads its hidden seed from the M=1 base decode), but they
    /// must stay device-resident for the graph to be capturable. Empty until
    /// configured or when the decoder declares no auxiliary outputs.
    verify_aux_bindings: Vec<DeviceIoBinding>,
    /// Diagnostics: captures / replays of the fixed-M verify graph (the Verify
    /// slot), tracked separately from the Primary M=1 counters so both slots'
    /// reuse can be proven independently.
    verify_graph_captures: u64,
    verify_graph_replays: u64,
    verify_graph_fallbacks: u64,
    verify_graph_invalidations: u64,
}

pub(crate) struct DecodeCudaIo<'a> {
    pub(crate) input_ids: &'a str,
    /// Present only when the decoder's sequence source is `inputs_embeds` (a
    /// fused VLM decoder) rather than raw token ids. Carries the embed port
    /// name plus its element dtype and hidden width so the sequence device
    /// binding is allocated as a float `[1, 1, hidden]` embedding instead of an
    /// `Int64 [1, 1]` token id. `None` keeps the token-id path byte-identical.
    pub(crate) inputs_embeds: Option<CudaEmbedsBinding<'a>>,
    pub(crate) attention_mask: Option<&'a str>,
    pub(crate) position_ids: Option<&'a str>,
    pub(crate) logits_indices: Option<&'a str>,
    pub(crate) logits: &'a str,
    /// Routed non-KV step-input ports (Inc3c). Empty for a pure token-id or
    /// embeds-only decoder. Each becomes a persistent device binding so the
    /// Inc3c capture path can replay the step; the eager path (default) ignores
    /// these and re-binds owned inputs instead.
    pub(crate) routed: Vec<CudaRoutedBinding<'a>>,
}

/// Metadata for a CUDA `inputs_embeds` sequence input (Inc3a). The native CUDA
/// decoder receives one token's embedding per step as a routed host tensor and
/// binds it on-device, keeping the KV cache device-resident.
pub(crate) struct CudaEmbedsBinding<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DataType,
    pub(crate) hidden: usize,
}

/// Metadata for a persistent CUDA routed step-input binding (Inc3c capture). A
/// routed port (e.g. Gemma 3n's `per_layer_inputs`) that the decoder consumes
/// each step. The Inc3c capture path allocates a fixed `[1, 1, width]` device
/// binding (dynamic batch/sequence dims collapsed to 1) and writes the one-token
/// bytes into it each step — instead of re-binding a fresh owned input — so the
/// decode graph can be CUDA-graph captured and replayed.
pub(crate) struct CudaRoutedBinding<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DataType,
    /// Fixed device shape for a single decode step (dynamic dims collapsed to 1).
    pub(crate) shape: Vec<usize>,
}

/// A per-step input port with a persistent device binding written each step then
/// replayed by the captured decode graph (Inc3c): the `inputs_embeds` sequence
/// binding plus any routed ports. Position/token ids are generated (written via
/// [`DecodeCudaState::write_decode_inputs`]), not listed here.
struct CapturedStepInputBinding {
    name: String,
    binding_index: usize,
    byte_len: usize,
}

/// Whether the Inc3c captured per-step-input path is enabled. It is now
/// **default-on** (the CUDA-graph capture perf win for multi-component/routed
/// decoders): a capture-eligible `inputs_embeds`/routed decode step reuses the
/// persistent bindings + `run_bound_step` graph instead of paying the eager
/// per-step kernel-launch cost. The env var
/// `NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is an **opt-out** escape
/// hatch: a falsy value (`0`/`false`/`no`/`off`) forces the eager owned path.
/// Any other value (including unset or truthy) keeps capture on. Structural
/// eligibility gates (`graph_enabled`, non-empty `captured_step_inputs`) still
/// decide whether an individual decoder actually captures, so an ineligible
/// decoder auto-declines to eager regardless of this flag.
fn capture_step_inputs_enabled() -> bool {
    capture_step_inputs_from_env_value(
        std::env::var("NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS")
            .ok()
            .as_deref(),
    )
}

/// Pure opt-out parse for `NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS`.
/// Capture is **default-on**: only an explicit falsy value
/// (`0`/`false`/`no`/`off`, case/whitespace-insensitive) opts out to eager;
/// unset (`None`) or any other value keeps capture enabled.
fn capture_step_inputs_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

pub(crate) fn trace_capture_declines(trace: &TraceContext, report: &CaptureDeclineReport) {
    for decline in &report.entries {
        if let Some(node_id) = decline.node_id {
            capture_rejected(
                trace,
                node_id,
                decline.op_type.as_str(),
                decline.domain.as_str(),
                decline.reason.as_str(),
            );
        }
    }
}

/// The narrowest query width worth padding a prefill forward up to.
///
/// Extend a `[1, rows, …]` per-token step tensor to `target_rows` rows by
/// repeating its last row.
///
/// The duplicated rows are never read: their outputs are dropped and the KV they
/// write sits past the sequence's logical length, where the next forward
/// overwrites it. Repeating a real row rather than zeroing keeps the padded
/// values in the same numeric range as the real ones, so the padding cannot be
/// what makes a forward overflow.
/// A multi-row forward widened to a padded query width.
struct PaddedPrefill {
    /// The prompt tokens followed by repeats of the last one.
    tokens: Vec<TokenId>,
    /// The supplied per-token ports, each widened to match.
    step_inputs: Vec<(String, Tensor)>,
}

fn pad_step_tensor(tensor: &Tensor, rows: usize, target_rows: usize) -> Option<Tensor> {
    if target_rows <= rows || rows == 0 {
        return None;
    }
    let [1, tensor_rows, rest @ ..] = tensor.shape.as_slice() else {
        return None;
    };
    if *tensor_rows != rows {
        return None;
    }
    let bytes = tensor.as_bytes();
    let row_bytes = bytes.len().checked_div(rows)?;
    if row_bytes == 0 || row_bytes * rows != bytes.len() {
        return None;
    }
    let mut padded = Vec::with_capacity(row_bytes * target_rows);
    padded.extend_from_slice(bytes);
    let last_row = &bytes[bytes.len() - row_bytes..];
    for _ in rows..target_rows {
        padded.extend_from_slice(last_row);
    }
    let mut shape = vec![1, target_rows];
    shape.extend_from_slice(rest);
    Tensor::from_raw(tensor.dtype, shape, &padded).ok()
}

fn cuda_supplied_step_inputs(
    supplied: &[(String, Tensor)],
) -> anyhow::Result<HashMap<&str, &Tensor>> {
    let mut inputs = HashMap::with_capacity(supplied.len());
    for (name, tensor) in supplied {
        anyhow::ensure!(
            inputs.insert(name.as_str(), tensor).is_none(),
            "native CUDA decode received duplicate routed step input '{name}'"
        );
    }
    Ok(inputs)
}

impl NativeDecodeSession {
    fn cuda_step_position<'a>(
        &self,
        source: Option<&'a Tensor>,
        past_len: usize,
        total_len: usize,
    ) -> anyhow::Result<std::borrow::Cow<'a, Tensor>> {
        use std::borrow::Cow;
        match source {
            Some(source) if source.dtype == self.position_dtype => {
                self.validate_routed_positions(source, total_len - past_len)?;
                Ok(Cow::Borrowed(source))
            }
            Some(source) => self
                .build_routed_positions(source, total_len - past_len)
                .map(Cow::Owned),
            None => self
                .build_step_positions(past_len, total_len)
                .map(Cow::Owned),
        }
    }

    pub(super) fn cuda_routed_step_capture_eligible(
        &self,
        rows: usize,
        supplied: &[(String, Tensor)],
    ) -> bool {
        rows == 1
            && self
                .cuda
                .as_ref()
                .is_some_and(|state| state.capture_step_inputs)
            && self
                .step_input_name(NativeStepInputSource::PositionIds)
                .is_none_or(|position| supplied.iter().all(|(name, _)| name != position))
    }

    /// The query width this multi-row forward should run at, and the padded
    /// token ids to run it with.
    ///
    /// Returns `None` when the forward must run at its exact width. Padding is
    /// refused for a decoder carrying recurrent or convolutional state: that
    /// state is not masked and not addressed by a logical length, so a
    /// duplicated row would advance it past the real sequence and there is
    /// nowhere to put the extra step back. Attention KV has no such problem —
    /// the padded rows land beyond the logical length, where the next forward
    /// overwrites them.
    fn padded_prefill_plan(&self, token_ids: &[TokenId]) -> Option<(Vec<TokenId>, usize)> {
        if !self.prefill_query_padding || self.has_recurrent_state() {
            return None;
        }
        let cap = self.prefill_chunk_size.map(NonZeroUsize::get).unwrap_or(0);
        let width = prefill_query_width(token_ids.len(), cap);
        if width == token_ids.len() {
            return None;
        }
        let mut padded = Vec::with_capacity(width);
        padded.extend_from_slice(token_ids);
        let last = *token_ids.last()?;
        padded.resize(width, last);
        Some((padded, width))
    }

    /// The padded token ids and per-step tensors a multi-row forward should run
    /// with, or `None` to run at the exact width.
    ///
    /// Every supplied per-token tensor has to be paddable for the plan to hold:
    /// a port whose rows this code cannot recognize (anything not shaped
    /// `[1, rows, …]`) might not be per-token at all, and inventing rows for it
    /// would change what the forward computes.
    fn padded_prefill_inputs(
        &self,
        token_ids: &[TokenId],
        step_inputs: &[(String, Tensor)],
    ) -> Option<PaddedPrefill> {
        let (tokens, width) = self.padded_prefill_plan(token_ids)?;
        let mut padded_inputs = Vec::with_capacity(step_inputs.len());
        for (name, tensor) in step_inputs {
            let padded = pad_step_tensor(tensor, token_ids.len(), width)?;
            padded_inputs.push((name.clone(), padded));
        }
        Some(PaddedPrefill {
            tokens,
            step_inputs: padded_inputs,
        })
    }
}

mod decode;
mod prefill;

/// Another program can grow KV while this one stays idle. Each
/// must re-admit its scratch on first use of the new bucket. Failed
/// reservations leave the previous generation in place for retry.
#[derive(Default)]
struct WorkspaceGrowth {
    main: u64,
    inline: u64,
    verify: u64,
}

impl WorkspaceGrowth {
    fn prepare(
        &mut self,
        target: ProgramTarget,
        growth: u64,
        reserve: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let prepared = match target {
            ProgramTarget::Main => &mut self.main,
            ProgramTarget::DecodeInline => &mut self.inline,
            ProgramTarget::Verify => &mut self.verify,
        };
        if *prepared != growth {
            reserve()?;
            *prepared = growth;
        }
        Ok(())
    }
}

mod allocation;
mod geometry;
mod masks;
mod restore;
mod verification;
