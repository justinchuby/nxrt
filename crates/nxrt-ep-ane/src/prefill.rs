//! Explicit mixed-precision placement of projection, SwiGLU and attention regions.
//! The supplied host EP retains ownership of the session and all unselected nodes.
mod admission;
mod runtime_budget;
pub use runtime_budget::RuntimeBudget;
mod attention;
mod calibration;
mod chain;
pub use calibration::ProjectionDecision;
mod context;
mod heads;
mod host_input;
use host_input::HostInput;
mod multi;
mod norm;
mod output_heads;
mod packed;
mod pair;
mod parallel;
pub use parallel::ProjectionBudget;
mod pipeline;
pub use pipeline::PipelineTiming;
#[cfg(all(test, feature = "fusion-ablation"))]
mod replay;
mod residual;
mod rotary;
mod tiles;
use super::{error, probe};
pub use admission::{Admission, RegionEstimate};
use half::f16;
use nxrt_ep_api::{
    self as ep, ExecutionProvider, Kernel, KernelMatch, Result, TensorMut, TensorView, tensor::host,
};
use nxrt_ep_ops::current_node::route;
use nxrt_ir::packed_matmul::{HALF_OP, half_metadata, half_output_dtype};
use nxrt_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout,
    dequantize_packed::Format, graph_rewrite::OptimizationPass,
};
pub use packed::PackedTarget;
use std::{
    collections::HashMap,
    sync::Mutex,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
pub use tiles::ExactPrefill;
use tiles::{executed_rows, procedure_widths};

/// All rates describe sustained throughput, including quantization overhead.
/// The crossover is evaluated with the concrete row count at specialization.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    /// Nonzero prefill tile shared by all requests on this provider.
    pub tile_rows: std::num::NonZeroUsize,
    /// Optional measured prefill widths, largest equal to tile_rows.
    pub exact_prefill: Option<ExactPrefill>,
    /// Restrict mixed precision to large batches or include one-token decode.
    pub min_rows: std::num::NonZeroUsize,
    /// Offer standalone FP16 and packed projections plus grouped packed banks for multi-row ANE execution.
    pub linear_prefill: bool,
    pub host_gflops: f64,
    /// Sustained throughput for banks sharing the same activation on the host.
    pub host_multi_gflops: f64,
    /// Effective packed host throughput for a single activation row.
    pub host_gemv_gflops: f64,
    pub ane_gemv_gflops: f64,
    pub ane_gflops: f64,
    pub dispatch_us: f64,
    /// Throughput for explicit copies between host tensors and IOSurfaces.
    pub staging_gb_s: f64,
    pub max_program_bytes: usize,
}
/// Only row-preserving, unscaled projections can use the shared bank.
/// Return whether the last input is a per-channel bias.
fn dense_projection(node: &Node) -> Option<bool> {
    match (node.domain(), node.op_type.as_str()) {
        ("", "MatMul") if node.attributes.is_empty() => Some(false),
        ("com.microsoft", "FusedMatMulBias") if node.attributes.is_empty() => Some(true),
        ("", "Gemm")
            if node
                .attributes
                .iter()
                .all(|(name, value)| match name.as_str() {
                    "alpha" | "beta" => value.as_float() == Some(1.),
                    "transA" | "transB" => value.as_int() == Some(0),
                    _ => false,
                }) =>
        {
            Some(node.inputs().len() == 3)
        }
        _ => None,
    }
}

impl Profile {
    fn validate(self) -> Result<()> {
        if self
            .exact_prefill
            .is_some_and(|shapes| shapes.tile_rows() != self.tile_rows || self.min_rows.get() == 1)
        {
            return Err(error(
                "exact prefill requires a prefill-only profile with tile_rows equal to the largest prompt. Use the default schedule for decode",
            ));
        }
        if [
            self.host_gflops,
            self.host_multi_gflops,
            self.host_gemv_gflops,
            self.ane_gemv_gflops,
            self.ane_gflops,
            self.dispatch_us,
            self.staging_gb_s,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
            && self.max_program_bytes > 0
            && self.tile_rows.get() <= i32::MAX as usize
        {
            Ok(())
        } else {
            Err(error(format!(
                "invalid mixed precision profile {self:?}; provide positive finite rates, dispatch latency and per-program byte limit, with tile rows in 1..=i32::MAX"
            )))
        }
    }
    fn candidate(self, g: &Graph, n: &Node) -> bool {
        if chain::matches(n) {
            return chain::select(g, n, self).is_some();
        }
        if residual::is_boundary(n) {
            return residual::select(g, n, self);
        }
        // MatMul with an invariant rank-two RHS preserves every leading
        // activation axis. Batched RHS and overridable weights stay on Host.
        if let Some(bias) = dense_projection(n) {
            let [Some(_), Some(w), rest @ ..] = n.inputs() else {
                return false;
            };
            let Some([_, width]) = g.initializer(*w).map(|w| w.dims()) else {
                return false;
            };
            return self.linear_prefill
                && n.overload.is_empty()
                && !n.has_runtime_artifact()
                && (if n.is_default_domain() {
                    matches!(g.effective_opset(n), Some(9..=29))
                } else {
                    g.effective_opset(n) == Some(1)
                })
                && g.is_constant_initializer(*w)
                && (if bias {
                    matches!(rest, [Some(b)] if g.is_constant_initializer(*b) && g.initializer(*b).is_some_and(|b|b.dims()==[*width]))
                } else {
                    rest.is_empty()
                })
                && matches!(n.outputs(), [Some(_)])
                && n.input_values()
                    .chain(n.output_values())
                    .all(|id| g.value(id).dtype() == DataType::Float32);
        }
        if n.op_type == HALF_OP {
            let [Some(x), Some(w)] = n.inputs() else {
                return false;
            };
            return self.linear_prefill
                && n.domain() == nxrt_ir::RUNTIME_DOMAIN
                && n.overload.is_empty()
                && g.effective_opset(n) == Some(1)
                && g.is_constant_initializer(*w)
                && g.value(*w).dtype() == DataType::Float16
                && g.value(*x).dtype() == DataType::Float32
                && matches!(n.outputs(),[Some(y)] if g.value(*y).dtype()==DataType::Float32)
                && Region::half_shape(n).is_some();
        }
        candidate(g, n)
            || (self.linear_prefill && (packed::prefill_candidate(g, n) || multi::candidate(g, n)))
    }
    fn decode(self, s: &Region) -> bool {
        self.min_rows.get() == 1 && matches!(s.op, Operation::SwiGlu { .. })
    }
    fn shapes(self, region: &Region) -> Option<ExactPrefill> {
        self.exact_prefill.filter(|s| {
            s.tile_rows() == self.tile_rows
                && (matches!(region.op, Operation::SwiGlu { .. })
                    || s.widths().all(|rows| {
                        region
                            .output_widths()
                            .iter()
                            .all(|&width| output_layout(rows.get(), width).is_some())
                    }))
        })
    }
    fn select(self, node: &Node, s: &Region) -> bool {
        self.savings_us(node, s) > 0.
    }
    fn savings_us(self, node: &Node, s: &Region) -> f64 {
        if !matches!(s.op, Operation::SwiGlu { .. }) && (!self.linear_prefill || s.rows == 1) {
            return 0.;
        }
        if self
            .tile_rows
            .get()
            .checked_mul(s.max_width())
            .and_then(|v| v.checked_mul(4))
            .is_none()
        {
            return 0.;
        }
        // All smaller linear procedures use whole groups of 32 rows.
        // The configured full tile must also fit a dense output surface.
        if !matches!(s.op, Operation::SwiGlu { .. })
            && s.output_widths()
                .iter()
                .any(|&width| output_layout(self.tile_rows.get(), width).is_none())
        {
            return 0.;
        }
        let ops = 2. * s.rows as f64 * s.parameters() as f64;
        let (cpu_rate, ane_rate) = if s.rows == 1 {
            (self.host_gemv_gflops, self.ane_gemv_gflops)
        } else if s.output_widths().len() > 1 {
            (self.host_multi_gflops, self.ane_gflops)
        } else {
            (self.host_gflops, self.ane_gflops)
        };
        let host = ops / (cpu_rate * 1000.);
        let staging =
            4. * s.rows as f64 * s.staged_width(node) as f64 / (self.staging_gb_s * 1000.);
        let tile = if s.rows == 1 { 1 } else { self.tile_rows.get() };
        let launches = s.rows.div_ceil(tile) as f64;
        let padded = self.shapes(s).map_or_else(
            || executed_rows(s.rows, tile, self.decode(s)),
            |shapes| s.rows + shapes.schedule(s.rows).1,
        );
        let padded_ops = 2. * padded as f64 * s.parameters() as f64;
        let ane = self.dispatch_us * launches + staging + padded_ops / (ane_rate * 1000.);
        if s.rows >= self.min_rows.get() && s.parameters() <= self.max_program_bytes / 2 {
            (host - ane).max(0.)
        } else {
            0.
        }
    }
}

#[derive(Default)]
struct DispatchTiming {
    input_ns: std::sync::atomic::AtomicU64,
    run_ns: std::sync::atomic::AtomicU64,
    output_ns: std::sync::atomic::AtomicU64,
    calls: AtomicUsize,
}
impl DispatchTiming {
    fn snapshot(&self) -> [u64; 4] {
        [
            self.calls.load(Ordering::Relaxed) as u64,
            self.input_ns.load(Ordering::Relaxed),
            self.run_ns.load(Ordering::Relaxed),
            self.output_ns.load(Ordering::Relaxed),
        ]
    }
}

// Only the observed native load failure identifies resource pressure.
// Unknown statuses, missing metadata and compiler failures stay fatal.
fn program_capacity_error(error: &ane::Error) -> bool {
    use objc2_foundation::{NSNumber, NSString};
    let ane::Error::Compilation { source, .. } = error else {
        return false;
    };
    let ane::Error::Ane(ane::AneError::NSError(ns)) = source.as_ref() else {
        return false;
    };
    let info = ns.userInfo();
    let number = |key| {
        info.objectForKey(&NSString::from_str(key))
            .and_then(|value| value.downcast::<NSNumber>().ok())
    };
    ns.code() == 54
        && ns.domain().to_string() == "com.apple.appleneuralengine"
        && number("_ANEErrorLoadStage") == Some(NSNumber::numberWithInteger(4))
        && number("_ANEErrorUnderlyingStatus") == Some(NSNumber::numberWithInteger(5))
}

#[derive(Default)]
pub struct Counters {
    #[cfg(test)]
    host_root_offers: AtomicUsize,
    program_denials: AtomicUsize,
    timing: std::sync::OnceLock<[DispatchTiming; 2]>,
    compiled: AtomicUsize,
    surface_bytes: AtomicUsize,
    reused_surface_bytes: AtomicUsize,
    paired: AtomicUsize,
    staged_bytes: AtomicUsize,
    region_staging: std::sync::OnceLock<HashMap<nxrt_ir::NodeId, Arc<AtomicUsize>>>,
    padding_rows: AtomicUsize,
    pipeline_pairs: AtomicUsize,
    contraction_pairs: AtomicUsize,
    pipeline_timing: Mutex<PipelineTiming>,
    pipeline_candidates: Mutex<std::collections::BTreeMap<usize, f64>>,
    parallel_projection_pairs: AtomicUsize,
    parallel_attention_pairs: AtomicUsize,
    attention_calls: AtomicUsize,
    packed_calls: AtomicUsize,
    host_projections: AtomicUsize,
    decisions: Mutex<HashMap<nxrt_ir::NodeId, ProjectionDecision>>,
    calls: AtomicUsize,
    rows: AtomicUsize,
}
impl Counters {
    /// Distinct local banks eligible for two-stage execution at first
    /// binding, before granting extra programs. Includes only admitted
    /// banks on multi-engine hosts.
    pub fn pipeline_candidates(&self) -> usize {
        self.pipeline_candidates
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
    /// Estimated incremental microseconds in the order a pool will grant
    /// programs. Stop at the first missing rank. A runtime-ineligible bank
    /// cannot be skipped by increasing a prefix limit by one.
    pub fn pipeline_savings_us(&self) -> Vec<f64> {
        self.pipeline_candidates
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .enumerate()
            .take_while(|(i, (rank, _))| *i == **rank)
            .map(|(_, (_, gain))| *gain)
            .collect()
    }
    /// Successful paired submissions since timing was enabled. Excludes
    /// the unpaired first producer and last consumer of each bank.
    pub fn pipeline_timing(&self) -> Option<PipelineTiming> {
        self.timing.get()?;
        Some(*self.pipeline_timing.lock().ok()?)
    }
    /// Overlapping upper and lower projections from adjacent prefill tiles.
    pub fn pipeline_pairs(&self) -> usize {
        self.pipeline_pairs.load(Ordering::Relaxed)
    }
    /// Wide feed-forward tiles reduced from two independently executed hidden slices.
    pub fn contraction_pairs(&self) -> usize {
        self.contraction_pairs.load(Ordering::Relaxed)
    }
    /// Grouped projection tiles dispatched as two disjoint sets of outputs.
    pub fn parallel_projection_pairs(&self) -> usize {
        self.parallel_projection_pairs.load(Ordering::Relaxed)
    }
    /// Pairs of independent head tiles dispatched together within one request.
    pub fn parallel_attention_pairs(&self) -> usize {
        self.parallel_attention_pairs.load(Ordering::Relaxed)
    }
    /// Successful device attention regions, including direct projection handoffs.
    pub fn attention_calls(&self) -> usize {
        self.attention_calls.load(Ordering::Relaxed)
    }

    /// Full-tile port bytes requested from the allocator and satisfied by
    /// another bank, respectively. Excludes allocator rounding and tail views.
    pub fn surface_bytes(&self) -> (usize, usize) {
        (
            self.surface_bytes.load(Ordering::Relaxed),
            self.reused_surface_bytes.load(Ordering::Relaxed),
        )
    }

    /// Failed program loads attributed to ANE resource exhaustion. The
    /// original forward error still propagates to the session owner.
    pub fn program_denials(&self) -> usize {
        self.program_denials.load(Ordering::Relaxed)
    }

    /// Opt into wall-clock measurements. Excludes graph compilation and waiting for the bank lock.
    pub fn enable_timing(&self) {
        self.timing.get_or_init(Default::default);
    }
    /// Multi-row then single-row inputs. Each reports tile count, input
    /// preparation ns, synchronous evaluation ns and output publication ns.
    /// Pipeline evaluation includes overlapped input preparation.
    /// Contraction reduction is included in output publication.
    pub fn timings(&self) -> Option<[[u64; 4]; 2]> {
        self.timing
            .get()
            .map(|t| t.each_ref().map(DispatchTiming::snapshot))
    }

    /// Extra input rows evaluated by successful projection launches.
    pub fn padding_rows(&self) -> usize {
        self.padding_rows.load(Ordering::Relaxed)
    }

    /// Logical F32 bytes copied between tensors and IOSurfaces. Excludes padding
    /// and surface reads consumed directly by residual, bias, rotation or
    /// contraction into the destination.
    pub fn staged_bytes(&self) -> usize {
        self.staged_bytes.load(Ordering::Relaxed)
    }
    /// Opt into per-region copy accounting before the first specialization.
    /// Bind counters once so dispatch never locks or looks up a node.
    pub fn track_staging(&self, nodes: impl IntoIterator<Item = nxrt_ir::NodeId>) -> Result<()> {
        self.region_staging
            .set(nodes.into_iter().map(|id| (id, Arc::default())).collect())
            .map_err(|_| {
                error("ANE staging counters already configured. Use fresh counters per placement")
            })
    }

    fn staging_counter(&self, node: nxrt_ir::NodeId) -> Option<Arc<AtomicUsize>> {
        self.region_staging.get()?.get(&node).cloned()
    }

    /// Cumulative copied bytes. Untracked regions have no measurement.
    pub fn region_staged_bytes(&self, node: nxrt_ir::NodeId) -> Option<usize> {
        Some(
            self.region_staging
                .get()?
                .get(&node)?
                .load(Ordering::Relaxed),
        )
    }

    /// Successful dispatches serving two independent single-row callers.
    pub fn paired_dispatches(&self) -> usize {
        self.paired.load(Ordering::Relaxed)
    }
    pub fn host_projections(&self) -> usize {
        self.host_projections.load(Ordering::Relaxed)
    }
    pub fn projection_decisions(&self) -> Vec<ProjectionDecision> {
        self.decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .collect()
    }
    pub fn packed_calls(&self) -> usize {
        self.packed_calls.load(Ordering::Relaxed)
    }
    pub fn snapshot(&self) -> (usize, usize, usize) {
        (
            self.compiled.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.rows.load(Ordering::Relaxed),
        )
    }
}
pub struct MixedPrecisionProvider {
    #[cfg(feature = "fusion-ablation")]
    ablation: nxrt_optimizer::ablation::Ablation,
    host: Arc<dyn ExecutionProvider>,
    profile: Profile,
    packed: Option<PackedTarget>,
    peer_prefill: Option<packed::Prefill>,
    calibrate: bool,
    direct_normalization: bool,
    blockwise: bool,
    admission: Option<Arc<Admission>>,
    pool: Option<Arc<ProgramPool>>,
    parallel: bool,
    projection_budget: ProjectionBudget,
    programs: Mutex<LocalCache>,
    counters: Arc<Counters>,
}
impl MixedPrecisionProvider {
    #[cfg(feature = "fusion-ablation")]
    pub fn with_ablation(mut self, policy: nxrt_optimizer::ablation::Ablation) -> Self {
        self.ablation = policy.with_registry(crate::fusion::Rules::RULES);
        self
    }

    /// Opt in to FP16 internal arithmetic with F32 graph boundaries.
    pub fn new(host: Arc<dyn ExecutionProvider>, profile: Profile) -> Result<Self> {
        profile.validate()?;
        if !host.device_id().is_host_accessible() {
            return Err(error(
                "prefill requires a host-accessible provider; select host staging",
            ));
        }
        Ok(Self::from_host(
            host,
            profile,
            crate::engine_count()?.get() > 1,
        ))
    }

    fn from_host(host: Arc<dyn ExecutionProvider>, profile: Profile, parallel: bool) -> Self {
        Self {
            parallel,
            #[cfg(feature = "fusion-ablation")]
            ablation: Default::default(),
            projection_budget: ProjectionBudget::Extra(0),
            host,
            profile,
            packed: None,
            peer_prefill: None,
            calibrate: false,
            direct_normalization: true,
            blockwise: false,
            admission: None,
            pool: None,
            programs: Mutex::default(),
            counters: Arc::default(),
        }
    }
    /// Set the budget for parallel projections within one prefill request.
    /// Static projections compete on estimated savings per extra program.
    /// Defaults to no extra programs. Explicit admission and pooled models
    /// retain their own grants. macOS owns physical placement.
    pub fn with_parallel_projection_budget(mut self, budget: ProjectionBudget) -> Self {
        self.projection_budget = budget;
        self
    }
    /// Disable intra-request parallelism for multi-request serving.
    pub fn with_serial_execution(mut self) -> Self {
        self.parallel = false;
        self
    }
    /// Disable to measure input staging with the same residual fusion.
    pub fn with_direct_normalization(mut self, enabled: bool) -> Self {
        self.direct_normalization = enabled;
        self
    }
    /// Share compiled weights across executors of one immutable graph.
    /// Only paired decode needs common writable bindings.
    pub fn with_program_pool(mut self, pool: Arc<ProgramPool>) -> Self {
        self.pool = Some(pool);
        self
    }
    /// Store Q4_0 banks as signed INT4 MIL constants. Compilation on a cache
    /// miss can be expensive. Residency reservations remain FP16-sized.
    pub fn with_blockwise_weights(mut self) -> Self {
        self.blockwise = true;
        self
    }
    pub fn with_admission(mut self, admission: Arc<Admission>) -> Self {
        self.admission = Some(admission);
        self
    }
    /// Calibrate cost-eligible single-row projections using live dispatches.
    pub fn with_projection_calibration(mut self) -> Result<Self> {
        if self.packed.is_none() {
            return Err(error(
                "projection calibration requires a packed target; configure it first",
            ));
        }
        self.calibrate = true;
        Ok(self)
    }
    /// Offer unfunded multi-row linear projections to a packed peer.
    /// Its format set and compute rate are explicit placement inputs.
    pub fn with_packed_prefill(
        mut self,
        target: PackedTarget,
        gflops: f64,
        formats: &'static [Format],
    ) -> Result<Self> {
        target.validate()?;
        if !gflops.is_finite() || gflops <= 0. || formats.is_empty() {
            return Err(error(
                "packed prefill needs a positive finite compute rate and at least one supported weight format",
            ));
        }
        self.peer_prefill = Some(packed::Prefill {
            target,
            gflops,
            formats,
        });
        Ok(self)
    }
    fn projection_candidate(&self, g: &Graph, n: &Node) -> bool {
        if chain::matches(n) && self.admission.is_some() {
            return false;
        }
        self.profile.candidate(g, n)
            || (self.peer_prefill.is_some()
                && (packed::prefill_candidate(g, n) || multi::candidate(g, n)))
    }
    pub fn with_packed_target(mut self, target: PackedTarget) -> Result<Self> {
        target.validate()?;
        self.packed = Some(target);
        Ok(self)
    }
    pub fn counters(&self) -> Arc<Counters> {
        self.counters.clone()
    }
}

mod regions;
use regions::*;

// The shared cache owns the compiled weights and port specifications.
// Bind mutable views once per worker, outside the steady-state dispatch loop.
struct Procedure {
    width: usize,
    executable: ane::Executable,
    peer: Option<ane::Executable>,
    input: ane::TensorSpec,
    outputs: Box<[ane::TensorSpec]>,
}

#[derive(Default)]
struct CompiledBank {
    procedures: Mutex<Option<Vec<Arc<Procedure>>>>,
    split: Option<parallel::Split>,
}

impl SharedProgram {
    fn bind_procedures(&self, region: &Region, counters: &Counters) -> Result<Vec<Program>> {
        let mut bank = self
            .compiled
            .procedures
            .lock()
            .map_err(|_| error("ANE compilation lock poisoned; reload the model"))?;
        let procedures = match bank.as_ref() {
            Some(procedures) => procedures,
            None => {
                let procedures = region.compile(self, counters)?;
                counters.compiled.fetch_add(
                    1 + usize::from(self.compiled.split.is_some()),
                    Ordering::Relaxed,
                );
                bank.insert(procedures)
            }
        };
        let mut slots = self.lock_surfaces()?;
        let mut compiled: Vec<Program> = Vec::with_capacity(procedures.len());
        for procedure in procedures {
            let mut surface =
                |port: usize, spec: &ane::TensorSpec, full: Option<&ane::TensorData>| {
                    let size = spec.allocation_size();
                    let slot = slots.as_mut().map(|ports| &mut ports[port]);
                    if let Some(storage) = full.or_else(|| {
                        slot.as_deref()?
                            .as_ref()
                            .filter(|s| s.allocation_size() >= size)
                    }) {
                        // SAFETY: view_as validates size and alignment and retains storage.
                        // The bank lock covers private views, the surface lock covers
                        // cross-bank views. Each port is initialized before reading.
                        let view = unsafe { storage.view_as(spec).map_err(error)? };
                        if full.is_none() {
                            counters
                                .reused_surface_bytes
                                .fetch_add(size, Ordering::Relaxed);
                        }
                        Ok(view)
                    } else {
                        let storage = spec.allocate().map_err(error)?;
                        counters.surface_bytes.fetch_add(size, Ordering::Relaxed);
                        if let Some(slot) = slot {
                            *slot = Some(storage.clone());
                        }
                        Ok(storage)
                    }
                };
            let input = surface(0, &procedure.input, compiled.first().map(|p| &p.input))?;
            let outputs: Box<[_]> = procedure
                .outputs
                .iter()
                .enumerate()
                .map(|(i, spec)| surface(i + 1, spec, compiled.first().map(|p| &p.outputs[i])))
                .collect::<Result<_>>()?;
            let path = if let (Some(peer), Some(split)) = (&procedure.peer, &self.compiled.split) {
                let x = *peer.feed_tensors().first().ok_or_else(|| {
                    error("ANE projection branch needs an input. Recompile the grouped projection")
                })?;
                let spec = peer.input(x).map_err(error)?;
                let branch = |cut: usize| -> Result<_> {
                    spec.validate(&input).map_err(error)?;
                    Ok(Arc::new(parallel::Branch {
                        executable: peer.clone(),
                        input: input.clone(),
                        outputs: outputs[cut..].into(),
                    }))
                };
                match split.schedule {
                    parallel::Schedule::Outputs(cut) => {
                        Path::Outputs(branch(cut)?, split.worker.clone())
                    }
                    parallel::Schedule::Contraction => {
                        Path::Contraction(branch(1)?, split.worker.clone())
                    }
                    parallel::Schedule::Pipeline => {
                        let full = |lane| match &compiled.first()?.path {
                            Path::Pipeline(pipe) => Some(pipe.buffer(lane)),
                            _ => None,
                        };
                        let buffers = [surface(2, spec, full(0))?, surface(3, spec, full(1))?];
                        Path::Pipeline(pipeline::Pipeline::bind(
                            procedure,
                            peer,
                            buffers,
                            &outputs[0],
                            split.worker.clone(),
                        )?)
                    }
                }
            } else {
                Path::Single
            };
            compiled.push(Program {
                path,
                procedure: procedure.clone(),
                input,
                outputs,
            });
        }
        Ok(compiled)
    }
}
const MAX_CHANNELS: usize = 8192;
fn hidden_slices(hidden: usize, down: Format) -> impl Iterator<Item = std::ops::Range<usize>> {
    let parts = hidden.div_ceil(MAX_CHANNELS);
    let width = hidden.div_ceil(parts).next_multiple_of(down.block().0);
    (0..hidden)
        .step_by(width)
        .map(move |start| start..hidden.min(start + width))
}

fn checked_stride(
    format: Format,
    src: &[u8],
    [n, k]: [usize; 2],
    rows: &std::ops::Range<usize>,
    cols: &std::ops::Range<usize>,
) -> Result<usize> {
    let (block, bytes) = format.block();
    let stride = (k / block)
        .checked_mul(bytes)
        .filter(|v| *v > 0)
        .ok_or_else(|| error("invalid packed row width"))?;
    if !k.is_multiple_of(block) || n == 0 || n.checked_mul(stride) != Some(src.len()) {
        return Err(error(format!(
            "expected {n} rows of {stride} bytes, got {}",
            src.len()
        )));
    }
    if rows.is_empty()
        || rows.end > n
        || cols.is_empty()
        || cols.end > k
        || !cols.start.is_multiple_of(block)
        || !cols.end.is_multiple_of(block)
    {
        return Err(error(format!(
            "packed slice {rows:?} x {cols:?} must fit [{n},{k}] and align to {block} columns"
        )));
    }
    Ok(stride)
}

fn signed_slice(
    src: &[u8],
    shape: [usize; 2],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let stride = checked_stride(Format::Q4_0, src, shape, &rows, &cols)?;
    let blocks = rows.len() * (cols.len() / 32);
    let mut codes = Vec::with_capacity(blocks * 16);
    let mut scales = Vec::with_capacity(blocks);
    let start = cols.start / 32 * 18;
    let end = cols.end / 32 * 18;
    for row in src[rows.start * stride..rows.end * stride].chunks_exact(stride) {
        for block in row[start..end].as_chunks::<18>().0 {
            let (d, packed) = nxrt_quantization::q4_0_signed_codes(block);
            // Preserve the dense path's FP16 overflow check for exceptional scales.
            if !d.is_finite()
                || (d.abs() > f16::MAX.to_f32() / 8.
                    && packed.iter().any(|&b| {
                        [b as i8 >> 4, (b << 4) as i8 >> 4]
                            .iter()
                            .any(|&q| !f16::from_f32(d * f32::from(q)).is_finite())
                    }))
            {
                return Err(error(
                    "Q4_0 weight exceeds finite FP16 range; disable mixed precision",
                ));
            }
            codes.extend_from_slice(&packed);
            scales.push(d);
        }
    }
    Ok((codes, scales))
}

// Decode only the selected rows and block-aligned columns of the original
// mapping. No second packed buffer or full-bank F32 materialization.
fn decode_slice(
    format: Format,
    src: &[u8],
    [n, k]: [usize; 2],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> Result<Vec<f16>> {
    let stride = checked_stride(format, src, [n, k], &rows, &cols)?;
    let (block, bytes) = format.block();
    let width = cols.len();
    let offset = cols.start / block * bytes;
    let mut out = Vec::with_capacity(rows.len() * width);
    if format == Format::Q4_0 {
        // Narrow both planes of one block at a time. The shared GGUF decoder
        // owns the nibble order and scale.
        use half::slice::HalfFloatSliceExt;
        let end = cols.end / block * bytes;
        for row in src[rows.start * stride..rows.end * stride].chunks_exact(stride) {
            for packed in row[offset..end].as_chunks::<18>().0 {
                let mut values = [0f32; 32];
                nxrt_quantization::dequantize_gguf_block(Format::Q4_0, packed, &mut values)
                    .map_err(error)?;
                let mut halves = [f16::ZERO; 32];
                halves.convert_from_f32_slice(&values);
                // Reduce the whole block so the finite check can vectorize.
                if halves.iter().fold(false, |bad, x| bad | !x.is_finite()) {
                    return Err(error(
                        "weight overflows FP16 or contains nonfinite values; disable mixed precision",
                    ));
                }
                out.extend_from_slice(&halves);
            }
        }
        return Ok(out);
    }
    let tile = if width == k {
        (16384 / k).clamp(1, rows.len())
    } else {
        1
    };
    let mut scratch = vec![0f32; tile * width];
    for chunk in src[rows.start * stride..rows.end * stride].chunks(tile * stride) {
        let count = chunk.len() / stride;
        let values = &mut scratch[..count * width];
        let data = &chunk[offset..offset + count * (width / block) * bytes];
        nxrt_quantization::dequantize_gguf_rows(format, data, count, width, values)
            .map_err(error)?;
        out.extend(values.iter().copied().map(f16::from_f32));
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(error(
            "weight overflows FP16 or contains nonfinite values; disable mixed precision",
        ));
    }
    Ok(out)
}

// Convert only the requested columns from ONNX [K,N] to linear [N,K].
// Source bytes can be unaligned in the original mapped initializer.
fn dense_columns(
    bytes: &[u8],
    k: usize,
    n: usize,
    cols: std::ops::Range<usize>,
) -> Result<Vec<half::f16>> {
    if k.checked_mul(n).and_then(|x| x.checked_mul(4)) != Some(bytes.len())
        || cols.is_empty()
        || cols.end > n
        || k == 0
    {
        return Err(error(format!(
            "invalid F32 MatMul weight [{k},{n}] with {} bytes for columns {cols:?}. Check initializer storage",
            bytes.len()
        )));
    }
    // Pack directly into the column bank. Keep a short run of adjacent
    // input weights hot instead of walking an entire matrix per column.
    let mut result = vec![half::f16::ZERO; k * cols.len()];
    for (tile, packed) in result.chunks_mut(32 * k).enumerate() {
        let start = (cols.start + 32 * tile) * 4;
        let end = start + packed.len() / k * 4;
        for (i, row) in bytes.chunks_exact(n * 4).enumerate() {
            for (column, src) in packed
                .chunks_exact_mut(k)
                .zip(row[start..end].chunks_exact(4))
            {
                let v = f32::from_le_bytes(src.try_into().expect("one F32 element"));
                column[i] = half::f16::from_f32(v);
            }
        }
    }
    Ok(result)
}

fn retained(req: &ep::GraphKernelRequest<'_>, slot: usize) -> Result<nxrt_ir::TensorBytes> {
    let weight = req
        .inputs
        .get(slot)
        .copied()
        .flatten()
        .and_then(|id| req.graph.initializer(id))
        .ok_or_else(|| error(format!("input {slot} requires immutable weight storage")))?;
    match weight {
        nxrt_ir::WeightRef::Inline(t) => Ok(t.data.clone()),
        _ => req.initializer_resolver
            .and_then(|r| r.retained_bytes(weight))
            .ok_or_else(|| error(format!(
                "input {slot} needs retained original weights; supply the session initializer resolver"
            ))),
    }
}
const TILE_GROUP: usize = 32;

mod program_pool;
pub use program_pool::*;

mod projections;
use projections::*;

impl ExecutionProvider for MixedPrecisionProvider {
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        Some(nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn name(&self) -> &str {
        "ane-mixed"
    }
    fn device_type(&self) -> DeviceType {
        self.host.device_type()
    }
    fn device_id(&self) -> DeviceId {
        self.host.device_id()
    }
    fn initialize(&mut self, _: &ep::EpConfig) -> Result<()> {
        probe()
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn resource_domain(&self) -> Option<&ep::resources::ResourceDomain> {
        self.host.resource_domain()
    }
    fn host_payload_funding(&self) -> Option<ep::HostPayloadFunding> {
        self.host.host_payload_funding()
    }
    fn workspace_preparation_context(&self) -> ep::WorkspaceContextReader {
        self.host.workspace_preparation_context()
    }
    fn can_share_prepared_host_graph(&self) -> bool {
        self.host.can_share_prepared_host_graph()
    }
    fn host_root_fallback(&self) -> Option<&Arc<dyn ep::ExecutionProvider>> {
        Some(&self.host)
    }
    fn select_host_root(
        self: Arc<Self>,
        graph: &Graph,
        compiler: &dyn ep::GraphKernelCompiler,
        _context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> ep::Result<Option<ep::HostRootOffer>> {
        // The host supplies storage and residual kernels. Giving it the
        // root would skip shape-specific projection and attention placement.
        #[cfg(test)]
        let counters = self.counters();
        let offer = compiler.offer_host_root(graph, self)?;
        #[cfg(test)]
        if offer.is_some() {
            counters.host_root_offers.fetch_add(1, Ordering::Relaxed);
        }
        Ok(offer)
    }

    fn lower_closed_region(&self, source: &Graph) -> nxrt_ir::graph_rewrite::Result<Option<Graph>> {
        Ok(
            match nxrt_ep_ops::optimize::current_opset(source, self.name())?.into_graph() {
                std::borrow::Cow::Borrowed(_) => None,
                std::borrow::Cow::Owned(graph) => Some(graph),
            },
        )
    }

    fn optimize_graph(
        &self,
        graph: &mut Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
        _: Option<&Arc<ep::resources::ExecutionResources>>,
        _: ep::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        nxrt_ep_ops::optimize::require_current_opset(graph, self.name())
    }

    fn weight_delivery(&self, n: &Node, v: u64) -> ep::NodeWeightDelivery {
        if let Some(delivery) = route(
            n,
            v,
            self.name(),
            |n, v| self.weight_delivery(n, v),
            |_| ep::NodeWeightDelivery::Resident,
        ) {
            return delivery;
        }
        self.host.weight_delivery(&residual::host_node(n), v)
    }
    fn prepare_static_constants(
        &self,
        n: &Node,
        v: u64,
        flags: &[bool],
        values: &[Option<ep::KernelConstantInput<'_>>],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        if let Some(prepared) = route(
            n,
            v,
            self.name(),
            |n, v| self.prepare_static_constants(n, v, flags, values),
            |reason| Err(error(reason)),
        ) {
            return prepared;
        }
        match residual::host_node(n) {
            std::borrow::Cow::Borrowed(n) => {
                self.host.prepare_static_constants(n, v, flags, values)
            }
            std::borrow::Cow::Owned(node) => self.host.prepare_static_constants(
                &node,
                v,
                &flags[..flags.len().min(node.inputs().len())],
                &values[..values.len().min(node.inputs().len())],
            ),
        }
    }
    fn create_node_run_state(&self, n: &Node, v: u64) -> Result<Option<Box<dyn ep::NodeRunState>>> {
        if let Some(state) = route(
            n,
            v,
            self.name(),
            |n, v| self.create_node_run_state(n, v),
            |reason| Err(error(reason)),
        ) {
            return state;
        }
        self.host.create_node_run_state(&residual::host_node(n), v)
    }
    fn supports_op(
        &self,
        n: &Node,
        v: u64,
        s: &[Shape],
        d: &[DataType],
        l: &[TensorLayout],
    ) -> KernelMatch {
        if chain::matches(n) {
            if v != 1 || self.admission.is_some() || !chain::supports(n, self.profile, s, d, l) {
                return KernelMatch::unsupported("invalid ANE projection pair");
            }
            return KernelMatch::Supported {
                cost: ep::Cost::ZERO,
                workspace_planning: ep::WorkspacePlanning::None,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if let Some(matched) = route(
            n,
            v,
            self.name(),
            |n, v| self.supports_op(n, v, s, d, l),
            KernelMatch::unsupported,
        ) {
            return matched;
        }
        if residual::is_boundary(n)
            && (v != 1
                || n.version.is_some_and(|rev| rev != 1)
                || !n.overload.is_empty()
                || n.has_runtime_artifact()
                || residual::projection_inputs(n).is_none()
                || n.inputs().iter().enumerate().any(|(i, slot)| {
                    slot.is_some()
                        && l.get(i).is_some_and(|layout| {
                            s.get(i).is_none_or(|dims| {
                                !nxrt_ir::LayoutConstraint::Contiguous.accepts(layout, dims)
                            })
                        })
                }))
        {
            return KernelMatch::unsupported(
                "invalid ANE projection boundary or noncontiguous port",
            );
        }
        if let Some(count) = residual::projection_inputs(n) {
            if d.get(count..n.inputs().len()).is_none_or(|suffix| {
                if n.attr(context::OPSET).is_some() {
                    suffix
                        != [
                            DataType::Float32,
                            DataType::Float32,
                            DataType::Float32,
                            DataType::Bool,
                        ]
                } else {
                    !suffix.iter().all(|t| *t == DataType::Float32)
                }
            }) {
                return KernelMatch::unsupported(
                    "expected F32 projection auxiliaries and a final Bool mask for masked attention",
                );
            }
            return self.host.supports_op(
                &residual::plain(n),
                v,
                &s[..s.len().min(count)],
                &d[..count],
                &l[..l.len().min(count)],
            );
        }
        self.host.supports_op(n, v, s, d, l)
    }
    fn retains_model_function(
        &self,
        n: &Node,
        v: u64,
        d: &[DataType],
        f: &nxrt_ir::onnx::FunctionProto,
        local: bool,
    ) -> bool {
        self.host.retains_model_function(n, v, d, f, local)
    }
    fn partition_preparation_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        self.host.partition_preparation_passes()
    }
    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        let mut passes = self.host.custom_passes();
        if let Some(boundary) = self.profile.prefill_boundary() {
            for pass in &mut passes {
                pass.set_fusion_boundary(boundary.clone());
            }
        }
        #[cfg(feature = "fusion-ablation")]
        let host_count = passes.len();
        passes.push(Box::new(residual::Fuse {
            profile: self.profile,
            packed: self.packed.clone(),
            direct_normalization: self.direct_normalization,
        }));
        if self.profile.linear_prefill
            && self.admission.is_none()
            && self.profile.min_rows.get() > 1
        {
            passes.push(Box::new(chain::Fuse(self.profile)));
        }
        #[cfg(feature = "fusion-ablation")]
        {
            let mut own = passes.split_off(host_count);
            self.ablation.register(&mut own);
            passes.extend(own);
        }
        passes
    }
    fn claim_graph(&self, g: &Graph) -> Result<Vec<nxrt_ir::NodeId>> {
        if self.parallel
            && !matches!(
                self.projection_budget,
                ProjectionBudget::Extra(0) | ProjectionBudget::Target(0)
            )
            && self.admission.is_none()
            && self.pool.is_none()
        {
            // Reserve static winners before any lazy kernel binding.
            let (budget, pending) = self.profile.parallel_plan(g, self.projection_budget);
            let mut cache = self
                .programs
                .lock()
                .map_err(|_| error("ANE cache poisoned. Recreate the provider"))?;
            if cache.banks.is_empty() {
                cache.split_budget = budget;
                cache.pending_splits = pending;
            }
        }
        let mut ids = self.host.claim_graph(g)?;
        let claimed: std::collections::HashSet<_> = ids.iter().copied().collect();
        for (id, node) in g.nodes().iter() {
            if ((self.profile.linear_prefill
                && self.admission.is_none()
                && attention::candidate(g, node))
                || self.projection_candidate(g, node)
                || (self.packed.is_some() && packed::candidate(g, node)))
                && !claimed.contains(&id)
            {
                ids.push(id);
            }
        }
        Ok(ids)
    }
    fn get_graph_kernel(
        &self,
        req: ep::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        v: u64,
    ) -> Result<Box<dyn Kernel>> {
        let boundary = residual::is_boundary(req.node);
        if boundary
            && (v != 1
                || req.inputs != req.node.inputs()
                || !residual::select(req.graph, req.node, self.profile)
                || shapes.len() != req.inputs.len()
                || req.inputs.iter().zip(shapes).any(|(&id, shape)| {
                    id.is_some_and(|id| {
                        let dims = req.graph.value(id).shape();
                        dims.len() != shape.len()
                            || dims
                                .iter()
                                .zip(shape)
                                .any(|(d, &n)| d.as_static().is_some_and(|k| k != n))
                    })
                }))
        {
            return Err(error("invalid ANE projection boundary bindings"));
        }
        if chain::matches(req.node)
            && (v != 1
                || self.admission.is_some()
                || req.inputs != req.node.inputs()
                || chain::select(req.graph, req.node, self.profile)
                    .is_none_or(|pair| pair.shapes != shapes))
        {
            return Err(error("invalid ANE projection pair bindings"));
        }
        if self.profile.linear_prefill
            && self.admission.is_none()
            && req.inputs == req.node.inputs()
            && attention::candidate(req.graph, req.node)
        {
            // Ordinary Attention has a node kernel on the host. Graph
            // claiming here only adds layout-aware specialization.
            return match self.attention_kernel(req.node, shapes)? {
                Some(kernel) => Ok(kernel),
                None => self.host.get_kernel(req.node, shapes, v),
            };
        }
        if let Some(target) = &self.packed
            && packed::candidate(req.graph, req.node)
            && req.inputs == req.node.inputs()
        {
            if let Some(kernel) = target.compile(&req, shapes, self.counters.clone())? {
                if self.calibrate {
                    // Do not admit a second, dense copy of a mapped matrix just to
                    // time the host path. Both lanes read the original packed bank.
                    let mut streamed = req.node.clone();
                    streamed
                        .attributes
                        .insert("_nxrt_stream_decoded_rows".into(), Attribute::Int(1));
                    let host = self.host.get_kernel(&streamed, shapes, v)?;
                    return Ok(Box::new(calibration::CalibratedProjection::new(
                        host,
                        kernel,
                        req.node.id(),
                        self.counters.clone(),
                    )));
                }
                return Ok(kernel);
            }
            if !self.profile.linear_prefill && self.peer_prefill.is_none() {
                return self.host.get_kernel(req.node, shapes, v);
            }
        }
        if boundary
            || (self.projection_candidate(req.graph, req.node) && req.inputs == req.node.inputs())
        {
            let residual = residual::projection_inputs(req.node);
            let heads = heads::Heads::compile(req.node, shapes)?;
            let attention = || context::Attention::compile(self.host.as_ref(), req.node, shapes);
            let host = || -> Result<Box<dyn Kernel>> {
                let peer = self
                    .peer_prefill
                    .as_ref()
                    .map(|p| p.compile(&req, shapes, self.profile, self.counters.clone()))
                    .transpose()?
                    .flatten();
                if let Some(count) = residual {
                    let projection = if let Some(kernel) = peer {
                        kernel
                    } else {
                        self.host.get_kernel(
                            &residual::plain(req.node),
                            shapes.get(..count).ok_or_else(|| {
                                error("missing residual projection weight shapes")
                            })?,
                            v,
                        )?
                    };
                    let transform = if req.node.attr(context::OPSET).is_some() {
                        Some(HostInput::Attention(attention()?))
                    } else if let Some(layout) = heads {
                        Some(HostInput::Heads(layout))
                    } else {
                        norm::Norm::compile(self.host.as_ref(), req.node, shapes, None)?
                            .map(HostInput::Rms)
                    };
                    Ok(Box::new(residual::Host {
                        layouts: output_heads::compile(req.node, shapes)?,
                        projection,
                        transform,
                        post: norm::Post::compile(self.host.as_ref(), req.node, shapes)?,
                    }))
                } else if let Some(kernel) = peer {
                    Ok(kernel)
                } else if req.node.op_type == HALF_OP {
                    self.host
                        .get_graph_kernel(ep::GraphKernelRequest { ..req }, shapes, v)
                } else {
                    self.host.get_kernel(req.node, shapes, v)
                }
            };
            if let Some(region) = Region::parse(req.node, shapes)
                && self.profile.select(req.node, &region)
            {
                let runtime = self.admission.as_ref().and_then(|a| a.runtime.as_ref());
                if let Some(budget) = runtime
                    && !budget.allows(
                        req.graph,
                        req.node,
                        &region,
                        self.profile,
                        self.peer_prefill.as_ref(),
                    )?
                {
                    return host();
                }
                let banks: Arc<[_]> = (0..region.op.bank_count())
                    .map(|i| retained(&req, region.op.weight_slot(i)))
                    .collect::<Result<_>>()?;
                let key = BankKey::new(&region, &banks);
                let admitted = if let Some(plan) = &self.admission
                    && runtime.is_none()
                {
                    let Some(slot) = plan.bind(req.node.id(), region.parameters() * 2, &key)?
                    else {
                        return host();
                    };
                    Some(slot)
                } else {
                    None
                };
                let mut cache = self
                    .programs
                    .lock()
                    .map_err(|_| error("ANE cache poisoned; recreate the provider"))?;
                let shared = if let Some(local) = cache.banks.get(&key) {
                    local.program.clone()
                } else {
                    let pairing = self
                        .pool
                        .as_ref()
                        .and_then(|pool| pool.pairing.clone())
                        .filter(|_| {
                            self.profile.decode(&region) && self.profile.tile_rows.get() > 2
                        });
                    // Explicit grants and pools own their program count.
                    let split = if self.parallel && admitted.is_none() && self.pool.is_none() {
                        let budget = match self.projection_budget {
                            ProjectionBudget::Extra(n) => n,
                            ProjectionBudget::Target(_) => cache.split_budget,
                        };
                        cache.reserve_split(self.profile, req.node.id(), &region, budget)?
                    } else {
                        None
                    };
                    let candidate = SharedProgram {
                        banks: banks.clone(),
                        // Paired decode writes rows from two workers into the same bank.
                        surfaces: pairing.is_none().then(|| cache.surfaces.clone()),
                        compiled: Arc::new(CompiledBank {
                            split,
                            ..Default::default()
                        }),
                        programs: Default::default(),
                        pairing,
                        tile: self.profile.tile_rows.get(),
                        exact_prefill: self.profile.shapes(&region),
                        decode: self.profile.decode(&region),
                        blockwise: self.blockwise,
                    };
                    let mode = if !self.parallel {
                        PoolMode::Serial
                    } else if let Some(slot) = admitted {
                        slot.pool_mode(self.profile, &region, &self.counters)?
                    } else if self.pool.is_some()
                        && let Some((schedule, _)) = self.profile.split_offer(&region)
                    {
                        // Unplanned pools have no ranking. The shared cap still applies.
                        PoolMode::Pipeline { rank: 0, schedule }
                    } else {
                        PoolMode::Shared
                    };
                    let program = match &self.pool {
                        Some(pool) => pool.bind(req.node.id(), &key, candidate, mode)?,
                        None => Arc::new(candidate),
                    };
                    cache.banks.insert(
                        key,
                        LocalProgram {
                            _owners: banks,
                            program: program.clone(),
                        },
                    );
                    program
                };
                return Ok(Box::new(Projection {
                    region_staging: self.counters.staging_counter(req.node.id()),
                    layouts: output_heads::compile(req.node, shapes)?,
                    post: norm::Post::compile(self.host.as_ref(), req.node, shapes)?,
                    boundary: match norm::Norm::compile(
                        self.host.as_ref(),
                        req.node,
                        shapes,
                        Some(shared.tile),
                    )? {
                        Some(norm) => Boundary::Normalized(norm),
                        None if req.node.attr(context::OPSET).is_some() => {
                            let context = attention()?;
                            // Explicit grants cover the projection alone.
                            Boundary::Attention(if self.admission.is_none() {
                                context.specialize(shapes, self.profile, &self.counters)?
                            } else {
                                context
                            })
                        }
                        None if residual.is_some() => {
                            heads.map_or(Boundary::Residual, Boundary::Heads)
                        }
                        None => Boundary::Plain,
                    },
                    region,
                    shared,
                    immutable: true,
                    counters: self.counters.clone(),
                }));
            }
            return host();
        }
        self.host.get_graph_kernel(req, shapes, v)
    }
    fn get_kernel(&self, n: &Node, s: &[Vec<usize>], v: u64) -> Result<Box<dyn Kernel>> {
        if let Some(kernel) = route(
            n,
            v,
            self.name(),
            |n, v| self.get_kernel(n, s, v),
            |reason| Err(error(reason)),
        ) {
            return kernel;
        }
        self.host.get_kernel(n, s, v)
    }
    fn allocate(&self, size: usize, alignment: usize) -> Result<ep::DeviceBuffer> {
        self.host.allocate(size, alignment)
    }
    fn deallocate(&self, b: ep::DeviceBuffer) -> Result<()> {
        self.host.deallocate(b)
    }
    fn synchronous_host_workspace(&self) -> Option<&dyn ep::SynchronousHostWorkspace> {
        self.host.synchronous_host_workspace()
    }
    fn allocate_workspace(
        &self,
        c: ep::CapacityRange,
        a: usize,
        r: nxrt_memory_api::MemoryRole,
    ) -> Result<ep::WorkspaceAllocation> {
        self.host.allocate_workspace(c, a, r)
    }
    fn deallocate_workspace(&self, w: ep::WorkspaceAllocation) -> Result<()> {
        self.host.deallocate_workspace(w)
    }
    fn replace_workspace(
        &self,
        o: &mut Option<ep::WorkspaceAllocation>,
        c: ep::CapacityRange,
        a: usize,
        r: nxrt_memory_api::MemoryRole,
    ) -> Result<ep::WorkspaceAllocation> {
        self.host.replace_workspace(o, c, a, r)
    }
    fn copy(&self, a: &ep::DeviceBuffer, b: &mut ep::DeviceBuffer, n: usize) -> Result<()> {
        self.host.copy(a, b, n)
    }
    fn copy_async(
        &self,
        a: &ep::DeviceBuffer,
        b: &mut ep::DeviceBuffer,
        n: usize,
    ) -> Result<ep::Fence> {
        self.host.copy_async(a, b, n)
    }
    fn sync(&self) -> Result<()> {
        self.host.sync()
    }
}
fn candidate(g: &Graph, n: &Node) -> bool {
    let [Some(x), Some(gate), Some(up), Some(down), biases @ ..] = n.inputs() else {
        return false;
    };
    n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && n.op_type == "BlockQuantizedSwiGLU"
        && matches!(n.outputs(),[Some(y)] if g.value(*y).dtype()==DataType::Float32)
        && biases.iter().all(Option::is_none)
        && g.effective_opset(n) == Some(1)
        && g.value(*x).dtype() == DataType::Float32
        && [gate, up, down]
            .iter()
            .all(|id| g.is_constant_initializer(**id) && g.value(**id).dtype() == DataType::Uint8)
}

#[cfg(test)]
mod tests;
