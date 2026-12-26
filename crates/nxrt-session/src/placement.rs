//! Resource-, hardware-capability-, and dynamic-control-aware [`PlacementPlanner`].
//!
//! Combines:
//! 1. **Hardware capabilities & calibrated rates** ([`EpHardwareProfile`],
//!    [`PlacementCostModel`]) — dynamic-shape support, tensor rank/element limits,
//!    preferred quantization formats, roofline bandwidth/compute rates, and
//!    unified vs. discrete memory topology.
//! 2. **Live resource budgets** ([`MemoryGovernor`] / explicit remaining device
//!    byte budgets) — spilling lower-value-density partitions to eligible
//!    fallback EPs with explicit rationale when device memory is constrained,
//!    while crediting weights already resident in a [`SharedWeightGroup`] at
//!    zero incremental byte cost.
//! 3. **Dynamic caller control** ([`PlacementControl`]) — hard constraints
//!    (`pin_region`, `exclude_ep`, `require_exclusive`), soft preferences
//!    (`max_device_bytes`, `latency_vs_memory_bias`, `kv_placement`), and
//!    phase-specific overrides (Prefill vs. Decode cost asymmetry).
//!
//! All placement rules are strictly model-, vendor-, and EP-agnostic (`RULES.md`
//! Rule 2, Rule 4, Rule 10): driven solely by ONNX IR structure, declared
//! capabilities, calibrated rates, live budgets, and explicit caller controls.
//! Convex partitioning and transfer deduplication reuse [`crate::hetero`]
//! directly so there is one single partitioning mechanism across the runtime.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use nxrt_cost_model::{
    Cost, DeviceKey, EpHardwareProfile, ExecutionPhase, HostMemoryKind, MemoryTopology,
    NodeWorkloadAnalysis, PhaseKind, PlacementCostModel, RooflineRegime, WorkloadClass,
    analyze_graph, tensor_storage_bytes,
};
use nxrt_ep_api::abi::{NativeLeafDecline, NativeLeafSingleton};
use nxrt_ep_api::{EpId, ExecutionProvider, SharedWeightGroup, WeightId};
use nxrt_executor::legalize_for_placement;
use nxrt_ir::{DeviceId, Graph, NodeId, ValueId, WeightRef};
use nxrt_loader::{OnnxLoadLimits, WeightStore};
use nxrt_memory_api::Tier;
use nxrt_memory_governor::MemoryGovernor;

use crate::error::{Result, SessionError};
use crate::executor::executor_owns_node;
use crate::hetero::{
    DeviceBuild, DeviceCoverVisit, DeviceHostTrialOrder, HeterogeneousPlan, HostCompilerFork,
    HostCoverSearchPolicy, HostOfferConstraints, HostPinReservations, HostRegionOffers,
    MixedHostWorkCache, ProviderPlacement, plan_assigned,
};
use crate::plugin_provider::{MAX_OPTIONAL_DEVICE_REGION_PROBES, resident_device_plugin};
use crate::session_plan::SessionPlan;

#[cfg(test)]
std::thread_local! {
    pub(crate) static SCORED_SOURCE_LEAF_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One execution provider candidate participating in placement planning.
#[derive(Clone)]
pub struct EpCandidate {
    /// Runtime-local provider identifier.
    pub ep: EpId,
    /// Execution provider used for capability checks and partition execution.
    pub provider: Arc<dyn ExecutionProvider>,
    /// Hardware capabilities and calibrated rate profile for this provider.
    pub hardware_profile: EpHardwareProfile,
    /// Optional explicit remaining device byte budget (intersected with live
    /// `MemoryGovernor`, `hardware_profile.memory_capacity_bytes`, and
    /// `PlacementControl::max_device_bytes` via `min`).
    pub remaining_device_bytes: Option<u64>,
}

impl EpCandidate {
    /// Construct a candidate with an explicit [`EpHardwareProfile`].
    pub fn new(
        ep: EpId,
        provider: Arc<dyn ExecutionProvider>,
        hardware_profile: EpHardwareProfile,
    ) -> Self {
        Self {
            ep,
            provider,
            hardware_profile,
            remaining_device_bytes: None,
        }
    }

    /// Construct a candidate using the provider's self-reported
    /// [`ExecutionProvider::hardware_profile`] or an honest uncalibrated default
    /// matching its device locality.
    pub fn from_provider(ep: EpId, provider: Arc<dyn ExecutionProvider>) -> Self {
        let topology = if provider.device_id().is_host_accessible() {
            MemoryTopology::UnifiedHost
        } else {
            MemoryTopology::DiscreteDevice
        };
        let hardware_profile = provider.hardware_profile().unwrap_or_else(|| {
            EpHardwareProfile::new(provider.name()).with_memory_topology(topology)
        });
        Self::new(ep, provider, hardware_profile)
    }

    /// Set an explicit remaining device memory budget in bytes.
    #[must_use]
    pub fn with_remaining_device_bytes(mut self, bytes: u64) -> Self {
        self.remaining_device_bytes = Some(bytes);
        self
    }

    /// Sample live available bytes from `governor` (`Tier::Host` for
    /// host-accessible EPs, `Tier::Device` for discrete accelerators), clamping
    /// against any already-configured remaining byte budget.
    #[must_use]
    pub fn with_memory_governor(mut self, governor: &dyn MemoryGovernor) -> Self {
        let tier = if self.provider.device_id().is_host_accessible() {
            Tier::Host
        } else {
            Tier::Device
        };
        let avail = governor.available(tier);
        self.remaining_device_bytes = Some(
            self.remaining_device_bytes
                .map_or(avail, |prev| prev.min(avail)),
        );
        self
    }
}

/// Structural selector identifying a region of a graph for caller placement
/// constraints — never keyed by model name or vendor string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionSelector {
    /// Explicit set of graph node IDs.
    Nodes(BTreeSet<NodeId>),
    /// Producer node (if any) and direct consumer nodes of a graph [`ValueId`].
    ValueRegion(ValueId),
    /// Half-open slice `[start, end)` in topological node order.
    TopologicalSlice { start: usize, end: usize },
    /// Every node structurally classified into `WorkloadClass`.
    Workload(WorkloadClass),
}

impl RegionSelector {
    fn describe(&self) -> String {
        match self {
            Self::Nodes(ids) => format!("Nodes({} nodes)", ids.len()),
            Self::ValueRegion(v) => format!("ValueRegion(value#{})", v.0),
            Self::TopologicalSlice { start, end } => format!("TopologicalSlice({start}..{end})"),
            Self::Workload(class) => format!("Workload({class:?})"),
        }
    }

    fn validate_against_graph(&self, graph: &Graph) -> Result<()> {
        match self {
            Self::Nodes(ids) => {
                for &nid in ids {
                    if graph.try_node(nid).is_none() {
                        return Err(SessionError::Internal(format!(
                            "PlacementControl::pin_region({}) references stale or missing node#{}; select live NodeIds from the current graph revision",
                            self.describe(),
                            nid.0
                        )));
                    }
                }
            }
            Self::ValueRegion(vid) => {
                if graph.try_value(*vid).is_none() {
                    return Err(SessionError::Internal(format!(
                        "PlacementControl::pin_region({}) references stale or missing value#{}; select live ValueIds from the current graph revision",
                        self.describe(),
                        vid.0
                    )));
                }
            }
            Self::TopologicalSlice { .. } | Self::Workload(_) => {}
        }
        Ok(())
    }

    fn matches(
        &self,
        graph: &Graph,
        node_id: NodeId,
        topo_index: usize,
        workload_class: impl FnOnce() -> WorkloadClass,
    ) -> bool {
        match self {
            Self::Nodes(ids) => ids.contains(&node_id),
            Self::ValueRegion(vid) => {
                let Some(val) = graph.try_value(*vid) else {
                    return false;
                };
                let is_producer = val.producer() == Some(node_id);
                let is_consumer = graph
                    .node(node_id)
                    .inputs()
                    .iter()
                    .flatten()
                    .any(|&in_v| in_v == *vid);
                is_producer || is_consumer
            }
            Self::TopologicalSlice { start, end } => topo_index >= *start && topo_index < *end,
            Self::Workload(class) => *class == workload_class(),
        }
    }
}

/// Caller preference for attention / KV-cache placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvPlacementPreference {
    /// Let hardware capabilities, calibrated rates, and budgets decide.
    #[default]
    Auto,
    /// Prefer host-accessible EPs for dynamic growing KV caches.
    HostDynamic,
    /// Prefer non-host accelerator EPs for fixed-capacity static KV caches.
    DeviceStatic,
}

/// Phase-specific overrides (e.g., Prefill vs. Decode cost asymmetry).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhasePlacementOverride {
    /// Override `latency_vs_memory_bias` for this phase.
    pub latency_vs_memory_bias: Option<f32>,
    /// Override `kv_placement` for this phase.
    pub kv_placement: Option<KvPlacementPreference>,
    /// Additional per-EP device byte ceilings applied during this phase.
    pub max_device_bytes: BTreeMap<EpId, u64>,
    /// Additional region pins applied during this phase (evaluated after base
    /// pins so phase-specific pins take precedence).
    pub pinned_regions: Vec<(RegionSelector, EpId)>,
    /// Additional EPs excluded during this phase.
    pub excluded_eps: BTreeSet<EpId>,
}

/// Dynamic runtime placement controls supplied by the caller.
#[derive(Clone, Debug)]
pub struct PlacementControl {
    /// Hard region-to-EP pins (fail closed if the target EP cannot host the
    /// pinned nodes or lacks budget for them in the native planner).
    /// Host cover comparison checks ownership on caller-admitted covers.
    pub pinned_regions: Vec<(RegionSelector, EpId)>,
    /// EPs forbidden from hosting any node.
    pub excluded_eps: BTreeSet<EpId>,
    /// If set, every node must be placed on this EP (fail closed on any
    /// unsupported node or insufficient budget in the native planner).
    /// Host cover comparison checks ownership on caller-admitted covers.
    pub require_exclusive: Option<EpId>,
    /// Soft/caller per-EP device memory ceilings (bytes), intersected with
    /// live `MemoryGovernor` availability and hardware capacity via `min`.
    pub max_device_bytes: BTreeMap<EpId, u64>,
    /// Trade-off in `[0.0, 1.0]`: `0.0` minimizes device memory footprint,
    /// `0.5` is balanced, `1.0` minimizes estimated latency aggressively.
    pub latency_vs_memory_bias: f32,
    /// KV-cache / attention placement preference (`Auto`, `HostDynamic`,
    /// `DeviceStatic`).
    pub kv_placement: KvPlacementPreference,
    /// Active execution phase used to estimate traffic, arithmetic intensity,
    /// and apply phase-specific overrides.
    pub phase: ExecutionPhase,
    /// Optional overrides keyed by [`PhaseKind`] (`Prefill`, `Decode`, `General`).
    pub phase_overrides: BTreeMap<PhaseKind, PhasePlacementOverride>,
    /// Optional [`SharedWeightGroup`] so weights already resident on an EP are
    /// credited at zero incremental device memory cost.
    pub shared_weight_group: Option<SharedWeightGroup>,
}

impl Default for PlacementControl {
    fn default() -> Self {
        Self {
            pinned_regions: Vec::new(),
            excluded_eps: BTreeSet::new(),
            require_exclusive: None,
            max_device_bytes: BTreeMap::new(),
            latency_vs_memory_bias: 0.5,
            kv_placement: KvPlacementPreference::Auto,
            phase: ExecutionPhase::General,
            phase_overrides: BTreeMap::new(),
            shared_weight_group: None,
        }
    }
}

impl PlacementControl {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn pin_region(mut self, selector: RegionSelector, ep: EpId) -> Self {
        self.pinned_regions.push((selector, ep));
        self
    }

    #[must_use]
    pub fn exclude_ep(mut self, ep: EpId) -> Self {
        self.excluded_eps.insert(ep);
        self
    }

    #[must_use]
    pub fn require_exclusive(mut self, ep: EpId) -> Self {
        self.require_exclusive = Some(ep);
        self
    }

    #[must_use]
    pub fn max_device_bytes(mut self, ep: EpId, bytes: u64) -> Self {
        self.max_device_bytes.insert(ep, bytes);
        self
    }

    #[must_use]
    pub fn latency_vs_memory_bias(mut self, bias: f32) -> Self {
        self.latency_vs_memory_bias = bias.clamp(0.0, 1.0);
        self
    }

    #[must_use]
    pub fn kv_placement(mut self, pref: KvPlacementPreference) -> Self {
        self.kv_placement = pref;
        self
    }

    #[must_use]
    pub fn phase(mut self, phase: ExecutionPhase) -> Self {
        self.phase = phase;
        self
    }

    #[must_use]
    pub fn phase_override(mut self, kind: PhaseKind, ov: PhasePlacementOverride) -> Self {
        self.phase_overrides.insert(kind, ov);
        self
    }

    #[must_use]
    pub fn with_shared_weight_group(mut self, group: SharedWeightGroup) -> Self {
        self.shared_weight_group = Some(group);
        self
    }
}

/// Explicit, human-readable reason why a partition was assigned to its EP.
#[derive(Clone, Debug, PartialEq)]
pub enum PlacementRationale {
    /// Pinned by a hard caller [`RegionSelector`] constraint.
    PinnedByCaller { selector: String },
    /// Assigned to the effective pinned provider because mixed placement is disabled.
    HomogeneousPinRequirement,
    /// Forced by `PlacementControl::require_exclusive`.
    ExclusiveRequirement,
    /// Assigned as part of a complete declared Host cover.
    DeclaredHostCover,
    /// Assigned as part of a cheaper complete calibrated region cover.
    CheaperRegionCover,
    /// Selected by calibrated cost model (compute + transfer + dispatch).
    BestCostModel {
        estimated_time_us: f64,
        regime: RooflineRegime,
        arithmetic_intensity: Option<f64>,
        ridge_point: Option<f64>,
    },
    /// Selected by hardware capability / quantization / structural workload fit.
    HardwareCapabilityMatch { detail: String },
    /// Selected by explicit KV placement preference (`HostDynamic` / `DeviceStatic`).
    KvPlacementPolicy { preference: KvPlacementPreference },
    /// Selected due to an active phase override.
    PhaseOverride {
        phase: ExecutionPhase,
        detail: String,
    },
    /// Preferred EP exceeded its device byte budget; spilled to fallback EP.
    BudgetFallback {
        preferred_ep: EpId,
        preferred_ep_name: String,
        required_bytes: u64,
        available_bytes: u64,
        reason: String,
    },
    /// Higher-priority / faster EP(s) declined due to operator or hardware limits.
    CapabilityFallback { rejected_eps: Vec<String> },
    /// Preferred EP was excluded by caller `PlacementControl::exclude_ep`.
    ExcludedEpFallback { excluded_ep: EpId },
    /// Placed by candidate priority order (no calibrated rates distinguished EPs).
    PriorityFallback,
}

impl fmt::Display for PlacementRationale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PinnedByCaller { selector } => write!(f, "pinned by caller ({selector})"),
            Self::HomogeneousPinRequirement => {
                write!(
                    f,
                    "effective pin fixes the provider with mixed placement disabled"
                )
            }
            Self::ExclusiveRequirement => write!(f, "exclusive EP requirement"),
            Self::DeclaredHostCover => write!(f, "complete declared Host cover"),
            Self::CheaperRegionCover => {
                write!(f, "lower estimated cost for the complete region cover")
            }
            Self::BestCostModel {
                estimated_time_us,
                regime,
                arithmetic_intensity,
                ridge_point,
            } => {
                write!(
                    f,
                    "best calibrated cost ({estimated_time_us:.2} us, {regime:?}"
                )?;
                if let Some(ai) = arithmetic_intensity {
                    write!(f, ", AI={ai:.2} FLOP/B")?;
                }
                if let Some(rp) = ridge_point {
                    write!(f, ", ridge={rp:.2} FLOP/B")?;
                }
                write!(f, ")")
            }
            Self::HardwareCapabilityMatch { detail } => {
                write!(f, "hardware capability match ({detail})")
            }
            Self::KvPlacementPolicy { preference } => {
                write!(f, "KV placement policy ({preference:?})")
            }
            Self::PhaseOverride { phase, detail } => {
                write!(f, "phase override {phase:?} ({detail})")
            }
            Self::BudgetFallback {
                preferred_ep_name,
                required_bytes,
                available_bytes,
                reason,
                ..
            } => write!(
                f,
                "budget fallback from '{preferred_ep_name}': required {required_bytes} B > available {available_bytes} B ({reason})"
            ),
            Self::CapabilityFallback { rejected_eps } => {
                write!(
                    f,
                    "capability fallback (declined: {})",
                    rejected_eps.join("; ")
                )
            }
            Self::ExcludedEpFallback { excluded_ep } => {
                write!(
                    f,
                    "fallback after EpId({}) excluded by caller",
                    excluded_ep.0
                )
            }
            Self::PriorityFallback => write!(f, "candidate priority order"),
        }
    }
}

/// Per-partition placement, cost, resource, and rationale record.
#[derive(Clone, Debug)]
pub struct PartitionPlacementRecord {
    pub partition_index: usize,
    pub ep: EpId,
    pub ep_name: String,
    pub device: DeviceId,
    pub nodes: Vec<NodeId>,
    pub workload_class: WorkloadClass,
    pub estimated_compute_cost: Option<Cost>,
    /// Cost of the incoming realizations first materialized by this
    /// partition. Later consumers are not charged for reusing them.
    pub estimated_transfer_in_cost: Option<Cost>,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub shared_weight_bytes_saved: u64,
    pub arithmetic_intensity: Option<f64>,
    pub regime: RooflineRegime,
    pub rationale: PlacementRationale,
}

/// Per-EP aggregated resource usage and budget summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpResourceSummary {
    pub ep: EpId,
    pub ep_name: String,
    pub device: DeviceId,
    pub budget_bytes: Option<u64>,
    pub assigned_weight_bytes: u64,
    pub assigned_activation_bytes: u64,
    pub shared_weight_bytes_saved: u64,
    pub partition_count: usize,
    pub node_count: usize,
    pub spilled_partition_count: usize,
}

/// Explicit, inspectable result of [`PlacementPlanner::plan`].
#[derive(Clone, Debug)]
pub struct PlacementPlan {
    /// Planned convex partitions and deduplicated cross-EP transfers.
    /// For an exclusive Device assignment this records the owner, not the
    /// compiled regions; see [`crate::InferenceSession::heterogeneous_plan`].
    pub heterogeneous: HeterogeneousPlan,
    /// Per-partition cost, resource, and rationale records (1:1 with
    /// `heterogeneous.partitions`).
    pub partitions: Vec<PartitionPlacementRecord>,
    /// Per-EP resource consumption and budget utilization summary.
    pub ep_summaries: Vec<EpResourceSummary>,
    /// Modeled uploads and readbacks at the Host-facing API, not cross-EP
    /// edges. Deferred whole-Device assignments do not model these copies.
    pub public_device_copies: Vec<PublicDeviceCopyCost>,
    /// Sum of partition, transfer, and public Device copy estimates. `None`
    /// if any required cost is unknown. A sum of lower bounds is a lower bound.
    pub total_estimated_time: Option<Duration>,
    /// `true` if any partition, transfer, or public Device copy estimate was
    /// an optimistic lower bound ([`Cost::is_lower_bound`]).
    pub has_lower_bound_estimates: bool,
    /// A complete calibrated cover replaced the highest-priority admitted cover.
    pub selected_by_region_cost: bool,
    /// Execution phase this plan was generated for.
    pub phase: ExecutionPhase,
    /// Effective KV placement preference applied.
    pub kv_placement: KvPlacementPreference,
}

/// One public Device copy required by ordinary Host-facing tensor execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PublicDeviceCopyCost {
    pub value: ValueId,
    /// Owner of the Device-side realization.
    pub device_ep: EpId,
    pub from: DeviceId,
    pub to: DeviceId,
    pub cost: Option<Cost>,
}

/// Cost of the lowered program and its realized boundary copies. These are
/// sequential model estimates, not measured latency or admitted storage.
#[derive(Clone, Debug, PartialEq)]
pub struct LoweredCoverCost {
    /// Costs in `HeterogeneousPlan::partitions` order, including a dispatch per region.
    pub regions: Vec<Option<Cost>>,
    /// Costs in `HeterogeneousPlan::transfers` order. Each realized copy is counted once.
    pub transfers: Vec<Option<Cost>>,
    /// Public Device copies not included in the cross-provider transfer DAG.
    pub public_device_copies: Vec<PublicDeviceCopyCost>,
    /// `None` if any component or the sum is unknown. A known lower bound
    /// is flagged and must not decide placement.
    pub total: Option<Cost>,
}

impl LoweredCoverCost {
    pub(crate) fn comparable_time(&self) -> Option<Duration> {
        self.total
            .filter(|cost| !cost.is_lower_bound)
            .map(|cost| cost.time)
    }

    pub(crate) fn is_cheaper_than(&self, other: &Self) -> bool {
        self.comparable_time()
            .zip(other.comparable_time())
            .is_some_and(|(new, current)| new < current)
    }
}

impl PlacementPlan {
    pub(crate) fn record_whole_device(
        &mut self,
        ep: EpId,
        device: DeviceId,
        nodes: &HashMap<NodeId, EpId>,
    ) -> Result<()> {
        if self.heterogeneous.node_placement != *nodes
            || !self.heterogeneous.transfers.is_empty()
            || self.heterogeneous.partitions.iter().any(|part| {
                part.ep != ep || (!part.device.is_host_accessible() && part.device != device)
            })
        {
            return Err(SessionError::Internal(format!(
                "compiled Device cover on EpId({}) and {:?} does not match the whole-graph assignment; rebuild placement with the registered provider",
                ep.0, device,
            )));
        }
        for part in &mut self.heterogeneous.partitions {
            part.device = device;
        }
        for part in &mut self.partitions {
            part.device = device;
        }
        for summary in &mut self.ep_summaries {
            if summary.ep == ep {
                summary.device = device;
            }
        }
        Ok(())
    }

    /// Human-readable multi-line diagnostic summary covering every partition,
    /// EP budget utilization, and fallback rationale.
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "PlacementPlan (phase={:?}, kv={:?}, partitions={}, transfers={})",
            self.phase,
            self.kv_placement,
            self.partitions.len(),
            self.heterogeneous.transfers.len()
        );
        if self.selected_by_region_cost {
            let _ = writeln!(out, "  selection: lower calibrated region-cover cost");
        }
        if !self.public_device_copies.is_empty() {
            let _ = writeln!(
                out,
                "  public Device copies: {}",
                self.public_device_copies.len()
            );
        }
        for rec in &self.partitions {
            let time_str = rec
                .estimated_compute_cost
                .map(|c| {
                    let suffix = if c.is_lower_bound {
                        " (lower-bound)"
                    } else {
                        ""
                    };
                    format!("{:.2}us{suffix}", c.time.as_secs_f64() * 1.0e6)
                })
                .unwrap_or_else(|| "uncalibrated".to_string());
            let _ = writeln!(
                out,
                "  partition#{}: ep='{}' ({}:{}) nodes={} class={:?} weights={}B act={}B shared_saved={}B time={} | {}",
                rec.partition_index,
                rec.ep_name,
                rec.device.device_type.trace_name(),
                rec.device.index,
                rec.nodes.len(),
                rec.workload_class,
                rec.weight_bytes,
                rec.activation_bytes,
                rec.shared_weight_bytes_saved,
                time_str,
                rec.rationale
            );
        }
        for ep in &self.ep_summaries {
            let budget = ep
                .budget_bytes
                .map(|b| format!("{b}B"))
                .unwrap_or_else(|| "unbounded".to_string());
            let _ = writeln!(
                out,
                "  ep '{}': budget={} assigned_weights={}B assigned_act={}B shared_saved={}B partitions={} spilled={}",
                ep.ep_name,
                budget,
                ep.assigned_weight_bytes,
                ep.assigned_activation_bytes,
                ep.shared_weight_bytes_saved,
                ep.partition_count,
                ep.spilled_partition_count
            );
        }
        out
    }

    /// Extract one planned partition as a standalone, validated ONNX IR [`Graph`]
    /// using [`Graph::isolate_region`], preserving explicit boundary inputs,
    /// external initializers, lexical captures, and outputs.
    pub fn isolate_partition(&self, graph: &Graph, partition_index: usize) -> Result<Graph> {
        let source_graph = self
            .heterogeneous
            .legalized_graph
            .as_deref()
            .unwrap_or(graph);
        let part = self
            .heterogeneous
            .partitions
            .get(partition_index)
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "partition index {partition_index} is out of bounds (plan has {} partitions)",
                    self.heterogeneous.partitions.len()
                ))
            })?;
        let selected: BTreeSet<NodeId> = part.nodes.iter().copied().collect();
        let captures = source_graph.captured_inputs_by_node();
        let mut boundary: Vec<ValueId> = part.inputs.clone();
        let mut seen_boundary: BTreeSet<ValueId> = boundary.iter().copied().collect();
        for &nid in &part.nodes {
            for dep in source_graph
                .node(nid)
                .input_values()
                .chain(captures.get(&nid).into_iter().flatten().copied())
            {
                let produced_inside = source_graph
                    .value(dep)
                    .producer()
                    .is_some_and(|p| selected.contains(&p));
                if !produced_inside && seen_boundary.insert(dep) {
                    boundary.push(dep);
                }
            }
        }
        source_graph
            .isolate_region(&part.nodes, &boundary, &part.outputs)
            .map_err(|e| {
                SessionError::Internal(format!(
                    "failed to isolate partition#{partition_index} on EpId({}): {e}",
                    part.ep.0
                ))
            })
    }
}

/// Resource-, hardware-capability-, and dynamic-control-aware graph placement
/// planner.
pub struct PlacementPlanner {
    candidates: Vec<EpCandidate>,
    cost_model: PlacementCostModel,
    control: PlacementControl,
}

pub(crate) struct SessionRegionPlanning<'a> {
    pub(crate) model_path: Option<&'a std::path::Path>,
    pub(crate) preparation: crate::PreparationOptions,
    pub(crate) weights: &'a Arc<WeightStore>,
    pub(crate) compare_unpinned_covers: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionRegionScope {
    General,
    AuthoredRestricted,
    AuthoredDevicePins,
}

struct PricedRegionCover {
    plan: HeterogeneousPlan,
    cost: LoweredCoverCost,
    analyses: HashMap<NodeId, NodeWorkloadAnalysis>,
    selection: RegionCoverSelection,
}

#[derive(Default)]
struct RegionCoverSelection {
    // Pricing may choose a different grouping without changing a pinned owner.
    by_cost: bool,
    by_homogeneous_pin: bool,
}

#[derive(Clone, Debug)]
struct NodeDecision {
    ep: EpId,
    pinned: bool,
    score: f64,
    compute_cost: Option<Cost>,
    regime: RooflineRegime,
    rationale: PlacementRationale,
    /// Eligible candidates ordered best-first for deterministic budget spilling.
    ranked_alternatives: Vec<(EpId, f64, Option<Cost>, RooflineRegime)>,
}

fn initializer_storage_bytes(weight: &WeightRef) -> u64 {
    let elems = weight
        .dims()
        .iter()
        .fold(1u64, |acc, &dim| acc.saturating_mul(dim as u64));
    tensor_storage_bytes(weight.dtype(), elems)
}

#[derive(Default)]
struct ModeledFootprint {
    initializers: BTreeSet<ValueId>,
    weight_bytes: u64,
    peak_activation_bytes: u64,
}

impl ModeledFootprint {
    fn include(
        &mut self,
        analysis: &NodeWorkloadAnalysis,
        initializer_bytes: &HashMap<ValueId, u64>,
    ) {
        self.peak_activation_bytes = self
            .peak_activation_bytes
            .max(analysis.structure.activation_bytes);
        for &value in &analysis.initializer_values {
            if self.initializers.insert(value) {
                self.weight_bytes = self
                    .weight_bytes
                    .saturating_add(initializer_bytes.get(&value).copied().unwrap_or(0));
            }
        }
    }

    fn total_bytes(&self, shared_weight_bytes: u64) -> u64 {
        self.weight_bytes
            .saturating_sub(shared_weight_bytes)
            .saturating_add(self.peak_activation_bytes)
    }
}

#[derive(Default)]
struct ModeledCoverBudgets {
    owners: Vec<(EpId, u64)>,
    initializer_bytes: HashMap<ValueId, u64>,
}

struct ModeledBudgetDecline {
    ep: EpId,
    required: u64,
    ceiling: u64,
}

impl ModeledBudgetDecline {
    fn message(&self, provider: &str) -> String {
        let Self {
            ep,
            required,
            ceiling,
        } = self;
        format!(
            "A rejected assignment requires {required} bytes on '{provider}' (EpId({})), which exceeds its budget of {ceiling} bytes; choose a provider with sufficient capacity or adjust the placement ceiling",
            ep.0,
        )
    }
}

impl ModeledCoverBudgets {
    fn new(
        graph: &Graph,
        owners: impl IntoIterator<Item = EpId>,
        effective_budgets: &HashMap<EpId, Option<u64>>,
    ) -> Self {
        let owners: Vec<_> = owners
            .into_iter()
            .filter_map(|ep| effective_budgets[&ep].map(|budget| (ep, budget)))
            .collect();
        if owners.is_empty() {
            return Self::default();
        }
        let initializer_bytes = graph
            .initializers()
            .iter()
            .map(|(&id, weight)| (id, initializer_storage_bytes(weight)))
            .collect();
        Self {
            owners,
            initializer_bytes,
        }
    }

    fn decline(
        &self,
        plan: &HeterogeneousPlan,
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
    ) -> Option<ModeledBudgetDecline> {
        self.owners.iter().find_map(|&(ep, ceiling)| {
            self.decline_owner(
                ep,
                ceiling,
                plan.partitions
                    .iter()
                    .filter(|part| part.ep == ep)
                    .flat_map(|part| part.nodes.iter().copied()),
                analyses,
            )
        })
    }

    fn decline_required_assignment<I: Iterator<Item = (NodeId, EpId)>>(
        &self,
        assignment: impl Fn() -> I,
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
    ) -> Option<ModeledBudgetDecline> {
        self.owners.iter().find_map(|&(ep, ceiling)| {
            self.decline_owner(
                ep,
                ceiling,
                assignment().filter_map(|(node, owner)| (owner == ep).then_some(node)),
                analyses,
            )
        })
    }

    fn decline_owner(
        &self,
        ep: EpId,
        ceiling: u64,
        nodes: impl IntoIterator<Item = NodeId>,
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
    ) -> Option<ModeledBudgetDecline> {
        let mut footprint = ModeledFootprint::default();
        for node in nodes {
            footprint.include(&analyses[&node], &self.initializer_bytes);
        }
        let required = footprint.total_bytes(0);
        (required > ceiling).then_some(ModeledBudgetDecline {
            ep,
            required,
            ceiling,
        })
    }
}

#[derive(Clone)]
struct HardPlacementConstraints<'a> {
    exclusive: Option<EpId>,
    excluded: BTreeSet<EpId>,
    pins: Vec<&'a (RegionSelector, EpId)>,
}

impl HardPlacementConstraints<'_> {
    fn allows_provider(&self, ep: EpId) -> bool {
        self.exclusive.is_none_or(|required| ep == required) && !self.excluded.contains(&ep)
    }

    fn pins_use_source_node_ids(&self) -> bool {
        self.pins
            .iter()
            .all(|(selector, _)| matches!(selector, RegionSelector::Nodes(_)))
    }

    fn validate_source(&self, graph: &Graph) -> Result<()> {
        for (selector, _) in &self.pins {
            selector.validate_against_graph(graph)?;
        }
        Ok(())
    }

    fn pin_for(
        &self,
        graph: &Graph,
        node: NodeId,
        topo_index: usize,
        mut workload: impl FnMut() -> WorkloadClass,
    ) -> Option<(EpId, String)> {
        self.pins
            .iter()
            .rev()
            .find(|(selector, _)| selector.matches(graph, node, topo_index, &mut workload))
            .map(|(selector, ep)| (*ep, selector.describe()))
    }

    fn resolve_pins(
        &self,
        graph: &Graph,
        mut workload: impl FnMut(NodeId) -> WorkloadClass,
    ) -> Result<HashMap<NodeId, (EpId, String)>> {
        let mut pinned = HashMap::new();
        if !self.pins.is_empty() {
            for (index, node) in graph.topological_order()?.into_iter().enumerate() {
                if let Some(pin) = self.pin_for(graph, node, index, || workload(node)) {
                    pinned.insert(node, pin);
                }
            }
        }
        Ok(pinned)
    }
}

fn implicit_host_compiler(provider: &dyn ExecutionProvider) -> bool {
    provider.host_region_compiler().is_some() && allows_implicit_host_compiler(provider)
}

pub(super) fn allows_implicit_host_compiler(provider: &dyn ExecutionProvider) -> bool {
    provider.device_id().is_host_accessible()
        && provider
            .as_any()
            .and_then(|any| any.downcast_ref::<crate::PluginExecutionProvider>())
            .map_or_else(
                || !provider.handles_ep_context_in_custom_passes(),
                |plugin| !plugin.has_ep_context_configuration(),
            )
}

pub(crate) fn compile_only_host_compiler(provider: &dyn ExecutionProvider) -> bool {
    implicit_host_compiler(provider)
        && provider.requires_closed_source_regions()
        && resident_device_plugin(provider).is_none()
}

fn governed_device_cohort_host<'a>(
    providers: impl Iterator<Item = &'a ProviderPlacement> + Clone,
) -> Option<&'a ProviderPlacement> {
    let host = providers
        .clone()
        .find(|slot| resident_device_plugin(slot.provider.as_ref()).is_none())?;
    if !implicit_host_compiler(host.provider.as_ref())
        || host.provider.requires_exclusive_graph_claim()
    {
        return None;
    }
    let mut devices = providers.filter(|slot| slot.ep != host.ep).peekable();
    devices.peek()?;
    devices
        .all(|slot| {
            resident_device_plugin(slot.provider.as_ref()).is_some_and(|plugin| {
                plugin.requests_governed_device_cover()
                    && Arc::ptr_eq(plugin.host_context(), &host.provider)
            })
        })
        .then_some(host)
}

fn supports_closed_device_cohort<'a>(
    providers: impl Iterator<Item = &'a ProviderPlacement> + Clone,
) -> bool {
    providers
        .clone()
        .all(|slot| slot.provider.requires_closed_source_regions())
        && governed_device_cohort_host(providers).is_some()
}

fn supports_closed_cover_priority(providers: &[ProviderPlacement]) -> bool {
    providers.iter().all(|slot| {
        slot.provider.requires_closed_source_regions()
            && implicit_host_compiler(slot.provider.as_ref())
    }) || supports_closed_device_cohort(providers.iter())
}

fn pinned_live_functions(
    source: &Graph,
    pinned: &HashMap<NodeId, (EpId, String)>,
) -> Option<Vec<(NodeId, EpId)>> {
    if !crate::hetero::is_unprepared_region_source(source) {
        return None;
    }

    let calls = source
        .nodes()
        .iter()
        .filter(|(_, node)| {
            source
                .model_functions
                .contains_key(&nxrt_ir::ModelFunctionKey::from_node(node))
        })
        .map(|(id, _)| pinned.get(&id).map(|(ep, _)| (id, *ep)))
        .collect::<Option<Vec<_>>>()?;
    (!calls.is_empty()).then_some(calls)
}

fn certify_governed_cover_devices<'a>(
    devices: impl Iterator<Item = &'a ProviderPlacement>,
) -> Result<bool> {
    for slot in devices {
        let Some(plugin) = resident_device_plugin(slot.provider.as_ref()) else {
            return Ok(false);
        };
        if !matches!(
            plugin.device_placement()?,
            Some(crate::plugin_provider::DevicePlacement::Governed(_))
        ) {
            tracing::trace!(
                ep = slot.ep.0,
                "keeping existing placement for a Device without independent Compile"
            );
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn has_governed_host_resources(provider: &dyn ExecutionProvider) -> bool {
    provider.resource_domain().is_some() || provider.host_payload_funding().is_some()
}

pub(super) fn validate_unrestricted_host_compiler(
    ep: EpId,
    registration: &Arc<dyn ExecutionProvider>,
    compiler: &Arc<dyn ExecutionProvider>,
) -> Result<()> {
    let incompatible = if has_governed_host_resources(compiler.as_ref()) {
        Some("the fork introduced governed Host resources")
    } else if !implicit_host_compiler(compiler.as_ref()) {
        Some("the fork cannot offer ordinary caller-bound Host regions")
    } else if resident_device_plugin(compiler.as_ref()).is_some() {
        Some("the fork introduced Device placement")
    } else {
        None
    };
    if let Some(reason) = incompatible {
        return Err(SessionError::Internal(format!(
            "provider '{}' (EpId({})) returned an incompatible Host compiler fork: {reason}; preserve the registered Host admission contract when forking",
            registration.name(),
            ep.0,
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ShapeAdmission {
    SourceNodes,
    StaticRegionPorts,
}

fn hardware_rejection(
    analysis: &NodeWorkloadAnalysis,
    profile: &EpHardwareProfile,
    shapes: ShapeAdmission,
) -> Option<String> {
    if matches!(shapes, ShapeAdmission::SourceNodes)
        && analysis.has_dynamic_shapes
        && !profile.supports_dynamic_shapes()
    {
        return Some("node has dynamic/symbolic shapes but EP is FixedOnly".into());
    }
    if let Err(error) =
        profile.check_tensor_limits(analysis.max_tensor_rank, analysis.max_tensor_elements)
    {
        return Some(error);
    }
    if let Some(format) = &analysis.structure.quantization_format
        && !profile.supports_quantization(format)
    {
        return Some(format!(
            "quantization format {format:?} unsupported by hardware profile"
        ));
    }
    None
}

pub(crate) struct HostCoverConstraints<'a> {
    hard: HardPlacementConstraints<'a>,
    pinned_nodes: HashMap<NodeId, (EpId, String)>,
}

impl HostCoverConstraints<'_> {
    pub(crate) fn pinned_owner(&self, node: NodeId) -> Option<EpId> {
        self.pinned_nodes.get(&node).map(|&(ep, _)| ep)
    }

    pub(crate) fn pins_cover_source(&self, node_count: usize) -> bool {
        self.pinned_nodes.len() == node_count
    }

    pub(crate) fn has_partial_pins(&self, node_count: usize) -> bool {
        !self.pinned_nodes.is_empty() && !self.pins_cover_source(node_count)
    }

    pub(crate) fn nodes_pinned_elsewhere(&self, ep: EpId) -> impl Iterator<Item = NodeId> + '_ {
        self.pinned_nodes
            .iter()
            .filter_map(move |(&id, (owner, _))| (*owner != ep).then_some(id))
    }

    pub(crate) fn violation(&self, cover: &HeterogeneousPlan) -> Option<String> {
        cover
            .partitions
            .iter()
            .find_map(|partition| self.region_violation(partition.ep, &partition.nodes))
    }

    pub(crate) fn region_violation(&self, ep: EpId, nodes: &[NodeId]) -> Option<String> {
        if let Some(required) = self.hard.exclusive
            && ep != required
        {
            return Some(format!(
                "EpId({}) owns a region, but require_exclusive demands EpId({})",
                ep.0, required.0,
            ));
        }
        if self.hard.excluded.contains(&ep) {
            return Some(format!("excluded EpId({}) owns a region", ep.0));
        }
        for node in nodes {
            if let Some((required, selector)) = self.pinned_nodes.get(node)
                && *required != ep
            {
                return Some(format!(
                    "pin_region({selector}) requires node #{} on EpId({}), but its whole offer belongs to EpId({})",
                    node.0, required.0, ep.0,
                ));
            }
        }
        None
    }
}

impl PlacementPlanner {
    /// Create a planner over an ordered set of candidate EPs (front = highest
    /// default priority when calibrated costs are absent or tied).
    ///
    /// Each candidate keeps its own [`EpHardwareProfile`] so multiple EPs on
    /// the same physical [`DeviceKey`] never clobber one another's calibration.
    pub fn new(candidates: Vec<EpCandidate>) -> Self {
        Self {
            candidates,
            cost_model: PlacementCostModel::new(),
            control: PlacementControl::default(),
        }
    }

    /// Supply a calibrated [`PlacementCostModel`] (device-wide default rates +
    /// cross-device transfer matrix). A candidate's own calibrated rates take
    /// precedence over device-wide defaults when both are present.
    #[must_use]
    pub fn with_cost_model(mut self, model: PlacementCostModel) -> Self {
        self.cost_model = model;
        self
    }

    /// Resolve the effective [`nxrt_cost_model::DeviceProfile`] for one
    /// candidate EP without cross-candidate overwriting on shared physical devices.
    fn effective_device_profile<'a>(
        &'a self,
        cand: &'a EpCandidate,
        device: DeviceId,
    ) -> &'a nxrt_cost_model::DeviceProfile {
        if cand
            .hardware_profile
            .device_profile
            .memory_bandwidth
            .is_known()
            || cand
                .hardware_profile
                .device_profile
                .compute_throughput
                .is_known()
        {
            &cand.hardware_profile.device_profile
        } else if let Some(dev_prof) = self.cost_model.device_profile(&DeviceKey::from(device)) {
            dev_prof
        } else {
            &cand.hardware_profile.device_profile
        }
    }

    fn region_dispatch_overhead(&self, cand: &EpCandidate, device: DeviceId) -> Option<Duration> {
        cand.hardware_profile.dispatch_overhead.or_else(|| {
            self.cost_model
                .hardware_profile(&DeviceKey::from(device))
                .and_then(|profile| profile.dispatch_overhead)
        })
    }

    fn can_price_device_dispatch(&self, slot: &ProviderPlacement) -> Result<bool> {
        let Some(plugin) = resident_device_plugin(slot.provider.as_ref()) else {
            return Ok(false);
        };
        let Some(physical) =
            plugin.region_device(crate::hetero::DeviceCoverPolicy::DeviceOnly(slot.ep))?
        else {
            return Ok(false);
        };
        Ok(self
            .candidates
            .iter()
            .find(|candidate| candidate.ep == slot.ep)
            .is_some_and(|candidate| self.region_dispatch_overhead(candidate, physical).is_some()))
    }

    /// Constrain every candidate EP's budget using live available bytes from
    /// `governor` (`Tier::Host` for host-accessible EPs, `Tier::Device` for
    /// discrete device EPs).
    #[must_use]
    pub fn with_memory_governor(mut self, governor: &dyn MemoryGovernor) -> Self {
        self.candidates = self
            .candidates
            .into_iter()
            .map(|c| c.with_memory_governor(governor))
            .collect();
        self
    }

    /// Attach caller-facing dynamic [`PlacementControl`].
    #[must_use]
    pub fn with_control(mut self, control: PlacementControl) -> Self {
        self.control = control;
        self
    }

    fn hard_constraints(&self) -> Result<HardPlacementConstraints<'_>> {
        let known_eps: BTreeSet<_> = self
            .candidates
            .iter()
            .map(|candidate| candidate.ep)
            .collect();
        Self::resolve_hard_constraints(&self.control, &known_eps)
    }

    pub(super) fn controlled_compile_only_host_cohort<'a>(
        providers: &'a crate::ExecutionProviderOrder,
        control: &PlacementControl,
        strict_conversion: bool,
    ) -> Result<Option<Vec<&'a dyn ExecutionProvider>>> {
        let registered = std::iter::once(&providers.primary).chain(&providers.additional);
        // Leave Device placement outside this Host-only extension, even
        // when a Device registration is excluded.
        if providers.additional.is_empty()
            || control.require_exclusive.is_some()
            || !Self::supports_region_cover_preferences(control)
            || registered.clone().any(|provider| {
                !provider.device_id().is_host_accessible()
                    || resident_device_plugin(provider.as_ref()).is_some()
            })
        {
            return Ok(None);
        }
        let excluded = Self::effective_exclusions(control);
        if excluded.is_empty()
            || (strict_conversion
                && providers.primary.requires_exclusive_graph_claim()
                && !excluded.contains(&EpId(0)))
        {
            return Ok(None);
        }
        let eligible: Vec<_> = registered
            .clone()
            .zip(0..)
            .filter(|(_, index)| !excluded.contains(&EpId(*index)))
            .map(|(provider, _)| provider.as_ref())
            .collect();
        // Authored source only needs an eligible compiler. Strict keeps its
        // separate fixed-owner conversion proof.
        if eligible.is_empty()
            || (strict_conversion && eligible.len() == 1)
            || eligible.len() == providers.additional.len() + 1
            || !eligible
                .iter()
                .all(|&provider| compile_only_host_compiler(provider))
        {
            return Ok(None);
        }
        let known_eps = registered.zip(0..).map(|(_, index)| EpId(index)).collect();
        Self::resolve_hard_constraints(control, &known_eps)?;
        Ok(Some(eligible))
    }

    pub(super) fn fixed_compile_only_host_owner<'a>(
        providers: &'a crate::ExecutionProviderOrder,
        control: &PlacementControl,
    ) -> Result<Option<&'a crate::Provider>> {
        let registered = std::iter::once(&providers.primary).chain(&providers.additional);
        if providers.additional.is_empty()
            || control.shared_weight_group.is_some()
            || (control.require_exclusive.is_none()
                && !Self::supports_region_cover_preferences(control))
            || !registered.clone().all(|provider| {
                provider.device_id().is_host_accessible()
                    && resident_device_plugin(provider.as_ref()).is_none()
            })
            || !registered
                .clone()
                .any(|provider| compile_only_host_compiler(provider.as_ref()))
        {
            return Ok(None);
        }
        let known_eps = registered
            .clone()
            .zip(0..)
            .map(|(_, index)| EpId(index))
            .collect();
        let constraints = Self::resolve_hard_constraints(control, &known_eps)?;
        let mut allowed = registered
            .zip(0..)
            .filter(|(_, index)| constraints.allows_provider(EpId(*index)))
            .map(|(provider, _)| provider);
        let first = allowed.next();
        Ok(first.filter(|provider| {
            compile_only_host_compiler(provider.as_ref()) && allowed.next().is_none()
        }))
    }

    fn effective_exclusions(control: &PlacementControl) -> BTreeSet<EpId> {
        let mut excluded = control.excluded_eps.clone();
        if let Some(phase) = control.phase_overrides.get(&control.phase.kind()) {
            excluded.extend(phase.excluded_eps.iter().copied());
        }
        excluded
    }

    fn resolve_hard_constraints<'a>(
        control: &'a PlacementControl,
        known_eps: &BTreeSet<EpId>,
    ) -> Result<HardPlacementConstraints<'a>> {
        let phase_ov = control.phase_overrides.get(&control.phase.kind());
        let excluded = Self::effective_exclusions(control);
        let mut pins: Vec<_> = control.pinned_regions.iter().collect();
        if let Some(ov) = phase_ov {
            pins.extend(&ov.pinned_regions);
        }
        let exclusive = control.require_exclusive;
        if let Some(required) = exclusive {
            if !known_eps.contains(&required) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl::require_exclusive(EpId({})) does not match any registered candidate EP; register that EP or remove the exclusive constraint",
                    required.0,
                )));
            }
            if excluded.contains(&required) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: EpId({}) is both required exclusively and excluded; remove one of the conflicting constraints",
                    required.0,
                )));
            }
        }
        for (selector, ep) in &pins {
            if !known_eps.contains(ep) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl::pin_region({}) targets unknown EpId({}); register that EP before planning",
                    selector.describe(),
                    ep.0,
                )));
            }
            if excluded.contains(ep) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: pin_region({}) targets excluded EpId({}); un-exclude the EP or re-target the pin",
                    selector.describe(),
                    ep.0,
                )));
            }
            if let Some(required) = exclusive
                && required != *ep
            {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: pin_region({}) targets EpId({}) while require_exclusive demands EpId({}); align both constraints",
                    selector.describe(),
                    ep.0,
                    required.0,
                )));
            }
        }
        Ok(HardPlacementConstraints {
            exclusive,
            excluded,
            pins,
        })
    }

    fn has_caller_byte_ceilings(&self) -> bool {
        !self.control.max_device_bytes.is_empty()
            || self
                .control
                .phase_overrides
                .get(&self.control.phase.kind())
                .is_some_and(|ov| !ov.max_device_bytes.is_empty())
    }

    fn caller_byte_ceiling(&self, ep: EpId) -> Option<u64> {
        let phase_limit = self
            .control
            .phase_overrides
            .get(&self.control.phase.kind())
            .and_then(|ov| ov.max_device_bytes.get(&ep));
        self.control
            .max_device_bytes
            .get(&ep)
            .into_iter()
            .chain(phase_limit)
            .copied()
            .min()
    }

    fn has_supported_region_cover_preferences(&self) -> bool {
        Self::supports_region_cover_preferences(&self.control)
    }

    fn supports_region_cover_preferences(control: &PlacementControl) -> bool {
        control.shared_weight_group.is_none()
            && control.latency_vs_memory_bias == PlacementControl::default().latency_vs_memory_bias
            && control.kv_placement == KvPlacementPreference::Auto
            && control
                .phase_overrides
                .get(&control.phase.kind())
                .is_none_or(|ov| ov.latency_vs_memory_bias.is_none() && ov.kv_placement.is_none())
    }

    fn validate_region_cover_control(&self) -> Result<()> {
        if self.has_caller_byte_ceilings() || !self.has_supported_region_cover_preferences() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "region cover planning accepts pins, exclusions, and exclusivity, not memory ceilings or soft preferences; admit memory separately and use only hard placement controls here".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn host_cover_constraints(&self, graph: &Graph) -> Result<HostCoverConstraints<'_>> {
        self.validate_region_cover_control()?;
        let hard = self.hard_constraints()?;
        hard.validate_source(graph)?;
        let pinned_nodes = if hard.pins.is_empty() {
            HashMap::new()
        } else {
            let analysis = std::cell::LazyCell::new(|| analyze_graph(graph, self.control.phase));
            hard.resolve_pins(graph, |node| analysis.nodes[&node].workload_class)?
        };
        Ok(HostCoverConstraints { hard, pinned_nodes })
    }

    fn has_executor_placement_fallback(&self, graph: &Graph) -> bool {
        graph.nodes().is_empty()
            || (self.candidates.len() == 1 && graph.nodes().values().any(executor_owns_node))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Cold cover discovery shares source, controls, and the caller's preparation and budget"
    )]
    fn try_plan_controlled_region_cover(
        &self,
        graph: &Graph,
        limits: &OnnxLoadLimits,
        hard: &HardPlacementConstraints<'_>,
        effective_budgets: &HashMap<EpId, Option<u64>>,
        providers: &[ProviderPlacement],
        context: SessionRegionPlanning<'_>,
        scope: SessionRegionScope,
    ) -> Result<Option<PricedRegionCover>> {
        let caller_byte_ceilings = self.has_caller_byte_ceilings();
        if !self.has_supported_region_cover_preferences() {
            tracing::trace!("keeping legacy placement for unsupported Host preferences");
            return Ok(None);
        }
        let mut source = graph.clone();
        // Keep discovery in canonical source coordinates. The ordinary
        // session ingress and the selected provider still validate semantics.
        source.normalize_domains();
        let plain_source = crate::hetero::is_plain_region_source(&source);
        let unprepared_source =
            plain_source || crate::hetero::can_skip_closed_provider_leaf_discovery(&source);
        let authored_host_pins = scope == SessionRegionScope::AuthoredRestricted;
        let authored_device_pins = scope == SessionRegionScope::AuthoredDevicePins;
        // Structural selectors can match nodes introduced by expansion.
        let function_source_with_exact_pins = !unprepared_source && hard.pins_use_source_node_ids();
        let can_audit_host_function_source = function_source_with_exact_pins
            && context.preparation.conversion != crate::OpsetConversionPolicy::Strict
            && source.subgraphs().is_empty()
            && crate::hetero::is_unprepared_region_source(&source)
            && providers.iter().all(|slot| {
                slot.provider.device_id().is_host_accessible()
                    && resident_device_plugin(slot.provider.as_ref()).is_none()
            });
        if !unprepared_source
            && ((authored_device_pins && !crate::hetero::is_unprepared_region_source(&source))
                || (authored_host_pins && !can_audit_host_function_source))
        {
            return Ok(None);
        }
        let fixed_budget_geometry =
            std::cell::LazyCell::new(|| crate::hetero::has_fixed_source_budget_geometry(&source));
        // Only a competing cover can use a separate Host allocation owner.
        // Without a configured CPU slot that owner would be the ordinary CPU.
        let restricted_resources = |ep, provider: &dyn ExecutionProvider| {
            effective_budgets[&ep].is_some() || has_governed_host_resources(provider)
        };
        let mixed_allocator = crate::session_build::explicit_mixed_cpu_owner(providers);
        let restricted_allocator = mixed_allocator
            .is_some_and(|owner| restricted_resources(owner.ep, owner.provider.as_ref()));
        let excluded_modeled_allocator = mixed_allocator.is_some_and(|owner| {
            hard.excluded.contains(&owner.ep)
                && effective_budgets[&owner.ep].is_some()
                && !has_governed_host_resources(owner.provider.as_ref())
        });
        let supports_fixed_host_budget = |provider: &dyn ExecutionProvider| {
            compile_only_host_compiler(provider)
                && !has_governed_host_resources(provider)
                && !self.has_executor_placement_fallback(&source)
                && *fixed_budget_geometry
        };
        let fixed_allocator_budget = mixed_allocator
            .filter(|owner| {
                restricted_allocator && supports_fixed_host_budget(owner.provider.as_ref())
            })
            .map(|owner| owner.ep);
        if caller_byte_ceilings
            && (!plain_source
                || (restricted_allocator
                    && !excluded_modeled_allocator
                    && fixed_allocator_budget.is_none()))
        {
            tracing::trace!(
                "keeping legacy placement for a non-plain source or restricted Host allocator"
            );
            return Ok(None);
        }
        let hetero_enabled = crate::session_build::hetero_placement_env_enabled(true);
        let can_compete = hetero_enabled && !restricted_allocator;
        if let Err(error) = hard.validate_source(&source) {
            if can_compete && !caller_byte_ceilings && scope == SessionRegionScope::General {
                return Err(error);
            }
            // Legacy function expansion can introduce the referenced ID.
            tracing::trace!(%error, "leaving pin validation to legacy placement");
            return Ok(None);
        }
        let mut analyses = None;
        let pinned = hard.resolve_pins(&source, |node| {
            analyses.get_or_insert_with(|| analyze_graph(&source, self.control.phase).nodes)[&node]
                .workload_class
        })?;
        let unpinned = pinned.is_empty();
        let allow_homogeneous_comparison = !hetero_enabled && !restricted_allocator && unpinned;
        let whole_only = !source.subgraphs().is_empty();
        let exclusive_host = |candidate: &EpCandidate| {
            candidate.provider.requires_exclusive_graph_claim()
                && implicit_host_compiler(candidate.provider.as_ref())
        };
        let pinned_owners: BTreeSet<_> = pinned.values().map(|(ep, _)| *ep).collect();
        // An exact compile-only pin on a live call needs a closed offer on
        // the original source. The expansion audit still charges every call,
        // and ordinary legalization remains available after a decline.
        let function_pin_requires_cover = can_audit_host_function_source
            && pinned.iter().any(|(&node, &(ep, _))| {
                source
                    .model_functions
                    .contains_key(&nxrt_ir::ModelFunctionKey::from_node(source.node(node)))
                    && self.candidates.iter().any(|candidate| {
                        candidate.ep == ep
                            && compile_only_host_compiler(candidate.provider.as_ref())
                    })
            });
        // Exact pins constrain source owners without forcing call expansion.
        // Standalone peers still need a live-call pin to enter this path.
        let host_function_source = function_pin_requires_cover
            || (can_audit_host_function_source
                && self
                    .candidates
                    .iter()
                    .filter(|candidate| !hard.excluded.contains(&candidate.ep))
                    .all(|candidate| compile_only_host_compiler(candidate.provider.as_ref())))
            || (function_source_with_exact_pins
                && crate::hetero::is_flat_host_region_source(&source));
        let pin_requires_cover = function_pin_requires_cover
            || (unprepared_source
                && !whole_only
                && self.candidates.iter().any(|candidate| {
                    pinned_owners.contains(&candidate.ep)
                        && compile_only_host_compiler(candidate.provider.as_ref())
                }));
        if authored_host_pins && !pin_requires_cover {
            return Ok(None);
        }
        let fully_pinned = pinned.len() == source.num_nodes();
        let fixed_device_ceiling = fully_pinned
            && (caller_byte_ceilings
                || pinned_owners
                    .iter()
                    .any(|ep| effective_budgets[ep].is_some()));
        let budgeted_device_cover = (can_compete || allow_homogeneous_comparison)
            && providers.iter().any(|slot| {
                resident_device_plugin(slot.provider.as_ref()).is_some()
                    && if fully_pinned {
                        fixed_device_ceiling && pinned_owners.contains(&slot.ep)
                    } else {
                        hard.allows_provider(slot.ep) && effective_budgets[&slot.ep].is_some()
                    }
            })
            && *fixed_budget_geometry;
        let fits_pins = |host, device| pinned_owners.iter().all(|&ep| ep == host || ep == device);
        if (!caller_byte_ceilings || budgeted_device_cover)
            && (can_compete || allow_homogeneous_comparison)
            && (!authored_device_pins || fully_pinned)
            && !source.nodes().is_empty()
        {
            // Unpinned work may choose an owner only if none of the
            // remaining providers has a standalone placement alternative.
            let assigned: Vec<_> = providers
                .iter()
                .filter(|slot| {
                    if fully_pinned {
                        pinned_owners.contains(&slot.ep)
                    } else {
                        !hard.excluded.contains(&slot.ep)
                    }
                })
                .collect();
            let closed_cohort = assigned
                .iter()
                .all(|slot| slot.provider.requires_closed_source_regions());
            // Pin every live call before deciding which calls need portable
            // expansion and which must be retained by the Device. A complete
            // owner assignment does not replace that cumulative audit.
            let pinned_calls = (!whole_only
                && !unprepared_source
                && (!fully_pinned || closed_cohort)
                && hard.pins_use_source_node_ids())
            .then(|| pinned_live_functions(&source, &pinned))
            .flatten();
            let unpinned_portable_source = can_compete
                && !unprepared_source
                && !whole_only
                && unpinned
                && hard.pins_use_source_node_ids()
                && crate::hetero::is_unprepared_region_source(&source);
            let region_only = !whole_only
                && closed_cohort
                && (unprepared_source || pinned_calls.is_some() || unpinned_portable_source);
            let defer_device_certification = unpinned && !context.compare_unpinned_covers;
            if (region_only || (fully_pinned && !authored_device_pins))
                && let Some(host) = governed_device_cohort_host(assigned.iter().copied())
                && assigned.iter().all(|slot| {
                    if budgeted_device_cover && slot.ep != host.ep {
                        // The modeled ceiling can only reject offers. Actual
                        // Device backing still requires governed admission.
                        region_only && !has_governed_host_resources(slot.provider.as_ref())
                    } else {
                        !restricted_resources(slot.ep, slot.provider.as_ref())
                    }
                })
                && let devices = assigned
                    .iter()
                    .copied()
                    .filter(|slot| slot.ep != host.ep && fits_pins(host.ep, slot.ep))
                && let Some(first_device) = devices.clone().next()
                && if let Some(calls) = &pinned_calls {
                    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits)
                        .graph(&source, 0)?;
                    let retained: HashSet<_> = calls
                        .iter()
                        .filter_map(|&(id, ep)| (ep == first_device.ep).then_some(id))
                        .collect();
                    let portable_fits = (fully_pinned || !retained.is_empty())
                        && (retained.len() == calls.len()
                            || {
                                match nxrt_executor::validate_portable_function_expansion_with_retained(
                            &source, limits, &retained,
                        ) {
                            Ok(()) => true,
                            Err(error @ nxrt_executor::PreparationError::Load(
                                nxrt_loader::LoaderError::LoadLimit { .. },
                            )) if fully_pinned => return Err(error.into()),
                            Err(error) => {
                                tracing::trace!(%error, "leaving live function expansion to compatibility placement");
                                false
                            }
                        }
                            });
                    portable_fits
                        && (retained.is_empty()
                            || resident_device_plugin(first_device.provider.as_ref()).is_some_and(
                                |plugin| {
                                    plugin.verifies_device_function_members(
                                        &source,
                                        retained.iter().copied(),
                                    )
                                },
                            ))
                } else {
                    !unpinned_portable_source
                        || crate::hetero::host_source_fits_function_expansion_budget(
                            &source, limits,
                        )
                }
                && (defer_device_certification || certify_governed_cover_devices(devices.clone())?)
            {
                nxrt_loader::validate_native_source(&source)?;
                let source_analyses = &*analyses
                    .get_or_insert_with(|| analyze_graph(&source, self.control.phase).nodes);
                let assignment = pinned.iter().map(|(&node, &(ep, _))| (node, ep)).collect();
                // Infer only missing owners for custom source. For a complete
                // custom assignment, keep clean decline on the compatibility path.
                let infer_owners = region_only && (!fully_pinned || plain_source);
                let mut assignment = if infer_owners {
                    match crate::hetero::propagate_fixed_cut_pins(&source, assignment) {
                        Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                            if pinned_calls.as_ref().is_some_and(|calls| {
                                calls.iter().any(|&(_, ep)| ep == host.ep)
                            }) =>
                        {
                            tracing::trace!(%error, "leaving live function placement to compatibility placement");
                            return Ok(None);
                        }
                        result => result?,
                    }
                } else {
                    assignment
                };
                let unassigned: Vec<_> = if assignment.len() == source.num_nodes() {
                    Vec::new()
                } else {
                    source
                        .nodes()
                        .keys()
                        .filter(|id| !assignment.contains_key(id))
                        .collect()
                };
                let source = Arc::new(source.clone());
                let cover_budgets = if budgeted_device_cover {
                    ModeledCoverBudgets::new(
                        &source,
                        assigned.iter().map(|slot| slot.ep),
                        effective_budgets,
                    )
                } else {
                    ModeledCoverBudgets::default()
                };
                let mut budget_decline = None;
                let build = DeviceBuild {
                    shared_weights: None,
                    limits,
                    model_path: context.model_path,
                    preparation: context.preparation,
                    log_growing_symbols: false,
                    resources: None,
                };
                let check_hardware = |node: NodeId, ep: EpId| {
                    let candidate = self
                        .candidates
                        .iter()
                        .find(|candidate| candidate.ep == ep)
                        .ok_or_else(|| {
                            format!("no hardware profile is registered for EpId({})", ep.0)
                        })?;
                    match hardware_rejection(
                        &source_analyses[&node],
                        &candidate.hardware_profile,
                        ShapeAdmission::StaticRegionPorts,
                    ) {
                        Some(reason) => Err(reason),
                        None => Ok(()),
                    }
                };
                let admits_hardware = |node, ep| check_hardware(node, ep).is_ok();
                // A verified portable call can still use the compatibility
                // path if a Device offer cleanly declines the inferred cover.
                let required = unprepared_source && infer_owners && unassigned.is_empty();
                if required {
                    for (node, source_node) in source.nodes().iter() {
                        let ep = assignment[&node];
                        if let Err(reason) = check_hardware(node, ep) {
                            return Err(SessionError::HeterogeneousExecutionUnsupported {
                                placement_summary: format!(
                                    "fixed Device/Host assignment cannot place source node #{} ({}) on EpId({}): {reason}; adjust the pins or choose a compatible provider",
                                    node.0, source_node.op_type, ep.0,
                                ),
                            });
                        }
                    }
                }
                // Deduplicated initializer bytes and peak activation bytes
                // cannot decrease when a cover extends a fixed assignment.
                if !cover_budgets.owners.is_empty()
                    && (required
                        || assignment
                            .iter()
                            .all(|(&node, &ep)| admits_hardware(node, ep)))
                    && let Some(decline) = cover_budgets.decline_required_assignment(
                        || assignment.iter().map(|(&node, &ep)| (node, ep)),
                        source_analyses,
                    )
                {
                    let provider = assigned
                        .iter()
                        .find(|slot| slot.ep == decline.ep)
                        .expect("modeled budget belongs to an assigned provider");
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "The required Device/Host assignment already exceeds the modeled ceilings. {}",
                            decline.message(provider.provider.name()),
                        ),
                    });
                }
                // Visit whole-remainder owners in order. Only mixed admission
                // permits searching a Device's split alternatives with its Host.
                let whole = assigned.iter().copied().filter_map(|slot| {
                    if slot.ep == host.ep {
                        Some((Some(host.ep), first_device, DeviceHostTrialOrder::HostFirst))
                    } else {
                        fits_pins(host.ep, slot.ep).then_some((
                            Some(slot.ep),
                            slot,
                            DeviceHostTrialOrder::HostFirst,
                        ))
                    }
                });
                let splits = devices
                    .clone()
                    .filter(|_| can_compete)
                    .map(|device| (None, device, DeviceHostTrialOrder::HostFirst));
                let compare = context.compare_unpinned_covers && !unassigned.is_empty();
                // Preserve priority over all existing Host-first covers, not
                // just the current Device's alternatives.
                let recover_priority = can_compete && !unassigned.is_empty() && !compare;
                let recovery = devices
                    .filter(|_| recover_priority)
                    .map(|device| (None, device, DeviceHostTrialOrder::DeviceFirstOnly));
                let proposals = whole.chain(splits).chain(recovery);
                let mut best: Option<(HeterogeneousPlan, LoweredCoverCost)> = None;
                let mut selected_by_cost = false;
                let mut host_work = MixedHostWorkCache::default();
                let mut certified_devices = BTreeSet::new();
                let mut priority_split_probes = HashMap::new();
                for (remainder, device, order) in
                    proposals.take(if unassigned.is_empty() { 1 } else { usize::MAX })
                {
                    for &node in &unassigned {
                        if let Some(owner) = remainder {
                            assignment.insert(node, owner);
                        } else {
                            assignment.remove(&node);
                        }
                    }
                    if !required
                        && !assignment
                            .iter()
                            .all(|(&node, &ep)| admits_hardware(node, ep))
                    {
                        continue;
                    }
                    // Every offer completing this assignment has the same
                    // modeled footprint. A smaller split can still compete.
                    if defer_device_certification
                        && remainder == Some(device.ep)
                        && let Some(&(_, ceiling)) = cover_budgets
                            .owners
                            .iter()
                            .find(|&&(ep, _)| ep == device.ep)
                        && let Some(rejection) = cover_budgets.decline_owner(
                            device.ep,
                            ceiling,
                            assignment
                                .iter()
                                .filter_map(|(&node, &ep)| (ep == device.ep).then_some(node)),
                            source_analyses,
                        )
                    {
                        budget_decline.get_or_insert(rejection);
                        continue;
                    }
                    // Priority search needs proof only for Device proposals
                    // it reaches. A whole Host cover never calls the Device.
                    if defer_device_certification
                        && remainder != Some(host.ep)
                        && certified_devices.insert(device.ep)
                        && !certify_governed_cover_devices(std::iter::once(device))?
                    {
                        // This slot still precedes every untried alternative.
                        // Keep compatibility placement rather than skipping it.
                        return Ok(None);
                    }
                    let mut admitted = false;
                    // Even a launch-free Device region needs one calibrated
                    // dispatch to beat an already priced complete cover.
                    let order = if compare
                        && remainder.is_none()
                        && (!best
                            .as_ref()
                            .is_some_and(|(_, winner)| winner.comparable_time().is_some())
                            || self.can_price_device_dispatch(device)?)
                    {
                        DeviceHostTrialOrder::HostThenDevice
                    } else {
                        order
                    };
                    let mut proposal_probes = MAX_OPTIONAL_DEVICE_REGION_PROBES;
                    let remaining = if recover_priority && remainder.is_none() {
                        priority_split_probes
                            .entry(device.ep)
                            .or_insert(MAX_OPTIONAL_DEVICE_REGION_PROBES)
                    } else {
                        &mut proposal_probes
                    };
                    if matches!(order, DeviceHostTrialOrder::DeviceFirstOnly) && *remaining <= 1 {
                        continue;
                    }
                    // Pin propagation fixed every owner; no remainder or
                    // standalone alternative can repair a failed cut proof.
                    let attempt = if required {
                        crate::hetero::PinnedDeviceHostAssignment::Required(&assignment)
                    } else if fully_pinned
                        && region_only
                        && (unprepared_source || pinned_calls.is_some())
                    {
                        crate::hetero::PinnedDeviceHostAssignment::FixedTrial(&assignment)
                    } else {
                        crate::hetero::PinnedDeviceHostAssignment::Trial {
                            owners: &assignment,
                            order,
                        }
                    };
                    let keep_searching = SessionPlan::visit_pinned_device_host_covers(
                        &source,
                        context.weights,
                        [host, device],
                        attempt,
                        &build,
                        remaining,
                        admits_hardware,
                        |mut plan| {
                            if !unassigned.is_empty()
                                && let Some(rejection) =
                                    cover_budgets.decline(&plan, source_analyses)
                            {
                                budget_decline.get_or_insert(rejection);
                                return Ok(DeviceCoverVisit::Decline);
                            }
                            admitted = true;
                            let mut cost = self.lowered_cover_cost(&source, &plan)?;
                            if compare && Self::can_complete_mixed_cost(&plan, &cost) {
                                plan.collect_mixed_host_work(&source, &mut host_work)?;
                                cost = self.lowered_cover_cost(&source, &plan)?;
                            }
                            if best
                                .as_ref()
                                .is_none_or(|(_, winner)| compare && cost.is_cheaper_than(winner))
                            {
                                selected_by_cost = best.is_some();
                                best = Some((plan, cost));
                            }
                            Ok(
                                if compare
                                    && best.as_ref().is_some_and(|(_, winner)| {
                                        winner.comparable_time().is_some()
                                    })
                                {
                                    DeviceCoverVisit::AcceptAndContinue
                                } else {
                                    DeviceCoverVisit::AcceptAndStop
                                },
                            )
                        },
                    )?;
                    if !admitted {
                        tracing::trace!(
                            ep = ?remainder,
                            device_ep = device.ep.0,
                            "no admitted Device/Host cover for the current remainder"
                        );
                    }
                    if !keep_searching {
                        break;
                    }
                }
                if let Some((plan, cost)) = best {
                    return Ok(Some(PricedRegionCover {
                        plan,
                        cost,
                        analyses: source_analyses.clone(),
                        selection: RegionCoverSelection {
                            by_cost: selected_by_cost,
                            by_homogeneous_pin: false,
                        },
                    }));
                }
                if let Some(decline) = budget_decline {
                    let provider = assigned
                        .iter()
                        .find(|slot| slot.ep == decline.ep)
                        .expect("modeled budget belongs to an assigned provider");
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "No confirmed Device/Host cover fits the modeled ceilings. {}",
                            decline.message(provider.provider.name()),
                        ),
                    });
                }
            }
        }
        if authored_device_pins {
            return Ok(None);
        }
        let pinned_exclusive = self
            .candidates
            .iter()
            .any(|candidate| pinned_owners.contains(&candidate.ep) && exclusive_host(candidate));
        if pinned_exclusive && pinned_owners.len() > 1 {
            tracing::trace!("keeping legacy placement for conflicting exclusive Host pins");
            return Ok(None);
        }
        // Under the opt-out, a single effective compile-only Host pin fixes
        // the owner just as it does for an exclusive or private-body graph.
        let already_pinned = fully_pinned || (whole_only && !unpinned);
        let pinned_homogeneous_host = !hetero_enabled
            && (unprepared_source || host_function_source)
            && pinned_owners.len() == 1
            && self.candidates.iter().any(|candidate| {
                pinned_owners.contains(&candidate.ep)
                    && compile_only_host_compiler(candidate.provider.as_ref())
            });
        let ownership_pinned = already_pinned || pinned_exclusive || pinned_homogeneous_host;
        let mut excluded_exclusive = false;
        let owners: BTreeSet<_> = if ownership_pinned {
            pinned_owners
        } else {
            // An exclusive Host cannot join work pinned to another owner.
            // Keep every other candidate available for unpinned work.
            self.candidates
                .iter()
                .filter(|candidate| {
                    if hard.excluded.contains(&candidate.ep) {
                        return false;
                    }
                    if !unpinned && exclusive_host(candidate) {
                        excluded_exclusive = true;
                        return false;
                    }
                    true
                })
                .map(|candidate| candidate.ep)
                .collect()
        };
        if owners.is_empty() {
            return Ok(None);
        }
        let candidates: HashMap<_, _> = self
            .candidates
            .iter()
            .map(|candidate| (candidate.ep, candidate))
            .collect();
        let has_standalone_baseline =
            |ep| !unprepared_source || !candidates[&ep].provider.requires_closed_source_regions();
        // Fixed ownership makes other providers irrelevant. Otherwise include
        // exclusive candidates pruned by a partial pin: only caller exclusions
        // can remove a candidate from the standalone baseline.
        let region_only_cohort = (unprepared_source || host_function_source)
            && self
                .candidates
                .iter()
                .filter(|candidate| {
                    if ownership_pinned {
                        owners.contains(&candidate.ep)
                    } else {
                        !hard.excluded.contains(&candidate.ep)
                    }
                })
                .all(|candidate| {
                    let provider = candidate.provider.as_ref();
                    if unprepared_source {
                        provider.requires_closed_source_regions()
                    } else {
                        compile_only_host_compiler(provider)
                    }
                });
        // A sole compile-only provider already fixes ownership without a
        // pin. Its complete cover can still contain several closed regions.
        let sole_compile_only =
            self.candidates.len() == 1 && region_only_cohort && !source.nodes().is_empty();
        let fixed_owner = owners.first().copied().filter(|_| {
            owners.len() == 1
                && (ownership_pinned || self.candidates.len() > 1 || sole_compile_only)
        });
        // A fixed cover owns its allocations. Keep the shared-allocator
        // guard unless that allocator owns the whole cover or is excluded
        // and restricted only by its modeled ceiling.
        let restricted_host_allocator = restricted_allocator
            && !fixed_owner.is_some_and(|ep| {
                fixed_allocator_budget == Some(ep)
                    || (excluded_modeled_allocator
                        && supports_fixed_host_budget(candidates[&ep].provider.as_ref()))
            });
        // A compile-only cohort or a hard pin to a compile-only provider
        // has no standalone assignment on the original source to preserve.
        let region_only_comparison =
            fixed_owner.is_none() && (region_only_cohort || pin_requires_cover);
        // Opting out forbids cross-provider covers, not a choice between
        // single-provider covers in an otherwise unpinned compile-only cohort.
        let compare_homogeneous = allow_homogeneous_comparison && region_only_comparison;
        let search_host_regions = can_compete || compare_homogeneous;
        // No compile-only candidate can repair rejected flat source offers
        // through leaf discovery. Preserve compatibility for competing
        // custom control-flow programs and sources with expandable calls.
        let region_only_admission = unprepared_source
            && (!whole_only || plain_source || fixed_owner.is_some())
            && (region_only_cohort || pin_requires_cover)
            && !self.has_executor_placement_fallback(&source);
        let budgeted_host = (caller_byte_ceilings
            || owners.iter().any(|ep| effective_budgets[ep].is_some()))
            && !restricted_host_allocator
            && region_only_admission
            && owners.iter().all(|ep| {
                let provider = candidates[ep].provider.as_ref();
                !has_governed_host_resources(provider)
                    && (compile_only_host_compiler(provider)
                        // A mandatory cover may also use an unrestricted
                        // Host compiler that has a standalone path.
                        || (pin_requires_cover
                            && effective_budgets[ep].is_none()
                            && resident_device_plugin(provider).is_none()))
            })
            && *fixed_budget_geometry;
        // A pin can fix one owner through exclusivity or the mixed-placement
        // opt-out. Check that owner's modeled ceiling without discarding
        // other providers' resource constraints.
        let budgeted_pinned_owner =
            fixed_owner.filter(|_| budgeted_host && (pinned_exclusive || pinned_homogeneous_host));
        if !already_pinned
            && (pinned_exclusive || pinned_homogeneous_host || excluded_exclusive)
            && (restricted_host_allocator
                || self.candidates.iter().any(|candidate| {
                    !hard.excluded.contains(&candidate.ep)
                        && budgeted_pinned_owner != Some(candidate.ep)
                        && restricted_resources(candidate.ep, candidate.provider.as_ref())
                }))
        {
            tracing::trace!("keeping legacy placement for budgeted or governed Host custody");
            return Ok(None);
        }
        if caller_byte_ceilings && !budgeted_host {
            tracing::trace!("keeping legacy placement without an eligible budgeted Host cohort");
            return Ok(None);
        }
        // The private-edge shortcut avoids rebuilding a standalone baseline
        // for legacy candidates. It must not forbid closed split offers when
        // the compile-only cohort already checks its region boundaries.
        let compare_whole_programs = whole_only
            || (unpinned
                && context.compare_unpinned_covers
                && !restricted_allocator
                && !(search_host_regions && region_only_comparison)
                && !nxrt_executor::contains_model_function_calls(&source)
                && !owners
                    .iter()
                    .any(|ep| candidates[ep].provider.requires_exclusive_graph_claim())
                && crate::hetero::has_private_dynamic_host_edge(&source));
        let can_compare_covers = if compare_whole_programs {
            unpinned
        } else {
            search_host_regions
        };
        if fixed_owner.is_none()
            && (!can_compare_covers
                || (unpinned
                    && (owners.len() < 2
                        || (!context.compare_unpinned_covers && !region_only_comparison))))
        {
            return Ok(None);
        }
        let priority_only =
            (region_only_cohort || pin_requires_cover) && !context.compare_unpinned_covers;
        let optional_priced_fork = plain_source
            && !compare_whole_programs
            && !pin_requires_cover
            && !ownership_pinned
            && context.compare_unpinned_covers;
        let can_fork_host_compiler = pin_requires_cover || optional_priced_fork;
        let mut whole_program_owners = BTreeSet::new();
        let mut fork_candidates = Vec::new();
        for &ep in &owners {
            let candidate = candidates[&ep];
            let provider = candidate.provider.as_ref();
            if !budgeted_host && restricted_resources(ep, provider) {
                return Ok(None);
            }
            if !implicit_host_compiler(provider) {
                if !can_fork_host_compiler
                    || fixed_owner.is_some()
                    || provider.host_region_compiler().is_some()
                    || !allows_implicit_host_compiler(provider)
                    || resident_device_plugin(provider).is_some()
                {
                    return Ok(None);
                }
                fork_candidates.push(ep);
            }
            if fixed_owner.is_none()
                && (compare_whole_programs || candidate.provider.requires_exclusive_graph_claim())
            {
                if !unpinned {
                    return Ok(None);
                }
                whole_program_owners.insert(ep);
            }
        }
        nxrt_loader::validate_native_source(&source)?;
        if host_function_source
            && (region_only_cohort || function_pin_requires_cover)
            && !crate::hetero::host_source_fits_function_expansion_budget(&source, limits)
        {
            return Ok(None);
        }
        let analyses = analyses.unwrap_or_else(|| analyze_graph(&source, self.control.phase).nodes);
        let shapes = if fixed_owner.is_some() || compare_whole_programs || region_only_comparison {
            // Host cover validation proves all exposed ports static before
            // compilation. Each provider owns its private symbolic geometry.
            ShapeAdmission::StaticRegionPorts
        } else {
            ShapeAdmission::SourceNodes
        };
        let hardware_conflict = |node, ep| {
            hardware_rejection(&analyses[&node], &candidates[&ep].hardware_profile, shapes)
                .map(|reason| (node, ep, reason))
        };
        let required_conflict = if let Some(ep) = fixed_owner {
            source
                .nodes()
                .keys()
                .find_map(|node| hardware_conflict(node, ep))
        } else {
            pinned
                .iter()
                .filter_map(|(&node, &(ep, _))| hardware_conflict(node, ep))
                .min_by_key(|(node, _, _)| node.0)
        };
        if let Some((node, ep, reason)) = required_conflict {
            if region_only_admission {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!(
                        "required Host provider '{}' (EpId({})) cannot place source node #{} ({}): {reason}; choose a compatible provider or adjust the placement constraints",
                        candidates[&ep].provider.name(),
                        ep.0,
                        node.0,
                        source.node(node).op_type,
                    ),
                });
            }
            return Ok(None);
        }
        let constraints = HostCoverConstraints {
            hard: hard.clone(),
            pinned_nodes: pinned,
        };
        let admits_members = |ep, nodes: &[NodeId]| {
            owners.contains(&ep)
                && constraints.region_violation(ep, nodes).is_none()
                && nodes.iter().all(|node| {
                    hardware_rejection(&analyses[node], &candidates[&ep].hardware_profile, shapes)
                        .is_none()
                })
        };
        let cover_budgets = if budgeted_host {
            ModeledCoverBudgets::new(&source, owners.iter().copied(), effective_budgets)
        } else {
            ModeledCoverBudgets::default()
        };
        let required_assignment = || {
            source.nodes().keys().filter_map(|node| {
                fixed_owner
                    .or_else(|| constraints.pinned_owner(node))
                    .map(|ep| (node, ep))
            })
        };
        if let Some(decline) =
            cover_budgets.decline_required_assignment(required_assignment, &analyses)
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "The required Host assignment already exceeds the modeled ceilings. {}",
                    decline.message(candidates[&decline.ep].provider.name()),
                ),
            });
        }
        let mut offer_candidates = Vec::with_capacity(self.candidates.len());
        let mut forks = Vec::new();
        for mut candidate in self.candidates.iter().cloned() {
            if !fork_candidates.contains(&candidate.ep) {
                offer_candidates.push(candidate);
                continue;
            }
            let optional_fork = (optional_priced_fork || function_pin_requires_cover)
                && has_standalone_baseline(candidate.ep);
            let fork = if optional_fork {
                crate::session_build::optional_host_compiler
            } else {
                crate::session_build::compiled_host_fallback
            };
            let compiler = fork(&candidate.provider, context.weights, limits)?;
            let Some(compiler) = compiler else {
                if optional_fork
                    && (!function_pin_requires_cover
                        || constraints
                            .pinned_nodes
                            .values()
                            .any(|(ep, _)| *ep == candidate.ep))
                {
                    tracing::trace!(
                        provider = candidate.provider.name(),
                        ep = candidate.ep.0,
                        "keeping standalone Host placement after optional compiler setup declined"
                    );
                    return Ok(None);
                }
                if let Some(node) = source
                    .nodes()
                    .keys()
                    .find(|&node| constraints.pinned_owner(node) == Some(candidate.ep))
                {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "pinned Host provider '{}' (EpId({})) cannot offer a compiler for source node #{} ({}); choose a compiling provider or relax the pin",
                            candidate.provider.name(),
                            candidate.ep.0,
                            node.0,
                            source.node(node).op_type,
                        ),
                    });
                }
                tracing::trace!(
                    provider = candidate.provider.name(),
                    "skipping an optional Host registration without a compiler"
                );
                continue;
            };
            validate_unrestricted_host_compiler(candidate.ep, &candidate.provider, &compiler)?;
            forks.push(HostCompilerFork {
                ep: candidate.ep,
                registration: Arc::downgrade(&candidate.provider),
                compiler: Arc::clone(&compiler),
            });
            candidate.provider = compiler;
            offer_candidates.push(candidate);
        }
        if offer_candidates.is_empty() {
            return Ok(None);
        }
        let result = HostRegionOffers::query_for_providers(
            Arc::new(source),
            Arc::clone(context.weights),
            context.model_path,
            offer_candidates,
            limits,
            HostOfferConstraints::Resolved(&constraints),
            context.preparation,
            HostPinReservations::FixedOwnership,
            admits_members,
        );
        let mut offers = match result {
            Ok(offers) => offers,
            Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                if !region_only_admission =>
            {
                tracing::trace!(%error, "declining Host offer discovery");
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let mut requires_priced_cover = !region_only_comparison
            && (unpinned || excluded_exclusive || (optional_priced_fork && !forks.is_empty()))
            && fixed_owner.is_none();
        // A whole-only owner cannot donate partial work. If it has no exact
        // offer, preserve its standalone path only if it could use one.
        if !whole_program_owners.is_empty() {
            let missing = offers.retain_exact_whole_offers(&whole_program_owners)?;
            if !region_only_comparison && missing.into_iter().any(has_standalone_baseline) {
                tracing::trace!("keeping legacy placement for incomplete whole Host offers");
                return Ok(None);
            }
        }
        if !region_only_comparison
            && !ownership_pinned
            && owners.len() > 1
            && !owners.is_subset(&whole_program_owners)
        {
            // Prove the region search can represent the existing independent
            // assignments without probing standalone kernels. A compile-only
            // provider cannot contribute to that baseline on unprepared source.
            let Some(basis) = offers.independent_node_offers(&constraints.pinned_nodes)? else {
                tracing::trace!("keeping legacy placement without a schedulable pinned Host cover");
                return Ok(None);
            };
            requires_priced_cover |= basis.uses_fused_pins;
            for (&node, analysis) in &analyses {
                if constraints.pinned_nodes.contains_key(&node) {
                    continue;
                }
                if owners.iter().any(|&ep| {
                    !whole_program_owners.contains(&ep)
                        && has_standalone_baseline(ep)
                        && constraints.region_violation(ep, &[node]).is_none()
                        && hardware_rejection(
                            analysis,
                            &candidates[&ep].hardware_profile,
                            ShapeAdmission::SourceNodes,
                        )
                        .is_none()
                        && !basis.independent.contains(&(ep, node))
                }) {
                    tracing::trace!(
                        node = node.0,
                        "keeping legacy placement for incomplete independent Host offers"
                    );
                    return Ok(None);
                }
            }
        }
        // Keep exact whole offers reachable after the bounded split search
        // when there is no standalone assignment to preserve. The search
        // still filters every exact offer against pins and exclusions.
        let budget_competition =
            fixed_owner.is_none() && !ownership_pinned && !cover_budgets.owners.is_empty();
        let reserved_whole_owners =
            if fixed_owner.is_some() || region_only_comparison || budget_competition {
                &owners
            } else {
                &whole_program_owners
            };
        let allow_split = can_compete && fixed_owner.is_none() && !compare_whole_programs;
        // Audited function calls can also be reserved as source nodes. A
        // failed search still leaves their legacy legalization available.
        let retry_partial_pins = region_only_admission
            || (host_function_source && (region_only_cohort || function_pin_requires_cover));
        let mut budget_decline = None;
        let selected = offers.search_with_recovery(
            self,
            &constraints,
            HostCoverSearchPolicy {
                allow_split,
                reserved_whole_owners,
                priority_only,
            },
            (retry_partial_pins && !ownership_pinned).then_some(admits_members),
            |plan| {
                if budget_competition
                    && let Some(rejection) = cover_budgets.decline(plan, &analyses)
                {
                    budget_decline.get_or_insert(rejection);
                    return false;
                }
                true
            },
            |_| Ok(true),
        );
        match selected {
            Ok(selected) => {
                if requires_priced_cover
                    && selected
                        .estimated_cost()
                        .is_none_or(|cost| cost.is_lower_bound)
                {
                    tracing::trace!("keeping legacy placement without a priced Host cover");
                    return Ok(None);
                }
                let (mut plan, cost, selected_by_cost) = selected.into_costed_plan();
                plan.bind_host_compiler_forks(forks);
                let narrowed_by_pin = pinned_homogeneous_host
                    && !already_pinned
                    && !pinned_exclusive
                    && self.candidates.iter().any(|candidate| {
                        !hard.excluded.contains(&candidate.ep) && !owners.contains(&candidate.ep)
                    });
                Ok(Some(PricedRegionCover {
                    plan,
                    cost,
                    analyses,
                    selection: RegionCoverSelection {
                        by_cost: selected_by_cost,
                        by_homogeneous_pin: narrowed_by_pin,
                    },
                }))
            }
            Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                if !region_only_admission =>
            {
                tracing::trace!(%error, "declining Host cover");
                Ok(None)
            }
            Err(SessionError::HeterogeneousExecutionUnsupported {
                mut placement_summary,
            }) => {
                if let Some(decline) = budget_decline {
                    placement_summary = format!(
                        "{placement_summary} {}",
                        decline.message(candidates[&decline.ep].provider.name()),
                    );
                }
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            }
            Err(error) => Err(error),
        }
    }

    /// Price a finalized cover using the work reported by its selected offers.
    /// This does not select or repartition any work. An absent workload or
    /// unknown transfer rate makes the total unknown; a known lower bound
    /// must not decide placement.
    pub fn estimate_lowered_cover(
        &self,
        graph: &Graph,
        cover: &HeterogeneousPlan,
    ) -> Result<Option<Cost>> {
        Ok(self.lowered_cover_cost(graph, cover)?.total)
    }

    fn can_complete_mixed_cost(cover: &HeterogeneousPlan, cost: &LoweredCoverCost) -> bool {
        let complete = |cost: &Option<Cost>| cost.is_some_and(|cost| !cost.is_lower_bound);
        cost.total.is_none()
            && cost.transfers.iter().all(complete)
            && cost
                .public_device_copies
                .iter()
                .all(|copy| complete(&copy.cost))
            && cover
                .partitions
                .iter()
                .zip(&cost.regions)
                .all(|(region, price)| match price {
                    Some(price) => !price.is_lower_bound,
                    None => !region.is_compiled_device(),
                })
    }

    /// Price a finalized cover and retain each modeled component in plan order.
    /// Missing work or calibration remains unknown, even when other components
    /// have estimates. Borrowed boundaries do not appear as copies.
    pub fn lowered_cover_cost(
        &self,
        graph: &Graph,
        cover: &HeterogeneousPlan,
    ) -> Result<LoweredCoverCost> {
        self.lowered_cover_cost_for_candidates(graph, cover, &self.candidates)
    }

    pub(super) fn lowered_cover_cost_for_candidates(
        &self,
        graph: &Graph,
        cover: &HeterogeneousPlan,
        candidates: &[EpCandidate],
    ) -> Result<LoweredCoverCost> {
        let graph = cover.legalized_graph.as_deref().unwrap_or(graph);
        let work_is_priced = cover
            .host_preparation
            .is_none_or(|preparation| preparation.level == crate::OptimizationLevel::None);
        let mut regions = Vec::with_capacity(cover.partitions.len());
        let mut selected_devices = HashMap::new();
        for partition in &cover.partitions {
            let missing_candidate = || {
                SessionError::Internal(format!(
                    "no calibrated candidate matches EpId({}) on {:?}; replan against the current providers before pricing the cover",
                    partition.ep.0, partition.device,
                ))
            };
            let candidate = candidates
                .iter()
                .find(|candidate| candidate.ep == partition.ep)
                .ok_or_else(missing_candidate)?;
            // A compiled offer binds its own execution device. The plugin
            // may expose a different device for ordinary tensor bindings.
            let provider = cover.host_execution_provider(partition.ep, &candidate.provider)?;
            let offer = partition.selected_source_offer(graph, provider)?;
            if offer.is_none() && candidate.provider.device_id() != partition.device {
                return Err(missing_candidate());
            }
            let binding = (partition.device, partition.is_compiled_device());
            if selected_devices
                .insert(partition.ep, binding)
                .is_some_and(|previous| previous != binding)
            {
                return Err(SessionError::Internal(format!(
                    "EpId({}) has inconsistent execution devices or region kinds; rebuild the placement cover before pricing it",
                    partition.ep.0,
                )));
            }
            let kernels = offer
                .filter(|_| work_is_priced)
                .and_then(|offer| offer.lowered_work.as_deref());
            let price = kernels.and_then(|kernels| {
                PlacementCostModel::lowered_region_cost_with_profile(
                    kernels,
                    self.effective_device_profile(candidate, partition.device),
                    candidate.hardware_profile.effective_parallelism(),
                    self.region_dispatch_overhead(candidate, partition.device),
                )
            });
            regions.push(price);
        }
        let mut transfers = Vec::with_capacity(cover.transfers.len());
        for transfer in &cover.transfers {
            let value = graph.try_value(transfer.value).ok_or_else(|| {
                SessionError::Internal(format!(
                    "planned transfer value #{} is absent from the source graph; rebuild the placement cover before pricing it",
                    transfer.value.0,
                ))
            })?;
            let compiled_device_boundary = |ep: EpId, device: DeviceId| match selected_devices
                .get(&ep)
            {
                Some(&(selected, compiled_device)) if selected == device => Ok(compiled_device),
                _ => Err(SessionError::Internal(format!(
                    "transfer for value #{} on EpId({}) does not match the selected device {:?}; rebuild the placement cover before pricing it",
                    transfer.value.0, ep.0, device,
                ))),
            };
            let from_device_region = compiled_device_boundary(transfer.from_ep, transfer.from)?;
            let to_device_region = compiled_device_boundary(transfer.to_ep, transfer.to)?;
            // Strict Device edges exchange ordinary caller-owned Host
            // spans; the current cover does not prove pinned storage.
            let host = if from_device_region || to_device_region {
                HostMemoryKind::Pageable
            } else {
                Self::legacy_copy_memory_kind(transfer.from, transfer.to)
            };
            transfers.push(self.estimate_realized_copy(value, transfer.from, transfer.to, host));
        }
        let mut public_device_copies = Vec::new();
        cover.visit_public_device_copies(graph, |value, device_ep, from, to| {
            public_device_copies.push(PublicDeviceCopyCost {
                value,
                device_ep,
                from,
                to,
                cost: self.estimate_realized_copy(
                    graph.value(value),
                    from,
                    to,
                    HostMemoryKind::Pageable,
                ),
            });
        });
        let total = regions
            .iter()
            .chain(&transfers)
            .copied()
            .chain(public_device_copies.iter().map(|copy| copy.cost))
            .try_fold(Cost::zero(), |total, price| total.checked_add(price?));
        Ok(LoweredCoverCost {
            regions,
            transfers,
            public_device_copies,
            total,
        })
    }

    /// Compute an explicit, inspectable [`PlacementPlan`] for `graph`.
    pub fn plan(
        &self,
        graph: &Graph,
        weights: Option<&WeightStore>,
        limits: &OnnxLoadLimits,
    ) -> Result<PlacementPlan> {
        self.plan_for_session(graph, weights, limits, None)
    }

    pub(crate) fn plan_for_session(
        &self,
        graph: &Graph,
        weights: Option<&WeightStore>,
        limits: &OnnxLoadLimits,
        region_planning: Option<SessionRegionPlanning<'_>>,
    ) -> Result<PlacementPlan> {
        self.plan_with_region_scope(
            graph,
            weights,
            limits,
            region_planning,
            SessionRegionScope::General,
        )
    }

    pub(super) fn plan_for_authored_source(
        &self,
        graph: &Graph,
        limits: &OnnxLoadLimits,
        context: SessionRegionPlanning<'_>,
    ) -> Result<PlacementPlan> {
        self.plan_with_region_scope(
            graph,
            Some(context.weights),
            limits,
            Some(context),
            SessionRegionScope::AuthoredRestricted,
        )
    }

    fn plan_with_region_scope(
        &self,
        graph: &Graph,
        weights: Option<&WeightStore>,
        limits: &OnnxLoadLimits,
        region_planning: Option<SessionRegionPlanning<'_>>,
        scope: SessionRegionScope,
    ) -> Result<PlacementPlan> {
        if self.candidates.is_empty() {
            return Err(SessionError::Internal(
                "PlacementPlanner requires at least one EpCandidate; supply one or more execution providers".into(),
            ));
        }

        // Resolve effective phase-specific controls.
        let phase = self.control.phase;
        let phase_ov = self.control.phase_overrides.get(&phase.kind());
        let bias = phase_ov
            .and_then(|ov| ov.latency_vs_memory_bias)
            .unwrap_or(self.control.latency_vs_memory_bias)
            .clamp(0.0, 1.0);
        let kv_pref = phase_ov
            .and_then(|ov| ov.kv_placement)
            .unwrap_or(self.control.kv_placement);

        let hard = self.hard_constraints()?;
        let excluded = &hard.excluded;

        // Effective per-EP byte budgets (intersect hardware capacity, live
        // governor / remaining budget, base max_device_bytes, and phase override).
        let mut effective_budgets: HashMap<EpId, Option<u64>> = HashMap::new();
        for cand in &self.candidates {
            let mut budget: Option<u64> = cand.remaining_device_bytes;
            if let Some(cap) = cand.hardware_profile.memory_capacity_bytes {
                budget = Some(budget.map_or(cap, |b| b.min(cap)));
            }
            if let Some(caller_cap) = self.caller_byte_ceiling(cand.ep) {
                budget = Some(budget.map_or(caller_cap, |b| b.min(caller_cap)));
            }
            effective_budgets.insert(cand.ep, budget);
        }

        let provider_slots: Vec<ProviderPlacement> = self
            .candidates
            .iter()
            .map(|c| ProviderPlacement {
                ep: c.ep,
                provider: Arc::clone(&c.provider),
            })
            .collect();

        let scope = if scope == SessionRegionScope::AuthoredRestricted
            && (supports_closed_cover_priority(&provider_slots)
                || (!hard.excluded.is_empty()
                    && supports_closed_device_cohort(
                        provider_slots
                            .iter()
                            .filter(|slot| hard.allows_provider(slot.ep)),
                    ))) {
            // Ignoring excluded owners does not change the original provider
            // slots, resource checks, or closed-cover obligations.
            SessionRegionScope::General
        } else {
            scope
        };
        let region_planning = region_planning.filter(|_| {
            self.control.shared_weight_group.is_none()
                && nxrt_loader::ep_context_nodes(graph).next().is_none()
                && !graph
                    .nodes()
                    .values()
                    .any(|node| node.has_runtime_artifact())
        });
        let general_scope = scope == SessionRegionScope::General;
        let fixed_device_candidate = |slot: &ProviderPlacement| {
            (general_scope || slot.provider.requires_closed_source_regions())
                && resident_device_plugin(slot.provider.as_ref()).is_some()
        };
        let live_functions = nxrt_executor::contains_model_function_calls(graph);
        let caller_byte_ceilings = self.has_caller_byte_ceilings();
        let budgetable_fixed_source = std::cell::LazyCell::new(|| {
            !self.has_executor_placement_fallback(graph)
                && crate::hetero::has_fixed_source_budget_geometry(graph)
        });
        let mut source_pin_analysis = None;
        let fixed_slot = if region_planning.is_some()
            && provider_slots.iter().any(fixed_device_candidate)
            && (general_scope || crate::hetero::is_unprepared_region_source(graph))
            && self.has_supported_region_cover_preferences()
            && (!caller_byte_ceilings || *budgetable_fixed_source)
            && !graph.nodes().is_empty()
            && (!live_functions || hard.pins_use_source_node_ids())
        {
            let mut available = provider_slots
                .iter()
                .filter(|slot| hard.allows_provider(slot.ep));
            let first = available.next();
            if available.next().is_none() {
                first.map(|slot| (slot, false))
            } else if provider_slots.iter().any(|slot| {
                hard.pins.iter().any(|(_, ep)| *ep == slot.ep) && fixed_device_candidate(slot)
            }) {
                match hard.validate_source(graph) {
                    Ok(()) => {
                        let analyses = analyze_graph(graph, phase).nodes;
                        let pinned =
                            hard.resolve_pins(graph, |node| analyses[&node].workload_class)?;
                        let owner = pinned
                            .values()
                            .next()
                            .filter(|(ep, _)| pinned.values().all(|(pinned, _)| pinned == ep))
                            .and_then(|(ep, _)| provider_slots.iter().find(|slot| slot.ep == *ep));
                        // With splits forbidden, the pinned Device must own
                        // the whole cover. Its own ceiling can reject that
                        // assignment; other owners' budgets stay on the
                        // compatibility path.
                        let partial = pinned.len() < graph.num_nodes();
                        let owner = owner.filter(|slot| {
                            !partial
                                || (!crate::session_build::hetero_placement_env_enabled(true)
                                    && resident_device_plugin(slot.provider.as_ref()).is_some()
                                    && slot.provider.requires_closed_source_regions()
                                    && crate::hetero::is_unprepared_region_source(graph)
                                    && effective_budgets.iter().all(|(ep, budget)| {
                                        *ep == slot.ep || excluded.contains(ep) || budget.is_none()
                                    }))
                        });
                        source_pin_analysis = Some((analyses, pinned));
                        owner.map(|slot| (slot, partial))
                    }
                    Err(error) => {
                        tracing::trace!(%error, "leaving pin validation to legacy placement");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        // For a fixed owner the session, not the legacy leaf scorer, checks
        // Device coverage against the original source before Compile.
        let unbudgeted_device = |ep| !caller_byte_ceilings && effective_budgets[&ep].is_none();
        let mut fixed_device_analyses = None;
        let assigned_device = if let Some((slot, _)) = fixed_slot
            && (general_scope || slot.provider.requires_closed_source_regions())
            && let Some(plugin) = resident_device_plugin(slot.provider.as_ref())
            && plugin.host_context().device_id().is_host_accessible()
            && (unbudgeted_device(slot.ep)
                || (effective_budgets[&slot.ep].is_some()
                    && slot.provider.requires_closed_source_regions()
                    && *budgetable_fixed_source
                    && !has_governed_host_resources(plugin.host_context().as_ref())
                    && !provider_slots.iter().any(|owner| {
                        Arc::ptr_eq(&owner.provider, plugin.host_context())
                            && effective_budgets[&owner.ep].is_some()
                    })))
            // Only native retention can use the original function call in
            // a fixed Device assignment. Preserve compatibility otherwise.
            && (!live_functions
                || (hard.validate_source(graph).is_ok()
                    && plugin.verifies_live_device_functions(graph)))
            && let Some(placement) = plugin.device_placement()?
            && (unbudgeted_device(slot.ep)
                || matches!(placement, crate::plugin_provider::DevicePlacement::Governed(_)))
        {
            match crate::hetero::validate_device_source(graph, plugin) {
                // A standard factory can enumerate its ordinal during
                // compilation. Its owner is fixed even before then.
                Ok(_) => {
                    if let Some(ceiling) = effective_budgets[&slot.ep] {
                        hard.validate_source(graph)?;
                        let analyses = source_pin_analysis
                            .as_ref()
                            .map(|(analyses, _)| analyses)
                            .unwrap_or_else(|| {
                                &*fixed_device_analyses.insert(analyze_graph(graph, phase).nodes)
                            });
                        let candidate = self
                            .candidates
                            .iter()
                            .find(|candidate| candidate.ep == slot.ep)
                            .expect("fixed Device owner is a registered candidate");
                        let budgets =
                            ModeledCoverBudgets::new(graph, [slot.ep], &effective_budgets);
                        if analyses.values().all(|analysis| {
                            hardware_rejection(
                                analysis,
                                &candidate.hardware_profile,
                                ShapeAdmission::SourceNodes,
                            )
                            .is_none()
                        }) && let Some(decline) =
                            budgets.decline_owner(slot.ep, ceiling, graph.nodes().keys(), analyses)
                        {
                            return Err(SessionError::HeterogeneousExecutionUnsupported {
                                placement_summary: format!(
                                    "The required Device assignment already exceeds the modeled ceilings. {}",
                                    decline.message(slot.provider.name()),
                                ),
                            });
                        }
                    }
                    Some((
                        slot.ep,
                        plugin.region_device(crate::hetero::DeviceCoverPolicy::WholeDevice(
                            slot.ep,
                        ))?,
                    ))
                }
                Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                    if crate::hetero::can_skip_closed_provider_leaf_discovery(graph)
                        && slot.provider.requires_closed_source_regions()
                        && !self.has_executor_placement_fallback(graph) =>
                {
                    // This fixed owner has no standalone tensor path. Keep
                    // pin diagnostics authoritative before reporting geometry.
                    hard.validate_source(graph)?;
                    return Err(error);
                }
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "keeping legacy placement for this Device assignment");
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        // Resolve authored Device pins in the source planner. This scope
        // permits only a complete pinned Device/Host assignment, not Host forks.
        let scope = if !general_scope
            && hard.exclusive.is_none()
            && hard.pins_use_source_node_ids()
            && provider_slots.iter().any(|slot| {
                hard.pins.iter().any(|(_, ep)| *ep == slot.ep) && fixed_device_candidate(slot)
            }) {
            SessionRegionScope::AuthoredDevicePins
        } else {
            scope
        };
        let region_planning = region_planning.filter(|_| {
            general_scope
                || scope == SessionRegionScope::AuthoredDevicePins
                || (hard.exclusive.is_none()
                    && !graph.nodes().is_empty()
                    && graph.subgraphs().is_empty()
                    && provider_slots.iter().all(|slot| {
                        slot.provider.device_id().is_host_accessible()
                            && resident_device_plugin(slot.provider.as_ref()).is_none()
                    })
                    && hard.pins.iter().any(|(_, ep)| {
                        provider_slots.iter().any(|slot| {
                            slot.ep == *ep && compile_only_host_compiler(slot.provider.as_ref())
                        })
                    }))
        });
        let mut exclusive_host_analyses = None;
        let (declared_cover, priced_analysis) = if assigned_device.is_none()
            && let Some(context) = region_planning
            && (hard.exclusive.is_some()
                || !hard.pins.is_empty()
                || !hard.excluded.is_empty()
                || context.compare_unpinned_covers
                || supports_closed_cover_priority(&provider_slots))
        {
            if let Some(ep) = hard.exclusive {
                let eligible = provider_slots.iter().find(|slot| {
                    if slot.ep != ep {
                        return false;
                    }
                    let provider = slot.provider.as_ref();
                    if effective_budgets[&ep].is_none() {
                        return implicit_host_compiler(provider);
                    }
                    // The owner is fixed, so the existing footprint estimate
                    // below can veto the whole cover without moving any work.
                    compile_only_host_compiler(provider)
                        && !has_governed_host_resources(provider)
                        && !self.has_executor_placement_fallback(graph)
                        && crate::hetero::has_fixed_source_budget_geometry(graph)
                });
                if let Some(slot) = eligible {
                    let mut source = graph.clone();
                    context
                        .preparation
                        .normalize_validate_source(&mut source, false)?;
                    // A complete cover by the exclusive EP satisfies every valid pin.
                    hard.validate_source(&source)?;
                    if let Some(ceiling) = effective_budgets[&ep] {
                        let analyses = analyze_graph(&source, phase).nodes;
                        let candidate = self
                            .candidates
                            .iter()
                            .find(|candidate| candidate.ep == ep)
                            .expect("exclusive owner is a registered candidate");
                        let budgets = ModeledCoverBudgets::new(&source, [ep], &effective_budgets);
                        if analyses.values().all(|analysis| {
                            hardware_rejection(
                                analysis,
                                &candidate.hardware_profile,
                                ShapeAdmission::StaticRegionPorts,
                            )
                            .is_none()
                        }) && let Some(decline) =
                            budgets.decline_owner(ep, ceiling, source.nodes().keys(), &analyses)
                        {
                            return Err(SessionError::HeterogeneousExecutionUnsupported {
                                placement_summary: format!(
                                    "The required Host assignment already exceeds the modeled ceilings. {}",
                                    decline.message(slot.provider.name()),
                                ),
                            });
                        }
                        exclusive_host_analyses = Some(analyses);
                    }
                    let region_only_admission =
                        crate::hetero::can_skip_closed_provider_leaf_discovery(&source)
                            && slot.provider.requires_closed_source_regions()
                            && !self.has_executor_placement_fallback(&source);
                    let whole_only = !source.subgraphs().is_empty();
                    let cover_failure = |detail: &str| {
                        SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "exclusive Host provider '{}' (EpId({})) could not admit the graph: {detail}; select a provider with a complete closed cover or relax require_exclusive",
                                slot.provider.name(),
                                ep.0,
                            ),
                        }
                    };
                    let mut candidates = [slot.clone()];
                    let cover = match crate::hetero::plan_ordered_host_cover(
                        &Arc::new(source),
                        &mut candidates,
                        context.weights,
                        limits,
                        context.model_path,
                        context.preparation,
                        None,
                    ) {
                        Ok(Some(plan)) if plan.is_compiled_host_cover() => Some(plan),
                        Ok(_) if region_only_admission => {
                            let detail = if whole_only {
                                "no exact whole Host offer covers the private control-flow bodies"
                            } else {
                                "no complete closed Host cover was offered"
                            };
                            return Err(cover_failure(detail));
                        }
                        Err(SessionError::UnsupportedOp {
                            domain,
                            op_type,
                            node,
                            opset,
                            reason,
                            ..
                        }) if region_only_admission => {
                            return Err(cover_failure(&format!(
                                "{domain}::{op_type} at node {node} (opset {opset}) has no compatible Host offer: {reason}"
                            )));
                        }
                        Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                            if region_only_admission =>
                        {
                            return Err(error);
                        }
                        Ok(_)
                        | Err(
                            SessionError::UnsupportedOp { .. }
                            | SessionError::HeterogeneousExecutionUnsupported { .. },
                        ) => None,
                        Err(error) => return Err(error),
                    };
                    (cover, None)
                } else {
                    (None, None)
                }
            } else if let Some(cover) = self.try_plan_controlled_region_cover(
                graph,
                limits,
                &hard,
                &effective_budgets,
                &provider_slots,
                context,
                scope,
            )? {
                (
                    Some(cover.plan),
                    Some((cover.cost, cover.analyses, cover.selection)),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        // Declared and deferred region admission use the original source.
        // Only legacy placement legalizes model-local fallbacks before probing leaves.
        let (planned_graph, legalized) = if let Some(cover) = &declared_cover {
            let source = cover.legalized_graph.as_deref().ok_or_else(|| {
                SessionError::Internal(
                    "declared Host cover lost its discovery graph; query new source offers".into(),
                )
            })?;
            (std::borrow::Cow::Borrowed(source), false)
        } else if assigned_device.is_some() {
            hard.validate_source(graph)?;
            (std::borrow::Cow::Borrowed(graph), false)
        } else {
            let scoped_providers =
                (live_functions && (hard.exclusive.is_some() || !excluded.is_empty())).then(|| {
                    provider_slots
                        .iter()
                        .filter(|slot| hard.allows_provider(slot.ep))
                        .cloned()
                        .collect::<Vec<_>>()
                });
            let providers = scoped_providers.as_deref().unwrap_or(&provider_slots);
            if providers.is_empty() {
                // Let scoring report the exclusion against the original call;
                // no allowed provider could execute its expansion either.
                nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits)
                    .graph(graph, 0)?;
                hard.validate_source(graph)?;
                (std::borrow::Cow::Borrowed(graph), false)
            } else {
                // Filtering providers must not activate the separate
                // single-provider structural executor path.
                let structural: fn(&nxrt_ir::Node) -> bool = if provider_slots.len() == 1 {
                    executor_owns_node
                } else {
                    |_| false
                };
                let (planned, legalized) =
                    legalize_for_placement(graph, providers, limits, structural)?;
                hard.validate_source(&planned)?;
                (std::borrow::Cow::Owned(planned), legalized)
            }
        };
        let shapes = if declared_cover.is_some() {
            ShapeAdmission::StaticRegionPorts
        } else {
            ShapeAdmission::SourceNodes
        };
        let topo_order = planned_graph.topological_order()?;

        // Precompute whole-graph structural workload analysis ONCE via shared
        // MatchSession + declarative IR patterns + AffineMatMul recognition,
        // and content WeightIds (when WeightStore + SharedWeightGroup are supplied).
        let (selected_cost, analyses, mut resolved_pins, cover_selection) = match priced_analysis {
            Some((cost, analyses, selection)) => (Some(cost), analyses, None, selection),
            None => match source_pin_analysis.filter(|_| {
                !legalized
                    && declared_cover.is_none()
                    && (general_scope || assigned_device.is_some())
            }) {
                Some((analyses, pinned)) => (
                    None,
                    analyses,
                    Some(pinned),
                    RegionCoverSelection::default(),
                ),
                None => (
                    None,
                    exclusive_host_analyses
                        .filter(|_| declared_cover.is_some())
                        .or(fixed_device_analyses)
                        .unwrap_or_else(|| analyze_graph(&planned_graph, phase).nodes),
                    None,
                    RegionCoverSelection::default(),
                ),
            },
        };
        let mut init_weight_ids: HashMap<ValueId, WeightId> = HashMap::new();
        let mut init_byte_sizes: HashMap<ValueId, u64> = HashMap::new();
        for (&vid, wref) in planned_graph.initializers() {
            init_byte_sizes.insert(vid, initializer_storage_bytes(wref));
            if self.control.shared_weight_group.is_some()
                && let Some(store) = weights
                && let Some(digest) = store.content_digest(wref)
            {
                init_weight_ids.insert(vid, WeightId::from_digest(digest));
            }
        }

        // Helper: incremental weight bytes of `nid` on `cand`, crediting any
        // weights already resident in `SharedWeightGroup` for `cand`'s namespace.
        let node_incremental_bytes =
            |cand: &EpCandidate, analysis: &NodeWorkloadAnalysis| -> (u64, u64) {
                let mut raw_weight_bytes = analysis.structure.weight_bytes;
                let mut saved = 0u64;
                if let Some(group) = &self.control.shared_weight_group {
                    let ns = cand.provider.shared_weight_namespace();
                    let wids: Vec<WeightId> = analysis
                        .initializer_values
                        .iter()
                        .filter_map(|v| init_weight_ids.get(v).copied())
                        .collect();
                    if !wids.is_empty() {
                        saved = group
                            .resident_weight_bytes_for_namespace(&ns, &wids)
                            .min(raw_weight_bytes);
                        raw_weight_bytes = raw_weight_bytes.saturating_sub(saved);
                    }
                }
                (
                    raw_weight_bytes.saturating_add(analysis.structure.activation_bytes),
                    saved,
                )
            };

        // Pass 1: preserve declared owners and score legacy singleton offers
        // in topological order.
        let mut decisions: HashMap<NodeId, NodeDecision> = HashMap::with_capacity(topo_order.len());
        let mut value_producer_ep: HashMap<ValueId, EpId> = HashMap::new();
        let bound_rationale = if hard.exclusive.is_some() {
            PlacementRationale::ExclusiveRequirement
        } else if cover_selection.by_homogeneous_pin {
            PlacementRationale::HomogeneousPinRequirement
        } else if cover_selection.by_cost {
            PlacementRationale::CheaperRegionCover
        } else if let Some((ep, _)) = assigned_device {
            if fixed_slot.is_some_and(|(_, partial)| partial) {
                PlacementRationale::HomogeneousPinRequirement
            } else {
                self.candidates
                    .iter()
                    .take_while(|candidate| candidate.ep != ep)
                    .find(|candidate| excluded.contains(&candidate.ep))
                    .map_or(PlacementRationale::PriorityFallback, |excluded| {
                        PlacementRationale::ExcludedEpFallback {
                            excluded_ep: excluded.ep,
                        }
                    })
            }
        } else if declared_cover
            .as_ref()
            .is_some_and(HeterogeneousPlan::has_compiled_device_regions)
        {
            PlacementRationale::PriorityFallback
        } else {
            PlacementRationale::DeclaredHostCover
        };

        for (topo_idx, &nid) in topo_order.iter().enumerate() {
            let node = planned_graph.node(nid);
            let analysis = &analyses[&nid];

            let pinned_target = match &mut resolved_pins {
                Some(pinned) => pinned.remove(&nid),
                None => hard.pin_for(&planned_graph, nid, topo_idx, || analysis.workload_class),
            };
            let bound_owner = if let Some(cover) = &declared_cover {
                Some(*cover.node_placement.get(&nid).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "declared Host cover lost source node #{}; rebuild its region offers",
                        nid.0,
                    ))
                })?)
            } else {
                assigned_device.map(|(ep, _)| ep)
            };
            let singleton = if bound_owner.is_none() {
                Some(NativeLeafSingleton::new(&planned_graph, nid).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "legacy placement has no source singleton for node #{}; rebuild the placement graph",
                        nid.0,
                    ))
                })?)
            } else {
                None
            };

            // Evaluate eligibility across all candidates.
            let mut eligible: Vec<(&EpCandidate, usize)> = Vec::new();
            let mut rejections: Vec<(EpId, String)> = Vec::new();

            for (cand_idx, cand) in self.candidates.iter().enumerate() {
                if bound_owner.is_some_and(|ep| ep != cand.ep) {
                    continue;
                }
                if let Some(req) = self.control.require_exclusive
                    && cand.ep != req
                {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: excluded by require_exclusive(EpId({}))",
                            cand.provider.name(),
                            req.0
                        ),
                    ));
                    continue;
                }
                if excluded.contains(&cand.ep) {
                    rejections.push((
                        cand.ep,
                        format!("{}: excluded by PlacementControl", cand.provider.name()),
                    ));
                    continue;
                }
                if self.candidates.len() == 1 && executor_owns_node(node) {
                    eligible.push((cand, cand_idx));
                    continue;
                }
                if let Some(singleton) = &singleton {
                    let offer = singleton.offer(cand.provider.as_ref());
                    #[cfg(test)]
                    if !matches!(offer, Err(NativeLeafDecline::ClosedSourceRequired)) {
                        SCORED_SOURCE_LEAF_PROBES.set(SCORED_SOURCE_LEAF_PROBES.get() + 1);
                    }
                    if let Err(decline) = offer {
                        let separator =
                            if matches!(decline, NativeLeafDecline::ClosedSourceRequired) {
                                " "
                            } else {
                                ": "
                            };
                        rejections.push((
                            cand.ep,
                            format!(
                                "{}{separator}{}",
                                cand.provider.name(),
                                decline.into_reason()
                            ),
                        ));
                        continue;
                    }
                }
                if let Some(reason) = hardware_rejection(analysis, &cand.hardware_profile, shapes) {
                    rejections.push((cand.ep, format!("{}: {reason}", cand.provider.name())));
                    continue;
                }
                eligible.push((cand, cand_idx));
            }

            if eligible.is_empty() {
                let opset = planned_graph.effective_opset(node).unwrap_or(u64::MAX);
                let providers_str = self
                    .candidates
                    .iter()
                    .map(|c| c.provider.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = rejections
                    .iter()
                    .map(|(_, r)| r.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(SessionError::unsupported_op(
                    node,
                    nid,
                    opset,
                    providers_str,
                    reason,
                ));
            }

            if let Some(ep) = bound_owner {
                for out in node.output_values() {
                    value_producer_ep.insert(out, ep);
                }
                decisions.insert(
                    nid,
                    NodeDecision {
                        ep,
                        pinned: true,
                        score: 0.0,
                        compute_cost: None,
                        regime: RooflineRegime::Unknown,
                        rationale: pinned_target.map_or_else(
                            || bound_rationale.clone(),
                            |(_, selector)| PlacementRationale::PinnedByCaller { selector },
                        ),
                        ranked_alternatives: vec![(ep, 0.0, None, RooflineRegime::Unknown)],
                    },
                );
                continue;
            }

            // Enforce hard pin_region.
            if let Some((pin_ep, selector_desc)) = pinned_target {
                let Some((cand, _)) = eligible.iter().find(|(c, _)| c.ep == pin_ep).copied() else {
                    let why = rejections
                        .iter()
                        .find(|(ep, _)| *ep == pin_ep)
                        .map(|(_, r)| r.as_str())
                        .unwrap_or("EP is ineligible for this node");
                    return Err(SessionError::Internal(format!(
                        "cannot satisfy PlacementControl::pin_region({selector_desc}) -> EpId({}) for node '{}' ({}, node#{}): {why}; unpin this region or enable a compatible provider",
                        pin_ep.0, node.name, node.op_type, nid.0
                    )));
                };
                let (compute_cost, _transfer_cost, regime) = self.evaluate_node_costs(
                    &planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                let decision = NodeDecision {
                    ep: pin_ep,
                    pinned: true,
                    score: 0.0,
                    compute_cost,
                    regime,
                    rationale: PlacementRationale::PinnedByCaller {
                        selector: selector_desc,
                    },
                    ranked_alternatives: vec![(pin_ep, 0.0, compute_cost, regime)],
                };
                for out in node.output_values() {
                    value_producer_ep.insert(out, pin_ep);
                }
                decisions.insert(nid, decision);
                continue;
            }

            // Score every eligible candidate.
            #[derive(Clone)]
            struct ScoredCandidate<'a> {
                cand: &'a EpCandidate,
                cand_idx: usize,
                score: f64,
                compute_cost: Option<Cost>,
                regime: RooflineRegime,
                rationale: PlacementRationale,
            }
            let mut scored: Vec<ScoredCandidate<'_>> = Vec::with_capacity(eligible.len());

            // An unmeasured link or latency is not a free provider crossing.
            let mut all_calibrated = true;
            let mut raw_evals = Vec::with_capacity(eligible.len());
            for &(cand, cand_idx) in &eligible {
                let (compute_cost, transfer_cost, regime) = self.evaluate_node_costs(
                    &planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                if compute_cost.is_none() || transfer_cost.is_none_or(|cost| cost.is_lower_bound) {
                    all_calibrated = false;
                }
                let ridge = analysis.structure.compute_dtype.and_then(|dt| {
                    let eff = self.effective_device_profile(cand, cand.provider.device_id());
                    let bw = eff
                        .memory_bandwidth
                        .at_parallelism(cand.hardware_profile.effective_parallelism())?;
                    let tp = eff.compute_throughput.get(dt)?;
                    (bw > 0.0 && tp > 0.0).then_some(tp / bw)
                });
                raw_evals.push((cand, cand_idx, compute_cost, transfer_cost, regime, ridge));
            }

            // Upstream producer locality: which EP produced most of this node's
            // non-initializer inputs?
            let primary_upstream_ep = node
                .inputs()
                .iter()
                .flatten()
                .filter_map(|v| value_producer_ep.get(v).copied())
                .next();

            for (cand, cand_idx, compute_cost, transfer_cost, regime, ridge) in raw_evals {
                let is_host = cand.provider.device_id().is_host_accessible();
                let is_discrete =
                    cand.hardware_profile.memory_topology == MemoryTopology::DiscreteDevice;
                let (inc_bytes, _) = node_incremental_bytes(cand, analysis);

                let (mut score, mut rationale) = if all_calibrated {
                    let comp_s = compute_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let xfer_s = transfer_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let switch_s = if primary_upstream_ep.is_some_and(|up| up != cand.ep) {
                        cand.hardware_profile
                            .effective_dispatch_overhead()
                            .as_secs_f64()
                    } else {
                        0.0
                    };
                    let total_s = comp_s + xfer_s + switch_s;
                    let latency_weight = 0.1 + 1.9 * (bias as f64);
                    let mut s = total_s * latency_weight;

                    // Dimensionally consistent, scale-invariant memory pressure
                    // factor for discrete devices when bias < 1.0 (zero on
                    // UnifiedHost or when weights are already shared/resident).
                    if is_discrete && inc_bytes > 0 && bias < 1.0 {
                        let budget_scale = effective_budgets
                            .get(&cand.ep)
                            .copied()
                            .flatten()
                            .unwrap_or(1024 * 1024 * 1024)
                            .max(1) as f64;
                        let mem_frac = ((inc_bytes as f64) / budget_scale).min(4.0);
                        s *= 1.0 + (1.0 - bias as f64) * mem_frac;
                    }

                    // High-vocab sparse table lookup penalty on discrete devices
                    // when table bytes vastly exceed gathered traffic.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup
                        && is_discrete
                        && analysis.structure.weight_bytes > 0
                        && bias < 0.95
                    {
                        s *= 1.0 + (1.0 - bias as f64) * 2.0;
                    }

                    // Small tie-break for preferred quantization format.
                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 1.0e-9 / (1.0 + rank as f64);
                    }

                    let rat = PlacementRationale::BestCostModel {
                        estimated_time_us: total_s * 1.0e6,
                        regime,
                        arithmetic_intensity: analysis.structure.arithmetic_intensity(),
                        ridge_point: ridge,
                    };
                    (s, rat)
                } else {
                    // Honest uncalibrated structural scoring: never fabricate
                    // fake durations; rank by hardware capability match,
                    // structural workload affinity, locality, and priority.
                    let mut s = (cand_idx as f64) * 1.0;
                    let mut rat = PlacementRationale::PriorityFallback;

                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 5.0 / (1.0 + rank as f64);
                        rat = PlacementRationale::HardwareCapabilityMatch {
                            detail: format!("preferred quantization {qfmt:?} (rank {rank})"),
                        };
                    }

                    // Sparse embedding table prefers host / unified memory when
                    // discrete device memory is finite or bias favors memory.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup {
                        if is_host || !is_discrete {
                            s -= 4.0 * (1.0 - bias as f64 + 0.25);
                            rat = PlacementRationale::HardwareCapabilityMatch {
                                detail: "sparse indexed table prefers host/unified memory".into(),
                            };
                        } else {
                            s += 4.0;
                        }
                    }

                    // Locality bonus to avoid unnecessary cross-EP ping-ponging.
                    if primary_upstream_ep == Some(cand.ep) {
                        s -= 0.25;
                    }

                    // Memory bias: when bias < 0.5 and discrete device holds
                    // large weights, favor host/UMA.
                    if bias < 0.5 && is_discrete && inc_bytes > 0 {
                        s += (0.5 - bias as f64) * 10.0;
                    }

                    (s, rat)
                };

                // KV placement policy applies to Attention nodes regardless of
                // calibration state (respecting explicit caller preference).
                if analysis.workload_class == WorkloadClass::Attention {
                    match kv_pref {
                        KvPlacementPreference::HostDynamic => {
                            if is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::HostDynamic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::DeviceStatic => {
                            if !is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::DeviceStatic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::Auto => {}
                    }
                }

                // Annotate explicit override / exclusion / capability fallback
                // rationales when higher-priority candidates were disqualified.
                if self.control.require_exclusive == Some(cand.ep) {
                    rationale = PlacementRationale::ExclusiveRequirement;
                } else if phase_ov.is_some()
                    && !matches!(
                        rationale,
                        PlacementRationale::KvPlacementPolicy { .. }
                            | PlacementRationale::BestCostModel { .. }
                    )
                {
                    rationale = PlacementRationale::PhaseOverride {
                        phase,
                        detail: format!("{rationale}"),
                    };
                }

                scored.push(ScoredCandidate {
                    cand,
                    cand_idx,
                    score,
                    compute_cost,
                    regime,
                    rationale,
                });
            }

            scored.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cand_idx.cmp(&b.cand_idx))
            });

            let best = scored[0].clone();
            let best_cand = best.cand;
            let best_idx = best.cand_idx;
            let best_score = best.score;
            let best_comp = best.compute_cost;
            let best_regime = best.regime;
            let mut best_rat = best.rationale;

            // If every higher-priority candidate (lower cand_idx) was rejected,
            // surface the exact reason in the rationale.
            let higher_rejected: Vec<String> = rejections
                .iter()
                .filter(|(ep, _)| {
                    self.candidates
                        .iter()
                        .position(|c| c.ep == *ep)
                        .is_some_and(|idx| idx < best_idx)
                })
                .map(|(_, r)| r.clone())
                .collect();
            if !higher_rejected.is_empty()
                && matches!(best_rat, PlacementRationale::PriorityFallback)
            {
                let excluded_higher = self.candidates[..best_idx]
                    .iter()
                    .find(|c| excluded.contains(&c.ep));
                best_rat = if let Some(ex) = excluded_higher {
                    PlacementRationale::ExcludedEpFallback { excluded_ep: ex.ep }
                } else {
                    PlacementRationale::CapabilityFallback {
                        rejected_eps: higher_rejected,
                    }
                };
            }

            let ranked_alternatives = scored
                .iter()
                .map(|s| (s.cand.ep, s.score, s.compute_cost, s.regime))
                .collect();

            for out in node.output_values() {
                value_producer_ep.insert(out, best_cand.ep);
            }
            decisions.insert(
                nid,
                NodeDecision {
                    ep: best_cand.ep,
                    pinned: self.control.require_exclusive.is_some(),
                    score: best_score,
                    compute_cost: best_comp,
                    regime: best_regime,
                    rationale: best_rat,
                    ranked_alternatives,
                },
            );
        }

        // Pass 1b: co-locate private helper nodes inside recognized declarative
        // IR regions (e.g. `DequantizeLinear -> [Transpose] -> MatMul`) onto
        // their anchor node's EP whenever eligible, so EPs receive the intact
        // standard pattern for local fusion (e.g. AffineMatMul / QNN QDQ).
        for &nid in &topo_order {
            let Some(anchor) = analyses[&nid].coplacement_anchor else {
                continue;
            };
            if decisions[&nid].pinned {
                continue;
            }
            let Some(anchor_ep) = decisions.get(&anchor).map(|d| d.ep) else {
                continue;
            };
            if decisions[&nid].ep == anchor_ep {
                continue;
            }
            if let Some(&(alt_ep, alt_score, alt_comp, alt_reg)) = decisions[&nid]
                .ranked_alternatives
                .iter()
                .find(|(ep, _, _, _)| *ep == anchor_ep)
            {
                let dec = decisions.get_mut(&nid).unwrap();
                dec.ep = alt_ep;
                dec.score = alt_score;
                dec.compute_cost = alt_comp;
                dec.regime = alt_reg;
                dec.rationale = PlacementRationale::HardwareCapabilityMatch {
                    detail: format!(
                        "co-located with recognized pattern anchor node#{} for intact EP fusion",
                        anchor.0
                    ),
                };
            }
        }

        // Pass 2: enforce per-EP resource budgets with deterministic
        // value-density spilling (lowest benefit-per-byte spills first).
        let mut spilled_nodes: HashMap<NodeId, (EpId, u64, u64)> = HashMap::new();
        let compute_ep_footprint = |ep: EpId,
                                    decisions: &HashMap<NodeId, NodeDecision>,
                                    trial_add: Option<NodeId>|
         -> (u64, u64, u64) {
            let cand = self.candidates.iter().find(|c| c.ep == ep).unwrap();
            let mut footprint = ModeledFootprint::default();
            let mut shared_saved = 0u64;
            for (&nid, dec) in decisions {
                if dec.ep == ep {
                    footprint.include(&analyses[&nid], &init_byte_sizes);
                }
            }
            if let Some(extra_nid) = trial_add
                && decisions.get(&extra_nid).is_none_or(|d| d.ep != ep)
            {
                footprint.include(&analyses[&extra_nid], &init_byte_sizes);
            }
            if let Some(group) = &self.control.shared_weight_group {
                let ns = cand.provider.shared_weight_namespace();
                let wids: Vec<WeightId> = footprint
                    .initializers
                    .iter()
                    .filter_map(|v| init_weight_ids.get(v).copied())
                    .collect();
                shared_saved = group
                    .resident_weight_bytes_for_namespace(&ns, &wids)
                    .min(footprint.weight_bytes);
            }
            (
                footprint.total_bytes(shared_saved),
                footprint.weight_bytes.saturating_sub(shared_saved),
                shared_saved,
            )
        };

        // Iterate until every bounded EP fits within its budget.
        let max_spill_iters = topo_order.len().saturating_mul(self.candidates.len()) + 1;
        for _ in 0..max_spill_iters {
            let mut spilled_any = false;
            for cand in &self.candidates {
                let Some(budget) = effective_budgets.get(&cand.ep).copied().flatten() else {
                    continue;
                };
                let (total_used, _, _) = compute_ep_footprint(cand.ep, &decisions, None);
                if total_used <= budget {
                    continue;
                }

                // Collect spillable nodes currently assigned to `cand.ep` that
                // have an eligible fallback EP with room.
                let mut candidates_to_spill: Vec<(
                    NodeId,
                    usize,
                    EpId,
                    f64,
                    Option<Cost>,
                    RooflineRegime,
                )> = Vec::new();

                for (topo_idx, &nid) in topo_order.iter().enumerate() {
                    let dec = &decisions[&nid];
                    if dec.ep != cand.ep || dec.pinned {
                        continue;
                    }
                    let analysis = &analyses[&nid];
                    let (node_bytes, _) = node_incremental_bytes(cand, analysis);

                    // Evaluate trial-move footprint on `alt_ep` using the exact
                    // same initializer-deduplicating + peak-activation formula
                    // as final accounting so destinations already holding the
                    // weight are never spuriously rejected.
                    let best_fallback = dec.ranked_alternatives.iter().find_map(
                        |&(alt_ep, alt_score, alt_comp, alt_reg)| {
                            if alt_ep == cand.ep {
                                return None;
                            }
                            if let Some(alt_budget) =
                                effective_budgets.get(&alt_ep).copied().flatten()
                            {
                                let (trial_total, _, _) =
                                    compute_ep_footprint(alt_ep, &decisions, Some(nid));
                                if trial_total > alt_budget {
                                    return None;
                                }
                            }
                            let benefit = (alt_score - dec.score).max(0.0);
                            let density = benefit / (node_bytes.max(1) as f64);
                            Some((alt_ep, density, alt_comp, alt_reg))
                        },
                    );
                    if let Some((alt_ep, density, alt_comp, alt_reg)) = best_fallback {
                        candidates_to_spill
                            .push((nid, topo_idx, alt_ep, density, alt_comp, alt_reg));
                    }
                }

                if candidates_to_spill.is_empty() {
                    return Err(SessionError::Internal(format!(
                        "EP '{}' (EpId({})) requires {total_used} bytes which exceeds its budget of {budget} bytes, and no spillable nodes have an eligible fallback EP with available budget; raise max_device_bytes, add a fallback EP, or relax pin_region/require_exclusive constraints",
                        cand.provider.name(),
                        cand.ep.0
                    )));
                }

                // Spill the lowest benefit-per-byte node first (ties broken by
                // later topological order so earlier producer chains stay together).
                candidates_to_spill.sort_by(|a, b| {
                    a.3.partial_cmp(&b.3)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.1.cmp(&a.1))
                });
                let (spill_nid, _, target_ep, _, target_comp, target_reg) = candidates_to_spill[0];
                let target_cand = self.candidates.iter().find(|c| c.ep == target_ep).unwrap();

                let dec = decisions.get_mut(&spill_nid).unwrap();
                dec.ep = target_ep;
                dec.compute_cost = target_comp;
                dec.regime = target_reg;
                dec.rationale = PlacementRationale::BudgetFallback {
                    preferred_ep: cand.ep,
                    preferred_ep_name: cand.provider.name().to_string(),
                    required_bytes: total_used,
                    available_bytes: budget,
                    reason: format!(
                        "spilled lowest benefit-per-byte node to '{}'",
                        target_cand.provider.name()
                    ),
                };
                spilled_nodes.insert(spill_nid, (cand.ep, total_used, budget));
                spilled_any = true;
                break;
            }
            if !spilled_any {
                break;
            }
        }

        // Pass 3: assemble final convex partitions and deduplicated transfers
        // via `hetero::plan_assigned` (single partitioning mechanism).
        let node_placement: HashMap<NodeId, EpId> =
            decisions.iter().map(|(&nid, dec)| (nid, dec.ep)).collect();
        let declared = declared_cover.is_some();
        let mut heterogeneous = match declared_cover {
            Some(cover) => cover,
            None => plan_assigned(
                planned_graph.into_owned(),
                legalized,
                &provider_slots,
                node_placement,
            )?,
        };
        if let Some((_, Some(device))) = assigned_device {
            for partition in &mut heterogeneous.partitions {
                partition.device = device;
            }
        }
        let final_graph = heterogeneous.legalized_graph.as_deref().unwrap_or(graph);
        let lowered_cost = match selected_cost {
            Some(cost) => Some(cost),
            None if declared => Some(self.lowered_cover_cost(final_graph, &heterogeneous)?),
            None => None,
        };

        // Pass 4: build rich per-partition and per-EP summaries.
        let mut partition_records = Vec::with_capacity(heterogeneous.partitions.len());
        let mut total_time = Duration::ZERO;
        let mut all_partitions_timed = !heterogeneous.partitions.is_empty();
        let mut has_lower_bound = false;
        let mut pending_transfers: HashMap<_, _> = heterogeneous
            .transfers
            .iter()
            .enumerate()
            .map(|(index, transfer)| ((transfer.value, transfer.to_ep), index))
            .collect();

        let mut ep_partition_counts: HashMap<EpId, usize> = HashMap::new();
        let mut ep_node_counts: HashMap<EpId, usize> = HashMap::new();
        let mut ep_spilled_counts: HashMap<EpId, usize> = HashMap::new();

        for (p_idx, part) in heterogeneous.partitions.iter().enumerate() {
            let cand = self
                .candidates
                .iter()
                .find(|c| c.ep == part.ep)
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "missing EpCandidate for partition EpId({})",
                        part.ep.0
                    ))
                })?;

            let mut part_inits: BTreeSet<ValueId> = BTreeSet::new();
            let mut part_act_bytes = 0u64;
            let mut part_flops = 0u64;
            let mut has_flops = false;
            let mut part_traffic = 0u64;
            let mut part_comp_time = Duration::ZERO;
            let mut part_comp_bytes = 0u64;
            let mut part_comp_known = !part.nodes.is_empty();
            let mut part_comp_lb = false;
            let mut dominant_class = WorkloadClass::General;
            let mut dominant_weight = 0u64;
            let mut dominant_regime = RooflineRegime::Unknown;
            let mut partition_rationale: Option<PlacementRationale> = None;
            let mut has_spilled = false;

            for &nid in &part.nodes {
                let analysis = &analyses[&nid];
                let dec = &decisions[&nid];
                for &iv in &analysis.initializer_values {
                    part_inits.insert(iv);
                }
                part_act_bytes = part_act_bytes.max(analysis.structure.activation_bytes);
                part_traffic = part_traffic.saturating_add(analysis.structure.bytes_moved);
                if let Some(f) = analysis.structure.flops {
                    part_flops = part_flops.saturating_add(f);
                    has_flops = true;
                }
                if let Some(c) = dec.compute_cost {
                    part_comp_time += c.time;
                    part_comp_bytes = part_comp_bytes.saturating_add(c.memory_bytes);
                    part_comp_lb |= c.is_lower_bound;
                } else {
                    part_comp_known = false;
                }
                let node_importance = analysis
                    .structure
                    .weight_bytes
                    .saturating_add(analysis.structure.bytes_moved)
                    .max(1);
                if node_importance >= dominant_weight {
                    dominant_weight = node_importance;
                    dominant_class = analysis.workload_class;
                    dominant_regime = dec.regime;
                }
                if spilled_nodes.contains_key(&nid) {
                    has_spilled = true;
                    partition_rationale = Some(dec.rationale.clone());
                } else if partition_rationale.is_none()
                    || (matches!(dec.rationale, PlacementRationale::PinnedByCaller { .. })
                        && match partition_rationale {
                            Some(PlacementRationale::HomogeneousPinRequirement) => true,
                            Some(
                                PlacementRationale::ExclusiveRequirement
                                | PlacementRationale::DeclaredHostCover
                                | PlacementRationale::PriorityFallback
                                | PlacementRationale::CheaperRegionCover,
                            ) => declared,
                            _ => false,
                        })
                {
                    partition_rationale = Some(dec.rationale.clone());
                }
            }

            let part_weight_bytes: u64 = part_inits
                .iter()
                .map(|v| init_byte_sizes.get(v).copied().unwrap_or(0))
                .sum();
            let part_shared_saved = if let Some(group) = &self.control.shared_weight_group {
                let ns = cand.provider.shared_weight_namespace();
                let wids: Vec<WeightId> = part_inits
                    .iter()
                    .filter_map(|v| init_weight_ids.get(v).copied())
                    .collect();
                group
                    .resident_weight_bytes_for_namespace(&ns, &wids)
                    .min(part_weight_bytes)
            } else {
                0
            };

            let estimated_compute_cost = if let Some(cost) = &lowered_cost {
                cost.regions[p_idx]
            } else if part_comp_known {
                let cost = if part_comp_lb {
                    Cost::lower_bound(part_comp_time, part_comp_bytes)
                } else {
                    Cost::estimate(part_comp_time, part_comp_bytes)
                };
                total_time += cost.time;
                Some(cost)
            } else {
                all_partitions_timed = false;
                None
            };
            has_lower_bound |= estimated_compute_cost.is_some_and(|cost| cost.is_lower_bound);

            // The first consumer pays for the shared device realization.
            // The finalized transfer DAG retains it for later consumers.
            let mut xfer_time = Duration::ZERO;
            let mut xfer_bytes = 0u64;
            let mut xfer_known = true;
            let mut xfer_lb = false;
            let mut any_xfer = false;
            for value in &part.inputs {
                let Some(index) = pending_transfers.remove(&(*value, part.ep)) else {
                    continue;
                };
                any_xfer = true;
                let copy_cost = if let Some(cost) = &lowered_cost {
                    cost.transfers[index]
                } else {
                    let xfer = &heterogeneous.transfers[index];
                    self.estimate_realized_copy(
                        final_graph.value(xfer.value),
                        xfer.from,
                        xfer.to,
                        Self::legacy_copy_memory_kind(xfer.from, xfer.to),
                    )
                };
                if let Some(cost) = copy_cost {
                    xfer_time += cost.time;
                    xfer_bytes = xfer_bytes.saturating_add(cost.memory_bytes);
                    xfer_lb |= cost.is_lower_bound;
                } else {
                    xfer_known = false;
                }
            }
            let estimated_transfer_in_cost = if !any_xfer {
                Some(Cost::zero())
            } else if xfer_known {
                let cost = if xfer_lb {
                    Cost::lower_bound(xfer_time, xfer_bytes)
                } else {
                    Cost::estimate(xfer_time, xfer_bytes)
                };
                if lowered_cost.is_none() {
                    total_time += cost.time;
                }
                has_lower_bound |= cost.is_lower_bound;
                Some(cost)
            } else {
                all_partitions_timed = false;
                None
            };

            let arithmetic_intensity =
                (!declared && assigned_device.is_none() && has_flops && part_traffic > 0)
                    .then_some(part_flops as f64 / part_traffic as f64);

            *ep_partition_counts.entry(part.ep).or_default() += 1;
            *ep_node_counts.entry(part.ep).or_default() += part.nodes.len();
            if has_spilled {
                *ep_spilled_counts.entry(part.ep).or_default() += 1;
            }

            partition_records.push(PartitionPlacementRecord {
                partition_index: p_idx,
                ep: part.ep,
                ep_name: cand.provider.name().to_string(),
                device: part.device,
                nodes: part.nodes.clone(),
                workload_class: dominant_class,
                estimated_compute_cost,
                estimated_transfer_in_cost,
                weight_bytes: part_weight_bytes,
                activation_bytes: part_act_bytes,
                shared_weight_bytes_saved: part_shared_saved,
                arithmetic_intensity,
                regime: dominant_regime,
                rationale: partition_rationale.unwrap_or(PlacementRationale::PriorityFallback),
            });
        }

        if let Some(&index) = pending_transfers.values().next() {
            let transfer = &heterogeneous.transfers[index];
            return Err(SessionError::Internal(format!(
                "transfer of value #{} to EpId({}) has no consuming partition; rebuild the placement cover before estimating its cost",
                transfer.value.0, transfer.to_ep.0,
            )));
        }

        let ep_summaries = self
            .candidates
            .iter()
            .map(|cand| {
                let (total_assigned, net_weights, shared_saved) =
                    compute_ep_footprint(cand.ep, &decisions, None);
                let act = total_assigned.saturating_sub(net_weights);
                EpResourceSummary {
                    ep: cand.ep,
                    ep_name: cand.provider.name().to_string(),
                    device: assigned_device
                        .filter(|(ep, _)| *ep == cand.ep)
                        .and_then(|(_, device)| device)
                        .unwrap_or_else(|| cand.provider.device_id()),
                    budget_bytes: effective_budgets.get(&cand.ep).copied().flatten(),
                    assigned_weight_bytes: net_weights,
                    assigned_activation_bytes: act,
                    shared_weight_bytes_saved: shared_saved,
                    partition_count: ep_partition_counts.get(&cand.ep).copied().unwrap_or(0),
                    node_count: ep_node_counts.get(&cand.ep).copied().unwrap_or(0),
                    spilled_partition_count: ep_spilled_counts.get(&cand.ep).copied().unwrap_or(0),
                }
            })
            .collect();

        let (total_estimated_time, public_device_copies) = match lowered_cost {
            Some(cost) => (
                cost.total.map(|total| total.time),
                cost.public_device_copies,
            ),
            None => (all_partitions_timed.then_some(total_time), Vec::new()),
        };
        has_lower_bound |= public_device_copies
            .iter()
            .any(|copy| copy.cost.is_some_and(|cost| cost.is_lower_bound));
        Ok(PlacementPlan {
            heterogeneous,
            partitions: partition_records,
            ep_summaries,
            public_device_copies,
            total_estimated_time,
            has_lower_bound_estimates: has_lower_bound,
            selected_by_region_cost: cover_selection.by_cost,
            phase,
            kv_placement: kv_pref,
        })
    }

    fn evaluate_node_costs(
        &self,
        graph: &Graph,
        node_id: NodeId,
        cand: &EpCandidate,
        analysis: &NodeWorkloadAnalysis,
        value_producer_ep: &HashMap<ValueId, EpId>,
    ) -> (Option<Cost>, Option<Cost>, RooflineRegime) {
        let par = cand.hardware_profile.effective_parallelism();
        let eff_profile = self.effective_device_profile(cand, cand.provider.device_id());
        let detailed = PlacementCostModel::op_cost_detailed_with_profile(
            &analysis.structure,
            eff_profile,
            par,
        );
        let (compute_cost, regime) = match detailed {
            Some(est) => (Some(est.cost), est.regime),
            None => (None, RooflineRegime::Unknown),
        };

        let mut xfer_time = Duration::ZERO;
        let mut xfer_bytes = 0u64;
        let mut xfer_lb = false;
        let mut xfer_known = true;
        let mut any_xfer = false;
        let mut seen_inputs = BTreeSet::new();

        for in_vid in graph.node(node_id).inputs().iter().flatten().copied() {
            if !seen_inputs.insert(in_vid) {
                continue;
            }
            let Some(&src_ep) = value_producer_ep.get(&in_vid) else {
                continue;
            };
            if src_ep == cand.ep {
                continue;
            }
            let Some(src_cand) = self.candidates.iter().find(|c| c.ep == src_ep) else {
                continue;
            };
            any_xfer = true;
            if let Some(c) = self.estimate_transfer_between(
                graph.value(in_vid),
                src_ep,
                src_cand.provider.device_id(),
                cand.ep,
                cand.provider.device_id(),
            ) {
                xfer_time += c.time;
                xfer_bytes = xfer_bytes.saturating_add(c.memory_bytes);
                xfer_lb |= c.is_lower_bound;
            } else {
                xfer_known = false;
            }
        }

        let transfer_cost = if !any_xfer {
            Some(Cost::zero())
        } else if xfer_known {
            Some(if xfer_lb {
                Cost::lower_bound(xfer_time, xfer_bytes)
            } else {
                Cost::estimate(xfer_time, xfer_bytes)
            })
        } else {
            None
        };

        (compute_cost, transfer_cost, regime)
    }

    fn estimate_transfer_between(
        &self,
        value: &nxrt_ir::Value,
        src_ep: EpId,
        src_device: DeviceId,
        dst_ep: EpId,
        dst_device: DeviceId,
    ) -> Option<Cost> {
        // Keep legacy per-node ranking unchanged until it can compare whole
        // covers. Finalized plans price the copies they actually schedule.
        if src_ep == dst_ep || DeviceKey::from(src_device) == DeviceKey::from(dst_device) {
            return Some(Cost::zero());
        }
        let topology = |ep| {
            self.candidates
                .iter()
                .find(|candidate| candidate.ep == ep)
                .map(|candidate| candidate.hardware_profile.memory_topology)
        };
        if topology(src_ep) == Some(MemoryTopology::UnifiedHost)
            && topology(dst_ep) == Some(MemoryTopology::UnifiedHost)
        {
            return Some(Cost::zero());
        }
        self.cost_model.transfer_cost(
            Self::transfer_bytes(value)?,
            &DeviceKey::from(src_device),
            &DeviceKey::from(dst_device),
            HostMemoryKind::Pinned,
        )
    }

    fn legacy_copy_memory_kind(src_device: DeviceId, dst_device: DeviceId) -> HostMemoryKind {
        if src_device.is_host_accessible() && dst_device.is_host_accessible() {
            HostMemoryKind::Pageable
        } else {
            HostMemoryKind::Pinned
        }
    }

    fn estimate_realized_copy(
        &self,
        value: &nxrt_ir::Value,
        src_device: DeviceId,
        dst_device: DeviceId,
        host: HostMemoryKind,
    ) -> Option<Cost> {
        let bytes = Self::transfer_bytes(value)?;
        if bytes == 0 {
            return Some(Cost::zero());
        }
        self.cost_model.copy_cost(
            bytes,
            &DeviceKey::from(src_device),
            &DeviceKey::from(dst_device),
            host,
        )
    }

    fn transfer_bytes(value: &nxrt_ir::Value) -> Option<u64> {
        let dtype = value.tensor_dtype().filter(|dtype| dtype.bit_size() != 0)?;
        let elements = value
            .tensor_shape()?
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(dim.as_static()?))?;
        u64::try_from(dtype.checked_storage_bytes(elements)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_cost_model::{
        DeviceProfile, DynamicShapeSupport, MeasuredLinkState, MemoryBandwidth, QuantizationFormat,
        TransferProfile,
    };
    use nxrt_ep_api::{
        DeviceBuffer, EpConfig, EpError, Fence, Kernel, KernelMatch, Result as EpResult,
    };
    use nxrt_ir::{
        DataType, DeviceType, Dim, Node, Shape, TensorData, TensorLayout, WeightRef, static_shape,
    };
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    #[test]
    fn cover_cost_comparison_keeps_priority_for_ties_and_lower_bounds() {
        let cover = |total| LoweredCoverCost {
            regions: Vec::new(),
            transfers: Vec::new(),
            public_device_copies: Vec::new(),
            total,
        };
        let priority = cover(Some(Cost::estimate(Duration::from_micros(20), 8)));
        let tied = cover(Some(Cost::estimate(Duration::from_micros(20), 4)));
        let optimistic = cover(Some(Cost::lower_bound(Duration::from_micros(1), 4)));
        assert!(!tied.is_cheaper_than(&priority));
        assert!(!optimistic.is_cheaper_than(&priority));
        assert!(!priority.is_cheaper_than(&optimistic));
    }
    struct MockEp {
        name: String,
        device: DeviceId,
        supported_ops: BTreeSet<String>,
        compiled_regions_only: bool,
    }

    impl MockEp {
        fn new(name: &str, device: DeviceId, ops: &[&str]) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                device,
                supported_ops: ops.iter().map(|s| (*s).to_string()).collect(),
                compiled_regions_only: false,
            })
        }
    }

    impl ExecutionProvider for MockEp {
        fn requires_closed_source_regions(&self) -> bool {
            self.compiled_regions_only
        }

        fn name(&self) -> &str {
            &self.name
        }
        fn device_type(&self) -> DeviceType {
            self.device.device_type
        }
        fn device_id(&self) -> DeviceId {
            self.device
        }
        fn initialize(&mut self, _config: &EpConfig) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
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
            if self.supported_ops.contains(&op.op_type) {
                KernelMatch::Supported {
                    cost: nxrt_ep_api::Cost::default(),
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::None,
                    required_input_layouts: None,
                    output_layouts: Vec::new(),
                }
            } else {
                KernelMatch::unsupported(format!("{} declines {}", self.name, op.op_type))
            }
        }
        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::NotInitialized)
        }
        fn allocate(&self, _size: usize, _alignment: usize) -> EpResult<DeviceBuffer> {
            Err(EpError::NotInitialized)
        }
        fn deallocate(&self, _buffer: DeviceBuffer) -> EpResult<()> {
            Ok(())
        }
        fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> EpResult<()> {
            Ok(())
        }
        fn copy_async(
            &self,
            _src: &DeviceBuffer,
            _dst: &mut DeviceBuffer,
            _size: usize,
        ) -> EpResult<Fence> {
            Ok(Fence::default())
        }
        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    #[test]
    fn provider_declared_region_only_placement_does_not_probe_leaf_kernels() {
        let (graph, first, second) = make_two_matmul_graph(1, 16, 16);
        let mut compiler = MockEp::new("region compiler", DeviceId::cpu(), &["MatMul"]);
        Arc::get_mut(&mut compiler).unwrap().compiled_regions_only = true;
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), compiler),
            EpCandidate::from_provider(
                EpId(1),
                MockEp::new("legacy", DeviceId::cpu(), &["MatMul"]),
            ),
        ]);
        let before = SCORED_SOURCE_LEAF_PROBES.get();
        let plan = planner
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
        assert_eq!(plan.heterogeneous.node_placement[&first], EpId(1));
        assert_eq!(plan.heterogeneous.node_placement[&second], EpId(1));
        assert!(
            plan.summary()
                .contains("region compiler requires a closed source region")
        );
    }

    #[test]
    fn legacy_scoring_excludes_compile_only_candidates_without_leaf_probes() {
        let (mut graph, first, second) = make_two_matmul_graph(1, 16, 16);
        let limits = OnnxLoadLimits::default();
        let weights = Arc::new(WeightStore::new());
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights, limits,
            )));
        let candidates = [
            EpCandidate::from_provider(EpId(3), Arc::new(cpu)),
            EpCandidate::from_provider(
                EpId(1),
                MockEp::new("legacy", DeviceId::cpu(), &["MatMul"]),
            ),
        ];
        let planner = PlacementPlanner::new(candidates.to_vec());
        let before = SCORED_SOURCE_LEAF_PROBES.get();
        let plan = planner.plan(&graph, None, &limits).unwrap();
        assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
        for node in [first, second] {
            assert_eq!(plan.heterogeneous.node_placement[&node], EpId(1));
        }
        assert!(plan.summary().contains("requires a closed source region"));

        let pinned = PlacementPlanner::new(candidates.to_vec()).with_control(
            PlacementControl::new().pin_region(RegionSelector::Nodes([first].into()), EpId(3)),
        );
        let error = pinned.plan(&graph, None, &limits).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot satisfy PlacementControl::pin_region")
        );
        assert!(
            error
                .to_string()
                .contains("requires a closed source region")
        );

        let excluded = PlacementPlanner::new(candidates.to_vec())
            .with_control(PlacementControl::new().exclude_ep(EpId(3)))
            .plan(&graph, None, &limits)
            .unwrap();
        let summary = excluded.summary();
        assert!(summary.contains("EpId(3) excluded by caller"));
        assert!(!summary.contains("requires a closed source region"));

        let before = SCORED_SOURCE_LEAF_PROBES.get();
        let single = PlacementPlanner::new(vec![candidates[0].clone()]);
        assert!(matches!(
            single.plan(&graph, None, &limits),
            Err(SessionError::UnsupportedOp { reason, .. })
                if reason.contains("requires a closed source region")
        ));
        assert_eq!(SCORED_SOURCE_LEAF_PROBES.get(), before);

        graph.set_opset_import("fixture", 1);
        graph.node_mut(first).set_domain("fixture");
        let before = SCORED_SOURCE_LEAF_PROBES.get();
        let plan = planner.plan(&graph, None, &limits).unwrap();
        assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
        for node in [first, second] {
            assert_eq!(plan.heterogeneous.node_placement[&node], EpId(1));
        }
        assert!(plan.summary().contains("requires a closed source region"));
        let error = pinned.plan(&graph, None, &limits).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot satisfy PlacementControl::pin_region")
        );
        assert!(
            error
                .to_string()
                .contains("requires a closed source region")
        );
    }

    fn zero_weight(dtype: DataType, dims: Vec<usize>) -> WeightRef {
        let elems: usize = dims.iter().product();
        let bytes = tensor_storage_bytes(dtype, elems as u64) as usize;
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            dims,
            vec![0u8; bytes],
        )))
    }

    fn make_two_matmul_graph(seq_len: usize, k: usize, n: usize) -> (Graph, NodeId, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, seq_len, k]));
        g.add_input(x);
        let w1 = g.create_named_value("w1", DataType::Float16, static_shape([k, n]));
        g.set_initializer(w1, zero_weight(DataType::Float16, vec![k, n]));
        let h = g.create_named_value("h", DataType::Float16, static_shape([1, seq_len, n]));
        let n1 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w1)],
            vec![h],
        ));
        let w2 = g.create_named_value("w2", DataType::Float16, static_shape([n, n]));
        g.set_initializer(w2, zero_weight(DataType::Float16, vec![n, n]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, seq_len, n]));
        let n2 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(h), Some(w2)],
            vec![y],
        ));
        g.add_output(y);
        (g, n1, n2)
    }

    #[test]
    fn finalized_legacy_plan_reports_uncalibrated_same_device_copy() {
        let (graph, first_node, second_node) = make_two_matmul_graph(1, 4, 4);
        let device = DeviceId::cpu();
        let slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: MockEp::new("first", device, &["MatMul"]),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: MockEp::new("second", device, &["MatMul"]),
            },
        ];
        let mut profile = DeviceProfile::new("cpu");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        let mut model = PlacementCostModel::new();
        model.set_device_profile(DeviceKey::cpu(), profile);
        let candidates = slots
            .iter()
            .map(|slot| {
                EpCandidate::new(
                    slot.ep,
                    slot.provider.clone(),
                    EpHardwareProfile::from_device_profile(DeviceProfile::new("cpu candidate")),
                )
            })
            .collect::<Vec<_>>();
        let control = PlacementControl::new()
            .pin_region(RegionSelector::Nodes(BTreeSet::from([first_node])), EpId(0))
            .pin_region(
                RegionSelector::Nodes(BTreeSet::from([second_node])),
                EpId(1),
            );
        let plan = PlacementPlanner::new(candidates)
            .with_control(control)
            .with_cost_model(model)
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        let cover = &plan.heterogeneous;
        assert_eq!(cover.partitions.len(), 2);
        assert_eq!(cover.transfers.len(), 1);
        assert!(plan.partitions[1].estimated_transfer_in_cost.is_none());
        assert!(plan.total_estimated_time.is_none());
    }

    #[test]
    fn shared_inbound_transfer_is_charged_once_or_reported_as_unknown() {
        for (symbolic, has_link) in [(false, true), (true, true), (false, false)] {
            let (mut candidates, calibrated) = calibrated_accel_and_cpu();
            let [accel, cpu] = candidates.as_mut_slice() else {
                panic!("expected accelerator and CPU");
            };
            accel.provider = MockEp::new("accel", accel.provider.device_id(), &["Add", "Abs"]);
            accel.hardware_profile.dynamic_shape_support = DynamicShapeSupport::Full;
            cpu.provider = MockEp::new("cpu", cpu.provider.device_id(), &["Relu"]);
            let accel_ep = accel.ep;

            let mut graph = Graph::new();
            graph.set_opset_import("", 21);
            let shape = if symbolic {
                vec![Dim::Symbolic(graph.intern_symbol("rows")), Dim::Static(64)]
            } else {
                static_shape([1, 64])
            };
            let x = graph.create_named_value("x", DataType::Float16, shape.clone());
            let shared = graph.create_named_value("shared", DataType::Float16, shape.clone());
            graph.add_input(x);
            graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![shared]));
            for (name, op, inputs) in [
                ("sum", "Add", vec![Some(shared), Some(shared)]),
                ("abs", "Abs", vec![Some(shared)]),
            ] {
                let out = graph.create_named_value(name, DataType::Float16, shape.clone());
                graph.insert_node(Node::new(NodeId(0), op, inputs, vec![out]));
                graph.add_output(out);
            }
            let model = if has_link {
                calibrated
            } else {
                PlacementCostModel::new()
            };
            let planner = PlacementPlanner::new(candidates).with_cost_model(model);
            let plan = planner
                .plan(&graph, None, &OnnxLoadLimits::default())
                .unwrap();
            assert_eq!(plan.heterogeneous.transfers.len(), 1);
            assert!(
                plan.partitions
                    .iter()
                    .all(|part| part.estimated_compute_cost.is_some())
            );
            let inbound: Vec<_> = plan
                .partitions
                .iter()
                .filter(|part| part.ep == accel_ep)
                .map(|part| part.estimated_transfer_in_cost)
                .collect();
            assert_eq!(inbound.len(), 2);
            assert_eq!(inbound[1], Some(Cost::zero()));
            let lowered = planner
                .lowered_cover_cost(&graph, &plan.heterogeneous)
                .unwrap();
            assert!(
                lowered.regions.iter().all(Option::is_none),
                "legacy leaves report no lowered work"
            );
            assert_eq!(lowered.transfers, [inbound[0]]);
            assert_eq!(lowered.total, None);
            if has_link && !symbolic {
                assert_eq!(inbound[0].unwrap().memory_bytes, 128);
                assert!(plan.total_estimated_time.is_some());
            } else {
                assert!(inbound[0].is_none());
                assert!(plan.total_estimated_time.is_none());
            }
        }
    }

    #[test]
    fn an_unmeasured_link_cannot_win_as_a_free_provider_crossing() {
        let (mut candidates, calibrated) = calibrated_accel_and_cpu();
        let [accel, cpu] = candidates.as_mut_slice() else {
            panic!("expected accelerator and CPU");
        };
        accel.provider = MockEp::new("accel", accel.provider.device_id(), &["Add"]);
        accel.hardware_profile.preferred_quantization.clear();
        cpu.provider = MockEp::new("cpu", cpu.provider.device_id(), &["Relu", "Add"]);
        cpu.hardware_profile.device_profile.memory_bandwidth =
            MemoryBandwidth::from_samples([(1, 1.0e6)]);
        let accel_ep = accel.ep;
        let cpu_ep = cpu.ep;
        let mut no_latency = PlacementCostModel::new();
        no_latency.set_transfer_profile(
            DeviceKey::from(cpu.provider.device_id()),
            DeviceKey::from(accel.provider.device_id()),
            TransferProfile {
                pinned_bandwidth: Some(32.0e9),
                ..TransferProfile::unknown()
            },
        );
        candidates.swap(0, 1);

        let mut graph = Graph::new();
        graph.set_opset_import("", 21);
        let shape = static_shape([1, 65_536]);
        let x = graph.create_named_value("x", DataType::Float16, shape.clone());
        let relu = graph.create_named_value("relu", DataType::Float16, shape.clone());
        let out = graph.create_named_value("out", DataType::Float16, shape);
        graph.add_input(x);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]));
        let add = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(relu), Some(relu)],
            vec![out],
        ));
        graph.add_output(out);

        for (model, expected) in [
            (calibrated, accel_ep),
            (PlacementCostModel::new(), cpu_ep),
            (no_latency, cpu_ep),
        ] {
            let plan = PlacementPlanner::new(candidates.clone())
                .with_cost_model(model)
                .plan(&graph, None, &OnnxLoadLimits::default())
                .unwrap();
            assert_eq!(plan.heterogeneous.node_placement[&add], expected);
        }
    }

    fn calibrated_accel_and_cpu() -> (Vec<EpCandidate>, PlacementCostModel) {
        let accel_dev = DeviceId::new(DeviceType::Custom(1), 0);
        let cpu_dev = DeviceId::cpu();

        // Accelerator: high FP16 compute (10 TFLOP/s), moderate bandwidth (80 GB/s).
        // Ridge point = 10e12 / 80e9 = 125 FLOP/byte.
        let mut accel_rates = DeviceProfile::new("accel");
        accel_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 80.0e9)]);
        accel_rates
            .compute_throughput
            .set(DataType::Float16, 10.0e12);
        accel_rates.launch_overhead = Some(Duration::from_micros(5));
        let accel_hw = EpHardwareProfile::from_device_profile(accel_rates)
            .with_dynamic_shape_support(DynamicShapeSupport::FixedOnly)
            .with_memory_topology(MemoryTopology::DiscreteDevice)
            .with_preferred_quantization([
                QuantizationFormat::Int4Block,
                QuantizationFormat::Int8Symmetric,
                QuantizationFormat::Float16,
            ])
            .with_dispatch_overhead(Duration::from_micros(10));

        // Host CPU: lower FP16 compute (0.5 TFLOP/s), higher DRAM bandwidth (160 GB/s)
        // for modeling bandwidth-vs-compute asymmetry cleanly.
        let mut cpu_rates = DeviceProfile::new("cpu");
        cpu_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 160.0e9)]);
        cpu_rates.compute_throughput.set(DataType::Float16, 0.5e12);
        cpu_rates.launch_overhead = Some(Duration::from_micros(2));
        let cpu_hw = EpHardwareProfile::from_device_profile(cpu_rates)
            .with_dynamic_shape_support(DynamicShapeSupport::Full)
            .with_memory_topology(MemoryTopology::UnifiedHost);

        let accel_ep = MockEp::new(
            "accel_ep",
            accel_dev,
            &["MatMul", "Gather", "Attention", "Add"],
        );
        let cpu_ep = MockEp::new("cpu_ep", cpu_dev, &["MatMul", "Gather", "Attention", "Add"]);

        let mut model = PlacementCostModel::new();
        model.set_hardware_profile(DeviceKey::from(accel_dev), accel_hw.clone());
        model.set_hardware_profile(DeviceKey::from(cpu_dev), cpu_hw.clone());
        let link = TransferProfile {
            latency_base: Some(Duration::from_micros(5)),
            pinned_bandwidth: Some(32.0e9),
            pageable_bandwidth: Some(16.0e9),
            is_async_capable: true,
            measured_link_state: MeasuredLinkState::Active,
        };
        model.set_transfer_profile(
            DeviceKey::from(cpu_dev),
            DeviceKey::from(accel_dev),
            link.clone(),
        );
        model.set_transfer_profile(DeviceKey::from(accel_dev), DeviceKey::from(cpu_dev), link);

        let candidates = vec![
            EpCandidate::new(EpId(0), accel_ep, accel_hw),
            EpCandidate::new(EpId(1), cpu_ep, cpu_hw),
        ];
        (candidates, model)
    }

    #[test]
    fn arithmetic_intensity_places_prefill_on_compute_ep_and_decode_on_bandwidth_ep() {
        let (candidates, model) = calibrated_accel_and_cpu();

        // Prefill M=512: AI = 2*512^3 / (1.5 MiB) ≈ 170 FLOP/B > 125 FLOP/B ridge ->
        // genuinely compute-bound on accelerator (10 TFLOP/s vs 0.5 TFLOP/s).
        let (g_prefill, n1, n2) = make_two_matmul_graph(512, 512, 512);
        let plan_prefill = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 512 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g_prefill, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan_prefill.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(plan_prefill.heterogeneous.node_placement[&n2], EpId(0));
        assert_eq!(
            plan_prefill.partitions[0].regime,
            RooflineRegime::ComputeBound
        );

        // Decode M=1: bandwidth-bound -> CPU (160 GB/s vs 80 GB/s).
        let (g_decode, d1, d2) = make_two_matmul_graph(1, 512, 512);
        let plan_decode = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Decode { batch_size: 1 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g_decode, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan_decode.heterogeneous.node_placement[&d1], EpId(1));
        assert_eq!(plan_decode.heterogeneous.node_placement[&d2], EpId(1));
        assert_eq!(
            plan_decode.partitions[0].regime,
            RooflineRegime::MemoryBound
        );
    }

    #[test]
    fn budget_constrained_spilling_emits_explicit_fallback_rationale() {
        let (candidates, model) = calibrated_accel_and_cpu();
        // Two FP16 [512, 512] weights = 512 KiB each + 256 KiB peak activation at M=128:
        // 1 MatMul requires 768 KiB (fits in 900 KiB); 2 MatMuls require 1280 KiB -> 1 spills!
        let (g, n1, n2) = make_two_matmul_graph(128, 512, 512);
        let gov = LedgerGovernor::new(LeaseLedger::new(900 * 1024, 16 * 1024 * 1024, 0));

        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_memory_governor(&gov)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 128 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();

        let accel_count = [n1, n2]
            .iter()
            .filter(|n| plan.heterogeneous.node_placement[n] == EpId(0))
            .count();
        let cpu_count = [n1, n2]
            .iter()
            .filter(|n| plan.heterogeneous.node_placement[n] == EpId(1))
            .count();
        assert_eq!(
            accel_count, 1,
            "one MatMul fits within 900 KiB device budget"
        );
        assert_eq!(cpu_count, 1, "second MatMul must spill to fallback CPU EP");

        let spilled_part = plan
            .partitions
            .iter()
            .find(|p| matches!(p.rationale, PlacementRationale::BudgetFallback { .. }))
            .expect("spilled partition must carry BudgetFallback rationale");
        assert_eq!(spilled_part.ep, EpId(1));
        assert!(plan.summary().contains("budget fallback"));
    }

    #[test]
    fn dynamic_control_pin_exclude_exclusive_and_kv_placement_work() {
        let (candidates, model) = calibrated_accel_and_cpu();
        let (g, n1, n2) = make_two_matmul_graph(128, 256, 256);

        // Pin n2 explicitly to CPU while n1 stays on accelerator.
        let pinned_plan = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 128 })
                    .latency_vs_memory_bias(1.0)
                    .pin_region(RegionSelector::Nodes(BTreeSet::from([n2])), EpId(1)),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(pinned_plan.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(pinned_plan.heterogeneous.node_placement[&n2], EpId(1));

        // Exclude EpId(0) -> everything moves to EpId(1).
        let excluded_plan = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(PlacementControl::new().exclude_ep(EpId(0)))
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(excluded_plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(excluded_plan.heterogeneous.node_placement[&n2], EpId(1));

        // Dynamic shapes on FixedOnly EpId(0) with require_exclusive(EpId(0)) must fail closed!
        let mut g_dyn = Graph::new();
        g_dyn.set_opset_import("", 21);
        let sym = g_dyn.intern_symbol("seq_len");
        let dx = g_dyn.create_named_value(
            "x",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
        );
        g_dyn.add_input(dx);
        let dw = g_dyn.create_named_value("w", DataType::Float16, static_shape([64, 64]));
        g_dyn.set_initializer(dw, zero_weight(DataType::Float16, vec![64, 64]));
        let dy = g_dyn.create_named_value(
            "y",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
        );
        g_dyn.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(dx), Some(dw)],
            vec![dy],
        ));
        g_dyn.add_output(dy);

        let err = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(PlacementControl::new().require_exclusive(EpId(0)))
            .plan(&g_dyn, None, &OnnxLoadLimits::default())
            .expect_err("FixedOnly exclusive EP must reject dynamic shape graph");
        assert!(err.to_string().contains("FixedOnly"));

        // Without require_exclusive, dynamic shape graph cleanly falls back to CPU EpId(1).
        let dyn_plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .plan(&g_dyn, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(dyn_plan.partitions.len(), 1);
        assert_eq!(dyn_plan.partitions[0].ep, EpId(1));
    }

    #[test]
    fn shared_weight_group_credits_already_resident_weights_against_device_budget() {
        struct FakeDeviceWeight(usize);
        impl nxrt_ep_api::SharedEpWeightArtifact for FakeDeviceWeight {
            fn byte_size(&self) -> usize {
                self.0
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let (candidates, model) = calibrated_accel_and_cpu();
        // Each FP16 [64, 64] weight = 8 KiB; M=512 peak activations = 128 KiB.
        // Without sharing: 2 MatMuls = 16 KiB weights + 128 KiB act = 144 KiB > 140 KiB budget.
        // With w1 (8 KiB) already shared & resident: net = 8 KiB + 128 KiB = 136 KiB <= 140 KiB!
        let (g, n1, n2) = make_two_matmul_graph(512, 64, 64);
        let store = WeightStore::new();

        // Pre-populate w1's WeightId as already resident on EpId(0) in the SharedWeightGroup.
        let group = SharedWeightGroup::new("shared-prefill-decode");
        let guard = group.attach_session("prefill");
        let w1_vid = g.node(n1).inputs()[1].unwrap();
        let w1_ref = &g.initializers()[&w1_vid];
        let w1_id = WeightId::from_digest(store.content_digest(w1_ref).unwrap());
        let ns = candidates[0].provider.shared_weight_namespace();
        group
            .get_or_compile_ep_weight::<_, EpError>(&guard, &ns, w1_id, || {
                Ok(Arc::new(FakeDeviceWeight(64 * 64 * 2)))
            })
            .unwrap();

        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 512 })
                    .latency_vs_memory_bias(1.0)
                    .max_device_bytes(EpId(0), 140 * 1024)
                    .with_shared_weight_group(group),
            )
            .plan(&g, Some(&store), &OnnxLoadLimits::default())
            .unwrap();

        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(0));
        assert_eq!(plan.ep_summaries[0].shared_weight_bytes_saved, 64 * 64 * 2);
        assert_eq!(plan.ep_summaries[0].spilled_partition_count, 0);
    }

    #[test]
    fn qdq_region_coplaces_intact_and_isolates_via_graph_isolate_region() {
        let accel_dev = DeviceId::new(DeviceType::Custom(3), 0);
        let cpu_dev = DeviceId::cpu();

        let accel_hw = EpHardwareProfile::new("quant_accel")
            .with_memory_topology(MemoryTopology::DiscreteDevice)
            .with_preferred_quantization([QuantizationFormat::Int4Block]);
        let cpu_hw = EpHardwareProfile::new("host_cpu")
            .with_memory_topology(MemoryTopology::UnifiedHost)
            .with_preferred_quantization([QuantizationFormat::Float32]);

        let candidates = vec![
            EpCandidate::new(
                EpId(0),
                MockEp::new(
                    "accel_ep",
                    accel_dev,
                    &["DequantizeLinear", "Transpose", "MatMul"],
                ),
                accel_hw,
            ),
            EpCandidate::new(
                EpId(1),
                MockEp::new(
                    "cpu_ep",
                    cpu_dev,
                    &["DequantizeLinear", "Transpose", "MatMul", "Relu"],
                ),
                cpu_hw,
            ),
        ];

        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 64]));
        g.add_input(x);
        let qw = g.create_named_value("qw", DataType::Int4, static_shape([64, 64]));
        g.set_initializer(qw, zero_weight(DataType::Int4, vec![64, 64]));
        let sc = g.create_named_value("sc", DataType::Float16, static_shape([64, 2]));
        g.set_initializer(sc, zero_weight(DataType::Float16, vec![64, 2]));
        let dq_out = g.create_named_value("dq", DataType::Float16, static_shape([64, 64]));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(qw), Some(sc)],
            vec![dq_out],
        );
        dq.attributes
            .insert("axis".into(), nxrt_ir::Attribute::Int(1));
        dq.attributes
            .insert("block_size".into(), nxrt_ir::Attribute::Int(32));
        let dq_id = g.insert_node(dq);

        let wt_out = g.create_named_value("wt", DataType::Float16, static_shape([64, 64]));
        let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(dq_out)], vec![wt_out]);
        tr.attributes
            .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![1, 0]));
        let tr_id = g.insert_node(tr);

        let mm_out = g.create_named_value("mm", DataType::Float16, static_shape([1, 32, 64]));
        let mm_id = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(wt_out)],
            vec![mm_out],
        ));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 64]));
        let relu_id = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(mm_out)], vec![y]));
        g.add_output(y);

        let plan = PlacementPlanner::new(candidates)
            .with_control(
                PlacementControl::new().phase(ExecutionPhase::Prefill { token_count: 32 }),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();

        // Entire DequantizeLinear -> Transpose -> MatMul chain stays co-located on EpId(0);
        // Relu (unsupported on accel) falls back to EpId(1).
        assert_eq!(plan.heterogeneous.node_placement[&dq_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&tr_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&mm_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&relu_id], EpId(1));
        assert_eq!(plan.partitions.len(), 2);

        // Extract both partitions cleanly via Graph::isolate_region!
        let p0 = plan.isolate_partition(&g, 0).unwrap();
        let p1 = plan.isolate_partition(&g, 1).unwrap();
        assert_eq!(p0.num_nodes(), 3);
        assert_eq!(p1.num_nodes(), 1);
    }

    #[test]
    fn stale_value_region_selector_fails_closed_without_panicking() {
        let (candidates, model) = calibrated_accel_and_cpu();
        let (g, _, _) = make_two_matmul_graph(16, 64, 64);
        let err = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .pin_region(RegionSelector::ValueRegion(ValueId(9999)), EpId(0)),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .expect_err("stale ValueId selector must fail closed instead of panicking");
        assert!(err.to_string().contains("value#9999"), "{err}");
    }

    #[test]
    fn same_device_candidates_preserve_independent_calibration_profiles() {
        // Two providers on cpu:0 with distinct calibrated rates must NOT
        // overwrite each other in PlacementPlanner.
        let mut fast_dp = DeviceProfile::new("fast_cpu");
        fast_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 200.0e9)]);
        fast_dp.compute_throughput.set(DataType::Float16, 4.0e12);
        fast_dp.launch_overhead = Some(Duration::from_micros(1));

        let mut slow_dp = DeviceProfile::new("slow_cpu");
        slow_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 20.0e9)]);
        slow_dp.compute_throughput.set(DataType::Float16, 0.1e12);
        slow_dp.launch_overhead = Some(Duration::from_micros(10));

        // Put slow first in priority order, fast second; fast must win on cost!
        let candidates = vec![
            EpCandidate::new(
                EpId(0),
                MockEp::new("slow_cpu", DeviceId::cpu(), &["MatMul"]),
                EpHardwareProfile::from_device_profile(slow_dp),
            ),
            EpCandidate::new(
                EpId(1),
                MockEp::new("fast_cpu", DeviceId::cpu(), &["MatMul"]),
                EpHardwareProfile::from_device_profile(fast_dp),
            ),
        ];
        let (g, n1, n2) = make_two_matmul_graph(64, 128, 128);
        let plan = PlacementPlanner::new(candidates)
            .with_control(PlacementControl::new().latency_vs_memory_bias(1.0))
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
    }

    #[test]
    fn spill_admission_reuses_shared_initializer_already_on_destination() {
        // Two MatMuls sharing the EXACT same 64 KiB weight initializer `w`:
        // n1 is pinned to EpId(1) (which has a 100 KiB budget: holds `w` 64 KiB + 16 KiB act = 80 KiB).
        // n2 initially prefers EpId(0) (which only has a 32 KiB budget -> must spill to EpId(1)).
        // Naive admission would add 80 KiB + 80 KiB = 160 KiB > 100 KiB and reject!
        // Exact trial-move accounting sees `w` is ALREADY on EpId(1) and activation peak stays 16 KiB
        // (total 80 KiB <= 100 KiB), so spilling succeeds!
        let (candidates, model) = calibrated_accel_and_cpu();
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 128]));
        g.add_input(x);
        let w = g.create_named_value("shared_w", DataType::Float16, static_shape([128, 128]));
        g.set_initializer(w, zero_weight(DataType::Float16, vec![128, 128])); // 32 KiB
        let h = g.create_named_value("h", DataType::Float16, static_shape([1, 32, 128]));
        let n1 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![h],
        ));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 128]));
        let n2 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(h), Some(w)],
            vec![y],
        ));
        g.add_output(y);

        // w = 32 KiB, each MatMul act = 16 KiB -> total on EpId(1) with BOTH nodes = 48 KiB.
        // Give EpId(1) 52 KiB budget (< 2 * 48 KiB) and EpId(0) 16 KiB budget (cannot hold w).
        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 32 })
                    .latency_vs_memory_bias(1.0)
                    .pin_region(RegionSelector::Nodes(BTreeSet::from([n1])), EpId(1))
                    .max_device_bytes(EpId(0), 16 * 1024)
                    .max_device_bytes(EpId(1), 52 * 1024),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
    }
}
