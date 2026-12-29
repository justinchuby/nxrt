//! Heterogeneous multi-provider graph partitioning and execution (#65).
//!
//! Sessions have historically bound one [`ExecutionProvider`] to the whole
//! executor, so a graph containing a single node the selected provider cannot
//! run is rejected outright (issue #65). This
//! module lifts that restriction for the *planning* layer: given an ordered set
//! of providers (front = highest priority), it
//!
//! 1. **offers** deterministic, convex regions for the nodes that each provider
//!    can execute, using a compatibility adapter for leaf-only providers,
//! 2. **selects** the offers whole in provider priority order, without
//!    re-probing covered nodes or regrouping selected offers, and
//! 3. **plans the cross-provider transfers** that must be
//!    inserted at partition boundaries, deduplicated so a value that fans out to
//!    several consumers on the same destination provider is transferred once.
//!
//! ## Correctness invariant
//!
//! Partitioning, placement, and transfer insertion are an execution-planning
//! optimization, **not** an output change: a graph executed heterogeneously
//! (some nodes on provider A, some on provider B) must produce output
//! byte-identical to the same graph executed entirely on one reference
//! provider. [`execute`] realizes the plan by extracting each partition as a
//! standalone subgraph and running it on its assigned provider through the
//! existing [`Executor`]. Cross-provider values retain one authoritative
//! provider-owned allocation and gain governed destination realizations only
//! for transfer edges in the immutable plan. Uploads and Host copies use
//! `copy_async` + `wait_fence`; D2H uses the source provider's synchronous
//! `copy_to_host_uninit` directly into a CPU-owned `DeviceBuffer`, never an ad-hoc host
//! vector.
//!
//! ## Deferred scope
//!
//! Mixed plans require tensor-only DAGs with fixed boundary shapes.
//! Compiled Host plans may have private dynamic intermediates. One exact
//! Host region can also own the graph's entire control-flow tree.
//! Persistent Host bindings require an exclusive reader or terminal writer.
//! Split control flow, sequences, aliases spanning regions, dynamic boundary
//! shapes and multi-GPU peer copies fail closed before execution.

use nxrt_cost_model::{Cost, PlacementCostModel};
use nxrt_loader::OnnxLoadLimits;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use nxrt_ep_api::abi::{
    CLOSED_SOURCE_REGION_REQUIRED, FixedRecording, NativeLeafNodePolicy, NativeLeafRegionOffers,
    OrtGraphView, PluginDeviceAllocation, PluginDevicePorts, PluginOutputDisposition,
    StrictDeviceProbe, uses_runtime_leaf_compatibility,
};
use nxrt_ep_api::executor_artifacts::ExecutorKernelScope;
use nxrt_ep_api::source_region::SourceBoundary;
use nxrt_ep_api::{
    DeviceBuffer, DeviceId, DeviceType, EpError, EpId, ExecutionProvider, KernelStructure,
    SourceRegionClaim,
};
pub use nxrt_executor::ProviderPlacement;
use nxrt_executor::selected::shares_host_boundary;
#[cfg(test)]
use nxrt_executor::{contains_model_function_calls, expand_model_function_nodes};
use nxrt_executor::{
    placement_source,
    selected::{
        OutputPositions, RegionBuffer, RegionFeed, RegionInputs, RegionOutputs, SuppliedHostInputs,
        TensorInputPlan,
    },
};
use nxrt_ir::{
    DataType, Graph, GraphViewCache, Node, NodeId, TensorLayout, ValueId, WeightRef,
    as_static_shape,
};
use nxrt_loader::WeightStore;

use crate::error::{Result, SessionError};
use crate::executor::{Executor, executor_owns_node};
use crate::placement::{EpCandidate, LoweredCoverCost, PlacementControl, PlacementPlanner};
use crate::plugin_provider::{DeviceRegionPorts, StrictDeviceAdmission, StrictDeviceRegionOffer};
use crate::session_plan::{NativeRegions, RecordingOwner, SessionPlan};
use crate::tensor::{DeviceIoBinding, Tensor};
use nxrt_executor::selected::RegionExecution;

mod residents;
use residents::{BoundaryLayout, BoundaryLayouts, RegionSlot, RegionSlots, RegionValues};
mod transfers;
use transfers::{Materialization, RegionTransfers, TransferBatch, TransferRecovery, TransferRoute};
mod fixed_append;
pub use fixed_append::FixedAppendLane;
mod host_bindings;
use host_bindings::{BoundaryPorts, HostBindings};

/// Exhaustive source classification for a value with no producing node.
///
/// An absent optional operand is not a value at all: it is a `None` node-input
/// slot and therefore cannot reach this classification.
enum ProducerlessSource<'input, 'weight> {
    ExternalInput(RegionFeed<'input>),
    Initializer(&'weight WeightRef),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PartitionExecution {
    Extracted,
    CompiledHost(SelectedSourceOffer),
    CompiledDevice(SelectedSourceOffer, DeviceRegionInputs),
}

/// Compile returns kernels in offer order, independently of the order
/// in which partitions are scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceKernelSlot(usize);

/// Discovery needs the full admission until the winning provider is
/// rebound. The executable keeps just the ordered invocation ports.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DeviceRegionInputs {
    Admitted(Arc<StrictDeviceAdmission>),
    Bound(DeviceKernelSlot, Arc<[ValueId]>),
}

impl DeviceRegionInputs {
    fn values(&self) -> &[ValueId] {
        match self {
            Self::Admitted(admission) => &admission.ports.runtime_inputs,
            Self::Bound(_, inputs) => inputs,
        }
    }
}

#[derive(Clone, Debug)]
struct SelectedSourceOffer {
    ep: EpId,
    provider: Weak<dyn ExecutionProvider>,
    source: Option<Weak<Graph>>,
    device: DeviceId,
    claim: Arc<SourceRegionClaim>,
}

impl SelectedSourceOffer {
    fn required_host_work(&self, source: &Graph) -> Result<Option<Arc<[KernelStructure]>>> {
        let provider = self.provider.upgrade().ok_or_else(|| {
            SessionError::Internal(format!(
                "the Host compiler for EpId({}) was dropped after discovery; query a new offer snapshot",
                self.ep.0,
            ))
        })?;
        let slot = ProviderPlacement {
            ep: self.ep,
            provider,
        };
        Ok(require_host_region_compiler(&slot)?.required_host_work(source, &self.claim)?)
    }
}

impl PartialEq for SelectedSourceOffer {
    fn eq(&self, other: &Self) -> bool {
        let same_source = match (&self.source, &other.source) {
            (None, None) => true,
            (Some(source), Some(other)) => source.ptr_eq(other),
            _ => false,
        };
        self.ep == other.ep
            && self.provider.ptr_eq(&other.provider)
            && same_source
            && self.device == other.device
            && self.claim == other.claim
    }
}

impl Eq for SelectedSourceOffer {}

/// A selected region executed as one unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    execution: PartitionExecution,
    /// Provider assigned to every node in this partition.
    pub ep: EpId,
    /// Device the assigned provider executes on (used for transfer planning).
    pub device: DeviceId,
    /// Member nodes, deterministically ordered (ascending [`NodeId`]).
    pub nodes: Vec<NodeId>,
    /// Boundary values entering the partition from outside it (graph inputs,
    /// initializers, or values produced by earlier partitions).
    pub inputs: Vec<ValueId>,
    /// Boundary values leaving the partition (graph outputs or values consumed
    /// by later partitions).
    pub outputs: Vec<ValueId>,
}

impl Partition {
    pub(super) fn is_compiled_host(&self) -> bool {
        matches!(self.execution, PartitionExecution::CompiledHost(_))
    }

    pub(super) fn is_extracted(&self) -> bool {
        matches!(self.execution, PartitionExecution::Extracted)
    }

    pub(crate) fn is_compiled_device(&self) -> bool {
        matches!(self.execution, PartitionExecution::CompiledDevice(..))
    }

    fn build_error(&self, graph: &Graph, provider: &str, error: SessionError) -> SessionError {
        // Private conversion can change every node ID and opset. Report the
        // source region separately instead of guessing a one-to-one mapping.
        let region = || {
            let sample = self
                .nodes
                .iter()
                .take(4)
                .map(|&id| {
                    let node = graph.node(id);
                    let domain = if node.domain().is_empty() {
                        "ai.onnx"
                    } else {
                        node.domain()
                    };
                    let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
                    format!("#{} {domain}::{}@{opset}", id.0, node.op_type)
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("source region ({} nodes, {sample})", self.nodes.len())
        };
        match error {
            SessionError::Ep(source) => SessionError::RegionBuild {
                provider: provider.to_owned(),
                region: region(),
                source,
            },
            SessionError::HeterogeneousExecutionUnsupported { placement_summary } => {
                SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!("{}: {placement_summary}", region()),
                }
            }
            other => other,
        }
    }

    pub(crate) fn selected_source_offer(
        &self,
        graph: &Graph,
        provider: &Arc<dyn ExecutionProvider>,
    ) -> Result<Option<&SourceRegionClaim>> {
        let (kind, offer) = match &self.execution {
            PartitionExecution::Extracted => {
                if self.device != provider.device_id() {
                    return Err(SessionError::Internal(format!(
                        "extracted region on EpId({}) no longer uses its selected device. Replan with the current provider",
                        self.ep.0,
                    )));
                }
                return Ok(None);
            }
            PartitionExecution::CompiledHost(offer) => ("Host", offer),
            PartitionExecution::CompiledDevice(offer, _) => ("Device", offer),
        };
        if offer
            .source
            .as_ref()
            .is_some_and(|source| !std::ptr::eq(source.as_ptr(), graph))
        {
            return Err(SessionError::Internal(format!(
                "selected {kind} region on EpId({}) no longer uses its discovery source; query new offers before changing the graph",
                offer.ep.0,
            )));
        }
        if self.ep != offer.ep
            || self.device != offer.device
            || (!self.is_compiled_device() && self.device != provider.device_id())
            || !offer.provider.ptr_eq(&Arc::downgrade(provider))
        {
            return Err(SessionError::Internal(format!(
                "selected {kind} region on EpId({}) no longer uses its offering provider or device; rebuild the placement cover for '{}'",
                offer.ep.0,
                provider.name(),
            )));
        }
        let mut members = offer.claim.node_ids.clone();
        members.sort_unstable_by_key(|node| node.0);
        if self.nodes != members
            || self.inputs != offer.claim.input_values
            || self.outputs != offer.claim.output_values
        {
            return Err(SessionError::Internal(format!(
                "selected {kind} region on EpId({}) no longer matches its offered members or ordered ports; rebuild the placement cover",
                offer.ep.0,
            )));
        }
        Ok(Some(&offer.claim))
    }
}

/// A single cross-provider materialization the executor must perform before the
/// destination partition runs. Deduplicated by `(value, to_ep)`: a value that
/// fans out to several partitions on the same destination provider is one
/// transfer. Sharing a device ID alone does not permit borrowing the producer's
/// allocation across providers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    /// The boundary value being moved.
    pub value: ValueId,
    /// Provider that owns the authoritative source allocation.
    pub from_ep: EpId,
    /// Provider that owns the destination realization.
    pub to_ep: EpId,
    /// Device the value is currently authoritative on (host for graph
    /// inputs/initializers).
    pub from: DeviceId,
    /// Device the value must be resident on for the consuming partition.
    pub to: DeviceId,
}

impl Transfer {
    pub(super) fn crossing(
        value: ValueId,
        (from_ep, from): (EpId, DeviceId),
        (to_ep, to): (EpId, DeviceId),
    ) -> Option<Self> {
        (from_ep != to_ep).then_some(Self {
            value,
            from_ep,
            to_ep,
            from,
            to,
        })
    }

    pub(super) fn realization(&self) -> (ValueId, EpId) {
        (self.value, self.to_ep)
    }
}

/// The immutable heterogeneous execution plan.
#[derive(Clone, Debug)]
pub struct HeterogeneousPlan {
    /// Partitions in a valid topological execution order.
    pub partitions: Vec<Partition>,
    /// Minimal, deduplicated cross-provider transfers at partition boundaries.
    pub transfers: Vec<Transfer>,
    /// Per-node provider assignment (stable across runs).
    pub node_placement: HashMap<NodeId, EpId>,
    /// Planned graph snapshot when function fallback expanded model-local ops
    /// or selected compiled offers bind this exact source.
    /// Otherwise the planner borrows the caller's source. A built region
    /// program always owns its graph, including when this field is empty.
    pub legalized_graph: Option<Arc<Graph>>,
    // The absolute source model path seen during Host capability discovery.
    host_model_path: Option<PathBuf>,
    host_offer_weights: Option<Weak<WeightStore>>,
    // The exact Host allocation owner for a selected pinned Device cover,
    // including covers with no executing Host regions.
    pinned_device_host_owner: Option<EpId>,
    // Keep pricing and compilation on the same rewrite policy.
    pub(crate) host_preparation: Option<crate::PreparationOptions>,
    shared_host_boundaries: Box<[(EpId, EpId)]>,
    host_compiler_forks: Vec<HostCompilerFork>,
}

#[derive(Clone)]
pub(super) struct HostCompilerFork {
    pub(super) ep: EpId,
    pub(super) registration: Weak<dyn ExecutionProvider>,
    pub(super) compiler: Arc<dyn ExecutionProvider>,
}

impl std::fmt::Debug for HostCompilerFork {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostCompilerFork")
            .field("ep", &self.ep)
            .field("compiler", &self.compiler.name())
            .finish_non_exhaustive()
    }
}

impl HeterogeneousPlan {
    pub(super) fn bind_host_compiler_forks(&mut self, mut forks: Vec<HostCompilerFork>) {
        forks.retain(|fork| {
            self.partitions
                .iter()
                .any(|partition| partition.ep == fork.ep && partition.is_compiled_host())
        });
        self.host_compiler_forks = forks;
    }

    pub(super) fn host_execution_provider<'a>(
        &'a self,
        ep: EpId,
        registration: &'a Arc<dyn ExecutionProvider>,
    ) -> Result<&'a Arc<dyn ExecutionProvider>> {
        let Some(fork) = self.host_compiler_forks.iter().find(|fork| fork.ep == ep) else {
            return Ok(registration);
        };
        if !fork.registration.ptr_eq(&Arc::downgrade(registration)) {
            return Err(SessionError::Internal(format!(
                "selected Host compiler fork on EpId({}) lost its original registration; rebuild the cover with the configured providers",
                ep.0
            )));
        }
        Ok(&fork.compiler)
    }

    pub(crate) fn is_compiled_host_cover(&self) -> bool {
        !self.partitions.is_empty()
            && self
                .partitions
                .iter()
                .all(|region| matches!(region.execution, PartitionExecution::CompiledHost(_)))
    }

    pub(crate) fn has_compiled_device_regions(&self) -> bool {
        self.partitions.iter().any(Partition::is_compiled_device)
    }

    pub(crate) fn visit_public_device_copies(
        &self,
        source: &Graph,
        mut visit: impl FnMut(ValueId, EpId, DeviceId, DeviceId),
    ) {
        if !self.has_compiled_device_regions() {
            return;
        }
        let host = DeviceId::cpu();
        let mirrors = public_output_host_mirrors(source, self.transfers.iter().copied());
        let mut uploads = HashSet::new();
        let mut readbacks = HashSet::new();
        for part in self
            .partitions
            .iter()
            .filter(|part| part.is_compiled_device())
        {
            for &value in &part.inputs {
                if source.value(value).is_graph_input() && uploads.insert((value, part.ep)) {
                    visit(value, part.ep, host, part.device);
                }
            }
            for &value in &part.outputs {
                if source.value(value).is_graph_output()
                    && !mirrors.contains_key(&(value, part.ep))
                    && readbacks.insert((value, part.ep))
                {
                    visit(value, part.ep, part.device, host);
                }
            }
        }
    }

    pub(crate) fn collect_mixed_host_work(
        &mut self,
        source: &Graph,
        cache: &mut MixedHostWorkCache,
    ) -> Result<()> {
        for region in &mut self.partitions {
            let PartitionExecution::CompiledHost(offer) = &mut region.execution else {
                continue;
            };
            if offer.claim.lowered_work.is_some() {
                continue;
            }
            // Exact assignments can query the same offer again. Cache its
            // ordered source boundary, not the identity of the new allocation.
            let key = MixedHostWorkKey {
                ep: offer.ep,
                nodes: offer.claim.node_ids.clone(),
                inputs: offer.claim.input_values.clone(),
                outputs: offer.claim.output_values.clone(),
            };
            let work = match cache.entries.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(offer.required_host_work(source)?)
                }
            };
            if let Some(work) = work {
                Arc::make_mut(&mut offer.claim).lowered_work = Some(Arc::clone(work));
            }
        }
        Ok(())
    }

    fn retain_host_discovery_context(
        &mut self,
        weights: &Arc<WeightStore>,
        preparation: Option<crate::PreparationOptions>,
    ) -> Result<()> {
        let source = self.legalized_graph.as_ref().ok_or_else(|| {
            SessionError::Internal(
                "compiled Host cover has no discovery source; requery the offers before planning"
                    .into(),
            )
        })?;
        for region in &mut self.partitions {
            if let PartitionExecution::CompiledHost(offer) = &mut region.execution {
                offer.source = Some(Arc::downgrade(source));
            }
        }
        self.host_offer_weights = Some(Arc::downgrade(weights));
        self.host_preparation = preparation;
        Ok(())
    }
}

/// Scoped to one mixed comparison and its immutable source and providers.
#[derive(Default)]
pub(crate) struct MixedHostWorkCache {
    entries: HashMap<MixedHostWorkKey, Option<Arc<[KernelStructure]>>>,
}

#[derive(PartialEq, Eq, Hash)]
struct MixedHostWorkKey {
    ep: EpId,
    nodes: Vec<NodeId>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
}

fn host_provider(providers: &[ProviderPlacement], ep: EpId) -> Option<&Arc<dyn ExecutionProvider>> {
    providers
        .iter()
        .find(|slot| slot.ep == ep)
        .map(|slot| &slot.provider)
}

fn provider_partitions(
    graph: &Graph,
    cache: &GraphViewCache,
    slot: &ProviderPlacement,
    owner: &impl Fn(NodeId) -> Option<EpId>,
) -> Vec<Partition> {
    let view = nxrt_ir::GraphView::new(graph, cache);
    OrtGraphView::new(&view)
        .partition_selected_nodes(|node| owner(view.node(node).id()) == Some(slot.ep))
        .into_iter()
        .map(|claim| partition_from_offer(slot, claim.into()))
        .collect()
}

fn partition_from_offer(slot: &ProviderPlacement, claim: SourceRegionClaim) -> Partition {
    let mut nodes = claim.node_ids;
    nodes.sort_unstable_by_key(|n| n.0);
    Partition {
        execution: PartitionExecution::Extracted,
        ep: slot.ep,
        device: slot.provider.device_id(),
        nodes,
        inputs: claim.input_values,
        outputs: claim.output_values,
    }
}

fn compiled_host_partition(
    slot: &ProviderPlacement,
    claim: impl Into<Arc<SourceRegionClaim>>,
    source: Option<&Arc<Graph>>,
) -> Partition {
    compiled_partition(
        slot,
        claim,
        source,
        slot.provider.device_id(),
        PartitionExecution::CompiledHost,
    )
}

fn compiled_partition(
    slot: &ProviderPlacement,
    claim: impl Into<Arc<SourceRegionClaim>>,
    source: Option<&Arc<Graph>>,
    device: DeviceId,
    execution: impl FnOnce(SelectedSourceOffer) -> PartitionExecution,
) -> Partition {
    let claim = claim.into();
    let mut partition = partition_from_offer(slot, claim.as_ref().clone());
    partition.device = device;
    partition.execution = execution(SelectedSourceOffer {
        ep: slot.ep,
        provider: Arc::downgrade(&slot.provider),
        source: source.map(Arc::downgrade),
        device,
        claim,
    });
    partition
}

/// Kahn topological sort of the partition DAG, deterministic by
/// `(min member topo-rank, ep, first node)`.
fn order_partitions(
    graph: &Graph,
    partitions: Vec<Partition>,
    value_to_partition: &HashMap<ValueId, usize>,
) -> Result<Vec<Partition>> {
    let topo = graph.topological_order()?;
    let mut rank = HashMap::new();
    for (index, node) in topo.iter().enumerate() {
        rank.insert(*node, index);
    }
    let min_rank = |p: &Partition| {
        p.nodes
            .iter()
            .filter_map(|n| rank.get(n))
            .min()
            .copied()
            .unwrap_or(0)
    };

    let n = partitions.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    for (j, part) in partitions.iter().enumerate() {
        for input in &part.inputs {
            if let Some(&i) = value_to_partition.get(input)
                && i != j
                && edge_set.insert((i, j))
            {
                succ[i].push(j);
                indeg[j] += 1;
            }
        }
    }

    // Deterministic ready-set keyed by (min_rank, ep, first node id) → index.
    let sort_key = |part: &Partition| {
        (
            min_rank(part),
            part.ep.0,
            part.nodes.first().map(|n| n.0).unwrap_or(u32::MAX),
        )
    };
    let mut ready: BTreeMap<(usize, u32, u32), usize> = BTreeMap::new();
    for i in 0..n {
        if indeg[i] == 0 {
            ready.insert(sort_key(&partitions[i]), i);
        }
    }
    let mut ordered = Vec::with_capacity(n);
    while let Some((&key, &i)) = ready.iter().next() {
        ready.remove(&key);
        ordered.push(i);
        for &j in &succ[i] {
            indeg[j] -= 1;
            if indeg[j] == 0 {
                ready.insert(sort_key(&partitions[j]), j);
            }
        }
    }
    if ordered.len() != n {
        return Err(SessionError::Internal(
            "heterogeneous partition graph is cyclic (non-convex partitioning)".into(),
        ));
    }

    // Reindex partitions into topological order.
    let mut out: Vec<Option<Partition>> = partitions.into_iter().map(Some).collect();
    Ok(ordered
        .into_iter()
        .map(|i| out[i].take().unwrap())
        .collect())
}

/// Compute the minimal cross-provider transfers at partition boundaries.
fn plan_transfers(
    partitions: &[Partition],
    value_to_partition: &HashMap<ValueId, usize>,
) -> Result<Vec<Transfer>> {
    // Dedup by (value, destination EP); a value fanning out to several
    // partitions on the same provider is materialized once.
    let mut seen = HashSet::new();
    let mut transfers = Vec::new();
    for part in partitions {
        for &input in &part.inputs {
            let Some(&producer_index) = value_to_partition.get(&input) else {
                // Graph inputs and initializers are staged by the assigned
                // partition executor; transfer edges represent EP crossings
                // only.
                continue;
            };
            let producer = &partitions[producer_index];
            if let Some(transfer) = Transfer::crossing(
                input,
                (producer.ep, producer.device),
                (part.ep, part.device),
            ) && seen.insert(transfer.realization())
            {
                // An opaque cut can exchange bytes only with a compiled
                // Host port. Matching hardware labels never make a plugin
                // allocation a CPU pointer or authorize peer copies.
                if (producer.is_compiled_device()
                    && !matches!(part.execution, PartitionExecution::CompiledHost(_)))
                    || (part.is_compiled_device()
                        && !matches!(producer.execution, PartitionExecution::CompiledHost(_)))
                {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "opaque boundary value #{} between EpId({}) and EpId({}) needs a compiled Host endpoint. Use one Device provider or insert a Host region",
                            input.0, producer.ep.0, part.ep.0,
                        ),
                    });
                }
                transfers.push(transfer);
            }
        }
    }
    transfers.sort_by_key(|t| (t.value.0, t.to_ep.0));
    Ok(transfers)
}

pub(crate) fn validate_execution_subset(graph: &Graph) -> Result<()> {
    validate_mixed_tensor_graph(graph)?;
    validate_static_values(graph, graph.values().keys())
}

/// Detect a dynamic edge that cannot be represented by independent Host
/// offers. A dead dynamic result is not a cut and does not qualify.
pub(crate) fn has_private_dynamic_host_edge(graph: &Graph) -> bool {
    validate_host_region_ports(graph, graph.inputs().iter().chain(graph.outputs()).copied()).is_ok()
        && graph.nodes().values().any(|node| {
            node.output_values().any(|id| {
                !graph.uses(id).is_empty()
                    && graph
                        .value(id)
                        .tensor_shape()
                        .is_none_or(|shape| !nxrt_ir::is_fully_static(shape))
            })
        })
}

pub(crate) enum DeviceSourceGeometry {
    Fixed,
    PrivateShapes,
    ExplicitExtents,
}

impl DeviceSourceGeometry {
    pub(crate) fn permits_cuts(&self, governed: bool) -> bool {
        match self {
            Self::Fixed => true,
            Self::PrivateShapes => governed,
            Self::ExplicitExtents => false,
        }
    }

    fn needs_cut_proof(&self) -> bool {
        matches!(self, Self::PrivateShapes)
    }
}

pub(crate) fn validate_device_source(
    graph: &Graph,
    plugin: &crate::PluginExecutionProvider,
) -> Result<DeviceSourceGeometry> {
    validate_mixed_tensor_graph(graph)?;
    validate_device_geometry(graph, plugin)
}

fn validate_device_geometry(
    graph: &Graph,
    plugin: &crate::PluginExecutionProvider,
) -> Result<DeviceSourceGeometry> {
    if plugin.spec().contract().uses_symbolic_geometry() {
        // Explicit extents are currently certified only for whole programs.
        return Ok(DeviceSourceGeometry::ExplicitExtents);
    }
    // Mixed cuts bind only the source inputs they read. Unused declarations
    // remain in the session signature; a strict whole-program probe still
    // checks every declared port. Outputs also cover forwarded inputs.
    validate_static_values(
        graph,
        source_ports_requiring_fixed_geometry(graph).chain(graph.initializers().keys().copied()),
    )?;
    let mut geometry = DeviceSourceGeometry::Fixed;
    for (id, value) in graph.values().iter() {
        let shape = value.tensor_shape();
        if shape.is_none() && value.tensor_dtype().is_none() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Device value #{} ({}) must be a tensor; declare its tensor type or use a compatible Host provider",
                    id.0,
                    value.name.as_deref().unwrap_or("<unnamed>"),
                ),
            });
        }
        if shape.is_none_or(|shape| !nxrt_ir::is_fully_static(shape)) {
            geometry = DeviceSourceGeometry::PrivateShapes;
        }
    }
    Ok(geometry)
}

fn validate_mixed_tensor_graph(graph: &Graph) -> Result<()> {
    validate_top_level_tensor_graph(graph)?;
    validate_immutable_initializer_inputs(graph)
}

fn validate_immutable_initializer_inputs(graph: &Graph) -> Result<()> {
    if graph.overridable_initializer_inputs().next().is_some() {
        return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: "mixed placement does not support overridable initializer inputs; \
                select a single provider that supports mutable parameter defaults, or export \
                immutable initializers"
                .into(),
        });
    }
    Ok(())
}

fn validate_static_values(graph: &Graph, ids: impl IntoIterator<Item = ValueId>) -> Result<()> {
    for value_id in ids {
        static_region_value_shape(graph, value_id)?;
    }
    Ok(())
}

fn source_ports_requiring_fixed_geometry(graph: &Graph) -> impl Iterator<Item = ValueId> + '_ {
    let captured: HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let region_symbols = std::cell::OnceCell::new();
    graph
        .inputs()
        .iter()
        .copied()
        .filter(move |&id| {
            let value = graph.value(id);
            // An input can constrain a region's shape without being read.
            // Discover shared symbols only for otherwise unused dynamic ports.
            !graph.consumers(id).is_empty()
                || captured.contains(&id)
                || value.tensor_dtype().is_none()
                || value.tensor_shape().is_some_and(|shape| {
                    nxrt_ir::is_fully_static(shape)
                        || shape.iter().any(|dim| match dim {
                            nxrt_ir::Dim::Static(_) => false,
                            nxrt_ir::Dim::Symbolic(symbol) => region_symbols
                                .get_or_init(|| {
                                    graph
                                        .nodes()
                                        .keys()
                                        .flat_map(|node| output_symbols(graph, node))
                                        .collect::<HashSet<_>>()
                                })
                                .contains(symbol),
                        })
                })
        })
        .chain(graph.outputs().iter().copied())
}

/// Extend pins only where a symbolic edge rules out a fixed-port cut.
pub(crate) fn propagate_fixed_cut_pins(
    graph: &Graph,
    mut assignment: HashMap<NodeId, EpId>,
) -> Result<HashMap<NodeId, EpId>> {
    let mut pending: Vec<_> = assignment.keys().copied().collect();
    pending.sort_unstable_by_key(|node| std::cmp::Reverse(node.0));
    let mut visited = HashSet::new();
    while let Some(node) = pending.pop() {
        let ep = assignment[&node];
        let node = graph.node(node);
        for id in node
            .inputs()
            .iter()
            .flatten()
            .copied()
            .chain(node.output_values())
        {
            let value = graph.value(id);
            let Some(producer) = value.producer() else {
                continue;
            };
            if value
                .tensor_shape()
                .is_some_and(|shape| nxrt_ir::is_fully_static(shape))
                || !visited.insert(id)
            {
                continue;
            }
            for member in std::iter::once(producer).chain(graph.consumers(id)) {
                match assignment.entry(member) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(ep);
                        pending.push(member);
                    }
                    std::collections::hash_map::Entry::Occupied(entry) if *entry.get() != ep => {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "pins would split non-fixed source value #{} ({}) between node #{} on EpId({}) and node #{} on EpId({}); specialize its shape or keep its producer and consumers on one provider",
                                id.0,
                                value.name.as_deref().unwrap_or("<unnamed>"),
                                node.id().0,
                                ep.0,
                                member.0,
                                entry.get().0,
                            ),
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(assignment)
}

fn static_region_value_shape(graph: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let value = graph.value(id);
    value
        .tensor_shape()
        .and_then(|shape| as_static_shape(shape))
        .ok_or_else(|| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "value {} ({}) has unknown rank or symbolic shape {:?}; mixed execution requires \
                 fixed shapes for caller-owned buffers. Specialize this value or keep it private \
                 to a compiled region",
                id.0,
                value.name.as_deref().unwrap_or("<unnamed>"),
                value.shape()
            ),
        })
}

fn validate_host_region_ports(graph: &Graph, ids: impl IntoIterator<Item = ValueId>) -> Result<()> {
    for id in ids {
        let value = graph.value(id);
        let shape = static_region_value_shape(graph, id)?;
        if BoundaryLayout::storage(value.dtype(), &shape).is_none() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host region boundary value {} ({}) has unaddressable {:?} storage at shape \
                     {shape:?}; reduce its fixed dimensions or keep the value private to a compiled region",
                    id.0,
                    value.name.as_deref().unwrap_or("<unnamed>"),
                    value.dtype(),
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_top_level_tensor_graph(graph: &Graph) -> Result<()> {
    validate_tensor_program_boundary(graph, TensorProgram::Region)
}

#[derive(PartialEq, Eq)]
enum TensorProgram {
    Region,
    WholeHost,
    RestoredDevice,
}

fn validate_tensor_program_boundary(graph: &Graph, program: TensorProgram) -> Result<()> {
    let owns_bodies = program == TensorProgram::WholeHost;
    if !owns_bodies && !graph.subgraphs().is_empty() {
        return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "the graph contains {} control-flow subgraph body/bodies; the first execution \
                 slice supports only tensor-only acyclic graphs without If/Loop/Scan. Keep \
                 the graph on a single provider until child heterogeneous executors are implemented",
                graph.subgraphs().len()
            ),
        });
    }
    for (node_id, node) in graph.nodes().iter() {
        let domain = if node.domain().is_empty() {
            "ai.onnx"
        } else {
            node.domain()
        };
        let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
        if !owns_bodies && crate::executor::is_control_flow_op(&node.op_type, node.domain()) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) is control flow; the first execution slice \
                     does not build heterogeneous child executors",
                    node_id.0, node.op_type
                ),
            });
        }
        if crate::executor::is_container_op(&node.op_type, node.domain()) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) uses a structural container operator; the first \
                     execution slice supports tensor values only",
                    node_id.0, node.op_type
                ),
            });
        }
        if program != TensorProgram::RestoredDevice
            && nxrt_loader::is_ep_context_op(&node.op_type, node.domain())
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) is a compiled EPContext; the first execution \
                     slice cannot repartition an already-compiled provider context",
                    node_id.0, node.op_type
                ),
            });
        }
    }
    Ok(())
}

/// Plan a heterogeneous execution of `graph` over `providers` (priority order).
pub fn plan(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    let (graph, legalized) = placement_source(graph, providers, limits, executor_owns_node)?;
    validate_execution_subset(&graph)?;
    let (selection, cache) = standalone_regions(&graph, providers)?;
    let regions = selection.into_cover(&graph, &cache);
    plan_placement_regions(graph, legalized, regions, providers)
}

/// Discover and select whole Host offers with fixed ports in provider priority order.
/// Within each provider, prefer the first eligible offer in discovery order.
/// This API uses the supplied source snapshot without expanding model functions.
/// Keep the same weight store for execution. Compiled offers may depend on
/// external initializers inspected during discovery.
pub fn plan_with_host_region_discovery(
    graph: &Graph,
    providers: &[ProviderPlacement],
    weights: &Arc<WeightStore>,
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    let regions = discover_host_region_cover(
        graph,
        providers,
        weights,
        limits,
        None,
        HostOfferMode::All,
        None,
    )?
    .ok_or_else(|| {
        SessionError::Internal(
            "explicit Host discovery requires offers from the configured providers".into(),
        )
    })?;
    bind_discovered_host_cover(
        &Arc::new(graph.clone()),
        regions,
        providers,
        weights,
        None,
        None,
    )
}

pub(crate) enum AutomaticHostCover {
    // Any number of regions, including one complete closed source claim.
    Regions(HeterogeneousPlan),
    // The primary won no region. Keep ordinary preparation eligible.
    NoPrimary,
    NoRetainedRegion,
}

impl AutomaticHostCover {
    pub(crate) fn into_plan(self) -> Option<HeterogeneousPlan> {
        match self {
            Self::Regions(plan) => Some(plan),
            Self::NoPrimary | Self::NoRetainedRegion => None,
        }
    }
}

pub(crate) fn plan_automatic_host_cover(
    graph: &Arc<Graph>,
    providers: &mut [ProviderPlacement],
    weights: &Arc<WeightStore>,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    preparation: crate::PreparationOptions,
    compile_fallback: Option<&PrepareHostFallback<'_>>,
) -> Result<AutomaticHostCover> {
    let Some(regions) = discover_host_cover_with_fallback(
        graph,
        providers,
        weights,
        limits,
        model_path,
        HostOfferMode::Automatic,
        compile_fallback.map(|prepare| (HostTerminal::Configured, prepare)),
    )?
    else {
        return Ok(AutomaticHostCover::NoRetainedRegion);
    };
    let primary = providers[0].ep;
    if !regions.iter().any(|region| {
        region.ep == primary && matches!(region.execution, PartitionExecution::CompiledHost(_))
    }) {
        return Ok(AutomaticHostCover::NoPrimary);
    }
    // A complete offer has the same ownership as each region in a split
    // cover. Do not probe ordinary kernels or prepare another graph first.
    bind_discovered_host_cover(
        graph,
        regions,
        providers,
        weights,
        model_path,
        Some(preparation),
    )
    .map(AutomaticHostCover::Regions)
}

pub(crate) type PrepareHostFallback<'a> =
    dyn Fn() -> Result<Option<Arc<dyn ExecutionProvider>>> + 'a;

/// One selection owns one immutable source, initializer resolver and model
/// path. Reuse only the original, unseeded offers of each registration.
pub(crate) struct OrderedHostSource<'g> {
    pub(super) graph: &'g Arc<Graph>,
    pub(super) weights: &'g Arc<WeightStore>,
    limits: &'g OnnxLoadLimits,
    model_path: Option<&'g Path>,
    pub(super) portable: std::cell::OnceCell<bool>,
    batches: Vec<std::cell::OnceCell<HostBatch>>,
}

struct HostBatch {
    owner: Arc<dyn ExecutionProvider>,
    offers: ClosedHostOffers,
}

impl<'g> OrderedHostSource<'g> {
    pub(crate) fn new(
        graph: &'g Arc<Graph>,
        weights: &'g Arc<WeightStore>,
        limits: &'g OnnxLoadLimits,
        model_path: Option<&'g Path>,
    ) -> Self {
        Self {
            graph,
            weights,
            limits,
            model_path,
            portable: Default::default(),
            batches: Vec::new(),
        }
    }

    pub(super) fn with_requested_slots(mut self, count: usize) -> Self {
        self.batches.resize_with(count, Default::default);
        self
    }

    pub(crate) fn plan(
        &self,
        providers: &mut [ProviderPlacement],
        preparation: crate::PreparationOptions,
        compile_fallback: Option<(HostTerminal, &PrepareHostFallback<'_>)>,
    ) -> Result<Option<HeterogeneousPlan>> {
        let (graph, weights, limits, model_path) =
            (self.graph, self.weights, self.limits, self.model_path);
        if !graph.subgraphs().is_empty()
            && compile_fallback.is_none()
            && let [provider] = providers
        {
            validate_source_for_whole_host_region(graph, std::slice::from_ref(provider), limits)?;
            require_host_region_compiler(provider)?;
            let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
            let offers =
                SourceRegionClaim::query(provider.provider.as_ref(), graph, &resolver, model_path)?;
            let cache = source_view_cache(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let ports = OrtGraphView::new(&view);
            if let Some(offer) = offers
                .into_iter()
                .find(|offer| ports.classify_boundary(offer) == SourceBoundary::ExactWhole)
            {
                let region = compiled_host_partition(provider, offer, None);
                return bind_discovered_host_cover(
                    graph,
                    vec![region],
                    providers,
                    weights,
                    model_path,
                    Some(preparation),
                )
                .map(Some);
            }
            return Ok(None);
        }
        let Some(regions) = discover_host_cover_with_fallback(
            graph,
            providers,
            weights,
            limits,
            model_path,
            HostOfferMode::PreferWhole(&self.batches),
            compile_fallback,
        )?
        else {
            return Ok(None);
        };
        if !regions.iter().any(Partition::is_compiled_host) {
            // A standalone split can be authoritative only if this search
            // considered the same source and every earlier provider's leaves.
            // A compiler decline does not rule out that provider's kernels.
            let Some((_, requested)) = providers.split_last() else {
                return Ok(None);
            };
            if compile_fallback.is_none()
                || !spans_providers(&regions)
                || nxrt_executor::contains_model_function_calls(graph)
                || !preserves_standalone_order(requested)
            {
                return Ok(None);
            }
            validate_execution_subset(graph)?;
            return select_placement_regions(graph, regions, providers).map(Some);
        }
        bind_discovered_host_cover(
            graph,
            regions,
            providers,
            weights,
            model_path,
            Some(preparation),
        )
        .map(Some)
    }
}

pub(super) fn bind_discovered_host_cover(
    graph: &Arc<Graph>,
    regions: Vec<Partition>,
    providers: &[ProviderPlacement],
    weights: &Arc<WeightStore>,
    model_path: Option<&Path>,
    preparation: Option<crate::PreparationOptions>,
) -> Result<HeterogeneousPlan> {
    let mut plan = plan_host_cover(Arc::clone(graph), regions, |ep| {
        host_provider(providers, ep)
    })?;
    plan.host_model_path = model_path.map(Path::to_path_buf);
    if preparation.is_some() || plan.partitions.iter().any(Partition::is_compiled_host) {
        plan.retain_host_discovery_context(weights, preparation)?;
    }
    Ok(plan)
}

fn discover_host_cover_with_fallback(
    graph: &Graph,
    providers: &mut [ProviderPlacement],
    weights: &WeightStore,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    mode: HostOfferMode<'_>,
    compile_fallback: Option<(HostTerminal, &PrepareHostFallback<'_>)>,
) -> Result<Option<Vec<Partition>>> {
    let prepared = std::cell::OnceCell::new();
    let prepare = || {
        let (_, compile) = compile_fallback.expect("only called with a fallback compiler");
        let slot = providers.last().expect("validated provider list");
        let Some(provider) = compile()? else {
            return Ok(None);
        };
        Ok(Some(prepared.get_or_init(|| ProviderPlacement {
            ep: slot.ep,
            provider,
        })))
    };
    let regions = discover_host_region_cover(
        graph,
        providers,
        weights,
        limits,
        model_path,
        mode,
        compile_fallback.map(|(authority, _)| HostCandidatePreparation::Terminal {
            authority,
            prepare: &prepare,
        }),
    );
    // Only an accepted compiled offer belongs to the fork. A standalone
    // completion must keep its original issuer for binding and execution.
    if let Some(slot) = prepared.into_inner()
        && let Ok(Some(cover)) = &regions
        && cover
            .iter()
            .any(|part| part.ep == slot.ep && part.is_compiled_host())
    {
        *providers.last_mut().expect("validated provider list") = slot;
    }
    regions
}

type PrepareRequestedHost<'a> = dyn Fn(usize) -> Result<Option<&'a ProviderPlacement>> + 'a;

#[derive(Clone, Copy)]
pub(super) enum HostTerminal {
    Configured,
    Implicit,
}

// Ordered discovery can skip exclusive slots and uses a compiler's
// offers instead of asking that provider about individual kernels.
fn preserves_standalone_order(requested: &[ProviderPlacement]) -> bool {
    requested.iter().all(|slot| {
        !slot.provider.requires_exclusive_graph_claim()
            && slot.provider.host_region_compiler().is_none()
    })
}

fn spans_providers(regions: &[Partition]) -> bool {
    regions
        .split_first()
        .is_some_and(|(first, rest)| rest.iter().any(|region| region.ep != first.ep))
}

impl HostTerminal {
    fn admits(self, retained: &[Partition]) -> bool {
        match self {
            Self::Configured => !retained.is_empty(),
            Self::Implicit => spans_providers(retained),
        }
    }
}

enum HostCandidatePreparation<'a, 'b> {
    Terminal {
        authority: HostTerminal,
        prepare: &'b dyn Fn() -> Result<Option<&'a ProviderPlacement>>,
    },
    Requested {
        first_fork: usize,
        terminal: Option<HostTerminal>,
        prepare: &'b PrepareRequestedHost<'a>,
    },
}

impl OrderedHostSource<'_> {
    pub(super) fn discover_with_compilers<'a>(
        &self,
        providers: &'a [ProviderPlacement],
        first_fork: usize,
        terminal: Option<HostTerminal>,
        prepare: &PrepareRequestedHost<'a>,
    ) -> Result<Option<Vec<Partition>>> {
        discover_host_region_cover(
            self.graph,
            providers,
            self.weights,
            self.limits,
            self.model_path,
            HostOfferMode::PreferWhole(&self.batches),
            Some(HostCandidatePreparation::Requested {
                first_fork,
                terminal,
                prepare,
            }),
        )
    }
}

fn discover_host_region_cover<'a>(
    graph: &Graph,
    providers: &'a [ProviderPlacement],
    weights: &WeightStore,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    mode: HostOfferMode<'_>,
    prepare: Option<HostCandidatePreparation<'a, '_>>,
) -> Result<Option<Vec<Partition>>> {
    validate_source_for_host_regions(graph, providers, limits)?;
    let cache = source_view_cache(graph)?;
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights);
    let discovery = HostOfferDiscovery {
        initializers: &resolver,
        model_path,
        mode,
    };
    let selected = select_priority_regions(
        graph,
        &cache,
        providers,
        Vec::new(),
        Some(discovery),
        prepare,
    )?;
    Ok(match selected {
        PriorityRegionSelection::NoRetainedRegion => None,
        selected => Some(selected.into_cover(graph, &cache)),
    })
}

fn validate_host_offer_path(model_path: Option<&Path>) -> Result<()> {
    if model_path.is_some_and(|path| !path.is_absolute()) {
        return Err(SessionError::Internal(
            "Host offer discovery requires the absolute source model path; resolve the path before querying file-backed offers".into(),
        ));
    }
    Ok(())
}

/// Plan an explicit set of already selected Host offers. Providers named in
/// `selected` are restricted to those offers. Other providers may offer
/// further compiled regions around them in priority order, or use the legacy
/// leaf adapter if they have no Host compiler. All compiled offers use this
/// original source, model path and initializer store.
pub fn plan_with_selected_host_regions(
    graph: &Graph,
    providers: &[ProviderPlacement],
    selected: Vec<(EpId, SourceRegionClaim)>,
    weights: &Arc<WeightStore>,
    model_path: Option<&Path>,
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    if selected.is_empty() {
        return plan(graph, providers, limits);
    }
    validate_host_offer_path(model_path)?;
    validate_source_for_host_regions(graph, providers, limits)?;
    let seeded: HashSet<_> = selected.iter().map(|(ep, _)| *ep).collect();
    let regions = selected_host_partitions(providers, selected)?;
    let fallback_providers: Vec<_> = providers
        .iter()
        .filter(|slot| !seeded.contains(&slot.ep))
        .cloned()
        .collect();
    let source = Arc::new(graph.clone());
    let regions = if fallback_providers.is_empty() {
        regions
    } else {
        let cache = source_view_cache(&source)?;
        let view = nxrt_ir::GraphView::new(&source, &cache);
        OrtGraphView::new(&view)
            .validate_retained_source_regions(regions.iter().map(|region| region.nodes.as_slice()))
            .map_err(|error| match error {
                EpError::KernelFailed(placement_summary) => {
                    SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                }
                other => SessionError::from(other),
            })?;
        let mut retained_nodes = HashSet::new();
        let mut value_to_partition = HashMap::new();
        for (index, region) in regions.iter().enumerate() {
            for &node in &region.nodes {
                retained_nodes.insert(node);
                for output in source.node(node).output_values() {
                    value_to_partition.insert(output, index);
                }
            }
        }
        validate_partition_ports(
            &source,
            &regions,
            &value_to_partition,
            source
                .nodes()
                .keys()
                .filter(|id| !retained_nodes.contains(id)),
        )
        .map_err(
            |placement_summary| SessionError::HeterogeneousExecutionUnsupported {
                placement_summary,
            },
        )?;
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        select_priority_regions(
            &source,
            &cache,
            &fallback_providers,
            regions,
            Some(HostOfferDiscovery {
                initializers: &resolver,
                model_path,
                mode: HostOfferMode::All,
            }),
            None,
        )?
        .into_cover(&source, &cache)
    };
    bind_discovered_host_cover(&source, regions, providers, weights, model_path, None)
}

/// A thread-local borrow of a session. Device regions reuse one stream across
/// calls. The lane keeps exclusive port backing after last use and the last
/// fenced scratch loans within each region's budget. Dropping it releases
/// these loans and captures before the stream and session.
pub struct SessionExecutionLane<'a> {
    plan: &'a mut SessionPlan,
    device: DeviceLane,
}

impl<'a> SessionExecutionLane<'a> {
    fn new(plan: &'a mut SessionPlan) -> Self {
        let fixed_sequences = plan
            .routing()
            .and_then(|routes| routes.program.first_device())
            .map(|_| FixedSequences::new(FixedSequencePolicy::Automatic));
        Self {
            plan,
            device: DeviceLane {
                fixed_sequences,
                ..Default::default()
            },
        }
    }

    /// Keep fixed bindings for eligible ordered Device sequences and dispatch
    /// them without automatically recording a graph. This cancels a pending
    /// default recording. It does not retire a live capture or override an
    /// explicit `enable_fixed_sequence_capture` request.
    pub fn enable_fixed_sequence_reuse(&mut self) -> Result<()> {
        self.enable_fixed_sequences(FixedSequencePolicy::Reuse)
    }

    /// Allow capture of eligible ordered sequences with private ingress and
    /// intermediates whose Device readers are all in the sequence. Fresh
    /// inputs to later calls can stay bound across runs, which can retain
    /// more Device storage than eager execution. The plugin must
    /// separately admit ordered dispatch and capture. If it declines capture,
    /// keep the bindings for ordinary dispatch. Existing prepared sequences
    /// that have not tried recording keep their bindings and get an initial
    /// attempt. Declined and retired captures require an explicit recapture
    /// request.
    pub fn enable_fixed_sequence_capture(&mut self) -> Result<()> {
        self.enable_fixed_sequences(FixedSequencePolicy::Capture)
    }

    /// Return to ordinary eager dispatch, retiring this lane's fixed
    /// bindings and any captured executables.
    /// Keep the bindings and policy on error. A direct session graph
    /// belongs to the session and is unaffected by this lane-only request.
    pub fn disable_fixed_sequences(&mut self) -> Result<()> {
        if let owner @ RecordingOwner::Lane(_) = self.plan.recording_owner()? {
            owner.reset(Some(&mut self.device))?;
            self.device.fixed_sequences = None;
        }
        Ok(())
    }

    fn enable_fixed_sequences(&mut self, policy: FixedSequencePolicy) -> Result<()> {
        if !matches!(self.plan.recording_owner()?,
            RecordingOwner::Lane(routes) if routes.program.first_device().is_some()
        ) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "fixed sequences require a Device region on an execution lane. Use try_capture_with_device_bindings for session-owned recordings".into(),
            });
        }
        if let Some(sequences) = &mut self.device.fixed_sequences {
            if sequences.policy == FixedSequencePolicy::Capture {
                // Explicit capture already includes reuse.
                return Ok(());
            }
            if sequences.policy == FixedSequencePolicy::Automatic {
                // A prepared automatic batch already covers all Device
                // calls. Only eligibility declines need a wider search.
                sequences
                    .starts
                    .retain(|_, entry| !matches!(entry, FixedSequence::Declined));
                if let Some(workspace) = &mut self.device.workspace {
                    workspace.bindings.ports.clear();
                }
            }
            if policy != sequences.policy {
                for entry in sequences.starts.values_mut() {
                    if let FixedSequence::Prepared { recording, .. } = entry {
                        match (policy, *recording) {
                            (FixedSequencePolicy::Capture, FixedRecording::Unrequested) => {
                                *recording = FixedRecording::Initial;
                            }
                            (FixedSequencePolicy::Reuse, FixedRecording::Initial) => {
                                *recording = FixedRecording::Unrequested;
                            }
                            _ => {}
                        }
                    }
                }
            }
            sequences.policy = policy;
        } else {
            if let Some(workspace) = &mut self.device.workspace {
                workspace.bindings.ports.clear();
            }
            self.device.fixed_sequences = Some(FixedSequences::new(policy));
        }
        Ok(())
    }

    /// Number of captured sequences currently owned by this lane.
    pub fn captured_device_sequence_count(&self) -> usize {
        self.device.fixed_sequences.as_ref().map_or(0, |sequences| {
            sequences
                .starts
                .values()
                .filter(
                    |entry| matches!(entry, FixedSequence::Prepared { sequence, .. } if sequence.is_captured()),
                )
                .count()
        })
    }

    /// Retire all installed graphs for this execution context. A direct
    /// plan resets the session graph. A routed plan retires only this lane's
    /// recordings, keeping its fixed bindings, policy and pending attempts.
    /// Returns true if at least one graph was retired. An error may leave
    /// some recordings retired and must be propagated before further use.
    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.plan.recording_owner()?.reset(Some(&mut self.device))
    }

    /// Retire the captured executable that starts at this zero-based plan
    /// region. Preserve its bindings for ordinary certified dispatch and
    /// leave other sequences unchanged. Returns `false` if the Device region
    /// does not start a live capture. To record it again, request recapture.
    pub fn retire_fixed_sequence_capture(&mut self, first_region: usize) -> Result<bool> {
        self.fixed_sequence_at(first_region)?
            .map_or(Ok(false), FixedSequence::retire_capture)
    }

    /// Request one warm-and-record attempt the next time this prepared
    /// sequence runs. The bindings and sibling captures stay unchanged.
    /// Returns `false` without changing the lane if no uncaptured sequence
    /// starts here, if capture is not enabled, or if an attempt is already
    /// requested. A recording decline keeps ordinary dispatch and does not
    /// request another attempt.
    pub fn request_fixed_sequence_recapture(&mut self, first_region: usize) -> Result<bool> {
        let capture_enabled = self
            .device
            .fixed_sequences
            .as_ref()
            .is_some_and(|sequences| sequences.policy != FixedSequencePolicy::Reuse);
        let Some(FixedSequence::Prepared {
            sequence,
            recording,
            ..
        }) = self.fixed_sequence_at(first_region)?
        else {
            return Ok(false);
        };
        if !capture_enabled || sequence.is_captured() || recording.pending() {
            return Ok(false);
        }
        *recording = FixedRecording::Recapture;
        Ok(true)
    }

    fn fixed_sequence_at(&mut self, first_region: usize) -> Result<Option<&mut FixedSequence>> {
        if !matches!(self.plan.recording_owner()?,
            RecordingOwner::Lane(routes) if routes.program.steps.get(first_region)
                .is_some_and(|part| matches!(part.runner, RegionTarget::Device(_)))
        ) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "region #{first_region} is not a Device region in this lane. Use a Device region index from the session plan"
                ),
            });
        }
        Ok(self
            .device
            .fixed_sequences
            .as_mut()
            .and_then(|sequences| sequences.starts.get_mut(&first_region)))
    }

    /// Run with the same input validation and output order as the session.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::Tensors(inputs), Some(&mut self.device))
    }

    /// Admit Native workspace and check Device scratch requirements on
    /// this lane's own stream without submitting graph work.
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::WorkspacePreparationReport> {
        self.plan
            .prepare_with_device_bindings(inputs, bindings, Some(&mut self.device))
    }

    /// Run with the session's persistent bindings and this lane's workspace.
    /// Routed plans borrow the original bindings only through completion.
    pub fn run_with_device_bindings(
        &mut self,
        inputs: RegionInputs<'_>,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.plan
            .run_bound(inputs, bindings, Some(&mut self.device))
    }

    /// Run with the same compact terminal writes as
    /// [`crate::InferenceSession::run_host_inputs_with_retained_kv_tails`].
    /// The lane can retain private Device workspaces and recordings. The
    /// original Host history and draft output loans expire on return.
    pub fn run_host_inputs_with_retained_kv_tails(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<crate::DeviceBindingOutputs> {
        self.plan.run_with_caller_sized_kv_tails(
            inputs,
            bindings,
            pairs,
            positions,
            true,
            Some(&mut self.device),
        )
    }

    /// Use the session's external binding contract with this lane's Device
    /// stream, workspace and captures. Caller bindings last for this run only.
    ///
    /// # Safety
    /// The caller must satisfy the ownership, completion and alias guarantees
    /// of [`crate::InferenceSession::run_with_external_tensor_bindings`].
    pub unsafe fn run_with_external_tensor_bindings(
        &mut self,
        inputs: RegionInputs<'_>,
        external: &mut [crate::ExternalTensorBinding<'_>],
    ) -> Result<(
        crate::DeviceBindingOutputs,
        Vec<crate::DeviceBindingTransferStats>,
    )> {
        // SAFETY: the same checked invocation borrows all caller bindings.
        unsafe {
            self.plan
                .run_external(inputs, external, Some(&mut self.device))
        }
    }

    /// Borrow Host bytes for this invocation only.
    pub fn run_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::Host(inputs), Some(&mut self.device))
    }

    /// Loan aligned inputs to synchronous Host regions for this invocation.
    /// Compiled Device regions upload into private ports, including on replay.
    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::ScopedHost(inputs), Some(&mut self.device))
    }
}

impl crate::InferenceSession {
    /// Borrow this session on the calling thread. Device streams open lazily
    /// after input validation. A certified Device batch can reuse fixed
    /// bindings automatically without extending its eager submission span.
    /// Eligible fixed batches record once on their next run after warming.
    /// Use `SessionExecutionLane::enable_fixed_sequence_reuse` before
    /// recording to keep fixed bindings without capture.
    pub fn execution_lane(&mut self) -> SessionExecutionLane<'_> {
        SessionExecutionLane::new(&mut self.exec)
    }

    /// Prepare verification and borrow both contexts on this thread, in
    /// (primary, verify) order. Each lane retains only its own Device ports,
    /// scratch loans and recordings. Interleave calls on the two lanes to
    /// keep both sets of addresses stable across steps.
    pub fn execution_lanes_with_verify(
        &mut self,
    ) -> Result<(SessionExecutionLane<'_>, SessionExecutionLane<'_>)> {
        self.enable_verify_sibling()?;
        let verify = self
            .verify_exec
            .as_deref_mut()
            .expect("prepared verify context");
        Ok((
            SessionExecutionLane::new(&mut self.exec),
            SessionExecutionLane::new(verify),
        ))
    }

    /// Source placement for a region plan, including a full Device cover.
    /// A selected executor without a source cover returns `None`.
    pub fn heterogeneous_plan(&self) -> Option<&HeterogeneousPlan> {
        self.exec.routing().map(|routes| &*routes.program.plan)
    }

    /// Compile a complete cover on a governed strict Device plugin and
    /// optional Host regions. With no Host offers, every node must run on
    /// the Device. With `None`, the Device provider offers the remaining
    /// regions. Otherwise it must admit each proposed Device region exactly,
    /// without regrouping, before any region compiles. The Host and Device
    /// regions must cover the source once and remain schedulable.
    /// With exact cuts or supplied Host regions, symbolic extents and their
    /// relations may stay private to a region. Every exposed port still
    /// requires fixed geometry.
    /// `scratch_bytes_per_region` bounds each dynamic region's scratch requests
    /// on every invocation, including loans reused by an execution lane.
    ///
    /// # Safety
    /// The configured Device plugin must preserve earlier ComputeInfos across
    /// subsequent GetCapability and Compile callbacks, including failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit covers supply both providers, source boundaries, and workspace limits"
    )]
    pub unsafe fn from_selected_device_regions(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        host_offers: Vec<SourceRegionClaim>,
        device: Arc<crate::PluginExecutionProvider>,
        device_regions: Option<&[&[NodeId]]>,
        scratch_bytes_per_region: usize,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        let (providers, device_id) = SessionPlan::device_cover_providers(
            host.clone(),
            device.clone(),
            device.as_ref(),
            DeviceCoverPolicy::SuppliedHostCompiler,
        )?;
        validate_region_source(graph, &providers, limits)?;
        let needs_cut_geometry_proof = if (device_regions.is_some() || !host_offers.is_empty())
            && !device.spec().contract().uses_symbolic_geometry()
        {
            validate_device_source(graph, &device)?.needs_cut_proof()
        } else {
            validate_execution_subset(graph)?;
            false
        };
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let host_boundary = OrtGraphView::new(&view);
        if let Some(invalid) = host_offers
            .iter()
            .find(|offer| !host_boundary.classify_boundary(offer).is_exact())
        {
            return Err(SessionError::Internal(format!(
                "selected Host region {:?} does not have the exact source boundary; query a new offer on this graph before compiling",
                invalid.node_ids,
            )));
        }
        let partitions = selected_host_partitions(
            &providers,
            host_offers
                .into_iter()
                .map(|offer| (EpId(0), offer))
                .collect(),
        )?;
        let retained: Vec<_> = partitions
            .iter()
            .map(|part| part.nodes.as_slice())
            .collect();
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let proposed = match device_regions {
            Some(requested) => Some(Self::exact_device_claims(&view, &retained, requested)?),
            None if needs_cut_geometry_proof => {
                Some(crate::plugin_provider::propose_remaining_device_regions(
                    &host_boundary,
                    &retained,
                )?)
            }
            None => None,
        };
        let offers = match proposed {
            None => device.strict_device_cover_offers(graph, &resolver, &retained)?,
            Some(claims) => {
                if needs_cut_geometry_proof {
                    validate_device_host_cut_shapes(graph, &partitions, claims.iter())?;
                }
                device.strict_exact_device_offers(graph, &resolver, claims)?
            }
        };
        if offers.is_empty() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "the strict Device plugin offered none of the remaining regions; choose a different complete cover".into(),
            });
        }
        // SAFETY: the caller certifies repeated Compile on this exact provider.
        let execution = unsafe {
            SessionPlan::compile_cover(
                &RegionSource::Borrowed(graph),
                weights,
                &providers,
                &host,
                device_id,
                partitions,
                DeviceSelection::Batch {
                    offers,
                    automatic: None,
                },
                scratch_bytes_per_region,
                &DeviceBuild::explicit(limits),
            )?
            .ok_or_else(|| SessionError::Internal(
                "an explicit Device cover was unexpectedly declined; supply a complete compatible cover".into(),
            ))?
        };
        Ok(Self::from_region_plan(execution))
    }

    fn exact_device_claims(
        view: &nxrt_ir::GraphView<'_>,
        host_regions: &[&[NodeId]],
        device_regions: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        let invalid = |reason| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: reason,
        };
        if device_regions.is_empty() {
            return Err(invalid(
                "select at least one Device region for an exact mixed cover".into(),
            ));
        }

        let mut owners = HashMap::with_capacity(view.graph().num_nodes());
        for (kind, regions) in [("Host", host_regions), ("Device", device_regions)] {
            for (index, region) in regions.iter().enumerate() {
                if region.is_empty() {
                    return Err(invalid(format!(
                        "proposed {kind} region #{index} has no source nodes; supply a nonempty cut"
                    )));
                }
                for &node in *region {
                    if view.node_index(node).is_none() {
                        return Err(invalid(format!(
                            "proposed {kind} region #{index} names absent source node #{}; select nodes from the supplied graph",
                            node.0,
                        )));
                    }
                    if let Some((other_kind, other_index)) = owners.insert(node, (kind, index)) {
                        return Err(invalid(format!(
                            "source node #{} appears more than once in the proposed cover ({other_kind} region #{other_index}, {kind} region #{index}); select disjoint cuts",
                            node.0,
                        )));
                    }
                }
            }
        }
        if let Some(node) = view
            .graph()
            .nodes()
            .keys()
            .find(|node| !owners.contains_key(node))
        {
            return Err(invalid(format!(
                "the proposed mixed cover does not cover source node #{}; include it in a Host or Device region",
                node.0,
            )));
        }
        if !OrtGraphView::new(view).source_regions_are_schedulable(
            host_regions
                .iter()
                .copied()
                .chain(device_regions.iter().copied()),
        ) {
            return Err(invalid(
                "the proposed mixed regions form a cycle when treated as indivisible cuts; choose convex cuts that can execute in dependency order".into(),
            ));
        }
        Ok(device_regions
            .iter()
            .map(|region| {
                let mut nodes: Vec<_> = region
                    .iter()
                    .map(|&id| view.node_index(id).expect("validated region member"))
                    .collect();
                nodes.sort_unstable_by_key(|index| index.as_usize());
                let members: HashSet<_> = nodes.iter().copied().collect();
                SourceRegionClaim::from_membership(view, &nodes, |node| members.contains(&node))
            })
            .collect())
    }

    /// Opt in to Device-first placement: prefer a whole Device program,
    /// otherwise use closed Host offers for the remaining nodes. Return
    /// `None` without compiling if the source is outside the static subset
    /// or the search cannot complete a cover with at least one Device region.
    ///
    /// # Safety
    /// The configured Device plugin must preserve earlier ComputeInfos across
    /// subsequent GetCapability and Compile callbacks, including failure.
    pub unsafe fn try_from_device_regions(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        device: Arc<crate::PluginExecutionProvider>,
        scratch_bytes_per_region: usize,
        limits: &OnnxLoadLimits,
    ) -> Result<Option<Self>> {
        // SAFETY: this public entry point supplies the same repeated-Compile
        // authorization as the session integration.
        let execution = unsafe {
            SessionPlan::build_automatic_for_session(
                RegionSource::Borrowed(graph),
                weights,
                host,
                device,
                scratch_bytes_per_region,
                &DeviceBuild::explicit(limits),
                DeviceCoverPolicy::SuppliedHostCompiler,
                DeviceSearch::Probe,
            )?
        };
        Ok(execution.map(Self::from_region_plan))
    }
}

/// The same cold inputs and prepared resource owners apply to every
/// candidate and every region in a Device cover.
pub(crate) struct DeviceBuild<'a> {
    pub(crate) shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    pub(crate) limits: &'a OnnxLoadLimits,
    pub(crate) model_path: Option<&'a Path>,
    pub(crate) preparation: crate::PreparationOptions,
    pub(crate) log_growing_symbols: bool,
    pub(crate) resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
}

impl<'a> DeviceBuild<'a> {
    fn explicit(limits: &'a OnnxLoadLimits) -> Self {
        Self {
            limits,
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
            shared_weights: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DeviceCoverPolicy {
    WholeDevice(EpId),
    DeviceOnly(EpId),
    SuppliedHostCompiler,
    AllowHostCompilerFork {
        host: EpId,
        device: EpId,
        optional: bool,
    },
}

impl DeviceCoverPolicy {
    pub(crate) fn validate_source(
        self,
        graph: &Graph,
        plugin: &crate::PluginExecutionProvider,
    ) -> Result<DeviceSourceGeometry> {
        // Session setup validates plugin context payloads before placement.
        // Only the intact primary may consume them. Public discovery and
        // even a single cut must reject a compiled context.
        if matches!(self, Self::WholeDevice(_)) {
            validate_tensor_program_boundary(graph, TensorProgram::RestoredDevice)?;
            validate_immutable_initializer_inputs(graph)?;
            validate_device_geometry(graph, plugin)
        } else {
            validate_device_source(graph, plugin)
        }
    }

    pub(crate) fn device_slot(self) -> EpId {
        match self {
            Self::WholeDevice(device)
            | Self::DeviceOnly(device)
            | Self::AllowHostCompilerFork { device, .. } => device,
            Self::SuppliedHostCompiler => EpId(1),
        }
    }

    fn host_slot(self) -> EpId {
        match self {
            Self::AllowHostCompilerFork { host, .. } => host,
            // The private Host context must not share the assigned Device slot.
            _ => EpId(u32::from(self.device_slot() == EpId(0))),
        }
    }
}

/// Compiled offers and session builds share an exact graph. A borrowed
/// source can be planned without a snapshot until execution needs one.
pub(crate) enum RegionSource<'a> {
    Session(&'a Arc<Graph>),
    Borrowed(&'a Graph),
}

impl<'a> From<&'a Graph> for RegionSource<'a> {
    fn from(graph: &'a Graph) -> Self {
        Self::Borrowed(graph)
    }
}

impl<'a> From<&'a Arc<Graph>> for RegionSource<'a> {
    fn from(graph: &'a Arc<Graph>) -> Self {
        Self::Session(graph)
    }
}

impl RegionSource<'_> {
    fn graph(&self) -> &Graph {
        match self {
            Self::Session(source) => source,
            Self::Borrowed(source) => source,
        }
    }

    fn shared(&self) -> Option<Arc<Graph>> {
        match self {
            Self::Session(source) => Some(Arc::clone(source)),
            Self::Borrowed(_) => None,
        }
    }

    fn retain(&self) -> Arc<Graph> {
        self.shared()
            .unwrap_or_else(|| Arc::new(self.graph().clone()))
    }
}

enum DeviceSelection<'a> {
    Complete(DeviceRegionPorts, nxrt_ep_api::abi::PluginCompiledKernel),
    Batch {
        offers: Vec<StrictDeviceRegionOffer<'a>>,
        automatic: Option<AutomaticDeviceCoverDecline>,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum DeviceHostTrialOrder {
    HostFirst,
    HostThenDevice,
    DeviceFirstOnly,
}

pub(crate) enum DeviceCoverVisit {
    Decline,
    AcceptAndContinue,
    AcceptAndStop,
}

impl DeviceCoverVisit {
    fn keep_searching(&self) -> bool {
        !matches!(self, Self::AcceptAndStop)
    }
}

#[cfg(test)]
impl From<bool> for DeviceCoverVisit {
    fn from(keep_searching: bool) -> Self {
        if keep_searching {
            Self::AcceptAndContinue
        } else {
            Self::AcceptAndStop
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PinnedDeviceHostAssignment<'a> {
    /// Pins fix every owner and there is no standalone alternative.
    Required(&'a HashMap<NodeId, EpId>),
    /// Pins fix every owner, but a clean decline can still use compatibility.
    FixedTrial(&'a HashMap<NodeId, EpId>),
    Trial {
        owners: &'a HashMap<NodeId, EpId>,
        order: DeviceHostTrialOrder,
    },
}

impl PinnedDeviceHostAssignment<'_> {
    fn admit_geometry<T>(self, result: Result<T>) -> Result<Option<T>> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if !matches!(self, Self::Required(_)) =>
            {
                tracing::trace!(%placement_summary, "declining trial Device/Host geometry");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

fn checked_device_proposal_members(
    ports: &OrtGraphView<'_, '_>,
    provider: &str,
    claims: &[SourceRegionClaim],
) -> Result<HashSet<NodeId>> {
    let mut members = HashSet::new();
    for claim in claims {
        if !ports.classify_boundary(claim).is_exact() {
            return Err(EpError::KernelFailed(format!(
                "provider '{provider}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                claim.node_ids,
            ))
            .into());
        }
        members.extend(claim.node_ids.iter().copied());
    }
    Ok(members)
}

type DeviceRegionKey = (Vec<NodeId>, Vec<ValueId>, Vec<ValueId>);
type ConfirmedDeviceCuts = HashMap<DeviceRegionKey, Arc<StrictDeviceAdmission>>;

fn device_region_key(claim: &SourceRegionClaim, inputs: Vec<ValueId>) -> DeviceRegionKey {
    let mut members = claim.node_ids.clone();
    members.sort_unstable();
    (members, inputs, claim.output_values.clone())
}

type MixedCoverKey = Vec<(EpId, Vec<NodeId>, Vec<ValueId>, Vec<ValueId>)>;

fn mixed_cover_key(plan: &HeterogeneousPlan) -> MixedCoverKey {
    plan.partitions
        .iter()
        .map(|part| {
            (
                part.ep,
                part.nodes.clone(),
                part.inputs.clone(),
                part.outputs.clone(),
            )
        })
        .collect()
}

/// A single ordered search first admits Device-only covers. If the caller
/// permits Host completion later, it resumes the same source claims. Keep
/// admission metadata only, never a resolver, graph projection or kernel.
pub(crate) enum DeviceSearch<'a> {
    Probe,
    Record(&'a mut Option<Box<OrderedDeviceOffers>>),
    Resume(&'a OrderedDeviceOffers),
}

pub(crate) struct OrderedDeviceOffers {
    source: Weak<Graph>,
    weights: Weak<WeightStore>,
    device: Weak<dyn ExecutionProvider>,
    slot: EpId,
    model_path: Option<PathBuf>,
    decline: String,
    // None means the first pass could probe only a whole program. An empty
    // batch means it searched for cuts and found none.
    cuts: Option<OrderedCuts>,
}

struct OrderedCuts {
    initial_count: usize,
    admissions: Vec<Arc<StrictDeviceAdmission>>,
}

impl OrderedDeviceOffers {
    fn check(
        &self,
        source: &RegionSource<'_>,
        weights: &Arc<WeightStore>,
        device: &Arc<dyn ExecutionProvider>,
        policy: DeviceCoverPolicy,
        model_path: Option<&Path>,
    ) -> Result<()> {
        if !matches!(source, RegionSource::Session(graph) if self.source.ptr_eq(&Arc::downgrade(graph)))
            || !self.weights.ptr_eq(&Arc::downgrade(weights))
            || !self.device.ptr_eq(&Arc::downgrade(device))
            || self.slot != policy.device_slot()
            || self.model_path.as_deref() != model_path
            || !matches!(
                policy,
                DeviceCoverPolicy::AllowHostCompilerFork { optional: true, .. }
            )
        {
            return Err(SessionError::Internal(
                "ordered Device offers belong to a different source, registration or build. Repeat discovery with the original providers".into()
            ));
        }
        Ok(())
    }
}

struct AutomaticDeviceCoverDecline {
    whole_decline: EpError,
    allow_no_cover: bool,
}

impl AutomaticDeviceCoverDecline {
    fn reject<T>(&self, provider: &str, detail: &str) -> Result<Option<T>> {
        let reason = format!("{}; {detail}", self.whole_decline);
        if self.allow_no_cover {
            tracing::trace!(%reason, "declining automatic Device cover");
            Ok(None)
        } else {
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
                    provider: provider.to_owned(),
                    reason,
                },
            ))
        }
    }
}

impl SessionPlan {
    fn pinned_device_registration(
        slot: &ProviderPlacement,
    ) -> Result<Option<(&crate::PluginExecutionProvider, DeviceId, usize)>> {
        let Some(plugin) = slot
            .provider
            .as_any()
            .and_then(|provider| provider.downcast_ref::<crate::PluginExecutionProvider>())
        else {
            return Ok(None);
        };
        let Some(crate::plugin_provider::DevicePlacement::Governed(scratch)) =
            plugin.device_placement()?
        else {
            return Ok(None);
        };
        let Some(device) = plugin.region_device(DeviceCoverPolicy::DeviceOnly(slot.ep))? else {
            return Err(SessionError::Internal(format!(
                "governed provider '{}' lost its assigned ordinal; use the original Device registration",
                plugin.name(),
            )));
        };
        Ok(Some((plugin, device, scratch)))
    }

    /// Visit admitted covers without compiling. A false visitor result stops
    /// both recovery and the caller's remaining assignment proposals.
    #[allow(
        clippy::too_many_arguments,
        reason = "The caller shares the Device probe budget across priority phases"
    )]
    pub(crate) fn visit_pinned_device_host_covers<T: Into<DeviceCoverVisit>>(
        graph: &Arc<Graph>,
        weights: &Arc<WeightStore>,
        [registration, device]: [&ProviderPlacement; 2],
        host_fork: Option<&HostCompilerFork>,
        assignment: PinnedDeviceHostAssignment<'_>,
        build: &DeviceBuild<'_>,
        remaining: &mut usize,
        admits_hardware: impl Fn(NodeId, EpId) -> bool,
        mut visit: impl FnMut(HeterogeneousPlan) -> Result<T>,
    ) -> Result<bool> {
        let issuer;
        let host = if let Some(fork) = host_fork {
            if fork.ep != registration.ep
                || !fork
                    .registration
                    .ptr_eq(&Arc::downgrade(&registration.provider))
            {
                return Err(SessionError::Internal("Host compiler lost its registered owner during Device placement. Rebuild the cover from the original CPU registration".into()));
            }
            issuer = ProviderPlacement {
                ep: fork.ep,
                provider: fork.compiler.clone(),
            };
            &issuer
        } else {
            registration
        };
        let mut visit = |mut plan: HeterogeneousPlan| {
            if let Some(fork) = host_fork {
                plan.bind_host_compiler_forks(vec![fork.clone()]);
            }
            visit(plan).map(Into::into)
        };
        let (placement, require_complete_cover, trial_order) = match assignment {
            PinnedDeviceHostAssignment::Required(owners) => {
                (owners, true, DeviceHostTrialOrder::HostFirst)
            }
            PinnedDeviceHostAssignment::FixedTrial(owners) => {
                (owners, false, DeviceHostTrialOrder::HostFirst)
            }
            PinnedDeviceHostAssignment::Trial { owners, order } => (owners, false, order),
        };
        if host.provider.requires_exclusive_graph_claim() {
            return Ok(true);
        }
        if placement.len() == graph.num_nodes() && placement.values().all(|owner| *owner == host.ep)
        {
            // An all-Host assignment does not depend on any Device's
            // negotiation for independent Compile batches.
            let mut candidates = [host.clone()];
            return match OrderedHostSource::new(graph, weights, build.limits, build.model_path)
                .plan(&mut candidates, build.preparation, None)
            {
                Ok(Some(plan)) if plan.is_compiled_host_cover() => {
                    Ok(visit(plan)?.keep_searching())
                }
                Ok(_)
                | Err(
                    SessionError::UnsupportedOp { .. }
                    | SessionError::HeterogeneousExecutionUnsupported { .. },
                ) => Ok(true),
                Err(error) => Err(error),
            };
        }
        let Some((plugin, device_id, _)) = Self::pinned_device_registration(device)? else {
            return Ok(true);
        };
        if !Arc::ptr_eq(plugin.host_context(), &registration.provider) {
            return Ok(true);
        }
        let mut providers = [host.clone(), device.clone()];
        validate_region_source(graph, &providers, build.limits)?;
        let Some(geometry) = assignment.admit_geometry(
            Self::validate_device_host(host.provider.as_ref())
                .and_then(|()| validate_device_source(graph, plugin)),
        )?
        else {
            return Ok(true);
        };
        nxrt_loader::validate_native_operators(graph)?;
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let ports = OrtGraphView::new(&view);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let allows_raw_members = |device_nodes: &HashSet<NodeId>| {
            let proposed_owner = |node| {
                if device_nodes.contains(&node) {
                    device.ep
                } else {
                    host.ep
                }
            };
            placement
                .iter()
                .all(|(&node, &ep)| proposed_owner(node) == ep)
                && graph
                    .nodes()
                    .keys()
                    .all(|node| admits_hardware(node, proposed_owner(node)))
        };
        let function_projection = std::cell::OnceCell::new();
        let discover = |claims: Vec<SourceRegionClaim>,
                        mut budget: Option<&mut usize>,
                        raw_candidates: bool|
         -> Result<Option<Vec<_>>> {
            let ports = claims
                .iter()
                .flat_map(|claim| claim.input_values.iter().chain(&claim.output_values))
                .copied();
            if budget.is_some() && !raw_candidates && !require_complete_cover {
                // This entire complement must be bindable. Unlike raw
                // recovery, we cannot drop a Device region from the batch.
                if let Err(reason) = StrictDeviceProbe::validate_static_ports(graph, ports) {
                    tracing::trace!(%reason, "declining unbindable Host-first Device complement");
                    return Ok(None);
                }
                if !graph.model_functions.is_empty()
                    && let Err(reason) = StrictDeviceProbe::validate_retained_functions(
                        function_projection
                            .get_or_init(|| plugin.device_proposal_projection(graph)),
                        claims
                            .iter()
                            .flat_map(|claim| claim.node_ids.iter().copied()),
                    )
                {
                    tracing::trace!(%reason, "declining Host-first Device complement with unverified functions");
                    return Ok(None);
                }
            } else if !raw_candidates
                && geometry.needs_cut_proof()
                && assignment
                    .admit_geometry(validate_static_values(graph, ports))?
                    .is_none()
            {
                return Ok(None);
            }
            let refine = !raw_candidates
                && placement.len() == graph.num_nodes()
                && (require_complete_cover
                    || matches!(assignment, PinnedDeviceHostAssignment::FixedTrial(_)));
            if refine && let Some(budget) = budget.as_deref_mut() {
                // The exact owned cuts already have one trial. Only finer
                // alternatives spend the optional search budget.
                return Ok(Some(plugin.pinned_device_cover_offers(
                    graph,
                    &resolver,
                    build.model_path,
                    claims,
                    require_complete_cover,
                    budget,
                )?));
            }
            let expected = claims.len();
            if let Some(budget) = budget.as_deref_mut() {
                // Bound the attempt before making any callbacks.
                let Some(remaining) = budget.checked_sub(expected) else {
                    tracing::trace!(
                        regions = expected,
                        "Device complement exceeds remaining probe budget"
                    );
                    return Ok(None);
                };
                *budget = remaining;
            }
            if raw_candidates {
                return Ok(Some(plugin.confirm_raw_device_candidates(
                    graph,
                    &resolver,
                    build.model_path,
                    claims,
                )?));
            }
            let offers = plugin.assigned_device_offers(
                graph,
                &resolver,
                build.model_path,
                claims,
                require_complete_cover,
            )?;
            if let Some(budget) = budget
                && offers.len() < expected
            {
                // Exact discovery stops at the first decline. Only its
                // accepted prefix and the declined cut consumed probes.
                *budget += expected - offers.len() - 1;
            }
            Ok(Some(offers))
        };
        let reuse_device_offers =
            matches!(trial_order, DeviceHostTrialOrder::HostThenDevice) && !placement.is_empty();
        let has_host_pins = placement.values().any(|&owner| owner == host.ep);
        let mut confirmed_cuts = HashMap::new();
        let mut declined_cuts = HashSet::new();
        let confirmed_key =
            |claim: &SourceRegionClaim| device_region_key(claim, claim.input_values.clone());
        let decline_key = |claim: &SourceRegionClaim| {
            device_region_key(
                claim,
                crate::plugin_provider::strict_device_runtime_inputs(graph, &claim.input_values)
                    .collect(),
            )
        };
        let mut confirm = |claims: Vec<SourceRegionClaim>,
                           host_regions: Option<Vec<Partition>>,
                           budget: Option<&mut usize>,
                           raw_candidates: bool,
                           confirmed: &mut ConfirmedDeviceCuts,
                           declined: &mut HashSet<DeviceRegionKey>|
         -> Result<Option<HeterogeneousPlan>> {
            // Exact confirmation preserves the proposed membership and ports,
            // so a bad Host-first cut need not spend a Device probe.
            let prechecked_geometry = if !require_complete_cover
                && geometry.needs_cut_proof()
                && let Some(regions) = host_regions.as_deref()
            {
                if assignment
                    .admit_geometry(validate_device_host_cut_shapes(
                        graph,
                        regions,
                        claims.iter(),
                    ))?
                    .is_none()
                {
                    return Ok(None);
                }
                true
            } else {
                false
            };
            let expected = claims.len();
            let offers = if reuse_device_offers || (raw_candidates && has_host_pins) {
                if !raw_candidates
                    && claims
                        .iter()
                        .any(|claim| declined.contains(&decline_key(claim)))
                {
                    return Ok(None);
                }
                let keys: Vec<_> = claims.iter().map(confirmed_key).collect();
                let unconfirmed: Vec<_> = claims
                    .into_iter()
                    .zip(&keys)
                    .filter_map(|(claim, key)| (!confirmed.contains_key(key)).then_some(claim))
                    .collect();
                if !unconfirmed.is_empty() {
                    let attempted: Vec<_> = unconfirmed
                        .iter()
                        .map(|claim| (confirmed_key(claim), decline_key(claim)))
                        .collect();
                    let Some(offers) = discover(unconfirmed, budget, raw_candidates)? else {
                        return Ok(None);
                    };
                    let accepted = offers.len();
                    confirmed.extend(offers.into_iter().map(|offer| {
                        (confirmed_key(offer.claim()), Arc::clone(offer.admission()))
                    }));
                    if raw_candidates {
                        // Raw discovery attempts every cut in the submitted batch.
                        // Missing admissions are clean declines, not skipped cuts.
                        declined.extend(attempted.into_iter().filter_map(|(key, rejected)| {
                            (!confirmed.contains_key(&key)).then_some(rejected)
                        }));
                    } else {
                        // Keep the accepted prefix even when the next cut
                        // declined. The untried suffix has no evidence.
                        if let Some((_, key)) = attempted.into_iter().nth(accepted) {
                            declined.insert(key);
                            return Ok(None);
                        }
                    }
                }
                let selected: Vec<_> = keys
                    .into_iter()
                    .filter_map(|key| {
                        confirmed.get(&key).map(|admission| {
                            StrictDeviceRegionOffer::from_selected_admission(
                                plugin,
                                graph,
                                &resolver,
                                Arc::clone(admission),
                            )
                        })
                    })
                    .collect();
                if !raw_candidates && selected.len() != expected {
                    return Err(SessionError::Internal(
                        "confirmed Device admissions no longer match their exact source cuts; query a fresh placement cover".into(),
                    ));
                }
                selected
            } else {
                let expected_members: usize = claims.iter().map(|claim| claim.node_ids.len()).sum();
                let Some(offers) = discover(claims, budget, raw_candidates)? else {
                    return Ok(None);
                };
                if !raw_candidates
                    && !require_complete_cover
                    && offers
                        .iter()
                        .map(|offer| offer.claim().node_ids.len())
                        .sum::<usize>()
                        != expected_members
                {
                    return Ok(None);
                }
                offers
            };
            if raw_candidates {
                let confirmed: HashSet<_> = offers
                    .iter()
                    .flat_map(|offer| offer.claim().node_ids.iter().copied())
                    .collect();
                if confirmed.is_empty()
                    || confirmed.len() == graph.num_nodes()
                    || !allows_raw_members(&confirmed)
                {
                    return Ok(None);
                }
            }
            let mut partitions = if let Some(regions) = host_regions {
                regions
            } else {
                let Some(regions) = Self::complete_device_cuts(
                    graph,
                    weights,
                    &mut providers,
                    &offers,
                    build,
                    DeviceCoverPolicy::SuppliedHostCompiler,
                    geometry.needs_cut_proof(),
                )?
                else {
                    if require_complete_cover {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "Host provider '{}' (EpId({})) offered no complete closed cover of the pinned Host remainder; adjust the pins or choose a compatible Host compiler",
                                host.provider.name(),
                                host.ep.0,
                            ),
                        });
                    }
                    return Ok(None);
                };
                regions
            };
            if !prechecked_geometry
                && geometry.needs_cut_proof()
                && assignment
                    .admit_geometry(validate_device_host_cut_shapes(
                        graph,
                        &partitions,
                        offers.iter().map(|offer| offer.claim()),
                    ))?
                    .is_none()
            {
                return Ok(None);
            }
            partitions.extend(offers.iter().map(|offer| {
                compiled_partition(
                    device,
                    Arc::clone(&offer.admission().ports.claim),
                    Some(graph),
                    device_id,
                    |selected| {
                        PartitionExecution::CompiledDevice(
                            selected,
                            DeviceRegionInputs::Admitted(Arc::clone(offer.admission())),
                        )
                    },
                )
            }));
            let mut plan = plan_selected_regions(graph, partitions)?;
            if placement
                .iter()
                .any(|(node, owner)| plan.node_placement.get(node) != Some(owner))
            {
                return Err(SessionError::Internal(
                    "selected Device/Host offers changed a pinned source assignment; supply closed offers that respect every pin".into(),
                ));
            }
            if !StrictDeviceRegionOffer::batch_stream_support(&offers)?
                && let Some(value) = synchronous_device_cut_resident_input(&plan, graph)?
            {
                if require_complete_cover {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: resident_device_stream_requirement(graph, value),
                    });
                }
                tracing::trace!(
                    value = value.0,
                    "declining pinned cover without a Device stream"
                );
                return Ok(None);
            }
            plan.host_model_path = build.model_path.map(Path::to_path_buf);
            plan.retain_host_discovery_context(weights, Some(build.preparation))?;
            plan.pinned_device_host_owner = Some(host.ep);
            Ok(Some(plan))
        };
        if placement.len() == graph.num_nodes() {
            let claims = ports
                .partition_selected_nodes(|index| {
                    placement.get(&view.node_id(index)) == Some(&device.ep)
                })
                .into_iter()
                .map(SourceRegionClaim::from)
                .collect();
            return match confirm(
                claims,
                None,
                (!matches!(assignment, PinnedDeviceHostAssignment::Trial { .. }))
                    .then_some(remaining),
                false,
                &mut confirmed_cuts,
                &mut declined_cuts,
            )? {
                Some(plan) => Ok(visit(plan)?.keep_searching()),
                None => Ok(true),
            };
        }

        let mut keep_searching = true;
        let mut admitted_host_first = false;
        let mut visited_covers = HashSet::new();
        if !matches!(trial_order, DeviceHostTrialOrder::DeviceFirstOnly) {
            #[cfg(test)]
            HOST_FIRST_SPLIT_QUERIES.set(HOST_FIRST_SPLIT_QUERIES.get() + 1);
            // Reserve members without imposing a Device region boundary.
            let pinned_device: Vec<_> = view
                .nodes()
                .map(|index| view.node_id(index))
                .filter(|node| placement.get(node) == Some(&device.ep))
                .collect();
            let retained: Vec<_> = pinned_device.iter().map(std::slice::from_ref).collect();
            let occupied = pinned_device.iter().copied().collect();
            let pinned_host: Vec<_> = view
                .nodes()
                .map(|index| view.node_id(index))
                .filter(|node| placement.get(node) == Some(&host.ep))
                .collect();
            let offers = Self::query_host_cut_offers(graph, weights, host, &retained, build)?;
            visit_pinned_host_cuts(&ports, host, &occupied, &pinned_host, &offers, |regions| {
                if regions.is_empty() {
                    // Empty Host selection would repeat the all-Device proposal.
                    return Ok(true);
                }
                let retained: Vec<_> = regions.iter().map(|part| part.nodes.as_slice()).collect();
                let claims =
                    crate::plugin_provider::propose_remaining_device_regions(&ports, &retained)?;
                if claims.is_empty() {
                    // The all-Host assignment was already offered separately.
                    return Ok(true);
                }
                if regions
                    .iter()
                    .flat_map(|part| part.nodes.iter().copied())
                    .any(|node| !admits_hardware(node, host.ep))
                    || claims
                        .iter()
                        .flat_map(|claim| claim.node_ids.iter().copied())
                        .any(|node| !admits_hardware(node, device.ep))
                {
                    tracing::trace!("declining split remainder outside a hardware profile");
                    return Ok(true);
                }
                if let Some(plan) = confirm(
                    claims,
                    Some(regions),
                    Some(&mut *remaining),
                    false,
                    &mut confirmed_cuts,
                    &mut declined_cuts,
                )? {
                    if matches!(trial_order, DeviceHostTrialOrder::HostThenDevice) {
                        visited_covers.insert(mixed_cover_key(&plan));
                    }
                    let outcome = visit(plan)?;
                    admitted_host_first |= !matches!(outcome, DeviceCoverVisit::Decline);
                    keep_searching = outcome.keep_searching();
                    if !keep_searching {
                        return Ok(false);
                    }
                }
                if *remaining == 0 {
                    tracing::debug!("split remainder exhausted the Device probe budget");
                }
                Ok(*remaining != 0)
            })?;
        }
        let probe_device_first = match trial_order {
            DeviceHostTrialOrder::HostFirst => false,
            DeviceHostTrialOrder::HostThenDevice => !admitted_host_first || reuse_device_offers,
            DeviceHostTrialOrder::DeviceFirstOnly => true,
        };
        if keep_searching && probe_device_first && *remaining > usize::from(!reuse_device_offers) {
            // Pins constrain ownership, not the extent of the Device
            // proposal. A Host-only pin can leave an unpinned Host tail.
            *remaining -= 1;
            #[cfg(test)]
            OPTIONAL_DEVICE_FIRST_PROBES.set(OPTIONAL_DEVICE_FIRST_PROBES.get() + 1);
            let (projection, claims) =
                plugin.source_device_candidates(graph, &resolver, build.model_path)?;
            let overlaps_host_pin = has_host_pins
                && claims.iter().any(|claim| {
                    claim
                        .node_ids
                        .iter()
                        .any(|id| placement.get(id) == Some(&host.ep))
                });
            let requires_device =
                |node| placement.get(&node) == Some(&device.ep) || !admits_hardware(node, host.ep);
            let required_on_device =
                |claim: &SourceRegionClaim| claim.node_ids.iter().copied().any(requires_device);
            let raw_rejection = |claim: &SourceRegionClaim, declined: &HashSet<DeviceRegionKey>| {
                if !declined.is_empty() && declined.contains(&decline_key(claim)) {
                    Some("Device offer already declined exact confirmation".into())
                } else if claim.node_ids.iter().any(|node| {
                    placement.get(node) == Some(&host.ep) || !admits_hardware(*node, device.ep)
                }) {
                    Some("Device offer conflicts with a Host pin or hardware constraint".into())
                } else {
                    // Pinned region placement only admits governed static registrations.
                    crate::plugin_provider::validate_static_device_source_offer(&projection, claim)
                        .err()
                        .map(|error| error.to_string())
                }
            };
            let mut submit_raw = |mut claims: Vec<SourceRegionClaim>,
                                  remaining: &mut usize,
                                  confirmed_cuts: &mut ConfirmedDeviceCuts,
                                  declined_cuts: &mut HashSet<DeviceRegionKey>|
             -> Result<Option<HeterogeneousPlan>> {
                let mut device_nodes =
                    checked_device_proposal_members(&ports, plugin.name(), &claims)?;
                claims.retain(|claim| {
                    if let Some(reason) = raw_rejection(claim, declined_cuts) {
                        tracing::trace!(%reason, "leaving the ineligible Device proposal to Host");
                        // Raw offers are indivisible. Removing a hint does not
                        // authorize a split of its members.
                        for node in &claim.node_ids {
                            device_nodes.remove(node);
                        }
                        false
                    } else {
                        true
                    }
                });
                let needs_probe = |claim: &SourceRegionClaim| {
                    confirmed_cuts.is_empty() || !confirmed_cuts.contains_key(&confirmed_key(claim))
                };
                if claims.iter().filter(|claim| needs_probe(claim)).count() > *remaining {
                    let required = claims
                        .iter()
                        .filter(|claim| needs_probe(claim) && required_on_device(claim))
                        .count();
                    let Some(mut optional) = remaining.checked_sub(required) else {
                        tracing::trace!(
                            required,
                            "required Device offers exceed remaining probe budget"
                        );
                        return Ok(None);
                    };
                    // Preserve provider order among admitted offers, but reserve
                    // enough confirmations for every forced Device assignment.
                    claims.retain(|claim| {
                        if !needs_probe(claim) || required_on_device(claim) {
                            return true;
                        }
                        if optional > 0 {
                            optional -= 1;
                            return true;
                        }
                        for node in &claim.node_ids {
                            device_nodes.remove(node);
                        }
                        false
                    });
                }
                // A full union can leave a Host remainder only when it contains
                // independent offers and at least one declines confirmation.
                if claims.is_empty()
                    || (device_nodes.len() == graph.num_nodes() && claims.len() == 1)
                    || !allows_raw_members(&device_nodes)
                {
                    return Ok(None);
                }
                confirm(
                    claims,
                    None,
                    Some(remaining),
                    true,
                    confirmed_cuts,
                    declined_cuts,
                )
            };
            if let Some(plan) =
                submit_raw(claims, remaining, &mut confirmed_cuts, &mut declined_cuts)?
                && visited_covers.insert(mixed_cover_key(&plan))
            {
                let outcome = visit(plan)?;
                if !matches!(outcome, DeviceCoverVisit::Decline) {
                    return Ok(outcome.keep_searching());
                }
            }
            if overlaps_host_pin && !admitted_host_first && *remaining > 1 {
                let pinned_host: Vec<_> = view
                    .nodes()
                    .map(|index| view.node_id(index))
                    .filter(|node| placement.get(node) == Some(&host.ep))
                    .collect();
                if !pinned_host.is_empty() {
                    // A provider can offer a different cut when the Host
                    // pins are absent. They are reservations, not claims.
                    let retained: Vec<_> = pinned_host.iter().map(std::slice::from_ref).collect();
                    let claims = plugin.source_device_remainder_candidates(
                        graph,
                        &resolver,
                        build.model_path,
                        &retained,
                        crate::plugin_provider::DeviceRemainderBudget {
                            remaining,
                            requires_device: &requires_device,
                            needs_confirmation: &|claim| {
                                (confirmed_cuts.is_empty()
                                    || !confirmed_cuts.contains_key(&confirmed_key(claim)))
                                    && raw_rejection(claim, &declined_cuts).is_none()
                            },
                        },
                    )?;
                    if let Some(plan) =
                        submit_raw(claims, remaining, &mut confirmed_cuts, &mut declined_cuts)?
                        && visited_covers.insert(mixed_cover_key(&plan))
                    {
                        return Ok(visit(plan)?.keep_searching());
                    }
                }
            }
        }
        Ok(keep_searching)
    }

    pub(crate) fn compile_pinned_device_host_cover(
        mut plan: HeterogeneousPlan,
        weights: &Arc<WeightStore>,
        slots: &[ProviderPlacement],
        build: &DeviceBuild<'_>,
    ) -> Result<Self> {
        let stale = || {
            SessionError::Internal(
            "pinned Device/Host cover lost its source, providers or initializer context; replan with the original selected offers"
                .into(),
        )
        };
        let source = plan.legalized_graph.clone().ok_or_else(stale)?;
        let graph = source.as_ref();
        if !plan
            .host_offer_weights
            .as_ref()
            .is_some_and(|owner| owner.ptr_eq(&Arc::downgrade(weights)))
            || plan.host_preparation != Some(build.preparation)
            || plan.host_model_path.as_deref() != build.model_path
        {
            return Err(stale());
        }
        let slot_for = |ep| slots.iter().find(|slot| slot.ep == ep).cloned();
        let device_ep = plan
            .partitions
            .iter()
            .find(|part| part.is_compiled_device())
            .ok_or_else(stale)?
            .ep;
        let device = slot_for(device_ep).ok_or_else(stale)?;
        let host =
            slot_for(plan.pinned_device_host_owner.take().ok_or_else(stale)?).ok_or_else(stale)?;
        let (plugin, device_id, scratch) =
            Self::pinned_device_registration(&device)?.ok_or_else(stale)?;
        if !Arc::ptr_eq(plugin.host_context(), &host.provider) {
            return Err(stale());
        }
        Self::validate_device_host(host.provider.as_ref())?;
        // The first registered provider can be excluded. Bind mappings
        // against the selected publication owner before any Compile.
        let build = DeviceBuild {
            resources: crate::executor::bind_execution_resources(
                host.provider.as_ref(),
                weights,
                build.resources.as_ref(),
            )?,
            shared_weights: build.shared_weights.clone(),
            ..*build
        };
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let mut offers = Vec::new();
        // Keep the chosen graph, cuts, transfer schedule and their order.
        let host_issuer = plan
            .host_execution_provider(host.ep, &host.provider)?
            .clone();
        // Rebind the selected admissions only after checking their issuers.
        for region in &mut plan.partitions {
            if region.ep == device.ep && region.device == device_id {
                region
                    .selected_source_offer(graph, &device.provider)?
                    .ok_or_else(stale)?;
                let PartitionExecution::CompiledDevice(selected, inputs) = &mut region.execution
                else {
                    return Err(stale());
                };
                let DeviceRegionInputs::Admitted(admission) = inputs else {
                    return Err(stale());
                };
                if !Arc::ptr_eq(&selected.claim, &admission.ports.claim) {
                    return Err(stale());
                }
                let slot = DeviceKernelSlot(offers.len());
                offers.push(StrictDeviceRegionOffer::from_selected_admission(
                    plugin,
                    graph,
                    &resolver,
                    Arc::clone(admission),
                ));
                *inputs =
                    DeviceRegionInputs::Bound(slot, Arc::clone(&admission.ports.runtime_inputs));
            } else if matches!(region.execution, PartitionExecution::CompiledHost(_))
                && region.ep == host.ep
            {
                region
                    .selected_source_offer(graph, &host_issuer)?
                    .ok_or_else(stale)?;
            } else {
                return Err(stale());
            }
        }
        // SAFETY: pinned_device_registration proved the governed image
        // certifies repeated Compile, and the original source cuts are closed.
        unsafe {
            Self::compile_planned_cover(
                plan,
                weights,
                &[host.clone(), device.clone()],
                &host.provider,
                device_id,
                DeviceSelection::Batch {
                    offers,
                    automatic: None,
                },
                scratch,
                &build,
            )?
            .ok_or_else(stale)
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The session supplies its existing provider and preparation policies without changing default explicit-cover behavior"
    )]
    pub(crate) unsafe fn build_automatic_for_session(
        source: RegionSource<'_>,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        device: Arc<dyn ExecutionProvider>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
        policy: DeviceCoverPolicy,
        search: DeviceSearch<'_>,
    ) -> Result<Option<Self>> {
        let graph = source.graph();
        let limits = build.limits;
        let model_path = build.model_path;
        let plugin = device
            .as_any()
            .and_then(|provider| provider.downcast_ref::<crate::PluginExecutionProvider>())
            .ok_or_else(|| SessionError::Internal(format!(
                "provider '{}' is not a Native Device plugin; select a compatible governed plugin", device.name(),
            )))?;
        // Host discovery may replace the compiler slot with a private
        // fork. The session's allocation owner remains the supplied Host.
        let (mut providers, device_id) =
            Self::device_cover_providers(host.clone(), device.clone(), plugin, policy)?;
        let geometry = match validate_region_source(graph, &providers, limits)
            .and_then(|()| policy.validate_source(graph, plugin))
        {
            Ok(geometry) => geometry,
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                tracing::trace!(%placement_summary, "declining automatic Device cover");
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let permit_cuts = geometry.permits_cuts(plugin.is_governed_static_device());
        use crate::plugin_provider::{DeviceOffers, WholeDeviceAdmission};
        let previous = if let DeviceSearch::Resume(saved) = &search {
            saved.check(&source, weights, &device, policy, model_path)?;
            Some(*saved)
        } else {
            None
        };
        let rebind = |admission: &Arc<StrictDeviceAdmission>| {
            StrictDeviceRegionOffer::from_selected_admission(
                plugin,
                graph,
                &resolver,
                Arc::clone(admission),
            )
        };
        let retained = previous
            .filter(|_| permit_cuts)
            .and_then(|saved| saved.cuts.as_ref());
        let candidates = match (previous, retained) {
            (Some(saved), Some(cuts)) => DeviceOffers::Cuts {
                whole_decline: EpError::DeviceClaimDeclined(saved.decline.clone()),
                offers: cuts.admissions[..cuts.initial_count]
                    .iter()
                    .map(rebind)
                    .collect(),
                retry: None,
            },
            _ => plugin.automatic_device_offers(
                graph,
                &resolver,
                model_path,
                policy,
                permit_cuts,
                previous.map_or(WholeDeviceAdmission::Probe, |saved| {
                    WholeDeviceAdmission::PreviousDecline(&saved.decline)
                }),
            )?,
        };
        let (offers, partitions, context) = match candidates {
            DeviceOffers::Whole {
                ports,
                kernel,
                context,
            } => (
                DeviceSelection::Complete(ports, kernel),
                Vec::new(),
                context,
            ),
            DeviceOffers::Cuts {
                mut offers,
                whole_decline,
                retry,
            } => {
                let decline = AutomaticDeviceCoverDecline {
                    whole_decline,
                    allow_no_cover: matches!(
                        policy,
                        DeviceCoverPolicy::SuppliedHostCompiler
                            | DeviceCoverPolicy::AllowHostCompilerFork { optional: true, .. }
                    ),
                };
                let mut completion = Self::complete_device_cuts(
                    graph,
                    weights,
                    &mut providers,
                    &offers,
                    build,
                    policy,
                    geometry.needs_cut_proof(),
                )?;
                let initial_count = offers.len();
                if completion.is_none() {
                    // Give the initial cuts the same chance at Host completion
                    // as fresh discovery before introducing narrower remainders.
                    let refined = if let Some(cuts) = retained {
                        cuts.admissions[cuts.initial_count..]
                            .iter()
                            .map(rebind)
                            .collect()
                    } else if let Some(retry) = retry {
                        plugin.refine_automatic_device_remainders(
                            graph, &resolver, model_path, &offers, retry,
                        )?
                    } else {
                        Vec::new()
                    };
                    if !refined.is_empty() {
                        offers.extend(refined);
                        let retry_policy =
                            if matches!(policy, DeviceCoverPolicy::AllowHostCompilerFork { .. })
                                && providers[0].provider.host_region_compiler().is_some()
                            {
                                DeviceCoverPolicy::SuppliedHostCompiler
                            } else {
                                policy
                            };
                        completion = Self::complete_device_cuts(
                            graph,
                            weights,
                            &mut providers,
                            &offers,
                            build,
                            retry_policy,
                            geometry.needs_cut_proof(),
                        )?;
                    }
                }
                if let DeviceSearch::Record(record) = search
                    && let RegionSource::Session(source) = &source
                    && let EpError::DeviceClaimDeclined(reason) = &decline.whole_decline
                {
                    *record = Some(Box::new(OrderedDeviceOffers {
                        source: Arc::downgrade(source),
                        weights: Arc::downgrade(weights),
                        device: Arc::downgrade(&device),
                        slot: policy.device_slot(),
                        model_path: model_path.map(Path::to_path_buf),
                        decline: reason.clone(),
                        cuts: (permit_cuts && matches!(policy, DeviceCoverPolicy::DeviceOnly(_)))
                            .then(|| OrderedCuts {
                                initial_count,
                                admissions: offers
                                    .iter()
                                    .map(|offer| Arc::clone(offer.admission()))
                                    .collect(),
                            }),
                    }));
                }
                let Some(partitions) = completion else {
                    let recovery = if !permit_cuts {
                        "This geometry requires a complete Device program; specialize the source dimensions before selecting cuts or use a compatible whole provider"
                    } else if geometry.needs_cut_proof() {
                        "Keep unresolved shapes private behind fixed cut ports or select a whole provider"
                    } else if matches!(policy, DeviceCoverPolicy::DeviceOnly(_)) {
                        "This candidate cannot use Host completion; select a provider or profile that covers the graph on Device"
                    } else {
                        "Select a provider that covers the graph or configure a compatible Host compiler"
                    };
                    return decline.reject(
                        plugin.name(),
                        &format!("No permitted region cover was found. {recovery}"),
                    );
                };
                if geometry.needs_cut_proof() {
                    match validate_device_host_cut_shapes(
                        graph,
                        &partitions,
                        offers.iter().map(|offer| offer.claim()),
                    ) {
                        Ok(()) => {}
                        Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary,
                        }) => {
                            return decline.reject(plugin.name(), &placement_summary);
                        }
                        Err(error) => return Err(error),
                    }
                }
                (
                    DeviceSelection::Batch {
                        offers,
                        automatic: Some(decline),
                    },
                    partitions,
                    None,
                )
            }
        };
        // SAFETY: only a split uses repeated Compile, certified by the caller.
        let plan = unsafe {
            Self::compile_cover(
                &source,
                weights,
                &providers,
                &host,
                device_id,
                partitions,
                offers,
                scratch_bytes_per_region,
                build,
            )
        }?;
        if plan.is_some()
            && let Some(context) = context
        {
            context.publish(graph, Some(&resolver), model_path)?;
        }
        Ok(plan)
    }

    /// Complete disjoint Device cuts with Host claims only where needed.
    /// An empty Host list is a valid cover. None means the source is uncovered.
    fn complete_device_cuts(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &mut [ProviderPlacement; 2],
        offers: &[crate::plugin_interop::StrictDeviceRegionOffer<'_>],
        build: &DeviceBuild<'_>,
        policy: DeviceCoverPolicy,
        needs_cut_proof: bool,
    ) -> Result<Option<Vec<Partition>>> {
        let occupied: HashSet<_> = offers
            .iter()
            .flat_map(|offer| offer.claim().node_ids.iter().copied())
            .collect();
        if occupied.is_empty() {
            return Ok(None);
        }
        if occupied.len() == graph.num_nodes() {
            return Ok(Some(Vec::new()));
        }
        match policy {
            DeviceCoverPolicy::WholeDevice(_) | DeviceCoverPolicy::DeviceOnly(_) => {
                return Ok(None);
            }
            DeviceCoverPolicy::SuppliedHostCompiler => {}
            DeviceCoverPolicy::AllowHostCompilerFork { .. } => {
                let Some(compiler) = crate::session_build::compiled_host_fallback(
                    &providers[0].provider,
                    weights,
                    build.limits,
                )?
                else {
                    return Ok(None);
                };
                crate::session_build::attach_host_compiler(
                    &compiler,
                    build.shared_weights.as_deref(),
                )?;
                providers[0].provider = compiler;
            }
        }
        let retained_members: Vec<_> = offers
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect();
        let host_offers =
            Self::query_host_cut_offers(graph, weights, &providers[0], &retained_members, build)?;
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let ports = OrtGraphView::new(&view);
        let retained: Vec<_> = offers
            .iter()
            .map(|offer| partition_from_offer(&providers[1], offer.claim().clone()))
            .collect();
        let exact = || {
            host_offers
                .iter()
                .filter(|offer| ports.classify_boundary(offer).is_exact())
        };
        let complete = |selected: &[&SourceRegionClaim]| {
            occupied.len()
                + selected
                    .iter()
                    .map(|claim| claim.node_ids.len())
                    .sum::<usize>()
                == graph.num_nodes()
        };
        let validate_completion = |candidate: &[&SourceRegionClaim]| {
            validate_region_shape_relations(
                graph,
                retained_members
                    .iter()
                    .copied()
                    .chain(candidate.iter().map(|claim| claim.node_ids.as_slice())),
                "selected",
            )
        };
        let mut rejected_shape = false;
        let mut selected = Vec::new();
        if needs_cut_proof {
            let shape_cuts = HostShapeCuts::new(graph);
            let eligible: Vec<_> = exact()
                .filter(|offer| match shape_cuts.validate(offer) {
                    Ok(()) => true,
                    Err(error) => {
                        rejected_shape = true;
                        tracing::trace!(%error, "declining a Host offer for Device completion");
                        false
                    }
                })
                .collect();
            selected = select_closed_host_offers(
                &ports,
                &retained,
                &occupied,
                eligible.into_iter(),
                Some((graph, HostCompletion::ValidateGreedy(&validate_completion))),
            )?;
        }
        if !needs_cut_proof || (rejected_shape && !complete(&selected)) {
            // If no better cut exists, preserve the original complete
            // candidate so the caller can report its precise geometry error.
            let validate_completion = |candidate: &[&SourceRegionClaim]| {
                validate_host_completion(graph, &providers[0], &retained, candidate)
            };
            selected = select_closed_host_offers(
                &ports,
                &retained,
                &occupied,
                exact(),
                Some((graph, HostCompletion::IncompleteOnly(&validate_completion))),
            )?;
        }
        if !complete(&selected) {
            return Ok(None);
        }
        Ok(Some(
            selected
                .into_iter()
                .map(|claim| compiled_host_partition(&providers[0], claim.clone(), None))
                .collect(),
        ))
    }

    fn query_host_cut_offers(
        graph: &Graph,
        weights: &WeightStore,
        host: &ProviderPlacement,
        retained: &[&[NodeId]],
        build: &DeviceBuild<'_>,
    ) -> Result<Vec<SourceRegionClaim>> {
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights);
        require_host_region_compiler(host)?;
        Ok(SourceRegionClaim::query_with_retained_regions(
            host.provider.as_ref(),
            graph,
            &resolver,
            build.model_path,
            retained,
        )?)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The shared build receives the checked source, provider placements, offers, and allocation limits"
    )]
    unsafe fn compile_cover(
        source: &RegionSource<'_>,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement; 2],
        memory_owner: &Arc<dyn ExecutionProvider>,
        device_id: Option<DeviceId>,
        mut partitions: Vec<Partition>,
        selection: DeviceSelection<'_>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
    ) -> Result<Option<Self>> {
        let device_id = match (device_id, &selection) {
            (Some(id), _) => id,
            (None, DeviceSelection::Complete(_, kernel)) => DeviceId::new(
                providers[1].provider.device_type(),
                kernel.registered_device_ordinal().ok_or_else(|| SessionError::Internal(
                    "complete Device program has no registered hardware. Check the plugin's device enumeration".into(),
                ))?,
            ),
            (None, DeviceSelection::Batch { .. }) => return Err(SessionError::Internal(
                "a split Device cover requires an assigned ordinal. Select a governed factory".into(),
            )),
        };
        let source = source.retain();
        let mut bind = |slot: DeviceKernelSlot, ports: &DeviceRegionPorts| {
            partitions.push(compiled_partition(
                &providers[1],
                Arc::clone(&ports.claim),
                Some(&source),
                device_id,
                |selected| {
                    PartitionExecution::CompiledDevice(
                        selected,
                        DeviceRegionInputs::Bound(slot, Arc::clone(&ports.runtime_inputs)),
                    )
                },
            ));
        };
        match &selection {
            DeviceSelection::Complete(ports, _) => bind(DeviceKernelSlot(0), ports),
            DeviceSelection::Batch { offers, .. } => {
                for (index, offer) in offers.iter().enumerate() {
                    bind(DeviceKernelSlot(index), &offer.admission().ports);
                }
            }
        }
        let mut plan = plan_selected_regions(&source, partitions)?;
        plan.host_model_path = build.model_path.map(Path::to_path_buf);
        plan.retain_host_discovery_context(weights, Some(build.preparation))?;
        // SAFETY: the caller certifies repeated Compile on this provider.
        unsafe {
            Self::compile_planned_cover(
                plan,
                weights,
                providers,
                memory_owner,
                device_id,
                selection,
                scratch_bytes_per_region,
                build,
            )
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The selected cover shares the original provider, memory and preparation context"
    )]
    unsafe fn compile_planned_cover(
        plan: HeterogeneousPlan,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement; 2],
        memory_owner: &Arc<dyn ExecutionProvider>,
        device_id: DeviceId,
        selection: DeviceSelection<'_>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
    ) -> Result<Option<Self>> {
        let source = plan.legalized_graph.clone().ok_or_else(|| {
            SessionError::Internal(
                "selected Device cover lost its source graph; repeat placement before compiling"
                    .into(),
            )
        })?;
        let graph = source.as_ref();
        let mut compiled = match selection {
            DeviceSelection::Complete(_, kernel) => vec![kernel],
            DeviceSelection::Batch { offers, automatic } => {
                let provider = providers[1].provider.name();
                let stream_aware = StrictDeviceRegionOffer::batch_stream_support(&offers)?;
                if !stream_aware
                    && let Some(value) = synchronous_device_cut_resident_input(&plan, graph)?
                {
                    let reason = resident_device_stream_requirement(graph, value);
                    let Some(automatic) = automatic else {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: reason,
                        });
                    };
                    return automatic.reject(provider, &reason);
                }
                // SAFETY: the caller certifies repeated Compile on this exact provider.
                unsafe { StrictDeviceRegionOffer::compile_together(offers) }?
            }
        };
        for (index, kernel) in compiled.iter_mut().enumerate() {
            if kernel.registered_device_ordinal() != Some(device_id.index) {
                return Err(SessionError::Internal(format!(
                    "compiled Device region #{index} reported a different Device ordinal ({:?}, expected {}). Select the registered device before compiling",
                    kernel.registered_device_ordinal(),
                    device_id.index
                )));
            }
            if let Some(resources) = &build.resources {
                kernel.bind_device_resources(resources.clone())?;
            }
        }
        RegionPlanBuilder {
            weights,
            providers,
            memory_owner,
            execution_resources: build.resources.clone(),
            log_growing_symbols: build.log_growing_symbols,
            preparation: build.preparation,
            limits: build.limits,
            shared_weights: build.shared_weights.clone(),
        }
        .assemble(
            plan,
            source,
            RegionBindings::CompiledDevice {
                kernels: compiled,
                scratch_bytes: scratch_bytes_per_region,
            },
        )
    }

    fn device_cover_providers(
        host: Arc<dyn ExecutionProvider>,
        device: Arc<dyn ExecutionProvider>,
        plugin: &crate::PluginExecutionProvider,
        policy: DeviceCoverPolicy,
    ) -> Result<([ProviderPlacement; 2], Option<DeviceId>)> {
        let device_id = plugin.region_device(policy)?;
        Self::validate_device_host(host.as_ref())?;
        let host = ProviderPlacement {
            ep: policy.host_slot(),
            provider: host,
        };
        Ok((
            [
                host,
                ProviderPlacement {
                    ep: policy.device_slot(),
                    provider: device,
                },
            ],
            device_id,
        ))
    }

    fn validate_device_host(host: &dyn ExecutionProvider) -> Result<()> {
        if host.device_type() != DeviceType::Cpu || !host.device_id().is_host_accessible() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary:
                    "select a caller-buffer CPU compiler for the Host part of the mixed cover"
                        .into(),
            });
        }
        Ok(())
    }
}

/// An offer as returned by the Host provider queried in a [`HostRegionOffers`] snapshot.
pub struct HostRegionOffer {
    provider: ProviderPlacement,
    claim: Arc<SourceRegionClaim>,
    boundary: SourceBoundary,
}

impl HostRegionOffer {
    fn new(
        provider: &ProviderPlacement,
        claim: SourceRegionClaim,
        ports: &OrtGraphView<'_, '_>,
    ) -> Self {
        Self {
            provider: provider.clone(),
            boundary: ports.classify_boundary(&claim),
            claim: Arc::new(claim),
        }
    }

    pub fn ep(&self) -> EpId {
        self.provider.ep
    }

    pub fn claim(&self) -> &SourceRegionClaim {
        &self.claim
    }
}

/// Discovered Host offers bound to one source graph, initializer store, and
/// the exact configured providers that supplied them.
pub struct HostRegionOffers {
    source: Arc<Graph>,
    weights: Arc<WeightStore>,
    model_path: Option<PathBuf>,
    candidates: Vec<EpCandidate>,
    offers: Vec<HostRegionOffer>,
    limits: OnnxLoadLimits,
    preparation: crate::PreparationOptions,
    // An eagerly queried snapshot must not re-query work reported as unknown.
    required_work_collected: bool,
}

pub(crate) struct HostAssignmentBasis {
    pub independent: HashSet<(EpId, NodeId)>,
    pub uses_fused_pins: bool,
}

pub(crate) enum HostOfferConstraints<'a> {
    /// First discovery can install a compiler on the selected provider's context.
    Resolve {
        control: PlacementControl,
        shared_weights: Option<&'a nxrt_ep_api::SharedWeightSessionGuard>,
    },
    /// The placement planner supplied the eligible compilers.
    Resolved(&'a crate::placement::CoverConstraints<'a>),
    /// Reuse the original issuers and reserve even the partial pins.
    RetryPartialPins(&'a crate::placement::CoverConstraints<'a>),
}

pub(crate) struct HostCoverSearchPolicy<'a> {
    pub allow_split: bool,
    pub reserved_whole_owners: &'a BTreeSet<EpId>,
    /// Keep the first admitted cover without requesting optional work estimates.
    pub priority_only: bool,
}

#[derive(Default)]
struct HostCoverSearchProgress {
    found_complete_cover: bool,
    reached_resource_admission: bool,
}

type HostWorkCache = HashMap<(EpId, *const SourceRegionClaim), Option<Arc<[KernelStructure]>>>;
type HostInvocationKey<'a> = (&'a [NodeId], &'a [ValueId], &'a [ValueId]);

fn host_invocation_key(claim: &SourceRegionClaim) -> HostInvocationKey<'_> {
    (&claim.node_ids, &claim.input_values, &claim.output_values)
}

fn host_search_offer_key(
    claim: &SourceRegionClaim,
) -> (HostInvocationKey<'_>, Option<&[KernelStructure]>) {
    (host_invocation_key(claim), claim.lowered_work.as_deref())
}

struct RankedHostCover {
    plan: HeterogeneousPlan,
    cost: LoweredCoverCost,
    selected_by_cost: bool,
}

impl RankedHostCover {
    fn comparable_time(&self) -> Option<std::time::Duration> {
        self.cost.comparable_time()
    }
}

/// An admitted Host cover and the exact source, weights and providers that
/// issued its offers. Its execution plan is inspectable but not mutable.
pub struct SelectedHostCover {
    plan: HeterogeneousPlan,
    cost: LoweredCoverCost,
    selected_by_cost: bool,
    weights: Arc<WeightStore>,
    providers: Vec<ProviderPlacement>,
    limits: OnnxLoadLimits,
}

impl std::fmt::Debug for SelectedHostCover {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SelectedHostCover")
            .field("partitions", &self.plan.partitions.len())
            .field("transfers", &self.plan.transfers.len())
            .finish_non_exhaustive()
    }
}

impl SelectedHostCover {
    pub fn plan(&self) -> &HeterogeneousPlan {
        &self.plan
    }

    /// Cost of the selected lowered work and planned boundary copies, not
    /// measured latency or admitted storage. Unknown work or rates return
    /// `None`; lower bounds are retained but cannot displace priority.
    pub fn estimated_cost(&self) -> Option<Cost> {
        self.cost.total
    }

    /// The region and copy estimates used for comparison, in plan order.
    /// Inspecting the breakdown does not query providers or reprice the cover.
    pub fn cost_breakdown(&self) -> &LoweredCoverCost {
        &self.cost
    }

    pub(crate) fn into_costed_plan(self) -> (HeterogeneousPlan, LoweredCoverCost, bool) {
        (self.plan, self.cost, self.selected_by_cost)
    }

    /// Compile the selected offers once into a reusable Native session.
    /// The caller has already admitted the cover's resources. The compiled
    /// regions keep their original source ports and discovery's rewrite policy.
    /// The session uses the graph's I/O metadata and default runtime settings;
    /// model-container metadata is not part of an offer snapshot.
    /// The first selected provider in candidate order owns Host allocations.
    /// Only a forwarding-only graph needs a separate CPU allocation owner.
    /// Use `InferenceSession::run` or `run_host_inputs`. Persistent bindings and
    /// capture remain unavailable on this path.
    pub fn into_session(self) -> Result<crate::InferenceSession> {
        self.build_session(None, None)
    }

    /// Compile the selected cover using an already prepared resource envelope.
    /// Every chosen provider must belong to its domain. The first chosen
    /// provider in candidate order also owns session-level Host allocations,
    /// including byte-backed copies for forwarded and repeated outputs.
    /// An empty cover has no selected allocation owner and cannot use a scope.
    pub fn into_session_with_resources(
        self,
        resources: Arc<nxrt_ep_api::resources::ExecutionResources>,
    ) -> Result<crate::InferenceSession> {
        self.build_session(Some(resources), None)
    }

    pub(super) fn build_session(
        self,
        resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    ) -> Result<crate::InferenceSession> {
        let source = self.plan.legalized_graph.as_ref().cloned().ok_or_else(|| {
            SessionError::Internal(
                "selected Host cover has no source snapshot; discover and select the offers again"
                    .into(),
            )
        })?;
        let execution = crate::session_build::build_selected_cover(
            self.plan,
            &source,
            &self.weights,
            &self.providers,
            &self.limits,
            resources,
            shared_weights.clone(),
        )?;
        let mut session = crate::InferenceSession::from_region_plan(execution);
        session.shared_weights = shared_weights;
        session.lowered_cover_cost = Some(self.cost);
        Ok(session)
    }
}

impl HostRegionOffers {
    /// Discover candidates' offers without compiling. Keep unseeded offers
    /// and ask for residual offers when a candidate's region crosses the
    /// preferred higher-priority cut. An eligible Host provider can install
    /// its own compiling fork on the original execution context; the snapshot
    /// retains that fork for pricing and compilation. An optional model path
    /// must be absolute so discovery and compilation resolve the same artifacts.
    /// Graphs with private control-flow bodies return only exact whole-graph
    /// offers, with no residual queries.
    pub fn query(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        Self::query_with_control(
            graph,
            weights,
            model_path,
            candidates,
            limits,
            PlacementControl::default(),
        )
    }

    /// Discover offers around preferred cuts that respect the active hard
    /// placement controls. Excluded providers are not queried, and an offer
    /// that disagrees with a pin cannot become a retained cut. A compatible
    /// residual of such an offer may still be discovered.
    /// Pins select top-level source nodes, not nodes inside private bodies.
    /// For graphs with private control-flow bodies, all selected pins must
    /// agree on one provider because offers cover the whole graph.
    ///
    /// Use the same controls when comparing the resulting covers. Discovery
    /// does not authorize or compile any cover. Admit memory separately.
    /// Non-default latency or KV preferences require a fixed assignment
    /// (all nodes pinned or one allowed provider).
    pub fn query_with_control(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        control: PlacementControl,
    ) -> Result<Self> {
        Self::query_for_preparation(
            graph,
            weights,
            model_path,
            candidates,
            limits,
            control,
            crate::PreparationOptions::Fixed,
        )
    }

    pub(super) fn query_for_preparation(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        control: PlacementControl,
        preparation: crate::PreparationOptions,
    ) -> Result<Self> {
        let mut offers = Self::query_for_providers(
            Arc::new(graph.clone()),
            weights,
            model_path,
            candidates,
            limits,
            HostOfferConstraints::Resolve {
                control,
                shared_weights: None,
            },
            preparation,
            |_, _| true,
        )?;
        offers.populate_required_work()?;
        Ok(offers)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Discovery binds source, candidates, and preparation; a fixed assignment can omit providers that own no nodes"
    )]
    pub(crate) fn query_for_providers(
        source: Arc<Graph>,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        mut candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        constraints: HostOfferConstraints<'_>,
        preparation: crate::PreparationOptions,
        admits_members: impl Fn(EpId, &[NodeId]) -> bool,
    ) -> Result<Self> {
        validate_host_offer_path(model_path)?;
        let providers: Vec<_> = candidates
            .iter()
            .map(|candidate| ProviderPlacement {
                ep: candidate.ep,
                provider: candidate.provider.clone(),
            })
            .collect();
        let whole_graph_nodes = if source.subgraphs().is_empty() {
            validate_source_for_host_regions(&source, &providers, limits)?;
            None
        } else {
            validate_source_for_whole_host_region(&source, &providers, limits)?;
            // The installed compiler can have a larger budget than its
            // caller. Audit the complete tree before querying any issuer.
            validate_portable_host_calls(&source, limits)?;
            Some(source.nodes().keys().collect::<Vec<_>>())
        };
        let admission_nodes = whole_graph_nodes.as_deref().unwrap_or_default();
        let planner;
        let resolved;
        let (constraints, shared_weights, retry) = match constraints {
            HostOfferConstraints::Resolve {
                control,
                shared_weights,
            } => {
                planner = PlacementPlanner::new(candidates.clone()).with_control(control);
                resolved = planner.host_cover_constraints(&source)?;
                (&resolved, shared_weights, false)
            }
            HostOfferConstraints::Resolved(constraints) => (constraints, None, false),
            HostOfferConstraints::RetryPartialPins(constraints) => (constraints, None, true),
        };
        let reserve_pins = retry || constraints.pins_cover_source(source.num_nodes());
        let cache = source_view_cache(&source)?;
        let view = nxrt_ir::GraphView::new(&source, &cache);
        let ports = OrtGraphView::new(&view);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let shape_cuts = std::cell::OnceCell::new();
        let mut offers = Vec::new();
        let mut preferred = Vec::<Partition>::new();
        let mut occupied = HashSet::new();
        for (mut provider, candidate) in providers.into_iter().zip(&mut candidates) {
            if !admits_members(provider.ep, admission_nodes)
                || constraints
                    .region_violation(provider.ep, admission_nodes)
                    .is_some()
            {
                continue;
            }
            if provider.provider.device_id().is_host_accessible()
                && provider.provider.host_region_compiler().is_none()
                && let Some(fork) = crate::session_build::compiled_host_fallback(
                    &provider.provider,
                    &weights,
                    limits,
                )?
            {
                candidate.provider = fork.clone();
                provider.provider = fork;
            }
            require_host_region_compiler(&provider)?;
            crate::session_build::attach_host_compiler(&provider.provider, shared_weights)?;
            let mut claims = SourceRegionClaim::query(
                provider.provider.as_ref(),
                &source,
                &resolver,
                model_path,
            )?;
            if whole_graph_nodes.is_some() {
                offers.extend(
                    claims
                        .into_iter()
                        .filter(|claim| claim.node_ids.len() == source.num_nodes())
                        .map(|claim| HostRegionOffer::new(&provider, claim, &ports))
                        .filter(|offer| offer.boundary == SourceBoundary::ExactWhole),
                );
                continue;
            }
            let retain_hints = !provider.provider.requires_exclusive_graph_claim()
                && occupied.len() < source.num_nodes();
            let mut pinned_elsewhere: Vec<_> = if retain_hints && reserve_pins {
                constraints
                    .nodes_pinned_elsewhere(provider.ep)
                    .filter(|id| !occupied.contains(id))
                    .collect()
            } else {
                Vec::new()
            };
            pinned_elsewhere.sort_unstable();
            let mut unavailable = Cow::Borrowed(&occupied);
            if !pinned_elsewhere.is_empty() {
                unavailable
                    .to_mut()
                    .extend(pinned_elsewhere.iter().copied());
            }
            let crosses_preferred = retain_hints
                && !occupied.is_empty()
                && claims.iter().any(|claim| {
                    claim.node_ids.iter().any(|id| occupied.contains(id))
                        && claim.node_ids.iter().any(|id| !occupied.contains(id))
                });
            let uncovered_pins = !crosses_preferred
                && retain_hints
                && reserve_pins
                && !unavailable.is_empty()
                && unavailable.len() < source.num_nodes()
                && {
                    let mut covered = unavailable.as_ref().clone();
                    for claim in &claims {
                        if claim.node_ids.iter().all(|id| !unavailable.contains(id))
                            && ports.classify_boundary(claim).is_closed()
                            && admits_members(provider.ep, &claim.node_ids)
                            && constraints
                                .region_violation(provider.ep, &claim.node_ids)
                                .is_none()
                            && shape_cuts
                                .get_or_init(|| HostShapeCuts::new(&source))
                                .validate(claim)
                                .is_ok()
                        {
                            covered.extend(claim.node_ids.iter().copied());
                        }
                    }
                    covered.len() < source.num_nodes()
                };
            if crosses_preferred || uncovered_pins {
                // Reserve pins as source singletons, not as executable offers
                // or requirements that the other providers fuse them together.
                let mut retained: Vec<_> =
                    preferred.iter().map(|part| part.nodes.as_slice()).collect();
                retained.extend(pinned_elsewhere.iter().map(std::slice::from_ref));
                let mut residual = SourceRegionClaim::query_with_retained_regions(
                    provider.provider.as_ref(),
                    &source,
                    &resolver,
                    model_path,
                    &retained,
                )?;
                let key = |claim: &SourceRegionClaim| {
                    let mut members = claim.node_ids.clone();
                    members.sort_unstable_by_key(|id| id.0);
                    (
                        members,
                        claim.input_values.clone(),
                        claim.output_values.clone(),
                    )
                };
                let mut issued = HashMap::<_, (Vec<NodeId>, HashSet<_>)>::new();
                let priced = preparation == crate::PreparationOptions::Fixed;
                for claim in &claims {
                    let (invocation, estimates) = issued
                        .entry(key(claim))
                        .or_insert_with(|| (claim.node_ids.clone(), HashSet::new()));
                    if priced && *invocation == claim.node_ids {
                        estimates.extend(claim.lowered_work.iter().cloned());
                    }
                }
                residual.retain(|claim| {
                    if claim.node_ids.iter().any(|id| unavailable.contains(id)) {
                        return false;
                    }
                    match issued.entry(key(claim)) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert((
                                claim.node_ids.clone(),
                                claim
                                    .lowered_work
                                    .iter()
                                    .filter(|_| priced)
                                    .cloned()
                                    .collect(),
                            ));
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(mut entry) => {
                            let (invocation, estimates) = entry.get_mut();
                            // Retain the first invocation for this geometry.
                            // Different known prices are useful; neither a
                            // reordered invocation nor an unknown repeat is.
                            priced
                                && *invocation == claim.node_ids
                                && claim
                                    .lowered_work
                                    .as_ref()
                                    .is_some_and(|work| estimates.insert(Arc::clone(work)))
                        }
                    }
                });
                claims.extend(residual);
            }
            // An incompatible offer can request residual discovery but can
            // never be retained as a hint or need a lowered-work estimate.
            let start = offers.len();
            offers.extend(
                claims
                    .into_iter()
                    .filter(|claim| admits_members(provider.ep, &claim.node_ids))
                    .map(|claim| HostRegionOffer::new(&provider, claim, &ports)),
            );
            if retain_hints {
                let hints = offers[start..].iter().filter_map(|offer| {
                    let claim = offer.claim();
                    if !offer.boundary.is_closed()
                        || constraints.region_violation(provider.ep, &claim.node_ids).is_some()
                    {
                        return None;
                    }
                    if let Err(error) = shape_cuts
                        .get_or_init(|| HostShapeCuts::new(&source))
                        .validate(claim)
                    {
                        tracing::trace!(provider = provider.provider.name(), %error, "not retaining a Host discovery hint");
                        return None;
                    }
                    Some(claim)
                });
                for claim in select_closed_host_offers(&ports, &preferred, &occupied, hints, None)?
                {
                    occupied.extend(claim.node_ids.iter().copied());
                    preferred.push(compiled_host_partition(&provider, claim.clone(), None));
                }
            }
        }
        Ok(Self {
            source,
            weights,
            model_path: model_path.map(Path::to_path_buf),
            candidates,
            offers,
            limits: *limits,
            preparation,
            required_work_collected: false,
        })
    }

    fn retry_around_partial_pins(
        &self,
        constraints: &crate::placement::CoverConstraints<'_>,
        admits_members: impl Fn(EpId, &[NodeId]) -> bool,
    ) -> Result<Self> {
        Self::query_for_providers(
            self.source.clone(),
            self.weights.clone(),
            self.model_path.as_deref(),
            self.candidates.clone(),
            &self.limits,
            HostOfferConstraints::RetryPartialPins(constraints),
            self.preparation,
            admits_members,
        )
    }

    fn populate_required_work(&mut self) -> Result<()> {
        if self.preparation == crate::PreparationOptions::Fixed {
            for offer in &mut self.offers {
                if offer.boundary.is_closed()
                    && offer.claim.lowered_work.is_none()
                    && validate_host_region_ports(
                        &self.source,
                        offer
                            .claim
                            .input_values
                            .iter()
                            .chain(&offer.claim.output_values)
                            .copied(),
                    )
                    .is_ok()
                {
                    let compiler = require_host_region_compiler(&offer.provider)?;
                    let work = compiler.required_host_work(&self.source, &offer.claim)?;
                    Arc::make_mut(&mut offer.claim).lowered_work = work;
                }
            }
        }
        self.required_work_collected = true;
        Ok(())
    }

    pub fn offers(&self) -> &[HostRegionOffer] {
        &self.offers
    }

    /// Drop partial offers from whole-program owners and return owners without a valid offer.
    pub(crate) fn retain_exact_whole_offers(&mut self, owners: &BTreeSet<EpId>) -> BTreeSet<EpId> {
        let shape_cuts = HostShapeCuts::new(&self.source);
        let mut missing = owners.clone();
        self.offers.retain(|offer| {
            let ep = offer.ep();
            if !owners.contains(&ep) {
                return true;
            }
            let admitted = offer.boundary == SourceBoundary::ExactWhole
                && shape_cuts.validate(&offer.claim).is_ok();
            if admitted {
                missing.remove(&ep);
            }
            admitted
        });
        missing
    }

    /// Keep a schedulable baseline for pinned nodes while allowing every
    /// unpinned node to be assigned independently. Pinned offers may be fused
    /// but must not consume any work whose owner is still open.
    pub(crate) fn independent_node_offers(
        &self,
        pinned: &HashMap<NodeId, (EpId, String)>,
    ) -> Result<Option<HostAssignmentBasis>> {
        let shape_cuts = HostShapeCuts::new(&self.source);
        let independent: HashSet<_> = self
            .offers
            .iter()
            .filter_map(|offer| {
                let [node] = offer.claim.node_ids.as_slice() else {
                    return None;
                };
                (offer.boundary.is_closed() && shape_cuts.validate(&offer.claim).is_ok())
                    .then_some((offer.ep(), *node))
            })
            .collect();
        if pinned
            .iter()
            .all(|(&node, &(ep, _))| independent.contains(&(ep, node)))
        {
            return Ok(Some(HostAssignmentBasis {
                independent,
                uses_fused_pins: false,
            }));
        }

        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in &self.offers {
            let claim = offer.claim.as_ref();
            if offer.boundary.is_closed()
                && claim
                    .node_ids
                    .iter()
                    .all(|id| pinned.get(id).is_some_and(|(ep, _)| *ep == offer.ep()))
                && shape_cuts.validate(claim).is_ok()
                && seen.insert((offer.ep(), host_invocation_key(claim)))
            {
                for &node in &claim.node_ids {
                    by_node.entry(node).or_default().push(claim);
                }
            }
        }
        if pinned.keys().any(|node| !by_node.contains_key(node)) {
            return Ok(None);
        }
        let nodes: Vec<_> = self
            .source
            .topological_order()?
            .into_iter()
            .filter(|node| pinned.contains_key(node))
            .collect();
        let cache = source_view_cache(&self.source)?;
        let view = nxrt_ir::GraphView::new(&self.source, &cache);
        let ports = OrtGraphView::new(&view);
        let mut covered = false;
        visit_disjoint_covers(
            &nodes,
            &by_node,
            |offer| &offer.node_ids,
            |_, _| true,
            |selected| {
                covered = ports.source_regions_are_schedulable(
                    selected.iter().map(|offer| offer.node_ids.as_slice()),
                );
                Ok(!covered)
            },
        )?;
        Ok(covered.then_some(HostAssignmentBasis {
            independent,
            uses_fused_pins: true,
        }))
    }

    /// Choose among complete covers of this snapshot's offers in priority
    /// order, without rediscovery or compilation. Apply pins, exclusions, and
    /// exclusivity to whole covers, without splitting any offers. The caller
    /// must first admit memory and residency for each alternative. Partial,
    /// overlapping, or unschedulable covers are errors, never filled with leaves.
    /// The result retains the providers and initializer store used for discovery.
    ///
    /// An alternative displaces the current winner only when both estimates
    /// are complete and it is strictly faster. Keep priority when estimates
    /// are unknown, lower bounds, or tied.
    pub fn plan<'a>(
        &'a self,
        covers: impl IntoIterator<Item = Vec<&'a HostRegionOffer>>,
        model: PlacementCostModel,
        control: PlacementControl,
    ) -> Result<SelectedHostCover> {
        let issued: HashSet<_> = self.offers.iter().map(std::ptr::from_ref).collect();
        let planner = PlacementPlanner::new(self.candidates.clone())
            .with_cost_model(model)
            .with_control(control);
        let constraints = planner.host_cover_constraints(&self.source)?;
        let mut best = None;
        let mut first_decline = None;
        for (index, selected) in covers.into_iter().enumerate() {
            let mut regions = Vec::with_capacity(selected.len());
            for offer in selected {
                if !issued.contains(&std::ptr::from_ref(offer)) {
                    return Err(SessionError::Internal(format!(
                        "Host cover alternative #{index} uses an offer from a different discovery snapshot; build the cover from this query's offers",
                    )));
                }
                regions.push(compiled_host_partition(
                    &offer.provider,
                    offer.claim.clone(),
                    Some(&self.source),
                ));
            }
            let context = |source| SessionError::HostCoverAlternative {
                index,
                source: Box::new(source),
            };
            let candidate = plan_selected_regions(&self.source, regions).map_err(context)?;
            let provider = |ep| self.candidate_provider(ep);
            if let Some(reason) = constraints
                .violation(&candidate)
                .or_else(|| host_exclusive_conflict(&candidate.partitions, provider))
            {
                if first_decline.is_none() {
                    first_decline = Some((index, reason));
                }
                continue;
            }
            let mut candidate =
                finalize_host_cover(&self.source, candidate, provider).map_err(context)?;
            candidate.host_preparation = Some(self.preparation);
            self.consider_cover(&planner, &mut best, candidate)
                .map_err(context)?;
        }
        let selected = best.ok_or_else(|| match first_decline {
            Some((index, reason)) => SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "no complete Host cover satisfies the placement constraints; alternative #{index}: {reason}. Supply compatible whole offers or relax the constraints"
                ),
            },
            None => SessionError::Internal(
                "Host cover comparison requires at least one complete cover in provider priority order".into(),
            ),
        })?;
        Ok(self.bind_plan(selected))
    }

    /// Search this snapshot for complete covers, keeping each offer intact.
    /// At each uncovered source node, try offers in provider and discovery
    /// order. Search allows one trial per source node plus a bounded number
    /// of additional trials, including overlapping offers. A result is not a
    /// proof of global optimality. A first admitted cover with unknown or
    /// lower-bound cost ends the search because priority cannot be displaced.
    ///
    /// `admit_resources` checks memory and residency on a complete plan before
    /// it is priced. It must not compile, mutate providers, or reserve resources
    /// for an alternative. Cloning a candidate does not make it executable.
    /// `false` declines that cover. If the search finds no
    /// admitted cover, select explicit covers or adjust the policy.
    pub fn search(
        &self,
        model: PlacementCostModel,
        control: PlacementControl,
        admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        self.search_with_policy(model, control, true, false, admit_resources)
    }

    pub(super) fn search_with_policy(
        &self,
        model: PlacementCostModel,
        control: PlacementControl,
        allow_split: bool,
        retry_partial_pins: bool,
        admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let planner = PlacementPlanner::new(self.candidates.clone())
            .with_cost_model(model)
            .with_control(control);
        let constraints = planner.host_cover_constraints(&self.source)?;
        let reserved_whole_owners = if allow_split {
            BTreeSet::new()
        } else {
            self.candidates
                .iter()
                .map(|candidate| candidate.ep)
                .collect()
        };
        self.search_with_recovery(
            &planner,
            &constraints,
            HostCoverSearchPolicy {
                allow_split,
                reserved_whole_owners: &reserved_whole_owners,
                priority_only: false,
            },
            retry_partial_pins.then_some(|_, _: &[NodeId]| true),
            |_| true,
            admit_resources,
        )
    }

    pub(crate) fn search_with_recovery(
        &self,
        planner: &PlacementPlanner,
        constraints: &crate::placement::CoverConstraints<'_>,
        policy: HostCoverSearchPolicy<'_>,
        recovery_membership: Option<impl Fn(EpId, &[NodeId]) -> bool>,
        mut fits_modeled_budget: impl FnMut(&HeterogeneousPlan) -> bool,
        mut admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let mut search = |offers: &Self, progress: &mut HostCoverSearchProgress| {
            offers.search_with_constraints(planner, constraints, &policy, |plan| {
                progress.found_complete_cover = true;
                if !fits_modeled_budget(plan) {
                    return Ok(false);
                }
                progress.reached_resource_admission = true;
                admit_resources(plan)
            })
        };
        let mut initial = HostCoverSearchProgress::default();
        let selected = search(self, &mut initial);
        let Some(admits_members) = recovery_membership.filter(|_| {
            policy.allow_split
                && !initial.reached_resource_admission
                && self.source.subgraphs().is_empty()
                && constraints.has_partial_pins(self.source.num_nodes())
                && matches!(
                    &selected,
                    Err(SessionError::HeterogeneousExecutionUnsupported { .. })
                )
        }) else {
            return selected;
        };
        let refined = self.retry_around_partial_pins(constraints, admits_members)?;
        let mut recovery = HostCoverSearchProgress::default();
        let retried = search(&refined, &mut recovery);
        // Keep the original mismatch if rediscovery finds no cover either.
        if !recovery.found_complete_cover
            && matches!(
                &retried,
                Err(SessionError::HeterogeneousExecutionUnsupported { .. })
            )
        {
            selected
        } else {
            retried
        }
    }

    fn search_with_constraints(
        &self,
        planner: &PlacementPlanner,
        constraints: &crate::placement::CoverConstraints<'_>,
        policy: &HostCoverSearchPolicy<'_>,
        mut admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let HostCoverSearchPolicy {
            allow_split,
            reserved_whole_owners,
            priority_only,
        } = *policy;
        let cache = source_view_cache(&self.source)?;
        let view = nxrt_ir::GraphView::new(&self.source, &cache);
        let ports = OrtGraphView::new(&view);
        let nodes = self.source.topological_order()?;
        let compare_work = !priority_only && self.preparation == crate::PreparationOptions::Fixed;
        let shape_cuts = std::cell::LazyCell::new(|| HostShapeCuts::new(&self.source));
        let mut geometry = HashMap::new();
        let mut rejected_geometry = HashMap::new();
        let mut first_geometry_decline = None;
        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in &self.offers {
            if constraints
                .region_violation(offer.ep(), &offer.claim.node_ids)
                .is_some()
                || !offer.boundary.is_closed()
            {
                continue;
            }
            let invocation = host_invocation_key(&offer.claim);
            // Geometry belongs to the source cut, not its provider or work estimate.
            let compatible = *match geometry.entry(invocation) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(match shape_cuts.validate(&offer.claim) {
                        Ok(()) => true,
                        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                            tracing::trace!(%placement_summary, "declining Host cut before cover search");
                            let detail = Arc::<str>::from(placement_summary);
                            first_geometry_decline.get_or_insert_with(|| Arc::clone(&detail));
                            for &node in &offer.claim.node_ids {
                                rejected_geometry.entry(node).or_insert_with(|| Arc::clone(&detail));
                            }
                            false
                        }
                        Err(error) => return Err(error),
                    })
                }
            };
            if !compatible {
                continue;
            }
            // Only comparable work distinguishes reports for the same
            // ordered invocation. Keep the original claim either way.
            let key = (
                invocation,
                compare_work
                    .then_some(offer.claim.lowered_work.as_deref())
                    .flatten(),
            );
            if !seen.insert((offer.ep(), key)) {
                continue;
            }
            for &node in &offer.claim.node_ids {
                by_node.entry(node).or_default().push(offer);
            }
        }
        if let Some(node) = nodes.iter().find(|node| !by_node.contains_key(node)) {
            let op = self.source.node(*node);
            let domain = if op.is_default_domain() {
                "ai.onnx"
            } else {
                op.domain()
            };
            let pin = constraints
                .pinned_owner(*node)
                .map_or_else(String::new, |ep| format!(" pinned to EpId({})", ep.0));
            let detail = rejected_geometry
                .get(node)
                .map_or_else(String::new, |reason| {
                    format!(" Rejected boundary: {reason}")
                });
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "no compatible closed Host offer covers source node #{} ({domain}::{}){pin}; supply a provider offer with its complete boundary or relax placement constraints.{detail}",
                    node.0, op.op_type,
                ),
            });
        }
        let mut best = None;
        let mut first_decline = None;
        let exclusive: HashMap<_, _> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.provider.requires_exclusive_graph_claim())
            .map(|candidate| (candidate.ep, candidate.provider.as_ref()))
            .collect();
        let mut exclusive_decline = None;
        let mut blocked_split = false;
        let mut resource_decline = false;
        let mut work_cache = HostWorkCache::new();
        let mut evaluate = |selected: &[&HostRegionOffer]| {
            if !ports.source_regions_are_schedulable(
                selected.iter().map(|offer| offer.claim.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            let regions = selected
                .iter()
                .map(|offer| {
                    compiled_host_partition(
                        &offer.provider,
                        offer.claim.clone(),
                        Some(&self.source),
                    )
                })
                .collect();
            let mut candidate = match self.finalize_cover(regions) {
                Ok(candidate) => candidate,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining a complete Host cover");
                    first_decline.get_or_insert(placement_summary);
                    return Ok(true);
                }
                Err(error) => return Err(error),
            };
            if admit_resources(&candidate)? {
                if compare_work && !self.required_work_collected {
                    self.collect_admitted_work(&mut candidate, &mut work_cache)?;
                }
                self.consider_cover(planner, &mut best, candidate)?;
            } else {
                resource_decline = true;
            }
            // Priority-only results and unpriced or lower-bound winners
            // cannot be displaced.
            Ok(best
                .as_ref()
                .is_none_or(|winner| !priority_only && winner.comparable_time().is_some()))
        };
        let mut reached_whole_owners = HashSet::new();
        let limit_reached = visit_disjoint_covers(
            &nodes,
            &by_node,
            |offer| &offer.claim.node_ids,
            |selected, next| {
                // An exclusive provider can join only a prefix it already owns.
                let Some(first) = selected.first() else {
                    return true;
                };
                if first.ep() == next.ep() {
                    return true;
                }
                if !allow_split {
                    blocked_split = true;
                    return false;
                }
                for ep in [first.ep(), next.ep()] {
                    if let Some(provider) = exclusive.get(&ep) {
                        exclusive_decline
                            .get_or_insert_with(|| host_exclusive_conflict_reason(ep, *provider));
                        return false;
                    }
                }
                true
            },
            |selected| {
                if let [offer] = selected
                    && reserved_whole_owners.contains(&offer.ep())
                    && offer.boundary == SourceBoundary::ExactWhole
                {
                    reached_whole_owners.insert(offer.ep());
                }
                evaluate(selected)
            },
        )?;
        if limit_reached {
            tracing::debug!(
                source_nodes = nodes.len(),
                "Host cover search reached its trial limit"
            );
            // A large subtree must not use up the opportunity to price at
            // least one reserved exact whole offer per owner.
            if let Some(first) = nodes.first() {
                for &offer in &by_node[first] {
                    if !reserved_whole_owners.contains(&offer.ep())
                        || reached_whole_owners.contains(&offer.ep())
                        || offer.boundary != SourceBoundary::ExactWhole
                    {
                        continue;
                    }
                    reached_whole_owners.insert(offer.ep());
                    if !evaluate(&[offer])? {
                        break;
                    }
                }
            }
        }
        best.map(|selected| self.bind_plan(selected)).ok_or_else(|| {
            let reason = if limit_reached { "within its trial limit" } else { "from the available offers" };
            let detail = first_decline.or(exclusive_decline)
                .or_else(|| blocked_split.then(|| "NXRT_HETERO=0 forbids mixed covers; allow heterogeneous placement or select a whole Host cover".into()))
                .or_else(|| resource_decline.then(|| "a complete Host cover did not meet the resource constraints; adjust memory ceilings or resource admission".into()))
                .or_else(|| first_geometry_decline.map(|reason| reason.to_string()))
                .map_or_else(String::new, |reason| format!(" Incompatible offers: {reason}."));
            SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host cover search found no complete schedulable, resource-admitted cover {reason}; supply explicit covers or relax placement constraints.{detail}"
                ),
            }
        })
    }

    fn collect_admitted_work(
        &self,
        plan: &mut HeterogeneousPlan,
        cache: &mut HostWorkCache,
    ) -> Result<()> {
        for region in &mut plan.partitions {
            let PartitionExecution::CompiledHost(offer) = &mut region.execution else {
                return Err(SessionError::Internal(
                    "Host cover work estimation received a region without a selected Host offer; rebuild the cover from its discovery snapshot".into(),
                ));
            };
            if offer.claim.lowered_work.is_some() {
                continue;
            }
            // The snapshot owns the issued claim throughout the search. Its
            // identity survives topological reordering and repeated covers.
            let key = (offer.ep, Arc::as_ptr(&offer.claim));
            let work = match cache.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(offer.required_host_work(&self.source)?)
                }
            };
            if let Some(work) = work {
                Arc::make_mut(&mut offer.claim).lowered_work = Some(Arc::clone(work));
            }
        }
        Ok(())
    }

    fn finalize_cover(&self, regions: Vec<Partition>) -> Result<HeterogeneousPlan> {
        let mut plan = plan_host_cover(Arc::clone(&self.source), regions, |ep| {
            self.candidate_provider(ep)
        })?;
        plan.host_preparation = Some(self.preparation);
        Ok(plan)
    }

    fn candidate_provider(&self, ep: EpId) -> Option<&Arc<dyn ExecutionProvider>> {
        self.candidates
            .iter()
            .find(|candidate| candidate.ep == ep)
            .map(|candidate| &candidate.provider)
    }

    fn consider_cover(
        &self,
        planner: &PlacementPlanner,
        best: &mut Option<RankedHostCover>,
        candidate: HeterogeneousPlan,
    ) -> Result<()> {
        if best
            .as_ref()
            .is_some_and(|winner| winner.comparable_time().is_none())
        {
            return Ok(());
        }
        let cost = planner.lowered_cover_cost_for_candidates(
            &self.source,
            &candidate,
            &self.candidates,
        )?;
        if best
            .as_ref()
            .is_none_or(|winner| cost.is_cheaper_than(&winner.cost))
        {
            *best = Some(RankedHostCover {
                plan: candidate,
                cost,
                selected_by_cost: best.is_some(),
            });
        }
        Ok(())
    }

    fn bind_plan(&self, selected: RankedHostCover) -> SelectedHostCover {
        let RankedHostCover {
            mut plan,
            cost,
            selected_by_cost,
        } = selected;
        plan.host_model_path = self.model_path.clone();
        plan.host_offer_weights = Some(Arc::downgrade(&self.weights));
        let selected_eps: HashSet<_> = plan
            .partitions
            .iter()
            .map(|partition| partition.ep)
            .collect();
        SelectedHostCover {
            plan,
            cost,
            selected_by_cost,
            weights: self.weights.clone(),
            providers: self
                .candidates
                .iter()
                .filter(|candidate| selected_eps.contains(&candidate.ep))
                .map(|candidate| ProviderPlacement {
                    ep: candidate.ep,
                    provider: candidate.provider.clone(),
                })
                .collect(),
            limits: self.limits,
        }
    }
}

/// Visit disjoint complete covers, returning whether the trial limit was hit.
fn visit_disjoint_covers<'a, T>(
    nodes: &[NodeId],
    by_node: &HashMap<NodeId, Vec<&'a T>>,
    members: impl Fn(&'a T) -> &'a [NodeId],
    mut permits_extension: impl FnMut(&[&'a T], &'a T) -> bool,
    mut visit: impl FnMut(&[&'a T]) -> Result<bool>,
) -> Result<bool> {
    const EXTRA_HOST_COVER_TRIALS: usize = 64;
    if nodes.is_empty() {
        visit(&[])?;
        return Ok(false);
    }
    let mut remaining = nodes.len().saturating_add(EXTRA_HOST_COVER_TRIALS);
    let mut covered = HashSet::with_capacity(nodes.len());
    let mut selected: Vec<&T> = Vec::new();
    // Each frame tries offers for the first uncovered node. Its parent
    // owns the last selected offer, undone when this frame is exhausted.
    let mut frames = vec![(0, 0)];
    while let Some((pivot, choice)) = frames.last_mut() {
        let next = by_node
            .get(&nodes[*pivot])
            .and_then(|offers| offers.get(*choice))
            .copied();
        let Some(offer) = next else {
            frames.pop();
            if let Some(parent) = selected.pop() {
                for id in members(parent) {
                    covered.remove(id);
                }
            }
            continue;
        };
        *choice += 1;
        if !permits_extension(&selected, offer) {
            continue;
        }
        if remaining == 0 {
            return Ok(true);
        }
        remaining -= 1;
        let member_ids = members(offer);
        if member_ids.iter().any(|id| covered.contains(id)) {
            continue;
        }
        covered.extend(member_ids.iter().copied());
        selected.push(offer);
        if let Some(next_pivot) =
            ((*pivot + 1)..nodes.len()).find(|&index| !covered.contains(&nodes[index]))
        {
            frames.push((next_pivot, 0));
        } else {
            if !visit(&selected)? {
                return Ok(false);
            }
            selected.pop();
            for id in member_ids {
                covered.remove(id);
            }
        }
    }
    Ok(false)
}

fn require_host_region_compiler(
    slot: &ProviderPlacement,
) -> Result<&dyn nxrt_ep_api::HostRegionCompiler> {
    slot.provider
        .host_region_compiler()
        .filter(|_| slot.provider.device_id().is_host_accessible())
        .ok_or_else(|| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "provider '{}' cannot compile a selected Host region; choose a Host compiler with caller-owned boundaries",
                slot.provider.name(),
            ),
        })
}

fn selected_host_partitions(
    providers: &[ProviderPlacement],
    selected: Vec<(EpId, SourceRegionClaim)>,
) -> Result<Vec<Partition>> {
    let mut regions = Vec::with_capacity(selected.len());
    for (ep, claim) in selected {
        let slot = providers.iter().find(|slot| slot.ep == ep).ok_or_else(|| {
            SessionError::Internal(format!("selected Host region refers to missing EpId({}); supply the provider that offered it", ep.0))
        })?;
        require_host_region_compiler(slot)?;
        regions.push(compiled_host_partition(slot, claim, None));
    }
    Ok(regions)
}

fn validate_source_for_host_regions(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<()> {
    validate_region_source(graph, providers, limits)?;
    validate_host_split_boundary(graph)
}

pub(super) fn validate_host_split_boundary(graph: &Graph) -> Result<()> {
    validate_mixed_tensor_graph(graph)?;
    validate_static_values(graph, source_ports_requiring_fixed_geometry(graph))
}

fn validate_source_for_whole_host_region(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<()> {
    validate_region_source(graph, providers, limits)?;
    validate_tensor_program_boundary(graph, TensorProgram::WholeHost)?;
    validate_immutable_initializer_inputs(graph)?;
    validate_host_region_ports(graph, source_ports_requiring_fixed_geometry(graph))
}

fn validate_region_source(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<()> {
    if providers.is_empty() {
        return Err(SessionError::Internal(
            "region planning requires at least one provider".into(),
        ));
    }
    let mut provider_ids = HashSet::with_capacity(providers.len());
    if let Some(duplicate) = providers.iter().find(|slot| !provider_ids.insert(slot.ep)) {
        return Err(SessionError::Internal(format!(
            "two providers use EpId({}); assign distinct IDs before selecting Host regions",
            duplicate.ep.0,
        )));
    }
    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits).graph(graph, 0)?;
    graph.validate().map_err(|errors| {
        SessionError::Internal(format!(
            "invalid source graph for region placement: {errors:?}; repair the IR before planning"
        ))
    })
}

type HostCompletionCheck<'a> = dyn Fn(&[&SourceRegionClaim]) -> Result<()> + 'a;

enum HostCompletion<'a> {
    IncompleteOnly(&'a HostCompletionCheck<'a>),
    ValidateGreedy(&'a HostCompletionCheck<'a>),
    RequireComplete(&'a HostCompletionCheck<'a>),
}

fn validate_host_completion(
    graph: &Graph,
    provider: &ProviderPlacement,
    retained: &[Partition],
    candidate: &[&SourceRegionClaim],
) -> Result<()> {
    let tail: Vec<_> = candidate
        .iter()
        .map(|&offer| compiled_host_partition(provider, offer.clone(), None))
        .collect();
    validate_host_cover_shapes(graph, retained.iter().chain(&tail))
}

/// Score already checked boundaries. Keep membership and scheduling local
/// to this trial since the selected prefix may change during backtracking.
fn select_closed_host_offers<'a>(
    view: &OrtGraphView<'_, '_>,
    retained: &[Partition],
    covered: &HashSet<NodeId>,
    offers: impl Iterator<Item = &'a SourceRegionClaim> + Clone,
    completion: Option<(&Graph, HostCompletion<'_>)>,
) -> Result<Vec<&'a SourceRegionClaim>> {
    let eligible = || {
        offers
            .clone()
            .filter(|offer| offer.node_ids.iter().all(|id| !covered.contains(id)))
    };
    let schedulable = |chosen: &[&SourceRegionClaim]| {
        view.source_regions_are_schedulable(
            retained
                .iter()
                .map(|region| region.nodes.as_slice())
                .chain(chosen.iter().map(|offer| offer.node_ids.as_slice())),
        )
    };
    // Disjoint offers normally all fit. Only pay for individual trials
    // when the combined batch would close a cycle.
    let mut occupied = HashSet::new();
    let mut skipped = false;
    let mut chosen: Vec<_> = eligible()
        .filter(|offer| {
            if offer.node_ids.iter().any(|id| occupied.contains(id)) {
                skipped = true;
                return false;
            }
            occupied.extend(offer.node_ids.iter().copied());
            true
        })
        .collect();
    if !chosen.is_empty() && !schedulable(&chosen) {
        skipped = true;
        chosen.clear();
        occupied.clear();
        for offer in eligible() {
            if offer.node_ids.iter().any(|id| occupied.contains(id)) {
                continue;
            }
            chosen.push(offer);
            if schedulable(&chosen) {
                occupied.extend(offer.node_ids.iter().copied());
            } else {
                chosen.pop();
            }
        }
    }

    // Keep earlier regions fixed while looking for another completion if
    // the greedy choice is incomplete or exposes incompatible geometry.
    if let Some((graph, completion)) = completion {
        let complete = covered.len() + occupied.len() == graph.num_nodes();
        let require_complete = matches!(completion, HostCompletion::RequireComplete(_));
        let validate_completion = match completion {
            HostCompletion::IncompleteOnly(_) if complete => return Ok(chosen),
            HostCompletion::IncompleteOnly(validate)
            | HostCompletion::ValidateGreedy(validate)
            | HostCompletion::RequireComplete(validate) => validate,
        };
        if complete {
            match validate_completion(&chosen) {
                Ok(()) => return Ok(chosen),
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining the greedy Host completion");
                }
                Err(error) => return Err(error),
            }
        } else if !skipped {
            // All eligible offers were selected; there is no alternate
            // combination that can cover the missing nodes.
            return Ok(if require_complete { Vec::new() } else { chosen });
        }
        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in eligible().filter(|offer| seen.insert(host_invocation_key(offer))) {
            for &node in &offer.node_ids {
                by_node.entry(node).or_default().push(offer);
            }
        }
        if covered.len() + by_node.len() == graph.num_nodes() {
            let mut nodes = graph.topological_order()?;
            nodes.retain(|node| !covered.contains(node));
            let mut recovered = None;
            let limit_reached = visit_disjoint_covers(
                &nodes,
                &by_node,
                |offer| &offer.node_ids,
                |_, _| true,
                |candidate| {
                    if (complete && candidate == chosen.as_slice()) || !schedulable(candidate) {
                        return Ok(true);
                    }
                    match validate_completion(candidate) {
                        Ok(()) => {}
                        Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary,
                        }) => {
                            tracing::trace!(%placement_summary, "declining a Host completion");
                            return Ok(true);
                        }
                        Err(error) => return Err(error),
                    }
                    recovered = Some(candidate.to_vec());
                    Ok(false)
                },
            )?;
            if limit_reached {
                tracing::debug!(
                    remaining_nodes = nodes.len(),
                    "Host completion reached its trial limit"
                );
            }
            // Preserve the original candidate if no valid alternative exists
            // so the caller can report the original boundary error.
            if let Some(recovered) = recovered {
                return Ok(recovered);
            }
        }
        if require_complete {
            return Ok(Vec::new());
        }
    }
    Ok(chosen)
}

fn source_view_cache(graph: &Graph) -> Result<GraphViewCache> {
    GraphViewCache::build(graph)
        .map_err(|error| SessionError::Internal(format!("graph view: {error}")))
}

fn visit_pinned_host_cuts<'a>(
    ports: &OrtGraphView<'_, '_>,
    host: &ProviderPlacement,
    occupied: &HashSet<NodeId>,
    pins: &[NodeId],
    offers: &'a [SourceRegionClaim],
    mut visit: impl FnMut(Vec<Partition>) -> Result<bool>,
) -> Result<()> {
    let mut seen = HashSet::new();
    let eligible: Vec<_> = offers
        .iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|node| !occupied.contains(node))
                && ports.classify_boundary(claim).is_exact()
        })
        // Match the complete-cover visitor: work estimates do not change
        // the invocation or the cuts submitted for Device confirmation.
        .filter(|claim| seen.insert(host_invocation_key(claim)))
        .collect();
    let mut tried = HashSet::new();
    let mut visit_once = |claims: &[&'a SourceRegionClaim]| {
        let mut key: Vec<_> = claims
            .iter()
            .map(|claim| host_invocation_key(claim))
            .collect();
        key.sort_unstable();
        if !tried.insert(key) {
            return Ok(true);
        }
        visit(
            claims
                .iter()
                .map(|&claim| compiled_host_partition(host, claim.clone(), None))
                .collect(),
        )
    };
    let mut by_node: HashMap<_, Vec<_>> = pins.iter().map(|&node| (node, Vec::new())).collect();
    for &offer in &eligible {
        for node in &offer.node_ids {
            if let Some(options) = by_node.get_mut(node) {
                options.push(offer);
            }
        }
    }
    if by_node.values().any(Vec::is_empty) {
        return Ok(());
    }
    let mut stopped = false;
    let limit_reached = visit_disjoint_covers(
        pins,
        &by_node,
        |offer| &offer.node_ids,
        |_, _| true,
        |offers| {
            if !ports.source_regions_are_schedulable(
                offers.iter().map(|offer| offer.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            let selected: Vec<_> = offers
                .iter()
                .map(|&claim| compiled_host_partition(host, claim.clone(), None))
                .collect();
            let mut covered = occupied.clone();
            covered.extend(selected.iter().flat_map(|part| part.nodes.iter().copied()));
            let optional = select_closed_host_offers(
                ports,
                &selected,
                &covered,
                eligible.iter().copied(),
                None,
            )?;
            let claims: Vec<_> = offers.iter().copied().chain(optional).collect();
            let keep_searching = visit_once(&claims)?;
            stopped = !keep_searching;
            Ok(keep_searching)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            pins = pins.len(),
            "pinned Host cover reached its trial limit"
        );
    }
    if stopped {
        return Ok(());
    }

    // Keep the existing greedy extensions first. If none completes, consider
    // other Host offers or leave optional members for the exact Device complement.
    enum Choice<'a> {
        Host(&'a SourceRegionClaim),
        DeviceRemainder(NodeId),
    }
    impl Choice<'_> {
        fn members(&self) -> &[NodeId] {
            match self {
                Self::Host(claim) => &claim.node_ids,
                Self::DeviceRemainder(node) => std::slice::from_ref(node),
            }
        }
    }
    let optional: BTreeSet<_> = eligible
        .iter()
        .flat_map(|claim| claim.node_ids.iter().copied())
        .filter(|node| !by_node.contains_key(node))
        .collect();
    if optional.is_empty() {
        return Ok(());
    }
    let nodes: Vec<_> = pins.iter().chain(&optional).copied().collect();
    let choices: Vec<_> = eligible
        .into_iter()
        .map(Choice::Host)
        .chain(optional.into_iter().map(Choice::DeviceRemainder))
        .collect();
    let mut by_node: HashMap<_, Vec<_>> = HashMap::new();
    for choice in &choices {
        for &node in choice.members() {
            by_node.entry(node).or_default().push(choice);
        }
    }
    let limit_reached = visit_disjoint_covers(
        &nodes,
        &by_node,
        Choice::members,
        |_, _| true,
        |choices| {
            let claims: Vec<_> = choices
                .iter()
                .filter_map(|choice| match choice {
                    Choice::Host(claim) => Some(*claim),
                    Choice::DeviceRemainder(_) => None,
                })
                .collect();
            if !ports.source_regions_are_schedulable(
                claims.iter().map(|claim| claim.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            visit_once(&claims)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            nodes = nodes.len(),
            "optional Host cover reached its trial limit"
        );
    }
    Ok(())
}

enum PriorityRegionSelection<'a> {
    Whole(&'a ProviderPlacement),
    Cover(Vec<Partition>),
    NoRetainedRegion,
}

fn standalone_regions<'p>(
    graph: &Graph,
    providers: &'p [ProviderPlacement],
) -> Result<(PriorityRegionSelection<'p>, GraphViewCache)> {
    let cache = source_view_cache(graph)?;
    let selection = select_priority_regions(graph, &cache, providers, Vec::new(), None, None)?;
    Ok((selection, cache))
}

impl PriorityRegionSelection<'_> {
    fn into_cover(self, graph: &Graph, cache: &GraphViewCache) -> Vec<Partition> {
        match self {
            Self::Cover(regions) => regions,
            Self::NoRetainedRegion => Vec::new(),
            Self::Whole(slot) => OrtGraphView::new(&nxrt_ir::GraphView::new(graph, cache))
                .partition_selected_nodes(|_| true)
                .into_iter()
                .map(|offer| partition_from_offer(slot, offer.into()))
                .collect(),
        }
    }
}

#[derive(Clone, Copy)]
enum HostOfferMode<'a> {
    All,
    Automatic,
    PreferWhole(&'a [std::cell::OnceCell<HostBatch>]),
}

struct HostOfferDiscovery<'a> {
    initializers: &'a dyn nxrt_ir::graph_rewrite::InitializerResolver,
    model_path: Option<&'a Path>,
    mode: HostOfferMode<'a>,
}

impl HostOfferDiscovery<'_> {
    fn query(
        &self,
        graph: &Graph,
        slot: &ProviderPlacement,
        retained: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        if let HostOfferMode::PreferWhole(batches) = self.mode
            && retained.is_empty()
            && let Some(saved) = batches
                .get(slot.ep.0 as usize)
                .and_then(std::cell::OnceCell::get)
            && Arc::ptr_eq(&saved.owner, &slot.provider)
        {
            return Ok(saved.offers.0.clone());
        }
        Ok(SourceRegionClaim::query_with_retained_regions(
            slot.provider.as_ref(),
            graph,
            self.initializers,
            self.model_path,
            retained,
        )?)
    }
}

/// Validate the ordered offers once before greedy selection and recovery.
/// Only the owning batch can retain this evidence, never a residual query
/// against a different set of source cuts.
struct ClosedHostOffers(Vec<SourceRegionClaim>);

impl ClosedHostOffers {
    fn new(view: &OrtGraphView<'_, '_>, mut offers: Vec<SourceRegionClaim>) -> Self {
        offers.retain(|offer| view.classify_boundary(offer).is_closed());
        Self(offers)
    }

    fn iter(&self) -> std::slice::Iter<'_, SourceRegionClaim> {
        self.0.iter()
    }
}

struct HostRecoveryBatch<'a> {
    slot: &'a ProviderPlacement,
    unseeded_offers: Option<ClosedHostOffers>,
}

struct LeafDecline<'a> {
    slot_index: usize,
    provider: &'a str,
    reason: Cow<'static, str>,
}

fn standard_region_domain(node: &Node) -> bool {
    node.is_default_domain() || node.domain() == "ai.onnx.ml"
}

fn is_unprepared_standard_scope(graph: &Graph) -> bool {
    graph
        .nodes()
        .values()
        .all(|node| standard_region_domain(node) && !node.has_runtime_artifact())
}

pub(crate) fn is_plain_region_source(graph: &Graph) -> bool {
    is_unprepared_standard_scope(graph) && !nxrt_executor::contains_model_function_calls(graph)
}

/// A closed Host program keeps every child in its original lexical scope.
/// Child catalogs shadow the parent's catalog just as in function expansion.
pub(super) fn is_portable_host_region_tree(graph: &Graph) -> bool {
    fn visit(scope: &Graph, inherited: &Graph) -> bool {
        let catalog = if scope.model_functions.is_empty() {
            inherited
        } else {
            scope
        };
        scope.nodes().values().all(|node| {
            !uses_runtime_leaf_compatibility(node)
                && (standard_region_domain(node)
                    || catalog
                        .model_functions
                        .contains_key(&nxrt_ir::ModelFunctionKey::from_node(node)))
        }) && scope
            .subgraphs()
            .values()
            .all(|child| visit(child, catalog))
    }
    visit(graph, graph)
}

pub(crate) fn has_fixed_source_budget_geometry(graph: &Graph) -> bool {
    graph.subgraphs().is_empty()
        && is_plain_region_source(graph)
        && graph.nodes().values().all(|node| {
            node.input_values().chain(node.output_values()).all(|id| {
                graph.try_value(id).is_some()
                    && ((graph.initializers().contains_key(&id) && !graph.inputs().contains(&id))
                        || validate_host_region_ports(graph, [id]).is_ok())
            })
        })
}

pub(crate) fn can_skip_closed_provider_leaf_discovery(graph: &Graph) -> bool {
    is_unprepared_region_source(graph) && !nxrt_executor::contains_model_function_calls(graph)
}

pub(crate) fn is_unprepared_region_source(graph: &Graph) -> bool {
    graph
        .nodes()
        .values()
        .all(|node| !uses_runtime_leaf_compatibility(node))
}

pub(crate) fn is_flat_host_region_source(graph: &Graph) -> bool {
    graph.subgraphs().is_empty() && is_portable_host_region_tree(graph)
}

pub(super) fn validate_portable_host_calls(graph: &Graph, limits: &OnnxLoadLimits) -> Result<()> {
    if nxrt_executor::contains_model_function_calls(graph) {
        #[cfg(test)]
        PORTABLE_HOST_SOURCE_AUDITS.set(PORTABLE_HOST_SOURCE_AUDITS.get() + 1);
        nxrt_executor::validate_portable_function_expansion(graph, limits)?;
    }
    Ok(())
}

pub(crate) fn host_source_fits_function_expansion_budget(
    graph: &Graph,
    limits: &OnnxLoadLimits,
) -> bool {
    if let Err(error) = validate_portable_host_calls(graph, limits) {
        tracing::trace!(%error, "leaving live function expansion to compatibility placement");
        return false;
    }
    true
}

fn recover_priority_host_cover(
    graph: &Graph,
    view: &OrtGraphView<'_, '_>,
    shape_cuts: &HostShapeCuts<'_>,
    discovery: &HostOfferDiscovery<'_>,
    batches: &mut [HostRecoveryBatch<'_>],
    greedy: &[Partition],
) -> Result<Option<Vec<Partition>>> {
    let Some(earliest) = greedy.first().map(|region| region.ep) else {
        return Ok(None);
    };
    let Some(first) = batches.iter().find(|batch| batch.slot.ep == earliest) else {
        return Ok(None);
    };
    if batches.len() < 2 || first.slot.provider.requires_exclusive_graph_claim() {
        return Ok(None);
    }
    let greedy_offers: HashSet<_> = greedy
        .iter()
        .filter_map(|region| match &region.execution {
            PartitionExecution::CompiledHost(offer) if region.ep == earliest => Some((
                offer.claim.node_ids.as_slice(),
                offer.claim.input_values.as_slice(),
                offer.claim.output_values.as_slice(),
            )),
            _ => None,
        })
        .collect();
    let has_alternate = first
        .unseeded_offers
        .iter()
        .flat_map(ClosedHostOffers::iter)
        .any(|claim| {
            !greedy_offers.contains(&(
                claim.node_ids.as_slice(),
                claim.input_values.as_slice(),
                claim.output_values.as_slice(),
            )) && shape_cuts.validate(claim).is_ok()
        });
    if !has_alternate {
        return Ok(None);
    }

    // Drop the provisional cuts before asking for independent offers. A
    // provider's residual offer is not authority for a different retained set.
    for batch in batches.iter_mut() {
        if batch.unseeded_offers.is_some() || batch.slot.provider.requires_exclusive_graph_claim() {
            continue;
        }
        let compiler = require_host_region_compiler(batch.slot)?;
        let mut claims = discovery.query(graph, batch.slot, &[])?;
        if matches!(discovery.mode, HostOfferMode::Automatic) {
            claims.retain(|offer| compiler.prefers_automatic_host_offer(graph, offer));
        }
        batch.unseeded_offers = Some(ClosedHostOffers::new(view, claims));
    }
    let mut seen = HashSet::new();
    let offers: Vec<_> = batches
        .iter()
        .filter(|batch| !batch.slot.provider.requires_exclusive_graph_claim())
        .flat_map(|batch| {
            batch
                .unseeded_offers
                .iter()
                .flat_map(ClosedHostOffers::iter)
                .filter(|claim| {
                    (batch.slot.ep == earliest || claim.node_ids.len() < graph.num_nodes())
                        && shape_cuts.validate(claim).is_ok()
                })
                .map(|claim| (batch.slot, claim))
        })
        .filter(|(slot, claim)| seen.insert((slot.ep, host_search_offer_key(claim))))
        .collect();
    let mut by_node = HashMap::<_, Vec<_>>::new();
    let mut choice_counts = HashMap::<_, usize>::new();
    let mut invocations = HashSet::new();
    for offer in &offers {
        let first_invocation = invocations.insert((offer.0.ep, host_invocation_key(offer.1)));
        for &id in &offer.1.node_ids {
            *choice_counts.entry(id).or_default() += 1;
            if first_invocation {
                by_node.entry(id).or_default().push(offer);
            }
        }
    }
    if by_node.len() != graph.num_nodes() {
        return Ok(None);
    }

    let mut nodes = graph.topological_order()?;
    // Keep the existing pivot order when dropping metadata-only alternatives:
    // reordering can move a previously reachable cover beyond the trial limit.
    nodes.sort_by_key(|node| choice_counts[node]);
    let mut recovered = None;
    let limit_reached = visit_disjoint_covers(
        &nodes,
        &by_node,
        |offer| &offer.1.node_ids,
        |_, _| true,
        |selected| {
            if !selected.iter().any(|offer| offer.0.ep == earliest)
                || !view.source_regions_are_schedulable(
                    selected.iter().map(|offer| offer.1.node_ids.as_slice()),
                )
            {
                return Ok(true);
            }
            let regions: Vec<_> = selected
                .iter()
                .map(|(slot, claim)| compiled_host_partition(slot, (*claim).clone(), None))
                .collect();
            match validate_host_cover_shapes(graph, regions.iter()) {
                Ok(()) => {}
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining a recovered Host cover");
                    return Ok(true);
                }
                Err(error) => return Err(error),
            }
            tracing::debug!(
                region_count = regions.len(),
                ?earliest,
                "recovered a priority Host cover"
            );
            recovered = Some(regions);
            Ok(false)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            source_nodes = nodes.len(),
            "Host priority recovery reached its trial limit"
        );
    }
    Ok(recovered)
}

fn uncovered_source_node(graph: &Graph, id: NodeId, reasons: Vec<LeafDecline<'_>>) -> SessionError {
    let node = graph.node(id);
    if reasons.is_empty() {
        return SessionError::Internal(format!(
            "source node #{} has neither a selected native region nor a leaf decline",
            id.0,
        ));
    }
    SessionError::unsupported_op(
        node,
        id,
        graph.effective_opset(node).unwrap_or(u64::MAX),
        reasons
            .iter()
            .map(|decline| decline.provider)
            .collect::<Vec<_>>()
            .join(", "),
        reasons
            .into_iter()
            .map(|decline| format!("{}: {}", decline.provider, decline.reason))
            .collect::<Vec<_>>()
            .join("; "),
    )
}

/// With no retained work and only closed providers before the last slot,
/// compatibility admission can only establish a whole owner or explain a gap.
/// Preserve the first uncovered source ID, even when topological order differs.
pub(super) fn check_whole_completion(
    graph: &Graph,
    requested: &[ProviderPlacement],
    last: &ProviderPlacement,
) -> Result<()> {
    if let Some((id, decline)) =
        nxrt_ep_api::source_region::independent_cover_gap(graph, last.provider.as_ref())?
    {
        let mut reasons: Vec<_> = requested
            .iter()
            .enumerate()
            .map(|(slot_index, slot)| LeafDecline {
                slot_index,
                provider: slot.provider.name(),
                reason: CLOSED_SOURCE_REGION_REQUIRED.into(),
            })
            .collect();
        reasons.push(LeafDecline {
            slot_index: requested.len(),
            provider: last.provider.name(),
            reason: decline.into_reason(),
        });
        return Err(uncovered_source_node(graph, id, reasons));
    }
    Ok(())
}

pub(super) fn standalone_policy(node: &nxrt_ir::Node, sole_provider: bool) -> NativeLeafNodePolicy {
    if sole_provider && executor_owns_node(node) {
        NativeLeafNodePolicy::ExecutorOwned
    } else {
        NativeLeafNodePolicy::ProbeProvider
    }
}

fn standalone_region_offers(
    view: &OrtGraphView<'_, '_>,
    slot: &ProviderPlacement,
    retained: &[Partition],
    sole_provider: bool,
    decline: impl FnMut(NodeId, Cow<'static, str>),
) -> Result<NativeLeafRegionOffers> {
    #[cfg(test)]
    SOURCE_LEAF_DISCOVERY_CALLS.set(SOURCE_LEAF_DISCOVERY_CALLS.get() + 1);
    Ok(view.offer_native_leaf_regions(
        slot.provider.as_ref(),
        retained.iter().map(|region| region.nodes.as_slice()),
        |node| standalone_policy(node, sole_provider),
        decline,
    )?)
}

fn select_priority_regions<'a>(
    graph: &Graph,
    cache: &GraphViewCache,
    providers: &'a [ProviderPlacement],
    mut regions: Vec<Partition>,
    host_discovery: Option<HostOfferDiscovery<'_>>,
    prepare: Option<HostCandidatePreparation<'a, '_>>,
) -> Result<PriorityRegionSelection<'a>> {
    let view = nxrt_ir::GraphView::new(graph, cache);
    let offer_view = OrtGraphView::new(&view);
    let mut covered = HashSet::with_capacity(graph.num_nodes());
    covered.extend(regions.iter().flat_map(|part| part.nodes.iter().copied()));
    let mut declines: HashMap<NodeId, Vec<LeafDecline<'_>>> = HashMap::new();
    let mut closed_only = Vec::new();
    let skip_closed_leaf_discovery = std::cell::OnceCell::new();
    let shape_cuts = std::cell::OnceCell::new();
    let mut rejected_host_boundaries = HashMap::<NodeId, Arc<str>>::new();
    for (index, region) in regions.iter().enumerate() {
        if let PartitionExecution::CompiledHost(offer) = &region.execution {
            shape_cuts
                .get_or_init(|| HostShapeCuts::new(graph))
                .validate(&offer.claim)
                .map_err(|error| match error {
                    SessionError::HeterogeneousExecutionUnsupported { placement_summary } => {
                        SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "preselected Host region #{index} on EpId({}): {placement_summary}",
                                region.ep.0,
                            ),
                        }
                    }
                    other => other,
                })?;
        }
    }
    let mut recovery_batches = (regions.is_empty()
        && host_discovery
            .as_ref()
            .is_some_and(|discovery| !matches!(discovery.mode, HostOfferMode::All)))
    .then(Vec::new);
    let ordered_host_discovery = host_discovery
        .as_ref()
        .is_some_and(|discovery| matches!(discovery.mode, HostOfferMode::PreferWhole(_)));
    let mut retained_requested_fork = false;
    let mut standalone_completion = None;
    for (index, slot) in providers.iter().enumerate() {
        if covered.len() == graph.num_nodes() {
            break;
        }
        let last = index + 1 == providers.len();
        let first_fork = matches!(
            &prepare,
            Some(HostCandidatePreparation::Requested { first_fork, .. }) if *first_fork == index
        );
        let first_fork_completion = first_fork && !regions.is_empty();
        let terminal = match &prepare {
            Some(HostCandidatePreparation::Requested { terminal, .. }) => *terminal,
            _ => None,
        };
        let end_of_requested = terminal.is_some() && index + 2 == providers.len();
        let is_terminal = terminal.is_some() && last;
        let is_requested_fork = !is_terminal
            && matches!(&prepare, Some(HostCandidatePreparation::Requested { .. }))
            && slot.provider.host_region_compiler().is_none();
        // An exclusive Host cannot join a split. A resident Device still
        // interrupts Host recovery so its cuts keep their ordered priority.
        let skip_exclusive = !regions.is_empty()
            && ordered_host_discovery
            && slot.provider.requires_exclusive_graph_claim()
            && crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_none();
        // Save the exact prefix before the terminal compiler can claim
        // any nodes. A missing compiler and a partial cover both leave
        // the original CPU responsible for the entire remainder.
        let completion = match &prepare {
            Some(HostCandidatePreparation::Terminal { authority, .. }) => Some(*authority),
            _ => terminal,
        };
        if last
            && !skip_exclusive
            && completion.is_some_and(|policy| policy.admits(&regions))
            && (regions.iter().any(Partition::is_compiled_host)
                || preserves_standalone_order(&providers[..index]))
            && !regions.iter().any(|region| {
                host_provider(providers, region.ep)
                    .is_some_and(|owner| owner.requires_exclusive_graph_claim())
            })
            && slot.provider.independent_regions().is_some()
            && !slot.provider.requires_exclusive_graph_claim()
            && crate::placement::allows_implicit_host_compiler(slot.provider.as_ref())
            && crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_none()
        {
            standalone_completion = Some((slot, regions.len()));
        }
        let candidate = match &prepare {
            Some(HostCandidatePreparation::Terminal { prepare, .. }) if last && !skip_exclusive => {
                if regions.is_empty() {
                    // The terminal fallback only completes retained work.
                    return Ok(PriorityRegionSelection::NoRetainedRegion);
                }
                prepare()?
            }
            Some(HostCandidatePreparation::Requested { .. }) if skip_exclusive && !is_terminal => {
                Some(slot)
            }
            Some(HostCandidatePreparation::Requested { prepare, .. }) => {
                if is_terminal {
                    // An implicit CPU cannot take the place of the requested
                    // peer that justified trying a leading compiler fork.
                    if !retained_requested_fork
                        || !terminal.is_some_and(|authority| authority.admits(&regions))
                    {
                        return Ok(PriorityRegionSelection::NoRetainedRegion);
                    }
                    // Requested recovery already ran. The fallback can only
                    // complete the regions we retained, not replace them.
                    recovery_batches = None;
                    if skip_exclusive {
                        return Ok(PriorityRegionSelection::NoRetainedRegion);
                    }
                }
                // The leading slot may seed a split. A later fork only
                // completes retained work, and cannot skip an unavailable slot.
                if index != 0 && regions.is_empty() && is_requested_fork {
                    return Ok(PriorityRegionSelection::NoRetainedRegion);
                }
                prepare(index)?
            }
            _ => Some(slot),
        };
        let Some(slot) = candidate else {
            if standalone_completion.is_some() {
                break;
            }
            return Ok(PriorityRegionSelection::NoRetainedRegion);
        };
        if let Some(discovery) = &host_discovery
            && (skip_exclusive || slot.provider.host_region_compiler().is_some())
        {
            if !skip_exclusive && !slot.provider.device_id().is_host_accessible() {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!(
                        "provider '{}' offers a Host compiler with inaccessible boundary storage; select a provider with caller-owned Host buffers",
                        slot.provider.name(),
                    ),
                });
            }
            let retained: Vec<_> = regions
                .iter()
                .map(|region| region.nodes.as_slice())
                .collect();
            let unseeded = retained.is_empty();
            let exclusive = slot.provider.requires_exclusive_graph_claim();
            let mut offers = if skip_exclusive {
                Vec::new()
            } else {
                discovery.query(graph, slot, &retained)?
            };
            if matches!(discovery.mode, HostOfferMode::Automatic)
                && let Some(compiler) = slot.provider.host_region_compiler()
            {
                offers.retain(|offer| compiler.prefers_automatic_host_offer(graph, offer));
            }
            if !matches!(discovery.mode, HostOfferMode::All) {
                offers.retain(|offer| {
                    if offer.node_ids.iter().any(|id| covered.contains(id)) {
                        return false;
                    }
                    if let Err(error) = shape_cuts
                        .get_or_init(|| HostShapeCuts::new(graph))
                        .validate(offer)
                    {
                        tracing::trace!(provider = slot.provider.name(), %error, "declining Host offer before retaining source nodes");
                        if providers.len() == 1
                            && offer_view.classify_boundary(offer).is_closed()
                            && let SessionError::HeterogeneousExecutionUnsupported {
                                placement_summary,
                            } = error
                        {
                            let detail = Arc::<str>::from(placement_summary);
                            for &id in &offer.node_ids {
                                rejected_host_boundaries
                                    .entry(id)
                                    .or_insert_with(|| Arc::clone(&detail));
                            }
                        }
                        return false;
                    }
                    true
                });
            }
            // A complete winner ends ordered discovery before we inspect
            // the boundaries of any fragment offered alongside it.
            if ordered_host_discovery && covered.is_empty() {
                let whole = |offer: &SourceRegionClaim| offer.node_ids.len() == graph.num_nodes();
                if let Some(index) = offers.iter().position(|offer| {
                    whole(offer) && offer_view.classify_boundary(offer).is_closed()
                }) {
                    let region = compiled_host_partition(slot, offers.swap_remove(index), None);
                    return Ok(PriorityRegionSelection::Cover(vec![region]));
                }
                offers.retain(|offer| !whole(offer));
            }
            let offers = ClosedHostOffers::new(&offer_view, offers);
            if !rejected_host_boundaries.is_empty() {
                for id in offers.iter().flat_map(|offer| offer.node_ids.iter()) {
                    rejected_host_boundaries.remove(id);
                }
            }
            let validate_completion = |candidate: &[&SourceRegionClaim]| {
                validate_host_completion(graph, slot, &regions, candidate)
            };
            let require_complete =
                exclusive && unseeded && providers.len() > 1 && ordered_host_discovery;
            let completion = if require_complete {
                Some(HostCompletion::RequireComplete(&validate_completion))
            } else {
                (last
                    || first_fork_completion
                    || end_of_requested
                    || (is_requested_fork && !unseeded && !exclusive))
                    .then_some(HostCompletion::ValidateGreedy(&validate_completion))
            };
            let selected = select_closed_host_offers(
                &offer_view,
                &regions,
                &covered,
                offers.iter(),
                completion.map(|completion| (graph, completion)),
            )?;
            if index == 0 && first_fork && selected.is_empty() {
                return Ok(PriorityRegionSelection::NoRetainedRegion);
            }
            retained_requested_fork |= is_requested_fork && !selected.is_empty();
            for offer in selected {
                for id in &offer.node_ids {
                    covered.insert(*id);
                    declines.remove(id);
                }
                regions.push(compiled_host_partition(slot, offer.clone(), None));
            }
            if covered.len() < graph.num_nodes()
                && let Some(batches) = &mut recovery_batches
            {
                // Retain only incomplete single-provider answers for a later
                // mixed search. Move the batch, leaving whole winners and
                // residual queries free of any cache copy.
                if providers.len() == 1
                    && unseeded
                    && !skip_exclusive
                    && let HostOfferMode::PreferWhole(saved) = discovery.mode
                    && let Some(batch) = saved.get(slot.ep.0 as usize)
                {
                    batch.get_or_init(|| HostBatch {
                        owner: slot.provider.clone(),
                        offers,
                    });
                } else if !skip_exclusive && !require_complete {
                    batches.push(HostRecoveryBatch {
                        slot,
                        unseeded_offers: unseeded.then_some(offers),
                    });
                }
                // Give the original single-fork prefix its existing recovery
                // opportunity before consulting later registrations.
                if (first_fork_completion || end_of_requested)
                    && !last
                    && let Some(recovered) = recover_priority_host_cover(
                        graph,
                        &offer_view,
                        shape_cuts.get_or_init(|| HostShapeCuts::new(graph)),
                        discovery,
                        batches,
                        &regions,
                    )?
                {
                    return Ok(PriorityRegionSelection::Cover(recovered));
                }
            }
            for id in graph.nodes().keys().filter(|id| !covered.contains(id)) {
                declines.entry(id).or_default().push(LeafDecline {
                    slot_index: index,
                    provider: slot.provider.name(),
                    reason: if skip_exclusive {
                        "requires exclusive graph ownership and cannot complete another provider's retained regions; select its complete cover or use another provider".into()
                    } else if require_complete {
                        "requires exclusive graph ownership but offered no complete, schedulable Host cover; offer the full graph or select a different provider".into()
                    } else {
                        "no nonoverlapping, schedulable Host offer with a complete source boundary (including initializers) and compatible geometry covers this node".into()
                    },
                });
            }
            continue;
        }
        recovery_batches = None;
        // This provider already participates in standalone discovery.
        standalone_completion = None;
        let closed_regions_only = slot.provider.independent_regions().is_none();
        if closed_regions_only
            && *skip_closed_leaf_discovery.get_or_init(|| is_unprepared_region_source(graph))
        {
            if providers.len() == 1 && regions.is_empty() {
                // A sole provider can use executor-owned structural nodes
                // without granting it any authority over the other nodes.
                covered.extend(
                    graph
                        .nodes()
                        .iter()
                        .filter_map(|(id, node)| executor_owns_node(node).then_some(id)),
                );
                if covered.len() == graph.num_nodes() {
                    return Ok(PriorityRegionSelection::Whole(slot));
                }
            }
            closed_only.push((index, slot.provider.name()));
            continue;
        }
        if last && index > 0 && closed_only.len() == index && regions.is_empty() {
            check_whole_completion(graph, &providers[..index], slot)?;
            return Ok(PriorityRegionSelection::Whole(slot));
        }
        let offers = standalone_region_offers(
            &offer_view,
            slot,
            &regions,
            providers.len() == 1,
            |node, reason| {
                declines.entry(node).or_default().push(LeafDecline {
                    slot_index: index,
                    provider: slot.provider.name(),
                    reason,
                })
            },
        )?;
        let offers = match offers {
            NativeLeafRegionOffers::Partial(offers) => offers,
            NativeLeafRegionOffers::WholeGraph => return Ok(PriorityRegionSelection::Whole(slot)),
        };
        for offer in offers {
            for &node in &offer.node_ids {
                covered.insert(node);
                declines.remove(&node);
            }
            regions.push(partition_from_offer(slot, offer));
        }
    }
    if covered.len() != graph.num_nodes()
        && let Some((id, node)) = graph.nodes().iter().find(|(id, _)| !covered.contains(id))
    {
        if let (Some(mut batches), Some(discovery)) = (recovery_batches, host_discovery.as_ref())
            && let Some(recovered) = recover_priority_host_cover(
                graph,
                &offer_view,
                shape_cuts.get_or_init(|| HostShapeCuts::new(graph)),
                discovery,
                &mut batches,
                &regions,
            )?
        {
            return Ok(PriorityRegionSelection::Cover(recovered));
        }
        // Exhaust complete compiler covers first. The original provider
        // can own stateful work such as random streams. It must take the
        // entire remainder, never share a slot with a partial compiler.
        if let Some((cpu, prefix)) = standalone_completion {
            regions.truncate(prefix);
            let mut complete = true;
            let offers = standalone_region_offers(&offer_view, cpu, &regions, false, |_, _| {
                complete = false
            })?;
            if complete && let NativeLeafRegionOffers::Partial(offers) = offers {
                regions.extend(
                    offers
                        .into_iter()
                        .map(|offer| partition_from_offer(cpu, offer)),
                );
                return Ok(PriorityRegionSelection::Cover(regions));
            }
        }
        if let [owner] = providers
            && let Some(detail) = rejected_host_boundaries.remove(&id)
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host provider '{}' (EpId({})) cannot cover source node #{} ({}): {detail}",
                    owner.provider.name(),
                    owner.ep.0,
                    id.0,
                    node.op_type,
                ),
            });
        }
        let mut reasons = declines.remove(&id).unwrap_or_default();
        if !closed_only.is_empty() {
            for (index, provider) in closed_only {
                reasons.push(LeafDecline {
                    slot_index: index,
                    provider,
                    reason: CLOSED_SOURCE_REGION_REQUIRED.into(),
                });
            }
            reasons.sort_unstable_by_key(|decline| decline.slot_index);
        }
        return Err(uncovered_source_node(graph, id, reasons));
    }
    Ok(PriorityRegionSelection::Cover(regions))
}

pub(crate) fn plan_assigned(
    graph: Cow<'_, Graph>,
    legalized: bool,
    providers: &[ProviderPlacement],
    owner: impl Fn(NodeId) -> Option<EpId>,
) -> Result<HeterogeneousPlan> {
    let cache = source_view_cache(&graph)?;

    let mut partitions = Vec::new();
    for slot in providers {
        partitions.extend(provider_partitions(&graph, &cache, slot, &owner));
    }
    plan_placement_regions(graph, legalized, partitions, providers)
}

/// Check the exact source edges used to schedule regions and plan transfers.
/// The executor's extracted boundary includes immutable initializers, even if
/// a provider does not expose them at invocation time.
fn validate_partition_ports(
    graph: &Graph,
    partitions: &[Partition],
    value_to_partition: &HashMap<ValueId, usize>,
    uncovered_nodes: impl Iterator<Item = NodeId>,
) -> std::result::Result<(), String> {
    let invalid = |index: usize, reason: String| {
        format!(
            "selected region #{index} on EpId({}) has an invalid source boundary: {reason}",
            partitions[index].ep.0,
        )
    };
    let mut inputs = Vec::with_capacity(partitions.len());
    let mut outputs = Vec::with_capacity(partitions.len());
    for (index, part) in partitions.iter().enumerate() {
        let ports = |values: &[ValueId], external_input| {
            let kind = if external_input { "input" } else { "output" };
            let mut ids = HashSet::with_capacity(values.len());
            for &id in values {
                if graph.try_value(id).is_none() {
                    return Err(invalid(
                        index,
                        format!("{kind} value #{} is not live", id.0),
                    ));
                }
                if !ids.insert(id) {
                    return Err(invalid(
                        index,
                        format!("{kind} value #{} appears twice", id.0),
                    ));
                }
                let produced_inside = value_to_partition.get(&id) == Some(&index);
                if produced_inside == external_input {
                    return Err(invalid(
                        index,
                        format!(
                            "{kind} value #{} must be {}",
                            id.0,
                            if external_input {
                                "supplied by the source graph or another region"
                            } else {
                                "produced by this region"
                            },
                        ),
                    ));
                }
            }
            Ok(ids)
        };
        inputs.push(ports(&part.inputs, true)?);
        outputs.push(ports(&part.outputs, false)?);
    }

    let require_output = |producer: usize, id: ValueId| {
        if !outputs[producer].contains(&id) {
            return Err(invalid(
                producer,
                format!(
                    "escaping value #{} is missing from the output ports; expose it to its consumers",
                    id.0,
                ),
            ));
        }
        Ok(())
    };
    let captures = graph.captured_inputs_by_node();
    let dependencies = |node| {
        graph
            .node(node)
            .input_values()
            .chain(captures.get(&node).into_iter().flatten().copied())
    };
    for (index, part) in partitions.iter().enumerate() {
        let mut read_ports = HashSet::with_capacity(part.inputs.len());
        for &node in &part.nodes {
            for id in dependencies(node) {
                let producer = value_to_partition.get(&id).copied();
                if producer == Some(index) {
                    continue;
                }
                if !inputs[index].contains(&id) {
                    return Err(invalid(
                        index,
                        format!(
                            "node #{} reads external value #{} that is missing from the input ports",
                            node.0, id.0,
                        ),
                    ));
                }
                if read_ports.insert(id)
                    && let Some(producer) = producer
                {
                    require_output(producer, id)?;
                }
            }
        }
        if let Some(id) = part.inputs.iter().find(|id| !read_ports.contains(id)) {
            return Err(invalid(
                index,
                format!(
                    "input value #{} is not read by this region; remove the unused input port",
                    id.0,
                ),
            ));
        }
    }
    for id in uncovered_nodes.flat_map(dependencies) {
        if let Some(&producer) = value_to_partition.get(&id) {
            require_output(producer, id)?;
        }
    }
    for &output in graph.outputs() {
        if let Some(&producer) = value_to_partition.get(&output) {
            require_output(producer, output)?;
        }
    }
    Ok(())
}

fn plan_placement_regions(
    source: Cow<'_, Graph>,
    expanded: bool,
    partitions: Vec<Partition>,
    providers: &[ProviderPlacement],
) -> Result<HeterogeneousPlan> {
    let mut plan = select_placement_regions(&source, partitions, providers)?;
    // A homogeneous assignment keeps the full graph. Only a split
    // extracts a subset for execution by a standalone kernel.
    if spans_providers(&plan.partitions)
        && let Some(placement_summary) = plan.standalone_conflict(&source, providers)?
    {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    if expanded {
        plan.legalized_graph = Some(Arc::new(source.into_owned()));
    }
    Ok(plan)
}

/// Ordered discovery can retain a tentative split to try a closed cover
/// on conflict. It must pass the same checks before becoming executable.
fn select_placement_regions(
    source: &Graph,
    partitions: Vec<Partition>,
    providers: &[ProviderPlacement],
) -> Result<HeterogeneousPlan> {
    let plan = plan_selected_regions(source, partitions)?;
    Ok(resolve_host_boundaries(plan, |ep| {
        host_provider(providers, ep)
    }))
}

/// Finalize a cover of regions whose provider and ordered ports have already
/// been resolved by the caller. Validate ownership, ports and schedulability without
/// changing any selected region's membership or ports.
fn plan_selected_regions<'a>(
    source: impl Into<RegionSource<'a>>,
    partitions: Vec<Partition>,
) -> Result<HeterogeneousPlan> {
    let source = source.into();
    let graph = source.graph();
    let mut node_placement = HashMap::with_capacity(graph.num_nodes());
    let mut value_to_partition = HashMap::new();
    for (index, part) in partitions.iter().enumerate() {
        if part.nodes.is_empty() {
            return Err(SessionError::Internal(format!(
                "selected region #{index} on EpId({}) has no source nodes; select a nonempty region",
                part.ep.0,
            )));
        }
        for &id in &part.nodes {
            let node = graph.try_node(id).ok_or_else(|| {
                SessionError::Internal(format!(
                    "selected region #{index} on EpId({}) names absent source node #{}; select regions on the current graph",
                    part.ep.0, id.0,
                ))
            })?;
            if let Some(previous) = node_placement.insert(id, part.ep) {
                return Err(SessionError::Internal(format!(
                    "selected regions assign source node #{} '{}' more than once (EpId({}) and EpId({})); select disjoint regions",
                    id.0, node.name, previous.0, part.ep.0,
                )));
            }
            for out in node.output_values() {
                value_to_partition.insert(out, index);
            }
        }
    }
    if node_placement.len() != graph.num_nodes()
        && let Some((id, node)) = graph
            .nodes()
            .iter()
            .find(|(id, _)| !node_placement.contains_key(id))
    {
        return Err(SessionError::Internal(format!(
            "no selected region covers source node #{} '{}' ({}); select a complete cover before compiling regions",
            id.0, node.name, node.op_type,
        )));
    }

    validate_partition_ports(graph, &partitions, &value_to_partition, std::iter::empty())
        .map_err(SessionError::Internal)?;
    let partitions = order_partitions(graph, partitions, &value_to_partition)?;

    // Rebuild the value→partition map against the topological order.
    let mut value_to_partition = HashMap::new();
    for (index, part) in partitions.iter().enumerate() {
        for &node in &part.nodes {
            for out in graph.node(node).output_values() {
                value_to_partition.insert(out, index);
            }
        }
    }
    let transfers = plan_transfers(&partitions, &value_to_partition)?;
    for transfer in &transfers {
        let value = graph.value(transfer.value);
        if value.tensor_dtype() == Some(DataType::String) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "tensor(string) '{}' (value#{}) crosses EpId({}) -> EpId({}); managed strings \
                     must stay on one host provider because cross-provider transfers require raw \
                     tensor storage",
                    value.name.as_deref().unwrap_or("<unnamed>"),
                    transfer.value.0,
                    transfer.from_ep.0,
                    transfer.to_ep.0,
                ),
            });
        }
    }

    Ok(HeterogeneousPlan {
        partitions,
        transfers,
        node_placement,
        legalized_graph: source.shared(),
        host_model_path: None,
        host_offer_weights: None,
        pinned_device_host_owner: None,
        host_preparation: None,
        shared_host_boundaries: Box::default(),
        host_compiler_forks: Vec::new(),
    })
}

fn plan_host_cover<'a>(
    source: impl Into<Arc<Graph>>,
    regions: Vec<Partition>,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<HeterogeneousPlan> {
    let graph = source.into();
    let plan = plan_selected_regions(&graph, regions)?;
    if let Some(placement_summary) = host_exclusive_conflict(&plan.partitions, &provider) {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    finalize_host_cover(&graph, plan, provider)
}

fn host_exclusive_conflict<'a>(
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Option<String> {
    if !spans_providers(regions) {
        return None;
    }
    let mut checked = HashSet::new();
    for region in regions {
        if checked.insert(region.ep)
            && let Some(provider) = provider(region.ep)
            && provider.requires_exclusive_graph_claim()
        {
            return Some(host_exclusive_conflict_reason(region.ep, provider.as_ref()));
        }
    }
    None
}

fn host_exclusive_conflict_reason(ep: EpId, provider: &dyn ExecutionProvider) -> String {
    format!(
        "provider '{}' (EpId({})) requires exclusive graph ownership and cannot share a Host cover; select its complete cover or use other providers",
        provider.name(),
        ep.0,
    )
}

fn finalize_host_cover<'a>(
    graph: &Graph,
    plan: HeterogeneousPlan,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<HeterogeneousPlan> {
    validate_host_cover_shapes(graph, plan.partitions.iter())?;
    validate_extracted_graph_claims(graph, &plan.partitions, &provider)?;
    Ok(resolve_host_boundaries(plan, provider))
}

/// The same allocation proof applies while comparing candidates and
/// binding a cover. Each search owns its cache: a different provider
/// instance can reuse an EpId but cannot inherit its predecessor's proof.
#[derive(Default)]
pub(super) struct HostBoundaryProofs {
    pairs: HashMap<(EpId, EpId), bool>,
}

impl HostBoundaryProofs {
    pub(super) fn borrows<'a>(
        &mut self,
        transfer: &Transfer,
        providers: impl FnOnce() -> Option<(
            &'a Arc<dyn ExecutionProvider>,
            &'a Arc<dyn ExecutionProvider>,
        )>,
    ) -> bool {
        if transfer.from != transfer.to || !transfer.from.is_host_accessible() {
            return false;
        }
        *self
            .pairs
            .entry((transfer.from_ep, transfer.to_ep))
            .or_insert_with(|| providers().is_some_and(|(from, to)| shares_host_boundary(from, to)))
    }
}

fn resolve_host_boundaries<'a>(
    mut plan: HeterogeneousPlan,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> HeterogeneousPlan {
    let mut proofs = HostBoundaryProofs::default();
    plan.transfers.retain(|transfer| {
        !proofs.borrows(transfer, || {
            provider(transfer.from_ep).zip(provider(transfer.to_ep))
        })
    });
    let mut shared: Vec<_> = proofs
        .pairs
        .into_iter()
        .filter_map(|(pair, shared)| shared.then_some(pair))
        .collect();
    shared.sort_unstable();
    plan.shared_host_boundaries = shared.into_boxed_slice();
    plan
}

fn validate_device_host_cut_shapes<'a>(
    graph: &Graph,
    host: &[Partition],
    device: impl Iterator<Item = &'a SourceRegionClaim> + Clone,
) -> Result<()> {
    validate_host_region_ports(
        graph,
        host.iter()
            .flat_map(|region| region.inputs.iter().chain(&region.outputs))
            .copied(),
    )?;
    validate_static_values(
        graph,
        device
            .clone()
            .flat_map(|claim| claim.input_values.iter().chain(&claim.output_values))
            .copied(),
    )?;
    let members = host
        .iter()
        .map(|part| part.nodes.as_slice())
        .chain(device.map(|offer| offer.node_ids.as_slice()));
    validate_region_shape_relations(graph, members, "selected")
}

fn validate_host_cover_shapes<'a>(
    graph: &Graph,
    partitions: impl Iterator<Item = &'a Partition> + Clone,
) -> Result<()> {
    if !partitions
        .clone()
        .all(|region| matches!(region.execution, PartitionExecution::CompiledHost(_)))
    {
        return validate_static_values(graph, graph.values().keys());
    }
    validate_host_region_ports(
        graph,
        partitions
            .clone()
            .flat_map(|region| region.inputs.iter().chain(&region.outputs))
            .copied(),
    )?;
    validate_region_shape_relations(
        graph,
        partitions.map(|region| region.nodes.as_slice()),
        "Host",
    )
}

fn output_symbols(graph: &Graph, node: NodeId) -> impl Iterator<Item = nxrt_ir::SymbolId> + '_ {
    graph
        .node(node)
        .output_values()
        .flat_map(move |value| graph.value(value).tensor_shape().into_iter().flatten())
        .filter_map(|dim| match *dim {
            nxrt_ir::Dim::Symbolic(symbol) => Some(symbol),
            nxrt_ir::Dim::Static(_) => None,
        })
}

struct HostShapeCuts<'a> {
    graph: &'a Graph,
    occurrences: HashMap<nxrt_ir::SymbolId, usize>,
    related: HashMap<nxrt_ir::SymbolId, Vec<nxrt_ir::SymbolId>>,
    unbound_relation: Option<(nxrt_ir::SymbolId, nxrt_ir::SymbolId)>,
}

impl<'a> HostShapeCuts<'a> {
    fn new(graph: &'a Graph) -> Self {
        let mut cuts = Self {
            graph,
            occurrences: HashMap::new(),
            related: HashMap::new(),
            unbound_relation: None,
        };
        for symbol in graph
            .nodes()
            .keys()
            .flat_map(|id| output_symbols(graph, id))
        {
            *cuts.occurrences.entry(symbol).or_default() += 1;
        }
        for &(a, b) in graph
            .symbol_unifications
            .iter()
            .chain(&graph.symbol_derivations)
        {
            match (
                cuts.occurrences.contains_key(&a),
                cuts.occurrences.contains_key(&b),
            ) {
                (true, true) if a != b => {
                    cuts.related.entry(a).or_default().push(b);
                    cuts.related.entry(b).or_default().push(a);
                }
                (true, false) | (false, true) => {
                    cuts.unbound_relation.get_or_insert((a, b));
                }
                _ => {}
            }
        }
        cuts
    }

    fn validate(&self, claim: &SourceRegionClaim) -> Result<()> {
        validate_host_region_ports(
            self.graph,
            claim
                .input_values
                .iter()
                .chain(&claim.output_values)
                .copied(),
        )?;
        if self.occurrences.is_empty() {
            return Ok(());
        }
        if let Some((a, b)) = self.unbound_relation {
            return Err(shape_relation_crosses_cut(a, b, "Host"));
        }
        // A cut is valid only if every symbol and relation touched by the
        // offer is wholly inside it. The remainder need not be scanned again.
        let mut inside = HashMap::<_, usize>::new();
        for symbol in claim
            .node_ids
            .iter()
            .flat_map(|&id| output_symbols(self.graph, id))
        {
            *inside.entry(symbol).or_default() += 1;
        }
        for (&symbol, &count) in &inside {
            if self.occurrences[&symbol] != count {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!(
                        "source shape symbol {symbol:?} spans Host regions; specialize the symbol or keep its values in one compiled region",
                    ),
                });
            }
            if let Some(other) = self
                .related
                .get(&symbol)
                .into_iter()
                .flatten()
                .find(|&other| !inside.contains_key(other))
            {
                return Err(shape_relation_crosses_cut(symbol, *other, "Host"));
            }
        }
        Ok(())
    }
}

fn shape_symbol_crosses_cut(
    symbol: nxrt_ir::SymbolId,
    previous: usize,
    index: usize,
    region_kind: &str,
) -> SessionError {
    SessionError::HeterogeneousExecutionUnsupported {
        placement_summary: format!(
            "source shape symbol {symbol:?} spans {region_kind} regions #{previous} and #{index}; specialize the symbol or keep its values in one compiled region",
        ),
    }
}

fn shape_relation_crosses_cut(
    a: nxrt_ir::SymbolId,
    b: nxrt_ir::SymbolId,
    region_kind: &str,
) -> SessionError {
    SessionError::HeterogeneousExecutionUnsupported {
        placement_summary: format!(
            "the source shape relation {a:?} to {b:?} is not private to one {region_kind} region; specialize the related shapes or keep them in one compiled region",
        ),
    }
}

fn validate_region_shape_relations<'a>(
    graph: &Graph,
    members: impl Iterator<Item = &'a [NodeId]>,
    region_kind: &str,
) -> Result<()> {
    let mut owners = HashMap::new();
    for (index, nodes) in members.enumerate() {
        for symbol in nodes.iter().flat_map(|&node| output_symbols(graph, node)) {
            if let Some(previous) = owners.insert(symbol, index)
                && previous != index
            {
                return Err(shape_symbol_crosses_cut(
                    symbol,
                    previous,
                    index,
                    region_kind,
                ));
            }
        }
    }
    for &(a, b) in graph
        .symbol_unifications
        .iter()
        .chain(&graph.symbol_derivations)
    {
        if owners.get(&a) != owners.get(&b) {
            return Err(shape_relation_crosses_cut(a, b, region_kind));
        }
    }
    Ok(())
}

/// Outcome of classifying a graph against an ordered provider set for the
/// default session build path.
#[derive(Debug)]
pub enum PlacementDecision {
    /// A single provider can use direct ports without a routing table.
    SingleProvider(EpId),
    /// The session needs explicit region ports or transfers.
    Heterogeneous(Box<HeterogeneousPlan>),
}

/// Classify `graph` against `providers` (priority order, front = highest).
///
/// A whole owner with direct ports may handle dynamic interiors. Staging
/// inputs on that device does not require routing. Managed Host outputs can
/// still need a routed plan even when every node has the same owner. Every
/// extracted region must have permission to execute independently.
pub fn classify_placement(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<PlacementDecision> {
    let source = placement_source(graph, providers, limits, executor_owns_node)?;
    match place_regions(source, providers)? {
        ControlFlow::Continue(decision) => Ok(decision),
        ControlFlow::Break(placement_summary) => {
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
        }
    }
}

/// A provider may require a closed region instead of standalone extraction.
/// Keep that refusal separate from invalid sources and boundary errors.
pub(super) fn place_regions(
    (graph, legalized): (Cow<'_, Graph>, bool),
    providers: &[ProviderPlacement],
) -> Result<ControlFlow<String, PlacementDecision>> {
    let (selection, cache) = standalone_regions(&graph, providers)?;
    let direct = match &selection {
        PriorityRegionSelection::Whole(slot)
            if slot.provider.device_id().is_host_accessible()
                || crate::executor::host_strings::producerless_string_outputs(&graph)
                    .next()
                    .is_none() =>
        {
            Some(slot.ep)
        }
        PriorityRegionSelection::Cover(regions) if regions.is_empty() => Some(providers[0].ep),
        _ => None,
    };
    if let Some(ep) = direct {
        return Ok(ControlFlow::Continue(PlacementDecision::SingleProvider(ep)));
    }
    validate_execution_subset(&graph)?;
    let regions = selection.into_cover(&graph, &cache);
    let plan = select_placement_regions(&graph, regions, providers)?;
    Box::new(plan).admit_ordered_split(graph, legalized, providers)
}

impl HeterogeneousPlan {
    pub(super) fn admit_ordered_split(
        mut self: Box<Self>,
        graph: Cow<'_, Graph>,
        legalized: bool,
        providers: &[ProviderPlacement],
    ) -> Result<ControlFlow<String, PlacementDecision>> {
        let source = self.legalized_graph.as_deref().unwrap_or(&graph);
        if let Some(reason) = self.standalone_conflict(source, providers)? {
            return Ok(ControlFlow::Break(reason));
        }
        if legalized {
            self.legalized_graph = Some(Arc::new(graph.into_owned()));
        }
        Ok(ControlFlow::Continue(PlacementDecision::Heterogeneous(
            self,
        )))
    }

    /// Check the physical copies left after allocation sharing. Opaque
    /// compiled ports have a separate contract checked by plan_transfers.
    fn standalone_conflict(
        &self,
        graph: &Graph,
        providers: &[ProviderPlacement],
    ) -> Result<Option<String>> {
        let provider = |ep| host_provider(providers, ep);
        if let Some(reason) = host_exclusive_conflict(&self.partitions, provider) {
            return Ok(Some(reason));
        }
        if let Some(reason) = extracted_graph_claim_conflict(graph, &self.partitions, provider)? {
            return Ok(Some(reason));
        }
        for edge in &self.transfers {
            if let Err(reason) = edge.buffer_copy() {
                return Ok(Some(reason));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
std::thread_local! {
    static ORDERED_REGION_DISCOVERY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static OPTIONAL_DEVICE_FIRST_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOST_FIRST_SPLIT_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static ORDERED_DEVICE_COVER_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ORDERED_REGION_DISCOVERY_AT_DEVICE_ATTEMPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SOURCE_LEAF_DISCOVERY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PORTABLE_HOST_SOURCE_AUDITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn note_ordered_region_search() {
    ORDERED_REGION_DISCOVERY_CALLS.set(ORDERED_REGION_DISCOVERY_CALLS.get() + 1);
}

#[cfg(test)]
pub(crate) fn note_ordered_device_cover_attempt() {
    ORDERED_DEVICE_COVER_ATTEMPTS.set(ORDERED_DEVICE_COVER_ATTEMPTS.get() + 1);
    ORDERED_REGION_DISCOVERY_AT_DEVICE_ATTEMPT.set(ORDERED_REGION_DISCOVERY_CALLS.get());
}

/// Only a static geometry refusal can be retried against closed region boundaries.
pub(crate) fn standalone_shape_refusal(graph: &Graph) -> Result<Option<String>> {
    validate_mixed_tensor_graph(graph)?;
    match validate_static_values(graph, graph.values().keys()) {
        Ok(()) => Ok(None),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
            Ok(Some(placement_summary))
        }
        Err(error) => Err(error),
    }
}

fn validate_extracted_graph_claims<'a>(
    graph: &Graph,
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<()> {
    if let Some(placement_summary) = extracted_graph_claim_conflict(graph, regions, provider)? {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    Ok(())
}

fn extracted_graph_claim_conflict<'a>(
    graph: &Graph,
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<Option<String>> {
    let mut claims = HashMap::new();
    for region in regions {
        if region.execution != PartitionExecution::Extracted {
            continue;
        }
        let provider = provider(region.ep).ok_or_else(|| {
            SessionError::Internal(format!(
                "selected extracted region references missing EpId({}); rebuild the cover with its offering providers",
                region.ep.0
            ))
        })?;
        let provider_claims = match claims.entry(region.ep) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(
                nxrt_ep_api::GraphKernelClaims::query(provider.as_ref(), graph)?,
            ),
        };
        if let Some(&node) = region
            .nodes
            .iter()
            .find(|&&node| provider_claims.contains(node))
        {
            return Ok(Some(format!(
                "provider '{}' has a graph-backed claim for selected source node #{} ({}); assign the node elsewhere, use a closed compiled offer, or keep the graph on one provider",
                provider.name(),
                node.0,
                graph.node(node).op_type,
            )));
        }
    }
    Ok(None)
}

/// Human-readable, per-op placement summary for diagnostics and fail-closed
/// errors. Names the op classes forced onto every non-primary (fallback)
/// provider so the operator forcing a split is visible without a GPU.
pub fn placement_summary(
    plan: &HeterogeneousPlan,
    graph: &Graph,
    providers: &[ProviderPlacement],
) -> String {
    // Node ids in the plan refer to the legalized graph when function fallback
    // expanded kept ops; use it for op-name lookups so the summary is accurate.
    let graph = plan.legalized_graph.as_deref().unwrap_or(graph);
    // The governed two-provider cover indexes Host first for assembly, but
    // Device is the preferred provider and owns the real execution device.
    let compiled_device = plan
        .partitions
        .iter()
        .find(|part| part.is_compiled_device());
    let primary = compiled_device
        .map(|part| part.ep)
        .or_else(|| providers.first().map(|slot| slot.ep));
    let device_name = |ep: EpId| -> String {
        providers
            .iter()
            .find(|slot| slot.ep == ep)
            .map(|slot| {
                let device = compiled_device
                    .filter(|part| part.ep == ep)
                    .map_or_else(|| slot.provider.device_id(), |part| part.device);
                let mut report = format!(
                    "{} ({}:{})",
                    slot.provider.name(),
                    device.device_type.trace_name(),
                    device.index
                );
                let host_outputs =
                    crate::executor::host_strings::producerless_string_outputs(graph).count();
                if host_outputs != 0 {
                    use std::fmt::Write as _;
                    let _ = write!(
                        report,
                        "; {host_outputs} producerless string output(s) kept on host"
                    );
                }
                report
            })
            .unwrap_or_else(|| format!("ep#{}", ep.0))
    };

    let mut per_ep: BTreeMap<u32, usize> = BTreeMap::new();
    for &ep in plan.node_placement.values() {
        *per_ep.entry(ep.0).or_default() += 1;
    }
    let ep_counts = per_ep
        .iter()
        .map(|(&ep, &count)| format!("{count} node(s) on {}", device_name(EpId(ep))))
        .collect::<Vec<_>>()
        .join(", ");

    let mut fallback_ops: BTreeSet<String> = BTreeSet::new();
    for (&node, &ep) in &plan.node_placement {
        if Some(ep) != primary {
            let node = graph.node(node);
            let domain = if node.domain().is_empty() {
                "ai.onnx"
            } else {
                node.domain()
            };
            fallback_ops.insert(format!("{domain}::{}", node.op_type));
        }
    }
    let fallback = if fallback_ops.is_empty() {
        "none".to_string()
    } else {
        fallback_ops.into_iter().collect::<Vec<_>>().join(", ")
    };

    let sharing = if !plan.shared_host_boundaries.is_empty() {
        "; borrowing shared Host boundaries"
    } else {
        ""
    };
    format!(
        "{} partition(s) across {} device(s); {ep_counts}; {} cross-provider transfer(s){sharing}; \
         ops forced onto a fallback provider: {fallback}",
        plan.partitions.len(),
        per_ep.len(),
        plan.transfers.len(),
    )
}

/// Guard a whole-provider fallback when a caller requires mixed placement.
/// Report the selected split before the caller replaces the entire graph
/// with a fallback provider. Disabled guards skip discovery.
pub fn guard_heterogeneous_fallback(
    graph: &Graph,
    providers: &[ProviderPlacement],
    enabled: bool,
    limits: &OnnxLoadLimits,
) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    match classify_placement(graph, providers, limits)? {
        PlacementDecision::SingleProvider(_) => Ok(()),
        PlacementDecision::Heterogeneous(plan) => {
            Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "whole-provider fallback would discard the selected split. Select a provider that covers the whole graph or allow whole-provider fallback with NXRT_HETERO=0. {}",
                    placement_summary(&plan, graph, providers)
                ),
            })
        }
    }
}

/// Deterministic per-value name used to bind subgraph ports by name.
fn subgraph_value_name(value: ValueId) -> String {
    format!("hetero_v{}", value.0)
}

impl Partition {
    /// Extraction inserts nodes into an empty arena in source member order.
    /// Rewrites can recycle slots. Require the original operation and ordered
    /// SSA results as well as the slot before assigning a portable address.
    fn state_source(
        &self,
        source: &Graph,
        local: NodeId,
        graph: &Graph,
    ) -> nxrt_executor::RuntimeResult<NodeId> {
        let mapped = || {
            if self.execution != PartitionExecution::Extracted {
                return None;
            }
            let id = *self.nodes.get(local.0 as usize)?;
            let original = source.try_node(id)?;
            let prepared = graph.try_node(local)?;
            (prepared.op_type == original.op_type
                && prepared.domain() == original.domain()
                && prepared.overload == original.overload
                && original.output_values().next().is_some()
                && prepared.outputs().len() == original.outputs().len()
                && prepared
                    .outputs()
                    .iter()
                    .zip(original.outputs())
                    .all(|(result, value)| match (result, value) {
                        (Some(result), Some(value)) => {
                            graph.value(*result).name.as_deref()
                                == Some(subgraph_value_name(*value).as_str())
                        }
                        (None, None) => true,
                        _ => false,
                    }))
            .then_some(id)
        };
        mapped().ok_or_else(|| nxrt_executor::RuntimeError::UnsupportedExecutionState {
            reason: format!("mutable region node #{} has no proven source operation and ordered results; preserve node provenance during lowering or use explicit state ports", local.0)
        })
    }
}

/// Extract one partition as a standalone runnable subgraph.
///
/// The executor uses compact local IDs. The input and output mappings remain
/// in source port order.
struct SubgraphExtraction {
    graph: Graph,
    leaf: Option<Arc<dyn ExecutionProvider>>,
    input_feeds: Vec<(ValueId, String)>,
    output_values: Vec<ValueId>,
}

fn extract_subgraph(parent: &Graph, partition: &Partition) -> SubgraphExtraction {
    let mut sub = Graph::new();
    sub.ir_version = parent.ir_version;
    sub.set_opset_imports(parent.opset_imports().clone());
    // Model-level choices such as packed activation arithmetic apply to every
    // partition.
    sub.model_metadata_props = parent.model_metadata_props.clone();

    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let get_or_create =
        |sub: &mut Graph, remap: &mut HashMap<ValueId, ValueId>, v: ValueId| -> ValueId {
            if let Some(&child) = remap.get(&v) {
                return child;
            }
            let pv = parent.value(v);
            let child =
                sub.create_named_value(subgraph_value_name(v), pv.dtype(), pv.shape().to_vec());
            remap.insert(v, child);
            child
        };

    let mut input_feeds = Vec::new();
    for &v in &partition.inputs {
        let child = get_or_create(&mut sub, &mut remap, v);
        if let Some(weight) = parent.initializers().get(&v) {
            sub.set_initializer(child, weight.clone());
        } else {
            sub.add_input(child);
            input_feeds.push((v, subgraph_value_name(v)));
        }
    }

    for &node_id in &partition.nodes {
        let node = parent.node(node_id);
        let inputs = node
            .inputs()
            .iter()
            .map(|slot| slot.map(|v| get_or_create(&mut sub, &mut remap, v)))
            .collect::<Vec<_>>();
        let outputs = node
            .outputs()
            .iter()
            .map(|slot| slot.map(|v| get_or_create(&mut sub, &mut remap, v)))
            .collect::<Vec<_>>();
        let mut new_node =
            Node::new_with_output_slots(NodeId(0), node.op_type.clone(), inputs, outputs);
        new_node.name = node.name.clone();
        new_node.set_domain(node.domain());
        new_node.overload = node.overload.clone();
        new_node.version = node.version;
        new_node.attributes = node.attributes.clone();
        sub.insert_node(new_node);
    }

    for &v in &partition.outputs {
        let child = get_or_create(&mut sub, &mut remap, v);
        sub.add_output(child);
    }

    SubgraphExtraction {
        graph: sub,
        leaf: None,
        input_feeds,
        output_values: partition.outputs.clone(),
    }
}

fn host_artifact_graph(
    source: &Graph,
    partition: &Partition,
    claim: &SourceRegionClaim,
    provider: &dyn ExecutionProvider,
    node: Node,
) -> Result<Graph> {
    let mut graph = source
        .isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)
        .map_err(|error| {
            SessionError::Internal(format!(
                "cannot isolate the selected Host region on '{}': {error}",
                provider.name()
            ))
        })?;
    if !node.has_runtime_artifact()
        || !node
            .inputs()
            .iter()
            .copied()
            .eq(claim.input_values.iter().copied().map(Some))
        || !node
            .outputs()
            .iter()
            .copied()
            .eq(claim.output_values.iter().copied().map(Some))
    {
        return Err(SessionError::Internal(format!(
            "provider '{}' compiled a Host region without its exact ordered ports and runtime artifact; recompile the selected offer unchanged",
            provider.name(),
        )));
    }
    // The Host offer was compiled before there was a child generation.
    // Only leaf factories invoked by the executor can request that scope.
    if provider.executor_kernel_scope(&node) == ExecutorKernelScope::Required {
        return Err(SessionError::Internal(format!(
            "compiled Host region on '{}' requires an executor artifact scope; return an unscoped Host artifact or decline the offer before compilation",
            provider.name(),
        )));
    }
    if graph.opset_import(node.domain()).is_none() {
        let opset = node.local_opset().ok_or_else(|| {
            SessionError::Internal(format!(
                "provider '{}' compiled a Host region in domain '{}' without an opset; set the artifact node's local opset",
                provider.name(), node.domain(),
            ))
        })?;
        graph.set_opset_import(node.domain(), opset);
    }
    let boundary: HashSet<_> = partition.outputs.iter().copied().collect();
    graph.replace_node_groups(vec![(partition.nodes.clone(), node)], &boundary);
    Ok(graph)
}

fn preserves_host_ports(source: &Graph, claim: &SourceRegionClaim, graph: &Graph) -> bool {
    graph.inputs().iter().copied().eq(claim
        .input_values
        .iter()
        .copied()
        .filter(|&id| !source.is_initializer(id)))
        && graph.outputs() == claim.output_values
        && nxrt_ep_api::NativeHostRegion::changed_tensor_port(source, graph).is_none()
}

fn extract_compiled_host_region(
    source: &Graph,
    partition: &Partition,
    claim: &SourceRegionClaim,
    provider: &dyn ExecutionProvider,
    context: &nxrt_ir::graph_rewrite::PassContext,
    execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
) -> Result<SubgraphExtraction> {
    let compiler = provider.host_region_compiler().ok_or_else(|| {
        SessionError::Internal(format!(
            "selected Host region on '{}' lost its compiler; replan with the offering provider",
            provider.name()
        ))
    })?;
    let prepared =
        compiler.compile_selected_host_region(source, claim, context, execution_resources)?;
    let (mut graph, leaf) = match prepared {
        nxrt_ep_api::PreparedHostRegion::Native(nxrt_ep_api::NativeHostRegion { graph, leaf }) => {
            if leaf.device_id() != provider.device_id()
                || !leaf.device_id().is_host_accessible()
                || leaf.synchronous_host_workspace().is_none()
                || leaf.shared_weight_namespace() != provider.shared_weight_namespace()
                || !preserves_host_ports(source, claim, &graph)
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' changed the selected Host device, weight namespace or ordered boundary. Return a compatible execution leaf and preserve the source ports",
                    provider.name()
                )));
            }
            if !graph.subgraphs().is_empty()
                && (source.subgraphs().is_empty() || claim.node_ids.len() != source.num_nodes())
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' returned child bodies outside a whole Host offer. Select all original control-flow owners together",
                    provider.name()
                )));
            }
            (*graph, Some(leaf))
        }
        nxrt_ep_api::PreparedHostRegion::Artifact(node) => {
            let mut graph = host_artifact_graph(source, partition, claim, provider, *node)?;
            graph.set_inputs(
                partition
                    .inputs
                    .iter()
                    .copied()
                    .filter(|&id| !source.is_initializer(id))
                    .collect(),
            );
            (graph, None)
        }
    };
    // Children resolve lexical captures by name, including ancestors that
    // are neither inputs nor outputs of the selected graph. Only flat bodies
    // may replace names with generated IDs to avoid lowering collisions.
    if graph.subgraphs().is_empty() {
        for (id, mut value) in graph.values_iter_mut() {
            value.set_name(Some(subgraph_value_name(id)));
        }
    }
    let mut input_feeds = Vec::with_capacity(graph.inputs().len());
    for &id in graph.inputs() {
        let Some(name) = graph
            .value(id)
            .name
            .as_ref()
            .filter(|name| !name.is_empty())
        else {
            return Err(SessionError::Internal(format!(
                "Host region input value#{} has no lexical name. Preserve the source names when lowering control flow",
                id.0
            )));
        };
        input_feeds.push((id, name.clone()));
    }
    Ok(SubgraphExtraction {
        graph,
        leaf,
        input_feeds,
        output_values: partition.outputs.clone(),
    })
}

mod shared;
use shared::{BoundaryLeases, SharedBacking, SharedBoundaryPlan};

// Both forms stay inside the same resident until the last consumer retires.
// Failed Host completion quarantines either through TransferRecovery.
enum ResidentStorage {
    Allocation(DeviceBuffer),
    Readback(nxrt_ep_api::abi::PluginHostReadback),
}

struct ResidentValue {
    owner: Arc<dyn ExecutionProvider>,
    storage: Option<ResidentStorage>,
    // Retire the borrowed handle before the physical storage and its grant.
    shared: Option<Arc<SharedBacking>>,
}

impl ResidentValue {
    fn allocate(boundary: &BoundaryLayout, owner: Arc<dyn ExecutionProvider>) -> Result<Self> {
        let layout = boundary.allocation;
        let committed = 0..layout.size();
        let buffer = owner.allocate_committed(
            layout.size(),
            layout.align(),
            std::slice::from_ref(&committed),
        )?;
        Ok(Self {
            owner,
            storage: Some(ResidentStorage::Allocation(buffer)),
            shared: None,
        })
    }

    fn mirror(
        port: nxrt_ep_api::abi::PluginHostReadback,
        layout: &BoundaryLayout,
        private: bool,
    ) -> Result<Self> {
        if port.buffer().len() != layout.bytes {
            return Err(SessionError::Internal(format!(
                "Device mirror has {} bytes for {:?} {:?}. Check the compiled output geometry",
                port.buffer().len(),
                layout.dtype,
                layout.shape
            )));
        }
        let (owner, storage) = if private {
            (port.provider().clone(), ResidentStorage::Readback(port))
        } else {
            let (owner, buffer) = port.into_parts();
            (owner, ResidentStorage::Allocation(buffer))
        };
        Ok(Self {
            owner,
            storage: Some(storage),
            shared: None,
        })
    }

    fn buffer(&self) -> &DeviceBuffer {
        match self.storage.as_ref().expect("live region buffer") {
            ResidentStorage::Allocation(buffer) => buffer,
            ResidentStorage::Readback(port) => port.buffer(),
        }
    }

    fn buffer_mut(&mut self) -> &mut DeviceBuffer {
        let Some(ResidentStorage::Allocation(buffer)) = &mut self.storage else {
            unreachable!("only a fresh region allocation can be a writable destination")
        };
        buffer
    }

    /// Publish an ordinary contiguous partition output or its completed Host
    /// mirror. No views, initializers or persistent workspaces enter this path.
    ///
    /// # Safety
    /// All producers and consumers must have finished, the logical bytes must
    /// be initialized for this layout and no binding may retain the allocation.
    unsafe fn publish(mut self, layout: BoundaryLayout) -> Result<Tensor> {
        let buffer = self.buffer();
        if buffer.len() < layout.bytes {
            return Err(SessionError::Internal(format!(
                "cannot publish {} bytes from a {} byte region buffer. Check the compiled output layout",
                layout.bytes,
                buffer.len()
            )));
        }
        if buffer.device().is_host_accessible()
            && buffer.device() == self.owner.device_id()
            && !buffer.is_borrowed()
            && layout.allocation.size() == buffer.len()
            && let Some(ResidentStorage::Allocation(owned)) = self
                .storage
                .take_if(|storage| matches!(storage, ResidentStorage::Allocation(_)))
        {
            // SAFETY: allocate_committed supplied this exact, owned, contiguous
            // buffer. Completion is the caller's obligation. Taking it disarms
            // both release and Drop and keeps its original allocator alive.
            return Ok(unsafe {
                Tensor::from_owned_buffer(
                    Arc::clone(&self.owner),
                    layout.dtype,
                    layout.shape,
                    owned,
                )
            });
        }
        // SAFETY: the caller established completion. The resident still owns
        // the source and will retire it after this synchronous copy.
        let tensor = unsafe {
            Tensor::copy_from_device_buffer(&self.owner, self.buffer(), layout.dtype, layout.shape)?
        };
        self.retire(None)?;
        Ok(tensor)
    }

    fn retire(mut self, workspace: Option<&mut DeviceWorkspace>) -> Result<()> {
        match self.storage.take() {
            Some(ResidentStorage::Allocation(buffer)) => self.owner.deallocate(buffer)?,
            Some(ResidentStorage::Readback(port)) => {
                if let Some(workspace) = workspace {
                    workspace.bindings.ports.reclaim_readback(port);
                }
            }
            None => {}
        }
        Ok(())
    }
}

impl Drop for ResidentValue {
    fn drop(&mut self) {
        if let Some(ResidentStorage::Allocation(buffer)) = self.storage.take() {
            let _ = self.owner.deallocate(buffer);
        }
    }
}

struct RegionInput {
    slot: RegionSlot,
    value: ValueId,
    name: String,
    owner: EpId,
    source: InputSource,
}

#[derive(Clone, Copy)]
enum InputSource {
    External,
    Resident,
    // The only fresh cross-provider input to an opaque Device call.
    Upload(EpId, RegionSlot),
    Materialize {
        transfer: Transfer,
        source: RegionSlot,
        action: Materialization,
    },
}

#[derive(Clone, Copy)]
struct ReadbackUse {
    private: bool,
    last_reader: bool,
}

impl RegionInput {
    // Only a fresh upload can seed a private binding. Existing Device
    // realizations must stay visible to their other planned readers.
    fn can_refill_from_host(&self) -> bool {
        matches!(self.source, InputSource::External | InputSource::Upload(..))
    }

    fn device_tensor<'a>(
        &self,
        residents: &'a RegionValues,
    ) -> Result<&'a nxrt_ep_api::abi::PluginDeviceTensor> {
        match residents.get(self.slot) {
            Some(RegionValue::Opaque(tensor)) => Ok(tensor),
            _ => Err(SessionError::Internal(format!(
                "Device input '{}' has no resident tensor on planned EpId({})",
                self.name, self.owner.0
            ))),
        }
    }

    /// Schedule one copy on the first consumer per destination. Subsequent
    /// consumers borrow the realization until its planned release.
    fn plan(
        graph: &Graph,
        plan: &HeterogeneousPlan,
        transfers: &RegionTransfers,
        slots: &mut RegionSlots,
        partition: &Partition,
        value: ValueId,
        name: String,
    ) -> Result<Self> {
        let destination = partition.ep;
        let Some(node) = graph.value(value).producer() else {
            let (slot, source) = slots.external(value, destination, partition.is_compiled_device());
            return Ok(Self {
                value,
                name,
                owner: destination,
                slot,
                source,
            });
        };
        let Some(&producer) = plan.node_placement.get(&node) else {
            return Err(SessionError::Internal(format!(
                "producer node #{} of boundary value #{} has no selected provider; replan placement",
                node.0, value.0,
            )));
        };
        let owner = if plan
            .shared_host_boundaries
            .binary_search(&(producer, destination))
            .is_ok()
        {
            producer
        } else {
            destination
        };
        let (slot, fresh) = slots.bind(value, owner);
        let source = if producer == owner || !fresh {
            InputSource::Resident
        } else {
            let (transfer, route) = transfers.get(value, producer, owner)?;
            let source = slots.bind(value, producer).0;
            match route {
                TransferRoute::Upload => InputSource::Upload(producer, source),
                TransferRoute::Materialize(action) => InputSource::Materialize {
                    transfer,
                    source,
                    action,
                },
            }
        };
        Ok(Self {
            value,
            name,
            owner,
            slot,
            source,
        })
    }
}

fn resident_device_stream_requirement(graph: &Graph, value: ValueId) -> String {
    let name = graph.value(value).name.as_deref().unwrap_or("<unnamed>");
    format!(
        "Device input #{} ('{name}') requires a resident Device value. Select a stream-aware registration",
        value.0,
    )
}

fn synchronous_device_cut_resident_input(
    plan: &HeterogeneousPlan,
    graph: &Graph,
) -> Result<Option<ValueId>> {
    let mut slots = RegionSlots::default();
    let transfers = plan.resolve_transfers(graph)?;
    // Host consumers cannot reserve an upload on the Device slot.
    for partition in &plan.partitions {
        let PartitionExecution::CompiledDevice(_, inputs) = &partition.execution else {
            continue;
        };
        for &value in inputs.values() {
            let input = RegionInput::plan(
                graph,
                plan,
                &transfers,
                &mut slots,
                partition,
                value,
                subgraph_value_name(value),
            )?;
            if matches!(input.source, InputSource::Resident) {
                return Ok(Some(value));
            }
        }
    }
    Ok(None)
}

/// One step per source partition in the same order. Keep the hot owner
/// key here. Node lists and Host offers live only in the selected plan.
struct RegionStep {
    output_slots: Box<[RegionSlot]>,
    ep: EpId,
    input_feeds: Vec<RegionInput>,
    output_values: Vec<ValueId>,
    runner: RegionTarget,
    release_after: Vec<RegionRelease>,
}

impl RegionStep {
    // Used only for indices admitted as Device calls by the region program.
    fn device_call(&self) -> &DeviceCall {
        let RegionTarget::Device(call) = &self.runner else {
            unreachable!("expected a planned Device call");
        };
        call
    }
}

// A fixed submission owns uploads and internal outputs through their last
// Device reader. A later Host transfer always needs a resident entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegionRelease {
    Resident(ValueId, EpId, RegionSlot),
    DevicePort(ValueId, EpId, RegionSlot),
}

impl RegionRelease {
    fn slot(self) -> RegionSlot {
        match self {
            Self::Resident(_, _, slot) | Self::DevicePort(_, _, slot) => slot,
        }
    }
    fn key(self) -> (ValueId, EpId) {
        match self {
            Self::Resident(value, ep, _) | Self::DevicePort(value, ep, _) => (value, ep),
        }
    }
}

#[derive(Clone, Copy)]
enum CompletedBatch {
    Ordinary(usize),
    PrivatePorts(usize),
}

impl CompletedBatch {
    fn len(self) -> usize {
        match self {
            Self::Ordinary(count) | Self::PrivatePorts(count) => count,
        }
    }
}

#[derive(Clone, Copy)]
struct NativeRegionId(usize);

enum RegionTarget {
    Native(NativeRegionId),
    Device(DeviceCall),
}

struct DeviceCall {
    invocation: nxrt_ep_api::abi::PreparedDeviceInvocation,
    ports: DevicePorts,
    // Largest contiguous eager submission starting here, before stream certification.
    max_calls: usize,
    // CPU-only suffix after THIS call, including when a stream declines
    // the next candidate and shortens a planned submission.
    independent_cpu: usize,
}

/// The schedule controls the port mapping and the lifetime of intermediate
/// values. Workspace ownership, batch progression and retirement order are
/// independent of that mapping.
trait RegionSchedule {
    fn target(&self, index: usize) -> &RegionTarget;
    fn native(&mut self, index: usize, execution: RegionExecution<'_>) -> Result<()>;
    fn device(
        &mut self,
        index: usize,
        native: &mut NativeRegions,
    ) -> Result<(CompletedBatch, usize)>;
    fn retire(&mut self, index: usize, batch: CompletedBatch) -> Result<()>;
}

impl NativeRegions {
    fn drive(
        &mut self,
        steps: std::ops::Range<usize>,
        schedule: &mut impl RegionSchedule,
    ) -> Result<()> {
        let mut next = steps.start;
        while next < steps.end {
            let (batch, advanced) = match schedule.target(next) {
                RegionTarget::Native(id) => {
                    schedule.native(next, self.activate(id.0)?)?;
                    (CompletedBatch::Ordinary(1), 0)
                }
                RegionTarget::Device(_) => schedule.device(next, self)?,
            };
            schedule.retire(next, batch)?;
            // CPU steps overlapped with a Device batch retired their own
            // last uses before the Device receipt arrived.
            next += batch.len() + advanced;
        }
        Ok(())
    }

    pub(crate) fn run_identity<T>(
        &mut self,
        bind: impl FnOnce(&mut Executor) -> Result<T>,
    ) -> Result<T> {
        let mut ports = IdentityPorts {
            bind: Some(bind),
            result: None,
        };
        self.drive(0..1, &mut ports)?;
        Ok(ports.result.expect("identity schedule ran its sole region"))
    }
}

// Statically dispatched so a single region needs no program allocation,
// resident table, Device lane or dynamic callback.
struct IdentityPorts<F, T> {
    bind: Option<F>,
    result: Option<T>,
}

impl<F: FnOnce(&mut Executor) -> Result<T>, T> RegionSchedule for IdentityPorts<F, T> {
    fn target(&self, _: usize) -> &RegionTarget {
        &RegionTarget::Native(NativeRegionId(0))
    }

    fn native(&mut self, _: usize, mut execution: RegionExecution<'_>) -> Result<()> {
        let bind = self.bind.take().expect("one identity region");
        self.result = Some(bind(execution.private_executor()?)?);
        Ok(())
    }

    fn device(&mut self, _: usize, _: &mut NativeRegions) -> Result<(CompletedBatch, usize)> {
        unreachable!("identity ports have a Native target")
    }

    fn retire(&mut self, _: usize, _: CompletedBatch) -> Result<()> {
        // Outputs already belong to the caller. There are no crossing edges.
        Ok(())
    }
}

struct RoutedPorts<'a, 'input, 'ports, 'append, 'positions> {
    routes: &'a mut RegionRouting,
    inputs: RegionInputs<'input>,
    residents: &'a mut RegionValues,
    // Independent CPU work cannot access the outstanding Device lane.
    lane: Option<&'a mut DeviceLane>,
    bindings: Option<&'a mut HostBindings<'ports>>,
    append: Option<fixed_append::Submission<'append, 'positions>>,
}

impl RegionSchedule for RoutedPorts<'_, '_, '_, '_, '_> {
    fn target(&self, index: usize) -> &RegionTarget {
        &self.routes.program.steps[index].runner
    }

    fn native(&mut self, index: usize, execution: RegionExecution<'_>) -> Result<()> {
        self.routes.run_native_partition(
            execution,
            index,
            self.inputs,
            self.residents,
            self.lane.as_deref_mut(),
            self.bindings.as_deref_mut(),
        )
    }

    fn device(
        &mut self,
        index: usize,
        native: &mut NativeRegions,
    ) -> Result<(CompletedBatch, usize)> {
        let lane = self.lane.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(format!(
                "Device region {index} in an independent CPU range. Rebuild placement"
            ))
        })?;
        let mut run = DeviceRun {
            native,
            inputs: self.inputs,
            residents: self.residents,
            bound: self.bindings.as_deref(),
            cpu: Ok(0),
        };
        let device = self
            .routes
            .run_device_regions(index, &mut run, lane, self.append.as_mut());
        run.finish(index, device)
    }

    fn retire(&mut self, index: usize, batch: CompletedBatch) -> Result<()> {
        self.routes.retire_regions(
            index,
            batch,
            self.residents,
            self.lane
                .as_deref_mut()
                .and_then(|lane| lane.workspace.as_deref_mut()),
        )
    }
}

/// Borrow one invocation's bindings for the entire submission. Keep the
/// Host result separate until the Device receipt arrives. A CPU failure must
/// neither abandon an unfenced stream nor invalidate a healthy capture.
struct DeviceRun<'a, 'input> {
    native: &'a mut NativeRegions,
    inputs: RegionInputs<'input>,
    residents: &'a mut RegionValues,
    bound: Option<&'a HostBindings<'a>>,
    cpu: Result<usize>,
}

impl DeviceRun<'_, '_> {
    fn advance(&mut self, executor: &mut RegionRouting, next: usize) {
        let RegionTarget::Device(last) = &executor.program.steps[next - 1].runner else {
            unreachable!("last submitted Device call");
        };
        // Caller writes are externally visible. Stop at the first such
        // writer until the pending Device submission has succeeded.
        let mut count = last.independent_cpu;
        if let Some(bound) = self.bound {
            count = (next..next + count)
                .take_while(|&index| !bound.has_bindings(index))
                .count();
        }
        if count == 0 {
            return;
        }
        let _span = nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let mut span = trace.span("session.independent_cpu_regions", "session");
                span.set_args(nxrt_tracer::Args::new().with("regions", count as u64));
                span
            });
        self.cpu = self
            .native
            .drive(
                next..next + count,
                &mut RoutedPorts {
                    routes: executor,
                    inputs: self.inputs,
                    residents: self.residents,
                    lane: None,
                    bindings: None,
                    append: None,
                },
            )
            .map(|()| count);
    }

    fn finish(
        self,
        start: usize,
        device: Result<CompletedBatch>,
    ) -> Result<(CompletedBatch, usize)> {
        match (device, self.cpu) {
            (Err(device), Err(host)) => Err(SessionError::Internal(format!(
                "Device region {start} failed: {device}. Independent CPU execution also failed: {host}"
            ))),
            (calls, cpu) => Ok((calls?, cpu?)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProducerPort {
    region: usize,
    output: usize,
}

// A fixed binding must contain the origin and every Device reader.
// Bounds are inclusive region indices. A Host mirror reads after the fence
// and does not extend the Device submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FixedSpan {
    first: usize,
    last: usize,
}

#[derive(Clone, Copy)]
struct InlineDestination {
    slot: RegionSlot,
    owner: EpId,
}

struct DevicePorts {
    inline: Box<[Option<InlineDestination>]>,
    producers: Box<[Option<ProducerPort>]>,
    fixed: Option<FixedSpan>,
    fixed_readbacks: Box<[usize]>,
}

// Synchronous kernels download all outputs during Compute. Bind a private
// download straight to its one Host realization. Materialize occurs only
// on the first reader per destination, so later readers share that slot.
fn plan_inline_destinations(steps: &mut [RegionStep]) {
    let mut destinations = HashMap::new();
    for (index, step) in steps.iter().enumerate() {
        for (feed, input) in step.input_feeds.iter().enumerate() {
            if let InputSource::Materialize {
                source,
                action: Materialization::Readback(usage),
                ..
            } = input.source
                && usage.private
            {
                destinations
                    .entry(source.0)
                    .and_modify(|single| *single = None)
                    .or_insert(Some((index, feed)));
            }
        }
    }
    for index in 0..steps.len() {
        let (step, later) = steps[index..].split_first_mut().expect("in bounds");
        let RegionTarget::Device(call) = &mut step.runner else {
            continue;
        };
        call.ports.inline = step
            .output_slots
            .iter()
            .map(|source| {
                let (consumer, feed) = destinations.remove(&source.0)??;
                let input = &mut later[consumer - index - 1].input_feeds[feed];
                input.source = InputSource::Resident;
                Some(InlineDestination {
                    slot: input.slot,
                    owner: input.owner,
                })
            })
            .collect();
    }
}

impl DevicePorts {
    fn plan(
        region: usize,
        ep: EpId,
        inputs: &[ValueId],
        outputs: &[ValueId],
        produced: &mut HashMap<ValueId, (EpId, ProducerPort)>,
    ) -> Self {
        let producers = inputs
            .iter()
            .map(|id| {
                produced
                    .get(id)
                    .filter(|(owner, _)| *owner == ep)
                    .map(|(_, port)| *port)
            })
            .collect();
        for (output, &value) in outputs.iter().enumerate() {
            produced.insert(value, (ep, ProducerPort { region, output }));
        }
        Self {
            producers,
            inline: Box::default(),
            fixed_readbacks: Box::default(),
            fixed: Some(FixedSpan {
                first: region,
                last: region,
            }),
        }
    }

    // A previously submitted producer is already resident. Only outputs in
    // this actual stream submission can be addressed by relative call index.
    fn forwarded(&self, slot: usize, first: usize) -> Option<(usize, usize)> {
        let producer = self.producers[slot]?;
        Some((producer.region.checked_sub(first)?, producer.output))
    }
}

#[derive(Default)]
pub(crate) struct DeviceLane {
    // Release graph handles and their resident bindings before the stream.
    fixed_sequences: Option<FixedSequences>,
    // Only an explicitly retained lane can see the same region again.
    workspace: Option<Box<DeviceWorkspace>>,
    stream: Option<nxrt_ep_api::abi::PluginDeviceStream>,
}

impl DeviceLane {
    pub(super) fn retire_captures(&mut self) -> Result<bool> {
        let mut retired = false;
        if let Some(sequences) = &mut self.fixed_sequences {
            for entry in sequences.starts.values_mut() {
                retired |= entry.retire_capture()?;
            }
        }
        Ok(retired)
    }
}

struct FixedSequences {
    starts: HashMap<usize, FixedSequence>,
    policy: FixedSequencePolicy,
}

impl FixedSequences {
    fn new(policy: FixedSequencePolicy) -> Self {
        Self {
            starts: HashMap::new(),
            policy,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FixedSequencePolicy {
    Automatic,
    Reuse,
    Capture,
}

#[derive(Default)]
struct DeviceWorkspace {
    region_scratch: HashMap<usize, Vec<PluginDeviceAllocation>>,
    bindings: DeviceBindings,
    dispatches: Vec<nxrt_ep_api::abi::PreparedDeviceDispatch>,
}

#[derive(Default)]
struct DeviceBindings {
    ports: PluginDevicePorts,
    // Successful binding drains the allocations. Only capacity survives.
    output_slots: Vec<PluginDeviceAllocation>,
}

/// First use of a private upload. Later readers share that allocation.
/// Both indices are relative to the fixed sequence, independent of Host addresses.
struct FixedRefill {
    call: usize,
    slot: usize,
}

struct FixedSequencePlan {
    calls: usize,
    refills: Box<[FixedRefill]>,
}

enum FixedSequence {
    Declined,
    Failed,
    ReleasedAfterAttempt,
    Prepared {
        sequence: nxrt_ep_api::abi::FixedDeviceSequence,
        plan: FixedSequencePlan,
        recording: FixedRecording,
    },
}

impl FixedSequence {
    fn retire_capture(&mut self) -> Result<bool> {
        match self {
            Self::Prepared { sequence, .. } => Ok(sequence.retire_capture()?),
            Self::Declined | Self::Failed | Self::ReleasedAfterAttempt => Ok(false),
        }
    }
}

enum RegionValue {
    Buffer(ResidentValue),
    Opaque(nxrt_ep_api::abi::PluginDeviceTensor),
    // Synchronous execution and retained replay return a completed
    // download that can serve multiple consumers.
    Readback(Option<nxrt_ep_api::abi::PluginHostReadback>),
    Strings(Tensor),
    FixedOutput {
        sequence_start: usize,
        call: usize,
        output: usize,
    },
}

impl RegionValue {
    fn buffer_owner(&self) -> Option<&ResidentValue> {
        match self {
            Self::Buffer(resident) => Some(resident),
            _ => None,
        }
    }

    fn release(self, workspace: Option<&mut DeviceWorkspace>) -> Result<()> {
        match (self, workspace) {
            (Self::Buffer(resident), workspace) => return resident.retire(workspace),
            (Self::Opaque(tensor), Some(workspace)) => {
                workspace.bindings.ports.reclaim(tensor);
            }
            _ => {}
        }
        Ok(())
    }
}

/// An eager submission cannot retain a binding beyond its scheduled release.
fn can_share_fence(ep: EpId, release_after: &[RegionRelease], next: &[RegionInput]) -> bool {
    !release_after.iter().any(|release| release.key().1 == ep)
        && next.iter().all(|input| {
            input.owner == ep
                && (matches!(input.source, InputSource::Resident) || input.can_refill_from_host())
        })
}

/// Output order and backing selection are fixed by the finalized cover.
/// Only repeated positions need an independent copy of an earlier result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputSlot {
    Forward(ValueId),
    Resident(ValueId, EpId, RegionSlot),
    Repeat(usize),
}

/// A Native producer publishes through its own provider. Only forwarding
/// and repetition need a separate allocation from the Host output owner.
fn host_output_copy(
    graph: &Graph,
    positions: &OutputPositions,
    index: usize,
    value: ValueId,
) -> Option<OutputSlot> {
    if let Some(slot) = positions.repeated_from(index, value) {
        return Some(OutputSlot::Repeat(slot));
    }
    graph
        .try_value(value)
        .and_then(|port| port.producer())
        .is_none()
        .then_some(OutputSlot::Forward(value))
}

pub(super) fn host_regions_publish_all_outputs(graph: &Graph) -> bool {
    let positions = OutputPositions::new(graph, |_| false);
    graph
        .outputs()
        .iter()
        .enumerate()
        .all(|(index, &value)| host_output_copy(graph, &positions, index, value).is_none())
}

// A fixed append owns its Device ports and their completion protocol.
// It cannot submit on an ordinary lane or borrow its capture workspace.
enum DeviceSubmission<'a, 'turn> {
    Ordinary(Option<&'a mut DeviceLane>),
    Append(fixed_append::Submission<'a, 'turn>),
}

/// Binding routes are local to the cover. Output representation and
/// repeated-slot ownership are shared with a single Native region.
struct Publication<'a, 'ports> {
    bindings: Option<&'a mut HostBindings<'ports>>,
    outputs: RegionOutputs<'a>,
}

fn public_output_host_mirrors(
    graph: &Graph,
    transfers: impl Iterator<Item = Transfer>,
) -> HashMap<(ValueId, EpId), EpId> {
    // Only Device producers consult this map. plan_transfers proved
    // every cross-provider edge from such a port ends on Host.
    let mut mirrors = HashMap::new();
    for transfer in transfers {
        if graph.value(transfer.value).is_graph_output() {
            mirrors
                .entry((transfer.value, transfer.from_ep))
                .or_insert(transfer.to_ep);
        }
    }
    mirrors
}

fn plan_outputs(
    graph: &Graph,
    parts: &[RegionStep],
    slots: &RegionSlots,
) -> Result<Box<[OutputSlot]>> {
    let mirrors = public_output_host_mirrors(
        graph,
        parts.iter().flat_map(|part| {
            part.input_feeds
                .iter()
                .filter_map(|input| match input.source {
                    InputSource::Materialize { transfer, .. } => Some(transfer),
                    _ => None,
                })
        }),
    );
    let mut owners = HashMap::new();
    for part in parts {
        for &value in &part.output_values {
            if graph.value(value).is_graph_output() {
                let owner = match part.runner {
                    RegionTarget::Device(_) => {
                        mirrors.get(&(value, part.ep)).copied().unwrap_or(part.ep)
                    }
                    RegionTarget::Native(_) => part.ep,
                };
                owners.insert(value, owner);
            }
        }
    }
    // The cover admits only tensor boundary values.
    let positions = OutputPositions::new(graph, |_| false);
    graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if let Some(copy) = host_output_copy(graph, &positions, index, value) {
                return Ok(copy);
            }
            let owner = owners.get(&value).ok_or_else(|| {
                SessionError::Internal(format!(
                    "graph output value {} has no producing region",
                    value.0
                ))
            })?;
            Ok(OutputSlot::Resident(
                value,
                *owner,
                slots.get(value, *owner)?,
            ))
        })
        .collect()
}

/// Use the eager port map to bound fixed submissions once per program.
/// A later stream decline can shorten the submission only at a closed cut.
fn plan_fixed_spans(parts: &mut [RegionStep], produced: &HashMap<ValueId, (EpId, ProducerPort)>) {
    let mut uploads = HashMap::new();
    for index in 0..parts.len() {
        let (prior, rest) = parts.split_at_mut(index);
        let step = &mut rest[0];
        for input in &step.input_feeds {
            let origin = if let Some(&(ep, port)) = produced.get(&input.value) {
                if matches!(step.runner, RegionTarget::Native(_)) && input.owner != ep {
                    continue;
                }
                Some((ep, port.region))
            } else {
                let RegionTarget::Device(_) = &step.runner else {
                    continue;
                };
                let key = (input.value, input.owner);
                if input.can_refill_from_host() {
                    uploads.insert(key, index);
                    continue;
                }
                // Duplicate slots can read the first upload of this call.
                match uploads.get(&key) {
                    Some(&region) if region == index => continue,
                    region => region.map(|&region| (input.owner, region)),
                }
            };
            let Some((ep, region)) = origin.filter(|&(_, region)| region < index) else {
                if let RegionTarget::Device(reader) = &mut step.runner {
                    reader.ports.fixed = None;
                }
                continue;
            };
            let RegionTarget::Device(writer) = &mut prior[region].runner else {
                unreachable!("only Device calls produce resident ports and uploads")
            };
            if let RegionTarget::Device(reader) = &mut step.runner
                && step.ep == ep
                && input.owner == ep
                && matches!(input.source, InputSource::Resident)
            {
                if let Some(span) = &mut writer.ports.fixed {
                    span.last = index;
                }
                if let Some(span) = &mut reader.ports.fixed {
                    span.first = span.first.min(region);
                }
            } else {
                writer.ports.fixed = None;
                if let RegionTarget::Device(reader) = &mut step.runner {
                    reader.ports.fixed = None;
                }
            }
        }
    }
}

/// Record every legal submission start, including suffixes needed when a
/// stream declines a call in the middle. Eager batches can move ready Host
/// uploads to their start but cannot delay a scheduled Device release.
fn plan_device_submissions(
    plan: &HeterogeneousPlan,
    parts: &mut [RegionStep],
    native: &[Executor],
) {
    for next in (1..parts.len()).rev() {
        let (before, after) = parts.split_at_mut(next);
        let current = &mut before[next - 1];
        let following = &after[0];
        let RegionTarget::Device(call) = &mut current.runner else {
            continue;
        };
        // The first import, queue edge or transfer ends the independent
        // prefix. Never reorder a later CPU call across a blocked region.
        call.independent_cpu = after
            .iter()
            .zip(&plan.partitions[next..])
            .take_while(|(part, source)| {
                let RegionTarget::Native(index) = part.runner else {
                    return false;
                };
                matches!(source.execution, PartitionExecution::CompiledHost(_))
                    && source.device.is_host_accessible()
                    && part.input_feeds.iter().all(|input| {
                        input.owner == part.ep
                            && matches!(input.source, InputSource::External | InputSource::Resident)
                    })
                    && native[index.0].require_stateless_inventory().is_ok()
            })
            .count();
        if let RegionTarget::Device(next_call) = &following.runner
            && current.ep == following.ep
            && can_share_fence(current.ep, &current.release_after, &following.input_feeds)
        {
            call.max_calls = 1 + next_call.max_calls;
        }
    }
}

/// Track each realization through its last consumer. Publication extends
/// only the selected backing, which can be a Host mirror of a Device output.
fn plan_releases(outputs: &[OutputSlot], parts: &mut [RegionStep]) {
    let mut last = HashMap::new();
    for (index, part) in parts.iter().enumerate() {
        let staged = matches!(&part.runner, RegionTarget::Device(call) if !call.invocation.kernel().supports_device_stream());
        for input in &part.input_feeds {
            match input.source {
                // External Host inputs are borrowed. Device uploads have
                // their own lifetime even when the Host input is returned.
                InputSource::External if matches!(part.runner, RegionTarget::Native(_)) => {
                    continue;
                }
                InputSource::Materialize {
                    transfer: Transfer { from_ep, .. },
                    source: source_slot,
                    ..
                }
                | InputSource::Upload(from_ep, source_slot) => {
                    last.insert((input.value, from_ep), (index, false, source_slot));
                }
                InputSource::External | InputSource::Resident => {}
            }
            // A synchronous upload lives inside Compute. Its Host source
            // still retires above, but there is no separate Device loan.
            if !staged {
                let device_port =
                    matches!(part.runner, RegionTarget::Device(_)) && input.owner == part.ep;
                last.insert((input.value, input.owner), (index, device_port, input.slot));
            }
        }
    }
    for &slot in outputs {
        if let OutputSlot::Resident(value, owner, _) = slot {
            last.remove(&(value, owner));
        }
    }
    // Every fixed sequence is closed over Device readers. Only results
    // published directly or copied to Host need a routing entry on replay.
    for (index, part) in parts.iter_mut().enumerate() {
        // The same last-use proof controls both retirement and the right
        // to move a completed download. Never scan releases during Compute.
        for input in &mut part.input_feeds {
            if let InputSource::Materialize {
                transfer,
                action: Materialization::Readback(usage),
                ..
            } = &mut input.source
            {
                usage.last_reader = last
                    .get(&(input.value, transfer.from_ep))
                    .is_some_and(|&(reader, _, _)| reader == index);
            }
        }
        if let RegionTarget::Device(call) = &mut part.runner
            && call.invocation.kernel().supports_device_stream()
        {
            call.ports.fixed_readbacks = part
                .output_values
                .iter()
                .enumerate()
                .filter_map(|(slot, &value)| {
                    (!matches!(last.get(&(value, part.ep)), Some((_, true, _)))).then_some(slot)
                })
                .collect();
        }
    }
    for ((value, ep), (index, device_port, slot)) in last {
        parts[index].release_after.push(if device_port {
            RegionRelease::DevicePort(value, ep, slot)
        } else {
            RegionRelease::Resident(value, ep, slot)
        });
    }
    for part in parts {
        part.release_after.sort_unstable_by_key(|release| {
            let (value, ep) = release.key();
            (value.0, ep.0)
        });
    }
}

/// Validated placement and immutable port and release schedules. A Device
/// invocation is stateless and owns its compiled runtime. Each execution
/// context supplies its own stream, storage, validation and publication.
struct RegionProgram {
    resident_count: usize,
    layouts: BoundaryLayouts,
    #[cfg(test)]
    slots: RegionSlots,
    graph: Arc<Graph>,
    inputs: TensorInputPlan,
    boundary_ports: std::sync::OnceLock<BoundaryPorts>,
    weights: Arc<WeightStore>,
    plan: ProgramPlan,
    primary: Option<EpId>,
    providers: HashMap<EpId, Arc<dyn ExecutionProvider>>,
    steps: Vec<RegionStep>,
    outputs: Box<[OutputSlot]>,
    // First call per distinct runtime, in execution order. Sibling contexts
    // share these indices but never a cached health result.
    device_runtimes: smallvec::SmallVec<usize, 1>,
    placement_report: String,
    device_scratch_bytes: usize,
    build: NativeRegionBuild,
    shared: SharedBoundaryPlan,
}

/// A priced session and its verification sibling share the same immutable
/// cuts. The report owns the compiled plan once placement is published.
enum ProgramPlan {
    Execution(HeterogeneousPlan),
    Reported(crate::PlacementPlan),
}

impl std::ops::Deref for ProgramPlan {
    type Target = HeterogeneousPlan;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Execution(plan) => plan,
            Self::Reported(report) => &report.heterogeneous,
        }
    }
}

impl RegionProgram {
    fn index_device_runtimes(steps: &[RegionStep]) -> smallvec::SmallVec<usize, 1> {
        let mut first = smallvec::SmallVec::<usize, 1>::new();
        for (index, step) in steps.iter().enumerate() {
            let RegionTarget::Device(call) = &step.runner else {
                continue;
            };
            if !first.iter().any(|&prior| {
                call.invocation
                    .shares_runtime_with(&steps[prior].device_call().invocation)
            }) {
                first.push(index);
            }
        }
        first
    }

    fn first_device(&self) -> Option<usize> {
        self.device_runtimes.first().copied()
    }

    fn native_steps(&self) -> impl Iterator<Item = (&Partition, &RegionStep, NativeRegionId)> {
        self.plan
            .partitions
            .iter()
            .zip(&self.steps)
            .filter_map(|(source, step)| match step.runner {
                RegionTarget::Native(index) => Some((source, step, index)),
                RegionTarget::Device(_) => None,
            })
    }
}

/// Keep the exact compiler policy, fallback and resource authority of
/// the selected cover. Never run placement again for a verify context.
struct NativeRegionBuild {
    model_path: Option<PathBuf>,
    limits: OnnxLoadLimits,
    preparation: crate::PreparationOptions,
    log_growing_symbols: bool,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    extracted_fallback: Option<Arc<dyn ExecutionProvider>>,
    fallback: Option<Arc<dyn ExecutionProvider>>,
}

/// Mutable resources for one execution context. In particular an alias
/// authorization belongs to the exact writer that approved it.
pub(crate) struct RegionRouting {
    program: Arc<RegionProgram>,
    pub(crate) instance: nxrt_ep_api::executor_artifacts::ExecutorInstanceId,
    pub(crate) workspace_locations: std::sync::OnceLock<Box<[String]>>,
    transfers: TransferRecovery,
    inputs: SuppliedHostInputs,
    private_feed: Option<(NativeRegionId, ValueId)>,
    // Authorizations belong to this exact compiled writer, never its sibling.
    persistent_aliases: HashSet<(ValueId, ValueId)>,
    // Only port identities and empty binding capacity survive a call.
    scratch_bindings: HostBindings<'static>,
    scratch_values: residents::ResidentScratch,
    // The session-facing owner can differ from every private compiler.
    pub(crate) host_output_allocator: crate::HostTensorAllocator,
    leases: BoundaryLeases,
    // Stays set after failed retirement, even if a prefix was restored.
    pub(crate) private_arena: bool,
    last_transfer_count: usize,
    #[cfg(test)]
    last_release_counts: Vec<usize>,
}

struct BuiltRegion {
    executor: Executor,
    inputs: Vec<(ValueId, String)>,
    outputs: Vec<ValueId>,
}

impl NativeRegionBuild {
    fn compile(
        &self,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        partition: &Partition,
        provider: &Arc<dyn ExecutionProvider>,
        offer: Option<&SourceRegionClaim>,
        host_preparation: &mut Option<nxrt_ir::graph_rewrite::PassContext>,
    ) -> Result<ControlFlow<SessionError, BuiltRegion>> {
        let extraction = match offer {
            None => extract_subgraph(graph, partition),
            Some(offer) => extract_compiled_host_region(
                graph,
                partition,
                offer,
                provider.as_ref(),
                host_preparation.get_or_insert_with(|| {
                    let context = self.preparation.pass_context(weights);
                    if let Some(path) = self.model_path.as_deref() {
                        context.with_model_path(path)
                    } else {
                        context
                    }
                }),
                self.execution_resources.as_ref(),
            )
            .map_err(|error| partition.build_error(graph, provider.name(), error))?,
        };
        let extracted_fallback = self
            .extracted_fallback
            .as_ref()
            .filter(|_| partition.execution == PartitionExecution::Extracted);
        // A compiling facade cannot supply an extracted region's leaf kernels.
        let fallback_ep = extracted_fallback
            .filter(|provider| provider.host_region_compiler().is_none())
            .cloned()
            .or_else(|| self.fallback.clone());
        let native_body = extraction.leaf.is_some();
        let leaf = extraction.leaf.unwrap_or_else(|| provider.clone());
        let executor = match crate::session_build::build_region(
            extraction.graph,
            Arc::clone(weights),
            leaf,
            self.preparation,
            self.log_growing_symbols,
            crate::executor::BuildEnvironment {
                load_limits: self.limits,
                fallback_ep,
                execution_resources: self.execution_resources.clone(),
                node_state_scope: None,
                shared_weights: self.shared_weights.clone(),
                model_path: self.model_path.clone(),
            },
        ) {
            Ok(executor) => executor,
            // Only an extracted caller-bound port can decline. Do not infer
            // retryability from the public session error after conversion.
            Err(error @ nxrt_executor::RuntimeError::UnsupportedRegionBoundary { .. })
                if partition.is_extracted() =>
            {
                return Ok(ControlFlow::Break(partition.build_error(
                    graph,
                    provider.name(),
                    error.into(),
                )));
            }
            Err(error) => return Err(partition.build_error(graph, provider.name(), error.into())),
        };
        let compiled = executor.graph();
        if native_body {
            if !offer.is_some_and(|claim| preserves_host_ports(graph, claim, compiled))
                || extraction
                    .input_feeds
                    .iter()
                    .any(|(id, name)| compiled.value(*id).name.as_deref() != Some(name.as_str()))
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' changed the prepared Host ports during optimization. Preserve their identity, order and geometry",
                    provider.name()
                )));
            }
            executor.validate_routed_host_program(self.execution_resources.as_ref())?;
        } else if compiled.outputs().len() != extraction.output_values.len()
            || compiled
                .outputs()
                .iter()
                .zip(&extraction.output_values)
                .any(|(&id, &source)| {
                    compiled.value(id).name.as_deref() != Some(subgraph_value_name(source).as_str())
                })
        {
            return Err(SessionError::Internal(format!(
                "provider '{}' changed the ordered region outputs. Preserve the extracted ports during compilation",
                provider.name()
            )));
        }
        Ok(ControlFlow::Continue(BuiltRegion {
            executor,
            inputs: extraction.input_feeds,
            outputs: extraction.output_values,
        }))
    }
}

impl RegionRouting {
    pub(crate) fn publish_placement(
        &mut self,
        prepared: crate::placement::PreparedPlacement,
    ) -> Result<()> {
        let Some(program) = Arc::get_mut(&mut self.program) else {
            return Err(SessionError::Internal(
                "region program was shared before placement publication. Publish the plan before creating verification contexts".into(),
            ));
        };
        let ProgramPlan::Execution(plan) = &mut program.plan else {
            return Err(SessionError::Internal(
                "region program already has a placement report. Publish placement only once".into(),
            ));
        };
        program.plan = ProgramPlan::Reported(prepared.bind(plan)?);
        Ok(())
    }

    pub(crate) fn placement_plan(&self) -> Option<&crate::PlacementPlan> {
        match &self.program.plan {
            ProgramPlan::Execution(_) => None,
            ProgramPlan::Reported(report) => Some(report),
        }
    }

    /// Device invocation admission already proved an empty inventory.
    /// Only extracted ports require a translation back to source nodes.
    pub(crate) fn visit_region_states<'a>(
        routes: Option<&Self>,
        native: impl Iterator<Item = nxrt_executor::RegionStateAccess<'a>>,
        visitor: &mut nxrt_executor::StateVisitor<'_>,
    ) -> Result<()> {
        let mut states = nxrt_executor::RegionNodeStates::default();
        let mut mapping = routes.map(|r| (&r.program.graph, r.program.native_steps()));
        for (index, region) in native.enumerate() {
            if let Some((graph, steps)) = &mut mapping {
                let Some((partition, _, _)) = steps.next().filter(|(_, _, id)| id.0 == index)
                else {
                    return Err(SessionError::Internal(
                        "region state inventory lost Native executor order. Rebuild the session"
                            .into(),
                    ));
                };
                states = states
                    .with_mapped(region, |local, prepared| {
                        partition.state_source(graph, local, prepared)
                    })
                    .map_err(|error| SessionError::UnsupportedExecutionState {
                        reason: format!(
                            "Native executor {index} cannot map its semantic state: {error}"
                        ),
                    })?;
            } else {
                states = states.with_identity(region)?;
            }
        }
        if mapping.is_some_and(|(_, mut steps)| steps.next().is_some()) {
            return Err(SessionError::Internal(
                "region state inventory omitted Native executors. Rebuild the session".into(),
            ));
        }
        Ok(states.visit(visitor)?)
    }

    /// A single compiled region may still omit unused inputs or forward
    /// outputs outside Compute. Independent invocations cannot route those.
    pub(crate) fn whole_device_kernel(
        &self,
    ) -> Option<(
        &crate::PluginExecutionProvider,
        &nxrt_ep_api::abi::PluginCompiledKernel,
    )> {
        let [part] = self.program.steps.as_slice() else {
            return None;
        };
        let RegionTarget::Device(call) = &part.runner else {
            return None;
        };
        if !part
            .input_feeds
            .iter()
            .all(|f| matches!(f.source, InputSource::External))
            || !part.input_feeds.iter().map(|f| f.value).eq(self
                .program
                .graph
                .inputs()
                .iter()
                .copied())
            || part.output_values.as_slice() != self.program.graph.outputs()
        {
            return None;
        }
        let owner = self
            .program
            .providers
            .get(&part.ep)?
            .as_any()?
            .downcast_ref()?;
        Some((owner, call.invocation.kernel()))
    }
}

impl SessionPlan {
    #[cfg(test)]
    pub(crate) fn build(
        plan: HeterogeneousPlan,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement],
        memory_owner: &Arc<dyn ExecutionProvider>,
        execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        RegionPlanBuilder {
            weights,
            providers,
            memory_owner,
            execution_resources,
            log_growing_symbols: false,
            preparation: crate::PreparationOptions::Fixed,
            limits,
            shared_weights: None,
        }
        .build(plan, graph)
    }
}

/// The allocation owner can differ from every private compiler. Keep the
/// selected providers, grants and source authority together until binding.
pub(super) struct RegionPlanBuilder<'a> {
    pub weights: &'a Arc<WeightStore>,
    pub providers: &'a [ProviderPlacement],
    pub memory_owner: &'a Arc<dyn ExecutionProvider>,
    pub execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub log_growing_symbols: bool,
    pub preparation: crate::PreparationOptions,
    pub limits: &'a OnnxLoadLimits,
    pub shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
}

/// Only a provisional selection may decline its extracted boundaries.
/// Compiled Device calls have already bound their initializer grants.
enum RegionBindings<'a> {
    Assigned,
    Candidate {
        extracted_fallback: Option<&'a Arc<dyn ExecutionProvider>>,
    },
    CompiledDevice {
        kernels: Vec<nxrt_ep_api::abi::PluginCompiledKernel>,
        scratch_bytes: usize,
    },
}

impl RegionPlanBuilder<'_> {
    pub(super) fn build<'g>(
        self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
    ) -> Result<SessionPlan> {
        self.bind_native(plan, source, RegionBindings::Assigned)?
            .ok_or_else(|| {
                SessionError::Internal("a selected region plan declined during binding".into())
            })
    }

    pub(super) fn try_candidate<'g>(
        self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
        extracted_fallback: Option<&Arc<dyn ExecutionProvider>>,
    ) -> Result<Option<SessionPlan>> {
        self.bind_native(
            plan,
            source,
            RegionBindings::Candidate { extracted_fallback },
        )
    }

    fn bind_native<'g>(
        mut self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
        bindings: RegionBindings<'_>,
    ) -> Result<Option<SessionPlan>> {
        self.preparation = plan.host_preparation.unwrap_or(self.preparation);
        self.execution_resources = self
            .execution_resources
            .as_ref()
            .map(|resources| {
                resources.bind_initializer_sources(self.weights.retained_external_mappings())
            })
            .transpose()?;
        let graph = plan
            .legalized_graph
            .clone()
            .unwrap_or_else(|| source.into().retain());
        self.assemble(plan, graph, bindings)
    }

    fn assemble(
        self,
        plan: HeterogeneousPlan,
        graph: Arc<Graph>,
        bindings: RegionBindings<'_>,
    ) -> Result<Option<SessionPlan>> {
        let Self {
            weights,
            providers,
            memory_owner,
            execution_resources,
            log_growing_symbols,
            preparation,
            limits,
            shared_weights,
        } = self;
        let provisional = matches!(bindings, RegionBindings::Candidate { .. });
        let (extracted_fallback, device_kernels, device_scratch_bytes) = match bindings {
            RegionBindings::CompiledDevice {
                kernels,
                scratch_bytes,
            } => (None, kernels, scratch_bytes),
            RegionBindings::Assigned => (None, Vec::new(), 0),
            RegionBindings::Candidate { extracted_fallback } => (extracted_fallback, Vec::new(), 0),
        };
        if plan
            .host_offer_weights
            .as_ref()
            .is_some_and(|owner| !owner.ptr_eq(&Arc::downgrade(weights)))
        {
            return Err(SessionError::Internal(
                "selected Host cover no longer uses the initializer store from discovery; execute with the original store or query new offers".into(),
            ));
        }
        let provider_by_ep: HashMap<EpId, Arc<dyn ExecutionProvider>> = providers
            .iter()
            .map(|slot| {
                // Use the exact offer issuer. Allocation ownership is unchanged.
                let provider = plan.host_execution_provider(slot.ep, &slot.provider)?;
                Ok((slot.ep, Arc::clone(provider)))
            })
            .collect::<Result<_>>()?;

        if device_kernels.is_empty()
            && plan
                .partitions
                .iter()
                .any(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
            && let Some(placement_summary) =
                host_exclusive_conflict(&plan.partitions, |ep| provider_by_ep.get(&ep))
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
        }

        for &(from, to) in plan.shared_host_boundaries.iter() {
            if !provider_by_ep
                .get(&from)
                .zip(provider_by_ep.get(&to))
                .is_some_and(|(from, to)| shares_host_boundary(from, to))
            {
                return Err(SessionError::Internal(format!(
                    "Host boundary sharing between EpId({}) and EpId({}) lost its allocator proof; replan with the configured provider instances",
                    from.0, to.0,
                )));
            }
        }

        let transfers = plan.resolve_transfers(&graph)?;
        // The owner can be a separate authority even on an all-Device plan.
        // A compiler's domain alone does not admit the session's output copies.
        if let Some(resources) = &execution_resources {
            resources.validate_provider(memory_owner.as_ref())?;
        }
        let host_output_allocator = crate::HostTensorAllocator::new(memory_owner.clone())?;
        // Consume each slot exactly once, before compiling any Host region.
        let mut device_kernels: Vec<_> = device_kernels.into_iter().map(Some).collect();
        let bound_partitions = plan
            .partitions
            .iter()
            .map(|part| {
                let provider = provider_by_ep.get(&part.ep).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "heterogeneous plan references missing EpId({}); rebuild the cover with the configured providers",
                        part.ep.0,
                    ))
                })?;
                // Check every participant before the first Host Compile. An
                // unused fallback need not join the caller's resource domain.
                if let Some(resources) = &execution_resources {
                    resources.validate_provider(provider.as_ref())?;
                }
                if let PartitionExecution::CompiledHost(offer) = &part.execution
                    && (plan.host_offer_weights.is_none() || offer.source.is_none())
                {
                    return Err(SessionError::Internal(
                        "Host candidate has no bound discovery context; execute the selected cover after resource admission".into(),
                    ));
                }
                let device = match &part.execution {
                    PartitionExecution::CompiledDevice(_, DeviceRegionInputs::Bound(slot, inputs)) => {
                        let kernel = device_kernels.get_mut(slot.0).and_then(Option::take).ok_or_else(|| {
                            SessionError::Internal(format!(
                                "selected Device region {:?} has no unique compiled kernel at slot {}. Use the original InferenceSession or recompile the complete cover",
                                part.nodes, slot.0
                            ))
                        })?;
                        Some((inputs.as_ref(), kernel))
                    }
                    PartitionExecution::CompiledDevice(_, DeviceRegionInputs::Admitted(_)) => {
                        return Err(SessionError::Internal(
                            "selected Device regions need their compiled runtime. Compile the selected cover before execution".into(),
                        ));
                    }
                    PartitionExecution::CompiledHost(_) | PartitionExecution::Extracted => None,
                };
                Ok((provider, part.selected_source_offer(&graph, provider)?, device))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(extra) = device_kernels.iter().position(Option::is_some) {
            return Err(SessionError::Internal(format!(
                "Device compiler returned an unclaimed kernel at slot {extra}. Return exactly one kernel per selected region in offer order"
            )));
        }

        let has_compiled_regions = plan
            .partitions
            .iter()
            .any(|part| part.execution != PartitionExecution::Extracted);
        let build = NativeRegionBuild {
            preparation,
            log_growing_symbols,
            limits: *limits,
            model_path: plan.host_model_path.clone(),
            execution_resources,
            shared_weights,
            // Verification can only need this extra owner when a source
            // partition still has to be extracted. Closed regions have
            // already selected all their providers.
            extracted_fallback: extracted_fallback
                .filter(|_| plan.partitions.iter().any(Partition::is_extracted))
                .cloned(),
            fallback: providers
                .iter()
                .find(|entry| {
                    entry.provider.device_type() == DeviceType::Cpu
                        && (!has_compiled_regions
                            || entry.provider.host_region_compiler().is_none())
                })
                .map(|entry| Arc::clone(&entry.provider)),
        };
        let mut host_preparation = None;
        let mut build_native = |partition: &Partition,
                                provider: &Arc<dyn ExecutionProvider>,
                                offer: Option<&SourceRegionClaim>| {
            match build.compile(
                &graph,
                weights,
                partition,
                provider,
                offer,
                &mut host_preparation,
            )? {
                ControlFlow::Continue(region) => Ok(Some(region)),
                ControlFlow::Break(error) if provisional => {
                    tracing::trace!(%error, "declining provisional extracted boundary");
                    Ok(None)
                }
                ControlFlow::Break(error) => Err(error),
            }
        };
        // Check every tentative boundary before the first Host Compile.
        // An all-extracted plan can bind in a single pass without staging.
        let preflight = provisional && has_compiled_regions;
        let mut extracted = Vec::new();
        if preflight {
            for (partition, (provider, offer, _)) in plan.partitions.iter().zip(&bound_partitions) {
                if partition.is_extracted() {
                    let Some(region) = build_native(partition, provider, *offer)? else {
                        return Ok(None);
                    };
                    extracted.push(region);
                }
            }
        }
        let mut extracted = extracted.into_iter();

        let mut slots = RegionSlots::default();
        let mut native = smallvec::SmallVec::<Executor, 1>::with_capacity(
            plan.partitions.len().saturating_sub(device_kernels.len()),
        );
        let mut steps = Vec::with_capacity(plan.partitions.len());
        let mut device_ports = HashMap::new();
        let mut device_disposition = None;
        for (index, (partition, (provider, offer, device))) in
            plan.partitions.iter().zip(bound_partitions).enumerate()
        {
            if let Some((inputs, kernel)) = device {
                let disposition = if kernel.supports_device_stream() {
                    PluginOutputDisposition::Resident
                } else {
                    PluginOutputDisposition::Host
                };
                if *device_disposition.get_or_insert(disposition) != disposition {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "Device region {index} changed the submission lane's stream capability. Compile all Device regions on one runtime"
                        ),
                    });
                }
                let dispositions = vec![disposition; partition.outputs.len()];
                let ports = DevicePorts::plan(
                    index,
                    partition.ep,
                    inputs,
                    &partition.outputs,
                    &mut device_ports,
                );
                let input_feeds = inputs
                    .iter()
                    .map(|&value| {
                        RegionInput::plan(
                            &graph,
                            &plan,
                            &transfers,
                            &mut slots,
                            partition,
                            value,
                            subgraph_value_name(value),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                if disposition == PluginOutputDisposition::Host
                    && let Some(feed) = input_feeds
                        .iter()
                        .find(|feed| matches!(feed.source, InputSource::Resident))
                {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "Device region {index} input '{}' requires a resident Device value. Select a stream-aware plugin or use a Host boundary",
                            feed.name
                        ),
                    });
                }
                steps.push(RegionStep {
                    ep: partition.ep,
                    input_feeds,
                    output_slots: slots.outputs(&partition.outputs, partition.ep),
                    output_values: partition.outputs.clone(),
                    release_after: Vec::new(),
                    runner: RegionTarget::Device(DeviceCall {
                        invocation: kernel.prepare_device_invocation(&dispositions)?,
                        ports,
                        max_calls: 1,
                        independent_cpu: 0,
                    }),
                });
                continue;
            }
            let BuiltRegion {
                executor,
                inputs: input_feeds,
                outputs: output_values,
            } = if preflight && partition.is_extracted() {
                extracted
                    .next()
                    .expect("extracted regions follow plan order")
            } else {
                let Some(region) = build_native(partition, provider, offer)? else {
                    return Ok(None);
                };
                region
            };
            steps.push(RegionStep {
                ep: partition.ep,
                input_feeds: input_feeds
                    .into_iter()
                    .map(|(value, name)| {
                        RegionInput::plan(
                            &graph, &plan, &transfers, &mut slots, partition, value, name,
                        )
                    })
                    .collect::<Result<_>>()?,
                output_slots: slots.outputs(&output_values, partition.ep),
                output_values,
                runner: {
                    let index = NativeRegionId(native.len());
                    native.push(executor);
                    RegionTarget::Native(index)
                },
                release_after: Vec::new(),
            });
        }

        let outputs = plan_outputs(&graph, &steps, &slots)?;
        let layouts = BoundaryLayouts::plan(&graph, &steps, slots.len())?;
        if device_disposition == Some(PluginOutputDisposition::Host) {
            plan_inline_destinations(&mut steps);
        }
        plan_releases(&outputs, &mut steps);
        if device_disposition == Some(PluginOutputDisposition::Resident) {
            plan_fixed_spans(&mut steps, &device_ports);
            plan_device_submissions(&plan, &mut steps, &native);
        }
        let program = Arc::new(RegionProgram {
            resident_count: slots.len(),
            #[cfg(test)]
            slots,
            inputs: TensorInputPlan::new(&graph),
            boundary_ports: Default::default(),
            shared: SharedBoundaryPlan::plan(&graph, &plan, &provider_by_ep, &steps, &layouts)?,
            layouts,
            build,
            outputs,
            device_runtimes: RegionProgram::index_device_runtimes(&steps),
            placement_report: placement_summary(&plan, &graph, providers),
            graph,
            weights: Arc::clone(weights),
            plan: ProgramPlan::Execution(plan),
            // A Device cover keeps the session-facing allocator on Host.
            primary: providers.first().map(|slot| slot.ep),
            providers: provider_by_ep,
            steps,
            device_scratch_bytes,
        });
        let routes = RegionRouting::new(program, &native, host_output_allocator)?;
        eprintln!(
            "[onnx-genai-info] heterogeneous placement: {}",
            routes.placement_report()
        );
        Ok(Some(SessionPlan::routed(native, routes)))
    }
}

impl RegionRouting {
    fn new(
        program: Arc<RegionProgram>,
        native: &[Executor],
        host_output_allocator: crate::HostTensorAllocator,
    ) -> Result<Self> {
        Ok(Self {
            instance: nxrt_executor::issue_executor_instance_id()?,
            workspace_locations: Default::default(),
            leases: BoundaryLeases::default(),
            private_arena: false,
            transfers: TransferRecovery::default(),
            inputs: program.inputs.arguments(),
            private_feed: program.steps.iter().find_map(|part| {
                let RegionTarget::Native(index) = part.runner else {
                    return None;
                };
                if native[index.0].device_id().is_host_accessible() {
                    return None;
                }
                part.input_feeds
                    .iter()
                    .find(|feed| matches!(feed.source, InputSource::External))
                    .map(|feed| (index, feed.value))
            }),
            persistent_aliases: Default::default(),
            scratch_bindings: Default::default(),
            scratch_values: Default::default(),
            host_output_allocator,
            program,
            last_transfer_count: 0,
            #[cfg(test)]
            last_release_counts: Vec::new(),
        })
    }

    /// Reuse validated Device calls and routing. Each Native executor owns a
    /// fresh generation, its private compiler products and its own workspace.
    pub(crate) fn verify_context(
        &self,
        primary: &[Executor],
        header: crate::sibling_storage::SiblingHeaderCredit,
    ) -> Result<crate::sibling_storage::OwnedSibling> {
        let program = &self.program;
        let mut native = smallvec::SmallVec::<Executor, 1>::with_capacity(primary.len());
        let mut host_preparation = None;
        for (partition, part, index) in program.native_steps() {
            let provider = &program.providers[&partition.ep];
            let offer = partition.selected_source_offer(&program.graph, provider)?;
            let original = primary.get(index.0).filter(|_| index.0 == native.len()).ok_or_else(|| {
                SessionError::Internal(format!(
                    "verify region {} has no matching primary executor. Rebuild the selected region schedule",
                    index.0
                ))
            })?;
            // A shared source has the exact ordered ports validated at
            // selection. Rebuild only its lane-local resources and kernels.
            if let Some(verify) = original.try_build_verify_context()? {
                native.push(verify);
                continue;
            }
            let built = match program.build.compile(
                &program.graph,
                &program.weights,
                partition,
                provider,
                offer,
                &mut host_preparation,
            )? {
                ControlFlow::Continue(region) => region,
                ControlFlow::Break(error) => return Err(error),
            };
            if built.outputs != part.output_values
                || !built
                    .inputs
                    .iter()
                    .map(|(id, name)| (*id, name))
                    .eq(part.input_feeds.iter().map(|feed| (feed.value, &feed.name)))
            {
                return Err(SessionError::Internal(format!(
                    "verify region {} changed its ordered boundary ports. Rebuild the session with stable provider offers",
                    index.0
                )));
            }
            native.push(built.executor);
        }
        let routes = Self::new(program.clone(), &native, self.host_output_allocator.clone())?;
        let mut sibling = crate::sibling_storage::OwnedSibling::try_new(
            SessionPlan::routed(native, routes),
            header,
        )?;
        if self.leases.warmed() {
            let (routes, _) = sibling
                .routed_mut()
                .expect("just constructed a routed plan");
            routes.warmup_boundaries(None)?;
        }
        Ok(sibling)
    }

    pub(crate) fn validate_private_outputs(
        &self,
        native: &[Executor],
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        // A pending transfer could keep a private owner past restoration.
        // Every boundary here must be consumed synchronously in place.
        if native.is_empty() {
            return Err(SessionError::UnsupportedModel { reason: "private Host replay needs an owning Native region. Use ordinary execution for a forwarding-only graph".into() });
        }
        if self.program.first_device().is_some()
            || !self.program.plan.transfers.is_empty()
            || self
                .program
                .graph
                .inputs()
                .iter()
                .any(|&v| self.program.graph.is_initializer(v))
            || self.program.graph.outputs().iter().any(|&v| {
                self.program
                    .graph
                    .value(v)
                    .tensor_dtype()
                    .is_none_or(|d| d.bit_size() == 0)
            })
            || native
                .iter()
                .any(|child| child.provider().defers_device_validation())
        {
            return Err(SessionError::UnsupportedModel {
                reason: "private Host replay requires synchronous tensor regions with fixed-width outputs, immutable initializers and no asynchronous transfer owners. Use ordinary session execution for this plan".into(),
            });
        }
        // Replay may replace scratch, never the authority for output copies.
        if !self
            .host_output_allocator
            .host_payload_funding()
            .is_some_and(|proof| funding.matches_host_payload(&proof))
        {
            return Err(SessionError::UnsupportedModel {
                reason: "private output copies require the same Host funding as the region buffers. Bind the session's original Host authority".into(),
            });
        }
        Ok(())
    }

    // A previous failure may belong to a later region or a sibling lane.
    // Reject it before reserving scratch or letting an earlier writer run.
    // This snapshot never substitutes for admission at actual submission.
    pub(crate) fn settle_submissions(&mut self) -> Result<()> {
        self.transfers.settle()?;
        for &index in &self.program.device_runtimes {
            self.program.steps[index]
                .device_call()
                .invocation
                .ensure_not_quarantined()?;
        }
        Ok(())
    }

    pub(crate) fn capture_decline(&self) -> crate::CaptureDeclineReport {
        crate::CaptureDeclineReport::graph(if self.program.first_device().is_some() {
            "Device regions require a retained execution_lane for replay. Run with current feeds and bindings on the lane or run eagerly"
        } else {
            "Routed Native regions require per-call binding and publication. Run this plan eagerly with the same bindings"
        })
    }

    pub(crate) fn warmup_boundaries(&mut self, verify: Option<&mut Self>) -> Result<()> {
        if verify
            .as_ref()
            .is_some_and(|v| !Arc::ptr_eq(&self.program, &v.program))
        {
            return Err(SessionError::Internal(
                "verification boundaries require the original region program".into(),
            ));
        }
        self.program
            .shared
            .warmup(&mut self.leases, verify.map(|v| &mut v.leases))
    }

    pub(crate) fn placement_report(&self) -> &str {
        &self.program.placement_report
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn compiled_host_partition_count(&self) -> usize {
        self.program
            .plan
            .partitions
            .iter()
            .filter(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
            .count()
    }

    pub(crate) fn weights(&self) -> &Arc<WeightStore> {
        &self.program.weights
    }

    pub(crate) fn graph(&self) -> &Graph {
        &self.program.graph
    }

    fn ensure_device_stream(&self, lane: &mut DeviceLane) -> Result<()> {
        if self.program.first_device().is_some() && lane.stream.is_none() {
            lane.stream = self.open_device_stream()?;
        }
        Ok(())
    }

    fn open_device_stream(&self) -> Result<Option<nxrt_ep_api::abi::PluginDeviceStream>> {
        let partition = &self.program.steps[self
            .program
            .first_device()
            .expect("selected Device cover has a Device partition")];
        let call = partition.device_call();
        if !call.invocation.kernel().supports_device_stream() {
            return Ok(None);
        }
        call.invocation.open_device_stream().map(Some).map_err(|error| {
            let provider = self.program.providers[&partition.ep].name();
            SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "provider '{provider}' could not open the planned Device stream: {error}; select a stream-capable plugin or use a CPU session"
                ),
            }
        })
    }

    pub(crate) fn primary_device(&self) -> DeviceId {
        self.program
            .primary
            .map_or_else(DeviceId::cpu, |ep| self.program.providers[&ep].device_id())
    }

    #[cfg(test)]
    pub(crate) fn last_transfer_count(&self) -> usize {
        self.last_transfer_count
    }

    #[cfg(test)]
    pub(crate) fn last_release_count(&self, value: ValueId, ep: EpId) -> usize {
        self.program
            .slots
            .get(value, ep)
            .ok()
            .and_then(|slot| self.last_release_counts.get(slot.0))
            .copied()
            .unwrap_or(0)
    }

    /// Transfer directly into the unique destination allocation. The plan
    /// schedules one download per Host mirror and publishes that mirror if
    /// a consumer also needs a graph result.
    fn device_readback(
        source: &mut RegionValue,
        lane: &mut DeviceLane,
        owner: &Arc<dyn ExecutionProvider>,
        layout: &BoundaryLayout,
        ReadbackUse {
            private,
            last_reader,
        }: ReadbackUse,
    ) -> Result<ResidentValue> {
        let ports = lane
            .workspace
            .as_mut()
            .filter(|_| private)
            .map(|w| &mut w.bindings.ports);
        let port = match source {
            RegionValue::Readback(slot) => {
                let port = slot.as_ref().ok_or_else(|| SessionError::Internal(
                    "completed download already moved to a previous reader. Rebuild the region release schedule".into()
                ))?;
                if !Arc::ptr_eq(port.provider(), owner) || !last_reader {
                    // A different allocator needs its own realization. Keep
                    // the source intact until its final planned consumer.
                    if port.len() != layout.bytes {
                        return Err(SessionError::Internal(format!(
                            "Device readback returned {} bytes for {:?} {:?}. Check the compiled output geometry",
                            port.len(),
                            layout.dtype,
                            layout.shape
                        )));
                    }
                    let mut destination = ResidentValue::allocate(layout, owner.clone())?;
                    owner.copy_from_host(port, destination.buffer_mut())?;
                    return Ok(destination);
                }
                slot.take().expect("checked live download")
            }
            RegionValue::Opaque(device) => {
                let Some(stream) = &lane.stream else {
                    return Err(SessionError::Internal(
                        "resident output lost its Device stream. Rebuild the execution lane".into(),
                    ));
                };
                stream.readback_port(device, owner, ports)?
            }
            RegionValue::FixedOutput {
                sequence_start,
                call,
                output,
            } => {
                let Some(FixedSequence::Prepared { sequence, .. }) = lane
                    .fixed_sequences
                    .as_ref()
                    .and_then(|sequences| sequences.starts.get(sequence_start))
                else {
                    return Err(SessionError::Internal(format!(
                        "fixed Device sequence starting at region #{sequence_start} has no prepared calls in its lane; rebuild the execution lane"
                    )));
                };
                let _span = nxrt_tracer::current_context()
                    .or_else(nxrt_tracer::global_context)
                    .map(|trace| {
                        trace.span(
                            if sequence.is_captured() {
                                "session.captured_device_readback"
                            } else {
                                "session.fixed_device_readback"
                            },
                            "session",
                        )
                    });
                sequence.readback_port(*call, *output, owner, ports)?
            }
            _ => unreachable!("Device readback requires a completed Device result"),
        };
        ResidentValue::mirror(port, layout, private)
    }

    fn materialize_on(
        layout: &BoundaryLayout,
        transfer: Transfer,
        source_slot: RegionSlot,
        target_slot: RegionSlot,
        batch: &mut TransferBatch<'_>,
        lane: &mut DeviceLane,
        action: Materialization,
    ) -> Result<()> {
        let value = transfer.value;
        let owner = batch.owner;
        let residents = &mut *batch.residents;
        let source = residents.get_mut(source_slot).ok_or_else(|| {
            SessionError::Internal(format!(
                "authoritative value {} on EpId({}) is not resident",
                value.0, transfer.from_ep.0
            ))
        })?;
        if let Materialization::Readback(usage) = action {
            if !owner.device_id().is_host_accessible()
                || matches!(source, RegionValue::Buffer(_) | RegionValue::Strings(_))
            {
                return Err(SessionError::Internal(format!(
                    "Device readback for value #{} needs a completed Device result and a Host destination",
                    value.0,
                )));
            }
            let destination = Self::device_readback(source, lane, owner, layout, usage)?;
            residents.insert(target_slot, RegionValue::Buffer(destination))?;
            return Ok(());
        }
        let RegionValue::Buffer(source) = source else {
            return Err(SessionError::Internal(format!(
                "planned buffer copy for value #{} requires a resident buffer",
                value.0
            )));
        };
        let logical_bytes = layout.bytes;
        if source.buffer().len() < logical_bytes {
            return Err(SessionError::Internal(format!(
                "transfer of value #{} needs {logical_bytes} source bytes, got {}. Check the compiled output layout",
                value.0,
                source.buffer().len()
            )));
        }
        let mut destination = ResidentValue::allocate(layout, Arc::clone(owner))?;
        if logical_bytes == 0 {
            // Zero-element tensors allocate a 1-byte backing placeholder; do
            // not read or transfer that uninitialized dummy byte.
        } else if matches!(action, Materialization::CopyToCpu) {
            let dst = destination.buffer_mut();
            if !dst.device().is_host_accessible() || dst.len() < logical_bytes {
                return Err(SessionError::Internal(format!(
                    "device-to-host transfer destination has {} bytes, expected at least {logical_bytes} Host-accessible bytes",
                    dst.len()
                )));
            }
            let ptr = dst.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>();
            if ptr.is_null() {
                return Err(SessionError::Internal(
                    "device-to-host transfer destination pointer is null".into(),
                ));
            }
            // SAFETY: the destination EP allocated `dst`, its device is
            // host-accessible, and the mutable borrow is exclusive for
            // `logical_bytes`. `copy_to_host_uninit` stays sound on
            // uninitialized `HostAllocator` buffers.
            let host = unsafe { std::slice::from_raw_parts_mut(ptr, logical_bytes) };
            source.owner.copy_to_host_uninit(source.buffer(), host)?;
        } else {
            return batch.submit(
                transfer,
                source_slot,
                target_slot,
                destination,
                logical_bytes,
            );
        }
        residents.insert(target_slot, RegionValue::Buffer(destination))?;
        Ok(())
    }

    fn run_native_partition(
        &mut self,
        execution: RegionExecution<'_>,
        partition_index: usize,
        inputs: RegionInputs<'_>,
        residents: &mut RegionValues,
        mut lane: Option<&mut DeviceLane>,
        plan: Option<&mut HostBindings<'_>>,
    ) -> Result<()> {
        let part = &self.program.steps[partition_index];
        let caller = plan.and_then(|plan| plan.caller(partition_index));
        let ep = part.ep;
        let owner =
            self.program.providers.get(&ep).ok_or_else(|| {
                SessionError::Internal(format!("missing partition EpId({})", ep.0))
            })?;
        let input_feeds = &part.input_feeds;
        let consumer = Arc::clone(execution.provider());
        let mut batch = TransferBatch::new(residents, owner, &mut self.transfers);
        for input in input_feeds {
            if let InputSource::Materialize {
                transfer,
                source,
                action,
            } = input.source
            {
                let lane = lane.as_deref_mut().ok_or_else(|| SessionError::Internal(format!(
                    "region {partition_index} cannot materialize value #{} while a Device submission is pending. Fence the producer first.", transfer.value.0
                )))?;
                Self::materialize_on(
                    self.program.layouts.get(input.slot)?,
                    transfer,
                    source,
                    input.slot,
                    &mut batch,
                    lane,
                    action,
                )?;
                self.last_transfer_count += 1;
            }
        }
        batch.before_consumer(&consumer)?;
        let output_values = &part.output_values;
        let mut normal_inputs = smallvec::SmallVec::<(&str, RegionFeed<'_>), 4>::new();
        let mut loans = smallvec::SmallVec::<(&str, crate::HostTensorRef<'_>), 4>::new();
        for RegionInput {
            value,
            name,
            slot,
            source,
            ..
        } in input_feeds
        {
            if caller
                .as_ref()
                .is_some_and(|(bound, _)| bound.contains(value))
            {
                continue;
            }
            if matches!(source, InputSource::External) {
                match Self::producerless_source(&self.program.graph, *value, &self.inputs, inputs)?
                {
                    ProducerlessSource::ExternalInput(RegionFeed::Host(view))
                        if matches!(inputs, RegionInputs::ScopedHost(_)) =>
                    {
                        loans.push((name.as_str(), *view));
                    }
                    ProducerlessSource::ExternalInput(tensor) => {
                        normal_inputs.push((name.as_str(), tensor));
                    }
                    ProducerlessSource::Initializer(_) => {
                        return Err(SessionError::Internal(format!(
                            "initializer value {} was extracted as a runtime partition input \
                                 instead of being attached to the partition graph",
                            value.0
                        )));
                    }
                }
            } else if self.program.graph.value(*value).dtype() == DataType::String {
                let tensor = batch
                    .residents
                    .get(*slot)
                    .and_then(|r| match r {
                        RegionValue::Strings(t) => Some(t),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        SessionError::Internal(format!(
                            "managed string partition input '{name}' (value#{}) was not produced",
                            value.0,
                        ))
                    })?;
                normal_inputs.push((name.as_str(), RegionFeed::Tensor(tensor)));
            }
        }

        for (slot, &value) in output_values.iter().enumerate() {
            let metadata = self.program.graph.value(value);
            if metadata.dtype() == DataType::String
                || caller
                    .as_ref()
                    .is_some_and(|(bound, _)| bound.contains(&value))
            {
                continue;
            }
            let layout = self.program.layouts.get(part.output_slots[slot])?;
            // A warmed boundary belongs to the ordinary plan. Never lend
            // its bytes to a private replay, including on a failing turn.
            let resident = if self.private_arena {
                let mut fresh = ResidentValue::allocate(layout, Arc::clone(owner))?;
                fresh.buffer_mut().require_backing_release();
                fresh
            } else {
                self.program
                    .shared
                    .resident(&mut self.leases, value, layout, Arc::clone(owner))?
            };
            batch.outputs.push((slot, value, resident));
        }

        let mut buffers = smallvec::SmallVec::<RegionBuffer<'_>, 4>::new();
        for RegionInput {
            value,
            name,
            owner: resident_ep,
            slot,
            source,
        } in input_feeds
        {
            if matches!(source, InputSource::External)
                || self.program.graph.value(*value).dtype() == DataType::String
            {
                continue;
            }
            let resident = batch
                .residents
                .get(*slot)
                .and_then(RegionValue::buffer_owner)
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "input value {} for EpId({}) is not resident on planned EpId({})",
                        value.0, ep.0, resident_ep.0,
                    ))
                })?;
            let layout = self.program.layouts.get(*slot)?;
            buffers.push(RegionBuffer::Input {
                name,
                dtype: layout.dtype,
                shape: &layout.shape,
                buffer: resident.buffer(),
                retained: resident
                    .shared
                    .as_deref()
                    .and_then(SharedBacking::registered_input)
                    .map(|owner| owner as &dyn nxrt_ep_api::RetainedInputBacking),
            });
        }
        for (slot, _, resident) in &mut batch.outputs {
            let layout = self.program.layouts.get(part.output_slots[*slot])?;
            buffers.push(RegionBuffer::Output {
                slot: *slot,
                dtype: layout.dtype,
                shape: &layout.shape,
                buffer: resident.buffer_mut(),
            });
        }
        let (bindings, regional) = match caller {
            Some((_, group)) => (group.loans.as_mut_slice(), group.persistent.as_mut_slice()),
            None => (&mut [][..], &mut [][..]),
        };
        // SAFETY: the plan proves the reader's storage access or inserted
        // a transfer above. Output slots were verified at compile time and
        // each write owns a distinct resident until scoped completion. Arm
        // recovery before submission, including for unwinding provider code.
        batch.submitted = Some(input_feeds);
        let returned =
            unsafe { execution.run(&normal_inputs, &loans, bindings, regional, &mut buffers)? };
        drop(buffers);
        drop(normal_inputs);
        let output_residents = batch.completed();
        if returned.len() != output_values.len() {
            return Err(SessionError::Internal(
                "heterogeneous partition returned the wrong number of outputs".into(),
            ));
        }
        for (slot, (value, output)) in output_values.iter().copied().zip(returned).enumerate() {
            match (self.program.graph.value(value).dtype(), output) {
                (DataType::String, Some(tensor)) if tensor.dtype == DataType::String => {
                    residents.insert(part.output_slots[slot], RegionValue::Strings(tensor))?;
                }
                (dtype, None) if dtype != DataType::String => {}
                _ => {
                    return Err(SessionError::Internal(format!(
                        "heterogeneous partition output value#{} did not match its planned storage",
                        value.0,
                    )));
                }
            }
        }
        for (slot, _, resident) in output_residents {
            residents.insert(part.output_slots[slot], RegionValue::Buffer(resident))?;
        }

        Ok(())
    }

    fn device_input_bytes<'run>(
        &self,
        input: &RegionInput,
        inputs: RegionInputs<'run>,
        residents: &'run RegionValues,
        transfers: &mut usize,
    ) -> Result<&'run [u8]> {
        let RegionInput {
            value,
            name,
            source,
            ..
        } = input;
        match source {
            InputSource::Resident => Err(SessionError::Internal(format!(
                "Device input '{name}' requires a resident binding. Rebuild the region with a stream-aware plugin"
            ))),
            InputSource::External => {
                let ProducerlessSource::ExternalInput(tensor) =
                    Self::producerless_source(&self.program.graph, *value, &self.inputs, inputs)?
                else {
                    return Err(SessionError::Internal(format!(
                        "Device initializer '{name}' was projected as a runtime input; compile with owned immutable initializers"
                    )));
                };
                // TensorInputPlan checked dtype, shape and repeated symbols
                // for this feed before resolving the compiled boundary.
                Ok(tensor.host_bytes()?)
            }
            InputSource::Materialize { .. } => Err(SessionError::Internal(format!(
                "Device input '{name}' has a Native transfer instead of a Host upload. Rebuild the region plan"
            ))),
            InputSource::Upload(producer, source_slot) => {
                let Some(RegionValue::Buffer(resident)) = residents.get(*source_slot) else {
                    return Err(SessionError::Internal(format!(
                        "Device input '{name}' has no completed Host buffer on planned EpId({})",
                        producer.0,
                    )));
                };
                let bytes = self.program.layouts.get(*source_slot)?.bytes;
                let buffer = resident.buffer();
                if !buffer.device().is_host_accessible() || bytes > buffer.len() {
                    return Err(SessionError::Internal(format!(
                        "Device input '{name}' requires a contiguous completed Host buffer of {bytes} bytes for the planned upload",
                    )));
                }
                *transfers += 1;
                // SAFETY: the source partition completed this fixed-width
                // Host tensor and `resident` keeps the exact span alive.
                Ok(unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast(), bytes) })
            }
        }
    }

    /// Resolve and bind one call for eager, ordered and fixed submissions.
    /// The binder preserves the distinction between fenced dynamic scratch
    /// and an ordered call that can refer to an earlier, unpublished output.
    fn bind_device_call<T>(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
        bind: impl FnOnce(
            &nxrt_ep_api::abi::ResolvedDeviceInvocation<'_>,
            &DevicePorts,
            &[RegionInput],
            &RegionValues,
            &mut Vec<PluginDeviceAllocation>,
        ) -> Result<T>,
    ) -> Result<T> {
        let part = &self.program.steps[index];
        let call = part.device_call();
        let resolved = call.invocation.resolve_resident(
            call.invocation
                .requires_extents()
                .then_some(self.inputs.extents()),
        )?;
        let mut transfers = 0;
        for (slot, input) in part.input_feeds.iter().enumerate() {
            if matches!(input.source, InputSource::Resident) {
                continue;
            }
            let bytes =
                self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)?;
            let mut port = bindings.ports.take(bytes.len());
            let tensor = resolved.upload_input(stream, slot, bytes, &mut port)?;
            run.residents
                .insert(input.slot, RegionValue::Opaque(tensor))?;
        }
        // Keep partial loans local so an allocation or binding failure drops
        // them immediately. No in-flight storage can return via this table.
        let mut outputs = std::mem::take(&mut bindings.output_slots);
        let sizes = resolved.output_bytes();
        outputs.reserve(sizes.len());
        for bytes in sizes {
            outputs.push(match bindings.ports.take(bytes) {
                Some(port) => port,
                None => stream.allocate(bytes)?,
            });
        }
        let dispatch = bind(
            &resolved,
            &call.ports,
            &part.input_feeds,
            run.residents,
            &mut outputs,
        )?;
        debug_assert!(outputs.is_empty());
        bindings.output_slots = outputs;
        self.last_transfer_count += transfers;
        Ok(dispatch)
    }

    fn run_device_regions(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        lane: &mut DeviceLane,
        append: Option<&mut fixed_append::Submission<'_, '_>>,
    ) -> Result<CompletedBatch> {
        if let Some(binding) = append {
            let part = &self.program.steps[index];
            let mut transfers = 0;
            let (slot, bytes) = binding.run(
                index,
                &part.input_feeds,
                self.inputs.extents(),
                self.host_output_allocator.provider(),
                |input| self.device_input_bytes(input, run.inputs, run.residents, &mut transfers),
            )?;
            self.last_transfer_count += transfers;
            run.residents
                .insert(part.output_slots[slot], RegionValue::Readback(Some(bytes)))?;
            return Ok(CompletedBatch::PrivatePorts(1));
        }
        let Some(stream) = &lane.stream else {
            use nxrt_ep_api::abi::PluginDeviceInput;
            let part = &self.program.steps[index];
            let call = part.device_call();
            let mut transfers = 0;
            let inputs = part
                .input_feeds
                .iter()
                .map(|input| {
                    self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)
                        .map(PluginDeviceInput::Host)
                })
                .collect::<Result<Vec<_>>>()?;
            let invocation = &call.invocation;
            let mut temporary = PluginDevicePorts::default();
            let ports = lane
                .workspace
                .as_mut()
                .map_or(&mut temporary, |workspace| &mut workspace.bindings.ports);
            let outputs = invocation.run_with_host_ports(
                inputs,
                invocation
                    .requires_extents()
                    .then_some(self.inputs.extents()),
                self.host_output_allocator.provider(),
                ports,
                |slot| call.ports.inline[slot].map(|dest| &self.program.providers[&dest.owner]),
            )?;
            if outputs.len() != part.output_values.len() {
                return Err(SessionError::Internal(format!(
                    "synchronous Device region {index} returned {} of {} outputs. Check the compiled port list",
                    outputs.len(),
                    part.output_values.len()
                )));
            }
            for (slot, output) in outputs.into_iter().enumerate() {
                if let Some(dest) = call.ports.inline[slot] {
                    let mirror =
                        ResidentValue::mirror(output, self.program.layouts.get(dest.slot)?, true)?;
                    run.residents
                        .insert(dest.slot, RegionValue::Buffer(mirror))?;
                    transfers += 1;
                } else {
                    run.residents
                        .insert(part.output_slots[slot], RegionValue::Readback(Some(output)))?;
                }
            }
            self.last_transfer_count += transfers;
            return Ok(CompletedBatch::Ordinary(1));
        };
        if let Some(sequences) = &mut lane.fixed_sequences
            && (sequences.policy != FixedSequencePolicy::Automatic
                || self.program.first_device() == Some(index))
        {
            match self.try_run_fixed_sequence(
                index,
                run,
                stream,
                sequences,
                lane.workspace.as_deref_mut(),
            ) {
                Ok(0) => {}
                Ok(count) => return Ok(CompletedBatch::PrivatePorts(count)),
                Err(error) => {
                    // Report the error for this run, but do not repeatedly
                    // warm or capture a sequence that failed in this lane.
                    sequences.starts.insert(index, FixedSequence::Failed);
                    return Err(error);
                }
            }
        }
        self.run_eager_device_regions(index, run, stream, lane.workspace.as_deref_mut())
    }

    fn run_eager_device_regions(
        &mut self,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<CompletedBatch> {
        let part = &self.program.steps[index];
        let call = part.device_call();
        // The exact stream is invocation-local. Recheck the certificate at
        // every boundary and stop at the first non-certified call.
        let count = self.program.steps[index..index + call.max_calls]
            .iter()
            .take_while(|part| match &part.runner {
                RegionTarget::Device(call) => call.invocation.supports_ordered_dispatch_on(stream),
                RegionTarget::Native(_) => false,
            })
            .count();
        let mut cold = DeviceBindings::default();
        let mut batch = Vec::new();
        let (bindings, table, mut scratch) = match workspace {
            Some(cache) => (
                &mut cache.bindings,
                &mut cache.dispatches,
                (count == 0).then(|| cache.region_scratch.entry(index)),
            ),
            None => (&mut cold, &mut batch, None),
        };
        // Only a batch can have dependencies on unpublished earlier outputs.
        // Single calls share inline submission, overlap and publication, with
        // dynamic scratch available only outside ordered execution.
        if count > 1 {
            let mut dispatches = std::mem::take(table);
            self.prepare_device_sequence(index, count, run, stream, bindings, &mut dispatches)?;
            let _span = Self::sequence_span(count);
            let completed = stream.run_certified_dispatches_during(&mut dispatches, || {
                run.advance(self, index + count);
            })?;
            dispatches.clear();
            *table = dispatches;
            for (offset, result) in completed.into_iter().enumerate() {
                Self::publish_device_outputs(
                    &self.program.steps[index + offset],
                    result.outputs,
                    run.residents,
                )?;
            }
            return Ok(CompletedBatch::Ordinary(count));
        }
        let completed = if count == 1 {
            let mut dispatch = self.prepare_ordered_call(index, index, run, stream, bindings)?;
            let _span = Self::sequence_span(1);
            stream.run_certified_dispatch_during(&mut dispatch, || run.advance(self, index + 1))?
        } else {
            let mut empty = Vec::new();
            let loans = match &mut scratch {
                Some(std::collections::hash_map::Entry::Occupied(entry)) => entry.get_mut(),
                _ => &mut empty,
            };
            let limit = self.program.device_scratch_bytes;
            let mut dispatch = self.bind_device_call(
                index,
                run,
                stream,
                bindings,
                |resolved, _, feeds, residents, outputs| {
                    let inputs = feeds
                        .iter()
                        .map(|input| input.device_tensor(residents))
                        .collect::<Result<smallvec::SmallVec<_, 4>>>()?;
                    Ok(resolved
                        .prepare_budgeted_dispatch(stream, &inputs, outputs, loans, limit)?)
                },
            )?;
            dispatch.run_during(|| run.advance(self, index + 1))?
        };
        if let Some(entry) = scratch {
            if completed.scratch.is_empty() {
                if let std::collections::hash_map::Entry::Occupied(old) = entry {
                    old.remove();
                }
            } else {
                entry.insert_entry(completed.scratch);
            }
        }
        Self::publish_device_outputs(&self.program.steps[index], completed.outputs, run.residents)?;
        Ok(CompletedBatch::Ordinary(1))
    }

    fn sequence_span(count: usize) -> Option<nxrt_tracer::SpanGuard> {
        nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let mut span = trace.span("session.device_sequence", "session");
                span.set_args(nxrt_tracer::Args::new().with("calls", count as u64));
                span
            })
    }

    fn prepare_device_sequence(
        &mut self,
        first: usize,
        count: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
        dispatches: &mut Vec<nxrt_ep_api::abi::PreparedDeviceDispatch>,
    ) -> Result<()> {
        dispatches.reserve(count);
        for index in first..first + count {
            dispatches.push(self.prepare_ordered_call(first, index, run, stream, bindings)?);
        }
        Ok(())
    }

    fn prepare_ordered_call(
        &mut self,
        first: usize,
        index: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        bindings: &mut DeviceBindings,
    ) -> Result<nxrt_ep_api::abi::PreparedDeviceDispatch> {
        use nxrt_ep_api::abi::DeviceDispatchInput;
        self.bind_device_call(
            index,
            run,
            stream,
            bindings,
            |resolved, ports, feeds, residents, outputs| {
                let inputs = feeds
                    .iter()
                    .enumerate()
                    .map(|(slot, input)| {
                        if let Some((call, output)) = ports.forwarded(slot, first) {
                            return Ok(DeviceDispatchInput::EarlierOutput { call, output });
                        }
                        input
                            .device_tensor(residents)
                            .map(DeviceDispatchInput::Resident)
                    })
                    .collect::<Result<smallvec::SmallVec<_, 4>>>()?;
                Ok(
                    resolved.prepare_sequence_dispatch(
                        stream,
                        &inputs,
                        outputs,
                        &mut Vec::new(),
                    )?,
                )
            },
        )
    }

    fn plan_fixed_sequence(
        &self,
        first: usize,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        automatic: bool,
    ) -> Option<FixedSequencePlan> {
        let front = &self.program.steps[first];
        let RegionTarget::Device(front_call) = &front.runner else {
            return None;
        };
        // Automatic reuse must cover exactly one eager batch with no other
        // Device calls. Only explicit reuse may retain a larger live set.
        if (automatic
            && self.program.steps[first + front_call.max_calls..]
                .iter()
                .any(|part| matches!(part.runner, RegionTarget::Device(_))))
            || !front
                .input_feeds
                .iter()
                .all(RegionInput::can_refill_from_host)
        {
            return None;
        }
        let mut refills = Vec::new();
        let mut eligible = None;
        let mut required_last = first;
        for (offset, part) in self.program.steps[first..].iter().enumerate() {
            let RegionTarget::Device(call) = &part.runner else {
                break;
            };
            let Some(span) = call.ports.fixed else { break };
            if part.ep != front.ep
                || span.first < first
                || !call.invocation.supports_ordered_dispatch_on(stream)
            {
                break;
            }
            required_last = required_last.max(span.last);
            for (slot, input) in part.input_feeds.iter().enumerate() {
                if input.can_refill_from_host() {
                    refills.push(FixedRefill { call: offset, slot });
                }
            }
            if required_last <= first + offset {
                eligible = Some((offset + 1, refills.len()));
            }
        }
        let (calls, end) = eligible?;
        if automatic && calls != front_call.max_calls {
            return None;
        }
        // A later candidate can fail after we scanned its ingress. Never
        // stage that suffix or include it in a replay of the valid prefix.
        refills.truncate(end);
        Some(FixedSequencePlan {
            calls,
            refills: refills.into_boxed_slice(),
        })
    }

    fn try_run_fixed_sequence(
        &mut self,
        first: usize,
        run: &mut DeviceRun<'_, '_>,
        stream: &nxrt_ep_api::abi::PluginDeviceStream,
        sequences: &mut FixedSequences,
        workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<usize> {
        let automatic = sequences.policy == FixedSequencePolicy::Automatic;
        let count = match sequences.starts.get_mut(&first) {
            Some(FixedSequence::Declined | FixedSequence::Failed) => return Ok(0),
            entry @ (None | Some(FixedSequence::ReleasedAfterAttempt)) => {
                let already_attempted = entry.is_some();
                let Some(plan) = self.plan_fixed_sequence(first, stream, automatic) else {
                    sequences.starts.insert(first, FixedSequence::Declined);
                    return Ok(0);
                };
                let count = plan.calls;
                let mut cold = DeviceBindings::default();
                let bindings = workspace
                    .filter(|_| automatic)
                    .map_or(&mut cold, |w| &mut w.bindings);
                let mut dispatches = Vec::new();
                self.prepare_device_sequence(first, count, run, stream, bindings, &mut dispatches)?;
                let parts = &self.program.steps[first..first + count];
                let mut sequence = stream.prepare_fixed_sequence(&mut dispatches)?;
                // The sequence now owns the uploaded ports. Their Host
                // sources keep their normal last uses, including publication.
                for refill in &plan.refills {
                    let input = &parts[refill.call].input_feeds[refill.slot];
                    run.residents.remove(input.slot);
                }
                let mut recording = match (sequences.policy, already_attempted) {
                    (_, true) => FixedRecording::Attempted,
                    (FixedSequencePolicy::Capture, false) => FixedRecording::Initial,
                    _ => FixedRecording::Unrequested,
                };
                Self::dispatch_fixed_sequence(&mut sequence, count, &mut recording, || {
                    run.advance(self, first + count);
                })?;
                if automatic && !already_attempted {
                    recording = FixedRecording::Initial;
                }
                sequences.starts.insert(
                    first,
                    FixedSequence::Prepared {
                        sequence,
                        plan,
                        recording,
                    },
                );
                count
            }
            Some(FixedSequence::Prepared {
                sequence,
                plan,
                recording,
            }) => {
                let mut transfers = 0;
                for refill in &plan.refills {
                    let input = &self.program.steps[first + refill.call].input_feeds[refill.slot];
                    let bytes =
                        self.device_input_bytes(input, run.inputs, run.residents, &mut transfers)?;
                    sequence.refill_input(refill.call, refill.slot, bytes)?;
                }
                self.last_transfer_count += transfers;
                Self::dispatch_fixed_sequence(sequence, plan.calls, recording, || {
                    run.advance(self, first + plan.calls);
                })?;
                plan.calls
            }
        };
        for (call, part) in self.program.steps[first..first + count].iter().enumerate() {
            let region = part.device_call();
            for &output in &region.ports.fixed_readbacks {
                run.residents.insert(
                    part.output_slots[output],
                    RegionValue::FixedOutput {
                        sequence_start: first,
                        call,
                        output,
                    },
                )?;
            }
        }
        Ok(count)
    }

    fn dispatch_fixed_sequence(
        sequence: &mut nxrt_ep_api::abi::FixedDeviceSequence,
        calls: usize,
        recording: &mut FixedRecording,
        independent: impl FnOnce(),
    ) -> Result<()> {
        let attempt = *recording;
        let mut span = nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let name = if attempt.pending() {
                    "session.fixed_device_sequence_prepare"
                } else if sequence.is_captured() {
                    "session.device_sequence_replay"
                } else {
                    "session.fixed_device_sequence_run"
                };
                trace.span(name, "session")
            });
        let result = sequence.run_with_recording_during(recording, independent);
        if let Some(span) = &mut span {
            let mut args = nxrt_tracer::Args::new().with("calls", calls as u64);
            if attempt.pending() {
                args = args
                    .with("recapture", attempt == FixedRecording::Recapture)
                    .with("captured", sequence.is_captured());
            }
            span.set_args(args);
        }
        Ok(result?)
    }

    fn publish_device_outputs(
        part: &RegionStep,
        outputs: Vec<nxrt_ep_api::abi::PluginDeviceTensor>,
        residents: &mut RegionValues,
    ) -> Result<()> {
        if outputs.len() != part.output_values.len() {
            return Err(SessionError::Internal(
                "selected Device region did not produce its full output boundary".into(),
            ));
        }
        for (&slot, output) in part.output_slots.iter().zip(outputs) {
            residents.insert(slot, RegionValue::Opaque(output))?;
        }
        Ok(())
    }

    fn producerless_source<'input, 'weight>(
        graph: &'weight Graph,
        value: ValueId,
        ports: &SuppliedHostInputs,
        inputs: RegionInputs<'input>,
    ) -> Result<ProducerlessSource<'input, 'weight>> {
        if let Some(weight) = graph.initializers().get(&value) {
            return Ok(ProducerlessSource::Initializer(weight));
        }
        if let Some(feed) = ports.feed(value, inputs) {
            return Ok(ProducerlessSource::ExternalInput(feed));
        }
        Err(SessionError::Internal(format!(
            "producer-less heterogeneous value {} ('{}') is neither a graph input nor an \
             initializer; optional absent inputs must be represented by an empty node-input slot",
            value.0,
            graph.value(value).name.as_deref().unwrap_or("<unnamed>")
        )))
    }

    fn initializer_output(&self, value: ValueId, weight: &WeightRef) -> Result<Tensor> {
        let metadata = self.program.graph.value(value);
        let shape = as_static_shape(metadata.shape()).expect("validated static shape");
        if weight.dtype() != metadata.dtype() || weight.dims() != shape {
            return Err(SessionError::Internal(format!(
                "initializer graph output value {} ('{}') metadata {:?} {:?} does not match its \
                 canonical weight {:?} {:?}",
                value.0,
                metadata.name.as_deref().unwrap_or("<unnamed>"),
                metadata.dtype(),
                shape,
                weight.dtype(),
                weight.dims(),
            )));
        }
        if metadata.dtype() == DataType::String {
            return Ok(crate::executor::host_strings::decode_string_initializer(
                value, weight,
            )?);
        }
        let bytes = self.program.weights.bytes(weight).ok_or_else(|| {
            SessionError::Internal(format!(
                "initializer graph output value {} ('{}') could not resolve its canonical weight \
                 bytes; keep the WeightStore and any external-data mapping alive for the session",
                value.0,
                metadata.name.as_deref().unwrap_or("<unnamed>")
            ))
        })?;
        self.copy_host_output_bytes(metadata.dtype(), shape, bytes)
    }

    fn copy_host_output_bytes(
        &self,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<Tensor> {
        Ok(self.host_output_allocator.from_raw(dtype, shape, bytes)?)
    }

    /// Scope applies to each direct reader. Uploads (including refills
    /// and fixed append) take logical bytes and retain only their own staging,
    /// even when completion fails and the runtime quarantines its resources.
    fn bind_inputs(
        &mut self,
        inputs: RegionInputs<'_>,
        external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        if matches!(inputs, RegionInputs::ScopedHost(_))
            && let Some((region, value)) = self.private_feed
        {
            let name = self
                .program
                .graph
                .value(value)
                .name
                .as_deref()
                .unwrap_or("<unnamed>");
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "scoped input '{name}' requires synchronous Host access in Native executor {}. Use run_host_inputs to stage private inputs",
                    region.0
                ),
            });
        }
        Ok(self
            .program
            .inputs
            .bind(&mut self.inputs, inputs, external)?)
    }

    pub(crate) fn execute_inputs(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: Option<&mut DeviceLane>,
        outputs: RegionOutputs<'_>,
    ) -> Result<()> {
        self.bind_inputs(inputs, |_| false)?;
        self.dispatch(
            native,
            inputs,
            DeviceSubmission::Ordinary(lane),
            Publication {
                bindings: None,
                outputs,
            },
        )
    }

    fn dispatch(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        submission: DeviceSubmission<'_, '_>,
        target: Publication<'_, '_>,
    ) -> Result<()> {
        // Only a successful ticket entry can open the common permit.
        // If even one retirement failed, refuse before any writer runs.
        if self.private_arena && !native.first().is_some_and(Executor::in_private_host_arena) {
            return Err(SessionError::Internal(
                "private Host storage is active or unsettled. Use the issuing ticket or reload after failed cleanup".into()
            ));
        }
        self.settle_submissions()?;
        let mut local = DeviceLane::default();
        let (lane, append) = match submission {
            DeviceSubmission::Ordinary(Some(lane)) => {
                if self.program.first_device().is_some() {
                    lane.workspace.get_or_insert_default();
                }
                (lane, None)
            }
            DeviceSubmission::Ordinary(None) => (&mut local, None),
            DeviceSubmission::Append(binding) => (&mut local, Some(binding)),
        };
        let result = self.execute_bound_plan(native, inputs, lane, target, append);
        if result.is_err() {
            // Submitted, unfenced loans belong to runtime quarantine.
            // Only previously completed loans can still be here.
            lane.workspace = None;
            if let Some(sequences) = &mut lane.fixed_sequences
                && sequences.policy == FixedSequencePolicy::Automatic
            {
                sequences.starts.retain(|_, entry| match entry {
                    FixedSequence::Prepared {
                        recording: FixedRecording::Attempted,
                        ..
                    } => {
                        *entry = FixedSequence::ReleasedAfterAttempt;
                        true
                    }
                    FixedSequence::Prepared { .. } => false,
                    _ => true,
                });
            }
        }
        result
    }

    fn retire_regions(
        &mut self,
        start: usize,
        batch: CompletedBatch,
        residents: &mut RegionValues,
        mut workspace: Option<&mut DeviceWorkspace>,
    ) -> Result<()> {
        // Retire only after the entire submission has completed.
        for (index, part) in self
            .program
            .steps
            .iter()
            .enumerate()
            .skip(start)
            .take(batch.len())
        {
            for &release in &part.release_after {
                if matches!(batch, CompletedBatch::PrivatePorts(_))
                    && matches!(release, RegionRelease::DevicePort(..))
                {
                    continue;
                }
                let (value, owner) = release.key();
                let resident = residents.remove(release.slot()).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "region {index} completed without planned value #{} on EpId({})",
                        value.0, owner.0
                    ))
                })?;
                resident.release(workspace.as_deref_mut())?;
                #[cfg(test)]
                {
                    self.last_release_counts[release.slot().0] += 1;
                }
            }
        }
        Ok(())
    }

    fn execute_bound_plan(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: &mut DeviceLane,
        publication: Publication<'_, '_>,
        append: Option<fixed_append::Submission<'_, '_>>,
    ) -> Result<()> {
        if append.is_none() {
            self.ensure_device_stream(lane)?;
        }

        // Return only empty storage to this context. On unwind the entire
        // invocation drops locally, leaving a fresh table for the next run.
        let mut residents = self.scratch_values.take(self.program.resident_count);
        let result =
            self.execute_regions(native, inputs, lane, publication, append, &mut residents);
        self.scratch_values.park(residents);
        result
    }

    fn execute_regions(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        lane: &mut DeviceLane,
        mut publication: Publication<'_, '_>,
        append: Option<fixed_append::Submission<'_, '_>>,
        residents: &mut RegionValues,
    ) -> Result<()> {
        self.last_transfer_count = 0;
        #[cfg(test)]
        {
            self.last_release_counts.clear();
            self.last_release_counts
                .resize(self.program.resident_count, 0);
        }
        native.drive(
            0..self.program.steps.len(),
            &mut RoutedPorts {
                routes: self,
                inputs,
                residents,
                lane: Some(lane),
                bindings: publication.bindings.as_deref_mut(),
                append,
            },
        )?;

        if self.last_transfer_count != self.program.plan.transfers.len() {
            return Err(SessionError::Internal(format!(
                "heterogeneous execution performed {} transfer(s), but the immutable plan has {}",
                self.last_transfer_count,
                self.program.plan.transfers.len()
            )));
        }

        let mark_output = |mut tensor: Tensor| {
            if self.private_arena {
                tensor.require_backing_release();
            }
            tensor
        };
        for &slot in &self.program.outputs {
            let tensor = match slot {
                OutputSlot::Repeat(index) => {
                    publication
                        .outputs
                        .repeat(index, &self.host_output_allocator, mark_output)?;
                    continue;
                }
                OutputSlot::Forward(value) => {
                    match Self::producerless_source(
                        &self.program.graph,
                        value,
                        &self.inputs,
                        inputs,
                    )? {
                        ProducerlessSource::ExternalInput(RegionFeed::Host(view)) => self
                            .copy_host_output_bytes(
                                view.dtype(),
                                view.shape().to_vec(),
                                view.try_as_bytes()?,
                            )?,
                        ProducerlessSource::ExternalInput(RegionFeed::Tensor(tensor)) => {
                            let metadata = self.program.graph.value(value);
                            if metadata.dtype() == DataType::String
                                && (tensor.dtype != DataType::String
                                    || as_static_shape(metadata.shape()).as_deref()
                                        != Some(tensor.shape.as_slice()))
                            {
                                return Err(SessionError::Internal(format!(
                                    "input '{}' is returned as a managed string output and requires \
                                 tensor(string) with shape {:?}; got {:?} {:?}. Supply a matching host tensor",
                                    metadata.name.as_deref().unwrap_or("<unnamed>"),
                                    metadata.shape(),
                                    tensor.dtype,
                                    tensor.shape,
                                )));
                            }
                            RegionOutputs::copy_host_tensor(&self.host_output_allocator, tensor)?
                        }
                        ProducerlessSource::Initializer(weight) => {
                            self.initializer_output(value, weight)?
                        }
                    }
                }
                OutputSlot::Resident(value, ep, slot) => {
                    if publication
                        .bindings
                        .as_ref()
                        .is_some_and(|plan| plan.bound.contains(&value))
                    {
                        publication.outputs.push_bound()?;
                        continue;
                    }
                    let resident = residents.remove(slot).ok_or_else(|| {
                        SessionError::Internal(format!(
                            "graph output value {} was never produced on EpId({})",
                            value.0, ep.0
                        ))
                    })?;
                    #[cfg(test)]
                    {
                        self.last_release_counts[slot.0] += 1;
                    }
                    match resident {
                        mut source @ (RegionValue::Readback(_)
                        | RegionValue::Opaque(_)
                        | RegionValue::FixedOutput { .. }) => {
                            let metadata = self.program.graph.value(value);
                            let shape = metadata.shape().iter().map(|dim| match dim {
                                nxrt_ir::Dim::Static(n) => Ok(*n),
                                nxrt_ir::Dim::Symbolic(s) => self.inputs.extents().get(s).copied().ok_or_else(|| SessionError::Internal(format!(
                                    "Device output #{} requires an unbound extent {s:?}. Supply all output dimensions through a prepared resident program", value.0
                                ))),
                            }).collect::<Result<Vec<_>>>()?;
                            let layout = BoundaryLayout::new(metadata.dtype(), shape)?;
                            let output = Self::device_readback(
                                &mut source,
                                lane,
                                self.host_output_allocator.provider(),
                                &layout,
                                ReadbackUse {
                                    private: false,
                                    last_reader: true,
                                },
                            )?;
                            source.release(lane.workspace.as_deref_mut())?;
                            // SAFETY: readback completed into this private, checked
                            // Host allocation. No plugin or consumer retains it.
                            unsafe { output.publish(layout)? }
                        }
                        RegionValue::Strings(tensor) => tensor,
                        // SAFETY: all regions completed and dropped their scoped
                        // bindings. This fresh resident is published just once.
                        RegionValue::Buffer(resident) => unsafe {
                            resident.publish(self.program.layouts.get(slot)?.clone())?
                        },
                    }
                }
            };
            publication.outputs.push_tensor(mark_output(tensor))?;
        }
        for (_slot, resident) in residents.drain() {
            resident.release(lane.workspace.as_deref_mut())?;
            #[cfg(test)]
            {
                self.last_release_counts[_slot.0] += 1;
            }
        }
        Ok(())
    }
}

/// Build and execute one heterogeneous plan. Session integration stores the
/// persistent `SessionPlan`; this wrapper remains for focused tests.
pub fn execute(
    plan: &HeterogeneousPlan,
    graph: &Graph,
    weights: &Arc<WeightStore>,
    providers: &[ProviderPlacement],
    inputs: &[(&str, &Tensor)],
    limits: &OnnxLoadLimits,
) -> Result<Vec<Tensor>> {
    crate::session_build::build_selected_cover(
        plan.clone(),
        graph,
        weights,
        providers,
        limits,
        None,
        None,
    )?
    .run(inputs)
}

#[cfg(test)]
mod tests;
