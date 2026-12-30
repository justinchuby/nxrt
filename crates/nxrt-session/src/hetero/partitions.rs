//! Partition ownership, source offers and cross-provider transfers.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PartitionExecution {
    Extracted,
    CompiledHost(SelectedSourceOffer),
    CompiledDevice(SelectedSourceOffer, DeviceRegionInputs),
}

/// Compile returns kernels in offer order, independently of the order
/// in which partitions are scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeviceKernelSlot(pub(super) usize);

/// Discovery needs the full admission until the winning provider is
/// rebound. The executable keeps just the ordered invocation ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DeviceRegionInputs {
    Admitted(Arc<StrictDeviceAdmission>),
    Bound(DeviceKernelSlot, Arc<[ValueId]>),
}

impl DeviceRegionInputs {
    pub(super) fn values(&self) -> &[ValueId] {
        match self {
            Self::Admitted(admission) => &admission.ports.runtime_inputs,
            Self::Bound(_, inputs) => inputs,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct SelectedSourceOffer {
    pub(super) ep: EpId,
    pub(super) provider: Weak<dyn ExecutionProvider>,
    pub(super) source: Option<Weak<Graph>>,
    pub(super) device: DeviceId,
    pub(super) claim: Arc<SourceRegionClaim>,
}

impl SelectedSourceOffer {
    pub(super) fn required_host_work(
        &self,
        source: &Graph,
    ) -> Result<Option<Arc<[KernelStructure]>>> {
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
    pub(super) execution: PartitionExecution,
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
    pub(crate) fn is_compiled_host(&self) -> bool {
        matches!(self.execution, PartitionExecution::CompiledHost(_))
    }

    pub(crate) fn is_extracted(&self) -> bool {
        matches!(self.execution, PartitionExecution::Extracted)
    }

    pub(crate) fn is_compiled_device(&self) -> bool {
        matches!(self.execution, PartitionExecution::CompiledDevice(..))
    }

    pub(super) fn build_error(
        &self,
        graph: &Graph,
        provider: &str,
        error: SessionError,
    ) -> SessionError {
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
    pub(crate) fn crossing(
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

    pub(crate) fn realization(&self) -> (ValueId, EpId) {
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
    pub(super) host_model_path: Option<PathBuf>,
    pub(super) host_offer_weights: Option<Weak<WeightStore>>,
    // The exact Host allocation owner for a selected pinned Device cover,
    // including covers with no executing Host regions.
    pub(super) pinned_device_host_owner: Option<EpId>,
    // Keep pricing and compilation on the same rewrite policy.
    pub(crate) host_preparation: Option<crate::PreparationOptions>,
    pub(super) shared_host_boundaries: Box<[(EpId, EpId)]>,
    pub(super) host_compiler_forks: Vec<HostCompilerFork>,
}

#[derive(Clone)]
pub(crate) struct HostCompilerFork {
    pub(crate) ep: EpId,
    pub(crate) registration: Weak<dyn ExecutionProvider>,
    pub(crate) compiler: Arc<dyn ExecutionProvider>,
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
    /// Consume this placement and compile a reusable session. The graph,
    /// initializer store and providers must match those used for discovery.
    pub fn into_session(
        self,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement],
        limits: &OnnxLoadLimits,
    ) -> Result<crate::InferenceSession> {
        crate::session_build::build_selected_cover(
            self, graph, weights, providers, limits, None, None,
        )
        .map(crate::InferenceSession::from_region_plan)
    }

    pub(crate) fn bind_host_compiler_forks(&mut self, mut forks: Vec<HostCompilerFork>) {
        forks.retain(|fork| {
            self.partitions
                .iter()
                .any(|partition| partition.ep == fork.ep && partition.is_compiled_host())
        });
        self.host_compiler_forks = forks;
    }

    pub(crate) fn host_execution_provider<'a>(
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

    pub(super) fn retain_host_discovery_context(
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
    pub(super) ep: EpId,
    pub(super) nodes: Vec<NodeId>,
    pub(super) inputs: Vec<ValueId>,
    pub(super) outputs: Vec<ValueId>,
}

pub(super) fn host_provider(
    providers: &[ProviderPlacement],
    ep: EpId,
) -> Option<&Arc<dyn ExecutionProvider>> {
    providers
        .iter()
        .find(|slot| slot.ep == ep)
        .map(|slot| &slot.provider)
}

pub(super) fn provider_partitions(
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

pub(super) fn partition_from_offer(
    slot: &ProviderPlacement,
    claim: SourceRegionClaim,
) -> Partition {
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

pub(super) fn compiled_host_partition(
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

pub(super) fn compiled_partition(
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
pub(super) fn order_partitions(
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
pub(super) fn plan_transfers(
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
