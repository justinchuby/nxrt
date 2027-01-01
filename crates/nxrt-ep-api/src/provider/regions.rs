use super::*;

/// Validated graph-local claims from one provider query. Classification is
/// recomputed after graph rewrites; arena IDs cannot be carried across scopes.
pub struct GraphKernelClaims(std::collections::HashSet<NodeId>);

impl GraphKernelClaims {
    pub fn query(provider: &(impl ExecutionProvider + ?Sized), graph: &Graph) -> Result<Self> {
        let mut nodes = std::collections::HashSet::new();
        for id in provider.claim_graph(graph)? {
            if graph.try_node(id).is_none() || !nodes.insert(id) {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' returned an invalid or duplicate whole-graph claim for node #{}; return each live node in this graph at most once",
                    provider.name(),
                    id.0,
                )));
            }
        }
        Ok(Self(nodes))
    }

    pub fn contains(&self, node: NodeId) -> bool {
        self.0.contains(&node)
    }
}

/// One graph-backed region offered by a provider before preparation. Node and
/// value IDs are relative to the source graph. The caller supplies provider
/// identity; the provider supplies its ordered runtime ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRegionClaim {
    pub node_ids: Vec<NodeId>,
    pub input_values: Vec<ValueId>,
    pub output_values: Vec<ValueId>,
    /// Ordered work for this offer's private lowering, not the source nodes.
    /// `None` means unknown. An empty slice certifies no kernel work.
    /// Host estimates describe required-only compilation, not a program
    /// compiled with optional rewrites.
    /// Costing metadata never changes admission or the ordered ports.
    pub lowered_work: Option<Arc<[crate::KernelStructure]>>,
}

/// Compile an already selected Host offer without claiming unrelated nodes.
/// Return one executable representation in source value coordinates.
/// The selected executor owns I/O and binds independent caller-sized outputs.
pub trait HostRegionCompiler: Send + Sync {
    /// Opt in to automatic mixed placement with this exact Host fallback.
    /// Accepted static, typed offers must compile to unscoped artifacts with
    /// caller-sized buffers and their original ordered source ports.
    /// An absent fallback leaves the compiler available only for explicit offers.
    fn automatic_host_fallback(&self) -> Option<Arc<dyn ExecutionProvider>> {
        None
    }

    /// Certify that immutable Host buffers can be borrowed in either direction
    /// with this exact fallback instance. The allocating provider keeps ownership.
    /// The allocator relationship must remain stable for the lifetime of the plan.
    fn shares_host_buffers_with(&self, _fallback: &Arc<dyn ExecutionProvider>) -> bool {
        false
    }

    /// Offer storage for private fixed-width boundaries with this exact peer.
    /// Called only for plans admitting shared Host buffers. The session owns
    /// admission and retains one Host capacity grant per live allocation.
    fn shared_host_allocator(
        &self,
        _peer: &Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Arc<dyn SharedHostAllocator>>> {
        Ok(None)
    }

    /// Apply the provider's configured selection preference after discovery.
    /// This does not change which offers are executable.
    fn prefers_automatic_host_offer(&self, _graph: &Graph, _claim: &SourceRegionClaim) -> bool {
        true
    }

    /// Describe the work of an offer compiled with required rewrites only.
    /// Do not read weight payloads, compile kernels, or substitute source
    /// estimates when private preparation cannot establish the work.
    fn required_host_work(
        &self,
        _graph: &Graph,
        _claim: &SourceRegionClaim,
    ) -> Result<Option<Arc<[crate::KernelStructure]>>> {
        Ok(None)
    }

    /// Compile exactly once after selection. The provider chooses the
    /// representation. A failure cannot reopen placement or trigger a retry.
    /// Preserve the prepared caller resource envelope exactly, or decline if
    /// this compiler cannot use it. Do not prepare replacement scopes for a
    /// partition inside an already admitted execution. The context carries the
    /// original initializer resolver, model path, and optional rewrite limits.
    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        context: &nxrt_ir::graph_rewrite::PassContext,
        execution_resources: Option<&Arc<crate::resources::ExecutionResources>>,
    ) -> Result<PreparedHostRegion>;
}

/// A private graph and its execution context. Whole and routed Host
/// regions transfer the same admitted lowering to the selected executor.
/// The leaf retains the registration's device, allocation and weights.
pub struct NativeHostRegion {
    pub graph: Box<Graph>,
    pub leaf: Arc<dyn ExecutionProvider>,
}

impl NativeHostRegion {
    /// Both graphs use source value IDs for the external tensor boundary.
    /// Check tensor facts independently of the selected port order and names.
    pub fn changed_tensor_port(source: &Graph, private: &Graph) -> Option<ValueId> {
        Self::changed_port(source, private, false)
    }

    pub(super) fn changed_port(
        source: &Graph,
        private: &Graph,
        infer_output_rank: bool,
    ) -> Option<ValueId> {
        private
            .inputs()
            .iter()
            .chain(private.outputs())
            .copied()
            .find(|&id| {
                let (Some(original), Some(local)) = (source.try_value(id), private.try_value(id))
                else {
                    return true;
                };
                original.tensor_dtype() != local.tensor_dtype()
                    || original.layout != local.layout
                    || (original.tensor_shape() != local.tensor_shape()
                        && !(infer_output_rank
                            && original.tensor_shape().is_none()
                            && original.producer().is_some()
                            && original.is_graph_output()
                            && !original.is_graph_input()))
            })
    }
}

/// The result of compiling one selected Host offer, with its original
/// ordered boundary. Both representations use the same region executor.
pub enum PreparedHostRegion {
    Native(NativeHostRegion),
    /// A node with an unscoped runtime artifact and a local opset if it
    /// introduces a new domain. The offering provider executes the node.
    Artifact(Box<Node>),
}

/// Membership and unique ports checked against the source. The boundary
/// walk marks required ports in place, including repeated dependencies.
#[derive(Debug)]
pub(crate) struct SourceIds {
    pub members: HashSet<NodeId>,
    pub inputs: HashMap<ValueId, bool>,
    pub outputs: HashMap<ValueId, bool>,
}

impl SourceRegionClaim {
    /// Project graph-backed node kernels as singleton source regions.
    pub fn from_graph_kernels(
        provider: &(impl ExecutionProvider + ?Sized),
        graph: &Graph,
    ) -> Result<Vec<Self>> {
        let claims = GraphKernelClaims::query(provider, graph)?;
        if claims.0.is_empty() {
            return Ok(Vec::new());
        }
        graph.validate().map_err(|error| {
            EpError::KernelFailed(format!(
                "provider '{}' cannot project source region claims from invalid IR: {error:?}; repair graph dependencies before querying regions",
                provider.name()
            ))
        })?;
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "provider '{}' cannot project source region claims: {error}; supply a valid source graph",
                provider.name()
            ))
        })?;
        let view = GraphView::new(graph, &cache);
        Ok(view
            .nodes()
            .filter(|&node| claims.contains(view.node_id(node)))
            .map(|node| Self::from_membership(&view, &[node], |member| member == node))
            .collect())
    }

    /// Discover region offers and check that each names live source members
    /// and well-formed ports. Offers may overlap; only selected claims must be
    /// disjoint. The caller must still check boundary coverage and scheduling
    /// for the selected cover. Pass the original model path and initializer
    /// resolver again when compiling a selected file-backed region.
    pub fn query(
        provider: &dyn ExecutionProvider,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&std::path::Path>,
    ) -> Result<Vec<Self>> {
        Self::query_with_retained_regions(provider, graph, initializers, model_path, &[])
    }

    /// Let the provider propose new regions around indivisible, already
    /// selected source regions. The host still validates its complete cover.
    pub fn query_with_retained_regions(
        provider: &dyn ExecutionProvider,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&std::path::Path>,
        retained: &[&[NodeId]],
    ) -> Result<Vec<Self>> {
        let claims = provider.claim_source_regions(graph, initializers, model_path, retained)?;
        for (index, claim) in claims.iter().enumerate() {
            claim.validate_source_ids(graph).map_err(|reason| {
                EpError::KernelFailed(format!(
                    "provider '{}' offered invalid source region #{index}: {reason}; return unique live members and ports from the supplied source graph",
                    provider.name(),
                ))
            })?;
        }
        Ok(claims)
    }

    pub(crate) fn validate_source_ids(
        &self,
        graph: &Graph,
    ) -> std::result::Result<SourceIds, String> {
        if self.node_ids.is_empty() {
            return Err("region has no source nodes".into());
        }
        let mut members = HashSet::with_capacity(self.node_ids.len());
        for &node in &self.node_ids {
            if graph.try_node(node).is_none() {
                return Err(format!("source node #{} does not exist", node.0));
            }
            if !members.insert(node) {
                return Err(format!("source node #{} is repeated", node.0));
            }
        }
        let ports = |ports: &[ValueId], is_output: bool| {
            let kind = if is_output { "output" } else { "input" };
            let mut seen = HashMap::with_capacity(ports.len());
            for &id in ports {
                let value = graph.try_value(id).ok_or_else(|| {
                    format!("{kind} value #{} does not exist in the source graph", id.0)
                })?;
                if seen.insert(id, false).is_some() {
                    return Err(format!("{kind} value #{} is repeated", id.0));
                }
                let produced_inside = value.producer().is_some_and(|node| members.contains(&node));
                if produced_inside != is_output {
                    let expected = if is_output {
                        "must be produced by a region member"
                    } else {
                        "must be supplied from outside the region"
                    };
                    return Err(format!("{kind} value #{} {expected}", id.0));
                }
            }
            Ok(seen)
        };
        Ok(SourceIds {
            inputs: ports(&self.input_values, false)?,
            outputs: ports(&self.output_values, true)?,
            members,
        })
    }

    /// Derive the ordered boundary of a known source node set, including
    /// external initializer operands and lexical captures.
    pub fn from_membership(
        view: &GraphView<'_>,
        nodes: &[NodeIndex],
        contains: impl Fn(NodeIndex) -> bool,
    ) -> Self {
        let mut inputs = Vec::new();
        let mut seen_inputs = HashSet::new();
        let mut outputs = Vec::new();
        let mut seen_outputs = HashSet::new();
        for &node in nodes {
            crate::source_region::visit_ports(
                view,
                node,
                &contains,
                |value| {
                    if seen_inputs.insert(value) {
                        inputs.push(value);
                    }
                },
                |value| {
                    if seen_outputs.insert(value) {
                        outputs.push(value);
                    }
                },
            );
        }
        Self {
            node_ids: nodes.iter().map(|&node| view.node_id(node)).collect(),
            input_values: inputs,
            output_values: outputs,
            lowered_work: None,
        }
    }
}

/// Artifact authority available to a graph compiler. Foreign ORT callbacks
/// are unscoped; native execution supplies its existing private namespace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphKernelScope {
    #[default]
    Unscoped,
    Executor {
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    },
}

/// Native graph preparation authority. A graph may own new executor artifacts
/// while still executing with a logical state inventory inherited from a parent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphPreparationScope {
    pub artifacts: GraphKernelScope,
    pub inherits_node_state: bool,
}

/// Whole-graph compilation input for an explicitly claimed node.
/// Positional inputs retain ONNX slots; lexical captures follow them in stable
/// value-ID order. The graph includes every sibling and recursively nested body.
pub struct GraphKernelRequest<'a> {
    pub initializer_resolver: Option<&'a dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    pub execution_resources: Option<&'a Arc<crate::resources::ExecutionResources>>,
    pub scope: GraphKernelScope,
    pub graph: &'a Graph,
    pub node: &'a Node,
    pub inputs: &'a [Option<ValueId>],
}

/// Required output ownership protocol for an independently compiled body.
/// A compiler must reject an unsupported protocol before preparing execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorBodyOutputStorage {
    CallerProvided,
    KernelOwned,
}

/// Explicit tensor computation region, with a runtime-only ordered input
/// boundary. Send the complete original graph for topology inspection; `nodes`
/// and `outputs` identify the closed body. Initializer declarations on `inputs`
/// are removed before compilation: selected expert slices are rebound per call,
/// never materialized as whole banks by a body compiler.
#[derive(Clone, Copy)]
pub struct TensorBodyRequest<'a> {
    pub initializer_resolver: Option<&'a dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    pub execution_resources: Option<&'a Arc<crate::resources::ExecutionResources>>,
    pub output_storage: TensorBodyOutputStorage,
    pub scope: GraphKernelScope,
    pub graph: &'a Graph,
    pub nodes: &'a [NodeId],
    pub inputs: &'a [ValueId],
    pub outputs: &'a [ValueId],
}

impl TensorBodyRequest<'_> {
    /// Extract the source region with a fixed-width runtime boundary. Both
    /// native and plugin compilers consume this one preparation rule.
    pub fn isolate(&self) -> Result<Graph> {
        let mut boundary = self.inputs.to_vec();
        let captures = self.graph.captured_inputs_by_node();
        for &id in self.nodes {
            if let Some(node) = self.graph.try_node(id) {
                for value in node
                    .input_values()
                    .chain(captures.get(&id).into_iter().flatten().copied())
                {
                    if self.graph.is_constant_initializer(value) && !boundary.contains(&value) {
                        boundary.push(value);
                    }
                }
            }
        }
        let mut graph = self
            .graph
            .isolate_region(self.nodes, &boundary, self.outputs)
            .map_err(|error| EpError::KernelFailed(format!("compile tensor body: {error}")))?;
        // A constant dependency closes extraction without becoming a mutable
        // runtime input. Preserve its original owner; never read/materialize a
        // declaration that the caller explicitly rebinds at runtime.
        graph.set_inputs(self.inputs.to_vec());
        for value in self.inputs {
            graph.remove_initializer(*value);
            graph.remove_sparse_initializer(*value);
        }
        for &value in graph.inputs().iter().chain(graph.outputs()) {
            if graph
                .value(value)
                .tensor_dtype()
                .is_none_or(|dtype| dtype.bit_size() == 0)
            {
                return Err(EpError::KernelFailed(format!(
                    "tensor body boundary value {value:?} ({:?}) requires fixed-width tensor metadata, got {:?}; bind a supported numeric tensor boundary",
                    graph.value(value).name,
                    graph.value(value).dtype()
                )));
            }
        }
        Ok(graph)
    }
}

/// Whether the host may partition nested bodies before querying their owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NestedGraphPolicy {
    /// Each scope may independently claim and fuse its nodes.
    #[default]
    PartitionIndependently,
    /// Keep nested source operators intact for their owning graph compiler.
    /// Unsupported owning graphs remain unclaimed; this does not promise a
    /// separate leaf partition inside an otherwise unsupported owner.
    PreserveForOwner,
}

/// A complete source claim and the execution context that admitted it.
/// The session retains its source graph, resource envelope and public ports.
/// This in-process result never crosses the ORT plugin ABI.
pub struct HostRootOffer {
    pub claim: SourceRegionClaim,
    pub region: NativeHostRegion,
}

impl HostRootOffer {
    /// An unranked, computed model output may acquire a rank during
    /// conversion. No external region has yet bound storage for it.
    pub fn changed_tensor_port(&self, source: &Graph) -> Option<ValueId> {
        NativeHostRegion::changed_port(source, &self.region.graph, true)
    }
}

/// Optional whole-graph compiler injected by the host runtime. The provider
/// supplies an owned leaf execution context; a compiler must never reconstruct
/// allocators, workspace domains or memory authorities from configuration.
pub trait GraphKernelCompiler: Send + Sync {
    fn nested_graph_policy(&self) -> NestedGraphPolicy {
        NestedGraphPolicy::PreserveForOwner
    }

    /// Read-only capability query over the complete graph. Do not construct an
    /// executor or allocate provider artifacts during discovery.
    fn claim_graph(
        &self,
        graph: &Graph,
        leaf_provider: &dyn ExecutionProvider,
    ) -> Result<Vec<NodeId>>;

    /// Admit one complete graph with its original public interface.
    /// This call always uses an unscoped root with executor-owned results.
    /// Return the private graph that passed admission. Partial regions and
    /// caller-bound outputs belong to `claim_host_regions`.
    fn offer_host_root(
        &self,
        _graph: &Graph,
        _leaf: Arc<dyn ExecutionProvider>,
    ) -> Result<Option<HostRootOffer>> {
        Ok(None)
    }

    /// Discover closed source-coordinate Host regions for a compile-only
    /// facade. Use the same private preparation and caller-output admission
    /// as `compile_tensor_body`. Discovery must not compile or publish artifacts.
    fn claim_host_regions(
        &self,
        _graph: &Graph,
        _leaf_provider: &dyn ExecutionProvider,
        _retained: &[&[NodeId]],
        _output_storage: TensorBodyOutputStorage,
        _scope: GraphKernelScope,
    ) -> Result<Vec<SourceRegionClaim>> {
        Ok(Vec::new())
    }

    /// Identify source inputs the selected Host compiler can retain as
    /// immutable initializers, borrowing the exact admitted backing. The
    /// caller supplies candidates it has proved private to the region. The
    /// returned IDs must be a subset of those candidates and of the original
    /// request's ordered inputs. The caller can omit them from runtime slots
    /// only after validating the full source claim. Do not copy weights or
    /// construct an executor here.
    fn retained_host_initializers(
        &self,
        _request: &TensorBodyRequest<'_>,
        _leaf_provider: &dyn ExecutionProvider,
        _candidates: &[ValueId],
    ) -> Result<Vec<ValueId>> {
        Ok(Vec::new())
    }

    /// Compile a selected, stateless Host region with the storage contract
    /// used when offering it. Respect the caller's rewrite limits and keep
    /// the enclosing resource envelope unchanged.
    fn compile_host_region(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        _pass_context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> Result<Box<dyn Kernel>> {
        self.compile_tensor_body(request, leaf_provider)
    }

    /// Authorize direct Native execution of the prepared region. This is
    /// separate from work estimation. A custom compiler can require its
    /// own kernel even when it can describe the graph for pricing.
    fn prepare_routed_host_region(
        &self,
        _request: TensorBodyRequest<'_>,
        _leaf: &dyn ExecutionProvider,
    ) -> Result<Option<Graph>> {
        Ok(None)
    }

    /// Return the private body on which the leaf may report work when
    /// compiling the same request with required rewrites only. Return `None`
    /// if its lowered geometry cannot be established during discovery.
    fn prepare_required_host_work(
        &self,
        _request: TensorBodyRequest<'_>,
        _leaf_provider: &dyn ExecutionProvider,
    ) -> Result<Option<Graph>> {
        Ok(None)
    }

    /// Compile an explicitly requested, no-owner tensor body. This is distinct
    /// from claiming a control-flow node; do not manufacture a synthetic owner.
    /// Use the supplied leaf context and its existing allocation authorities.
    fn compile_tensor_body(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "provider '{}' graph compiler does not compile tensor body nodes {:?}; implement compile_tensor_body or select a compiler with this capability",
            leaf_provider.name(),
            request.nodes
        )))
    }

    fn compile(
        &self,
        request: GraphKernelRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>>;
}
