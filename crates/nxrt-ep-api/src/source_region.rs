//! Source graph boundaries and convex partitioning shared by Rust providers
//! and the optional plugin bridge.

use crate::error::{EpError, Result};
use crate::kernel::KernelMatch;
use crate::provider::{EpId, ExecutionProvider};
use nxrt_ir::{Graph, GraphView, Node, NodeId, NodeIndex, ValueId};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Boundary of a source claim, independent of the order chosen by the EP.
/// Closure alone does not prove that a cover can be scheduled or compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceBoundary {
    /// Invalid membership, missing dependencies or an incorrect input set.
    Incomplete,
    /// All required ports plus additional outputs produced inside the region.
    ExtraOutputs,
    /// Just the required ports of a proper subset of source nodes.
    ExactSubset,
    /// All live source nodes and exactly their external dependencies and results.
    ExactWhole,
}

impl SourceBoundary {
    pub fn is_closed(self) -> bool {
        self != Self::Incomplete
    }

    pub fn is_exact(self) -> bool {
        matches!(self, Self::ExactSubset | Self::ExactWhole)
    }
}

/// Use identical edge semantics when producing and checking a claim.
/// Graph dependencies include initializer operands and lexical captures.
pub(crate) fn visit_ports(
    view: &GraphView<'_>,
    node: NodeIndex,
    contains: impl Fn(NodeIndex) -> bool,
    mut input: impl FnMut(ValueId),
    mut output: impl FnMut(ValueId),
) {
    for value in view.node_dependencies(node) {
        if view
            .producer(value)
            .is_none_or(|producer| !contains(producer))
        {
            input(view.value_id(value));
        }
    }
    for &value in view.node_outputs(node).iter().flatten() {
        if view.value(value).is_graph_output()
            || view.dependent_nodes(value).any(|user| !contains(user))
        {
            output(view.value_id(value));
        }
    }
}

/// A read-only view for source claims and convex partitioning.
pub struct SourceRegionView<'view, 'graph> {
    pub(crate) view: &'view GraphView<'graph>,
}

/// Disjoint-set forest used to fuse supported nodes into convex partitions.
#[derive(Clone)]
struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            size: vec![1; len],
        }
    }

    fn find(&self, mut node: usize) -> usize {
        while self.parent[node] != node {
            node = self.parent[node];
        }
        node
    }

    fn find_mut(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            let grand = self.parent[self.parent[node]];
            self.parent[node] = grand;
            node = grand;
        }
        node
    }

    fn union(&mut self, a: usize, b: usize) {
        let (root_a, root_b) = (self.find_mut(a), self.find_mut(b));
        if root_a == root_b {
            return;
        }
        let (root, child) = if self.size[root_a] > self.size[root_b]
            || (self.size[root_a] == self.size[root_b] && root_a < root_b)
        {
            (root_a, root_b)
        } else {
            (root_b, root_a)
        };
        self.union_into(root, child);
    }

    fn union_into(&mut self, root: usize, child: usize) {
        debug_assert_eq!(self.parent[root], root);
        debug_assert_eq!(self.parent[child], child);
        debug_assert_ne!(root, child);
        self.parent[child] = root;
        self.size[root] += self.size[child];
    }
}

/// Incremental condensed DAG with a dynamic topological order over active
/// partition representatives.
///
/// Contracting an existing edge `u -> v` introduces a cycle if and only if
/// there is another directed path `u -> w -> ... -> v` of length >= 2. Keeping
/// a valid topological order `pos` lets the check prune every vertex with
/// `pos[x] >= pos[v]`, and either `out_degree(u) == 1` or `in_degree(v) == 1`
/// resolves both the cycle check and the topological order update in O(1).
struct CondensedDag {
    partitions: UnionFind,
    out_edges: Vec<HashSet<usize>>,
    in_edges: Vec<HashSet<usize>>,
    order: Vec<Option<usize>>,
    pos: Vec<usize>,
    visited_stamp: Vec<u32>,
    stamp: u32,
    dfs_stack: Vec<usize>,
    reorder_slots: Vec<usize>,
    b_nodes: Vec<usize>,
    f_nodes: Vec<usize>,
}

impl CondensedDag {
    fn from_partitions(view: &GraphView<'_>, mut partitions: UnionFind) -> Option<Self> {
        let count = view.nodes().len();
        let mut out_edges = vec![HashSet::new(); count];
        let mut in_edges = vec![HashSet::new(); count];
        let mut active = vec![false; count];
        let mut active_count = 0usize;

        for node in view.nodes() {
            let rep = partitions.find_mut(node.as_usize());
            if !active[rep] {
                active[rep] = true;
                active_count += 1;
            }
        }
        for node in view.nodes() {
            let from = partitions.find_mut(node.as_usize());
            for &output in view.node_outputs(node).iter().flatten() {
                for consumer in view.dependent_nodes(output) {
                    let to = partitions.find_mut(consumer.as_usize());
                    if from != to && out_edges[from].insert(to) {
                        in_edges[to].insert(from);
                    }
                }
            }
        }

        // One Kahn pass checks acyclicity and initializes the dynamic
        // topological order.
        let mut in_degree = vec![0usize; count];
        let mut ready = Vec::new();
        for rep in 0..count {
            if active[rep] {
                let deg = in_edges[rep].len();
                in_degree[rep] = deg;
                if deg == 0 {
                    ready.push(rep);
                }
            }
        }
        let mut order = Vec::with_capacity(active_count);
        let mut pos = vec![0usize; count];
        while let Some(vertex) = ready.pop() {
            pos[vertex] = order.len();
            order.push(Some(vertex));
            for &child in &out_edges[vertex] {
                in_degree[child] -= 1;
                if in_degree[child] == 0 {
                    ready.push(child);
                }
            }
        }
        if order.len() != active_count {
            return None;
        }

        Some(Self {
            partitions,
            out_edges,
            in_edges,
            order,
            pos,
            visited_stamp: vec![0; count],
            stamp: 0,
            dfs_stack: Vec::new(),
            reorder_slots: Vec::new(),
            b_nodes: Vec::new(),
            f_nodes: Vec::new(),
        })
    }

    /// Merge the partitions containing `left` and `right` (connected by a
    /// directed edge `left -> right`) if and only if the merge keeps the
    /// condensed graph acyclic.
    fn try_merge(&mut self, left: NodeIndex, right: NodeIndex) -> bool {
        let u = self.partitions.find_mut(left.as_usize());
        let v = self.partitions.find_mut(right.as_usize());
        if u == v {
            return false;
        }

        let u_pos = self.pos[u];
        let v_pos = self.pos[v];
        debug_assert!(u_pos < v_pos, "condensed edge u -> v violates topo order");

        let deg_u = self.out_edges[u].len() + self.in_edges[u].len();
        let deg_v = self.out_edges[v].len() + self.in_edges[v].len();
        let (winner, absorbed) = if deg_u > deg_v || (deg_u == deg_v && u < v) {
            (u, v)
        } else {
            (v, u)
        };

        if self.out_edges[u].len() == 1 {
            // `u` has no outgoing edge other than `u -> v`, so no node in
            // `(u_pos, v_pos)` is reachable from `u`.
            self.order[u_pos] = None;
            self.order[v_pos] = Some(winner);
            self.pos[winner] = v_pos;
        } else if self.in_edges[v].len() == 1 {
            // `v` has no incoming edge other than `u -> v`, so no node in
            // `(u_pos, v_pos)` can reach `v`.
            self.order[v_pos] = None;
            self.order[u_pos] = Some(winner);
            self.pos[winner] = u_pos;
        } else {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.visited_stamp.fill(0);
                self.stamp = 1;
            }
            let stamp = self.stamp;
            self.dfs_stack.clear();
            for &w in &self.out_edges[u] {
                if w != v && self.pos[w] < v_pos && self.visited_stamp[w] != stamp {
                    self.visited_stamp[w] = stamp;
                    self.dfs_stack.push(w);
                }
            }
            let has_forward = !self.dfs_stack.is_empty();
            while let Some(curr) = self.dfs_stack.pop() {
                for &next in &self.out_edges[curr] {
                    if next == v {
                        return false;
                    }
                    if self.pos[next] < v_pos && self.visited_stamp[next] != stamp {
                        self.visited_stamp[next] = stamp;
                        self.dfs_stack.push(next);
                    }
                }
            }
            if !has_forward {
                self.order[u_pos] = None;
                self.order[v_pos] = Some(winner);
                self.pos[winner] = v_pos;
            } else {
                // Partition active nodes in `(u_pos, v_pos)` into `B` (not
                // reachable from `u`) and `F` (reachable from `u`), then place
                // `B, winner, F` into the occupied slots `[u_pos, v_pos)` and
                // release `v_pos`.
                self.reorder_slots.clear();
                self.b_nodes.clear();
                self.f_nodes.clear();
                self.reorder_slots.push(u_pos);
                for slot in (u_pos + 1)..v_pos {
                    if let Some(node) = self.order[slot] {
                        self.reorder_slots.push(slot);
                        if self.visited_stamp[node] == stamp {
                            self.f_nodes.push(node);
                        } else {
                            self.b_nodes.push(node);
                        }
                    }
                }
                self.order[v_pos] = None;
                let mut slot_iter = self.reorder_slots.iter().copied();
                for &node in &self.b_nodes {
                    let slot = slot_iter.next().expect("slot count matches active nodes");
                    self.order[slot] = Some(node);
                    self.pos[node] = slot;
                }
                let winner_slot = slot_iter.next().expect("slot count matches active nodes");
                self.order[winner_slot] = Some(winner);
                self.pos[winner] = winner_slot;
                for &node in &self.f_nodes {
                    let slot = slot_iter.next().expect("slot count matches active nodes");
                    self.order[slot] = Some(node);
                    self.pos[node] = slot;
                }
                debug_assert!(slot_iter.next().is_none());
            }
        }

        // Contract edge `(u, v)` and redirect `absorbed`'s incident edges onto
        // `winner` (small-to-large).
        self.out_edges[u].remove(&v);
        self.in_edges[v].remove(&u);
        self.partitions.union_into(winner, absorbed);

        let moved_out = std::mem::take(&mut self.out_edges[absorbed]);
        for succ in moved_out {
            self.in_edges[succ].remove(&absorbed);
            if succ != winner && self.out_edges[winner].insert(succ) {
                self.in_edges[succ].insert(winner);
            }
        }
        let moved_in = std::mem::take(&mut self.in_edges[absorbed]);
        for pred in moved_in {
            self.out_edges[pred].remove(&absorbed);
            if pred != winner && self.in_edges[winner].insert(pred) {
                self.out_edges[pred].insert(winner);
            }
        }
        true
    }

    fn into_partitions(self) -> UnionFind {
        self.partitions
    }
}

/// An EP's claim over a subgraph it wants to compile and run.
#[derive(Clone, Debug)]
pub struct SubgraphClaim {
    /// The runtime-local EP identifier that produced the claim.
    pub ep_id: EpId,
    /// Claimed nodes, in the plugin's requested fused group.
    pub node_ids: Vec<NodeId>,
    /// Boundary values entering the claimed subgraph from outside it.
    pub input_values: Vec<ValueId>,
    /// Boundary values leaving the claimed subgraph to the rest of the graph.
    pub output_values: Vec<ValueId>,
    /// Optional plugin-specific metadata for a future compiled node.
    pub meta_def: Option<String>,
}

impl From<SubgraphClaim> for crate::SourceRegionClaim {
    fn from(claim: SubgraphClaim) -> Self {
        Self {
            node_ids: claim.node_ids,
            input_values: claim.input_values,
            output_values: claim.output_values,
            lowered_work: None,
        }
    }
}

/// Offers from the native leaf compatibility adapter.
pub enum NativeLeafRegionOffers {
    /// Every source node is available and admitted. A homogeneous caller can
    /// keep the entire graph without building a convex partition schedule.
    WholeGraph,
    /// Closed regions formed from the available, admitted nodes.
    Partial(Vec<crate::SourceRegionClaim>),
}

/// Caller policy before the legacy adapter checks provider capability.
#[derive(Clone)]
pub enum NativeLeafNodePolicy {
    /// Ask the provider for standalone kernel support.
    ProbeProvider,
    /// Use an inherited or explicitly converted revision on the original ports.
    AtOpset(u64),
    /// The caller's executor owns this structural node, not the provider.
    ExecutorOwned,
    /// Leave the node uncovered with the caller's reason.
    Excluded(Cow<'static, str>),
}

pub const CLOSED_SOURCE_REGION_REQUIRED: &str = "requires a closed source region; supply a compatible offer or select a provider with standalone kernels";

/// Prepared artifacts and interchange markers need their provider's runtime
/// diagnostics; they are not ordinary source work.
pub fn uses_runtime_leaf_compatibility(node: &Node) -> bool {
    node.has_runtime_artifact()
        || node.domain() == nxrt_ir::RUNTIME_DOMAIN
        || nxrt_ir::is_ep_context_op(&node.op_type, node.domain())
}

/// Distinguish a source-policy refusal from a provider's standalone decline.
#[derive(Debug)]
pub enum NativeLeafDecline {
    ClosedSourceRequired,
    Excluded(Cow<'static, str>),
    Provider(Cow<'static, str>),
}

impl NativeLeafDecline {
    pub fn into_reason(self) -> Cow<'static, str> {
        match self {
            Self::ClosedSourceRequired => CLOSED_SOURCE_REGION_REQUIRED.into(),
            Self::Provider(reason) | Self::Excluded(reason) => reason,
        }
    }
}

/// Opt-in source offers backed by a provider's standalone kernel registry.
/// Borrowing the registry lets a wrapper delegate only the work its fallback
/// can perform, without exposing the wrapper's private runtime kernels.
pub struct IndependentRegions<'ep> {
    registry: &'ep dyn ExecutionProvider,
}

impl<'ep> IndependentRegions<'ep> {
    pub fn from_kernel_registry(registry: &'ep dyn ExecutionProvider) -> Self {
        Self { registry }
    }
}

/// An independent source region. Its ports borrow the exact source until
/// extraction. A compiler's indivisible multi-node claim cannot produce one.
pub struct IndependentRegion<'graph> {
    graph: &'graph Graph,
    node: NodeId,
    executor_owned: bool,
}

/// The outcome for one provider, in the order supplied by the caller.
pub type IndependentOffer<'g> = std::result::Result<IndependentRegion<'g>, NativeLeafDecline>;

impl<'g> IndependentRegion<'g> {
    fn resolve(
        graph: &'g Graph,
        node: &Node,
        provider: &dyn ExecutionProvider,
        policy: NativeLeafNodePolicy,
    ) -> IndependentOffer<'g> {
        let opset = match policy {
            NativeLeafNodePolicy::Excluded(reason) => {
                return Err(NativeLeafDecline::Excluded(reason));
            }
            NativeLeafNodePolicy::ExecutorOwned => {
                return Ok(Self {
                    graph,
                    node: node.id(),
                    executor_owned: true,
                });
            }
            NativeLeafNodePolicy::ProbeProvider => graph.effective_opset(node).unwrap_or(u64::MAX),
            NativeLeafNodePolicy::AtOpset(opset) => opset,
        };
        let registry = if uses_runtime_leaf_compatibility(node) {
            provider
        } else {
            provider
                .independent_regions()
                .ok_or(NativeLeafDecline::ClosedSourceRequired)?
                .registry
        };
        match crate::capability::node_capability_at_opset(graph, node, opset, registry) {
            KernelMatch::Supported { .. } => Ok(Self {
                graph,
                node: node.id(),
                executor_owned: false,
            }),
            KernelMatch::Unsupported { reason } => Err(NativeLeafDecline::Provider(reason)),
        }
    }

    pub fn executor_owned(&self) -> bool {
        self.executor_owned
    }

    pub fn into_claim(self, view: &GraphView<'_>) -> Result<crate::SourceRegionClaim> {
        let invalid_source = || {
            EpError::KernelFailed(format!(
                "independent region for source node #{} requires its original source view; derive the claim from the graph used to query the offer",
                self.node.0,
            ))
        };
        if !std::ptr::eq(view.graph(), self.graph) {
            return Err(invalid_source());
        }
        let index = view.node_index(self.node).ok_or_else(invalid_source)?;
        Ok(crate::SourceRegionClaim::from_membership(
            view,
            &[index],
            |node| node == index,
        ))
    }
}

/// Stream independent region alternatives in the requested source order.
/// The inner iterator preserves provider order, including declines. A whole
/// cover can stop at its first gap and function expansion at its first match.
/// Costed placement consumes all alternatives for one region before advancing.
/// This never allocates a node-by-provider table or splits compiler claims.
pub fn independent_source_regions<'g, 'ep>(
    graph: &'g Graph,
    order: impl IntoIterator<Item = NodeId>,
    providers: impl Iterator<Item = &'ep dyn ExecutionProvider> + Clone,
    policy: impl Fn(&Node, usize) -> NativeLeafNodePolicy + Copy,
) -> impl Iterator<Item = Result<(&'g Node, impl Iterator<Item = IndependentOffer<'g>>)>> {
    order.into_iter().map(move |id| {
        let node = graph.try_node(id).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "independent region references missing source node #{}. Rebuild the region order from the current graph",
                id.0
            ))
        })?;
        let offers = providers.clone().enumerate().map(move |(index, provider)| {
            IndependentRegion::resolve(graph, node, provider, policy(node, index))
        });
        Ok((node, offers))
    })
}

/// Check a terminal provider without constructing a view or partition DAG.
/// The first decline follows live source order, even for a non-topological IR.
pub fn independent_cover_gap(
    graph: &Graph,
    provider: &dyn ExecutionProvider,
) -> Result<Option<(NodeId, NativeLeafDecline)>> {
    for row in independent_source_regions(
        graph,
        graph.nodes().keys(),
        std::iter::once(provider),
        |_, _| NativeLeafNodePolicy::ProbeProvider,
    ) {
        let (node, mut offers) = row?;
        if let Err(decline) = offers.next().expect("one provider") {
            return Ok(Some((node.id(), decline)));
        }
    }
    Ok(None)
}

impl<'view, 'graph> SourceRegionView<'view, 'graph> {
    /// Borrow a graph with its cached node and value indices.
    pub fn new(view: &'view GraphView<'graph>) -> Self {
        Self { view }
    }

    /// Classify one offer without changing its ordered ports or constructing a
    /// second claim. The result applies only to this source and membership.
    pub fn classify_boundary(&self, claim: &crate::SourceRegionClaim) -> SourceBoundary {
        let Ok(mut ids) = claim.validate_source_ids(self.view.graph()) else {
            return SourceBoundary::Incomplete;
        };
        for &id in &claim.node_ids {
            let Some(node) = self.view.node_index(id) else {
                return SourceBoundary::Incomplete;
            };
            visit_ports(
                self.view,
                node,
                |member| ids.members.contains(&self.view.node_id(member)),
                |input| {
                    ids.inputs.insert(input, true);
                },
                |output| {
                    ids.outputs.insert(output, true);
                },
            );
            if ids.inputs.len() != claim.input_values.len()
                || ids.outputs.len() != claim.output_values.len()
            {
                return SourceBoundary::Incomplete;
            }
        }
        if ids.inputs.values().any(|&used| !used) {
            SourceBoundary::Incomplete
        } else if ids.outputs.values().any(|&used| !used) {
            SourceBoundary::ExtraOutputs
        } else if ids.members.len() == self.view.nodes().len() {
            SourceBoundary::ExactWhole
        } else {
            SourceBoundary::ExactSubset
        }
    }

    /// Check a partial cover by contracting each whole region; uncovered
    /// source nodes stay singleton vertices until a later offer owns them.
    pub fn source_regions_are_schedulable<'regions>(
        &self,
        regions: impl IntoIterator<Item = &'regions [NodeId]>,
    ) -> bool {
        let count = self.view.nodes().len();
        let mut membership = vec![false; count];
        let mut partitions = UnionFind::new(count);
        let mut contracted = false;
        for region in regions {
            let Some((first, rest)) = region.split_first() else {
                return false;
            };
            let mut include = |id| {
                let index = self.view.node_index(id)?.as_usize();
                (!std::mem::replace(&mut membership[index], true)).then_some(index)
            };
            let Some(first) = include(*first) else {
                return false;
            };
            for &id in rest {
                let Some(index) = include(id) else {
                    return false;
                };
                partitions.union(first, index);
                contracted = true;
            }
        }
        !contracted || CondensedDag::from_partitions(self.view, partitions).is_some()
    }

    /// Ask a native Rust EP which subgraphs it can handle.
    ///
    /// Supported nodes are fused into deterministic, **convex** partitions.
    /// Adjacent supported nodes are co-partitioned only when the merge keeps
    /// every claim convex, so no directed path leaves a claim, passes through an
    /// excluded node, and re-enters it. Unsupported nodes and merges that would
    /// break convexity split the region into several claims, preserving ORT's
    /// `GetCapability` schedulability contract rather than flattening by EP.
    pub fn query_capabilities(&self, ep: &dyn ExecutionProvider) -> Result<Vec<SubgraphClaim>> {
        self.query_capabilities_filtered(ep, |_, _| true)
    }

    /// Like [`Self::query_capabilities`], but additionally requires every claimed
    /// node to satisfy `node_admissible`.
    ///
    /// The predicate is applied *before* convex partitioning, so a rejected node
    /// is excluded from the supported set and ORT partitions *around* it — the
    /// rest of the graph can still be claimed. This is the correct granularity
    /// for graph-level admissibility constraints that a per-op `supports_op`
    /// cannot express (e.g. a plugin whose compile path cannot route a node's
    /// weight-initializer inputs): declining the node here keeps it out of every
    /// convex claim rather than dropping a whole partition after the fact.
    pub fn query_capabilities_filtered<F>(
        &self,
        ep: &dyn ExecutionProvider,
        node_admissible: F,
    ) -> Result<Vec<SubgraphClaim>>
    where
        F: FnMut(NodeIndex, bool) -> bool,
    {
        self.query_remaining_capabilities_filtered(ep, &[], node_admissible)
    }

    /// Query and group supported nodes around already retained, indivisible
    /// claims. Returned claims and retained claims must be schedulable together.
    pub fn query_remaining_capabilities_filtered<F>(
        &self,
        ep: &dyn ExecutionProvider,
        retained: &[&[NodeId]],
        mut node_admissible: F,
    ) -> Result<Vec<SubgraphClaim>>
    where
        F: FnMut(NodeIndex, bool) -> bool,
    {
        let graph_claims = crate::GraphKernelClaims::query(ep, self.view.graph())?;
        self.partition_remaining_nodes(retained, |node| {
            let graph_kernel = graph_claims.contains(self.view.node(node).id());
            if !node_admissible(node, graph_kernel) {
                return false;
            }
            let opset = self
                .view
                .graph()
                .effective_opset(self.view.node(node))
                .unwrap_or(0);
            graph_kernel || ep.supports_node(self.view, node, opset).is_supported()
        })
    }

    /// Adapt native leaf support into closed source offers for the existing
    /// mixed executor. Keep previously selected regions indivisible and inspect
    /// only uncovered nodes. The caller supplies ownership and exclusion
    /// policy; this adapter handles standalone kernel admission.
    pub fn offer_native_leaf_regions<'regions>(
        &self,
        ep: &dyn ExecutionProvider,
        retained: impl IntoIterator<Item = &'regions [NodeId]>,
        policy: impl Fn(&Node) -> NativeLeafNodePolicy,
        mut decline: impl FnMut(NodeId, Cow<'static, str>),
    ) -> Result<NativeLeafRegionOffers> {
        let total = self.view.nodes().len();
        let (covered, retained_dag) = self.retained_source_regions(retained)?;
        let mut admitted = vec![false; total];
        let mut count = 0;
        let uncovered = self.view.nodes().filter(|index| {
            !covered
                .as_ref()
                .is_some_and(|covered| covered[index.as_usize()])
        });
        let order = uncovered.map(|index| self.view.node_id(index));
        for row in
            independent_source_regions(self.view.graph(), order, std::iter::once(ep), |node, _| {
                policy(node)
            })
        {
            let (node, mut candidates) = row?;
            if let Err(reason) = candidates.next().expect("one provider") {
                decline(node.id(), reason.into_reason());
                continue;
            }
            let index = self
                .view
                .node_index(node.id())
                .expect("node in current view");
            admitted[index.as_usize()] = true;
            count += 1;
        }
        if count == total {
            return Ok(NativeLeafRegionOffers::WholeGraph);
        }
        let offers = if count == 0 {
            Vec::new()
        } else if let Some(dag) = retained_dag {
            self.group_claimed_nodes_with_dag(&admitted, dag)
        } else {
            self.group_claimed_nodes(&admitted, UnionFind::new(total))
        };
        let covered = offers
            .iter()
            .map(|offer| offer.node_ids.len())
            .sum::<usize>();
        if covered != count {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' admitted {count} source nodes, but native region grouping covered {covered}; validate the source graph before placement",
                ep.name(),
            )));
        }
        Ok(NativeLeafRegionOffers::Partial(
            offers.into_iter().map(Into::into).collect(),
        ))
    }

    /// Validate retained node membership and scheduling before extending a cover.
    /// This does not check boundary ports, shapes, or coverage.
    pub fn validate_retained_source_regions<'regions>(
        &self,
        retained: impl IntoIterator<Item = &'regions [NodeId]>,
    ) -> Result<()> {
        self.retained_source_regions(retained).map(|_| ())
    }

    fn retained_source_regions<'regions>(
        &self,
        retained: impl IntoIterator<Item = &'regions [NodeId]>,
    ) -> Result<(Option<Vec<bool>>, Option<CondensedDag>)> {
        let invalid = |reason: std::fmt::Arguments<'_>| {
            EpError::KernelFailed(format!(
                "retained source regions {reason}; select disjoint schedulable regions on the current graph",
            ))
        };
        let total = self.view.nodes().len();
        let mut covered = None;
        let mut retained_groups = None;
        for (region_index, region) in retained.into_iter().enumerate() {
            let covered = covered.get_or_insert_with(|| vec![false; total]);
            let (first, rest) = region
                .split_first()
                .ok_or_else(|| invalid(format_args!("include empty claim #{region_index}")))?;
            let mut include = |id: NodeId| {
                let index = self
                    .view
                    .node_index(id)
                    .ok_or_else(|| {
                        invalid(format_args!(
                            "name absent source node #{} in claim #{region_index}",
                            id.0,
                        ))
                    })?
                    .as_usize();
                if std::mem::replace(&mut covered[index], true) {
                    return Err(invalid(format_args!(
                        "overlap at source node #{} in claim #{region_index}",
                        id.0,
                    )));
                }
                Ok(index)
            };
            let first = include(*first)?;
            for &id in rest {
                let partitions = retained_groups.get_or_insert_with(|| UnionFind::new(total));
                partitions.union(first, include(id)?);
            }
        }
        let dag = retained_groups
            .map(|partitions| {
                CondensedDag::from_partitions(self.view, partitions)
                    .ok_or_else(|| invalid(format_args!("form a cyclic partition graph")))
            })
            .transpose()?;
        Ok((covered, dag))
    }

    /// Partition available source nodes around already selected indivisible
    /// regions. This establishes closure and schedulability, not admission.
    pub fn partition_remaining_nodes(
        &self,
        retained: &[&[NodeId]],
        mut selected: impl FnMut(NodeIndex) -> bool,
    ) -> Result<Vec<SubgraphClaim>> {
        let (covered, dag) = self.retained_source_regions(retained.iter().copied())?;
        Ok(self.partition_selected_nodes_with_dag(
            |node| !covered.as_ref().is_some_and(|mask| mask[node.as_usize()]) && selected(node),
            dag,
        ))
    }

    /// Partition an already selected node set into deterministic convex groups.
    /// This is structural only: it neither queries a provider nor establishes
    /// that the resulting groups are executable.
    pub fn partition_selected_nodes(
        &self,
        selected: impl FnMut(NodeIndex) -> bool,
    ) -> Vec<SubgraphClaim> {
        self.partition_selected_nodes_with_dag(selected, None)
    }

    fn partition_selected_nodes_with_dag(
        &self,
        mut selected: impl FnMut(NodeIndex) -> bool,
        dag: Option<CondensedDag>,
    ) -> Vec<SubgraphClaim> {
        let node_count = self.view.nodes().len();
        let mut membership = vec![false; node_count];
        let mut any_selected = false;
        for node in self.view.nodes() {
            let found = selected(node);
            membership[node.as_usize()] = found;
            any_selected |= found;
        }
        if !any_selected {
            return Vec::new();
        }
        if let Some(dag) = dag {
            self.group_claimed_nodes_with_dag(&membership, dag)
        } else {
            self.group_claimed_nodes(&membership, UnionFind::new(node_count))
        }
    }

    /// Coalesce already admitted, disjoint claims for the same provider.
    /// Each source claim stays intact and the condensed graph stays acyclic.
    /// The caller must revalidate the compiled boundary of expanded claims.
    pub fn coalesce_claims(&self, claims: &[SubgraphClaim]) -> Option<Vec<SubgraphClaim>> {
        let count = self.view.nodes().len();
        let mut membership = vec![false; count];
        let mut partitions = UnionFind::new(count);
        let ep = claims.first()?.ep_id;
        for claim in claims {
            if claim.ep_id != ep || claim.meta_def.is_some() {
                return None;
            }
            let (first, rest) = claim.node_ids.split_first()?;
            let first = self.view.node_index(*first)?.as_usize();
            if std::mem::replace(&mut membership[first], true) {
                return None;
            }
            for &node in rest {
                let node = self.view.node_index(node)?.as_usize();
                if std::mem::replace(&mut membership[node], true) {
                    return None;
                }
                partitions.union(first, node);
            }
        }
        let dag = CondensedDag::from_partitions(self.view, partitions)?;
        let mut grouped = self.group_claimed_nodes_with_dag(&membership, dag);
        for claim in &mut grouped {
            claim.ep_id = ep;
        }
        Some(grouped)
    }

    fn group_claimed_nodes(
        &self,
        membership: &[bool],
        mut partitions: UnionFind,
    ) -> Vec<SubgraphClaim> {
        let mut dag: Option<CondensedDag> = None;
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                for neighbor in self.view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()] {
                        continue;
                    }
                    let state = match &mut dag {
                        Some(state) => state,
                        None => {
                            if partitions.find_mut(node.as_usize())
                                == partitions.find_mut(neighbor.as_usize())
                            {
                                continue;
                            }
                            let Some(built) =
                                CondensedDag::from_partitions(self.view, partitions.clone())
                            else {
                                return Vec::new();
                            };
                            dag.insert(built)
                        }
                    };
                    state.try_merge(node, neighbor);
                }
            }
        }
        let partitions = match dag {
            Some(dag) => dag.into_partitions(),
            None => partitions,
        };
        self.emit_partition_claims(membership, &partitions)
    }

    fn group_claimed_nodes_with_dag(
        &self,
        membership: &[bool],
        mut dag: CondensedDag,
    ) -> Vec<SubgraphClaim> {
        // Fuse adjacent supported nodes, but only when the merge keeps the
        // partition convex. Two supported nodes may share a claim only if
        // merging their partitions introduces no directed path that leaves the
        // claim, passes through an excluded (e.g. unsupported) node, and
        // re-enters it. Such a non-convex partition would form a dependency
        // cycle with the excluded node and be unschedulable.
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                for neighbor in self.view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()] {
                        continue;
                    }
                    dag.try_merge(node, neighbor);
                }
            }
        }
        let partitions = dag.into_partitions();
        self.emit_partition_claims(membership, &partitions)
    }

    fn emit_partition_claims(
        &self,
        membership: &[bool],
        partitions: &UnionFind,
    ) -> Vec<SubgraphClaim> {
        // Emit one claim per partition, ordered by first (topological) node and
        // with deterministic node membership.
        let mut order = Vec::new();
        let mut components: HashMap<usize, Vec<NodeIndex>> = HashMap::new();
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            let root = partitions.find(node.as_usize());
            let component = components.entry(root).or_default();
            if component.is_empty() {
                order.push(root);
            }
            component.push(node);
        }
        order
            .into_iter()
            .map(|root| {
                let mut component = components.remove(&root).expect("root has a component");
                component.sort_unstable();
                self.claim_for_component(&component, |member| {
                    let index = member.as_usize();
                    membership[index] && partitions.find(index) == root
                })
            })
            .collect()
    }

    fn claim_for_component(
        &self,
        nodes: &[NodeIndex],
        contains: impl Fn(NodeIndex) -> bool,
    ) -> SubgraphClaim {
        let region = crate::SourceRegionClaim::from_membership(self.view, nodes, contains);
        SubgraphClaim {
            ep_id: EpId(0),
            node_ids: region.node_ids,
            input_values: region.input_values,
            output_values: region.output_values,
            meta_def: None,
        }
    }
}

#[cfg(test)]
mod convex_partition_tests {
    use super::*;
    use nxrt_ir::{DataType, Dim, Graph, GraphView, GraphViewCache, Node, NodeId, ValueId};

    /// Reference O(A*(N+E)) convex partitioning oracle using full Kahn's
    /// algorithm on every trial merge.
    fn reference_kahn_partitions(
        view: &GraphView<'_>,
        membership: &[bool],
        mut partitions: UnionFind,
    ) -> Option<Vec<Vec<NodeId>>> {
        let is_acyclic = |uf: &UnionFind| -> bool {
            let mut edges: HashSet<(usize, usize)> = HashSet::new();
            let mut successors: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut in_degree: HashMap<usize, usize> = HashMap::new();
            for node in view.nodes() {
                in_degree.entry(uf.find(node.as_usize())).or_insert(0);
            }
            for node in view.nodes() {
                let from = uf.find(node.as_usize());
                for &output in view.node_outputs(node).iter().flatten() {
                    for consumer in view.dependent_nodes(output) {
                        let to = uf.find(consumer.as_usize());
                        if from != to && edges.insert((from, to)) {
                            successors.entry(from).or_default().push(to);
                            *in_degree.entry(to).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut ready: Vec<usize> = in_degree
                .iter()
                .filter(|&(_, &deg)| deg == 0)
                .map(|(&v, _)| v)
                .collect();
            let mut resolved = 0usize;
            while let Some(v) = ready.pop() {
                resolved += 1;
                if let Some(children) = successors.get(&v) {
                    for &c in children {
                        let d = in_degree.get_mut(&c).unwrap();
                        *d -= 1;
                        if *d == 0 {
                            ready.push(c);
                        }
                    }
                }
            }
            resolved == in_degree.len()
        };

        if !is_acyclic(&partitions) {
            return None;
        }
        for node in view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in view.node_outputs(node).iter().flatten() {
                for neighbor in view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()]
                        || partitions.find(node.as_usize()) == partitions.find(neighbor.as_usize())
                    {
                        continue;
                    }
                    let mut trial = partitions.clone();
                    trial.union(node.as_usize(), neighbor.as_usize());
                    if is_acyclic(&trial) {
                        partitions.union(node.as_usize(), neighbor.as_usize());
                    }
                }
            }
        }

        let mut order = Vec::new();
        let mut components: HashMap<usize, Vec<NodeId>> = HashMap::new();
        for node in view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            let root = partitions.find(node.as_usize());
            let component = components.entry(root).or_default();
            if component.is_empty() {
                order.push(root);
            }
            component.push(view.node_id(node));
        }
        Some(
            order
                .into_iter()
                .map(|root| {
                    let mut c = components.remove(&root).unwrap();
                    c.sort_unstable();
                    c
                })
                .collect(),
        )
    }

    fn build_dag(node_count: usize, edges: &[(usize, usize)]) -> Graph {
        let mut graph = Graph::new();
        let root_in = graph.create_named_value("in", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(root_in);
        let mut outputs: Vec<ValueId> = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let mut inputs: Vec<Option<ValueId>> = edges
                .iter()
                .filter(|&&(_, dst)| dst == i)
                .map(|&(src, _)| Some(outputs[src]))
                .collect();
            if inputs.is_empty() {
                inputs.push(Some(root_in));
            }
            let out =
                graph.create_named_value(format!("v{i}"), DataType::Float32, vec![Dim::Static(1)]);
            graph.insert_node(Node::new(NodeId(i as u32), "Add", inputs, vec![out]));
            outputs.push(out);
        }
        if let Some(&last) = outputs.last() {
            graph.add_output(last);
        }
        graph
    }

    #[test]
    fn boundary_distinguishes_exact_whole_partial_and_extra_outputs() {
        // Both roots read the same external input. Each feeds a different
        // public output, including a repeated consumer edge.
        let mut graph = build_dag(4, &[(0, 2), (0, 2), (1, 3)]);
        let third = graph.node(NodeId(2)).output_values().next().unwrap();
        graph.add_output(third);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);
        let ports = SourceRegionView::new(&view);
        let nodes: Vec<_> = view.nodes().collect();
        let mut all = crate::SourceRegionClaim::from_membership(&view, &nodes, |_| true);
        all.node_ids.reverse();
        all.output_values.reverse();
        let ordered = all.output_values.clone();
        assert_eq!(ports.classify_boundary(&all), SourceBoundary::ExactWhole);
        assert_eq!(all.output_values, ordered);
        let part =
            crate::SourceRegionClaim::from_membership(&view, &nodes[..1], |id| id == nodes[0]);
        assert_eq!(ports.classify_boundary(&part), SourceBoundary::ExactSubset);
        let mut missing = part.clone();
        missing.output_values.clear();
        assert_eq!(
            ports.classify_boundary(&missing),
            SourceBoundary::Incomplete
        );
        all.output_values.push(part.output_values[0]);
        let extra = ports.classify_boundary(&all);
        assert!(extra.is_closed());
        assert!(!extra.is_exact());
        assert_eq!(extra, SourceBoundary::ExtraOutputs);
        all.output_values.pop();
        all.input_values.clear();
        assert_eq!(ports.classify_boundary(&all), SourceBoundary::Incomplete);
    }

    #[test]
    fn invalid_or_unused_ports_cannot_certify_whole_source_membership() {
        let mut graph = build_dag(2, &[(0, 1)]);
        let unused = graph.create_named_value("unused", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(unused);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);
        let ports = SourceRegionView::new(&view);
        let nodes: Vec<_> = view.nodes().collect();
        let all = crate::SourceRegionClaim::from_membership(&view, &nodes, |_| true);
        assert_eq!(ports.classify_boundary(&all), SourceBoundary::ExactWhole);
        let mut invalid = all.clone();
        invalid.input_values.push(unused);
        assert!(!ports.classify_boundary(&invalid).is_closed());
        invalid.input_values = vec![unused];
        assert!(!ports.classify_boundary(&invalid).is_closed());
        invalid = all.clone();
        invalid.node_ids[1] = invalid.node_ids[0];
        assert!(!ports.classify_boundary(&invalid).is_closed());
        invalid = all.clone();
        invalid.output_values.push(all.output_values[0]);
        assert!(!ports.classify_boundary(&invalid).is_closed());
        invalid = all;
        invalid.node_ids[0] = NodeId(u32::MAX);
        assert!(!ports.classify_boundary(&invalid).is_closed());
    }

    #[test]
    fn incremental_convex_partitioning_matches_kahn_oracle_on_diamond_and_random_dags() {
        // Explicit diamond: 0 -> 1 (excluded) -> 2, and 0 -> 2.
        // Merging 0 and 2 must be rejected because 0 -> 1 -> 2 leaves and re-enters.
        let diamond = build_dag(3, &[(0, 1), (1, 2), (0, 2)]);
        let cache = GraphViewCache::build(&diamond).unwrap();
        let view = GraphView::new(&diamond, &cache);
        let source_view = SourceRegionView::new(&view);
        let membership = vec![true, false, true];
        let actual: Vec<Vec<NodeId>> = source_view
            .group_claimed_nodes(&membership, UnionFind::new(3))
            .into_iter()
            .map(|c| c.node_ids)
            .collect();
        let expected = reference_kahn_partitions(&view, &membership, UnionFind::new(3)).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 2, "0 and 2 must remain in separate claims");

        // Pseudo-random dense DAGs exercising general-case DFS + dynamic
        // topological-order reordering (`B, winner, F`).
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for trial in 0..40 {
            let n = 12 + (trial % 18);
            let mut edges = Vec::new();
            for src in 0..n {
                for dst in (src + 1)..n {
                    if (next_u64() % 5) == 0 {
                        edges.push((src, dst));
                    }
                }
            }
            let graph = build_dag(n, &edges);
            let cache = GraphViewCache::build(&graph).unwrap();
            let view = GraphView::new(&graph, &cache);
            let source_view = SourceRegionView::new(&view);
            let membership: Vec<bool> = (0..n).map(|_| (next_u64() % 3) != 0).collect();

            let actual: Vec<Vec<NodeId>> = source_view
                .group_claimed_nodes(&membership, UnionFind::new(n))
                .into_iter()
                .map(|c| c.node_ids)
                .collect();
            let expected =
                reference_kahn_partitions(&view, &membership, UnionFind::new(n)).unwrap();
            assert_eq!(actual, expected, "mismatch on random DAG trial {trial}");
        }
    }

    #[test]
    fn coalesce_claims_rejects_non_convex_initial_partition() {
        // 0 -> 1 -> 2: pre-grouping {0, 2} leaves 1 outside and forms a cycle.
        let chain = build_dag(3, &[(0, 1), (1, 2)]);
        let cache = GraphViewCache::build(&chain).unwrap();
        let view = GraphView::new(&chain, &cache);
        let source_view = SourceRegionView::new(&view);
        let nodes: Vec<NodeId> = view.nodes().map(|n| view.node_id(n)).collect();
        let cyclic_claim = SubgraphClaim {
            ep_id: EpId(1),
            node_ids: vec![nodes[0], nodes[2]],
            input_values: vec![],
            output_values: vec![],
            meta_def: None,
        };
        assert!(source_view.coalesce_claims(&[cyclic_claim]).is_none());
    }

    #[test]
    fn incremental_convex_partitioning_handles_large_residual_graph() {
        // 2,000-node residual chain with periodic excluded nodes.
        let n = 2000;
        let mut edges = Vec::with_capacity(n * 2);
        for i in 0..(n - 1) {
            edges.push((i, i + 1));
            if i + 4 < n && i % 4 == 0 {
                edges.push((i, i + 4));
            }
        }
        let graph = build_dag(n, &edges);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);
        let source_view = SourceRegionView::new(&view);
        // Exclude every 20th node so partitions split cleanly around exclusions.
        let membership: Vec<bool> = (0..n).map(|i| i % 20 != 10).collect();
        let claims = source_view.group_claimed_nodes(&membership, UnionFind::new(n));
        // Every excluded node splits the chain; with skip edges of stride 4
        // crossing excluded nodes at 10, 30, ..., nodes before and after an
        // excluded node must stay in separate convex claims.
        let claimed_count: usize = claims.iter().map(|c| c.node_ids.len()).sum();
        assert_eq!(claimed_count, membership.iter().filter(|&&m| m).count());
        assert!(claims.len() >= n / 20);
    }
}
