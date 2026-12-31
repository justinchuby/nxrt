//! Schedule a closed region at one existing dispatch. Keep the graph borrowed
//! so neither a stale node ID nor a partially rewritten graph can be admitted.
mod liveness;
pub use liveness::live_schedule;
mod replacements;
pub use replacements::{
    Materializations, Replacements, can_materialize, materialize_batch, rewrite_batch,
};

use nxrt_ir::{Graph, NodeId, ValueId};
use std::collections::HashMap;
use std::collections::HashSet;

/// Non-anchor values are private unless the kernel explicitly publishes
/// them (for example paired K and V writes). The anchor retains its ports.
pub struct Candidate {
    anchor: NodeId,
    consumed: Vec<NodeId>,
    published: Vec<ValueId>,
    bypassed: Vec<(NodeId, NodeId)>,
}

impl Candidate {
    pub fn new(anchor: NodeId, nodes: impl IntoIterator<Item = NodeId>) -> Self {
        Self {
            anchor,
            // Some matchers describe the entire replacement including its
            // anchor (notably rotary). Its dispatch must remain scheduled.
            consumed: nodes.into_iter().filter(|&id| id != anchor).collect(),
            published: Vec::new(),
            bypassed: Vec::new(),
        }
    }
    /// The caller must prove that the replacement reconstructs this
    /// dependency internally. Other uses of the producer stay live.
    pub fn bypass_producer(mut self, reader: NodeId, producer: NodeId) -> Self {
        self.bypassed.push((reader, producer));
        self
    }
    pub fn publish(mut self, values: impl IntoIterator<Item = ValueId>) -> Self {
        self.published.extend(values);
        self
    }
}

/// A producer can be deferred into one specific input slot only when
/// that edge is its sole reader. Check lexical visibility lazily, since
/// named provider graphs can require a nested scope walk.
fn private_input<R: PartialEq>(uses: &[R], reader: R, exposed: impl FnOnce() -> bool) -> bool {
    uses == [reader] && !exposed()
}

/// Backward selection for providers with an already ordered, slotted graph.
/// A chain has one external reader. The provider proves the producer's
/// operator semantics and supplies all readers, including duplicate slots.
pub struct ChainSelection {
    anchor: usize,
    next: (usize, usize),
    members: Vec<usize>,
}

impl ChainSelection {
    pub fn new(consumer: usize, input: usize) -> Self {
        Self {
            anchor: consumer,
            next: (consumer, input),
            members: Vec::new(),
        }
    }

    /// Extend only along an exclusive edge in this schedule. Failure leaves
    /// the previous chain intact. The next edge enters the given input slot.
    pub fn extend(
        &mut self,
        producer: usize,
        input: usize,
        readers: &[(usize, usize)],
        exposed: impl FnOnce() -> bool,
    ) -> bool {
        if producer >= self.next.0 || !private_input(readers, self.next, exposed) {
            return false;
        }
        self.members.push(producer);
        self.next = (producer, input);
        true
    }

    pub fn producers(&self) -> &[usize] {
        &self.members
    }

    /// Recheck the partition after scheduling. An eager or missing span
    /// cannot license removing a producer from the caller's execution.
    pub fn in_one_region(&self, spans: &[Option<usize>]) -> bool {
        let Some(Some(region)) = spans.get(self.anchor) else {
            return false;
        };
        !self.members.is_empty()
            && self
                .members
                .iter()
                .all(|&i| spans.get(i) == Some(&Some(*region)))
    }
}

fn boundary(graph: &Graph, captures: impl IntoIterator<Item = ValueId>) -> HashSet<ValueId> {
    graph.outputs().iter().copied().chain(captures).collect()
}

/// Snapshot the outputs and lexical captures for passes which only rewire
/// ordinary readers. Rebuild after changing either boundary. Query ordinary
/// uses on the live graph before removing any producer.
pub fn exposed_values(graph: &Graph) -> HashSet<ValueId> {
    boundary(
        graph,
        graph.captured_inputs_by_node().into_values().flatten(),
    )
}

/// Check a live edge without building a schedule. Use a boundary snapshot
/// instead for repeated probes over graphs with lexical captures.
pub fn observable(graph: &Graph, value: ValueId) -> bool {
    graph.value(value).is_graph_output()
        || (!graph.subgraphs().is_empty()
            && graph
                .captured_inputs_by_node()
                .values()
                .any(|values| values.contains(&value)))
}

/// One reader may consume the same value at several slots. Use this only
/// when replacing that entire reader, never when redirecting one input.
pub fn private_reader(graph: &Graph, value: ValueId) -> Option<NodeId> {
    let [reader] = graph.consumers(value)[..] else {
        return None;
    };
    (!observable(graph, value)).then_some(reader)
}

/// Exactly one ordinary input slot, with no external observer.
pub fn private_use(graph: &Graph, value: ValueId) -> Option<(NodeId, u32)> {
    if graph.num_uses(value) != 1 || observable(graph, value) {
        return None;
    }
    graph.uses(value).first().copied()
}

/// Ordered boundary of a contraction on the borrowed graph. Reconstruction
/// dependencies are read in place of their bypassed result. A reconstructed
/// producer can remain live elsewhere and is never implicitly reserved.
pub struct Region {
    pub body: Vec<NodeId>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

/// Result ports stay in the outer arena. The new node IDs belong only to
/// the returned graph. Callers must build fresh indexes on that graph.
pub struct RewrittenCalls<'g> {
    schedule: std::rc::Rc<HashMap<NodeId, usize>>,
    extended: bool,
    graph: std::borrow::Cow<'g, Graph>,
    /// Source anchor to inserted call and the original members it replaced.
    contracted: HashMap<NodeId, (NodeId, Vec<NodeId>)>,
}

impl<'g> RewrittenCalls<'g> {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    /// The initial batch is checked when produced. Revalidate once after
    /// all subsequent upgrades, including when consuming a compiled graph.
    pub fn finish(self) -> nxrt_ir::Result<std::borrow::Cow<'g, Graph>> {
        if self.extended {
            self.graph
                .validate()
                .map_err(nxrt_ir::IrError::GraphInvalid)?;
        }
        Ok(self.graph)
    }
    pub fn call(&self, anchor: NodeId) -> Option<NodeId> {
        self.contracted.get(&anchor).map(|entry| entry.0)
    }

    /// Extend one winner after a binding-dependent ownership check. The
    /// source identity matters even if two graphs have identical arena IDs.
    /// Only the original selection can supply the flat definition. Reject
    /// shrinking an existing group or stealing another installed call.
    pub fn extend<K: nxrt_ir::operator::BodyKind>(
        &mut self,
        selection: &Selection<'_>,
        anchor: NodeId,
        kind: K,
    ) -> nxrt_ir::Result<NodeId> {
        self.extend_region::<K>(selection, anchor, kind.name(), || {
            selection.replacement(anchor, kind)
        })
    }

    /// Attach a typed operator after a binding-dependent decision. The
    /// extension must preserve all live ports and existing ownership.
    pub fn extend_fixed<K: nxrt_ir::operator::BodyKind>(
        &mut self,
        selection: &Selection<'_>,
        anchor: NodeId,
        node: nxrt_ir::Node,
        encoded: impl Fn(&nxrt_ir::Node, &nxrt_ir::Node, usize) -> bool,
    ) -> nxrt_ir::Result<NodeId> {
        self.extend_region::<K>(selection, anchor, "fixed operator", || {
            let region = selection.region(anchor);
            if !selection.signature::<K>(anchor, &region, &node, &encoded) {
                return Err(nxrt_ir::IrError::GraphExtraction {
                    reason: format!("invalid extension ports at {anchor:?}"),
                });
            }
            Ok(nxrt_ir::graph_rewrite::ClosedReplacement {
                source_nodes: region.body,
                replacement: node,
            })
        })
    }
    fn extend_region<K: nxrt_ir::operator::BodyKind>(
        &mut self,
        selection: &Selection<'_>,
        anchor: NodeId,
        name: &str,
        build: impl FnOnce() -> nxrt_ir::Result<nxrt_ir::graph_rewrite::ClosedReplacement>,
    ) -> nxrt_ir::Result<NodeId> {
        let fail = |reason: &str| nxrt_ir::IrError::GraphExtraction {
            reason: format!(
                "cannot extend {name} at {anchor:?}: {reason}. Use the originating selection or rebuild the batch",
            ),
        };
        if !std::rc::Rc::ptr_eq(&self.schedule, &selection.positions)
            || !selection.regions.contains_key(&anchor)
            || selection.owner.contains_key(&anchor)
        {
            return Err(fail("foreign revision or unselected anchor"));
        }
        let region = build()?;
        let mut members = region.source_nodes.clone();
        if let Some((prior, old)) = self.contracted.get(&anchor) {
            if !old.iter().all(|id| members.contains(id)) {
                return Err(fail("contraction lost members"));
            }
            members.retain(|id| !old.contains(id));
            members.push(*prior);
        }
        if self.contracted.iter().any(|(other, (_, old))| {
            *other != anchor && old.iter().any(|id| region.source_nodes.contains(id))
        }) {
            return Err(fail("overlapping installed calls"));
        }
        let version = u64::try_from(K::VERSION)
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| fail("invalid opset"))?;
        if self
            .graph
            .opset_import(K::DOMAIN)
            .is_some_and(|v| v != version)
        {
            return Err(fail("conflicting opset"));
        }
        let graph = self.graph.to_mut();
        graph.ensure_opset_import(K::DOMAIN, version);
        let outputs = graph.outputs().iter().copied().collect();
        let id = graph.replace_node_groups(vec![(members, region.replacement)], &outputs)[0];
        self.extended = true;
        self.contracted.insert(anchor, (id, region.source_nodes));
        Ok(id)
    }
}

/// Reservations for a single immutable graph in caller-supplied topological order.
pub struct Selection<'a> {
    graph: &'a Graph,
    positions: std::rc::Rc<HashMap<NodeId, usize>>,
    exposed: HashSet<ValueId>,
    captures: HashMap<ValueId, Vec<NodeId>>,
    // Track complete contractions so a compound upgrade can recheck all
    // dependencies at its new position, including earlier publications.
    regions: HashMap<NodeId, Candidate>,
    owner: HashMap<NodeId, NodeId>,
}

impl<'a> Selection<'a> {
    pub fn new(graph: &'a Graph, order: &[NodeId]) -> Self {
        // Lexical captures do not appear in the ordinary input-slot use
        // index. A published result must still precede every enclosing reader.
        let mut captures = HashMap::<_, Vec<_>>::new();
        for (reader, values) in graph.captured_inputs_by_node() {
            for value in values {
                captures.entry(value).or_default().push(reader);
            }
        }
        Self {
            graph,
            positions: std::rc::Rc::new(
                order
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(i, n)| (n, i))
                    .collect(),
            ),
            exposed: boundary(graph, captures.keys().copied()),
            captures,
            regions: HashMap::new(),
            owner: HashMap::new(),
        }
    }

    // A single immutable index serves both ownership checks and independent
    // matchers while mutable reservations are in progress.
    pub fn schedule(&self) -> std::rc::Rc<HashMap<NodeId, usize>> {
        self.positions.clone()
    }

    /// Graph outputs and lexical captures remain observable even without
    /// ordinary dataflow users on this graph revision.
    pub fn exposed(&self, value: ValueId) -> bool {
        self.exposed.contains(&value)
    }

    /// Freeze the actual ownership decision. Include singleton anchors for
    /// implementations that only change representation. Source order gives
    /// stable ports even for compound matches assembled from hash tables.
    pub fn region(&self, anchor: NodeId) -> Region {
        let region = self.regions.get(&anchor);
        let mut body = vec![anchor];
        if let Some(r) = region {
            body.extend(&r.consumed);
            body.sort_unstable_by_key(|id| self.positions[id]);
            body.dedup();
        }
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for &id in &body {
            let node = self.graph.node(id);
            let mut add_input = |value| {
                if !self
                    .graph
                    .value(value)
                    .producer()
                    .is_some_and(|p| body.contains(&p))
                    && !inputs.contains(&value)
                {
                    inputs.push(value);
                }
            };
            for v in node.input_values() {
                let mut next = (id, v);
                let mut pending = Vec::new();
                loop {
                    let (reader, v) = next;
                    if let Some(p) = self.graph.value(v).producer()
                        && region.is_some_and(|r| r.bypassed.contains(&(reader, p)))
                    {
                        pending.extend(self.graph.node(p).input_values().map(|x| (p, x)));
                    } else {
                        add_input(v);
                    }
                    let Some(item) = pending.pop() else {
                        break;
                    };
                    next = item;
                }
            }
            for v in node.output_values() {
                if (id == anchor || region.is_some_and(|r| r.published.contains(&v)))
                    && (self.exposed(v)
                        || self
                            .graph
                            .consumers(v)
                            .iter()
                            .any(|reader| !body.contains(reader)))
                {
                    outputs.push(v);
                }
            }
        }
        Region {
            body,
            inputs,
            outputs,
        }
    }

    /// Generate and commit a batch against this exact borrowed revision.
    /// No detached edits or target graph are accepted. Check overlap before
    /// invoking the arena primitive, whose preconditions otherwise panic.
    /// Failed validation drops the scratch graph and leaves the source intact.
    pub fn rewrite_calls<K: nxrt_ir::operator::BodyKind>(
        &self,
        calls: impl IntoIterator<Item = (NodeId, K)>,
    ) -> nxrt_ir::Result<RewrittenCalls<'a>> {
        self.rewrite_mixed(calls, |_| std::iter::empty())
    }

    /// Construct fixed signatures on this source revision alongside body
    /// calls. Check both sets together so neither can consume the other's
    /// nodes. Fixed schemas may reorder or repeat inputs, but must preserve
    /// the selected boundary and declare the same private domain and opset.
    /// Output slots follow the fixed schema, independent of producer order.
    /// Each visible ValueId must still have exactly one defining slot.
    pub fn rewrite_mixed<
        K: nxrt_ir::operator::BodyKind,
        I: IntoIterator<Item = (NodeId, nxrt_ir::Node)>,
    >(
        &self,
        calls: impl IntoIterator<Item = (NodeId, K)>,
        fixed: impl FnOnce(&Graph) -> I,
    ) -> nxrt_ir::Result<RewrittenCalls<'a>> {
        self.rewrite_specialized(calls, fixed, |_, _, _| false)
    }

    /// Like `rewrite_mixed`, with an explicit proof for each parameter
    /// encoded by a fixed schema (for example, static view dimensions).
    /// The provider must attest every use inside the selected region.
    /// Dynamic ports and overridable defaults can never be omitted.
    pub fn rewrite_specialized<
        K: nxrt_ir::operator::BodyKind,
        I: IntoIterator<Item = (NodeId, nxrt_ir::Node)>,
    >(
        &self,
        calls: impl IntoIterator<Item = (NodeId, K)>,
        fixed: impl FnOnce(&Graph) -> I,
        encoded: impl Fn(&nxrt_ir::Node, &nxrt_ir::Node, usize) -> bool,
    ) -> nxrt_ir::Result<RewrittenCalls<'a>> {
        self.rewrite_linked(calls, fixed, encoded, |_, _, _| false)
    }

    /// Rewrite cooperating winners that jointly internalize a private edge.
    /// Both signatures must omit the edge. The caller owns the arithmetic
    /// equivalence proof. Selection checks the original producer, unique
    /// reader, exposure and membership of both replacements in this batch.
    pub fn rewrite_linked<
        K: nxrt_ir::operator::BodyKind,
        I: IntoIterator<Item = (NodeId, nxrt_ir::Node)>,
    >(
        &self,
        calls: impl IntoIterator<Item = (NodeId, K)>,
        fixed: impl FnOnce(&Graph) -> I,
        encoded: impl Fn(&nxrt_ir::Node, &nxrt_ir::Node, usize) -> bool,
        internal: impl Fn(&nxrt_ir::Node, &nxrt_ir::Node, ValueId) -> bool,
    ) -> nxrt_ir::Result<RewrittenCalls<'a>> {
        use nxrt_ir::IrError;
        let mut claimed = HashSet::new();
        let mut groups = Vec::new();
        let mut sources = Vec::new();
        let fail = |anchor, why: &str| IrError::GraphExtraction {
            reason: format!(
                "cannot rewrite {anchor:?} in {}: {why}. Recheck the selected boundary and opset",
                K::DOMAIN
            ),
        };
        let check = |anchor| {
            if self.graph.try_node(anchor).is_none()
                || !self.positions.contains_key(&anchor)
                || self.owner.contains_key(&anchor)
            {
                return Err(fail(anchor, "missing or consumed anchor"));
            }
            Ok(())
        };
        let bodies = calls.into_iter().map(|(anchor, kind)| {
            check(anchor)?;
            Ok((anchor, self.replacement(anchor, kind)?))
        });
        let edits = fixed(self.graph)
            .into_iter()
            .map(|(id, n)| {
                check(id)?;
                Ok((id, n, self.region(id)))
            })
            .collect::<nxrt_ir::Result<Vec<_>>>()?;
        let mut hidden = HashSet::new();
        let lookup: HashMap<_, _> = edits.iter().map(|(id, n, _)| (*id, n)).collect();
        for (id, consumer, region) in &edits {
            for &v in &region.inputs {
                if consumer.input_values().any(|input| input == v) || !self.private_edge(v) {
                    continue;
                }
                let Some(p) = self.graph.value(v).producer() else {
                    continue;
                };
                let producer_id = self.owner.get(&p).copied().unwrap_or(p);
                let Some(&producer) = lookup.get(&producer_id) else {
                    continue;
                };
                let user = self.graph.uses(v)[0].0;
                if self.owner.get(&user).copied().unwrap_or(user) == *id
                    && producer_id != *id
                    && !producer.output_values().any(|out| out == v)
                    && internal(producer, consumer, v)
                {
                    hidden.insert((producer_id, v));
                    hidden.insert((*id, v));
                }
            }
        }
        let signatures = edits.into_iter().map(|(anchor, node, mut boundary)| {
            boundary.inputs.retain(|&v| !hidden.contains(&(anchor, v)));
            boundary.outputs.retain(|&v| !hidden.contains(&(anchor, v)));
            if !self.signature::<K>(anchor, &boundary, &node, &encoded) {
                return Err(fail(anchor, "fixed signature changed the interface"));
            }
            Ok((
                anchor,
                nxrt_ir::graph_rewrite::ClosedReplacement {
                    source_nodes: boundary.body,
                    replacement: node,
                },
            ))
        });
        for edit in bodies.chain(signatures) {
            let (anchor, region) = edit?;
            for &id in &region.source_nodes {
                if !claimed.insert(id) {
                    return Err(fail(anchor, "overlapping calls"));
                }
            }
            sources.push((anchor, region.source_nodes.clone()));
            groups.push((region.source_nodes, region.replacement));
        }
        let mut graph = std::borrow::Cow::Borrowed(self.graph);
        let mut contracted = HashMap::new();
        if !groups.is_empty() {
            let version = u64::try_from(K::VERSION)
                .ok()
                .filter(|v| *v > 0)
                .ok_or_else(|| IrError::GraphExtraction {
                    reason: format!(
                        "{} calls need a positive opset, got {}",
                        K::DOMAIN,
                        K::VERSION
                    ),
                })?;
            let next = graph.to_mut();
            if *next.ensure_opset_import(K::DOMAIN, version) != version {
                return Err(IrError::GraphExtraction {
                    reason: format!(
                        "convert the existing {} import to opset {version} before rewriting",
                        K::DOMAIN
                    ),
                });
            }
            let outputs = next.outputs().iter().copied().collect();
            let inserted = next.replace_node_groups(groups, &outputs);
            next.validate().map_err(IrError::GraphInvalid)?;
            for ((anchor, source), call) in sources.into_iter().zip(inserted) {
                contracted.insert(anchor, (call, source));
            }
        }
        Ok(RewrittenCalls {
            schedule: self.schedule(),
            extended: false,
            graph,
            contracted,
        })
    }

    fn signature<K: nxrt_ir::operator::BodyKind>(
        &self,
        anchor: NodeId,
        boundary: &Region,
        node: &nxrt_ir::Node,
        encoded: &impl Fn(&nxrt_ir::Node, &nxrt_ir::Node, usize) -> bool,
    ) -> bool {
        let retained_or_encoded = |&v: &ValueId| {
            if node.input_values().any(|slot| slot == v) {
                return true;
            }
            let immutable = self.graph.is_constant_initializer(v)
                || (!self.graph.inputs().contains(&v)
                    && self.graph.value(v).producer().is_some_and(|p| {
                        let c = self.graph.node(p);
                        c.is_default_domain()
                            && c.op_type == "Constant"
                            && c.overload.is_empty()
                            && !c.has_runtime_artifact()
                            && c.inputs().is_empty()
                            && c.outputs() == [Some(v)]
                            && c.attributes.len() == 1
                    }));
            if !immutable {
                return false;
            }
            let mut found = false;
            for &(user, slot) in &self.graph.uses(v) {
                // A shared view stays in the parent, but its inputs also
                // cross the replacement boundary on each bypassed edge.
                if boundary.body.contains(&user)
                    || self
                        .regions
                        .get(&anchor)
                        .is_some_and(|r| r.bypassed.iter().any(|&(_, p)| p == user))
                {
                    if !encoded(node, self.graph.node(user), slot as usize) {
                        return false;
                    }
                    found = true;
                }
            }
            found
        };
        !(node.domain() != K::DOMAIN
            || node.version != Some(K::VERSION)
            || node.has_runtime_artifact()
            || !node.overload.is_empty()
            || node.input_values().any(|v| !boundary.inputs.contains(&v))
            || !boundary.inputs.iter().all(retained_or_encoded)
            || node.output_values().count() != boundary.outputs.len()
            || boundary
                .outputs
                .iter()
                .any(|v| !node.output_values().any(|slot| slot == *v)))
    }
    /// Capture the computation, including reconstructed dependencies, in
    /// an independent arena. Only consumed nodes leave the parent graph.
    fn replacement<K: nxrt_ir::operator::BodyKind>(
        &self,
        anchor: NodeId,
        kind: K,
    ) -> nxrt_ir::Result<nxrt_ir::graph_rewrite::ClosedReplacement> {
        let region = self.region(anchor);
        let mut definition = region.body.clone();
        if let Some(r) = self.regions.get(&anchor) {
            for &(_, producer) in &r.bypassed {
                if !definition.contains(&producer) {
                    definition.push(producer);
                }
            }
        }
        let body = self
            .graph
            .function_body(&definition, &region.inputs, &region.outputs)?;
        Ok(nxrt_ir::graph_rewrite::ClosedReplacement {
            source_nodes: region.body,
            replacement: nxrt_ir::operator::body_node(kind, region.inputs, region.outputs, body),
        })
    }

    // A redirected value must be private to its one ordinary consumer.
    // Graph outputs and lexical readers can observe the pre-redirect value.
    pub fn private_edge(&self, value: ValueId) -> bool {
        let uses = self.graph.uses(value);
        uses.first()
            .is_some_and(|&reader| private_input(&uses, reader, || self.exposed.contains(&value)))
    }

    // Reject a contraction if it hides a live value or crosses a producer
    // or reader in the chosen schedule. Shared external inputs are harmless.
    fn legal(&self, region: &Candidate, skipped: &HashSet<NodeId>, upgrading: bool) -> bool {
        let g = self.graph;
        let anchor = region.anchor;
        let Some(&at) = self.positions.get(&anchor) else {
            return false;
        };
        let inside = |n| n == anchor || region.consumed.contains(&n);
        if region.published.iter().any(|&v| {
            !g.try_value(v)
                .and_then(|value| value.producer())
                .is_some_and(inside)
        }) {
            return false;
        }
        for id in std::iter::once(anchor).chain(region.consumed.iter().copied()) {
            if (skipped.contains(&id)
                && !(upgrading && self.owner.get(&id).is_some_and(|&parent| inside(parent))))
                || (!upgrading && (self.regions.contains_key(&id) || self.owner.contains_key(&id)))
                || !self.positions.contains_key(&id)
            {
                return false;
            }
            let node = g.node(id);
            if node
                .input_values()
                .filter_map(|v| g.value(v).producer())
                .any(|p| {
                    !inside(p)
                        && !region.bypassed.contains(&(id, p))
                        && self
                            .positions
                            .get(self.owner.get(&p).unwrap_or(&p))
                            .is_none_or(|&pos| pos >= at)
                })
            {
                return false;
            }
            for value in node.output_values() {
                let exported = id == anchor || region.published.contains(&value);
                if (!exported && self.exposed.contains(&value))
                    || g.consumers(value)
                        .into_iter()
                        .chain(self.captures.get(&value).into_iter().flatten().copied())
                        .any(|reader| {
                            !inside(reader)
                                && (!exported
                                    || self
                                        .positions
                                        .get(self.owner.get(&reader).unwrap_or(&reader))
                                        .is_none_or(|&pos| pos <= at))
                        })
                {
                    return false;
                }
            }
        }
        true
    }

    /// A split is bypassed by two distinct readers. Neither reader is
    /// moved, so the source must precede both in the contracted schedule.
    pub fn redirect(
        &mut self,
        split: NodeId,
        readers: [NodeId; 2],
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnOnce() -> bool,
    ) -> bool {
        let available = |id| {
            self.positions
                .get(self.owner.get(&id).unwrap_or(&id))
                .copied()
        };
        let Some(at) = available(split) else {
            return false;
        };
        if self.regions.contains_key(&split)
            || skipped.contains(&split)
            || readers
                .into_iter()
                .any(|r| available(r).is_none_or(|pos| pos <= at))
            || self.graph.node(split).output_values().any(|v| {
                self.exposed.contains(&v)
                    || self
                        .graph
                        .consumers(v)
                        .into_iter()
                        .any(|r| !readers.contains(self.owner.get(&r).unwrap_or(&r)))
            })
            || !enabled()
        {
            return false;
        }
        for v in self.graph.node(split).output_values() {
            for reader in self.graph.consumers(v) {
                let root = self.owner.get(&reader).copied().unwrap_or(reader);
                self.regions
                    .entry(root)
                    .or_insert_with(|| Candidate::new(root, []))
                    .bypassed
                    .push((reader, split));
            }
        }
        skipped.insert(split)
    }

    /// Remove shared scaffolding only after its last live consumer is gone.
    pub fn prune(&self, id: NodeId, skipped: &mut HashSet<NodeId>) {
        if !self.regions.contains_key(&id)
            && self.graph.node(id).output_values().all(|v| {
                !self.exposed.contains(&v)
                    && self
                        .graph
                        .consumers(v)
                        .into_iter()
                        .all(|c| skipped.contains(&c))
            })
        {
            skipped.insert(id);
        }
    }

    /// Policy and legality are both decided before changing ownership.
    pub fn commit(
        &mut self,
        region: Candidate,
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnOnce() -> bool,
    ) -> bool {
        self.reserve(region, skipped, false, enabled)
    }

    /// Reserve cooperating, disjoint dispatches or leave all of them available.
    /// Each check sees the effective dispatch locations of earlier members.
    /// This accepts fresh candidates only, so rollback needs just their anchors
    /// and never has to reconstruct a previous plan or clone the graph index.
    pub fn commit_group(
        &mut self,
        regions: impl IntoIterator<Item = Candidate>,
        skipped: &mut HashSet<NodeId>,
    ) -> bool {
        let mut regions = regions.into_iter();
        if regions.size_hint().1 == Some(1) {
            return regions
                .next()
                .is_some_and(|r| self.commit(r, skipped, || true));
        }
        let mut added = Vec::new();
        for region in regions {
            let anchor = region.anchor;
            if !self.commit(region, skipped, || true) {
                for id in added {
                    let previous = self.regions.remove(&id).expect("fresh group dispatch");
                    for source in previous.consumed {
                        self.owner.remove(&source);
                        skipped.remove(&source);
                    }
                }
                return false;
            }
            added.push(anchor);
        }
        !added.is_empty()
    }

    /// Only an explicit compound match may absorb a previous anchor.
    /// Preserve all its skipped producers in the new dependency proof.
    pub fn upgrade(
        &mut self,
        mut region: Candidate,
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnOnce() -> bool,
    ) -> bool {
        let mut extra = Vec::new();
        for id in std::iter::once(region.anchor).chain(region.consumed.iter().copied()) {
            if let Some(previous) = self.regions.get(&id) {
                extra.extend_from_slice(&previous.consumed);
                region.published.extend_from_slice(&previous.published);
                region.bypassed.extend_from_slice(&previous.bypassed);
            }
        }
        region.consumed.extend(extra);
        region.consumed.sort_unstable();
        region.consumed.dedup();
        self.reserve(region, skipped, true, enabled)
    }

    fn reserve(
        &mut self,
        region: Candidate,
        skipped: &mut HashSet<NodeId>,
        upgrading: bool,
        enabled: impl FnOnce() -> bool,
    ) -> bool {
        if !self.legal(&region, skipped, upgrading) || !enabled() {
            return false;
        }
        for &id in &region.consumed {
            self.regions.remove(&id);
            self.owner.insert(id, region.anchor);
            skipped.insert(id);
        }
        self.regions.insert(region.anchor, region);
        true
    }
}

/// Two proposals can compete for one of the same smaller plans. Consume
/// neither until both are available and the compound lowering is enabled.
pub fn combine<A, B>(
    left: &mut HashMap<NodeId, A>,
    a: NodeId,
    right: &mut HashMap<NodeId, B>,
    b: NodeId,
    enabled: impl FnOnce() -> bool,
) -> Option<(A, B)> {
    if !left.contains_key(&a) || !right.contains_key(&b) || !enabled() {
        return None;
    }
    Some((
        left.remove(&a).expect("checked left participant"),
        right.remove(&b).expect("checked right participant"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, static_shape};
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Family;
    impl nxrt_ir::operator::BodyKind for Family {
        const DOMAIN: &'static str = "test.provider";
        const VERSION: i64 = 1;
        fn name(self) -> &'static str {
            "Pair"
        }
        fn parse(name: &str) -> Option<Self> {
            (name == "Pair").then_some(Self)
        }
    }
    #[test]
    fn fixed_ports_preserve_value_identity_in_schema_order() {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, a, b] = [2, 1, 1].map(|len| g.create_value(DataType::Float32, static_shape([len])));
        g.add_input(x);
        let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![a, b]);
        split
            .attributes
            .insert("num_outputs".into(), nxrt_ir::Attribute::Int(2));
        let id = g.insert_node(split);
        g.add_output(a);
        g.add_output(b);
        let sel = Selection::new(&g, &[id]);
        let rewrite = |outputs| {
            sel.rewrite_mixed::<Family, _>([], |_| {
                let mut n = Node::new(NodeId(0), "Pair", vec![Some(x)], outputs);
                n.set_domain("test.provider");
                n.version = Some(1);
                [(id, n)]
            })
        };
        for invalid in [vec![b, b], vec![a], vec![a, x], vec![b, a, b]] {
            assert!(rewrite(invalid).is_err());
        }
        let omit = |_: &Graph| {
            let mut n = Node::new(NodeId(0), "Pair", vec![], vec![a, b]);
            n.set_domain("test.provider");
            n.version = Some(1);
            [(id, n)]
        };
        assert!(
            sel.rewrite_specialized::<Family, _>([], omit, |_, _, _| true)
                .is_err()
        );
        let next = rewrite(vec![b, a]).unwrap();
        assert_eq!(next.graph().outputs(), &[a, b]);
        assert_eq!(
            next.graph().nodes().values().next().unwrap().outputs(),
            &[Some(b), Some(a)]
        );
        let mut defaults = g.clone();
        defaults.set_initializer(
            x,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into(),
            ),
        );
        let specialize = |graph: &Graph, allowed: bool| {
            let sel = Selection::new(graph, &[id]);
            assert!(sel.rewrite_mixed::<Family, _>([], omit).is_err());
            sel.rewrite_specialized::<Family, _>([], omit, |_, n, slot| {
                allowed && n.id() == id && slot == 0
            })
            .is_ok()
        };
        assert!(!specialize(&defaults, true));
        defaults.set_inputs(vec![]);
        assert!(!specialize(&defaults, false));
        assert!(specialize(&defaults, true));
    }

    #[test]
    fn cooperating_replacements_may_only_internalize_a_private_edge() {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, a, b, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1])));
        g.add_input(x);
        let producer = g.insert_node(Node::new(NodeId(0), "Split", vec![Some(x)], vec![a, b]));
        let reader = g.insert_node(Node::new(NodeId(1), "Add", vec![Some(a), Some(b)], vec![y]));
        g.add_output(y);
        let run = |g: &Graph, allow: bool, keep: bool| {
            let sel = Selection::new(g, &[producer, reader]);
            let call = |inputs, outputs| {
                let mut n =
                    Node::new(NodeId(0), "Pair", inputs, outputs).with_domain("test.provider");
                n.version = Some(1);
                n
            };
            sel.rewrite_linked::<Family, _>(
                [],
                |_| {
                    [
                        (producer, call(vec![Some(x)], vec![a])),
                        (
                            reader,
                            call(
                                if keep {
                                    vec![Some(a), Some(b)]
                                } else {
                                    vec![Some(a)]
                                },
                                vec![y],
                            ),
                        ),
                    ]
                },
                |_, _, _| false,
                |_, _, v| allow && v == b,
            )
            .is_ok()
        };
        assert!(run(&g, true, false));
        assert!(!run(&g, false, false));
        assert!(!run(&g, true, true));
        g.add_output(b);
        assert!(!run(&g, true, false));
    }

    #[test]
    fn repeated_slots_have_one_reader_but_no_exclusive_edge() {
        let mut g = Graph::new();
        let [x, y] = std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1])));
        g.add_input(x);
        let add = g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        assert_eq!(private_reader(&g, x), Some(add));
        assert!(private_use(&g, x).is_none());
        g.add_output(x);
        assert!(private_reader(&g, x).is_none());
    }

    #[test]
    fn deferred_chain_preserves_slot_order_visibility_and_partition() {
        let mut chain = ChainSelection::new(4, 1);
        assert!(!chain.extend(4, 0, &[(4, 1)], || false));
        assert!(!chain.extend(2, 0, &[(4, 0)], || false));
        assert!(!chain.extend(2, 0, &[(4, 1), (4, 0)], || false));
        assert!(!chain.extend(2, 0, &[(4, 1)], || true));
        assert!(chain.extend(2, 0, &[(4, 1)], || false));
        assert!(!chain.extend(3, 0, &[(2, 0)], || false));
        assert!(chain.extend(0, 0, &[(2, 0)], || false));
        assert_eq!(chain.producers(), &[2, 0]);
        assert!(!chain.in_one_region(&[Some(1); 4]));
        assert!(!chain.in_one_region(&[None; 5]));
        assert!(!chain.in_one_region(&[None, None, Some(1), None, Some(1)]));
        assert!(chain.in_one_region(&[Some(1), None, Some(1), None, Some(1)]));
    }

    #[test]
    fn competing_upgrades_do_not_drop_the_losing_fallback() {
        let [a, b, c] = [NodeId(0), NodeId(1), NodeId(2)];
        let mut left = HashMap::from([(a, 10), (b, 20)]);
        let mut right = HashMap::from([(c, 30)]);
        assert_eq!(combine(&mut left, a, &mut right, c, || false), None);
        assert_eq!(
            combine(&mut left, b, &mut right, c, || true),
            Some((20, 30))
        );
        assert_eq!(
            combine(&mut left, a, &mut right, c, || panic!(
                "unavailable proposal"
            )),
            None
        );
        assert_eq!(left[&a], 10);
    }

    #[test]
    fn cooperating_dispatches_rollback_only_the_current_group() {
        let mut graph = Graph::new();
        let [x, a, b, c, d, e, f] =
            std::array::from_fn(|_| graph.create_value(DataType::Float32, static_shape([1])));
        graph.add_input(x);
        let order = [(x, a), (a, b), (b, c), (c, d), (d, e), (e, f)].map(|(i, o)| {
            graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(i)], vec![o]))
        });
        graph.add_output(f);
        let [n0, n1, n2, n3, n4, n5] = order;
        let mut plan = Selection::new(&graph, &order);
        let mut skipped = HashSet::new();
        assert!(plan.commit(Candidate::new(n1, [n0]), &mut skipped, || true));
        let pair = || Candidate::new(n3, [n2]);
        for conflict in [n1, n2, n3] {
            assert!(!plan.commit_group([pair(), Candidate::new(n5, [conflict, n4])], &mut skipped));
            assert_eq!(skipped, HashSet::from([n0]));
            assert_eq!(plan.owner, HashMap::from([(n0, n1)]));
            assert_eq!(plan.regions.len(), 1);
        }
        assert!(plan.commit_group([pair(), Candidate::new(n5, [n4])], &mut skipped));
        assert_eq!(skipped, HashSet::from([n0, n2, n4]));
        assert_eq!(plan.regions.len(), 3);
    }

    #[test]
    fn rejection_keeps_smaller_fallback_and_shared_readers_live() {
        let mut g = Graph::new();
        let [x, a, b, c, d] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1])));
        g.add_input(x);
        let [first, reader, last, other] = [(x, a), (a, b), (a, c), (x, d)]
            .map(|(i, o)| g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(i)], vec![o])));
        for v in [a, b, c, d] {
            g.add_output(v);
        }
        let mut plan = Selection::new(&g, &[first, reader, last, other]);
        let mut skipped = HashSet::new();
        // a is public. Even publishing it at last is too late for reader.
        assert!(!plan.commit(Candidate::new(last, [first]), &mut skipped, || true));
        assert!(!plan.commit(
            Candidate::new(last, [first]).publish([a]),
            &mut skipped,
            || true
        ));
        let smaller = || Candidate::new(reader, [first, reader]).publish([a]);
        assert!(!plan.commit(smaller(), &mut skipped, || false));
        assert!(skipped.is_empty());
        assert!(plan.commit(smaller(), &mut skipped, || true));
        assert!(!plan.commit(smaller(), &mut skipped, || true));
        assert!(plan.commit(Candidate::new(other, []), &mut skipped, || true));
        assert_eq!(skipped, HashSet::from([first]));
        // The old anchor is also public. An upgrade must explicitly publish
        // it and inherit the first contraction's earlier publication.
        assert!(!plan.upgrade(Candidate::new(last, [reader]), &mut skipped, || true));
        let compound = || Candidate::new(last, [reader]).publish([b]);
        assert!(!plan.upgrade(compound(), &mut skipped, || false));
        assert_eq!(skipped, HashSet::from([first]));
        assert!(plan.upgrade(compound(), &mut skipped, || true));
        assert_eq!(skipped, HashSet::from([first, reader]));
        assert_eq!(plan.owner[&first], last);
        let region = plan.region(last);
        assert_eq!(region.body, [first, reader, last]);
        assert_eq!(region.inputs, [x]);
        assert_eq!(region.outputs, [a, b, c]);
    }
}
