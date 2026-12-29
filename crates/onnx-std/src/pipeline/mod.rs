//! Provider-owned preparation of a private ONNX graph.
//!
//! A pipeline borrows its source and consumes itself at each fallible step.
//! This keeps partial rewrites out of the next provider's capability query.
//! Use [`PreparedGraph::claim`] to translate a complete region back to the
//! source scope before returning IDs to a partitioner.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::{
    canonical::Canonicalization,
    version::{ConvertError, OpsetDomain, VersionConverter},
};
use nxrt_ir::{
    Attribute, Graph, NodeId, ValueId,
    graph_rewrite::{ClosedReplacement, OptimizationPass, OptimizerError, PassContext},
};

mod boundary;
use boundary::{boundary, check_values};

/// Failure while preparing a candidate. The caller can still use the source.
#[derive(Debug, thiserror::Error)]
pub enum PreparationError {
    #[error(transparent)]
    Conversion(#[from] ConvertError),
    #[error(transparent)]
    Rewrite(#[from] OptimizerError),
    #[error("graph preparation failed: {0}. Retain the source graph or choose another pipeline")]
    Incompatible(String),
}
use PreparationError::Incompatible;
type Result<T> = std::result::Result<T, PreparationError>;

/// Normalize a provider's private standard ONNX graph, including nested
/// control flow, local overrides and the functions its nodes call. This is
/// independent of optional optimization. Never publish a partially converted
/// candidate.
pub fn require_current_opset(graph: &mut Graph) -> std::result::Result<(), ConvertError> {
    if let Some(converted) = current_opset(graph)? {
        *graph = converted.graph;
    }
    Ok(())
}

/// A provider's private copy of a source scope at the current standard opset.
pub struct CurrentOpset {
    pub graph: Graph,
    /// The source node of each node the conversion added to the top-level
    /// scope. Every other top-level node keeps its source ID.
    pub origins: BTreeMap<NodeId, NodeId>,
}

/// Convert a private copy of `source` as [`require_current_opset`] does.
/// Also upgrade supported, explicitly versioned inference IR on this copy.
/// `None` means no executable scope needs conversion.
pub fn current_opset(source: &Graph) -> std::result::Result<Option<CurrentOpset>, ConvertError> {
    current_domain(source, OpsetDomain::Standard)
}

/// Prepare one domain for a private region, including the origin of each
/// adapter node. Providers choose which domains their compiler requires.
pub fn current_domain(
    source: &Graph,
    domain: OpsetDomain,
) -> std::result::Result<Option<CurrentOpset>, ConvertError> {
    if !has_opset_domain_nodes(source, domain) {
        return Ok(None);
    }
    static CONVERTER: std::sync::LazyLock<VersionConverter> = std::sync::LazyLock::new(|| {
        let mut converter = VersionConverter::for_runtime();
        converter.inline_adapter_literals = true;
        converter
    });
    // Declarations that no executable node reaches, such as the catalog the
    // loader keeps after inlining, are retained as authored for export.
    let parked = unreachable_functions(source);
    let stripped;
    let input = if parked.is_empty() {
        source
    } else {
        let mut graph = source.clone();
        for key in &parked {
            graph.model_functions.remove(key);
        }
        stripped = graph;
        &stripped
    };
    let (candidate, report) =
        CONVERTER.convert_domain_graph_candidate(input, domain, domain.latest())?;
    if !report.is_success() {
        return Err(ConvertError::Rejected {
            diagnostics: report.diagnostics(),
        });
    }
    // Run adapters with the source semantics first. They may have introduced
    // initializer inputs required by IR 3. Normalize those too, before
    // restoring unreachable declarations retained for export.
    let target = nxrt_loader::DEFAULT_IR_VERSION;
    let mut graph = match (candidate, input.ir_version) {
        (candidate, Some(version)) if (3..target).contains(&version) => {
            let mut graph = candidate.unwrap_or_else(|| input.clone());
            upgrade_scope(&mut graph, version, target).map_err(|error| ConvertError::Rejected {
                diagnostics: error.to_string(),
            })?;
            graph
        }
        (Some(graph), _) => graph,
        (None, _) => return Ok(None),
    };
    let origins = report
        .changed_nodes
        .iter()
        .filter(|change| {
            change.node_id != change.source_node
                && change
                    .resolve_scope(&graph)
                    .is_some_and(|scope| std::ptr::eq(scope, &graph))
        })
        .map(|change| (change.node_id, change.source_node))
        .collect();
    for key in parked {
        let function = source.model_functions[&key].clone();
        graph.model_functions.insert(key, function);
    }
    Ok(Some(CurrentOpset { graph, origins }))
}

/// The model functions that no node of the executable graph, including its
/// nested bodies and reachable functions, calls.
fn unreachable_functions(graph: &Graph) -> Vec<nxrt_ir::ModelFunctionKey> {
    fn visit(
        scope: &Graph,
        catalog: &std::collections::HashMap<nxrt_ir::ModelFunctionKey, nxrt_ir::ModelFunction>,
        reached: &mut BTreeSet<nxrt_ir::ModelFunctionKey>,
        pending: &mut Vec<nxrt_ir::ModelFunctionKey>,
    ) {
        for node in scope.nodes().values() {
            let key = nxrt_ir::ModelFunctionKey::from_node(node);
            if catalog.contains_key(&key) && reached.insert(key.clone()) {
                pending.push(key);
            }
            for attribute in node.attributes.values() {
                match attribute {
                    Attribute::Graph(body) => visit(body, catalog, reached, pending),
                    Attribute::Graphs(bodies) => {
                        for body in bodies {
                            visit(body, catalog, reached, pending);
                        }
                    }
                    _ => {}
                }
            }
        }
        for body in scope.subgraphs().values() {
            visit(body, catalog, reached, pending);
        }
    }

    if graph.model_functions.is_empty() {
        return Vec::new();
    }
    let mut reached = BTreeSet::new();
    let mut pending = Vec::new();
    visit(graph, &graph.model_functions, &mut reached, &mut pending);
    while let Some(key) = pending.pop() {
        if let Some(function) = graph.model_functions.get(&key) {
            visit(
                &function.body,
                &graph.model_functions,
                &mut reached,
                &mut pending,
            );
        }
    }
    graph
        .model_functions
        .keys()
        .filter(|key| !reached.contains(*key))
        .cloned()
        .collect()
}

/// The full source region and its stable SSA boundary in this scope.
/// Immutable initializer data is internal to the compiler.
#[derive(Debug, PartialEq, Eq)]
pub struct SourceClaim {
    pub nodes: BTreeSet<NodeId>,
    pub inputs: BTreeSet<ValueId>,
    pub outputs: BTreeSet<ValueId>,
}

/// Preparation is scoped to one source graph. Origins are recorded explicitly
/// because arena slots can be reused after removing nodes.
pub struct GraphPipeline<'a> {
    source: &'a Graph,
    graph: Cow<'a, Graph>,
    // Only non-identity mappings are stored. An opaque pass makes the whole
    // scope indivisible rather than guessing origins from reused IDs.
    origins: BTreeMap<NodeId, BTreeSet<NodeId>>,
    whole: bool,
}

impl<'a> GraphPipeline<'a> {
    /// Start with a structurally validated source in the owning graph scope.
    pub fn new(source: &'a Graph) -> Self {
        Self {
            source,
            graph: Cow::Borrowed(source),
            origins: BTreeMap::new(),
            whole: false,
        }
    }

    /// Inspect the current topology before choosing the next step.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Adopt a version candidate only if every change can be represented.
    pub fn convert(
        mut self,
        converter: &VersionConverter,
        domain: OpsetDomain,
        target: u32,
    ) -> Result<Self> {
        let (candidate, report) =
            converter.convert_domain_graph_candidate(&self.graph, domain, target)?;
        if !report.is_success() {
            return Err(ConvertError::Rejected {
                diagnostics: report.diagnostics(),
            }
            .into());
        }
        if let Some(candidate) = candidate {
            for change in report.changed_nodes {
                if change.node_id != change.source_node
                    && change
                        .resolve_scope(&candidate)
                        .is_some_and(|g| std::ptr::eq(g, &candidate))
                {
                    let origin = self
                        .origins
                        .get(&change.source_node)
                        .cloned()
                        .unwrap_or_else(|| BTreeSet::from([change.source_node]));
                    self.origins.insert(change.node_id, origin);
                }
            }
            self.graph = Cow::Owned(candidate);
        }
        Ok(self)
    }

    /// Upgrade the in-memory inference graph. No opset is inferred for an
    /// unversioned graph. Old immutable initializer inputs stay immutable.
    pub fn upgrade_ir(mut self, target: i64) -> Result<Self> {
        let source = self
            .graph
            .ir_version
            .ok_or_else(|| Incompatible("missing source IR version".into()))?;
        let supported = nxrt_loader::DEFAULT_IR_VERSION;
        if source < 3 || target < source || target > supported {
            return Err(Incompatible(format!(
                "unsupported IR upgrade {source} to {target}, expected 3 <= source <= target <= {supported}"
            )));
        }
        if source != target {
            upgrade_scope(self.graph.to_mut(), source, target)?;
        }
        Ok(self)
    }

    pub fn canonicalize(mut self, options: Canonicalization) -> Self {
        if options != Canonicalization::default() {
            options.apply(self.graph.to_mut());
        }
        self
    }

    /// Recompute facts after a structural rewrite.
    pub fn infer_shapes(mut self) -> Result<Self> {
        let imports = self.graph.opset_imports().clone();
        nxrt_shape_inference::InferenceRegistry::native_runtime_registry()
            .infer_graph(
                self.graph.to_mut(),
                &imports,
                nxrt_shape_inference::MergePolicy::Permissive,
            )
            .map_err(|e| Incompatible(format!("shape inference: {e}")))?;
        Ok(self)
    }

    /// Run an arbitrary optimization on an already selected partition.
    /// Since a pass can fold or remove nodes without reporting replacements,
    /// claim this partition as a unit. Use fuse for finer attribution.
    pub fn pass(mut self, pass: &dyn OptimizationPass, ctx: &PassContext) -> Result<Self> {
        pass.run(self.graph.to_mut(), ctx)?;
        pass.postconditions(&self.graph)?;
        self.whole = true;
        self.origins.clear();
        Ok(self)
    }

    /// Apply an explicit many-to-one replacement. Verify its exact cut before
    /// calling the IR mutation APIs, which assume valid, disjoint source IDs.
    pub fn fuse(mut self, replacement: ClosedReplacement) -> Result<Self> {
        let ClosedReplacement {
            source_nodes,
            replacement,
        } = replacement;
        let nodes = unique(&self.graph, &source_nodes)?;
        let (inputs, outputs) = boundary(&self.graph, &nodes, false)?;
        if inputs != replacement.input_values().collect()
            || outputs != replacement.output_values().collect()
            || replacement.output_values().count() != outputs.len()
            || outputs.is_empty()
        {
            return Err(Incompatible(format!(
                "{} changes the boundary of {nodes:?}",
                replacement.op_type
            )));
        }
        let mut origins = BTreeSet::new();
        for id in nodes {
            origins.extend(
                self.origins
                    .remove(&id)
                    .unwrap_or_else(|| BTreeSet::from([id])),
            );
        }
        let outputs = self.graph.outputs().iter().copied().collect::<HashSet<_>>();
        let ids = self
            .graph
            .to_mut()
            .replace_node_groups(vec![(source_nodes, replacement)], &outputs);
        self.origins.insert(ids[0], origins);
        self.graph.validate().map_err(OptimizerError::from)?;
        Ok(self)
    }

    pub fn finish(self) -> Result<PreparedGraph<'a>> {
        self.graph.validate().map_err(OptimizerError::from)?;
        let inputs = |g: &Graph| {
            g.inputs()
                .iter()
                .copied()
                .filter(|id| !g.is_constant_initializer(*id))
                .collect::<Vec<_>>()
        };
        let ports = inputs(self.source);
        if ports != inputs(&self.graph) || self.source.outputs() != self.graph.outputs() {
            return Err(Incompatible("graph inputs or outputs changed".into()));
        }
        check_values(
            self.source,
            &self.graph,
            ports.iter().chain(self.source.outputs()),
        )?;
        Ok(PreparedGraph(self))
    }
}

fn unique(graph: &Graph, ids: &[NodeId]) -> Result<BTreeSet<NodeId>> {
    let nodes = ids.iter().copied().collect::<BTreeSet<_>>();
    if nodes.is_empty()
        || nodes.len() != ids.len()
        || nodes.iter().any(|&id| graph.try_node(id).is_none())
    {
        return Err(Incompatible(format!(
            "expected unique live nodes, got {ids:?}"
        )));
    }
    Ok(nodes)
}

/// A structurally validated candidate tied to the source used to prepare it.
pub struct PreparedGraph<'a>(GraphPipeline<'a>);

impl PreparedGraph<'_> {
    pub fn graph(&self) -> &Graph {
        self.0.graph()
    }
    pub fn into_graph(self) -> Graph {
        self.0.graph.into_owned()
    }

    /// Claim an entire selected scope, including a partition folded to
    /// constants with no remaining nodes. The formal boundary was checked
    /// by finish. Captures still come from the original source.
    pub fn claim_whole(&self) -> Result<SourceClaim> {
        let source = self.0.source;
        let nodes = source.nodes().keys().collect();
        let (mut inputs, _) = boundary(source, &nodes, true)?;
        inputs.extend(
            source
                .inputs()
                .iter()
                .copied()
                .filter(|&id| !source.is_constant_initializer(id)),
        );
        let outputs = source.outputs().iter().copied().collect();
        let prepared = self.graph();
        let (dependencies, _) = boundary(prepared, &prepared.nodes().keys().collect(), true)?;
        if !dependencies.is_subset(&inputs) {
            return Err(Incompatible(
                "rewritten scope introduced an external dependency".into(),
            ));
        }
        check_values(source, prepared, dependencies.iter())?;
        Ok(SourceClaim {
            nodes,
            inputs,
            outputs,
        })
    }

    /// Project a complete set of prepared nodes into this source scope.
    pub fn claim(&self, ids: &[NodeId]) -> Result<SourceClaim> {
        let p = &self.0;
        let region = unique(&p.graph, ids)?;
        if p.whole {
            if region.len() != p.graph.num_nodes() {
                return Err(Incompatible("partial claim after an opaque rewrite".into()));
            }
            return self.claim_whole();
        }
        let nodes = {
            let mut source = BTreeSet::new();
            for id in &region {
                if let Some(set) = p.origins.get(id) {
                    source.extend(set);
                } else {
                    source.insert(*id);
                }
            }
            for id in p.graph.nodes().keys().filter(|id| !region.contains(id)) {
                if p.origins
                    .get(&id)
                    .map_or_else(|| source.contains(&id), |s| !source.is_disjoint(s))
                {
                    return Err(Incompatible(format!(
                        "claim splits a decomposition at {id:?}"
                    )));
                }
            }
            source
        };
        let (inputs, outputs) = boundary(p.source, &nodes, true)?;
        if boundary(&p.graph, &region, true)? != (inputs.clone(), outputs.clone()) {
            return Err(Incompatible(format!(
                "prepared region {region:?} changed the source boundary"
            )));
        }
        check_values(p.source, &p.graph, inputs.iter().chain(&outputs))?;
        Ok(SourceClaim {
            nodes,
            inputs,
            outputs,
        })
    }
}

fn upgrade_scope(graph: &mut Graph, source: i64, target: i64) -> Result<()> {
    if graph.ir_version.is_some_and(|v| v != source) {
        return Err(Incompatible(format!(
            "nested IR {:?} differs from parent {source}",
            graph.ir_version
        )));
    }
    if source < 4 && target >= 4 {
        let constants = graph
            .inputs()
            .iter()
            .copied()
            .filter(|v| graph.is_initializer(*v))
            .collect::<HashSet<_>>();
        graph.retain_inputs(|v| !constants.contains(&v));
    }
    for mut n in graph.nodes_mut() {
        for attr in n.attributes_mut().values_mut() {
            match attr {
                Attribute::Graph(child) => upgrade_scope(child, source, target)?,
                Attribute::Graphs(children) => {
                    for child in children {
                        upgrade_scope(child, source, target)?;
                    }
                }
                _ => {}
            }
        }
    }
    for body in graph.subgraph_values_mut() {
        upgrade_scope(body, source, target)?;
    }
    for f in graph.model_functions.values_mut() {
        upgrade_scope(&mut f.body, source, target)?;
    }
    graph.ir_version = Some(target);
    Ok(())
}

/// Whether this scope or a nested definition uses the given domain.
pub fn has_opset_domain_nodes(graph: &nxrt_ir::Graph, domain: OpsetDomain) -> bool {
    graph
        .nodes()
        .values()
        .any(|node| domain.matches(node.domain()))
        || graph.nodes().values().any(|node| {
            node.attributes
                .iter()
                .any(|(name, attribute)| match attribute {
                    nxrt_ir::Attribute::Graph(body) => {
                        graph
                            .subgraph(node.id(), &nxrt_ir::GraphAttribute::single(name))
                            .is_none()
                            && has_opset_domain_nodes(body, domain)
                    }
                    nxrt_ir::Attribute::Graphs(bodies) => {
                        bodies.iter().enumerate().any(|(index, body)| {
                            graph
                                .subgraph(node.id(), &nxrt_ir::GraphAttribute::element(name, index))
                                .is_none()
                                && has_opset_domain_nodes(body, domain)
                        })
                    }
                    _ => false,
                })
        })
        || graph
            .subgraphs()
            .values()
            .any(|body| has_opset_domain_nodes(body, domain))
        || graph
            .model_functions
            .values()
            .any(|function| has_opset_domain_nodes(&function.body, domain))
}

/// Refresh inferred facts after a folding pass. Return whether another
/// iteration can now evaluate a Shape node with fully known geometry.
pub fn refresh_after_folding(graph: &mut Graph, nodes_before: usize) -> bool {
    if let Ok(refreshed) = GraphPipeline::new(graph)
        .infer_shapes()
        .and_then(|pipeline| pipeline.finish())
    {
        *graph = refreshed.into_graph();
    }
    // Shape inference can resolve a runtime tensor's geometry after its
    // shape arguments were folded. Revisit Shape consumers of those facts.
    graph.num_nodes() < nodes_before
        && graph.nodes().values().any(|node| {
            node.is_default_domain()
                && node.op_type == "Shape"
                && node.input_values().next().is_some_and(|input| {
                    graph.try_value(input).is_some_and(|value| {
                        value
                            .tensor_shape()
                            .is_some_and(|shape| nxrt_ir::is_fully_static(shape))
                    })
                })
        })
}

#[cfg(test)]
mod tests;
