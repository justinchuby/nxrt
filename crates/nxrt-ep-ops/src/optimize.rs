//! Optional ONNX passes invoked by native providers on a private candidate.
use nxrt_ep_api::{ExecutionProvider, capability};
use nxrt_ir::{
    Graph, NodeId,
    graph_rewrite::{OptimizerError, PassContext, Result},
};
use onnx_std::{
    OpsetDomain, VersionConverter,
    pipeline::{GraphPipeline, PreparationError, has_opset_domain_nodes},
};
use std::collections::{BTreeMap, HashSet};

/// Convert a provider's private candidate to the standard ONNX version it
/// implements, including control-flow bodies, local overrides and the
/// functions its nodes call. A per-node provider, whose nodes the host plans
/// individually, calls this from `optimize_graph`; a provider that compiles
/// claimed regions converts privately with [`current_opset`] instead. It
/// ignores the caller's limits on optional rewrites and never leaves a
/// partially converted candidate. A structurally invalid graph stays untouched
/// so the host reports its original diagnostic.
pub fn require_current_opset(graph: &mut Graph, provider: &str) -> Result<()> {
    if graph.validate().is_err() {
        return Ok(());
    }
    onnx_std::pipeline::require_current_opset(graph).map_err(|source| {
        OptimizerError::RequiredRewrite {
            provider: provider.to_owned(),
            requirement: format!(
                "the standard ONNX domain at opset {}",
                OpsetDomain::Standard.latest()
            ),
            source: Box::new(source),
        }
    })
}

/// A provider's private copy of a source scope at the current standard opset.
/// The provider converts here, inside its own claim and compile steps, so the
/// host never learns which versions it implements.
pub struct CurrentOpset<'a> {
    source: &'a Graph,
    converted: Option<onnx_std::pipeline::CurrentOpset>,
}

/// Convert a private copy of `source` for `provider`, checking its inferred
/// facts against the source ports. A structurally invalid source stays as
/// given so the provider reports its own diagnostic.
pub fn current_opset<'a>(source: &'a Graph, provider: &str) -> Result<CurrentOpset<'a>> {
    private_opsets(source, provider, &[OpsetDomain::Standard])
}

/// For compilers that consume both the current standard and ML schemas.
/// Keep each helper tied to its original source node across both conversions.
pub fn current_opset_with_ml<'a>(source: &'a Graph, provider: &str) -> Result<CurrentOpset<'a>> {
    private_opsets(source, provider, &[OpsetDomain::Standard, OpsetDomain::Ml])
}

fn private_opsets<'a>(
    source: &'a Graph,
    provider: &str,
    domains: &[OpsetDomain],
) -> Result<CurrentOpset<'a>> {
    if source.validate().is_err() {
        return Ok(CurrentOpset {
            source,
            converted: None,
        });
    }
    let mut converted: Option<onnx_std::pipeline::CurrentOpset> = None;
    for &domain in domains {
        let input = converted.as_ref().map_or(source, |prev| &prev.graph);
        let next =
            onnx_std::pipeline::current_domain(input, domain).map_err(|error| match error {
                onnx_std::version::ConvertError::Rejected { .. }
                | onnx_std::version::ConvertError::DowngradeUnsupported { .. } => {
                    OptimizerError::ProviderDeclined {
                        provider: provider.to_owned(),
                        reason: error.to_string(),
                    }
                }
                _ => OptimizerError::RequiredRewrite {
                    provider: provider.to_owned(),
                    requirement: format!(
                        "the {} domain at opset {}",
                        domain.name(),
                        domain.latest()
                    ),
                    source: Box::new(error),
                },
            })?;
        if let Some(mut next) = next {
            if let Some(prev) = converted.take() {
                for id in next.origins.values_mut() {
                    *id = prev.origins.get(id).copied().unwrap_or(*id);
                }
                for (id, origin) in prev.origins {
                    if next.graph.try_node(id).is_some() {
                        next.origins.entry(id).or_insert(origin);
                    }
                }
            }
            converted = Some(next);
        }
    }
    if let Some(current) = &mut converted {
        let decline = |reason| OptimizerError::ProviderDeclined {
            provider: provider.to_owned(),
            reason,
        };
        let refreshed = GraphPipeline::new(&current.graph)
            .infer_shapes()
            .map_err(|error| {
                decline(format!(
                    "shape inference after private opset conversion failed: {error}; provide valid source tensor shapes or select another provider"
                ))
            })?;
        let inferred_graph = refreshed.graph();
        if inferred_graph.inputs() != source.inputs()
            || inferred_graph.outputs() != source.outputs()
        {
            return Err(decline(
                "private opset conversion changed the ordered ports; select a provider that preserves the source boundary"
                    .into(),
            ));
        }
        for &id in source.inputs().iter().chain(source.outputs()) {
            let before = source.value(id);
            let after = inferred_graph.value(id);
            if let (Some(declared), Some(inferred)) = (before.tensor_dtype(), after.tensor_dtype())
                && declared != inferred
            {
                return Err(decline(format!(
                    "private opset conversion inferred dtype {inferred:?} for port {:?} ({id:?}), conflicting with source dtype {declared:?}; correct the source type declaration or select another provider",
                    before.name
                )));
            }
            if let (Some(declared), Some(inferred)) = (before.tensor_shape(), after.tensor_shape())
                && (declared.len() != inferred.len()
                    || declared.iter().zip(inferred).any(|(before, after)| {
                        before.is_static() && after.is_static() && before != after
                    }))
            {
                return Err(decline(format!(
                    "private opset conversion inferred shape {inferred:?} for port {:?} ({id:?}), conflicting with source shape {declared:?}; correct the source shape declaration or select another provider",
                    before.name
                )));
            }
        }
        // Check the recomputed facts above even if a symbolic refinement
        // prevents publishing the refresh under the existing exact port rules.
        match refreshed.finish() {
            Ok(prepared) => current.graph = prepared.into_graph(),
            Err(PreparationError::Incompatible(reason)) => {
                tracing::trace!(provider, %reason, "retaining the converted graph's original port metadata");
            }
            Err(error) => {
                return Err(OptimizerError::RequiredRewrite {
                    provider: provider.to_owned(),
                    requirement: "validating the private opset conversion".into(),
                    source: Box::new(error),
                });
            }
        }
    }
    Ok(CurrentOpset { source, converted })
}

/// Lower an EP-private region whose external ports have already been bound.
/// Keep internal shape inference. A new static fact or anonymous extent can
/// still satisfy an unconstrained output, but never rewrite a shared symbol
/// or a constraint. The caller must check the final exact port contract.
pub fn lower_closed_region(source: &Graph, provider: &str) -> Result<Option<Graph>> {
    let std::borrow::Cow::Owned(mut graph) =
        current_opset_with_ml(source, provider)?.into_graph_with_static_shape_literals()
    else {
        return Ok(None);
    };
    if source
        .outputs()
        .iter()
        .all(|&id| source.value(id).shape() == graph.value(id).shape())
    {
        return Ok(Some(graph));
    }
    use nxrt_ir::{Dim, SymbolConstraints};
    let mut seen = HashSet::new();
    let mut shared = HashSet::new();
    for value in source.values().values() {
        for &dim in value.shape() {
            if let Dim::Symbolic(id) = dim
                && !seen.insert(id)
            {
                shared.insert(id);
            }
        }
    }
    for &id in source.outputs() {
        for (axis, &dim) in source.value(id).shape().iter().enumerate() {
            if let Dim::Symbolic(original) = dim
                && !shared.contains(&original)
                && matches!(
                    source.symbol_constraints.get(&original),
                    Some(SymbolConstraints {
                        name: Some(_),
                        min: None,
                        max: None,
                        divisible_by: None,
                        ..
                    })
                )
                && match graph.value(id).shape().get(axis) {
                    Some(Dim::Static(_)) => true,
                    Some(Dim::Symbolic(inferred)) => {
                        !seen.contains(inferred)
                            && graph.symbol_constraints.get(inferred)
                                == Some(&SymbolConstraints::new(*inferred, None))
                    }
                    None => false,
                }
            {
                graph.value_mut(id).set_dim(axis, dim);
            }
        }
    }
    Ok(Some(graph))
}

impl<'a> CurrentOpset<'a> {
    pub fn graph(&self) -> &Graph {
        self.converted
            .as_ref()
            .map_or(self.source, |converted| &converted.graph)
    }

    pub fn into_graph(self) -> std::borrow::Cow<'a, Graph> {
        match self.converted {
            Some(converted) => std::borrow::Cow::Owned(converted.graph),
            None => std::borrow::Cow::Borrowed(self.source),
        }
    }

    /// Materialize static shape operands introduced by conversion. Only the
    /// added helpers are eligible; optional authored folding stays separate.
    pub fn into_graph_with_static_shape_literals(mut self) -> std::borrow::Cow<'a, Graph> {
        if let Some(converted) = &mut self.converted {
            let helpers = converted
                .origins
                .iter()
                .filter_map(|(&id, &origin)| (id != origin).then_some(id));
            nxrt_optimizer::ConstantFolding::fold_static_shapes(&mut converted.graph, helpers);
        }
        self.into_graph()
    }

    /// Translate claims on [`Self::graph`] to source nodes. A source node is
    /// claimed only when every node converted from it is claimed, so a claim
    /// never splits one decomposition between providers.
    pub fn source_claims(&self, claims: impl IntoIterator<Item = NodeId>) -> Vec<NodeId> {
        let claimed: HashSet<NodeId> = claims.into_iter().collect();
        let Some(converted) = &self.converted else {
            let mut ids: Vec<_> = claimed.into_iter().collect();
            ids.sort_unstable();
            return ids;
        };
        let mut complete: BTreeMap<NodeId, bool> = BTreeMap::new();
        for id in converted.graph.nodes().keys() {
            let origin = converted.origins.get(&id).copied().unwrap_or(id);
            if self.source.try_node(origin).is_none() {
                continue;
            }
            *complete.entry(origin).or_insert(true) &= claimed.contains(&id);
        }
        complete
            .into_iter()
            .filter_map(|(id, all)| all.then_some(id))
            .collect()
    }
}

/// Run the shared native pipeline. Providers with different matching needs
/// can call `upgrade` alone or work directly on the original graph.
pub fn standard(graph: &mut Graph, ctx: &PassContext, ep: &dyn ExecutionProvider) -> Result<()> {
    standard_with_rules(graph, ctx, ep, std::convert::identity)
}

/// Let providers defer portable patterns that compete with their private passes.
pub fn standard_with_rules(
    graph: &mut Graph,
    ctx: &PassContext,
    ep: &dyn ExecutionProvider,
    select: impl FnOnce(nxrt_optimizer::StandardOpFusion) -> nxrt_optimizer::StandardOpFusion,
) -> Result<()> {
    if ctx.required_only() || graph.validate().is_err() {
        return Ok(());
    }
    upgrade(graph, ctx, ep);
    fold_and_fuse_valid(graph, ctx, select)
}

/// Fold and fuse at the authored versions. A provider that converts each node
/// privately calls this instead of [`standard`].
pub fn fold_and_fuse(graph: &mut Graph, ctx: &PassContext) -> Result<()> {
    fold_and_fuse_with_rules(graph, ctx, std::convert::identity)
}

/// Select portable rules without changing the provider's version policy.
pub fn fold_and_fuse_with_rules(
    graph: &mut Graph,
    ctx: &PassContext,
    select: impl FnOnce(nxrt_optimizer::StandardOpFusion) -> nxrt_optimizer::StandardOpFusion,
) -> Result<()> {
    if ctx.required_only() || graph.validate().is_err() {
        return Ok(());
    }
    fold_and_fuse_valid(graph, ctx, select)
}

/// Fold shape expressions on a private partition with fixed inputs. Unlike
/// ordinary graph rewrites, this may refine symbolic outputs. Only use it
/// for kernels that can report their concrete output geometry to the host.
pub fn fold_static_partition(graph: &mut Graph, provider: &str) -> Result<()> {
    use nxrt_ir::Dim;
    let decline = |reason| OptimizerError::ProviderDeclined {
        provider: provider.to_owned(),
        reason,
    };
    let ports = |ids: &[nxrt_ir::ValueId]| {
        ids.iter()
            .map(|&id| {
                let value = graph.value(id);
                (id, value.dtype(), value.shape().to_vec())
            })
            .collect::<Vec<_>>()
    };
    let inputs = ports(graph.inputs());
    let outputs = ports(graph.outputs());
    let ctx = PassContext::new();
    fold_and_fuse(graph, &ctx)?;
    // The normal refresh preserves exact symbolic boundary declarations.
    // Refine them privately, then revisit newly constant Shape consumers.
    let inferred = GraphPipeline::new(graph).infer_shapes().map_err(|e| {
        decline(format!(
            "shape inference on the folded partition failed: {e}; check the input dimensions"
        ))
    })?;
    *graph = inferred.graph().clone();
    if nxrt_loader::validate_native_operators(graph).is_ok() {
        nxrt_optimizer::ConstantFolding::fold_static_indices(graph);
    }
    fold_and_fuse(graph, &ctx)?;
    if !graph
        .inputs()
        .iter()
        .copied()
        .eq(inputs.iter().map(|p| p.0))
        || !graph
            .outputs()
            .iter()
            .copied()
            .eq(outputs.iter().map(|p| p.0))
    {
        return Err(decline(
            "folding changed partition ports; preserve the original input and output order".into(),
        ));
    }
    let mut symbols = std::collections::HashMap::new();
    for (id, dtype, shape) in inputs.into_iter().chain(outputs) {
        let value = graph.value(id);
        let valid = value.dtype() == dtype
            && shape.len() == value.shape().len()
            && shape.iter().zip(value.shape()).all(|(declared, actual)| {
                let Dim::Static(n) = *actual else {
                    return false;
                };
                match *declared {
                    Dim::Static(k) => k == n,
                    Dim::Symbolic(symbol) => {
                        graph
                            .symbol_constraints
                            .get(&symbol)
                            .is_none_or(|c| c.accepts(n))
                            && *symbols.entry(symbol).or_insert(n) == n
                    }
                }
            });
        if !valid {
            return Err(decline(format!(
                "port {id:?} declared {dtype:?} {shape:?}, inferred {:?} {:?}; provide fixed inputs consistent with the partition dimensions",
                value.dtype(),
                value.shape()
            )));
        }
    }
    Ok(())
}

fn fold_and_fuse_valid(
    graph: &mut Graph,
    ctx: &PassContext,
    select: impl FnOnce(nxrt_optimizer::StandardOpFusion) -> nxrt_optimizer::StandardOpFusion,
) -> Result<()> {
    // Leave invalid candidates intact so the host can report the original
    // typed error or try another provider before folding hides a bad operand.
    if nxrt_loader::validate_native_operators(graph).is_err() {
        return Ok(());
    }
    run_folding(graph, ctx, select)
}

/// Fold and fuse a partition whose standard-domain nodes already execute at
/// the provider's version. The plugin must admit the complete
/// final plan, including its boundary. A decline discards every rewrite.
pub fn standard_for_partition<T>(
    graph: Graph,
    ctx: &PassContext,
    lower: impl FnOnce(&Graph) -> Option<T>,
) -> Result<Option<T>> {
    standard_for_partition_with_rules(graph, ctx, std::convert::identity, lower)
}

/// Apply the EP's rule selection to its private candidate before admission.
pub fn standard_for_partition_with_rules<T>(
    mut graph: Graph,
    ctx: &PassContext,
    select: impl FnOnce(nxrt_optimizer::StandardOpFusion) -> nxrt_optimizer::StandardOpFusion,
    lower: impl FnOnce(&Graph) -> Option<T>,
) -> Result<Option<T>> {
    if graph.validate().is_err() {
        return Ok(None);
    }
    if nxrt_loader::validate_native_operators(&graph).is_err() {
        return Ok(None);
    }
    run_folding(&mut graph, ctx, select)?;
    Ok(lower(&graph))
}

fn run_folding(
    graph: &mut Graph,
    ctx: &PassContext,
    select: impl FnOnce(nxrt_optimizer::StandardOpFusion) -> nxrt_optimizer::StandardOpFusion,
) -> Result<()> {
    let passes = if ctx.folding_only() {
        nxrt_optimizer::default_passes()
    } else {
        nxrt_optimizer::standard_fusion_passes_with_rules(select(
            nxrt_optimizer::StandardOpFusion::with_config(nxrt_optimizer::StandardOpFusionConfig {
                allow_opset_bump: !ctx.preserves_opsets(),
                ..Default::default()
            }),
        ))
    };
    nxrt_optimizer::run_folding_passes(
        graph,
        &passes,
        ctx,
        onnx_std::pipeline::refresh_after_folding,
    )
}

/// Try each domain transactionally. A rejected candidate never changes the
/// source, and another provider's coverage cannot justify the upgrade.
pub fn upgrade(graph: &mut Graph, ctx: &PassContext, ep: &dyn ExecutionProvider) {
    if ctx.preserves_opsets() {
        return;
    }
    upgrade_with(graph, ep.name(), |candidate, report| {
        let mut claims = std::collections::HashMap::new();
        report.changed_nodes.iter().all(|change| {
            let Some(scope) = change.resolve_scope(candidate) else {
                return false;
            };
            let Some(node) = scope.try_node(change.node_id) else {
                return false;
            };
            let op = &node.op_type;
            if !(node.is_default_domain() || OpsetDomain::Ml.matches(node.domain()))
                || capability::is_control_flow_op(op, node.domain())
                || capability::is_container_op(op, node.domain())
            {
                return true;
            }
            let version = scope
                .effective_opset(node)
                .unwrap_or(u64::from(report.target_opset));
            if capability::node_capability_at_opset(scope, node, version, ep).is_supported() {
                return true;
            }
            let Some(initializers) = ctx.initializer_resolver() else {
                return false;
            };
            claims
                .entry(std::ptr::from_ref(scope))
                .or_insert_with(|| {
                    nxrt_ep_api::SourceRegionClaim::query(ep, scope, initializers, ctx.model_path())
                        .inspect_err(|error| {
                            tracing::warn!(provider = ep.name(), %error, "retaining source ONNX opset");
                        })
                        .map(|regions| {
                            regions
                                .into_iter()
                                .flat_map(|region| region.node_ids)
                                .collect::<HashSet<_>>()
                        })
                })
                .as_ref()
                .is_ok_and(|ids| ids.contains(&node.id()))
        })
    });
}

fn upgrade_with(
    graph: &mut Graph,
    provider: &str,
    accepts: impl Fn(&Graph, &onnx_std::ConvertReport) -> bool,
) {
    let mut converter = None;
    for domain in [OpsetDomain::Standard, OpsetDomain::Ml] {
        if !has_opset_domain_nodes(graph, domain) {
            continue;
        }
        let (candidate, report) = match converter
            .get_or_insert_with(VersionConverter::for_runtime)
            .convert_domain_graph_candidate(graph, domain, domain.latest())
        {
            Ok(pair) => pair,
            Err(error) => {
                tracing::warn!(%error, "retaining source ONNX opset");
                continue;
            }
        };
        if !report.is_success() {
            tracing::warn!(diagnostics = %report.diagnostics(), "retaining source ONNX opset");
            continue;
        }
        let Some(mut candidate) = candidate else {
            continue;
        };
        // An ML-only source may import an older standard revision without
        // using it. Lowering can introduce the first standard operators.
        // Convert them before capability checks, in the same transaction.
        if domain == OpsetDomain::Ml
            && !has_opset_domain_nodes(graph, OpsetDomain::Standard)
            && has_opset_domain_nodes(&candidate, OpsetDomain::Standard)
            && let Err(error) = onnx_std::pipeline::require_current_opset(&mut candidate)
        {
            tracing::warn!(%error, "retaining source ML opset");
            continue;
        }
        if accepts(&candidate, &report) {
            if !report.messages.is_empty() {
                tracing::warn!(domain = domain.name(), diagnostics = %report.diagnostics(), "ONNX opset conversion succeeded with diagnostics");
            }
            *graph = candidate;
        } else {
            tracing::warn!(
                provider,
                domain = domain.name(),
                "provider declined converted ONNX graph, keeping source opset"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, static_shape};

    #[test]
    fn private_shape_folding_respects_shared_output_symbols() {
        use nxrt_ir::Dim;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3]));
        let dim = Dim::Symbolic(g.intern_symbol("extent"));
        let y = g.create_named_value("y", DataType::Float32, vec![dim, dim]);
        g.add_input(x);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(x)], vec![y]));
        assert!(fold_static_partition(&mut g.clone(), "test").is_err());
        g.value_mut(y).set_dim(1, Dim::Static(3));
        fold_static_partition(&mut g, "test").unwrap();
        assert_eq!(g.value(y).shape(), &static_shape([2, 3]));
    }

    #[test]
    fn closed_region_preserves_dynamic_ports_but_rejects_static_conflicts() {
        use nxrt_ir::Dim;
        let mut source = Graph::new();
        source.set_opset_import("", 17);
        let x = source.create_named_value("x", DataType::Float32, static_shape([2, 4, 3, 1]));
        let n = source.create_named_value("length", DataType::Int32, vec![]);
        let mut shape = ["batch", "length_out", "width"]
            .map(|name| Dim::Symbolic(source.intern_symbol(name)))
            .to_vec();
        shape.push(Dim::Static(2));
        let y = source.create_named_value("y", DataType::Float32, shape.clone());
        source.add_input(x);
        source.add_input(n);
        source.add_output(y);
        let id = source.insert_node(Node::new(NodeId(0), "DFT", vec![Some(x), Some(n)], vec![y]));
        let lowered = lower_closed_region(&source, "test").unwrap().unwrap();
        assert_eq!(lowered.value(y).shape(), shape);
        assert_eq!(lowered.node(id).inputs().len(), 3);
        source.value_mut(y).set_dim(0, Dim::Static(7));
        assert!(lower_closed_region(&source, "test").is_err());
    }

    #[test]
    fn static_shape_literals_only_fold_conversion_helpers() {
        let mut source = Graph::new();
        source.set_opset_import("", 11);
        let x = source.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        let y = source.create_named_value("y", DataType::Float32, static_shape([2, 3, 4]));
        let shape = source.create_value(DataType::Int64, static_shape([3]));
        let shape_output = source.create_value(DataType::Int64, static_shape([3]));
        source.add_input(x);
        source.add_output(y);
        source.add_output(shape_output);
        source.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
        let authored =
            source.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
        source.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(shape)],
            vec![shape_output],
        ));

        let lowered = current_opset(&source, "shape proof test")
            .unwrap()
            .into_graph_with_static_shape_literals();
        assert_eq!(lowered.node(authored).op_type, "Shape");
        assert_eq!(
            lowered
                .nodes()
                .values()
                .filter(|node| node.op_type == "Shape")
                .count(),
            1
        );
        assert!(!lowered.initializers().contains_key(&shape));
        let restore = lowered
            .nodes()
            .values()
            .find(|node| node.op_type == "Reshape")
            .unwrap();
        let shape_input = restore.inputs()[1].unwrap();
        let nxrt_ir::WeightRef::Inline(literal) = &lowered.initializers()[&shape_input] else {
            panic!("the restore shape must come from an inline literal");
        };
        assert_eq!(literal.data, [2_i64, 3, 4].map(i64::to_le_bytes).concat());
        assert_eq!(source.opset_import(""), Some(11));
        assert!(source.initializers().is_empty());

        let rows = source.intern_symbol("rows");
        for value in [x, y] {
            source.value_mut(value).set_shape(vec![
                nxrt_ir::Dim::Symbolic(rows),
                nxrt_ir::Dim::Static(3),
                nxrt_ir::Dim::Static(4),
            ]);
        }
        let symbolic = current_opset(&source, "shape proof test")
            .unwrap()
            .into_graph_with_static_shape_literals();
        let restore = symbolic
            .nodes()
            .values()
            .find(|node| node.op_type == "Reshape")
            .unwrap();
        let shape_input = restore.inputs()[1].unwrap();
        assert!(!symbolic.initializers().contains_key(&shape_input));
        let producer = symbolic.value(shape_input).producer().unwrap();
        assert_eq!(symbolic.node(producer).op_type, "Shape");
        assert_ne!(producer, authored);
    }

    #[test]
    fn current_opset_checks_concrete_facts_alongside_dynamic_outputs() {
        let mut source = Graph::new();
        source.set_opset_import("", 13);
        let input = source.create_named_value("input", DataType::Float32, static_shape([2, 3]));
        let count = source.intern_symbol("count");
        let indices =
            source.create_named_value("indices", DataType::Int64, vec![2.into(), count.into()]);
        let reshaped =
            source.create_named_value("reshaped", DataType::Float32, static_shape([2, 3]));
        source.add_input(input);
        source.add_output(indices);
        source.add_output(reshaped);
        source.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(input)],
            vec![indices],
        ));
        let mut reshape = Node::new(NodeId(0), "Reshape", vec![Some(input)], vec![reshaped]);
        reshape.version = Some(4);
        reshape
            .attributes
            .insert("shape".into(), nxrt_ir::Attribute::Ints(vec![3, 2]));
        source.insert_node(reshape);

        let result = current_opset(&source, "shape proof test");
        assert!(matches!(
            result,
            Err(OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("reshaped") && reason.contains("conflicting with source shape")
        ));
        assert_eq!(
            source.value(reshaped).tensor_shape(),
            Some(&static_shape([2, 3]))
        );
        source.value_mut(reshaped).set_shape(static_shape([3, 2]));
        let current = current_opset(&source, "shape proof test").unwrap();
        assert_eq!(current.graph().opset_import(""), Some(29));
        assert_eq!(
            current.graph().value(reshaped).tensor_shape(),
            Some(&static_shape([3, 2]))
        );
        assert_eq!(source.opset_import(""), Some(13));

        source.value_mut(reshaped).set_dtype(DataType::Int64);
        assert!(matches!(
            current_opset(&source, "shape proof test"),
            Err(OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("reshaped") && reason.contains("conflicting with source dtype")
        ));
    }

    #[test]
    fn current_opset_keeps_convertible_symbolic_boundary_metadata() {
        let mut source = Graph::new();
        source.set_opset_import("", 4);
        let batch = source.intern_symbol("batch");
        let out_batch = source.intern_symbol("out_batch");
        let original_shape = vec![out_batch.into(), 6.into()];
        let input = source.create_named_value(
            "input",
            DataType::Float32,
            vec![batch.into(), 2.into(), 3.into()],
        );
        let output = source.create_named_value("output", DataType::Float32, original_shape.clone());
        source.add_input(input);
        source.add_output(output);
        let mut reshape = Node::new(NodeId(0), "Reshape", vec![Some(input)], vec![output]);
        reshape
            .attributes
            .insert("shape".into(), nxrt_ir::Attribute::Ints(vec![0, 6]));
        let node = source.insert_node(reshape);

        let current = current_opset(&source, "shape proof test").unwrap();
        assert_eq!(current.graph().opset_import(""), Some(29));
        assert_eq!(current.graph().node(node).input_values().count(), 2);
        assert_eq!(
            current.graph().value(output).tensor_shape(),
            Some(&original_shape)
        );
    }

    #[test]
    fn ml_and_standard_upgrades_keep_claims_in_authored_coordinates() {
        let mut g = Graph::new();
        g.set_opset_import("", 11);
        g.set_opset_import("ai.onnx.ml", 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 3, 4]));
        let z = g.create_named_value("z", DataType::Float32, static_shape([2, 3, 4]));
        g.add_input(x);
        g.add_output(z);
        let softmax = g.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
        let mut scaler = Node::new(NodeId(1), "Scaler", vec![Some(y)], vec![z]);
        scaler.set_domain("ai.onnx.ml");
        scaler
            .attributes
            .insert("scale".into(), nxrt_ir::Attribute::Floats(vec![2.]));
        let scale = g.insert_node(scaler);
        let prepared = current_opset_with_ml(&g, "test").unwrap();
        assert_eq!(prepared.graph().opset_import(""), Some(29));
        assert_eq!(prepared.graph().opset_import("ai.onnx.ml"), Some(5));
        assert_eq!(
            prepared.source_claims(prepared.graph().nodes().keys()),
            [softmax, scale]
        );
        assert!(!prepared.source_claims([softmax]).contains(&softmax));
        assert_eq!(g.opset_import(""), Some(11));
        assert_eq!(g.opset_import("ai.onnx.ml"), Some(1));
    }

    #[test]
    fn source_claims_never_split_a_decomposition() {
        let mut g = Graph::new();
        g.set_opset_import("", 11);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        g.add_input(x);
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 3, 4]));
        let z = g.create_named_value("z", DataType::Float32, static_shape([2, 3, 4]));
        let softmax = g.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
        let relu = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
        g.add_output(z);

        let current = current_opset(&g, "test").unwrap();
        assert_eq!(current.graph().opset_import(""), Some(29));
        let ids: Vec<_> = current.graph().nodes().keys().collect();
        assert!(ids.len() > 2, "legacy Softmax decomposes into helpers");
        assert_eq!(current.source_claims(ids.clone()), vec![softmax, relu]);
        let partial = ids.iter().copied().filter(|id| *id != relu).skip(1);
        assert!(current.source_claims(partial).is_empty());
        assert_eq!(current.source_claims([relu]), vec![relu]);
        assert_eq!(g.opset_import(""), Some(11));
    }
}
