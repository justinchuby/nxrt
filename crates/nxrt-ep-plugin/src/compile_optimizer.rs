//! EP-owned rewrites inside the partition ORT has already committed.
//!
//! A rewrite is admitted only when the plugin can execute the entire result
//! using the original boundary. Rejection leaves the already claimed graph
//! intact; it never changes placement or requests a fallback provider.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_api::executor_artifacts::ExecutorKernelScope;
use nxrt_ir::graph_rewrite::{
    ClosedReplacement, DeviceClosedReplacement, OptimizationPass, OptimizerError,
    PackedRewriteMember, PassContext,
};
use nxrt_ir::pattern::MatchSession;
use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, ValueId};
use nxrt_optimizer::DeadNodeElimination;
use nxrt_tracer::Args;

use crate::compute::ShapeInference;
use crate::ep::{self, KernelRegistryEntry, OperatorExclusions};
use crate::initializer_metadata::seed_metadata;

#[derive(Clone, Copy)]
struct GovernedRegion<'a> {
    owned: &'a [ValueId],
    symbolic: bool,
}

pub(crate) fn optimize<'a>(
    original: &'a Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Cow<'a, Graph>, String> {
    optimize_routed(original, metadata, provider, entries, exclusions, None)
}

pub(super) fn prepare_host_region<'a>(
    source: &'a Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Cow<'a, Graph>, String> {
    match prepare_lowered_host_region(source, metadata, provider, entries, exclusions)? {
        Some(graph) => Ok(Cow::Owned(graph)),
        None => optimize(source, metadata, provider, entries, exclusions),
    }
}

fn prepare_lowered_host_region(
    source: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Option<Graph>, String> {
    let Some(lowered) = lower_host_region(source, metadata, provider, entries, exclusions) else {
        return Ok(None);
    };
    let optimized = optimize(&lowered, metadata, provider, entries, exclusions)?;
    if let Cow::Owned(candidate) = optimized
        && admit_host_lowering(source, &candidate, provider, entries, exclusions).is_ok()
    {
        return Ok(Some(candidate));
    }
    Ok(Some(lowered))
}

fn lower_host_region(
    source: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Option<Graph> {
    if source.nodes().is_empty()
        || !source.subgraphs().is_empty()
        || source.nodes().values().any(|node| {
            node.has_runtime_artifact()
                || excludes_source(node, source, entries, exclusions)
                || !ep::node_passes_dtype_filter(node, source, entries)
        })
        || source
            .outputs()
            .iter()
            .any(|&value| source.value(value).producer().is_none())
    {
        return None;
    }
    let lowered = provider
        .lower_closed_region(source)
        .map_err(|error| error.to_string())
        .and_then(|candidate| {
            let Some(candidate) = candidate else {
                return Ok(None);
            };
            candidate
                .validate()
                .map_err(|errors| format!("invalid lowered IR: {errors:?}"))?;
            let candidate = match seed_metadata(&candidate, metadata) {
                Cow::Borrowed(_) => candidate,
                Cow::Owned(graph) => graph,
            };
            admit_host_lowering(source, &candidate, provider, entries, exclusions)?;
            Ok(Some(candidate))
        });
    match lowered {
        Ok(candidate) => candidate,
        Err(reason) => {
            if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
                let mut span = trace.span("plugin.compile_rewrite", "lower_host_region");
                span.set_args(Args::new().with("accepted", false).with("reason", reason));
            }
            None
        }
    }
}

fn admit_host_lowering(
    source: &Graph,
    candidate: &Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<(), String> {
    admit(source, candidate, provider, entries, exclusions)?;
    if candidate
        .outputs()
        .iter()
        .any(|&value| candidate.value(value).producer().is_none())
    {
        return Err("lowering requires forwarding an input as a region output".into());
    }
    if source
        .inputs()
        .iter()
        .chain(source.outputs())
        .any(|&value| source.value(value).layout != candidate.value(value).layout)
    {
        return Err("lowering changes the committed Host boundary layout".into());
    }
    Ok(())
}

fn optimize_routed<'a>(
    original: &'a Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    governed: Option<GovernedRegion<'_>>,
) -> Result<Cow<'a, Graph>, String> {
    let mut graph = seed_metadata(original, metadata);
    let mut admitted = Cow::Borrowed(original);
    let context = PassContext::new();
    for pass in provider
        .partition_preparation_passes()
        .into_iter()
        .chain(provider.custom_passes())
    {
        // IR clones share immutable payload owners, including expert banks.
        let mut candidate = graph.as_ref().clone();
        nxrt_optimizer::run_passes(&mut candidate, std::slice::from_ref(&pass), &context)
            .map_err(|error| format!("pass '{}': {error}", pass.name()))?;
        DeadNodeElimination
            .run(&mut candidate, &context)
            .map_err(|error| format!("pass '{}' dead-node cleanup: {error}", pass.name()))?;
        candidate.validate().map_err(|errors| {
            format!(
                "pass '{}' produced invalid IR: {errors:?}; fix the EP rewrite",
                pass.name()
            )
        })?;
        let admission = admit_partition(
            original, &candidate, provider, entries, exclusions, governed,
        );

        if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
            let mut span = trace.span("plugin.compile_rewrite", "optimize");
            span.set_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("accepted", admission.is_ok())
                    .with(
                        "reason",
                        admission.as_ref().err().cloned().unwrap_or_default(),
                    )
                    .with("nodes_before", graph.num_nodes() as u64)
                    .with("nodes_after", candidate.num_nodes() as u64),
            );
        }
        // Stages may introduce an intermediate op that a later EP pass
        // consumes. Keep composing structurally valid proposals; publish only
        // the most recent fully executable checkpoint.
        if admission.is_ok() {
            admitted = Cow::Owned(candidate.clone());
        }
        graph = Cow::Owned(candidate);
    }
    Ok(admitted)
}

/// Prove a closed whole-graph rewrite before ORT cuts the source into
/// per-node claims. Source kernels eliminated by fusion need not execute.
pub(crate) fn rewritten_whole_graph_claim(
    original: &Graph,
    weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    constants: &HashSet<String>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Option<nxrt_ep_api::abi::SubgraphClaim>, String> {
    if original
        .nodes()
        .values()
        .any(|node| excludes_source(node, original, entries, exclusions))
    {
        return Ok(None);
    }
    let mut source = original.clone();
    let mut inputs = source.inputs().to_vec();
    for (value, info) in source.values().iter() {
        if info.producer().is_none()
            && info
                .name
                .as_ref()
                .is_some_and(|name| constants.contains(name))
            && !inputs.contains(&value)
        {
            inputs.push(value);
        }
    }
    source.set_inputs(inputs);
    let seeded = seed_metadata(&source, metadata);
    if !provider.admits_whole_partition(seeded.as_ref(), weights) {
        if prepare_lowered_host_region(&source, metadata, provider, entries, exclusions)?.is_some()
        {
            return whole_graph_claim(original);
        }
        let proposed = optimize(&source, metadata, provider, entries, exclusions)?;
        if proposed.num_nodes() >= original.num_nodes()
            || admit(&source, &proposed, provider, entries, exclusions).is_err()
        {
            return Ok(None);
        }
    }
    whole_graph_claim(original)
}

pub(super) fn whole_graph_claim(
    original: &Graph,
) -> Result<Option<nxrt_ep_api::abi::SubgraphClaim>, String> {
    if original.nodes().is_empty() {
        return Ok(None);
    }
    let cache = GraphViewCache::build(original)
        .map_err(|error| format!("whole-graph claim cache: {error}"))?;
    let view = GraphView::new(original, &cache);
    let mut inputs = Vec::new();
    let nodes = view.nodes().collect::<Vec<_>>();
    for &node in &nodes {
        for value in view.node_dependencies(node) {
            if view.producer(value).is_none() {
                let value = view.value_id(value);
                if !inputs.contains(&value) {
                    inputs.push(value);
                }
            }
        }
    }
    Ok(Some(nxrt_ep_api::abi::SubgraphClaim {
        ep_id: nxrt_ep_api::EpId(0),
        node_ids: nodes.into_iter().map(|node| view.node_id(node)).collect(),
        input_values: inputs,
        output_values: original
            .outputs()
            .iter()
            .copied()
            .filter(|&value| original.value(value).producer().is_some())
            .collect(),
        meta_def: None,
    }))
}

pub(super) struct DeviceRewrite {
    pub graph: Graph,
    pub graph_kernels: HashSet<NodeId>,
    pub packed_bindings: Vec<VerifiedPackedBinding>,
    #[cfg(feature = "fusion-ablation")]
    accepted: Vec<nxrt_optimizer::ablation::Fusion>,
}

#[cfg(feature = "fusion-ablation")]
impl DeviceRewrite {
    /// Stage only after routing, graph admission and adapter shape checks.
    /// Publication still waits for every kernel and upload in this batch.
    pub(super) fn stage_changes(&self, stage: &nxrt_optimizer::ablation::Ablation) {
        for rule in &self.accepted {
            stage.changed(rule.clone());
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct VerifiedPackedBinding {
    member: PackedRewriteMember,
    pub replacement: NodeId,
    tag: std::num::NonZeroU8,
    bytes: usize,
}

impl VerifiedPackedBinding {
    fn prove(
        source: &Graph,
        replacement: &Node,
        member: &PackedRewriteMember,
        owned: &[ValueId],
    ) -> Option<Self> {
        use nxrt_ir::gguf_functions::{self, VerifiedGgufOp};
        let original = source.nodes().get(member.node)?;
        let weight = member.operands[1];
        let initializer = source.initializer(weight)?;
        if nxrt_ir::ModelFunctionKey::from_node(original) != member.function
            || source.effective_opset(original) != Some(gguf_functions::VERSION as u64)
            || original.inputs() != member.operands.map(Some)
            || original.outputs() != [Some(member.result)]
            || !source.is_constant_initializer(weight)
            || replacement.inputs().get(member.replacement_weight_input) != Some(&Some(weight))
            || replacement
                .input_values()
                .filter(|&value| value == weight)
                .count()
                != 1
        {
            return None;
        }
        let VerifiedGgufOp::PackedMulMat(spec) = gguf_functions::parse_verified(original)? else {
            return None;
        };
        if spec.format != nxrt_ir::dequantize_packed::Format::Q8_0
            || spec.activation_dtype != nxrt_ir::DataType::Float32
            || spec.output_dtype != nxrt_ir::DataType::Float32
            || !matches!(
                ep::verified_owned_packed_call(original, source, owned),
                Some(Ok(()))
            )
        {
            return None;
        }
        // The Native host witnesses the function body. Also check canonical
        // overload spelling: parsing numbers alone would accept a stale tag
        // attached to a different, shape-equivalent overload key.
        let canonical = gguf_functions::packed_mul_mat(spec.format, spec.width, spec.depth)?;
        if original.overload != canonical.overload {
            return None;
        }
        let &[bytes] = initializer.dims() else {
            return None;
        };
        if initializer.dtype() != nxrt_ir::DataType::Uint8
            || source.value(weight).shape() != [nxrt_ir::Dim::Static(bytes)]
        {
            return None;
        }
        Some(Self {
            member: member.clone(),
            replacement: replacement.id(),
            tag: original.verified_function_specialization()?,
            bytes,
        })
    }

    pub(super) fn verify_compile(
        &self,
        source: &Graph,
        rewritten: &Graph,
        owned: &[ValueId],
        weights: &[crate::graph_reader::BorrowedWeight<'_>],
    ) -> Result<usize, String> {
        let fail = || {
            format!(
                "packed source node #{} no longer matches replacement #{} input {} and its original immutable UINT8 bytes; recompile the unchanged canonical packed region",
                self.member.node.0, self.replacement.0, self.member.replacement_weight_input,
            )
        };
        let replacement = rewritten.nodes().get(self.replacement).ok_or_else(fail)?;
        if Self::prove(source, replacement, &self.member, owned).as_ref() != Some(self) {
            return Err(fail());
        }
        weights
            .iter()
            .enumerate()
            .find_map(|(slot, weight)| {
                (weight.id == self.member.operands[1]
                    && weight.dtype == nxrt_ir::DataType::Uint8
                    && weight.dims == [self.bytes]
                    && weight.bytes.len() == self.bytes)
                    .then_some(slot)
            })
            .ok_or_else(fail)
    }

    pub(super) fn verify_route(
        &self,
        routing: &crate::compute::SubgraphRouting,
        entry: usize,
        weight: usize,
    ) -> Result<(), String> {
        if !matches!(
            routing.input_sources.get(entry).and_then(|ports| ports.get(self.member.replacement_weight_input)),
            Some(crate::compute::NodeInputSource::Weight(slot)) if *slot == weight
        ) {
            return Err(format!(
                "packed source node #{} has the wrong Weight route at replacement #{} input {}; recompile the exact region with the original immutable initializer",
                self.member.node.0, self.replacement.0, self.member.replacement_weight_input,
            ));
        }
        Ok(())
    }
}

// A serialized private operator can be self-contained. Packed bindings
// always need a graph kernel, independent of any runtime artifacts.
fn check_packed_routes(
    bindings: &[VerifiedPackedBinding],
    kernels: &HashSet<NodeId>,
) -> Result<(), String> {
    if bindings
        .iter()
        .any(|binding| !kernels.contains(&binding.replacement))
    {
        return Err(
            "a packed Device replacement must be claimed by an unscoped graph kernel".into(),
        );
    }
    Ok(())
}

fn verified_packed_members(
    source: &Graph,
    proposal: &ClosedReplacement,
    region: &ClosedRegion,
    declared: &[PackedRewriteMember],
    owned: &[ValueId],
) -> Option<Vec<VerifiedPackedBinding>> {
    let members = region
        .members
        .iter()
        .copied()
        .filter(|&id| !source.node(id).overload.is_empty())
        .collect::<HashSet<_>>();
    if members.len() != declared.len()
        || (!declared.is_empty() && proposal.replacement.is_default_domain())
    {
        return None;
    }
    let mut ids = HashSet::new();
    let mut weights = HashSet::new();
    declared
        .iter()
        .map(|member| {
            if !members.contains(&member.node)
                || !ids.insert(member.node)
                || !weights.insert(member.operands[1])
            {
                return None;
            }
            VerifiedPackedBinding::prove(source, &proposal.replacement, member, owned)
        })
        .collect()
}

/// Device compilation can change the computation but not the source of any
/// runtime operand. Only schema shape operands with checked Host metadata can
/// disappear from the region boundary. Nothing from the matcher graph is bound.
#[cfg_attr(feature = "fusion-ablation", allow(clippy::too_many_arguments))]
pub(super) fn device_initializer_rewrite(
    original: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    owned_shape_metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    owned: &[ValueId],
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    #[cfg(feature = "fusion-ablation")] stage: Option<&nxrt_optimizer::ablation::Ablation>,
) -> Result<Option<DeviceRewrite>, String> {
    if !original.subgraphs().is_empty()
        || original.nodes().values().any(|node| {
            node.has_runtime_artifact()
                // The reader imports overloads only via the host's verified
                // model-function channel. A spelling alone proves nothing.
                || (!node.overload.is_empty() && node.verified_function_specialization().is_none())
                || excludes_source(node, original, entries, exclusions)
        })
    {
        return Ok(None);
    }

    let slots: HashMap<_, _> = owned.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    // A previously lowered call has no source region to contract. Only
    // accept an explicit provider opt-in for the entire partition. Rebuild
    // routing from the original owned slots, never matcher metadata.
    if let Some(node) = original.nodes().values().next()
        && original.num_nodes() == 1
        && !node.is_default_domain()
        && node.overload.is_empty()
        && !owned.is_empty()
        && slots.len() == owned.len()
        && owned
            .iter()
            .all(|&id| original.is_constant_initializer(id) && node.input_values().any(|v| v == id))
        && provider.accepts_owned_device_call(original, node)
    {
        original
            .validate()
            .map_err(|e| format!("Invalid lowered Device call: {e:?}"))?;
        let Ok(graph_kernels) =
            admit_routed(original, &slots, provider, entries, exclusions, false)
        else {
            return Ok(None);
        };
        if !graph_kernels.contains(&node.id()) {
            return Ok(None);
        }
        return Ok(Some(DeviceRewrite {
            graph: original.clone(),
            graph_kernels,
            packed_bindings: Vec::new(),
            #[cfg(feature = "fusion-ablation")]
            accepted: Vec::new(),
        }));
    }
    let passes = provider.custom_passes();
    #[cfg(feature = "fusion-ablation")]
    let (passes, mut accepted) = {
        let mut passes = passes;
        if let Some(stage) = stage {
            stage.register(&mut passes);
        }
        (passes, Vec::new())
    };
    if passes.is_empty() {
        return Ok(None);
    }
    let seeded = seed_metadata(original, metadata);
    let reshape_seeded = std::cell::OnceCell::new();
    let order = original.topological_order().map_err(|e| e.to_string())?;
    let matcher = MatchSession::new(original).map_err(|e| e.to_string())?;
    let mut rewritten = Cow::Borrowed(original);
    let mut claimed = HashSet::new();
    let mut packed_bindings = Vec::new();
    for pass in passes {
        let evidence = if pass.uses_owned_reshape_facts() {
            reshape_seeded.get_or_init(|| {
                let reshape_facts = original
                    .nodes()
                    .values()
                    .filter(|node| node.is_default_domain() && node.op_type == "Reshape")
                    .filter_map(|node| node.inputs().get(1).copied().flatten())
                    .filter(|id| slots.contains_key(id) && original.is_constant_initializer(*id))
                    .filter_map(|id| {
                        let name = original.value(id).name.as_ref()?;
                        let fact = owned_shape_metadata.get(name)?;
                        (fact.dtype == nxrt_ir::DataType::Int64
                            && matches!(fact.dims.as_slice(), [1..=5]))
                        .then(|| (name.clone(), Arc::clone(fact)))
                    })
                    .collect();
                seed_metadata(seeded.as_ref(), &reshape_facts).into_owned()
            })
        } else {
            seeded.as_ref()
        };
        for DeviceClosedReplacement {
            region: proposal,
            packed_members,
        } in pass
            .closed_device_replacements(evidence)
            .map_err(|error| format!("Device claim rewrite '{}': {error}", pass.name()))?
        {
            if (proposal.replacement.has_runtime_artifact()
                && !proposal.replacement.has_unbound_required_runtime_artifact())
                || !proposal.replacement.overload.is_empty()
                || proposal
                    .replacement
                    .verified_function_specialization()
                    .is_some()
            {
                continue;
            }
            let Some(region) = closed_region(
                &matcher,
                original,
                &order,
                &claimed,
                &proposal,
                |id, members| {
                    slots.contains_key(&id)
                        && matches!(
                            seeded.initializers().get(&id),
                            Some(nxrt_ir::WeightRef::Inline(tensor))
                                if original.value(id).name.as_ref()
                                    .and_then(|name| metadata.get(name))
                                    .is_some_and(|fact| Arc::ptr_eq(tensor, fact))
                        )
                        && original.uses(id).into_iter().all(|(node, slot)| {
                            !members.contains(&node)
                                || crate::shared_shapes::native_shape_operands(original.node(node))
                                    .is_some_and(|slots| slots.contains(&(slot as usize)))
                        })
                },
            ) else {
                continue;
            };
            let Some(proved_members) =
                verified_packed_members(original, &proposal, &region, &packed_members, owned)
            else {
                continue;
            };
            #[cfg(feature = "fusion-ablation")]
            if let Some(rule) = stage.and_then(|p| p.registered_pass(pass.name())) {
                accepted.push(rule);
            }
            packed_bindings.extend(proved_members);
            claimed.extend(region.members.iter().copied());
            apply_replacement(
                rewritten.to_mut(),
                proposal.replacement,
                &region.members,
                region.version,
            );
        }
    }
    let Cow::Owned(rewritten) = rewritten else {
        return Ok(None);
    };
    // Undeclared overloaded siblings were neither removed nor replaced, and this pass
    // never edits surviving nodes' slots or initializer descriptors. Check
    // the two dependencies outside the node itself: effective schema (a
    // replacement can add an import) and routing to owned initializer slots.
    for node in original
        .nodes()
        .values()
        .filter(|node| !node.overload.is_empty() && !claimed.contains(&node.id()))
    {
        if original.effective_opset(node) != rewritten.effective_opset(node)
            || node.input_values().any(|id| {
                original.is_initializer(id)
                    && (!slots.contains_key(&id) || original.inputs().contains(&id))
            })
        {
            return Ok(None);
        }
    }
    rewritten.validate().map_err(|errors| {
        format!("Device closed replacement produced invalid IR: {errors:?}; fix the EP rewrite")
    })?;
    let admission = admit_routed(&rewritten, &slots, provider, entries, exclusions, false).and_then(|graph_kernels| {
        check_packed_routes(&packed_bindings, &graph_kernels)?;
        for (id, node) in rewritten.nodes().iter() {
            if node.requires_runtime_artifact()
                && (!rewritten.owns_required_runtime_artifact(node) || !graph_kernels.contains(&id))
            {
                return Err(format!(
                    "Device rewrite node #{} ('{}::{}') requires a graph-owned proof and an unscoped graph kernel",
                    id.0, node.domain(), node.op_type,
                ));
            }
        }
        Ok(graph_kernels)
    });
    let graph_kernels = match admission {
        Ok(graph_kernels) => graph_kernels,
        Err(reason) => {
            if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
                let mut span = trace.span("plugin.compile_rewrite", "optimize");
                span.set_args(Args::new().with("accepted", false).with("reason", reason));
            }
            return Ok(None);
        }
    };
    Ok(Some(DeviceRewrite {
        graph: rewritten,
        graph_kernels,
        packed_bindings,
        #[cfg(feature = "fusion-ablation")]
        accepted,
    }))
}

struct ClosedRegion {
    members: Vec<NodeId>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    version: u64,
}

fn closed_region(
    matcher: &MatchSession<'_>,
    original: &Graph,
    order: &[NodeId],
    claimed: &HashSet<NodeId>,
    proposal: &ClosedReplacement,
    may_drop_input: impl Fn(ValueId, &HashSet<NodeId>) -> bool,
) -> Option<ClosedRegion> {
    let node = &proposal.replacement;
    let region: HashSet<_> = proposal.source_nodes.iter().copied().collect();
    let outputs: Vec<_> = node.output_values().collect();
    if outputs.is_empty()
        || outputs.len() != node.outputs().len()
        || outputs.iter().copied().collect::<HashSet<_>>().len() != outputs.len()
        || outputs.iter().any(|&id| {
            original
                .try_value(id)
                .and_then(|value| value.producer())
                .is_none_or(|id| !region.contains(&id))
        })
    {
        return None;
    }
    let version = node.version.and_then(|raw| u64::try_from(raw).ok())?;
    if region.len() < 2 || !region.contains(&node.id()) || !claimed.is_disjoint(&region) {
        return None;
    }
    let members: Vec<_> = order
        .iter()
        .copied()
        .filter(|id| region.contains(id))
        .collect();
    if members.len() != region.len() || matcher.first_escaping_use(&members, &outputs).is_some() {
        return None;
    }
    let mut inputs = Vec::new();
    for id in &members {
        for input in original.node(*id).input_values() {
            if original
                .value(input)
                .producer()
                .is_none_or(|id| !region.contains(&id))
                && !inputs.contains(&input)
            {
                inputs.push(input);
            }
        }
    }
    if node.input_values().any(|id| !inputs.contains(&id))
        || inputs.iter().any(|&id| {
            !node.input_values().any(|operand| operand == id) && !may_drop_input(id, &region)
        })
        || original
            .nodes_between(&inputs, &outputs)
            .into_iter()
            .collect::<HashSet<_>>()
            != region
        || original
            .nodes_between(original.inputs(), &inputs)
            .iter()
            .any(|id| region.contains(id))
    {
        return None;
    }
    Some(ClosedRegion {
        members,
        inputs,
        outputs,
        version,
    })
}

fn apply_replacement(graph: &mut Graph, node: Node, members: &[NodeId], version: u64) {
    graph.ensure_opset_import(node.domain(), version);
    let root = node.id();
    graph.replace_node(root, node);
    for &id in members.iter().rev().filter(|&&id| id != root) {
        graph.remove_node(id);
    }
}

/// Admit explicitly closed replacements before ordinary
/// partitioning. Unsupported source operators then stay inside their proved
/// replacement instead of splitting the region at a capability boundary.
pub(crate) fn rewritten_region_claims(
    original: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Vec<nxrt_ep_api::abi::SubgraphClaim>, String> {
    let seeded = seed_metadata(original, metadata);
    let mut proposals = Vec::new();
    for pass in provider.custom_passes() {
        proposals.extend(
            pass.closed_replacements(seeded.as_ref())
                .map_err(|error| format!("claim rewrite '{}': {error}", pass.name()))?,
        );
    }
    if proposals.is_empty() {
        return Ok(Vec::new());
    }
    let order = original.topological_order().map_err(|e| e.to_string())?;
    let matcher = nxrt_ir::pattern::MatchSession::new(original).map_err(|e| e.to_string())?;
    let mut claimed = HashSet::new();
    let mut claims = Vec::new();
    for proposal in proposals {
        let Some(ClosedRegion {
            members,
            inputs,
            outputs,
            version,
        }) = closed_region(&matcher, original, &order, &claimed, &proposal, |id, _| {
            original.is_constant_initializer(id)
                || original
                    .value(id)
                    .name
                    .as_ref()
                    .is_some_and(|name| metadata.contains_key(name))
        })
        else {
            continue;
        };
        if members
            .iter()
            .any(|&id| excludes_source(original.node(id), original, entries, exclusions))
        {
            continue;
        }
        let mut source = original.clone();
        source.set_inputs(inputs.clone());
        source.set_outputs(outputs.clone());
        let outside: Vec<_> = order
            .iter()
            .copied()
            .filter(|id| !members.contains(id))
            .collect();
        source.remove_nodes(&outside);
        let source = seed_metadata(&source, metadata);
        let mut rewritten = source.as_ref().clone();
        apply_replacement(&mut rewritten, proposal.replacement, &members, version);
        if admit(source.as_ref(), &rewritten, provider, entries, exclusions).is_err() {
            continue;
        }
        claimed.extend(members.iter().copied());
        claims.push(nxrt_ep_api::abi::SubgraphClaim {
            ep_id: nxrt_ep_api::EpId(0),
            node_ids: members,
            input_values: inputs,
            output_values: outputs,
            meta_def: None,
        });
    }
    Ok(claims)
}

/// Combine compatible claimed regions, validating each new ORT boundary with
/// the same rewrite pipeline that will compile it.
pub(crate) fn coalesce_validated_claims(
    view: &GraphView<'_>,
    claims: Vec<nxrt_ep_api::abi::SubgraphClaim>,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Vec<nxrt_ep_api::abi::SubgraphClaim> {
    let Some(groups) = nxrt_ep_api::abi::OrtGraphView::new(view).coalesce_claims(&claims) else {
        return claims;
    };
    if groups.len() == claims.len() {
        return claims;
    }
    let original = view.graph();
    let owners: HashMap<_, _> = claims
        .iter()
        .enumerate()
        .flat_map(|(index, claim)| claim.node_ids.iter().map(move |&id| (id, index)))
        .collect();
    let order: Vec<_> = view.nodes().map(|node| view.node_id(node)).collect();
    let mut result = Vec::new();
    for group in groups {
        let group_owners: std::collections::BTreeSet<_> =
            group.node_ids.iter().map(|id| owners[id]).collect();
        if group_owners.len() == 1 {
            result.extend(group_owners.into_iter().map(|index| claims[index].clone()));
            continue;
        }
        let members: HashSet<_> = group.node_ids.iter().copied().collect();
        let outside = order
            .iter()
            .copied()
            .filter(|id| !members.contains(id))
            .collect::<Vec<_>>();
        let mut source = original.clone();
        source.set_inputs(group.input_values.clone());
        source.set_outputs(group.output_values.clone());
        source.remove_nodes(&outside);
        let admitted = optimize(&source, metadata, provider, entries, exclusions)
            .is_ok_and(|graph| admit(&source, &graph, provider, entries, exclusions).is_ok());
        if admitted {
            result.push(group);
        } else {
            result.extend(group_owners.into_iter().map(|index| claims[index].clone()));
        }
    }
    result
}

pub(super) fn excludes_source(
    node: &nxrt_ir::Node,
    graph: &Graph,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> bool {
    ep::excludes_schema_revision(exclusions, node)
        || ep::exceeded_ort_schema_max(node, graph.effective_opset(node).unwrap_or(0)).is_some()
        || !ep::plugin_bitshift_is_admissible(node, graph, entries)
}

/// Check the ordinary Device runner's port contract. Return whether the
/// region needs per-invocation shape resolution.
fn device_region_symbolic_ports(source: &Graph) -> Option<bool> {
    let shape = |id| {
        let value = source.try_value(id)?;
        value.tensor_dtype().filter(|dtype| dtype.bit_size() != 0)?;
        let dims = value.tensor_shape()?;
        (!dims.contains(&nxrt_ir::Dim::Static(0))).then_some(dims.as_slice())
    };
    let mut input_symbols = HashSet::new();
    for &id in source.inputs() {
        input_symbols.extend(shape(id)?.iter().filter_map(|dim| match *dim {
            nxrt_ir::Dim::Symbolic(symbol) => Some(symbol),
            nxrt_ir::Dim::Static(_) => None,
        }));
    }
    for &id in source.outputs() {
        for dim in shape(id)? {
            if let nxrt_ir::Dim::Symbolic(symbol) = dim
                && !input_symbols.contains(symbol)
            {
                return None;
            }
        }
    }
    Some(!input_symbols.is_empty())
}

/// Admit a provider-lowered Device region using the ordinary routed runner,
/// with exact, unchanged ownership of source initializers.
pub(super) fn lower_device_region(
    source: &Graph,
    owned: &[ValueId],
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Option<Graph>, String> {
    if source.nodes().is_empty()
        || !source.subgraphs().is_empty()
        || source.initializers().len() != owned.len()
        || !source.sparse_initializers().is_empty()
        || source.nodes().values().any(|node| {
            node.has_runtime_artifact() || excludes_source(node, source, entries, exclusions)
        })
        || source
            .outputs()
            .iter()
            .any(|&value| source.value(value).producer().is_none())
        || source
            .inputs()
            .iter()
            .any(|&value| source.value(value).consumers().nodes().is_empty())
    {
        return Ok(None);
    }
    let Some(symbolic) = device_region_symbolic_ports(source) else {
        return Ok(None);
    };
    let governed = Some(GovernedRegion { owned, symbolic });

    let proposal = match provider.lower_closed_region(source) {
        Err(error @ OptimizerError::ProviderOperationFailed { .. }) => {
            return Err(error.to_string());
        }
        proposal => proposal,
    };
    let result = proposal
        .map_err(|error| error.to_string())
        .and_then(|candidate| {
            let Some(candidate) = candidate else {
                return Ok(None);
            };
            candidate
                .validate()
                .map_err(|errors| format!("invalid lowered IR: {errors:?}"))?;
            let candidate =
                match optimize_routed(
                    &candidate, &HashMap::new(), provider, entries, exclusions, governed,
                )? {
                    Cow::Borrowed(_) => candidate,
                    Cow::Owned(optimized) => optimized,
                };
            if candidate.initializers().values().any(|weight| {
                matches!(weight, nxrt_ir::WeightRef::Inline(tensor) if tensor.data.is_empty())
            }) {
                return Err("the configured Device runner cannot bind empty private literals".into());
            }
            admit_partition(source, &candidate, provider, entries, exclusions, governed)?;
            for node in candidate.nodes().values() {
                if let Some(Err(reason)) = ep::verified_owned_packed_call(node, &candidate, owned) {
                    return Err(format!("lowered packed call '{}': {reason}", node.name));
                }
            }
            if source
                .inputs()
                .iter()
                .chain(source.outputs())
                .any(|&value| source.value(value).layout != candidate.value(value).layout)
            {
                return Err("lowering changes the committed Device boundary layout".into());
            }
            Ok(Some(candidate))
        });
    match result {
        Ok(candidate) => Ok(candidate),
        Err(reason) => {
            if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
                let mut span = trace.span("plugin.compile_rewrite", "lower_device_region");
                span.set_args(Args::new().with("accepted", false).with("reason", reason));
            }
            Ok(None)
        }
    }
}

pub(super) fn admit(
    original: &Graph,
    candidate: &Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<(), String> {
    admit_partition(original, candidate, provider, entries, exclusions, None)
}

fn admit_partition(
    original: &Graph,
    candidate: &Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    governed: Option<GovernedRegion<'_>>,
) -> Result<(), String> {
    if original.inputs() != candidate.inputs() || original.outputs() != candidate.outputs() {
        return Err("rewrite changes the committed ORT input/output boundary".into());
    }
    for &value in original.inputs().iter().chain(original.outputs()) {
        let before = original.value(value);
        let after = candidate.value(value);
        if before.dtype() != after.dtype()
            || before.shape() != after.shape()
            || before.declared_type != after.declared_type
        {
            return Err(format!(
                "rewrite changes ORT boundary value {value:?}'s declared type or shape"
            ));
        }
    }
    let owned = governed.map_or(&[][..], |region| region.owned);
    let symbolic_device = governed.is_some_and(|region| region.symbolic);
    let weights = crate::weights::WeightPlan::for_device_region(original, candidate, owned)?;
    // The governed factory binds its literals with the sealed upload API, not
    // the ordinary plugin's raw Host-to-Device copier.
    if governed.is_none()
        && !weights.slots.is_empty()
        && !provider.device_id().is_host_accessible()
        && provider.host_to_device_copier().is_none()
    {
        return Err("fusion weights require the provider's synchronous host-to-device upload capability; retain the original computation until the provider supplies it".into());
    }
    let graph_kernels = admit_routed(
        candidate,
        &weights.slots,
        provider,
        entries,
        exclusions,
        symbolic_device,
    )?;
    if (symbolic_device || !owned.is_empty()) && !graph_kernels.is_empty() {
        return Err(
            "graph kernels with symbolic ports or source initializers require a separate Device compilation contract"
                .into(),
        );
    }
    Ok(())
}

fn admit_routed(
    candidate: &Graph,
    slots: &HashMap<ValueId, usize>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    symbolic_device: bool,
) -> Result<HashSet<NodeId>, String> {
    if candidate.num_nodes() == 0 {
        return Err("rewrite requires forwarding boundary values without a compiled kernel".into());
    }
    let cache = GraphViewCache::build(candidate)
        .map_err(|error| format!("rewrite graph cache: {error}"))?;
    let view = GraphView::new(candidate, &cache);
    ep::build_subgraph_routing(&view, candidate, slots)
        .ok_or("rewrite has an operand outside the original boundary and prior node outputs")?;
    let mut graph_kernels = HashSet::new();
    let claims = ep::query_plugin_capabilities(
        &view,
        provider,
        entries,
        exclusions,
        |index, graph_kernel| {
            let node = view.node(index);
            if ep::exceeded_ort_schema_max(node, candidate.effective_opset(node).unwrap_or(0))
                .is_some()
                || !ep::node_passes_dtype_filter(node, candidate, entries)
                || node
                    .output_values()
                    .any(|value| candidate.value(value).dtype() == nxrt_ir::DataType::Undefined)
            {
                return false;
            }
            if graph_kernel {
                if provider.executor_kernel_scope(node) == ExecutorKernelScope::Required {
                    return false;
                }
                graph_kernels.insert(node.id());
                return true;
            }
            let shapes = node
                .inputs()
                .iter()
                .map(|input| {
                    input
                        .map(|value| {
                            candidate
                                .value(value)
                                .shape()
                                .iter()
                                .map(|dimension| dimension.as_static())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>();
            let strategy = ShapeInference::for_graph_node(
                node,
                candidate,
                None,
                &shapes,
                node.outputs().len(),
            );
            let has_input = |slot| node.inputs().get(slot).is_some_and(Option::is_some);
            let unproven_symbolic_output = symbolic_device
                && match strategy {
                    ShapeInference::KernelSizedOutputs
                    | ShapeInference::TopK { legacy_k: None, .. }
                    | ShapeInference::GroupQueryAttention { .. } => true,
                    ShapeInference::Pad(_) => has_input(1) || has_input(3),
                    ShapeInference::Split(_) => has_input(1),
                    _ => false,
                };
            !unproven_symbolic_output
                && !matches!(strategy, ShapeInference::Declined { .. })
                && (provider.device_type() == nxrt_ir::DeviceType::Cpu
                    || !ep::shape_inference_reads_runtime_values(&strategy, node))
        },
    )
    .map_err(|error| format!("rewrite capability query: {error}"))?;
    let covered: HashSet<_> = claims
        .into_iter()
        .flat_map(|claim| claim.node_ids)
        .collect();
    for (id, node) in candidate.nodes().iter() {
        if !covered.contains(&id) {
            return Err(format!(
                "rewrite node #{} ('{}::{}') is not executable by this ORT plugin",
                id.0,
                node.domain(),
                node.op_type
            ));
        }
    }
    Ok(graph_kernels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DeviceBuffer, EpConfig, EpError, Fence, Kernel, KernelMatch};
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Mutex;

    #[test]
    fn device_region_ports_require_input_bound_symbols_and_nonempty_static_axes() {
        use nxrt_ir::Dim;
        let mut graph = Graph::new();
        let rows = graph.intern_symbol("rows");
        let independent = graph.intern_symbol("independent");
        let input = graph.create_value(DataType::Float32, vec![Dim::Symbolic(rows)]);
        let valid =
            graph.create_value(DataType::Float32, vec![Dim::Static(1), Dim::Symbolic(rows)]);
        let unknown = graph.create_value(DataType::Float32, vec![Dim::Symbolic(independent)]);
        let empty = graph.create_value(DataType::Float32, static_shape([0]));
        graph.add_input(input);
        graph.set_outputs(vec![valid]);
        assert_eq!(device_region_symbolic_ports(&graph), Some(true));
        graph.set_outputs(vec![unknown]);
        assert_eq!(device_region_symbolic_ports(&graph), None);
        graph.set_outputs(vec![empty]);
        assert_eq!(device_region_symbolic_ports(&graph), None);
    }

    #[test]
    fn verified_packed_members_require_exact_declarations_and_final_routes() {
        use crate::compute::{NodeInputSource, SubgraphRouting};
        use crate::graph_reader::BorrowedWeight;
        use nxrt_ir::gguf_functions;

        let body = gguf_functions::packed_mul_mat(nxrt_ir::dequantize_packed::Format::Q8_0, 1, 32)
            .unwrap();
        let tag = std::num::NonZeroU8::new(gguf_functions::verify_tag(&body).unwrap());
        let mut source = Graph::new();
        source.ensure_opset_import(&body.domain, gguf_functions::VERSION as u64);
        let x = source.create_value(DataType::Float32, static_shape([1, 32]));
        source.set_inputs(vec![x]);
        let bytes = [0; 34];
        let (mut output, mut declared) = (Vec::new(), Vec::new());
        for i in 0..2 {
            let w = source.create_value(DataType::Uint8, static_shape([34]));
            source.set_initializer(
                w,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![34], bytes.to_vec()).into(),
                ),
            );
            let y = source.create_value(DataType::Float32, static_shape([1, 1]));
            let mut node = Node::new(NodeId(0), &body.name, vec![Some(x), Some(w)], vec![y]);
            node.set_domain(&body.domain);
            node.overload.clone_from(&body.overload);
            node.set_verified_function_specialization(tag);
            let function = nxrt_ir::ModelFunctionKey::from_node(&node);
            let node = source.insert_node(node);
            declared.push(PackedRewriteMember {
                node,
                function,
                operands: [x, w],
                result: y,
                replacement_weight_input: i + 1,
            });
            output.push(y);
        }
        source.set_outputs(output.clone());
        let owned = [declared[0].operands[1], declared[1].operands[1]];
        let ids = declared
            .iter()
            .map(|member| member.node)
            .collect::<Vec<_>>();
        let mut replacement = Node::new(
            ids[1],
            "PackedProofProbe",
            vec![Some(x), Some(owned[0]), Some(owned[1])],
            output,
        );
        replacement.set_domain("pkg.nxrt._private.test");
        replacement.version = Some(1);
        let mut proposal = ClosedReplacement {
            source_nodes: ids.clone(),
            replacement,
        };
        let matcher = MatchSession::new(&source).unwrap();
        let region = closed_region(
            &matcher,
            &source,
            &ids,
            &HashSet::new(),
            &proposal,
            |_, _| false,
        )
        .unwrap();
        let prove = |proposal: &ClosedReplacement, declared: &[_], owned: &[_]| {
            verified_packed_members(&source, proposal, &region, declared, owned)
        };
        assert!(prove(&proposal, &[], &owned).is_none());
        assert!(prove(&proposal, &declared[..1], &owned).is_none());
        assert!(prove(&proposal, &declared, &owned[..1]).is_none());
        let repeated = vec![declared[0].clone(), declared[0].clone()];
        assert!(prove(&proposal, &repeated, &owned).is_none());
        let mut wrong = declared.clone();
        wrong[0].operands.swap(0, 1);
        assert!(prove(&proposal, &wrong, &owned).is_none());
        proposal
            .replacement
            .set_inputs(vec![Some(x), Some(owned[1]), Some(owned[0])]);
        assert!(prove(&proposal, &declared, &owned).is_none());
        proposal
            .replacement
            .set_inputs(vec![Some(x), Some(owned[0]), Some(owned[1])]);
        proposal.replacement.set_domain("");
        assert!(prove(&proposal, &declared, &owned).is_none());
        proposal.replacement.set_domain("pkg.nxrt._private.test");
        let proved = prove(&proposal, &declared, &owned).unwrap();
        assert!(check_packed_routes(&proved, &HashSet::new()).is_err());
        check_packed_routes(&proved, &HashSet::from([proposal.replacement.id()])).unwrap();
        let mut rewritten = source.clone();
        apply_replacement(&mut rewritten, proposal.replacement, &region.members, 1);
        let weights = owned
            .into_iter()
            .rev()
            .map(|id| BorrowedWeight {
                id,
                dtype: DataType::Uint8,
                dims: vec![34],
                bytes: &bytes,
            })
            .collect::<Vec<_>>();
        let check = |graph: &Graph, weights: &[_]| {
            proved[0].verify_compile(graph, &rewritten, &owned, weights)
        };
        assert_eq!(check(&source, &weights).unwrap(), 1);
        assert!(check(&source, &weights[..1]).is_err());
        let short = [BorrowedWeight {
            id: owned[0],
            dtype: DataType::Uint8,
            dims: vec![34],
            bytes: &bytes[..33],
        }];
        assert!(check(&source, &short).is_err());
        let mut changed = source.clone();
        changed
            .node_mut(ids[0])
            .set_verified_function_specialization(None);
        assert!(check(&changed, &weights).is_err());
        changed
            .node_mut(ids[0])
            .set_verified_function_specialization(tag);
        changed.node_mut(ids[0]).set_overload("q8_0__01__32");
        assert!(check(&changed, &weights).is_err());
        let mut stale = declared[0].clone();
        stale.function = nxrt_ir::ModelFunctionKey::from_node(changed.node(ids[0]));
        assert!(
            VerifiedPackedBinding::prove(&changed, rewritten.node(ids[1]), &stale, &owned)
                .is_none()
        );
        changed = source.clone();
        changed.set_inputs(vec![x, owned[0]]);
        assert!(check(&changed, &weights).is_err());
        let mut routing = SubgraphRouting {
            input_sources: vec![vec![
                NodeInputSource::Ort(0),
                NodeInputSource::Weight(1),
                NodeInputSource::Weight(0),
            ]],
            output_sinks: Vec::new(),
            num_intermediate_buffers: 0,
        };
        assert!(proved[0].verify_route(&routing, 0, 1).is_ok());
        routing.input_sources[0].swap(1, 2);
        assert!(proved[0].verify_route(&routing, 0, 1).is_err());
    }

    #[derive(Clone, Copy)]
    enum Proposal {
        Valid,
        ForeignRoot,
        ForeignWeight,
        DropWeight,
        TransplantedProof,
        OptionalProof,
        ChangedProofBindings,
        OverloadedReplacement,
    }

    struct ProbeProof {
        node: NodeId,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
    }

    impl ProbeProof {
        fn matches(graph: &Graph, node: &Node) -> bool {
            graph.owns_required_runtime_artifact(node)
                && node.runtime_artifact::<Self>().is_some_and(|proof| {
                    proof.node == node.id()
                        && proof.inputs == node.inputs()
                        && proof.outputs == node.outputs()
                })
        }
    }

    impl OptimizationPass for Proposal {
        fn name(&self) -> &str {
            "device-closed-rewrite-test"
        }

        fn run(&self, _: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
            panic!("Device rewrites may not run arbitrary graph passes")
        }

        fn closed_replacements(
            &self,
            graph: &Graph,
        ) -> nxrt_ir::graph_rewrite::Result<Vec<ClosedReplacement>> {
            let order: Vec<_> = graph
                .topological_order()
                .unwrap()
                .into_iter()
                .filter(|&id| graph.node(id).op_type != "Add")
                .collect();
            let [unsqueeze, mul, ..] = order[..] else {
                return Ok(Vec::new());
            };
            let [x, Some(axes)] = graph.node(unsqueeze).inputs()[..] else {
                return Ok(Vec::new());
            };
            let Some(WeightRef::Inline(axes)) = graph.initializers().get(&axes) else {
                return Ok(Vec::new());
            };
            if axes.data.as_ref() != (-1_i64).to_le_bytes() {
                return Ok(Vec::new());
            }
            let weight = graph.node(mul).inputs()[1].unwrap();
            assert!(matches!(
                graph.initializers()[&weight],
                WeightRef::Unresolved { .. }
            ));
            let rhs = match *self {
                Self::ForeignWeight => graph.values().iter().find_map(|(id, info)| {
                    (info.name.as_deref() == Some("other-weight")).then_some(id)
                }),
                Self::DropWeight => x,
                _ => Some(weight),
            };
            let root = match *self {
                Self::ForeignRoot => NodeId(999),
                _ => mul,
            };
            let mut fused = Node::new(
                root,
                "TwoOutputs",
                vec![x, rhs],
                graph.outputs()[..2].iter().rev().copied().collect(),
            );
            fused.set_domain("pkg.nxrt._private.test");
            fused.version = Some(1);
            if matches!(self, Self::OverloadedReplacement) {
                fused.overload = "probe".into();
            }
            let proof = Arc::new(ProbeProof {
                node: root,
                inputs: fused.inputs().into(),
                outputs: fused.outputs().into(),
            });
            if matches!(self, Self::OptionalProof) {
                fused.set_runtime_artifact(proof);
            } else {
                fused.set_required_runtime_artifact(proof);
            }
            if matches!(self, Self::TransplantedProof) {
                let mut issuer = graph.clone();
                apply_replacement(&mut issuer, fused, &order, 1);
                assert!(ProbeProof::matches(&issuer, issuer.node(root)));
                fused = issuer.node(root).clone();
            } else if matches!(self, Self::ChangedProofBindings) {
                fused.set_inputs(fused.inputs().iter().rev().copied().collect());
            }
            Ok(vec![ClosedReplacement {
                source_nodes: order,
                replacement: fused,
            }])
        }
    }

    struct DeviceRewriteProbe {
        inner: nxrt_ep_cpu::CpuExecutionProvider,
        proposal: Proposal,
        fail_upload: bool,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    fn probe_supports_sibling(node: &Node) -> bool {
        node.is_default_domain()
            && node.op_type == "Add"
            && node.overload == "probe"
            && node.verified_function_specialization().is_some()
    }

    impl ExecutionProvider for DeviceRewriteProbe {
        fn name(&self) -> &str {
            "device-rewrite-probe"
        }
        fn device_type(&self) -> nxrt_ir::DeviceType {
            self.inner.device_type()
        }
        fn device_id(&self) -> nxrt_ir::DeviceId {
            self.inner.device_id()
        }
        fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
            self.inner.initialize(config)
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            self.inner.shutdown()
        }
        fn allocate(&self, bytes: usize, align: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
            self.inner.allocate(bytes, align)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            self.sync()?;
            self.events.lock().unwrap().push("release");
            self.inner.deallocate(buffer)
        }
        fn copy(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.inner.copy(src, dst, bytes)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            self.inner.copy_async(src, dst, bytes)
        }
        fn copy_from_host_at(
            &self,
            src: &[u8],
            dst: &mut DeviceBuffer,
            offset: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.events.lock().unwrap().push("upload");
            if self.fail_upload && offset != 0 {
                return Err(EpError::KernelFailed("injected upload failure".into()));
            }
            self.inner.copy_from_host_at(src, dst, offset)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            self.events.lock().unwrap().push("fence");
            self.inner.sync()
        }
        fn supports_op(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[nxrt_ir::Shape],
            dtypes: &[DataType],
            layouts: &[nxrt_ir::TensorLayout],
        ) -> KernelMatch {
            if probe_supports_sibling(node) {
                self.inner.supports_op(node, opset, shapes, dtypes, layouts)
            } else {
                KernelMatch::unsupported(
                    "probe supports only its verified Add and private graph kernel",
                )
            }
        }
        fn get_kernel(
            &self,
            node: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            if probe_supports_sibling(node) {
                return self.inner.get_kernel(node, shapes, opset);
            }
            Err(EpError::KernelFailed(
                "probe does not compile this leaf kernel".into(),
            ))
        }
        fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
            Ok(graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "TwoOutputs" && ProbeProof::matches(graph, node))
                .map(Node::id)
                .collect())
        }
        fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
            vec![Box::new(self.proposal)]
        }
    }

    fn device_rewrite_fixture() -> (Graph, [ValueId; 2], HashMap<String, Arc<TensorData>>) {
        let mut source = Graph::new();
        source.set_opset_import("", 29);
        let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
        source.add_input(x);
        let weight = source.create_named_value("weight", DataType::Float32, static_shape([2]));
        let axes = source.create_named_value("axes", DataType::Int64, static_shape([1]));
        let other = source.create_named_value("other-weight", DataType::Float32, static_shape([2]));
        for (id, dtype, dims) in [
            (weight, DataType::Float32, vec![2]),
            (axes, DataType::Int64, vec![1]),
            (other, DataType::Float32, vec![2]),
        ] {
            source.set_initializer(id, WeightRef::Unresolved { dtype, dims });
        }
        let broadcast =
            source.create_named_value("broadcast", DataType::Float32, static_shape([2, 1]));
        let angles = source.create_named_value("angles", DataType::Float32, static_shape([2, 2]));
        let mut unsqueeze = Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(x), Some(axes)],
            vec![broadcast],
        );
        unsqueeze.version = Some(13);
        source.insert_node(unsqueeze);
        let mut mul = Node::new(
            NodeId(0),
            "Mul",
            vec![Some(broadcast), Some(weight)],
            vec![angles],
        );
        mul.version = Some(14);
        source.insert_node(mul);
        for op in ["Sin", "Cos"] {
            let output = source.create_named_value(op, DataType::Float32, static_shape([2, 2]));
            source.add_output(output);
            let mut node = Node::new(NodeId(0), op, vec![Some(angles)], vec![output]);
            node.version = Some(7);
            source.insert_node(node);
        }
        let metadata = HashMap::from([(
            "axes".into(),
            Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                (-1_i64).to_le_bytes().to_vec(),
            )),
        )]);
        (source, [axes, weight], metadata)
    }

    #[cfg(feature = "fusion-ablation")]
    #[test]
    fn device_rewrite_reports_only_admitted_calls_in_published_batches() {
        use nxrt_optimizer::ablation::{Ablation, Diagnostics, Fusion};
        const RULE: Fusion = Fusion::new("probe", "device-closed-rewrite-test", "private", None);
        static RULES: [Fusion; 1] = [RULE];
        static DIAGNOSTICS: Diagnostics = Diagnostics::new(|| vec![RULE], &RULES);
        let options = r#"{"id":31,"disabled":[]}"#;
        let (registration, policy) = DIAGNOSTICS.register(options).unwrap();
        assert!(DIAGNOSTICS.register(options).is_err());
        let (_other, disabled) = DIAGNOSTICS
            .register(r#"{"id":32,"disabled":[["probe","device-closed-rewrite-test"]]}"#)
            .unwrap();
        let (source, owned, metadata) = device_rewrite_fixture();
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let plan = |probe: &DeviceRewriteProbe, stage: &Ablation| {
            device_initializer_rewrite(
                &source,
                &metadata,
                &HashMap::new(),
                &owned,
                probe,
                &[],
                &[],
                Some(stage),
            )
            .unwrap()
        };
        // Capability, repeated probes and a batch abandoned after an earlier
        // successful partition must leave the live report untouched.
        for _ in 0..2 {
            assert!(plan(&probe, &policy.staged()).is_some());
        }
        {
            let pending = policy.staged();
            plan(&probe, &pending).unwrap().stage_changes(&pending);
            assert_eq!(pending.snapshot()[&RULE].changed, 1);
        }
        assert!(policy.snapshot().is_empty());
        let off = disabled.staged();
        assert!(plan(&probe, &off).is_none());
        disabled.publish(off);
        let counts = &disabled.snapshot()[&RULE];
        assert_eq!(
            (counts.skipped, counts.proposals, counts.changed),
            (1, 0, 0)
        );
        let pending = policy.staged();
        probe.proposal = Proposal::ForeignRoot;
        assert!(plan(&probe, &pending).is_none());
        probe.proposal = Proposal::Valid;
        let admitted = plan(&probe, &pending).unwrap();
        admitted.stage_changes(&pending);
        assert!(policy.snapshot().is_empty());
        policy.publish(pending);
        let counts = &policy.snapshot()[&RULE];
        assert_eq!(
            (counts.skipped, counts.proposals, counts.changed),
            (0, 2, 1)
        );
        assert_eq!(disabled.snapshot()[&RULE].changed, 0);
        drop(registration);
        assert!(DIAGNOSTICS.payload(31).is_none());
        assert!(DIAGNOSTICS.payload(32).is_some());
    }

    #[test]
    fn device_rewrite_preserves_verified_and_routable_overloaded_sibling() {
        use crate::compute::NodeInputSource;
        use nxrt_ir::ModelFunctionKey;

        let (mut original, owned, metadata) = device_rewrite_fixture();
        let x = original.inputs()[0];
        let extra_weight = original
            .values()
            .iter()
            .find_map(|(id, info)| (info.name.as_deref() == Some("other-weight")).then_some(id))
            .unwrap();
        let sibling_output =
            original.create_named_value("sibling", DataType::Float32, static_shape([2]));
        original.add_output(sibling_output);
        let mut sibling = Node::new(
            NodeId(0),
            "Add",
            vec![Some(extra_weight), Some(x)],
            vec![sibling_output],
        );
        sibling.overload = "probe".into();
        sibling.version = Some(14);
        // Simulate the specialization attestation supplied by the Native
        // host projection, without relying on a concrete function catalog.
        let tag = std::num::NonZeroU8::new(1);
        sibling.set_verified_function_specialization(tag);
        let sibling_id = original.insert_node(sibling);
        let all_owned = [owned[0], owned[1], extra_weight];
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let plan = |source: &Graph, owned: &[ValueId], probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(
                source,
                &metadata,
                &HashMap::new(),
                owned,
                probe,
                &[],
                &[],
                #[cfg(feature = "fusion-ablation")]
                None,
            )
            .unwrap()
        };
        let rewrite = plan(&original, &all_owned, &probe).expect("verified ordinary sibling");
        assert_eq!(rewrite.graph.num_nodes(), 2);
        assert!(!rewrite.graph_kernels.contains(&sibling_id));
        let sibling = rewrite.graph.node(sibling_id);
        assert_eq!(
            ModelFunctionKey::from_node(sibling),
            ModelFunctionKey::from_node(original.node(sibling_id)),
        );
        assert_eq!(sibling.verified_function_specialization(), tag);
        assert_eq!(sibling.inputs(), [Some(extra_weight), Some(x)]);
        assert_eq!(sibling.outputs(), [Some(sibling_output)]);
        assert_eq!(
            rewrite.graph.initializers()[&extra_weight],
            original.initializers()[&extra_weight]
        );
        let cache = GraphViewCache::build(&rewrite.graph).unwrap();
        let view = GraphView::new(&rewrite.graph, &cache);
        let slots = HashMap::from([(owned[0], 0), (owned[1], 1), (extra_weight, 2)]);
        let routing = ep::build_subgraph_routing(&view, &rewrite.graph, &slots).unwrap();
        let sibling_index = view
            .nodes()
            .position(|idx| view.node_id(idx) == sibling_id)
            .unwrap();
        assert!(matches!(
            routing.input_sources[sibling_index].as_slice(),
            [NodeInputSource::Weight(2), NodeInputSource::Ort(0)]
        ));
        assert!(probe.get_kernel(sibling, &[vec![2], vec![2]], 14).is_ok());

        assert!(
            plan(&original, &owned, &probe).is_none(),
            "initializer backing is required"
        );
        let mut unverified = original.clone();
        unverified
            .node_mut(sibling_id)
            .set_verified_function_specialization(None);
        assert!(plan(&unverified, &all_owned, &probe).is_none());
        let mut unsupported = original.clone();
        unsupported.node_mut(sibling_id).set_overload("unsupported");
        assert!(plan(&unsupported, &all_owned, &probe).is_none());
        let mut overloaded_member = original.clone();
        let root = original
            .nodes()
            .iter()
            .find_map(|(id, node)| (node.op_type == "Mul").then_some(id))
            .unwrap();
        let mut root = overloaded_member.node_mut(root);
        root.set_overload("probe");
        root.set_verified_function_specialization(tag);
        assert!(plan(&overloaded_member, &all_owned, &probe).is_none());
        probe.proposal = Proposal::OverloadedReplacement;
        assert!(plan(&original, &all_owned, &probe).is_none());
    }

    #[test]
    fn device_rewrite_replays_on_source_and_routes_only_original_weight_storage() {
        use crate::compute::{NodeInputSource, NodeOutputSink};
        use crate::factory::DeviceInitializerOwnership;
        use crate::graph_reader::BorrowedWeight;
        use crate::weights::BoundWeights;

        let (source, owned, metadata) = device_rewrite_fixture();
        for fail_upload in [false, true] {
            let events = Arc::new(Mutex::new(Vec::new()));
            let probe = DeviceRewriteProbe {
                inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                proposal: Proposal::Valid,
                fail_upload,
                events: events.clone(),
            };
            let provider = ep::EpHandle::Shared(Arc::new(Mutex::new(Box::new(probe))));
            let plan = |source: &Graph| {
                provider.with(|probe| {
                    device_initializer_rewrite(
                        source,
                        &metadata,
                        &HashMap::new(),
                        &owned,
                        probe,
                        &[],
                        &[],
                        #[cfg(feature = "fusion-ablation")]
                        None,
                    )
                    .unwrap()
                    .expect("device rewrite admitted in both phases")
                })
            };
            assert_eq!(plan(&source).graph.num_nodes(), 1);
            let claim = whole_graph_claim(&source).unwrap().unwrap();
            assert_eq!(claim.node_ids.len(), 4, "claim publishes source nodes");
            let mut projected = source.clone();
            projected.set_outputs(claim.output_values);
            let DeviceRewrite {
                graph: compiled,
                graph_kernels,
                ..
            } = plan(&projected);
            assert_eq!(graph_kernels, compiled.nodes().keys().collect());
            assert!(ProbeProof::matches(
                &compiled,
                compiled.nodes().values().next().unwrap()
            ));
            let export = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&compiled));
            assert!(
                export
                    .unwrap_err()
                    .to_string()
                    .contains("requires a runtime-only artifact")
            );
            assert_eq!(compiled.inputs(), source.inputs());
            assert_eq!(compiled.outputs(), source.outputs());
            assert_eq!(
                compiled.initializers()[&owned[1]],
                source.initializers()[&owned[1]]
            );
            let mut slots = HashMap::new();
            let weights = {
                let axes = (-1_i64).to_ne_bytes();
                let weight = [1.5_f32.to_ne_bytes(), 2.5_f32.to_ne_bytes()].concat();
                BoundWeights::bind_partition_initializers(
                    &provider,
                    vec![
                        BorrowedWeight {
                            id: owned[1],
                            dtype: DataType::Float32,
                            dims: vec![2],
                            bytes: &weight,
                        },
                        BorrowedWeight {
                            id: owned[0],
                            dtype: DataType::Int64,
                            dims: vec![1],
                            bytes: &axes,
                        },
                    ],
                    &mut slots,
                    DeviceInitializerOwnership::Provider,
                )
            };
            if fail_upload {
                assert!(weights.err().unwrap().contains("injected upload failure"));
            } else {
                let weights = weights.unwrap();
                let cache = GraphViewCache::build(&compiled).unwrap();
                let view = GraphView::new(&compiled, &cache);
                let routing = ep::build_subgraph_routing(&view, &compiled, &slots).unwrap();
                let [NodeInputSource::Ort(0), NodeInputSource::Weight(slot)] =
                    routing.input_sources[0][..]
                else {
                    panic!("activation and original weight must keep distinct routes");
                };
                assert!(matches!(
                    routing.output_sinks[0][..],
                    [NodeOutputSink::Ort(1), NodeOutputSink::Ort(0)]
                ));
                assert!(routing.single_kernel_input_slots().is_none());
                assert_eq!((slot, slots[&owned[1]]), (0, 0));
                let weight = weights.view(slot).unwrap();
                assert_eq!(weight.shape, [2]);
                // The probe uses host storage, but the bytes are owned by the
                // compiled arena, after the upload's source went out of scope.
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(weight.data_ptr::<f32>(), 2) },
                    [1.5, 2.5]
                );
            }
            assert_eq!(
                *events.lock().unwrap(),
                ["upload", "upload", "fence", "release"]
            );
        }
    }

    #[test]
    fn device_rewrite_declines_escaping_regions_unproved_metadata_and_changed_weight_routes() {
        let (source, owned, metadata) = device_rewrite_fixture();
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let admit = |source: &Graph, metadata: &_, probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(
                source,
                metadata,
                &HashMap::new(),
                &owned,
                probe,
                &[],
                &[],
                #[cfg(feature = "fusion-ablation")]
                None,
            )
            .unwrap()
        };
        let mut escapes = source.clone();
        let unsqueeze = escapes.topological_order().unwrap()[0];
        escapes.add_output(escapes.node(unsqueeze).outputs()[0].unwrap());
        assert!(admit(&escapes, &metadata, &probe).is_none());
        assert!(admit(&source, &HashMap::new(), &probe).is_none());
        for proposal in [
            Proposal::ForeignRoot,
            Proposal::ForeignWeight,
            Proposal::DropWeight,
        ] {
            probe.proposal = proposal;
            assert!(admit(&source, &metadata, &probe).is_none());
        }
    }

    #[test]
    fn device_rewrite_declines_source_transplanted_optional_and_rebound_proofs() {
        let (source, owned, metadata) = device_rewrite_fixture();
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let admit = |source: &Graph, probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(
                source,
                &metadata,
                &HashMap::new(),
                &owned,
                probe,
                &[],
                &[],
                #[cfg(feature = "fusion-ablation")]
                None,
            )
            .unwrap()
        };
        for required in [false, true] {
            let mut source = source.clone();
            let root = source.topological_order().unwrap()[1];
            let mut node = source.node(root).clone();
            if required {
                node.set_required_runtime_artifact(Arc::new(()));
            } else {
                node.set_runtime_artifact(Arc::new(()));
            }
            source.replace_node(root, node);
            assert!(admit(&source, &probe).is_none());
        }
        for proposal in [
            Proposal::TransplantedProof,
            Proposal::OptionalProof,
            Proposal::ChangedProofBindings,
        ] {
            probe.proposal = proposal;
            assert!(admit(&source, &probe).is_none());
        }
    }

    fn silu_graph(expose_sigmoid: bool) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let unused = graph.create_named_value("unused", DataType::Float32, static_shape([3]));
        let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
        graph.add_input(unused);
        graph.add_input(x);
        let sigmoid = graph.create_value(DataType::Float32, static_shape([3]));
        let out = graph.create_value(DataType::Float32, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(x)],
            vec![sigmoid],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(sigmoid), Some(x)],
            vec![out],
        ));
        if expose_sigmoid {
            graph.add_output(sigmoid);
        }
        graph.add_output(out);
        graph
    }

    #[test]
    fn immutable_metadata_gets_an_internal_identity_without_changing_boundaries() {
        let mut graph = silu_graph(false);
        let x = graph.inputs()[1];
        let condition = graph.create_value(DataType::Bool, static_shape([]));
        graph.add_input(condition);
        let observed = graph.create_value(DataType::Float32, static_shape([3]));
        let owner = graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![observed],
        ));
        graph.add_output(observed);
        let mut body = Graph::new();
        let captured = body.create_named_value("x", DataType::Float32, static_shape([3]));
        let output = body.create_value(DataType::Float32, static_shape([3]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(captured)],
            vec![output],
        ));
        body.add_output(output);
        graph.set_subgraph(owner, "then_branch", body.clone());
        graph.set_subgraph(owner, "else_branch", body);
        let tensor = TensorData::from_raw(
            DataType::Float32,
            vec![3],
            [1f32, 2., 3.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let metadata = HashMap::from([("x".into(), Arc::new(tensor))]);
        let seeded = seed_metadata(&graph, &metadata);
        assert_eq!(seeded.inputs(), graph.inputs());
        assert_eq!(seeded.outputs(), graph.outputs());
        assert!(!seeded.is_constant_initializer(x));
        let (&alias, weight) = seeded.initializers().iter().next().unwrap();
        assert_ne!(alias, x);
        assert!(seeded.is_constant_initializer(alias));
        let WeightRef::Inline(weight) = weight else {
            panic!("owned metadata")
        };
        assert!(
            Arc::ptr_eq(weight, &metadata["x"]),
            "metadata seeding must retain the exact immutable descriptor and physical bytes"
        );
        assert!(seeded.uses(x).is_empty());
        assert_eq!(
            seeded.captured_inputs_by_node()[&owner],
            [x],
            "lexical capture names must retain the original boundary identity"
        );
        assert!(!graph.uses(x).is_empty(), "the ORT graph is immutable");
        assert!(seeded.validate().is_ok());
    }

    #[test]
    fn rejected_passes_do_not_publish_unadmitted_metadata_bindings() {
        let mut graph = silu_graph(false);
        for id in graph.nodes().keys().collect::<Vec<_>>() {
            graph.node_mut(id).set_op_type("NotRegistered");
        }
        let tensor = TensorData::from_raw(DataType::Float32, vec![3], vec![0; 12]);
        let metadata = HashMap::from([("x".into(), Arc::new(tensor))]);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &metadata, &provider, &[], &[]).unwrap();
        assert!(matches!(optimized, Cow::Borrowed(_)));
        assert!(optimized.initializers().is_empty());
    }

    #[test]
    fn adjacent_claims_merge_only_with_an_admitted_combined_boundary() {
        use nxrt_ep_api::EpId;
        use nxrt_ep_api::abi::SubgraphClaim;

        let mut graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let order = graph.topological_order().unwrap();
        let claims: Vec<_> = order
            .iter()
            .map(|&id| {
                let node = graph.node(id);
                SubgraphClaim {
                    ep_id: EpId(0),
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    meta_def: None,
                }
            })
            .collect();
        let merge = |graph: &Graph| {
            let cache = GraphViewCache::build(graph).unwrap();
            coalesce_validated_claims(
                &GraphView::new(graph, &cache),
                claims.clone(),
                &HashMap::new(),
                &provider,
                &[],
                &[],
            )
        };
        let merged = merge(&graph);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].node_ids, order);
        assert_eq!(merged[0].input_values, [graph.inputs()[1]]);
        assert_eq!(merged[0].output_values, graph.outputs());

        graph.node_mut(order[1]).set_op_type("NotRegistered");
        let unmerged = merge(&graph);
        assert_eq!(unmerged.len(), 2);
        assert_eq!(unmerged[0].node_ids, [order[0]]);
        assert_eq!(unmerged[1].node_ids, [order[1]]);
    }

    #[test]
    fn provider_passes_fuse_inside_the_committed_boundary() {
        let graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(graph.num_nodes(), 2, "the original partition is immutable");
        assert_eq!(optimized.num_nodes(), 1);
        assert_eq!(optimized.nodes().iter().next().unwrap().1.op_type, "Swish");
        assert_eq!(optimized.inputs(), graph.inputs());
        assert_eq!(optimized.outputs(), graph.outputs());
        let cache = GraphViewCache::build(&optimized).unwrap();
        let routing = ep::build_subgraph_routing(
            &GraphView::new(&optimized, &cache),
            &optimized,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(routing.single_kernel_input_slots(), Some(vec![Some(1)]));
    }

    #[test]
    fn provider_conv_bn_fusion_binds_generated_weights_and_keeps_output_identity() {
        use nxrt_ep_api::{
            TensorMut, TensorView,
            tensor::{DevicePtr, DevicePtrMut},
        };
        use std::sync::{Arc, Mutex};
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 2]));
        graph.add_input(x);
        let mut initializer = |dims: Vec<usize>, data: Vec<f32>| {
            let value = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        dims,
                        data.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                    .into(),
                ),
            );
            value
        };
        let w = initializer(vec![1, 1, 1, 1], vec![3.]);
        let scale = initializer(vec![1], vec![2.]);
        let bias = initializer(vec![1], vec![1.]);
        let mean = initializer(vec![1], vec![0.]);
        let variance = initializer(vec![1], vec![1.]);
        let intermediate = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 2]));
        let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, 1, 1, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w)],
            vec![intermediate],
        ));
        let mut bn = Node::new(
            NodeId(0),
            "BatchNormalization",
            vec![
                Some(intermediate),
                Some(scale),
                Some(bias),
                Some(mean),
                Some(variance),
            ],
            vec![y],
        );
        bn.attributes
            .insert("epsilon".into(), nxrt_ir::Attribute::Float(0.));
        graph.insert_node(bn);
        graph.add_output(y);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(optimized.num_nodes(), 1);
        assert_eq!(optimized.outputs(), [y]);
        assert_eq!(optimized.value(y).name.as_deref(), Some("Y"));
        let plan = crate::weights::WeightPlan::new(&graph, &optimized).unwrap();
        assert_eq!(
            plan.slots.len(),
            2,
            "retain only the folded weight and bias"
        );
        let cache = GraphViewCache::build(&optimized).unwrap();
        let routing = ep::build_subgraph_routing(
            &GraphView::new(&optimized, &cache),
            &optimized,
            &plan.slots,
        )
        .unwrap();
        assert!(matches!(
            routing.input_sources[0][1],
            crate::compute::NodeInputSource::Weight(_)
        ));
        let node = optimized.nodes().iter().next().unwrap().1;
        let weight = plan.slots[&node.inputs()[1].unwrap()];
        let bias = plan.slots[&node.inputs()[2].unwrap()];
        let mut kernel = provider
            .get_kernel(node, &[vec![1, 1, 1, 2], vec![1, 1, 1, 1], vec![1]], 17)
            .unwrap();
        kernel.set_constant_inputs(&[false, true, true]);
        let provider = ep::EpHandle::Shared(Arc::new(Mutex::new(Box::new(provider))));
        let weights = plan.bind(&provider).unwrap();
        drop(optimized);
        drop(graph);
        for values in [[-2f32, 3.], [4., -1.]] {
            let mut result = [0f32; 2];
            let input = TensorView::new(
                DevicePtr(values.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                nxrt_ir::DeviceId::cpu(),
            );
            let output = TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                nxrt_ir::DeviceId::cpu(),
            );
            kernel
                .execute(
                    &[
                        input,
                        weights.view(weight).unwrap(),
                        weights.view(bias).unwrap(),
                    ],
                    &mut [output],
                )
                .unwrap();
            assert_eq!(result, values.map(|x| 6. * x + 1.));
        }
    }

    #[test]
    fn composed_grouped_and_routed_passes_admit_the_complete_moe_region() {
        use nxrt_ir::dequantize_packed::Format;
        for formats in [
            [None, None],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
            [None, Some(Format::Q4_0)],
        ] {
            let fixture = nxrt_ort_testkit::routed_moe::fixture_banks(2, 32, 32, formats);
            let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
            let optimized = optimize(&fixture.graph, &HashMap::new(), &provider, &[], &[]).unwrap();
            assert_eq!(
                optimized.num_nodes(),
                1,
                "{formats:?}: the intermediate TopK must not prevent later whole-region fusion"
            );
            assert_eq!(
                optimized.nodes().values().next().unwrap().op_type,
                nxrt_ir::routed_moe::OP
            );
            let claim = rewritten_whole_graph_claim(
                &fixture.graph,
                &HashMap::new(),
                &HashMap::new(),
                &HashSet::new(),
                &provider,
                &[],
                &[],
            )
            .unwrap()
            .expect("closed supported rewrite");
            assert_eq!(claim.node_ids.len(), fixture.graph.num_nodes());
            assert_eq!(claim.output_values, fixture.graph.outputs());
        }
    }

    #[test]
    fn whole_rewrite_preserves_source_exclusions_and_observable_routes() {
        let fixture = nxrt_ort_testkit::routed_moe::fixture_banks(
            2,
            32,
            32,
            [Some(nxrt_ir::dequantize_packed::Format::Q4_0); 2],
        );
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        static EXCLUSIONS: &[ep::OperatorExclusion] = &[ep::OperatorExclusion {
            domain: "",
            op_type: "TopK",
            since_version: 0,
        }];
        assert!(
            rewritten_whole_graph_claim(
                &fixture.graph,
                &HashMap::new(),
                &HashMap::new(),
                &HashSet::new(),
                &provider,
                &[],
                EXCLUSIONS
            )
            .unwrap()
            .is_none()
        );
        let mut observable = fixture.graph.clone();
        observable.add_output(fixture.selected);
        let claim = rewritten_whole_graph_claim(
            &observable,
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            &provider,
            &[],
            &[],
        )
        .unwrap()
        .expect("an unrelated fusion can claim the complete region with visible routes");
        assert_eq!(claim.output_values, observable.outputs());
        let optimized = optimize(&observable, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(optimized.outputs(), observable.outputs());
        let route = observable
            .value(fixture.selected)
            .producer()
            .expect("the fixture selects routes through a Sub");
        assert_eq!(optimized.value(fixture.selected).producer(), Some(route));
        assert_eq!(optimized.node(route).op_type, "Sub");
        assert_eq!(
            optimized.node(route).inputs(),
            observable.node(route).inputs()
        );
    }

    #[test]
    fn externally_visible_intermediates_remain_available() {
        let graph = silu_graph(true);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(optimized.num_nodes(), 2);
        assert_eq!(optimized.outputs(), graph.outputs());
    }

    #[test]
    fn admission_rejects_boundary_and_kernel_changes_but_allows_new_weights() {
        let graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let mut candidate = graph.clone();
        let mut reversed = candidate.inputs().to_vec();
        reversed.reverse();
        candidate.set_inputs(reversed);
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("boundary")
        );
        let mut candidate = graph.clone();
        let weight = candidate.create_value(DataType::Float32, static_shape([1]));
        candidate.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], 1f32.to_le_bytes().to_vec())
                    .into(),
            ),
        );
        assert!(admit(&graph, &candidate, &provider, &[], &[]).is_ok());
        let mut candidate = graph.clone();
        let node = candidate.nodes().keys().next().unwrap();
        candidate.node_mut(node).set_op_type("NotRegistered");
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("NotRegistered")
        );
    }

    #[test]
    fn rewritten_whole_graph_claim_seeds_constant_initializer_metadata_before_whole_partition_admission()
     {
        struct ReshapeWholeProvider {
            inner: nxrt_ep_cpu::CpuExecutionProvider,
        }
        impl ExecutionProvider for ReshapeWholeProvider {
            fn name(&self) -> &str {
                "reshape-whole-probe"
            }
            fn device_type(&self) -> nxrt_ir::DeviceType {
                self.inner.device_type()
            }
            fn device_id(&self) -> nxrt_ir::DeviceId {
                self.inner.device_id()
            }
            fn initialize(&mut self, config: &nxrt_ep_api::EpConfig) -> nxrt_ep_api::Result<()> {
                self.inner.initialize(config)
            }
            fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
                self.inner.shutdown()
            }
            fn allocate(
                &self,
                size: usize,
                alignment: usize,
            ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceBuffer> {
                self.inner.allocate(size, alignment)
            }
            fn deallocate(&self, buffer: nxrt_ep_api::DeviceBuffer) -> nxrt_ep_api::Result<()> {
                self.inner.deallocate(buffer)
            }
            fn copy(
                &self,
                src: &nxrt_ep_api::DeviceBuffer,
                dst: &mut nxrt_ep_api::DeviceBuffer,
                bytes: usize,
            ) -> nxrt_ep_api::Result<()> {
                self.inner.copy(src, dst, bytes)
            }
            fn copy_async(
                &self,
                src: &nxrt_ep_api::DeviceBuffer,
                dst: &mut nxrt_ep_api::DeviceBuffer,
                bytes: usize,
            ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
                self.inner.copy_async(src, dst, bytes)
            }
            fn sync(&self) -> nxrt_ep_api::Result<()> {
                self.inner.sync()
            }
            fn supports_op(
                &self,
                node: &nxrt_ir::Node,
                opset: u64,
                shapes: &[nxrt_ir::Shape],
                dtypes: &[DataType],
                layouts: &[nxrt_ir::TensorLayout],
            ) -> nxrt_ep_api::KernelMatch {
                self.inner.supports_op(node, opset, shapes, dtypes, layouts)
            }
            fn get_kernel(
                &self,
                node: &nxrt_ir::Node,
                shapes: &[Vec<usize>],
                opset: u64,
            ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
                self.inner.get_kernel(node, shapes, opset)
            }
            fn admits_whole_partition(
                &self,
                graph: &Graph,
                _weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
            ) -> bool {
                graph.nodes().values().all(|node| {
                    node.op_type != "Reshape"
                        || node
                            .inputs()
                            .get(1)
                            .copied()
                            .flatten()
                            .is_some_and(|id| graph.is_constant_initializer(id))
                })
            }
        }

        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import("", 21);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let shape = graph.create_named_value("target_shape", DataType::Int64, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4, 2]));
        graph.add_input(x);
        graph.add_output(y);
        graph.set_initializer(
            shape,
            WeightRef::Unresolved {
                dtype: DataType::Int64,
                dims: vec![2],
            },
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(x), Some(shape)],
            vec![y],
        ));
        let shape_tensor = Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [4_i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
        ));
        let metadata = HashMap::from([("target_shape".to_string(), shape_tensor)]);
        let constants = HashSet::from(["target_shape".to_string()]);
        let provider = ReshapeWholeProvider {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
        };

        let claim = rewritten_whole_graph_claim(
            &graph,
            &HashMap::new(),
            &metadata,
            &constants,
            &provider,
            &[],
            &[],
        )
        .unwrap()
        .expect("seeded constant initializer shape must pass admits_whole_partition");
        assert_eq!(claim.node_ids.len(), 1);
        assert_eq!(claim.output_values, vec![y]);

        // Without metadata proving target_shape is constant, admission must decline.
        assert!(
            rewritten_whole_graph_claim(
                &graph,
                &HashMap::new(),
                &HashMap::new(),
                &constants,
                &provider,
                &[],
                &[]
            )
            .unwrap()
            .is_none()
        );
    }
}
