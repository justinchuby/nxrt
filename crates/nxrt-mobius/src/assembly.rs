//! Validate portable model products after graph construction and source admission.
//! Owners are supplied by the caller; assembly never opens a file or runs a graph.
mod opaque;
pub mod program;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::{Attribute, DataType, Dim, Graph, TensorBytes, ValueId, WeightRef};
use nxrt_metadata::{
    BatchLayout, ComponentImplementation, InferenceMetadata, TensorContract, TensorDimension,
    WorkflowInputSource, WorkflowSpec, WorkflowStep,
};

use crate::{MobiusError, Result, component::ComponentArtifact, io::dtype_name};

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "assemble portable model: {detail}; reconcile the final graphs, declarations and admitted owners"
    ))
}

/// One component with the original immutable initializer owner retained.
pub struct ModelComponent<W> {
    component: ComponentArtifact,
    weights: Arc<W>,
}

impl<W> ModelComponent<W> {
    pub fn component(&self) -> &ComponentArtifact {
        &self.component
    }

    pub fn weights(&self) -> &Arc<W> {
        &self.weights
    }

    pub fn into_parts(self) -> (ComponentArtifact, Arc<W>) {
        (self.component, self.weights)
    }
}

enum Components<W> {
    Graphless,
    Single(String, Box<ModelComponent<W>>),
    Multiple(String, BTreeMap<String, ModelComponent<W>>),
}

/// Zero or more final graphs, admitted backing and one
/// canonical metadata contract. Materializers consume or borrow this product.
pub struct ModelArtifact<W, M = InferenceMetadata> {
    components: Components<W>,
    metadata: Option<M>,
    assets: BTreeMap<String, TensorBytes>,
}

impl<W, M> ModelArtifact<W, M> {
    /// Component supplied to ModelAssembly::new, independent of registry ordering.
    pub fn primary_id(&self) -> Option<&str> {
        match &self.components {
            Components::Graphless => None,
            Components::Single(name, _) | Components::Multiple(name, _) => Some(name),
        }
    }

    pub fn single(&self) -> Option<&ModelComponent<W>> {
        match &self.components {
            Components::Single(_, component) => Some(component),
            Components::Graphless | Components::Multiple(..) => None,
        }
    }

    pub fn component(&self, id: &str) -> Option<&ModelComponent<W>> {
        match &self.components {
            Components::Graphless => None,
            Components::Single(name, component) => (name == id).then_some(component),
            Components::Multiple(_, components) => components.get(id),
        }
    }

    pub fn components(&self) -> impl Iterator<Item = (&str, &ModelComponent<W>)> {
        let (single, multiple) = match &self.components {
            Components::Graphless => (None, None),
            Components::Single(name, component) => {
                (Some((name.as_str(), component.as_ref())), None)
            }
            Components::Multiple(_, components) => (None, Some(components.iter())),
        };
        single.into_iter().chain(
            multiple
                .into_iter()
                .flatten()
                .map(|(name, component)| (name.as_str(), component)),
        )
    }

    pub fn metadata(&self) -> Option<&M> {
        self.metadata.as_ref()
    }

    pub fn assets(&self) -> &BTreeMap<String, TensorBytes> {
        &self.assets
    }

    /// Consume the natural single-graph representation without cloning any graph.
    pub fn into_single(self) -> Result<(ModelComponent<W>, Option<M>)> {
        match self.components {
            Components::Single(_, component) if self.assets.is_empty() => {
                Ok((*component, self.metadata))
            }
            _ => Err(invalid(
                "cannot extract a single graph from a composite product or discard its assets",
            )),
        }
    }
}

/// Construction-time declarations. Call `finish` after the last graph rewrite.
pub struct ModelAssembly<W> {
    components: Components<W>,
    metadata: Option<InferenceMetadata>,
    assets: BTreeMap<String, TensorBytes>,
}

impl<W: InitializerResolver> ModelAssembly<W> {
    /// Start a V3 program that needs no graph. Assets and host components
    /// still go through the same admission and signature checks.
    pub fn graphless() -> Self {
        Self {
            components: Components::Graphless,
            metadata: None,
            assets: BTreeMap::new(),
        }
    }

    pub fn new(name: impl Into<String>, component: ComponentArtifact, weights: Arc<W>) -> Self {
        Self {
            components: Components::Single(
                name.into(),
                Box::new(ModelComponent { component, weights }),
            ),
            metadata: None,
            assets: BTreeMap::new(),
        }
    }

    pub fn component(
        mut self,
        name: impl Into<String>,
        component: ComponentArtifact,
        weights: Arc<W>,
    ) -> Result<Self> {
        let name = name.into();
        let entry = ModelComponent { component, weights };
        self.components = match self.components {
            Components::Graphless => {
                return Err(invalid("use ModelAssembly::new to supply a primary graph"));
            }
            Components::Single(first, original) if first != name => Components::Multiple(
                first.clone(),
                BTreeMap::from([(first, *original), (name, entry)]),
            ),
            Components::Multiple(primary, mut components) if !components.contains_key(&name) => {
                components.insert(name, entry);
                Components::Multiple(primary, components)
            }
            _ => return Err(invalid(format_args!("duplicate component {name:?}"))),
        };
        Ok(self)
    }

    pub fn asset(mut self, name: impl Into<String>, bytes: TensorBytes) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || self.assets.insert(name.clone(), bytes).is_some() {
            return Err(invalid(format_args!(
                "empty or duplicate asset identifier {name:?}"
            )));
        }
        Ok(self)
    }

    pub fn metadata(mut self, metadata: InferenceMetadata) -> Result<Self> {
        if self.metadata.replace(metadata).is_some() {
            return Err(invalid(
                "multiple metadata declarations; supply one canonical contract",
            ));
        }
        Ok(self)
    }

    pub fn finish(self) -> Result<ModelArtifact<W>> {
        let Self {
            components,
            metadata,
            assets,
        } = self;
        let finish = |entries: &[(&str, &ModelComponent<W>)]| -> Result<_> {
            for &(id, entry) in entries {
                if id.is_empty() {
                    return Err(invalid("empty component identifier"));
                }
                validate_initializers(id, entry.component.graph(), entry.weights.as_ref())?;
                entry.component.validate_local_contract(id)?;
            }
            let metadata = metadata
                .map(|metadata| {
                    finalize_metadata(
                        metadata,
                        entries
                            .iter()
                            .map(|(id, entry)| (*id, entry.component.graph())),
                        |asset| assets.contains_key(asset),
                    )
                })
                .transpose()?;
            if let Some(pipeline) = metadata.as_ref().and_then(|meta| meta.pipeline.as_ref()) {
                for (id, entry) in entries {
                    entry.component.reconcile_roles(id, &pipeline.workflow)?;
                }
                for (program, workflow) in std::iter::once(("workflow", &pipeline.workflow)).chain(
                    pipeline
                        .additional_workflows
                        .iter()
                        .map(|(name, wf)| (name.as_str(), wf)),
                ) {
                    let invoked = workflow.invoked_components();
                    for &(id, entry) in entries {
                        if invoked.contains(id) {
                            entry
                                .component
                                .reconcile_state(id, workflow)
                                .map_err(|err| {
                                    invalid(format_args!("workflow {program:?}: {err}"))
                                })?;
                        }
                    }
                }
            } else if entries.len() > 1 {
                return Err(invalid(
                    "multiple components require an explicit workflow connecting their roles",
                ));
            }
            Ok(metadata)
        };
        let metadata = match &components {
            Components::Graphless => {
                return Err(invalid("use finish_program for a graphless assembly"));
            }
            Components::Single(name, component) => finish(&[(name, component)])?,
            Components::Multiple(_, components) => finish(
                &components
                    .iter()
                    .map(|(id, c)| (id.as_str(), c))
                    .collect::<Vec<_>>(),
            )?,
        };
        Ok(ModelArtifact {
            components,
            metadata,
            assets,
        })
    }
}

fn validate_initializers(id: &str, graph: &Graph, owner: &impl InitializerResolver) -> Result<()> {
    for (&value, weight) in graph.initializers() {
        let declaration = graph.try_value(value).ok_or_else(|| {
            invalid(format_args!(
                "component {id:?} has an initializer for absent value {value:?}"
            ))
        })?;
        let name = declaration.name.as_deref();
        if declaration
            .tensor_dtype()
            .is_some_and(|dtype| dtype != weight.dtype())
            || declaration.tensor_shape().is_some_and(|shape| {
                shape.len() != weight.dims().len()
                    || shape.iter().zip(weight.dims()).any(|(axis, size)| {
                        axis.as_static().is_some_and(|expected| expected != *size)
                    })
            })
        {
            return Err(invalid(format_args!(
                "component {id:?} initializer {name:?} ({value:?}) storage {:?} {:?} disagrees with graph dtype {:?}, shape {:?}",
                weight.dtype(),
                weight.dims(),
                declaration.tensor_dtype(),
                declaration.tensor_shape()
            )));
        }
        match weight {
            WeightRef::Inline(tensor) => {
                let valid = if tensor.dtype == DataType::String {
                    tensor.checked_numel() == Some(tensor.strings.len())
                } else {
                    tensor.checked_expected_bytes() == Some(tensor.data.len())
                };
                if !valid {
                    return Err(invalid(format_args!(
                        "component {id:?} inline initializer {name:?} ({value:?}) has incomplete payload for {:?} {:?}",
                        tensor.dtype, tensor.dims
                    )));
                }
            }
            WeightRef::Unresolved { .. } => {
                return Err(invalid(format_args!(
                    "component {id:?} initializer {name:?} ({value:?}) has no resolved source; bind the original keyed weight before assembly"
                )));
            }
            WeightRef::External {
                dtype,
                dims,
                path,
                offset,
                length,
            } => {
                let expected = nxrt_ir::checked_expected_bytes(*dtype, dims);
                if expected != Some(*length)
                    || !owner
                        .retained_bytes(weight)
                        .is_some_and(|bytes| bytes.len() == *length)
                {
                    return Err(invalid(format_args!(
                        "component {id:?} initializer {name:?} ({value:?}) lacks its exact immutable window in {} at offset {offset}, length {length}, dtype {dtype:?}, shape {dims:?}",
                        path.display()
                    )));
                }
            }
        }
    }
    for child in graph.subgraphs().values() {
        validate_initializers(id, child, owner)?;
    }
    for function in graph.model_functions.values() {
        validate_initializers(id, &function.body, owner)?;
    }
    for node in graph.nodes().values() {
        for attribute in node.attributes.values() {
            match attribute {
                Attribute::Graph(child) => validate_initializers(id, child, owner)?,
                Attribute::Graphs(children) => {
                    for child in children {
                        validate_initializers(id, child, owner)?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Finalize the canonical schema against actual graph interfaces. Ingress
/// adapters can call this on borrowed graphs while carrying their own source
/// admission capabilities; only `ModelAssembly::finish` produces a model with
/// checked initializer ownership.
pub fn finalize_metadata<'a>(
    mut metadata: InferenceMetadata,
    graphs: impl IntoIterator<Item = (&'a str, &'a Graph)>,
    has_asset: impl Fn(&str) -> bool,
) -> Result<InferenceMetadata> {
    let mut graphs_by_component = BTreeMap::new();
    for (name, graph) in graphs {
        if graphs_by_component.insert(name, graph).is_some() {
            return Err(invalid(format_args!("duplicate component {name:?}")));
        }
    }
    let mut boundaries = BTreeMap::new();
    if let Some(template) = metadata
        .package
        .as_ref()
        .and_then(|p| p.prompt_template.as_ref())
        && !has_asset(template)
    {
        return Err(invalid(format_args!(
            "package.prompt_template requires missing asset {template:?}"
        )));
    }
    if let Some(tokenizer) = metadata
        .package
        .as_ref()
        .and_then(|package| package.tokenizer.as_ref())
    {
        for asset in &tokenizer.artifacts {
            if !has_asset(&asset.location) {
                return Err(invalid(format_args!(
                    "tokenizer requires missing asset {:?}",
                    asset.location
                )));
            }
        }
    }
    if let Some(pipeline) = metadata.pipeline.as_mut() {
        pipeline.workflow.expand_state_groups().map_err(invalid)?;
        for workflow in pipeline.additional_workflows.values_mut() {
            workflow
                .expand_state_groups_with_registry(Some(&mut pipeline.workflow.components))
                .map_err(invalid)?;
        }
        let mut used = BTreeSet::new();
        for (name, component) in pipeline.workflow.components.iter() {
            if let ComponentImplementation::Adapter {
                artifact: Some(path),
                ..
            } = &component.implementation
                && !has_asset(path)
            {
                return Err(invalid(format_args!(
                    "adapter component {name:?} requires missing asset {path:?}"
                )));
            }
            if matches!(
                component.implementation,
                ComponentImplementation::Graph | ComponentImplementation::Onnx { .. }
            ) {
                let graph = graphs_by_component.get(name.as_str()).ok_or_else(|| {
                    invalid(format_args!(
                        "workflow component {name:?} has no supplied graph"
                    ))
                })?;
                used.insert(name.as_str());
                let inputs = check_ports(
                    graph,
                    name,
                    graph.inputs(),
                    &component.ports.inputs,
                    "input",
                )?;
                let outputs = check_ports(
                    graph,
                    name,
                    graph.outputs(),
                    &component.ports.outputs,
                    "output",
                )?;
                if !inputs.is_empty() || !outputs.is_empty() {
                    boundaries.insert(
                        name.clone(),
                        opaque::Boundary::new(name, graph, inputs, outputs)?,
                    );
                }
            }
        }
        if let Some(name) = graphs_by_component
            .keys()
            .find(|name| !used.contains(*name))
        {
            return Err(invalid(format_args!(
                "graph component {name:?} is absent from the workflow"
            )));
        }
        check_assets(&pipeline.workflow, &has_asset)?;
        for workflow in pipeline.additional_workflows.values() {
            check_assets(workflow, &has_asset)?;
        }
    }
    nxrt_metadata::validate_metadata(&metadata).map_err(|errors| invalid(errors.join("; ")))?;
    if let Some(pipeline) = &metadata.pipeline {
        for (program, workflow) in std::iter::once(("workflow", &pipeline.workflow)).chain(
            pipeline
                .additional_workflows
                .iter()
                .map(|(k, v)| (k.as_str(), v)),
        ) {
            opaque::check(program, workflow, &boundaries)?;
            check_direct_links(&workflow.steps, &graphs_by_component, &mut BTreeMap::new())?;
        }
    }
    Ok(metadata)
}

#[derive(Clone, Copy)]
struct ProducedPort<'workflow, 'graph> {
    component: &'workflow str,
    port: &'workflow str,
    graph: &'graph Graph,
    id: ValueId,
}

/// Metadata describes portable shapes and can intentionally leave dimensions
/// open. A direct SSA edge can still be impossible on the actual graphs.
/// Check only graph-to-graph facts here: branch joins and loop-carried shape
/// relationships retain their canonical workflow semantics.
fn check_direct_links<'workflow, 'graph>(
    steps: &'workflow [WorkflowStep],
    graphs: &BTreeMap<&str, &'graph Graph>,
    producers: &mut BTreeMap<&'workflow str, ProducedPort<'workflow, 'graph>>,
) -> Result<()> {
    for step in steps {
        match step {
            WorkflowStep::Sequence { steps } => check_direct_links(steps, graphs, producers)?,
            WorkflowStep::Invoke {
                component,
                inputs,
                outputs,
                ..
            } => {
                let Some(&graph) = graphs.get(component.as_str()) else {
                    continue;
                };
                let port_id = |ports: &[ValueId], name: &str| {
                    ports
                        .iter()
                        .copied()
                        .find(|&id| graph.value(id).name.as_deref() == Some(name))
                };
                for (port, binding) in inputs {
                    if let (Some(producer), Some(target)) = (
                        producers.get(binding.as_str()),
                        port_id(graph.inputs(), port),
                    ) {
                        let input = graph.value(target);
                        let output = producer.graph.value(producer.id);
                        if let (Some(input_shape), Some(output_shape)) =
                            (input.tensor_shape(), output.tensor_shape())
                        {
                            for (axis, (&out, &inp)) in
                                output_shape.iter().zip(input_shape).enumerate()
                            {
                                let fixed = |graph: &Graph, dim| match dim {
                                    Dim::Static(size) => Some(size),
                                    Dim::Symbolic(id) => {
                                        graph.symbol_constraints.get(&id).and_then(|constraint| {
                                            constraint
                                                .min
                                                .filter(|min| Some(*min) == constraint.max)
                                        })
                                    }
                                };
                                if let (Some(out), Some(inp)) =
                                    (fixed(producer.graph, out), fixed(graph, inp))
                                    && out != inp
                                {
                                    return Err(invalid(format_args!(
                                        "workflow value {binding:?} links {}.{} to {component}.{port} with incompatible dimensions at axis {axis}: {out} -> {inp}",
                                        producer.component, producer.port
                                    )));
                                }
                            }
                        }
                    }
                }
                for (port, binding) in outputs {
                    if let Some(id) = port_id(graph.outputs(), port) {
                        producers.insert(
                            binding,
                            ProducedPort {
                                component,
                                port,
                                graph,
                                id,
                            },
                        );
                    }
                }
            }
            WorkflowStep::Loop {
                setup,
                steps,
                carried,
                ..
            } => {
                let mut local = producers.clone();
                check_direct_links(setup, graphs, &mut local)?;
                for carry in carried {
                    local.remove(carry.cell.as_str());
                }
                check_direct_links(steps, graphs, &mut local)?;
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for arm in cases.values().chain(default.as_deref()) {
                    check_direct_links(std::slice::from_ref(arm), graphs, &mut producers.clone())?;
                }
            }
            WorkflowStep::Emit { .. } => {}
        }
    }
    Ok(())
}

fn check_assets(workflow: &WorkflowSpec, has_asset: &impl Fn(&str) -> bool) -> Result<()> {
    for (name, input) in &workflow.inputs {
        if let WorkflowInputSource::Artifact { path } = &input.source
            && !has_asset(path)
        {
            return Err(invalid(format_args!(
                "workflow input {name:?} requires missing asset {path:?}"
            )));
        }
    }
    Ok(())
}

fn check_ports<'a>(
    graph: &'a Graph,
    name: &str,
    ports: &[ValueId],
    declared: &BTreeMap<String, TensorContract>,
    direction: &str,
) -> Result<BTreeMap<&'a str, ValueId>> {
    let mut actual = BTreeMap::new();
    for &id in ports {
        let port = graph
            .try_value(id)
            .and_then(|v| v.name.as_deref())
            .filter(|n| !n.is_empty())
            .ok_or_else(|| {
                invalid(format_args!(
                    "component {name:?} has an unnamed or absent {direction} {id:?}"
                ))
            })?;
        if actual.insert(port, id).is_some() {
            return Err(invalid(format_args!(
                "component {name:?} repeats {direction} port {port:?}"
            )));
        }
    }
    let mut opaque = BTreeMap::new();
    actual.retain(|port, id| {
        if graph
            .value(*id)
            .declared_type
            .as_ref()
            .and_then(|ty| ty.opaque_type())
            .is_some()
        {
            opaque.insert(*port, *id);
            return false;
        }
        true
    });
    if !actual
        .keys()
        .copied()
        .eq(declared.keys().map(String::as_str))
    {
        return Err(invalid(format_args!(
            "component {name:?} {direction} inventory disagrees: graph {:?}, declared {:?}",
            actual.keys(),
            declared.keys()
        )));
    }
    for (port, id) in actual {
        check_tensor(
            graph,
            id,
            &declared[port],
            &format!("{name}.{port} {direction}"),
            None,
        )?;
    }
    Ok(opaque)
}

pub(crate) fn check_tensor(
    graph: &Graph,
    id: ValueId,
    declared: &TensorContract,
    label: &str,
    changing_axis: Option<usize>,
) -> Result<()> {
    let value = graph.value(id);
    let shape = value
        .tensor_shape()
        .ok_or_else(|| invalid(format_args!("{label} has no known tensor rank")))?;
    let dtype = value.tensor_dtype().map(dtype_name);
    if dtype != Some(declared.dtype.as_str()) || shape.len() != declared.shape.len() {
        return Err(invalid(format_args!(
            "{label} graph dtype/rank {dtype:?}/{} disagrees with {} / {}",
            shape.len(),
            declared.dtype,
            declared.shape.len()
        )));
    }
    for (axis, (&actual, expected)) in shape.iter().zip(&declared.shape).enumerate() {
        if Some(axis) == changing_axis {
            continue;
        }
        if let TensorDimension::Fixed(expected) = *expected {
            let extent = usize::try_from(expected).ok();
            let accepts = match actual {
                Dim::Static(size) => extent == Some(size),
                Dim::Symbolic(symbol) => extent.is_some_and(|size| {
                    graph
                        .symbol_constraints
                        .get(&symbol)
                        .is_none_or(|constraint| {
                            constraint.min.is_none_or(|min| size >= min)
                                && constraint.max.is_none_or(|max| size <= max)
                                && constraint
                                    .divisible_by
                                    .is_none_or(|n| n != 0 && size % n == 0)
                        })
                }),
            };
            if !accepts {
                return Err(invalid(format_args!(
                    "{label} axis {axis} graph dimension {actual:?} cannot satisfy the declared extent {expected}"
                )));
            }
        }
    }
    Ok(())
}

/// Project a graph-scoped tensor port into the canonical schema. Symbol names
/// live within a graph; callers may declare their cross-component relationships.
pub fn tensor_contract(
    graph: &Graph,
    id: ValueId,
    batch_layout: BatchLayout,
) -> Result<TensorContract> {
    let value = graph
        .try_value(id)
        .ok_or_else(|| invalid(format_args!("stale graph tensor {id:?}")))?;
    let dtype = value
        .tensor_dtype()
        .filter(|t| *t != DataType::Undefined)
        .ok_or_else(|| {
            invalid(format_args!(
                "tensor {:?} ({id:?}) has no known dtype",
                value.name
            ))
        })?;
    let dims = value.tensor_shape().ok_or_else(|| {
        invalid(format_args!(
            "tensor {:?} ({id:?}) has no known rank",
            value.name
        ))
    })?;
    let shape = dims
        .iter()
        .map(|dim| match *dim {
            Dim::Static(size) => i64::try_from(size)
                .map(TensorDimension::Fixed)
                .map_err(|_| {
                    invalid(format_args!(
                        "tensor {:?} dimension {size} exceeds the metadata range",
                        value.name
                    ))
                }),
            Dim::Symbolic(symbol) => Ok(graph
                .symbol_constraints
                .get(&symbol)
                .and_then(|constraint| constraint.name.clone())
                .map_or(TensorDimension::Any, TensorDimension::Symbol)),
        })
        .collect::<Result<_>>()?;
    Ok(TensorContract {
        dtype: dtype_name(dtype).into(),
        shape,
        batch_layout,
        optional: false,
        padding: Vec::new(),
    })
}
