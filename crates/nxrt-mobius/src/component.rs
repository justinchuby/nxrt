//! Format-independent graph artifacts. Execution and actual source
//! admission stay with the canonical runtime loader and caller.
mod kv;
use std::collections::{BTreeMap, BTreeSet};

use crate::{MobiusError, ModelGraphInfo, Result, assembly::check_tensor, builder::Value};
use nxrt_ir::{
    DataType, Graph, Shape, ValueId,
    state::{BundleSpec, NativeStateVersion, native_schema},
};
use nxrt_metadata::{DecoderStateGroup, PortRole, ShapeRecurrence, WorkflowSpec};

/// Original keyed initializer geometry. Storage and decoded logical dimensions
/// remain distinct; actual source offsets/authority belong to the input frontend
/// and canonical loader, not the shared topology builder.
#[derive(Clone, Debug)]
pub struct TensorBinding {
    pub name: String,
    pub storage_dtype: DataType,
    pub storage_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    pub packed_format: Option<String>,
}

impl TensorBinding {
    /// GGUF exporters may pad a tensor's outer rank with singleton axes. Keep
    /// those axes at storage, but remove them only at the semantic boundary.
    pub fn trim_leading_singletons(&mut self, rank: usize) {
        while self.logical_shape.len() > rank && self.logical_shape[0] == 1 {
            self.logical_shape.remove(0);
        }
    }

    pub(crate) fn has_redundant_storage_axes(&self) -> bool {
        let n = self.storage_shape.len();
        let m = self.logical_shape.len();
        self.packed_format.is_none()
            && n > m
            && self.storage_shape[..n - m].iter().all(|&d| d == 1)
            && self.storage_shape[n - m..] == self.logical_shape
    }
}

#[derive(Clone, Debug)]
pub struct LinearWeights {
    pub weight: String,
    pub bias: Option<String>,
    /// Single-element Float32 multiplier applied to the projection output
    /// before the bias (for example a GGUF NVFP4 `*.scale` companion).
    pub scale: Option<String>,
}

/// One validated graph and its local feedback contract. A component may have no state.
pub struct ComponentArtifact {
    graph: Graph,
    state_groups: Vec<DecoderStateGroup>,
    parameters: BTreeMap<ValueId, TensorBinding>,
    roles: BTreeMap<ValueId, PortRole>,
    origin: std::sync::Arc<()>,
}

// A binding transform preserves graph-local IDs, including symbolic axes.
// Keep this separate from the tensor-only ModelGraphInfo projection.
#[derive(PartialEq)]
enum PortType {
    Tensor(DataType, Shape),
    State(NativeStateVersion, Option<BundleSpec>),
}

fn interface(graph: &Graph) -> Result<Vec<(String, PortType)>> {
    let mut native = None;
    graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .map(|&id| {
            let value = graph
                .try_value(id)
                .ok_or_else(|| invalid(format_args!("missing public value {id:?}")))?;
            let name = value
                .name
                .clone()
                .ok_or_else(|| invalid(format_args!("unnamed public value {id:?}")))?;
            let ty = if value
                .declared_type
                .as_ref()
                .and_then(|t| t.opaque_type())
                .is_some()
            {
                if native.is_none() {
                    native = Some(native_schema(graph).map_err(invalid)?);
                }
                let schema = native.as_ref().unwrap();
                let version = schema
                    .version(id)
                    .ok_or_else(|| invalid(format_args!("unknown state port {name:?}")))?;
                PortType::State(version, schema.bundle_spec(id).cloned())
            } else {
                let (dtype, shape) = value
                    .tensor_dtype()
                    .filter(|t| *t != DataType::Undefined)
                    .zip(value.tensor_shape())
                    .ok_or_else(|| {
                        invalid(format_args!(
                            "public port {name:?} needs a ranked tensor or a typed state value"
                        ))
                    })?;
                PortType::Tensor(dtype, shape.clone())
            };
            Ok((name, ty))
        })
        .collect()
}

impl ComponentArtifact {
    pub(crate) fn new(
        graph: Graph,
        state_groups: Vec<DecoderStateGroup>,
        parameters: BTreeMap<ValueId, TensorBinding>,
        origin: std::sync::Arc<()>,
    ) -> Self {
        Self {
            graph,
            state_groups,
            parameters,
            roles: BTreeMap::new(),
            origin,
        }
    }

    /// Adopt a final graph from a frontend that owns its source declarations.
    pub fn from_graph(graph: Graph) -> Self {
        Self::from_parts(graph, Vec::new())
    }

    /// Reattach a frontend's authored groups after keyed weight binding.
    /// ModelAssembly checks them against the final graph before publication.
    pub fn from_parts(graph: Graph, groups: Vec<DecoderStateGroup>) -> Self {
        Self::new(graph, groups, BTreeMap::new(), Default::default())
    }

    /// Bind keyed sources in place in the construction pipeline. The loader
    /// consumes the graph and returns its immutable owner. Preserve parameter,
    /// role and feedback identities for the final ModelAssembly checks.
    pub fn bind_weights<W, E>(
        self,
        bind: impl FnOnce(Graph) -> std::result::Result<(Graph, std::sync::Arc<W>), E>,
    ) -> std::result::Result<(Self, std::sync::Arc<W>), E>
    where
        E: From<MobiusError>,
    {
        self.map_preserving_interface("weight binding", bind)
    }

    fn map_preserving_interface<T, E>(
        mut self,
        operation: &str,
        transform: impl FnOnce(Graph) -> std::result::Result<(Graph, T), E>,
    ) -> std::result::Result<(Self, T), E>
    where
        E: From<MobiusError>,
    {
        let original = interface(&self.graph)?;
        let inputs = self.graph.inputs().to_vec();
        let outputs = self.graph.outputs().to_vec();
        let (graph, result) = transform(self.graph)?;
        self.graph = graph;
        if self.graph.inputs() != inputs
            || self.graph.outputs() != outputs
            || interface(&self.graph)? != original
        {
            return Err(invalid(format_args!("{operation} changed public port identity; preserve named public ports or supply an explicit graph remap")).into());
        }
        Ok((self, result))
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn graph_info(&self) -> Result<ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }

    /// Apply a lowering that preserves the public ABI and parameter bindings.
    /// The candidate is consumed on failure, so no partly rewritten component
    /// can escape. To change port IDs or names, use `rebind_graph` instead.
    pub fn lower_preserving_interface<E>(
        self,
        lower: impl FnOnce(&mut Graph) -> std::result::Result<(), E>,
    ) -> std::result::Result<Self, E>
    where
        E: From<MobiusError>,
    {
        let (component, ()) = self.map_preserving_interface("lowering", |mut graph| {
            lower(&mut graph)?;
            Ok::<_, E>((graph, ()))
        })?;
        component.validate_local_contract("lowered component")?;
        Ok(component)
    }

    /// Replace the graph after a rewrite. Every public value and parameter
    /// must be accounted for explicitly, including ones whose IDs were kept.
    /// The new graph no longer accepts `Value` handles from the original builder.
    pub fn rebind_graph(
        mut self,
        graph: Graph,
        remap: &BTreeMap<ValueId, ValueId>,
    ) -> Result<Self> {
        let mapped_ports = |old: &[ValueId], new: &[ValueId]| -> Result<()> {
            let mapped = old
                .iter()
                .map(|id| {
                    remap.get(id).copied().ok_or_else(|| {
                        invalid(format_args!(
                            "rewrite removed the binding for public value {id:?}"
                        ))
                    })
                })
                .collect::<Result<BTreeSet<_>>>()?;
            if mapped.len() != old.len()
                || new.len() != old.len()
                || !new.iter().all(|id| mapped.contains(id))
            {
                return Err(invalid(
                    "rewrite changed the public port inventory or merged distinct ports",
                ));
            }
            Ok(())
        };
        mapped_ports(self.graph.inputs(), graph.inputs())?;
        mapped_ports(self.graph.outputs(), graph.outputs())?;
        let ports: BTreeSet<_> = self
            .graph
            .inputs()
            .iter()
            .chain(self.graph.outputs())
            .collect();
        if ports
            .iter()
            .map(|old| remap[*old])
            .collect::<BTreeSet<_>>()
            .len()
            != ports.len()
        {
            return Err(invalid(
                "rewrite merged distinct public values across the input and output boundaries",
            ));
        }
        let renamed = |name: &str, old: &[ValueId]| -> Result<String> {
            let id = Self::named_port(&self.graph, name, old)?;
            graph
                .try_value(remap[&id])
                .and_then(|v| v.name.clone())
                .ok_or_else(|| {
                    invalid(format_args!(
                        "rewrite mapped port {name:?} to an absent or unnamed value"
                    ))
                })
        };
        let mut state_groups = self.state_groups.clone();
        for group in &mut state_groups {
            for port in &mut group.ports {
                port.input = renamed(&port.input, self.graph.inputs())?;
                port.output = renamed(&port.output, self.graph.outputs())?;
            }
            if let Some(nxrt_metadata::StateUpdate::IndexedScatter {
                write_indices_ports,
                kv_length_ports,
                ..
            }) = &mut group.update
            {
                for port in write_indices_ports
                    .values_mut()
                    .chain(kv_length_ports.values_mut())
                {
                    *port = renamed(port, self.graph.inputs())?;
                }
            }
        }
        let mut parameters = BTreeMap::new();
        for (&old, requirement) in &self.parameters {
            let new = *remap.get(&old).ok_or_else(|| {
                invalid(format_args!(
                    "rewrite removed the binding for initializer {old:?}, source key {:?}",
                    requirement.name
                ))
            })?;
            if parameters.insert(new, requirement.clone()).is_some() {
                return Err(invalid(format_args!(
                    "rewrite merged distinct initializer bindings at {new:?}"
                )));
            }
        }
        self.roles = self
            .roles
            .into_iter()
            .map(|(old, role)| (remap[&old], role))
            .collect();
        self.parameters = parameters;
        self.state_groups = state_groups;
        self.graph = graph;
        self.origin = Default::default();
        Ok(self)
    }

    pub fn state_groups(&self) -> &[DecoderStateGroup] {
        &self.state_groups
    }

    pub(crate) fn cascade_local_state_groups(&mut self) {
        let groups: BTreeSet<_> = self
            .state_groups
            .iter()
            .map(|group| group.name.clone())
            .collect();
        for group in &mut self.state_groups {
            group.recovery.coordinate_with = groups
                .iter()
                .filter(|name| **name != group.name)
                .cloned()
                .collect();
        }
    }

    pub fn parameters(&self) -> &BTreeMap<ValueId, TensorBinding> {
        &self.parameters
    }

    /// Declare a role for a graph-scoped public port, independent of its name.
    pub fn declare_role(&mut self, value: &Value, role: PortRole) -> Result<()> {
        let name = self.port_name(value)?;
        let id = value.in_graph(&self.origin).expect("port already scoped");
        if self.roles.contains_key(&id) || self.roles.values().any(|existing| *existing == role) {
            return Err(invalid(format_args!(
                "duplicate role {role:?} on port {name:?}"
            )));
        }
        self.roles.insert(id, role);
        Ok(())
    }

    /// Resolve an authored value to an actual port of this component.
    pub fn port_name(&self, value: &Value) -> Result<&str> {
        let id: ValueId = value.in_graph(&self.origin).ok_or_else(|| {
            MobiusError::InvalidArgument(
                "component port belongs to another graph; use a value authored by this component"
                    .into(),
            )
        })?;
        if (self.graph.inputs().contains(&id) || self.graph.outputs().contains(&id))
            && let Some(name) = self.graph.value(id).name.as_deref()
        {
            return Ok(name);
        }
        Err(MobiusError::InvalidArgument("component value is not a public port; bind the actual input or output before finalization".into()))
    }

    /// Take ownership of the validated pair. Graph rewrites after this boundary
    /// must preserve or explicitly remap the named state ports.
    pub fn into_parts(self) -> (Graph, Vec<DecoderStateGroup>) {
        (self.graph, self.state_groups)
    }

    pub(crate) fn validate_local_contract(&self, name: &str) -> Result<()> {
        Self::validate_graph(name, &self.graph, &self.state_groups)?;
        for (&value, parameter) in &self.parameters {
            let weight = self.graph.initializer(value).ok_or_else(|| {
                invalid(format_args!(
                    "{name:?} parameter key {:?} lost its graph initializer {value:?}",
                    parameter.name
                ))
            })?;
            if weight.dtype() != parameter.storage_dtype || weight.dims() != parameter.storage_shape
            {
                return Err(invalid(format_args!(
                    "{name:?} parameter key {:?} requires {:?} {:?}, graph initializer {value:?} has {:?} {:?}",
                    parameter.name,
                    parameter.storage_dtype,
                    parameter.storage_shape,
                    weight.dtype(),
                    weight.dims()
                )));
            }
        }
        Ok(())
    }

    /// Check graph structure and feedback at the unresolved, keyed-weight boundary.
    /// Binding and admission still require a retained owner at assembly time.
    pub fn validate_graph(
        name: &str,
        graph: &Graph,
        state_groups: &[DecoderStateGroup],
    ) -> Result<()> {
        graph.validate().map_err(|errors| {
            invalid(format_args!(
                "{name:?} graph failed validation: {}",
                errors
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            ))
        })?;
        if nxrt_ir::state::uses_state_domain(graph) {
            nxrt_ir::state::validate_native_schema(graph).map_err(invalid)?;
        }
        let mut groups = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut outputs = BTreeSet::new();
        for group in state_groups {
            if !groups.insert(&group.name) {
                return Err(invalid(format_args!(
                    "{name:?} duplicates state group {:?}",
                    group.name
                )));
            }
            for port in &group.ports {
                let input = Self::named_port(graph, &port.input, graph.inputs())?;
                let output = Self::named_port(graph, &port.output, graph.outputs())?;
                if !inputs.insert(input) || !outputs.insert(output) || input == output {
                    return Err(invalid(format_args!(
                        "{name:?} state group {:?} repeats feedback input {:?} or successor {:?}",
                        group.name, port.input, port.output
                    )));
                }
                check_tensor(graph, input, &port.contract, &port.input, None)?;
                let growing = match &port.recurrence {
                    ShapeRecurrence::Growing { axis, .. }
                    | ShapeRecurrence::Bounded { axis, .. } => Some(*axis),
                    _ => None,
                };
                check_tensor(graph, output, &port.contract, &port.output, growing)?;
                if growing.is_some_and(|axis| axis >= port.contract.shape.len())
                    || port
                        .batch_axis
                        .is_some_and(|axis| axis >= port.contract.shape.len())
                {
                    return Err(invalid(format_args!(
                        "{name:?} state port {:?} has an axis outside its rank",
                        port.input
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn reconcile_roles(&self, name: &str, workflow: &WorkflowSpec) -> Result<()> {
        let declaration = workflow
            .components
            .get(name)
            .ok_or_else(|| invalid(format_args!("{name:?} has no workflow declaration")))?;
        for (&value, role) in &self.roles {
            let port = self
                .graph
                .try_value(value)
                .and_then(|v| v.name.as_deref())
                .ok_or_else(|| {
                    invalid(format_args!(
                        "{name:?} has an unnamed role binding {role:?} at {value:?}"
                    ))
                })?;
            if declaration.ports.roles.get(port) != Some(role) {
                return Err(invalid(format_args!(
                    "{name:?} graph port {port:?} declares role {role:?}, workflow declares {:?}",
                    declaration.ports.roles.get(port)
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn reconcile_state(&self, name: &str, workflow: &WorkflowSpec) -> Result<()> {
        for authored in &self.state_groups {
            let published = workflow
                .serving
                .as_ref()
                .and_then(|serving| serving.state_service.groups.get(&authored.name))
                .ok_or_else(|| {
                    invalid(format_args!(
                        "{name:?} workflow lost state group {:?}",
                        authored.name
                    ))
                })?;
            if published.binding.kind != authored.kind
                || published.retention != authored.retention
                || published.binding.compression != authored.compression
                || published.extension != authored.extension
                || published.binding.quantization != authored.quantization
                || published.binding.aliasing != authored.aliasing
                || published.binding.sequence_axis != authored.sequence_axis
                || published.binding.layout != authored.layout
                || published.binding.update != authored.update
            {
                return Err(invalid(format_args!(
                    "{name:?} state group {:?} disagrees with workflow kind, retention, compression, extension, quantization, layout, axis, aliasing or update",
                    authored.name
                )));
            }
            if published.reuse != authored.reuse || published.recovery != authored.recovery {
                return Err(invalid(format_args!(
                    "{name:?} state group {:?} must publish authored reuse {:?} and recovery {:?}, workflow declares reuse {:?} and recovery {:?}",
                    authored.name,
                    authored.reuse,
                    authored.recovery,
                    published.reuse,
                    published.recovery
                )));
            }
            let aliases = published.binding.ports.get(name).ok_or_else(|| {
                invalid(format_args!(
                    "{name:?} workflow lost port aliases for state group {:?}",
                    authored.name
                ))
            })?;
            if aliases.len() != authored.ports.len() {
                return Err(invalid(format_args!(
                    "{name:?} state group {:?} declares {} local ports but the workflow publishes {} aliases",
                    authored.name,
                    authored.ports.len(),
                    aliases.len()
                )));
            }
            for port in &authored.ports {
                let mut matches = aliases
                    .iter()
                    .filter(|(_, alias)| alias.input == port.input);
                let Some((cell, alias)) = matches.next() else {
                    return Err(invalid(format_args!(
                        "{name:?} workflow lost state input {:?}",
                        port.input
                    )));
                };
                if matches.next().is_some()
                    || alias.output.as_deref() != Some(&port.output)
                    || alias.role != port.role
                    || alias.layer != port.layer
                {
                    return Err(invalid(format_args!(
                        "{name:?} state input {:?} disagrees with its workflow alias, role or layer",
                        port.input
                    )));
                }
                let state = workflow.state.get(cell).ok_or_else(|| {
                    invalid(format_args!(
                        "{name:?} state input {:?} has no workflow cell {cell:?}",
                        port.input
                    ))
                })?;
                // Bind the actual feedback tuple even for operators the runtime
                // has never seen. An invariant port cannot become growable.
                if port.recurrence == ShapeRecurrence::Invariant
                    && (state.recurrence != port.recurrence || state.contract != port.contract)
                {
                    return Err(invalid(format_args!(
                        "{name:?} state cell {cell:?} must preserve invariant input {:?} with tensor contract {:?}, got {:?} and {:?}",
                        port.input, port.contract, state.contract, state.recurrence
                    )));
                }
                let initializer = workflow.inputs.get(&state.initializer);
                match &port.initializer {
                    None if initializer.is_some_and(|input| input.default.is_some()) => {
                        return Err(invalid(format_args!(
                            "{name:?} state input {:?} requires explicit initialization; workflow must not add an implicit default",
                            port.input
                        )));
                    }
                    Some(seed)
                        if seed.origin == nxrt_metadata::DecoderStateInitializerOrigin::Literal
                            && !initializer.is_some_and(|input| {
                                matches!(input.source, nxrt_metadata::WorkflowInputSource::Literal)
                                    && input.contract == seed.contract
                                    && input.default.as_ref() == Some(&seed.value)
                            }) =>
                    {
                        return Err(invalid(format_args!(
                            "{name:?} state input {:?} has an authored initializer that the workflow replaced or omitted",
                            port.input
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn named_port(graph: &Graph, name: &str, ports: &[ValueId]) -> Result<ValueId> {
        ports
            .iter()
            .copied()
            .find(|&id| graph.try_value(id).and_then(|v| v.name.as_deref()) == Some(name))
            .ok_or_else(|| {
                invalid(format_args!(
                    "declared port {name:?} is absent from the final graph"
                ))
            })
    }
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "component contract: {detail}; preserve or explicitly rebind the authored graph declarations"
    ))
}
