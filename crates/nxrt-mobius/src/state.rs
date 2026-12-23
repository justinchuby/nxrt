//! Graph-local state authoring. Execution and publication of state are caller-owned.
mod hidden;
mod rng;
pub(crate) mod rwkv;
mod sequence;
#[cfg(test)]
mod tests;
mod window;
pub use hidden::{
    HiddenState, HiddenStateSpec, RecurrentCell, RecurrentDirection, RecurrentInputs,
    RecurrentLayout, RecurrentOptions, RecurrentOutput,
};
pub use rng::{PhiloxSeed, RngDistribution, RngState};
pub(crate) use sequence::{CompressionTail, PooledKeyTable, QsaIndexHistory};
pub use sequence::{
    ConvHistory, ConvHistorySpec, GatedDeltaState, LinearAttentionInputs, LinearAttentionOptions,
    LinearAttentionOutput, LinearAttentionUpdate, MambaState, PleState, RecurrentState,
    RecurrentStateSpec, StateNames,
};
pub(crate) use sequence::{CoordinateHistory, IndexerFeedback, IndexerHistory, ModelSlot};
pub(crate) use sequence::{emit_causal_conv, emit_linear_attention, history_width};
pub use window::{WindowOutput, WindowSpec, WindowState, WindowTail};

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
    component::ComponentArtifact,
    nn::SlidingWindowMask,
};
use nxrt_ir::state::{IndexedMode, KvOp, KvWrite};
use nxrt_ir::{Attribute, DataType, Dim, Shape, ValueId};
use nxrt_metadata::{
    BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStateInitializerOrigin,
    DecoderStatePort, LiteralValue, ScalarValue, ShapeRecurrence, StateAliasing,
    StateGroupCapabilities, StateKind, StatePortRole, StateReuse, StateUpdate, TensorContract,
    TensorDimension,
};
use nxrt_shape_inference::TypeInfo;
use std::num::NonZeroUsize;

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("component state: {detail}"))
}

/// Wire encoding is independent of whether the component authors explicit state.
#[derive(Clone, Copy, Debug, Default)]
pub enum StateEncoding {
    #[default]
    Portable,
    ExperimentalV1,
}

#[derive(Default)]
pub(crate) struct Declarations {
    groups: Vec<Declaration>,
    // IDs already issued by the typed builder. No graph search or second forward.
    kv: Vec<KvOp>,
}

impl Declarations {
    pub(crate) fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

struct Declaration {
    group: DecoderStateGroup,
    inputs: Vec<ValueId>,
    outputs: Option<Vec<ValueId>>,
}

#[derive(Clone, Debug)]
struct Edge<const N: usize> {
    declaration: usize,
    anchor: Value,
    values: [Value; N],
    is_input: bool,
}

impl<const N: usize> Edge<N> {
    fn successor(&self, values: [Value; N]) -> Self {
        self.with_values(values, false)
    }

    fn with_values<const M: usize>(&self, values: [Value; M], is_input: bool) -> Edge<M> {
        Edge {
            declaration: self.declaration,
            anchor: self.anchor.clone(),
            values,
            is_input,
        }
    }
}

struct Port {
    input: String,
    output: String,
    shape: Shape,
    dtype: DataType,
    role: Option<StatePortRole>,
    layer: Option<usize>,
    batch_axis: Option<usize>,
    initial: Option<LiteralValue>,
    /// Axis whose initial extent is zero, e.g. the append axis of a KV cache.
    /// The literal initializer starts empty there whether or not it is bounded.
    empty_axis: Option<usize>,
    growth: Option<(usize, NonZeroUsize, &'static str)>,
}

fn group(
    name: String,
    kind: StateKind,
    layout: &str,
    update: StateUpdate,
    aliasing: StateAliasing,
    sequence_axis: Option<usize>,
) -> DecoderStateGroup {
    DecoderStateGroup {
        name,
        kind,
        retention: None,
        compression: None,
        extension: None,
        sequence_axis,
        layout: layout.into(),
        aliasing,
        update: Some(update),
        reuse: StateReuse::default(),
        capabilities: StateGroupCapabilities {
            snapshot: true,
            fork: true,
            ..Default::default()
        },
        quantization: None,
        ports: Vec::new(),
    }
}

/// Compose equivalent graph-local declarations into one existing service
/// group. Tensor names, order and actual port contracts remain unchanged.
pub(crate) fn coalesce_group(
    name: &str,
    mut declarations: impl Iterator<Item = DecoderStateGroup>,
) -> Result<Option<DecoderStateGroup>> {
    let Some(mut group) = declarations.next() else {
        return Ok(None);
    };
    group.name = name.into();
    let mut ports = std::mem::take(&mut group.ports);
    for mut declaration in declarations {
        declaration.name = name.into();
        let next = std::mem::take(&mut declaration.ports);
        if declaration != group {
            return Err(invalid(format!(
                "cannot combine incompatible declarations into service group {name:?}; preserve separate state semantics"
            )));
        }
        ports.extend(next);
    }
    group.ports = ports;
    Ok(Some(group))
}

pub(crate) fn coalesce_named_groups(
    declarations: Vec<DecoderStateGroup>,
    service_names: &[&str],
) -> Result<Vec<DecoderStateGroup>> {
    let mut buckets = vec![Vec::new(); service_names.len()];
    for declaration in declarations {
        let family = declaration.name.split_once('.').map(|(family, _)| family);
        let index = service_names
            .iter()
            .position(|name| Some(*name) == family)
            .ok_or_else(|| {
                invalid(format!(
                    "state declaration {:?} is not in a declared service group",
                    declaration.name
                ))
            })?;
        buckets[index].push(declaration);
    }
    let mut groups = Vec::new();
    for (name, ports) in service_names.iter().zip(buckets) {
        groups.extend(coalesce_group(name, ports.into_iter())?);
    }
    Ok(groups)
}

impl GraphBuilder {
    fn declare<const N: usize>(
        &mut self,
        mut group: DecoderStateGroup,
        ports: [Port; N],
    ) -> Result<Edge<N>> {
        if group.name.is_empty()
            || self
                .states
                .groups
                .iter()
                .any(|d| d.group.name == group.name)
        {
            return Err(invalid(format!(
                "group {:?} is empty or already declared; use a distinct component-local state name",
                group.name
            )));
        }
        let mut names = std::collections::BTreeSet::new();
        for port in &ports {
            if port.batch_axis.is_some_and(|axis| axis >= port.shape.len())
                || port.growth.is_some_and(|(axis, maximum, _)| {
                    axis >= port.shape.len() || i64::try_from(maximum.get()).is_err()
                })
            {
                return Err(invalid(format!(
                    "state port {:?} needs in-rank batch and growth axes and an INT64 bound",
                    port.input
                )));
            }
            for name in [&port.input, &port.output] {
                self.vacant(name)?;
                if !names.insert(name)
                    || self
                        .states
                        .groups
                        .iter()
                        .any(|d| d.group.ports.iter().any(|p| p.output == *name))
                {
                    return Err(invalid(format!(
                        "state port {name:?} is already declared; select unique input and output names"
                    )));
                }
            }
            let contract = TensorContract {
                dtype: crate::io::dtype_name(port.dtype).into(),
                shape: port
                    .shape
                    .iter()
                    .map(|&dim| self.state_dimension(dim))
                    .collect::<Result<_>>()?,
                optional: false,
                batch_layout: port.batch_axis.map_or(BatchLayout::Shared, |axis| {
                    BatchLayout::RequestAligned { axis }
                }),
                padding: Vec::new(),
            };
            let initializer = port.initial.clone().map(|value| {
                let mut initial = contract.clone();
                if let Some(axis) = port.growth.map(|(axis, _, _)| axis).or(port.empty_axis) {
                    initial.shape[axis] = TensorDimension::Fixed(0);
                }
                DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: initial,
                    value,
                }
            });
            group.ports.push(DecoderStatePort {
                input: port.input.clone(),
                output: port.output.clone(),
                role: port.role,
                layer: port.layer,
                batch_axis: port.batch_axis,
                contract,
                initializer,
                recurrence: port
                    .growth
                    .map_or(ShapeRecurrence::Invariant, |(axis, _, max)| {
                        ShapeRecurrence::Bounded {
                            axis,
                            max: max.into(),
                        }
                    }),
                maximum_extent: port.growth.map(|(_, max, _)| max.get()),
            });
        }
        let mut values = Vec::with_capacity(N);
        for port in ports {
            values.push(self.input(&port.input, port.dtype, port.shape)?);
        }
        let inputs = values
            .iter()
            .map(|v| self.check(v))
            .collect::<Result<_>>()?;
        let [anchor, ..] = values.as_slice() else {
            return Err(invalid("state declarations must have at least one port"));
        };
        let anchor = anchor.clone();
        let values = values
            .try_into()
            .map_err(|_| invalid("state port count changed during declaration"))?;
        let declaration = self.states.groups.len();
        self.states.groups.push(Declaration {
            group,
            inputs,
            outputs: None,
        });
        Ok(Edge {
            values,
            declaration,
            anchor,
            is_input: true,
        })
    }

    fn check_edge<const N: usize>(&self, state: &Edge<N>) -> Result<&Declaration> {
        let anchor = self.check(&state.anchor)?;
        self.states
            .groups
            .get(state.declaration)
            .filter(|d| d.inputs.first() == Some(&anchor))
            .ok_or_else(|| {
                invalid("state belongs to another component; pass a state declared by this builder")
            })
    }

    fn check_write<const N: usize>(&self, state: &Edge<N>) -> Result<()> {
        let decl = self.check_edge(state)?;
        if decl.outputs.is_some() {
            return Err(invalid(format!(
                "state group {:?} already has a feedback producer; build all candidates before binding one successor",
                decl.group.name
            )));
        }
        Ok(())
    }

    fn bind<const N: usize>(&mut self, input: &Edge<N>, next: &Edge<N>) -> Result<()> {
        self.check_write(input)?;
        self.check_edge(next)?;
        let decl = &self.states.groups[input.declaration];
        if !input.is_input || next.is_input || input.anchor != next.anchor {
            return Err(invalid(format!(
                "incompatible or stale feedback for group {:?}; bind its original input to a successor from the same declaration",
                decl.group.name
            )));
        }
        if decl.group.ports.len() != N {
            return Err(invalid(format!(
                "state group {:?} requires all {} feedback ports; bind its complete state tuple together",
                decl.group.name,
                decl.group.ports.len()
            )));
        }
        let names: Vec<_> = decl.group.ports.iter().map(|p| p.output.clone()).collect();
        for (i, ((name, value), port)) in names
            .iter()
            .zip(&next.values)
            .zip(&decl.group.ports)
            .enumerate()
        {
            self.vacant(name)?;
            self.require_state_output(value)?;
            let ty = self.tensor_type(value)?.ok_or_else(|| {
                invalid(format!("state output {name:?} needs a known tensor dtype and rank; supply an inferred successor"))
            })?;
            let growing = match &port.recurrence {
                ShapeRecurrence::Bounded { axis, .. } => Some(*axis),
                _ => None,
            };
            if crate::io::dtype_name(ty.dtype) != port.contract.dtype
                || ty.rank() != port.contract.shape.len()
                || ty.shape.iter().zip(&port.contract.shape).enumerate().any(|(axis, (actual, expected))| {
                    Some(axis) != growing && matches!((actual.as_const(), expected), (Some(a), TensorDimension::Fixed(b)) if a != *b)
                })
            {
                return Err(invalid(format!(
                    "state output {name:?} has {:?} {:?}; preserve input dtype {} and geometry {:?}",
                    ty.dtype, ty.shape, port.contract.dtype, port.contract.shape
                )));
            }
            if next.values[..i].contains(value) {
                return Err(invalid(format!(
                    "state output {name:?} would alias another state port; bind distinct producers"
                )));
            }
        }
        for (name, value) in names.iter().zip(&next.values) {
            self.output(name, value)?;
        }
        let outputs = next
            .values
            .iter()
            .map(|v| self.check(v))
            .collect::<Result<_>>()?;
        self.states.groups[input.declaration].outputs = Some(outputs);
        Ok(())
    }

    /// Validate and freeze the graph and its local state contract together.
    pub fn finish_component(self) -> Result<ComponentArtifact> {
        self.finish_component_with_encoding(StateEncoding::Portable)
    }

    pub fn finish_component_with_encoding(
        mut self,
        encoding: StateEncoding,
    ) -> Result<ComponentArtifact> {
        let Declarations {
            groups: declarations,
            kv,
        } = std::mem::take(&mut self.states);
        let explicit =
            matches!(encoding, StateEncoding::ExperimentalV1) && !declarations.is_empty();
        if explicit {
            // Each import adds one node. Update and projection replace two
            // tensor writes, and each read replaces one Attention.
            self.check_extra_nodes(
                kv.iter()
                    .filter(|op| matches!(op, KvOp::Import { .. }))
                    .count(),
            )?;
            let successors: std::collections::HashSet<_> = kv
                .iter()
                .filter_map(|op| match op {
                    KvOp::Update { next, .. } => Some(*next),
                    _ => None,
                })
                .collect();
            if declarations.iter().any(|d| {
                d.outputs
                    .as_deref()
                    .is_none_or(|out| !matches!(out, [k,v] if successors.contains(&[*k,*v])))
            }) {
                return Err(MobiusError::UnsupportedStateExport(
                    "pkg.nxrt.state v1 requires a bounded KV input and a kv_append or kv_indexed_update successor for each feedback group; use Portable for other transitions",
                ));
            }
        }
        let origin = self.origin();
        let parameters = self.parameter_requirements();
        let graph = self.finish_graph()?;
        let graph = if explicit {
            nxrt_ir::state::encode_kv(graph, &kv).map_err(invalid)?
        } else {
            graph
        };
        let groups = declarations
            .into_iter()
            .map(|decl| {
                let outputs = decl.outputs.ok_or_else(|| invalid(format!("state group {:?} has no feedback producer; bind its actual successor before finalizing", decl.group.name)))?;
                let mut group = decl.group;
                for ((port, input), output) in group.ports.iter_mut().zip(decl.inputs).zip(outputs) {
                    let name = |id, io: &[ValueId]| {
                        io.contains(&id).then(|| graph.value(id).name.clone()).flatten()
                            .ok_or_else(|| invalid(format!("state group {:?} lost a declared graph port; preserve or remap its public edge", group.name)))
                    };
                    port.input = name(input, graph.inputs())?;
                    port.output = name(output, graph.outputs())?;
                }
                Ok(group)
            })
            .collect::<Result<_>>()?;
        Ok(ComponentArtifact::new(graph, groups, parameters, origin))
    }
}

/// BNSH Float32 KV geometry; append uses a symbolic initial sequence axis so
/// the same graph accepts empty past and previously returned state.
#[derive(Clone, Copy, Debug)]
pub struct KvSpec {
    pub batch: Dim,
    pub heads: NonZeroUsize,
    pub key_width: NonZeroUsize,
    pub value_width: NonZeroUsize,
    pub capacity: NonZeroUsize,
}

/// Per-lane Int64 controls for one fixed-capacity snapshot. Lengths are
/// in 1..=capacity. Circular origins are nonnegative and wrap modulo capacity.
#[derive(Clone, Copy, Debug)]
pub enum IndexedKvRead<'a> {
    Prefix {
        valid_lengths: &'a Value,
    },
    Circular {
        oldest: &'a Value,
        valid_lengths: &'a Value,
    },
}

/// Fixed-cache geometry, address mode and port naming convention.
#[derive(Clone, Copy, Debug)]
pub struct IndexedKvSpec {
    geometry: KvSpec,
    mode: IndexedMode,
    slot_prefix: &'static str,
}

impl From<KvSpec> for IndexedKvSpec {
    fn from(geometry: KvSpec) -> Self {
        Self {
            geometry,
            mode: IndexedMode::Linear,
            slot_prefix: "",
        }
    }
}

impl KvSpec {
    /// Declare a ring. Use `kv_indexed_update` for writes and
    /// `IndexedKvRead::Circular` for reads in chronological mask order.
    pub fn circular_slots(self) -> IndexedKvSpec {
        IndexedKvSpec {
            mode: IndexedMode::Circular,
            ..self.into()
        }
    }

    pub(crate) fn fixed_slots(self) -> IndexedKvSpec {
        IndexedKvSpec {
            slot_prefix: "fixed_",
            ..self.into()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvUpdate {
    Append,
    UnboundedAppend,
    Indexed(IndexedMode),
    Local { roles: bool },
}

struct KvDeclaration {
    update: KvUpdate,
    aliasing: StateAliasing,
    maximum_name: &'static str,
    slot_prefix: &'static str,
}

/// A persistent version of a graph-local key/value pair. Reads never mutate it.
#[derive(Clone, Debug)]
pub struct KvCache(KvVersion);

#[derive(Clone, Debug)]
enum KvVersion {
    Feedback(DeclaredKv),
    Transient([Value; 2]),
}

#[derive(Clone, Debug)]
struct DeclaredKv {
    edge: Edge<2>,
    update: KvUpdate,
    capacity: NonZeroUsize,
}

/// Read-only attention keys and values. The same bank can be read by several
/// consumers without declaring a feedback port or inventing an update.
#[derive(Clone, Debug)]
pub struct KvBank {
    key: Value,
    value: Value,
}

impl KvBank {
    pub(crate) fn operands(&self) -> [&Value; 2] {
        [&self.key, &self.value]
    }
}

/// The real present outputs of a declared cache's causal Attention.
/// Same-call readers can use the full bank; only local feedback is trimmed.
pub(crate) struct PendingCausalKv {
    past: KvCache,
    present: KvBank,
    retention: Option<SlidingWindowMask>,
}

impl PendingCausalKv {
    pub(crate) fn bank(&self) -> &KvBank {
        &self.present
    }

    pub(crate) fn finish(self, op: &mut OpBuilder<'_>) -> Result<KvCache> {
        self.past.check_causal_write(op)?;
        let KvBank { key, value } = self.present;
        let present = match self.retention {
            Some(window) => [
                window.retain_cache(op, &key)?,
                window.retain_cache(op, &value)?,
            ],
            None => [key, value],
        };
        Ok(self.past.successor(present))
    }
}

impl KvCache {
    pub(crate) fn operands(&self) -> &[Value; 2] {
        match &self.0 {
            KvVersion::Feedback(state) => &state.edge.values,
            KvVersion::Transient(values) => values,
        }
    }

    fn declared(&self) -> Result<&DeclaredKv> {
        match &self.0 {
            KvVersion::Feedback(state) => Ok(state),
            KvVersion::Transient(_) => Err(invalid(
                "transient KV has no feedback ports; declare persistent state with kv_input or indexed_kv_input",
            )),
        }
    }

    fn successor(&self, present: [Value; 2]) -> Self {
        Self(match &self.0 {
            KvVersion::Feedback(state) => KvVersion::Feedback(DeclaredKv {
                edge: state.edge.successor(present),
                ..state.clone()
            }),
            KvVersion::Transient(_) => KvVersion::Transient(present),
        })
    }

    pub(crate) fn check_dense_layer(
        &self,
        op: &OpBuilder<'_>,
        layer: usize,
        spec: KvSpec,
    ) -> Result<bool> {
        self.check_causal_write(op)?;
        let [key, value] = self.operands();
        let key = rank4(op, key, "dense cache key")?;
        let value = rank4(op, value, "dense cache value")?;
        if key.shape[..3] != value.shape[..3]
            || key.shape[0] != spec.batch.into()
            || key.shape[1] != Dim::Static(spec.heads.get()).into()
            || key.shape[3] != Dim::Static(spec.key_width.get()).into()
            || value.shape[3] != Dim::Static(spec.value_width.get()).into()
        {
            return Err(invalid(format!(
                "dense layer {layer} KV shapes {:?} / {:?} disagree with {spec:?}; use DenseForward::cache_specs in source layer order",
                key.shape, value.shape
            )));
        }
        let KvVersion::Feedback(state) = &self.0 else {
            return Ok(false);
        };
        let group = &op.builder.check_edge(&state.edge)?.group;
        if group.ports.iter().any(|p| p.layer != Some(layer)) || state.capacity != spec.capacity {
            return Err(invalid(format!(
                "dense layer {layer} expects capacity {}, got group {:?} layer {:?} capacity {}; use the cache declared for this layer and lowering context",
                spec.capacity,
                group.name,
                group.ports.first().and_then(|p| p.layer),
                state.capacity
            )));
        }
        if state.update == KvUpdate::Indexed(IndexedMode::Circular) {
            return Err(invalid(format!(
                "dense layer {layer} requires absolute positions; use linear storage or author ring reads with IndexedKvRead::Circular"
            )));
        }
        Ok(state.update == KvUpdate::Indexed(IndexedMode::Linear))
    }

    fn check_causal_write(&self, op: &OpBuilder<'_>) -> Result<()> {
        match &self.0 {
            KvVersion::Feedback(state) => op.builder.check_write(&state.edge),
            KvVersion::Transient(values) => {
                for value in values {
                    op.type_info(value)?;
                }
                Ok(())
            }
        }
    }
}

impl OpBuilder<'_> {
    /// Use graph-local BNSH values for a self-contained forward, e.g. an empty
    /// decision-prefill seed. This version can never bind public feedback.
    pub fn transient_kv(&self, key: Value, value: Value) -> Result<KvCache> {
        let k = rank4(self, &key, "transient KV key")?;
        let v = rank4(self, &value, "transient KV value")?;
        if k.shape[..3] != v.shape[..3] {
            return Err(invalid(format!(
                "transient KV key {:?} and value {:?} must share batch, heads and past length; supply matching BNSH tensors",
                k.shape, v.shape
            )));
        }
        Ok(KvCache(KvVersion::Transient([key, value])))
    }
}

impl GraphBuilder {
    /// Declare an append KV pair. For dynamic lengths, the caller must enforce
    /// the emitted bound before invocation; portable ONNX has no assert op.
    pub fn kv_input(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        past: Dim,
    ) -> Result<KvCache> {
        if !matches!(past, Dim::Symbolic(_)) {
            return Err(invalid(format!(
                "append KV group {name:?} needs a named past-length symbol to accept its own successor on the next invocation"
            )));
        }
        self.declare_kv(
            name,
            layer,
            spec,
            past,
            KvDeclaration {
                update: KvUpdate::Append,
                aliasing: StateAliasing::Forbidden,
                maximum_name: "",
                slot_prefix: "",
            },
        )
    }

    /// Declare fixed-capacity BNSH storage. The exported successor replaces the
    /// whole tensor pair; write positions and valid lengths are invocation operands.
    pub fn indexed_kv_input(
        &mut self,
        name: &str,
        layer: usize,
        spec: impl Into<IndexedKvSpec>,
        aliasing: StateAliasing,
    ) -> Result<KvCache> {
        let IndexedKvSpec {
            geometry: spec,
            mode,
            slot_prefix,
        } = spec.into();
        self.declare_kv(
            name,
            layer,
            spec,
            spec.capacity.get().into(),
            KvDeclaration {
                update: KvUpdate::Indexed(mode),
                aliasing,
                maximum_name: "",
                slot_prefix,
            },
        )
    }

    pub(crate) fn decoder_kv_input(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        past: Dim,
        bounded: bool,
    ) -> Result<KvCache> {
        self.declare_kv(
            name,
            layer,
            spec,
            past,
            KvDeclaration {
                update: if bounded {
                    KvUpdate::Append
                } else {
                    KvUpdate::UnboundedAppend
                },
                aliasing: StateAliasing::Forbidden,
                maximum_name: "package.decoder_kv.maximum",
                slot_prefix: "",
            },
        )
    }

    pub(crate) fn local_kv_input(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        past: Dim,
        roles: bool,
    ) -> Result<KvCache> {
        self.declare_kv(
            name,
            layer,
            spec,
            past,
            KvDeclaration {
                update: KvUpdate::Local { roles },
                aliasing: StateAliasing::Forbidden,
                maximum_name: "",
                slot_prefix: "",
            },
        )
    }

    fn declare_kv(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        past: Dim,
        declaration: KvDeclaration,
    ) -> Result<KvCache> {
        let KvDeclaration {
            update,
            aliasing,
            maximum_name,
            slot_prefix,
        } = declaration;
        if spec.batch == Dim::Static(0) || i64::try_from(spec.capacity.get()).is_err() {
            return Err(invalid(format!(
                "KV group {name:?} requires positive batch and int64 capacity; got {:?} / {}",
                spec.batch, spec.capacity
            )));
        }
        let append = matches!(update, KvUpdate::Append | KvUpdate::UnboundedAppend);
        let bounded = matches!(update, KvUpdate::Append | KvUpdate::Local { .. });
        let (input, output) = if append {
            ("past_key_values", "present")
        } else {
            ("past_state", "present_state")
        };
        let port = |suffix, role, width: NonZeroUsize| Port {
            input: format!("{input}.{layer}.{slot_prefix}{suffix}"),
            output: format!("{output}.{layer}.{slot_prefix}{suffix}"),
            shape: vec![
                spec.batch,
                spec.heads.get().into(),
                past,
                width.get().into(),
            ],
            dtype: DataType::Float32,
            role: (!matches!(update, KvUpdate::Local { roles: false })).then_some(role),
            layer: Some(layer),
            batch_axis: Some(0),
            // Every append history starts empty along its sequence axis; a
            // missing bound changes recurrence, not the initial value.
            initial: Some(LiteralValue::Scalar(ScalarValue::Float(0.))),
            empty_axis: append.then_some(2),
            growth: bounded.then_some((2, spec.capacity, maximum_name)),
        };
        let mut declaration = group(
            name.into(),
            if matches!(update, KvUpdate::Local { .. }) {
                StateKind::Recurrent
            } else {
                StateKind::FullAttention
            },
            if matches!(update, KvUpdate::Local { .. }) {
                "explicit"
            } else {
                "head_major_bnsh"
            },
            if append {
                StateUpdate::Append
            } else {
                StateUpdate::Replace
            },
            aliasing,
            append.then_some(2),
        );
        if update == KvUpdate::UnboundedAppend {
            declaration.update = None;
        }
        let edge = self.declare(
            declaration,
            [
                port("key", StatePortRole::Key, spec.key_width),
                port("value", StatePortRole::Value, spec.value_width),
            ],
        )?;
        if matches!(update, KvUpdate::Append | KvUpdate::Indexed(_)) {
            let [k, v] = &edge.values;
            self.states.kv.push(KvOp::Import {
                pair: [self.check(k)?, self.check(v)?],
                capacity: spec.capacity.get(),
            });
        }
        Ok(KvCache(KvVersion::Feedback(DeclaredKv {
            edge,
            update,
            capacity: spec.capacity,
        })))
    }

    /// Declare a Boolean visibility input [B, 1, U, L] for this exact read.
    /// For a successor L includes the appended rows. The caller supplies
    /// visibility, including the past offset for a causal chunk.
    pub fn kv_visibility_input(
        &mut self,
        name: &str,
        query: &Value,
        state: &KvCache,
    ) -> Result<Value> {
        let state = state.declared()?;
        self.check_edge(&state.edge)?;
        let key = &state.edge.values[0];
        let op = self.ops();
        op.validate_kv_query(query, key)?;
        let q = rank4(&op, query, "KV query")?;
        let k = rank4(&op, key, "KV key")?;
        self.inferred_input(
            name,
            TypeInfo::new(
                DataType::Bool,
                vec![
                    q.shape[0].clone(),
                    nxrt_shape_inference::DimExpr::constant(1),
                    q.shape[2].clone(),
                    k.shape[2].clone(),
                ],
            ),
        )
    }

    pub fn kv_output(&mut self, input: &KvCache, next: &KvCache) -> Result<()> {
        self.bind(&input.declared()?.edge, &next.declared()?.edge)
    }
}

fn rank4(op: &OpBuilder<'_>, value: &Value, role: &str) -> Result<TypeInfo> {
    op.type_info(value)?
        .filter(|t| t.dtype == DataType::Float32 && t.rank() == 4)
        .cloned()
        .ok_or_else(|| invalid(format!("{role} requires rank-4 Float32 BNSH geometry")))
}

impl OpBuilder<'_> {
    fn kv_write_check(
        &self,
        past: &KvCache,
        key: &Value,
        value: &Value,
        update: KvUpdate,
    ) -> Result<()> {
        let past = past.declared()?;
        self.builder.check_write(&past.edge)?;
        let name = &self.builder.check_edge(&past.edge)?.group.name;
        if past.update != update {
            return Err(invalid(format!(
                "KV group {name:?} declares {:?}, not {update:?}; use its declared update",
                past.update
            )));
        }
        let [pk, pv] = &past.edge.values;
        let pk = rank4(self, pk, "past key")?;
        let pv = rank4(self, pv, "past value")?;
        let k = rank4(self, key, "new key")?;
        let v = rank4(self, value, "new value")?;
        for i in [0, 1, 3] {
            if pk.shape[i] != k.shape[i] || pv.shape[i] != v.shape[i] {
                return Err(invalid(format!(
                    "KV group {name:?} update changes batch, head or width (axis {i}); match its past geometry"
                )));
            }
        }
        let count = k.shape[2].as_const();
        if k.shape[2] != v.shape[2] || count == Some(0) {
            return Err(invalid(format!(
                "KV group {name:?} requires an equal, positive key/value update length"
            )));
        }
        let offset = if update == KvUpdate::Append {
            pk.shape[2].as_const()
        } else {
            Some(0)
        };
        let capacity = past.capacity.get() as i64;
        if count.is_some_and(|n| n > capacity)
            || matches!((offset, count), (Some(p), Some(n)) if p.checked_add(n).is_none_or(|end| end > capacity))
        {
            return Err(invalid(format!(
                "KV group {name:?} update exceeds capacity {capacity}; reduce the chunk or use a larger declared cache"
            )));
        }
        Ok(())
    }

    /// Append exactly once, then use the returned version for any number of reads.
    pub fn kv_append(&mut self, past: &KvCache, key: &Value, value: &Value) -> Result<KvCache> {
        self.kv_write_check(past, key, value, KvUpdate::Append)?;
        let [pk, pv] = past.operands();
        let k = append_component(self, pk, key)?;
        let v = append_component(self, pv, value)?;
        self.builder.states.kv.push(KvOp::Update {
            write: KvWrite::Append,
            past: [self.builder.check(pk)?, self.builder.check(pv)?],
            step: [self.builder.check(key)?, self.builder.check(value)?],
            next: [self.builder.check(&k)?, self.builder.check(&v)?],
        });
        Ok(past.successor([k, v]))
    }

    /// Advance through Attention's own past/present ports. Local state keeps
    /// the attention window tail (not the capacity bound) after the full read.
    pub(crate) fn kv_causal_attention(
        &mut self,
        past: &KvCache,
        qkv: [&Value; 3],
        mask: Option<&Value>,
        attributes: &[(&str, Attribute)],
        scores: bool,
        window: Option<&SlidingWindowMask>,
    ) -> Result<(Value, KvCache, Option<Value>)> {
        let (context, pending, scores) =
            self.kv_causal_attention_pending(past, qkv, mask, attributes, scores, window)?;
        Ok((context, pending.finish(self)?, scores))
    }

    pub(crate) fn kv_causal_attention_pending(
        &mut self,
        past: &KvCache,
        qkv: [&Value; 3],
        mask: Option<&Value>,
        attributes: &[(&str, Attribute)],
        scores: bool,
        window: Option<&SlidingWindowMask>,
    ) -> Result<(Value, PendingCausalKv, Option<Value>)> {
        past.check_causal_write(self)?;
        let retention = match &past.0 {
            KvVersion::Transient(_) => None,
            KvVersion::Feedback(state) => match state.update {
                KvUpdate::Append | KvUpdate::UnboundedAppend => None,
                KvUpdate::Local { .. } => {
                    let name = &self.builder.check_edge(&state.edge)?.group.name;
                    Some(window.ok_or_else(|| {
                        invalid(format!(
                            "local KV group {name:?} requires its attention window"
                        ))
                    })?)
                }
                update => {
                    let name = &self.builder.check_edge(&state.edge)?.group.name;
                    return Err(invalid(format!(
                        "KV group {name:?} declares {update:?}; causal Attention feedback requires append or local KV"
                    )));
                }
            },
        };
        let [key, value] = past.operands();
        let (context, [key, value], scores) =
            self.attention_with_past(qkv, [key, value], mask, attributes, scores)?;
        Ok((
            context,
            PendingCausalKv {
                past: past.clone(),
                present: KvBank { key, value },
                retention: retention.cloned(),
            },
            scores,
        ))
    }

    pub(crate) fn attention_with_past(
        &mut self,
        [query, key, value]: [&Value; 3],
        [past_key, past_value]: [&Value; 2],
        mask: Option<&Value>,
        attributes: &[(&str, Attribute)],
        scores: bool,
    ) -> Result<(Value, [Value; 2], Option<Value>)> {
        let mut outputs = self.onnx_multi(
            "Attention",
            if scores { 4 } else { 3 },
            &[
                query.into(),
                key.into(),
                value.into(),
                mask.map_or(Input::Missing, Input::Value),
                past_key.into(),
                past_value.into(),
            ],
            attributes,
        )?;
        let scores = if scores {
            Some(outputs.pop().ok_or_else(|| {
                invalid("Attention omitted QK scores; request its fourth output for sinks")
            })?)
        } else {
            None
        };
        let [context, key, value] = outputs.try_into().map_err(|_| {
            invalid("Attention append must produce context, present key and present value")
        })?;
        Ok((context, [key, value], scores))
    }

    /// Write a contiguous chunk at each lane's nonnegative Int64 offset.
    /// Linear writes must fit. Circular writes wrap the sequence coordinate
    /// only. A chunk must fit within one full capacity in either mode.
    pub fn kv_indexed_update(
        &mut self,
        past: &KvCache,
        key: &Value,
        value: &Value,
        start: &Value,
    ) -> Result<KvCache> {
        let update = past.declared()?.update;
        let KvUpdate::Indexed(mode) = update else {
            return Err(invalid(
                "kv_indexed_update requires fixed storage declared with indexed_kv_input",
            ));
        };
        self.kv_write_check(past, key, value, update)?;
        let [pk, pv] = past.operands();
        let batch = rank4(self, pk, "indexed KV storage")?.shape[0].clone();
        self.kv_control(start, &batch, "write offsets")?;
        let k = indexed_component(self, pk, key, start, mode)?;
        let v = indexed_component(self, pv, value, start, mode)?;
        self.builder.states.kv.push(KvOp::Update {
            write: KvWrite::Indexed {
                start: self.builder.check(start)?,
                mode,
            },
            past: [self.builder.check(pk)?, self.builder.check(pv)?],
            step: [self.builder.check(key)?, self.builder.check(value)?],
            next: [self.builder.check(&k)?, self.builder.check(&v)?],
        });
        Ok(past.successor([k, v]))
    }

    /// Write one physical slot per query row, not a contiguous slice at a start
    /// offset. Supply distinct Int64 [B,T] slots in each lane. Negative
    /// positions count from the end, so -1 aliases the last physical slot.
    pub fn kv_indexed_update_positions(
        &mut self,
        past: &KvCache,
        key: &Value,
        value: &Value,
        positions: &Value,
    ) -> Result<KvCache> {
        self.kv_write_check(past, key, value, KvUpdate::Indexed(IndexedMode::Linear))?;
        let current = rank4(self, key, "indexed KV updates")?;
        let share_grid = current.shape == rank4(self, value, "indexed KV values")?.shape;
        if !self.type_info(positions)?.is_some_and(|ty| {
            ty.dtype == DataType::Int64
                && ty.rank() == 2
                && ty.shape[0] == current.shape[0]
                && ty.shape[1] == current.shape[2]
        }) {
            return Err(invalid(
                "indexed KV physical positions require Int64 [batch, query] matching the updates",
            ));
        }
        let view = self.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        let grid = |op: &mut Self, rows: &Value| {
            let shape = op.shape(rows)?;
            op.onnx("Expand", &[(&view).into(), (&shape).into()], &[])
        };
        let ki = grid(self, key)?;
        let vi = if share_grid {
            ki.clone()
        } else {
            grid(self, value)?
        };
        let scatter = |op: &mut Self, past: &Value, indices: &Value, current: &Value| {
            op.onnx(
                "ScatterElements",
                &[past.into(), indices.into(), current.into()],
                &[("axis", Attribute::Int(2))],
            )
        };
        let [pk, pv] = past.operands();
        let k = scatter(self, pk, &ki, key)?;
        let v = scatter(self, pv, &vi, value)?;
        self.builder.states.kv.push(KvOp::Update {
            write: KvWrite::Positions {
                positions: self.builder.check(positions)?,
            },
            past: [self.builder.check(pk)?, self.builder.check(pv)?],
            step: [self.builder.check(key)?, self.builder.check(value)?],
            next: [self.builder.check(&k)?, self.builder.check(&v)?],
        });
        Ok(past.successor([k, v]))
    }

    /// Read a specific version with standard Attention. The caller supplies any
    /// causal/window mask and guarantees visibility of a key per query row.
    pub fn kv_attention(
        &mut self,
        query: &Value,
        state: &KvCache,
        mask: Option<&Value>,
    ) -> Result<Value> {
        if !matches!(
            state.declared()?.update,
            KvUpdate::Append | KvUpdate::UnboundedAppend
        ) {
            return Err(invalid(
                "kv_attention reads append storage; indexed KV requires valid lengths via kv_indexed_attention and local KV requires its window mask",
            ));
        }
        self.kv_masked_attention(query, state, mask)
    }

    pub(crate) fn kv_masked_attention(
        &mut self,
        query: &Value,
        state: &KvCache,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let state = state.declared()?;
        self.builder.check_edge(&state.edge)?;
        let [key, value] = &state.edge.values;
        let result = self.kv_read(query, key, value, mask)?;
        if state.update == KvUpdate::Append {
            self.builder.states.kv.push(KvOp::Attention {
                state: [self.builder.check(key)?, self.builder.check(value)?],
                query: self.builder.check(query)?,
                mask: mask.map(|v| self.builder.check(v)).transpose()?,
                output: self.builder.check(&result)?,
            });
        }
        Ok(result)
    }

    /// Read a valid prefix or a circular window. The optional Bool
    /// `[B,1,U,C]` mask uses chronological order (column zero is oldest).
    /// Supply at least one visible key per query. This reads one version:
    /// split a chunk if a later write would evict a key needed by an earlier query.
    pub fn kv_indexed_attention(
        &mut self,
        query: &Value,
        state: &KvCache,
        read: IndexedKvRead<'_>,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let state = state.declared()?;
        self.builder.check_edge(&state.edge)?;
        let (oldest, valid_lengths) = match (state.update, read) {
            (KvUpdate::Indexed(IndexedMode::Linear), IndexedKvRead::Prefix { valid_lengths }) => {
                (None, valid_lengths)
            }
            (
                KvUpdate::Indexed(IndexedMode::Circular),
                IndexedKvRead::Circular {
                    oldest,
                    valid_lengths,
                },
            ) => (Some(oldest), valid_lengths),
            (KvUpdate::Indexed(IndexedMode::Circular), _) => {
                return Err(invalid(
                    "circular KV requires the oldest position per row; use IndexedKvRead::Circular",
                ));
            }
            (KvUpdate::Indexed(IndexedMode::Linear), _) => {
                return Err(invalid(
                    "linear KV starts at slot zero; use IndexedKvRead::Prefix",
                ));
            }
            _ => {
                return Err(invalid(
                    "indexed KV read needs fixed-capacity storage; use kv_attention for append state",
                ));
            }
        };
        let [key, value] = &state.edge.values;
        self.validate_kv_query(query, key)?;
        let batch = rank4(self, key, "indexed KV storage")?.shape[0].clone();
        self.kv_control(valid_lengths, &batch, "valid lengths")?;
        if let Some(origin) = oldest {
            self.kv_control(origin, &batch, "oldest positions")?;
        }
        if let Some(mask) = mask {
            self.check_kv_mask(query, key, mask)?;
        }
        let capacity = state.capacity.get() as i64;
        let slots = self.onnx(
            "Range",
            &[Input::I64(0), Input::I64(capacity), Input::I64(1)],
            &[],
        )?;
        // Keep both caches in physical order. Rotate just the visibility
        // information. Subtraction is safe even for an INT64_MAX origin.
        let positions = if let Some(origin) = oldest {
            let origin = self.onnx("Unsqueeze", &[origin.into(), Input::Ints(&[1, 2, 3])], &[])?;
            let distance = self.sub(&slots, &origin)?;
            self.onnx("Mod", &[(&distance).into(), Input::I64(capacity)], &[])?
        } else {
            slots
        };
        let lengths = self.onnx(
            "Unsqueeze",
            &[valid_lengths.into(), Input::Ints(&[1, 2, 3])],
            &[],
        )?;
        let visible = self.onnx("Less", &[(&positions).into(), (&lengths).into()], &[])?;
        let visible = if let Some(mask) = mask {
            let physical;
            let mask = if oldest.is_some() {
                let shape = self.shape(mask)?;
                let indices = self.onnx("Expand", &[(&positions).into(), (&shape).into()], &[])?;
                physical = self.onnx(
                    "GatherElements",
                    &[mask.into(), (&indices).into()],
                    &[("axis", Attribute::Int(3))],
                )?;
                &physical
            } else {
                mask
            };
            self.onnx("And", &[(&visible).into(), mask.into()], &[])?
        } else {
            visible
        };
        read_components(self, query, key, value, Some(&visible))
    }

    fn kv_control(
        &self,
        value: &Value,
        batch: &nxrt_shape_inference::DimExpr,
        role: &str,
    ) -> Result<()> {
        if !self.type_info(value)?.is_some_and(|ty| {
            ty.dtype == DataType::Int64 && ty.rank() == 1 && &ty.shape[0] == batch
        }) {
            return Err(invalid(format!(
                "indexed KV {role} require Int64 [batch] matching the cache"
            )));
        }
        Ok(())
    }

    /// Retain the supplied encoder values as one immutable read-only bank.
    pub fn read_only_kv(&self, key: &Value, value: &Value) -> Result<KvBank> {
        let k = rank4(self, key, "encoder key")?;
        let v = rank4(self, value, "encoder value")?;
        if k.shape[..3] != v.shape[..3] || k.shape[2].as_const() == Some(0) {
            return Err(invalid(
                "encoder K/V require equal batch, head and nonempty sequence geometry",
            ));
        }
        Ok(KvBank {
            key: key.clone(),
            value: value.clone(),
        })
    }

    pub fn kv_cross_attention(
        &mut self,
        query: &Value,
        bank: &KvBank,
        mask: Option<&Value>,
    ) -> Result<Value> {
        self.kv_read(query, &bank.key, &bank.value, mask)
    }

    pub(crate) fn kv_cross_attention_scaled(
        &mut self,
        query: &Value,
        bank: &KvBank,
        scale: f32,
        key_mask: Option<&Value>,
    ) -> Result<Value> {
        self.validate_kv_query(query, &bank.key)?;
        if let Some(mask) = key_mask {
            let key = rank4(self, &bank.key, "encoder key")?;
            if !self.type_info(mask)?.is_some_and(|t| {
                t.dtype == DataType::Bool
                    && t.rank() == 4
                    && t.shape[0] == key.shape[0]
                    && t.shape[1].as_const() == Some(1)
                    && t.shape[2].as_const() == Some(1)
                    && t.shape[3] == key.shape[2]
            }) {
                return Err(invalid(
                    "cross-attention key mask must be Bool [batch, 1, 1, encoder_sequence]",
                ));
            }
        }
        read_components_scaled(self, query, &bank.key, &bank.value, key_mask, Some(scale))
    }

    fn kv_read(
        &mut self,
        query: &Value,
        key: &Value,
        value: &Value,
        mask: Option<&Value>,
    ) -> Result<Value> {
        self.validate_kv_query(query, key)?;
        if let Some(mask) = mask {
            self.check_kv_mask(query, key, mask)?;
        }
        read_components(self, query, key, value, mask)
    }

    fn validate_kv_query(&self, query: &Value, key: &Value) -> Result<()> {
        let q = rank4(self, query, "KV query")?;
        let k = rank4(self, key, "KV key")?;
        let heads = (q.shape[1].as_const(), k.shape[1].as_const());
        if q.shape[0] != k.shape[0]
            || q.shape[3] != k.shape[3]
            || !matches!(heads, (Some(q), Some(k)) if k > 0 && q > 0 && q % k == 0)
            || q.shape[2].as_const() == Some(0)
            || k.shape[2].as_const() == Some(0)
        {
            return Err(invalid(
                "KV attention query must match the state's batch and key width, have a positive multiple of KV heads, and read a nonempty sequence",
            ));
        }
        Ok(())
    }

    fn check_kv_mask(&self, query: &Value, key: &Value, mask: &Value) -> Result<()> {
        let q = rank4(self, query, "KV query")?;
        let k = rank4(self, key, "KV key")?;
        if !self.type_info(mask)?.is_some_and(|t| {
            t.dtype == DataType::Bool
                && t.rank() == 4
                && t.shape[0] == q.shape[0]
                && t.shape[1].as_const() == Some(1)
                && t.shape[2] == q.shape[2]
                && t.shape[3] == k.shape[2]
        }) {
            return Err(invalid(
                "KV attention mask must be Bool [batch, 1, query_tokens, full_kv_tokens]",
            ));
        }
        Ok(())
    }
}

fn append_component(op: &mut OpBuilder<'_>, past: &Value, current: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[past.into(), current.into()],
        &[("axis", Attribute::Int(2))],
    )
}

fn indexed_component(
    op: &mut OpBuilder<'_>,
    past: &Value,
    update: &Value,
    start: &Value,
    mode: IndexedMode,
) -> Result<Value> {
    let mode = mode.as_str();
    op.onnx(
        "TensorScatter",
        &[past.into(), update.into(), start.into()],
        &[
            ("axis", Attribute::Int(2)),
            ("mode", Attribute::String(mode.as_bytes().to_vec())),
        ],
    )
}

fn read_components(
    op: &mut OpBuilder<'_>,
    query: &Value,
    key: &Value,
    value: &Value,
    mask: Option<&Value>,
) -> Result<Value> {
    read_components_scaled(op, query, key, value, mask, None)
}

fn read_components_scaled(
    op: &mut OpBuilder<'_>,
    query: &Value,
    key: &Value,
    value: &Value,
    mask: Option<&Value>,
    scale: Option<f32>,
) -> Result<Value> {
    let mut attrs = vec![("is_causal", Attribute::Int(0))];
    if let Some(scale) = scale {
        attrs.push(("scale", Attribute::Float(scale)));
    }
    op.onnx(
        "Attention",
        &[
            query.into(),
            key.into(),
            value.into(),
            mask.map_or(Input::Missing, Input::Value),
        ],
        &attrs,
    )
}
