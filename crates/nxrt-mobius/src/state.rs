//! Graph-local state authoring. Execution and publication of state are caller-owned.
mod rng;
#[cfg(test)]
mod tests;
pub use rng::{PhiloxSeed, RngState};

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
    component::ComponentArtifact,
};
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
pub(crate) struct Declarations(Vec<Declaration>);

impl Declarations {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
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
    depth: usize,
}

impl<const N: usize> Edge<N> {
    fn successor(&self, values: [Value; N]) -> Self {
        Self {
            declaration: self.declaration,
            anchor: self.anchor.clone(),
            values,
            depth: self.depth + 1,
        }
    }
}

struct Port {
    input: String,
    output: String,
    shape: Shape,
    role: Option<StatePortRole>,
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
        properties: None,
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

impl GraphBuilder {
    fn declare<const N: usize>(
        &mut self,
        mut group: DecoderStateGroup,
        ports: [Port; N],
        dtype: DataType,
        layer: Option<usize>,
        max_append: Option<NonZeroUsize>,
    ) -> Result<Edge<N>> {
        if group.name.is_empty() || self.states.0.iter().any(|d| d.group.name == group.name) {
            return Err(invalid(format!(
                "group {:?} is empty or already declared; use a distinct component-local state name",
                group.name
            )));
        }
        let dtype_name = match dtype {
            DataType::Float32 => "float32",
            DataType::Uint32 => "uint32",
            _ => return Err(invalid(format!("unsupported state port dtype {dtype:?}"))),
        };
        let mut names = std::collections::BTreeSet::new();
        for port in &ports {
            for name in [&port.input, &port.output] {
                self.vacant(name)?;
                if !names.insert(name)
                    || self
                        .states
                        .0
                        .iter()
                        .any(|d| d.group.ports.iter().any(|p| p.output == *name))
                {
                    return Err(invalid(format!(
                        "state port {name:?} is already declared; select unique input and output names"
                    )));
                }
            }
            let batch_axis = layer.map(|_| 0);
            let contract = TensorContract {
                dtype: dtype_name.into(),
                shape: port
                    .shape
                    .iter()
                    .map(|&dim| self.state_dimension(dim))
                    .collect::<Result<_>>()?,
                optional: false,
                batch_layout: batch_axis.map_or(BatchLayout::Shared, |axis| {
                    BatchLayout::RequestAligned { axis }
                }),
                padding: Vec::new(),
            };
            let initializer = (dtype == DataType::Float32).then(|| {
                let mut initial = contract.clone();
                if max_append.is_some() {
                    initial.shape[2] = TensorDimension::Fixed(0);
                }
                DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: initial,
                    value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                }
            });
            group.ports.push(DecoderStatePort {
                input: port.input.clone(),
                output: port.output.clone(),
                role: port.role,
                layer,
                batch_axis,
                contract,
                initializer,
                recurrence: max_append.map_or(ShapeRecurrence::Invariant, |_| {
                    ShapeRecurrence::Bounded {
                        axis: 2,
                        max: String::new(),
                    }
                }),
                maximum_extent: max_append.map(NonZeroUsize::get),
            });
        }
        let mut values = Vec::with_capacity(N);
        for port in ports {
            values.push(self.input(&port.input, dtype, port.shape)?);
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
        let declaration = self.states.0.len();
        self.states.0.push(Declaration {
            group,
            inputs,
            outputs: None,
        });
        Ok(Edge {
            values,
            declaration,
            anchor,
            depth: 0,
        })
    }

    fn check_edge<const N: usize>(&self, state: &Edge<N>) -> Result<&Declaration> {
        let anchor = self.check(&state.anchor)?;
        self.states
            .0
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
        let decl = &self.states.0[input.declaration];
        if input.depth != 0 || next.depth == 0 || input.anchor != next.anchor {
            return Err(invalid(format!(
                "incompatible or stale feedback for group {:?}; bind its original input to a successor from the same declaration",
                decl.group.name
            )));
        }
        let names: Vec<_> = decl.group.ports.iter().map(|p| p.output.clone()).collect();
        for (i, (name, value)) in names.iter().zip(&next.values).enumerate() {
            self.vacant(name)?;
            self.require_state_output(value)?;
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
        self.states.0[input.declaration].outputs = Some(outputs);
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
        if matches!(encoding, StateEncoding::ExperimentalV1) && !self.states.is_empty() {
            return Err(MobiusError::UnsupportedStateExport(
                "pkg.nxrt.state v1 is not enabled; use the portable opset-29 tensor graph and its feedback contract",
            ));
        }
        let declarations = std::mem::take(&mut self.states).0;
        let origin = self.origin();
        let graph = self.finish_graph()?;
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
        Ok(ComponentArtifact::new(graph, groups, origin))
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvUpdate {
    Append,
    Indexed,
}

/// A persistent version of a graph-local key/value pair. Reads never mutate it.
#[derive(Clone, Debug)]
pub struct KvCache {
    edge: Edge<2>,
    update: KvUpdate,
    capacity: NonZeroUsize,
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
            KvUpdate::Append,
            StateAliasing::Forbidden,
        )
    }

    pub(crate) fn indexed_kv_input(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        aliasing: StateAliasing,
    ) -> Result<KvCache> {
        self.declare_kv(
            name,
            layer,
            spec,
            spec.capacity.get().into(),
            KvUpdate::Indexed,
            aliasing,
        )
    }

    fn declare_kv(
        &mut self,
        name: &str,
        layer: usize,
        spec: KvSpec,
        past: Dim,
        update: KvUpdate,
        aliasing: StateAliasing,
    ) -> Result<KvCache> {
        if spec.batch == Dim::Static(0) || i64::try_from(spec.capacity.get()).is_err() {
            return Err(invalid(format!(
                "KV group {name:?} requires positive batch and int64 capacity; got {:?} / {}",
                spec.batch, spec.capacity
            )));
        }
        let append = update == KvUpdate::Append;
        let (input, output) = if append {
            ("past_key_values", "present")
        } else {
            ("past_state", "present_state")
        };
        let port = |suffix, role, width: NonZeroUsize| Port {
            input: format!("{input}.{layer}.{suffix}"),
            output: format!("{output}.{layer}.{suffix}"),
            shape: vec![
                spec.batch,
                spec.heads.get().into(),
                past,
                width.get().into(),
            ],
            role: Some(role),
        };
        let edge = self.declare(
            group(
                name.into(),
                StateKind::FullAttention,
                "head_major_bnsh",
                if append {
                    StateUpdate::Append
                } else {
                    StateUpdate::Replace
                },
                aliasing,
                append.then_some(2),
            ),
            [
                port("key", StatePortRole::Key, spec.key_width),
                port("value", StatePortRole::Value, spec.value_width),
            ],
            DataType::Float32,
            Some(layer),
            append.then_some(spec.capacity),
        )?;
        Ok(KvCache {
            edge,
            update,
            capacity: spec.capacity,
        })
    }

    pub fn kv_output(&mut self, input: &KvCache, next: &KvCache) -> Result<()> {
        self.bind(&input.edge, &next.edge)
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
        let [pk, pv] = &past.edge.values;
        let key = append_component(self, pk, key)?;
        let value = append_component(self, pv, value)?;
        Ok(KvCache {
            edge: past.edge.successor([key, value]),
            ..past.clone()
        })
    }

    pub(crate) fn kv_indexed_update(
        &mut self,
        past: &KvCache,
        key: &Value,
        value: &Value,
        start: &Value,
    ) -> Result<KvCache> {
        self.kv_write_check(past, key, value, KvUpdate::Indexed)?;
        let [pk, pv] = &past.edge.values;
        let key = indexed_component(self, pk, key, start)?;
        let value = indexed_component(self, pv, value, start)?;
        Ok(KvCache {
            edge: past.edge.successor([key, value]),
            ..past.clone()
        })
    }

    /// Read a specific version with standard Attention. The caller supplies any
    /// causal/window mask and guarantees visibility of a key per query row.
    pub fn kv_attention(
        &mut self,
        query: &Value,
        state: &KvCache,
        mask: Option<&Value>,
    ) -> Result<Value> {
        self.builder.check_edge(&state.edge)?;
        let [key, value] = &state.edge.values;
        let q = rank4(self, query, "KV query")?;
        let k = rank4(self, key, "KV key")?;
        let heads = (q.shape[1].as_const(), k.shape[1].as_const());
        if q.shape[0] != k.shape[0]
            || q.shape[3] != k.shape[3]
            || !matches!(heads, (Some(q), Some(k)) if k > 0 && q > 0 && q.is_multiple_of(k))
            || q.shape[2].as_const() == Some(0)
            || k.shape[2].as_const() == Some(0)
        {
            return Err(invalid(
                "KV attention query must match the state's batch and key width, have a positive multiple of KV heads, and read a nonempty sequence",
            ));
        }
        if let Some(mask) = mask
            && !self.type_info(mask)?.is_some_and(|t| {
                t.dtype == DataType::Bool
                    && t.rank() == 4
                    && t.shape[0] == q.shape[0]
                    && t.shape[1].as_const() == Some(1)
                    && t.shape[2] == q.shape[2]
                    && t.shape[3] == k.shape[2]
            })
        {
            return Err(invalid(
                "KV attention mask must be Bool [batch, 1, query_tokens, full_kv_tokens]",
            ));
        }
        read_components(self, query, key, value, mask)
    }
}

pub(crate) fn append_component(
    op: &mut OpBuilder<'_>,
    past: &Value,
    current: &Value,
) -> Result<Value> {
    op.onnx(
        "Concat",
        &[past.into(), current.into()],
        &[("axis", Attribute::Int(2))],
    )
}

pub(crate) fn indexed_component(
    op: &mut OpBuilder<'_>,
    past: &Value,
    update: &Value,
    start: &Value,
) -> Result<Value> {
    op.onnx(
        "TensorScatter",
        &[past.into(), update.into(), start.into()],
        &[
            ("axis", Attribute::Int(2)),
            ("mode", Attribute::String(b"linear".to_vec())),
        ],
    )
}

pub(crate) fn read_components(
    op: &mut OpBuilder<'_>,
    query: &Value,
    key: &Value,
    value: &Value,
    mask: Option<&Value>,
) -> Result<Value> {
    op.onnx(
        "Attention",
        &[
            query.into(),
            key.into(),
            value.into(),
            mask.map_or(Input::Missing, Input::Value),
        ],
        &[("is_causal", Attribute::Int(0))],
    )
}
