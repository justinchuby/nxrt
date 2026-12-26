//! Raw invocation of an opaque graph. Caller-supplied authorities and
//! named results are independent of workflows, slot bindings and publication.
use super::{
    Binding, DataType, Graph, InferenceSession, Result, StateProgram, Tensor, WeightStore, rejected,
};
use crate::ExecutionProviderOrder;
use nxrt_ir::{
    Shape, ValueId,
    state::{
        self, KvHistory, KvPlan, KvRequirements, KvRowInputs, KvRowRegion, NativeKvInput,
        NativeStateVersion,
    },
};
use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
    sync::Arc,
};

mod bundle;
use bundle::BundleBinding;
pub use bundle::BundleOwner;
mod projection;
use projection::{Projection, Wider};
mod shared_input;
pub use shared_input::{SharedStateInput, StateOwner};
mod slots;
pub use slots::{
    BoundInvocation, PendingInvocation, PendingKvChunk, SlotBinding, SlotRecovery, SlotResults,
    SlotTrajectory, StateSlots,
};
mod value;
pub use value::{ExactKvPrefixes, KvOwner, KvRowStore, RowAppend, StateValue, StoredKv};

#[derive(Debug, Clone)]
pub enum StateRequirements {
    Kv {
        capacity: NonZeroUsize,
        constraints: KvRequirements,
    },
    Bundle(Arc<state::BundleSpec>),
}

#[derive(Debug)]
pub enum InvocationType {
    Tensor {
        dtype: DataType,
        shape: Option<Shape>,
    },
    State {
        domain: String,
        name: String,
        /// Constraints on the original state input of this lineage.
        requirements: StateRequirements,
    },
}

#[derive(Debug)]
pub struct InvocationPort {
    pub name: String,
    pub kind: InvocationType,
    id: ValueId,
    lineage: Option<NativeStateVersion>,
}

#[derive(Default)]
pub struct InvocationOutputs {
    tensors: HashMap<String, Tensor>,
    states: HashMap<String, StateValue>,
}
impl InvocationOutputs {
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| {
            rejected(format!(
                "no tensor output {name:?}, check outputs() for its name and type"
            ))
        })
    }
    pub fn state(&self, name: &str) -> Result<&StateValue> {
        self.states.get(name).ok_or_else(|| {
            rejected(format!(
                "no state output {name:?}, check outputs() for its name and type"
            ))
        })
    }
    pub fn into_parts(self) -> (HashMap<String, Tensor>, HashMap<String, StateValue>) {
        (self.tensors, self.states)
    }
}

enum Execution {
    Rows {
        program: StateProgram<KvRowRegion>,
        wider: Option<Wider>,
    },
    Tensor(Box<Projection>),
}
pub struct InvocationSession {
    inputs: Vec<InvocationPort>,
    by_name: HashMap<String, usize>,
    outputs: Vec<InvocationPort>,
    bindings: HashMap<ValueId, SharedStateInput>,
    execution: Execution,
}

fn ports(
    graph: &Graph,
    ids: &[ValueId],
    resolve: impl Fn(ValueId) -> Option<(NativeStateVersion, StateRequirements)>,
) -> Result<Vec<InvocationPort>> {
    ids.iter()
        .map(|&id| {
            let value = graph.value(id);
            let name = value
                .name
                .clone()
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    rejected(format!(
                        "give public graph port {id:?} a name before invocation"
                    ))
                })?;
            let state = resolve(id);
            let lineage = state.as_ref().map(|(v, _)| *v);
            let kind = if let Some((_, requirements)) = state {
                let ty = value
                    .declared_type
                    .as_ref()
                    .and_then(|t| t.opaque_type())
                    .expect("validated opaque value");
                InvocationType::State {
                    domain: ty.domain.clone(),
                    name: ty.name.clone(),
                    requirements,
                }
            } else {
                let dtype = value.tensor_dtype().ok_or_else(|| {
                    rejected(format!(
                        "port {name:?} needs a tensor type or a supported opaque state type"
                    ))
                })?;
                InvocationType::Tensor {
                    dtype,
                    shape: value.tensor_shape().cloned(),
                }
            };
            Ok(InvocationPort {
                id,
                name,
                kind,
                lineage,
            })
        })
        .collect()
}

impl KvOwner {
    fn empty(&self, history: KvHistory) -> Result<StateValue> {
        let empty = |d| Tensor::zeros(DataType::Float32, vec![history.batch, history.heads, 0, d]);
        self.create(
            history,
            [empty(history.key_width)?, empty(history.value_width)?],
        )
    }
}

impl InvocationSession {
    /// Supply one owner per opaque input by its original graph name. This
    /// authorizes sharing but never establishes an output-to-input mapping.
    pub fn new(
        graph: Graph,
        weights: Arc<WeightStore>,
        providers: ExecutionProviderOrder,
        bindings: &[(&str, impl Clone + Into<StateOwner>)],
    ) -> Result<Self> {
        let mut owners = HashMap::new();
        let mut inputs = Vec::new();
        let by_name = graph
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(index, &id)| Some((graph.try_value(id)?.name.clone()?, index)))
            .collect::<HashMap<_, _>>();
        if by_name.len() != graph.inputs().len() {
            return Err(rejected("give each invocation input a unique name".into()));
        }
        for (name, owner) in bindings {
            let index = by_name.get(*name).ok_or_else(|| {
                rejected(format!(
                    "unknown state input {name:?}, supply a declared opaque port"
                ))
            })?;
            let input = graph.inputs()[*index];
            let owner = owner.clone().into();
            if let StateOwner::Kv(kv) = &owner {
                inputs.push(NativeKvInput {
                    input,
                    capacity: kv.capacity(),
                });
            }
            if owners.insert(input, owner).is_some() {
                return Err(rejected(format!(
                    "duplicate owner for input {name:?}, bind it once"
                )));
            }
        }
        let admitted = state::NativeStateGraph::new(graph, &inputs).map_err(rejected)?;
        let (in_ports, out_ports) = Self::signature(&admitted, &owners)?;
        let mut direct = None;
        if let [input] = inputs.as_slice()
            && matches!(&owners[&input.input], StateOwner::Kv(owner) if owner.supports_rows())
            && let Some(region) = admitted.kv_row_region()
        {
            let order = std::iter::once(&providers.primary)
                .chain(&providers.additional)
                .map(|p| p.as_ref())
                .collect::<Vec<_>>();
            direct = StateProgram::select(region, &order)?.program;
        }
        let execution = if let Some(program) = direct {
            // The graph is closed and has no weights in this profile. Keep
            // its source only if a future call can require a wider kernel.
            let dynamic = in_ports.iter().any(|p| match &p.kind {
                InvocationType::Tensor { shape: Some(s), .. } => {
                    s[0].as_static().is_none() || s[2].as_static().is_none()
                }
                _ => false,
            });
            let wider = dynamic.then(|| Wider::new(admitted, weights, providers));
            Execution::Rows { program, wider }
        } else {
            let projection = Projection::new(admitted, weights, providers)?;
            Execution::Tensor(Box::new(projection))
        };
        let mut bindings = HashMap::with_capacity(owners.len());
        for port in &in_ports {
            if let Some(owner) = owners.remove(&port.id) {
                bindings.insert(port.id, SharedStateInput::bind(port, owner)?);
            }
        }
        Ok(Self {
            inputs: in_ports,
            by_name,
            outputs: out_ports,
            bindings,
            execution,
        })
    }

    fn signature(
        admitted: &state::NativeStateGraph,
        owners: &HashMap<ValueId, StateOwner>,
    ) -> Result<(Vec<InvocationPort>, Vec<InvocationPort>)> {
        let graph = admitted.graph();
        let schema = admitted.plan().schema();
        let kv = admitted.plan().kv();
        let mut specs = HashMap::new();
        for &id in graph.inputs() {
            let requirements = match (schema.version(id), owners.get(&id)) {
                (None, None) => continue,
                (Some(_), Some(StateOwner::Bundle(_))) => {
                    let spec = schema.bundle_spec(id).ok_or_else(|| {
                        rejected(format!(
                            "expected a TensorBundle input at {id:?}, check the bound owner"
                        ))
                    })?;
                    StateRequirements::Bundle(Arc::new(spec.clone()))
                }
                (Some(_), Some(StateOwner::Kv(owner))) => {
                    let constraints = kv.and_then(|k| k.requirements(id)).ok_or_else(|| {
                        rejected(format!(
                            "expected a KVCache input at {id:?}, check the bound owner"
                        ))
                    })?;
                    StateRequirements::Kv {
                        capacity: owner.capacity(),
                        constraints,
                    }
                }
                _ => {
                    return Err(rejected(format!(
                        "input {:?} requires exactly one matching owner for an opaque port and none for a tensor",
                        graph.value(id).name
                    )));
                }
            };
            specs.insert(id, requirements);
        }
        let resolve = |id| {
            let v = schema.version(id)?;
            Some((v, specs[&v.root].clone()))
        };
        Ok((
            ports(graph, graph.inputs(), resolve)?,
            ports(graph, graph.outputs(), resolve)?,
        ))
    }

    fn kv_plan(&self) -> Option<&KvPlan> {
        match &self.execution {
            Execution::Rows { program, .. } => Some(program.region().plan()),
            Execution::Tensor(p) => p.kv_plan.as_deref(),
        }
    }
    pub fn inputs(&self) -> &[InvocationPort] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[InvocationPort] {
        &self.outputs
    }
    /// A direct synchronous row claim, or None for the tensor projection.
    pub fn row_provider(&self) -> Option<&str> {
        match &self.execution {
            Execution::Rows { program, .. } => Some(program.provider()),
            Execution::Tensor(_) => None,
        }
    }
    /// Whether a tensor provider has actually been prepared.
    pub fn has_tensor_projection(&self) -> bool {
        match &self.execution {
            Execution::Rows { wider, .. } => wider.as_ref().is_some_and(Wider::ready),
            Execution::Tensor(_) => true,
        }
    }
    fn state_input(&self, name: &str) -> Result<(&InvocationPort, &SharedStateInput)> {
        let port = self
            .by_name
            .get(name)
            .map(|&index| &self.inputs[index])
            .ok_or_else(|| rejected(format!("unknown state input {name:?}, check inputs()")))?;
        let binding = self.bindings.get(&port.id).ok_or_else(|| {
            rejected(format!(
                "{name:?} expects a tensor, supply an opaque input name"
            ))
        })?;
        Ok((port, binding))
    }

    pub fn initial_fields(&self, name: &str, fields: Vec<(&str, Tensor)>) -> Result<StateValue> {
        self.state_input(name)?.1.initial_fields(fields)
    }

    /// Request an empty version only when the graph proves its geometry.
    /// Supply an explicit pair for unresolved axes or an existing prefix.
    pub fn empty(&self, name: &str) -> Result<StateValue> {
        self.shared_state_input(name)?.create_empty(name, None)
    }

    /// Supply logical dimensions for a graph with dynamic or unknown axes.
    pub fn empty_with(&self, name: &str, history: KvHistory) -> Result<StateValue> {
        self.shared_state_input(name)?
            .create_empty(name, Some(history))
    }

    /// Explicit dense Host import, including nonzero and empty histories.
    pub fn initial(&self, name: &str, pair: [Tensor; 2]) -> Result<StateValue> {
        self.shared_state_input(name)?.initial(name, pair)
    }

    /// No implicit feedback. The application owns every returned version.
    pub fn invoke(
        &mut self,
        tensors: &[(&str, &Tensor)],
        states: &[(&str, &StateValue)],
    ) -> Result<InvocationOutputs> {
        self.invoke_selected(tensors, states, None)
    }

    // Raw callers retain all graph results. Managed callers only need
    // backing for explicitly selected state outputs. A closed row claim
    // always has exactly one successor, required by bind_slots.
    fn invoke_selected(
        &mut self,
        tensors: &[(&str, &Tensor)],
        states: &[(&str, &StateValue)],
        selected: Option<&HashSet<ValueId>>,
    ) -> Result<InvocationOutputs> {
        // Check all public names once. State ports occupy a name but never
        // provide a tensor to the KV shape and mask guards.
        let mut feeds = HashMap::with_capacity(self.inputs.len());
        let mut values = HashMap::with_capacity(self.bindings.len());
        for &(name, t) in tensors {
            if feeds.insert(name, Some(t)).is_some() {
                return Err(rejected(format!(
                    "duplicate input {name:?}, bind each port once"
                )));
            }
            let Some(port) = self.by_name.get(name).map(|&i| &self.inputs[i]) else {
                return Err(rejected(format!(
                    "unknown tensor input {name:?}, check inputs()"
                )));
            };
            let InvocationType::Tensor { dtype, .. } = port.kind else {
                return Err(rejected(format!(
                    "input {name:?} requires opaque state, supply a state value"
                )));
            };
            if dtype != t.dtype {
                return Err(rejected(format!(
                    "input {name:?} requires {dtype:?}, got {:?}",
                    t.dtype
                )));
            }
            t.try_as_host_bytes()?;
        }
        let mut symbols = HashMap::new();
        for &(name, value) in states {
            if feeds.insert(name, None).is_some() {
                return Err(rejected(format!(
                    "duplicate input {name:?}, bind each port once"
                )));
            }
            let (port, binding) = self.state_input(name)?;
            binding
                .validate(value)
                .map_err(|e| rejected(format!("input {name:?}: {e}")))?;
            if let Some(spec) = binding.bundle_spec() {
                bundle::bind_symbols(spec, value.dense().expect("validated bundle"), &mut symbols)?;
            }
            values.insert(port.id, value);
        }
        if !symbols.is_empty() {
            for &(name, value) in tensors {
                let InvocationType::Tensor {
                    shape: Some(shape), ..
                } = &self.inputs[self.by_name[name]].kind
                else {
                    continue;
                };
                for (axis, dim) in shape.iter().enumerate() {
                    if let nxrt_ir::Dim::Symbolic(id) = dim
                        && let Some(expected) = symbols.get(id)
                        && value.shape.get(axis) != Some(expected)
                    {
                        return Err(rejected(format!(
                            "input {name:?} axis {axis} must match state extent {expected} for {id:?}, got shape {:?}",
                            value.shape
                        )));
                    }
                }
            }
        }
        if let Some(missing) = self
            .inputs
            .iter()
            .find(|p| !feeds.contains_key(p.name.as_str()))
        {
            return Err(rejected(format!(
                "missing input {:?}, supply {:?} explicitly",
                missing.name, missing.kind
            )));
        }
        let expected = if let Some(plan) = self.kv_plan() {
            plan.bind_successors(
                |name| {
                    let t = feeds.get(name).copied().flatten()?;
                    Some(Binding {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: t.try_as_host_bytes().ok(),
                    })
                },
                |id| values.get(&id).and_then(|v| v.history().ok()),
                |root, index| {
                    let t = values.get(&root)?.dense()?.get(index)?;
                    Some(Binding {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: None,
                    })
                },
            )
            .map_err(rejected)?
        } else {
            HashMap::new()
        };
        match &mut self.execution {
            Execution::Rows { program, wider } => {
                if tensors
                    .iter()
                    .all(|(_, t)| t.shape[0] == 1 && t.shape[2] == 1)
                {
                    row_invoke(program, &self.outputs, tensors, states[0].1, &expected)
                } else {
                    let wider = wider.as_mut().ok_or_else(|| {
                        rejected(
                            "KV row requires one batch and one row, use a dynamic graph for chunks"
                                .into(),
                        )
                    })?;
                    wider
                        .prepare()?
                        .invoke(&self.outputs, tensors, &values, &expected, selected)
                }
            }
            Execution::Tensor(p) => p.invoke(&self.outputs, tensors, &values, &expected, selected),
        }
    }
}

fn row_invoke(
    program: &StateProgram<KvRowRegion>,
    outputs: &[InvocationPort],
    tensors: &[(&str, &Tensor)],
    past: &StateValue,
    expected: &HashMap<ValueId, KvHistory>,
) -> Result<InvocationOutputs> {
    let mut rows = Vec::new();
    let mut masks = Vec::new();
    for &(name, t) in tensors {
        if t.dtype == DataType::Bool {
            masks.push((name, t.try_as_host_bytes()?));
        } else {
            rows.push((
                name,
                t.try_as_slice_f32().ok_or_else(|| {
                    rejected(format!(
                        "KV row {name:?} requires aligned Host FP32 storage"
                    ))
                })?,
            ));
        }
    }
    let h = past.history()?;
    let bound = program
        .region()
        .bind(
            h.length,
            h.heads,
            h.key_width,
            h.value_width,
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )
        .map_err(rejected)?;
    let successor = outputs.last().expect("closed region has a successor");
    let (next, contexts) = past.advance(program, &bound, expected[&successor.id])?;
    let mut result = InvocationOutputs::default();
    for (port, data) in outputs.iter().zip(contexts) {
        result.tensors.insert(
            port.name.clone(),
            Tensor::from_f32(
                &[1, program.region().query_heads(), 1, h.value_width],
                &data,
            )?,
        );
    }
    result.states.insert(successor.name.clone(), next);
    Ok(result)
}
