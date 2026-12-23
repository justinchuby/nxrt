//! Raw invocation of an opaque graph. Caller-supplied authorities and
//! named results are independent of workflows, slot bindings and publication.
use super::{
    Binding, DataType, Graph, InferenceSession, Result, StateProgram, Tensor, WeightStore, rejected,
};
use crate::ExecutionProviderOrder;
use nxrt_ir::{
    Shape, ValueId,
    state::{
        self, KvHistory, KvOp, KvPlan, KvRequirements, KvRowInputs, KvRowRegion, KvSource,
        NativeKvInput,
    },
};
use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
    sync::Arc,
};

mod projection;
use projection::{Projection, Wider};
mod shared_input;
pub use shared_input::SharedStateInput;
mod slots;
pub use slots::{
    BoundInvocation, PendingInvocation, SlotBinding, SlotResults, SlotTrajectory, StateSlots,
};
mod value;
pub use value::{KvOwner, KvRowStore, RowAppend, StateValue, StoredKv};

#[derive(Debug)]
pub enum InvocationType {
    Tensor {
        dtype: DataType,
        shape: Option<Shape>,
    },
    State {
        domain: String,
        name: String,
        capacity: NonZeroUsize,
        /// Constraints on the original state input of this lineage.
        requirements: KvRequirements,
    },
}

#[derive(Debug)]
pub struct InvocationPort {
    pub name: String,
    pub kind: InvocationType,
    id: ValueId,
    root: Option<ValueId>,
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
    owners: HashMap<ValueId, KvOwner>,
    execution: Execution,
}

fn ports(
    graph: &Graph,
    ids: &[ValueId],
    roots: &HashMap<ValueId, ValueId>,
    plan: &KvPlan,
    owners: &HashMap<ValueId, KvOwner>,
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
            let root = roots.get(&id).copied();
            let kind = if let Some(input) = root {
                let ty = value
                    .declared_type
                    .as_ref()
                    .and_then(|t| t.opaque_type())
                    .expect("validated opaque value");
                InvocationType::State {
                    domain: ty.domain.clone(),
                    name: ty.name.clone(),
                    capacity: owners[&input].capacity(),
                    requirements: plan.requirements(input).expect("validated native root"),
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
                root,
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
        bindings: &[(&str, KvOwner)],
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
                    "unknown state input {name:?}, supply a declared KVCache port"
                ))
            })?;
            let input = graph.inputs()[*index];
            if owners.insert(input, owner.clone()).is_some() {
                return Err(rejected(format!(
                    "duplicate owner for input {name:?}, bind it once"
                )));
            }
            inputs.push(NativeKvInput {
                input,
                capacity: owner.capacity(),
            });
        }
        let mut direct = None;
        if let [input] = inputs.as_slice()
            && owners[&input.input].supports_rows()
            && let Some(region) = KvRowRegion::native(&graph, *input).map_err(rejected)?
        {
            let order = std::iter::once(&providers.primary)
                .chain(&providers.additional)
                .map(|p| p.as_ref())
                .collect::<Vec<_>>();
            direct = StateProgram::select(region, &order)?.program;
        }
        let (in_ports, out_ports, execution) = if let Some(program) = direct {
            let (a, b) = Self::signature(&graph, program.region().plan(), &owners)?;
            // The graph is closed and has no weights in this profile. Keep
            // its source only if a future call can require a wider kernel.
            let dynamic = a.iter().any(|p| match &p.kind {
                InvocationType::Tensor { shape: Some(s), .. } => {
                    s[0].as_static().is_none() || s[2].as_static().is_none()
                }
                _ => false,
            });
            let wider = dynamic.then(|| Wider::new(graph, inputs[0], weights, providers));
            (a, b, Execution::Rows { program, wider })
        } else {
            // Keep only the source signature, never a second copy of the graph.
            let admitted = state::NativeKvGraph::new(graph, &inputs).map_err(rejected)?;
            let (a, b) = Self::signature(admitted.graph(), admitted.plan(), &owners)?;
            let projection = Projection::new(admitted, &inputs, weights, providers)?;
            (a, b, Execution::Tensor(Box::new(projection)))
        };
        Ok(Self {
            inputs: in_ports,
            by_name,
            outputs: out_ports,
            owners,
            execution,
        })
    }

    fn signature(
        graph: &Graph,
        plan: &KvPlan,
        owners: &HashMap<ValueId, KvOwner>,
    ) -> Result<(Vec<InvocationPort>, Vec<InvocationPort>)> {
        let mut roots = owners
            .keys()
            .map(|&input| (input, input))
            .collect::<HashMap<_, _>>();
        for op in plan.source_operations() {
            if let KvOp::Update {
                past: KvSource::Native(parent),
                next: KvSource::Native(child),
                ..
            } = op
            {
                roots.insert(child, roots[&parent]);
            }
        }
        Ok((
            ports(graph, graph.inputs(), &roots, plan, owners)?,
            ports(graph, graph.outputs(), &roots, plan, owners)?,
        ))
    }

    fn plan(&self) -> &KvPlan {
        match &self.execution {
            Execution::Rows { program, .. } => program.region().plan(),
            Execution::Tensor(p) => &p.plan,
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
    fn state_input(&self, name: &str) -> Result<(ValueId, KvRequirements, &KvOwner)> {
        let port = self
            .by_name
            .get(name)
            .map(|&index| &self.inputs[index])
            .ok_or_else(|| rejected(format!("unknown state input {name:?}, check inputs()")))?;
        let InvocationType::State { requirements, .. } = port.kind else {
            return Err(rejected(format!(
                "{name:?} expects a tensor, supply a KVCache input name"
            )));
        };
        Ok((port.id, requirements, &self.owners[&port.id]))
    }

    /// Request an empty version only when the graph proves its geometry.
    /// Supply an explicit pair for unresolved axes or an existing prefix.
    pub fn empty(&self, name: &str) -> Result<StateValue> {
        let (_, r, _) = self.state_input(name)?;
        let history = r.empty_history().ok_or_else(|| {
            rejected(format!(
                "cannot infer an empty KVCache for {name:?} with {r:?}, supply dimensions via empty_with() or nonempty history via initial()"
            ))
        })?;
        self.empty_with(name, history)
    }

    /// Supply logical dimensions for a graph with dynamic or unknown axes.
    pub fn empty_with(&self, name: &str, history: KvHistory) -> Result<StateValue> {
        let (_, r, owner) = self.state_input(name)?;
        if history.length != 0 || !r.accepts(history) {
            return Err(rejected(format!(
                "cannot initialize {name:?} with {history:?}, supply compatible empty dimensions for {r:?} or existing rows via initial()"
            )));
        }
        owner.empty(history)
    }

    /// Explicit dense Host import, including nonzero and empty histories.
    pub fn initial(&self, name: &str, pair: [Tensor; 2]) -> Result<StateValue> {
        let (_, r, owner) = self.state_input(name)?;
        let ([batch, heads, length, key_width], [_, _, _, value_width]) =
            (pair[0].shape.as_slice(), pair[1].shape.as_slice())
        else {
            return Err(rejected(format!(
                "KVCache {name:?} requires rank-four key and value tensors, got {:?} and {:?}",
                pair[0].shape, pair[1].shape
            )));
        };
        let history = KvHistory {
            batch: *batch,
            heads: *heads,
            length: *length,
            key_width: *key_width,
            value_width: *value_width,
        };
        if !r.accepts(history) || history.length > owner.capacity().get() {
            return Err(rejected(format!(
                "KVCache {name:?} got {history:?}, supply {r:?} within capacity {}",
                owner.capacity()
            )));
        }
        owner.create(history, pair)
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
        let mut seen = HashSet::new();
        let mut feeds = HashMap::new();
        let mut values = HashMap::new();
        for &(name, t) in tensors {
            if !seen.insert(name) {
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
                    "input {name:?} requires opaque pkg.nxrt.state::KVCache, supply a state value"
                )));
            };
            if dtype != t.dtype {
                return Err(rejected(format!(
                    "input {name:?} requires {dtype:?}, got {:?}",
                    t.dtype
                )));
            }
            t.try_as_host_bytes()?;
            feeds.insert(name, t);
        }
        for &(name, value) in states {
            if !seen.insert(name) {
                return Err(rejected(format!(
                    "duplicate input {name:?}, bind each port once"
                )));
            }
            let (id, requirements, owner) = self.state_input(name)?;
            if !owner.owns(value) {
                return Err(rejected(format!(
                    "foreign KVCache owner for {name:?}, explicitly bind the same owner in both sessions"
                )));
            }
            if !requirements.accepts(value.history()) {
                return Err(rejected(format!(
                    "KVCache {name:?} requires {requirements:?}, got {:?}",
                    value.history()
                )));
            }
            values.insert(id, value);
        }
        if let Some(missing) = self.inputs.iter().find(|p| !seen.contains(p.name.as_str())) {
            return Err(rejected(format!(
                "missing input {:?}, supply {:?} explicitly",
                missing.name, missing.kind
            )));
        }
        let plan = self.plan();
        let expected = plan
            .bind_successors(
                |name| {
                    let t = feeds.get(name)?;
                    Some(Binding {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: t.try_as_host_bytes().ok(),
                    })
                },
                |id| values.get(&id).map(|v| v.history()),
            )
            .map_err(rejected)?;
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
    let h = past.history();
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
