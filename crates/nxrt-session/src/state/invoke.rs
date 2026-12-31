//! Raw invocation of a state graph. Caller-supplied authorities and
//! named results are independent of workflows, slot bindings and publication.
use super::{
    Binding, DataType, Graph, InferenceSession, Result, StateInputs, StateProgram, Tensor,
    WeightStore, rejected,
};
use crate::{SessionOutput, SessionResources};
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

mod inputs;
use inputs::{Feeds, Input};
mod collection;
pub use collection::CollectionType;
mod bundle;
use bundle::BundleBinding;
pub use bundle::BundleOwner;
mod fixed;
mod rows;
use rows::Rows;
mod projection;
use projection::{Projection, Wider};
mod shared_input;
pub use shared_input::{SharedStateInput, StateMigration, StateOwner};
mod slots;
pub use slots::{
    BoundInvocation, PendingAppendChunk, PendingInvocation, SlotBinding, SlotFrame, SlotRecovery,
    SlotResults, SlotTrajectory, StateSlots, TensorLink,
};
mod replacement;
pub use replacement::RowReplacement;
mod value;
pub(super) use value::SnapshotIdentity;
pub use value::{
    ExactKvPrefixes, HostTransferFootprint, KvAppendBatch, KvAppendFootprint, KvBlocks, KvDirect,
    KvExport, KvImport, KvOwner, KvRowAccess, KvRowStore, KvTransfer, ProjectedKv, RowAppend,
    RowRead, StateStorageRetention, StateStorageUnits, StateStorageUsage, StateUnitBytes,
    StateValue, StoredKv,
};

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
    /// Ordinary ONNX collection output, never a feedback field.
    Collection(CollectionType),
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
    append: Option<(usize, String)>,
}

impl InvocationPort {
    fn bind_dimensions(
        &self,
        actual: &[usize],
        symbols: &mut HashMap<nxrt_ir::SymbolId, usize>,
    ) -> Result<()> {
        let name = &self.name;
        let InvocationType::Tensor {
            shape: Some(shape), ..
        } = &self.kind
        else {
            return Ok(());
        };
        if shape.len() != actual.len() {
            return Err(rejected(format!(
                "input {name:?} requires rank {}, got {:?}, supply all declared axes",
                shape.len(),
                actual
            )));
        }
        for (axis, (&dim, &extent)) in shape.iter().zip(actual).enumerate() {
            let expected = match dim {
                nxrt_ir::Dim::Static(n) => n,
                nxrt_ir::Dim::Symbolic(id) => *symbols.entry(id).or_insert(extent),
            };
            if extent != expected {
                return Err(rejected(format!(
                    "input {name:?} axis {axis} must match state extent {expected} for {dim:?}, got shape {actual:?}, align the invocation inputs"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct InvocationOutputs {
    outputs: HashMap<String, SessionOutput>,
    states: HashMap<String, StateValue>,
}
impl InvocationOutputs {
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.output(name)?.as_tensor().ok_or_else(|| {
            rejected(format!(
                "output {name:?} is a collection, use output() to read it"
            ))
        })
    }
    /// Ordinary graph result, independent of any state successor.
    pub fn output(&self, name: &str) -> Result<&SessionOutput> {
        self.outputs.get(name).ok_or_else(|| {
            rejected(format!(
                "no ordinary output {name:?}, check outputs() for its name and type"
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
    pub fn into_parts(self) -> (HashMap<String, SessionOutput>, HashMap<String, StateValue>) {
        (self.outputs, self.states)
    }
}

enum Execution {
    Fixed(Box<fixed::Fixed>),
    Appends,
    Replacements {
        plan: Arc<KvPlan>,
        writes: Vec<state::KvReplacement>,
        readers: Option<Box<replacement::Readers>>,
    },
    Rows {
        rows: Box<Rows>,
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
    state_allocator: Option<crate::HostTensorAllocator>,
}

mod admission;
use admission::InvocationGraph;
pub use admission::TensorKvBinding;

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
    /// Select the Host allocator for future state staging and bundle appends.
    /// Defaults to the first Host-accessible provider in the execution order.
    /// Does not change existing snapshots, graph placement or row dispatch.
    pub fn set_state_allocator(&mut self, allocator: crate::HostTensorAllocator) {
        self.state_allocator = Some(allocator);
    }

    /// Check the complete named tensor shape signature before choosing a
    /// prepared session. No tensor data, state, allocation from an owner or
    /// provider execution is needed. Unknown ranks impose no constraint.
    /// This does not check dtypes, state compatibility, capacity or contents.
    /// [Self::invoke] still validates the actual call.
    pub fn check_tensor_shapes(&self, shapes: &[(&str, &[usize])]) -> Result<()> {
        let mut symbols = HashMap::new();
        let mut seen = HashSet::with_capacity(shapes.len().min(self.inputs.len()));
        for &(name, shape) in shapes {
            let Some(&index) = self.by_name.get(name) else {
                return Err(rejected(format!(
                    "unknown tensor input {name:?}, check inputs()"
                )));
            };
            let port = &self.inputs[index];
            if !matches!(port.kind, InvocationType::Tensor { .. }) {
                return Err(rejected(format!(
                    "input {name:?} is not a tensor, supply only tensor shapes"
                )));
            }
            if !seen.insert(index) {
                return Err(rejected(format!(
                    "duplicate input {name:?}, bind each shape once"
                )));
            }
            port.bind_dimensions(shape, &mut symbols)?;
        }
        for (index, port) in self.inputs.iter().enumerate() {
            if matches!(port.kind, InvocationType::Tensor { .. }) && !seen.contains(&index) {
                return Err(rejected(format!(
                    "missing tensor shape for {:?}, supply all tensor input shapes",
                    port.name
                )));
            }
        }
        Ok(())
    }

    fn kv_plan(&self) -> Option<&KvPlan> {
        match &self.execution {
            Execution::Appends | Execution::Fixed(_) => None,
            Execution::Replacements { plan, .. } => Some(plan),
            Execution::Rows { rows, .. } => Some(&rows.plan),
            Execution::Tensor(p) => p.kv_plan.as_deref(),
        }
    }
    pub fn inputs(&self) -> &[InvocationPort] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[InvocationPort] {
        &self.outputs
    }
    /// A direct synchronous EP row claim. Pure store writes need no EP.
    pub fn row_provider(&self) -> Option<&str> {
        match &self.execution {
            Execution::Rows { rows, .. } => Some(rows.provider()),
            Execution::Replacements { readers, .. } => readers.as_ref().map(|r| r.rows.provider()),
            Execution::Tensor(_) | Execution::Appends | Execution::Fixed(_) => None,
        }
    }
    /// Inspect the fixed profile and current pool without binding it.
    pub fn fixed_feedback(&self) -> Option<crate::state::FixedFeedbackStatus<'_>> {
        match &self.execution {
            Execution::Fixed(plan) => Some(plan.program.status()),
            _ => None,
        }
    }
    /// Drop private feedback buffers and the optional Device replica
    /// between calls. Keep compiled code and all caller-owned Host cuts.
    /// Reports the pool relinquished by this invocation. Use the governor
    /// to observe completed memory reclamation.
    /// None means already parked, non-fixed, or no EP factory. The next
    /// invocation can fail to reacquire capacity and may be retried.
    pub fn park_fixed_feedback(&mut self) -> Option<nxrt_ep_api::state_region::FeedbackStorage> {
        match &mut self.execution {
            Execution::Fixed(plan) => plan.program.park(),
            _ => None,
        }
    }

    /// Whether full-history tensor execution has been prepared.
    /// Ordinary tensor producers before a row kernel do not export history.
    pub fn has_tensor_projection(&self) -> bool {
        self.tensor_projection_graph().is_some()
    }

    /// Inspect placement on a prepared tensor projection without triggering
    /// lowering. Node IDs belong to this graph and can differ from the source.
    pub fn tensor_projection_graph(&self) -> Option<&Graph> {
        match &self.execution {
            Execution::Appends | Execution::Fixed(_) => None,
            Execution::Rows { wider, .. } => wider.as_ref()?.graph(),
            Execution::Replacements { readers, .. } => readers.as_ref()?.wider.graph(),
            Execution::Tensor(p) => Some(p.graph()),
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
    pub fn invoke<'a>(
        &mut self,
        tensors: impl Into<StateInputs<'a>>,
        states: &[(&str, &StateValue)],
    ) -> Result<InvocationOutputs> {
        self.invoke_selected(tensors.into(), states, None)
    }

    // Raw callers retain all graph results. Managed callers only need
    // backing for explicitly selected state outputs. All returned versions
    // still need validation, including unselected tuple replacements.
    fn invoke_selected(
        &mut self,
        tensors: StateInputs<'_>,
        states: &[(&str, &StateValue)],
        selected: Option<&HashSet<ValueId>>,
    ) -> Result<InvocationOutputs> {
        // Check all public names once. State ports occupy a name but never
        // provide a tensor to the KV shape and mask guards.
        let mut feeds = Feeds {
            source: tensors,
            named: HashMap::with_capacity(self.inputs.len()),
        };
        let mut values = HashMap::with_capacity(self.bindings.len());
        for (name, t) in tensors.iter() {
            if feeds.named.insert(name, Some(t)).is_some() {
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
            if dtype != t.dtype() {
                return Err(rejected(format!(
                    "input {name:?} requires {dtype:?}, got {:?}",
                    t.dtype()
                )));
            }
            t.bytes()?;
        }
        let mut symbols = HashMap::new();
        let mut segmented = Vec::new();
        for &(name, value) in states {
            if feeds.named.insert(name, None).is_some() {
                return Err(rejected(format!(
                    "duplicate input {name:?}, bind each port once"
                )));
            }
            let (port, binding) = self.state_input(name)?;
            binding
                .validate(value)
                .map_err(|e| rejected(format!("input {name:?}: {e}")))?;
            if let Some(spec) = binding.bundle_spec() {
                value.bind_fields(spec, &mut symbols)?;
                if value.dense().is_none() && !matches!(self.execution, Execution::Appends) {
                    if matches!(self.execution, Execution::Fixed(_)) {
                        return Err(rejected(format!(
                            "fixed feedback input {name:?} is segmented. Supply a dense Host checkpoint or use tensor invocation"
                        )));
                    }
                    segmented.push((port.id, value));
                }
            }
            values.insert(port.id, value);
        }
        // A tensor stage sees only its own inputs. Join public dimensions
        // before splitting the call, even when the only connection between
        // two inputs is a shared symbol (e.g. mask width and gather count).
        let split =
            matches!(&self.execution, Execution::Rows {rows, ..} if rows.needs_dimension_join());
        if split || !symbols.is_empty() || self.kv_plan().is_some_and(KvPlan::has_tensor_history) {
            for (name, value) in tensors.iter() {
                self.inputs[self.by_name[name]].bind_dimensions(value.shape(), &mut symbols)?;
            }
        }
        if let Some(missing) = self
            .inputs
            .iter()
            .find(|p| !feeds.named.contains_key(p.name.as_str()))
        {
            return Err(rejected(format!(
                "missing input {:?}, supply {:?} explicitly",
                missing.name, missing.kind
            )));
        }
        // Only a tensor consumer needs a contiguous field. Keep this
        // projection private to the call and leave every retained pin intact.
        let mut projected;
        if !segmented.is_empty() {
            projected = HashMap::with_capacity(segmented.len());
            for &(_, source) in &segmented {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    projected.entry(source.snapshot_key())
                {
                    entry.insert(source.projected_bundle(self.state_allocator.as_ref())?);
                }
            }
            for (id, source) in segmented {
                values.insert(id, &projected[&source.snapshot_key()]);
            }
        }
        let tensor = |name: &str| {
            let t = feeds.named.get(name).copied().flatten()?;
            Some(Binding {
                dtype: t.dtype(),
                shape: t.shape(),
                data: t.bytes().ok(),
            })
        };
        let reader_symbols = match &self.execution {
            Execution::Replacements {
                readers: Some(r), ..
            } if !r.bound_by_source => Some(symbols.clone()),
            _ => None,
        };
        let state::BoundKvTransitions {
            successors: expected,
            row_counts,
        } = if let Some(plan) = self.kv_plan() {
            plan.bind_successors(
                tensor,
                |id| values.get(&id).and_then(|v| v.history().ok()),
                |root, index| {
                    let t = values.get(&root)?.dense()?.get(index)?;
                    Some(Binding {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: None,
                    })
                },
                symbols,
            )
            .map_err(rejected)?
        } else {
            state::BoundKvTransitions::default()
        };
        match &mut self.execution {
            Execution::Fixed(plan) => plan.invoke(
                self.state_allocator
                    .as_ref()
                    .expect("fixed admission requires Host storage"),
                tensors,
                &values,
            ),
            Execution::Appends => {
                let allocator = self
                    .state_allocator
                    .as_ref()
                    .expect("append admission requires Host storage");
                let mut result = InvocationOutputs::default();
                for port in &self.outputs {
                    let root = port.lineage.expect("proven bundle output").root;
                    let (axis, name) = port.append.as_ref().expect("proven append");
                    let step = feeds.named[name.as_str()].expect("public append step");
                    let retain = selected.is_none_or(|ids| ids.contains(&port.id));
                    if let Some(value) =
                        values[&root].append_field(*axis, step, allocator, retain)?
                    {
                        result.states.insert(port.name.clone(), value);
                    }
                }
                Ok(result)
            }
            Execution::Replacements {
                writes, readers, ..
            } => {
                let read = if let Some(r) = readers {
                    // Query count is independent of the number of slots written.
                    // A row proof may require more than ordinary tensor execution.
                    // Decline before any page is detached, never retry after staging.
                    let counts = if let Some(symbols) = reader_symbols {
                        r.rows
                            .plan
                            .bind_successors(
                                tensor,
                                |id| {
                                    expected
                                        .get(&id)
                                        .copied()
                                        .or_else(|| values.get(&id)?.history().ok())
                                },
                                |_, _| None,
                                symbols,
                            )
                            .ok()
                            .and_then(|b| b.row_counts)
                    } else {
                        row_counts
                    };
                    let Some(count) = r.rows.direct_counts(counts) else {
                        return r.wider.prepare()?.invoke(
                            &self.outputs,
                            tensors,
                            &values,
                            &expected,
                            selected,
                            self.state_allocator.as_ref(),
                        );
                    };
                    Some((&mut r.rows, count))
                } else {
                    None
                };
                replacement::invoke(
                    writes,
                    &self.outputs,
                    &feeds,
                    values,
                    &expected,
                    selected,
                    read,
                )
            }
            Execution::Rows { rows, wider } => {
                if let Some(count) = rows.direct_counts(row_counts) {
                    rows.invoke(&self.outputs, &feeds, &values, &expected, selected, count)
                } else {
                    let fallback = wider.as_mut().ok_or_else(|| {
                        rejected(
                            "KV operands exceed the static row profile, check append and query shapes"
                                .into(),
                        )
                    })?;
                    fallback.prepare()?.invoke(
                        &self.outputs,
                        tensors,
                        &values,
                        &expected,
                        selected,
                        self.state_allocator.as_ref(),
                    )
                }
            }
            Execution::Tensor(p) => p.invoke(
                &self.outputs,
                tensors,
                &values,
                &expected,
                selected,
                self.state_allocator.as_ref(),
            ),
        }
    }
}
