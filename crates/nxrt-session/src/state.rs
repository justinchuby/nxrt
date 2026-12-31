//! Explicit admission and guarded tensor execution of functional state graphs.
//! The caller owns all histories and chooses which results to publish.
//! [StateHandle] optionally coordinates publication across executors.
//! Use immutable bundles that own their backing and allocation credits.
//! Providers must retain each in-flight use until completion, even on abort.

/// When a fixed invocation acquires and releases its private execution pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedPoolAllocation {
    /// Require a fully funded execution instance at session construction.
    Eager,
    /// Compile at construction and require a movable factory. First use
    /// and use after explicit parking may fail if funding is unavailable.
    OnDemand,
    /// Bind for one call or a contiguous run of complete replacements by
    /// the same component in a SlotFrame. Switch via a private Host cut.
    /// Drop the instance on finish, error or abandonment.
    Scoped,
}

/// The accepted profile and current residency, without waking the program.
#[derive(Clone, Copy, Debug)]
pub struct FixedFeedbackStatus<'a> {
    pub provider: &'a str,
    pub capacity: nxrt_ep_api::state_region::FeedbackCapacity,
    pub state_bytes: usize,
    /// Retained private pool, absent before first bind, while parked or for scoped execution.
    pub resident: Option<nxrt_ep_api::state_region::FeedbackStorage>,
}

/// Ordinary inputs to a stateful call. Borrowed Host inputs are valid
/// only for synchronous execution. State values have separate owners.
/// Pass a slice of named tensor references directly, or explicitly choose
/// `StateInputs::ScopedHost` to lend fixed-width Host buffers.
#[derive(Clone, Copy)]
pub enum StateInputs<'a> {
    Tensors(&'a [(&'a str, &'a Tensor)]),
    ScopedHost(&'a [(&'a str, HostTensorRef<'a>)]),
}

impl<'a, T: AsRef<[(&'a str, &'a Tensor)]> + ?Sized> From<&'a T> for StateInputs<'a> {
    fn from(inputs: &'a T) -> Self {
        Self::Tensors(inputs.as_ref())
    }
}

mod invoke;
pub use invoke::{
    BoundInvocation, BundleOwner, CollectionType, ExactKvPrefixes, HostTransferFootprint,
    InvocationOutputs, InvocationPort, InvocationSession, InvocationType, KvAppendBatch,
    KvAppendFootprint, KvBlocks, KvDirect, KvExport, KvImport, KvOwner, KvRowAccess, KvRowStore,
    KvTransfer, PendingAppendChunk, PendingInvocation, ProjectedKv, RowAppend, RowRead,
    RowReplacement, SharedStateInput, SlotBinding, SlotFrame, SlotRecovery, SlotResults,
    SlotTrajectory, SnapshotIdentity, StateMigration, StateOwner, StateRequirements, StateSlots,
    StateStorageRetention, StateStorageUnits, StateStorageUsage, StateUnitBytes, StateValue,
    StoredKv, TensorKvBinding, TensorLink,
};
mod conv_chain;
pub use conv_chain::{ConvChain, ConvChainState, StagedConvChain};
mod transfer;
pub use transfer::{ResidentTransfer, ResidentTransferLimits, ResidentTransitionCost};
mod feedback;
pub use feedback::growth::{FeedbackResize, HostPrefixCopy, PrefixResize, ResizeCost};
pub use feedback::resident::{
    HostTransition, PendingHostCheckpoint, PendingResidentCheckpoint, PendingResidentStandby,
    PendingResidentStep, PublishedResidentStep, ReadyResidentStep, ResidentCandidate,
    ResidentCycleRun, ResidentFeed, ResidentFeedbackCycle, ResidentFeedbackSession, ResidentHandle,
    ResidentHandoff, ResidentInput, ResidentInputs, ResidentPin, ResidentPrefetch, ResidentReplica,
    ResidentStandby, ResidentState, ResidentTicket, ResidentTransferStep, ResidentTransition,
    ResidentTransitionPrefetch, StagedResidentCheckpoint, StagedResidentInput,
    StagedResidentStandby, StagedResidentTransition,
};
pub use feedback::{
    FeedbackSession, GraphStateBinding, PublishedStep, StagedFeedback, StateDecision, StateExtent,
    TensorSlot, TensorState, TensorStateSpec,
};
pub use nxrt_ir::state::KvBinding;
mod region;
pub use region::{
    FixedBundleBinding, FixedBundleDrain, FixedBundleProgram, FixedBundleStep, FixedBundleUpload,
    FixedBundleVersion, FixedHostReadback, FixedOutputReadback, LocalFixedBundleDrain,
    PendingFixedBundle, PendingFixedBundleStep, PreparedFixedBundle, PreservedFixedBundleStep,
    ReadyFixedBundleStep, StateDecline, StateProgram, StateSelection,
};
mod publication;
pub use publication::{
    ForkPoint, PublicationGuard, StateConflict, StateHandle, StateVersion, VersionPin,
    WriteCancellation, WriteOutcome, WriteReceipt, WriteTicket,
};

use crate::{HostTensorRef, InferenceSession, Result, SessionBuilder, SessionError, Tensor};
use nxrt_ir::{
    DataType, Graph,
    state::{self, Binding, KvPlan},
};
use nxrt_loader::WeightStore;
use std::sync::Arc;

/// A plan and its matching private session. Keeping them together prevents
/// using a feedback proof with a different graph.
pub struct StateSession {
    session: InferenceSession,
    plan: KvPlan,
    // One successful shape-only signature, never data, pointers or a sequence.
    // A mask or write offset always takes the full check, even at identical shapes.
    signature: Vec<InputSignature>,
}

struct InputSignature {
    name: String,
    dtype: DataType,
    shape: Vec<usize>,
}

fn rejected(reason: String) -> SessionError {
    SessionError::UnsupportedExecutionState { reason }
}

/// Retain the source names and known ranks while the builder owns the graph.
/// IoMeta uses [] for both scalars and unknown rank. Graph IDs are arena-local.
fn prepare_tensor(
    builder: SessionBuilder,
    graph: Graph,
    weights: Arc<WeightStore>,
) -> Result<InferenceSession> {
    let ports = |ids: &[nxrt_ir::ValueId]| {
        ids.iter()
            .map(|&id| {
                let v = graph.value(id);
                (v.name.clone().unwrap_or_default(), v.rank())
            })
            .collect::<Vec<_>>()
    };
    let inputs = ports(graph.inputs());
    let outputs = ports(graph.outputs());
    let session = builder.model_graph(graph, weights).build()?;
    require_explicit_state(&session)?;
    for (side, source, logical, ids) in [
        ("input", inputs, session.inputs(), session.graph().inputs()),
        (
            "output",
            outputs,
            session.outputs(),
            session.graph().outputs(),
        ),
    ] {
        if source.len() != logical.len() {
            return Err(rejected(format!(
                "prepared {side} count changed from {} to {}, preserve the source signature",
                source.len(),
                logical.len()
            )));
        }
        for ((name, rank), (meta, &id)) in source.into_iter().zip(logical.iter().zip(ids)) {
            let prepared_rank = session.graph().value(id).rank();
            if name != meta.name || (rank.is_some() && rank != prepared_rank) {
                return Err(rejected(format!(
                    "prepared {side} {:?} has rank {prepared_rank:?}, preserve source port {name:?} and its rank {rank:?} in order",
                    meta.name
                )));
            }
        }
    }
    Ok(session)
}

/// Results follow executable graph order. The logical I/O list alone cannot
/// prove that a private optimizer preserved the feedback mapping.
fn require_explicit_state(session: &InferenceSession) -> Result<()> {
    let graph = session.graph();
    for (side, logical, ids) in [
        ("input", session.inputs(), graph.inputs()),
        ("output", session.outputs(), graph.outputs()),
    ] {
        if logical.len() != ids.len() {
            return Err(rejected(format!(
                "prepared {side} count changed from {} to {}, preserve every state program port",
                logical.len(),
                ids.len()
            )));
        }
        for (index, (port, &id)) in logical.iter().zip(ids).enumerate() {
            let Some(value) = graph.try_value(id) else {
                return Err(rejected(format!(
                    "missing prepared {side} {index} for {:?}, keep every public port in the optimized graph",
                    port.name
                )));
            };
            let named = value.name.as_deref().unwrap_or_default() == port.name;
            let typed =
                port.dtype == DataType::Undefined || value.tensor_dtype() == Some(port.dtype);
            // Compare concrete dimensions only. Symbol IDs are local to each
            // graph and the original dynamic guards still run on invocation.
            let compatible = port.shape.is_empty()
                || value.tensor_shape().is_some_and(|shape| {
                    shape.len() == port.shape.len()
                        && shape
                            .iter()
                            .zip(&port.shape)
                            .all(|(a, b)| !a.is_static() || !b.is_static() || a == b)
                });
            if !named || !typed || !compatible {
                return Err(rejected(format!(
                    "prepared {side} {index} requires {:?} {:?} {:?}, got {:?} {:?} {:?}. Preserve port order, names and tensor types during optimization",
                    port.name,
                    port.dtype,
                    port.shape,
                    value.name,
                    value.tensor_dtype(),
                    value.tensor_shape()
                )));
            }
        }
    }
    // Refuse implicit node cursors that explicit inputs cannot roll back.
    session.visit_initial_node_execution_states(|path, codec| {
        Err(format!(
            "implicit node state at {path} ({}) cannot be rolled back by the caller. Supply explicit state ports through every enclosing subgraph or use ordinary execution without transactional replay",
            codec.portable_schema()
        )
        .into())
    })
}

/// Check imported requirements and malformed nodes lacking a domain import
/// before dead code, local function or control-flow rewriting can hide them.
pub(super) fn require_portable(graph: &Graph) -> Result<()> {
    if state::uses_state_domain(graph) {
        let version = graph.opset_import(state::DOMAIN);
        let revision = version.map_or_else(|| "missing".into(), |v| v.to_string());
        return Err(rejected(format!(
            "{} opset {revision} cannot execute through tensor I/O. Bind native state ports to a supported region or export a standard tensor graph",
            state::DOMAIN
        )));
    }
    for nested in graph
        .subgraphs()
        .values()
        .chain(graph.model_functions.values().map(|f| &f.body))
    {
        require_portable(nested)?;
    }
    Ok(())
}

impl SessionBuilder {
    /// Request guarded KV semantics for all declared pairs together. A structural
    /// miss fails this explicit request. Use ordinary model_graph for unbound
    /// tensor execution, which does not require a match or allocate a plan.
    pub fn build_kv_graph(
        self,
        graph: Graph,
        weights: Arc<WeightStore>,
        bindings: &[state::KvBinding],
    ) -> Result<StateSession> {
        let plan = state::recognize_kv(&graph, bindings).ok_or_else(|| {
            rejected(format!(
                "cannot prove KV writes and readers for {bindings:?}, use ordinary tensor execution"
            ))
        })?;
        StateSession::build(self, graph, weights, plan)
    }
}

// The external feeds and the pinned state use the same executor path.
// Views exist only during the synchronous call. Neither a signature nor
// a feedback successor can keep an address from the call.
trait StateFeed<'a>: nxrt_tensor::input::RunInput + Copy {
    fn slot(value: &'a Tensor) -> Result<Self>;
    fn guard_bytes(&self) -> Option<&[u8]>;
    fn execute(session: &mut InferenceSession, inputs: &[(&str, Self)]) -> Result<Vec<Tensor>>;
}

impl<'a> StateFeed<'a> for &'a Tensor {
    fn slot(value: &'a Tensor) -> Result<Self> {
        Ok(value)
    }
    fn guard_bytes(&self) -> Option<&[u8]> {
        self.try_as_host_bytes().ok()
    }
    fn execute(session: &mut InferenceSession, inputs: &[(&str, Self)]) -> Result<Vec<Tensor>> {
        session.run(inputs)
    }
}

impl<'a> StateFeed<'a> for HostTensorRef<'a> {
    fn slot(value: &'a Tensor) -> Result<Self> {
        Ok(value.borrow_host()?)
    }
    fn guard_bytes(&self) -> Option<&[u8]> {
        self.try_as_bytes().ok()
    }
    fn execute(session: &mut InferenceSession, inputs: &[(&str, Self)]) -> Result<Vec<Tensor>> {
        session.run_scoped_host_inputs(inputs)
    }
}

impl StateSession {
    fn build(
        builder: SessionBuilder,
        graph: Graph,
        weights: Arc<WeightStore>,
        plan: KvPlan,
    ) -> Result<Self> {
        // Refuse the option even on a device where it would currently be a
        // no-op. Placement must never change a promised lossless KV export.
        if builder.decode_precision != crate::DecodePrecision::Model {
            return Err(rejected(
                "FP32 KV requires model precision, disable decoder precision rewriting".into(),
            ));
        }
        let session = prepare_tensor(builder, graph, weights)?;
        Ok(Self {
            session,
            plan,
            signature: Vec::new(),
        })
    }

    /// Inspect provider placement on the prepared graph. Its IDs are local
    /// to this graph and may differ from those in the source plan.
    pub fn graph(&self) -> &Graph {
        self.session.graph()
    }

    pub fn plan(&self) -> &KvPlan {
        &self.plan
    }

    /// No state is retained across calls. Dropping an unsuccessful candidate
    /// leaves the caller's previous version available for retry.
    /// Use [StateInputs::ScopedHost] to lend fixed-width inputs synchronously.
    pub fn run<'a>(&mut self, inputs: impl Into<StateInputs<'a>>) -> Result<Vec<Tensor>> {
        match inputs.into() {
            StateInputs::Tensors(ts) => self.run_checked(ts),
            StateInputs::ScopedHost(ts) => self.run_checked(ts),
        }
    }

    fn run_checked<'a, I: StateFeed<'a>>(&mut self, inputs: &[(&str, I)]) -> Result<Vec<Tensor>> {
        if !self.signature.is_empty()
            && self.signature.len() == inputs.len()
            && self.signature.iter().zip(inputs).all(|(sig, &(name, t))| {
                sig.name == name && sig.dtype == t.dtype() && sig.shape == t.shape()
            })
        {
            return I::execute(&mut self.session, inputs);
        }
        let mut feeds = std::collections::HashMap::with_capacity(inputs.len());
        for &(name, tensor) in inputs {
            if feeds.insert(name, tensor).is_some() {
                return Err(rejected(format!("duplicate state graph input {name:?}")));
            }
        }
        self.plan
            .bind(|name| {
                let t = feeds.get(name)?;
                Some(Binding {
                    dtype: t.dtype(),
                    shape: t.shape(),
                    data: if matches!(t.dtype(), DataType::Bool | DataType::Int64) {
                        t.guard_bytes()
                    } else {
                        None
                    },
                })
            })
            .map_err(rejected)?;
        let outputs = I::execute(&mut self.session, inputs)?;
        if !self.plan.has_value_guards() {
            self.signature.truncate(inputs.len());
            for (index, &(name, t)) in inputs.iter().enumerate() {
                if let Some(s) = self.signature.get_mut(index) {
                    name.clone_into(&mut s.name);
                    s.dtype = t.dtype();
                    t.shape().clone_into(&mut s.shape);
                } else {
                    self.signature.push(InputSignature {
                        name: name.to_owned(),
                        dtype: t.dtype(),
                        shape: t.shape().to_vec(),
                    });
                }
            }
        }
        Ok(outputs)
    }
}
