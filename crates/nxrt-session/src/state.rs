//! Explicit admission and guarded tensor execution of functional state graphs.
//! The caller owns all histories and chooses which results to publish.
//! [StateHandle] optionally coordinates publication across executors.
//! Use immutable bundles that own their backing and allocation credits.
//! Providers must retain each in-flight use until completion, even on abort.
mod conv_chain;
pub use conv_chain::{ConvChain, ConvChainState, StagedConvChain};
mod feedback;
pub use feedback::growth::{FeedbackGrowth, GrowthCost, HostPrefixCopy, PrefixGrowth};
pub use feedback::resident::{
    PendingResidentStep, PublishedResidentStep, ReadyResidentStep, ResidentCandidate,
    ResidentFeedbackCycle, ResidentFeedbackSession, ResidentGrowth, ResidentGrowthCost,
    ResidentHandoff, ResidentPrefetch, ResidentReplica, ResidentState, ResidentTransfer,
    ResidentTransferLimits, StagedResidentGrowth,
};
pub use feedback::{
    FeedbackSession, GraphStateBinding, PublishedStep, StagedFeedback, StateDecision, StateExtent,
    TensorSlot, TensorState, TensorStateSpec,
};
mod region;
pub use region::{StateDecline, StateProgram, StateSelection};
mod publication;
pub use publication::{
    StateConflict, StateHandle, StateVersion, VersionPin, WriteCancellation, WriteOutcome,
    WriteReceipt, WriteTicket,
};

use crate::{InferenceSession, Result, SessionBuilder, SessionError, Tensor};
use nxrt_ir::{
    DataType, Graph,
    state::{self, Binding, KvPlan},
};
use nxrt_loader::WeightStore;
use std::sync::Arc;

/// A plan and its matching private session. Keeping them together prevents
/// accidentally running the decomposition without the original domain guards.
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

/// Check imported requirements and malformed nodes lacking a domain import
/// before dead code, local function or control-flow rewriting can hide them.
pub(super) fn require_portable(graph: &Graph) -> Result<()> {
    let version = graph.opset_import(state::DOMAIN);
    if version.is_some() || graph.nodes().values().any(|n| n.domain() == state::DOMAIN) {
        let revision = version.map_or_else(|| "missing".into(), |v| v.to_string());
        return Err(rejected(format!(
            "{} opset {revision} requires explicit admission via build_state_graph, or supply portable ONNX",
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
        feedback: &[state::KvFeedback],
    ) -> Result<StateSession> {
        let plan = state::recognize_kv(&graph, feedback).ok_or_else(|| {
            rejected(format!(
                "cannot prove KV writes and readers for {feedback:?}, use ordinary tensor execution"
            ))
        })?;
        StateSession::build(self, graph, weights, plan)
    }

    /// Admit an explicit pkg.nxrt.state v1 graph, expand it once, then let
    /// each provider prepare the standard graph using its normal policy.
    pub fn build_state_graph(
        self,
        graph: Graph,
        weights: Arc<WeightStore>,
    ) -> Result<StateSession> {
        let (graph, plan) = state::expand_kv(graph).map_err(rejected)?;
        StateSession::build(self, graph, weights, plan)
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
        let session = builder.model_graph(graph, weights).build()?;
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
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        if !self.signature.is_empty()
            && self.signature.len() == inputs.len()
            && self.signature.iter().zip(inputs).all(|(sig, &(name, t))| {
                sig.name == name && sig.dtype == t.dtype && sig.shape == t.shape
            })
        {
            return self.session.run(inputs);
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
                    dtype: t.dtype,
                    shape: &t.shape,
                    data: if matches!(t.dtype, DataType::Bool | DataType::Int64) {
                        t.try_as_host_bytes().ok()
                    } else {
                        None
                    },
                })
            })
            .map_err(rejected)?;
        let outputs = self.session.run(inputs)?;
        if !self.plan.has_value_guards() {
            self.signature.truncate(inputs.len());
            for (index, &(name, t)) in inputs.iter().enumerate() {
                if let Some(s) = self.signature.get_mut(index) {
                    name.clone_into(&mut s.name);
                    s.dtype = t.dtype;
                    t.shape.as_slice().clone_into(&mut s.shape);
                } else {
                    self.signature.push(InputSignature {
                        name: name.to_owned(),
                        dtype: t.dtype,
                        shape: t.shape.to_vec(),
                    });
                }
            }
        }
        Ok(outputs)
    }
}
