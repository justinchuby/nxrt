//! Opt-in binding between a selected package and tensor stage preparation.

use anyhow::Context;
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_model_io::GraphArtifacts;
use nxrt_session::{ContextResolution, EmbeddedEpContext, compute_stage_fingerprint_if};
use onnx_model_package::{PreparedProfile, PreparedSelection, PreparedTarget};

/// Explicit host approval for one authenticated wrapper and exact target.
/// Deny execution by returning an error from the authorization callback.
pub enum EpContextApproval {
    /// The provider validates its embedded binary without a separate claim.
    Native,
    /// Require the primary plugin to accept this authenticated compatibility string.
    Plugin(String),
}

/// Create a resolver for [`nxrt_session::SessionResources::ep_context_resolver`].
/// Supply an independently derived, immutable profile for these resources.
/// Bind a new resolver when the deployment configuration changes. Include the
/// embedded wrapper format in the profile to distinguish other artifact kinds.
///
/// The host must authenticate the full target and exact bytes together with
/// any plugin claim. Authorization failures propagate to the session builder.
/// Only absent or incompatible targets fall back to ordinary runtime planning.
/// Source files must remain immutable through lazy stage preparation.
pub fn packaged_ep_context(
    artifacts: GraphArtifacts,
    profile: PreparedProfile,
    byte_limit: u64,
    authorize: impl Fn(&PreparedTarget, &[u8]) -> anyhow::Result<EpContextApproval>
    + Send
    + Sync
    + 'static,
) -> impl Fn(&Graph, &WeightStore) -> ContextResolution + Send + Sync + 'static {
    move |graph, weights| {
        // Wait for an actual tensor stage. A foreign device or ABI should
        // never fault in a model's weights just to discover a cache miss.
        let candidates = artifacts.prepared_graphs(&profile)?;
        if candidates.is_empty() {
            return Ok(None);
        }
        let Some(live) =
            compute_stage_fingerprint_if(graph, weights, |id| candidates.contains(id))?
        else {
            return Ok(None);
        };
        let target = PreparedTarget {
            graph: live.graph,
            weights: live.weights,
            profile: profile.clone(),
        };
        let mut verdict = None;
        let selected = artifacts.load_prepared(&target, byte_limit, |target, bytes| {
            verdict = Some(authorize(target, bytes));
            matches!(verdict, Some(Ok(_)))
        });
        // Preserve the host's cause before propagating the package rejection.
        let approval = verdict
            .transpose()
            .context("authorize prepared EPContext")?;
        let PreparedSelection::Admitted(wrapper) = selected? else {
            return Ok(None);
        };
        let compatibility =
            match approval.context("missing host approval for prepared EPContext")? {
                EpContextApproval::Native => None,
                EpContextApproval::Plugin(claim) => Some(claim),
            };
        Ok(Some(EmbeddedEpContext {
            wrapper,
            compatibility,
        }))
    }
}
