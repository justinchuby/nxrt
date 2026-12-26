//! Validate the authored schema before any private provider upgrade.
use nxrt_ir::Graph;
use nxrt_session::{InferenceSession, SessionError};

pub fn at_source(mut graph: Graph) -> Result<InferenceSession, Box<SessionError>> {
    graph.normalize_domains();
    nxrt_loader::validate_model_for_native_execution(&graph)
        .map_err(|error| Box::new(SessionError::from(error)))?;
    InferenceSession::from_graph(graph).map_err(Box::new)
}
