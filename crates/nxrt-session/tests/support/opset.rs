//! Exercise provider admission at the authored revision independently of
//! automatic conversion. Keep all other session optimizations enabled.
use nxrt_ir::Graph;
use nxrt_session::{InferenceSession, SessionError};

pub fn at_source(graph: Graph) -> Result<InferenceSession, Box<SessionError>> {
    InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "none")
        .build()
        .map_err(Box::new)
}
