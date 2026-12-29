//! Shared typed graph construction and model contracts.
//!
//! Runtime source mapping and execution stay with the caller's admitted weight
//! owner. Frontends interpret their source formats before calling Mobius.
#![forbid(unsafe_code)]
pub mod assembly;
pub mod builder;
pub mod component;
pub mod functional;
pub mod import_host;
pub mod io;
pub mod metadata;
pub mod models;
pub mod nn;
pub mod proposal;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/support/quality.rs"]
mod quality;
pub mod state;
use nxrt_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};

#[derive(Debug, thiserror::Error)]
pub enum MobiusError {
    #[error("invalid model graph construction: {0}")]
    InvalidArgument(String),
    #[error("unsupported model state export: {0}")]
    UnsupportedStateExport(&'static str),
    #[error("construct model graph IR: {0}")]
    Ir(#[from] nxrt_ir::IrError),
    #[error("validate model graph topology: {0}")]
    Graph(#[from] nxrt_ir::GraphError),
}
pub type Result<T> = std::result::Result<T, MobiusError>;
