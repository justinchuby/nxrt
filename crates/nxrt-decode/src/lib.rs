//! Shared incremental decode contracts independent of the execution backend.
#![forbid(unsafe_code)]

pub mod batch;
pub mod feature_draft;
mod proposal;
pub mod recurrent_head;
pub use proposal::{ProposalSession, ProposalSnapshot, ProposalTensorView};
