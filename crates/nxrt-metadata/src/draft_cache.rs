//! State transfer between successive proposal calls.

/// Describes which prior values an autoregressive proposal step consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalCacheMode {
    /// Carry the existing cache and append each step.
    GrowCache,
    /// Supply an empty cache and carry only the hidden state.
    HiddenThreaded,
}
