//! Persistent engine and draft generation session state.

use crate::config::SessionId;
use crate::decode::{DecodeState, ModelDecodePath};
use crate::kv_bridge::KvModelInfo;
use crate::logits::TokenId;
use nxrt_kv::PagedKvCache;
use nxrt_ort::Session;
use std::sync::Arc;

pub(crate) struct EngineSession {
    /// Logical token context retained across turns.
    pub(crate) tokens: Vec<TokenId>,
    /// Prefix length currently materialized in `decode_state.past`.
    pub(crate) kv_token_count: usize,
    /// ORT-managed past tensors retained between calls.
    pub(crate) decode_state: DecodeState,
    /// Optional draft-model state aligned to this target sequence.
    pub(crate) draft: Option<Box<DraftSession>>,
    /// Latched once the device sampled fast path reports it is unavailable, so
    /// the incremental generate path (which rebuilds its transient decode-loop
    /// backend every step) stops retrying it and stays on the host sampler.
    pub(crate) sampled_fastpath_failed: bool,
}

pub(crate) struct DraftModel {
    pub(crate) session: Arc<Session>,
    pub(crate) decode_path: ModelDecodePath,
    pub(crate) io: Option<nxrt_metadata::DecoderAbi>,
    pub(crate) kv_model: Option<KvModelInfo>,
    pub(crate) kv_cache: PagedKvCache,
}

pub(crate) struct DraftSession {
    pub(crate) seq: SessionId,
    pub(crate) tokens: Vec<TokenId>,
    pub(crate) kv_token_count: usize,
    pub(crate) decode_state: DecodeState,
}
