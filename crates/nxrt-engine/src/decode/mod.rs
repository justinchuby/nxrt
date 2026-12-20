//! Native decoder input policies and step interface. Legacy paged execution is only used by differential tests.
use crate::TokenId;
use crate::logits_batch::LogitsBatch;
#[cfg(test)]
use anyhow::Context;
#[cfg(test)]
use nxrt_metadata::{LoopStatePair, PositionProgram};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;
#[cfg(test)]
use nxrt_model_io::{GraphIo, TensorInfo};
#[cfg(test)]
use nxrt_ort::{
    DecodeSession, DecodeSessionOptions, Session, StaticCacheDecodeOptions,
    StaticCacheDecodeSession,
};
#[cfg(test)]
use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
mod logits;
mod metadata;
#[cfg(test)]
mod resolved_io;
#[cfg(test)]
mod state;
#[cfg(test)]
mod step;
mod values;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use logits::extract_next_token_logits_from_outputs;
pub(crate) use metadata::{KeySequenceLengthsPolicy, key_sequence_lengths_policy};
#[cfg(test)]
pub(crate) use metadata::{SharedKvOffer, detect_model_decode_path};
#[cfg(test)]
pub(crate) use state::DecodeState;
#[cfg(test)]
pub(crate) use step::{run_decode_session_logits, run_decode_step};
pub(crate) use values::clone_value;

#[cfg(test)]
use logits::{extract_logits_value_next, extract_logits_value_sequence};

#[cfg(test)]
#[derive(Debug, Clone)]
/// Model-I/O strategy used to construct the appropriate [`DecodeBackend`].
pub(crate) enum ModelDecodePath {
    /// Explicit generic static-cache execution. Metadata loading no longer
    /// selects this path; callers must opt into the low-level static-cache API.
    StaticCache,
    PastPresent {
        shared_buffer: bool,
        max_len: Option<usize>,
        sliding_window: Option<usize>,
        /// Number of pinned leading attention-sink tokens (StreamingLLM), kept
        /// alongside the sliding window. `None`/`0` disables sink retention.
        sink_tokens: Option<usize>,
    },
    Generic,
}

/// Low-level step execution boundary for Native decoding.
///
/// Implementations produce logits and maintain or rewind their local KV buffer
/// cursor. Callers decide which tokens to feed, when to stop, and how logical
/// KV state participates in generation.
pub(crate) trait DecodeBackend {
    fn decode(&mut self, token_ids: &[TokenId], past_len: usize) -> anyhow::Result<LogitsBatch>;
    /// Greedy fast path: run the decode step and return only the argmax token
    /// id of the final position, or `None` when this backend cannot select the
    /// token internally (the caller then falls back to [`Self::decode`] plus
    /// host-side sampling). Only valid when no logit processors run and greedy
    /// sampling is requested — the caller must enforce those preconditions.
    fn decode_argmax(
        &mut self,
        _token_ids: &[TokenId],
        _past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        Ok(None)
    }
}

#[cfg(test)]
enum DecodeRunner {
    StaticCache(Box<StaticCacheDecodeSession<'static>>),
    PastPresent(Box<DecodeSession<'static>>),
    // Kept for the planned native DecodeState runner construction path.
    #[allow(dead_code)]
    Native(Box<crate::native_decode::NativeDecodeSession>),
}

#[cfg(test)]
impl DecodeRunner {
    fn as_backend(&mut self) -> &mut dyn DecodeBackend {
        match self {
            DecodeRunner::StaticCache(runner) => runner.as_mut(),
            DecodeRunner::PastPresent(runner) => runner.as_mut(),
            DecodeRunner::Native(runner) => runner.as_mut(),
        }
    }

    /// The native runner iff it carries recurrent (Gated-DeltaNet SSM / conv1d)
    /// state, for the speculative recurrent-state commit. Every other runner —
    /// and a pure-dense native runner — answers `None`, so the commit machinery
    /// stays inert outside hybrid recurrent targets.
    fn native_recurrent_mut(&mut self) -> Option<&mut crate::native_decode::NativeDecodeSession> {
        match self {
            DecodeRunner::Native(runner) if runner.has_recurrent_state() => Some(runner.as_mut()),
            _ => None,
        }
    }
}

// A logical provider step is the narrowest exposed ORT execution boundary.
// Keep each physical step distinct (static-cache decode may loop), and disclose
// unknown completed work when this boundary fails during internal binding/readback.
#[cfg(test)]
fn observed_provider_step<T>(
    tokens: usize,
    total_len: usize,
    run: impl FnOnce() -> nxrt_ort::Result<T>,
) -> nxrt_ort::Result<T> {
    let observation = crate::execution_metrics::ForwardObservation::new(
        crate::execution_metrics::ExecutedTokens(tokens),
        crate::execution_metrics::SequenceLength(total_len),
        crate::execution_metrics::ForwardRows(1),
    );
    match run() {
        Ok(value) => {
            observation.completed();
            Ok(value)
        }
        Err(error) => {
            crate::execution_metrics::uncovered_operation();
            Err(error)
        }
    }
}

#[cfg(test)]
impl DecodeBackend for DecodeSession<'static> {
    fn decode(&mut self, token_ids: &[TokenId], past_len: usize) -> anyhow::Result<LogitsBatch> {
        let total_len = past_len + token_ids.len();
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let attention_mask = vec![1_i64; total_len];
        let position_ids = (past_len..total_len)
            .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let logits = observed_provider_step(token_ids.len(), total_len, || {
            self.step(&input_ids, &attention_mask, &position_ids)
        })?;
        let _extract = nxrt_tracer::prof_span!("engine.logits_to_vec");
        extract_logits_value_sequence(&logits).map(LogitsBatch::from_host_rows)
    }

    fn decode_argmax(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        let prepare_span = nxrt_tracer::prof_span!("engine.ort_prepare_inputs");
        let total_len = past_len + token_ids.len();
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let attention_mask = vec![1_i64; total_len];
        let position_ids = (past_len..total_len)
            .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        drop(prepare_span);
        let token = observed_provider_step(token_ids.len(), total_len, || {
            self.step_argmax(&input_ids, &attention_mask, &position_ids)
        })?;
        Ok(Some(token))
    }
}

#[cfg(test)]
impl DecodeBackend for StaticCacheDecodeSession<'static> {
    fn decode(&mut self, token_ids: &[TokenId], _past_len: usize) -> anyhow::Result<LogitsBatch> {
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        if self.current_len() == 0 {
            let position_ids = (0..input_ids.len())
                .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let logits = observed_provider_step(input_ids.len(), input_ids.len(), || {
                self.prefill(&input_ids, &position_ids)
            })?;
            extract_logits_value_sequence(&logits).map(LogitsBatch::from_host_rows)
        } else {
            let mut logits = Vec::with_capacity(input_ids.len());
            for &token in &input_ids {
                let pos =
                    i64::try_from(self.current_len()).context("position id exceeds i64 range")?;
                let value =
                    observed_provider_step(1, self.current_len().saturating_add(1), || {
                        self.step(&[token], &[pos])
                    })?;
                logits.push(extract_logits_value_next(&value)?);
            }
            Ok(LogitsBatch::from_host_rows(logits))
        }
    }
}
