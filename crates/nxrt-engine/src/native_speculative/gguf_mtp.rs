//! Native Multi-Token Prediction (MTP) sidecar runner.
//!
//! Loads a GGUF draft onto the same native device as the target and shares
//! the hidden-state protocol across admitted draft architectures:
//!   - `prefill(prompt, H_tgt[0..n])`: feeds `(prompt, [0, H_0, ..., H_{n-2}])`
//!     at positions `0..n-1` and retains `pending_h = H_{n-1}`.
//!   - `draft(anchor, base_pos, k)`: runs `k` single-token `S=1` forwards
//!     chaining `(anchor, pending_h) -> (d_1, h_0) -> ... -> (d_k, h_{k-1})`.
//!   - `accept(base_pos, accepted_draft, H_verify[0..=accepted])`: rewinds MTP
//!     KV in place to `base_pos + 1` (since `base_pos` was already computed with
//!     exact `pending_h`), refreshes `base_pos + 1 .. base_pos + 1 + accepted`
//!     with exact target `H_verify[0..accepted]` in one batched 1-layer forward,
//!     and updates `pending_h = H_verify[accepted]`.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};

use nxrt_session::Tensor;
use onnx_gguf_importer as gguf;

use crate::TokenId;
use crate::engine::{EngineResources, GgufImportPolicy};
use crate::native_decode::{NativeDecodeLoadOptions, NativeDecodeSession, RecurrentStateSnapshot};
use crate::native_model_source::NativeModelSource;

pub(crate) struct GgufMtpRunner {
    connected: crate::native_decode::connected::Cache,
    path: PathBuf,
    hidden_width: usize,
    session: NativeDecodeSession,
    /// Deferred exact-hidden KV catch-up tokens from the previous `accept()`,
    /// fused with the next step's `draft[0]` (`anchor`) into ONE `(m + 1)`-token
    /// forward that computes only the final row's logits.
    pending_refresh_tokens: Vec<TokenId>,
    /// One row per deferred token followed by the next anchor's row.
    /// Keep the verifier's order so the whole batch feeds step zero directly.
    pending_hidden: Vec<f32>,
    /// Exact anchor checkpoint for separate proposals with destructive
    /// replacements. Connected proposals keep tentative state private.
    sparse_snapshot: Option<RecurrentStateSnapshot>,
    /// Keep admitted GGUF source mmap alive for the lifetime of `session`.
    _sources: Vec<nxrt_loader::AdmittedWeightSource>,
}

impl GgufMtpRunner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_gguf(
        path: &Path,
        target_sources: &[nxrt_loader::AdmittedWeightSource],
        device: crate::NativeDecodeDevice,
        context_limit: Option<NonZeroUsize>,
        policy: &GgufImportPolicy,
        onnx_load_limits: &nxrt_loader::OnnxLoadLimits,
        governor: &Arc<EngineResources>,
    ) -> anyhow::Result<Self> {
        let selection =
            nxrt_model_io::gguf_source::GgufSourceSelection::Discover(path.to_path_buf());
        let mapping = governor.mapping_admission();
        let control = crate::ModelLoadControl::uncancelled();
        let sources = crate::engine::gguf_sources::admit(
            &selection,
            &mapping,
            policy,
            &control,
            "mtp-sidecar.gguf",
        )
        .with_context(|| format!("admit MTP sidecar GGUF '{}'", path.display()))?;
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            &sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || Ok(()),
        )
        .with_context(|| format!("index MTP sidecar GGUF '{}'", path.display()))?;

        let plan = policy.kv_storage_plan();
        plan.uniform_scalar("the GGUF MTP sidecar")?;
        let options = gguf::BuildOptions {
            sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit,
            max_layers: onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let (mut product, hidden_width) = crate::engine::gguf_sources::build_mtp_sidecar(
            &group,
            target_sources,
            options,
            policy,
            matches!(&device, crate::NativeDecodeDevice::Plugin { .. }),
        )
        .with_context(|| format!("build MTP sidecar graph from '{}'", path.display()))?;

        crate::engine::kv_storage::apply(&mut product.graph, &mut product.decoder, plan)
            .map_err(anyhow::Error::msg)?;
        let keyed_files = group.keyed_files();
        let ordered_sources = group
            .index()
            .source_order
            .iter()
            .map(|&ordinal| sources[ordinal].clone())
            .collect();
        drop(group);

        let max_len = product.max_sequence_length;
        let decoder_abi = product.decoder_abi().clone();
        let cpu_resources = governor.cpu_memory_resources(Default::default());
        let state_scope = crate::ProcessorAllocationScope::external_host(
            Arc::new(governor.memory().clone()),
            &governor.allocation_registry(),
        )?;
        let session = NativeDecodeSession::load_with_resources(
            NativeModelSource::KeyedGraph(Box::new(product.graph)),
            device,
            NativeDecodeLoadOptions {
                onnx_load_limits,
                state_scope,
                parameter_overlay_sources: &[],
                external_mapping_admission: Some(mapping),
                keyed_weight_files: &keyed_files,
                cpu_resources,
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy: None,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: Arc::new(governor.memory().clone()),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: governor.allocation_registry(),
                io: Some(&decoder_abi),
                metadata_max_len: Some(max_len),
                key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
                decode_precision: nxrt_session::DecodePrecision::Model,
                decode_batch: None,
            },
        )
        .with_context(|| format!("load MTP sidecar session from '{}'", path.display()))?;

        tracing::info!(
            path = %path.display(),
            hidden_width,
            max_len,
            "loaded Native MTP sidecar into proposer pool"
        );

        Ok(Self {
            connected: Default::default(),
            path: path.to_path_buf(),
            hidden_width,
            session,
            pending_hidden: vec![0.0; hidden_width],
            pending_refresh_tokens: Vec::new(),
            sparse_snapshot: None,
            _sources: ordered_sources,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    #[allow(dead_code)]
    pub(crate) fn hidden_width(&self) -> usize {
        self.hidden_width
    }

    pub(crate) fn reset(&mut self) -> anyhow::Result<()> {
        self.session.reset()?;
        self.pending_hidden.resize(self.hidden_width, 0.0);
        self.pending_hidden.fill(0.0);
        self.pending_refresh_tokens.clear();
        self.sparse_snapshot = None;
        Ok(())
    }

    /// Prefill MTP KV cache on `[p_0..p_{n-1}]` using right-shifted trunk hidden
    /// states `[0, H_0, ..., H_{n-2}]` and retain `pending_h = H_{n-1}`.
    pub(crate) fn prefill(
        &mut self,
        prompt_tokens: &[TokenId],
        trunk_hidden_rows: &[f32],
    ) -> anyhow::Result<()> {
        let n = prompt_tokens.len();
        let w = self.hidden_width;
        if n == 0 {
            return Ok(());
        }
        if n.checked_mul(w) != Some(trunk_hidden_rows.len()) {
            bail!(
                "GGUF MTP prefill hidden size mismatch: got {} floats for {n} tokens * {w}",
                trunk_hidden_rows.len()
            );
        }
        self.reset()?;

        let plugin = self.session.has_plugin_fused();
        let mut offset = 0;
        while offset < n {
            // Keep plugin specializations on the power-of-two ladder.
            let remaining = n - offset;
            let chunk = if plugin {
                1 << remaining.min(256).ilog2()
            } else {
                remaining
            };
            let hidden = shifted_chunk(trunk_hidden_rows, w, offset, chunk)?;
            self.session.prefill_mtp_chunk(
                &prompt_tokens[offset..offset + chunk],
                offset,
                &[("hidden_states".to_owned(), hidden)],
            )?;
            offset += chunk;
        }
        self.pending_hidden
            .copy_from_slice(&trunk_hidden_rows[(n - 1) * w..n * w]);
        Ok(())
    }

    /// Pre-compile plugin/Metal pipelines for common MTP prefill and fused
    /// `accept + draft` shapes (`1..=1+draft_max`, plus small power-of-two
    /// prefill chunks) within `vocab_bound` and `max_ctx` so the first
    /// interactive request avoids runtime `MTLCompilerService` JIT stalls,
    /// then unconditionally reset state cleanly.
    pub(crate) fn warmup_pipelines(
        &mut self,
        draft_max: usize,
        vocab_bound: usize,
        max_ctx: usize,
    ) -> anyhow::Result<()> {
        if !self.session.has_plugin_fused() || max_ctx == 0 {
            return Ok(());
        }
        let w = self.hidden_width;
        let vocab = vocab_bound.max(1);
        let max_s = (1 + draft_max).min(8).min(max_ctx);
        let mut shapes: Vec<usize> = (1..=max_s).collect();
        for &bucket in &[8usize, 16, 32, 64] {
            if bucket <= max_ctx && !shapes.contains(&bucket) {
                shapes.push(bucket);
            }
        }
        for s in shapes {
            self.reset()?;
            let tokens: Vec<TokenId> = (0..s)
                .map(|i| ((i.wrapping_mul(997).wrapping_add(17)) % vocab) as TokenId)
                .collect();
            let zeros = vec![0.0f32; s * w];
            let h_tensor = Tensor::from_f32(&[1, s, w], &zeros)?;
            if let Err(err) = self.session.decode_greedy_with_step_inputs(
                &tokens,
                0,
                &[("hidden_states".to_owned(), h_tensor)],
            ) {
                tracing::warn!(shape = s, error = %err, "startup MTP warmup shape failed");
                continue;
            }
            // Also warm `S=1` at `past_len > 0` so post-prefill in-place KV
            // aliasing (`aliased_outputs`) matches the live draft signature.
            if s == 1 && max_ctx >= 2 {
                let h1 = Tensor::from_f32(&[1, 1, w], &vec![0.0f32; w])?;
                if let Err(err) = self.session.decode_greedy_with_step_inputs(
                    &[(1 % vocab) as TokenId],
                    1,
                    &[("hidden_states".to_owned(), h1)],
                ) {
                    tracing::warn!(error = %err, "startup MTP S=1 post-prefill warmup failed");
                }
            }
        }
        self.reset()?;
        Ok(())
    }

    /// Defer a plain `S=1` step's `(anchor, pending_h)` into the MTP KV
    /// catch-up buffer without running a Metal forward (used during dynamic-`k`
    /// cooldowns so MTP's KV stays synchronized when probing resumes).
    pub(crate) fn observe_plain_step(
        &mut self,
        anchor: TokenId,
        trunk_hidden_row: &[f32],
    ) -> anyhow::Result<()> {
        let w = self.hidden_width;
        if trunk_hidden_row.len() != w {
            bail!(
                "GGUF MTP observe_plain_step hidden width {} != expected {w}",
                trunk_hidden_row.len()
            );
        }
        self.pending_refresh_tokens.push(anchor);
        self.pending_hidden.extend_from_slice(trunk_hidden_row);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn connected_draft(
        &mut self,
        target: &mut NativeDecodeSession,
        history: &[TokenId],
        anchor: TokenId,
        k: usize,
        options: &crate::config::GenerateOptions,
        chain: &crate::ProcessorChain,
        rng: &crate::sampling::SamplingRng,
    ) -> anyhow::Result<Option<(Vec<TokenId>, crate::native_decode::connected::Candidate)>> {
        // Connected proposals publish only the exact anchor. Later replacements
        // are private graph values and never need a host rewind or snapshot.
        if !crate::native_decode::connected::enabled(k) {
            return Ok(None);
        }
        let tokens = &mut self.pending_refresh_tokens;
        anyhow::ensure!(
            self.session.current_len() + tokens.len() == target.current_len(),
            "proposal cursor disagrees with pending refresh"
        );
        let h = Tensor::from_f32(
            &[1, tokens.len() + 1, self.hidden_width],
            &self.pending_hidden,
        )?;
        tokens.push(anchor);
        let result = self.connected.propose(
            target,
            history,
            &mut self.session,
            tokens,
            &[("hidden_states".into(), h)],
            k,
            options,
            chain,
            rng,
        );
        // A declined connected graph retries with the same deferred rows.
        tokens.pop();
        let result = result?;
        if result.is_some() {
            self.sparse_snapshot = None;
            tokens.clear();
            self.pending_hidden = Vec::new();
        }
        Ok(result)
    }

    /// Propose tokens from the anchor and deferred exact verifier rows.
    pub(crate) fn draft(
        &mut self,
        anchor: TokenId,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let w = self.hidden_width;
        let refresh_len = self.pending_refresh_tokens.len();
        let expected_cursor = base_pos.checked_sub(refresh_len).with_context(|| {
            format!("GGUF MTP refresh_len ({refresh_len}) exceeds target base_pos ({base_pos})")
        })?;
        if self.session.current_len() != expected_cursor {
            bail!(
                "GGUF MTP KV cursor {} diverged from expected cursor {expected_cursor} (base_pos={base_pos}, refresh_len={refresh_len})",
                self.session.current_len()
            );
        }
        let mut draft_tokens = Vec::with_capacity(k);
        self.sparse_snapshot = None;
        let needs_sparse_snapshot = self.session.has_non_kv_recurrent_state();

        // Step 0: fuse any deferred exact-hidden catch-up tokens from the prior
        // `accept()` with `(anchor, pending_h)` into ONE `(refresh_len + 1)`-token
        // forward. Causal attention at `base_pos` sees the exact refreshed KV,
        // `logits_indices` evaluates only row `refresh_len`, and `last_mtp_hidden`
        // returns row `refresh_len` for the next proposal.
        let h0_tensor = Tensor::from_f32(&[1, refresh_len + 1, w], &self.pending_hidden)?;
        self.pending_refresh_tokens.push(anchor);
        let first = self.session.decode_greedy_with_step_inputs(
            &self.pending_refresh_tokens,
            expected_cursor,
            &[("hidden_states".to_owned(), h0_tensor)],
        );
        self.pending_refresh_tokens.pop();
        let mut cur_tok = first?;
        self.pending_refresh_tokens.clear();
        self.pending_hidden = Vec::new();
        draft_tokens.push(cur_tok);
        for step in 1..k {
            // Step 0 committed exact `(..., anchor)` through `base_pos`; only
            // snapshot sparse `pooled`/`tail` when non-KV recurrent state exists.
            if step == 1 && needs_sparse_snapshot {
                let snap = self
                    .session
                    .snapshot_recurrent_state()
                    .context("snapshot GGUF MTP sparse QSA state before speculative draft")?;
                self.sparse_snapshot = Some(snap);
            }
            let hidden = self
                .session
                .last_mtp_hidden()
                .context("GGUF MTP draft step omitted mtp_hidden_state output")?;
            let h_tensor = Tensor::from_f32(&[1, 1, w], hidden)?;
            let next_tok = self.session.decode_greedy_with_step_inputs(
                &[cur_tok],
                base_pos + step,
                &[("hidden_states".to_owned(), h_tensor)],
            )?;
            draft_tokens.push(next_tok);
            cur_tok = next_tok;
        }
        self.session
            .last_mtp_hidden()
            .context("GGUF MTP draft step omitted mtp_hidden_state output")?;
        Ok(draft_tokens)
    }

    /// Synchronize MTP KV cache after target verification accepts
    /// `accepted_draft` (`0..=k`) tokens from `verify_batch = [anchor, d_1..d_k]`,
    /// where `verify_hidden_rows` holds the target's `1 + accepted` committed
    /// `mtp_hidden_state` rows `[H_0, ..., H_accepted]`.
    pub(crate) fn accept(
        &mut self,
        base_pos: usize,
        accepted_draft: &[TokenId],
        verify_hidden_rows: Vec<f32>,
    ) -> anyhow::Result<()> {
        let w = self.hidden_width;
        let expected_rows = 1 + accepted_draft.len();
        if verify_hidden_rows.len() != expected_rows * w {
            bail!(
                "GGUF MTP accept hidden rows mismatch: got {} floats for {expected_rows} * {w}",
                verify_hidden_rows.len()
            );
        }
        // Step 0 (`pos = base_pos`) already ran with exact target `pending_h`,
        // so rewind only the speculative draft positions `base_pos + 1 ..`
        // in O(1) without touching Metal shared KV handles.
        let committed_anchor_len = base_pos + 1;
        if let Some(snap) = self.sparse_snapshot.take() {
            if self.session.current_len() > committed_anchor_len {
                self.session
                    .restore_state_snapshot_at(&snap, committed_anchor_len)?;
            }
        } else if self.session.current_len() > committed_anchor_len {
            self.session
                .rewind_in_place_fixed_kv(committed_anchor_len)?;
        }

        // Defer exact-hidden KV refresh of `accepted_draft` to the next
        // `draft()` step 0 so both execute in ONE `(m + 1)`-token forward.
        self.pending_refresh_tokens.clear();
        self.pending_refresh_tokens
            .extend_from_slice(accepted_draft);
        self.pending_hidden = verify_hidden_rows;
        Ok(())
    }
}

/// Keep the anchor and accepted prefix in the verifier's original allocation.
pub(super) fn accepted_hidden(
    (rows, mut data): (usize, Vec<f32>),
    batch: usize,
    accepted: usize,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        rows == batch && accepted < rows && !data.is_empty() && data.len().is_multiple_of(rows),
        "GGUF MTP/DMTP invalid hidden layout of {} floats in {rows} rows for batch {batch} with {accepted} accepted",
        data.len()
    );
    data.truncate((accepted + 1) * (data.len() / rows));
    Ok(data)
}

#[test]
fn verifier_transfers_anchor_and_only_accepted_rows() -> anyhow::Result<()> {
    for accepted in 0..3 {
        let rows = vec![1., 2., 3., 4., 5., 6.];
        let ptr = rows.as_ptr();
        let kept = accepted_hidden((3, rows), 3, accepted)?;
        assert_eq!(kept.as_ptr(), ptr);
        assert_eq!(kept, &[1., 2., 3., 4., 5., 6.][..2 * (accepted + 1)]);
    }
    assert!(accepted_hidden((0, vec![]), 0, 0).is_err());
    assert!(accepted_hidden((3, vec![0.; 5]), 3, 1).is_err());
    assert!(accepted_hidden((3, vec![0.; 6]), 2, 1).is_err());
    assert!(accepted_hidden((3, vec![0.; 6]), 3, 3).is_err());
    Ok(())
}

// Only the first chunk needs a synthetic row. Later chunks borrow the
// preceding target row across the boundary before copying into the tensor.
fn shifted_chunk(
    rows: &[f32],
    width: usize,
    offset: usize,
    count: usize,
) -> anyhow::Result<Tensor> {
    let shape = [1, count, width];
    let end = (offset + count - 1) * width;
    if offset > 0 {
        return Ok(Tensor::from_f32(&shape, &rows[(offset - 1) * width..end])?);
    }
    let mut first = Vec::with_capacity(count * width);
    first.resize(width, 0.0);
    first.extend_from_slice(&rows[..end]);
    Ok(Tensor::from_f32(&shape, &first)?)
}

#[test]
fn shifted_prefill_preserves_rows_across_chunk_boundaries() -> anyhow::Result<()> {
    for chunks in [&[1][..], &[5], &[256, 4, 2, 1]] {
        let n = chunks.iter().sum::<usize>();
        let rows = (1..=n * 2).map(|v| v as f32).collect::<Vec<_>>();
        let mut actual = Vec::new();
        let mut offset = 0;
        for &count in chunks {
            let chunk = shifted_chunk(&rows, 2, offset, count)?;
            assert_eq!(chunk.shape.as_slice(), &[1, count, 2]);
            actual.extend(chunk.to_vec_f32());
            offset += count;
        }
        assert_eq!(&actual[..2], &[0., 0.]);
        assert_eq!(&actual[2..], &rows[..(n - 1) * 2]);
    }
    Ok(())
}
