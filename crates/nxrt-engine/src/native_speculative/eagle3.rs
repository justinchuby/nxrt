//! GGUF EAGLE-3 speculative proposer (`general.architecture = "eagle3"`).
//!
//! Runs the two stateless ONNX graphs compiled by `nxrt-mobius`:
//! 1. `encoder_session`: projects 3 trunk hidden tap layers (`[1, M, 3 * H_tgt]`)
//!    into fused `g_embeddings` (`[1, M, H_dft]`).
//! 2. `decoder_session`: 1-layer EAGLE-3 decoder with `2 * H_dft` concatenated
//!    `(embd_norm, g_norm)` Q/K/V, maintaining a bounded power-of-two bucketed
//!    1-layer KV cache and optional `d2t` draft-to-target token remapping.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use nxrt_ir::Graph;
use nxrt_loader::AdmittedWeightSource;
use nxrt_session::{DevicePreference, InferenceSession, KeyedWeightFile, Tensor};
use onnx_gguf_importer as gguf;

use crate::TokenId;
use crate::engine::{EngineResources, GgufImportPolicy};

const MASK_NEG_INF: f32 = -1.0e9;
const MAX_EAGLE3_KV_BYTES: usize = 256 * 1024 * 1024;
const MAX_EAGLE3_MASK_BYTES: usize = 64 * 1024 * 1024;
const MAX_EAGLE3_PREFILL_CHUNK: usize = 256;
const DEFAULT_EAGLE3_MAX_LEN: usize = 4096;

fn build_eagle3_session(
    graph: Graph,
    keyed_files: &[KeyedWeightFile],
    device: &crate::NativeDecodeDevice,
    mapping: Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    governor: &Arc<EngineResources>,
    onnx_load_limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<InferenceSession> {
    let cpu_resources = governor.cpu_memory_resources(Default::default());
    let state_scope = crate::ProcessorAllocationScope::external_host(
        Arc::new(governor.memory().clone()),
        &governor.allocation_registry(),
    )?;
    let preference = match device {
        crate::NativeDecodeDevice::Cpu => DevicePreference::Cpu,
        crate::NativeDecodeDevice::Cuda { index } => DevicePreference::Gpu { index: *index },
        crate::NativeDecodeDevice::Plugin { .. }
        | crate::NativeDecodeDevice::TrustedDevicePlugin(_)
        | crate::NativeDecodeDevice::HybridExperts { .. } => DevicePreference::Cpu,
    };
    let mut builder = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, keyed_files.to_vec())
        .device(preference)
        .load_limits(*onnx_load_limits)
        .external_weight_mapping_admission(mapping);
    let header_funding = state_scope
        .host_resource_funding()
        .context("prepare Host funding for EAGLE-3 sidecar session")?;
    builder = builder.sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
        nxrt_session::HostExecutorFunding::new(header_funding)
            .context("validate Host funding for EAGLE-3 sidecar session")?,
    ));
    let host = Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu_resources)
            .context("initialize CPU execution provider for EAGLE-3 sidecar")?,
    );
    let cpu_ep: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::clone(&host) as _;
    builder = builder.cpu_fallback_provider(Arc::clone(&cpu_ep));
    match device {
        crate::NativeDecodeDevice::Cpu => {
            if let Some(domain) = cpu_ep.resource_domain() {
                builder = builder.execution_resources(Arc::new(
                    nxrt_ep_api::resources::ExecutionResources::new(domain.clone(), vec![])?,
                ));
            }
            builder = builder.execution_provider(Arc::clone(&cpu_ep));
        }
        crate::NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph,
            dimension_overrides,
            plugin_host_resources,
        } => {
            if let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                host.as_ref(),
                library,
                *plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let ep = crate::native_decode_device::plugin_execution_provider(
                library.clone(),
                registration_name.clone(),
                provider_name.clone(),
                *require_full_graph,
                Arc::clone(&cpu_ep),
                session_options.clone(),
            )
            .context("initialize plugin EP for EAGLE-3 sidecar")?
            .with_fusion_min_net_score(i64::MIN);
            for (port, axis, extent) in dimension_overrides {
                builder = builder.dimension_override(port.clone(), *axis, *extent);
            }
            builder = builder.execution_provider(Arc::new(ep));
        }
        crate::NativeDecodeDevice::TrustedDevicePlugin(config) => {
            let ep = Arc::new(
                nxrt_session::PluginExecutionProvider::new(config.clone(), Arc::clone(&cpu_ep))?
                    .with_fusion_min_net_score(i64::MIN),
            );
            builder = builder.execution_provider(ep);
        }
        _ => {
            builder = builder.execution_provider(cpu_ep);
        }
    }
    builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
    builder.build().context("build EAGLE-3 sidecar session")
}

pub(crate) struct GgufEagle3Runner {
    path: PathBuf,
    metadata: nxrt_mobius::models::eagle3::Eagle3Metadata,
    max_len: usize,
    /// Indices into the trunk's exported `hidden_tap_features` matching this
    /// EAGLE-3 sidecar's 3 `target_layers` in order.
    trunk_tap_slots: [usize; 3],
    trunk_tap_count: usize,
    encoder_session: InferenceSession,
    decoder_session: InferenceSession,
    /// 1-layer KV cache `[1, num_kv_heads, max_len, head_dim]`.
    kv_k: Tensor,
    kv_v: Tensor,
    kv_len: usize,
    /// Last committed `g_embedding` (`[hidden_size]`) awaiting the next anchor.
    pending_g: Vec<f32>,
    /// Deferred exact target `g_embeddings` + tokens from `accept()`, fused
    /// into the next `draft()` step 0.
    pending_refresh_tokens: Vec<TokenId>,
    pending_refresh_g: Vec<f32>,
    d2t: Option<Vec<TokenId>>,
    _sources: Vec<AdmittedWeightSource>,
}

impl GgufEagle3Runner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_gguf(
        path: &Path,
        trunk_sources: &[AdmittedWeightSource],
        (trunk_tap_layers, tap_source): (
            &[usize],
            onnx_gguf_importer::speculative::HiddenTapSource,
        ),
        device: crate::NativeDecodeDevice,
        context_limit: Option<std::num::NonZeroUsize>,
        policy: &GgufImportPolicy,
        onnx_load_limits: &nxrt_loader::OnnxLoadLimits,
        governor: &Arc<EngineResources>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            tap_source == onnx_gguf_importer::speculative::HiddenTapSource::LayerInput,
            "EAGLE-3 requires layer input taps, reload the target without attention input taps"
        );
        let mapping = governor.mapping_admission();
        let control = crate::ModelLoadControl::uncancelled();

        let sel = nxrt_model_io::gguf_source::GgufSourceSelection::Discover(path.to_path_buf());
        let eagle_sources = crate::engine::gguf_sources::admit(
            &sel,
            &mapping,
            policy,
            &control,
            "eagle3-sidecar.gguf",
        )
        .with_context(|| format!("admit EAGLE-3 sidecar GGUF '{}'", path.display()))?;
        let eagle_group = nxrt_loader::AdmittedGgufGroup::from_sources(
            &eagle_sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || Ok(()),
        )
        .with_context(|| format!("index EAGLE-3 sidecar GGUF '{}'", path.display()))?;

        let needs_trunk = gguf::eagle3::needs_trunk(&eagle_group.index().index);
        let trunk_group = if needs_trunk {
            anyhow::ensure!(
                !trunk_sources.is_empty(),
                "EAGLE-3 sidecar '{}' requires an admitted GGUF trunk companion",
                path.display()
            );
            Some(
                nxrt_loader::AdmittedGgufGroup::from_sources(
                    trunk_sources,
                    policy.max_shards.get(),
                    policy.header_bytes.get(),
                    || Ok(()),
                )
                .context("index trunk GGUF for EAGLE-3 shared weights")?,
            )
        } else {
            None
        };

        let (key_dtype, value_dtype) = policy
            .kv_storage_plan()
            .uniform_scalar("the EAGLE-3 sidecar")?;
        let options = gguf::BuildOptions {
            sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit,
            max_layers: onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let (mut built, source) =
            gguf::build_eagle3_sidecar(&eagle_group, trunk_group.as_ref(), options)
                .with_context(|| format!("build EAGLE-3 graphs from '{}'", path.display()))?;
        for graph in [&mut built.encoder_graph, &mut built.decoder_graph] {
            policy
                .packed_activation_arithmetic
                .stamp_model_metadata(graph);
        }

        let trunk_tap_slots = source
            .trunk_slots(&built.metadata, trunk_tap_layers)
            .with_context(|| format!("bind EAGLE-3 sidecar '{}' to target", path.display()))?;

        let max_len = context_limit.map_or(DEFAULT_EAGLE3_MAX_LEN, |n| n.get());
        use nxrt_session::kv_storage::{CachePort, CacheStorage, specialize};
        specialize(
            &mut built.decoder_graph,
            [
                ("ctx_k", "present_k", key_dtype),
                ("ctx_v", "present_v", value_dtype),
            ]
            .map(|(input, output, dtype)| CachePort {
                input: Some(input),
                output: Some(output),
                storage: CacheStorage::Scalar(dtype),
            }),
        )
        .map_err(anyhow::Error::msg)?;
        let m = &built.metadata;
        let elements = [1, m.num_kv_heads, max_len, m.head_dim]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .context("EAGLE-3 KV cache byte size overflow")?;
        let total_kv_bytes = elements
            .checked_mul(key_dtype.byte_size() + value_dtype.byte_size())
            .context("EAGLE-3 total KV byte size overflow")?;
        anyhow::ensure!(
            total_kv_bytes <= MAX_EAGLE3_KV_BYTES,
            "EAGLE-3 KV footprint ({total_kv_bytes} bytes for max_len={max_len}) exceeds limit ({MAX_EAGLE3_KV_BYTES} bytes)"
        );

        let d2t = source.draft_to_target(&eagle_group, &built.metadata)?;
        let enc_keyed = eagle_group.keyed_files();
        let dec_keyed = source.decoder_files(&built, &eagle_group, trunk_group.as_ref());

        let mut keep_sources: Vec<AdmittedWeightSource> = eagle_group
            .index()
            .source_order
            .iter()
            .map(|&ord| eagle_sources[ord].clone())
            .collect();
        if let Some(tg) = &trunk_group {
            for &ord in &tg.index().source_order {
                keep_sources.push(trunk_sources[ord].clone());
            }
        }
        drop(eagle_group);
        drop(trunk_group);

        let encoder_session = build_eagle3_session(
            built.encoder_graph,
            &enc_keyed,
            &device,
            Arc::clone(&mapping),
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load EAGLE-3 encoder session from '{}'", path.display()))?;
        let decoder_session = build_eagle3_session(
            built.decoder_graph,
            &dec_keyed,
            &device,
            mapping,
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load EAGLE-3 decoder session from '{}'", path.display()))?;

        let per_kv_bytes = elements * key_dtype.byte_size().max(value_dtype.byte_size());
        let mut zeros = Vec::new();
        zeros
            .try_reserve_exact(per_kv_bytes)
            .with_context(|| format!("fallibly reserve {per_kv_bytes} bytes for EAGLE-3 KV"))?;
        zeros.resize(per_kv_bytes, 0u8);
        let kv_shape = vec![1, m.num_kv_heads, max_len, m.head_dim];
        let kv_k = Tensor::from_raw(
            key_dtype,
            kv_shape.clone(),
            &zeros[..elements * key_dtype.byte_size()],
        )?;
        let kv_v = Tensor::from_raw(
            value_dtype,
            kv_shape,
            &zeros[..elements * value_dtype.byte_size()],
        )?;

        tracing::info!(
            path = %path.display(),
            hidden = m.hidden_size,
            target_layers = ?m.target_layers,
            has_d2t = source.has_d2t,
            max_len,
            "loaded GGUF EAGLE-3 sidecar into proposer pool"
        );

        let hidden_size = m.hidden_size;
        Ok(Self {
            path: path.to_path_buf(),
            metadata: built.metadata,
            max_len,
            trunk_tap_slots,
            trunk_tap_count: trunk_tap_layers.len(),
            encoder_session,
            decoder_session,
            kv_k,
            kv_v,
            kv_len: 0,
            pending_g: vec![0.0; hidden_size],
            pending_refresh_tokens: Vec::new(),
            pending_refresh_g: Vec::new(),
            d2t,
            _sources: keep_sources,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn reset(&mut self) {
        self.kv_len = 0;
        self.pending_g.fill(0.0);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_g.clear();
    }

    fn encode_taps(&mut self, trunk_tap_features: &[f32], rows: usize) -> anyhow::Result<Vec<f32>> {
        let h_tgt = self.metadata.target_hidden_size;
        let trunk_width = self.trunk_tap_count * h_tgt;
        anyhow::ensure!(
            trunk_tap_features.len() == rows * trunk_width,
            "EAGLE-3 tap feature size mismatch: got {} floats for {rows} rows * {trunk_width}",
            trunk_tap_features.len()
        );
        let mut selected = vec![0.0f32; rows * 3 * h_tgt];
        for r in 0..rows {
            let src_row = &trunk_tap_features[r * trunk_width..(r + 1) * trunk_width];
            let dst_row = &mut selected[r * 3 * h_tgt..(r + 1) * 3 * h_tgt];
            for (k, &slot) in self.trunk_tap_slots.iter().enumerate() {
                dst_row[k * h_tgt..(k + 1) * h_tgt]
                    .copy_from_slice(&src_row[slot * h_tgt..(slot + 1) * h_tgt]);
            }
        }
        let feat_tensor = Tensor::from_f32(&[1, rows, 3 * h_tgt], &selected)?;
        let outputs = self
            .encoder_session
            .run(&[("target_features", &feat_tensor)])
            .context("run EAGLE-3 encoder session")?;
        let g = outputs
            .first()
            .context("EAGLE-3 encoder returned no output")?
            .try_as_slice_f32()
            .context("EAGLE-3 g_embeddings must be contiguous F32")?;
        anyhow::ensure!(g.len() == rows * self.metadata.hidden_size);
        Ok(g.to_vec())
    }

    fn run_decoder(
        &mut self,
        tokens: &[TokenId],
        g_rows: &[f32],
        start_pos: usize,
    ) -> anyhow::Result<(TokenId, Vec<f32>)> {
        let s = tokens.len();
        let h = self.metadata.hidden_size;
        anyhow::ensure!(s > 0 && g_rows.len() == s * h);
        anyhow::ensure!(
            start_pos + s <= self.max_len,
            "EAGLE-3 KV capacity {} exceeded (start_pos={start_pos}, seq={s})",
            self.max_len
        );
        let active_ctx = start_pos.max(1).next_power_of_two().min(self.max_len);
        let kv_len = active_ctx + s;
        let mask_elems = s
            .checked_mul(kv_len)
            .context("EAGLE-3 attention mask element count overflow")?;
        let mask_bytes = mask_elems
            .checked_mul(std::mem::size_of::<f32>())
            .context("EAGLE-3 attention mask byte size overflow")?;
        anyhow::ensure!(
            mask_bytes <= MAX_EAGLE3_MASK_BYTES,
            "EAGLE-3 attention mask ({mask_bytes} bytes for seq={s}, kv_len={kv_len}) exceeds bound ({MAX_EAGLE3_MASK_BYTES} bytes)"
        );
        let mut mask = Vec::new();
        mask.try_reserve_exact(mask_elems)
            .with_context(|| format!("fallibly reserve {mask_bytes} bytes for EAGLE-3 mask"))?;
        mask.resize(mask_elems, MASK_NEG_INF);
        for i in 0..s {
            let row = &mut mask[i * kv_len..(i + 1) * kv_len];
            for dst in &mut row[..start_pos] {
                *dst = 0.0;
            }
            for dst in &mut row[active_ctx..=active_ctx + i] {
                *dst = 0.0;
            }
        }
        let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        let pos: Vec<i64> = (0..s).map(|i| (start_pos + i) as i64).collect();
        let mut scratch = Vec::new();
        let ctx_k = super::kv_rows::prefix(&self.kv_k, start_pos, active_ctx, &mut scratch)?;
        let ctx_v = super::kv_rows::prefix(&self.kv_v, start_pos, active_ctx, &mut scratch)?;
        let ids_t = Tensor::from_i64(&[1, s], &ids)?;
        let g_t = Tensor::from_f32(&[1, s, h], g_rows)?;
        let pos_t = Tensor::from_i64(&[1, s], &pos)?;
        let mask_t = Tensor::from_f32(&[1, 1, s, kv_len], &mask)?;

        let outputs = self
            .decoder_session
            .run(&[
                ("input_ids", &ids_t),
                ("g_embeddings", &g_t),
                ("position_ids", &pos_t),
                ("attention_mask", &mask_t),
                ("ctx_k", &ctx_k),
                ("ctx_v", &ctx_v),
            ])
            .context("run EAGLE-3 decoder session")?;
        anyhow::ensure!(outputs.len() == 4);

        let prenorm = outputs[0]
            .try_as_slice_f32()
            .context("EAGLE-3 prenorm must be F32")?;
        super::kv_rows::write(&mut self.kv_k, &outputs[1], start_pos, s)?;
        super::kv_rows::write(&mut self.kv_v, &outputs[2], start_pos, s)?;
        self.kv_len = start_pos + s;

        let raw_id = i64::from_le_bytes(
            outputs[3].as_bytes()[..8]
                .try_into()
                .context("EAGLE-3 top1_id missing 8 bytes")?,
        );
        let draft_idx = usize::try_from(raw_id)
            .ok()
            .filter(|&v| v < self.metadata.draft_vocab_size)
            .with_context(|| format!("EAGLE-3 top1_id {raw_id} out of draft vocab range"))?;
        let next_tok = match &self.d2t {
            Some(map) => map[draft_idx],
            None => draft_idx as TokenId,
        };
        let last_prenorm = prenorm[(s - 1) * h..s * h].to_vec();
        Ok((next_tok, last_prenorm))
    }

    pub(crate) fn prefill(
        &mut self,
        prompt_tokens: &[TokenId],
        trunk_tap_features: &[f32],
    ) -> anyhow::Result<()> {
        let n = prompt_tokens.len();
        if n == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            n <= self.max_len,
            "EAGLE-3 prefill length ({n}) exceeds sidecar KV capacity ({}); pass a larger --ctx-size or switch to plain/dflash2",
            self.max_len
        );
        self.reset();
        let h = self.metadata.hidden_size;
        let g_all = self.encode_taps(trunk_tap_features, n)?;
        if n > 1 {
            // Pair prompt tokens `p[1..n]` with `g[0..n-1]` at positions `0..n-1`
            // in bounded chunks so attention mask memory stays O(256 * max_len).
            let shifted_len = n - 1;
            let mut offset = 0;
            while offset < shifted_len {
                let chunk = (shifted_len - offset).min(MAX_EAGLE3_PREFILL_CHUNK);
                let _ = self.run_decoder(
                    &prompt_tokens[1 + offset..1 + offset + chunk],
                    &g_all[offset * h..(offset + chunk) * h],
                    offset,
                )?;
                offset += chunk;
            }
        }
        self.pending_g.copy_from_slice(&g_all[(n - 1) * h..n * h]);
        Ok(())
    }

    pub(crate) fn draft(
        &mut self,
        anchor: TokenId,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let h = self.metadata.hidden_size;
        let refresh_len = self.pending_refresh_tokens.len();
        // EAGLE-3 KV positions trail target positions by 1 (`pos = base_pos - 1`).
        let target_eagle_pos = base_pos.saturating_sub(1);
        let available = self.max_len.saturating_sub(target_eagle_pos);
        let effective_k = k.min(available);
        if effective_k == 0 {
            return Ok(Vec::new());
        }
        let start_pos = target_eagle_pos.saturating_sub(refresh_len);
        anyhow::ensure!(
            self.kv_len == start_pos,
            "EAGLE-3 KV cursor ({}) != expected start_pos ({start_pos})",
            self.kv_len
        );

        let mut step0_toks = Vec::with_capacity(refresh_len + 1);
        step0_toks.extend_from_slice(&self.pending_refresh_tokens);
        step0_toks.push(anchor);
        let mut step0_g = Vec::with_capacity((refresh_len + 1) * h);
        step0_g.extend_from_slice(&self.pending_refresh_g);
        step0_g.extend_from_slice(&self.pending_g);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_g.clear();

        let (mut cur_tok, mut cur_g) = self.run_decoder(&step0_toks, &step0_g, start_pos)?;
        let mut drafted = Vec::with_capacity(effective_k);
        drafted.push(cur_tok);
        for step in 1..effective_k {
            let (next_tok, next_g) =
                self.run_decoder(&[cur_tok], &cur_g, target_eagle_pos + step)?;
            drafted.push(next_tok);
            cur_tok = next_tok;
            cur_g = next_g;
        }
        Ok(drafted)
    }

    pub(crate) fn accept(
        &mut self,
        base_pos: usize,
        accepted_draft: &[TokenId],
        verify_tap_features: &[f32],
    ) -> anyhow::Result<()> {
        let m = accepted_draft.len();
        let h = self.metadata.hidden_size;
        let g_rows = self.encode_taps(verify_tap_features, 1 + m)?;
        // Step 0 (`anchor` at `base_pos - 1`) stays committed in EAGLE-3 KV.
        self.kv_len = base_pos;
        self.pending_refresh_tokens.clear();
        self.pending_refresh_tokens
            .extend_from_slice(accepted_draft);
        self.pending_refresh_g.clear();
        self.pending_refresh_g.extend_from_slice(&g_rows[..m * h]);
        self.pending_g.copy_from_slice(&g_rows[m * h..(m + 1) * h]);
        Ok(())
    }
}
