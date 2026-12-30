//! Sealed in-memory bare-container capability used by Engine and Server front doors.
use super::*;
use crate::{ModelLoadControl, ModelLoadPhase};
use anyhow::ensure;
use nxrt_model_io::gguf_source::GgufSourceSelection;
use std::{path::Path, sync::Arc};

/// Source digests bind GGUF weights by key. Also bind the executable graph and
/// resolved tokenizer. Bump the shared tag when execution or tokenization
/// semantics change without changing either representation.
pub(super) fn hash_gguf_program(
    hash: &mut sha2::Sha256,
    graph: &nxrt_ir::Graph,
    tokenizer: &Tokenizer,
) -> anyhow::Result<()> {
    use crate::state_identity::{hash_tokenizer_program, part};
    part(hash, b"nxrt.gguf-program.v1");
    part(
        hash,
        &nxrt_loader::encoder::keyed_graph_digest(graph)
            .context("identify generated GGUF graph before weight binding")?,
    );
    let program = serde_json::to_value(tokenizer.inner())
        .context("serialize GGUF tokenizer for prepared model identity")?;
    hash_tokenizer_program(hash, tokenizer, &program)
}

pub(super) fn hash_gguf_components(
    hash: &mut sha2::Sha256,
    graphs: &std::collections::BTreeMap<String, crate::pipeline::NativeComponentGraph>,
) -> anyhow::Result<()> {
    use crate::state_identity::part;
    part(hash, &(graphs.len() as u64).to_le_bytes());
    for (name, component) in graphs {
        part(hash, name.as_bytes());
        // Bind each graph to the actual ordered group it reads. The same
        // initializer name may occur in both decoder and companion files.
        part(hash, &(component.weights.len() as u64).to_le_bytes());
        for file in &component.weights {
            let source = file.admitted_source().with_context(|| format!(
                "GGUF component {name:?} has a path-only weight binding; prepare it with the admitted source group"
            ))?;
            part(hash, &source.digest());
        }
        part(
            hash,
            &nxrt_loader::encoder::keyed_graph_digest(&component.graph)
                .with_context(|| format!("identify prepared GGUF component {name:?}"))?,
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedAudioGeometry {
    pub(super) max_context: usize,
    pub(super) sample_rate: u32,
    pub(super) hop_length: usize,
    pub(super) total_frame_stride: usize,
}
/// Concrete public media edges declared by a prepared paired graph product.
#[derive(Debug, Clone, Copy)]
pub struct ImageInputContract {
    pub encoded_input: &'static str,
    pub insertion_input: &'static str,
    pub context_limit: usize,
    geometry: ImageFeatureGeometry,
}

#[derive(Debug, Clone, Copy)]
enum ImageFeatureGeometry {
    Fixed(usize),
    Unpadded(onnx_gguf_importer::clip::UnpaddedImageContract),
}

impl ImageInputContract {
    pub(super) fn paired(
        feature_positions: usize,
        context_limit: usize,
        unpadded: Option<onnx_gguf_importer::clip::UnpaddedImageContract>,
    ) -> Self {
        Self {
            encoded_input: "image.encoded",
            insertion_input: "image.insert_at",
            context_limit,
            geometry: unpadded.map_or(
                ImageFeatureGeometry::Fixed(feature_positions),
                ImageFeatureGeometry::Unpadded,
            ),
        }
    }

    /// Place the projector's lexical end marker after its last feature row.
    pub fn suffix_with_end_marker<'a>(&self, suffix: &'a str) -> std::borrow::Cow<'a, str> {
        if let ImageFeatureGeometry::Unpadded(profile) = self.geometry
            && let Some(marker) = profile.end_marker
            && !suffix.starts_with(marker)
        {
            return std::borrow::Cow::Owned(format!("{marker}{suffix}"));
        }
        std::borrow::Cow::Borrowed(suffix)
    }

    /// Returns a count known before retrieving the image, if its grid is fixed.
    pub fn fixed_feature_positions(&self) -> Option<usize> {
        match self.geometry {
            ImageFeatureGeometry::Fixed(positions) => Some(positions),
            ImageFeatureGeometry::Unpadded(_) => None,
        }
    }

    /// Projected rows for the actual admitted image geometry, including separators.
    pub fn feature_positions_for(&self, encoded: &[u8]) -> anyhow::Result<usize> {
        let _ = encoded;
        match self.geometry {
            ImageFeatureGeometry::Fixed(positions) => Ok(positions),
            ImageFeatureGeometry::Unpadded(profile) => {
                use nxrt_preprocess::image::{ImageGridPlan, encoded_image_dimensions};
                let plan = ImageGridPlan::for_longest_edge_resize(
                    encoded_image_dimensions(encoded)?,
                    profile.patch_size,
                    profile.merge_size,
                    profile.max_edge,
                )?;
                Ok(plan.merged_feature_count()
                    + if profile.row_break {
                        plan.merged_grid().1 - 1
                    } else {
                        0
                    })
            }
        }
    }
}

/// A resolved model source. Its private imported product keeps the original
/// admitted mapping, executable graph and typed contracts together.
#[derive(Clone)]
pub struct PreparedModel {
    execution: Option<Arc<ExecutionCopy>>,
    directory: ModelDirectory,
    original_source: std::path::PathBuf,
    control: ModelLoadControl,
    provider: Option<crate::memory_authority::SharedMemoryAuthorityProvider>,
    imported: Option<Arc<PreparedImport>>,
    file_workflow: Option<Arc<crate::pipeline::PreparedFileWorkflow>>,
    gguf_metadata_cache: std::sync::OnceLock<std::collections::BTreeMap<String, String>>,
}
impl PreparedModel {
    /// Return `ai.ggml.gguf.*` model metadata properties carried by this prepared
    /// model, reading from the in-memory translated IR graph when imported from
    /// GGUF or from the ONNX `ModelProto.metadata_props` for file-backed ONNX
    /// models (cached after the first read, including an empty result).
    pub fn gguf_model_metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.gguf_metadata_cache
            .get_or_init(|| {
                const PREFIX: &str = "ai.ggml.gguf.";
                let mut out = std::collections::BTreeMap::new();
                if let Some(imported) = &self.imported {
                    for entry in imported.graph.model_metadata_props.iter() {
                        if let Some(stripped) = entry.key.strip_prefix(PREFIX) {
                            out.insert(stripped.to_owned(), entry.value.clone());
                        }
                    }
                    return out;
                }
                if self.directory.model_path.is_file()
                    && nxrt_loader::ModelFormat::discover(&self.directory.model_path).is_some()
                    && let Ok(props) = nxrt_loader::read_model_metadata_props_with_prefix(
                        &self.directory.model_path,
                        PREFIX,
                    )
                {
                    for (k, v) in props {
                        if let Some(stripped) = k.strip_prefix(PREFIX) {
                            out.insert(stripped.to_owned(), v);
                        }
                    }
                }
                out
            })
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn admitted_gguf_sources_for_test(
        &self,
    ) -> anyhow::Result<&[nxrt_loader::AdmittedWeightSource]> {
        Ok(&self
            .import()
            .context("test requires a prepared bare GGUF source")?
            .sources)
    }

    /// Opt in to a standalone all-visible, fixed-capacity Host decoder with
    /// on-demand growth. This owner is independent of every Engine
    /// conversation. The default prepared graph is not changed. Each
    /// capacity must fit within this model's prepared context ceiling.
    pub fn open_fixed_capacity_host_decoder(
        &self,
        initial: std::num::NonZeroUsize,
    ) -> anyhow::Result<crate::native_decode::FixedCapacityHostDecoder> {
        self.checkpoint(ModelLoadPhase::BuildGraph)?;
        let imported = self.import().context(
            "fixed-capacity Host growth requires an original bare GGUF source; prepare the complete GGUF group",
        )?;
        ensure!(
            imported.device == crate::NativeDecodeDevice::Cpu
                && imported.adapter_product.is_none()
                && imported.paired_workflow.is_none()
                && imported.companion_sources.is_empty()
                && imported.config_sources.is_empty()
                && imported.image_geometry.is_none()
                && imported.audio_geometry.is_none(),
            "fixed-capacity Host growth requires a Native CPU token-only GGUF without adapters, companion inputs, or custom model configuration; retain the ordinary decoder for this source"
        );
        ensure!(
            initial.get() <= imported.effective_context,
            "fixed-capacity Host initial capacity {initial} exceeds the prepared context ceiling {}; prepare the model with a context limit of at least {initial}, or request a smaller capacity within this ceiling",
            imported.effective_context,
        );
        let options = imported.build_options;
        let (cpu, scope) = imported.planning.exclusive_cpu_resources()
            .context("admit exclusive fixed-capacity Host execution on the prepared source's memory authority")?;
        let decoder = crate::native_decode::FixedCapacityHostDecoder::open(
            &imported.sources,
            options,
            (initial, imported.effective_context, {
                imported
                    .kv_storage
                    .uniform_scalar("fixed-capacity Host growth")?;
                imported.kv_storage
            }),
            cpu,
            scope,
            imported.mapping.clone(),
            imported.onnx_load_limits,
            imported.packed_activation_arithmetic,
        )?;
        self.checkpoint(ModelLoadPhase::PublishModel)?;
        Ok(decoder)
    }

    /// Open an independent decoder over the already-admitted bare GGUF graph.
    /// The caller selects a Host-staged provider, using the supplied CPU
    /// provider for staging and fallback. The original source ownership and
    /// native decoder state stay under this prepared model's Host authority.
    pub fn open_host_staged_decoder(
        &self,
        dimensions: &[(String, usize, usize)],
        make_provider: impl FnOnce(
            Arc<dyn nxrt_ep_api::ExecutionProvider>,
        ) -> anyhow::Result<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> anyhow::Result<crate::native_decode::NativeDecodeSession> {
        self.checkpoint(ModelLoadPhase::BuildGraph)?;
        let imported = self.import().context(
            "Host-staged decoder requires an admitted bare GGUF source; prepare the complete GGUF group",
        )?;
        ensure!(
            imported.device == crate::NativeDecodeDevice::Cpu
                && imported.adapter_product.is_none()
                && imported.paired_workflow.is_none()
                && imported.companion_sources.is_empty(),
            "Host-staged decoder requires a GGUF prepared for Native CPU without adapters \
             or companion graphs; supply a token-only source and select the in-process \
             provider when opening the decoder"
        );
        imported.verify_sources_unchanged()?;
        let mut io = imported.metadata.decoder_io().cloned().context(
            "prepared GGUF has no decoder I/O contract; prepare a causal decoder, not an encoder or decision graph",
        )?;
        let mut graph = imported.graph.clone();
        super::kv_storage::apply(&mut graph, &mut io, imported.kv_storage)
            .map_err(anyhow::Error::msg)?;
        let (cpu, scope) = imported.planning.exclusive_cpu_resources()?;
        let cpu: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu)
                .context("initialize the prepared decoder's Host execution resources")?,
        );
        let domain = cpu
            .resource_domain()
            .context("missing prepared CPU resource domain")?;
        let funding = scope.host_resource_funding()?;
        let provider =
            make_provider(Arc::clone(&cpu)).context("initialize Host-staged decoder provider")?;
        ensure!(
            provider.device_id().is_host_accessible()
                && provider
                    .host_payload_funding()
                    .is_some_and(|proof| funding.matches_host_payload(&proof)),
            "provider '{}' does not stage tensors under the prepared Host authority; \
             retain and delegate the supplied CPU allocation owner",
            provider.name()
        );
        let mut builder = nxrt_session::InferenceSession::builder()
            .model_graph_with_keyed_weights(graph, imported.keyed_files.clone())
            .external_weight_mapping_admission(imported.mapping.clone())
            .load_limits(imported.onnx_load_limits)
            .execution_resources(Arc::new(nxrt_ep_api::resources::ExecutionResources::new(
                domain.clone(),
                vec![],
            )?))
            .sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
                nxrt_session::HostExecutorFunding::new(funding)?,
            ))
            .cpu_fallback_provider(cpu)
            .execution_provider(provider)
            .runtime_policy(crate::native_decode_device::session_runtime_policy());
        for (port, axis, extent) in dimensions {
            builder = builder.dimension_override(port, *axis, *extent);
        }
        let mut decoder =
            crate::native_decode::NativeDecodeSession::from_session_with_cuda_options_and_io(
                builder
                    .build()
                    .context("build the prepared Host-staged decoder graph")?,
                crate::native_decode::NativeDecodeCudaOptions {
                    metadata_max_len: Some(imported.effective_context),
                    ..Default::default()
                },
                Some(&io),
                Some(scope),
            )?;
        if imported.fixed_attention && dimensions.is_empty() {
            decoder.fixed_prefix_identity =
                Some(storage_identity(imported.identity, imported.kv_storage));
        }
        self.checkpoint(ModelLoadPhase::PublishModel)?;
        Ok(decoder)
    }

    pub(super) fn hosted_workflow(&self) -> Option<crate::pipeline::HostedWorkflowSource<'_>> {
        self.file_workflow
            .as_deref()
            .map(crate::pipeline::HostedWorkflowSource::Files)
            .or_else(|| {
                self.imported
                    .as_ref()
                    .and_then(|imported| imported.paired_workflow.as_deref())
                    .filter(|product| product.uses_hosted_decoder())
                    .map(crate::pipeline::HostedWorkflowSource::Keyed)
            })
    }
    pub(super) fn from_file_workflow(
        original_source: &Path,
        product: crate::pipeline::PreparedFileWorkflow,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        let source = crate::pipeline::HostedWorkflowSource::Files(&product);
        let name = source.hosted_decoder()?;
        let directory = source.directory();
        let tokenizer_asset = directory
            .tokenizer_assets
            .per_component
            .get(name)
            .or(directory.tokenizer_assets.shared.as_ref())
            .context("original hosted decoder tokenizer disappeared from its prepared directory")?
            .clone();
        let model = ModelDirectory {
            root: directory.root.clone(),
            model_path: directory
                .model_paths
                .get(name)
                .with_context(|| format!("original hosted decoder '{name}' has no source path"))?
                .clone(),
            tokenizer_asset,
            metadata_path: directory.metadata_path.clone(),
        };
        Ok(Arc::new(Self {
            directory: model,
            original_source: original_source.to_path_buf(),
            control,
            provider: provider.cloned(),
            imported: None,
            file_workflow: Some(Arc::new(product)),
            execution: None,
            gguf_metadata_cache: std::sync::OnceLock::new(),
        }))
    }
    pub(super) fn native_source(&self) -> crate::native_model_source::NativeModelSource {
        match &self.imported {
            Some(imported) => crate::native_model_source::NativeModelSource::KeyedGraph(Box::new(
                self.execution_graph(imported).clone(),
            )),
            None => crate::native_model_source::NativeModelSource::File(
                self.directory.model_path.clone(),
            ),
        }
    }
    pub(super) fn metadata_hints(
        &self,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<MetadataHints> {
        if let Some(imported) = &self.imported {
            return Ok(MetadataHints::scan(
                imported
                    .graph
                    .model_metadata_props
                    .iter()
                    .map(|entry| onnx_std::HintEntry {
                        scope: onnx_std::HintScope::Model,
                        source: onnx_std::HintSource::OnnxMetadata,
                        key: entry.key.clone(),
                        value: entry.value.clone(),
                    }),
            ));
        }
        load_model_metadata_hints(&self.directory.model_path, limits)
    }
    pub(super) fn native_graph_io(
        &self,
        kv_inputs: &[String],
        kv_outputs: &[String],
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<nxrt_model_io::GraphIoMetadata> {
        match &self.imported {
            Some(imported) => Ok(nxrt_model_io::graph_io_from_ir(
                self.execution_graph(imported),
            )?),
            None => Ok(nxrt_model_io::graph_io_from_model_path_for_kv_pairs(
                &self.directory.model_path,
                kv_inputs,
                kv_outputs,
                limits,
            )?),
        }
    }
    /// Borrow actual prepared workflow contracts without reading source siblings.
    pub fn pipeline_directory(&self) -> Option<&nxrt_model_io::PipelineModelDirectory> {
        if let Some(workflow) = &self.file_workflow {
            return Some(&workflow.directory);
        }
        if let Some(workflow) = self
            .imported
            .as_ref()
            .and_then(|imported| imported.paired_workflow.as_ref())
        {
            return Some(&workflow.directory);
        }
        None
    }
    pub(crate) fn has_prepared_audio_span(&self) -> bool {
        {
            self.import()
                .and_then(|imported| imported.audio_geometry)
                .is_some()
        }
    }

    pub fn image_input_contract(&self) -> Option<ImageInputContract> {
        if let Some(imported) = &self.imported {
            return imported.image_geometry;
        }
        None
    }

    pub(crate) fn windowed_image_worker(
        &self,
    ) -> Option<&crate::multimodal::windowed_image::WindowedImageWorker> {
        self.import()
            .and_then(|imported| imported.windowed_image.as_ref())
    }

    /// Whether this model was explicitly prepared for the Native CPU still-image worker.
    pub fn has_windowed_image_worker(&self) -> bool {
        self.windowed_image_worker()
            .is_some_and(|worker| worker.kv_tier() == nxrt_memory_api::Tier::Host)
    }

    /// Validate the decoder's actual reserved image roles and the lower bound
    /// on prefill rows before acquiring the encoded image.
    /// The caller renders the typed image and empty-part control with the
    /// same template and settings. This checks their token boundaries; it
    /// does not attest who rendered the supplied strings.
    pub fn prepare_windowed_chat_prompt(
        self: &Arc<Self>,
        rendered: &str,
        empty_image_control: &str,
        max_prompt_rows: usize,
    ) -> anyhow::Result<crate::multimodal::windowed_image::PreparedWindowedChatPrompt> {
        let worker = self.windowed_image_worker().context(
            "windowed chat image requires the explicit Native CPU worker and its original mmproj",
        )?;
        let tokenizer = self.tokenizer()?;
        let encode = |prompt| {
            tokenizer.encode_with_options(
                prompt,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
        };
        worker.prepare_chat_prompt(
            Arc::clone(self),
            encode(rendered).context("tokenize the complete typed image chat prompt")?,
            &encode(empty_image_control).context("tokenize the complete empty image control")?,
            max_prompt_rows,
        )
    }

    /// Whether this model was prepared for explicit one-window Native CPU audio.
    pub fn has_windowed_audio_worker(&self) -> bool {
        self.import()
            .is_some_and(|imported| imported.windowed_audio.is_some())
    }

    /// Resolve one structural user audio slot against this explicit CPU
    /// worker's original chat template and tokenizer. The returned lexical
    /// IDs and insertion index are not an encoded-audio or KV admission.
    pub fn prepare_single_window_audio_chat_prompt(
        self: &Arc<Self>,
        messages: &[nxrt_model_io::ChatMessage],
        limits: nxrt_model_io::TemplateLimits,
    ) -> anyhow::Result<crate::multimodal::windowed_audio::PreparedWindowedChatAudio> {
        let imported = self
            .import()
            .context("audio chat preparation requires the original GGUF decoder and projector")?;
        let worker = imported.windowed_audio.as_ref().context(
            "audio chat preparation requires the explicit Native CPU one-window audio worker",
        )?;
        let template = imported
            .chat_template
            .as_ref()
            .context("audio chat preparation requires the original decoder-owned chat template")?;
        let facts = imported
            .metadata
            .package
            .as_ref()
            .and_then(|package| package.tokenizer.as_ref())
            .and_then(|tokenizer| tokenizer.special_tokens.as_ref())
            .context("prepared audio decoder is missing its original tokenizer role facts")?;
        let (tokens, insertion, rendered) =
            worker.prepare_chat_prompt(template, &imported.tokenizer, facts, messages, limits)?;
        Ok(
            crate::multimodal::windowed_audio::PreparedWindowedChatAudio {
                model: Arc::clone(self),
                tokens,
                insertion,
                rendered,
            },
        )
    }

    /// Media kinds this model's per-input media projector declares, or `None`
    /// when no such projector was paired with the decoder.
    pub fn projected_media_capabilities(
        &self,
    ) -> Option<crate::multimodal::projected_media::MediaInputCapabilities> {
        self.import()
            .and_then(|imported| imported.projected_media.as_ref())
            .map(crate::multimodal::projected_media::ProjectedMediaWorker::capabilities)
    }

    /// Render typed text, image and video parts with the original template.
    /// Supply the encoded attachments in
    /// [`PreparedMediaChatPrompt::media_kinds`] order when generating.
    ///
    /// [`PreparedMediaChatPrompt::media_kinds`]: crate::multimodal::projected_media::PreparedMediaChatPrompt::media_kinds
    pub fn prepare_media_chat_prompt(
        self: &Arc<Self>,
        messages: &[nxrt_model_io::ChatMessage],
        limits: nxrt_model_io::TemplateLimits,
    ) -> anyhow::Result<crate::multimodal::projected_media::PreparedMediaChatPrompt> {
        let imported = self
            .import()
            .context("media chat requires the original GGUF decoder and its mmproj")?;
        let worker = imported
            .projected_media
            .as_ref()
            .context("media chat requires a decoder paired with an mmproj that declares per-input image and video projection")?;
        let template = imported
            .chat_template
            .as_ref()
            .context("media chat requires the original decoder-owned chat template")?;
        let (tokens, slots, rendered) =
            worker.prepare_chat_prompt(template, &imported.tokenizer, messages, limits)?;
        Ok(
            crate::multimodal::projected_media::PreparedMediaChatPrompt {
                model: Arc::clone(self),
                tokens,
                slots,
                rendered,
            },
        )
    }

    pub fn model_directory(&self) -> &ModelDirectory {
        &self.directory
    }
    pub(super) fn original_source(&self) -> &Path {
        &self.original_source
    }
    pub fn load_control(&self) -> &ModelLoadControl {
        &self.control
    }
    pub fn checkpoint(&self, phase: ModelLoadPhase) -> anyhow::Result<()> {
        self.control.check(phase)?;
        if let Some(imported) = &self.imported {
            imported.verify_sources_unchanged()?;
        }
        Ok(())
    }
    /// Identity of the prepared program, tokenizer, metadata and original
    /// sources. Reuse the digest computed during import for placement checks.
    pub fn import_identity(&self) -> Option<[u8; 32]> {
        self.import().map(|source| source.identity)
    }

    pub fn is_imported(&self) -> bool {
        self.imported.is_some()
    }
    pub fn chat_template(&self) -> Option<&nxrt_model_io::ChatTemplate> {
        if let Some(imported) = &self.imported {
            return imported.chat_template.as_ref();
        }
        None
    }
    pub(super) fn validate_authority(
        &self,
        config: &EngineConfig,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<()> {
        let audio_limit = validate_single_window_audio_policy(config)?;
        ensure!(
            self.import()
                .and_then(|imported| imported.windowed_audio.as_ref())
                .map(|worker| worker.peak_kv_bytes())
                == audio_limit,
            "single-window CPU audio policy changed after preparation; prepare the matching source and Host KV limit again"
        );
        let windowed_peak_kv_bytes = config.gguf_import.windowed_image_peak_kv_bytes()?;
        #[cfg(not(feature = "native-cuda"))]
        ensure!(
            config
                .gguf_import
                .windowed_cuda_image_max_peak_kv_bytes
                .is_none(),
            "disposable windowed CUDA image generation requires a build with native-cuda; select the Native CPU worker or rebuild with native-cuda"
        );
        #[cfg(feature = "native-cuda")]
        if config
            .gguf_import
            .windowed_cuda_image_max_peak_kv_bytes
            .is_some()
        {
            ensure!(
                config.native_shared_kv_axes.is_none()
                    && config.host_placement.is_none()
                    && config.host_prefill.is_none()
                    && config.fixed_pipeline.is_none()
                    && config.startup_lora.is_empty()
                    && config.draft_model.is_none()
                    && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null)
                    && crate::config::resolve_native_decode_batch(config.native_decode_batch)? == 1,
                "disposable windowed CUDA images require a dedicated single-sequence decoder without shared KV, split placement, adapters, speculation, or an external KV connector"
            );
        }
        ensure!(
            self.is_imported() || windowed_peak_kv_bytes.is_none(),
            "windowed image worker requires a prepared original GGUF decoder and its mmproj; the selected package has no such worker"
        );
        ensure!(
            self.is_imported()
                || (config.gguf_import.cache_type_k.is_none()
                    && config.gguf_import.cache_type_v.is_none()),
            "cache-type-k/v select GGUF execution storage. ONNX packages declare their own K/V port types"
        );
        ensure!(
            self.is_imported() || !config.gguf_import.has_source_configs(),
            "prepared package has no GGUF JSON source configuration consumer; remove --hf-config/--gguf-source-config or prepare the original GGUF source with those explicit configurations"
        );
        if self.file_workflow.is_some() {
            ensure!(
                config.decode_backend == EngineDecodeBackend::Native
                    && config
                        .native_device
                        .as_ref()
                        .is_none_or(|device| device == &crate::NativeDecodeDevice::Cpu),
                "prepared original hosted workflow requires its actual Native CPU placement; prepare a different source plan before selecting another backend/device"
            );
        }
        if self.is_imported() {
            {
                let imported = self.imported.as_ref().unwrap();
                validate_prepared_gguf_cuda_request(
                    &imported.device,
                    imported
                        .explicit_cuda
                        .as_ref()
                        .map(super::governor::ExplicitCudaSelection::ordinal),
                    config,
                )?;
                if let Some(admission) = &imported.retained_amd {
                    admission.validate_load(&imported.device, config)?;
                }
                if !config.startup_lora.is_empty() {
                    imported.adapter_product.as_ref().context("prepared GGUF has no complete original GGUF linear adapter source product; prepare a fresh model with the actual startup sources before enabling LoRA")?.validate_capacity(config.startup_lora.len())?;
                }
                let requested = config_selections(&config.gguf_import)?;
                ensure!(
                    requested.len() == imported.config_sources.len(),
                    "prepared GGUF configuration role set changed (admitted {:?}, requested {:?}); prepare a fresh capability instead of adding/removing an admitted config role",
                    imported.config_sources.keys().collect::<Vec<_>>(),
                    requested.keys().collect::<Vec<_>>()
                );
                for (role, admitted) in &imported.config_sources {
                    ensure!(
                        requested
                            .get(role)
                            .is_some_and(|path| path == &admitted.selection
                                || path == admitted.source.source().path()),
                        "prepared GGUF configuration selection for role {role:?} changed (admitted {}, requested {:?}); prepare a fresh capability for the selected source",
                        admitted.selection.display(),
                        requested.get(role)
                    );
                }
                let requested = config
                    .mmproj
                    .as_ref()
                    .map(GgufSourceSelection::absolute)
                    .transpose()?;
                let known = &imported.companion_selection;
                let canonical = if imported.companion_sources.is_empty() {
                    None
                } else {
                    Some(GgufSourceSelection::exact(
                        imported
                            .companion_sources
                            .iter()
                            .map(|s| s.source().path().to_path_buf())
                            .collect(),
                    )?)
                };
                let canonical_entry = imported
                    .companion_sources
                    .first()
                    .map(|s| GgufSourceSelection::Discover(s.source().path().to_path_buf()));
                ensure!(
                    requested == *known || requested == canonical || requested == canonical_entry,
                    "prepared model companion source selection changed; prepare a fresh capability instead of adding/removing/replacing its admitted member role"
                );
                ensure!(
                    config.decode_backend == EngineDecodeBackend::Native,
                    "prepared GGUF requires its admitted Native backend; select Native rather than ORT"
                );
                let imported = self.imported.as_ref().unwrap();
                let effective_context =
                    config.context_limit.map_or(imported.source_context, |cap| {
                        imported.source_context.min(cap.get())
                    });
                ensure!(
                    effective_context == imported.effective_context,
                    "prepared GGUF effective context {} differs from requested {effective_context}; prepare a fresh capability for the new context ceiling",
                    imported.effective_context
                );
                ensure!(
                    ((imported.paired_workflow.is_none() && imported.windowed_image.is_none())
                        || imported.kv_storage == config.gguf_import.kv_storage_plan())
                        && imported.packed_activation_arithmetic
                            == config.gguf_import.packed_activation_arithmetic
                        && imported.fixed_request
                            == AttentionRequest::from_policy(&config.gguf_import)
                        && imported
                            .windowed_image
                            .as_ref()
                            .map(|worker| worker.max_peak_kv_bytes())
                            == windowed_peak_kv_bytes
                        && imported.windowed_image.as_ref().is_none_or(|worker| {
                            (worker.kv_tier() == nxrt_memory_api::Tier::Device)
                                == config
                                    .gguf_import
                                    .windowed_cuda_image_max_peak_kv_bytes
                                    .is_some()
                        }),
                    "prepared GGUF KV storage, packed activation arithmetic, attention layout or windowed image policy differs from the load policy; prepare a fresh capability for the new graph or limit"
                );
            }
            ensure!(
                match (&self.provider, provider) {
                    (None, None) => true,
                    (Some(original), Some(actual)) => Arc::ptr_eq(original, actual),
                    _ => false,
                },
                "prepared GGUF capability belongs to a different Host/process authority provider; prepare and load with the same authority instead of transferring an admitted mapping into another governor"
            );
        }
        Ok(())
    }
    /// Borrow the sealed imported model's typed inference facts without reading
    /// any files. Ordinary package/file models and non-Native builds return None.
    pub fn inference_metadata(&self) -> Option<&InferenceMetadata> {
        if let Some(workflow) = &self.file_workflow {
            return workflow.directory.metadata.as_ref();
        }
        if let Some(imported) = &self.imported {
            return Some(
                self.execution
                    .as_ref()
                    .map_or(&imported.metadata, |x| &x.metadata),
            );
        }
        None
    }

    pub fn tokenizer(&self) -> anyhow::Result<Tokenizer> {
        if let Some(workflow) = &self.file_workflow {
            return Ok(crate::pipeline::HostedWorkflowSource::Files(workflow)
                .tokenizer()
                .clone());
        }
        if let Some(imported) = &self.imported {
            return Ok(imported.tokenizer.clone());
        }
        self.directory
            .tokenizer_asset
            .load()
            .map_err(anyhow::Error::new)
    }
    pub(crate) fn resolve(
        path: &Path,
        config: &EngineConfig,
        session_options: &LoadOptions,
        selection: &onnx_model_package::SelectionRequest,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        control.check(ModelLoadPhase::OpenSource)?;
        ensure!(
            config.mmproj.is_none() || path.is_file(),
            "mmproj companion configuration requires an explicit GGUF decoder file; authored packages already declare their own component sources"
        );
        ensure!(
            !config.gguf_import.has_source_configs() || path.is_file(),
            "explicit --hf-config/--gguf-source-config requires an original GGUF decoder file; authored packages declare their own semantic metadata, so remove these options for package loads"
        );
        if path.is_file() {
            {
                return Self::resolve_gguf(
                    &GgufSourceSelection::Discover(path.to_path_buf()),
                    config,
                    session_options,
                    provider,
                    control,
                );
            }
        }
        if let Some(product) = crate::pipeline::PreparedFileWorkflow::resolve(
            path,
            config,
            session_options,
            selection,
        )? {
            control.check(ModelLoadPhase::OpenSource)?;
            return Self::from_file_workflow(path, product, provider, control);
        }
        let directory=ModelDirectory::load_with_package_selection(path,selection)
            .with_context(||format!("resolve model source '{}'; provide a complete package directory or an explicitly supported immutable GGUF file",path.display()))?;
        control.check(ModelLoadPhase::OpenSource)?;
        Ok(Arc::new(Self {
            directory,
            original_source: path.to_path_buf(),
            control,
            provider: provider.cloned(),
            imported: None,
            file_workflow: None,
            execution: None,
            gguf_metadata_cache: std::sync::OnceLock::new(),
        }))
    }
    pub(super) fn resolve_gguf(
        selection: &GgufSourceSelection,
        config: &EngineConfig,
        session_options: &LoadOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        control.check(ModelLoadPhase::OpenSource)?;
        {
            let imported = Arc::new(PreparedImport::prepare(
                selection,
                config,
                session_options,
                provider,
                &control,
            )?);
            let specialize = imported.explicit_cuda.is_some() || imported.retained_amd.is_some();
            let model = Arc::new(Self {
                directory: imported.directory.clone(),
                original_source: imported.directory.model_path.clone(),
                control,
                provider: provider.cloned(),
                imported: Some(imported),
                file_workflow: None,
                execution: None,
                gguf_metadata_cache: std::sync::OnceLock::new(),
            });
            if specialize {
                model.for_execution(&config.gguf_import)
            } else {
                Ok(model)
            }
        }
    }
    pub(super) fn startup_adapter_product(
        &self,
        count: usize,
    ) -> anyhow::Result<Option<&super::gguf_adapters::ImportedAdapterProduct>> {
        if count == 0 {
            return Ok(None);
        }
        match self.imported.as_ref() {
            None => Ok(None),
            Some(imported) => {
                let product=imported.adapter_product.as_ref().context("prepared original source has no complete original GGUF linear adapter scope; prepare a fresh model with its actual startup factor files before enabling LoRA")?;
                product.validate_capacity(count)?;
                Ok(Some(product))
            }
        }
    }
    pub(super) fn import(&self) -> Option<&Arc<PreparedImport>> {
        self.imported.as_ref()
    }
}

struct AdmittedConfig {
    selection: std::path::PathBuf,
    source: nxrt_loader::AdmittedWeightSource,
}

fn validate_configured_cuda_gguf_policy(config: &EngineConfig) -> anyhow::Result<()> {
    use super::ImportedKvStorage::Float16;
    let policy = &config.gguf_import;
    ensure!(
        config.decode_backend == EngineDecodeBackend::Native
            && policy.kv_storage_plan() == super::KvStoragePlan::uniform(Float16, Float16)
            && policy.packed_activation_arithmetic
                == nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8
            && config.decode_precision == nxrt_session::DecodePrecision::Model
            && !policy.fixed_attention,
        "explicit Native CUDA bare GGUF requires indexed text with FP16 K/V, default packed activation arithmetic and no fixed-attention or precision override; restore those options or select Native CPU"
    );
    ensure!(
        config.mmproj.is_none()
            && config.package_variant.is_none()
            && policy.windowed_image_peak_kv_bytes()?.is_none()
            && !policy.has_source_configs()
            && config.startup_lora.is_empty()
            && !config.speculative_pool.needs_verify_traces()
            && config.native_shared_kv_axes.is_none()
            && config.host_prefill.is_none()
            && config.host_placement.is_none()
            && config.fixed_pipeline.is_none()
            && config.native_state_files == crate::NativeStateFilePolicy::Disabled
            && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
        "explicit Native CUDA bare GGUF supports a single decoder for named buffered text; remove companion/source configs, adapters, speculative sidecars, split placement, state files or KV connectors, or select Native CPU"
    );
    super::governor::validate_configured_cuda_options(config)
}

const WINDOWED_AUDIO_PROCESSOR: &str = "audio_processor";

fn validate_single_window_audio_policy(
    config: &EngineConfig,
) -> anyhow::Result<Option<std::num::NonZeroUsize>> {
    let policy = &config.gguf_import;
    let Some(limit) = policy.single_window_audio_max_peak_kv_bytes else {
        return Ok(None);
    };
    ensure!(
        config.decode_backend == EngineDecodeBackend::Native
            && matches!(config.native_device, Some(crate::NativeDecodeDevice::Cpu))
            && config.mmproj.is_some()
            && policy.hf_config.is_some()
            && policy.auxiliary_configs.len() == 1
            && policy
                .auxiliary_configs
                .contains_key(WINDOWED_AUDIO_PROCESSOR),
        "single-window encoded audio requires explicit Native CPU, the original mmproj, hf_config thinker JSON, and the sole audio_processor source role"
    );
    ensure!(
        policy.windowed_image_peak_kv_bytes()?.is_none()
            && policy.kv_storage_plan()
                == super::KvStoragePlan::uniform(
                    super::ImportedKvStorage::Float32,
                    super::ImportedKvStorage::Float32
                )
            && !policy.fixed_attention
            && config.native_decode_batch.unwrap_or(1) == 1
            && config.startup_lora.is_empty()
            && config.draft_model.is_none()
            && matches!(config.speculative_mode, crate::SpeculativeMode::None)
            && config.host_placement.is_none()
            && config.host_prefill.is_none()
            && config.fixed_pipeline.is_none()
            && config.native_shared_kv_axes.is_none()
            && config.native_state_files == crate::NativeStateFilePolicy::Disabled
            && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
        "single-window CPU audio needs one FP32 append-KV decoder without image policy, speculation, adapters, split placement, snapshots or KV connectors"
    );
    Ok(Some(limit))
}

fn validate_prepared_gguf_cuda_request(
    device: &crate::NativeDecodeDevice,
    configured_ordinal: Option<u32>,
    config: &EngineConfig,
) -> anyhow::Result<()> {
    use crate::NativeDecodeDevice::Cuda;
    match (configured_ordinal, config.native_device.as_ref()) {
        (Some(_), None) => validate_configured_cuda_gguf_policy(config),
        (Some(ordinal), Some(Cuda { index })) if index.unwrap_or(0) == ordinal => {
            validate_configured_cuda_gguf_policy(config)
        }
        (Some(ordinal), requested) => anyhow::bail!(
            "prepared GGUF pins the configured Native CUDA:{ordinal} plugin, not {requested:?}; prepare a fresh capability to change devices"
        ),
        (None, Some(Cuda { .. })) => anyhow::bail!(
            "prepared GGUF was not admitted for the explicit Native CUDA plugin; prepare the source again with the explicit device or leave the device unset to inherit placement"
        ),
        (None, requested) => {
            ensure!(
                requested.is_none_or(|requested| requested == device),
                "prepared GGUF capability requires its admitted Native placement {device:?}, received {requested:?}; leave the device unset or prepare a fresh capability"
            );
            Ok(())
        }
    }
}

pub(super) fn retained_amd_backing_limit(
    limit: nxrt_scheduler::ResourceLimit,
) -> anyhow::Result<usize> {
    let nxrt_scheduler::ResourceLimit::Bytes(bytes) = limit else {
        anyhow::bail!(
            "retained AMD generation requires a finite Device backing ceiling; set limits.vram_limit to explicit bytes"
        );
    };
    let limit = usize::try_from(bytes)
        .context("retained AMD Device ceiling exceeds the platform byte range")?;
    ensure!(
        limit > 0,
        "retained AMD Device backing ceiling must be positive"
    );
    Ok(limit)
}

fn validate_retained_amd_gguf_policy(config: &EngineConfig) -> anyhow::Result<usize> {
    use super::ImportedKvStorage::Float16;
    let policy = &config.gguf_import;
    ensure!(
        config.decode_backend == EngineDecodeBackend::Native
            && policy.kv_storage_plan() == super::KvStoragePlan::uniform(Float16, Float16)
            && policy.packed_activation_arithmetic
                == nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8
            && !policy.fixed_attention
            && config.decode_precision == nxrt_session::DecodePrecision::Model
            && crate::config::resolve_native_decode_batch(config.native_decode_batch)? == 1,
        "explicit retained AMD bare GGUF requires one indexed token sequence, FP16 K/V, default packed arithmetic and the model precision; remove batch, fixed attention or precision overrides"
    );
    ensure!(
        config.mmproj.is_none()
            && config.package_variant.is_none()
            && !policy.has_source_configs()
            && policy.windowed_image_peak_kv_bytes()?.is_none()
            && config.native_shared_kv_axes.is_none()
            && config.host_placement.is_none()
            && config.host_prefill.is_none()
            && config.fixed_pipeline.is_none()
            && matches!(config.device_policy, crate::config::DevicePolicy::Auto)
            && config.native_state_files == crate::NativeStateFilePolicy::Disabled
            && config.kv_cache_dir.is_none()
            && config.startup_lora.is_empty()
            && config.draft_model.is_none()
            && matches!(config.speculative_mode, crate::SpeculativeMode::None)
            && !config.speculative_pool.needs_verify_traces()
            && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null)
            && !config.allow_runtime_override,
        "explicit retained AMD bare GGUF supports named buffered text only; remove companion/source configs, placement overrides, snapshots, connectors, adapters, speculation and runtime budget overrides"
    );
    retained_amd_backing_limit(config.limits.vram_limit)
}

struct RetainedAmdGgufAdmission {
    library: std::path::PathBuf,
    backing_limit: usize,
}

impl RetainedAmdGgufAdmission {
    fn prepare(config: &EngineConfig) -> anyhow::Result<Option<Self>> {
        use crate::{NativeDecodeDevice, native_decode::NativeDecodeSession};
        use nxrt_ep_api::abi::{
            PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
        };
        let Some(device @ NativeDecodeDevice::TrustedDevicePlugin(plugin)) = &config.native_device
        else {
            return Ok(None);
        };
        if !NativeDecodeSession::requests_retained_amd(device) {
            return Ok(None);
        }
        let backing_limit = validate_retained_amd_gguf_policy(config)?;
        let spec = plugin.spec();
        ensure!(
            matches!(
                spec.contract().resident_binding(),
                Some((
                    PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                    PluginDeviceGeometry::Symbolic
                ))
            ),
            "retained AMD bare GGUF requires the trusted symbolic Device profile with the standard plugin factory"
        );
        ensure!(
            spec.library().is_absolute(),
            "retained AMD bare GGUF requires an absolute trusted plugin path, received '{}'; select the exact AMD plugin image",
            spec.library().display()
        );
        let library = spec.library().canonicalize().with_context(|| format!(
            "resolve trusted AMD plugin '{}' before admitting GGUF weights; install the matching image",
            spec.library().display()
        ))?;
        ensure!(
            spec.library() == library,
            "retained AMD bare GGUF must open the admitted canonical plugin path '{}', not '{}'; use the resolved image path in the trusted spec",
            library.display(),
            spec.library().display()
        );
        Ok(Some(Self {
            library,
            backing_limit,
        }))
    }

    fn validate_load(
        &self,
        device: &crate::NativeDecodeDevice,
        config: &EngineConfig,
    ) -> anyhow::Result<()> {
        let crate::NativeDecodeDevice::TrustedDevicePlugin(plugin) = device else {
            anyhow::bail!(
                "prepared retained AMD GGUF lost its trusted plugin; prepare the source again"
            );
        };
        let backing_limit = validate_retained_amd_gguf_policy(config)?;
        ensure!(
            self.backing_limit == backing_limit,
            "prepared retained AMD GGUF pins a {}-byte Device ceiling, received {backing_limit}; prepare the source again for the new budget",
            self.backing_limit
        );
        let requested = plugin.spec().library().canonicalize().with_context(|| format!(
            "verify prepared AMD plugin image '{}'; restore the trusted image or prepare the source again",
            plugin.spec().library().display()
        ))?;
        ensure!(
            requested == self.library,
            "prepared retained AMD GGUF pins plugin image '{}', not '{}'; prepare the source again for the new image",
            self.library.display(),
            requested.display()
        );
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttentionRequest {
    Standard,
    PreferFixed,
    RequireFixed,
}

impl AttentionRequest {
    fn from_policy(policy: &super::GgufImportPolicy) -> Self {
        if policy.fixed_attention {
            Self::RequireFixed
        } else if policy.prefer_fixed_attention {
            Self::PreferFixed
        } else {
            Self::Standard
        }
    }
}

pub(crate) struct PreparedImport {
    pub(super) directory: ModelDirectory,
    pub(super) metadata: InferenceMetadata,
    pub(super) tokenizer: Tokenizer,
    chat_template: Option<nxrt_model_io::ChatTemplate>,
    pub(crate) sources: Vec<nxrt_loader::AdmittedWeightSource>,
    pub(crate) keyed_files: Vec<nxrt_loader::KeyedWeightFile>,
    pub(super) planning: super::governor::HostPlanningDomain,
    pub(super) mapping: Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    pub(crate) identity: [u8; 32],
    pub(super) adapter_product: Option<super::gguf_adapters::ImportedAdapterProduct>,
    pub(super) paired_workflow: Option<Arc<crate::pipeline::PreparedWorkflow>>,
    pub(super) companion_sources: Vec<nxrt_loader::AdmittedWeightSource>,
    // A semantic JSON source is not a weight file and never enters mmproj roles.
    config_sources: std::collections::BTreeMap<String, AdmittedConfig>,
    // Preserve the admitted request spelling alongside the canonical source.
    // Later workers compare known paths without reopening a replaced/unlinked file.
    pub(super) companion_selection: Option<GgufSourceSelection>,
    pub(super) image_geometry: Option<ImageInputContract>,
    pub(super) audio_geometry: Option<PreparedAudioGeometry>,
    pub(super) windowed_image: Option<crate::multimodal::windowed_image::WindowedImageWorker>,
    pub(super) windowed_audio: Option<crate::multimodal::windowed_audio::WindowedAudioWorker>,
    pub(super) projected_media: Option<crate::multimodal::projected_media::ProjectedMediaWorker>,
    pub(super) fixed_attention: bool,
    fixed_request: AttentionRequest,
    pub(super) residuals: Vec<nxrt_ir::ValueId>,
    kv_storage: super::KvStoragePlan,
    packed_activation_arithmetic: nxrt_ir::packed_arithmetic::ArithmeticPreference,
    pub(super) source_context: usize,
    pub(super) effective_context: usize,
    /// Ordered trunk layer indices actually exported in `hidden_tap_features`.
    pub(crate) exported_tap_layers: Vec<usize>,
    build_options: onnx_gguf_importer::BuildOptions,
    pub(super) onnx_load_limits: nxrt_loader::OnnxLoadLimits,
    // Placement is resolved once against the actual preparation options. A
    // later worker must not re-probe a changed environment or accelerator.
    pub(super) device: crate::NativeDecodeDevice,
    pub(super) explicit_cuda: Option<super::governor::ExplicitCudaSelection>,
    retained_amd: Option<RetainedAmdGgufAdmission>,
    /// Source-preserving executable IR. Clones share constant payloads; the
    /// admitted GGUF capability supplies external initializers at session load.
    pub(super) graph: nxrt_ir::Graph,
}
impl PreparedImport {
    pub(crate) fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }

    /// The physical K/V storage this import specialized its graph with.
    pub(super) fn kv_storage(&self) -> super::KvStoragePlan {
        self.kv_storage
    }

    pub(super) fn verify_sources_unchanged(&self) -> anyhow::Result<()> {
        for source in self.sources.iter().chain(&self.companion_sources) {
            source.verify_unchanged()?;
        }
        for (role, config) in &self.config_sources {
            config
                .source
                .verify_unchanged()
                .with_context(|| format!("verify prepared GGUF configuration role {role:?}"))?;
        }
        Ok(())
    }

    fn prepare(
        selection: &GgufSourceSelection,
        config: &EngineConfig,
        session_options: &LoadOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: &ModelLoadControl,
    ) -> anyhow::Result<Self> {
        let path = selection.anchor();
        use onnx_gguf_importer as gguf;
        use sha2::{Digest, Sha256};
        ensure!(
            config.decode_backend == EngineDecodeBackend::Native,
            "bare GGUF source '{}' requires Native graph import with original Host source ownership; ORT is an explicit reference backend and cannot consume this admitted keyed-source capability",
            path.display()
        );
        let single_window_audio = validate_single_window_audio_policy(config)?;
        let retained_amd = RetainedAmdGgufAdmission::prepare(config)?;
        let explicit_cuda =
            if let Some(crate::NativeDecodeDevice::Cuda { index }) = config.native_device {
                validate_configured_cuda_gguf_policy(config)?;
                Some(
                    super::governor::ExplicitCudaSelection::discover(index.unwrap_or(0))
                        .and_then(super::governor::ExplicitCudaSelection::pin_for_gguf).context(
                        "select the configured CUDA plugin before admitting the bare GGUF source",
                    )?,
                )
            } else {
                None
            };
        let device = if let Some(selection) = &explicit_cuda {
            crate::NativeDecodeDevice::Cuda {
                index: Some(selection.ordinal()),
            }
        } else {
            let device =
                resolve_native_decode_device(config.native_device.clone(), session_options)
                    .context("resolve Native device before admitting the bare GGUF source")?;
            super::governor::ensure_native_decode_device_available(&device).context(
                "verify Native device availability before admitting the bare GGUF source",
            )?;
            device
        };
        ensure!(
            device.supports_bare_gguf_import() || retained_amd.is_some(),
            "bare GGUF graph import has no original keyed source admission for {device:?}; select Native CPU, CUDA, HybridExperts, or Plugin, or use a package supporting that device; no CPU fallback was performed"
        );
        ensure!(
            config.startup_lora.is_empty() || config.mmproj.is_none(),
            "direct GGUF startup adapters require an ordinary decoder complete-source product; paired producer workflows need their explicit composite adapter contract"
        );
        ensure!(
            config.package_variant.is_none(),
            "a bare GGUF file has no package variants; remove package_variant or select an authored model package"
        );
        let planning = super::governor::HostPlanningDomain::resolve(
            &config.limits,
            device.cuda_index(),
            provider,
        )?;
        let mapping = planning.mapping_admission();
        let policy = &config.gguf_import;
        let selection_mmproj = config.mmproj.as_ref();
        let windowed_peak_kv_bytes = policy.windowed_image_peak_kv_bytes()?;
        let windowed_cuda = policy.windowed_cuda_image_max_peak_kv_bytes.is_some();
        if windowed_peak_kv_bytes.is_some() {
            ensure!(
                selection_mmproj.is_some()
                    && policy.kv_storage_plan()
                        == super::KvStoragePlan::uniform(
                            super::ImportedKvStorage::Float32,
                            super::ImportedKvStorage::Float32
                        )
                    && !policy.fixed_attention
                    && !policy.has_source_configs()
                    && config.native_decode_batch.unwrap_or(1) == 1
                    && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && config.draft_model.is_none(),
                "windowed image worker requires one sequence, Float32 append KV, the original decoder and its mmproj, and no extra source configuration or speculation"
            );
            ensure!(
                if windowed_cuda {
                    matches!(
                        config.native_device.as_ref(),
                        Some(crate::NativeDecodeDevice::Cuda { .. })
                    ) && crate::config::resolve_native_decode_batch(config.native_decode_batch)?
                        == 1
                } else {
                    device == crate::NativeDecodeDevice::Cpu
                },
                "windowed Host KV requires Native CPU; disposable windowed Device KV requires an explicit single-sequence Native CUDA device"
            );
        }
        if selection_mmproj.is_some() {
            ensure!(
                matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && config.draft_model.is_none(),
                "paired GGUF workflow has no authored speculative propose/verify branch; remove the draft/speculative override or select a package declaring that combined workflow"
            );
            ensure!(
                matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
                "paired GGUF workflow has no declared external KV transfer participant; select the null connector or use a package declaring that capability"
            );
        }
        let companion_sources = selection_mmproj
            .map(|selection| {
                super::gguf_sources::admit(selection, &mapping, policy, control, "mmproj.gguf")
            })
            .transpose()?
            .unwrap_or_default();
        let companion_group = selection_mmproj
            .map(|selection| {
                let group = nxrt_loader::AdmittedGgufGroup::from_sources(
                    &companion_sources,
                    policy.max_shards.get(),
                    policy.header_bytes.get(),
                    || {
                        control
                            .check(ModelLoadPhase::ResolveModel)
                            .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
                    },
                )
                .with_context(|| {
                    format!("index mmproj companion {}", selection.anchor().display())
                })?;
                super::gguf_sources::validate_source_order(selection, &group)?;
                // Explicit windowed workers resolve their own checked role.
                // Automatic admission still refuses unsupported legacy audio.
                let frontend = (windowed_peak_kv_bytes.is_none() && single_window_audio.is_none())
                    .then(|| gguf::mmproj_frontend(&group.index().index))
                    .transpose()
                    .with_context(|| {
                        format!(
                            "select mmproj source frontend for {}",
                            selection.anchor().display()
                        )
                    })?;
                Ok::<_, anyhow::Error>((group, frontend))
            })
            .transpose()?;
        let audio_frontend = matches!(
            companion_group.as_ref().and_then(|(_, frontend)| *frontend),
            Some(gguf::MmprojFrontend::RealtimeAudio)
        );
        let selections = config_selections(policy)?;
        if single_window_audio.is_none() {
            super::prepared_audio::validate_config_roles(&selections, audio_frontend)?;
        }
        let mut config_sources = std::collections::BTreeMap::new();
        let mut parsed_configs = std::collections::BTreeMap::new();
        for (role, path) in selections {
            let parent = path
                .parent()
                .context("explicit model configuration has no containing source directory")?;
            let member = path
                .file_name()
                .context("explicit model configuration needs a regular file name")?;
            let opened = nxrt_loader::OpenedWeightSource::open_confined(
                parent,
                std::path::Path::new(member),
                "gguf-source-config.json",
            )
            .with_context(|| {
                format!(
                    "open explicitly selected GGUF configuration role {role:?} at {}",
                    path.display()
                )
            })?;
            ensure!(
                opened.length() <= policy.metadata_bytes.get() as u64,
                "GGUF configuration role {role:?} at '{}' has {} bytes, above coarse metadata_bytes={}; select the original small config or raise that construction bound",
                path.display(),
                opened.length(),
                policy.metadata_bytes
            );
            let source = opened
                .admit_and_map(mapping.clone(), || {
                    control
                        .check(ModelLoadPhase::ResolveModel)
                        .map_err(|error| Box::new(error) as nxrt_loader::SourceCheckError)
                })
                .with_context(|| {
                    format!(
                        "admit GGUF configuration role {role:?} at {}",
                        path.display()
                    )
                })?;
            let parsed = gguf::CompanionModelConfig::parse(
                source.bytes(),
                source.source().path().display().to_string(),
                policy.metadata_bytes.get(),
            )
            .with_context(|| format!("parse GGUF configuration role {role:?}"))?;
            parsed_configs.insert(role.clone(), parsed);
            config_sources.insert(
                role,
                AdmittedConfig {
                    selection: path,
                    source,
                },
            );
        }
        let sources =
            super::gguf_sources::admit(selection, &mapping, policy, control, "source.gguf")?;
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            &sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || {
                control
                    .check(ModelLoadPhase::ResolveModel)
                    .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
            },
        )?;
        super::gguf_sources::validate_source_order(selection, &group)?;
        let index = &group.index().index;
        let source = &sources[group.index().source_order[0]];
        let root = source
            .source()
            .path()
            .parent()
            .context("GGUF metadata source has no containing directory")?;
        let checkpoint = |phase| -> anyhow::Result<()> {
            control.check(phase)?;
            for source in sources.iter().chain(&companion_sources) {
                source.verify_unchanged()?
            }
            for source in config_sources.values() {
                source.source.verify_unchanged()?;
            }
            Ok(())
        };
        checkpoint(ModelLoadPhase::ResolveModel)?;
        let asset = super::gguf_sources::tokenizer_asset(&group);
        let tokenizer_product = asset.load_from_gguf_source(source)?;
        let windowed_delimiters = windowed_peak_kv_bytes
            .map(|_| {
                crate::multimodal::windowed_image::ImagePromptTokens::from_decoder(
                    &group,
                    &tokenizer_product,
                )
            })
            .transpose()?;
        let tokenizer = tokenizer_product.tokenizer;
        let chat_template = match (
            index.metadata.get("tokenizer.chat_template"),
            index.metadata.get("tokenizer.chat_template.tool_use"),
        ) {
            (None, None) => None,
            (Some(nxrt_loader::GgufMetadataValue::String(template)), tool_use) => {
                let primary_eos = tokenizer_product.primary_eos_token_id;
                ensure!(
                    primary_eos.is_some(),
                    "GGUF tokenizer.chat_template requires an actual resolved primary EOS id; declare tokenizer.ggml.eos_token_id for embedded JSON instead of guessing among EOG spellings"
                );
                let bos = tokenizer_product
                    .facts
                    .bos_token_id
                    .and_then(|id| tokenizer.inner().id_to_token(id));
                let eos = primary_eos.and_then(|id| tokenizer.inner().id_to_token(id));
                let mut tmpl = nxrt_model_io::ChatTemplate::from_source_with_special_tokens(
                    *template, bos, eos,
                );
                if let Some(tool_val) = tool_use {
                    let nxrt_loader::GgufMetadataValue::String(tool_src) = tool_val else {
                        anyhow::bail!(
                            "GGUF tokenizer.chat_template.tool_use must be STRING, got {tool_val:?}"
                        );
                    };
                    tmpl = tmpl.with_tool_source(*tool_src);
                }
                Some(tmpl)
            }
            (None, Some(nxrt_loader::GgufMetadataValue::String(tool_src))) => {
                let primary_eos = tokenizer_product.primary_eos_token_id;
                ensure!(
                    primary_eos.is_some(),
                    "GGUF tokenizer.chat_template.tool_use requires an actual resolved primary EOS id; declare tokenizer.ggml.eos_token_id"
                );
                let bos = tokenizer_product
                    .facts
                    .bos_token_id
                    .and_then(|id| tokenizer.inner().id_to_token(id));
                let eos = primary_eos.and_then(|id| tokenizer.inner().id_to_token(id));
                Some(
                    nxrt_model_io::ChatTemplate::from_source_with_special_tokens(
                        *tool_src, bos, eos,
                    )
                    .with_tool_source(*tool_src),
                )
            }
            (Some(value), _) => anyhow::bail!(
                "GGUF tokenizer.chat_template must be STRING, got {value:?}; provide an authored executable Jinja template rather than an unsupported representation"
            ),
            (None, Some(value)) => {
                anyhow::bail!("GGUF tokenizer.chat_template.tool_use must be STRING, got {value:?}")
            }
        };
        let codec = tokenizer.inner().byte_decoder_info();
        let byte_level = codec.byte_level || codec.byte_fallback;
        ensure!(
            matches!(config.kv_cache_dtype, KvDType::F16 | KvDType::F32),
            "bare GGUF requires a floating-point paged KV mirror. Select f16 or f32 for --kv-cache-dtype and use --gguf-kv-storage to set execution storage"
        );
        let kv_storage = policy.kv_storage_plan();
        checkpoint(ModelLoadPhase::BuildGraph)?;
        let sequence_source = if config.mmproj.is_some() {
            nxrt_metadata::SequenceInputKind::InputsEmbeds
        } else {
            nxrt_metadata::SequenceInputKind::TokenIds
        };
        let options = gguf::BuildOptions {
            sequence_source,
            context_limit: config.context_limit,
            max_layers: config.onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let windowed_audio_recipe = single_window_audio
            .map(|limit| {
                use onnx_gguf_importer::audio_mmproj::Qwen2aWindowRecipe;
                let companion = companion_group
                    .as_ref()
                    .context("missing admitted audio projector")?;
                let processor = parsed_configs
                    .get(WINDOWED_AUDIO_PROCESSOR)
                    .context("missing admitted audio processor")?;
                let thinker = parsed_configs
                    .get(HF_CONFIG)
                    .context("missing admitted thinker config")?;
                let analysis_cap = std::num::NonZeroUsize::new(
                    config.audio_decode_limits.max_decoded_bytes.get() / size_of::<f32>(),
                )
                .context("audio PCM byte budget cannot admit a preprocessing element")?;
                let recipe = Qwen2aWindowRecipe::resolve(
                    &companion.0.index().index,
                    processor,
                    thinker,
                    gguf::clip::BuildOptions {
                        max_layers: options.max_layers,
                        max_tensors: options.max_tensors,
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    analysis_cap,
                )
                .context(
                    "admit the original projector with its explicit single-window audio sources",
                )?;
                Ok::<_, anyhow::Error>((
                    recipe,
                    Qwen2aWindowRecipe::audio_token_ids(thinker)?,
                    limit,
                ))
            })
            .transpose()?;
        let decoder_config = if audio_frontend || single_window_audio.is_some() {
            None // The selected audio frontend consumes the entire original Omni config.
        } else {
            parsed_configs.get(HF_CONFIG)
        };
        let module = if windowed_peak_kv_bytes.is_some() || single_window_audio.is_some() {
            gguf::resolve_mrope(&group, options)
        } else {
            gguf::resolve(&group, options, decoder_config)
        }
        .context("resolve original GGUF semantic roles once")?;
        let fixed_request = AttentionRequest::from_policy(policy);
        let fixed_attention = match fixed_request {
            AttentionRequest::Standard => false,
            AttentionRequest::RequireFixed => true,
            AttentionRequest::PreferFixed => {
                sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
                    && config.mmproj.is_none()
                    && config.native_decode_batch.unwrap_or(1) == 1
                    && module.supports_indexed_causal_decode()
            }
        };
        if fixed_attention {
            ensure!(
                sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
                    && !module.is_non_causal_encoder()
                    && module.decision_config().is_none()
                    && config.mmproj.is_none()
                    && (config.context_limit.is_some() || !policy.fixed_attention)
                    && config.native_decode_batch.unwrap_or(1) == 1,
                "fixed attention needs an explicit context limit and a single token-only decoder without a companion. Disable fixed attention or supply a supported input"
            );
        }
        let source_context = module.source_context();
        let logits_indices = (sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.supports_logits_indices())
        .then_some("logits_indices");
        // Host steps would bind [1, total_tokens] filled entirely with
        // ones. Omit that input at construction, without changing history
        // retention. Device replay, ragged lanes and explicit plugin port
        // specializations still need their declared validity binding.
        use nxrt_mobius::models::decoder::AppendHistory;
        const KEY_MASK: &str = "attention_mask";
        let bound_mask = matches!(&device, crate::NativeDecodeDevice::Plugin { dimension_overrides, .. }
            if dimension_overrides.iter().any(|(name, _, _)| name == KEY_MASK));
        let history = if sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.supports_attention_mask()
        {
            AppendHistory::Full {
                mask_input: (!device.uses_host_step_inputs() || bound_mask).then_some(KEY_MASK),
            }
        } else {
            AppendHistory::AllowLocal
        };
        ensure!(
            explicit_cuda.is_none()
                || (!module.is_non_causal_encoder()
                    && module.decision_config().is_none()
                    && logits_indices.is_some()
                    && history.mask_input().is_some()),
            "explicit Native CUDA bare GGUF requires a causal indexed token decoder with its generated attention mask; select Native CPU for this source"
        );
        ensure!(
            retained_amd.is_none()
                || (module.is_dense_causal_decoder()
                    && module.decision_config().is_none()
                    && logits_indices.is_some()
                    && history.mask_input().is_some()),
            "retained AMD bare GGUF requires a Dense causal indexed token decoder with a generated attention mask and no routed experts; select Native CPU for this source"
        );
        if let Some(decision_cfg) = module.decision_config().cloned() {
            ensure!(
                config.mmproj.is_none() && config.startup_lora.is_empty(),
                "bare GGUF decision import does not yet combine with mmproj or startup LoRAs; load the decision GGUF directly"
            );
            let ordered_sources: Vec<_> = group
                .index()
                .source_order
                .iter()
                .map(|&ordinal| sources[ordinal].clone())
                .collect();
            let digests: Vec<[u8; 32]> = ordered_sources.iter().map(|s| s.digest()).collect();
            let source_bytes = ordered_sources.iter().try_fold(0u64, |total, source| {
                total
                    .checked_add(source.source().length())
                    .context("decision GGUF source group length overflows")
            })?;
            let keyed_files = group.keyed_files();
            let (graph, metadata, workflow, identity, effective_context) =
                super::prepared_decision::build_decision_workflow(
                    &module,
                    &decision_cfg,
                    &tokenizer,
                    &tokenizer_product.facts,
                    byte_level,
                    nxrt_mobius::builder::Limits {
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    policy.metadata_bytes,
                    root,
                    keyed_files.clone(),
                    Arc::clone(&mapping),
                    source_bytes,
                    &format!(
                        "cache_dtype={:?}|kv_storage={:?}|ctx={:?}|device={:?}",
                        kv_storage.full.0, kv_storage, options.context_limit, device
                    ),
                    &digests,
                    policy.packed_activation_arithmetic,
                )?;
            drop(module);
            drop(group);
            checkpoint(ModelLoadPhase::ParseMetadata)?;
            let directory = ModelDirectory {
                root: root.to_path_buf(),
                model_path: source.source().path().to_path_buf(),
                tokenizer_asset: asset,
                metadata_path: None,
            };
            return Ok(Self {
                paired_workflow: Some(Arc::new(workflow)),
                companion_sources: Vec::new(),
                config_sources,
                companion_selection: None,
                image_geometry: None,
                audio_geometry: None,
                windowed_image: None,
                windowed_audio: None,
                projected_media: None,
                adapter_product: None,
                directory,
                metadata,
                tokenizer,
                chat_template,
                sources: ordered_sources,
                build_options: options,
                onnx_load_limits: config.onnx_load_limits,
                keyed_files,
                planning,
                mapping,
                identity,
                fixed_attention,
                fixed_request,
                residuals: Vec::new(),
                kv_storage,
                packed_activation_arithmetic: policy.packed_activation_arithmetic,
                source_context,
                effective_context,
                exported_tap_layers: Vec::new(),
                device,
                explicit_cuda: None,
                retained_amd: None,
                graph,
            });
        }
        if module.is_non_causal_encoder() && !module.is_masked_diffusion() {
            ensure!(
                config.mmproj.is_none() && config.startup_lora.is_empty(),
                "bare GGUF encoder/embedding import does not combine with mmproj or startup LoRAs; load the encoder GGUF directly"
            );
            let ordered_sources: Vec<_> = group
                .index()
                .source_order
                .iter()
                .map(|&ordinal| sources[ordinal].clone())
                .collect();
            let digests: Vec<[u8; 32]> = ordered_sources.iter().map(|s| s.digest()).collect();
            let source_bytes = ordered_sources.iter().try_fold(0u64, |total, source| {
                total
                    .checked_add(source.source().length())
                    .context("encoder GGUF source group length overflows")
            })?;
            let keyed_files = group.keyed_files();
            let (graph, metadata, workflow, identity, effective_context) =
                super::prepared_embedding::build_embedding_workflow(
                    &module,
                    &tokenizer,
                    &tokenizer_product.facts,
                    byte_level,
                    nxrt_mobius::builder::Limits {
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    policy.metadata_bytes,
                    root,
                    keyed_files.clone(),
                    Arc::clone(&mapping),
                    source_bytes,
                    &format!(
                        "cache_dtype={:?}|kv_storage={:?}|ctx={:?}|device={:?}",
                        kv_storage.full.0, kv_storage, options.context_limit, device
                    ),
                    &digests,
                    policy.packed_activation_arithmetic,
                )?;
            drop(module);
            drop(group);
            checkpoint(ModelLoadPhase::ParseMetadata)?;
            let directory = ModelDirectory {
                root: root.to_path_buf(),
                model_path: source.source().path().to_path_buf(),
                tokenizer_asset: asset,
                metadata_path: None,
            };
            return Ok(Self {
                paired_workflow: Some(Arc::new(workflow)),
                companion_sources: Vec::new(),
                config_sources,
                companion_selection: None,
                image_geometry: None,
                audio_geometry: None,
                windowed_image: None,
                windowed_audio: None,
                projected_media: None,
                adapter_product: None,
                directory,
                metadata,
                tokenizer,
                chat_template,
                sources: ordered_sources,
                build_options: options,
                onnx_load_limits: config.onnx_load_limits,
                keyed_files,
                planning,
                mapping,
                identity,
                fixed_attention,
                fixed_request,
                residuals: Vec::new(),
                kv_storage,
                packed_activation_arithmetic: policy.packed_activation_arithmetic,
                source_context,
                effective_context,
                exported_tap_layers: Vec::new(),
                device,
                explicit_cuda: None,
                retained_amd: None,
                graph,
            });
        }
        let fixed_qsa = matches!(&device, crate::NativeDecodeDevice::Plugin { .. });
        let profile_context = options
            .context_limit
            .map_or(source_context, |limit| source_context.min(limit.get()));
        let fixed_sparse_qsa = fixed_qsa && (1..=1_048_576).contains(&profile_context);
        let valid_tokens = (!fixed_attention
            && device.uses_host_step_inputs()
            && logits_indices.is_some()
            && module.supports_valid_tokens_for_qsa(fixed_qsa, fixed_sparse_qsa))
        .then_some("valid_tokens");
        let export_mtp_hidden = (valid_tokens.is_some() || module.supports_unpadded_mtp_hidden())
            && (config.speculative_pool.needs_mtp_hidden()
                || matches!(
                    config.speculative_mode,
                    crate::SpeculativeMode::GgufMtp { .. } | crate::SpeculativeMode::Dmtp { .. }
                ));
        let export_verify_trajectories = valid_tokens.is_some()
            && (!matches!(config.speculative_mode, crate::SpeculativeMode::None)
                || config.draft_model.is_some()
                || config.speculative_pool.needs_verify_traces()
                || std::env::var_os("NXRT_EXPORT_VERIFY_TRACES").is_some());
        use onnx_gguf_importer::speculative;
        let mut union_taps: Vec<usize> = Vec::new();
        if let Some(trunk_layers) = module.speculative_trunk_layers(valid_tokens.is_some()) {
            let want_taps = config.speculative_pool.needs_layer_taps()
                || matches!(
                    config.speculative_mode,
                    crate::SpeculativeMode::DFlash2 { .. }
                        | crate::SpeculativeMode::Dmtp { .. }
                        | crate::SpeculativeMode::GgufEagle3 { .. }
                );
            if want_taps {
                // The hybrid profile has a predeclared hot-switch layout.
                // Dense imports export only the taps declared by their sidecars.
                if valid_tokens.is_some() {
                    union_taps = speculative::default_taps(trunk_layers);
                }
                for sidecar_path in [
                    config.speculative_pool.dflash_sidecar.as_deref(),
                    config.speculative_pool.eagle3_sidecar.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    if let Ok(file) = std::fs::File::open(sidecar_path)
                        && let Ok(file_len) = file.metadata().map(|m| m.len())
                    {
                        use std::io::Read as _;
                        let cap = policy.header_bytes.get();
                        let mut buf = Vec::new();
                        let _ = file.take(cap as u64).read_to_end(&mut buf);
                        if let Ok(hdr) = nxrt_loader::gguf_index(&buf, file_len) {
                            speculative::extend_taps(&mut union_taps, trunk_layers, &hdr);
                        }
                    }
                }
                union_taps.sort_unstable();
                union_taps.dedup();
            }
        }
        let hidden_tap_layers: &[usize] = &union_taps;
        let limits = nxrt_mobius::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        };
        let (mut product, residuals) = if fixed_attention {
            module.build_fixed_with_taps(limits, logits_indices, hidden_tap_layers)
        } else {
            module
                .build_with_history_and_hybrid_extras(
                    sequence_source,
                    limits,
                    logits_indices,
                    history,
                    valid_tokens,
                    fixed_qsa,
                    fixed_sparse_qsa,
                    nxrt_mobius::models::hybrid_causal::HybridExportExtras {
                        export_mtp_hidden,
                        hidden_tap_layers,
                        export_verify_trajectories,
                    },
                )
                .map(|model| (model, Vec::new()))
        }
        .context("construct the actual Native task graph from the admitted GGUF source")?;
        // Startup adapters overlay packed bases whose contract keeps Float32
        // activations, so adapted imports keep float32 arithmetic.
        if config.startup_lora.is_empty() {
            policy.packed_activation_arithmetic
        } else {
            nxrt_ir::packed_arithmetic::ArithmeticPreference::FLOAT32
        }
        .stamp_model_metadata(&mut product.graph);
        let effective_context = product.max_sequence_length;
        let target_verification = module.dense_target_verification();
        drop(module); // The task owns its graph/constants; release construction scratch before companion preparation.
        checkpoint(ModelLoadPhase::BuildGraph)?;
        let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
        let embedding_rows = product.input_vocab;
        let output_rows = product.output_vocab;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= output_rows
                && tokenizer
                    .maximum_token_id()
                    .is_some_and(|id| u64::from(id) < embedding_rows as u64),
            "GGUF tokenizer inventory has {tokenizer_vocab} entries/{} contiguous output IDs and maximum input ID {:?}, input embeddings have {embedding_rows} rows and logits have {output_rows}; cover every generated output ID and provide embedding rows for all actual tokenizer IDs (sparse input-only IDs are permitted)",
            tokenizer.contiguous_token_id_prefix_len(),
            tokenizer.maximum_token_id()
        );

        // Hosted workflows seal the typed graph and metadata together.
        if config.mmproj.is_some() {
            super::kv_storage::apply(&mut product.graph, &mut product.decoder, kv_storage)
                .map_err(anyhow::Error::msg)?;
        }
        let mut facts = product.metadata_facts();
        if let Some(verification) = target_verification {
            facts
                .model
                .as_mut()
                .context("constructed dense decoder is missing model capability facts")?
                .target_verification = verification;
        }
        // This sealed product already owns the actual header-derived tokenizer.
        // There is no package-relative tokenizer artifact to materialize or
        // reopen: omit artifacts rather than inventing a source.gguf filename.
        let mut package = nxrt_metadata::PackageFacts {
            tokenizer: Some(nxrt_metadata::TokenizerFacts {
                algorithm: None,
                vocab_size: Some(tokenizer_vocab),
                byte_level,
                artifacts: Vec::new(),
                special_tokens: Some(tokenizer_product.facts.clone()),
            }),
            ..Default::default()
        };
        if let Some(protocol) = chat_template.as_ref().and_then(|template| {
            nxrt_metadata::ToolProtocol::from_chat_template_source(
                template.tool_source().unwrap_or_else(|| template.source()),
            )
        }) {
            let (identity, version) = protocol.declaration();
            package.tool_protocol = Some(nxrt_metadata::ToolProtocolDeclaration {
                identity: identity.into(),
                version: version.into(),
            });
        }
        facts.package = Some(package);
        // This is a newly generated admitted IR product, not a file workflow.
        // Its actual keyed source travels in the prepared capability; declaring
        // a relative graph_weights path here would invent a second file source.
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        // A paired InputsEmbeds graph cannot be published as a bare decoder
        // ABI. Its actual producer/ports/workflow are completed by attach below.
        // No discarded TokenIds graph or fabricated graph-info is constructed.
        let metadata = if config.mmproj.is_some() {
            facts
        } else {
            // Direct GGUF causal decoders (dense & hybrid Qwen4/LFM3/etc.) are
            // strictly causal and prefix-equivalent for batched verification.
            facts
                .model
                .as_mut()
                .context("built decoder lost its model capabilities")?
                .target_verification = nxrt_metadata::TargetVerification::PrefixEquivalent;
            let declaration = nxrt_mobius::metadata::declare_decoder_metadata(
                product.decoder_abi(),
                0,
                &product.graph_info()?,
                nxrt_metadata::ComponentImplementation::Graph,
                facts,
                &tokenizer_product.facts,
            )?;
            let metadata = nxrt_mobius::assembly::finalize_metadata(
                declaration,
                [("decoder", &product.graph)],
                |_| false,
            )?;
            nxrt_mobius::metadata::check_json_size(&metadata, policy.metadata_bytes.get())?;
            metadata
        };
        let adapter_product = if config.startup_lora.is_empty() {
            None
        } else {
            let product = super::gguf_adapters::ImportedAdapterProduct::prepare(
                &mut product,
                &metadata,
                config.startup_lora.len(),
            )
            .context("admit original GGUF complete original GGUF linear adapter source roles")?;
            Some(product)
        };
        let mut hash = Sha256::new();
        crate::state_identity::part(&mut hash, b"nxrt.direct-gguf.v5");
        hash_gguf_program(&mut hash, &product.graph, &tokenizer)?;
        if let Some(product) = &adapter_product {
            crate::state_identity::part(&mut hash, product.identity());
        }
        crate::state_identity::part(&mut hash, &(config_sources.len() as u64).to_le_bytes());
        for (role, config) in &config_sources {
            crate::state_identity::part(&mut hash, role.as_bytes());
            crate::state_identity::part(&mut hash, &config.source.digest());
        }
        for &ordinal in &group.index().source_order {
            crate::state_identity::part(&mut hash, &sources[ordinal].digest());
        }
        crate::state_identity::canonical(&mut hash, &serde_json::to_value(&metadata)?)?;
        let identity: [u8; 32] = hash.finalize().into();
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let directory = ModelDirectory {
            root: root.to_path_buf(),
            // The physical source is identity/display data, never an ONNX
            // artifact to reopen. Execution consumes `graph` below.
            model_path: source.source().path().to_path_buf(),
            tokenizer_asset: asset,
            metadata_path: None,
        };

        let (graph, paired_product) = if config.mmproj.is_some() {
            (product.graph.clone(), Some(product))
        } else {
            (product.graph, None)
        };
        let ordered_sources = group
            .index()
            .source_order
            .iter()
            .map(|&ordinal| sources[ordinal].clone())
            .collect();
        let keyed_files = group.keyed_files();
        drop(group);
        let mut imported = Self {
            paired_workflow: None,
            companion_sources: companion_group
                .as_ref()
                .map(|(group, _)| {
                    group
                        .index()
                        .source_order
                        .iter()
                        .map(|&i| companion_sources[i].clone())
                        .collect()
                })
                .unwrap_or_default(),
            config_sources,
            companion_selection: selection_mmproj
                .map(GgufSourceSelection::absolute)
                .transpose()?,
            image_geometry: None,
            audio_geometry: None,
            windowed_image: None,
            windowed_audio: None,
            projected_media: None,
            adapter_product,
            directory,
            metadata,
            tokenizer,
            chat_template,
            sources: ordered_sources,
            build_options: options,
            onnx_load_limits: config.onnx_load_limits,
            keyed_files,
            planning,
            mapping,
            identity,
            residuals,
            fixed_attention,
            fixed_request,
            kv_storage,
            packed_activation_arithmetic: policy.packed_activation_arithmetic,
            source_context,
            effective_context,
            exported_tap_layers: union_taps,
            device,
            explicit_cuda,
            retained_amd,
            graph,
        };
        if let Some((group, frontend)) = companion_group {
            let product = paired_product.context("paired task graph was not retained")?;
            if let Some((recipe, tokens, limit)) = windowed_audio_recipe {
                let worker = crate::multimodal::windowed_audio::WindowedAudioWorker::new(
                    recipe,
                    group.keyed_files(),
                    tokens,
                    &imported.tokenizer,
                    &product,
                    limit,
                    config,
                )?;
                super::prepared_image::attach_windowed_audio(
                    &mut imported,
                    product,
                    worker,
                    config,
                )?;
            } else if let Some(max_peak_kv_bytes) = windowed_peak_kv_bytes {
                let worker = crate::multimodal::windowed_image::WindowedImageWorker::new(
                    &group,
                    crate::multimodal::windowed_image::WindowedImageOptions {
                        build: options,
                        load_limits: config.onnx_load_limits,
                        max_encoded_bytes: std::num::NonZeroUsize::new(
                            crate::multimodal::MAX_ENCODED_MEDIA_BYTES,
                        )
                        .expect("positive media byte ceiling"),
                        max_peak_kv_bytes,
                    },
                    if windowed_cuda {
                        nxrt_memory_api::Tier::Device
                    } else {
                        nxrt_memory_api::Tier::Host
                    },
                    windowed_delimiters
                        .context("windowed worker lost its decoder-owned delimiters")?,
                    &product,
                )?;
                super::prepared_image::attach_windowed_image(
                    &mut imported,
                    product,
                    worker,
                    config,
                )?;
            } else {
                match frontend
                    .context("ordinary paired GGUF load lost its admitted mmproj frontend")?
                {
                    gguf::MmprojFrontend::Vision => {
                        match crate::multimodal::projected_media::ProjectedMediaWorker::for_declared_projector(
                            &group,
                            &imported.tokenizer,
                            &product,
                            &imported.keyed_files,
                            config,
                        )? {
                            Some(worker) => super::prepared_image::attach_projected_media(
                                &mut imported,
                                product,
                                worker,
                                config,
                            )?,
                            None => super::prepared_image::attach(
                                &mut imported,
                                product,
                                &group,
                                config,
                                control,
                            )?,
                        }
                    }
                    gguf::MmprojFrontend::Audio => super::prepared_image::attach_audio(
                        &mut imported,
                        product,
                        &group,
                        config,
                        control,
                    )?,
                    gguf::MmprojFrontend::VisionAndAudio => {
                        super::prepared_image::attach_vision_and_audio(
                            &mut imported,
                            product,
                            &group,
                            config,
                            control,
                        )?
                    }
                    gguf::MmprojFrontend::RealtimeAudio => super::prepared_audio::attach(
                        &mut imported,
                        product,
                        &group,
                        &parsed_configs,
                        options,
                        policy.metadata_bytes.get(),
                    )?,
                }
            }
            control.check(ModelLoadPhase::BuildGraph)?;
            imported.verify_sources_unchanged()?;
        }
        Ok(imported)
    }
}

#[cfg(test)]
#[path = "prepared_import_tests.rs"]
mod tests;

pub(super) const HF_CONFIG: &str = "hf_config";

fn config_selections(
    policy: &super::GgufImportPolicy,
) -> anyhow::Result<std::collections::BTreeMap<String, std::path::PathBuf>> {
    ensure!(
        !policy.auxiliary_configs.contains_key(HF_CONFIG),
        "GGUF config role {HF_CONFIG:?} is reserved for --hf-config; supply the original model configuration through --hf-config, not --gguf-source-config"
    );
    policy.auxiliary_configs.iter().map(|(role, path)| (role.as_str(), path))
        .chain(policy.hf_config.iter().map(|path| (HF_CONFIG, path)))
        .map(|(role, path)| {
            ensure!(path.file_name().is_some(), "GGUF configuration role {role:?} requires an explicit file path, received {}", path.display());
            let absolute = if path.is_absolute() {
                path.clone()
            } else {
                std::env::current_dir().context("resolve explicitly selected relative GGUF configuration from the current directory")?.join(path)
            };
            Ok((role.to_owned(), absolute))
        }).collect()
}

// Share the admitted source and immutable weights. Only graph structure and
// derived contracts vary across execution configurations.
struct ExecutionCopy {
    graph: nxrt_ir::Graph,
    metadata: InferenceMetadata,
    identity: [u8; 32],
    configured_cuda_outputs: Option<super::load::DeclaredSymbolicCudaOutputs>,
}
impl PreparedModel {
    pub(super) fn for_execution(
        self: &Arc<Self>,
        policy: &super::GgufImportPolicy,
    ) -> anyhow::Result<Arc<Self>> {
        let Some(source) = self.import() else {
            return Ok(self.clone());
        };
        if source.paired_workflow.is_some() || source.windowed_image.is_some() {
            return Ok(self.clone());
        }
        let Some(mut abi) = source.metadata.decoder_io().cloned() else {
            ensure!(
                source.explicit_cuda.is_none(),
                "explicit Native CUDA bare GGUF requires an authored decoder ABI; select Native CPU for this source"
            );
            ensure!(
                source.retained_amd.is_none(),
                "retained AMD bare GGUF requires a typed decoder ABI; select Native CPU for this source"
            );
            return Ok(self.clone());
        };
        let plan = policy.kv_storage_plan();
        let identity = storage_identity(source.identity, plan);
        if self
            .execution
            .as_ref()
            .is_some_and(|existing| existing.identity == identity)
        {
            return Ok(self.clone());
        }
        let mut graph = source.graph.clone();
        super::kv_storage::apply(&mut graph, &mut abi, plan).map_err(anyhow::Error::msg)?;
        ensure!(
            graph.num_nodes() <= source.build_options.max_nodes,
            "KV conversion exceeds the admitted graph node limit {}. Raise expanded_nodes or select F32 caches",
            source.build_options.max_nodes
        );
        let mut metadata = source.metadata.clone();
        if source.retained_amd.is_some() {
            ensure!(
                metadata.speculative.is_none()
                    && metadata
                        .pipeline
                        .as_ref()
                        .is_some_and(|pipeline| pipeline.additional_workflows.is_empty()),
                "retained AMD bare GGUF requires a single Dense decoder without speculative or auxiliary workflows; select Native CPU for this source"
            );
            crate::native_decode::resident::validate_retained_amd_gguf_graph(
                &graph,
                &abi,
                source.effective_context,
            )
            .context("prove bounded FP16 append roles of the lowered retained AMD GGUF decoder")?;
        }
        let configured_cuda_outputs = if source.explicit_cuda.is_some() {
            ensure!(
                metadata.speculative.is_none(),
                "explicit Native CUDA bare GGUF does not admit speculative decoder contracts; select Native CPU for this source"
            );
            Some(validate_configured_cuda_gguf_graph(
                &graph,
                &abi,
                source.effective_context,
            )?)
        } else {
            None
        };
        metadata.set_derived_decoder_io(abi);
        let mut copy = (**self).clone();
        copy.execution = Some(Arc::new(ExecutionCopy {
            graph,
            metadata,
            identity,
            configured_cuda_outputs,
        }));
        Ok(Arc::new(copy))
    }
    pub(super) fn execution_graph<'a>(&'a self, source: &'a PreparedImport) -> &'a nxrt_ir::Graph {
        self.execution.as_ref().map_or(&source.graph, |x| &x.graph)
    }
    pub(super) fn configured_cuda_gguf_outputs(
        &self,
    ) -> Option<&super::load::DeclaredSymbolicCudaOutputs> {
        self.execution.as_ref()?.configured_cuda_outputs.as_ref()
    }
    pub(crate) fn is_configured_cuda_gguf(&self) -> bool {
        self.configured_cuda_gguf_outputs().is_some()
    }
    pub(super) fn retained_amd_gguf_budget(&self) -> Option<usize> {
        self.execution.as_ref()?;
        Some(self.import()?.retained_amd.as_ref()?.backing_limit)
    }
    pub(super) fn execution_identity(&self) -> Option<[u8; 32]> {
        self.execution
            .as_ref()
            .map(|x| x.identity)
            .or_else(|| self.import_identity())
    }
}

fn validate_configured_cuda_gguf_graph(
    graph: &nxrt_ir::Graph,
    io: &nxrt_metadata::DecoderAbi,
    maximum: usize,
) -> anyhow::Result<super::load::DeclaredSymbolicCudaOutputs> {
    use nxrt_ir::{DataType, Dim, ValueId};
    use nxrt_metadata::{
        BatchLayout, SequenceInputKind, ShapeRecurrence, StateAliasing, StateKind, StatePortRole,
        StateUpdate, TensorContract, TensorDimension,
    };
    let unsupported = "explicit Native CUDA bare GGUF requires an indexed token decoder with bounded FP16 append K/V; select Native CPU for this graph";
    ensure!(
        graph.subgraphs().is_empty()
            && io.sequence_source == Some(SequenceInputKind::TokenIds)
            && io.hidden_output.is_some(),
        "{unsupported}"
    );
    let [group] = io.state_groups.as_slice() else {
        anyhow::bail!("{unsupported}");
    };
    ensure!(
        maximum > 0
            && group.kind == StateKind::FullAttention
            && group.layout == "head_major_bnsh"
            && group.update == Some(StateUpdate::Append)
            && group.sequence_axis == Some(2)
            && group.aliasing == StateAliasing::Forbidden
            && !group.ports.is_empty(),
        "{unsupported}; state group '{}' is not declared as bounded, separate-owner full attention append",
        group.name
    );
    let port_id = |ports: &[ValueId], name: &str| {
        ports
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some(name))
            .with_context(|| format!("{unsupported}; missing graph port '{name}'"))
    };
    let step_input = |name: Option<&str>| {
        port_id(
            graph.inputs(),
            name.with_context(|| unsupported.to_owned())?,
        )
    };
    let tokens = step_input(io.token_input.as_deref())?;
    let positions = step_input(io.position_ids_input.as_deref())?;
    let indices = step_input(io.logits_indices_input.as_deref())?;
    let mask = step_input(io.attention_mask_input.as_deref())?;
    let token = graph.value(tokens);
    let position = graph.value(positions);
    let mask_port = graph.value(mask);
    let index_port = graph.value(indices);
    let &[
        batch @ (Dim::Static(1) | Dim::Symbolic(_)),
        Dim::Symbolic(query),
    ] = token.shape()
    else {
        anyhow::bail!("{unsupported}; token input must have one batch and a symbolic query axis");
    };
    ensure!(
        token.dtype() == DataType::Int64
            && position.dtype() == DataType::Int64
            && position.shape() == token.shape()
            && mask_port.dtype() == DataType::Int64
            && matches!(mask_port.shape(), [b, Dim::Symbolic(total)] if *b == batch && *total != query)
            && index_port.dtype() == DataType::Int64
            && matches!(index_port.shape(), [Dim::Static(1) | Dim::Symbolic(_)]),
        "{unsupported}; expected INT64 positions [batch, query], mask [batch, past+query] and a single logits index"
    );
    let mut inputs = std::collections::HashSet::from([tokens, positions, indices, mask]);
    let logits = port_id(
        graph.outputs(),
        io.logits_output.as_deref().context(unsupported)?,
    )?;
    let hidden = port_id(
        graph.outputs(),
        io.hidden_output.as_deref().context(unsupported)?,
    )?;
    ensure!(
        graph.value(logits).dtype() == DataType::Float32,
        "{unsupported}; selected logits must be FP32"
    );
    let mut outputs = std::collections::HashSet::from([logits, hidden]);
    ensure!(
        inputs.len() == 4 && outputs.len() == 2,
        "{unsupported}; role ports must be distinct"
    );
    let cast_source = |id, dtype| -> Option<ValueId> {
        let value = graph.value(id);
        let node = graph.node(value.producer()?);
        match node.inputs() {
            [Some(input)]
                if node.is_default_domain() && node.op_type == "Cast" && value.dtype() == dtype =>
            {
                Some(*input)
            }
            _ => None,
        }
    };
    let mut layers = std::collections::BTreeMap::<usize, [Option<nxrt_ir::NodeId>; 2]>::new();
    for port in &group.ports {
        let input = port_id(graph.inputs(), &port.input)?;
        let output = port_id(graph.outputs(), &port.output)?;
        let seed = port
            .initializer
            .as_ref()
            .with_context(|| format!("{unsupported}; '{}' has no typed empty seed", port.input))?;
        let past = graph.value(input);
        let present = graph.value(output);
        let (
            [
                past_batch,
                Dim::Static(heads),
                Dim::Symbolic(past_rows),
                Dim::Static(width),
            ],
            [
                present_batch,
                Dim::Static(next_heads),
                Dim::Symbolic(next_rows),
                Dim::Static(next_width),
            ],
        ) = (past.shape(), present.shape())
        else {
            anyhow::bail!(
                "{unsupported}; '{}' needs rank-4 symbolic past and present",
                port.input
            );
        };
        ensure!(
            *past_batch == batch
                && *present_batch == batch
                && heads == next_heads
                && width == next_width
                && *heads > 0
                && *width > 0
                && *past_rows != query
                && past_rows != next_rows
                && *next_rows != query
                && matches!(mask_port.shape(), [_, Dim::Symbolic(total)] if total != past_rows)
                && past.dtype() == DataType::Float16
                && present.dtype() == DataType::Float16
                && port.contract.dtype == "float16"
                && seed.contract.dtype == "float16"
                && matches!(port.recurrence, ShapeRecurrence::Bounded { axis: 2, .. })
                && port.maximum_extent == Some(maximum)
                && matches!(seed.contract.shape.as_slice(),
                        [TensorDimension::Symbol(_) | TensorDimension::Fixed(1),
                         TensorDimension::Fixed(seed_heads), TensorDimension::Fixed(0),
                         TensorDimension::Fixed(seed_width)]
                        if usize::try_from(*seed_heads).ok() == Some(*heads)
                            && usize::try_from(*seed_width).ok() == Some(*width))
                && port.batch_axis == Some(0)
                && inputs.insert(input)
                && outputs.insert(output),
            "{unsupported}; '{}' needs distinct paired FP16 state with an empty seed and the declared context bound {maximum}",
            port.input
        );
        let half = match port.role {
            Some(StatePortRole::Key) => 0,
            Some(StatePortRole::Value) => 1,
            _ => anyhow::bail!(
                "{unsupported}; '{}' has no exact key or value role",
                port.input
            ),
        };
        let logical = cast_source(output, DataType::Float16).with_context(|| {
            format!(
                "{unsupported}; '{}' is not an FP16 store of a logical successor",
                port.output
            )
        })?;
        let node_id = graph.value(logical).producer().context(unsupported)?;
        let node = graph.node(node_id);
        ensure!(
            node.is_default_domain()
                && node.op_type == "Attention"
                && node.outputs().get(half + 1) == Some(&Some(logical))
                && node
                    .inputs()
                    .get(half + 4)
                    .copied()
                    .flatten()
                    .and_then(|id| cast_source(id, DataType::Float32))
                    == Some(input),
            "{unsupported}; '{}' is not paired through the matching standard Attention past/present slots",
            port.input
        );
        let entry = layers.entry(port.layer.context(unsupported)?).or_default();
        ensure!(
            entry[half].replace(node_id).is_none(),
            "{unsupported}; duplicate state ownership for '{}'",
            port.input
        );
    }
    ensure!(
        layers
            .values()
            .all(|pair| pair[0].is_some() && pair[0] == pair[1])
            && inputs.len() == graph.inputs().len()
            && outputs.len() == graph.outputs().len(),
        "{unsupported}; expected a complete K/V pair per Attention owner and no unbound graph ports"
    );
    let contracts = graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .map(|&id| {
            let value = graph.value(id);
            let name = value.name.clone().context(unsupported)?;
            let dtype = match value.dtype() {
                DataType::Int64 => "int64",
                DataType::Float16 => "float16",
                DataType::Float32 => "float32",
                _ => anyhow::bail!(
                    "{unsupported}; port '{name}' has unsupported type {:?}",
                    value.dtype()
                ),
            };
            let shape = value
                .tensor_shape()
                .context(unsupported)?
                .iter()
                .map(|dim| {
                    Ok(match dim {
                        Dim::Static(extent) => TensorDimension::Fixed(i64::try_from(*extent)?),
                        Dim::Symbolic(symbol) => TensorDimension::Symbol(format!("{symbol:?}")),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok((
                name,
                TensorContract {
                    dtype: dtype.into(),
                    shape,
                    optional: false,
                    batch_layout: BatchLayout::Shared,
                    padding: vec![],
                },
            ))
        })
        .collect::<anyhow::Result<_>>()?;
    super::load::check_symbolic_cuda_outputs(&contracts, io)
}
fn storage_identity(source: [u8; 32], plan: super::KvStoragePlan) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"nxrt.kv.execution.v2");
    hash.update(source);
    for storage in [plan.full.0, plan.full.1, plan.sliding.0, plan.sliding.1] {
        hash.update(storage.name());
        hash.update([0]);
    }
    hash.finalize().into()
}
