//! `Engine` loads Native decoders and hosted workflows.

use super::*;
use crate::engine::memory_plan::Holder;
use crate::memory_authority::{DeviceCompatibilityDomain, SharedDomains};
use crate::model_f32_weights::F32WeightAllocator;

pub(crate) fn session_options_with_load_limits(limits: nxrt_loader::OnnxLoadLimits) -> LoadOptions {
    LoadOptions {
        onnx_load_limits: limits,
        ..Default::default()
    }
}

struct NativeLoadAuthority<'a> {
    explicit_cuda: Option<super::governor::ExplicitCudaSelection>,
    operator_vram_limit: nxrt_scheduler::ResourceLimit,
    provider: Option<&'a SharedDomains>,
    domain: &'a DeviceCompatibilityDomain,
    shared_cpu_derived_weights: Option<&'a nxrt_ep_cpu::CpuMemoryResources>,
    shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
}

/// An independently loaded Native executor. Each engine is constructed,
/// used, and dropped on its owner thread. Siblings may share placement
/// measurements and immutable programs. Each owns its own session and KV.
/// All allocations use the same server-supplied accounting authority.
pub struct NativeCpuEngineWorkerFactory {
    profile: NativeCpuWorkerProfile,
    allow_fixed_plugin: bool,
    prepared: Option<Arc<PreparedModel>>,
    startup_sources: Option<[u8; 32]>,
    path: std::path::PathBuf,
    config: EngineConfig,
    authorities: SharedDomains,
    shared_cpu_derived_weights: nxrt_ep_cpu::CpuMemoryResources,
    shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
}

#[derive(PartialEq, Eq)]
enum NativeCpuWorkerProfile {
    Decoder,
    PreparedPair([u8; 32]),
    FixedPlugin([u8; 32]),
    PortableWorkflow([u8; 32]),
}

/// Admitted workflow plan and immutable Host weights shared across explicit owners.
pub struct InvocationWorkerFactory {
    sources: crate::pipeline::InvocationSources,
    governor: Arc<EngineResources>,
    context_limit: Option<std::num::NonZeroUsize>,
}

impl InvocationWorkerFactory {
    /// Construct on the new owner thread before publishing the worker.
    pub fn build_worker(&self) -> anyhow::Result<Engine> {
        Engine::from_workflow(
            self.sources.build()?,
            Arc::clone(&self.governor),
            self.context_limit,
        )
        .map(|engine| *engine)
        .context("build independent workflow sessions from shared Native sources")
    }
}

impl Engine {
    /// Explicit owner counts only. Host placement may allocate private device resources.
    pub fn invocation_worker_factory(&self) -> anyhow::Result<InvocationWorkerFactory> {
        anyhow::ensure!(
            !self.holds_decode_core()
                && self._prepared_model.is_none()
                && self.native_adapters.is_none(),
            "shared invocation workers require a standalone interpreted workflow without adapters. Use the Native worker factory or --parallel 1"
        );
        Ok(InvocationWorkerFactory {
            sources: self.workflow.invocation_sources()?,
            governor: Arc::clone(&self.governor),
            context_limit: self.context_limit,
        })
    }
}

impl NativeCpuEngineWorkerFactory {
    pub fn build_worker(&self) -> anyhow::Result<Engine> {
        let engine = match &self.prepared {
            Some(prepared) => Engine::from_prepared_impl(
                Arc::clone(prepared),
                self.config.clone(),
                LoadOptions::default(),
                false,
                Some(Arc::clone(&self.authorities)),
                Some(&self.shared_cpu_derived_weights),
                self.shared_decoder_source.clone(),
            )
            .map(|engine| *engine),
            None => Engine::from_dir_with_resources(
                &self.path,
                self.config.clone(),
                Arc::clone(&self.authorities),
            ),
        }
        .context("load an independently owned Native worker from its shared prepared source")?;
        anyhow::ensure!(
            engine.native_worker_profile(self.allow_fixed_plugin)? == self.profile,
            "Native worker loaded a different execution profile, prepared source identity or portable workflow package identity; restore the original immutable model sources before starting parallel serving"
        );
        let actual = engine.startup_source_fingerprint()?;
        anyhow::ensure!(
            actual == self.startup_sources,
            "Native worker startup LoRA source identity changed after the primary owner loaded {:?}; restore the same immutable adapter files or reload the model before serving requests (expected {:?}, loaded {:?})",
            self.config.startup_lora,
            self.startup_sources,
            actual
        );
        Ok(engine)
    }
}

impl Engine {
    fn startup_source_fingerprint(&self) -> anyhow::Result<Option<[u8; 32]>> {
        if let Some(adapters) = &self.native_adapters {
            return adapters.startup_fingerprint();
        }
        Ok(None)
    }

    fn native_worker_profile(
        &self,
        _allow_fixed_plugin: bool,
    ) -> anyhow::Result<NativeCpuWorkerProfile> {
        if let Some((imported, workflow)) = self
            ._prepared_model
            .as_ref()
            .and_then(|prepared| prepared.import())
            .and_then(|imported| {
                imported
                    .paired_workflow
                    .as_ref()
                    .map(|workflow| (imported, workflow))
            })
        {
            anyhow::ensure!(
                self.decode_backend == EngineDecodeBackend::Native
                    && imported.device == crate::NativeDecodeDevice::Cpu
                    && (!workflow.uses_hosted_decoder() || self.holds_decode_core())
                    && self.workflow.native_component_run_count().is_some(),
                "parallel prepared GGUF owners require their sealed Native CPU component sessions; reload the same admitted paired source with CPU execution"
            );
            return Ok(NativeCpuWorkerProfile::PreparedPair(imported.identity));
        }
        if !self.holds_decode_core() {
            return self
                .workflow_file_identity()
                .map(NativeCpuWorkerProfile::PortableWorkflow)
                .context("parallel interpreted Native workers require a portable Native CPU workflow; enable exact workflow state files or use --parallel 1");
        }
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native && self.holds_decode_core(),
            "parallel Native workers require a contracted single-decoder Native engine; use --parallel 1 or a supported decoder package"
        );
        {
            let native = self.native_session.as_ref().context(
                "parallel Native workers require a loaded Native decoder; use --parallel 1",
            )?;
            if _allow_fixed_plugin
                && native.native_decode_batch() == 1
                && let Some(id) = native.fixed_prefix_identity
                && let Some(model) = self._prepared_model.as_ref().and_then(|m| m.import())
                && let crate::NativeDecodeDevice::Plugin {
                    require_full_graph: true,
                    dimension_overrides,
                    plugin_host_resources: Some(crate::NativePluginHostResources::MappedWeights),
                    ..
                } = &model.device
                && dimension_overrides.is_empty()
            {
                return Ok(NativeCpuWorkerProfile::FixedPlugin(id));
            }
            anyhow::ensure!(
                native.is_cpu_executor() && native.native_decode_batch() == 1,
                "parallel Native workers require a CPU single-sequence executor; device/plugin multi-worker execution is not admitted; use --parallel 1 or select Native CPU"
            );
            Ok(NativeCpuWorkerProfile::Decoder)
        }
    }

    pub fn native_cpu_worker_factory(
        &self,
        path: std::path::PathBuf,
        config: EngineConfig,
        authorities: Arc<crate::ResourceManager>,
    ) -> anyhow::Result<NativeCpuEngineWorkerFactory> {
        self.native_worker_factory(path, config, authorities, false)
    }

    /// Explicit worker counts may admit isolated strict mapped plugin sessions.
    /// The automatic CPU policy never multiplies plugin memory implicitly.
    pub fn native_worker_factory(
        &self,
        path: std::path::PathBuf,
        mut config: EngineConfig,
        authorities: Arc<crate::ResourceManager>,
        allow_fixed_plugin: bool,
    ) -> anyhow::Result<NativeCpuEngineWorkerFactory> {
        let profile = self.native_worker_profile(allow_fixed_plugin)?;
        anyhow::ensure!(
            matches!(config.kv_connector.backend, KvConnectorBackend::Null),
            "parallel Native workers do not admit shared external KV connectors; select the null connector or --parallel 1"
        );
        // Freeze resolved placement: a later worker cannot change backend/device
        // because an environment override changed during startup.
        config.decode_backend = EngineDecodeBackend::Native;
        config.native_device = Some(crate::NativeDecodeDevice::Cpu);
        {
            if matches!(profile, NativeCpuWorkerProfile::FixedPlugin(_)) {
                config.host_prefill = self
                    .native_session
                    .as_ref()
                    .context("missing fixed plugin decoder")?
                    .sibling_prefill_policy()?;
                config.native_device = Some(
                    self._prepared_model
                        .as_ref()
                        .and_then(|p| p.import())
                        .context("missing fixed plugin import")?
                        .device
                        .clone(),
                );
                config.fixed_pipeline = self
                    .native_session
                    .as_ref()
                    .and_then(|n| n.fixed_pipeline.as_ref())
                    .map(|p| p.sibling());
            }
            config.host_placement = self
                .native_session
                .as_ref()
                .and_then(|s| s.placement_run.as_ref())
                .map(|run| run.worker_policy());
        }
        // Share the already-loaded ordinary ONNX `(graph, Arc<WeightStore>)`
        // across sibling CPU workers when the store carries no domain-bound
        // external mapping grants, so inline-weight workers reuse immutable
        // initializer addresses and share derived `MatMulNBits` packs while
        // governed external-weight workers admit mappings under their own domain.
        let shared_decoder_source = if config.startup_lora.is_empty()
            && self
                ._prepared_model
                .as_ref()
                .is_some_and(|p| !p.is_imported() && p.hosted_workflow().is_none())
        {
            self.native_session
                .as_ref()
                .and_then(crate::native_decode::NativeDecodeSession::shareable_bound_model_source)
        } else {
            None
        };
        Ok(NativeCpuEngineWorkerFactory {
            profile,
            allow_fixed_plugin,
            prepared: self._prepared_model.clone(),
            startup_sources: self.startup_source_fingerprint()?,
            path,
            config,
            authorities,
            shared_cpu_derived_weights: self
                .governor
                .cpu_memory_resources(nxrt_ep_cpu::CpuCacheRetention::default())
                .clone_derived_weight_caches(),
            shared_decoder_source,
        })
    }
}

mod native_directory;
impl Engine {
    /// Whether the decode core can execute every graph step this package
    /// declares.
    ///
    /// This is a question about *executors*, not about package kinds. The
    /// decode core is the registered executor for
    /// `onnx-genai.autoregressive-decode`: one fused session that owns paged
    /// KV, the device sampling fast paths and a captured graph. It can stand in
    /// for a declared decode step only when that step is the package's whole
    /// workflow graph. A canonical MTP proposer is excluded from that count
    /// because the speculative driver, not the workflow interpreter, executes
    /// it.
    ///
    /// It does not re-derive that shape. `contracted_single_decoder` is layer 2
    /// of the one classification in `nxrt-metadata`: layer 1 (this
    /// workflow executes exactly one ONNX graph and that graph's declared roles
    /// make it a decoder) *plus* the contract naming the step. Asking the same
    /// helper the metadata, CLI and server layers ask is what makes "the loader
    /// routed a package the metadata layer does not call a single decoder"
    /// unrepresentable rather than merely unobserved.
    ///
    /// A package it cannot cover loses nothing: the same interpreter executes
    /// the same declared workflow, invoking each component from the artifact
    /// the package names. There is no second generation path either way — only
    /// a faster executor for one declared step, when that step is one this
    /// runtime registered an executor for.
    pub(super) fn decode_core_covers(
        workflow: &nxrt_metadata::WorkflowSpec,
        speculative: Option<&nxrt_metadata::SpeculativeContract>,
    ) -> bool {
        if nxrt_metadata::classify_workflow(workflow)
            .contracted_single_decoder()
            .is_some()
        {
            return true;
        }
        let Some(speculative) = speculative else {
            return false;
        };
        if !matches!(
            speculative.proposal_execution,
            nxrt_metadata::SpeculativeProposalExecution::RecurrentHead { .. }
        ) {
            return false;
        }

        let mut target_workflow = workflow.clone();
        if target_workflow
            .components
            .remove(&speculative.proposer)
            .is_none()
        {
            return false;
        }
        nxrt_metadata::classify_workflow(&target_workflow).contracted_single_decoder()
            == Some(speculative.target.as_str())
    }

    /// Whether the decode core covers the workflow the package declares.
    ///
    /// Nothing is synthesized: a package from before the workflow existed is
    /// refused rather than repaired, because inventing one at load would mean
    /// the package on disk says one thing and the runtime executes another.
    pub(crate) fn decode_core_covers_declared_workflow(
        model_dir: &Path,
        selection: &onnx_model_package::SelectionRequest,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<bool> {
        // File framing/recipe admission belongs to the shared preparation
        // front door, before ordinary package/workflow discovery.
        if model_dir.is_file() {
            return Ok(true);
        }
        let selected = ModelDirectory::package_metadata(model_dir, selection)
            .context("resolve selected package metadata before workflow admission")?;
        // Package workflow metadata is authoritative; loading never synthesizes
        // a workflow or imports a foreign configuration.
        if selected
            .as_ref()
            .is_some_and(|directory| directory.metadata_path.is_some())
            || nxrt_metadata::find_metadata_path(model_dir).is_some()
        {
            let mut capability_error = None;
            let directory =
                match nxrt_model_io::PipelineModelDirectory::load_with_metadata_preflight_and_selection(
                    model_dir, selection,
                    |metadata| {
                        crate::pipeline::WorkflowExecutionAdmission::from_metadata(
                            metadata,
                        )
                        .require_supported()
                        .map_err(|error| {
                            capability_error = Some(error.clone());
                            nxrt_model_io::ModelIoError::InvalidArgument(error.to_string())
                        })
                    },
                limits) {
                    Ok(directory) => directory,
                    Err(_) if capability_error.is_some() => {
                        return Err(capability_error.expect("guarded by is_some").into());
                    }
                    Err(error) => return Err(anyhow::anyhow!("{error}")),
                };
            let workflow = directory.spec.workflow;
            let decode_core_covers = Self::decode_core_covers(
                &workflow,
                directory
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.speculative.as_ref()),
            );
            return Ok(decode_core_covers);
        }
        anyhow::bail!(
            "model package '{}' has no native inference metadata; provide inference_metadata.yaml, .yml or .json declaring the actual pipeline.workflow before loading the Engine",
            model_dir.display()
        )
    }

    /// Adopt the package's declared workflow as the one this runtime executes.
    ///
    /// Nothing is synthesized and nothing is written back: this is the document
    /// the package ships, and it is what the interpreter walks. The runtime
    /// built here holds no ORT session for the decoder — the decode core beside
    /// it already owns that graph, its paged KV and its device fast paths, and
    /// supplies it as the executor registered for the decode contract.
    pub(crate) fn hosted_workflow_runtime(
        model_directory: &ModelDirectory,
        metadata: &InferenceMetadata,
        decode_backend: EngineDecodeBackend,
        memory_strategy_plan: &MemoryStrategyPlan,
        governor: &EngineResources,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<Box<crate::pipeline::WorkflowRuntime>> {
        let workflow = metadata
            .pipeline
            .as_ref()
            .map(|pipeline| pipeline.workflow.clone())
            .context(
                "this package declares no pipeline.workflow, so there is no workflow to execute",
            )?;
        crate::pipeline::validate_generation_workflow(&workflow)?;
        let spec = nxrt_metadata::PipelineSpec {
            additional_workflows: metadata
                .pipeline
                .as_ref()
                .expect("declared pipeline")
                .additional_workflows
                .clone(),
            workflow: workflow.clone(),
        };
        let directory = nxrt_model_io::PipelineModelDirectory {
            root: model_directory.root.clone(),
            metadata_path: model_directory.metadata_path.clone(),
            spec,
            adapters: None,
            metadata: Some(metadata.clone()),
            preprocessing: None,
            model_paths: std::collections::BTreeMap::from([(
                nxrt_metadata::decoder_workflow::DECODER_COMPONENT.to_string(),
                model_directory.model_path.clone(),
            )]),
            tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                shared: Some(model_directory.tokenizer_asset.clone()),
                per_component: std::collections::BTreeMap::new(),
            },
        };
        // The decode core owns the package's tokenizer; handing this runtime a
        // second copy would decode the same ids through a different object.
        let session_options = session_options_with_load_limits(*limits);
        let models = crate::pipeline::WorkflowModels::hosted(directory, session_options, None);
        Ok(Box::new(crate::pipeline::WorkflowRuntime::hosted(
            model_directory.root.clone(),
            workflow,
            decode_backend,
            memory_strategy_plan.clone(),
            models,
            metadata.speculative.clone(),
            crate::ProcessorAllocationScope::external_host(
                std::sync::Arc::new(governor.memory().clone()),
                &governor.allocation_registry(),
            )?,
        )?))
    }

    /// Load a package from a directory.
    ///
    /// One entry point, one representation. Every package declares
    /// `pipeline.workflow` and every package executes it through the
    /// interpreter; what this decides is only whether the decode core is the
    /// executor for the package's declared decode step, which is a question
    /// about the contract that step names.
    pub fn from_dir(model_dir: &Path, config: EngineConfig) -> anyhow::Result<Self> {
        Self::from_directory_entry(model_dir, config, LoadOptions::default(), false, None)
    }
    pub fn from_dir_with_resources(
        model_dir: &Path,
        config: EngineConfig,
        provider: Arc<crate::ResourceManager>,
    ) -> anyhow::Result<Self> {
        Self::from_directory_entry(
            model_dir,
            config,
            LoadOptions::default(),
            false,
            Some(provider),
        )
    }
    #[cfg(test)]
    pub(crate) fn from_dir_with_session_options(
        model_dir: &Path,
        config: EngineConfig,
        session_options: LoadOptions,
    ) -> anyhow::Result<Self> {
        Self::from_directory_entry(model_dir, config, session_options, true, None)
    }
    /// Decide whole-core, component-hosted and interpreted routes once for every
    /// directory front door. Composite remains Composite throughout.
    fn from_directory_entry(
        model_dir: &Path,
        config: EngineConfig,
        session_options: LoadOptions,
        programmatic: bool,
        provider: Option<SharedDomains>,
    ) -> anyhow::Result<Self> {
        let provider = crate::resources::resolve(&config, provider)?;
        anyhow::ensure!(
            !model_dir.is_dir() || !config.gguf_import.has_source_configs(),
            "model directory {} has no GGUF source configuration consumer; remove --hf-config/--gguf-source-config or select an original GGUF instead of an authored package",
            model_dir.display()
        );
        let config = admit_startup_lora_backend(admit_native_only_device_backend(config)?)?;
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        if model_dir.is_dir()
            && let Some(product) = crate::pipeline::PreparedFileWorkflow::resolve(
                model_dir,
                &config,
                &session_options,
                &selection,
            )?
        {
            let prepared = PreparedModel::from_file_workflow(
                model_dir,
                product,
                provider.as_ref(),
                crate::ModelLoadControl::uncancelled(),
            )?;
            return Self::from_prepared_impl(
                prepared,
                config,
                session_options,
                programmatic,
                provider,
                None,
                None,
            )
            .map(|engine| *engine);
        }
        if !Self::decode_core_covers_declared_workflow(
            model_dir,
            &selection,
            &config.onnx_load_limits,
        )? {
            return Self::from_interpreted_dir(model_dir, config, session_options, provider)
                .map(|engine| *engine);
        }
        Self::from_dir_impl(model_dir, config, session_options, programmatic, provider)
    }

    /// Load a package whose every declared component the interpreter invokes
    /// from its own artifact.
    #[inline(never)]
    fn from_interpreted_dir(
        model_dir: &Path,
        config: EngineConfig,
        session_options: LoadOptions,
        provider: Option<Arc<crate::ResourceManager>>,
    ) -> anyhow::Result<Box<Self>> {
        anyhow::ensure!(
            !config
                .native_device
                .as_ref()
                .is_some_and(crate::native_decode::NativeDecodeSession::requests_retained_amd),
            "trusted AMD aggregate replay requires an authored single-sequence Dense decoder with named buffered text; choose a different plugin profile for interpreted workflows"
        );
        anyhow::ensure!(
            config.native_shared_kv_axes.is_none(),
            "shared KV package load requires a workflow with a hosted native decoder step"
        );
        anyhow::ensure!(
            config.host_prefill.is_none() && config.fixed_pipeline.is_none(),
            "Host prefill and fixed pipelines require a Native decoder. Use per-component Host placement for interpreted workflows"
        );
        let mut session_options = session_options;
        session_options.onnx_load_limits = config.onnx_load_limits;
        admit_stateful_ngram_backend(&config.speculative_mode, false)?;
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || config.decode_backend == EngineDecodeBackend::Native,
            "native_state_files=Required needs complete Native CPU workflow participants; select backend=native rather than the ORT testing reference"
        );

        #[cfg(feature = "workflow-test-support")]
        let workflow_selection_test_gate = config.__test_hooks.workflow_selection_test_gate.clone();
        let context_limit = config.context_limit;
        let (runtime, governor) = match provider {
            Some(provider) => {
                crate::pipeline::WorkflowRuntime::from_dir_with_session_options_and_resources(
                    model_dir,
                    config,
                    session_options,
                    provider,
                )?
            }
            None => crate::pipeline::WorkflowRuntime::from_dir_with_session_options(
                model_dir,
                config,
                session_options,
            )?,
        };
        let engine = Self::from_workflow(runtime, governor, context_limit)?;
        #[cfg(feature = "workflow-test-support")]
        let engine = {
            let mut engine = engine;
            engine.workflow_selection_test_gate = workflow_selection_test_gate;
            engine
        };
        Ok(engine)
    }

    /// Prepare once against the final Host/process authority. Returned opaque
    /// capabilities can be shared by Server owner threads and worker factories.
    pub fn prepare_model_source(
        source: &Path,
        config: &EngineConfig,
        provider: Option<SharedDomains>,
        control: crate::ModelLoadControl,
    ) -> anyhow::Result<Arc<PreparedModel>> {
        let provider = crate::resources::resolve(config, provider)?;
        let session_options = session_options_with_load_limits(config.onnx_load_limits);
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        PreparedModel::resolve(
            source,
            config,
            &session_options,
            &selection,
            provider.as_ref(),
            control,
        )
    }

    /// Prepare an explicit complete GGUF role. No alternate model path is accepted.
    pub fn prepare_gguf_source(
        source: &nxrt_model_io::gguf_source::GgufSourceSelection,
        config: &EngineConfig,
        provider: Option<SharedDomains>,
        control: crate::ModelLoadControl,
    ) -> anyhow::Result<Arc<PreparedModel>> {
        let provider = crate::resources::resolve(config, provider)?;
        let options = session_options_with_load_limits(config.onnx_load_limits);
        PreparedModel::resolve_gguf(source, config, &options, provider.as_ref(), control)
    }

    pub fn from_prepared(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
    ) -> anyhow::Result<Self> {
        Self::from_prepared_impl(
            prepared,
            config,
            LoadOptions::default(),
            false,
            None,
            None,
            None,
        )
        .map(|engine| *engine)
    }

    pub fn from_prepared_with_resources(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
        provider: SharedDomains,
    ) -> anyhow::Result<Self> {
        Self::from_prepared_impl(
            prepared,
            config,
            LoadOptions::default(),
            false,
            Some(provider),
            None,
            None,
        )
        .map(|engine| *engine)
    }

    fn from_dir_impl(
        model_dir: &Path,
        config: EngineConfig,
        session_options: LoadOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedDomains>,
    ) -> anyhow::Result<Self> {
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        let prepared = PreparedModel::resolve(
            model_dir,
            &config,
            &session_options,
            &selection,
            authority_provider.as_ref(),
            crate::ModelLoadControl::uncancelled(),
        )?;
        Self::from_prepared_impl(
            prepared,
            config,
            session_options,
            session_options_are_programmatic,
            authority_provider,
            None,
            None,
        )
        .map(|engine| *engine)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn from_prepared_impl(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
        session_options: LoadOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedDomains>,
        shared_cpu_derived_weights: Option<&nxrt_ep_cpu::CpuMemoryResources>,
        shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
    ) -> anyhow::Result<Box<Self>> {
        let config = admit_native_only_device_backend(config)?;
        let authority_provider = crate::resources::resolve(&config, authority_provider)?;
        prepared.validate_authority(&config, authority_provider.as_ref())?;
        let prepared = prepared.for_execution(&config.gguf_import)?;
        let (config, shared_kv) = {
            let mut config = config;
            if let Some(imported) = prepared.import() {
                config.native_device = Some(imported.device.clone());
            }
            let shared_kv = if let Some(axes) = config.native_shared_kv_axes.take() {
                anyhow::ensure!(
                    !axes.is_empty()
                        && !prepared.is_imported()
                        && config.decode_backend == EngineDecodeBackend::Native,
                    "shared KV package load requires nonempty varying axes and a file-backed Native decoder"
                );
                anyhow::ensure!(
                    config.native_decode_batch.unwrap_or(1) == 1,
                    "shared KV package load currently requires native_decode_batch=1"
                );
                config.native_decode_batch = Some(1);
                anyhow::ensure!(
                    !matches!(
                        config.native_device,
                        Some(crate::NativeDecodeDevice::Cuda { .. })
                    ),
                    "explicit Native CUDA plugin does not support shared KV package profiles; remove native_shared_kv_axes or select another device"
                );
                let device =
                    resolve_native_decode_device(config.native_device.clone(), &session_options)?;
                device.require_retained_state_support()?;
                let mut initial_device = device.clone();
                let crate::NativeDecodeDevice::Plugin {
                    require_full_graph: true,
                    dimension_overrides,
                    ..
                } = &mut initial_device
                else {
                    anyhow::bail!(
                        "shared KV package load requires a native plugin with require_full_graph=true"
                    );
                };
                // The initial executor validates one empty-prefix profile. All
                // generation requests obtain their own exact runtime profiles.
                dimension_overrides.retain(|(port, axis, _)| {
                    !axes
                        .iter()
                        .any(|(varying, index, _)| port == varying && axis == index)
                });
                dimension_overrides
                    .extend(axes.iter().map(|(port, axis, extent)| {
                        (port.clone(), *axis, extent.resolve(1, 0, 1))
                    }));
                config.native_device = Some(initial_device);
                config.decode_backend = EngineDecodeBackend::Native;
                Some((device, axes, config.native_shared_kv_profile_cache))
            } else {
                None
            };
            (config, shared_kv)
        };
        prepared.checkpoint(crate::ModelLoadPhase::LoadSession)?;
        if let Some((imported, product)) = prepared.import().and_then(|imported| {
            imported
                .paired_workflow
                .as_ref()
                .filter(|product| !product.uses_hosted_decoder())
                .map(|product| (imported, product))
        }) {
            let (workflow, governor) = crate::pipeline::WorkflowRuntime::interpreted_prepared(
                product,
                &config,
                imported.device.clone(),
                authority_provider.as_ref(),
                imported.planning.clone(),
            )?;
            let mut engine = Self::from_workflow(workflow, governor, config.context_limit)?;
            #[cfg(feature = "workflow-test-support")]
            {
                engine.workflow_selection_test_gate =
                    config.__test_hooks.workflow_selection_test_gate;
            }
            engine._prepared_model = Some(Arc::clone(&prepared));
            prepared.checkpoint(crate::ModelLoadPhase::PublishModel)?;
            return Ok(engine);
        }
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        if let Some(product) = prepared.hosted_workflow() {
            product.hosted_decoder()?;
            anyhow::ensure!(
                prepared
                    .inference_metadata()
                    .and_then(|metadata| metadata.decoder_io())
                    .is_some(),
                "prepared hosted decoder has no resolved role-derived ABI; declare its sequence/logits/state ports before loading the Native executor"
            );
        }
        let component_hosted = prepared.hosted_workflow().is_some();
        let interpreted = if prepared.is_imported() || component_hosted {
            false
        } else {
            !Self::decode_core_covers_declared_workflow(
                prepared.original_source(),
                &selection,
                &config.onnx_load_limits,
            )?
        };
        anyhow::ensure!(
            !interpreted || shared_kv.is_none(),
            "shared KV package load requires a workflow with a hosted native decoder step"
        );
        // Keep the Engine boxed across internal construction frames so debug
        // and coverage builds do not retain multiple unboxed Engine return
        // slots on the stack during Native session construction.
        let result = if interpreted {
            Self::from_interpreted_dir(
                prepared.original_source(),
                config,
                session_options,
                authority_provider,
            )
        } else {
            Self::from_prepared_inner(
                Arc::clone(&prepared),
                config,
                session_options,
                session_options_are_programmatic,
                authority_provider,
                shared_cpu_derived_weights,
                shared_decoder_source,
            )
        };
        match result {
            Ok(mut engine) => {
                engine._prepared_model = Some(Arc::clone(&prepared));
                if let Some((device, axes, cache)) = shared_kv {
                    let abi = engine.metadata.decoder_io().cloned().context(
                        "shared KV package load needs the workflow's declared decoder ports and KV state roles",
                    )?;
                    engine
                        .configure_plugin_shared_kv(device, abi, axes, cache)
                        .context("configure shared KV for the loaded native decoder")?;
                }
                if let Err(cause) = prepared.checkpoint(crate::ModelLoadPhase::PublishModel) {
                    // Session consumers must retire before the final source /
                    // cache owner can report a failed cleanup or release Disk.
                    drop(engine);
                    return Err(cause);
                }
                Ok(engine)
            }
            Err(cause) => Err(cause),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn from_prepared_inner(
        prepared: Arc<PreparedModel>,
        mut config: EngineConfig,
        mut session_options: LoadOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedDomains>,
        shared_cpu_derived_weights: Option<&nxrt_ep_cpu::CpuMemoryResources>,
        shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
    ) -> anyhow::Result<Box<Self>> {
        session_options.onnx_load_limits = config.onnx_load_limits;
        let model_directory = prepared.model_directory().clone();
        let operator_vram_limit = config.limits.vram_limit;
        let metadata_hints = prepared.metadata_hints(&config.onnx_load_limits)?;
        report_metadata_hint_warnings(&metadata_hints);
        if metadata_hints.has_errors() {
            anyhow::bail!(
                "ONNX model metadata contains conflicting forced placement hints; remove one of the contradictory onnx_runtime.device declarations"
            );
        }
        apply_model_memory_hints(&mut config, &metadata_hints)?;
        // A shared production authority is process policy. Model metadata may
        // advise placement inside that policy, but must never establish or
        // lower the device ceiling (especially when the operator selected
        // Auto). Standalone engines keep the historical metadata behavior.
        if authority_provider.is_some() || prepared.retained_amd_gguf_budget().is_some() {
            config.limits.vram_limit = operator_vram_limit;
        }
        apply_model_placement_hints(
            &mut session_options,
            &metadata_hints,
            session_options_are_programmatic,
        )?;
        let metadata = {
            if let Some(metadata) = prepared.inference_metadata() {
                metadata.clone()
            } else {
                load_inference_metadata(&model_directory)?
            }
        };
        let decode_backend = {
            let _span = nxrt_tracer::prof_span!("engine.resolve_decode_backend");
            if prepared.is_imported() {
                EngineDecodeBackend::Native
            } else {
                admit_keyed_weight_backend(
                    config.decode_backend,
                    !metadata.graph_weights.is_empty(),
                )?
            }
        };
        anyhow::ensure!(
            config.startup_lora.is_empty() || decode_backend == EngineDecodeBackend::Native,
            "--lora/--lora-scaled startup registration requires the Native CPU low-rank target capability; explicitly select backend=native and device=cpu rather than silently using ORT"
        );
        admit_stateful_ngram_backend(
            &config.speculative_mode,
            decode_backend == EngineDecodeBackend::Native,
        )?;
        if config.host_placement.is_some()
            || config.host_prefill.is_some()
            || config.fixed_pipeline.is_some()
        {
            anyhow::ensure!(
                decode_backend == EngineDecodeBackend::Native
                    && config.native_state_files == crate::NativeStateFilePolicy::Disabled,
                "Host placement requires the Native backend with state files disabled to isolate mixed-precision KV"
            );
        }
        let requests_gguf_sidecar_pool = matches!(
            config.speculative_mode,
            SpeculativeMode::GgufMtp { .. }
                | SpeculativeMode::DFlash2 { .. }
                | SpeculativeMode::Dmtp { .. }
                | SpeculativeMode::GgufEagle3 { .. }
        ) || config.speculative_pool.mtp_sidecar.is_some()
            || config.speculative_pool.dflash_sidecar.is_some()
            || config.speculative_pool.eagle3_sidecar.is_some();
        anyhow::ensure!(
            !requests_gguf_sidecar_pool || decode_backend == EngineDecodeBackend::Native,
            "GGUF speculative sidecars (mtp/dflash2/dmtp/eagle3) require the Native backend; select backend=native rather than ORT"
        );
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || decode_backend == EngineDecodeBackend::Native,
            "native_state_files=Required requires backend=native; disable state files for the ORT reference/testing backend"
        );
        anyhow::ensure!(
            decode_backend == EngineDecodeBackend::Native,
            "ORT decoder execution is available through nxrt-ort reference sessions only"
        );
        let explicit_cuda = if let Some(imported) = prepared.import() {
            imported.explicit_cuda.clone()
        } else {
            super::governor::explicit_cuda_selection(&config)?
        };
        let native_device =
            resolve_native_decode_device(config.native_device.clone(), &session_options)?;
        // An imported GGUF retains original keyed mappings under its
        // admitted Host authority for unscoped plugins, while devices
        // with dedicated Device-tier VRAM authority retain that domain
        // (`planning.local` still governs Host-side mapped bytes).
        let domain = if prepared.is_imported() {
            imported_native_device_domain(&native_device)
        } else {
            native_device_domain(&native_device)
        };
        validate_shared_authority_limit(
            authority_provider.as_ref(),
            &domain,
            config.limits.vram_limit,
        )?;
        let startup_lora = !config.startup_lora.is_empty();
        let result = Self::from_native_model_directory(
            model_directory,
            config,
            metadata_hints,
            metadata,
            native_device,
            NativeLoadAuthority {
                explicit_cuda,
                operator_vram_limit,
                provider: authority_provider.as_ref(),
                domain: &domain,
                shared_cpu_derived_weights,
                shared_decoder_source,
            },
            &prepared,
        );
        if startup_lora {
            result.context("load explicit startup LoRA files on the proved Native CPU decoder; repair the named source/target or memory policy before retrying")
        } else if prepared.is_imported() {
            result.context("load the admitted direct GGUF product on its selected Native placement; repair the named graph contract, source tensor or Native resource limit rather than selecting ORT, which does not execute this product")
        } else {
            augment_backend_error(result, EngineDecodeBackend::Native)
        }
    }
}

mod metadata;
pub(super) use metadata::*;

mod budgets;
pub(crate) use budgets::*;

mod offload;
pub(crate) use offload::*;

mod mtp;
use mtp::*;

#[cfg(test)]
mod metadata_admission_tests;

#[cfg(test)]
mod decode_core_coverage_tests;

#[cfg(test)]
mod pool_sizing_tests;

#[cfg(test)]
#[test]
fn scoped_plugin_source_domain_is_host_and_unscoped_domain_is_accelerator() {
    let mut device = crate::NativeDecodeDevice::Plugin {
        library: "not-loaded.dylib".into(),
        registration_name: None,
        session_options: Default::default(),
        provider_name: "SelectedPlugin".into(),
        require_full_graph: false,
        dimension_overrides: vec![],
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: nxrt_ep_api::CapacityRange::exact(1024),
                session_workspace: nxrt_ep_api::CapacityRange::exact(1024),
                step_workspace: nxrt_ep_api::CapacityRange::exact(1024),
            },
        )),
    };
    assert_eq!(
        native_device_domain(&device),
        DeviceCompatibilityDomain::Host
    );
    let crate::NativeDecodeDevice::Plugin {
        plugin_host_resources,
        ..
    } = &mut device
    else {
        unreachable!()
    };
    *plugin_host_resources = None;
    assert_eq!(
        native_device_domain(&device),
        DeviceCompatibilityDomain::Accelerator {
            backend: "selectedplugin".into(),
            index: 0,
        }
    );
}
