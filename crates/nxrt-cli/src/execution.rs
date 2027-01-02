//! Shared execution and cancellation for non-interactive CLI commands.
use super::profile;
use anyhow::Context as _;
use nxrt_engine::multimodal::{self, MultimodalInput, MultimodalSpecs};
use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, GenerateResult,
    GenerateTokenCallback,
};
use nxrt_engine::{EngineDecodeBackend, PipelineGenerateRequest, is_missing_required_input};
use nxrt_metadata::GenerationDefaults;
use nxrt_model_io::{ChatTemplate, Tokenizer};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const EXIT_INTERRUPTED: i32 = 130;
pub(super) static GENERATING: AtomicBool = AtomicBool::new(false);
pub(super) static INTERRUPT_REQUESTED: AtomicBool = AtomicBool::new(false);
static CTRLC_HANDLER: Once = Once::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputMode {
    Plain,
    Tty,
}

pub(super) fn input_mode(stdin_is_terminal: bool, stdout_is_terminal: bool) -> InputMode {
    if stdin_is_terminal && stdout_is_terminal {
        InputMode::Tty
    } else {
        InputMode::Plain
    }
}

pub(super) fn initial_show_stats(mode: InputMode, no_stats: bool) -> bool {
    matches!(mode, InputMode::Tty) && !no_stats
}

#[derive(Debug)]
pub(super) struct Interrupted;

impl fmt::Display for Interrupted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("generation interrupted")
    }
}

impl std::error::Error for Interrupted {}

/// Returns true when `error` was produced by a Ctrl-C interrupt (i.e. carries an
/// [`Interrupted`] marker), as opposed to a real generation failure.
pub(super) fn is_interrupt_error(error: &anyhow::Error) -> bool {
    error.downcast_ref::<Interrupted>().is_some()
}

pub(super) fn install_ctrlc_handler() {
    CTRLC_HANDLER.call_once(|| {
        if let Err(error) = ctrlc::set_handler(|| {
            if GENERATING.load(Ordering::SeqCst)
                && !INTERRUPT_REQUESTED.swap(true, Ordering::SeqCst)
            {
                return;
            }
            let _ = crate::flush_deferred_tracing();
            std::process::exit(EXIT_INTERRUPTED);
        }) {
            eprintln!("warning: could not install Ctrl-C handler: {error}");
        }
    });
}

/// One turn's input: the rendered prompt plus any attachments staged for it.
#[derive(Debug, Default)]
pub(super) struct TurnInput {
    pub(super) prompt: String,
    /// The typed user text before template rendering.
    pub(super) user_text: String,
    pub(super) images: Vec<PathBuf>,
    pub(super) audio: Vec<PathBuf>,
    pub(super) videos: Vec<PathBuf>,
    pub(super) options: GenerateOptions,
    pub(super) prompt_tokens: Option<usize>,
    pub(super) context_limit: Option<usize>,
}

/// Prepared(None) intentionally has no template; never reopen its pathname as
/// a package or replace that declared absence with another source's template.
pub(super) enum PromptTemplateSource {
    Package,
    Prepared(Option<ChatTemplate>),
}

enum SamplingPolicy {
    /// Imported model preferences can be replaced by CLI flags.
    Defaults(Option<GenerationDefaults>),
    /// The workflow declares which request fields can be overridden.
    Contract,
}

/// The loaded model, and the contracts needed to feed it.
///
/// One backend, because there is one runtime. What varies between packages is
/// what they *declare*: a package whose metadata declares image or audio input
/// carries [`Self::multimodal`], and a turn with an attachment is bound
/// against those contracts. Nothing here asks which executor runs the model.
pub(super) struct Backend {
    engine: Engine,
    audio_decode_limits: nxrt_preprocess::audio::AudioDecodeLimits,
    tokenizer: Option<Tokenizer>,
    multimodal: Option<MultimodalSpecs>,
    sampling: SamplingPolicy,
    prompt_template_source: PromptTemplateSource,
    /// A GGUF decoder paired with a per-input image/video projector, and the
    /// media kinds that projector declares.
    projected_media: Option<(
        std::sync::Arc<nxrt_engine::PreparedModel>,
        nxrt_engine::multimodal::projected_media::MediaInputCapabilities,
    )>,
}

impl Backend {
    /// Load `model_dir`, preferring its declared pipeline when it has one.
    pub(super) fn load(
        model_dir: &Path,
        workflow: Option<&str>,
        config: EngineConfig,
    ) -> anyhow::Result<Self> {
        let audio_decode_limits = config.audio_decode_limits;
        if let Some(package) =
            nxrt_engine::managed::PreparedWorkflowPackage::discover(model_dir, workflow, &config)?
        {
            let capacity = package.generation_capacity()?;
            let assets = package.assets();
            anyhow::ensure!(
                assets.shared_tokenizer.is_some(),
                "text generation requires package.tokenizer.artifacts, include the tokenizer in the package"
            );
            let template = assets.prompt_template.clone();
            return Ok(Self {
                engine: package.into_engine(capacity, None)?,
                audio_decode_limits,
                tokenizer: None,
                multimodal: None,
                sampling: SamplingPolicy::Contract,
                prompt_template_source: PromptTemplateSource::Prepared(template),
                projected_media: None,
            });
        }
        if model_dir.is_file() {
            let prepared = Engine::prepare_model_source(
                model_dir,
                &config,
                None,
                nxrt_engine::ModelLoadControl::uncancelled(),
            )?;
            let template = prepared.chat_template().cloned();
            let projected_media = prepared
                .projected_media_capabilities()
                .map(|capabilities| (std::sync::Arc::clone(&prepared), capabilities));
            let engine = Engine::from_prepared(prepared, config)?;
            return Ok(Self {
                engine,
                audio_decode_limits,
                tokenizer: None,
                multimodal: None,
                sampling: SamplingPolicy::Defaults(None),
                prompt_template_source: PromptTemplateSource::Prepared(template),
                projected_media,
            });
        }
        match multimodal::load(model_dir, &config.onnx_load_limits)? {
            Some(setup) => {
                let tokenizer = setup.tokenizer_asset.load().map_err(|error| {
                    anyhow::anyhow!(
                        "What: the pipeline's prompt tokenizer could not be loaded from {}. \
                         Why: {error}. \
                         How: verify the package ships a valid tokenizer.json.",
                        setup.tokenizer_asset.path.display()
                    )
                })?;
                let engine = Engine::from_dir(model_dir, config)?;
                Ok(Self {
                    engine,
                    audio_decode_limits,
                    tokenizer: Some(tokenizer),
                    multimodal: Some(setup.multimodal),
                    sampling: SamplingPolicy::Defaults(setup.generation_defaults),
                    prompt_template_source: PromptTemplateSource::Package,
                    projected_media: None,
                })
            }
            None => Ok(Self {
                engine: Engine::from_dir(model_dir, config)?,
                audio_decode_limits,
                tokenizer: None,
                multimodal: None,
                sampling: SamplingPolicy::Defaults(None),
                prompt_template_source: PromptTemplateSource::Package,
                projected_media: None,
            }),
        }
    }

    pub(super) fn supports_decoder_dispatch(&self) -> bool {
        self.engine.has_native_decode_session()
            && self.projected_media.is_none()
            && self.multimodal.is_none()
    }

    pub(super) fn prompt_template_source(&self) -> &PromptTemplateSource {
        &self.prompt_template_source
    }

    /// Declared non-text input contracts, when the package declares any.
    pub(super) fn multimodal(&self) -> Option<&MultimodalSpecs> {
        self.multimodal.as_ref()
    }

    /// Run one turn, streaming tokens through `callback`.
    /// Clear the pipeline reuse counters so a profile covers only the next turn.
    pub(super) fn reset_reuse_stats(&self) {}

    /// What a multimodal pipeline avoided recomputing, or `None` for a single
    /// decoder graph, which has no encoder or attachments to reuse.
    pub(super) fn multimodal_reuse(&self) -> Option<profile::MultimodalReuse> {
        None
    }

    /// What the KV page pool holds right now, when the backend pages its KV.
    pub(super) fn page_stats(&self) -> Option<nxrt_kv::PageStats> {
        self.engine.pages_kv().then(|| self.engine.page_stats())
    }

    /// Concrete decoder backend selected for the loaded model.
    pub(super) fn decode_backend(&self) -> EngineDecodeBackend {
        self.engine.decode_backend()
    }

    /// Execution-provider placement reported by the loaded model, not by the
    /// requested settings.
    pub(super) fn execution_provider_status(&self) -> String {
        self.engine.execution_provider_status()
    }

    /// KV-cache accounting from the engine's resource governor.
    ///
    /// Only a single-model engine runs a governor; a pipeline reports nothing
    /// rather than a zero that would read as "no KV cache".
    pub(super) fn kv_usage(&self) -> Option<profile::MemoryUsage> {
        {
            let engine = &self.engine;
            if !engine.pages_kv() {
                return Some(profile::MemoryUsage {
                    memory_strategy_plan: Some(engine.memory_strategy_plan().clone()),
                    ..profile::MemoryUsage::default()
                });
            }
            {
                let snapshot = engine.resource_snapshot();
                let budget = snapshot.derived_budget;
                let breakdown = snapshot.breakdown;
                let weight_placement =
                    engine
                        .weight_placement_report()
                        .map(|report| profile::WeightPlacementMemory {
                            coordinated_weight_budget_bytes: report.coordinated_weight_budget_bytes,
                            effective_budget_bytes: report.effective_budget_bytes,
                            device_bytes: report.device_bytes,
                            host_bytes: report.host_bytes,
                            explanation: report.explanation.clone(),
                        });
                Some(profile::MemoryUsage {
                    kv_budget_bytes: Some(budget.kv_bytes),
                    kv_max_tokens: Some(budget.max_total_tokens),
                    host_ram_used_bytes: Some(snapshot.host_ram.used),
                    device_used_bytes: Some(snapshot.vram.used),
                    device_limit_bytes: snapshot.resolved_limits.vram_bytes,
                    device_oversubscribed_bytes: Some(engine.device_oversubscribed_bytes()),
                    peak_resident_bytes: None,
                    composition: Some(profile::DeviceComposition {
                        model_weights_bytes: breakdown.model_weights_bytes,
                        activations_bytes: breakdown.activations_bytes,
                        runtime_overhead_bytes: breakdown.ort_overhead_bytes,
                        kv_bytes: budget.kv_bytes,
                        kv_pages: budget.total_pages,
                        kv_page_bytes: budget.kv_bytes.checked_div(budget.total_pages).unwrap_or(0),
                    }),
                    activation_plan: engine.activation_memory_plan_stats().map(|stats| {
                        profile::ActivationPlanMemory {
                            complete: stats.complete,
                            peak_bytes: stats.peak_bytes,
                            naive_bytes: stats.naive_bytes,
                            savings_ratio: stats.savings_ratio,
                            unknown_sizes: stats.unknown_sizes,
                        }
                    }),
                    weight_placement,
                    memory_strategy_plan: Some(engine.memory_strategy_plan().clone()),
                    vmm_arena: engine.vmm_arena_stats().map(|stats| profile::VmmArena {
                        commits: stats.commits,
                        releases: stats.releases,
                        committed_bytes: stats.committed_bytes,
                        reserved_bytes: stats.reserved_bytes,
                        peak_committed_bytes: stats.peak_committed_bytes,
                        allocations: stats.allocations,
                        ref_underflows: stats.ref_underflows,
                        byte_underflows: stats.byte_underflows,
                        unaccounted_committed_bytes: stats.unaccounted_committed_bytes,
                    }),
                })
            }
        }
    }

    /// Number of tokens the prompt occupies, when the backend can tell.
    pub(super) fn prompt_tokens(&self, prompt: &str) -> Option<usize> {
        match self.tokenizer.as_ref() {
            Some(tokenizer) => tokenizer.encode(prompt).ok().map(|ids| ids.len()),
            None => self.engine.tokenize(prompt).ok().map(|ids| ids.len()),
        }
    }

    /// Token id for an exact one-token marker string, when the loaded tokenizer
    /// represents it as one token.
    pub(super) fn single_token_id(&self, token: &str) -> Option<u32> {
        let ids = match self.tokenizer.as_ref() {
            Some(tokenizer) => tokenizer
                .token_id(token)
                .map(|id| vec![id])
                .or_else(|| tokenizer.encode(token).ok())?,
            None => self.engine.tokenize(token).ok()?,
        };
        match ids.as_slice() {
            [id] => Some(*id),
            _ => None,
        }
    }

    pub(super) fn bind_reasoning_marker_tokens(
        &self,
        reasoning: &mut Option<super::output::ReasoningConfig>,
    ) {
        if let Some(config) = reasoning {
            let start_id = self.single_token_id(&config.markers.start);
            let end_id = self.single_token_id(&config.markers.end);
            config.set_marker_token_ids(start_id, end_id);
        }
    }

    pub(super) fn effective_max_context(&self, options: &GenerateOptions) -> Option<usize> {
        self.engine.effective_max_context(options)
    }

    pub(super) fn resolve_sampling(
        &self,
        options: &mut GenerateOptions,
        flags: &super::SamplingArgs,
    ) -> anyhow::Result<()> {
        let contract = self.engine.metadata().generation.as_ref();
        let defaults = match (&self.sampling, contract) {
            (SamplingPolicy::Contract, Some(contract)) => {
                return flags.resolve_contract(options, contract);
            }
            (SamplingPolicy::Defaults(defaults), _) => {
                defaults.as_ref().or_else(|| contract?.defaults.as_ref())
            }
            (SamplingPolicy::Contract, None) => None,
        };
        options.resolve_sampling_defaults(defaults, &flags.sampling_overrides());
        Ok(())
    }

    pub(super) fn generate(
        &mut self,
        turn: TurnInput,
        dispatch: Option<nxrt_engine::pipeline::program::DecoderDispatch>,
        callback: &mut GenerateTokenCallback<'_>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            turn.videos.is_empty()
                || self
                    .projected_media
                    .as_ref()
                    .is_some_and(|(_, capabilities)| capabilities.video),
            "What: --video was given, but the loaded model's mmproj does not declare video projection. \
             How: load a GGUF decoder with a video-capable --mmproj and --video-codec-dir, or remove --video."
        );
        if let Some((model, _)) = self.projected_media.clone() {
            return self.generate_projected_media(&model, turn, callback);
        }
        multimodal::admit_attachments(
            self.multimodal(),
            "the loaded model",
            turn.images.len(),
            turn.audio.len(),
        )?;
        let (Some(tokenizer), Some(multimodal)) =
            (self.tokenizer.as_ref(), self.multimodal.as_ref())
        else {
            let request = GenerateRequest {
                prompt: GeneratePrompt::Text(turn.prompt),
                options: turn.options,
            };
            // Streaming commits each visible prefix. Ordinary requests keep
            // the whole-response transaction, including buffered callbacks.
            if let Some(dispatch) = dispatch
                && self.engine.has_native_decode_session()
            {
                return self
                    .engine
                    .generate_committed_blocks(request, dispatch, &mut |batch| {
                        batch.into_iter().try_for_each(&mut *callback)
                    });
            }
            return self.engine.generate_with_callback(request, Some(callback));
        };
        let attachments = turn.images.len() + turn.audio.len();
        let required = multimodal.sole_modality();
        let audio_limits = if turn.audio.is_empty() {
            self.audio_decode_limits
        } else {
            self.audio_decode_limits.within_host(self.engine.resource_snapshot().host_ram.headroom).context("admit CLI audio attachment under configured PCM policy and current host headroom")?
        };
        let request = build_pipeline_request(tokenizer, multimodal, turn, audio_limits)?;
        self.engine
            .generate_with_pipeline_callbacks(request, None, Some(callback))
            .map_err(|error| match required {
                // A multimodal package can require its non-text input; say so
                // rather than leaving a bare "missing input".
                Some(modality) if attachments == 0 && is_missing_required_input(&error) => error
                    .context(format!(
                        "the turn carried no attachment, but this model declares {modality} input. \
                         How: provide `--{modality} <path>` on the command line."
                    )),
                _ => error,
            })
    }
}

impl Backend {
    /// Per-input media projector: render one user message with typed image
    /// and video parts through the original template; the Engine expands each
    /// slot.
    fn generate_projected_media(
        &mut self,
        model: &std::sync::Arc<nxrt_engine::PreparedModel>,
        turn: TurnInput,
        callback: &mut GenerateTokenCallback<'_>,
    ) -> anyhow::Result<GenerateResult> {
        use nxrt_engine::multimodal::projected_media::EncodedMedia;
        use nxrt_model_io::{ChatMessage, TemplateContent, TemplateContentPart};
        anyhow::ensure!(
            turn.audio.is_empty(),
            "What: --audio was given, but the loaded image/video projector has no audio input. How: remove --audio."
        );
        let mut parts = Vec::new();
        let mut media = Vec::new();
        for path in &turn.images {
            parts.push(TemplateContentPart::Image);
            media.push(EncodedMedia::Image(read_attachment(path, "image")?));
        }
        for path in &turn.videos {
            parts.push(TemplateContentPart::Video {});
            media.push(EncodedMedia::Video(read_attachment(path, "video")?));
        }
        parts.push(TemplateContentPart::Text {
            text: turn.user_text,
        });
        let mut message = ChatMessage::user(String::new());
        message.content = TemplateContent::Parts(parts);
        let prompt = model.prepare_media_chat_prompt(
            &[message],
            nxrt_engine::transcription::generative::PromptLimits::default().template,
        )?;
        self.engine.generate_projected_media_cpu_with_callback(
            GenerateRequest {
                prompt: GeneratePrompt::TokenIds(prompt.token_ids().to_vec()),
                options: turn.options,
            },
            &media,
            callback,
        )
    }
}

pub(super) fn apply_context_sized_max_new_tokens(
    options: &mut GenerateOptions,
    max_new_tokens_was_explicit: bool,
    prompt_tokens: usize,
    effective_max_context: Option<usize>,
) -> bool {
    if max_new_tokens_was_explicit {
        return false;
    }
    match effective_max_context {
        Some(limit) => {
            // Leave the context-window check, not max_new_tokens, as the natural
            // stop so the engine reports FinishReason::Length at the boundary.
            options.max_new_tokens = limit.saturating_sub(prompt_tokens).saturating_add(1);
            false
        }
        None => {
            options.max_new_tokens = super::CLI_FALLBACK_MAX_NEW_TOKENS;
            true
        }
    }
}

pub(super) fn warn_missing_context_limit(max_new_tokens: usize) {
    eprintln!(
        "warning: model context length could not be inferred from inference metadata or the decode path; using finite fallback --max-new-tokens {max_new_tokens}. Configure --max-context, or declare model.max_sequence_length in inference metadata, to generate until the context window is full without risking an ORT out-of-bounds decode."
    );
}

pub(super) fn context_exhaustion_error(prompt_tokens: usize, limit: usize) -> anyhow::Error {
    anyhow::anyhow!(
        "What: the prompt already fills the context window ({prompt_tokens}/{limit} tokens). \
         Why: there is no room to generate even one token, so returning an empty answer would be misleading. \
         How: shorten the prompt or use a model/package with a larger context window."
    )
}

pub(super) fn context_window_is_full(
    prompt_tokens: usize,
    effective_max_context: Option<usize>,
) -> Option<usize> {
    effective_max_context.filter(|&limit| prompt_tokens >= limit)
}

/// Turn a prompt plus its attachments into a pipeline generation request.
/// Audio replaces the prompt entirely: the transcription decoder is seeded with
/// the model's own transcription token sequence because the spoken audio, not
/// the typed text, carries the content. Images keep the prompt and expand each
/// placeholder token into the declared image-token run.
pub(super) fn build_pipeline_request(
    tokenizer: &Tokenizer,
    multimodal: &MultimodalSpecs,
    turn: TurnInput,
    audio_limits: nxrt_preprocess::audio::AudioDecodeLimits,
) -> anyhow::Result<PipelineGenerateRequest> {
    let TurnInput {
        prompt,
        user_text: _,
        images,
        audio,
        videos: _,
        options,
        prompt_tokens: _,
        context_limit: _,
    } = turn;

    if let Some(path) = audio.first() {
        let spec = multimodal
            .audio
            .as_ref()
            .expect("audio support checked before building the request");
        let input =
            MultimodalInput::from_audio_bytes(spec, &read_attachment(path, "audio")?, audio_limits)
                .with_context(|| {
                    format!(
                        "What: the audio file {} could not be preprocessed. \
                     Why: it is not usable as this model's declared audio input. \
                     How: provide a valid supported encoded audio file.",
                        path.display()
                    )
                })?;
        // The model's transcription contract owns decoder conditioning; typed
        // text reaches its declared context prompt instead of being discarded.
        let contract=spec.transcription().context("audio generation requires transcription_config.json; declare the model decoder prompt instead of guessing start tokens")?;
        let token_ids = contract
            .render(
                tokenizer,
                None,
                (!prompt.is_empty()).then_some(prompt.as_str()),
                nxrt_engine::transcription::generative::PromptLimits::default(),
            )?
            .token_ids;
        return input.bind(PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(token_ids),
            options,
        }));
    }

    let mut token_ids = tokenizer.encode(&prompt).map_err(|error| {
        anyhow::anyhow!(
            "What: the prompt could not be tokenized. \
             Why: {error}. \
             How: verify the package's tokenizer.json matches its decoder."
        )
    })?;
    let input = match multimodal.vision.as_ref().filter(|_| !images.is_empty()) {
        None => None,
        Some(spec) => {
            let mut encoded = Vec::with_capacity(images.len());
            for path in &images {
                encoded.push(read_attachment(path, "image")?);
            }
            Some(MultimodalInput::from_images(
                spec,
                &encoded,
                &mut token_ids,
                multimodal::MAX_EXPANDED_PROMPT_TOKENS,
            )?)
        }
    };

    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(token_ids),
        options,
    });
    match input {
        Some(input) => input.bind(request),
        None => Ok(request),
    }
}

/// Read an attachment file, naming it and its modality on failure.
pub(super) fn read_attachment(path: &Path, kind: &str) -> anyhow::Result<Vec<u8>> {
    std::fs::read(path).map_err(|error| {
        anyhow::anyhow!(
            "What: the {kind} file {} could not be read. \
             Why: {error}. \
             How: check the path and that the file is readable.",
            path.display()
        )
    })
}

#[test]
#[ignore = "requires NXRT_DECODER_BENCH_ARGS with JSON generate arguments and a local model"]
fn compare_decoder_dispatch() -> anyhow::Result<()> {
    use clap::Parser;
    use nxrt_engine::pipeline::program::DecoderDispatch::{Function, Inline};
    let argv: Vec<String> = serde_json::from_str(&std::env::var("NXRT_DECODER_BENCH_ARGS")?)?;
    let super::Commands::Generate(mut args) = super::Cli::try_parse_from(argv)?.command else {
        anyhow::bail!("supply nxrt generate arguments")
    };
    let prompt = args.take_prompt().map_err(anyhow::Error::msg)?;
    args.cpu.apply().map_err(anyhow::Error::msg)?;
    // A sweep compares dispatches within each seed. Without a sweep,
    // compare every repetition with the original warmup as well.
    let seeds = std::env::var_os("NXRT_DECODER_BENCH_SEEDS")
        .map(|raw| serde_json::from_str::<Vec<u64>>(&raw.to_string_lossy()))
        .transpose()
        .context("set NXRT_DECODER_BENCH_SEEDS to a JSON array of unsigned 64-bit integers")?;
    let rounds = seeds.as_ref().map_or(12, Vec::len);
    anyhow::ensure!(
        rounds > 0,
        "NXRT_DECODER_BENCH_SEEDS needs at least one seed"
    );
    let mut backend = Backend::load(&args.model, None, super::generate::load_config(&args)?)?;
    let mut options = args.text_options();
    backend.resolve_sampling(&mut options, &args.sampling)?;
    options.cold_start = true;
    // For provider experiments hold the workflow dispatch fixed. Load both
    // plugins before warming either engine and alternate which runs first.
    let mut candidate = if let Some(path) = std::env::var_os("NXRT_DECODER_BENCH_CANDIDATE") {
        let mut config = super::generate::load_config(&args)?;
        let Some(nxrt_engine::NativeDecodeDevice::Plugin { library, .. }) =
            &mut config.native_device
        else {
            anyhow::bail!("a candidate requires a native decoder plugin as control")
        };
        let path = std::fs::canonicalize(path)?;
        anyhow::ensure!(
            library.canonicalize()? != path,
            "supply two distinct plugin paths"
        );
        *library = path;
        Some(Backend::load(&args.model, None, config)?)
    } else {
        None
    };
    let mut expected = None;
    let cases = [(Inline, "Inline"), (Function, "Function")];
    for round in 0..=rounds {
        if let Some(seeds) = &seeds
            && round > 0
        {
            let seed = seeds[round - 1];
            options.seed = Some(seed);
            expected = None;
            eprintln!("SEED,{round},{seed}");
        }
        for j in 0..cases.len() {
            let index = (round + j) % cases.len();
            let (backend, dispatch, label) = match (&mut candidate, index) {
                (Some(other), 1) => (other, Function, "Candidate"),
                (Some(_), _) => (&mut backend, Function, "Control"),
                (None, _) => (&mut backend, cases[index].0, cases[index].1),
            };
            let request = GenerateRequest {
                prompt: GeneratePrompt::Text(prompt.clone()),
                options: options.clone(),
            };
            let mut ids = Vec::with_capacity(options.max_new_tokens);
            let mut stamps = Vec::with_capacity(options.max_new_tokens);
            let started = std::time::Instant::now();
            let result =
                backend
                    .engine
                    .generate_committed_blocks(request, dispatch, &mut |batch| {
                        stamps.push((started.elapsed(), batch.len()));
                        ids.extend(batch.into_iter().map(|t| t.token_id));
                        Ok(())
                    })?;
            let elapsed = started.elapsed();
            let stats = backend.engine.last_speculative_stats();
            assert_eq!(ids, result.token_ids.as_slice());
            assert!(stats.multi_token_accepts <= stats.verification_steps);
            assert!(stats.multi_token_accepts <= stats.accepted_tokens / 2);
            if stats.accepted_tokens > stats.verification_steps {
                assert!(
                    stats.multi_token_accepts > 0,
                    "missing multi-token accepts in {stats:?}"
                );
            }
            let (first, n) = stamps[0];
            let answer = (ids, stamps.iter().map(|s| s.1).collect::<Vec<_>>(), stats);
            if let Some(prior) = &expected {
                assert_eq!(&answer, prior)
            } else {
                eprintln!("baseline {answer:?}");
                expected = Some(answer);
            }
            if round > 0 {
                eprintln!(
                    "SAMPLE,{round},{label},{},{},{},{},{}",
                    result.token_ids.len(),
                    n,
                    first.as_nanos(),
                    stamps.last().unwrap().0.as_nanos(),
                    elapsed.as_nanos()
                );
            }
        }
    }
    Ok(())
}
