//! The one runtime's workflow surface.
//!
//! [`Engine`] is the single generation runtime. When the loaded package declares
//! `pipeline.workflow`, its interpreter state lives in `Engine::workflow` and
//! every operation below is served from there; when the package declares a bare
//! decoder, the same operations are served by the decode core.
//!
//! This is what removes the caller-side split. A server, CLI, C ABI, or
//! benchmark used to have to know *which* of two runtime types it held and
//! branch on it — `handle.pipeline`, `EngineBackend::{Single,Pipeline}`,
//! `EngineDriver::start` vs `start_pipeline`. Now there is one type, one
//! constructor family, and one method per operation that resolves the package's
//! own declaration internally.

use anyhow::Context as _;
use nxrt_model_io::PipelineAssets;

use crate::config::{GenerateResult, GenerateTokenCallback};
use crate::engine::Engine;
use crate::pipeline::speculative::{ChainedPrediction, ChainedPrefix, VerifiedChainedBlock};
use crate::pipeline::{
    PipelineGenerateRequest, PipelineOutputs, PipelineTensors, RetainedWorkflowPass,
    WorkflowExecutionPlan, WorkflowPerformanceDiagnostic, WorkflowRuntime,
};

// Raw workflow names are arbitrary strings. Only the spelling emitted by
// SessionId::to_string can refer to an Engine-owned conversation.
fn canonical_session_id(name: &str) -> Option<crate::SessionId> {
    let id = name.parse::<crate::SessionId>().ok()?;
    (id.to_string() == name).then_some(id)
}

impl Engine {
    /// Only an omitted name selects anonymous generation. Native decoding
    /// has no raw string namespace, even when reached through a tensor request.
    fn native_pipeline_owner(
        &self,
        name: Option<&str>,
    ) -> anyhow::Result<Option<crate::SessionId>> {
        let Some(name) = name else { return Ok(None) };
        let id = canonical_session_id(name).with_context(|| format!(
            "invalid Native pipeline session {name:?}, pass the exact ID returned by create_session as a decimal string or omit the session"
        ))?;
        self.native_session_version(id).with_context(|| format!(
            "cannot use Native pipeline session {name:?}, supply a live named ID from create_session on this engine"
        ))?;
        Ok(Some(id))
    }

    fn registered_workflow_owner(&self, name: &str) -> Option<crate::SessionId> {
        canonical_session_id(name).filter(|id| self.workflow_sessions.contains_key(id))
    }

    fn take_native_pipeline_request_inputs(
        &self,
        request: &mut PipelineGenerateRequest,
    ) -> anyhow::Result<Option<crate::native_decode::NativeRequestInputValues>> {
        if !self.has_native_decode_session()
            || request.inputs.is_empty()
            || !request.component_overrides.is_empty()
        {
            return Ok(None);
        }
        let Some(ports) = native_request_input_ports(
            self.workflow.workflow_spec(),
            &request
                .inputs
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )?
        else {
            return Ok(None);
        };
        let mut inputs = std::collections::HashMap::new();
        for (source, destinations) in ports {
            let value = request.inputs.remove(&source).with_context(|| {
                format!(
                    "request tensor '{source}' disappeared while binding declared decoder ports"
                )
            })?;
            if destinations.len() == 1 {
                inputs.insert(
                    destinations.into_iter().next().expect("one declared port"),
                    value,
                );
                continue;
            }
            // Value's existing no-copy alias API requires Arc ownership. These
            // aliases stay on this physical owner thread; Arc does not assert
            // Send/Sync or permit an implicit cross-thread transfer.
            #[allow(clippy::arc_with_non_send_sync)]
            let owner = std::sync::Arc::new(value);
            let shape = owner.shape().to_vec();
            for port in destinations {
                let alias = nxrt_model_io::Value::alias_from_shared_owner(
                    std::sync::Arc::clone(&owner),
                    &shape,
                )
                .with_context(|| {
                    format!("retain request tensor '{source}' for decoder port '{port}'")
                })?;
                inputs.insert(port, alias);
            }
        }
        anyhow::ensure!(
            request.inputs.is_empty(),
            "not all supplied workflow request tensors were resolved to decoder ports; keep all public input edges explicit"
        );
        Ok(Some(
            crate::native_decode::NativeRequestInputValues::from_pipeline_values(inputs)?,
        ))
    }
    /// Resolve tensor-bearing streaming requests through the same declared
    /// decoder edges as buffered requests. Native output uses the reserved
    /// batch sink; interpreted workflows retain whole-turn publication.
    pub fn generate_with_pipeline_stream_callbacks(
        &mut self,
        mut request: PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        sink: &mut dyn crate::TokenBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("pipeline streaming")?;
        let values = self.take_native_pipeline_request_inputs(&mut request)?;
        let native = self.has_native_decode_session()
            && request.inputs.is_empty()
            && request.component_overrides.is_empty();
        if !native {
            return self.generate_with_pipeline_tool_policy_callbacks(
                request,
                on_admitted,
                callback,
            );
        }
        let session = self.native_pipeline_owner(request.session_id.as_deref())?;
        let authority = request
            .generation_control
            .take()
            .unwrap_or_default()
            .into_streaming()?;
        let run = |engine: &mut Engine| {
            engine.generate_committed_batches_with_tool_policy_sink(
                session,
                request.request,
                request.tool_call_policy,
                authority,
                on_admitted,
                sink,
            )
        };
        match values {
            Some(values) => self.with_native_request_inputs(&values, run),
            None => run(self),
        }
    }
    /// Defense-in-depth for public entries on an already-built runtime.
    ///
    /// Runtime construction is the canonical admission boundary. This reads
    /// the same stored typed decision; it never reclassifies metadata.
    pub(crate) fn require_workflow_execution_admitted(&self) -> anyhow::Result<()> {
        self.reject_unbound_windowed_media()?;
        self.workflow.require_execution_admitted()
    }

    fn reject_unbound_windowed_media(&self) -> anyhow::Result<()> {
        let imported = self
            ._prepared_model
            .as_ref()
            .and_then(|model| model.import());
        anyhow::ensure!(
            imported.is_none_or(|imported| imported.windowed_audio.is_none()),
            "single-window CPU audio worker does not accept application workflow inputs or ordinary generation; use generate_single_window_audio_cpu"
        );
        anyhow::ensure!(
            imported.is_none_or(|imported| imported.windowed_image.is_none()),
            "windowed CPU worker does not accept application workflow inputs or ordinary generation; use generate_windowed_cpu for an Engine-bound request"
        );
        anyhow::ensure!(
            imported.is_none_or(|imported| imported.projected_media.is_none()),
            "a model loaded with a per-input media projector does not accept application workflow inputs or ordinary generation; render with prepare_media_chat_prompt and use generate_projected_media_cpu"
        );
        Ok(())
    }

    fn reject_candidate_tree_raw_workflow_api(&self, operation: &str) -> anyhow::Result<()> {
        self.reject_unbound_windowed_media()?;
        self.workflow.reject_candidate_tree_raw_execution(operation)
    }

    fn reject_dflash_raw_workflow_api(&self, operation: &str) -> anyhow::Result<()> {
        self.workflow.reject_dflash_raw_execution(operation)
    }

    /// How many device→host materializations this runtime has performed.
    ///
    /// A proposal chain's per-token work is supposed to stay on the device that
    /// produced it. That is not something a throughput number diagnoses — a
    /// reintroduced copy surfaces months later as "it got slower", attributed
    /// to anything but the line responsible — so it is counted and a test holds
    /// it to zero.
    pub fn host_staging_count(&self) -> u64 {
        self.workflow.host_staging_count()
    }

    /// How many bytes this runtime has deliberately read back off a device.
    ///
    /// The companion to [`Engine::host_staging_count`]: that counts whole
    /// tensors brought down, this counts the bytes of the one path that is
    /// allowed to bring anything down — the token id a device argmax produces.
    /// Together they account for every device→host byte the interpreter can
    /// produce, so a test asserting "only token ids came back" can say so as a
    /// number rather than as a hope.
    pub fn device_readback_bytes(&self) -> u64 {
        self.workflow.device_readback_bytes()
    }

    /// How many nodes this runtime executed through each declared contract.
    ///
    /// Which algorithmic executor ran is decided by the contract a component
    /// declares, and this is the count that proves it: a package whose loop
    /// body names the autoregressive-decode step routes its nodes there, and a
    /// package whose body names none routes nothing there and runs its
    /// components from their own artifacts instead.
    pub fn contract_executions(&self) -> std::collections::BTreeMap<String, u64> {
        self.workflow.contract_executions()
    }

    /// How many times each declared component was invoked.
    ///
    /// The other half of the same question: a body that authors its sampler as
    /// an ONNX component shows that component's invocations here and no
    /// contract executions at all.
    pub fn component_invocations(&self) -> std::collections::BTreeMap<String, u64> {
        let recorded = self
            .workflow
            .workflow_performance_diagnostic()
            .last_stage_runs
            .into_iter()
            .filter_map(|(stage, runs)| {
                stage
                    .strip_prefix("component:")
                    .map(|component| (component.to_string(), runs))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let Some(diagnostic) = self.candidate_tree_diagnostic() else {
            return recorded;
        };
        let blocks = self.workflow.last_candidate_tree_block_trace_count();
        if blocks == 0 {
            return recorded;
        }
        let runs = u64::try_from(blocks).unwrap_or(u64::MAX).saturating_mul(2);
        let mut recorded = recorded;
        recorded.insert(diagnostic.proposer, runs);
        recorded.insert(diagnostic.target, runs);
        recorded
    }

    /// How many components the package's declared workflow names.
    ///
    /// A fact about the serialized document, for diagnostics. Nothing branches
    /// on it: a caller has the same operations available whatever it says.
    pub fn workflow_component_count(&self) -> usize {
        self.workflow.workflow_spec().components.len()
    }

    /// How many of those components name an ONNX graph.
    pub fn workflow_graph_component_count(&self) -> usize {
        nxrt_metadata::classify_workflow(self.workflow.workflow_spec()).graph_component_count()
    }

    /// Whether the declared workflow contains a generation loop.
    pub fn workflow_declares_generation_loop(&self) -> bool {
        self.workflow
            .workflow_spec()
            .steps
            .iter()
            .any(|step| matches!(step, nxrt_metadata::WorkflowStep::Loop { .. }))
    }

    /// The workflow this package declares, exactly as authored.
    ///
    /// There is one workflow and it comes from the package. Nothing is
    /// synthesized, so a diagnostic that prints this is printing what the
    /// package on disk says, not a runtime reconstruction of it.
    pub fn package_workflow(&self) -> Option<&nxrt_metadata::WorkflowSpec> {
        Some(self.workflow.workflow_spec())
    }

    /// The package's workflow rendered as the document it was read from.
    pub fn package_workflow_document(&self) -> anyhow::Result<String> {
        let workflow = self
            .package_workflow()
            .context("this package declares no pipeline.workflow")?;
        serde_yaml::to_string(workflow).map_err(Into::into)
    }

    pub(crate) fn workflow_runtime(&self) -> &WorkflowRuntime {
        &self.workflow
    }

    pub(crate) fn workflow_runtime_mut(&mut self) -> &mut WorkflowRuntime {
        &mut self.workflow
    }

    /// Run this package's workflow and return its declared outputs.
    pub fn run_pipeline(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime_mut().run_pipeline(request)
    }

    /// Bind a workflow request once and execute its immutable canonical inputs
    /// repeatedly. Per-execution row selection and intermediate values remain
    /// private to [`WorkflowExecutionPlan::execute`].
    pub fn prepare_pipeline(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<WorkflowExecutionPlan<'_>> {
        self.reject_candidate_tree_raw_workflow_api("Engine::prepare_pipeline")?;
        self.reject_dflash_raw_workflow_api("Engine::prepare_pipeline")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        WorkflowExecutionPlan::new(self.workflow_runtime(), request)
    }

    pub fn run_pipeline_outputs(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline_outputs")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline_outputs")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow_runtime_mut().run_pipeline_outputs(request)
    }

    /// Execute either the root workflow (`None`) or a named sibling program
    /// declared in `pipeline.additional_workflows` (`Some(name)`), sharing the
    /// loaded component weights while preserving independent per-program state.
    pub fn run_named_pipeline_outputs(
        &mut self,
        workflow_name: Option<&str>,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        match workflow_name {
            None => self.run_pipeline_outputs(request),
            Some(name) => {
                self.reject_candidate_tree_raw_workflow_api("Engine::run_named_pipeline_outputs")?;
                self.reject_dflash_raw_workflow_api("Engine::run_named_pipeline_outputs")?;
                let request = self.apply_pipeline_request_defaults(request)?;
                crate::execution_metrics::uncovered_operation();
                self.workflow_runtime()
                    .run_named_program_outputs(name, request)
            }
        }
    }

    /// Execute an authored generation workflow and preserve its structured
    /// outputs (for example codec PCM), using the canonical request-local host.
    /// Independent policy streams require an explicit per-policy contract.
    pub fn run_generation_outputs(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        self.run_generation_with_host(self.workflow_runtime(), request, None)
    }

    /// Generate with an additional workflow on this worker. Unlike the raw
    /// tensor API, this uses the selected program's prompt tokenizer and
    /// token policy. Application tensors can carry a previous result into a
    /// later stage without reopening the package.
    pub fn run_named_generation_outputs(
        &mut self,
        name: &str,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        if let Some(control) = &request.generation_control {
            control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
        }
        let runtime = self.workflow_runtime().named_program(name)?;
        self.run_generation_with_host(&runtime, request, None)
    }

    /// Resolve a graph-owned delivery slot before queuing a streaming request.
    pub fn graph_pcm_output(&self) -> Option<String> {
        let shared = self.workflow_runtime().streaming_program();
        let runtime = shared.as_deref().unwrap_or_else(|| self.workflow_runtime());
        let spec = runtime.workflow_spec();
        let names = crate::pipeline::streaming_pcm_output_names(spec).ok()?;
        let [name] = names.as_slice() else {
            return None;
        };
        let output = crate::pipeline::StreamingPcmOutput::resolve(
            spec,
            name,
            crate::pipeline::AudioOutputFormat::PcmF32Le,
        )
        .ok()?;
        crate::pipeline::validate_graph_pcm(runtime, &output).ok()?;
        Some(output.name)
    }

    /// Stream a Native decoder or an independent graph-owned PCM append loop.
    pub fn stream_pcm(
        &mut self,
        request: crate::GenerateRequest,
        output_name: &str,
        format: crate::pipeline::AudioOutputFormat,
        authority: crate::pipeline::StreamingGenerationControl,
        admission: Option<&mut dyn FnMut(&crate::pipeline::AudioStreamFormat)>,
        sink: &mut dyn crate::pipeline::PcmBatchSink,
    ) -> anyhow::Result<()> {
        use crate::pipeline::{
            GenerationControl, GraphPcmHost, StreamingPcmOutput, validate_graph_pcm,
        };
        if self.has_native_decode_session() {
            return self
                .generate_committed_pcm_stream(
                    request,
                    output_name,
                    format,
                    authority,
                    admission,
                    sink,
                )
                .map(drop);
        }
        let shared = self.workflow_runtime().streaming_program();
        let runtime = shared.as_deref().unwrap_or_else(|| self.workflow_runtime());
        let output = StreamingPcmOutput::resolve(runtime.workflow_spec(), output_name, format)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        validate_graph_pcm(runtime, &output)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let cancellation = authority.clone();
        let control =
            GenerationControl::from_cancellation_probe(move || cancellation.is_cancelled());
        if let Some(admit) = admission {
            admit(&output.format_info());
        }
        let mut host = GraphPcmHost {
            output,
            authority: &authority,
            sink,
        };
        let request = PipelineGenerateRequest::new(request).with_generation_control(control);
        self.run_generation_with_host(runtime, request, Some(&mut host))?;
        authority.finish_response()?;
        Ok(())
    }

    fn run_generation_with_host(
        &self,
        runtime: &WorkflowRuntime,
        request: PipelineGenerateRequest,
        host: Option<&mut dyn crate::pipeline::WorkflowNodeHost>,
    ) -> anyhow::Result<PipelineOutputs> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_generation_outputs")?;
        self.reject_dflash_raw_workflow_api("Engine::run_generation_outputs")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        let request = self.apply_interpreted_context_limit(runtime, request)?;
        let scope = self.processor_allocation_scope()?;
        crate::pipeline::token_policy::run_structured_generation(runtime, host, request, scope)
    }

    /// Take the ordered workflow publications produced by the most recently
    /// committed generation on this engine worker.
    ///
    /// Publications are installed only after semantic commit. Transport
    /// delivery can therefore fail without rolling back the committed turn.
    pub fn take_committed_workflow_publications(
        &mut self,
    ) -> Vec<crate::pipeline::WorkflowOutputPublication> {
        self.workflow_runtime_mut()
            .take_committed_output_publications()
    }

    /// Consume the last committed publications once, even if encoding fails.
    /// Borrowing them during delivery lets the next Native response reuse
    /// the empty journal without retaining any payloads.
    pub fn consume_committed_workflow_publications<R>(
        &mut self,
        consume: impl FnOnce(&[crate::pipeline::WorkflowOutputPublication]) -> R,
    ) -> R {
        self.workflow_runtime_mut()
            .consume_committed_output_publications(consume)
    }

    /// Execute one workflow request and keep its intermediate values for
    /// [chained proposals](Self::propose_chained). Normal session updates
    /// still apply. Drop the pass when finished to release its tensor handles.
    /// Candidate-tree and DFlash packages require their managed entry points.
    pub fn run_pipeline_retained(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<RetainedWorkflowPass> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline_retained")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline_retained")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow_runtime_mut().run_pipeline_retained(request)
    }

    /// Generate from an explicit workflow request (application-supplied tensors).
    ///
    /// The same drive `generate` uses. A caller reaches for this when it has
    /// tensors to bind that no prompt can express — an image, an audio window,
    /// a caller-built mask — not because the package is a different kind.
    /// Generation reads one token stream from one physical lane. Use
    /// [`Self::run_pipeline_outputs`] to consume multiple lanes or named streams.
    pub fn generate_with_pipeline_request(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_pipeline_callbacks(request, None, None)
    }

    /// Verify the observed owner before binding tensors, then run one turn
    /// under the same exclusive borrow. The stamp supplies the ID. An explicit name must
    /// match it exactly. A stale stamp yields [`crate::SessionVersionConflict`].
    ///
    /// Interpreted workflows own their input semantics. Direct Native decoder
    /// inputs condition the complete prompt, including previously committed
    /// tokens in Append mode. Supply them each turn. Changed conditioning
    /// invalidates incompatible cached rows. After a stream error observe
    /// the version again before retrying, as a prefix may have committed.
    pub fn generate_with_pipeline_at_version(
        &mut self,
        expected: &crate::SessionVersion,
        request: PipelineGenerateRequest,
        callbacks: crate::ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        let id = expected.session_id();
        self.require_session_version(id, expected)?;
        if let Some(name) = &request.session_id {
            anyhow::ensure!(
                canonical_session_id(name) == Some(id),
                "pipeline session {name:?} differs from observed session {id}, omit the name or supply the exact ID from the observed version"
            );
        }
        if self.has_native_decode_session() {
            Self::validate_native_prompt(&request.request)?;
        }
        self.generate_on_pipeline_session(id, request, callbacks)
    }

    /// A typed session fixes the owner. If a tensor needs interpretation,
    /// a Native turn cannot switch to a separate workflow with the same name.
    pub(crate) fn generate_on_pipeline_session(
        &mut self,
        id: crate::SessionId,
        mut request: PipelineGenerateRequest,
        callbacks: crate::ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        if !self.has_native_decode_session() {
            return self.generate_in_workflow_session(
                id,
                request,
                callbacks.admitted,
                callbacks.token,
            );
        }
        self.require_nonresident_decoder("pipeline generation")?;
        if request.negative_prompt.is_some() || !request.component_overrides.is_empty() {
            return Err(crate::InvalidNativeSessionPrompt).context(
                "a Native decoder session cannot apply a negative prompt or component override, remove these options or use a workflow that declares them"
            );
        }
        if self.has_paired_native_workflow() {
            return Err(crate::InvalidNativeSessionPrompt)
                .context("paired media needs a complete stateless request, omit the session");
        }
        let values = self.take_native_pipeline_request_inputs(&mut request)?;
        if !request.inputs.is_empty() {
            return Err(crate::InvalidNativeSessionPrompt).with_context(|| format!(
                "pipeline inputs {:?} require workflow execution, use a workflow session or bind only direct decoder inputs",
                request.inputs.keys().collect::<Vec<_>>()
            ));
        }
        let run = |engine: &mut Engine| {
            engine.serve_prompt(
                Some(id),
                request.request,
                request.tool_call_policy,
                request.generation_control,
                callbacks,
            )
        };
        match values {
            Some(values) => self.with_native_request_inputs(&values, run),
            None => run(self),
        }
    }

    fn has_paired_native_workflow(&self) -> bool {
        self.has_native_decode_session()
            && self
                ._prepared_model
                .as_ref()
                .and_then(|model| model.import())
                .is_some_and(|imported| imported.paired_workflow.is_some())
    }

    pub fn generate_with_pipeline_callbacks(
        &mut self,
        request: PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_pipeline_tool_policy_callbacks(request, on_admitted, callback)
    }

    pub fn generate_with_pipeline_tool_policy_callbacks(
        &mut self,
        request: PipelineGenerateRequest,
        mut on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("pipeline generation")?;
        let mut request = request;
        if let Some(prepared) = &self._prepared_model {
            prepared.admit_image_request(&mut request)?;
        }
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.request.options)?;
        self.admit_stateful_ngram_request(&request.request.options)?;
        anyhow::ensure!(
            request.session_id.is_none()
                || self.adapter_service().is_none()
                || self.supports_adapter_sessions(),
            "adapter requests cannot reuse session-scoped tensors beyond replayed token history; send the full conversation as a stateless request"
        );
        // Fail closed on the exact declared protocol before scheduler
        // admission, workflow session binding, or specialized driver state.
        let _ = self.resolve_tool_call_protocol(&request.tool_call_policy)?;
        // A request that binds no tensors is a prompt, and a prompt is served
        // by the ordinary entry point — which admits through the scheduler,
        // reuses a cached prefix, and routes the declared decode step to the
        // fused executor when this runtime has one. Sending it down the
        // tensor-binding path instead would quietly give up all three for a
        // request that asked for none of it.
        let mut request = request;
        if let Some(values) = self.take_native_pipeline_request_inputs(&mut request)? {
            return self.with_native_request_inputs(&values, |engine| {
                engine.generate_with_pipeline_tool_policy_callbacks(request, on_admitted, callback)
            });
        }
        if self.has_paired_native_workflow() {
            return self.generate_native_pipeline_with_callbacks(request, on_admitted, callback);
        }
        let prompt_only = request.inputs.is_empty() && request.component_overrides.is_empty();
        if prompt_only && self.holds_decode_core() {
            let tool_call_policy = request.tool_call_policy.clone();
            return match self.native_pipeline_owner(request.session_id.as_deref())? {
                Some(session) => self.generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.request,
                    tool_call_policy,
                    request.generation_control,
                    on_admitted,
                    callback,
                ),
                None => self.generate_with_tool_policy_callbacks(
                    request.request,
                    tool_call_policy,
                    request.generation_control,
                    on_admitted,
                    callback,
                ),
            };
        }
        super::admit_stateful_ngram_backend(
            request
                .request
                .options
                .speculative_mode
                .as_ref()
                .unwrap_or(&self.speculative_mode),
            false,
        )?;
        let owner = request
            .session_id
            .as_deref()
            .and_then(|name| self.registered_workflow_owner(name));
        let scheduler_session_id = owner.unwrap_or_else(|| self.workflow_session_ids.mint());
        let request = self.apply_interpreted_context_limit(self.workflow_runtime(), request)?;
        let (budget_cap, max_new_tokens) =
            self.admit_interpreted_generate_request(scheduler_session_id, &request)?;
        // Declared conversations already carry their position. For other
        // registered owners, remember which turn can advance the counter.
        let counted = owner.and_then(|id| {
            let name = request.session_id.as_deref()?;
            (!self.workflow.prepends_session_conversation())
                .then(|| (id, self.workflow.session_turn_version(name)))
        });
        let mut request = request;
        request.request.options.max_new_tokens = max_new_tokens;
        let result = (|| {
            self.apply_eos_defaults(&mut request.request.options)?;
            let prepared = self.prepare_declared_workflow_generation(request)?;
            if let Some(on_admitted) = on_admitted.as_mut() {
                on_admitted();
            }
            self.run_declared_workflow_generation(prepared, callback)
        })();
        self.scheduler.complete(scheduler_session_id);
        // A callback can fail after the whole turn commits. A pre-commit
        // hook can also forward an earlier delivery error, so only trust its
        // count if this invocation actually advanced the owning workflow.
        if let Some((id, before)) = counted {
            let committed = match &result {
                Ok(output) => output.token_ids.len(),
                Err(error) => error
                    .downcast_ref::<crate::pipeline::generation::CommittedOutputDeliveryError>()
                    .filter(|_| self.workflow.session_turn_version(&id.to_string()) != before)
                    .map_or(0, |error| error.committed_tokens),
            };
            let count = self
                .workflow_sessions
                .get_mut(&id)
                .expect("the exclusive generation borrow retains the registered workflow session");
            *count = count.saturating_add(committed);
        }
        let mut result = result?;
        result.budget_cap = budget_cap;
        Ok(result)
    }

    fn apply_interpreted_context_limit(
        &self,
        runtime: &WorkflowRuntime,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineGenerateRequest> {
        if self.context_limit.is_none() {
            return Ok(request);
        }
        // Preserve existing per-request fallback semantics unless the Engine has
        // an explicit global ceiling, then pass the resolved bound to the host.
        let prompt = crate::pipeline::token_policy::context_cap_prompt_len(runtime, &request)?;
        self.apply_generation_context_limit(prompt, &mut request.request.options)?;
        Ok(request)
    }

    /// Tokenize a text prompt with the package's own tokenizer and run its
    /// declared workflow.
    ///
    /// A prompt is text; a workflow input declaring the `prompt_tokens` role
    /// wants ids. Encoding it here is what lets `generate("hello")` work on a
    /// package whose components the interpreter invokes — the alternative was
    /// refusing the request and telling the caller to tokenize, which is the
    /// runtime declining to do the one thing it has the tokenizer for.
    fn prepare_declared_workflow_generation(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<crate::pipeline::token_policy::PreparedWorkflowGeneration> {
        let allocation_scope = self.processor_allocation_scope()?;
        let runtime = &*self.workflow;
        let mut request = request;
        if let crate::config::GeneratePrompt::Text(text) = &request.request.prompt {
            let tokenizer = runtime.package_tokenizer().context(
                "this package declares a prompt_tokens input but ships no tokenizer, so a text                  prompt cannot be encoded for it; supply token ids instead",
            )?;
            let encoded = tokenizer
                .encode(text)
                .map_err(|error| anyhow::anyhow!("failed to encode the prompt: {error}"))?;
            request.request.prompt = crate::config::GeneratePrompt::TokenIds(encoded);
        }
        let _decoded_text_control =
            crate::decoded_text_control::bind(request.generation_control.as_ref());
        let text_execution = request
            .request
            .options
            .prepare_text_execution(
                runtime.package_tokenizer(),
                &allocation_scope,
                if request.tool_call_policy.observes_output()
                    || matches!(
                        request.request.options.constraint,
                        Some(crate::GenerateConstraint::LarkCatalog { .. })
                    )
                {
                    crate::text_execution::TextExecutionDemand::Required
                } else {
                    crate::text_execution::TextExecutionDemand::IfProjected
                },
            )
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if let Some(execution) = &text_execution {
            execution
                .prepare_tool_catalog(&request.request.options, &request.tool_call_policy)
                .map_err(crate::ProcessorConfigurationError::classify)?;
        }
        let options = request.request.options.clone();
        let tokenizer = runtime.package_tokenizer();
        if !options.effective_preserved_tokens().is_empty() || options.response_projection.is_some()
        {
            options.validate_preserved_tokens(
                tokenizer.context("preserved_tokens requires a declared package tokenizer")?,
            )?;
        }

        let observer = self.tool_call_observer(
            &request.tool_call_policy,
            &request.request.options,
            text_execution.as_ref(),
        )?;
        let prepared = crate::pipeline::token_policy::prepare_workflow_generation(
            runtime,
            tokenizer,
            request,
            observer,
            allocation_scope,
            text_execution,
        )?;
        #[cfg(feature = "workflow-test-support")]
        let prepared = {
            let mut prepared = prepared;
            prepared.install_test_gate(self.workflow_selection_test_gate.clone());
            prepared
        };
        Ok(prepared)
    }

    fn run_declared_workflow_generation(
        &mut self,
        prepared: crate::pipeline::token_policy::PreparedWorkflowGeneration,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        crate::pipeline::token_policy::run_prepared_workflow_generation(
            &self.workflow,
            self.workflow.package_tokenizer(),
            prepared,
            callback,
        )
    }

    /// Encode a workflow's declared buffered-PCM16 audio output for serving.
    pub fn encode_audio_output(
        &self,
        outputs: &PipelineOutputs,
        output_name: &str,
        format: crate::pipeline::AudioOutputFormat,
    ) -> anyhow::Result<crate::pipeline::EncodedAudio> {
        self.workflow_runtime()
            .encode_audio_output(outputs, output_name, format)
    }

    /// Inspect admitted graph ports, directory, limits and tokenizers.
    /// Execution resources stay private to their owning runtime.
    pub fn models(&self) -> anyhow::Result<&PipelineAssets> {
        self.reject_candidate_tree_raw_workflow_api("Engine::models")?;
        self.reject_dflash_raw_workflow_api("Engine::models")?;
        Ok(&self.workflow_runtime().models().assets)
    }

    pub fn output_for_role<'a>(
        &self,
        outputs: &'a PipelineTensors,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.output_for_role(outputs, role)
    }

    pub fn structured_output_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.structured_output_for_role(outputs, role)
    }

    /// Return the aggregate output or first row-wise output for an exact
    /// declared workflow output name.
    pub fn structured_output_for_name<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        name: &str,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.structured_output_for_name(outputs, name)
    }

    pub fn output_rows_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Vec<(usize, &'a nxrt_model_io::Value)> {
        self.workflow.output_rows_for_role(outputs, role)
    }

    pub fn prepare_workflow_execution(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<crate::pipeline::WorkflowExecutionPlan<'_>> {
        self.reject_candidate_tree_raw_workflow_api("Engine::prepare_workflow_execution")?;
        self.reject_dflash_raw_workflow_api("Engine::prepare_workflow_execution")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime().prepare_workflow_execution(request)
    }

    fn apply_pipeline_request_defaults(
        &self,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineGenerateRequest> {
        if let Some(prepared) = &self._prepared_model {
            prepared.admit_image_request(&mut request)?;
        }
        self.apply_eos_defaults(&mut request.request.options)?;
        Ok(request)
    }

    /// Group request-local component inputs under the package's symbol-keyed
    /// capacity contract.
    ///
    /// Input maps are keyed by component port name. This performs ownership,
    /// uniformity, padding-aware footprint, and budget admission only; a backend
    /// packer still owns materializing the grouped payload allocation.
    pub fn group_workflow_component_inputs(
        &self,
        component: &str,
        requests: &[(crate::config::SessionId, &PipelineTensors)],
    ) -> anyhow::Result<Vec<nxrt_scheduler::AdmittedBatch>> {
        self.workflow_runtime()
            .group_component_batch_inputs(component, requests)
    }

    pub fn workflow_performance_diagnostic(&self) -> WorkflowPerformanceDiagnostic {
        WorkflowRuntime::workflow_performance_diagnostic(&self.workflow)
    }

    /// Committed cursor for one workflow effect domain in a session.
    pub fn workflow_session_effect_cursor(&self, session_id: &str, effect: &str) -> Option<u64> {
        self.workflow_runtime()
            .session_effect_cursor(session_id, effect)
    }

    pub fn adapter_lifecycle_diagnostic(&self) -> crate::pipeline::AdapterLifecycleDiagnostic {
        if let Some(adapters) = &self.native_adapters {
            return adapters.diagnostic();
        }
        WorkflowRuntime::adapter_lifecycle_diagnostic(&self.workflow)
    }

    /// Effective runtime ceiling on simultaneously resident adapters in the LRU cache.
    pub fn adapter_cache_max_entries(&self) -> usize {
        if let Some(adapters) = &self.native_adapters {
            return adapters.max_entries();
        }
        WorkflowRuntime::adapter_cache_max_entries(&self.workflow)
    }

    /// Restore a complete local workflow cut, including its generated-token
    /// count when the target is an Engine-managed session.
    pub fn restore_workflow_session_checkpoint(
        &mut self,
        session_id: &str,
        checkpoint: &crate::pipeline::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<()> {
        self.restore_workflow_checkpoint_turn(session_id, checkpoint)
            .map(drop)
    }

    pub(super) fn restore_workflow_checkpoint_turn(
        &mut self,
        session_id: &str,
        checkpoint: &crate::pipeline::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<crate::pipeline::SessionTurnVersion> {
        anyhow::ensure!(
            !self.holds_decode_core(),
            "a workflow checkpoint cannot restore a Native decoder session, use restore_native_session_checkpoint"
        );
        let count =
            canonical_session_id(session_id).and_then(|id| self.workflow_sessions.get_mut(&id));
        let turn = self
            .workflow
            .restore_session_checkpoint(session_id, checkpoint)?;
        if let Some(count) = count {
            *count = checkpoint.counted_tokens;
        }
        Ok(turn)
    }

    /// Release an application-named workflow. For a registered handle use
    /// [`Engine::reset_session`] to start over or [`Engine::close_session`] to retire it.
    pub fn forget_workflow_session(&mut self, session_id: &str) -> anyhow::Result<()> {
        if let Some(id) = self.registered_workflow_owner(session_id) {
            anyhow::bail!(
                "workflow session {session_id:?} is registered with the engine, use close_session({id}) to release its handle and state together or reset_session({id}) to keep the handle"
            );
        }
        self.workflow_runtime().forget_session(session_id)
    }

    /// Capture a workflow session checkpoint.
    pub fn checkpoint_workflow_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<crate::pipeline::WorkflowSessionCheckpoint> {
        anyhow::ensure!(
            !self.holds_decode_core(),
            "a workflow checkpoint cannot capture a Native decoder session, use checkpoint_native_session"
        );
        let mut cut = self.workflow_runtime().checkpoint_session(session_id)?;
        if let Some(count) =
            canonical_session_id(session_id).and_then(|id| self.workflow_sessions.get(&id))
        {
            cut.counted_tokens = *count;
        }
        Ok(cut)
    }

    /// Rewind a Native workflow's replayed decoder history while retaining
    /// its committed encoder source and frames.
    pub fn rewind_workflow_session_decoder(
        &mut self,
        session_id: &str,
        position: crate::SessionPosition,
    ) -> anyhow::Result<()> {
        self.workflow_runtime()
            .rewind_encoder_session_decoder(session_id, position.get())
    }

    /// The package's speculative compatibility contract, when it declares one.
    pub fn speculative_contract(&self) -> Option<&nxrt_metadata::SpeculativeContract> {
        Some(&*self.workflow).and_then(WorkflowRuntime::speculative_contract)
    }

    pub fn dflash_diagnostic(&self) -> Option<crate::pipeline::speculative::DFlashDiagnostic> {
        self.workflow_runtime().dflash_diagnostic()
    }

    pub fn candidate_tree_diagnostic(
        &self,
    ) -> Option<crate::pipeline::speculative::CandidateTreeDiagnostic> {
        self.workflow_runtime().candidate_tree_diagnostic()
    }

    pub fn take_candidate_tree_block_traces(
        &mut self,
    ) -> Vec<crate::pipeline::speculative::CandidateTreeBlockTrace> {
        self.workflow_runtime_mut()
            .take_candidate_tree_block_traces()
    }

    /// Take execution evidence from the last committed DFlash turn.
    ///
    /// Aborted turns publish no traces, matching state, output, and contract
    /// execution visibility.
    pub fn take_dflash_block_traces(
        &mut self,
    ) -> Vec<crate::pipeline::speculative::DFlashBlockTrace> {
        self.workflow_runtime_mut().take_dflash_block_traces()
    }

    /// Draft against one intact [retained pass](Self::run_pipeline_retained)
    /// from this workflow. Supply both tokens from that same context. Later
    /// turns in any session do not supply missing state for this proposal.
    pub fn propose_chained(
        &self,
        run: &RetainedWorkflowPass,
        options: crate::pipeline::speculative::ChainedProposalOptions,
    ) -> anyhow::Result<crate::pipeline::speculative::ChainedProposal> {
        self.workflow_runtime().propose_chained(run, options)
    }

    /// Bind the sampler snapshot from before the next draw to a retained,
    /// anonymous dense prefix. The snapshot must clone independently. Use
    /// `()` for greedy generation. Reuse the result for retries or branches.
    pub fn chained_prefix<S>(
        &self,
        pass: RetainedWorkflowPass,
        selection: S,
    ) -> anyhow::Result<ChainedPrefix<S>> {
        self.workflow_runtime()
            .chained_prefix(pass, std::rc::Rc::new(selection))
    }

    /// Verify a single-row dense suffix, including the guaranteed first token
    /// in `width`. Leave tokens and KV to the engine. Supply positions, mask
    /// and auxiliary inputs for an anonymous invocation without overrides.
    ///
    /// The selector advances a private clone of the prefix policy once
    /// per committed token, stopping at the first mismatch or the bonus.
    /// Keep external side effects and shared mutable state out of selection.
    /// Failure leaves the prefix and policy at their original cut.
    pub fn verify_chained_block<S: Clone>(
        &mut self,
        prefix: &ChainedPrefix<S>,
        width: usize,
        request: PipelineGenerateRequest,
        select: impl Fn(&mut S, ChainedPrediction<'_>) -> anyhow::Result<i64>,
    ) -> anyhow::Result<VerifiedChainedBlock<S>> {
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime_mut()
            .verify_chained_block(prefix, width, request, select)
    }

    /// Evaluate the pending prediction once, without drawing another token.
    /// Bind one position at the block's materialized length. A failed call
    /// leaves the block available for retry without a new verification.
    pub fn resume_chained_block<S>(
        &mut self,
        block: &VerifiedChainedBlock<S>,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<ChainedPrefix<S>> {
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime_mut()
            .resume_chained_block(block, request)
    }

    pub fn accept_chained_proposal(
        &self,
        proposal: &crate::pipeline::speculative::ChainedProposal,
        target_tokens: &[i64],
    ) -> anyhow::Result<crate::pipeline::speculative::ProposalAcceptance> {
        self.workflow_runtime()
            .accept_chained_proposal(proposal, target_tokens)
    }

    /// Extract the declared rollback cells from a [retained verification
    /// pass](Self::run_pipeline_retained), keyed by cell name. Use the engine
    /// that ran it. This consumes the pass even on error and leaves the live
    /// session alone. Only complete append histories
    /// support [dense prefix recovery](Self::rollback_speculative_state).
    pub fn speculative_rollback_state(
        &self,
        run: RetainedWorkflowPass,
    ) -> anyhow::Result<PipelineTensors> {
        self.workflow_runtime().speculative_rollback_state(run)
    }

    /// Recover a common prefix of complete, zero-based append histories
    /// from one verified pass. Other cells stay untouched. An error leaves
    /// all supplied tensors unchanged. A trimmed or ring-buffer history
    /// needs an exact recovery plan from its owner.
    pub fn rollback_speculative_state(
        &self,
        state: &mut PipelineTensors,
        length: usize,
    ) -> anyhow::Result<()> {
        self.workflow_runtime()
            .rollback_speculative_state(state, length)
    }

    /// The declared token-embedding table, as the proposer consumes it.
    ///
    /// Takes the whole [`nxrt_metadata::TokenEmbeddingSource`] rather
    /// than a name pair because the declared normalizer is part of what the
    /// table *is*: a caller holding only `(component, table)` cannot say
    /// whether the rows it gets are the ones a proposer must be fed.
    pub fn embedding_table(
        &self,
        source: &nxrt_metadata::TokenEmbeddingSource,
    ) -> anyhow::Result<crate::pipeline::speculative::EmbeddingTable> {
        self.workflow_runtime().embedding_table(source)
    }

    /// How many times this runtime read an embedding table out of an artifact.
    ///
    /// A declared `[vocab, hidden]` table is loaded — and, on a device,
    /// uploaded — once for the runtime's life. Re-reading it per proposal is
    /// correct and, at a real vocabulary, costs more than the proposal it
    /// feeds, so the cache is a contract rather than an optimization and this
    /// is what holds it.
    pub fn embedding_table_loads(&self) -> u64 {
        self.workflow.embedding_table_loads()
    }

    /// Native component invocations performed by this package's workflow, or
    /// `None` when it is not running the native backend.
    pub fn native_component_run_count(&self) -> Option<u64> {
        Some(&*self.workflow).and_then(WorkflowRuntime::native_component_run_count)
    }

    pub fn native_device_residency_counts(&self) -> Option<(u64, u64)> {
        Some(&*self.workflow).and_then(WorkflowRuntime::native_device_residency_counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::WorkflowExecutionAdmission;
    use nxrt_scheduler::{ModelKvConfig, ResourceLimits};

    #[test]
    fn native_workflow_keeps_assets_without_reference_sessions() -> anyhow::Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/static_cache");
        let engine = Engine::from_dir(&root, crate::EngineConfig::default())?;
        let models = engine.workflow_runtime().models();
        assert!(models.sessions.is_empty());
        assert!(std::ptr::eq(engine.models()?, models.assets.as_ref()));
        assert!(!engine.models()?.graph_io_metadata.is_empty());
        Ok(())
    }

    #[test]
    fn reference_workflow_builds_component_sessions() -> anyhow::Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/static_cache");
        let engine = Engine::from_dir(
            &root,
            crate::EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?;
        assert!(!engine.workflow_runtime().models().sessions.is_empty());
        Ok(())
    }

    fn refused_engine() -> anyhow::Result<Engine> {
        let mut runtime = crate::pipeline::generation::test_decoder_runtime()?;
        runtime.set_execution_admission_for_test(WorkflowExecutionAdmission::DFlashUnavailable {
            version: "1".to_string(),
        });
        let governor = crate::engine::EngineResourceGovernor::new(
            ResourceLimits::default(),
            false,
            ModelKvConfig::known(1, 1),
            0,
        )?;
        Engine::from_workflow(runtime, governor, None).map(|engine| *engine)
    }

    fn request() -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(crate::GenerateRequest::new(
            crate::GeneratePrompt::TokenIds(vec![1]),
        ))
    }

    fn assert_dflash_refusal(error: anyhow::Error) {
        let capability =
            crate::engine::package_execution_error(&error).expect("refusal stays typed");
        assert!(matches!(
            capability,
            crate::engine::PackageExecutionError::DFlashExecutionUnavailable {
                ref version,
            } if version == "1"
        ));
    }

    #[test]
    fn every_engine_execution_family_consumes_the_canonical_admission() -> anyhow::Result<()> {
        let mut engine = refused_engine()?;
        let before_runs = engine.workflow_performance_diagnostic().runs;
        let before_sessions = engine.native_sessions.len();
        let before_outputs = engine.workflow.output_publication_state_for_test();
        let mut admitted = false;
        let mut published = false;
        let mut on_admitted = || admitted = true;
        let mut on_token = |_| {
            published = true;
            Ok(())
        };

        assert_dflash_refusal(
            engine
                .generate_with_callbacks(
                    crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![1])),
                    Some(&mut on_admitted),
                    Some(&mut on_token),
                )
                .expect_err("plain generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .generate_in_session_with_callback(
                    1,
                    crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![1])),
                    Some(&mut on_token),
                )
                .expect_err("session generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .generate_with_pipeline_callbacks(
                    request(),
                    Some(&mut on_admitted),
                    Some(&mut on_token),
                )
                .expect_err("pipeline generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline(request())
                .err()
                .expect("run_pipeline must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline_outputs(request())
                .err()
                .expect("run_pipeline_outputs must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline_retained(request())
                .err()
                .expect("retained execution must refuse"),
        );
        let prepared = engine.prepare_pipeline(request());
        assert_dflash_refusal(prepared.err().expect("prepare_pipeline must refuse"));
        let prepared = engine.prepare_workflow_execution(request());
        assert_dflash_refusal(
            prepared
                .err()
                .expect("prepare_workflow_execution must refuse"),
        );
        assert!(
            !admitted,
            "refusal must precede scheduler admission callback"
        );
        assert!(!published, "refusal must precede output callback");
        assert_eq!(engine.native_sessions.len(), before_sessions);
        assert_eq!(engine.workflow_performance_diagnostic().runs, before_runs);
        assert_eq!(
            engine.workflow.output_publication_state_for_test(),
            before_outputs,
            "DFlash refusal must precede S4 output stream/transaction creation"
        );
        Ok(())
    }
}

/// Resolve direct public SSA edges to decoder ports. A workflow requiring
/// preprocessing keeps its interpreter; no public input is silently dropped.
fn native_request_input_ports(
    workflow: &nxrt_metadata::WorkflowSpec,
    supplied: &[&str],
) -> anyhow::Result<Option<std::collections::BTreeMap<String, Vec<String>>>> {
    use nxrt_metadata::{WorkflowInputSource, WorkflowStep};
    use std::collections::{BTreeMap, BTreeSet};
    let classification = nxrt_metadata::classify_workflow(workflow);
    let Some(decoder) = classification.contracted_single_decoder() else {
        return Ok(None);
    };
    fn collect<'a>(
        steps: &'a [WorkflowStep],
        decoder: &str,
        out: &mut Vec<&'a BTreeMap<String, String>>,
    ) {
        for step in steps {
            match step {
                WorkflowStep::Invoke {
                    component, inputs, ..
                } if component == decoder => out.push(inputs),
                WorkflowStep::Sequence { steps } => collect(steps, decoder, out),
                WorkflowStep::Loop { setup, steps, .. } => {
                    collect(setup, decoder, out);
                    collect(steps, decoder, out);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for case in cases.values().chain(default.as_deref()) {
                        collect(std::slice::from_ref(case), decoder, out);
                    }
                }
                _ => {}
            }
        }
    }
    fn observed_outside_decoder(steps: &[WorkflowStep], decoder: &str, endpoint: &str) -> bool {
        steps.iter().any(|step| match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } => component != decoder && inputs.values().any(|source| source == endpoint),
            WorkflowStep::Sequence { steps } => observed_outside_decoder(steps, decoder, endpoint),
            WorkflowStep::Loop {
                setup,
                steps,
                continue_when,
                max_iterations,
                carried,
                ..
            } => {
                continue_when == endpoint
                    || max_iterations == endpoint
                    || carried.iter().any(|carry| {
                        carry.initial.as_deref() == Some(endpoint) || carry.next == endpoint
                    })
                    || observed_outside_decoder(setup, decoder, endpoint)
                    || observed_outside_decoder(steps, decoder, endpoint)
            }
            WorkflowStep::Branch {
                predicate,
                cases,
                default,
                ..
            } => {
                predicate == endpoint
                    || cases.values().chain(default.as_deref()).any(|case| {
                        observed_outside_decoder(std::slice::from_ref(case), decoder, endpoint)
                    })
            }
            WorkflowStep::Emit {
                value,
                when,
                valid_length,
                ..
            } => {
                value == endpoint
                    || when.as_deref() == Some(endpoint)
                    || valid_length.as_deref() == Some(endpoint)
            }
        })
    }
    let mut invokes = Vec::new();
    collect(&workflow.steps, decoder, &mut invokes);
    anyhow::ensure!(
        !invokes.is_empty(),
        "contracted decoder '{decoder}' has no explicit invocation; declare its workflow input edges before binding request tensors"
    );
    let mut result = BTreeMap::new();
    let mut occupied = BTreeSet::new();
    for &key in supplied {
        let candidates = workflow.inputs.iter().filter(|(name, input)| {
            matches!(input.source, WorkflowInputSource::Request | WorkflowInputSource::Application { .. })
                && (name.as_str() == key || matches!(&input.source, WorkflowInputSource::Application { name } if name == key))
        }).collect::<Vec<_>>();
        anyhow::ensure!(
            candidates.len() == 1,
            "request tensor '{key}' resolves to {} public workflow inputs for decoder '{decoder}'; use one unambiguous declared request endpoint or application source name",
            candidates.len()
        );
        let (endpoint, _) = candidates[0];
        if observed_outside_decoder(&workflow.steps, decoder, endpoint) {
            return Ok(None); // The interpreter still owns other consumers.
        }
        let mut expected: Option<Vec<String>> = None;
        for invoke in &invokes {
            let ports = invoke
                .iter()
                .filter(|(_, source)| *source == endpoint)
                .map(|(port, _)| port.clone())
                .collect::<Vec<_>>();
            if ports.is_empty() {
                return Ok(None); // A declared intermediate must be computed.
            }
            if let Some(previous) = &expected {
                if previous != &ports {
                    return Ok(None); // Step-varying bindings require interpretation.
                }
            } else {
                expected = Some(ports);
            }
        }
        let ports = expected.expect("nonempty invocation set checked above");
        for port in &ports {
            anyhow::ensure!(
                occupied.insert(port.clone()),
                "multiple supplied request tensors bind decoder '{decoder}' port '{port}'; supply exactly one name for its public workflow endpoint"
            );
        }
        result.insert(key.to_owned(), ports);
    }
    Ok(Some(result))
}

#[cfg(test)]
mod native_request_mapping_tests {
    use super::native_request_input_ports;
    use nxrt_metadata::{WorkflowInputSource, WorkflowSpec, WorkflowStep};
    fn workflow() -> WorkflowSpec {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        nxrt_model_io::PipelineModelDirectory::load_if_declared(
            path,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .unwrap()
        .spec
        .workflow
    }
    fn invoke(workflow: &mut WorkflowSpec) -> &mut std::collections::BTreeMap<String, String> {
        let WorkflowStep::Loop { steps, .. } = &mut workflow.steps[0] else {
            panic!("fixture loop")
        };
        let step = steps.iter_mut().find(|step| matches!(step, WorkflowStep::Invoke { component, .. } if component == "decoder")).unwrap();
        let WorkflowStep::Invoke { inputs, .. } = step else {
            unreachable!()
        };
        inputs
    }
    #[test]
    fn explicit_media_edge_resolves_port_and_application_alias_without_name_guessing() {
        let mut workflow = workflow();
        let map = native_request_input_ports(&workflow, &["request.audio_features"])
            .unwrap()
            .unwrap();
        assert_eq!(map["request.audio_features"], ["audio_features"]);
        let input = workflow.inputs.remove("request.audio_features").unwrap();
        workflow.inputs.insert("declared.endpoint".into(), input);
        workflow.inputs.get_mut("declared.endpoint").unwrap().source =
            WorkflowInputSource::Application {
                name: "external.waveform".into(),
            };
        invoke(&mut workflow).insert("audio_features".into(), "declared.endpoint".into());
        let map = native_request_input_ports(&workflow, &["external.waveform"])
            .unwrap()
            .unwrap();
        assert_eq!(map["external.waveform"], ["audio_features"]);
        assert!(
            native_request_input_ports(&workflow, &["audio_features"])
                .unwrap_err()
                .to_string()
                .contains("unambiguous declared request endpoint")
        );
    }
    #[test]
    fn alias_duplicates_refuse_and_computed_media_keeps_workflow_execution() {
        let mut workflow = workflow();
        workflow
            .inputs
            .get_mut("request.audio_features")
            .unwrap()
            .source = WorkflowInputSource::Application {
            name: "waveform".into(),
        };
        let error = native_request_input_ports(&workflow, &["request.audio_features", "waveform"])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("multiple supplied") && error.contains("audio_features"),
            "{error}"
        );
        invoke(&mut workflow).insert("audio_features".into(), "computed.features".into());
        assert!(
            native_request_input_ports(&workflow, &["waveform"])
                .unwrap()
                .is_none()
        );
    }
}
#[cfg(test)]
mod audio_kv_detector_tests {
    #[test]
    fn actual_native_audio_fixture_detects_wrong_conditioned_past_and_reset_matches_fresh() {
        use crate::NativeDecodeDevice;
        use crate::native_decode::NativeDecodeSession;
        use nxrt_session::Tensor;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("inference_metadata.yaml")).unwrap())
                .unwrap();
        let shape: Vec<usize> = metadata["pipeline"]["workflow"]["inputs"]["request.audio_features"]["contract"]["shape"].as_array().unwrap().iter().map(|v|usize::try_from(v.as_u64().unwrap()).unwrap()).collect();
        let tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
        let id = |word: &str| {
            u32::try_from(tokenizer["model"]["vocab"][word].as_u64().unwrap()).unwrap()
        };
        let prompt = [id("hello"), id("tok22")];
        let values = |level| {
            vec![(
                "audio_features".to_owned(),
                Tensor::from_f32(&shape, &vec![level; shape.iter().product()]).unwrap(),
            )]
        };
        let choose = |mut logits: crate::logits_batch::LogitsBatch| {
            let row = logits.row_mut(0).unwrap();
            u32::try_from(
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0,
            )
            .unwrap()
        };
        let mut native = NativeDecodeSession::load_with_resolved_io(
            root.join("model.onnx.textproto"),
            NativeDecodeDevice::Cpu,
        )
        .unwrap();
        assert_eq!(
            choose(
                native
                    .decode_with_step_inputs(&prompt, 0, &values(-20.0))
                    .unwrap()
            ),
            id("world")
        );
        // Per-step inputs intentionally retain the prior KV, unlike a fresh
        // request-static scope. This is the detector's actual Native control.
        assert_eq!(
            choose(
                native
                    .decode_with_step_inputs(&[id("hello")], prompt.len(), &values(0.0))
                    .unwrap()
            ),
            id("tok21")
        );
        native.reset().unwrap();
        let reset = native
            .decode_with_step_inputs(&prompt, 0, &values(0.0))
            .unwrap();
        assert_eq!(choose(reset), id("hello"));
        let mut fresh = NativeDecodeSession::load_with_resolved_io(
            root.join("model.onnx.textproto"),
            NativeDecodeDevice::Cpu,
        )
        .unwrap();
        assert_eq!(
            choose(
                fresh
                    .decode_with_step_inputs(&prompt, 0, &values(0.0))
                    .unwrap()
            ),
            id("hello")
        );
    }
}

impl Engine {
    pub(crate) fn run_decision_program_outputs(
        &mut self,
        contract: &nxrt_metadata::decision::DecisionContract,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        let Some(name) = contract.workflow() else {
            return self.run_pipeline_outputs(request);
        };
        self.reject_candidate_tree_raw_workflow_api("decision named workflow")?;
        self.reject_dflash_raw_workflow_api("decision named workflow")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow.run_named_program_outputs(name, request)
    }
}
