use super::*;

impl Engine {
    /// Why this engine must use isolated generation rather than a shared
    /// live-row forward.
    ///
    /// This is deliberately an eligibility check rather than package
    /// validation.  The workflow remains executable when the selected backend
    /// cannot share its forward, when the graph shape is unsuitable for the
    /// specialized runner, or when its declared loop has no compactable
    /// row-major form.
    pub(super) fn shared_batch_ineligible_reason(&self) -> Option<String> {
        if !self.holds_decode_core() {
            return Some(
                "the declared workflow has no fused decode executor that can issue a shared \
                 live-row forward"
                    .to_string(),
            );
        }
        if let Err(error) =
            crate::pipeline::validate_generation_workflow(self.workflow.workflow_spec())
        {
            return Some(format!(
                "the declared generation loop is not eligible for the specialized shared \
                 live-row executor: {error:#}"
            ));
        }
        if self.workflow.workflow_spec().inputs.values().any(|input| {
            matches!(
                 &input.role,
                 nxrt_metadata::SemanticInputRole::Runtime { role, .. }
                     if *role == nxrt_metadata::RuntimeInputRole::RowSelection
            )
        }) {
            return Some(
                "the declared workflow supplies a positional row plan, but the specialized \
                  shared decoder cannot apply that plan atomically to backend KV state, request \
                  values, semantic state, effects, RNG, and output ownership; use isolated \
                  workflow execution"
                    .to_string(),
            );
        }
        let capability = self.batching_capability();
        (!capability.supports_batching()).then(|| capability.reason().to_string())
    }

    /// Execute each request through the ordinary single-request path.
    ///
    /// Formation, row placement, and shared-forward support are optimization
    /// concerns.  This is therefore the only fallback: it preserves the normal
    /// scheduler admission, request-local state, callbacks, EOS handling, and
    /// result order without inventing a second isolated token policy.
    pub(super) fn run_isolated_batch(
        &mut self,
        requests: Vec<GenerateRequest>,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        requests
            .into_iter()
            .enumerate()
            .map(|(index, request)| {
                self.generate(request)
                    .with_context(|| format!("isolated batch request {index}"))
            })
            .collect()
    }

    /// Refuse a package whose declared workflow the batched routes cannot run.
    ///
    /// Batching advances N rows through *one* decoder forward pass, so it needs
    /// a package whose declared graph is that decoder and whose stop policy is
    /// the runtime's. A package that declares an in-graph sampler or several
    /// components has a loop of its own shape, and the row-major batch would be
    /// executing something other than what it declared.
    ///
    /// Checked at the routes' single admission point, before a slot is taken.
    pub(super) fn assert_batched_generation_declared(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.holds_decode_core(),
            "batched generation runs N rows through one decoder forward pass, which requires the \
             package's declared decode step to be one this runtime has a fused executor for; \
             this package declares a workflow whose components the interpreter invokes \
             individually, so its declared loop is not a row-major batch"
        );
        crate::pipeline::validate_generation_workflow(self.workflow.workflow_spec())
    }
    /// Generate a fixed batch of independent requests.
    ///
    /// A fixed batch and a continuously backfilled one are the *same* iteration
    /// algorithm with different admission: N rows advance through one shared
    /// forward pass, each row keeps its own processor chain, sampling options,
    /// stop conditions and context limit, and a finished row stops being
    /// sampled. So this runs the same authored body — the one whose node
    /// declares `onnx-genai.continuous-batch` — through the same executor,
    /// admitting every request up front and never backfilling.
    ///
    /// Reserve one physical row per request, including prompts which
    /// already fill the context and finish at submission.
    pub fn generate_batched_static(
        &mut self,
        requests: Vec<GenerateRequest>,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let max_batch = requests.len();
        self.run_continuous_batch(requests, max_batch)
    }

    /// Report the width supported by the loaded Native session.
    pub fn batching_capability(&self) -> BatchingCapability {
        if let Some(batch) = self
            .native_session
            .as_ref()
            .map(crate::native_decode::NativeDecodeSession::native_decode_batch)
            .filter(|&batch| batch >= 2)
        {
            return BatchingCapability {
                max_concurrent_sequences: Some(batch),
                reason: format!(
                    "the native CUDA persistent decode session is pinned to batch {batch}: \
                         the continuous-batch manager advances up to {batch} sequences per fused \
                         forward (NXRT_NATIVE_DECODE_BATCH)"
                ),
            };
        }
        if let Some(batch) = self
            .native_session
            .as_ref()
            .map(crate::native_decode::NativeDecodeSession::slot_continuous_batch_limit)
            .filter(|&batch| batch >= 2)
        {
            return BatchingCapability {
                max_concurrent_sequences: Some(batch),
                reason: format!(
                    "the native decoder supports multi-slot interleaved continuous batching \
                         with chunked prefill and decode-repay pacing for up to {batch} \
                         concurrent sequences (--max-batch {batch})"
                ),
            };
        }
        BatchingCapability {
            max_concurrent_sequences: Some(1),
            reason: "the native decoder has no multiple-slot or persistent device batch configured; use a supported decoder with --max-batch >= 2".to_string(),
        }
    }

    /// Borrow the Native session exclusively for the lifetime of the batch.
    pub fn continuous_batch_manager(
        &mut self,
        max_batch: usize,
    ) -> anyhow::Result<ContinuousBatchManager<'_>> {
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        // The single admission point for both continuous-batch entry points, so
        // the precondition is checked once, here, rather than once per caller
        // where a new caller could forget it.
        self.assert_batched_generation_declared()?;
        let allocation_scope = self.processor_allocation_scope()?;
        // The authored document this batch iterates. Built before the session
        // borrows below because it is read from the package's declared
        // workflow, which the manager cannot reach once it holds a mutable
        // borrow of the decode session.
        let runtime = self
            .workflow
            .iteration_runtime(IterationPolicy::ContinuousBatch)?;
        // Resolved before the session borrows below, and from the same source
        // the single-row path uses: the manager cannot reach the package's
        // workflow once it holds a mutable session borrow.
        let end_tokens = self.default_end_token_policy()?;
        let metadata_max_context = self
            .metadata
            .model
            .as_ref()
            .and_then(|model| model.max_sequence_length);
        let use_slot_batch = self
            .native_session
            .as_ref()
            .is_some_and(|s| s.native_decode_batch() < 2 && s.slot_continuous_batch_limit() >= 2);
        if use_slot_batch && !self.batching_capability().allows(max_batch) {
            anyhow::bail!(
                "requested width {max_batch} exceeds the Native slot limit; {}",
                self.batching_capability().reason()
            );
        }
        let recurrent = use_slot_batch
            && self
                .native_session
                .as_ref()
                .is_some_and(|s| s.has_recurrent_state());
        let allow_prefixes = (recurrent || (use_slot_batch && self.tiered_prefix_store.is_some()))
            && self.can_share_native_prefix()?;
        if use_slot_batch && self.native_active_session.is_some() {
            // Preserve any active conversation's materialized boundary
            // before multi-slot batching resets the shared decoder.
            self.retain_active_native_owner()?;
            self.native_active_session = None;
        }
        let tokenizer = self.tokenizer.as_ref().context(
            "continuous batching requires a tokenizer, which this package does not declare",
        )?;
        let session = self.native_session.as_mut().context(
            "continuous batching on the native backend requires an engine-owned native \
                 decode session; none is loaded",
        )?;
        let decode: Box<dyn BatchedDecodeSession<'_> + '_> = if use_slot_batch {
            let prefixes = allow_prefixes.then(|| SlotPrefixes {
                store: self.tiered_prefix_store.clone(),
                identity: self.tiered_prefix_identity,
                memory: self.governor.memory().clone(),
                recurrent,
                radix: &mut self.prefix_cache,
                stats: &mut self.native_recurrent_prefix_stats,
                rows: (0..max_batch).map(|_| None).collect(),
            });
            Box::new(NativeSlotBatchedDecodeSession::new(
                session, max_batch, prefixes,
            )?)
        } else {
            Box::new(NativeBatchedDecodeSession::new(session, max_batch)?)
        };
        ContinuousBatchManager::new(
            decode,
            tokenizer,
            end_tokens,
            metadata_max_context,
            self.metadata
                .model
                .as_ref()
                .and_then(|model| model.vocab_size)
                .map(usize::try_from)
                .transpose()
                .context("declared batch output vocabulary is not addressable")?,
            max_batch,
            runtime,
            allocation_scope,
        )
    }

    /// Run requests to completion through a dynamic continuous batch.
    pub fn run_continuous_batch(
        &mut self,
        requests: Vec<GenerateRequest>,
        max_batch: usize,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        if let Some(reason) = self.shared_batch_ineligible_reason() {
            tracing::debug!(%reason, "declining shared live-row batching; using isolated execution");
            return self.run_isolated_batch(requests);
        }
        // Constructing a shared session only allocates its private execution
        // resources.  If a backend rejects its shape, capture, or binding ABI
        // here, nothing request-visible has run yet and isolation remains
        // correct.  Errors after construction are never retried in isolation:
        // a forward may already have changed state or published output.
        let fallback_requests = requests.clone();
        let expected_results = requests.len();
        let manager_result = self.continuous_batch_manager(max_batch);
        if let Err(error) = &manager_result {
            tracing::debug!(
                %error,
                "shared live-row setup declined; using isolated execution"
            );
        }
        if manager_result.is_err() {
            drop(manager_result);
            return self.run_isolated_batch(fallback_requests);
        }
        let mut manager = manager_result.expect("checked shared manager construction");
        let mut results = vec![None; expected_results];
        for request in requests {
            manager.submit(request)?;
            collect_finished_events(manager.poll(), &mut results)?;
        }
        while results.iter().any(|result| result.is_none()) {
            if !manager.has_pending_work() {
                break;
            }
            manager.step()?;
            collect_finished_events(manager.poll(), &mut results)?;
        }
        manager.drain()?;
        collect_batch_results(results)
    }

    /// Run requests to completion through a continuous batch whose formation is
    /// driven by the [`Scheduler`], rather than by the manager's greedy
    /// self-admission.
    ///
    /// This is the engine-serving counterpart to [`Self::run_continuous_batch`]:
    /// instead of self-admitting every arrival, each iteration the scheduler
    /// decides which waiting requests are *eligible* to enter the batch — FCFS
    /// order gated by the shared KV byte budget and total-token ceiling — and
    /// only those requests are handed to the batch. Physical concurrency is
    /// bounded by the manager's `max_batch` decode rows, which run one *shared*
    /// batched forward pass per iteration; finished rows are backfilled from the
    /// admitted set so the batch stays continuously occupied.
    ///
    /// Because a request's tokens never depend on which rows share its batch,
    /// the per-request output is byte-identical to running each request on its
    /// own (`Engine::generate`) and to the greedy [`Self::run_continuous_batch`]
    /// — batching here is a throughput optimization, not an output change.
    ///
    /// The scheduler is run with preemption disabled: this batch owns its KV in
    /// the batched decode session's physical rows, which cannot be swapped out
    /// and resumed in place, so mid-flight eviction/swap of a running row is
    /// deferred (tracked with session-level continuous batching). Byte-budget
    /// admission still holds because each row reserves its worst-case footprint
    /// up front.
    pub fn run_continuous_batch_scheduled(
        &mut self,
        requests: Vec<GenerateRequest>,
        max_batch: usize,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        if let Some(reason) = self.shared_batch_ineligible_reason() {
            tracing::debug!(%reason, "declining scheduled shared live-row batching; using isolated execution");
            return self.run_isolated_batch(requests);
        }
        let fallback_requests = requests.clone();
        let expected_results = requests.len();

        // Tokenize every prompt up front so the scheduler and the batch manager
        // agree on the exact prompt length, and feed the manager token ids so no
        // re-tokenization can drift between the two.
        let mut prepared = Vec::with_capacity(expected_results);
        let mut token_requests = Vec::with_capacity(expected_results);
        for mut request in requests {
            let prompt_tokens = match &request.prompt {
                GeneratePrompt::TokenIds(tokens) => tokens.clone(),
                GeneratePrompt::TokenRows(_) => {
                    anyhow::bail!("multi-row prompts are supported only by workflow pipelines")
                }
                GeneratePrompt::Text(text) => self
                    .require_tokenizer()?
                    .encode(text)
                    .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))?,
            };
            prepared.push((prompt_tokens.len(), request.options.max_new_tokens));
            request.prompt = GeneratePrompt::TokenIds(prompt_tokens);
            token_requests.push(request);
        }

        // A dedicated FCFS scheduler governs admission for this batch. Physical
        // concurrency is enforced by the manager's `max_batch` decode rows, so
        // the scheduler's own batch-size cap is opened up to the request count:
        // its role here is admission *eligibility* — ordering plus the shared
        // token/byte budget — not row count. Preemption is disabled because this
        // batch owns its KV in the decode session's physical rows, which cannot
        // be swapped out and resumed in place.
        let mut scheduler_config = self.scheduler.config().clone();
        scheduler_config.max_batch_size = expected_results.max(max_batch);
        scheduler_config.preemption_policy = PreemptionPolicy::Disabled;
        scheduler_config.priority_policy = PriorityPolicy::Fcfs;
        let mut scheduler = Scheduler::new(scheduler_config);

        // Every request waits in the scheduler keyed by its result index. Each
        // iteration the scheduler decides which waiting requests are eligible to
        // admit (subject to the token/byte budget); those — and only those — are
        // submitted into the manager, whose greedy `step()` then keeps its
        // physical rows continuously occupied via same-step backfill. Because the
        // eligible set is fed to the manager as spare queue entries (never fewer
        // rows than the manager can fill), the decode path is byte-identical to
        // `run_continuous_batch`; the scheduler simply gates which requests are
        // allowed into the batch.
        for (index, (prompt_len, max_new_tokens)) in prepared.iter().enumerate() {
            scheduler.enqueue_generate_request(
                index as u64,
                *prompt_len,
                (*max_new_tokens).max(1),
                Priority::Normal,
            );
        }

        let manager_result = self.continuous_batch_manager(max_batch);
        if let Err(error) = &manager_result {
            tracing::debug!(
                %error,
                "scheduled shared live-row setup declined; using isolated execution"
            );
        }
        if manager_result.is_err() {
            drop(manager_result);
            return self.run_isolated_batch(fallback_requests);
        }
        let mut manager = manager_result.expect("checked shared manager construction");
        let mut results = vec![None; expected_results];
        let mut pending_requests: Vec<Option<GenerateRequest>> =
            token_requests.into_iter().map(Some).collect();
        // Manager handle id -> original result index (handles are minted lazily
        // as requests are admitted, so this preserves the caller's ordering).
        let mut handle_to_index: HashMap<usize, usize> = HashMap::new();

        while results.iter().any(|result| result.is_none()) {
            let decision = scheduler.schedule();
            let admitted_this_iter = decision.prefill.len();
            for seq_id in &decision.prefill {
                let index = *seq_id as usize;
                let request = pending_requests[index]
                    .take()
                    .with_context(|| format!("request {index} admitted twice"))?;
                let handle = manager.submit(request)?;
                handle_to_index.insert(handle.id, index);
            }

            // Progress guard: if nothing is running and the scheduler admitted
            // nothing this iteration, the batch cannot make progress (e.g. the
            // token budget is too small to fit even one queued request).
            if admitted_this_iter == 0 && manager.active_len() == 0 && !manager.has_pending_work() {
                if scheduler.waiting_count() > 0 {
                    anyhow::bail!(
                        "scheduler-driven continuous batch stalled: {} request(s) queued but none could be admitted (scheduler budget too small for max_batch={max_batch})",
                        scheduler.waiting_count()
                    );
                }
                break;
            }

            manager.step()?;
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Finished { handle, result } => {
                        let index = *handle_to_index.get(&handle.id).with_context(|| {
                            format!("continuous handle {} is unmapped", handle.id)
                        })?;
                        results[index] = Some(result);
                        scheduler.complete(index as u64);
                    }
                    ContinuousBatchEvent::Aborted {
                        handle,
                        outcome,
                        error,
                    } => {
                        let index = *handle_to_index.get(&handle.id).with_context(|| {
                            format!("continuous handle {} is unmapped", handle.id)
                        })?;
                        scheduler.complete(index as u64);
                        anyhow::bail!(
                            "scheduled continuous batch request {index} aborted as \
                             {outcome:?}: {error}"
                        );
                    }
                    ContinuousBatchEvent::Token { .. } => {}
                }
            }
        }
        manager.drain()?;

        collect_batch_results(results)
    }
}

/// The row-major iteration executor, as the interpreter reaches it.
///
/// One node per call, and nothing about the loop: the manager holds the rows,
/// the decode session and the per-row token policy, while the bound, the
/// liveness predicate and the emit stay the authored document's.
impl WorkflowNodeHost for ContinuousBatchManager<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        CONTINUOUS_BATCH_CONTRACTS
    }

    fn execute_contract_node(
        &mut self,
        mut request: WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<bool> {
        match request.contract {
            CONTINUOUS_BATCH_CONTRACT => {
                self.run_batch_node(&mut request)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// The seed one row-scoped serving cell starts a batch pass with.
pub(super) enum RowSeed {
    Flag(bool),
    Count(i64),
}

/// One boolean per physical batch row.
pub(super) fn row_flags(flags: &[bool]) -> anyhow::Result<Value> {
    Value::from_raw_bytes(
        flags.iter().copied().map(u8::from).collect(),
        &[flags.len() as i64],
        DataType::Bool,
    )
    .map_err(Into::into)
}

pub(super) fn collect_finished_events(
    events: Vec<ContinuousBatchEvent>,
    results: &mut [Option<GenerateResult>],
) -> anyhow::Result<()> {
    for event in events {
        match event {
            ContinuousBatchEvent::Finished { handle, result } => {
                let slot = results
                    .get_mut(handle.id)
                    .with_context(|| format!("continuous handle {} is out of range", handle.id))?;
                *slot = Some(result);
            }
            ContinuousBatchEvent::Aborted {
                handle,
                outcome,
                error,
            } => {
                anyhow::bail!(
                    "continuous batch request {} aborted as {outcome:?}: {error}",
                    handle.id
                );
            }
            ContinuousBatchEvent::Token { .. } => {}
        }
    }
    Ok(())
}

/// Move the selected host row out of the per-step logits buffer.
pub(super) fn take_row_logits(
    logits: &mut nxrt_decode::batch::BatchStepLogits,
    row: usize,
    seq_index: usize,
) -> anyhow::Result<Vec<f32>> {
    logits
        .take_row(row, seq_index)
        .map_err(|e| anyhow::anyhow!("Failed to extract row logits: {e}"))
}

/// Bytes copied device→host for one full `f32` logit.
pub(super) const LOGIT_BYTES: u32 = 4;

/// Bytes copied device→host for one device-sampled token id (`u32`).
pub(super) const TOKEN_ID_BYTES: u32 = 4;

/// Sample one row entirely on the device from a device-resident step buffer,
/// returning the selected token id (only 4 bytes cross the bus). Only ever
/// called for the [`nxrt_decode::batch::BatchStepLogits::Device`] variant,
/// which the per-row router selects via [`crate::processors::device_sampling_plan`].
pub(super) fn device_sample_row(
    logits: &mut nxrt_decode::batch::BatchStepLogits,
    row: usize,
    params: &nxrt_ir::sample_logits::DeviceSampleParams,
) -> anyhow::Result<TokenId> {
    match logits {
        nxrt_decode::batch::BatchStepLogits::Device(device) => device
            .sample_row(row, params)
            .map_err(|e| anyhow::anyhow!("Failed to device-sample continuous row {row}: {e}")),
        _ => anyhow::bail!("device_sample_row requires a device-resident logits buffer"),
    }
}

/// Adapts the native CUDA persistent batch decode seams
/// (`NativeDecodeSession::decode_greedy_batch_ragged_logits`,
/// `assign_batch_row`/`deactivate_batch_row`, `active_batch_rows`,
/// `batch_row_len`) to [`BatchedDecodeSession`] so a [`ContinuousBatchManager`]
/// can assign, advance and retire rows without owning the session.
///
/// The per-row host logits the seam already reads back are handed to the manager
/// as [`nxrt_decode::batch::BatchStepLogits::HostRows`], which `take_row`
/// *moves* out — the throughput path pays only its single `[B, 1, vocab]`
/// device→host read, no extra copy. The cumulative cost of that read is exposed
/// through [`nxrt_decode::batch::BatchedDecodeSession::logits_d2h_stats`] so
/// a caller can report the manager's honest D2H cost.
pub(super) struct NativeBatchedDecodeSession<'a> {
    pub(super) session: &'a mut crate::native_decode::NativeDecodeSession,
    pub(super) batch: usize,
    pub(super) max_len: usize,
    pub(super) d2h: nxrt_decode::batch::LogitsD2hStats,
}

impl<'a> NativeBatchedDecodeSession<'a> {
    pub(super) fn new(
        session: &'a mut crate::native_decode::NativeDecodeSession,
        max_batch: usize,
    ) -> anyhow::Result<Self> {
        let batch = session.native_decode_batch();
        if batch < 2 {
            anyhow::bail!(
                "continuous batching on the native backend requires a CUDA persistent decode \
                 session pinned to batch >= 2 (set NXRT_NATIVE_DECODE_BATCH); this session \
                 bound batch {batch}"
            );
        }
        if max_batch != batch {
            anyhow::bail!(
                "native continuous batch max_batch {max_batch} must equal the pinned native \
                 decode batch extent {batch} (set NXRT_NATIVE_DECODE_BATCH={max_batch}); \
                 the manager owns every physical decode row"
            );
        }
        let max_len = session.batch_kv_max_len().context(
            "native continuous batching requires a CUDA decode session with a known KV max_len",
        )?;
        Ok(Self {
            session,
            batch,
            max_len,
            d2h: nxrt_decode::batch::LogitsD2hStats::default(),
        })
    }

    pub(super) fn accumulate_d2h(&mut self, step: &crate::native_decode::RaggedLogitsStep) {
        self.d2h.bytes += step.d2h_bytes as u128;
        self.d2h.time += step.d2h_time;
        self.d2h.steps += 1;
    }
}
