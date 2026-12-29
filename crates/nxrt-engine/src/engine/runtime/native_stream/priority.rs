//! Cooperative priority scheduling at durable Native token boundaries.
use super::*;

pub(super) struct PausedNativeResponse {
    pub(super) version: NativeSessionVersion,
    pub(super) cursor: NativeGenerationCursor,
    pub(super) pending_prefix: Option<PendingNativePrefix>,
    pub(super) budget_cap: Option<GenerationBudgetCap>,
    pub(super) authority: StreamingGenerationControl,
}

enum Work {
    Start(Box<PrioritizedGenerateRequest>),
    Resume(Box<PausedNativeResponse>),
}

impl Engine {
    /// Scheduled requests already hold a byte reservation. Enqueuing a
    /// second copy would compete with the same request and double charge it.
    pub(in crate::engine::runtime) fn admit_native_generation(
        &mut self,
        id: SessionId,
        prompt_len: usize,
        options: &mut GenerateOptions,
        priority: Priority,
    ) -> anyhow::Result<Option<GenerationBudgetCap>> {
        let (limit, cap) = if let Some(limit) = self.scheduler.running_max_tokens(id) {
            (limit, self.scheduler.running_budget_cap(id))
        } else {
            let admitted = self.admit_generate_request_with_scheduler(
                id,
                prompt_len,
                options.max_new_tokens,
                priority,
            )?;
            (admitted.max_tokens, admitted.budget_cap)
        };
        options.max_new_tokens = options.max_new_tokens.min(limit);
        Ok(cap.map(generation_budget_cap))
    }

    pub(in crate::engine::runtime) fn drive_native_arrivals(
        &mut self,
        mut arrivals: Vec<ScheduledGenerateArrival>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        arrivals.sort_by_key(|a| a.arrival_step);
        let mut tickets = Vec::with_capacity(arrivals.len());
        let result = self.schedule_native_arrivals(arrivals, &mut tickets);
        // Includes waiting and swapped requests if any peer failed.
        for ticket in tickets {
            self.scheduler.cancel_request(ticket);
        }
        result
    }

    fn schedule_native_arrivals(
        &mut self,
        arrivals: Vec<ScheduledGenerateArrival>,
        tickets: &mut Vec<u64>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        let mut results = Vec::with_capacity(arrivals.len());
        let mut pending = arrivals.into_iter().peekable();
        let mut active = HashMap::new();
        let mut steps = 0usize;
        while pending.peek().is_some() || !active.is_empty() {
            if active.is_empty()
                && let Some(next) = pending.peek()
            {
                steps = steps.max(next.arrival_step);
            }
            while let Some(arrival) = pending.next_if(|a| a.arrival_step <= steps) {
                let mut job = arrival.request;
                let id = job.session_id;
                anyhow::ensure!(
                    !active.contains_key(&id),
                    "session {id} already has an active priority request"
                );
                self.ensure_native_session_dispatchable(id)?;
                self.resolve_native_speculation_options(&mut job.request.options);
                job.request.options.validate()?;
                // Scheduling only needs a length. Build the actual conversation
                // once, when the job wins admission and starts running.
                let supplied = match &job.request.prompt {
                    GeneratePrompt::TokenIds(tokens) => tokens.len(),
                    prompt => self.tokenize_prompt(prompt)?.len(),
                };
                let prompt_len = sessions::session_prompt_len(
                    self.native_sessions[&id].tokens.len(),
                    supplied,
                    job.request.options.session_prompt_mode,
                )?;
                job.request.options.max_context =
                    self.max_context_for_request(&job.request.options);
                self.apply_generation_context_limit(prompt_len, &mut job.request.options)?;
                tickets.push(self.scheduler.enqueue_generate_request(
                    id,
                    prompt_len,
                    job.request.options.max_new_tokens,
                    job.priority,
                ));
                active.insert(id, Work::Start(Box::new(job)));
            }
            let decision = self.scheduler.schedule();
            let mut progressed = false;
            for &id in decision
                .prefill
                .iter()
                .chain(&decision.swap_in)
                .chain(&decision.decode)
            {
                if decision.preempt.contains(&id) {
                    continue;
                }
                let work = active
                    .remove(&id)
                    .context("scheduled Native session has no pending request")?;
                let mut paused = None;
                let starting = matches!(work, Work::Start(_));
                let result = match work {
                    Work::Start(job) => self.start_priority_response(*job, &mut paused)?,
                    Work::Resume(response) => {
                        self.resume_priority_response(id, *response, &mut paused)?
                    }
                };
                progressed = true;
                if let Some(result) = result {
                    self.scheduler.complete(id);
                    steps = steps.saturating_add(if starting { result.token_ids.len() } else { 1 });
                    results.push(PrioritizedGenerateResult {
                        session_id: id,
                        result,
                    });
                } else {
                    self.scheduler.advance(id);
                    steps = steps.saturating_add(1);
                    active.insert(
                        id,
                        Work::Resume(Box::new(paused.context("missing Native continuation")?)),
                    );
                }
            }
            anyhow::ensure!(
                progressed,
                "scheduler could not admit pending Native requests; reduce the prompt or raise the token and KV budgets"
            );
        }
        Ok(results)
    }

    fn start_priority_response(
        &mut self,
        job: PrioritizedGenerateRequest,
        paused: &mut Option<PausedNativeResponse>,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let PrioritizedGenerateRequest {
            session_id,
            request,
            priority,
        } = job;
        self.admit_stateful_ngram_request(&request.options)?;
        // Only a single-token workflow without request-specific bindings
        // may yield. Atomic proposers retain their ordinary verification path.
        let eligible = match NativeGenerationCursor::validate(&self.workflow) {
            Ok(()) => true,
            Err(error) if error.is::<crate::pipeline::PerTokenCursorIneligible>() => false,
            Err(error) => return Err(error),
        };
        if self.native_adapters.is_some()
            || self.workflow.native_component_run_count().is_some()
            || !matches!(
                request.options.speculative_mode,
                None | Some(SpeculativeMode::None)
            )
            || !eligible
        {
            return self
                .generate_in_session_with_priority(session_id, request, priority)
                .map(Some);
        }
        self.generate_committed_native_stream_with_bound_adapters(
            Some(session_id),
            request,
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            NativeStreamDelivery::Tokens(None),
            Some(paused),
        )
    }

    fn resume_priority_response(
        &mut self,
        id: SessionId,
        mut response: PausedNativeResponse,
        paused: &mut Option<PausedNativeResponse>,
    ) -> anyhow::Result<Option<GenerateResult>> {
        // Another owner may have run while this cursor was parked. Prove
        // the exact published history before admission or any decoder work.
        if response.version.session_id() != id
            || self.native_state_at_version(response.version).is_err()
        {
            response.authority.cancel();
            return Err(SessionVersionConflict { session: id }.into());
        }
        let identity = self.ensure_native_session_dispatchable(id)?;
        let target = NativeSessionTarget::Conversation(id);
        let next = self.next_native_commit_version(id)?;
        let history = self.native_sessions[&id].tokens.clone();
        let quantum = response.authority.begin_quantum()?;
        let mut turn = Some(NativeDecoderTurnParticipant::admit(self, target, &history)?);
        drop(history);
        let step = (|| {
            // A suspended cursor owns its RNG, processors and pending token.
            // It must resume against the exact KV boundary of that token.
            anyhow::ensure!(
                self.prepare_native_semantic_owner(target, identity)? != Some(false),
                "the suspended Native KV boundary could not be restored; provide more Host snapshot memory"
            );
            self.commit_native_cursor_step(
                id,
                response.cursor,
                None,
                quantum,
                &mut turn,
                next,
                false, // Resumption continues an already committed prompt.
            )
        })();
        let (_, _, continuation) = match step {
            Ok(step) => step,
            Err(error) => {
                response.authority.cancel();
                if let Some(turn) = turn {
                    let reason = crate::engine::turn_lifecycle::abort_reason_for_error(&error);
                    turn.abort(self, reason).with_context(|| {
                        format!("failed to restore priority session after {error:#}")
                    })?;
                }
                return Err(error);
            }
        };
        match continuation {
            NativeQuantumContinuation::Continue(cursor) => {
                response.version = NativeSessionVersion::capture(
                    self.session_fork_origin,
                    id,
                    &self.native_sessions[&id],
                );
                response.cursor = cursor;
                *paused = Some(response);
                Ok(None)
            }
            NativeQuantumContinuation::Terminal(done) => {
                let mut result =
                    done.complete(&self.workflow, response.authority.finish_response()?)?;
                result.budget_cap = response.budget_cap;
                result.retained_cache_tokens = self
                    .native_session
                    .as_ref()
                    .context("missing Native decoder")?
                    .current_len();
                if let Some(prefix) = response.pending_prefix {
                    prefix.publish(self);
                }
                self.publish_connector(id);
                self.evict_native_sessions(id);
                Ok(Some(result))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiered_prefix_remains_private_across_priority_suspension() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut engine =
            crate::engine::runtime::tests::compressed_native_engine(directory.path(), true)?;
        let store = Arc::new(engine.governor.open_tiered_prefix_store(
            nxrt_kv::TieredPrefixConfig {
                block_tokens: 3,
                ram_max_bytes: 1 << 20,
                ..Default::default()
            },
        )?);
        engine.tiered_prefix_store = Some(store.clone());
        let id = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
        request.options.max_new_tokens = 3;
        request.options.stop_on_eos = false;
        request.options.greedy = true;
        let mut paused = None;
        let result = engine.start_priority_response(
            PrioritizedGenerateRequest {
                session_id: id,
                request,
                priority: Priority::Low,
            },
            &mut paused,
        )?;
        assert!(result.is_none());
        for final_step in [false, true] {
            let response = paused.take().unwrap();
            assert!(matches!(
                response.pending_prefix,
                Some(PendingNativePrefix::Tiered(_))
            ));
            assert_eq!(store.stats().puts, 0);
            let result = engine.resume_priority_response(id, response, &mut paused)?;
            assert_eq!(result.is_some(), final_step);
        }
        assert_eq!(store.stats().puts, 1);
        assert_eq!(store.stats().ram_blocks, 1);
        Ok(())
    }

    #[test]
    fn restored_history_invalidates_a_paused_cursor_even_at_identical_tokens() -> anyhow::Result<()>
    {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(&root, EngineConfig::default())?;
        let id = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
        request.options.max_new_tokens = 3;
        request.options.stop_on_eos = false;
        let mut paused = None;
        engine.start_priority_response(
            PrioritizedGenerateRequest {
                session_id: id,
                request,
                priority: Priority::Low,
            },
            &mut paused,
        )?;
        engine.scheduler.complete(id);
        let checkpoint = engine.checkpoint_native_session(id)?;
        engine.restore_native_session_checkpoint(&checkpoint)?;
        let current = engine.native_session_version(id)?;
        assert_ne!(checkpoint.version(), current);
        let before = engine.native_session.as_ref().unwrap().current_len();
        let err = engine
            .resume_priority_response(id, paused.take().unwrap(), &mut paused)
            .unwrap_err();
        assert!(err.is::<SessionVersionConflict>(), "{err:#}");
        assert!(paused.is_none());
        assert_eq!(engine.native_session_version(id)?, current);
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            before
        );
        Ok(())
    }

    #[test]
    fn native_priority_switch_parks_and_restores_physical_kv() -> anyhow::Result<()> {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(&root, EngineConfig::default())?;
        let low = engine.create_session()?;
        let high = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
        request.options.max_new_tokens = 3;
        request.options.stop_on_eos = false;
        let mut paused = None;
        engine.start_priority_response(
            PrioritizedGenerateRequest {
                session_id: low,
                request: request.clone(),
                priority: Priority::Low,
            },
            &mut paused,
        )?;
        let len = engine.native_session.as_ref().unwrap().current_len();
        assert!(len >= 3);
        engine.scheduler.complete(low);
        engine.generate_in_session_with_priority(high, request, Priority::High)?;
        assert_eq!(engine.native_active_session, Some(high));
        let snapshot = engine.native_sessions[&low]
            .retained_execution
            .as_ref()
            .unwrap()
            .snapshot();
        assert_eq!(snapshot.len(), len);
        assert!(snapshot.bytes() > 0);
        engine.resume_priority_response(low, paused.take().unwrap(), &mut paused)?;
        assert_eq!(engine.native_active_session, Some(low));
        assert!(engine.native_sessions[&low].retained_execution.is_none());
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            len + 1
        );
        Ok(())
    }
}
