use super::*;

impl<'a> ContinuousBatchManager<'a> {
    pub(super) fn abort_row(
        &mut self,
        row_index: usize,
        reason: crate::pipeline::TurnAbortReason,
        error: String,
    ) -> anyhow::Result<()> {
        let row = self.rows[row_index]
            .take()
            .with_context(|| format!("continuous row {row_index} disappeared before abort"))?;
        if let Some(ticket) = &row.options.execution_ticket {
            ticket.finish();
        }
        self.abort_detached_row(row_index, row, reason, error)
    }

    pub(super) fn abort_detached_row(
        &mut self,
        row_index: usize,
        mut row: ContinuousBatchRow,
        reason: crate::pipeline::TurnAbortReason,
        error: String,
    ) -> anyhow::Result<()> {
        if let Some(ticket) = &row.options.execution_ticket {
            ticket.finish();
        }
        self.decode
            .restore_row(row_index, &row.turn.backend)
            .map_err(|restore| {
                anyhow::anyhow!(
                    "failed to restore continuous row {row_index} to its admitted baseline after \
                     '{error}': {restore}"
                )
            })?;
        let baseline = row.turn.baseline.clone();
        baseline.restore(&mut row);
        self.decode.deactivate_row(row_index).map_err(|release| {
            anyhow::anyhow!(
                "restored continuous row {row_index} after '{error}', but failed to release it: \
                 {release}"
            )
        })?;
        let handle = row.handle;
        self.pending_output_rollbacks
            .push((row_index, row.turn.output_baseline));
        let outcome = row.turn.authority.abort(reason)?;
        self.events.push_back(ContinuousBatchEvent::Aborted {
            handle,
            outcome,
            error,
        });
        Ok(())
    }

    pub(super) fn max_context_for_request(&self, options: &GenerateOptions) -> Option<usize> {
        options.effective_context_limit(self.metadata_max_context, Some(self.static_max_len))
    }

    pub(super) fn admit_available_rows(&mut self) {
        self.admit_with_clock(Instant::now);
    }

    pub(super) fn admit_with_clock(&mut self, mut clock: impl FnMut() -> Instant) {
        while self.pending_len() > 0 {
            let row = self.rows.iter().position(Option::is_none);
            let Some(pending) = self.queue.poll(row.is_some(), &mut clock, |expired| {
                self.admissions
                    .push_back(ContinuousBatchAdmission::Rejected {
                        handle: expired.handle,
                        error: AdmissionExpired.into(),
                    });
            }) else {
                break;
            };
            let row_index = row.expect("selection requires a free row");
            let handle = pending.handle;
            match self.admit_pending_into_row(pending, row_index) {
                Ok(()) => self
                    .admissions
                    .push_back(ContinuousBatchAdmission::Assigned { handle }),
                Err(error) => self
                    .admissions
                    .push_back(ContinuousBatchAdmission::Rejected { handle, error }),
            }
        }
    }

    pub(super) fn admit_pending_into_row(
        &mut self,
        pending: PendingContinuousRequest,
        row_index: usize,
    ) -> anyhow::Result<()> {
        self.decode
            .assign_row(row_index)
            .map_err(|e| anyhow::anyhow!("Failed to assign continuous row: {e}"))?;
        let rollback_ticket = pending.options.execution_ticket.clone();
        let mut ticket_started = false;
        let setup = (|| -> anyhow::Result<ContinuousBatchRow> {
            if let Some(ticket) = &pending.options.execution_ticket {
                ticket.start()?;
                ticket_started = true;
            }
            let rng = SamplingRng::for_row(pending.options.seed, row_index);
            let loop_state = DecodeLoopState::with_rng(
                0,
                rng,
                pending.options.top_logprobs,
                pending.chain.allocation_scope().clone(),
            );
            let baseline =
                ContinuousBatchRowBaseline::capture(&pending.prompt_tokens, &loop_state)?;
            let backend = self.decode.snapshot_row(row_index).map_err(|error| {
                anyhow::anyhow!(
                    "cannot admit atomic continuous row {row_index}: failed to snapshot its \
                     assigned backend state: {error}"
                )
            })?;
            Ok(ContinuousBatchRow {
                handle: pending.handle,
                prefix_scope: pending.prefix_scope,
                context_tokens: pending.prompt_tokens,
                options: pending.options,
                chain: pending.chain,
                max_context: pending.max_context,
                state: loop_state,
                pending: None,
                pending_rate: None,
                turn: ContinuousBatchTurn {
                    authority: crate::pipeline::TurnTransaction::admit_runtime_participant(
                        self.runtime.next_turn_transaction_id(),
                    ),
                    baseline,
                    backend,
                    output_baseline: self.committed_per_row[row_index].len(),
                    pass_staged_start: 0,
                    staged_tokens: Vec::new(),
                    staged_events: Vec::new(),
                },
            })
        })();
        match setup {
            Ok(row) => {
                self.rows[row_index] = Some(row);
                Ok(())
            }
            Err(error) => {
                if ticket_started && let Some(ticket) = &rollback_ticket {
                    ticket.finish();
                }
                let _ = self.decode.deactivate_row(row_index);
                Err(error)
            }
        }
    }
}
