use super::*;

impl<'a> ContinuousBatchManager<'a> {
    /// Advance the authored loop by one iteration.
    ///
    /// The iteration is the workflow's, not this method's: the cursor walks the
    /// re-authored body, the body's node names
    /// `onnx-genai.continuous-batch`, and the interpreter routes that node here
    /// because this manager registered an executor for that contract. What used
    /// to be the loop is now [`Self::run_batch_node`], which advances the rows
    /// once and publishes the predicate the loop reads.
    pub fn step(&mut self) -> anyhow::Result<()> {
        // Admitted before the pass is started so the loop's first liveness read
        // sees the rows a caller submitted, rather than ending a batch that has
        // work waiting.
        self.admit_available_rows();
        let runtime = Rc::clone(&self.runtime);
        let mut cursor = match self.cursor.take() {
            Some(cursor) => cursor,
            None => {
                let request = self.iteration_request()?;
                let mut host: Option<&mut dyn WorkflowNodeHost> = Some(self);
                WorkflowGenerationCursor::start(
                    &runtime,
                    request,
                    CONTINUOUS_BATCH_CONTRACTS,
                    &mut host,
                )?
            }
        };
        let ran = {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(self);
            cursor.advance(&runtime, &mut host)
        };
        for (row, output_head) in self.pending_output_rollbacks.drain(..) {
            cursor.restore_emitted_token_row(&runtime, row, output_head)?;
        }
        let ran = ran?;
        if ran {
            self.cursor = Some(cursor);
            return Ok(());
        }
        // The loop ended: no row will decode again, or the declared bound is
        // spent. A later `submit` starts a new pass rather than resuming a
        // finished one, which is what keeps the emitted stream a statement
        // about one batch. Reading the emitted rows back is deliberately done
        // here and not per step: it materializes every row's accumulated
        // stream, which on the per-token path would be quadratic in the tokens
        // it is only checking.
        let emitted = cursor.emitted_token_rows(&runtime)?;
        self.finish_pass(&emitted)
    }

    /// Cross-check the pass's declared emit against what the executor committed.
    ///
    /// Row by row. An aggregate comparison would be satisfied by a body that
    /// published one row's tokens twice and another's not at all, which is
    /// exactly the failure a recycled batch row can produce.
    pub(super) fn finish_pass(&mut self, emitted: &[Vec<i64>]) -> anyhow::Result<()> {
        for (row, committed) in self.committed_per_row.iter().enumerate() {
            let published = emitted.get(row).map_or(&[][..], Vec::as_slice);
            let mut expected = committed.clone();
            if let Some(live) = &self.rows[row] {
                expected.extend(
                    live.turn.staged_tokens[live.turn.pass_staged_start..]
                        .iter()
                        .copied()
                        .map(i64::from),
                );
            }
            anyhow::ensure!(
                published == expected,
                "the authored continuous-batch loop emitted {published:?} into row {row} \
                 while its executor committed {expected:?}; the declared token stream and the \
                 generated one must be the same stream"
            );
        }
        self.cursor = None;
        self.committed_per_row = vec![Vec::new(); self.rows.len()];
        for live in self.rows.iter_mut().flatten() {
            live.turn.pass_staged_start = live.turn.staged_tokens.len();
            live.turn.output_baseline = 0;
        }
        self.passes += 1;
        Ok(())
    }

    /// The request the authored loop is bound with.
    ///
    /// Its prompt is a one-token placeholder per physical row, and that is a
    /// statement rather than a shortcut: every package input this body consumes
    /// is consumed by the hosted node, so the plan classifies them as
    /// host-supplied and the executor answers for them out of the rows it
    /// holds. What the placeholder does is fix the row axis — the loop's
    /// row-scoped cells are seeded at the batch's width, so a row that stops
    /// keeps its position instead of shifting its neighbours'.
    ///
    /// The bound is the loop's own, read from the authored document.
    pub(super) fn iteration_request(
        &self,
    ) -> anyhow::Result<crate::pipeline::PipelineGenerateRequest> {
        let rows = self.rows.len();
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenRows(vec![vec![0]; rows]),
            options: GenerateOptions {
                max_new_tokens: self.iteration_bound,
                ..GenerateOptions::default()
            },
        });
        let declared = &self.runtime.workflow_spec().inputs;
        let rows_i64 = i64::try_from(rows).context("continuous batch width exceeds int64")?;
        for (cell, seed) in [
            ("active", RowSeed::Flag(true)),
            ("done", RowSeed::Flag(false)),
            ("accepted_len", RowSeed::Count(0)),
            ("cache_lengths", RowSeed::Count(0)),
        ] {
            let name = format!("package.{cell}");
            if !declared.contains_key(&name) {
                continue;
            }
            let value = match seed {
                RowSeed::Flag(flag) => row_flags(&vec![flag; rows])?,
                RowSeed::Count(count) => Value::from_slice_i64(&vec![count; rows], &[rows_i64])?,
            };
            request = request.with_input(&name, value);
        }
        Ok(request)
    }

    /// Advance every live row by one shared forward pass, then say which rows
    /// are still generating.
    ///
    /// One iteration of the declared loop. It holds nothing about the loop
    /// itself: how many iterations may run, whether another may, and what the
    /// emit publishes are the interpreter's, read from the authored document.
    pub(super) fn run_batch_node(
        &mut self,
        request: &mut WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<()> {
        self.admit_available_rows();
        let ready_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .and_then(|row| row.pending.is_some().then_some(row_index))
            })
            .collect::<Vec<_>>();

        let mut committed = vec![None; self.rows.len()];
        let mut finished_rows = Vec::new();
        for row_index in ready_rows {
            let mut row = self.rows[row_index]
                .take()
                .context("ready continuous row disappeared")?;
            match self.advance_row(&mut row) {
                Ok((token, true)) => {
                    if let Some(ticket) = &row.options.execution_ticket {
                        ticket.finish();
                    }
                    committed[row_index] = Some(token);
                    finished_rows.push((row_index, row));
                }
                Ok((token, false)) => {
                    committed[row_index] = Some(token);
                    self.rows[row_index] = Some(row);
                }
                Err(error) => {
                    self.rows[row_index] = Some(row);
                    self.abort_row(
                        row_index,
                        crate::pipeline::TurnAbortReason::ExecutionFailure,
                        format!("{error:#}"),
                    )?;
                }
            }
        }

        let advancing_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .is_some_and(|row| row.pending.is_none())
                    .then_some(row_index)
            })
            .collect::<Vec<_>>();
        // Only proven independent forwards may report individual failures.
        // A shared failure invalidates every row that could have advanced.
        let failures = self
            .decode_next_pending_rows(&advancing_rows)
            .unwrap_or_else(|error| {
                let message = format!("{error:#}");
                advancing_rows
                    .into_iter()
                    .map(|row| (row, message.clone()))
                    .collect()
            });
        for (row_index, message) in failures {
            committed[row_index] = None;
            self.abort_row(
                row_index,
                crate::pipeline::TurnAbortReason::ExecutionFailure,
                message,
            )?;
        }
        if let Err(error) = self.publish_row_outputs(request, &committed) {
            let message = format!("{error:#}");
            for (row_index, row) in finished_rows.drain(..) {
                self.abort_detached_row(
                    row_index,
                    row,
                    crate::pipeline::TurnAbortReason::CommitFailure,
                    message.clone(),
                )?;
            }
            let live_rows = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(row, state)| state.is_some().then_some(row))
                .collect::<Vec<_>>();
            for row in live_rows {
                self.abort_row(
                    row,
                    crate::pipeline::TurnAbortReason::CommitFailure,
                    message.clone(),
                )?;
            }
            return Err(error);
        }
        for (row_index, mut row) in finished_rows {
            let error = match self.decode.finish_row(row_index) {
                Ok(publication) => {
                    row.turn.authority.commit_runtime_participant()?;
                    self.committed_per_row[row_index].extend(
                        row.turn.staged_tokens[row.turn.pass_staged_start..]
                            .iter()
                            .copied()
                            .map(i64::from),
                    );
                    if let Some(publish) = publication {
                        publish();
                    }
                    self.events.extend(row.turn.staged_events);
                    continue;
                }
                Err(error) => error,
            };
            self.abort_detached_row(
                row_index,
                row,
                crate::pipeline::TurnAbortReason::CommitFailure,
                format!("failed to deactivate completed continuous row: {error}"),
            )?;
        }
        Ok(())
    }

    /// Rows that will decode again on the next iteration.
    ///
    /// This is the *batch's* liveness, published for every slot, and it has to
    /// be: the loop reads its predicate before the body runs and preserves an
    /// inactive row's carried state afterwards, so a slot that published
    /// `false` can never be brought back within the pass. A slot that retires
    /// while another row is still generating may be backfilled before the next
    /// body runs — by an admission this node performs, or by a `submit` between
    /// two steps — and a per-slot `false` would retire it permanently, dropping
    /// the backfilled request's tokens out of the declared stream and, once its
    /// neighbours finish, ending a pass that still has work.
    ///
    /// The per-row question the emit actually needs — *did this slot contribute
    /// a token this iteration?* — is answered by `accepted_len`, which is zero
    /// for a slot that sat the step out. So a retired slot reported live here
    /// publishes nothing.
    ///
    /// When no slot holds a request and nothing is queued, no row is live and
    /// the loop's own predicate ends the pass, which is precisely the batch's
    /// stop condition, stated once, in the document.
    pub(super) fn live_rows(&self) -> Vec<bool> {
        vec![self.has_pending_work(); self.rows.len()]
    }

    /// Define the SSA values the batch node declares.
    ///
    /// One entry per *physical* row, always, so the row axis the emit slices is
    /// the same width on every iteration: a row nobody occupies is inactive and
    /// contributes nothing, rather than shifting its neighbours' positions.
    ///
    /// State ports the block also declares — the KV halves the decoder bound —
    /// are deliberately left undefined: their buffers belong to the decode
    /// session this executor owns, exactly as they do for the single-row
    /// decode core, and materializing them here would mean copying a cache the
    /// loop never reads.
    pub(super) fn publish_row_outputs(
        &self,
        request: &mut WorkflowNodeRequest<'_>,
        committed: &[Option<TokenId>],
    ) -> anyhow::Result<()> {
        let rows = self.rows.len();
        for (port, value) in request.outputs.iter() {
            let tensor = match port.as_str() {
                "token" => {
                    let tokens = committed
                        .iter()
                        .map(|token| i64::from(token.unwrap_or(0)))
                        .collect::<Vec<_>>();
                    Value::from_slice_i64(&tokens, &[rows as i64, 1])?
                }
                // A row is live while it will decode again: it holds a
                // request, or the batch has one queued that this slot will be
                // backfilled with. Reporting the *request*'s liveness instead
                // would retire a slot the batch is about to refill, and the
                // loop preserves an inactive row's carried state — so a
                // recycled row would stay retired for the rest of the pass.
                "active" => row_flags(&self.live_rows())?,
                "done" => row_flags(
                    &self
                        .live_rows()
                        .into_iter()
                        .map(|live| !live)
                        .collect::<Vec<_>>(),
                )?,
                "accepted_len" => {
                    let accepted = committed
                        .iter()
                        .map(|token| i64::from(token.is_some()))
                        .collect::<Vec<_>>();
                    Value::from_slice_i64(&accepted, &[rows as i64])?
                }
                "cache_lengths" | "lengths" => {
                    let lengths = (0..rows)
                        .map(|row| {
                            self.decode
                                .row_len(row)
                                .map_err(|e| {
                                    anyhow::anyhow!("Failed to read continuous row length: {e}")
                                })
                                .and_then(|len| {
                                    i64::try_from(len).context("cache length exceeds int64")
                                })
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    Value::from_slice_i64(&lengths, &[rows as i64])?
                }
                _ => continue,
            };
            request.values.insert(value.clone(), tensor);
        }
        Ok(())
    }
}
