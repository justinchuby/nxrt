use super::*;

impl WorkflowRuntime {
    pub(super) fn check_chained_width(
        contract: &SpeculativeContract,
        width: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(width >= 1, "chained proposal width must be at least 1");
        anyhow::ensure!(
            width <= contract.max_proposal_width,
            "requested proposal width {} exceeds the package's max_proposal_width {}",
            width,
            contract.max_proposal_width
        );

        Ok(())
    }

    /// Drive a chained speculative proposal through the interpreter's own
    /// component seam.
    ///
    /// Supply the complete [retained verification pass](Self::run_pipeline_retained).
    /// Borrowed KV and recurrent seeds come from each cell's final writer
    /// in that pass. Each step then advances its private recurrence and
    /// recomputes the fused `concat(embed(last_token), carry)` input.
    pub fn propose_chained(
        &self,
        pass: &RetainedWorkflowPass,
        options: ChainedProposalOptions,
    ) -> anyhow::Result<ChainedProposal> {
        pass.ensure_owner(self)?;
        let run = &pass.tensors;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let plan = ChainedPlan::resolve(contract, &self.plan.workflow)?;
        Self::check_chained_width(contract, options.width)?;

        let declaration = self
            .plan
            .workflow
            .components
            .get(plan.proposer)
            .with_context(|| format!("workflow component '{}' is undeclared", plan.proposer))?;
        // A chained step advances exactly one position, so every proposer port
        // that shares the fused input's position symbol narrows to that step's
        // single position. The symbol comes from the declared port contracts, so
        // a package whose position axis sits elsewhere — or whose mask is keyed
        // on a separate `kv_sequence` symbol, as a borrowed-KV drafter's is —
        // narrows exactly the ports it declared and leaves the rest alone.
        let position_symbol = position_symbol(declaration, plan.token_embedding_input);

        // Fixed proposer bindings: everything the workflow binds except the
        // fused input the chain rebuilds each step.
        let mut fixed: Vec<(String, Value)> = Vec::new();
        for (port, value_name) in plan.proposer_bindings {
            if port == plan.token_embedding_input {
                continue;
            }
            if plan.recurrent.iter().any(|binding| &binding.input == port) {
                continue;
            }
            // A read-only view borrows the owner's result at the end of this pass.
            let value = if let Some(cell) = plan.borrowed_state.get(port) {
                self.retained_state_value(run, cell)?
            } else {
                run.get(value_name).with_context(|| {
                    format!(
                        "chained proposer '{}' input '{port}' references unavailable workflow value \
                         '{value_name}'",
                        plan.proposer
                    )
                })?
            };
            // Narrow first, and where the value already is. Copying the wide
            // tensor down to keep one position of it was the largest transfer
            // in this loop, and every byte of it was discarded on the next
            // line.
            let narrowed = match position_symbol
                .as_deref()
                .and_then(|symbol| symbol_axis(declaration, port, symbol))
            {
                Some(axis) => super::super::device_ops::tensor_ops_for(value)?
                    .last_along_axis(value, axis)
                    .with_context(|| {
                        format!(
                            "failed to narrow chained proposer '{}' input '{port}' to one \
                             position",
                            plan.proposer
                        )
                    })?,
                // A port with no position symbol binds exactly what the
                // workflow's own invocation bound it, so it is passed through
                // as it stands. Aliasing keeps a device-resident borrowed KV
                // where it is; materializing it here would copy the largest
                // tensor in the loop to learn nothing about it.
                None => clone_value(value)?,
            };
            fixed.push((port.clone(), narrowed));
        }

        // Loop-carried recurrent state: seeded from the declared workflow state
        // cell, threaded input -> output every step.
        let mut recurrent_state: BTreeMap<&str, Value> = BTreeMap::new();
        for binding in plan.recurrent {
            let seed = clone_value(self.retained_state_value(run, &binding.state)?)
                .with_context(|| format!("binding proposer recurrence '{}'", binding.input))?;
            recurrent_state.insert(binding.input.as_str(), seed);
        }

        // Folded carry: carry_0 is the target output the contract names, taken
        // at its most recent position — and left where that output already is.
        // The chain's residency follows from it: the carry is one half of every
        // fused input the loop builds, so whatever device produced it is the
        // device the fused input is assembled on.
        let carry_seed = match &plan.folded_carry_seed_value {
            Some(value_name) => Some(run.get(value_name).with_context(|| {
                format!(
                    "folded_carry_seed names target output value '{value_name}', which the \
                     verification pass did not produce"
                )
            })?),
            None => None,
        };

        // The fused input's declared shape tells the loop how wide each half is
        // and what batch/query extents to build; take it from the port contract
        // the workflow already bound for the single-pass invocation.
        let fused_template = run
            .get(
                plan.proposer_bindings
                    .get(plan.token_embedding_input)
                    .with_context(|| {
                        format!(
                            "chained proposer '{}' does not bind its declared \
                             token_embedding_input '{}'",
                            plan.proposer, plan.token_embedding_input
                        )
                    })?,
            )
            .context("the workflow's fused proposer input value is unavailable")?;
        // The chain's arithmetic currency is whatever the package declared for
        // its fused proposer input: an fp16 export's embeddings, carry and
        // fused buffer are fp16, and widening them here would both cost a
        // conversion per draft token and feed the proposer a tensor its own
        // port contract does not describe.
        let fused_dtype = fused_template.dtype();
        // Where the chain does its tensor algebra: where the proposer executes.
        // That is configured, not discovered, so the fused input is built in the
        // proposer's own memory from the first step rather than assembled on the
        // host and uploaded once per draft token.
        let residency = self.component_execution_residency()?;
        let ops = super::super::device_ops::tensor_ops_for_residency(residency)?;

        let mut carry = match carry_seed {
            Some(seed) => {
                // carry_0 comes from the target's verification pass, which may
                // have left it wherever that pass emitted it. Narrow it first —
                // one position out of the whole prompt — and adopt only that,
                // once per proposal. Every carry after this one is produced by
                // the proposer itself and is already here.
                let narrowed = last_position_of_carry(
                    super::super::device_ops::tensor_ops_for(seed)?.as_ref(),
                    seed,
                )
                .context("folded_carry_seed must name a per-position hidden output")?;
                Some(self.adopt_into(ops.as_ref(), &narrowed).with_context(|| {
                    format!("failed to bring the folded carry seed onto {residency}")
                })?)
            }
            None => None,
        };

        let embedding = match plan.token_embedding {
            Some(source) => {
                let (component, table) = (source.component.as_str(), source.table.as_str());
                let loaded = self.embedding_table_resident(source, residency)?;
                // Both halves are written into one buffer, so the table the
                // package names must speak the fused input's element type.
                // Naming both sides is what makes a mismatched export
                // actionable instead of a wrong-looking draft.
                anyhow::ensure!(
                    loaded.dtype() == fused_dtype,
                    "token_embedding.table '{table}' of component '{component}' is {:?}, but the \
                     proposer's declared fused input '{}' is {fused_dtype:?}; the gathered \
                     embedding is written into that buffer, so the two must agree",
                    loaded.dtype(),
                    plan.token_embedding_input
                );
                Some(loaded)
            }
            None => None,
        };

        // One proposal step advances exactly one position, so the fused input a
        // step binds keeps the workflow's batch extent and its declared width
        // but holds a single position, whatever the single-pass binding's
        // sequence extent was.
        let fused_shape = single_position_shape(fused_template.shape())
            .context("the workflow's fused proposer input has an unusable shape")?;
        let fused_width = *fused_shape
            .last()
            .context("fused proposer input has rank 0")? as usize;
        let batch_rows = fused_shape[..fused_shape.len() - 1]
            .iter()
            .try_fold(1usize, |total, dimension| {
                usize::try_from(*dimension)
                    .ok()
                    .and_then(|dimension| total.checked_mul(dimension))
            })
            .context("fused proposer input has an unusable shape")?;

        // The split between the two halves is loop-invariant — the embedding
        // table's width and the carry's are both fixed by the package — so it
        // is checked once here rather than rediscovered every step.
        let leading = embedding
            .as_ref()
            .map(|table| table.hidden_size())
            .unwrap_or(0);
        match &carry {
            Some(carry) => {
                let (carry_rows, carry_width) = trailing_rows_and_width(carry, "folded carry")?;
                anyhow::ensure!(
                    carry_rows == batch_rows,
                    "folded carry covers {carry_rows} batch rows, but the fused proposer input \
                     has {batch_rows}"
                );
                anyhow::ensure!(
                    leading + carry_width == fused_width,
                    "fused proposer input is {fused_width} wide, but embed({leading}) + \
                     carry({carry_width}) is {}",
                    leading + carry_width
                );
            }
            None => anyhow::ensure!(
                leading == fused_width,
                "fused proposer input is {fused_width} wide, but the gathered embedding is \
                 {leading}"
            ),
        }

        // One buffer for the whole chain, in the residency the halves live in.
        // Rebuilding it per step would allocate — and on a device, upload — the
        // concatenation the scatters below write in place.
        let fused = ops
            .zeros(&fused_shape, fused_dtype)
            .context("failed to allocate the fused proposer input")?;

        let outputs = self.proposer_output_bindings(&plan);
        // Symbols the proposer's *outputs* declare that none of its inputs
        // carry — a vocabulary, above all. The workflow already invoked this
        // component in this very run, so its own bound output values prove the
        // extents; without them the run cannot size a device buffer for those
        // outputs and hands each one back through host memory.
        let output_symbols = proposer_output_symbols(declaration, &plan, run);
        let mut tokens = Vec::with_capacity(options.width);
        tokens.push(options.guaranteed_token);
        let mut last_token = options.seed_token;
        let mut invocations = 0usize;

        for step in 0..options.width {
            if let Some(table) = embedding.as_ref() {
                // The same token embeds into every batch row, so the gather is
                // asked for that row once per row rather than broadcast — the
                // scatter then needs no broadcasting rule to get wrong.
                let embedded = ops
                    .gather_rows(table.value(), &vec![last_token; batch_rows])
                    .with_context(|| {
                        format!("failed to gather the embedding of token {last_token}")
                    })?;
                ops.scatter_into_last_axis(&fused, 0, &embedded)
                    .with_context(|| {
                        format!("failed to place the embedding half of step {step}'s fused input")
                    })?;
            }
            if let Some(carry) = carry.as_ref() {
                ops.scatter_into_last_axis(&fused, leading, carry)
                    .with_context(|| {
                        format!("failed to place the carry half of step {step}'s fused input")
                    })?;
            }
            let mut bound: Vec<(&str, &Value)> = fixed
                .iter()
                .map(|(port, value)| (port.as_str(), value))
                .collect();
            bound.push((plan.token_embedding_input, &fused));
            for (port, value) in &recurrent_state {
                bound.push((port, value));
            }

            let produced = self
                .invoke_component_values(
                    plan.proposer,
                    &bound,
                    &outputs,
                    &output_symbols,
                    batch_rows,
                )
                .with_context(|| {
                    format!("chained proposer '{}' step {step} failed", plan.proposer)
                })?;
            invocations += 1;

            let mut logits = None;
            let mut next_carry = None;
            let mut next_recurrent: BTreeMap<&str, Value> = BTreeMap::new();
            for (port, value) in produced {
                if port == plan.logits_output {
                    logits = Some(value);
                } else if Some(port.as_str()) == plan.folded_carry_output {
                    next_carry = Some(value);
                } else if let Some(binding) =
                    plan.recurrent.iter().find(|binding| binding.output == port)
                {
                    next_recurrent.insert(binding.input.as_str(), value);
                }
            }
            let logits = logits.with_context(|| {
                format!(
                    "chained proposer '{}' produced no '{}' output",
                    plan.proposer, plan.logits_output
                )
            })?;
            // Four bytes back, not a vocabulary: the winning id is all this
            // step needs, and a device that produced the row can find it.
            let drafted = i64::from(self.argmax_token(&logits)?);

            if let Some(value) = next_carry {
                // Narrow where the proposer left it, then adopt — the same two
                // steps the seed takes. Deriving the operations from the value
                // rather than from the chain's residency is what keeps this
                // correct when a backend publishes an output somewhere other
                // than where the chain assembles; on the common path the
                // residencies already agree and the adoption is an O(1) alias.
                let narrowed = last_position_of_carry(
                    super::super::device_ops::tensor_ops_for(&value)?.as_ref(),
                    &value,
                )
                .with_context(|| {
                    format!(
                        "chained proposer '{}' folded carry output '{}' is not a per-position \
                         hidden state",
                        plan.proposer,
                        plan.folded_carry_output.unwrap_or_default()
                    )
                })?;
                carry = Some(self.adopt_into(ops.as_ref(), &narrowed).with_context(|| {
                    format!("failed to bring the folded carry onto {residency}")
                })?);
            } else if plan.folded_carry_output.is_some() {
                anyhow::bail!(
                    "chained proposer '{}' declares folded_carry_output '{}' but produced none",
                    plan.proposer,
                    plan.folded_carry_output.unwrap_or_default()
                );
            }
            for binding in plan.recurrent {
                let value = next_recurrent.remove(binding.input.as_str()).with_context(|| {
                    format!(
                        "chained proposer '{}' declares recurrence output '{}' but produced none",
                        plan.proposer, binding.output
                    )
                })?;
                recurrent_state.insert(binding.input.as_str(), value);
            }

            if step == 0 {
                // carry_0 is the target's hidden state for the last *context*
                // token, so this step reproduces the target's own next-token
                // prediction — which the target already computed and handed over
                // as `guaranteed_token`. Its draft is therefore redundant and
                // discarded; the step is still run because the chain's carry
                // must advance past the guaranteed token before the first real
                // draft conditions on it. This is a property of the folded-carry
                // contract, not of any particular model.
                last_token = options.guaranteed_token;
            } else {
                tokens.push(drafted);
                last_token = drafted;
            }
        }

        Ok(ChainedProposal {
            tokens,
            proposer_invocations: invocations,
        })
    }

    /// Longest proposal prefix the target confirms.
    ///
    /// `target_tokens[i]` is the target's own token for block position `i`, and
    /// one entry beyond the block is required: verification consumed the whole
    /// block, so the target already produced the token that follows it. That
    /// entry is what makes a fully-accepted block commit `width + 1` tokens and
    /// a rejected block commit the target's correction instead of the draft.
    ///
    /// Position 0 matches by construction — it *is* the target's token — so a
    /// proposal always commits at least one token, and the result equals plain
    /// greedy decoding for a `distribution_preserving` package.
    pub fn accept_chained_proposal(
        &self,
        proposal: &ChainedProposal,
        target_tokens: &[i64],
    ) -> anyhow::Result<ProposalAcceptance> {
        anyhow::ensure!(
            !proposal.tokens.is_empty(),
            "cannot verify an empty proposal, supply the target's guaranteed token at position 0"
        );
        anyhow::ensure!(
            target_tokens.len() == proposal.tokens.len() + 1,
            "verifying a {}-token proposal block needs {} target tokens (one beyond the block), \
             found {}",
            proposal.tokens.len(),
            proposal.tokens.len() + 1,
            target_tokens.len()
        );
        anyhow::ensure!(
            target_tokens[0] == proposal.tokens[0],
            "block position 0 must be the target's own guaranteed token, but the target says \
             {} and the block says {}",
            target_tokens[0],
            proposal.tokens[0]
        );
        ProposalAcceptance::select(proposal, |row| Ok(target_tokens[row + 1]))
    }
}
