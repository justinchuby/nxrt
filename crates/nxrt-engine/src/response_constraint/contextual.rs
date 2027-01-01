use super::*;

impl ContentConstraint {
    pub(super) fn contextual_stream_prefix(
        contract: &ByteStreamContract,
        history: &[TokenId],
        limit: usize,
        budget: &Arc<fancy_regex::budget::ExecutionBudget>,
    ) -> anyhow::Result<(Vec<u8>, ByteStreamState)> {
        let mut stream = contract.new_state();
        let mut output = Vec::new();
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        for &id in history {
            let piece = contract
                .pieces
                .get(id as usize)
                .context("contextual prefix ID absent from actual vocabulary")?;
            let kind = *contract
                .kinds
                .get(id as usize)
                .context("contextual prefix has no actual byte kind")?;
            output.extend_from_slice(&stream.step_with_work(
                piece,
                kind,
                limit.saturating_sub(output.len()),
                &mut work,
            )?);
        }
        Ok((output, stream))
    }

    pub(super) fn contextual_inspect_text(
        &self,
        state: &mut State,
        bytes: &[u8],
        terminal: bool,
    ) -> anyhow::Result<bool> {
        Self::admit_preview(state.projection.with_preview(bytes, terminal, |view| {
            Self::inspect_grammar(
                view,
                &mut state.json,
                &state.raw,
                state.normalized.canonical(),
                terminal,
                self.normalization,
            )
        }))
    }

    /// Product of the structurally resolved decoder state, emitted grammar
    /// prefix and the exact remaining-token clock. Spent assertion-free NFA
    /// context is canonically rebased, so equivalent vocabulary transitions
    /// coalesce without erasing anchors, capture priority or zero-width state.
    pub(super) fn contextual_effect_hash(
        clock: usize,
        output: &[u8],
        stream: &ByteStreamState,
        budget: &fancy_regex::budget::ExecutionBudget,
    ) -> anyhow::Result<u64> {
        use std::hash::{Hash, Hasher};
        Self::contextual_effect_compare_work(output, stream, budget)?;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        clock.hash(&mut hash);
        output.hash(&mut hash);
        stream.hash(&mut hash);
        Ok(hash.finish())
    }

    pub(super) fn contextual_effect_compare_work(
        output: &[u8],
        stream: &ByteStreamState,
        budget: &fancy_regex::budget::ExecutionBudget,
    ) -> anyhow::Result<()> {
        let bytes = output
            .len()
            .checked_add(stream.storage_bytes())
            .and_then(|n| n.checked_add(std::mem::size_of::<usize>()))
            .context("contextual semantic-key inspection work overflows")?;
        budget.charge_work(u64::try_from(bytes)?)?;
        Ok(())
    }

    pub(super) fn contextual_retained_payload(
        output: &Vec<u8>,
        stream: &ByteStreamState,
    ) -> anyhow::Result<usize> {
        output
            .capacity()
            .checked_add(stream.unique_storage_bytes()?)
            .context("contextual retained mutable payload size overflows")
    }

    pub(super) fn visible_history<'a>(&self, ids: &'a [TokenId]) -> &'a [TokenId] {
        if !self.render_stop && ids.last().is_some_and(|id| self.endings.contains(id)) {
            &ids[..ids.len() - 1]
        } else {
            ids
        }
    }

    pub(super) fn contextual_product(
        &self,
        state: &mut State,
        id: TokenId,
        prepared: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        contract: &ByteStreamContract,
        maximum: usize,
        search: ContextualSearch<'_>,
    ) -> anyhow::Result<bool> {
        let ContextualSearch { scope, budget } = search;
        use crate::contextual_search::OwnedIndexArena;
        let plan = prepared
            .contextual()
            .context("contextual product lost its canonical plan")?;
        let logical_maximum = maximum;
        let maximum = maximum.min(plan.limits().history_tokens);
        let base = state
            .history
            .len()
            .checked_add(1)
            .context("contextual base history size overflows")?;
        plan.require_history_capacity(base)?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let mut history =
            scope.allocate::<TokenId>(maximum, crate::ProcessorAllocationRole::History)?;
        ensure!(
            base <= maximum,
            "contextual product base exceeds actual max_new_tokens; synchronize the real generation history before masking"
        );
        history.as_mut_slice()[..state.history.len()].copy_from_slice(&state.history);
        history.as_mut_slice()[base - 1] = id;
        let witness_len = state.contextual_witness.len();
        let witness_valid = witness_len > 0 && witness_len <= maximum - base;
        let witness_terminal = witness_valid
            && (base + witness_len == logical_maximum
                || state
                    .contextual_witness
                    .last()
                    .is_some_and(|id| self.endings.contains(id)));
        if witness_valid {
            budget.charge_work(u64::try_from(
                witness_len
                    .checked_mul(size_of::<TokenId>())
                    .context("contextual witness copy work overflows")?,
            )?)?;
            history.as_mut_slice()[base..base + witness_len]
                .copy_from_slice(&state.contextual_witness);
        }
        let mut terminal_accept = |ids: &[TokenId]| -> anyhow::Result<bool> {
            Self::admit_preview(
                plan.decode(self.visible_history(ids), budget)
                    .and_then(|text| self.contextual_inspect_text(state, text.as_bytes(), true)),
            )
        };
        if self.endings.contains(&id) || base == logical_maximum {
            return terminal_accept(&history.as_slice()[..base]);
        }
        // A retained hint is revalidated at its genuine token/EOS boundary.
        if witness_terminal && terminal_accept(&history.as_slice()[..base + witness_len])? {
            return Ok(true);
        }
        let (output, stream) = Self::contextual_stream_prefix(
            contract,
            &history.as_slice()[..base],
            self.max_bytes,
            budget,
        )?;
        if !self.contextual_inspect_text(state, &output, false)? {
            return Ok(false);
        }
        if base == maximum {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        let mut truncated = false;
        let mut arena = OwnedIndexArena::<ContextualProductRow>::new(scope, 64 * 1024 * 1024);
        let root_hash = Self::contextual_effect_hash(maximum - base, &output, &stream, budget)?;
        let root_bytes = Self::contextual_retained_payload(&output, &stream)?;
        let root_owner = scope.reserve_external(
            u64::try_from(root_bytes)?,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        arena.push_unique(
            root_hash,
            ContextualProductRow {
                remaining: maximum - base,
                output,
                stream,
                predecessor: None,
                _payload: root_owner,
            },
            budget,
        )?;
        let mut path =
            scope.allocate::<TokenId>(maximum, crate::ProcessorAllocationRole::History)?;
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        let mut cursor = 0usize;
        while cursor < arena.len() {
            let mut ancestor = cursor;
            let mut path_len = 0usize;
            loop {
                budget.charge_work(1)?;
                let row = arena.get(ancestor).context(
                    "contextual search predecessor row disappeared; report an internal arena error",
                )?;
                let Some((parent, token)) = row.predecessor else {
                    break;
                };
                ensure!(
                    parent < ancestor && path_len < maximum - base,
                    "contextual search predecessor does not decrease or exceeds actual token clock; report an internal arena error"
                );
                path.as_mut_slice()[path_len] = token;
                path_len += 1;
                ancestor = parent;
            }
            let active = base
                .checked_add(path_len)
                .context("contextual reconstructed history size overflows")?;
            budget.charge_work(u64::try_from(
                path_len
                    .checked_mul(size_of::<TokenId>())
                    .context("contextual reconstructed history copy work overflows")?,
            )?)?;
            for offset in 0..path_len {
                history.as_mut_slice()[base + offset] = path[path_len - offset - 1];
            }
            let row_remaining = arena
                .get(cursor)
                .context("contextual BFS row disappeared")?
                .remaining;
            ensure!(
                active < maximum && row_remaining == maximum - active,
                "contextual arena clock disagrees with its real predecessor history; report an internal search error"
            );
            for &id in self.endings.iter().chain(
                self.vocabulary
                    .iter()
                    .filter(|id| !self.endings.contains(id)),
            ) {
                if !self.vocabulary.contains(&id) {
                    continue;
                }
                budget.charge_work(1)?;
                history.as_mut_slice()[active] = id;
                let terminal = self.endings.contains(&id) || active + 1 == logical_maximum;
                let row = arena
                    .get(cursor)
                    .context("contextual BFS source disappeared")?;
                let mut next = row.stream.clone();
                let mut emitted = Vec::new();
                emitted.try_reserve_exact(row.output.len()).context(
                    "allocate contextual transition output inside admitted mutable workspace",
                )?;
                emitted.extend_from_slice(&row.output);
                let Some(piece) = contract.pieces.get(id as usize) else {
                    continue;
                };
                if self.render_stop || !self.endings.contains(&id) {
                    match next.step_with_work(
                        piece,
                        contract.kinds[id as usize],
                        self.max_bytes.saturating_sub(emitted.len()),
                        &mut work,
                    ) {
                        Ok(bytes) => emitted.extend_from_slice(&bytes),
                        Err(error) => {
                            if !Self::admit_preview(Err(error))? {
                                continue;
                            }
                            unreachable!()
                        }
                    }
                }
                if terminal {
                    if Self::admit_preview(
                        plan.decode(
                            self.visible_history(&history.as_slice()[..active + 1]),
                            budget,
                        )
                        .and_then(|text| {
                            self.contextual_inspect_text(state, text.as_bytes(), true)
                        }),
                    )? {
                        state
                            .contextual_witness
                            .set(&history.as_slice()[base..active + 1], scope)?;
                        return Ok(true);
                    }
                    continue;
                }
                if !self.contextual_inspect_text(state, &emitted, false)? {
                    continue;
                }
                if active + 1 == maximum {
                    truncated = true;
                    continue;
                }
                let remaining = maximum - active - 1;
                let hash = Self::contextual_effect_hash(remaining, &emitted, &next, budget)?;
                if arena
                    .find(
                        hash,
                        |row| {
                            Self::contextual_effect_compare_work(&row.output, &row.stream, budget)?;
                            Ok(row.remaining == remaining
                                && row.output == emitted
                                && row.stream == next)
                        },
                        budget,
                    )?
                    .is_some()
                {
                    continue;
                }
                let bytes = Self::contextual_retained_payload(&emitted, &next)?;
                // The independent transient workspace remains alive through
                // this transfer; the row owns the retained payload thereafter.
                let owner = scope.reserve_external(
                    u64::try_from(bytes)?,
                    crate::ProcessorAllocationRole::Scratch,
                )?;
                arena.push_unique(
                    hash,
                    ContextualProductRow {
                        remaining,
                        output: emitted,
                        stream: next,
                        predecessor: Some((cursor, id)),
                        _payload: owner,
                    },
                    budget,
                )?;
            }
            cursor += 1;
        }
        if truncated {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        Ok(false)
    }

    pub(super) fn contextual_product_mask(
        &self,
        state: &mut State,
        preparation: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        contract: &ByteStreamContract,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        search: ContextualSearch<'_>,
    ) -> anyhow::Result<()> {
        let ContextualSearch { scope, budget } = search;
        use crate::contextual_search::OwnedIndexArena;
        let maximum = self
            .max_tokens
            .context("contextual mask lost its actual token limit")?;
        let plan = preparation
            .contextual()
            .context("contextual mask lost its canonical plan")?;
        plan.require_history_capacity(
            state
                .history
                .len()
                .checked_add(1)
                .context("contextual candidate history size overflows")?,
        )?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let (base, decoder) =
            Self::contextual_stream_prefix(contract, &state.history, self.max_bytes, budget)?;
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        let mut cache = OwnedIndexArena::<ContextualEffectRow>::new(scope, 64 * 1024 * 1024);
        for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
            let id = candidate.token_id;
            if !self.vocabulary.contains(&id) || state.history.len() >= maximum {
                *target = false;
                continue;
            }
            if !self.render_stop && self.endings.contains(&id) {
                *target = self.finish_state(state, scope)?;
                continue;
            }
            let Some(piece) = contract.pieces.get(id as usize) else {
                *target = false;
                continue;
            };
            let mut next = decoder.clone();
            let mut output = Vec::new();
            output
                .try_reserve_exact(base.len())
                .context("allocate contextual effect output inside admitted mutable workspace")?;
            output.extend_from_slice(&base);
            match next.step_with_work(
                piece,
                contract.kinds[id as usize],
                self.max_bytes.saturating_sub(output.len()),
                &mut work,
            ) {
                Ok(bytes) => output.extend_from_slice(&bytes),
                Err(error) => {
                    *target = Self::admit_preview(Err(error))?;
                    continue;
                }
            }
            let terminal = self.endings.contains(&id) || state.history.len() + 1 == maximum;
            if !self.contextual_inspect_text(state, &output, false)? {
                *target = false;
                continue;
            }
            let hash = Self::contextual_effect_hash(usize::from(terminal), &output, &next, budget)?;
            if let Some(index) = cache.find(
                hash,
                |row| {
                    Self::contextual_effect_compare_work(&row.output, &row.stream, budget)?;
                    Ok(row.terminal == terminal && row.output == output && row.stream == next)
                },
                budget,
            )? {
                *target = cache
                    .get(index)
                    .context("contextual effect cache row disappeared")?
                    .allowed;
                continue;
            }
            *target = self.token_allowed(state, id, scope, Some(budget))?;
            let bytes = Self::contextual_retained_payload(&output, &next)?;
            let owner = scope.reserve_external(
                u64::try_from(bytes)?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            cache.push_unique(
                hash,
                ContextualEffectRow {
                    terminal,
                    output,
                    stream: next,
                    allowed: *target,
                    _payload: owner,
                },
                budget,
            )?;
        }
        Ok(())
    }

    /// Exact finite-budget continuation oracle for a non-sequential decoder.
    /// A provisional end is not an actual end: only a declared ending token or
    /// the real generation token limit closes this history. Iterative deepening
    /// keeps live payload linear in the actual request budget and tries short
    /// witnesses first. Hitting work/capacity limits is an error, never a mask.
    pub(super) fn contextual_can_continue(
        &self,
        state: &mut State,
        id: TokenId,
        prepared: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        scope: &crate::ProcessorAllocationScope,
        budget: &Arc<fancy_regex::budget::ExecutionBudget>,
    ) -> anyhow::Result<bool> {
        let plan = prepared
            .contextual()
            .context("contextual grammar lost its compiled plan")?;
        if !self.vocabulary.contains(&id) || state.ended {
            return Ok(false);
        }
        let maximum = self.max_tokens.context("contextual grammar has no actual remaining-token budget; prepare its request before masking")?;
        if state.history.len() >= maximum {
            return Ok(false);
        }
        if let Some(contract) = prepared.contract() {
            return self.contextual_product(
                state,
                id,
                prepared,
                contract,
                maximum,
                ContextualSearch { scope, budget },
            );
        }
        let logical_maximum = maximum;
        let maximum = maximum.min(plan.limits().history_tokens);
        plan.require_history_capacity(
            state
                .history
                .len()
                .checked_add(1)
                .context("contextual continuation history size overflows")?,
        )?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let numeric = maximum
            .checked_mul(std::mem::size_of::<TokenId>())
            .context("contextual search numeric history allocation overflows")?;
        let _history_owner = scope.reserve_external(
            u64::try_from(numeric)?,
            crate::ProcessorAllocationRole::History,
        )?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(maximum)
            .context("reserve exact admitted contextual continuation history before search")?;
        ensure!(
            history.capacity() == maximum,
            "contextual search history capacity differs from its admitted numeric backing; report allocator/source mismatch"
        );
        history.extend_from_slice(&state.history);
        history.push(id);
        let base = history.len();
        let terminal = self.endings.contains(&id);
        let witness = state.contextual_witness.to_vec();
        let mut evaluate = |history: &[TokenId], terminal: bool| -> anyhow::Result<bool> {
            budget.charge_work(history.len() as u64)?;
            let text = if terminal {
                plan.decode(self.visible_history(history), budget)?
            } else if let Some(contract) = prepared.contract() {
                // A structural byte/fusion proof yields only immutable output.
                // Rejection of that prefix rules out every continuation; an
                // accepted prefix never establishes terminal productivity.
                let mut stream = contract.new_state();
                let mut output = Vec::new();
                let mut work = crate::byte_stream::StreamWork::with_matcher_budget(
                    usize::try_from(plan.limits().work)?,
                    budget.clone(),
                );
                for &id in history {
                    let piece = contract
                        .pieces
                        .get(id as usize)
                        .context("oracle ID absent from actual byte vocabulary")?;
                    let kind = *contract
                        .kinds
                        .get(id as usize)
                        .context("oracle ID has no actual byte kind")?;
                    let bytes = stream.step_with_work(
                        piece,
                        kind,
                        self.max_bytes.saturating_sub(output.len()),
                        &mut work,
                    )?;
                    output.extend_from_slice(&bytes);
                }
                String::from_utf8(output)?
            } else {
                return Ok(true);
            };
            let State {
                projection,
                json,
                raw,
                normalized,
                ..
            } = state;
            Self::admit_preview(projection.with_preview(text.as_bytes(), terminal, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    terminal,
                    self.normalization,
                )
            }))
        };
        if terminal || base == logical_maximum {
            return Self::admit_preview(evaluate(&history, true));
        }
        if !Self::admit_preview(evaluate(&history, false))? {
            return Ok(false);
        }
        if !witness.is_empty() && witness.len() <= maximum - base {
            history.extend_from_slice(&witness);
            let true_end = history.last().is_some_and(|id| self.endings.contains(id))
                || history.len() == logical_maximum;
            if true_end && Self::admit_preview(evaluate(&history, true))? {
                return Ok(true);
            }
            history.truncate(base);
        }
        let mut vocabulary = self.vocabulary.iter().copied().collect::<Vec<_>>();
        vocabulary.sort_unstable_by_key(|id| (!self.endings.contains(id), *id));
        let endings = vocabulary
            .iter()
            .copied()
            .filter(|id| self.endings.contains(id))
            .collect::<Vec<_>>();
        if base == maximum {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        let remaining = maximum - base;
        let mut truncated = false;
        for depth_limit in 1..=remaining {
            budget.check_cancelled()?;
            let mut frames = vec![0usize];
            history.truncate(base);
            while let Some(next) = frames.last_mut() {
                budget.charge_work(1)?;
                let depth = history.len() - base;
                let last = depth + 1 == depth_limit;
                // Before the true maximum, the last search edge must itself
                // declare EOS. This is a search ordering theorem, not a token
                // spelling or model identity guess.
                let choices = if last && depth_limit < remaining {
                    &endings
                } else {
                    &vocabulary
                };
                if *next == choices.len() {
                    frames.pop();
                    if !frames.is_empty() {
                        history.pop();
                    }
                    continue;
                }
                let token = choices[*next];
                *next += 1;
                history.push(token);
                let end = self.endings.contains(&token) || history.len() == logical_maximum;
                if end {
                    if Self::admit_preview(evaluate(&history, true))? {
                        state.contextual_witness.set(&history[base..], scope)?;
                        return Ok(true);
                    }
                    history.pop();
                } else if last {
                    if history.len() == maximum
                        && maximum < logical_maximum
                        && Self::admit_preview(evaluate(&history, false))?
                    {
                        truncated = true;
                    }
                    history.pop();
                } else if Self::admit_preview(evaluate(&history, false))? {
                    frames.push(0);
                } else {
                    history.pop();
                }
            }
        }
        if truncated {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        Ok(false)
    }
}
