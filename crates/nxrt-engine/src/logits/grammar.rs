use super::*;

/// llguidance-backed grammar constraint for JSON Schema, regex, and Lark grammars.
///
/// The state machine is advanced from `ProcessorContext::generated_tokens` before
/// computing the next-token mask. This keeps the existing logit-processor API
/// unchanged while still using llguidance's compute-mask/commit-token loop.
pub struct LlguidanceConstraint {
    pub(super) kind: GrammarConstraintKind,
    pub(super) identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    pub(super) max_history_tokens: usize,
    pub(super) completion_only_eos: Option<Vec<TokenId>>,
    pub(super) sampled_vocab_size: usize,
    pub(super) sampled_token_ids: nxrt_model_io::TokenIdInventory,
    pub(super) inner: Mutex<LlguidanceState>,
}

pub(super) struct LlguidanceState {
    pub(super) constraint: LlgConstraint,
    pub(super) initial: LlgConstraint,
    pub(super) committed_tokens: ProcessorArray<TokenId>,
    pub(super) committed_len: usize,
}

impl LlguidanceConstraint {
    /// GBNF endings terminate only at a completed root, even when a token
    /// wildcard's lexeme mask also contains the EOS token ID.
    pub(crate) fn with_completion_only_eos(mut self, endings: Vec<TokenId>) -> Self {
        self.completion_only_eos = Some(endings);
        self
    }

    pub fn from_tokenizer(
        kind: GrammarConstraintKind,
        grammar: &str,
        tokenizer: &nxrt_model_io::Tokenizer,
        vocab_size: usize,
        eos_token_id: Option<TokenId>,
        scope: &ProcessorAllocationScope,
        max_history_tokens: usize,
    ) -> anyhow::Result<Self> {
        toktrie_hf_tokenizers::validate_toktrie_extent(vocab_size, 0)?;
        let byte_tokenizer = crate::tokenization::grammar_byte_tokenizer(tokenizer)?;
        let eos = eos_token_id.or_else(|| byte_tokenizer.eos_tokens().first().copied());
        toktrie_hf_tokenizers::validate_toktrie_extent(
            vocab_size,
            usize::from(eos.filter(|id| (*id as usize) < vocab_size).is_none()),
        )?;
        let projected = byte_tokenizer.projected_vocabulary(vocab_size)?;
        let mut token_bytes = crate::tokenization::TokenRows::new(
            projected.ids.clone(),
            projected
                .ids
                .ids()
                .iter()
                .map(|id| projected.token_bytes[*id as usize].clone())
                .collect(),
        )?;
        token_bytes.truncate(vocab_size);
        drop(byte_tokenizer);
        let eos = eos.filter(|id| (*id as usize) < vocab_size);
        // Constraints admit every model token whose decoded bytes are legal.
        // Canonical prompt encoding is not a proof that other output IDs are invalid.
        Self::from_token_bytes(
            kind,
            grammar,
            token_bytes,
            &eos.into_iter().collect::<Vec<_>>(),
            "",
            scope,
            max_history_tokens,
        )
    }

    pub fn from_token_texts(
        kind: GrammarConstraintKind,
        grammar: &str,
        token_texts: &[Option<String>],
        eos_token_id: Option<TokenId>,
        scope: &ProcessorAllocationScope,
        max_history_tokens: usize,
    ) -> anyhow::Result<Self> {
        toktrie_hf_tokenizers::validate_toktrie_extent(
            token_texts.len(),
            usize::from(eos_token_id.is_none()),
        )?;
        let ids = nxrt_model_io::TokenIdInventory::from_ids(
            token_texts
                .iter()
                .enumerate()
                .filter_map(|(id, text)| text.as_ref().map(|_| id as u32)),
        );
        let mut token_bytes = crate::tokenization::TokenRows::new(
            ids,
            token_texts
                .iter()
                .filter_map(|text| text.as_ref().map(|text| text.as_bytes().to_vec()))
                .collect(),
        )?;
        token_bytes.truncate(token_texts.len());
        Self::from_token_bytes(
            kind,
            grammar,
            token_bytes,
            &eos_token_id.into_iter().collect::<Vec<_>>(),
            "",
            scope,
            max_history_tokens,
        )
    }

    pub(crate) fn from_token_bytes(
        kind: GrammarConstraintKind,
        grammar: &str,
        token_rows: impl crate::tokenization::IntoTokenRows<Vec<u8>>,
        endings: &[TokenId],
        prefix: &str,
        scope: &ProcessorAllocationScope,
        max_history_tokens: usize,
    ) -> anyhow::Result<Self> {
        let token_rows = token_rows.into_token_rows()?;
        toktrie_hf_tokenizers::validate_toktrie_extent(token_rows.len(), 0)?;
        let sampled_token_ids = token_rows.inventory().clone();
        // A single byte constructor owns exact existing-text normalization;
        // callers do not choose a second prefix-specific compatibility API.
        let value_prefix = if !prefix.is_empty() && kind == GrammarConstraintKind::JsonSchema {
            std::borrow::Cow::Owned(
                crate::json_prefix::JsonPrefix::parse(prefix)
                    .map_err(|source| ConstraintPrefixError { source })?
                    .into_lexical(),
            )
        } else {
            std::borrow::Cow::Borrowed(prefix)
        };
        let prefix = value_prefix.as_ref();
        const PREFIX_CHUNK_BYTES: usize = 256;
        let recognizer_cells = prefix
            .len()
            .div_ceil(PREFIX_CHUNK_BYTES)
            .checked_add(usize::from(endings.is_empty()))
            .context(
                "grammar recognizer prefix/ending cell count overflow; shorten the existing prefix",
            )?;
        toktrie_hf_tokenizers::validate_toktrie_extent(token_rows.len(), recognizer_cells)?;
        let mut token_bytes = token_rows.dense_bytes(token_rows.len())?;
        let sampled_vocab_size = token_bytes.len();
        anyhow::ensure!(
            !token_bytes.is_empty(),
            "grammar vocabulary is empty; load a tokenizer with declared token byte pieces"
        );
        for &ending in endings {
            anyhow::ensure!(
                sampled_token_ids.contains(ending),
                "grammar ending token {ending} is absent from the actual generated token inventory"
            );
            let bytes=token_bytes.get_mut(usize::try_from(ending)?)
                .with_context(||format!("grammar ending token {ending} is outside its tokenizer vocabulary; repair the declared EOS set"))?;
            *bytes = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            bytes.extend_from_slice(b"<eos>");
        }
        // Model-token references and names bind to the real vocabulary. The
        // later prefix/EOF cells are recognizer machinery, never model IDs.
        let model_env = grammar_token_environment(
            &token_bytes,
            endings
                .first()
                .copied()
                .unwrap_or(nxrt_llguidance::toktrie::INVALID_TOKEN),
            endings,
        )?;
        let (parsed, mut lexemes) = nxrt_llguidance::panic_utils::catch_unwind(
            std::panic::AssertUnwindSafe(|| GrammarInit::Serialized(top_level_grammar(kind, grammar)?)
                .to_internal(Some(model_env), ParserLimits::default())),
        ).with_context(|| format!("compile grammar against {sampled_vocab_size} actual model IDs before adding recognizer-only prefix/ending cells; use only declared model-token terminals"))?;
        lexemes.restrict_model_token_ids(sampled_token_ids.ids())?;
        let grammar = GrammarInit::Internal(parsed, lexemes);

        // Bound trie depth independently of request length. Bytes can split a
        // UTF-8 scalar here, just as real byte-fallback vocabulary pieces do.
        let mut prefix_ids = Vec::new();
        for chunk in prefix.as_bytes().chunks(PREFIX_CHUNK_BYTES) {
            let id = TokenId::try_from(token_bytes.len())
                .context("grammar vocabulary has no room for an existing-prefix token")?;
            token_bytes.push(chunk.to_vec());
            prefix_ids.push(id);
        }
        // A tokenizer without a declared ending must not silently reserve its
        // ordinary token 0 as EOS. This recognizer-only ending is never sampled.
        let eos = match endings.first().copied() {
            Some(id) => id,
            None => {
                let id = TokenId::try_from(token_bytes.len())
                    .context("grammar vocabulary has no room for an internal ending")?;
                let mut bytes = vec![TokTrie::SPECIAL_TOKEN_MARKER];
                bytes.extend_from_slice(b"<eos>");
                token_bytes.push(bytes);
                id
            }
        };
        let tok_env = grammar_token_environment(&token_bytes, eos, endings)?;
        Self::from_tok_env(
            kind,
            grammar,
            &tok_env,
            &prefix_ids,
            sampled_vocab_size,
            sampled_token_ids,
            scope,
            max_history_tokens,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "resolved grammar, domain, resource and history authorities remain explicit at this private construction boundary"
    )]
    pub(super) fn from_tok_env(
        kind: GrammarConstraintKind,
        grammar: GrammarInit,
        tok_env: &nxrt_llguidance::toktrie::TokEnv,
        prefix_ids: &[TokenId],
        sampled_vocab_size: usize,
        sampled_token_ids: nxrt_model_io::TokenIdInventory,
        scope: &ProcessorAllocationScope,
        max_history_tokens: usize,
    ) -> anyhow::Result<Self> {
        let factory = ParserFactory::new(tok_env, InferenceCapabilities::default(), &[])?;
        let parser = factory.create_parser_from_init_default(grammar)?;
        let mut constraint = LlgConstraint::new(parser);
        if !prefix_ids.is_empty() {
            constraint.start_without_prompt();
            constraint
                .force_tokens(prefix_ids)
                .map_err(|source| ConstraintPrefixError { source })?;
        }
        Ok(Self {
            kind,
            identity: Arc::new(crate::constraint_workspace::ConstraintOwnerIdentity),
            max_history_tokens,
            completion_only_eos: None,
            sampled_vocab_size,
            sampled_token_ids,
            inner: Mutex::new(LlguidanceState {
                initial: constraint.deep_clone(),
                constraint,
                committed_tokens: scope.allocate(0, ProcessorAllocationRole::History)?,
                committed_len: 0,
            }),
        })
    }
}

pub(super) fn grammar_token_environment(
    token_bytes: &[Vec<u8>],
    eos: TokenId,
    endings: &[TokenId],
) -> anyhow::Result<nxrt_llguidance::toktrie::TokEnv> {
    anyhow::ensure!(
        !token_bytes.is_empty(),
        "grammar model vocabulary is empty; declare real token byte pieces"
    );
    anyhow::ensure!(
        eos == nxrt_llguidance::toktrie::INVALID_TOKEN || (eos as usize) < token_bytes.len(),
        "grammar EOS {eos} is outside its declared vocabulary"
    );
    anyhow::ensure!(
        endings.iter().all(|id| (*id as usize) < token_bytes.len()),
        "grammar ending set contains an ID outside its declared vocabulary"
    );
    let total_bytes = token_bytes.iter().try_fold(0usize, |sum, bytes| {
        sum.checked_add(bytes.len())
            .context("grammar byte vocabulary size overflow")
    })?;
    anyhow::ensure!(
        u32::try_from(total_bytes).is_ok(),
        "grammar byte vocabulary exceeds u32 offsets; shorten the existing prefix or use a smaller tokenizer vocabulary"
    );
    toktrie_hf_tokenizers::validate_toktrie_extent(token_bytes.len(), 0)?;
    let info = TokRxInfo {
        vocab_size: u32::try_from(token_bytes.len())
            .context("grammar vocabulary exceeds u32 token ids")?,
        tok_eos: eos,
        tok_bos: None,
        tok_pad: None,
        tok_unk: None,
        tok_end_of_turn: None,
    };
    let tok_trie = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||TokTrie::from(&info, token_bytes)))
            .map_err(|_|anyhow::anyhow!("grammar byte vocabulary exceeds the tokenizer trie's supported limits; shorten the existing prefix or repair oversized tokenizer pieces"))?;
    let tok_trie = if endings.len() > 1 {
        tok_trie.with_eos_tokens(endings)
    } else {
        tok_trie
    };
    Ok(std::sync::Arc::new(ApproximateTokEnv::new(tok_trie)))
}

pub(super) fn top_level_grammar(
    kind: GrammarConstraintKind,
    grammar: &str,
) -> anyhow::Result<TopLevelGrammar> {
    match kind {
        GrammarConstraintKind::JsonSchema => {
            let schema = serde_json::from_str(grammar)?;
            Ok(TopLevelGrammar::from_json_schema(schema))
        }
        GrammarConstraintKind::Regex => Ok(TopLevelGrammar::from_regex(grammar)),
        GrammarConstraintKind::Lark => Ok(TopLevelGrammar::from_lark(grammar.to_string())),
    }
}

impl LlguidanceConstraint {
    /// Synchronize parser state to `context.generated_tokens`, ensure the
    /// current step's mask/stop result is computed, and invoke `apply`. Any
    /// failure resets the parser so callers never observe a half-committed
    /// state.
    pub(super) fn with_synced_step<R>(
        &self,
        context: &ProcessorContext,
        prepared: &mut crate::PreparedConstraint,
        apply: impl FnOnce(&mut LlguidanceState) -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        let replacement = prepared.take_history(context, &self.identity)?;
        let history = context.generated_tokens;
        let mut inner = self.inner.lock().map_err(|_| {
            anyhow::anyhow!(
                "{} parser lock is poisoned; restart this generation with a fresh grammar state",
                self.name()
            )
        })?;
        if let Some(mut replacement) = replacement
            && replacement.len() > inner.committed_tokens.len()
        {
            anyhow::ensure!(
                inner.committed_len <= replacement.len() && history.len() <= replacement.len(),
                "committed or requested history changed after preparation; prepare this exact context again before computing a mask"
            );
            replacement.as_mut_slice()[..inner.committed_len]
                .copy_from_slice(&inner.committed_tokens.as_slice()[..inner.committed_len]);
            inner.committed_tokens = replacement.publish();
        }
        anyhow::ensure!(
            history.len() <= inner.committed_tokens.len(),
            "llguidance generated history needs {} tokens but only {} were admitted; remain within max_new_tokens or rebuild the constraint with a sufficient explicit history limit",
            history.len(),
            inner.committed_tokens.len()
        );
        if !history.starts_with(&inner.committed_tokens.as_slice()[..inner.committed_len]) {
            inner.reset();
        }
        let result = (|| -> anyhow::Result<R> {
            for &token in &history[inner.committed_len..] {
                anyhow::ensure!(
                    (token as usize) < self.sampled_vocab_size
                        && self.sampled_token_ids.contains(token),
                    "grammar history token {token} is outside the sampled vocabulary of {} entries; repair generated history or its tokenizer",
                    self.sampled_vocab_size
                );
                let offset = inner.committed_len;
                inner.ensure_current_step().with_context(|| {
                    format!(
                        "prepare {} before committing history token {token} at offset {offset}",
                        self.name()
                    )
                })?;
                let step = inner.constraint.step_result();
                anyhow::ensure!(
                    !step.is_stop() || inner.constraint.tok_trie().eos_tokens().contains(&token),
                    "{} history token {token} at offset {offset} continues after the grammar completed; truncate the stale suffix or start a new generation",
                    self.name()
                );
                if self
                    .completion_only_eos
                    .as_ref()
                    .is_some_and(|endings| endings.contains(&token))
                {
                    anyhow::ensure!(
                        inner.constraint.parser.is_accepting(),
                        "GBNF history ending token {token} at offset {offset} precedes root completion; discard the invalid history suffix or start a new generation"
                    );
                }
                let commit = inner
                    .constraint
                    .commit_token(Some(token))
                    .with_context(|| {
                        format!(
                            "commit history token {token} at offset {} into {}",
                            inner.committed_len,
                            self.name()
                        )
                    })?;
                anyhow::ensure!(
                    commit.backtrack == 0
                        && (commit.ff_tokens.is_empty() || commit.ff_tokens == [token]),
                    "{} requested unsupported history splicing at token {token}: backtrack={}, forced_tokens={:?}; use a grammar without hidden stop captures or token splices",
                    self.name(),
                    commit.backtrack,
                    commit.ff_tokens
                );
                let offset = inner.committed_len;
                inner.committed_tokens.as_mut_slice()[offset] = token;
                inner.committed_len += 1;
            }
            inner.ensure_current_step().with_context(|| {
                format!(
                    "compute {} after {} generated tokens",
                    self.name(),
                    history.len()
                )
            })?;
            apply(&mut inner)
        })();
        if result.is_err() {
            inner.reset();
        }
        result
    }
}

impl Constraint for LlguidanceConstraint {
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        let inner = self.inner.lock().map_err(|_| {
            anyhow::anyhow!(
                "{} parser lock is poisoned; restart this generation with a fresh grammar state",
                self.name()
            )
        })?;
        anyhow::ensure!(
            context.generated_tokens.len() <= self.max_history_tokens,
            "llguidance generated history exceeds explicit limit {}; remain within the request limit or prepare an unlimited realtime constraint",
            self.max_history_tokens
        );
        let needed = if context.generated_tokens.len() < self.max_history_tokens {
            context.generated_tokens.len() + 1
        } else {
            context.generated_tokens.len()
        };
        let history = if needed > inner.committed_tokens.len() {
            let capacity = needed
                .checked_next_power_of_two()
                .unwrap_or(needed)
                .min(self.max_history_tokens);
            Some(crate::processor_memory::PendingProcessorArray::new(scope.allocate(capacity,ProcessorAllocationRole::History).context("admit llguidance committed token history before mask/state mutation; release Host headroom or shorten the request")?))
        } else {
            None
        };
        Ok(crate::PreparedConstraint::with_history(
            context,
            scope,
            self.identity.clone(),
            history,
        ))
    }

    fn supports_direct_logit_mask(&self) -> bool {
        true
    }

    fn apply_to_logits(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        eos_token_ids: &[TokenId],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        self.with_synced_step(context, prepared, |inner| {
            let is_sampled_eos = |idx: usize| -> bool {
                idx < self.sampled_vocab_size
                    && TokenId::try_from(idx).is_ok_and(|id| {
                        eos_token_ids.contains(&id) && self.sampled_token_ids.contains(id)
                    })
            };
            if inner.constraint.step_result().is_stop() {
                // Zero-allocation stop mask: preserve only valid sampled EOS slots.
                for (idx, slot) in logits.iter_mut().enumerate() {
                    if !is_sampled_eos(idx) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                return Ok(());
            }
            let completion_only = self.completion_only_eos.is_some();
            let eos_allowed = !completion_only || inner.constraint.parser.is_accepting();
            let step = inner.constraint.step_result();
            let mask = step.sample_mask.as_ref().with_context(|| {
                format!(
                    "{} returned neither a stop nor a sampling mask; use a grammar compatible with ordinary token sampling",
                    self.name()
                )
            })?;

            // Precompute an O(1) range guard for completion_only_eos overrides
            // so the 32-token word loop allocates nothing and avoids scanning
            // `eos_token_ids` on words that contain no EOS ID.
            let eos_range = if completion_only && !eos_token_ids.is_empty() {
                let mut min_id = usize::MAX;
                let mut max_id = 0usize;
                for &eos in eos_token_ids {
                    let idx = eos as usize;
                    if idx < logits.len()
                        && idx < self.sampled_vocab_size
                        && self.sampled_token_ids.contains(eos)
                    {
                        min_id = min_id.min(idx);
                        max_id = max_id.max(idx);
                    }
                }
                (min_id <= max_id).then_some((min_id, max_id))
            } else {
                None
            };
            let eos_override_mask = |base: usize, len: usize| -> u32 {
                let Some((min_id, max_id)) = eos_range else {
                    return 0;
                };
                if base + len <= min_id || base > max_id {
                    return 0;
                }
                let mut bits = 0u32;
                for &eos in eos_token_ids {
                    let idx = eos as usize;
                    if idx >= base
                        && idx < base + len
                        && idx < self.sampled_vocab_size
                        && self.sampled_token_ids.contains(eos)
                    {
                        bits |= 1u32 << (idx - base);
                    }
                }
                bits
            };

            let words = mask.as_slice();
            let vocab_limit = logits.len().min(self.sampled_vocab_size).min(mask.len());
            let dense_limit = vocab_limit
                .min(self.sampled_token_ids.contiguous_prefix_len())
                .min(words.len().saturating_mul(32));
            let full_words = dense_limit / 32;
            for (word_idx, chunk) in logits[..full_words * 32].chunks_exact_mut(32).enumerate() {
                let mut word = words[word_idx];
                let eos_bits = eos_override_mask(word_idx * 32, 32);
                if eos_bits != 0 {
                    if eos_allowed {
                        word |= eos_bits;
                    } else {
                        word &= !eos_bits;
                    }
                }
                if word == 0 {
                    chunk.fill(f32::NEG_INFINITY);
                } else if word != u32::MAX {
                    let mut disallowed = !word;
                    while disallowed != 0 {
                        let bit = disallowed.trailing_zeros() as usize;
                        chunk[bit] = f32::NEG_INFINITY;
                        disallowed &= disallowed - 1;
                    }
                }
            }
            if full_words * 32 < dense_limit {
                let base = full_words * 32;
                let rem = dense_limit - base;
                let mut word = words[full_words];
                let eos_bits = eos_override_mask(base, rem);
                if eos_bits != 0 {
                    if eos_allowed {
                        word |= eos_bits;
                    } else {
                        word &= !eos_bits;
                    }
                }
                for (bit, slot) in logits[base..dense_limit].iter_mut().enumerate() {
                    if (word & (1u32 << bit)) == 0 {
                        *slot = f32::NEG_INFINITY;
                    }
                }
            }
            for (offset, slot) in logits[dense_limit..vocab_limit].iter_mut().enumerate() {
                let idx = dense_limit + offset;
                let allowed = if completion_only && is_sampled_eos(idx) {
                    eos_allowed
                } else {
                    self.sampled_token_ids.contains(idx as TokenId) && mask.get(idx)
                };
                if !allowed {
                    *slot = f32::NEG_INFINITY;
                }
            }
            if vocab_limit < logits.len() {
                if completion_only && eos_allowed && eos_range.is_some_and(|(_, max_id)| max_id >= vocab_limit) {
                    for (offset, slot) in logits[vocab_limit..].iter_mut().enumerate() {
                        if !is_sampled_eos(vocab_limit + offset) {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                } else {
                    logits[vocab_limit..].fill(f32::NEG_INFINITY);
                }
            }
            Ok(())
        })
    }

    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        candidates.validate_mask(allowed)?;
        self.with_synced_step(context, prepared, |inner| {
            if inner.constraint.step_result().is_stop() {
                for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                    *target = (candidate.token_id as usize) < self.sampled_vocab_size
                        && self.sampled_token_ids.contains(candidate.token_id)
                        && candidate.is_eos;
                }
                return Ok(());
            }
            let eos_allowed =
                self.completion_only_eos.is_none() || inner.constraint.parser.is_accepting();
            let step = inner.constraint.step_result();
            let mask = step.sample_mask.as_ref().with_context(|| {
                format!(
                    "{} returned neither a stop nor a sampling mask; use a grammar compatible with ordinary token sampling",
                    self.name()
                )
            })?;
            for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                let index = candidate.token_id as usize;
                *target = index < self.sampled_vocab_size
                    && self.sampled_token_ids.contains(candidate.token_id)
                    && if self.completion_only_eos.is_some() && candidate.is_eos {
                        eos_allowed
                    } else {
                        index < mask.len() && mask.get(index)
                    };
            }
            Ok(())
        })
    }

    fn name(&self) -> &str {
        match self.kind {
            GrammarConstraintKind::JsonSchema => "json_schema_constraint",
            GrammarConstraintKind::Regex => "regex_constraint",
            GrammarConstraintKind::Lark => "lark_constraint",
        }
    }
}

impl LlguidanceState {
    pub(super) fn ensure_current_step(&mut self) -> anyhow::Result<()> {
        let previous = self.constraint.step_result();
        if previous.is_stop() || previous.sample_mask.is_some() {
            return Ok(());
        }
        self.constraint.compute_mask()?;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.constraint = self.initial.deep_clone();
        self.committed_len = 0;
    }
}
