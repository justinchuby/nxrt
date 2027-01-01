use super::*;

impl ContentConstraint {
    pub(super) fn token_allowed(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
        budget: Option<&Arc<fancy_regex::budget::ExecutionBudget>>,
    ) -> anyhow::Result<bool> {
        Self::admit_preview(
            self.inspect(state, id, scope, budget)
                .map_err(crate::decoded_text_control::classify),
        )
    }

    pub(super) fn admit_preview(result: anyhow::Result<bool>) -> anyhow::Result<bool> {
        match result {
            Err(error) if crate::decoded_text_control::decoded_text_resource_limit(&error) => Err(error),
            Err(error)
                if error.is::<crate::channel_xml::InvalidChannelArguments>()
                    || matches!(error.downcast_ref::<nxrt_metadata::tool_protocol::channel_xml::ChannelXmlError>(), Some(nxrt_metadata::tool_protocol::channel_xml::ChannelXmlError::Malformed(_)))
                    || error.is::<crate::strip_domain::UndefinedStripBoundary>()
                    || error.is::<std::str::Utf8Error>()
                    || error.is::<IncompleteResponseUtf8>()
                    || error.is::<MissingResponseField>()
                    || error.is::<ResponseBufferExceeded>()
                    || error.is::<GrammarByteBudgetExceeded>()
                    || error.is::<ByteStreamBufferExceeded>()
                    || error.is::<NonMonotonicText>()
                    || error.is::<InvalidJsonEscape>()
                    || error.is::<NonMonotonicProjection>()
                    || error.is::<crate::contextual_decoder::DecoderOutputExceeded>() =>
            {
                Ok(false)
            }
            result => result,
        }
    }

    /// Test end of the logical decoded text without inventing an EOS token.
    /// Ordinary ending tokens may contain real grammar characters; checking a
    /// candidate ending is therefore different from checking existing output.
    pub(crate) fn can_finish(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<bool> {
        let mut prepared = self.prepare(context, scope)?;
        self.can_finish_prepared(context, &mut prepared)
    }

    pub(crate) fn can_finish_prepared(
        &self,
        context: &ProcessorContext,
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<bool> {
        self.allowed_next_tokens(context, TokenCandidateSource::empty(), &mut [], prepared)?;
        let mut state = self.state.lock().map_err(|_| anyhow::anyhow!("response content constraint state is poisoned; restart generation with a fresh constraint"))?;
        self.finish_state(&mut state, prepared.allocation_scope())
    }

    pub(super) fn finish_state(
        &self,
        state: &mut State,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<bool> {
        if state.ended {
            return Ok(true);
        }
        let mut decoder = state.decoder.try_clone(scope)?;
        Self::admit_preview((|| {
            let pending = match (&self.codec, &mut decoder) {
                (Codec::Bytes(_), DecoderState::Bytes(state)) => state.finish(self.max_bytes)?,
                (Codec::Contextual(_), DecoderState::Contextual(state)) => {
                    state.finish()?.into_bytes()
                }
                (Codec::Canonical(tokenizer), DecoderState::Canonical(state)) => {
                    state.bind(scope)?.finish(tokenizer)?.into_bytes()
                }
                _ => anyhow::bail!(
                    "logical completion decoder does not match its tokenizer contract; restart generation with a fresh constraint"
                ),
            };
            let State {
                projection,
                json,
                raw,
                normalized,
                ..
            } = state;
            projection.with_preview(&pending, true, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    true,
                    self.normalization,
                )
            })
        })())
    }

    pub(super) fn decode(
        &self,
        decoder: &mut DecoderState,
        id: TokenId,
        terminal: bool,
        preview: bool,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Vec<u8>> {
        match (&self.codec, decoder) {
            (Codec::Contextual(_), DecoderState::Contextual(state)) => {
                let mut text = state.step(id)?;
                if terminal {
                    text.push_str(&state.finish()?);
                }
                Ok(text.into_bytes())
            }
            (Codec::Bytes(contract), DecoderState::Bytes(state)) => {
                let piece = contract
                    .pieces
                    .get(id as usize)
                    .context("content grammar token has no declared byte piece")?;
                let mut bytes = state
                    .step(piece, contract.kinds[id as usize], self.max_bytes)?
                    .into_owned();
                state.check_buffer(self.max_bytes)?;
                if terminal {
                    bytes.extend(state.finish(self.max_bytes.saturating_sub(bytes.len()))?);
                }
                Ok(bytes)
            }
            (Codec::Canonical(tokenizer), DecoderState::Canonical(state)) => {
                let state = state.bind(scope)?;
                let mut text = state.step(tokenizer, id)?;
                if terminal {
                    text.push_str(&state.finish(tokenizer)?);
                } else if preview {
                    text.push_str(&state.try_clone()?.finish(tokenizer)?);
                }
                Ok(text.into_bytes())
            }
            _ => anyhow::bail!(
                "content grammar decoder state does not match its resolved tokenizer contract; restart generation with a fresh constraint"
            ),
        }
    }

    pub(super) fn advance(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        state.history.ensure_append()?;
        let bytes = self.decode(
            &mut state.decoder,
            id,
            self.endings.contains(&id),
            false,
            scope,
        )?;
        self.advance_bytes(state, &bytes, self.endings.contains(&id))?;
        state.history.push(id)?;
        state.ended = self.endings.contains(&id);
        Ok(())
    }

    pub(super) fn advance_bytes(
        &self,
        state: &mut State,
        bytes: &[u8],
        terminal: bool,
    ) -> anyhow::Result<()> {
        let retained = match &state.decoder {
            DecoderState::Bytes(decoder) => decoder.retained_bytes(),
            _ => 0,
        };
        if state
            .projection
            .retained_bytes()
            .checked_add(bytes.len())
            .and_then(|size| size.checked_add(retained))
            .is_none_or(|size| size > self.max_bytes)
        {
            return Err(ResponseBufferExceeded {
                limit: self.max_bytes,
            }
            .into());
        }
        state.projection.commit(bytes)?;
        let raw = if terminal {
            state.projection.content(true)?
        } else {
            state.projection.content(false)?
        };
        if projection_extension(&raw, &state.raw, terminal, "content")?.is_some() {
            let normalized = self.normalization.parse(&raw)?;
            if let Some(suffix) = normalized
                .canonical()
                .strip_prefix(state.normalized.canonical())
            {
                state.json.commit(suffix.as_bytes())?;
            } else {
                state
                    .json
                    .replace_prefix(normalized.canonical().as_bytes())?;
            }
            state.raw = raw;
            state.normalized = normalized;
        }
        Ok(())
    }
}
