use super::*;

impl ContentConstraint {
    /// Explore actual eligible token continuations of delayed literal output.
    /// A held pattern prefix is not an unconditional provisional text suffix.
    pub(super) fn literal_can_continue(
        &self,
        state: &mut State,
        bytes: Vec<u8>,
        decoder: ByteStreamState,
    ) -> anyhow::Result<bool> {
        use std::collections::VecDeque;
        let limits = self.frontier_limits;
        limits.require(
            FrontierResource::RetainedBytes,
            bytes
                .len()
                .saturating_add(decoder.storage_bytes())
                .saturating_add(std::mem::size_of::<(Vec<u8>, ByteStreamState)>()),
            "literal Replace initial state",
        )?;
        let Codec::Bytes(contract) = &self.codec else {
            unreachable!("literal state owns byte codec")
        };
        let mut ids = self.vocabulary.iter().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        let mut catalogue_work = 0usize;
        for id in &ids {
            catalogue_work = catalogue_work
                .checked_add(contract.pieces[*id as usize].len())
                .and_then(|n| n.checked_add(64))
                .context("literal continuation catalogue work overflow")?;
        }
        limits.require(
            FrontierResource::ByteWork,
            catalogue_work,
            "literal vocabulary catalogue",
        )?;
        let mut pieces = HashSet::new();
        ids.retain(|id| {
            pieces.insert((
                contract.kinds[*id as usize],
                contract.pieces[*id as usize].as_slice(),
                self.endings.contains(id),
            ))
        });
        let mut queue = VecDeque::from([(bytes, decoder)]);
        #[expect(
            clippy::mutable_key_type,
            reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
        )]
        let mut visited = HashSet::new();
        let mut memory = 0usize;
        let mut work = 0usize;
        let mut byte_work = 0usize;
        let mut transform_work = crate::byte_stream::StreamWork::new(limits.byte_work);
        while let Some((output, decoder)) = queue.pop_front() {
            transform_work.charge(
                output.len() + decoder.storage_bytes(),
                "literal continuation EOF clone",
            )?;
            let mut terminal = output.clone();
            terminal.extend(decoder.clone().finish_with_work(
                self.max_bytes.saturating_sub(terminal.len()),
                &mut transform_work,
            )?);
            if Self::admit_preview(state.projection.with_preview(&terminal, true, |view| {
                Self::inspect_grammar(
                    view,
                    &mut state.json,
                    &state.raw,
                    state.normalized.canonical(),
                    true,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            #[expect(
                clippy::mutable_key_type,
                reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
            )]
            let mut effects = HashSet::new();
            let mut effect_memory = 0usize;
            for &id in &ids {
                work = work
                    .checked_add(1)
                    .context("literal decoder viability work overflow")?;
                limits.require(FrontierResource::Transitions, work, "literal Replace")?;
                let piece = contract
                    .pieces
                    .get(id as usize)
                    .context("literal continuation token is absent from byte vocabulary")?;
                if piece.is_empty() && !self.endings.contains(&id) && !contract.has_token_events() {
                    continue;
                }
                byte_work = byte_work
                    .checked_add(piece.len())
                    .and_then(|n| n.checked_add(decoder.storage_bytes()))
                    .and_then(|n| n.checked_add(output.len()))
                    .context("literal decoder byte-work overflow")?;
                limits.require(FrontierResource::ByteWork, byte_work, "literal Replace")?;
                let mut next = decoder.clone();
                let mut emitted = output.clone();
                if self.render_stop || !self.endings.contains(&id) {
                    emitted.extend_from_slice(&next.step_with_work(
                        piece,
                        contract.kinds[id as usize],
                        self.max_bytes.saturating_sub(emitted.len()),
                        &mut transform_work,
                    )?);
                }
                let terminal = self.endings.contains(&id);
                if terminal {
                    emitted.extend(next.finish_with_work(
                        self.max_bytes.saturating_sub(emitted.len()),
                        &mut transform_work,
                    )?);
                }
                if state
                    .projection
                    .retained_bytes()
                    .checked_add(emitted.len())
                    .and_then(|n| n.checked_add(next.retained_bytes()))
                    .is_none_or(|n| n > self.max_bytes)
                {
                    continue;
                }
                if !Self::admit_preview(state.projection.with_preview(
                    &emitted,
                    terminal,
                    |view| {
                        Self::inspect_grammar(
                            view,
                            &mut state.json,
                            &state.raw,
                            state.normalized.canonical(),
                            terminal,
                            self.normalization,
                        )
                    },
                ))? {
                    continue;
                }
                if terminal || next.retained_bytes() == 0 {
                    return Ok(true);
                }
                let effect = (emitted, next);
                if effects.contains(&effect) {
                    continue;
                }
                let effect_bytes = effect
                    .0
                    .len()
                    .checked_add(effect.1.storage_bytes())
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|n| n.checked_add(128))
                    .context("literal decoder effect memory overflow")?;
                effect_memory = effect_memory
                    .checked_add(effect_bytes)
                    .context("literal effect memory overflow")?;
                limits.require(
                    FrontierResource::RetainedBytes,
                    memory.saturating_add(effect_memory),
                    "literal Replace effects",
                )?;
                effects.insert(effect.clone());
                let (emitted, next) = effect;

                if emitted == output && next == decoder {
                    continue;
                }
                let key = (emitted, next);
                if visited.contains(&key) {
                    continue;
                }
                memory = memory
                    .checked_add(
                        4usize.saturating_mul(
                            key.0.len() + key.1.storage_bytes() + size_of_val(&key),
                        ) + 128,
                    )
                    .context("literal decoder viability memory overflow")?;
                limits.require(
                    FrontierResource::States,
                    visited.len().saturating_add(1),
                    "literal Replace",
                )?;
                limits.require(FrontierResource::RetainedBytes, memory, "literal Replace")?;
                visited.insert(key.clone());
                queue.push_back(key);
            }
        }
        Ok(false)
    }

    /// When the full delayed tail is invalid, release only those prefixes which
    /// an actual continuation of this decoder can expose before ending.
    pub(super) fn suffix_can_end(
        &self,
        state: &mut State,
        bytes: Vec<u8>,
        decoder: ByteStreamState,
    ) -> anyhow::Result<bool> {
        use std::collections::VecDeque;
        let limits = self.frontier_limits;
        limits.require(
            FrontierResource::RetainedBytes,
            bytes
                .len()
                .saturating_add(decoder.storage_bytes())
                .saturating_add(std::mem::size_of::<(Vec<u8>, ByteStreamState)>()),
            "trailing Strip initial state",
        )?;
        let mut transform_work = crate::byte_stream::StreamWork::new(limits.byte_work);
        let mut transitions = 0usize;
        let mut memory = 0usize;
        #[expect(
            clippy::mutable_key_type,
            reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
        )]
        let mut visited = HashSet::new();
        let mut queue = VecDeque::from([(bytes, decoder)]);
        while let Some((bytes, decoder)) = queue.pop_front() {
            let mut terminal = bytes.clone();
            terminal.extend(
                decoder
                    .clone()
                    .finish_with_work(self.max_bytes, &mut transform_work)?,
            );
            if Self::admit_preview(state.projection.with_preview(&terminal, true, |view| {
                Self::inspect_grammar(
                    view,
                    &mut state.json,
                    &state.raw,
                    state.normalized.canonical(),
                    true,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            for continuation in decoder.suffix_continuations() {
                transitions = transitions.saturating_add(1);
                limits.require(FrontierResource::Transitions, transitions, "trailing Strip")?;
                let mut next = decoder.clone();
                let mut output = bytes.clone();
                output.extend_from_slice(&next.step_with_work(
                    &continuation,
                    crate::byte_stream::BytePieceKind::Text,
                    self.max_bytes,
                    &mut transform_work,
                )?);
                if state
                    .projection
                    .retained_bytes()
                    .checked_add(output.len())
                    .and_then(|size| size.checked_add(next.retained_bytes()))
                    .is_none_or(|size| size > self.max_bytes)
                {
                    continue;
                }
                if !Self::admit_preview(state.projection.with_preview(&output, false, |view| {
                    Self::inspect_grammar(
                        view,
                        &mut state.json,
                        &state.raw,
                        state.normalized.canonical(),
                        false,
                        self.normalization,
                    )
                }))? {
                    continue;
                }
                let key = (output, next);
                if visited.contains(&key) {
                    continue;
                }
                memory = memory.saturating_add(
                    4 * (key.0.len() + key.1.storage_bytes() + std::mem::size_of_val(&key)) + 128,
                );
                limits.require(
                    FrontierResource::States,
                    visited.len().saturating_add(1),
                    "trailing Strip",
                )?;
                limits.require(FrontierResource::RetainedBytes, memory, "trailing Strip")?;
                visited.insert(key.clone());
                queue.push_back(key);
            }
        }
        Ok(false)
    }
}
