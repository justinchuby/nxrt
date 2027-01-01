use super::*;

/// Immutable byte-prefix and declared ending roles shared by repeated stages.
pub(crate) struct InfillContract {
    pub(super) pieces: Vec<Vec<u8>>,
    pub(super) positions: HashMap<usize, usize>,
    pub(super) prefixes: Vec<std::ops::Range<usize>>,
    pub(super) endings: std::collections::BTreeSet<usize>,
    pub(super) fallback: usize,
}

impl InfillContract {
    pub(crate) fn new(
        tokenizer: &nxrt_model_io::Tokenizer,
        endings: Vec<TokenId>,
        fallback: TokenId,
    ) -> anyhow::Result<Self> {
        let ids = tokenizer.token_id_inventory().ids();
        let mut bytes = crate::tokenization::token_pieces(tokenizer, ids).context(
            "infill requires lossless tokenizer byte pieces; repair the tokenizer decoder",
        )?;
        let specials = tokenizer.inner().get_added_tokens_decoder();
        for (id, piece) in ids.iter().zip(&mut bytes) {
            if specials.get(id).is_some_and(|token| token.special) {
                piece.clear();
            }
        }
        Self::from_pieces(ids.iter().copied(), bytes, endings, fallback)
    }
    pub(super) fn from_pieces(
        ids: impl ExactSizeIterator<Item = TokenId>,
        bytes: Vec<Vec<u8>>,
        endings: Vec<TokenId>,
        fallback: TokenId,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            ids.len() == bytes.len(),
            "infill tokenizer byte pieces must match the vocabulary ids"
        );
        anyhow::ensure!(
            !endings.is_empty() && endings.contains(&fallback),
            "infill requires a declared end-of-turn/EOS fallback in the effective EOS set; declare package.tokenizer.special_tokens.eos_token_id"
        );
        let mut entries: Vec<_> = ids.zip(bytes).collect();
        entries.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let positions: HashMap<_, _> = entries
            .iter()
            .enumerate()
            .map(|(position, (id, _))| (*id as usize, position))
            .collect();
        anyhow::ensure!(
            positions.len() == entries.len(),
            "infill tokenizer byte pieces repeat a token id; repair the tokenizer vocabulary contract"
        );
        for id in &endings {
            anyhow::ensure!(
                positions.contains_key(&(*id as usize)),
                "infill ending token {id} is absent from the tokenizer vocabulary; repair the package token facts"
            );
        }
        let pieces: Vec<_> = entries.into_iter().map(|(_, bytes)| bytes).collect();
        let prefixes = pieces
            .iter()
            .map(|piece| {
                let start = pieces.partition_point(|other| other.as_slice() < piece.as_slice());
                let end = pieces.partition_point(|other| {
                    other.as_slice() < piece.as_slice() || other.starts_with(piece)
                });
                start..end
            })
            .collect();
        Ok(Self {
            pieces,
            positions,
            prefixes,
            endings: endings.into_iter().map(|id| id as usize).collect(),
            fallback: fallback as usize,
        })
    }
}

pub(super) fn retain_indices(
    indices: &mut [usize],
    length: &mut usize,
    mut keep: impl FnMut(usize) -> bool,
) {
    let mut retained = 0;
    for position in 0..*length {
        let id = indices[position];
        if keep(id) {
            indices[retained] = id;
            retained += 1;
        }
    }
    *length = retained;
}

/// Range minimum over live candidate ranks in lexicographic byte-piece order.
/// Each merge removes a candidate, so indexed prefix traversal performs at most
/// O(V) merges and O(V log V) work, retaining upstream's probability-rank order.
pub(super) struct LivePrefixRanks {
    pub(super) base: usize,
    pub(super) nodes: ProcessorArray<usize>,
}

impl LivePrefixRanks {
    pub(super) fn new(size: usize, mut nodes: ProcessorArray<usize>) -> anyhow::Result<Self> {
        let base = size
            .max(1)
            .checked_next_power_of_two()
            .context("infill vocabulary is too large for the host prefix index")?;
        let size = base
            .checked_mul(2)
            .context("infill prefix index size overflows the host address space")?;
        anyhow::ensure!(
            nodes.len() == size,
            "infill prepared prefix index has {} entries, expected {size}; prepare this vocabulary geometry",
            nodes.len()
        );
        nodes.as_mut_slice().fill(usize::MAX);
        Ok(Self { base, nodes })
    }
    pub(super) fn set(&mut self, position: usize, rank: usize) {
        let mut at = self.base + position;
        self.nodes.as_mut_slice()[at] = rank;
        while at > 1 {
            at /= 2;
            self.nodes.as_mut_slice()[at] = self.nodes[2 * at].min(self.nodes[2 * at + 1]);
        }
    }
    pub(super) fn first(&self, range: std::ops::Range<usize>) -> Option<usize> {
        let mut left = self.base + range.start;
        let mut right = self.base + range.end;
        let mut best = usize::MAX;
        while left < right {
            if left % 2 == 1 {
                best = best.min(self.nodes[left]);
                left += 1;
            }
            if right % 2 == 1 {
                right -= 1;
                best = best.min(self.nodes[right]);
            }
            left /= 2;
            right /= 2;
        }
        (best != usize::MAX).then_some(best)
    }
}

pub(crate) struct InfillProcessor {
    pub(crate) contract: std::sync::Arc<InfillContract>,
}

impl LogitProcessor for InfillProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        let tree = self
            .contract
            .pieces
            .len()
            .max(1)
            .checked_next_power_of_two()
            .and_then(|base| base.checked_mul(2))
            .context("infill prefix geometry overflows; reduce vocabulary")?;
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Scratch)],
            &[logits_len, tree, logits_len, logits_len],
            &[logits_len],
            &[],
        )
    }

    fn needs_candidate_identity(&self) -> bool {
        true
    }
    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let indices = _workspace.take_indices(3)?;
        let hard_allowed = _workspace.take_flags(0)?;
        let mut candidates = SamplingCandidates {
            indices,
            hard_allowed,
            length: logits.len(),
        };
        candidates.reset(logits);
        self.process_with_candidates(logits, context, &mut candidates, _workspace)
    }
    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        anyhow::ensure!(
            count == logits.len(),
            "infill requires candidate identities after truncation; execute it through ProcessorChain"
        );
        let indices = _workspace.take_indices(3)?;
        let hard_allowed = _workspace.take_flags(0)?;
        let mut candidates = SamplingCandidates {
            indices,
            hard_allowed,
            length: logits.len(),
        };
        candidates.reset(logits);
        self.process_with_candidates(logits, context, &mut candidates, _workspace)?;
        Ok(candidates.len())
    }
    fn process_with_candidates(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let contract = &self.contract;
        let mut ranked_owner = _workspace.take_indices(0)?;
        let mut ranked_length = candidates.len();
        ranked_owner.as_mut_slice()[..ranked_length].copy_from_slice(candidates.indices());
        let ranked = &mut ranked_owner.as_mut_slice()[..ranked_length];
        ranked.sort_unstable_by(|&a, &b| compare_candidate_logits(a, b, logits));
        let maximum=ranked.first().map(|&id|logits[id]).filter(|v|v.is_finite()).context("infill has no finite candidate to normalize; reduce penalties/token bans or inspect model logits")?;
        let mut weights_owner = _workspace.take_floats(0)?;
        let weights = weights_owner.as_mut_slice();
        let mut total = 0.0_f32;
        for &id in ranked.iter() {
            let weight = if logits[id].is_nan() {
                0.0
            } else {
                (logits[id] - maximum).exp()
            };
            weights[id] = weight;
            total += weight;
        }
        anyhow::ensure!(
            total.is_finite() && total > 0.0,
            "infill candidate normalization failed; provide finite model logits and at least one available token"
        );
        let mut text_mass = 0.0;
        let mut ending_mass = 0.0;
        for &id in ranked.iter() {
            weights[id] /= total;
            if contract.endings.contains(&id) {
                ending_mass += weights[id];
            } else {
                text_mass += weights[id];
            }
        }
        if 3.0 * ending_mass * ranked.len() as f32 > text_mass {
            candidates.retain(|id| contract.endings.contains(&id));
            for &id in ranked.iter() {
                if !contract.endings.contains(&id) {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
            return Ok(());
        }
        let mut tree = LivePrefixRanks::new(contract.pieces.len(), _workspace.take_indices(1)?)?;
        let mut leaves_owner = _workspace.take_indices(2)?;
        let leaves = leaves_owner.as_mut_slice();
        leaves.fill(usize::MAX);
        for (rank, &id) in ranked.iter().enumerate() {
            if logits[id].is_nan() || logits[id] == f32::NEG_INFINITY {
                continue;
            }
            let leaf=*contract.positions.get(&id).with_context(||format!("infill candidate token {id} has no tokenizer byte piece; repair the tokenizer/model vocabulary contract"))?;
            leaves[rank] = leaf;
            tree.set(leaf, rank);
        }
        for (rank, &id) in ranked.iter().enumerate() {
            if logits[id] == f32::NEG_INFINITY || logits[id].is_nan() {
                continue;
            }
            let leaf = (leaves[rank] != usize::MAX)
                .then_some(leaves[rank])
                .context("infill live candidate lost its byte-piece index")?;
            if contract.pieces[leaf].is_empty() {
                continue;
            }
            tree.set(leaf, usize::MAX);
            while let Some(other_rank) = tree.first(contract.prefixes[leaf].clone()) {
                let other = ranked[other_rank];
                if weights[other] > weights[id] {
                    weights[other] += weights[id];
                    weights[id] = 0.0;
                    logits[id] = f32::NEG_INFINITY;
                    break;
                } else {
                    weights[id] += weights[other];
                    weights[other] = 0.0;
                    logits[other] = f32::NEG_INFINITY;
                    tree.set(
                        (leaves[other_rank] != usize::MAX)
                            .then_some(leaves[other_rank])
                            .context("infill merged candidate lost its byte-piece index")?,
                        usize::MAX,
                    );
                }
            }
            if logits[id] != f32::NEG_INFINITY {
                tree.set(leaf, rank);
            }
        }
        let mut non_endings = 0;
        let mut retained_mass = 0.0;
        retain_indices(ranked, &mut ranked_length, |id| {
            let end = contract.endings.contains(&id);
            let keep = end || weights[id] >= 0.2;
            if keep {
                retained_mass += weights[id];
                if !end {
                    non_endings += 1;
                }
            } else {
                logits[id] = f32::NEG_INFINITY;
            }
            keep
        });
        if non_endings == 0 {
            anyhow::ensure!(
                contract.fallback < logits.len(),
                "infill end token {} is outside model logits; repair the tokenizer/model token contract",
                contract.fallback
            );
            anyhow::ensure!(
                candidates.hard_allowed.get(contract.fallback) == Some(&true),
                "infill needs end token {} but its input/model logit or a mandatory token/grammar mask excludes it; permit a declared ending token or relax infill filtering",
                contract.fallback
            );
            logits.fill(f32::NEG_INFINITY);
            logits[contract.fallback] = 1.0;
            candidates.indices.as_mut_slice()[0] = contract.fallback;
            candidates.length = 1;
            return Ok(());
        }
        let threshold = 1.0 / (non_endings + 1) as f32;
        retain_indices(ranked, &mut ranked_length, |id| {
            weights[id] /= retained_mass;
            let keep = contract.endings.contains(&id) || weights[id] >= threshold;
            if !keep {
                logits[id] = f32::NEG_INFINITY;
            }
            keep
        });
        candidates.indices = ranked_owner;
        candidates.length = ranked_length;
        Ok(())
    }
    fn name(&self) -> &str {
        "infill"
    }
}
