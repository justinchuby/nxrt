//! Plan a bounded input without accessing a model, session or tool.
//! The caller owns a snapshot of the source revisions and supplies the
//! renderer/tokenizer and summarizer. Revalidate the snapshot before use.
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    ops::Range,
};

/// Stable identity of an input within a caller's revision snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source<'a> {
    pub name: &'a str,
    pub revision: &'a str,
}

impl Source<'_> {
    fn is_current(self, revisions: &BTreeMap<&str, &str>) -> bool {
        revisions.get(self.name).copied() == Some(self.revision)
    }
}

/// Priorities order candidates within each pass. Lower goes first, then
/// earlier input order. Only pinned segments are guaranteed to survive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retention {
    Pinned,
    /// Preserve verbatim or remove.
    Prunable(u32),
    /// Permit a summary before the pruning pass. The summary can be pruned.
    Summarizable(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    /// Unique within this input and stable across revisions.
    pub id: &'a str,
    pub source: Source<'a>,
    pub text: &'a str,
    pub retention: Retention,
}

/// One output segment and its original input. Summaries retain provenance
/// and never replace the caller's original text.
#[derive(Debug)]
pub struct Piece<'a> {
    pub original: Segment<'a>,
    summary: Option<String>,
}

impl Piece<'_> {
    pub fn text(&self) -> &str {
        self.summary.as_deref().unwrap_or(self.original.text)
    }

    pub fn is_summary(&self) -> bool {
        self.summary.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Omission {
    /// Source revision missing or superseded.
    Stale,
    Budget,
}

#[derive(Debug)]
pub struct Proposal<'a> {
    pieces: Vec<Piece<'a>>,
    omitted: Vec<(Segment<'a>, Omission)>,
    tokens: usize,
    evaluations: usize,
}

/// Half-open piece indices. Only a span starting at zero on both sides
/// can be a causal prefix candidate. Neither text nor position proves
/// equivalence of model inputs or grants reuse of model state.
#[derive(Debug, PartialEq, Eq)]
pub struct UnchangedSpan {
    pub previous: Range<usize>,
    pub current: Range<usize>,
}

impl<'a> Proposal<'a> {
    pub fn pieces(&self) -> &[Piece<'a>] {
        &self.pieces
    }

    /// Removed segments in decision order. Stale inputs precede budget pruning.
    pub fn omitted(&self) -> &[(Segment<'a>, Omission)] {
        &self.omitted
    }

    /// Cost returned by the caller for this complete proposal.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Number of planning attempts, including declined summaries.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Check retained origins against a later snapshot before submission.
    /// This does not fence edits or replace an engine session version.
    pub fn first_stale(&self, revisions: &BTreeMap<&str, &str>) -> Option<&Segment<'a>> {
        self.pieces
            .iter()
            .map(|p| &p.original)
            .find(|s| !s.source.is_current(revisions))
    }

    /// Match stable IDs, revisions, original text and summary results.
    /// An unchanged suffix after an edit is still reported separately.
    pub fn unchanged_spans(&self, previous: &Proposal<'_>) -> Vec<UnchangedSpan> {
        let index: BTreeMap<_, _> = previous
            .pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.original.id, (i, p)))
            .collect();
        let mut spans: Vec<UnchangedSpan> = Vec::new();
        for (current, piece) in self.pieces.iter().enumerate() {
            let Some(&(old, prior)) = index.get(piece.original.id) else {
                continue;
            };
            if prior.original.source != piece.original.source
                || prior.original.text != piece.original.text
                || prior.summary != piece.summary
            {
                continue;
            }
            if let Some(last) = spans.last_mut()
                && last.previous.end == old
                && last.current.end == current
            {
                last.previous.end += 1;
                last.current.end += 1;
            } else {
                spans.push(UnchangedSpan {
                    previous: old..old + 1,
                    current: current..current + 1,
                });
            }
        }
        spans
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Allowance remaining after reserving output and any external overhead.
    pub max_tokens: usize,
    /// One evaluation for the initial input, then one per summary attempt
    /// (even if declined) or removal. Each can cause at most one full render.
    pub max_evaluations: usize,
}

pub type CallbackError = Box<dyn Error + Send + Sync>;

#[derive(Debug)]
pub enum PlanError {
    InvalidSegment { index: usize },
    DuplicateId(String),
    StalePin(String),
    Measurement(CallbackError),
    Summary { id: String, cause: CallbackError },
    EvaluationLimit(usize),
    CannotFit { pinned_tokens: usize, limit: usize },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSegment { index } => write!(
                f,
                "segment {index} needs a nonempty ID, source name and revision"
            ),
            Self::DuplicateId(id) => {
                write!(f, "duplicate segment {id:?}, assign distinct stable IDs")
            }
            Self::StalePin(id) => write!(
                f,
                "pinned segment {id:?} is stale or unverified, refresh its source revision"
            ),
            Self::Measurement(_) => write!(
                f,
                "cannot measure the rendered input, check the tokenizer and template"
            ),
            Self::Summary { id, .. } => write!(
                f,
                "cannot summarize {id:?}, retry or choose a different retention policy"
            ),
            Self::EvaluationLimit(limit) => write!(
                f,
                "context planning exhausted {limit} evaluations, group segments or raise max_evaluations"
            ),
            Self::CannotFit {
                pinned_tokens,
                limit,
            } => write!(
                f,
                "pinned input needs {pinned_tokens} tokens, reduce pins or raise the {limit} token budget"
            ),
        }
    }
}
impl Error for PlanError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Measurement(cause) | Self::Summary { cause, .. } => Some(cause.as_ref()),
            _ => None,
        }
    }
}

/// Filter stale inputs, try permitted summaries, then prune until the
/// complete rendered input fits. A summary is retained only on a strict
/// reduction in total cost. Return None from the callback to decline it.
/// Cost need not be additive or monotone. This is a deterministic greedy
/// policy. No partial plan escapes on failure. Return the same cost
/// for identical rendered inputs throughout planning and submission.
pub fn compact<'a>(
    input: &[Segment<'a>],
    revisions: &BTreeMap<&str, &str>,
    budget: Budget,
    mut measure: impl FnMut(&[Piece<'a>]) -> Result<usize, CallbackError>,
    mut summarize: impl FnMut(&Segment<'a>) -> Result<Option<String>, CallbackError>,
) -> Result<Proposal<'a>, PlanError> {
    let mut seen = BTreeSet::new();
    let mut pieces = Vec::new();
    let mut omitted = Vec::new();
    let mut candidates = Vec::new();
    for (index, &segment) in input.iter().enumerate() {
        let source = segment.source;
        if [segment.id, source.name, source.revision]
            .iter()
            .any(|s| s.is_empty())
        {
            return Err(PlanError::InvalidSegment { index });
        }
        if !seen.insert(segment.id) {
            return Err(PlanError::DuplicateId(segment.id.to_owned()));
        }
        if !source.is_current(revisions) {
            if segment.retention == Retention::Pinned {
                return Err(PlanError::StalePin(segment.id.to_owned()));
            }
            omitted.push((segment, Omission::Stale));
            continue;
        }
        if let Retention::Summarizable(priority) | Retention::Prunable(priority) = segment.retention
        {
            candidates.push((priority, pieces.len(), segment.id));
        }
        pieces.push(Piece {
            original: segment,
            summary: None,
        });
    }
    let mut evaluations = 0;
    let mut admit = || {
        if evaluations >= budget.max_evaluations {
            return Err(PlanError::EvaluationLimit(evaluations));
        }
        evaluations += 1;
        Ok(())
    };
    let mut cost = |parts: &[Piece<'a>]| measure(parts).map_err(PlanError::Measurement);
    admit()?;
    let mut tokens = cost(&pieces)?;
    if tokens > budget.max_tokens {
        candidates.sort_unstable();
        for &(_, i, _) in &candidates {
            let segment = pieces[i].original;
            if !matches!(segment.retention, Retention::Summarizable(_)) {
                continue;
            }
            admit()?;
            let Some(summary) = summarize(&segment).map_err(|cause| PlanError::Summary {
                id: segment.id.to_owned(),
                cause,
            })?
            else {
                continue;
            };
            pieces[i].summary = Some(summary);
            let next = cost(&pieces)?;
            if next < tokens {
                tokens = next;
                if tokens <= budget.max_tokens {
                    break;
                }
            } else {
                pieces[i].summary = None;
            }
        }
        // Candidate indices refer to the unpruned list. Resolve by unique
        // ID after each removal so the remaining pieces stay in input order.
        for (_, _, id) in candidates {
            if tokens <= budget.max_tokens {
                break;
            }
            admit()?;
            pieces.retain(|piece| {
                if piece.original.id == id {
                    omitted.push((piece.original, Omission::Budget));
                    false
                } else {
                    true
                }
            });
            tokens = cost(&pieces)?;
        }
    }
    if tokens > budget.max_tokens {
        return Err(PlanError::CannotFit {
            pinned_tokens: tokens,
            limit: budget.max_tokens,
        });
    }
    Ok(Proposal {
        pieces,
        omitted,
        tokens,
        evaluations,
    })
}

#[cfg(test)]
mod tests;
