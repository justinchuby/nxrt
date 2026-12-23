//! Absolute input boundaries, independent of the physical history layout.
//! A boundary n means that exactly the first n inputs have been consumed.
use anyhow::{Result, ensure};
use nxrt_kv::{KvError, PagedKvCache, SequenceId};
use std::ops::{Range, RangeInclusive};

/// A union of complete restore intervals for one group or a set of groups.
/// A single snapshot at n is n..=n. The owner must prove coverage, including
/// any required sink rows, partially filled records and pending state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecoveryCuts(Vec<RangeInclusive<usize>>);

impl RecoveryCuts {
    /// Coverage of a fixed sink prefix and the last `window` rows at each cut.
    /// Use usize::MAX for full attention. This proves row availability only,
    /// not permission to rewind the backing or restore another state group.
    pub fn attention(
        cache: &PagedKvCache,
        seq: SequenceId,
        sinks: usize,
        window: usize,
    ) -> Result<Self, KvError> {
        let retained = cache.retained_range(seq)?;
        let prefix = cache
            .page_table
            .sequence_sink_len(seq)
            .ok_or(KvError::SequenceNotFound(seq))?;
        let mut cuts = Self::default();
        if retained.start <= prefix {
            cuts.push(0, retained.end);
            return Ok(cuts);
        }
        // Every row through the pinned prefix is present. Beyond it the
        // required prefix and tail must both avoid [prefix, retained.start).
        cuts.push(0, prefix);
        if sinks <= prefix {
            if window == 0 {
                cuts.push(0, retained.end);
            } else if window <= retained.len() {
                cuts.push(retained.start + window, retained.end);
            }
        }
        Ok(cuts)
    }

    pub fn new(ranges: impl IntoIterator<Item = RangeInclusive<usize>>) -> Result<Self> {
        let mut ranges: Vec<_> = ranges.into_iter().collect();
        ranges.sort_unstable_by_key(|range| *range.start());
        let mut cuts = Self::default();
        for range in ranges {
            ensure!(
                !range.is_empty(),
                "empty restore interval {range:?}, supply ordered inclusive endpoints"
            );
            cuts.push(*range.start(), *range.end());
        }
        Ok(cuts)
    }

    fn push(&mut self, start: usize, end: usize) {
        if let Some(last) = self.0.last_mut()
            && start <= last.end().saturating_add(1)
        {
            *last = *last.start()..=end.max(*last.end());
        } else {
            self.0.push(start..=end);
        }
    }

    /// Sweep interval endpoints. Never walk the individual tokens of a history.
    pub fn intersect(&self, other: &Self) -> Self {
        let mut cuts = Self::default();
        let (mut a, mut b) = (self.0.iter().peekable(), other.0.iter().peekable());
        while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
            let start = *x.start().max(y.start());
            let end = *x.end().min(y.end());
            if start <= end {
                cuts.push(start, end);
            }
            if x.end() <= y.end() {
                a.next();
            } else {
                b.next();
            }
        }
        cuts
    }

    /// The latest common boundary at or before a verified input match.
    /// None means no restore is possible, even at zero.
    pub fn plan(&self, matched: usize) -> Option<RecoveryPlan> {
        let count = self.0.partition_point(|r| *r.start() <= matched);
        let last = self.0.get(count.checked_sub(1)?)?;
        Some(RecoveryPlan {
            direct: matched.min(*last.end()),
            matched,
        })
    }
}

/// A plan grants no authority to restore. The owning version must stay pinned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryPlan {
    pub(super) direct: usize,
    pub(super) matched: usize,
}

impl RecoveryPlan {
    pub fn matched(self) -> usize {
        self.matched
    }
    pub fn direct(self) -> usize {
        self.direct
    }
    pub fn replay(self) -> Range<usize> {
        self.direct..self.matched
    }
}
