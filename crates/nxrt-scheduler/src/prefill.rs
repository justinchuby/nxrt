//! Chunked prefill admission and fair service across reusable batch slots.

/// Adaptive chunked-prefill pacer that protects active decode latency (ITL)
/// when new prompts arrive mid-batch.
///
/// Mirrors the decode-repay pacing discipline:
/// - Chunk size shrinks as concurrent decode rows rise (`512` with 0
///   active decoders, `256` with 1-2 active decoders, `128` with 3+ active
///   decoders).
/// - Each prefill chunk charges a quarter of its wall time (ms) as `prefill_debt_ms`
///   (capped at `MAX_PREFILL_DEBT_MS`).
/// - Each subsequent decode round repays its wall time from `prefill_debt_ms`;
///   another prefill chunk is admitted once `active_decode_rows == 0` or
///   `prefill_debt_ms <= 0.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeRepayPacer {
    cursor: usize,
    bypassed: bool,
    prefill_debt_ms: f64,
}

impl DecodeRepayPacer {
    const CHUNK_NO_DECODERS: usize = 512;
    const CHUNK_LIGHT_DECODE: usize = 256;
    const CHUNK_HEAVY_DECODE: usize = 128;
    const DEBT_RATIO: f64 = 0.25;
    const MAX_PREFILL_DEBT_MS: f64 = 80.0;

    fn chunk_size(&self, active_decode_rows: usize) -> usize {
        match active_decode_rows {
            0 => Self::CHUNK_NO_DECODERS,
            1..=2 => Self::CHUNK_LIGHT_DECODE,
            _ => Self::CHUNK_HEAVY_DECODE,
        }
    }

    fn can_prefill(&self, active_decode_rows: usize) -> bool {
        active_decode_rows == 0 || self.prefill_debt_ms <= 0.0
    }

    /// Collect one turn without allocating per-row scheduling state.
    pub fn round(&mut self) -> PrefillRound<'_> {
        PrefillRound {
            pacer: self,
            next: None,
            fresh: None,
        }
    }

    /// Account for a completed prefill forward in milliseconds.
    pub fn charge_prefill(&mut self, elapsed_ms: f64) {
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.prefill_debt_ms = (self.prefill_debt_ms + elapsed_ms * Self::DEBT_RATIO)
                .min(Self::MAX_PREFILL_DEBT_MS);
        }
    }

    /// Account for a completed decode forward in milliseconds.
    pub fn repay_decode(&mut self, elapsed_ms: f64) {
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.prefill_debt_ms = (self.prefill_debt_ms - elapsed_ms).max(0.0);
        }
    }
}

/// One manager turn. Keep the next cyclic row and the shortest fresh job while
/// the caller restores prefixes and counts active decoders.
pub struct PrefillRound<'a> {
    pacer: &'a mut DecodeRepayPacer,
    next: Option<Candidate>,
    fresh: Option<Candidate>,
}

#[derive(Clone, Copy)]
struct Candidate {
    row: usize,
    start: usize,
    remaining: usize,
    available: usize,
}

impl Candidate {
    fn completes(self, cap: usize) -> bool {
        self.remaining <= self.available.min(cap)
    }
}

/// One contiguous span of a physical row for the next forward.
#[derive(Debug, PartialEq, Eq)]
pub struct PrefillChunk {
    pub row: usize,
    pub tokens: std::ops::Range<usize>,
    pub want_logits: bool,
}

impl PrefillRound<'_> {
    /// Offer the unprocessed part of a row after prefix restoration.
    /// A prompt is fresh while its entire processed span is restored.
    /// An absolute execution or checkpoint boundary can split even a
    /// small prompt. Only a job that can return logits may jump the queue.
    pub fn offer(
        &mut self,
        row: usize,
        tokens: std::ops::Range<usize>,
        restored: usize,
        boundary: Option<usize>,
    ) {
        if tokens.is_empty() {
            return;
        }
        let candidate = Candidate {
            row,
            start: tokens.start,
            remaining: tokens.len(),
            available: boundary
                .filter(|&end| end > tokens.start && end < tokens.end)
                .unwrap_or(tokens.end)
                - tokens.start,
        };
        let order = |slot| (slot < self.pacer.cursor, slot);
        if self.next.is_none_or(|next| order(row) < order(next.row)) {
            self.next = Some(candidate);
        }
        if tokens.start == restored
            && candidate.available == candidate.remaining
            && self.fresh.is_none_or(|shortest| {
                (candidate.remaining, order(row)) < (shortest.remaining, order(shortest.row))
            })
        {
            self.fresh = Some(candidate);
        }
    }

    /// Admit at most one chunk. Debt-blocked turns consume no service.
    /// Only a fresh prompt that fits one chunk may bypass a longer prompt.
    /// Each bypass forces a cyclic pick next, so any continuously eligible
    /// row in W physical slots gets service within 2W admitted chunks,
    /// even when short requests continually recycle the other slots.
    pub fn admit(self, active_decode_rows: usize) -> Option<PrefillChunk> {
        let next = self.next?;
        if !self.pacer.can_prefill(active_decode_rows) {
            return None;
        }
        let cap = self.pacer.chunk_size(active_decode_rows);
        let chosen = if !self.pacer.bypassed
            && !next.completes(cap)
            && let Some(short) = self.fresh.filter(|job| job.completes(cap))
        {
            self.pacer.bypassed = true;
            short
        } else {
            self.pacer.cursor = next.row.wrapping_add(1);
            self.pacer.bypassed = false;
            next
        };
        Some(PrefillChunk {
            row: chosen.row,
            tokens: chosen.start..chosen.start + chosen.available.min(cap),
            want_logits: chosen.completes(cap),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_repay_pacer_shrinks_chunks_and_repays_debt() {
        let mut pacer = DecodeRepayPacer::default();
        assert_eq!(pacer.chunk_size(0), 512);
        assert_eq!(pacer.chunk_size(1), 256);
        assert_eq!(pacer.chunk_size(2), 256);
        assert_eq!(pacer.chunk_size(3), 128);
        assert_eq!(pacer.chunk_size(8), 128);

        assert!(pacer.can_prefill(0));
        assert!(pacer.can_prefill(2));

        pacer.charge_prefill(120.0); // 120 * 0.25 = 30.0 ms debt
        assert!(
            pacer.can_prefill(0),
            "must still allow prefill when zero decode rows are active"
        );
        assert!(
            !pacer.can_prefill(1),
            "active decoders must repay prefill debt before admitting another chunk"
        );

        pacer.repay_decode(12.0);
        assert!(!pacer.can_prefill(1));
        pacer.repay_decode(18.0);
        assert!(pacer.can_prefill(1));

        pacer.charge_prefill(50_000.0);
        assert_eq!(pacer.prefill_debt_ms, DecodeRepayPacer::MAX_PREFILL_DEBT_MS);
    }

    #[test]
    fn debt_cannot_consume_a_forced_turn_and_recycled_rows_cannot_skip_it() {
        let mut pacer = DecodeRepayPacer::default();
        let pick = |pacer: &mut DecodeRepayPacer| {
            let mut round = pacer.round();
            round.offer(5, 100..356, 100, None);
            round.offer(3, 40..297, 40, None);
            round.offer(0, 0..0, 0, None);
            round.admit(1)
        };
        assert_eq!(
            pick(&mut pacer),
            Some(PrefillChunk {
                row: 5,
                tokens: 100..356,
                want_logits: true
            })
        );
        pacer.charge_prefill(20.0);
        assert_eq!(pick(&mut pacer), None);
        pacer.repay_decode(5.0);
        assert_eq!(
            pick(&mut pacer),
            Some(PrefillChunk {
                row: 3,
                tokens: 40..296,
                want_logits: false
            })
        );
    }

    #[test]
    fn only_a_finishing_prompt_can_bypass_a_split_turn() {
        let mut pacer = DecodeRepayPacer::default();
        for (row, tokens, want_logits) in [(2, 40..56, true), (0, 0..4, false)] {
            let mut round = pacer.round();
            round.offer(0, 0..10, 0, Some(4));
            round.offer(1, 0..8, 0, Some(7));
            round.offer(2, 40..56, 40, Some(56));
            assert_eq!(
                round.admit(0),
                Some(PrefillChunk {
                    row,
                    tokens,
                    want_logits
                })
            );
        }
    }

    #[test]
    fn sparse_slots_and_backfills_have_bounded_service_gaps() {
        let mut pacer = DecodeRepayPacer::default();
        let mut last = [0; 8];
        for turn in 1..=256 {
            let mut round = pacer.round();
            for row in [7, 4, 2] {
                round.offer(row, 0..3000, 0, None);
            }
            round.offer(turn % 2, 0..16, 0, None);
            let granted = round.admit(0).unwrap();
            last[granted.row] = turn;
            for row in [7, 4, 2] {
                assert!(
                    turn - last[row] < 2 * last.len(),
                    "row {row} missed service on turn {turn}"
                );
            }
        }
    }
}
