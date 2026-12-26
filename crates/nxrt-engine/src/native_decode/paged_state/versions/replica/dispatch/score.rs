//! Choose score bindings from the graph proof. Dynamic rows are evaluated
//! at absolute key positions, then written into the projected page view.
use super::ReplicaLayout;
use anyhow::{Result, ensure};
use nxrt_ep_api::attention_window::AttentionWindow;
use nxrt_ir::{
    DataType,
    state::{
        KvAttentionOptions, KvPositionRule, KvQueryRow, KvRowMask, KvRowRegion, KvScore,
        KvScoreKind, KvVisibility,
    },
};
use std::{num::NonZeroUsize, ops::Range};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Policy {
    pub(super) score: ScorePort,
    pub(super) attention: KvAttentionOptions,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ScorePort {
    Lengths,
    Rows(DataType, usize),
    // Keep reader identity in the policy. Two equally shaped slope
    // vectors can have different values and must never share storage.
    Linear { index: usize, heads: usize },
    Shared { reader: usize },
}

impl Policy {
    // The private graph aligns its causal reads to the live end of
    // each row. Only fully staged masks can omit this input.
    pub(super) fn needs_lengths(&self) -> bool {
        self.attention.visibility.causal
    }
}

fn chunk_size(score: Option<KvScoreKind>) -> Option<NonZeroUsize> {
    match score {
        Some(KvScoreKind::SameChunk { size } | KvScoreKind::MaskedChunk { size, .. }) => Some(size),
        _ => None,
    }
}

/// Bound new allocations by the widest possible reader. A window can
/// straddle two pages even when its token count fits in a single page.
/// An aligned chunk starts on a page, so no extra leading page is needed.
pub(super) fn bounded_layout(
    mut layout: ReplicaLayout,
    region: &KvRowRegion,
    page: usize,
) -> Result<ReplicaLayout> {
    layout.validate(page)?;
    let width = region
        .reader_options()
        .map(|rule| {
            let mut width = layout.blocks_per_sequence;
            if let Some(left) = rule
                .attention
                .visibility
                .left
                .and_then(|n| usize::try_from(n).ok())
            {
                width = width.min(1 + left.div_ceil(page));
            }
            if let Some(size) = chunk_size(rule.score) {
                let span = size.get();
                let pages = if span.is_multiple_of(page) {
                    span / page
                } else {
                    1 + (span - 1).div_ceil(page)
                };
                width = width.min(pages);
            }
            width
        })
        .max()
        .unwrap_or(layout.blocks_per_sequence);
    layout.blocks_per_sequence = width;
    layout.blocks = layout.blocks.min(layout.batch * width);
    Ok(layout)
}

impl Policy {
    pub(super) fn resolve(region: &KvRowRegion, page_size: usize) -> Result<Vec<Self>> {
        // A page boundary enforces a chunk boundary only when every
        // reader can drop the earlier pages. A global sibling prevents it.
        let mut chunks = region.reader_options().map(|r| chunk_size(r.score));
        let common_chunk = chunks.next().flatten().filter(|size| {
            size.get().is_multiple_of(page_size) && chunks.all(|n| n == Some(*size))
        });
        let mut policies = Vec::new();
        for (index, rule) in region.reader_options().enumerate() {
            ensure!(
                !rule.log_normalizer,
                "the compiled replica cannot return log normalizers, use InvocationSession"
            );
            let heads = |shared| if shared { 1 } else { region.query_heads() };
            let score = match rule.score {
                None => ScorePort::Lengths,
                Some(KvScoreKind::SameChunk { size }) if Some(size) == common_chunk => {
                    ScorePort::Lengths
                }
                Some(KvScoreKind::SameChunk { .. }) => ScorePort::Rows(DataType::Bool, 1),
                Some(
                    KvScoreKind::Visibility { shared_heads }
                    | KvScoreKind::MaskedChunk { shared_heads, .. },
                ) => ScorePort::Rows(DataType::Bool, heads(shared_heads)),
                // An unbounded left edge forces every projected table to
                // start at zero. Only then is a key ramp invariant across
                // queries, even after rebinding to a different history.
                Some(KvScoreKind::Linear {
                    masked: false,
                    shared_heads,
                }) if rule.attention.visibility.left.is_none() => ScorePort::Linear {
                    index,
                    heads: heads(shared_heads),
                },
                Some(
                    KvScoreKind::Additive { shared_heads }
                    | KvScoreKind::Linear { shared_heads, .. },
                ) => ScorePort::Rows(DataType::Float32, heads(shared_heads)),
                Some(KvScoreKind::Positions {
                    rule, shared_heads, ..
                }) => {
                    let dtype = if matches!(rule, KvPositionRule::Distance(_)) {
                        DataType::Float32
                    } else {
                        DataType::Bool
                    };
                    ScorePort::Rows(dtype, heads(shared_heads))
                }
            };
            let mut attention = rule.attention;
            // The flattened query is always last in its own prefix. A length
            // plus a static left extent suffices even for different windows.
            // Explicit holes already intersect the window in Host staging.
            attention.visibility = if matches!(score, ScorePort::Rows(..)) {
                KvVisibility::default()
            } else {
                KvVisibility {
                    causal: true,
                    left: attention.visibility.left,
                    right: None,
                }
            };
            policies.push(Policy { score, attention });
        }
        ensure!(
            !policies.is_empty(),
            "paged replica requires a reader, use a direct append for write-only state"
        );
        // Identical programs can reuse one set of scratch bindings serially.
        if policies.iter().all(|p| *p == policies[0]) {
            policies.truncate(1);
        } else {
            Self::share_scores(region, &mut policies);
        }
        Ok(policies)
    }

    // All queries end at the last live key. For a given score edge the
    // widest reader therefore stages a superset of every sibling's keys.
    // Reuse that binding and let narrower readers intersect it with their
    // own ONNX window, aligned using the projected prefix length.
    fn share_scores(region: &KvRowRegion, policies: &mut [Self]) {
        let sources = || {
            region
                .reader_score_sources()
                .zip(region.reader_options())
                .enumerate()
                .filter_map(|(index, (edge, rule))| {
                    Some((index, edge?, rule.attention.visibility.left))
                })
        };
        let mut widest = std::collections::HashMap::new();
        for (index, edge, left) in sources() {
            // An unbounded linear reader owns a constant ramp even if
            // a finite window would cover every representable key.
            let span = (left.is_none(), left);
            let best = widest.entry(edge).or_insert((index, span));
            if span > best.1 {
                *best = (index, span);
            }
        }
        for (index, edge, left) in sources() {
            let (reader, span) = widest[&edge];
            if index == reader || matches!(policies[index].score, ScorePort::Lengths) {
                continue;
            }
            let lengths = policies[reader].needs_lengths() || left != span.1;
            let policy = &mut policies[index];
            policy.score = ScorePort::Shared { reader };
            if lengths {
                policy.attention.visibility = KvVisibility {
                    causal: true,
                    left,
                    right: None,
                };
            }
        }
    }
}

/// All masks have been checked for dtype, broadcast axes and exact logical
/// length. The replica flattens one query per binding row.
pub(super) fn fill_mask(
    dst: &mut [u8],
    heads: usize,
    range: &Range<usize>,
    query: KvQueryRow<'_>,
) -> Result<()> {
    let length = range.end;
    let (start, end) = AttentionWindow::reader_range(&query, length, 1);
    let span = start - range.start..end - range.start;
    for (head, out) in dst.chunks_exact_mut(dst.len() / heads).enumerate() {
        let offset = |h| if h == 1 { 0 } else { head * length };
        let slope = |s: &[f32]| s[if s.len() == 1 { 0 } else { head }];
        let valid = |visible: Option<([usize; 4], &[u8])>, k: usize| {
            visible.is_none_or(|([_, h, _, _], data)| data[offset(h) + k] != 0)
        };
        match query.score {
            KvScore::SameChunk { visible: None, .. } => {
                out[..span.start].fill(0);
                out[span.clone()].fill(1);
                out[span.end..].fill(0);
            }
            KvScore::Mask(KvRowMask::Boolean([_, h, _, _], data))
            | KvScore::SameChunk {
                visible: Some(([_, h, _, _], data)),
                ..
            } => {
                let base = offset(h);
                out[..span.start].fill(0);
                out[span.clone()].copy_from_slice(&data[base + start..base + end]);
                out[span.end..].fill(0);
            }
            KvScore::Mask(KvRowMask::Additive([_, h, _, _], bias)) => {
                let base = offset(h);
                bias_row(out, span.clone(), start, |k| Some(bias[base + k]));
            }
            KvScore::Linear { slopes, visible } => {
                let m = slope(slopes);
                bias_row(out, span.clone(), start, |k| {
                    valid(visible, k).then_some(m * k as f32)
                });
            }
            KvScore::Positions {
                keys,
                rule,
                visible,
            } => {
                let coord = |i: usize| i32::from_le_bytes(keys[i]);
                let q = coord(length - 1);
                if let KvPositionRule::Distance(slopes) = rule {
                    let m = slope(slopes);
                    bias_row(out, span.clone(), start, |k| {
                        let key = coord(k);
                        (valid(visible, k) && rule.allows(q, key))
                            .then(|| -(q.abs_diff(key) as f32) * m)
                    });
                } else {
                    out[..span.start].fill(0);
                    for (word, k) in out[span.clone()].iter_mut().zip(start..end) {
                        *word = u8::from(valid(visible, k) && rule.allows(q, coord(k)));
                    }
                    out[span.end..].fill(0);
                }
            }
            _ => anyhow::bail!("expected a supported score operand, rebuild the paged reader"),
        }
    }
    Ok(())
}

// Zero is a neutral bias. Only negative infinity excludes padding,
// future tokens and keys hidden by the reader's own visibility rule.
fn bias_row(
    out: &mut [u8],
    span: Range<usize>,
    start: usize,
    value: impl Fn(usize) -> Option<f32>,
) {
    let (words, _) = out.as_chunks_mut::<4>();
    let hidden = f32::NEG_INFINITY.to_le_bytes();
    words[..span.start].fill(hidden);
    words[span.end..].fill(hidden);
    for (word, k) in words[span].iter_mut().zip(start..) {
        *word = value(k).unwrap_or(f32::NEG_INFINITY).to_le_bytes();
    }
}
