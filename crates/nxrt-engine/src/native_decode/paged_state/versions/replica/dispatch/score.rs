//! Choose score bindings from the graph proof. Dynamic rows are evaluated
//! at absolute key positions, then written into the projected page view.
use super::{ReplicaLayout, identical};
use anyhow::{Result, ensure};
use nxrt_ep_api::attention_window::AttentionWindow;
use nxrt_ir::{
    DataType,
    state::{
        BoundKvRows, KvAlignment, KvAttentionOptions, KvIndexRule, KvMaskKeys, KvPositionRule,
        KvQueryRow, KvReaderOptions, KvRowMask, KvRowRegion, KvScore, KvScoreKind, KvScoreRows,
        KvVisibility,
    },
};
use std::{num::NonZeroUsize, ops::Range};

// Inspect score operands only after ordinary placement runs out of space.
// Intersect explicit rows with their logical windows before unioning pages.
// A broadcast row covers a contiguous union from the first query to the last.
// The caller must also check the windows on the resulting physical table.
pub(super) fn visible_pages(
    row: &BoundKvRows<'_>,
    end: usize,
    page: usize,
) -> Option<impl Iterator<Item = Range<usize>>> {
    let region = row.region();
    let mut readers = row.queries();
    let length = row.read_len();
    if region.appends() {
        return None;
    }
    let mut unrestricted = true;
    for q in readers {
        let shape = match q.score {
            KvScore::Mask(KvRowMask::Boolean(shape, _) | KvRowMask::Additive(shape, _)) => shape,
            KvScore::Mask(KvRowMask::Ranges(mask)) => mask.shape(),
            _ => return None,
        };
        if shape[3] != length {
            return None;
        }
        unrestricted &= q.options.visibility == KvVisibility::default();
    }
    // Only unwindowed prefixes are necessarily nested.
    if unrestricted && readers.len() > 1 && identical(region.reader_score_sources()) {
        readers = std::slice::from_ref(readers.iter().max_by_key(|q| q.valid_keys)?);
    }
    let mut start = 0;
    Some(std::iter::from_fn(move || {
        while start < end {
            let stop = end.min(start + page);
            let mut next = end;
            let visible = readers
                .iter()
                .any(|q| page_visible(q, length, start, stop, &mut next));
            if visible {
                let range = start..stop;
                start = stop;
                return Some(range);
            }
            start = if next == end { end } else { next - next % page };
        }
        None
    }))
}

// Inspect each stored head/query row once per candidate page. On a miss,
// advance to the earliest key that could need another page across all readers.
fn page_visible(
    q: &KvQueryRow<'_>,
    length: usize,
    start: usize,
    stop: usize,
    next: &mut usize,
) -> bool {
    if start >= q.valid_keys {
        return false;
    }
    let bounds = |index: usize, rows: usize| {
        if q.options.visibility == KvVisibility::default() {
            return start..q.valid_keys;
        }
        let (lo, hi) = AttentionWindow::reader_range(q, length, q.count - index % rows);
        let limit = if rows == 1 && q.count > 1 {
            AttentionWindow::reader_range(q, length, 1).1
        } else {
            hi
        };
        start.max(lo)..limit
    };
    // Jump to the next candidate key. Dense rows still require
    // a scan of every page inside their live window.
    let mut candidate = |keys: Range<usize>| {
        if keys.is_empty() {
            return None;
        }
        if keys.start >= stop {
            *next = (*next).min(keys.start);
            return None;
        }
        *next = (*next).min(stop);
        Some(keys.start..stop.min(keys.end))
    };
    match q.score {
        KvScore::Mask(KvRowMask::Ranges(mask)) => {
            mask.rows().iter().enumerate().any(|(index, runs)| {
                let keys = bounds(index, mask.shape()[2]);
                let i = runs.partition_point(|r| r.end <= keys.start);
                let Some(run) = runs.get(i) else { return false };
                candidate(keys.start.max(run.start)..keys.end).is_some()
            })
        }
        KvScore::Mask(KvRowMask::Boolean(shape, data)) => data
            .chunks_exact(length)
            .enumerate()
            .any(|(i, mask)| candidate(bounds(i, shape[2])).is_some_and(|r| mask[r].contains(&1))),
        KvScore::Mask(KvRowMask::Additive(shape, data)) => {
            data.chunks_exact(length).enumerate().any(|(i, mask)| {
                candidate(bounds(i, shape[2]))
                    .is_some_and(|r| mask[r].iter().any(|&bias| bias != f32::NEG_INFINITY))
            })
        }
        _ => unreachable!("checked explicit score masks"),
    }
}

// The private Attention still applies its own causal/window rule. Removing
// a page may move its origin even when the page was fully masked. Require
// the two ways of computing each interval to agree before uploading KV.
pub(super) fn check_windows(
    row: &BoundKvRows<'_>,
    keys: super::ProjectedKeys<'_>,
    lane: usize,
) -> Result<()> {
    for (reader, (q, rule)) in row
        .queries()
        .iter()
        .zip(row.region().reader_options())
        .enumerate()
    {
        if q.options.visibility == KvVisibility::default() {
            continue;
        }
        let mut projected = *q;
        projected.valid_keys = keys.relative(q.valid_keys);
        projected.query_start = match rule.alignment {
            KvAlignment::Start => 0,
            KvAlignment::End | KvAlignment::External(_) => {
                projected.valid_keys as i64 - q.count as i64
            }
            KvAlignment::AfterPast => unreachable!("read-only projection"),
        };
        for i in 0..q.count {
            let remaining = q.count - i;
            let (lo, hi) = AttentionWindow::reader_range(q, row.read_len(), remaining);
            let expected = (keys.relative(lo), keys.relative(hi));
            let actual = AttentionWindow::reader_range(&projected, projected.valid_keys, remaining);
            ensure!(
                expected == actual || (expected.0 == expected.1 && actual.0 == actual.1),
                "skipping masked pages in lane {lane} shifts reader {reader} query {i} from {}..{} to {}..{}, increase blocks_per_sequence to preserve the logical window",
                expected.0,
                expected.1,
                actual.0,
                actual.1
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Policy {
    pub(super) query_heads: usize,
    pub(super) width: usize,
    pub(super) log_normalizer: bool,
    pub(super) score: ScorePort,
    pub(super) mask_rows: usize,
    pub(super) window: Window,
    pub(super) attention: KvAttentionOptions,
}

/// Which operand anchors the private Attention. Only a tail read
/// can use nonpad_kv_seqlen without moving the first query.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Window {
    Lengths,
    InMask,
    Start,
    PaddedStart,
    Rebased(RowBounds),
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ScorePort {
    Plain,
    Bounds(RowBounds, Option<usize>),
    Rows(DataType, usize),
    // The graph broadcasts one column. Live lengths and windows remain
    // Attention operands because staging has no per-key storage.
    Repeated(DataType, usize),
    // Keep reader identity in the policy. Two equally shaped slope
    // vectors can have different values and must never share storage.
    Linear { index: usize, heads: usize },
    Shared { reader: usize },
}

/// Chronological bounds, independent of the window and live length.
#[derive(Clone, Copy, PartialEq)]
pub(in super::super) enum RowBounds {
    End,
    Interval,
}

impl RowBounds {
    pub(super) fn words(self) -> usize {
        match self {
            Self::End => 1,
            Self::Interval => 2,
        }
    }
}

impl Policy {
    pub(super) fn needs_lengths(&self) -> bool {
        self.window == Window::Lengths
    }
}

fn chunk_size(score: Option<KvScoreKind>) -> Option<NonZeroUsize> {
    match score {
        Some(KvScoreKind::Indices {
            rule: KvIndexRule::SameChunk { size },
            ..
        }) => Some(size),
        _ => None,
    }
}

// The earliest query can see its whole chunk. Later queries add at most
// one row each. Page size is a power of two, so the greatest possible
// offset of the chunk start within a page is page - gcd(span, page).
fn chunk_pages(page: usize, size: NonZeroUsize, rows: NonZeroUsize) -> usize {
    let span = size.get();
    let alignment = page.min(1usize << span.trailing_zeros());
    1 + (span - alignment)
        .saturating_add(rows.get() - 1)
        .div_ceil(page)
}

// Exclusive end of the last window before clipping to the live bank.
fn leading_keys(v: KvVisibility, rows: usize) -> Option<usize> {
    let right = if v.causal {
        0
    } else {
        usize::try_from(v.right?).ok()?
    };
    rows.checked_add(right)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PageOrder {
    Contiguous,
    PreserveOffsets,
    Compact,
}

fn fixed_ramp(rule: KvReaderOptions, common_end: bool, pin_ramps: bool) -> bool {
    matches!(rule.score, Some(KvScoreKind::Linear { masked: false, .. }))
        && (pin_ramps || (common_end && rule.attention.visibility.left.is_none()))
}

impl PageOrder {
    pub(super) fn select(region: &KvRowRegion, pin_ramps: bool) -> Self {
        let common_end = identical(region.reader_length_sources());
        // A common trailing frontier leaves no interior gaps. Appends
        // bind one new key and one query, so AfterPast ends at the tail.
        if region.readers() <= 1
            || (common_end
                && region
                    .reader_options()
                    .all(|r| r.alignment != KvAlignment::Start))
        {
            return Self::Contiguous;
        }
        // Bounds are computed in source coordinates and both endpoints
        // pass through the projection. Dynamic scores also look up the
        // original key. Only a fixed ramp indexes directly by table column.
        if region
            .reader_options()
            .any(|r| fixed_ramp(r, common_end, pin_ramps))
        {
            Self::PreserveOffsets
        } else {
            Self::Compact
        }
    }
}

/// Bound new allocations by the widest possible reader. A window can
/// straddle two pages even when its token count fits in a single page.
/// An aligned chunk starts on a page, so no extra leading page is needed.
pub(super) fn bounded_layout(
    mut layout: ReplicaLayout,
    region: &KvRowRegion,
    page: usize,
    widest: NonZeroUsize,
    order: PageOrder,
) -> ReplicaLayout {
    // Independent prefixes can put two sliding windows many pages apart.
    // Chunk membership always uses the physical history, so the union
    // still fits the widest chunk span even with different valid ends.
    let shared_origin = order == PageOrder::Contiguous
        || region
            .reader_options()
            .all(|r| r.alignment == KvAlignment::Start);
    // Physical storage only needs the union, bounded by the sum of the
    // individual page counts even when the two ends are far apart.
    let mut columns = 0;
    let mut resident = 0usize;
    for (rule, rows) in region.reader_options().zip(region.reader_widths(widest)) {
        let mut span = layout.blocks_per_sequence;
        if let Some(size) = chunk_size(rule.score) {
            span = span.min(chunk_pages(page, size, rows));
        }
        let visibility = rule.attention.visibility;
        let window = if rule.alignment == KvAlignment::Start {
            leading_keys(visibility, rows.get()).map(|end| end.div_ceil(page))
        } else {
            visibility
                .left
                .and_then(|left| usize::try_from(left).ok())
                .map(|left| 1 + left.saturating_add(rows.get() - 1).div_ceil(page))
        };
        let pages = span.min(window.unwrap_or(span));
        resident = resident.saturating_add(pages);
        columns = columns.max(if shared_origin { pages } else { span });
    }
    if order == PageOrder::Compact {
        columns = columns.min(resident);
    }
    layout.blocks_per_sequence = columns;
    layout.blocks = layout.blocks.min(layout.batch * columns.min(resident));
    layout
}

impl Policy {
    // A linear bias is slope * absolute_key. A global sibling pins the
    // projection to key zero if it reads the physical end. Otherwise it
    // could be empty, so require a global reader for every length source.
    pub(super) fn can_pin_ramps(region: &KvRowRegion) -> bool {
        let common_end = identical(region.reader_length_sources());
        if !region
            .reader_options()
            .any(|rule| fixed_ramp(rule, common_end, true) && !fixed_ramp(rule, common_end, false))
        {
            return false;
        }
        let mut global = std::collections::HashSet::new();
        for (rule, end) in region.reader_options().zip(region.reader_length_sources()) {
            if rule.attention.visibility.left.is_none() && chunk_size(rule.score).is_none() {
                if common_end || end.is_none() {
                    return true;
                }
                global.insert(end);
            }
        }
        region
            .reader_length_sources()
            .all(|end| global.contains(&end))
    }

    pub(super) fn resolve(
        region: &KvRowRegion,
        page_size: usize,
        columns: usize,
        widest: NonZeroUsize,
        pin_ramps: bool,
    ) -> Result<Vec<Self>> {
        let common_end = identical(region.reader_length_sources());
        // Every admitted reader observes at least one key. Capacity
        // alone places no stronger lower bound on the live history.
        let guaranteed = region.fixed_read_len().unwrap_or(NonZeroUsize::MIN).get();
        let capacity = columns * page_size;
        let has_start = region
            .reader_options()
            .any(|r| r.alignment == KvAlignment::Start);
        // A page boundary enforces a chunk boundary only when every
        // reader can drop the earlier pages. A global sibling prevents it.
        let mut chunks = region.reader_options().map(|r| chunk_size(r.score));
        let common_chunk = chunks.next().flatten().filter(|size| {
            widest.get() == 1
                && size.get().is_multiple_of(page_size)
                && chunks.all(|n| n == Some(*size))
        });
        let mut policies = Vec::new();
        for (index, (rule, width)) in region
            .reader_options()
            .zip(region.reader_widths(widest))
            .enumerate()
        {
            let width = width.get();
            let heads = |shared| if shared { 1 } else { rule.query_heads };
            let score = match rule.score {
                None => ScorePort::Plain,
                Some(KvScoreKind::Visibility {
                    shared_heads,
                    keys: KvMaskKeys::Singleton,
                }) => ScorePort::Repeated(DataType::Bool, heads(shared_heads)),
                Some(KvScoreKind::Additive {
                    shared_heads,
                    keys: KvMaskKeys::Singleton,
                }) => ScorePort::Repeated(DataType::Float32, heads(shared_heads)),
                Some(KvScoreKind::Indices {
                    rule: predicate,
                    masked,
                    shared_heads,
                }) => {
                    let bounds = match predicate {
                        // A single trailing query is already at the last key.
                        KvIndexRule::BidirectionalPrefix { .. } => {
                            (width > 1).then_some(RowBounds::End)
                        }
                        KvIndexRule::SameChunk { size } => {
                            (Some(size) != common_chunk).then_some(RowBounds::Interval)
                        }
                    };
                    match bounds {
                        None if !masked => ScorePort::Plain,
                        Some(kind) if !masked => ScorePort::Bounds(kind, None),
                        // Two rows save at least one page of mask bytes,
                        // enough to pay for both pairs of INT32 endpoints.
                        Some(kind)
                            if width > 1
                                && page_size >= 2 * kind.words() * 4
                                && rule.score_rows == KvScoreRows::SharedVisibility =>
                        {
                            ScorePort::Bounds(kind, Some(heads(shared_heads)))
                        }
                        _ => ScorePort::Rows(DataType::Bool, heads(shared_heads)),
                    }
                }
                Some(KvScoreKind::Visibility { shared_heads, .. }) => {
                    ScorePort::Rows(DataType::Bool, heads(shared_heads))
                }
                // An unbounded reader with a common end needs no sibling
                // proof and retains its own ramp even in a tight budget.
                Some(KvScoreKind::Linear {
                    masked: false,
                    shared_heads,
                }) if fixed_ramp(rule, common_end, pin_ramps) => ScorePort::Linear {
                    index,
                    heads: heads(shared_heads),
                },
                Some(
                    KvScoreKind::Additive { shared_heads, .. }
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
            let window = if rule.alignment == KvAlignment::Start {
                // Without a length, standard Attention already aligns at zero.
                // Only an intrinsic chunk predicate can skip the first page.
                if chunk_size(rule.score).is_some() {
                    let kind = if attention.visibility.left.is_some() {
                        RowBounds::Interval
                    } else {
                        RowBounds::End
                    };
                    attention.visibility = KvVisibility::default();
                    Window::Rebased(kind)
                } else if matches!(score, ScorePort::Rows(..) | ScorePort::Bounds(..))
                    || leading_keys(attention.visibility, width)
                        .unwrap_or(capacity)
                        .min(capacity)
                        <= guaranteed
                {
                    // Staged rows and intrinsic bounds already hide unused slots.
                    Window::Start
                } else {
                    Window::PaddedStart
                }
            } else if widest.get() > 1 || !common_end || has_start {
                // A shared operand must stay independent of each reader's
                // frontier. Replica appends bind exactly one Q and one new K,
                // so AfterPast is also end-aligned here.
                Window::Lengths
            } else if matches!(score, ScorePort::Rows(..)) {
                attention.visibility = KvVisibility::default();
                Window::InMask
            } else {
                // One trailing query only needs the left extent.
                attention.visibility = KvVisibility {
                    causal: true,
                    left: attention.visibility.left,
                    right: None,
                };
                Window::Lengths
            };
            policies.push(Policy {
                query_heads: rule.query_heads,
                log_normalizer: rule.log_normalizer,
                width,
                score,
                attention,
                window,
                mask_rows: if rule.score_rows == KvScoreRows::Shared {
                    1
                } else {
                    width
                },
            });
        }
        ensure!(
            !policies.is_empty(),
            "paged replica requires a reader, use a direct append for write-only state"
        );
        Ok(policies)
    }

    // With a common end the widest reader covers every sibling's keys.
    // Otherwise staging preserves the raw operand across the union and
    // each ONNX reader applies its own bounds.
    pub(super) fn share_scores(region: &KvRowRegion, policies: &mut [Self]) {
        let sources = || {
            region
                .reader_score_sources()
                .zip(region.reader_options())
                .enumerate()
                .filter_map(|(index, (edge, rule))| {
                    // Direct masks must broadcast to every consumer. With
                    // different query extents only one shared row can bind.
                    // Generated grids may depend on the position of each
                    // query, so keep them separate across widths.
                    let grid = !matches!(
                        rule.score,
                        Some(KvScoreKind::Visibility { .. } | KvScoreKind::Additive { .. })
                    );
                    Some((index, edge?, grid, rule.attention.visibility.left))
                })
        };
        // A padded operand includes the common projected prefix. Keep it
        // separate from raw rows and never share per-query rebased windows.
        let key = |policy: &Self, edge, grid: bool| {
            (!matches!(policy.window, Window::Rebased(_))).then_some((
                edge,
                grid.then_some((policy.mask_rows, policy.query_heads)),
                policy.window == Window::PaddedStart,
            ))
        };
        let mut widest = std::collections::HashMap::new();
        for (index, edge, grid, left) in sources() {
            let Some(binding) = key(&policies[index], edge, grid) else {
                continue;
            };
            // An unbounded linear reader owns a constant ramp even if
            // a finite window would cover every representable key.
            let span = (left.is_none(), left);
            let rows = policies[index].mask_rows;
            let heads = policies[index].query_heads;
            let (reader, best, shared_rows, shared_heads) =
                widest.entry(binding).or_insert((index, span, rows, heads));
            if heads != *shared_heads {
                *shared_heads = 1;
            }
            if rows != *shared_rows {
                *shared_rows = 1;
            }
            if span > *best {
                *reader = index;
                *best = span;
            }
        }
        for (index, edge, grid, left) in sources() {
            let Some(binding) = key(&policies[index], edge, grid) else {
                continue;
            };
            let (reader, span, rows, heads) = widest[&binding];
            policies[index].mask_rows = rows;
            // Unequal Hq forces a shared direct mask to broadcast even
            // when its head axis is symbolic. Stage that singleton once.
            if heads == 1
                && let ScorePort::Rows(_, h) | ScorePort::Repeated(_, h) =
                    &mut policies[index].score
            {
                *h = 1;
            }
            if index == reader || matches!(policies[index].score, ScorePort::Plain) {
                continue;
            }
            let lengths = policies[reader].needs_lengths() || left != span.1;
            let policy = &mut policies[index];
            policy.score = ScorePort::Shared { reader };
            if lengths && policy.window == Window::InMask {
                policy.window = Window::Lengths;
                policy.attention.visibility = KvVisibility {
                    causal: true,
                    left,
                    right: None,
                };
            }
        }
    }
}

/// A row with one stored key still has independent head and query
/// strides. Symbolic leading axes may supply singleton inputs at run time.
pub(super) fn fill_repeated(
    dst: &mut [u8],
    heads: usize,
    rows: usize,
    score: KvScore<'_>,
) -> Result<()> {
    let offset = |i: usize, h, u| {
        let head = if h == 1 { 0 } else { i / rows };
        let row = if u == 1 { 0 } else { i % rows };
        head * u + row
    };
    match score {
        KvScore::Mask(KvRowMask::Ranges(mask))
            if mask.shape()[3] == 1 && dst.len() == heads * rows * mask.dtype().byte_size() =>
        {
            let [_, h, u, _] = mask.shape();
            let visible = |i| !mask.rows()[offset(i, h, u)].is_empty();
            if mask.dtype() == DataType::Bool {
                for (i, value) in dst.iter_mut().enumerate() {
                    *value = u8::from(visible(i));
                }
            } else {
                for (i, value) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *value = if visible(i) { 0f32 } else { f32::NEG_INFINITY }.to_le_bytes();
                }
            }
        }
        KvScore::Mask(KvRowMask::Boolean([_, h, u, 1], keep)) if dst.len() == heads * rows => {
            for (i, value) in dst.iter_mut().enumerate() {
                *value = keep[offset(i, h, u)];
            }
        }
        KvScore::Mask(KvRowMask::Additive([_, h, u, 1], bias)) if dst.len() == heads * rows * 4 => {
            for (i, value) in dst.chunks_exact_mut(4).enumerate() {
                value.copy_from_slice(&bias[offset(i, h, u)].to_le_bytes());
            }
        }
        _ => anyhow::bail!(
            "expected a single stored score per head and query, rebuild the paged reader for this mask"
        ),
    }
    Ok(())
}

/// The query and head axes broadcast independently. For groups the
/// private Attention applies chronological bounds using live lengths.
/// Only score rules intrinsic to the operand affect the staged rows.
pub(super) fn fill_mask(
    dst: &mut [u8],
    heads: usize,
    mask_rows: usize,
    range: super::ProjectedKeys<'_>,
    length: usize,
    query: KvQueryRow<'_>,
    mut changes: Option<(usize, &mut Vec<Range<usize>>)>,
) -> Result<()> {
    for (index, out) in dst
        .chunks_exact_mut(dst.len() / heads / mask_rows)
        .enumerate()
    {
        let head = index / mask_rows;
        let row = index % mask_rows;
        let remaining = query.count - row;
        let (start, end) = AttentionWindow::reader_range(&query, length, remaining);
        let span = range.relative(start)..range.relative(end.max(start));
        let offset = |h, u, width| {
            let i = if h == 1 { 0 } else { head };
            let j = if u == 1 { 0 } else { row };
            (i * u + j) * width
        };
        let slope = |s: &[f32]| s[if s.len() == 1 { 0 } else { head }];
        let valid = |visible: Option<([usize; 4], &[u8])>, k: usize| {
            visible.is_none_or(|([_, h, u, _], data)| data[offset(h, u, length) + k] != 0)
        };
        let track = changes.is_some();
        let row_bytes = out.len();
        let touched = match query.score {
            KvScore::Mask(KvRowMask::Ranges(mask)) => {
                let Some(runs) = mask.row(head, row) else {
                    anyhow::bail!(
                        "missing mask for head {head} query {row}, check the bound mask axes"
                    );
                };
                let visible = |key| {
                    let i = runs.partition_point(|r| r.end <= key);
                    runs.get(i).is_some_and(|r| r.start <= key)
                };
                if mask.dtype() == DataType::Bool {
                    let start = span.start;
                    write_row(out, span, 0, track, |k| {
                        u8::from(visible(range.absolute(start + k)))
                    })
                } else {
                    bias_row(out, span, range, track, |k| visible(k).then_some(0.))
                }
            }
            KvScore::Indices { visible: None, .. } => write_row(out, span, 0, track, |_| 1),
            KvScore::Mask(KvRowMask::Boolean([_, h, u, l], data))
            | KvScore::Indices {
                visible: Some(([_, h, u, l], data)),
                ..
            } => {
                let base = offset(h, u, l);
                if l == 1 {
                    write_row(out, span, 0, track, |_| data[base])
                } else {
                    if !track && range.0.len() == 1 {
                        let start = range.absolute(span.start);
                        let visible = &data[base + start..base + start + span.len()];
                        out[..span.start].fill(0);
                        out[span.clone()].copy_from_slice(visible);
                        out[span.end..].fill(0);
                        continue;
                    }
                    let start = span.start;
                    write_row(out, span, 0, track, |k| {
                        data[base + range.absolute(start + k)]
                    })
                }
            }
            KvScore::Mask(KvRowMask::Additive([_, h, u, l], values)) => {
                let base = offset(h, u, l);
                bias_row(out, span, range, track, |k| {
                    Some(values[base + if l == 1 { 0 } else { k }])
                })
            }
            KvScore::Linear { slopes, visible } => {
                let m = slope(slopes);
                bias_row(out, span, range, track, |k| {
                    valid(visible, k).then_some(m * k as f32)
                })
            }
            KvScore::Positions {
                keys,
                rule,
                visible,
            } => {
                let coord = |i: usize| i32::from_le_bytes(keys[i]);
                let q = coord(length - remaining);
                if let KvPositionRule::Distance(slopes) = rule {
                    let m = slope(slopes);
                    bias_row(out, span, range, track, |k| {
                        let key = coord(k);
                        (valid(visible, k) && rule.allows(q, key))
                            .then(|| -(q.abs_diff(key) as f32) * m)
                    })
                } else {
                    let start = span.start;
                    write_row(out, span, 0, track, |i| {
                        let k = range.absolute(start + i);
                        u8::from(valid(visible, k) && rule.allows(q, coord(k)))
                    })
                }
            }
            _ => anyhow::bail!("expected a supported score operand, rebuild the paged reader"),
        };
        // Rows arrive in binding order. Keep at most one span per changed
        // row, coalescing adjacent writes even across heads and lanes.
        if let Some((lane_offset, spans)) = &mut changes
            && !touched.is_empty()
        {
            let base = *lane_offset + index * row_bytes;
            let dirty = base + touched.start..base + touched.end;
            if let Some(last) = spans.last_mut()
                && last.end == dirty.start
            {
                last.end = dirty.end;
            } else {
                spans.push(dirty);
            }
        }
    }
    Ok(())
}

fn bias_row(
    out: &mut [u8],
    span: Range<usize>,
    keys: super::ProjectedKeys<'_>,
    track: bool,
    value: impl Fn(usize) -> Option<f32>,
) -> Range<usize> {
    let start = span.start;
    write_row(
        out.as_chunks_mut::<4>().0,
        span,
        f32::NEG_INFINITY.to_le_bytes(),
        track,
        |k| {
            value(keys.absolute(start + k))
                .unwrap_or(f32::NEG_INFINITY)
                .to_le_bytes()
        },
    )
}

// Compare whole elements, including the exact bits of floating point
// biases. The returned interval is in bytes relative to this row.
fn write_row<T: Copy + Eq>(
    out: &mut [T],
    span: Range<usize>,
    hidden: T,
    track: bool,
    value: impl Fn(usize) -> T,
) -> Range<usize> {
    let mut changed = 0..out.len();
    if track {
        let differs = |i: usize| {
            let next = if span.contains(&i) {
                value(i - span.start)
            } else {
                hidden
            };
            out[i] != next
        };
        let Some(first) = changed.clone().find(|&i| differs(i)) else {
            return 0..0;
        };
        let last = (first + 1..out.len())
            .rfind(|&i| differs(i))
            .unwrap_or(first);
        changed = first..last + 1;
    }
    let start = span.start.clamp(changed.start, changed.end);
    let end = span.end.clamp(start, changed.end);
    out[changed.start..start].fill(hidden);
    for (dst, i) in out[start..end]
        .iter_mut()
        .zip(start.saturating_sub(span.start)..)
    {
        *dst = value(i);
    }
    out[end..changed.end].fill(hidden);
    changed.start * size_of::<T>()..changed.end * size_of::<T>()
}

#[cfg(test)]
mod tests {
    use super::super::{PageSpan, ProjectedKeys};
    use super::*;

    #[test]
    fn changed_interval_matches_replacing_the_whole_row() {
        for bits in 0..32 {
            let previous: [u8; 5] = std::array::from_fn(|i| (bits >> i) & 1);
            for start in 0..=5 {
                for end in start..=5 {
                    let mut expected = [0; 5];
                    expected[start..end].copy_from_slice(&[1, 0, 1, 0, 1][..end - start]);
                    let mut actual = previous;
                    let span = write_row(&mut actual, start..end, 0, true, |i| 1 - i as u8 % 2);
                    assert_eq!(actual, expected);
                    let mut edits = (0..5).filter(|&i| previous[i] != expected[i]);
                    let first = edits.next();
                    assert_eq!(
                        span,
                        first.map_or(0..0, |i| i..edits.next_back().unwrap_or(i) + 1)
                    );
                }
            }
        }
        // The second packed key starts a new span at absolute position 32.
        let keys = ProjectedKeys(&[
            PageSpan {
                start: 15,
                end: 16,
                offset: 0,
            },
            PageSpan {
                start: 32,
                end: 34,
                offset: 1,
            },
        ]);
        let mut bytes = [0; 12];
        assert_eq!(
            bias_row(&mut bytes, 0..3, keys, true, |i| Some(if i == 32 {
                -0.
            } else {
                0.
            })),
            4..8
        );
        assert_eq!(bytes[4..8], (-0.0f32).to_le_bytes());
    }

    #[test]
    fn chunk_page_bound_matches_every_start_alignment() {
        for page in [16usize, 32, 64] {
            for span in 1..=2 * page {
                for rows in [1, 2, page - 1, page, page + 1, 3 * page] {
                    // After one page of chunks, the alignment repeats.
                    let required = (0..page)
                        .map(|i| {
                            let start = i * span;
                            let end = start + span + rows - 1;
                            end.div_ceil(page) - start / page
                        })
                        .max()
                        .unwrap();
                    assert_eq!(
                        chunk_pages(page, span.try_into().unwrap(), rows.try_into().unwrap()),
                        required,
                        "page {page}, chunk {span}, query rows {rows}"
                    );
                }
            }
        }
    }
}
