use super::*;

// ---------------------------------------------------------------------------
// Shared view helpers
// ---------------------------------------------------------------------------

/// Fill `count` consecutive `fill.len()`-byte elements at `dst` with repeated
/// copies of `fill`. Uses `write_bytes` (`memset`) when every byte of `fill`
/// is identical (including all-zero fills and 1-byte dtypes), and doubling
/// `copy_nonoverlapping` otherwise.
///
/// # Safety
/// - `count * fill.len()` must not overflow `usize` (callers verify byte length
///   up front).
/// - `dst` must be writable for `count * fill.len()` bytes (need not be
///   initialized) and disjoint from `fill`.
pub(in super::super) unsafe fn fill_dense_elements(dst: *mut u8, count: usize, fill: &[u8]) {
    if count == 0 || fill.is_empty() {
        return;
    }
    let esize = fill.len();
    let total_bytes = count * esize;
    if fill.iter().all(|&b| b == fill[0]) {
        // SAFETY: `dst` covers `total_bytes` writable bytes.
        unsafe { std::ptr::write_bytes(dst, fill[0], total_bytes) };
        return;
    }
    // SAFETY: `dst` covers at least `esize` writable bytes disjoint from `fill`.
    unsafe { std::ptr::copy_nonoverlapping(fill.as_ptr(), dst, esize) };
    let mut filled = esize;
    while filled < total_bytes {
        let chunk = filled.min(total_bytes - filled);
        // SAFETY: `[dst, dst + chunk)` is initialized and disjoint from
        // `[dst + filled, dst + filled + chunk)` because `chunk <= filled`.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk) };
        filled += chunk;
    }
}

/// Conservatively check whether `input`'s addressed byte span (accounting for
/// arbitrary/negative strides) may overlap `output`'s addressed byte span.
///
/// Empty views never overlap; if either dtype has zero byte width or range
/// arithmetic overflows, conservatively returns `true` so callers take a
/// snapshot before writing.
pub(super) fn tensor_byte_span(
    base: usize,
    byte_offset: usize,
    shape: &[usize],
    strides: &[i64],
    esize: usize,
) -> Option<Option<(i128, i128)>> {
    if shape.contains(&0) {
        return Some(None);
    }
    if esize == 0 {
        return None;
    }
    let Some(range) = nxrt_ir::ViewElementRange::new(shape, strides).ok()? else {
        return Some(None);
    };
    // Reject wrapped `base + byte_offset` or spans outside native address
    // space (`[0, usize::MAX + 1]`) by returning `None` (conservative overlap).
    let origin_usize = base.checked_add(byte_offset)?;
    let origin = i128::try_from(origin_usize).ok()?;
    let esize = i128::try_from(esize).ok()?;
    let start = origin.checked_add(range.minimum().checked_mul(esize)?)?;
    let end = origin
        .checked_add(range.maximum().checked_mul(esize)?)?
        .checked_add(esize)?;
    let addr_limit = i128::try_from(usize::MAX).ok()?.checked_add(1)?;
    if start < 0 || end > addr_limit {
        return None;
    }
    Some(Some((start, end)))
}

pub(super) fn spans_may_overlap(
    a: Option<Option<(i128, i128)>>,
    b: Option<Option<(i128, i128)>>,
) -> bool {
    let (Some(a_span), Some(b_span)) = (a, b) else {
        return true;
    };
    match (a_span, b_span) {
        (Some((a_start, a_end)), Some((b_start, b_end))) => a_start < b_end && b_start < a_end,
        _ => false,
    }
}

pub(in super::super) fn view_may_overlap_output(input: &TensorView, output: &TensorMut) -> bool {
    let in_span = tensor_byte_span(
        input.data.0 as usize,
        input.byte_offset,
        input.shape,
        input.strides,
        input.dtype.byte_size(),
    );
    let out_span = tensor_byte_span(
        output.data.0 as usize,
        output.byte_offset,
        output.shape,
        output.strides,
        output.dtype.byte_size(),
    );
    spans_may_overlap(in_span, out_span)
}

pub(in super::super) fn outputs_may_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    let a_span = tensor_byte_span(
        a.data.0 as usize,
        a.byte_offset,
        a.shape,
        a.strides,
        a.dtype.byte_size(),
    );
    let b_span = tensor_byte_span(
        b.data.0 as usize,
        b.byte_offset,
        b.shape,
        b.strides,
        b.dtype.byte_size(),
    );
    spans_may_overlap(a_span, b_span)
}

/// Exact element-level byte-overlap check for two outputs whose bounding spans
/// intersect (`outputs_may_overlap(a, b) == true`). Returns `true` when any
/// addressed byte is written by both outputs (or when address arithmetic cannot
/// prove disjointness), and `false` for genuinely disjoint interleaved strided
/// views (e.g. slots `{0, 3}` vs `{1, 2}`).
pub(in super::super) fn outputs_actually_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    if !outputs_may_overlap(a, b) {
        return false;
    }
    if a.is_contiguous() && b.is_contiguous() {
        return true;
    }
    let (a_esize, b_esize) = (a.dtype.byte_size(), b.dtype.byte_size());
    if a_esize == 0 || b_esize == 0 {
        return true;
    }
    // Fast O(1) check on element 0 of each output before allocating intervals.
    if let (Some(a0), Some(b0)) = (
        (a.data.0 as usize).checked_add(a.byte_offset),
        (b.data.0 as usize).checked_add(b.byte_offset),
    ) && let (Ok(a0), Ok(b0), Ok(ae), Ok(be)) = (
        i128::try_from(a0),
        i128::try_from(b0),
        i128::try_from(a_esize),
        i128::try_from(b_esize),
    ) && let (Some(a0_end), Some(b0_end)) = (a0.checked_add(ae), b0.checked_add(be))
        && a0 < b0_end
        && b0 < a0_end
    {
        return true;
    }
    fn collect_intervals(out: &TensorMut) -> Option<Vec<(i128, i128)>> {
        // Bound exact element-level interval enumeration so huge strided views
        // (e.g. forward vs reversed 100M-element aliases) cannot exhaust memory;
        // views above this cap conservatively report overlap (`None` -> `true`).
        const MAX_EXACT_OVERLAP_ELEMENTS: usize = 65_536;
        let esize = out.dtype.byte_size();
        if esize == 0 {
            return None;
        }
        let n = nxrt_ir::checked_numel(out.shape)?;
        if n > MAX_EXACT_OVERLAP_ELEMENTS {
            return None;
        }
        let origin = i128::try_from((out.data.0 as usize).checked_add(out.byte_offset)?).ok()?;
        let esize_i = i128::try_from(esize).ok()?;
        let mut intervals = Vec::new();
        intervals.try_reserve_exact(n).ok()?;
        let rank = out.shape.len();
        let mut coords = vec![0usize; rank];
        for _ in 0..n {
            let mut elem_off = 0i128;
            for (&c, &s) in coords.iter().zip(out.strides) {
                elem_off =
                    elem_off.checked_add(i128::try_from(c).ok()?.checked_mul(i128::from(s))?)?;
            }
            let start = origin.checked_add(elem_off.checked_mul(esize_i)?)?;
            let end = start.checked_add(esize_i)?;
            intervals.push((start, end));
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        intervals.sort_unstable_by_key(|&(s, _)| s);
        Some(intervals)
    }

    let (Some(a_iv), Some(b_iv)) = (collect_intervals(a), collect_intervals(b)) else {
        return true;
    };
    let (mut i, mut j) = (0usize, 0usize);
    while i < a_iv.len() && j < b_iv.len() {
        let (as_, ae) = a_iv[i];
        let (bs, be) = b_iv[j];
        if as_ < be && bs < ae {
            return true;
        }
        if ae <= bs {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}
