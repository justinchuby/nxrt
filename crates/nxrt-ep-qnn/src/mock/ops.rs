pub(super) fn mock_arg_extrema<T: PartialOrd>(
    data: &[T],
    dims: &[u32],
    axis: usize,
    minimize: bool,
) -> Option<Vec<i64>> {
    let width = *dims.get(axis)? as usize;
    if width == 0 || mock_numel(dims)? != data.len() {
        return None;
    }
    let inner = mock_numel(&dims[axis + 1..])?;
    let mut result = Vec::with_capacity(data.len() / width);
    for row in 0..data.len() / width {
        let base = row / inner * width * inner + row % inner;
        let mut winner = 0;
        for column in 1..width {
            let candidate = &data[base + column * inner];
            let best = &data[base + winner * inner];
            if if minimize {
                candidate < best
            } else {
                candidate > best
            } {
                winner = column;
            }
        }
        result.push(winner as i64);
    }
    Some(result)
}

pub(super) fn gather_values<T: Copy>(
    data: &[T],
    indices: &[i64],
    dims: &[u32],
    axis: usize,
) -> Option<Vec<T>> {
    let &size = dims.get(axis)?;
    let inner = dims[axis + 1..]
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize))?;
    let width = (size as usize).checked_mul(inner)?;
    if width == 0 || !data.len().is_multiple_of(width) {
        return None;
    }
    let mut out = Vec::new();
    for block in data.chunks_exact(width) {
        for &idx in indices {
            let index = usize::try_from(idx)
                .ok()
                .filter(|&idx| idx < size as usize)?;
            let offset = index * inner;
            out.extend_from_slice(&block[offset..offset + inner]);
        }
    }
    Some(out)
}

pub(super) fn slice_matrix(
    input: &[f32],
    shape: &[u32],
    ranges: &[i32],
    output: &[u32],
) -> Option<Vec<f32>> {
    let &[rows, cols] = shape else { return None };
    let &[row0, row1, row_step, col0, col1, col_step] = ranges else {
        return None;
    };
    let axis = |start, stop, step, extent| {
        let start = u32::try_from(start).ok()?;
        let stop = u32::try_from(stop).ok()?;
        let step = usize::try_from(step).ok().filter(|&n| n != 0)?;
        (start <= stop && stop <= extent).then(|| (start..stop).step_by(step))
    };
    let selected_rows = axis(row0, row1, row_step, rows)?;
    let selected_cols = axis(col0, col1, col_step, cols)?;
    if output
        != [
            selected_rows.clone().count() as u32,
            selected_cols.clone().count() as u32,
        ]
        || input.len() != (rows as usize).checked_mul(cols as usize)?
    {
        return None;
    }
    Some(
        selected_rows
            .flat_map(|r| {
                selected_cols
                    .clone()
                    .map(move |c| input[r as usize * cols as usize + c as usize])
            })
            .collect(),
    )
}

pub(super) fn mock_numel(dims: &[u32]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
}

pub(super) fn pad_constant(
    input: &[f32],
    shape: &[u32],
    pads: &[u32],
    output: &[u32],
    value: f32,
) -> Option<Vec<f32>> {
    if shape.len() != output.len()
        || pads.len() != shape.len().checked_mul(2)?
        || !shape
            .iter()
            .zip(pads.chunks_exact(2))
            .zip(output)
            .all(|((&n, pair), &m)| {
                n.checked_add(pair[0]).and_then(|n| n.checked_add(pair[1])) == Some(m)
            })
        || input.len() != mock_numel(shape)?
    {
        return None;
    }
    let mut padded = vec![value; mock_numel(output)?];
    for (i, dst) in padded.iter_mut().enumerate() {
        let mut i = i;
        let mut index = 0;
        let mut stride = 1;
        let mut inside = true;
        for axis in (0..output.len()).rev() {
            let extent = output[axis] as usize;
            let actual = shape[axis] as usize;
            let coordinate = (i % extent).checked_sub(pads[2 * axis] as usize);
            let Some(coordinate) = coordinate.filter(|&c| c < actual) else {
                inside = false;
                break;
            };
            index = usize::checked_add(index, coordinate.checked_mul(stride)?)?;
            stride = usize::checked_mul(stride, actual)?;
            i /= extent;
        }
        if inside {
            *dst = input[index];
        }
    }
    Some(padded)
}

pub(super) fn concat_values(
    parts: &[(&[f32], &[u32])],
    output: &[u32],
    axis: usize,
) -> Option<Vec<f32>> {
    let &extent = output.get(axis)?;
    let inner = mock_numel(&output[axis + 1..])?;
    let outer = mock_numel(&output[..axis])?;
    let mut total = 0u32;
    for &(data, shape) in parts {
        if shape.len() != output.len()
            || shape[..axis] != output[..axis]
            || shape[axis + 1..] != output[axis + 1..]
            || data.len() != mock_numel(shape)?
        {
            return None;
        }
        total = total.checked_add(shape[axis])?;
    }
    if total != extent {
        return None;
    }
    let mut result = Vec::with_capacity(mock_numel(output)?);
    for row in 0..outer {
        for &(data, shape) in parts {
            let width = (shape[axis] as usize).checked_mul(inner)?;
            result.extend_from_slice(&data[row * width..(row + 1) * width]);
        }
    }
    Some(result)
}

pub(super) fn broadcast_offset(mut index: usize, shape: &[u32], output: &[u32]) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for (&output_dim, &input_dim) in output.iter().rev().zip(shape.iter().rev()) {
        let output_dim = output_dim as usize;
        if input_dim != 1 {
            offset += (index % output_dim) * stride;
        }
        stride *= input_dim as usize;
        index /= output_dim;
    }
    offset
}

pub(super) fn tile_values<T: Copy>(
    data: &[T],
    shape: &[u32],
    output: &[u32],
    count: usize,
) -> Vec<T> {
    (0..count)
        .map(|mut i| {
            let mut offset = 0;
            let mut stride = 1;
            for (&src, &dst) in shape.iter().rev().zip(output.iter().rev()) {
                let (src, dst) = (src as usize, dst as usize);
                offset += ((i % dst) % src) * stride;
                stride *= src;
                i /= dst;
            }
            data[offset]
        })
        .collect()
}

pub(super) fn broadcast_select<T: Copy>(
    (mask, mask_shape): (&[i64], &[u32]),
    (yes, yes_shape): (&[T], &[u32]),
    (no, no_shape): (&[T], &[u32]),
    output: &[u32],
) -> Vec<T> {
    (0..output.iter().map(|&d| d as usize).product())
        .map(|i| {
            if mask[broadcast_offset(i, mask_shape, output)] != 0 {
                yes[broadcast_offset(i, yes_shape, output)]
            } else {
                no[broadcast_offset(i, no_shape, output)]
            }
        })
        .collect()
}

pub(super) fn pointwise_compare<T: PartialOrd>(
    a: &[T],
    b: &[T],
    op: &str,
    count: usize,
    offsets: impl Fn(usize) -> (usize, usize),
) -> Vec<i64> {
    (0..count)
        .map(|i| {
            let (ai, bi) = offsets(i);
            let (x, y) = (&a[ai], &b[bi]);
            i64::from(match op {
                "ElementWiseEqual" => x == y,
                "ElementWiseNotEqual" => x != y,
                "ElementWiseLess" => x < y,
                "ElementWiseLessEqual" => x <= y,
                "ElementWiseGreater" => x > y,
                _ => x >= y,
            })
        })
        .collect()
}

// Simple deterministic binary codec for mock `QnnContext_getBinary` / `createFromBinary`
// and `QnnSystemContext_getMetadata`.
pub(super) const MOCK_BIN_MAGIC: &[u8; 8] = b"QNNMOCK6";
