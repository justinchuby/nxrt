//! Execute the vendor parameters captured by the mock ABI. Reading the
//! source model here would mask a missing or misordered compiler parameter.
use super::mock_numel;

pub(super) fn transpose(
    data: &[f32],
    shape: &[u32],
    perm: &[u32],
    output: &[u32],
) -> Option<Vec<f32>> {
    if shape.len() != perm.len() || perm.len() != output.len() || mock_numel(shape)? != data.len() {
        return None;
    }
    let mut stride = 1usize;
    let mut strides = vec![0; shape.len()];
    for (slot, &dim) in strides.iter_mut().zip(shape).rev() {
        *slot = stride;
        stride = stride.checked_mul(dim as usize)?;
    }
    let mut seen = vec![false; shape.len()];
    for (&axis, &dim) in perm.iter().zip(output) {
        let axis = axis as usize;
        if std::mem::replace(seen.get_mut(axis)?, true) || shape[axis] != dim {
            return None;
        }
    }
    Some(
        (0..data.len())
            .map(|mut index| {
                let mut src = 0;
                for (&axis, &dim) in perm.iter().zip(output).rev() {
                    src += index % (dim as usize) * strides[axis as usize];
                    index /= dim as usize;
                }
                data[src]
            })
            .collect(),
    )
}

pub(super) fn split(
    data: &[f32],
    shape: &[u32],
    axis: usize,
    cuts: &[u32],
    outputs: &[&[u32]],
) -> Option<Vec<Vec<f32>>> {
    let &width = shape.get(axis)?;
    if outputs.len() != cuts.len() + 1 || mock_numel(shape)? != data.len() {
        return None;
    }
    let inner = mock_numel(&shape[axis + 1..])?;
    let row = inner.checked_mul(width as usize)?;
    let mut start = 0u32;
    outputs
        .iter()
        .zip(cuts.iter().copied().chain([width]))
        .map(|(&dims, end)| {
            let mut expected = shape.to_vec();
            expected[axis] = end.checked_sub(start)?;
            if end > width || dims != expected {
                return None;
            }
            let mut part = Vec::with_capacity(mock_numel(dims)?);
            if row != 0 {
                for chunk in data.chunks_exact(row) {
                    part.extend_from_slice(&chunk[start as usize * inner..end as usize * inner]);
                }
            }
            start = end;
            Some(part)
        })
        .collect()
}

#[test]
fn parameter_order_controls_data_movement() {
    let x = (0..12).map(|v| v as f32).collect::<Vec<_>>();
    let shape = [2, 3, 2];
    assert_eq!(
        transpose(&x, &shape, &[1, 2, 0], &[3, 2, 2]).unwrap(),
        [0., 6., 1., 7., 2., 8., 3., 9., 4., 10., 5., 11.]
    );
    assert!(transpose(&x, &shape, &[1, 2, 2], &[3, 2, 2]).is_none());
    let outputs: &[&[u32]] = &[&[2, 1, 2], &[2, 2, 2]];
    let parts = split(&x, &shape, 1, &[1], outputs).unwrap();
    assert_eq!(parts[0], [0., 1., 6., 7.]);
    assert_eq!(parts[1], [2., 3., 4., 5., 8., 9., 10., 11.]);
    for cuts in [&[][..], &[2], &[4], &[2, 1]] {
        assert!(split(&x, &shape, 1, cuts, outputs).is_none());
    }
}
