use super::*;
use crate::pipeline::device_ops::{HostTensorOps, ResidentTensorOps};

/// A batch-1 seq-major cache truncates as a view, not a copy.
///
/// This is the shape the native backend declares, and it is the case that
/// used to copy the whole KV cache to the host and back on every rejection.
#[test]
fn a_contiguous_prefix_truncates_to_the_kept_prefix() {
    // [batch=1, sequence=4, hidden=2]
    let value = Value::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[1, 4, 2])
        .expect("value");
    let truncated = HostTensorOps
        .truncate_axis(&value, 1, 2)
        .expect("truncation succeeds");
    assert_eq!(truncated.shape(), &[1, 2, 2]);
    assert_eq!(
        truncated.to_vec_f32().expect("host read"),
        vec![0.0, 1.0, 2.0, 3.0],
        "the truncation must be the kept prefix, in order"
    );
}

/// A strided truncation keeps the declared elements rather than a prefix of
/// the buffer.
///
/// `[batch, heads, sequence, head_dim]` keeps a prefix of axis 2, which is
/// interleaved across heads — not a prefix of the buffer. Handing back a
/// contiguous view here would silently return the wrong elements, so the
/// strided case copies within its own residency instead.
#[test]
fn a_strided_truncation_keeps_the_declared_elements() {
    // [batch=1, heads=2, sequence=2, head_dim=1]
    let value = Value::from_slice_f32(&[0.0, 1.0, 2.0, 3.0], &[1, 2, 2, 1]).expect("value");
    let truncated = HostTensorOps
        .truncate_axis(&value, 2, 1)
        .expect("a head-major cache still truncates");
    assert_eq!(truncated.shape(), &[1, 2, 1, 1]);
    assert_eq!(
        truncated.to_vec_f32().expect("host read"),
        vec![0.0, 2.0],
        "each head keeps its own first position, not the buffer's first two elements"
    );
}

/// An unchanged length is a no-op rollback, and still produces the cell.
#[test]
fn an_unchanged_length_keeps_every_element() {
    let value = Value::from_slice_f32(&[0.0, 1.0], &[1, 2]).expect("value");
    let kept = HostTensorOps
        .truncate_axis(&value, 1, 2)
        .expect("an unchanged length must succeed");
    assert_eq!(kept.shape(), &[1, 2]);
    assert_eq!(kept.to_vec_f32().expect("host read"), vec![0.0, 1.0]);
}

/// A length beyond the cell is refused, naming both extents, rather than
/// aliasing past the buffer.
#[test]
fn a_length_beyond_the_cell_is_refused() {
    let value = Value::from_slice_f32(&[0.0, 1.0], &[1, 2]).expect("value");
    let Err(error) = HostTensorOps.truncate_axis(&value, 1, 5) else {
        panic!("a length past the end must be refused");
    };
    let message = format!("{error:#}");
    assert!(message.contains('5') && message.contains('2'), "{message}");
}

/// Truncation is a window of the one narrowing primitive, so the fast
/// contiguous path cannot disagree with the general one.
#[test]
fn truncation_agrees_with_the_slice_primitive() {
    let value = Value::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[1, 3, 2]).expect("value");
    for length in 0..=3 {
        let truncated = HostTensorOps
            .truncate_axis(&value, 1, length)
            .expect("truncation")
            .to_vec_f32()
            .expect("host read");
        let sliced = HostTensorOps
            .slice_axis(&value, 1, 0, length)
            .expect("slice")
            .to_vec_f32()
            .expect("host read");
        assert_eq!(truncated, sliced, "length {length}");
    }
}

/// A folded carry is narrowed to its final position wherever it lives, and
/// a carry that already holds one position is left alone.
#[test]
fn a_carry_reduces_to_its_final_position() {
    // [batch=1, positions=3, features=2]
    let seeded = Value::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[1, 3, 2]).expect("value");
    let reduced = last_position_of_carry(&HostTensorOps, &seeded).expect("carry narrows");
    assert_eq!(reduced.shape(), &[1, 1, 2]);
    assert_eq!(reduced.to_vec_f32().expect("host read"), vec![4.0, 5.0]);

    // Rank 2 has no separate position axis: it is already one position.
    let flat = Value::from_slice_f32(&[7.0, 8.0], &[1, 2]).expect("value");
    let kept = last_position_of_carry(&HostTensorOps, &flat).expect("carry passes through");
    assert_eq!(kept.shape(), &[1, 2]);
    assert_eq!(kept.to_vec_f32().expect("host read"), vec![7.0, 8.0]);
}
