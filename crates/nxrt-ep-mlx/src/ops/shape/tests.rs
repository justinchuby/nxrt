#[test]
fn scatter_add_checks_empty_scalar_and_invalid_geometry() {
    assert!(matches!(
        super::scatter_nd_compile_policy("none"),
        crate::registry::CompileShapeSafety::ShapeKeyedOnly { .. }
    ));
    assert!(matches!(
        super::scatter_nd_compile_policy("add"),
        crate::registry::CompileShapeSafety::EagerOnly { .. }
    ));
    assert_eq!(
        super::scatter_nd_geometry(&[2, 3, 4], &[0, 2], &[0, 4]).unwrap(),
        (2, 6, 4, 0)
    );
    assert_eq!(
        super::scatter_nd_geometry(&[2, 3], &[2], &[]).unwrap(),
        (2, 6, 1, 1)
    );
    assert!(super::scatter_nd_geometry(&[2], &[1, 2], &[1]).is_err());
    assert_eq!(
        super::scatter_nd_geometry(&[2], &[1, 0], &[1, 2]).unwrap(),
        (0, 1, 2, 1)
    );
    assert!(super::scatter_nd_geometry(&[2, 3], &[2, 1], &[2, 2]).is_err());
    assert!(super::scatter_nd_geometry(&[i32::MAX, 2], &[1, 2], &[1]).is_err());
}

use super::{
    checked_flatten_axis, checked_flatten_shape, checked_pad_axes, checked_pad_geometry,
    checked_rank_change_axes, checked_split_sizes, checked_tile_geometry,
    checked_tile_repeats_metadata, checked_transpose_perm, integer_range_count,
    tile_geometry_shape_safety,
};
use crate::registry::CompileShapeSafety;
use crate::sys::mlx;

#[test]
fn tile_live_metadata_is_validated_before_reading_values() {
    for rank in [0, 1, 2, 65] {
        assert!(checked_tile_repeats_metadata(&[rank as i64], rank).is_ok());
        for shape in [
            vec![],
            vec![1, rank as i64],
            vec![-1],
            vec![rank as i64 + 1],
        ] {
            assert!(checked_tile_repeats_metadata(&shape, rank).is_err());
        }
    }
}

#[test]
fn tile_exact_checked_geometry() {
    let dtype = mlx::mlx_dtype__MLX_FLOAT32;
    for (shape, repeats, expected) in [
        (vec![], vec![], vec![]),
        (vec![2, 3], vec![3, 2], vec![6, 6]),
        (vec![0, 2], vec![i64::MAX, 3], vec![0, 6]),
        (vec![0, i64::MAX], vec![1, 0], vec![0, 0]),
        (vec![i64::MAX, 0], vec![0, i64::MAX], vec![0, 0]),
        (vec![65536, 65536, 0], vec![1, 1, 1], vec![65536, 65536, 0]),
        (
            vec![i64::from(i32::MAX)],
            vec![1],
            vec![i64::from(i32::MAX)],
        ),
    ] {
        assert_eq!(
            checked_tile_geometry(&shape, &[repeats.len() as i64], &repeats, dtype, false).unwrap(),
            expected
        );
    }
}

#[test]
fn tile_rejects_each_invalid_axis_before_empty_shortcut() {
    let dtype = mlx::mlx_dtype__MLX_UINT64;
    for (shape, repeats, message) in [
        (vec![0], vec![-1], "repeats must be nonnegative"),
        (vec![0, 2], vec![1, i64::MIN], "repeats must be nonnegative"),
        (
            vec![1],
            vec![(1i64 << 32) + 1],
            "output extent exceeds int32",
        ),
        (vec![1], vec![i64::MAX], "output extent exceeds int32"),
        (vec![2], vec![i64::MAX], "output extent overflows int64"),
        (
            vec![0, 2],
            vec![1, i64::MAX],
            "output extent overflows int64",
        ),
        (
            vec![0, 1],
            vec![1, i64::from(i32::MAX) + 1],
            "output extent exceeds int32",
        ),
        (vec![0, i64::MAX], vec![1, 1], "output extent exceeds int32"),
        (
            vec![65536, 65536],
            vec![1, 1],
            "element count exceeds int32 indexing",
        ),
        (vec![-1], vec![0], "negative runtime extent"),
    ] {
        let error = checked_tile_geometry(&shape, &[repeats.len() as i64], &repeats, dtype, false)
            .unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn tile_rank_cardinality_and_symbolic_geometry() {
    let dtype = mlx::mlx_dtype__MLX_BOOL;
    for (shape, repeats_shape, repeats, message) in [
        (vec![2], vec![], vec![2], "repeats must have rank one"),
        (vec![2], vec![1, 1], vec![2], "repeats must have rank one"),
        (
            vec![2, 3],
            vec![1],
            vec![2],
            "repeats length must equal data rank",
        ),
        (
            vec![],
            vec![1],
            vec![],
            "repeats length must equal data rank",
        ),
        (
            vec![2],
            vec![0],
            vec![2],
            "repeats length must equal data rank",
        ),
    ] {
        assert!(
            checked_tile_geometry(&shape, &repeats_shape, &repeats, dtype, false)
                .unwrap_err()
                .contains(message)
        );
    }
    assert_eq!(
        checked_tile_geometry(&[-1, 2], &[2], &[3, 2], dtype, true).unwrap(),
        [-1, 4]
    );
    assert_eq!(
        checked_tile_geometry(&[-1, 2], &[2], &[0, 2], dtype, true).unwrap(),
        [0, 4]
    );
    assert!(checked_tile_geometry(&[-1], &[1], &[-1], dtype, true).is_err());
}

#[test]
fn tile_capture_is_geometry_specific() {
    assert_eq!(
        tile_geometry_shape_safety(Some(&[]), Some(&[])),
        CompileShapeSafety::Shapeless
    );
    assert_eq!(
        tile_geometry_shape_safety(Some(&[2, 3]), Some(&[2, 1])),
        CompileShapeSafety::Shapeless
    );
    for (shape, repeats) in [
        (None, Some(&[2, 1][..])),
        (Some(&[-1, 3][..]), Some(&[2, 1][..])),
        (Some(&[0, 3][..]), Some(&[2, 1][..])),
        (Some(&[2, 3][..]), Some(&[0, 1][..])),
    ] {
        assert!(matches!(
            tile_geometry_shape_safety(shape, repeats),
            CompileShapeSafety::ShapeKeyedOnly { .. }
        ));
    }
    assert!(matches!(
        tile_geometry_shape_safety(Some(&[0, i64::MAX]), Some(&[1, 0])),
        CompileShapeSafety::EagerOnly { .. }
    ));
}

#[test]
fn split_sizes_validate_without_known_axis_geometry() {
    assert_eq!(
        checked_split_sizes(None, 3, Some(&[2, 0, 4]), None).unwrap(),
        Some(vec![2, 0, 4])
    );
    assert_eq!(checked_split_sizes(None, 2, None, None).unwrap(), None);
    assert!(checked_split_sizes(None, 2, Some(&[i64::MAX, i64::MAX]), None).is_err());
    assert!(checked_split_sizes(None, 2, Some(&[-1, 7]), None).is_err());
    assert!(checked_split_sizes(None, 2, Some(&[]), None).is_err());
    assert!(checked_split_sizes(None, 2, Some(&[2, 4]), Some(2)).is_err());
    for num_outputs in [i64::MIN, -1, 0, 1, 3, i64::MAX] {
        assert!(checked_split_sizes(None, 2, None, Some(num_outputs)).is_err());
    }
}

#[test]
fn transpose_permutations_preserve_rank_and_full_width_bounds() {
    assert_eq!(checked_transpose_perm(0, None).unwrap(), Vec::<i32>::new());
    assert_eq!(
        checked_transpose_perm(0, Some(&[])).unwrap(),
        Vec::<i32>::new()
    );
    assert_eq!(checked_transpose_perm(3, None).unwrap(), vec![2, 1, 0]);
    assert_eq!(
        checked_transpose_perm(3, Some(&[1, 2, 0])).unwrap(),
        vec![1, 2, 0]
    );
    for perm in [
        vec![],
        vec![0],
        vec![0, 0],
        vec![-1, 0],
        vec![0, 2],
        vec![i64::MIN, 0],
        vec![i64::MAX, 0],
        vec![1 << 32, 1],
    ] {
        assert!(checked_transpose_perm(2, Some(&perm)).is_err());
    }
}

#[test]
fn split_sizes_preserve_empty_and_smaller_final_sections() {
    for (extent, count, num_outputs, expected) in [
        (0, 2, None, vec![0, 0]),
        (0, 2, Some(2), vec![0, 0]),
        (1, 2, Some(2), vec![1, 0]),
        (6, 2, None, vec![3, 3]),
        (5, 2, Some(2), vec![3, 2]),
        (4, 3, Some(3), vec![2, 2, 0]),
        (7, 4, Some(4), vec![2, 2, 2, 1]),
    ] {
        assert_eq!(
            checked_split_sizes(Some(extent), count, None, num_outputs).unwrap(),
            Some(expected)
        );
    }
    assert!(checked_split_sizes(Some(5), 2, None, None).is_err());
    assert!(checked_split_sizes(Some(5), 4, None, Some(4)).is_err());
    assert!(checked_split_sizes(Some(1), 3, None, Some(3)).is_err());
    assert!(checked_split_sizes(Some(6), 2, Some(&[2, 3]), None).is_err());
}

#[test]
fn flatten_axes_obey_signed_and_scalar_bounds() {
    assert_eq!(checked_flatten_shape(&[], 0).unwrap(), [1, 1]);
    assert_eq!(checked_flatten_shape(&[2, 3, 4], -3).unwrap(), [1, 24]);
    assert_eq!(checked_flatten_shape(&[2, 3, 4], -1).unwrap(), [6, 4]);
    assert_eq!(checked_flatten_shape(&[2, 3, 4], 3).unwrap(), [24, 1]);
    assert!(checked_flatten_axis(0, 1).is_err());
    for axis in [i64::MIN, i64::MAX, 1 << 32, -4, 4] {
        assert!(checked_flatten_axis(3, axis).is_err());
    }
}

#[test]
fn flatten_products_are_zero_aware_and_never_narrow_overflow() {
    assert_eq!(
        checked_flatten_shape(&[65536, 65536, 0], 0).unwrap(),
        [1, 0]
    );
    assert_eq!(
        checked_flatten_shape(&[65536, 65536, 0], 1).unwrap(),
        [65536, 0]
    );
    assert_eq!(
        checked_flatten_shape(&[0, 65536, 65536], 2).unwrap(),
        [0, 65536]
    );
    assert_eq!(
        checked_flatten_shape(
            &[
                0,
                i64::from(i32::MAX),
                i64::from(i32::MAX),
                i64::from(i32::MAX)
            ],
            4
        )
        .unwrap(),
        [0, 1]
    );
    for shape in [vec![0, 65536, 65536], vec![0, 1 << 32], vec![0, -1]] {
        assert!(checked_flatten_shape(&shape, 1).is_err());
    }
}

#[test]
fn integer_range_counts_preserve_full_width_bounds() {
    assert_eq!(
        integer_range_count(i64::MAX - 6, i64::MAX - 2, 1).unwrap(),
        4
    );
    assert_eq!(
        integer_range_count(i64::MIN, i64::MAX, i64::MAX).unwrap(),
        3
    );
    assert_eq!(
        integer_range_count(i64::MAX, i64::MIN, i64::MIN).unwrap(),
        2
    );
    assert_eq!(integer_range_count(4, 4, i64::MIN).unwrap(), 0);
    assert_eq!(integer_range_count(4, 8, -1).unwrap(), 0);
    assert_eq!(integer_range_count(8, 4, 1).unwrap(), 0);
    assert!(integer_range_count(0, 1, 0).is_err());
    assert!(integer_range_count(i64::MIN, i64::MAX, 1).is_err());
}

#[test]
fn pad_geometry_preserves_original_coordinate_overlap() {
    for pads in [[-4, 2], [2, -4]] {
        let geometry = checked_pad_geometry(&[3], &[0], &pads, "constant").unwrap();
        assert_eq!(geometry.output, vec![1]);
        assert!(geometry.empty_source);
    }
    for pads in [[i64::MIN, i64::MAX], [i64::MAX, i64::MIN]] {
        let geometry = checked_pad_geometry(&[3], &[0], &pads, "constant").unwrap();
        assert_eq!(geometry.output, vec![2]);
        assert!(geometry.empty_source);
    }
    let geometry = checked_pad_geometry(&[3], &[0], &[-1, 2], "constant").unwrap();
    assert_eq!(geometry.start, vec![1]);
    assert_eq!(geometry.stop, vec![3]);
    assert_eq!(geometry.low, vec![0]);
    assert_eq!(geometry.high, vec![2]);
    assert_eq!(geometry.output, vec![4]);
}

#[test]
fn pad_geometry_validates_axes_empty_and_native_bounds() {
    assert!(checked_pad_axes(2, &[-1, 1], 4).is_err());
    assert!(checked_pad_axes(2, &[i64::MIN], 2).is_err());
    assert!(checked_pad_axes(2, &[2], 2).is_err());
    assert!(checked_pad_axes(2, &[0], 3).is_err());
    assert!(checked_pad_geometry(&[3], &[0], &[-4, 0], "constant").is_err());
    assert!(checked_pad_geometry(&[3], &[0], &[i64::MAX, 0], "constant").is_err());
    assert!(checked_pad_geometry(&[3], &[0], &[-4, 2], "edge").is_err());
    assert!(checked_pad_geometry(&[0], &[0], &[1, 1], "wrap").is_err());
    assert!(checked_pad_geometry(&[1 << 30; 3], &[], &[], "constant").is_err());
    assert!(checked_pad_geometry(&[0, i64::from(i32::MAX) + 1], &[], &[], "constant").is_err());
    let empty = checked_pad_geometry(&[0, 3], &[1], &[1, 1], "constant").unwrap();
    assert_eq!(empty.output, vec![0, 5]);
}

#[test]
fn rank_changes_preserve_axes_presence_and_scalar_geometry() {
    assert_eq!(
        checked_rank_change_axes(&[1, 2, 1], None, false).unwrap(),
        vec![0, 2]
    );
    assert!(
        checked_rank_change_axes(&[1, 2, 1], Some(&[]), false)
            .unwrap()
            .is_empty()
    );
    assert!(
        checked_rank_change_axes(&[], None, false)
            .unwrap()
            .is_empty()
    );
    assert!(checked_rank_change_axes(&[], None, true).is_err());
    assert_eq!(
        checked_rank_change_axes(&[], Some(&[-1]), true).unwrap(),
        vec![0]
    );
}

#[test]
fn rank_changes_validate_full_width_axes_and_duplicates() {
    for axis in [i64::MIN, i64::MAX, 1i64 << 32, -4, 3] {
        assert!(checked_rank_change_axes(&[1, 2, 1], Some(&[axis]), false).is_err());
    }
    assert!(checked_rank_change_axes(&[1, 2, 1], Some(&[1]), false).is_err());
    assert_eq!(
        checked_rank_change_axes(&[1, 2, 1], Some(&[2, -3, 0]), false).unwrap(),
        vec![0, 2]
    );
    assert!(checked_rank_change_axes(&[2, 3], Some(&[0, -4]), true).is_err());
    assert_eq!(
        checked_rank_change_axes(&[2, 3], Some(&[-1, 0]), true).unwrap(),
        vec![0, 3]
    );
}
