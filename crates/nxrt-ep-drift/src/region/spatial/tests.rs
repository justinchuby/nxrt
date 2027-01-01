use super::*;

#[test]
fn filter_staging_respects_vector_and_device_bounds() {
    for stride in [44, 76] {
        for kw in 2..=4 {
            let bytes = (32 * (stride + 36 * kw) * 4) as u32;
            assert_eq!(filter_planes(kw, stride, bytes), kw);
            assert_eq!(filter_planes(kw, stride, bytes - 1), 1);
            assert_eq!(filter_planes(kw, stride, 0), 1);
        }
        assert_eq!(filter_planes(5, stride, u32::MAX), 1);
    }
}

#[test]
fn fp32_window_sharing_requires_full_tiles_and_device_capacity() {
    let grid = |threads, bytes, oc| {
        build_conv3d_fp32_program(
            true,
            threads,
            bytes,
            2,
            33,
            oc,
            33,
            false,
            [1, 2, 35],
            [1, 1, 3],
            [1, 2, 35],
            [1; 3],
            [1; 3],
            [0, 0, 1],
            1,
            false,
        )
        .workgroup
    };
    let bytes = 7 * 32 * 36 * 4;
    assert_eq!(grid(true, bytes, 128), Some(([256, 4, 4], [256, 1, 1])));
    let small = Some(([128, 4, 8], [128, 1, 1]));
    assert_eq!(grid(false, bytes, 128), small);
    assert_eq!(grid(true, bytes - 1, 128), small);
    assert_eq!(grid(true, bytes, 127), small);
}

#[test]
fn tiled_convolution_bounds_filter_span_and_supported_stride() {
    let program = |subgroup, channels, stride, dilation| {
        build_conv3d_fp32_program(
            subgroup,
            true,
            32768,
            1,
            channels,
            9,
            channels,
            false,
            [1, 2, 69],
            [1, 1, 7],
            [1, 2, (69 - 6 * (dilation - 1) - 1) / stride + 1],
            [1, 1, stride],
            [1, 1, dilation],
            [0, 0, 3],
            1,
            false,
        )
    };
    assert_eq!(
        program(true, 8, 2, 1).workgroup,
        Some(([128, 4, 1], [128, 1, 1]))
    );
    assert!(program(true, 3, 1, 1).workgroup.is_some());
    assert!(program(true, 7, 2, 1).workgroup.is_none());
    assert!(program(false, 8, 2, 1).workgroup.is_none());
    assert!(program(true, 8, 3, 1).workgroup.is_none());
    assert!(program(true, 8, 2, 2).workgroup.is_none());
    assert!(program(true, 8, 1, 3).workgroup.is_some());
    assert!(program(true, 8, 1, 9).workgroup.is_some());
    assert!(program(true, 8, 1, 11).workgroup.is_none());
    for span in 1..=64 {
        let pitch = dilated_row_stride(span);
        assert!((31 + span..31 + span + 8).contains(&pitch));
        assert_eq!(pitch % 8, 4);
    }
}
