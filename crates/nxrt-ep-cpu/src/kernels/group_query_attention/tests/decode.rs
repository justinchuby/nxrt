use super::*;

#[test]
fn decode_appends_past_and_matches_reference() {
    let q = vec![1., 0., 1., 0., 0., 1., 0., 1.];
    let past_k = vec![1., 0., 0., 1., 10., 0., 0., 10.];
    let past_v = vec![1., 2., 3., 4., 10., 20., 30., 40.];
    let cur_k = vec![1., 1., 10., 10.];
    let cur_v = vec![5., 6., 50., 60.];
    let mut all_k = vec![0.0; 12];
    let mut all_v = vec![0.0; 12];
    for h in 0..2 {
        all_k[h * 6..h * 6 + 4].copy_from_slice(&past_k[h * 4..h * 4 + 4]);
        all_v[h * 6..h * 6 + 4].copy_from_slice(&past_v[h * 4..h * 4 + 4]);
        all_k[h * 6 + 4..h * 6 + 6].copy_from_slice(&cur_k[h * 2..h * 2 + 2]);
        all_v[h * 6 + 4..h * 6 + 6].copy_from_slice(&cur_v[h * 2..h * 2 + 2]);
    }
    let mut out = Owned::zeros_f32(&[1, 1, 8]);
    let mut pk = Owned::zeros_f32(&[1, 2, 3, 2]);
    let mut pv = Owned::zeros_f32(&[1, 2, 3, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 1, 8], &q).view(),
                Owned::f32(&[1, 1, 4], &cur_k).view(),
                Owned::f32(&[1, 1, 4], &cur_v).view(),
                Owned::f32(&[1, 2, 2, 2], &past_k).view(),
                Owned::f32(&[1, 2, 2, 2], &past_v).view(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    close(&pk.to_f32(), &all_k);
    close(&pv.to_f32(), &all_v);
    close(&out.to_f32(), &reference(&q, &all_k, &all_v, 1, 3, 2));
}

#[test]
fn decode_head_dim_48_with_rotary_matches_reference_and_kv_cache() {
    run_nonstandard_head_width_decode(48, 48);
}

#[test]
fn decode_head_dim_80_with_partial_rotary_matches_reference_and_kv_cache() {
    run_nonstandard_head_width_decode(80, 32);
}

#[test]
fn decode_r1_grouping_head_dim_64_matches_reference_across_steps() {
    run_r1_grouping_decode(64, 64);
}

#[test]
fn decode_r1_grouping_head_dim_128_matches_reference_across_steps() {
    run_r1_grouping_decode(128, 128);
}

#[test]
fn decode_widens_f16_past_cache_before_materializing_present_cache() {
    let q = vec![1., 0., 1., 0., 0., 1., 0., 1.];
    let past_k = vec![1., 0., 0., 1., 10., 0., 0., 10.];
    let past_v = vec![1., 2., 3., 4., 10., 20., 30., 40.];
    let cur_k = vec![1., 1., 10., 10.];
    let cur_v = vec![5., 6., 50., 60.];
    let expected_k = vec![1., 0., 0., 1., 1., 1., 10., 0., 0., 10., 10., 10.];
    let expected_v = vec![1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.];
    let mut out = Owned::zeros_f32(&[1, 1, 8]);
    let mut pk = Owned::zeros_f32(&[1, 2, 3, 2]);
    let mut pv = Owned::zeros_f32(&[1, 2, 3, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 1, 8], &q).view(),
                Owned::f32(&[1, 1, 4], &cur_k).view(),
                Owned::f32(&[1, 1, 4], &cur_v).view(),
                Owned::f16(&[1, 2, 2, 2], &past_k).view(),
                Owned::f16(&[1, 2, 2, 2], &past_v).view(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    close(&pk.to_f32(), &expected_k);
    close(&pv.to_f32(), &expected_v);
    close(
        &out.to_f32(),
        &reference(&q, &expected_k, &expected_v, 1, 3, 2),
    );
}

#[test]
fn rotary_bounded_widen_is_bit_identical_to_full_cache_for_f16_and_f32() {
    let cache_rows = 11;
    let half = 3;
    let positions = [5, 3, 1];
    let cos: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.17).cos())
        .collect();
    let sin: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.17).sin())
        .collect();
    let cos_f16 = Owned::f16(&[cache_rows, half], &cos);
    let sin_f16 = Owned::f16(&[cache_rows, half], &sin);
    assert_bounded_rotary_matches_full_widen_bitwise(
        cos_f16.view(),
        sin_f16.view(),
        &positions,
        1,
        3,
        "f16",
    );

    let cos_f32 = Owned::f32(&[cache_rows, half], &cos);
    let sin_f32 = Owned::f32(&[cache_rows, half], &sin);
    assert_bounded_rotary_matches_full_widen_bitwise(
        cos_f32.view(),
        sin_f32.view(),
        &positions,
        1,
        3,
        "f32",
    );
}

#[test]
fn rotary_strided_cache_fallback_matches_contiguous_fast_path_bitwise() {
    let cache_rows = 8;
    let half = 3;
    let rows_needed = 6;
    let positions = [5, 3, 1];
    let cos: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.23).cos())
        .collect();
    let sin: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.23).sin())
        .collect();
    let mut cos_transposed = vec![0.0; cos.len()];
    let mut sin_transposed = vec![0.0; sin.len()];
    for row in 0..cache_rows {
        for column in 0..half {
            cos_transposed[column * cache_rows + row] = cos[row * half + column];
            sin_transposed[column * cache_rows + row] = sin[row * half + column];
        }
    }
    let cos_contiguous = Owned::f32(&[cache_rows, half], &cos);
    let sin_contiguous = Owned::f32(&[cache_rows, half], &sin);
    let cos_strided = Owned::f32(&[cache_rows, half], &cos_transposed)
        .with_view(&[cache_rows, half], &[1, cache_rows as i64]);
    let sin_strided = Owned::f32(&[cache_rows, half], &sin_transposed)
        .with_view(&[cache_rows, half], &[1, cache_rows as i64]);

    let fast_cos = widen_rotary_prefix("test", &cos_contiguous.view(), rows_needed, half).unwrap();
    let fast_sin = widen_rotary_prefix("test", &sin_contiguous.view(), rows_needed, half).unwrap();
    let fallback_cos = widen_rotary_prefix("test", &cos_strided.view(), rows_needed, half).unwrap();
    let fallback_sin = widen_rotary_prefix("test", &sin_strided.view(), rows_needed, half).unwrap();
    assert_f32_bits_eq(&fallback_cos, &fast_cos, "strided cos fallback");
    assert_f32_bits_eq(&fallback_sin, &fast_sin, "strided sin fallback");

    let mut fast = rotary_tensor(1, 2, 3, half * 2, 0.5);
    let mut fallback = rotary_tensor(1, 2, 3, half * 2, 0.5);
    rotate(
        &mut fast,
        &fast_cos,
        &fast_sin,
        rows_needed,
        half * 2,
        &positions,
        false,
    )
    .unwrap();
    rotate(
        &mut fallback,
        &fallback_cos,
        &fallback_sin,
        rows_needed,
        half * 2,
        &positions,
        false,
    )
    .unwrap();
    assert_f32_bits_eq(&fallback.data, &fast.data, "strided rotary fallback");
}
