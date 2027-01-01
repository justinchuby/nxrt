use super::*;

#[test]
fn rotary_batch_descending_position_ids_match_full_cache_bitwise() {
    let cache_rows = 9;
    let half = 2;
    let positions = [5, 3, 1, 7, 0, 2];
    let cos: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.31).cos())
        .collect();
    let sin: Vec<f32> = (0..cache_rows * half)
        .map(|index| (index as f32 * 0.31).sin())
        .collect();
    let cos_cache = Owned::f32(&[cache_rows, half], &cos);
    let sin_cache = Owned::f32(&[cache_rows, half], &sin);
    assert_bounded_rotary_matches_full_widen_bitwise(
        cos_cache.view(),
        sin_cache.view(),
        &positions,
        2,
        3,
        "batch descending position ids",
    );
}

/// Compares lazy per-head f16 widening with the old eager whole-cache
/// widen, using the production kernel for attention on both sides.
#[test]
fn lazy_widen_bit_identical_to_full_widen_multistep() {
    const BATCH: usize = 2;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    // Deliberately not a vector width: this exercises scalar/vector tails.
    const HEAD_WIDTH: usize = 7;
    const STEPS: usize = 6;

    let kernel = gqa_kernel_with_heads(QUERY_HEAD_COUNT as i64, KEY_VALUE_HEAD_COUNT as i64, &[]);
    let mut past_key_bits = Vec::new();
    let mut past_value_bits = Vec::new();

    for step in 0..STEPS {
        let past_sequence_length = step;
        // Step zero has no tail and takes the uninitialized-present fast
        // path. Later steps make batch 1 one token shorter than batch 0,
        // forcing the zero-filled tail path while the shared cache grows.
        let past_lengths = [step as i32, step.saturating_sub(1) as i32];
        let present_sequence_length = step + 1;
        let query: Vec<f32> = (0..BATCH * QUERY_HEAD_COUNT * HEAD_WIDTH)
            .map(|index| mixed_scale_value(index + step * 97, 0x1111))
            .collect();
        let current_key: Vec<f32> = (0..BATCH * KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
            .map(|index| mixed_scale_value(index + step * 31, 0x2222))
            .collect();
        let current_value: Vec<f32> = (0..BATCH * KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
            .map(|index| mixed_scale_value(index + step * 57, 0x3333))
            .collect();

        let past_shape = [
            BATCH,
            KEY_VALUE_HEAD_COUNT,
            past_sequence_length,
            HEAD_WIDTH,
        ];
        let past_key = Owned::f16_bits(&past_shape, &past_key_bits);
        let past_value = Owned::f16_bits(&past_shape, &past_value_bits);
        let full_key = old_full_widen_f16(&past_key_bits);
        let full_value = old_full_widen_f16(&past_value_bits);
        let mut lazy_output = Owned::zeros_f32(&[BATCH, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
        let mut lazy_present_key = Owned::zeros(
            DataType::Float16,
            &[
                BATCH,
                KEY_VALUE_HEAD_COUNT,
                present_sequence_length,
                HEAD_WIDTH,
            ],
        );
        let mut lazy_present_value = Owned::zeros(
            DataType::Float16,
            &[
                BATCH,
                KEY_VALUE_HEAD_COUNT,
                present_sequence_length,
                HEAD_WIDTH,
            ],
        );
        kernel
            .execute(
                &[
                    Owned::f32(&[BATCH, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                    Owned::f32(&[BATCH, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key).view(),
                    Owned::f32(
                        &[BATCH, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                        &current_value,
                    )
                    .view(),
                    past_key.view(),
                    past_value.view(),
                    Owned::i32(&[BATCH], &past_lengths).view(),
                    Owned::i32(&[], &[present_sequence_length as i32]).view(),
                ],
                &mut [
                    lazy_output.view_mut(),
                    lazy_present_key.view_mut(),
                    lazy_present_value.view_mut(),
                ],
            )
            .unwrap();

        let mut full_output = Owned::zeros_f32(&[BATCH, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
        let mut full_present_key = Owned::zeros(
            DataType::Float16,
            &[
                BATCH,
                KEY_VALUE_HEAD_COUNT,
                present_sequence_length,
                HEAD_WIDTH,
            ],
        );
        let mut full_present_value = Owned::zeros(
            DataType::Float16,
            &[
                BATCH,
                KEY_VALUE_HEAD_COUNT,
                present_sequence_length,
                HEAD_WIDTH,
            ],
        );
        // This is the old path: materialize every f16 cache element before
        // calling the same production attention implementation.
        kernel
            .execute(
                &[
                    Owned::f32(&[BATCH, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                    Owned::f32(&[BATCH, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key).view(),
                    Owned::f32(
                        &[BATCH, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                        &current_value,
                    )
                    .view(),
                    Owned::f32(&past_shape, &full_key).view(),
                    Owned::f32(&past_shape, &full_value).view(),
                    Owned::i32(&[BATCH], &past_lengths).view(),
                    Owned::i32(&[], &[present_sequence_length as i32]).view(),
                ],
                &mut [
                    full_output.view_mut(),
                    full_present_key.view_mut(),
                    full_present_value.view_mut(),
                ],
            )
            .unwrap();

        assert_f32_bits_eq(
            &lazy_output.to_f32(),
            &full_output.to_f32(),
            "attention output",
        );
        assert_eq!(
            lazy_present_key.to_u16_bits(),
            full_present_key.to_u16_bits(),
            "present key"
        );
        assert_eq!(
            lazy_present_value.to_u16_bits(),
            full_present_value.to_u16_bits(),
            "present value"
        );

        // Carry the production f16 cache forward. Exact equality above makes
        // an omitted write in the !has_tail uninitialized-buffer path fail
        // before it can be hidden by a later f16 round-trip.
        past_key_bits = lazy_present_key.to_u16_bits();
        past_value_bits = lazy_present_value.to_u16_bits();
    }
}

/// Independently verifies the `!has_tail` (uninitialized `Vec::set_len`)
/// present fast path with a NONZERO past — the case Chew flagged as
/// unverified in `lazy_widen_bit_identical_to_full_widen_multistep` (whose
/// only no-tail iteration is step zero, where the past is empty and both
/// sides share the production present-construction).
///
/// Every batch has `past_len(3) + current(1) == present_sequence_length(4)
/// == total`, so `has_tail == false` and `present_k`/`present_v` are built
/// via `Vec::with_capacity` + `set_len` with NO zero-fill, then the past
/// prefix is materialized by `widen_run` into never-pre-initialized memory
/// AND `past_len > 0`. `head_dim == 7` is not a multiple of 8, so the F16C
/// widen tail path runs; `q_heads(4) > kv_heads(2)` exercises GQA group
/// broadcast.
///
/// The expected present is assembled BY HAND from the known past f16 bits +
/// the current-step K/V in BNSH order — it does NOT route through the
/// production present-construction path, so it cannot share an offset,
/// skipped-row, or read-before-write bug with the fast path. A wrong
/// destination offset, a missing row, or an uninitialized element in the
/// `set_len` fast path makes the bit-exact assertion FAIL rather than being
/// masked (both sides corrupting identically), which is exactly the gap the
/// full-widen parity test could not close.
#[test]
fn no_tail_with_past_present_independently_bit_exact() {
    const BATCH: usize = 2;
    const QUERY_HEAD_COUNT: usize = 4; // GQA group broadcast: q_heads > kv_heads
    const KEY_VALUE_HEAD_COUNT: usize = 2; // multiple kv-heads
    const HEAD_WIDTH: usize = 7; // NOT a multiple of 8 -> F16C widen tail path
    const PAST_LEN: usize = 3; // nonzero past K/V
    const CURRENT_LEN: usize = 1; // decode step
    const PRESENT_LEN: usize = PAST_LEN + CURRENT_LEN; // == total for every batch

    let kernel = gqa_kernel_with_heads(QUERY_HEAD_COUNT as i64, KEY_VALUE_HEAD_COUNT as i64, &[]);

    // Past cache as raw f16 bit patterns (valid halves via from_f32).
    let past_key_bits: Vec<u16> = (0..BATCH * KEY_VALUE_HEAD_COUNT * PAST_LEN * HEAD_WIDTH)
        .map(|index| half::f16::from_f32(mixed_scale_value(index, 0xA1A1)).to_bits())
        .collect();
    let past_value_bits: Vec<u16> = (0..BATCH * KEY_VALUE_HEAD_COUNT * PAST_LEN * HEAD_WIDTH)
        .map(|index| half::f16::from_f32(mixed_scale_value(index, 0xB2B2)).to_bits())
        .collect();

    let query: Vec<f32> = (0..BATCH * QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xC3C3))
        .collect();
    let current_key: Vec<f32> = (0..BATCH * KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xD4D4))
        .collect();
    let current_value: Vec<f32> = (0..BATCH * KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xE5E5))
        .collect();

    // seqlens_k = total - 1. With current seq == 1, total == past_len + 1,
    // so seqlens_k == past_len; total_sequence_length == max(seqlens_k) + 1
    // == PRESENT_LEN for every batch => has_tail == false.
    let seqlens_k = [PAST_LEN as i32; BATCH];
    let total_sequence_length = PRESENT_LEN as i32;

    let past_shape = [BATCH, KEY_VALUE_HEAD_COUNT, PAST_LEN, HEAD_WIDTH];
    let present_shape = [BATCH, KEY_VALUE_HEAD_COUNT, PRESENT_LEN, HEAD_WIDTH];

    let mut lazy_output = Owned::zeros_f32(&[BATCH, CURRENT_LEN, QUERY_HEAD_COUNT * HEAD_WIDTH]);
    let mut lazy_present_key = Owned::zeros(DataType::Float16, &present_shape);
    let mut lazy_present_value = Owned::zeros(DataType::Float16, &present_shape);

    kernel
        .execute(
            &[
                Owned::f32(&[BATCH, CURRENT_LEN, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                Owned::f32(
                    &[BATCH, CURRENT_LEN, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                    &current_key,
                )
                .view(),
                Owned::f32(
                    &[BATCH, CURRENT_LEN, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                    &current_value,
                )
                .view(),
                Owned::f16_bits(&past_shape, &past_key_bits).view(),
                Owned::f16_bits(&past_shape, &past_value_bits).view(),
                Owned::i32(&[BATCH], &seqlens_k).view(),
                Owned::i32(&[], &[total_sequence_length]).view(),
            ],
            &mut [
                lazy_output.view_mut(),
                lazy_present_key.view_mut(),
                lazy_present_value.view_mut(),
            ],
        )
        .unwrap();

    // ── Independently assemble the expected present in BNSH order ──
    // For each (batch, kv_head): rows [0, PAST_LEN) are the past f16 bits
    // verbatim (widen f16->f32 then narrow f32->f16 is lossless), and row
    // PAST_LEN is the current-step value narrowed to f16. This mirror is
    // written WITHOUT the production fast path, so it cannot share an
    // offset/skip/read-before-write bug with the code under test.
    let build_expected_present = |past_bits: &[u16], current: &[f32]| -> Vec<u16> {
        let mut expected = vec![0u16; BATCH * KEY_VALUE_HEAD_COUNT * PRESENT_LEN * HEAD_WIDTH];
        for batch_index in 0..BATCH {
            for kv_head_index in 0..KEY_VALUE_HEAD_COUNT {
                let head = batch_index * KEY_VALUE_HEAD_COUNT + kv_head_index;
                // Past prefix rows, copied bit-for-bit.
                for sequence_index in 0..PAST_LEN {
                    for dimension_index in 0..HEAD_WIDTH {
                        let destination =
                            (head * PRESENT_LEN + sequence_index) * HEAD_WIDTH + dimension_index;
                        let source =
                            (head * PAST_LEN + sequence_index) * HEAD_WIDTH + dimension_index;
                        expected[destination] = past_bits[source];
                    }
                }
                // Current decode row, narrowed to f16.
                for dimension_index in 0..HEAD_WIDTH {
                    let destination =
                        (head * PRESENT_LEN + PAST_LEN) * HEAD_WIDTH + dimension_index;
                    let source = head * HEAD_WIDTH + dimension_index;
                    expected[destination] = half::f16::from_f32(current[source]).to_bits();
                }
            }
        }
        expected
    };
    let expected_present_key = build_expected_present(&past_key_bits, &current_key);
    let expected_present_value = build_expected_present(&past_value_bits, &current_value);

    // Bit-exact: guards the uninitialized `set_len` fast path against
    // read-before-write / wrong-offset bugs (Chew's reject on 8638ec6).
    assert_eq!(
        lazy_present_key.to_u16_bits(),
        expected_present_key,
        "no-tail present key must match the hand-assembled BNSH cache"
    );
    assert_eq!(
        lazy_present_value.to_u16_bits(),
        expected_present_value,
        "no-tail present value must match the hand-assembled BNSH cache"
    );

    // ── Attention output vs the old full-widen reference (kept per Chew) ──
    // Feeding the already-widened f16 past as dense f32 gives the pre-eedbf93
    // decode path; attention inputs are bit-identical, so the output must be
    // bit-identical too.
    let full_key = old_full_widen_f16(&past_key_bits);
    let full_value = old_full_widen_f16(&past_value_bits);
    let mut full_output = Owned::zeros_f32(&[BATCH, CURRENT_LEN, QUERY_HEAD_COUNT * HEAD_WIDTH]);
    let mut full_present_key = Owned::zeros(DataType::Float16, &present_shape);
    let mut full_present_value = Owned::zeros(DataType::Float16, &present_shape);
    kernel
        .execute(
            &[
                Owned::f32(&[BATCH, CURRENT_LEN, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                Owned::f32(
                    &[BATCH, CURRENT_LEN, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                    &current_key,
                )
                .view(),
                Owned::f32(
                    &[BATCH, CURRENT_LEN, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH],
                    &current_value,
                )
                .view(),
                Owned::f32(&past_shape, &full_key).view(),
                Owned::f32(&past_shape, &full_value).view(),
                Owned::i32(&[BATCH], &seqlens_k).view(),
                Owned::i32(&[], &[total_sequence_length]).view(),
            ],
            &mut [
                full_output.view_mut(),
                full_present_key.view_mut(),
                full_present_value.view_mut(),
            ],
        )
        .unwrap();

    assert_f32_bits_eq(
        &lazy_output.to_f32(),
        &full_output.to_f32(),
        "no-tail attention output",
    );
}

#[test]
fn decode_batch_ragged_past_lengths_materialize_independently() {
    let q = vec![
        1., 0., 1., 0., 0., 1., 0., 1., 1., 1., 1., -1., -1., 1., -1., -1.,
    ];
    let past_k = vec![
        1., 0., 91., 92., 93., 94., 0., 1., 95., 96., 97., 98., 2., 0., 3., 0., 4., 0., 5., 0., 6.,
        0., 7., 0.,
    ];
    let past_v = vec![
        1., 2., 71., 72., 73., 74., 3., 4., 75., 76., 77., 78., 10., 20., 30., 40., 50., 60., 70.,
        80., 90., 100., 110., 120.,
    ];
    let cur_k = vec![1., 1., 10., 10., 8., 0., 9., 0.];
    let cur_v = vec![5., 6., 50., 60., 130., 140., 150., 160.];
    let expected_k = vec![
        1., 0., 1., 1., 0., 0., 0., 0., 0., 1., 10., 10., 0., 0., 0., 0., 2., 0., 3., 0., 4., 0.,
        8., 0., 5., 0., 6., 0., 7., 0., 9., 0.,
    ];
    let expected_v = vec![
        1., 2., 5., 6., 0., 0., 0., 0., 3., 4., 50., 60., 0., 0., 0., 0., 10., 20., 30., 40., 50.,
        60., 130., 140., 70., 80., 90., 100., 110., 120., 150., 160.,
    ];
    let mut out = Owned::zeros_f32(&[2, 1, 8]);
    let mut pk = Owned::zeros_f32(&[2, 2, 4, 2]);
    let mut pv = Owned::zeros_f32(&[2, 2, 4, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[2, 1, 8], &q).view(),
                Owned::f32(&[2, 1, 4], &cur_k).view(),
                Owned::f32(&[2, 1, 4], &cur_v).view(),
                Owned::f32(&[2, 2, 3, 2], &past_k).view(),
                Owned::f32(&[2, 2, 3, 2], &past_v).view(),
                Owned::i32(&[2], &[1, 3]).view(),
                Owned::i32(&[], &[4]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    close(&pk.to_f32(), &expected_k);
    close(&pv.to_f32(), &expected_v);
    let mut want = reference(
        &q[..8],
        &[1., 0., 1., 1., 0., 1., 10., 10.],
        &[1., 2., 5., 6., 3., 4., 50., 60.],
        1,
        2,
        1,
    );
    want.extend(reference(
        &q[8..],
        &expected_k[16..],
        &expected_v[16..],
        1,
        4,
        3,
    ));
    close(&out.to_f32(), &want);
}

#[test]
fn decode_preserves_fixed_cache_capacity_and_appends_at_logical_length() {
    let q = vec![1., 0., 1., 0., 0., 1., 0., 1.];
    let past_k = vec![
        1., 0., 0., 1., 91., 92., 93., 94., 95., 96., 10., 0., 0., 10., 81., 82., 83., 84., 85.,
        86.,
    ];
    let past_v = vec![
        1., 2., 3., 4., 71., 72., 73., 74., 75., 76., 10., 20., 30., 40., 61., 62., 63., 64., 65.,
        66.,
    ];
    let cur_k = vec![1., 1., 10., 10.];
    let cur_v = vec![5., 6., 50., 60.];
    let expected_k = vec![
        1., 0., 0., 1., 1., 1., 0., 0., 0., 0., 10., 0., 0., 10., 10., 10., 0., 0., 0., 0.,
    ];
    let expected_v = vec![
        1., 2., 3., 4., 5., 6., 0., 0., 0., 0., 10., 20., 30., 40., 50., 60., 0., 0., 0., 0.,
    ];
    let mut out = Owned::zeros_f32(&[1, 1, 8]);
    let mut pk = Owned::zeros_f32(&[1, 2, 5, 2]);
    let mut pv = Owned::zeros_f32(&[1, 2, 5, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 1, 8], &q).view(),
                Owned::f32(&[1, 1, 4], &cur_k).view(),
                Owned::f32(&[1, 1, 4], &cur_v).view(),
                Owned::f32(&[1, 2, 5, 2], &past_k).view(),
                Owned::f32(&[1, 2, 5, 2], &past_v).view(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    assert_eq!(pk.shape, vec![1, 2, 5, 2]);
    assert_eq!(pv.shape, vec![1, 2, 5, 2]);
    close(&pk.to_f32(), &expected_k);
    close(&pv.to_f32(), &expected_v);
    close(
        &out.to_f32(),
        &reference(&q, &expected_k, &expected_v, 1, 5, 2),
    );
}

#[test]
fn rotary_path_matches_rotated_reference() {
    let q = vec![1., 2., 3., 4., 5., 6., 7., 8.];
    let k = vec![1., 2., 3., 4.];
    let v = vec![1., 2., 3., 4.];
    let cos = vec![0.0];
    let sin = vec![1.0];
    let q_rot = vec![-2., 1., -4., 3., -6., 5., -8., 7.];
    let k_rot_bsh = vec![-2., 1., -4., 3.];
    let k_rot_bnsh = vec![-2., 1., -4., 3.];
    let mut out = Owned::zeros_f32(&[1, 1, 8]);
    gqa_kernel(&[("do_rotary", Attribute::Int(1))])
        .execute(
            &[
                Owned::f32(&[1, 1, 8], &q).view(),
                Owned::f32(&[1, 1, 4], &k).view(),
                Owned::f32(&[1, 1, 4], &v).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[0]).view(),
                Owned::i32(&[], &[1]).view(),
                Owned::f32(&[1, 1], &cos).view(),
                Owned::f32(&[1, 1], &sin).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    let _ = k_rot_bsh;
    close(&out.to_f32(), &reference(&q_rot, &k_rot_bnsh, &v, 1, 1, 0));
}

#[test]
fn rotary_explicit_position_ids_apply_to_query_and_key() {
    let q = vec![
        1., 2., 2., -1., -1., 3., 4., 2., 3., -2., 1., 4., -3., 1., 2., 5.,
    ];
    let k = vec![2., 1., -1., 3., 4., -2., 2., 5.];
    let v = vec![1., 2., 10., 20., 3., 4., 30., 40.];
    let angles = [0.0_f32, 0.2, 0.7, 1.1, 1.6];
    let cos: Vec<f32> = angles.iter().map(|angle| angle.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|angle| angle.sin()).collect();
    let positions = [2_usize, 4];
    let q_rot = reference_rope_bsh(&q, 2, 4, &positions, &cos, &sin);
    let k_rot_bsh = reference_rope_bsh(&k, 2, 2, &positions, &cos, &sin);
    let k_rot_bnsh = bsh_to_bnsh(&k_rot_bsh, 2, 2);
    let v_bnsh = bsh_to_bnsh(&v, 2, 2);
    let mut out = Owned::zeros_f32(&[1, 2, 8]);
    let mut present_k = Owned::zeros_f32(&[1, 2, 2, 2]);
    gqa_kernel(&[("do_rotary", Attribute::Int(1))])
        .execute(
            &[
                Owned::f32(&[1, 2, 8], &q).view(),
                Owned::f32(&[1, 2, 4], &k).view(),
                Owned::f32(&[1, 2, 4], &v).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[1]).view(),
                Owned::i32(&[], &[2]).view(),
                Owned::f32(&[5, 1], &cos).view(),
                Owned::f32(&[5, 1], &sin).view(),
                Owned::i64(&[1, 2], &[2, 4]).view(),
            ],
            &mut [out.view_mut(), present_k.view_mut()],
        )
        .unwrap();
    close(&present_k.to_f32(), &k_rot_bnsh);
    close(
        &out.to_f32(),
        &reference(&q_rot, &k_rot_bnsh, &v_bnsh, 2, 2, 0),
    );
}
