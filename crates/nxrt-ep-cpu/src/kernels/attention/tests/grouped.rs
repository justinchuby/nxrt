use super::*;

#[test]
fn asymmetric_3d_prefill_decode_gqa_matches_scalar_oracle() {
    asymmetric_3d_prefill_decode_case(2);
}

#[test]
fn asymmetric_3d_prefill_decode_mqa_matches_scalar_oracle() {
    asymmetric_3d_prefill_decode_case(1);
}

#[test]
fn gqa_head_sharing() {
    // q_heads=4, kv_heads=2 → group of 2 query heads share each KV head.
    let (b, qh, kvh, sq, sk, d, dv) = (1, 4, 2, 2, 3, 3, 2);
    let scale = 0.4f32;
    let q: Vec<f32> = (0..b * qh * sq * d)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let k: Vec<f32> = (0..b * kvh * sk * d)
        .map(|i| (i as f32 * 0.08).cos())
        .collect();
    let v: Vec<f32> = (0..b * kvh * sk * dv)
        .map(|i| i as f32 * 0.04 - 1.0)
        .collect();
    let want = reference(
        &q,
        &k,
        &v,
        b,
        qh,
        kvh,
        sq,
        sk,
        d,
        dv,
        scale,
        false,
        0,
        |_, _, _, _| 0.0,
    );
    let mut out = Owned::zeros_f32(&[b, qh, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, qh, sq, d], &q).view(),
                Owned::f32(&[b, kvh, sk, d], &k).view(),
                Owned::f32(&[b, kvh, sk, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);
}

#[test]
fn causal_masking_blocks_future() {
    let (b, h, s, d, dv) = (1, 1, 4, 3, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * s * d)
        .map(|i| (i as f32 * 0.17).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * s * d)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * s * dv).map(|i| i as f32 * 0.1).collect();
    let want = reference(
        &q,
        &k,
        &v,
        b,
        h,
        h,
        s,
        s,
        d,
        dv,
        scale,
        true,
        0,
        |_, _, _, _| 0.0,
    );
    let mut out = Owned::zeros_f32(&[b, h, s, dv]);
    kernel(Some(scale), true, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, s, d], &q).view(),
                Owned::f32(&[b, h, s, d], &k).view(),
                Owned::f32(&[b, h, s, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);

    // Independent structural check: with causal masking, query 0's output
    // must equal V[0] (it can attend only to key 0, softmax → 1.0).
    let got = out.to_f32();
    approx(&got[0..dv], &v[0..dv], 1e-5);
}

#[test]
fn float_additive_mask() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
    let scale = 0.6f32;
    let q = [1.0f32, 2.0, -1.0, 0.5];
    let k = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mask = [0.0f32, -1e4, 0.0, 0.0, 0.0, -1e4]; // (sq=2, sk=3)
    let want = reference(
        &q,
        &k,
        &v,
        b,
        h,
        h,
        sq,
        sk,
        d,
        dv,
        scale,
        false,
        0,
        |_, _, i, j| mask[i * sk + j],
    );
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::f32(&[sq, sk], &mask).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-4);
}

#[test]
fn bool_mask_matches_neg_inf_bias() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
    let scale = 0.6f32;
    let q = [1.0f32, 2.0, -1.0, 0.5];
    let k = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    // true = keep. Row 0 drops key 1; row 1 drops key 2.
    let keep = [true, false, true, true, true, false];
    let want = reference(
        &q,
        &k,
        &v,
        b,
        h,
        h,
        sq,
        sk,
        d,
        dv,
        scale,
        false,
        0,
        |_, _, i, j| {
            if keep[i * sk + j] {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        },
    );
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::bool_(&[sq, sk], &keep).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);
}

#[test]
fn fully_masked_row_is_zero_not_nan() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let q = [1.0f32, 2.0, 3.0, 4.0];
    let k = [1.0f32, 0.0, 0.0, 1.0];
    let v = [5.0f32, 6.0, 7.0, 8.0];
    // Row 0 fully masked (all false), row 1 all kept.
    let keep = [false, false, true, true];
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(0.5), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::bool_(&[sq, sk], &keep).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    let got = out.to_f32();
    assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
    approx(&got[0..dv], &[0.0, 0.0], 1e-6);
}

#[test]
fn kv_cache_concat_and_present_outputs() {
    // past_seq=2, current kv_seq=1 → total_seq=3. Verify Y uses the full
    // history and present_key/value = concat(past, current).
    let (b, h, sq, d, dv) = (1, 1, 1, 2, 2);
    let past_seq = 2usize;
    let kv_seq = 1usize;
    let total = past_seq + kv_seq;
    let scale = 0.5f32;

    let q = [0.5f32, -0.5];
    let past_k = [1.0f32, 0.0, 0.0, 1.0]; // (past_seq=2, d=2)
    let cur_k = [1.0f32, 1.0]; // (kv_seq=1, d=2)
    let past_v = [1.0f32, 2.0, 3.0, 4.0];
    let cur_v = [5.0f32, 6.0];

    let mut full_k = past_k.to_vec();
    full_k.extend_from_slice(&cur_k);
    let mut full_v = past_v.to_vec();
    full_v.extend_from_slice(&cur_v);

    let want = reference(
        &q,
        &full_k,
        &full_v,
        b,
        h,
        h,
        sq,
        total,
        d,
        dv,
        scale,
        false,
        past_seq as i64,
        |_, _, _, _| 0.0,
    );

    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk = Owned::zeros_f32(&[b, h, total, d]);
    let mut pv = Owned::zeros_f32(&[b, h, total, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, kv_seq, d], &cur_k).view(),
                Owned::f32(&[b, h, kv_seq, dv], &cur_v).view(),
                absent(), // omitted attn_mask
                Owned::f32(&[b, h, past_seq, d], &past_k).view(),
                Owned::f32(&[b, h, past_seq, dv], &past_v).view(),
            ],
            &mut [y.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    approx(&y.to_f32(), &want, 1e-5);
    approx(&pk.to_f32(), &full_k, 1e-6);
    approx(&pv.to_f32(), &full_v, 1e-6);
}

#[test]
fn causal_kv_cache_offset() {
    // With a past cache, causal offset = past_seq: query 0 attends keys
    // [0, past_seq]. past_seq=2, kv_seq=2, q_seq=2, total=4.
    let (b, h, sq, d, dv) = (1, 1, 2, 2, 2);
    let past_seq = 2usize;
    let kv_seq = 2usize;
    let total = past_seq + kv_seq;
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let cur_k: Vec<f32> = (0..kv_seq * d).map(|i| (i as f32 * 0.2).cos()).collect();
    let cur_v: Vec<f32> = (0..kv_seq * dv).map(|i| i as f32 * 0.5).collect();
    let past_k: Vec<f32> = (0..past_seq * d).map(|i| i as f32 * 0.1).collect();
    let past_v: Vec<f32> = (0..past_seq * dv).map(|i| i as f32 * 0.3).collect();
    let mut full_k = past_k.clone();
    full_k.extend_from_slice(&cur_k);
    let mut full_v = past_v.clone();
    full_v.extend_from_slice(&cur_v);
    let want = reference(
        &q,
        &full_k,
        &full_v,
        b,
        h,
        h,
        sq,
        total,
        d,
        dv,
        scale,
        true,
        past_seq as i64,
        |_, _, _, _| 0.0,
    );
    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), true, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, kv_seq, d], &cur_k).view(),
                Owned::f32(&[b, h, kv_seq, dv], &cur_v).view(),
                absent(),
                Owned::f32(&[b, h, past_seq, d], &past_k).view(),
                Owned::f32(&[b, h, past_seq, dv], &past_v).view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    approx(&y.to_f32(), &want, 1e-5);
}

#[test]
fn softcap_changes_output() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 1.0f32;
    let q = [3.0f32, 4.0, -2.0, 1.0];
    let k = [2.0f32, 1.0, -1.0, 3.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let softcap = 2.0f32;
    let want = reference(
        &q,
        &k,
        &v,
        b,
        h,
        h,
        sq,
        sk,
        d,
        dv,
        scale,
        false,
        0,
        |_, _, _, _| 0.0,
    )
    .into_iter()
    .collect::<Vec<_>>();
    // With softcap, scores are squashed → different distribution.
    let want_capped = {
        // Reference with softcap applied on the raw scaled scores.
        let mut out = vec![0.0f32; sq * dv];
        for i in 0..sq {
            let mut scores = [0.0f32; 2];
            for (j, sc) in scores.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for p in 0..d {
                    acc += q[i * d + p] * k[j * d + p];
                }
                let s = acc * scale;
                *sc = softcap * (s / softcap).tanh();
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for sc in scores.iter_mut() {
                *sc = (*sc - max).exp();
                sum += *sc;
            }
            for sc in scores.iter_mut() {
                *sc /= sum;
            }
            for c in 0..dv {
                let mut acc = 0.0f32;
                for (j, &p) in scores.iter().enumerate() {
                    acc += p * v[j * dv + c];
                }
                out[i * dv + c] = acc;
            }
        }
        out
    };

    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, softcap)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want_capped, 1e-5);
    // Sanity: softcap actually changed the result vs. no-softcap.
    assert!(
        out.to_f32()
            .iter()
            .zip(&want)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "softcap should change the output"
    );
}

#[test]
fn qk_matmul_output_mode0_is_scaled_scores() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 0.5f32;
    let q = [1.0f32, 2.0, 3.0, 4.0];
    let k = [1.0f32, 1.0, 2.0, 0.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let mut expected = [0.0f32; 4];
    for i in 0..sq {
        for j in 0..sk {
            let mut acc = 0.0f32;
            for p in 0..d {
                acc += q[i * d + p] * k[j * d + p];
            }
            expected[i * sk + j] = acc * scale;
        }
    }
    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
    let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
    let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
            ],
            &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
        )
        .unwrap();
    approx(&qk.to_f32(), &expected, 1e-6);
}

#[test]
fn qk_matmul_output_mode3_is_softmax() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 0.5f32;
    let q = [1.0f32, 0.0, 0.0, 1.0];
    let k = [1.0f32, 3.0, 2.0, 4.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
    let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
    let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
    kernel(Some(scale), false, None, None, 3, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
            ],
            &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
        )
        .unwrap();
    let probs = qk.to_f32();
    // Each softmax row sums to 1.
    assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);
    assert!((probs[2] + probs[3] - 1.0).abs() < 1e-6);
}

#[test]
fn large_logits_are_numerically_stable() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
    let scale = 1.0f32;
    // Large magnitudes that would overflow a naive exp without max-subtract.
    let q = [100.0f32, 100.0, -100.0, -100.0];
    let k = [100.0f32, 100.0, -100.0, -100.0, 50.0, 50.0];
    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    assert!(out.to_f32().iter().all(|x| x.is_finite()));
}
