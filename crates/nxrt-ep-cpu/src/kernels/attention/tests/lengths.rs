use super::*;

#[test]
fn factory_rejects_unsupported_qk_mode() {
    use nxrt_ir::{Attribute, NodeId};
    let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
    node.attributes
        .insert("qk_matmul_output_mode".to_string(), Attribute::Int(5));
    let err = AttentionFactory { since_version: 24 }.create(&node, &[]);
    assert!(err.is_err(), "qk_matmul_output_mode=5 must be rejected");
}

#[test]
fn factory_accepts_valid_attributes() {
    use nxrt_ir::{Attribute, NodeId};
    let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
    node.attributes
        .insert("is_causal".to_string(), Attribute::Int(1));
    node.attributes
        .insert("scale".to_string(), Attribute::Float(0.25));
    node.attributes
        .insert("qk_matmul_output_mode".to_string(), Attribute::Int(3));
    assert!(
        AttentionFactory { since_version: 24 }
            .create(&node, &[])
            .is_ok()
    );
}

#[test]
fn nonpad_kv_seqlen_rejected_for_opset23() {
    // The 7th input was added in opset 24; the v23 kernel must reject it.
    let (b, h, s, d, dv) = (1, 1, 2, 2, 2);
    let q = vec![0.1f32; b * h * s * d];
    let k = vec![0.1f32; b * h * s * d];
    let v = vec![0.1f32; b * h * s * dv];
    let seqlen = [2i64];
    let mut out = Owned::zeros_f32(&[b, h, s, dv]);
    let err = kernel_v(23, Some(0.5), false, None, None, 0, 0.0).execute(
        &[
            Owned::f32(&[b, h, s, d], &q).view(),
            Owned::f32(&[b, h, s, d], &k).view(),
            Owned::f32(&[b, h, s, dv], &v).view(),
            absent(),
            absent(),
            absent(),
            Owned::i64(&[b], &seqlen).view(),
        ],
        &mut [out.view_mut()],
    );
    assert!(err.is_err(), "nonpad_kv_seqlen must error for opset 23");
}

#[test]
fn external_prefixes_borrow_dense_lengths_and_rebind_strided_lanes() {
    let aligned = [0i64, 1, 3];
    let dense = TensorView::new(
        nxrt_ep_api::DevicePtr(aligned.as_ptr().cast()),
        DataType::Int64,
        &[3],
        &[1],
        nxrt_ep_api::DeviceId::cpu(),
    );
    assert!(
        matches!(KeyExtent::external(&dense, 3, 2, 3, None).unwrap(),
            KeyExtent::External { lengths: Cow::Borrowed(data), .. } if std::ptr::eq(data.as_ptr(), aligned.as_ptr()))
    );
    let strided = Owned::i64(&[5], &[3, -1, 0, -1, 1]).with_view(&[3], &[2]);
    let q = Owned::zeros_f32(&[3, 1, 2, 1]);
    let k = Owned::zeros_f32(&[3, 1, 3, 1]);
    let v = Owned::f32(&[3, 1, 3, 1], &[1., 3., 5., 7., 9., 11., 13., 15., 17.]);
    let mut kernel = kernel_v(25, None, true, None, None, 0, 0.);
    for left in [None, Some(1)] {
        kernel.window.left = left;
        let last = if left.is_some() { 4. } else { 3. };
        for (lengths, expected) in [
            (dense, [0., 0., 0., 7., 14., last + 12.]),
            (strided.view(), [2., last, 0., 0., 0., 13.]),
        ] {
            let mut out = Owned::zeros_f32(&[3, 1, 2, 1]);
            kernel
                .execute(
                    &[
                        q.view(),
                        k.view(),
                        v.view(),
                        absent(),
                        absent(),
                        absent(),
                        lengths,
                    ],
                    &mut [out.view_mut()],
                )
                .unwrap();
            // Averaging three keys can round. Empty rows must stay exactly zero.
            for (got, want) in out.to_f32().into_iter().zip(expected) {
                assert!(
                    (got - want).abs() <= 2. * f32::EPSILON * want.abs(),
                    "left={left:?}, expected {want}, got {got}"
                );
            }
        }
    }
}

#[test]
fn external_lengths_validate_each_lane_before_writing_context() {
    let q = Owned::zeros_f32(&[2, 1, 2, 1]);
    let k = Owned::zeros_f32(&[2, 1, 3, 1]);
    let v = Owned::f32(&[2, 1, 3, 1], &[1., 3., 5., 7., 9., 11.]);
    for (lengths, reason) in [
        (Owned::i64(&[2], &[3, -1]), "[1]=-1"),
        (Owned::i64(&[2], &[1, 4]), "[1]=4"),
        (Owned::i64(&[2], &[i64::MIN, 3]), "[0]=-9223372036854775808"),
        (Owned::i64(&[2], &[0, i64::MAX]), "[1]=9223372036854775807"),
        (Owned::i64(&[2, 1], &[1, 3]), "INT64 [2]"),
        (Owned::i32(&[2], &[1, 3]), "INT64 [2]"),
    ] {
        let mut out = Owned::f32(&[2, 1, 2, 1], &[42.; 4]);
        let err = kernel_v(25, None, true, None, None, 0, 0.)
            .execute(
                &[
                    q.view(),
                    k.view(),
                    v.view(),
                    absent(),
                    absent(),
                    absent(),
                    lengths.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("nonpad_kv_seqlen") && err.contains(reason),
            "{err}"
        );
        assert_eq!(out.to_f32(), [42.; 4]);
    }
}

#[test]
fn nonpad_kv_seqlen_rejected_with_past_cache() {
    // nonpad_kv_seqlen (external cache) is mutually exclusive with an in-op
    // past_key/past_value cache.
    let (b, h, s, d, dv) = (1, 1, 2, 2, 2);
    let q = vec![0.1f32; b * h * s * d];
    let k = vec![0.1f32; b * h * s * d];
    let v = vec![0.1f32; b * h * s * dv];
    let past_k = vec![0.1f32; b * h * s * d];
    let past_v = vec![0.1f32; b * h * s * dv];
    let seqlen = [2i64];
    let mut out = Owned::zeros_f32(&[b, h, s, dv]);
    let err = kernel_v(24, Some(0.5), false, None, None, 0, 0.0).execute(
        &[
            Owned::f32(&[b, h, s, d], &q).view(),
            Owned::f32(&[b, h, s, d], &k).view(),
            Owned::f32(&[b, h, s, dv], &v).view(),
            absent(),
            Owned::f32(&[b, h, s, d], &past_k).view(),
            Owned::f32(&[b, h, s, dv], &past_v).view(),
            Owned::i64(&[b], &seqlen).view(),
        ],
        &mut [out.view_mut()],
    );
    assert!(
        err.is_err(),
        "nonpad_kv_seqlen with past_key/past_value must error"
    );
}

#[test]
fn non_divisible_gqa_errors() {
    // q_heads=3, kv_heads=2 → 3 % 2 != 0.
    let (b, qh, kvh, s, d, dv) = (1, 3, 2, 2, 2, 2);
    let q = vec![0.1f32; b * qh * s * d];
    let k = vec![0.1f32; b * kvh * s * d];
    let v = vec![0.1f32; b * kvh * s * dv];
    let mut out = Owned::zeros_f32(&[b, qh, s, dv]);
    let err = kernel(Some(0.5), false, None, None, 0, 0.0).execute(
        &[
            Owned::f32(&[b, qh, s, d], &q).view(),
            Owned::f32(&[b, kvh, s, d], &k).view(),
            Owned::f32(&[b, kvh, s, dv], &v).view(),
        ],
        &mut [out.view_mut()],
    );
    assert!(err.is_err(), "non-divisible GQA must error");
}

// ---- Job A: rejection-fix regression tests ----

#[test]
fn sqrt_scale_avoids_overflow() {
    // Bug 1: Q=K=1e30, scale=1e-30. The naive `Q·Kᵀ` = 1e60 overflows f32
    // *before* scaling; folding sqrt(scale) into each operand keeps the
    // score finite (~1e30).
    let (b, h, sq, sk, d, dv) = (1, 1, 1, 1, 1, 1);
    let q = [1e30f32];
    let k = [1e30f32];
    let v = [7.0f32];
    let scale = 1e-30f32;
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
    // The naive unscaled product overflows; the folded score does not.
    assert!(!(1e30f32 * 1e30f32).is_finite());
    let score = qk.to_f32()[0];
    assert!(score.is_finite(), "score must be finite, got {score}");
    assert!((score - 1e30).abs() < 1e26, "score ~1e30, got {score}");
    approx(&y.to_f32(), &v, 1e-3);
}

#[test]
fn scalar_bool_false_mask_zeros_all_rows() {
    // Bug 2: a rank-0 boolean `false` masks every score → all-zero output.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let q = [1.0f32, 2.0, 3.0, 4.0];
    let k = [1.0f32, 0.0, 0.0, 1.0];
    let v = [5.0f32, 6.0, 7.0, 8.0];
    let mask = [false];
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(0.5), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::bool_(&[], &mask).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    let got = out.to_f32();
    assert!(
        got.iter().all(|x| *x == 0.0),
        "scalar false → zero: {got:?}"
    );
}

#[test]
fn scalar_bool_true_mask_is_noop() {
    // Bug 2: a rank-0 boolean `true` keeps every score (equivalent to no
    // mask), and is *not* mistaken for an omitted input.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.2).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.1).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.3).collect();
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
    );
    let mask = [true];
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::bool_(&[], &mask).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);
}

#[test]
fn scalar_float_mask_adds_bias() {
    // Bug 2: a rank-0 float mask is added to every score.
    let (b, h, sq, sk, d, dv) = (1, 1, 1, 2, 2, 2);
    let scale = 0.5f32;
    let q = [1.0f32, 2.0];
    let k = [1.0f32, 0.0, 0.0, 1.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let bias = [3.0f32];
    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
    let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
    let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
    // qk mode 2 (v24) = scores after mask addition.
    kernel(Some(scale), false, None, None, 2, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                Owned::f32(&[], &bias).view(),
            ],
            &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
        )
        .unwrap();
    let mut expected = [0.0f32; 2];
    for (j, e) in expected.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for p in 0..d {
            acc += q[p] * k[j * d + p];
        }
        *e = acc * scale + 3.0;
    }
    approx(&qk.to_f32(), &expected, 1e-4);
}

#[test]
fn negative_softcap_is_applied() {
    // Bug 3: softcap applies when nonzero (not only when > 0). A negative
    // softcap yields the same odd-function transform as its positive twin.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 1.0f32;
    let q = [3.0f32, 4.0, -2.0, 1.0];
    let k = [2.0f32, 1.0, -1.0, 3.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let softcap = -2.0f32;
    let want = {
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
    let want_nocap = reference(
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
    );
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
    approx(&out.to_f32(), &want, 1e-5);
    assert!(
        out.to_f32()
            .iter()
            .zip(&want_nocap)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "negative softcap must change the output"
    );
}

// ---- Job B: opset-24 semantic deltas ----

#[test]
fn qk_modes_are_version_independent() {
    // All four modes have the SAME meaning across opsets 23–26 (the schema
    // descriptions are identical): 0 = raw scaled QK, 1 = after softcap,
    // 2 = after mask+softcap, 3 = after softmax. There is no 1↔2 swap.
    let (b, h, sq, sk, d, dv) = (1, 1, 1, 2, 2, 2);
    let scale = 0.5f32;
    let softcap = 3.0f32;
    let q = [1.0f32, 2.0];
    let k = [1.0f32, 1.0, 2.0, 0.0];
    let v = [1.0f32, 0.0, 0.0, 1.0];
    let maskv = [0.5f32, -1.0];
    let scaled: Vec<f32> = (0..sk)
        .map(|j| {
            let mut acc = 0.0f32;
            for p in 0..d {
                acc += q[p] * k[j * d + p];
            }
            acc * scale
        })
        .collect();
    let capped: Vec<f32> = scaled
        .iter()
        .map(|s| softcap * (s / softcap).tanh())
        .collect();
    let masked: Vec<f32> = capped.iter().zip(&maskv).map(|(s, m)| s + m).collect();
    let softmaxed = {
        let max = masked.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut e: Vec<f32> = masked.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = e.iter().sum();
        for x in e.iter_mut() {
            *x /= sum;
        }
        e
    };
    let run = |ver: u32, mode: i64| {
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel_v(ver, Some(scale), false, None, None, mode, softcap)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::f32(&[sq, sk], &maskv).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        qk.to_f32()
    };
    approx(&run(24, 0), &scaled, 1e-5);
    approx(&run(23, 0), &scaled, 1e-5);
    approx(&run(24, 3), &softmaxed, 1e-5);
    approx(&run(23, 3), &softmaxed, 1e-5);
    // Modes are version-independent: 1 = after softcap, 2 = after mask.
    approx(&run(24, 1), &capped, 1e-5);
    approx(&run(24, 2), &masked, 1e-5);
    approx(&run(23, 1), &capped, 1e-5);
    approx(&run(23, 2), &masked, 1e-5);
}

#[test]
fn grouped_causal_prefill_keeps_global_offsets_and_physical_key_strides() {
    // More than six query blocks, with a partial final block. Zero dot
    // products make the expected output the mean of each visible prefix.
    let (sq, sk) = (387, 513);
    let lengths = [369_i64, 401];
    let q = Owned::zeros_f32(&[2, 4, sq, 2]);
    let k = Owned::zeros_f32(&[2, 2, sk, 2]);
    let values: Vec<_> = (0..4 * sk).map(|i| i as f32 / 1024.).collect();
    let v = Owned::f32(&[2, 2, sk, 1], &values);
    let mut out = Owned::zeros_f32(&[2, 4, sq, 1]);
    kernel_v(24, Some(0.5), true, None, None, 0, 0.0)
        .execute(
            &[
                q.view(),
                k.view(),
                v.view(),
                absent(),
                absent(),
                absent(),
                Owned::i64(&[2], &lengths).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    let result = out.to_f32();
    for (b, length) in lengths.into_iter().enumerate() {
        for h in 0..4 {
            for i in 0..sq {
                let last = length - sq as i64 + i as i64;
                let base = (b * 2 + h / 2) * sk;
                let expected = if last < 0 {
                    0.
                } else {
                    (base as f32 + last as f32 / 2.) / 1024.
                };
                let actual = result[(b * 4 + h) * sq + i];
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{b} {h} {i}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn nonpad_kv_seqlen_offset_positive() {
    // offset = nonpad - q_seq > 0 shifts the causal diagonal to the right.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
    let nonpad = [4i64];
    let offset = nonpad[0] - sq as i64; // 2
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
        true,
        offset,
        |_, _, _, _| 0.0,
    );
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel_v(24, Some(scale), true, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
                absent(),
                absent(),
                absent(),
                Owned::i64(&[b], &nonpad).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);
}
