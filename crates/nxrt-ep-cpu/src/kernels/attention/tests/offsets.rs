use super::*;

#[test]
fn nonpad_kv_seqlen_offset_zero_is_lower_triangular() {
    // offset = 0 recovers standard lower-triangular causal masking.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
    let nonpad = [2i64];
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
        0,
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

#[test]
fn nonpad_kv_seqlen_offset_negative_zeros_leading_rows() {
    // offset < 0 fully masks leading query rows → zero output rows (no NaN).
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3 + 0.1).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1 + 0.2).collect();
    let nonpad = [1i64];
    let offset = nonpad[0] - sq as i64; // -1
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
    let got = out.to_f32();
    assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
    approx(&got[0..dv], &[0.0, 0.0], 1e-6);
    approx(&got, &want, 1e-5);
}

#[test]
fn nonpad_kv_seqlen_masks_padding_for_noncausal() {
    // is_causal=false with nonpad < kv_seq: keys j >= nonpad are padding in
    // the external KV cache and must contribute nothing, EVEN though no
    // causal frontier is present. Compare against a reference that masks
    // those keys to -inf, and assert it differs from the no-nonpad result.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
    let nonpad = [2i64];
    // Reference: non-causal, but padding keys (j >= nonpad) masked to -inf.
    let pad_bias = |_b: usize, _h: usize, _i: usize, j: usize| {
        if (j as i64) >= nonpad[0] {
            f32::NEG_INFINITY
        } else {
            0.0
        }
    };
    let want = reference(
        &q, &k, &v, b, h, h, sq, sk, d, dv, scale, false, 0, pad_bias,
    );
    // Sanity: the padding mask must actually change the result vs. no mask.
    let no_mask = reference(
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
    assert!(
        want.iter().zip(&no_mask).any(|(a, c)| (a - c).abs() > 1e-4),
        "padding mask must differ from the unmasked result"
    );
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel_v(24, Some(scale), false, None, None, 0, 0.0)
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
    let got = out.to_f32();
    assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
    approx(&got, &want, 1e-5);
}

#[test]
fn nonpad_kv_seqlen_causal_and_padding_compose() {
    // Causal + nonpad together: padding keys beyond nonpad are masked AND
    // the causal frontier holds. The kernel offset is nonpad - q_seq.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
    let nonpad = [3i64];
    let offset = nonpad[0] - sq as i64; // 1
    // Reference: causal frontier (via offset) intersected with padding mask.
    let pad_bias = |_b: usize, _h: usize, _i: usize, j: usize| {
        if (j as i64) >= nonpad[0] {
            f32::NEG_INFINITY
        } else {
            0.0
        }
    };
    let want = reference(
        &q, &k, &v, b, h, h, sq, sk, d, dv, scale, true, offset, pad_bias,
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
    let got = out.to_f32();
    assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
    approx(&got, &want, 1e-5);
}

#[test]
fn nonpad_kv_seqlen_qk_output_reflects_padding_mask() {
    // mode-2 (after-mask) qk output must be -inf at padding key positions,
    // and mode-3 (post-softmax) must be 0 there, for non-causal attention.
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
    let scale = 0.5f32;
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
    let nonpad = [2i64];

    // mode 2: after-mask scores. Padding column j=2 must be -inf.
    let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
    let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
    let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
    kernel_v(24, Some(scale), false, None, None, 2, 0.0)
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
            &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
        )
        .unwrap();
    let masked = qk.to_f32();
    for i in 0..sq {
        assert_eq!(
            masked[i * sk + 2],
            f32::NEG_INFINITY,
            "mode-2 padding column must be -inf"
        );
        assert!(masked[i * sk].is_finite() && masked[i * sk + 1].is_finite());
    }

    // mode 3: post-softmax probabilities. Padding column must be 0, and each
    // row's valid probabilities sum to 1.
    let mut y3 = Owned::zeros_f32(&[b, h, sq, dv]);
    let mut pk3 = Owned::zeros_f32(&[b, h, sk, d]);
    let mut pv3 = Owned::zeros_f32(&[b, h, sk, dv]);
    let mut qk3 = Owned::zeros_f32(&[b, h, sq, sk]);
    kernel_v(24, Some(scale), false, None, None, 3, 0.0)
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
            &mut [
                y3.view_mut(),
                pk3.view_mut(),
                pv3.view_mut(),
                qk3.view_mut(),
            ],
        )
        .unwrap();
    let probs = qk3.to_f32();
    for i in 0..sq {
        assert_eq!(probs[i * sk + 2], 0.0, "mode-3 padding prob must be 0");
        let s = probs[i * sk] + probs[i * sk + 1];
        assert!((s - 1.0).abs() < 1e-6, "valid probs must sum to 1: {s}");
    }
}

#[test]
fn attention_3d_transpose_writeback_accepts_uninitialized_output_buffer() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    use std::mem::MaybeUninit;

    // Multiple heads and tokens require a token-major result. Accelerate
    // writes those columns directly and other backends transpose on output.
    let (b, h, sq, sk, d, dv) = (1usize, 2usize, 2usize, 2usize, 2usize, 2usize);
    let q: Vec<f32> = (0..b * sq * h * d)
        .map(|i| (i as f32 - 3.0) * 0.25)
        .collect();
    let k: Vec<f32> = (0..b * sk * h * d)
        .map(|i| (i as f32 - 4.0) * 0.2)
        .collect();
    let v: Vec<f32> = (0..b * sk * h * dv)
        .map(|i| (i as f32 + 1.0) * 0.1)
        .collect();
    let q_shape = [b, sq, h * d];
    let k_shape = [b, sk, h * d];
    let v_shape = [b, sk, h * dv];
    let q_st = compute_contiguous_strides(&q_shape).unwrap();
    let k_st = compute_contiguous_strides(&k_shape).unwrap();
    let v_st = compute_contiguous_strides(&v_shape).unwrap();
    let qv = TensorView::new(
        DevicePtr(q.as_ptr().cast()),
        DataType::Float32,
        &q_shape,
        &q_st,
        DeviceId::cpu(),
    );
    let kv = TensorView::new(
        DevicePtr(k.as_ptr().cast()),
        DataType::Float32,
        &k_shape,
        &k_st,
        DeviceId::cpu(),
    );
    let vv = TensorView::new(
        DevicePtr(v.as_ptr().cast()),
        DataType::Float32,
        &v_shape,
        &v_st,
        DeviceId::cpu(),
    );

    let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); b * sq * h * dv];
    let y_out = TensorMut::new(
        DevicePtrMut(y_uninit.as_mut_ptr().cast()),
        DataType::Float32,
        &v_shape,
        &v_st,
        DeviceId::cpu(),
    );
    kernel(Some(0.5), false, Some(h), Some(h), 0, 0.0)
        .execute(&[qv, kv, vv], &mut [y_out])
        .unwrap();
    let got: Vec<f32> = y_uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    assert!(got.iter().all(|v| v.is_finite()));

    // Rank-4 Q/K/V exercises `direct_out == true` into genuinely uninitialized `MaybeUninit<f32>`.
    let q4_shape = [b, h, sq, d];
    let k4_shape = [b, h, sk, d];
    let v4_shape = [b, h, sk, dv];
    let q4_st = compute_contiguous_strides(&q4_shape).unwrap();
    let k4_st = compute_contiguous_strides(&k4_shape).unwrap();
    let v4_st = compute_contiguous_strides(&v4_shape).unwrap();
    let q4v = TensorView::new(
        DevicePtr(q.as_ptr().cast()),
        DataType::Float32,
        &q4_shape,
        &q4_st,
        DeviceId::cpu(),
    );
    let k4v = TensorView::new(
        DevicePtr(k.as_ptr().cast()),
        DataType::Float32,
        &k4_shape,
        &k4_st,
        DeviceId::cpu(),
    );
    let v4v = TensorView::new(
        DevicePtr(v.as_ptr().cast()),
        DataType::Float32,
        &v4_shape,
        &v4_st,
        DeviceId::cpu(),
    );
    let mut y4_uninit = vec![MaybeUninit::<f32>::uninit(); b * h * sq * dv];
    let y4_out = TensorMut::new(
        DevicePtrMut(y4_uninit.as_mut_ptr().cast()),
        DataType::Float32,
        &v4_shape,
        &v4_st,
        DeviceId::cpu(),
    );
    kernel(Some(0.5), false, None, None, 0, 0.0)
        .execute(&[q4v, k4v, v4v], &mut [y4_out])
        .unwrap();
    let got4: Vec<f32> = y4_uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    assert!(got4.iter().all(|v| v.is_finite()));
}

/// Byte-identical migration guard: runs the kernel over a broad battery of
/// configurations and writes the raw f32 *bit patterns* of every output to
/// the file named by `ATTN_GOLDEN_DUMP`. Run pre- and post-migration and
/// diff the two dumps to prove bit-for-bit equivalence. `#[ignore]` so it
/// only runs when invoked explicitly.
#[test]
#[ignore]
fn byte_identical_capture() {
    use std::fmt::Write as _;
    let path =
        std::env::var("ATTN_GOLDEN_DUMP").unwrap_or_else(|_| "attn_golden_dump.txt".to_string());
    let mut out = String::new();

    // Deterministic case runner: dumps every output slot's bits.
    let mut dump = |name: &str, outs: &[Owned]| {
        let _ = write!(out, "CASE {name}");
        for o in outs {
            let _ = write!(out, " |");
            for x in o.to_f32() {
                let _ = write!(out, " {:08x}", x.to_bits());
            }
        }
        out.push('\n');
    };

    // Sweep: rank (3D/4D), causal, softcap, qk_mode, GQA group, with a KV
    // cache and a float mask, over deterministic conformance inputs.
    let mut idx = 0usize;
    for &rank4 in &[true, false] {
        for &causal in &[false, true] {
            for &softcap in &[0.0f32, 20.0, -15.0] {
                for qk_mode in 0..=3i64 {
                    for &(qh, kvh) in &[(2usize, 2usize), (4, 2), (2, 1)] {
                        idx += 1;
                        let (b, sq, sk, d, dv) = (2usize, 3usize, 3usize, 4usize, 4usize);
                        let q = conformance_values(b * qh * sq * d, idx);
                        let k = conformance_values(b * kvh * sk * d, idx + 1);
                        let v = conformance_values(b * kvh * sk * dv, idx + 2);
                        let want_qk = true;
                        let ker = kernel(Some(0.3), causal, Some(qh), Some(kvh), qk_mode, softcap);
                        let mut y;
                        let mut pk = Owned::zeros_f32(&[b, kvh, sk, d]);
                        let mut pv = Owned::zeros_f32(&[b, kvh, sk, dv]);
                        let mut qk = Owned::zeros_f32(&[b, qh, sq, sk]);
                        let (qi, ki, vi);
                        if rank4 {
                            y = Owned::zeros_f32(&[b, qh, sq, dv]);
                            qi = Owned::f32(&[b, qh, sq, d], &q);
                            ki = Owned::f32(&[b, kvh, sk, d], &k);
                            vi = Owned::f32(&[b, kvh, sk, dv], &v);
                        } else {
                            y = Owned::zeros_f32(&[b, sq, qh * dv]);
                            // 3D layout: (b, seq, heads*dim) from the bhsd data.
                            let q3 = bhsd_to_bsh(&q, b, qh, sq, d);
                            let k3 = bhsd_to_bsh(&k, b, kvh, sk, d);
                            let v3 = bhsd_to_bsh(&v, b, kvh, sk, dv);
                            qi = Owned::f32(&[b, sq, qh * d], &q3);
                            ki = Owned::f32(&[b, sk, kvh * d], &k3);
                            vi = Owned::f32(&[b, sk, kvh * dv], &v3);
                        }
                        let _ = want_qk;
                        ker.execute(
                            &[qi.view(), ki.view(), vi.view()],
                            &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
                        )
                        .unwrap();
                        dump(
                            &format!(
                                "sweep r4={rank4} causal={causal} softcap={softcap} qk={qk_mode} qh={qh} kvh={kvh}"
                            ),
                            &[y, pk, pv, qk],
                        );
                    }
                }
            }
        }
    }

    // Float additive mask (4D, broadcast over heads).
    {
        let (b, h, sq, sk, d, dv) = (1, 2, 2, 3, 3, 2);
        let q = conformance_values(b * h * sq * d, 7);
        let k = conformance_values(b * h * sk * d, 8);
        let v = conformance_values(b * h * sk * dv, 9);
        let mask = conformance_values(sq * sk, 11);
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(0.4), false, None, None, 2, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::f32(&[1, 1, sq, sk], &mask).view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        dump("float_mask", &[y]);
    }

    // Bool mask, including a fully-masked row.
    {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let q = conformance_values(b * h * sq * d, 13);
        let k = conformance_values(b * h * sk * d, 14);
        let v = conformance_values(b * h * sk * dv, 15);
        let mask = [true, false, false, false, false, false];
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(0.5), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::bool_(&[b, sq, sk], &mask).view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        dump("bool_mask_fully_masked_row", &[y]);
    }

    // KV cache concat + present outputs (4D).
    {
        let (b, h, sq, past, cur, d, dv) = (1, 2, 2, 2, 2, 3, 3);
        let q = conformance_values(b * h * sq * d, 21);
        let pk = conformance_values(b * h * past * d, 22);
        let pv = conformance_values(b * h * past * dv, 23);
        let ck = conformance_values(b * h * cur * d, 24);
        let cv = conformance_values(b * h * cur * dv, 25);
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut prk = Owned::zeros_f32(&[b, h, past + cur, d]);
        let mut prv = Owned::zeros_f32(&[b, h, past + cur, dv]);
        kernel(Some(0.3), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, cur, d], &ck).view(),
                    Owned::f32(&[b, h, cur, dv], &cv).view(),
                    absent(),
                    Owned::f32(&[b, h, past, d], &pk).view(),
                    Owned::f32(&[b, h, past, dv], &pv).view(),
                ],
                &mut [y.view_mut(), prk.view_mut(), prv.view_mut()],
            )
            .unwrap();
        dump("kv_cache", &[y, prk, prv]);
    }

    // nonpad_kv_seqlen: positive/zero/negative offsets + qk modes.
    for &(off_name, nonpad) in &[("pos", 3i64), ("zero", 2), ("neg", 1)] {
        for qk_mode in [2i64, 3] {
            let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
            let q = conformance_values(b * h * sq * d, 31);
            let k = conformance_values(b * h * sk * d, 32);
            let v = conformance_values(b * h * sk * dv, 33);
            let seq = [nonpad];
            let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
            let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
            let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
            let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
            kernel_v(24, Some(0.5), true, None, None, qk_mode, 0.0)
                .execute(
                    &[
                        Owned::f32(&[b, h, sq, d], &q).view(),
                        Owned::f32(&[b, h, sk, d], &k).view(),
                        Owned::f32(&[b, h, sk, dv], &v).view(),
                        absent(),
                        absent(),
                        absent(),
                        Owned::i64(&[b], &seq).view(),
                    ],
                    &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
                )
                .unwrap();
            dump(&format!("nonpad_{off_name}_qk{qk_mode}"), &[y, pk, pv, qk]);
        }
    }

    std::fs::write(&path, out).unwrap();
    eprintln!("wrote golden dump to {path}");
}
