use super::*;

#[test]
fn concat_cache_is_bit_identical_to_the_scalar_scatter() {
    for &(batch, heads, past_seq, cur_seq, dim) in &[
        (1, 1, 1, 1, 1),
        (1, 1, 0, 3, 4),
        (1, 2, 3, 1, 4),
        (2, 3, 5, 2, 7),
        (1, 4, 17, 1, 8),
        (3, 2, 1, 9, 5),
        (2, 2, 4, 4, 1),
    ] {
        let past = ramp(batch, heads, past_seq, dim, 1.0);
        let cur = ramp(batch, heads, cur_seq, dim, 1000.0);
        let expected = concat_cache_scalar_reference(&past, &cur);
        let mut dst = vec![std::mem::MaybeUninit::uninit(); expected.len()];
        let ptr = dst.as_ptr().cast::<f32>();
        let direct = concat_cache(
            Some(&past),
            ramp(batch, heads, cur_seq, dim, 1000.),
            "key",
            Some(&mut dst),
        )
        .unwrap();
        assert_eq!(direct.data.as_ptr(), ptr);
        assert_eq!(direct.data, expected);
        let got = concat_cache(Some(&past), cur, "key", None).expect("shapes are compatible");

        assert_eq!(got.seq, past_seq + cur_seq);
        assert_eq!(got.batch, batch);
        assert_eq!(got.heads, heads);
        assert_eq!(got.dim, dim);
        assert_eq!(
            got.data, expected,
            "concat_cache diverged from the scalar scatter at \
                 batch={batch} heads={heads} past_seq={past_seq} cur_seq={cur_seq} dim={dim}"
        );
    }
}

#[test]
fn mha_4d_no_mask_matches_reference() {
    let (b, h, sq, sk, d, dv) = (2, 2, 3, 4, 5, 6);
    let q: Vec<f32> = (0..b * h * sq * d)
        .map(|i| (i as f32 * 0.1).sin())
        .collect();
    let k: Vec<f32> = (0..b * h * sk * d)
        .map(|i| (i as f32 * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..b * h * sk * dv)
        .map(|i| (i as f32 * 0.03) - 0.5)
        .collect();
    let scale = 0.3f32;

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

    let qv = Owned::f32(&[b, h, sq, d], &q);
    let kv = Owned::f32(&[b, h, sk, d], &k);
    let vv = Owned::f32(&[b, h, sk, dv], &v);
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(Some(scale), false, None, None, 0, 0.0)
        .execute(&[qv.view(), kv.view(), vv.view()], &mut [out.view_mut()])
        .unwrap();
    approx(&out.to_f32(), &want, 1e-5);
}

#[test]
fn attention_writes_interleaved_heads_with_offset_and_guard_slots() {
    use nxrt_ep_api::{DeviceId, DevicePtrMut};
    let (b, h, seq, dim) = (2, 4, 3, 3);
    let q = Owned::zeros_f32(&[b, h, seq, 2]);
    let k = Owned::zeros_f32(&[b, 2, 1, 2]);
    let v = Owned::f32(
        &[b, 2, 1, dim],
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
    );
    let mut dst = vec![-1.0f32; b * h * seq * dim + 2];
    let out = TensorMut::new(
        DevicePtrMut(dst.as_mut_ptr().cast()),
        DataType::Float32,
        &[2, 4, 3, 3],
        &[36, 3, 12, 1],
        DeviceId::cpu(),
    )
    .with_byte_offset(size_of::<f32>());
    kernel(None, false, None, None, 0, 0.)
        .execute(&[q.view(), k.view(), v.view()], &mut [out])
        .unwrap();
    assert_eq!(dst[0], -1.);
    assert_eq!(dst[dst.len() - 1], -1.);
    for (i, row) in dst[1..dst.len() - 1].chunks_exact(dim).enumerate() {
        let first = ((i / (seq * h)) * 2 + (i % h) / 2) * dim;
        assert_eq!(row, &[first as f32, (first + 1) as f32, (first + 2) as f32]);
    }
}

#[test]
fn default_scale_is_inv_sqrt_head_size() {
    let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 4, 3);
    let q: Vec<f32> = (0..b * h * sq * d).map(|i| i as f32 * 0.2).collect();
    let k: Vec<f32> = (0..b * h * sk * d).map(|i| i as f32 * 0.1).collect();
    let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.05).collect();
    let scale = 1.0 / (d as f32).sqrt();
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
    let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
    kernel(None, false, None, None, 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, h, sq, d], &q).view(),
                Owned::f32(&[b, h, sk, d], &k).view(),
                Owned::f32(&[b, h, sk, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want, 1e-6);
}

#[test]
fn three_d_reshape_matches_four_d() {
    // 3D inputs with q_num_heads/kv_num_heads reshape to the same result as
    // the equivalent 4D layout.
    let (b, h, sq, sk, d, dv) = (2, 2, 2, 3, 2, 2);
    let scale = 0.5f32;
    // Build 3D buffers: Q (b, sq, h*d), K (b, sk, h*d), V (b, sk, h*dv).
    let q3: Vec<f32> = (0..b * sq * h * d)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k3: Vec<f32> = (0..b * sk * h * d)
        .map(|i| (i as f32 * 0.09).cos())
        .collect();
    let v3: Vec<f32> = (0..b * sk * h * dv).map(|i| i as f32 * 0.02).collect();

    // 4D equivalents obtained by transposing (b, s, h, d) → (b, h, s, d).
    let to4d = |src: &[f32], s: usize, dd: usize| {
        let mut out = vec![0.0f32; b * h * s * dd];
        for bb in 0..b {
            for ss in 0..s {
                for hh in 0..h {
                    for e in 0..dd {
                        let si = ((bb * s + ss) * h + hh) * dd + e;
                        let di = ((bb * h + hh) * s + ss) * dd + e;
                        out[di] = src[si];
                    }
                }
            }
        }
        out
    };
    let q4 = to4d(&q3, sq, d);
    let k4 = to4d(&k3, sk, d);
    let v4 = to4d(&v3, sk, dv);
    let want4 = reference(
        &q4,
        &k4,
        &v4,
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
    // Convert reference (b, h, sq, dv) back to 3D (b, sq, h*dv) for compare.
    let mut want3 = vec![0.0f32; b * sq * h * dv];
    for bb in 0..b {
        for hh in 0..h {
            for ss in 0..sq {
                for c in 0..dv {
                    let si = ((bb * h + hh) * sq + ss) * dv + c;
                    let di = (bb * sq + ss) * (h * dv) + hh * dv + c;
                    want3[di] = want4[si];
                }
            }
        }
    }

    let mut out = Owned::zeros_f32(&[b, sq, h * dv]);
    kernel(Some(scale), false, Some(h), Some(h), 0, 0.0)
        .execute(
            &[
                Owned::f32(&[b, sq, h * d], &q3).view(),
                Owned::f32(&[b, sk, h * d], &k3).view(),
                Owned::f32(&[b, sk, h * dv], &v3).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    approx(&out.to_f32(), &want3, 1e-5);
}

#[test]
fn mla_gqa_decode_with_asymmetric_head_dims_matches_hand_computed_result() {
    let (batch, q_heads, kv_heads, seq, past_seq) = (1, 4, 2, 1, 2);
    let (qk_head_dim, v_head_dim) = (2, 1);
    let total_seq = past_seq + seq;

    // Zero Q makes all three cache positions equiprobable. GQA maps query
    // heads 0/1 to KV head 0 and 2/3 to KV head 1.
    let q = [0.0; 8];
    let k = [10.0, 20.0, 30.0, 40.0];
    let v = [5.0, 8.0];
    let past_key = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
    let past_value = [1.0, 3.0, 2.0, 4.0];

    let mut y = Owned::zeros_f32(&[batch, seq, q_heads * v_head_dim]);
    let mut present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
    let mut present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
    kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
        .execute(
            &[
                Owned::f32(&[batch, seq, q_heads * qk_head_dim], &q).view(),
                Owned::f32(&[batch, seq, kv_heads * qk_head_dim], &k).view(),
                Owned::f32(&[batch, seq, kv_heads * v_head_dim], &v).view(),
                absent(),
                Owned::f32(&[batch, kv_heads, past_seq, qk_head_dim], &past_key).view(),
                Owned::f32(&[batch, kv_heads, past_seq, v_head_dim], &past_value).view(),
            ],
            &mut [
                y.view_mut(),
                present_key.view_mut(),
                present_value.view_mut(),
            ],
        )
        .unwrap();

    assert_eq!(y.shape, [batch, seq, q_heads * v_head_dim]);
    assert_eq!(present_key.shape, [batch, kv_heads, total_seq, qk_head_dim]);
    assert_eq!(
        present_value.shape,
        [batch, kv_heads, total_seq, v_head_dim]
    );
    approx(&y.to_f32(), &[3.0, 3.0, 14.0 / 3.0, 14.0 / 3.0], 1e-6);
    assert_eq!(
        present_key.to_f32(),
        [
            1.0, 0.0, 0.0, 1.0, 10.0, 20.0, 2.0, 0.0, 0.0, 2.0, 30.0, 40.0
        ]
    );
    assert_eq!(present_value.to_f32(), [1.0, 3.0, 5.0, 2.0, 4.0, 8.0]);
}
