use super::*;

#[test]
fn compact_gqa_prefill_transposes_candidate_rows_by_kv_head() {
    let mut node = Node::new(NodeId(0), "CompactGroupQueryAttention", vec![], vec![]);
    for (name, value) in [
        ("num_heads", 4),
        ("kv_num_heads", 2),
        ("local_window_size", 2),
    ] {
        node.attributes.insert(name.into(), Attribute::Int(value));
    }
    let kernel = CompactGqaFactory.create(&node, &[]).unwrap();
    let q = Owned::f32(&[1, 2, 4], &[0.; 8]);
    let k = Owned::f32(&[1, 2, 2], &[1., 2., 3., 4.]);
    let v = Owned::f32(&[1, 2, 2], &[10., 20., 30., 40.]);
    let past = Owned::f32(&[1, 2, 0, 1], &[]);
    let slots = Owned::i64(&[0], &[]);
    let query = Owned::i64(&[], &[0]);
    let mut y = Owned::zeros(DataType::Float32, &[1, 2, 4]);
    let mut keys = Owned::zeros(DataType::Float32, &[1, 2, 2, 1]);
    let mut values = Owned::zeros(DataType::Float32, &[1, 2, 2, 1]);
    kernel
        .execute(
            &[
                q.view(),
                k.view(),
                v.view(),
                past.view(),
                past.view(),
                slots.view(),
                query.view(),
            ],
            &mut [y.view_mut(), keys.view_mut(), values.view_mut()],
        )
        .unwrap();
    assert_eq!(y.to_f32(), &[10., 10., 20., 20., 20., 20., 30., 30.]);
    assert_eq!(keys.to_f32(), &[1., 3., 2., 4.]);
    assert_eq!(values.to_f32(), &[10., 30., 20., 40.]);
}

#[test]
fn prefill_gqa_grouping_and_causal_match_reference() {
    let q = vec![
        1., 0., 1., 0., 0., 1., 0., 1., 0., 1., 0., 1., 1., 0., 1., 0., 1., 1., 1., 1., -1., 1.,
        -1., 1.,
    ];
    let k_bsh = vec![1., 0., 0., 1., 0., 1., 1., 0., 1., 1., -1., 1.];
    let v_bsh = vec![1., 2., 10., 20., 3., 4., 30., 40., 5., 6., 50., 60.];
    let mut k_bnsh = vec![0.0; 12];
    let mut v_bnsh = vec![0.0; 12];
    for h in 0..2 {
        for s in 0..3 {
            for d in 0..2 {
                k_bnsh[(h * 3 + s) * 2 + d] = k_bsh[(s * 2 + h) * 2 + d];
                v_bnsh[(h * 3 + s) * 2 + d] = v_bsh[(s * 2 + h) * 2 + d];
            }
        }
    }
    let mut out = Owned::zeros_f32(&[1, 3, 8]);
    let mut pk = Owned::zeros_f32(&[1, 2, 3, 2]);
    let mut pv = Owned::zeros_f32(&[1, 2, 3, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 3, 8], &q).view(),
                Owned::f32(&[1, 3, 4], &k_bsh).view(),
                Owned::f32(&[1, 3, 4], &v_bsh).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    close(&out.to_f32(), &reference(&q, &k_bnsh, &v_bnsh, 3, 3, 0));
    assert_eq!(pk.shape, vec![1, 2, 3, 2]);
    close(&pk.to_f32(), &k_bnsh);
    close(&pv.to_f32(), &v_bnsh);
}

#[test]
fn unit_batch_scalar_seqlens_matches_canonical_vector() {
    let q = [1., 0., 1., 0., 0., 1., 0., 1.];
    let k = [1., 0., 0., 1.];
    let v = [1., 2., 10., 20.];
    let run = |seqlens_shape: &[usize]| {
        let mut out = Owned::zeros_f32(&[1, 1, 8]);
        let mut present_k = Owned::zeros_f32(&[1, 2, 1, 2]);
        let mut present_v = Owned::zeros_f32(&[1, 2, 1, 2]);
        gqa_kernel(&[])
            .execute(
                &[
                    Owned::f32(&[1, 1, 8], &q).view(),
                    Owned::f32(&[1, 1, 4], &k).view(),
                    Owned::f32(&[1, 1, 4], &v).view(),
                    absent(),
                    absent(),
                    Owned::i32(seqlens_shape, &[0]).view(),
                    Owned::i32(&[], &[1]).view(),
                ],
                &mut [out.view_mut(), present_k.view_mut(), present_v.view_mut()],
            )
            .unwrap();
        (out.to_f32(), present_k.to_f32(), present_v.to_f32())
    };

    assert_eq!(run(&[]), run(&[1]));
}

#[test]
fn scalar_seqlens_rejects_multi_row_batch_and_wrong_dtype() {
    let multi_row = Owned::i32(&[], &[0]);
    let error = normalized_sequence_lengths(&multi_row.view(), 2)
        .expect_err("a scalar cannot represent two batch rows");
    assert!(format!("{error}").contains("batch_size 2"));

    let wrong_dtype = Owned::i64(&[], &[0]);
    let error =
        normalized_sequence_lengths(&wrong_dtype.view(), 1).expect_err("seqlens_k must be int32");
    assert!(format!("{error}").contains("must be int32"));
}

#[test]
fn large_prefill_parallel_path_matches_reference() {
    let seq = 160;
    let q = (0..seq * 8)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect::<Vec<_>>();
    let k_bsh = (0..seq * 4)
        .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
        .collect::<Vec<_>>();
    let v_bsh = (0..seq * 4)
        .map(|i| ((i % 19) as f32 - 9.0) / 9.0)
        .collect::<Vec<_>>();
    let k_bnsh = bsh_to_bnsh(&k_bsh, seq, 2);
    let v_bnsh = bsh_to_bnsh(&v_bsh, seq, 2);
    let mut out = Owned::zeros_f32(&[1, seq, 8]);

    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, seq, 8], &q).view(),
                Owned::f32(&[1, seq, 4], &k_bsh).view(),
                Owned::f32(&[1, seq, 4], &v_bsh).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[(seq - 1) as i32]).view(),
                Owned::i32(&[], &[seq as i32]).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();

    close(&out.to_f32(), &reference(&q, &k_bnsh, &v_bnsh, seq, seq, 0));
}

#[test]
fn packed_qkv_matches_unpacked_and_independent_reference() {
    let q = vec![
        1., 0., 1., 0., 0., 1., 0., 1., 0., 1., 0., 1., 1., 0., 1., 0.,
    ];
    let k_bsh = vec![1., 0., 0., 1., 0., 1., 1., 0.];
    let v_bsh = vec![1., 2., 10., 20., 3., 4., 30., 40.];
    let mut packed = Vec::with_capacity(q.len() + k_bsh.len() + v_bsh.len());
    for s in 0..2 {
        packed.extend_from_slice(&q[s * 8..(s + 1) * 8]);
        packed.extend_from_slice(&k_bsh[s * 4..(s + 1) * 4]);
        packed.extend_from_slice(&v_bsh[s * 4..(s + 1) * 4]);
    }
    let k_bnsh = bsh_to_bnsh(&k_bsh, 2, 2);
    let v_bnsh = bsh_to_bnsh(&v_bsh, 2, 2);
    let want = reference(&q, &k_bnsh, &v_bnsh, 2, 2, 0);

    let mut unpacked_out = Owned::zeros_f32(&[1, 2, 8]);
    let mut packed_out = Owned::zeros_f32(&[1, 2, 8]);
    let mut unpacked_k = Owned::zeros_f32(&[1, 2, 2, 2]);
    let mut unpacked_v = Owned::zeros_f32(&[1, 2, 2, 2]);
    let mut packed_k = Owned::zeros_f32(&[1, 2, 2, 2]);
    let mut packed_v = Owned::zeros_f32(&[1, 2, 2, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 2, 8], &q).view(),
                Owned::f32(&[1, 2, 4], &k_bsh).view(),
                Owned::f32(&[1, 2, 4], &v_bsh).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[1]).view(),
                Owned::i32(&[], &[2]).view(),
            ],
            &mut [
                unpacked_out.view_mut(),
                unpacked_k.view_mut(),
                unpacked_v.view_mut(),
            ],
        )
        .unwrap();
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 2, 16], &packed).view(),
                absent(),
                absent(),
                absent(),
                absent(),
                Owned::i32(&[1], &[1]).view(),
                Owned::i32(&[], &[2]).view(),
            ],
            &mut [
                packed_out.view_mut(),
                packed_k.view_mut(),
                packed_v.view_mut(),
            ],
        )
        .unwrap();

    close(&unpacked_out.to_f32(), &want);
    close(&packed_out.to_f32(), &want);
    close(&packed_out.to_f32(), &unpacked_out.to_f32());
    close(&packed_k.to_f32(), &unpacked_k.to_f32());
    close(&packed_v.to_f32(), &unpacked_v.to_f32());
}
