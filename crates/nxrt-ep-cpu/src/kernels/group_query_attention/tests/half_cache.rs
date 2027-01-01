use super::*;

/// A `bf16` cache must **borrow** its bits, exactly as `f16` does.
///
/// Before this arm existed `bf16` fell through to `PastSrc::Dense`, which
/// calls `to_dense_f32_widen` over the *whole physical capacity* and keeps
/// the result in a fresh `Vec<f32>` — an O(capacity) allocation plus widen
/// on every decode step, immediately dropped by the append path that only
/// needed the new token's rows. `f16` never paid it. This asserts the two
/// half formats are now classified the same way, which is the entire point.
#[test]
fn a_contiguous_bf16_cache_borrows_its_bits_like_f16_does() {
    use nxrt_ir::DataType;
    let (heads, seq, dim) = (2usize, 8usize, 4usize);
    let bits = vec![0x3F80u16; heads * seq * dim];
    let shape = [1, heads, seq, dim];
    let strides = cache_strides(&shape);
    for (dtype, label) in [(DataType::Float16, "f16"), (DataType::BFloat16, "bf16")] {
        let view = half_cache_view(&bits, dtype, &shape, &strides);
        let cache = PastCache::from_cache(&view, heads, "past_key").expect("classify cache");
        assert!(
            !matches!(cache.src, PastSrc::Dense(_)),
            "{label}: a contiguous half cache must borrow, not widen the whole \
                 capacity into an owned Vec every step"
        );
    }
}

/// A non-contiguous `bf16` cache still has to take the owned path — the
/// borrowing arm is guarded on contiguity, and dropping that guard would
/// read the wrong elements.
#[test]
fn a_strided_bf16_cache_still_takes_the_owned_dense_path() {
    use nxrt_ir::DataType;
    let (heads, seq, dim) = (2usize, 4usize, 2usize);
    let bits = vec![0x3F80u16; heads * seq * dim * 2];
    let shape = [1, heads, seq, dim];
    // Stride the innermost axis by 2 elements: a valid view over every other
    // element, which is not contiguous.
    let strides = [
        (heads * seq * dim * 2) as i64,
        (seq * dim * 2) as i64,
        (dim * 2) as i64,
        2,
    ];
    let view = half_cache_view(&bits, DataType::BFloat16, &shape, &strides);
    let cache = PastCache::from_cache(&view, heads, "past_key").expect("classify cache");
    assert!(
        matches!(cache.src, PastSrc::Dense(_)),
        "a strided bf16 cache must not be borrowed as if it were contiguous"
    );
}

/// The borrowing arm must be bit-identical to the owned path it replaces.
/// The old path widened through `to_dense_f32_widen`, which reaches
/// `half::bf16::to_f32` and therefore *quiets* signalling NaN; the raw
/// shift in `widen_bf16_slice_into` does not. Those two spellings differ on
/// 126 of the 65536 patterns, so `widen_run` has to use the quieting
/// widen or this silently alters every bf16 decode.
///
/// Swept exhaustively rather than over a hand-picked sample: an earlier
/// version of this test listed one NaN and happened to pick a *quiet* one,
/// so it passed against a non-quieting widen. Every pattern, no judgement.
#[test]
fn the_bf16_borrowing_arm_widens_bit_identically_to_the_owned_path() {
    use nxrt_ir::DataType;
    let (heads, seq, dim) = (2usize, 4usize, 4usize);
    // 65536 patterns laid out as whole [heads, seq, dim] blocks.
    let block = heads * seq * dim;
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    assert_eq!(bits.len() % block, 0, "sweep must tile the cache geometry");
    let blocks = bits.len() / block;
    let shape = [blocks, heads, seq, dim];
    let strides = cache_strides(&shape);
    let view = half_cache_view(&bits, DataType::BFloat16, &shape, &strides);
    let cache = PastCache::from_cache(&view, heads, "past_key").expect("classify cache");
    assert!(
        matches!(cache.src, PastSrc::Bf16(_)),
        "the sweep is only meaningful against the borrowing arm"
    );
    let owned = to_dense_f32_widen("GroupQueryAttention", &view).expect("owned widen");

    // Walk several offsets and lengths so the run arithmetic is covered
    // too, not just a single whole-buffer widen. The odd start/len pairs
    // straddle the AVX2 8-lane body so the scalar tail is exercised.
    let n = bits.len();
    for (start, len) in [
        (0usize, n),
        (0, 1),
        (3, 5),
        (dim, dim * 2),
        (7, n - 7),
        (n - 3, 3),
    ] {
        let mut got = vec![0f32; len];
        cache.widen_run(start, &mut got);
        for (offset, value) in got.iter().enumerate() {
            let expected = owned[start + offset];
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "start={start} len={len} offset={offset}: borrowing arm widened \
                     0x{:04X} to 0x{:08X} but the owned path gives 0x{:08X}",
                bits[start + offset],
                value.to_bits(),
                expected.to_bits()
            );
        }
    }
}

#[test]
fn inplace_half_f16_decode_matches_copy_path() {
    half_decode_matches_copy_path(HalfKv::F16);
}

#[test]
fn inplace_half_bf16_decode_matches_copy_path() {
    half_decode_matches_copy_path(HalfKv::Bf16);
}

#[test]
fn inplace_half_with_fused_rope_matches_copy_path_bit_exact() {
    // Fused RoPE rotates current K in f32 before attention. The half
    // in-place path must attend over those unrounded f32 current rows
    // (matching `fill_present` bit-for-bit) while narrowing them into the
    // persistent half-precision cache.
    for kind in [HalfKv::F16, HalfKv::Bf16] {
        let kernel = gqa_kernel(&[("do_rotary", Attribute::Int(1))]);
        let dt = kind.dtype();
        let cpu = nxrt_ir::DeviceId::cpu();
        let past = 2usize;
        let total = 3usize;
        let capacity = 16usize;

        let q = vec![0.37, -0.83, 1.19, 0.23, -0.41, 0.91, -0.67, 0.53];
        let cur_k = vec![0.73, -0.29, 0.61, 0.89];
        let cur_v = vec![0.31, -0.47, 0.79, -0.13];
        let past_k_f32 = vec![0.25, -0.5, 0.75, 0.125, -0.625, 0.375, 0.5, -0.25];
        let past_v_f32 = vec![0.5, 0.25, -0.75, 0.125, 0.875, -0.375, 0.25, 0.625];
        let mut past_k_bits = vec![0u16; past_k_f32.len()];
        let mut past_v_bits = vec![0u16; past_v_f32.len()];
        kind.narrow_into(&past_k_f32, &mut past_k_bits);
        kind.narrow_into(&past_v_f32, &mut past_v_bits);

        let cos_vals: Vec<f32> = (0..total * (IP_DIM / 2))
            .map(|i| (0.37 * (i as f32 + 1.0)).cos())
            .collect();
        let sin_vals: Vec<f32> = (0..total * (IP_DIM / 2))
            .map(|i| (0.37 * (i as f32 + 1.0)).sin())
            .collect();

        // Copy path: separate past [1, KV, past, D] and present [1, KV, total, D].
        let q_in = Owned::f32(&[1, 1, IP_NUM_HEADS * IP_DIM], &q);
        let ck_in = Owned::f32(&[1, 1, IP_KV_HEADS * IP_DIM], &cur_k);
        let cv_in = Owned::f32(&[1, 1, IP_KV_HEADS * IP_DIM], &cur_v);
        let seqlens = Owned::i32(&[1], &[(total - 1) as i32]);
        let tsl = Owned::i32(&[], &[total as i32]);
        let cos = Owned::f32(&[total, IP_DIM / 2], &cos_vals);
        let sin = Owned::f32(&[total, IP_DIM / 2], &sin_vals);
        let past_shape = [1usize, IP_KV_HEADS, past, IP_DIM];
        let past_strides = compute_contiguous_strides(&past_shape).unwrap();
        let present_shape = [1usize, IP_KV_HEADS, total, IP_DIM];
        let present_strides = compute_contiguous_strides(&present_shape).unwrap();
        let mut copy_out = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);
        let mut copy_pk = vec![0u16; IP_KV_HEADS * total * IP_DIM];
        let mut copy_pv = vec![0u16; IP_KV_HEADS * total * IP_DIM];
        kernel
            .execute(
                &[
                    q_in.view(),
                    ck_in.view(),
                    cv_in.view(),
                    TensorView::new(
                        DevicePtr(past_k_bits.as_ptr() as *const _),
                        dt,
                        &past_shape,
                        &past_strides,
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(past_v_bits.as_ptr() as *const _),
                        dt,
                        &past_shape,
                        &past_strides,
                        cpu,
                    ),
                    seqlens.view(),
                    tsl.view(),
                    cos.view(),
                    sin.view(),
                ],
                &mut [
                    copy_out.view_mut(),
                    TensorMut::new(
                        DevicePtrMut(copy_pk.as_mut_ptr() as *mut _),
                        dt,
                        &present_shape,
                        &present_strides,
                        cpu,
                    ),
                    TensorMut::new(
                        DevicePtrMut(copy_pv.as_mut_ptr() as *mut _),
                        dt,
                        &present_shape,
                        &present_strides,
                        cpu,
                    ),
                ],
            )
            .unwrap();

        // In-place half path with spare capacity [1, KV, capacity, D].
        let mut kbuf = build_capacity_buffer_half(kind, capacity, past, &past_k_f32, 7.5);
        let mut vbuf = build_capacity_buffer_half(kind, capacity, past, &past_v_f32, 7.5);
        let cap_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
        let cap_strides = compute_contiguous_strides(&cap_shape).unwrap();
        let mut ip_out = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);
        let k_ptr = kbuf.as_mut_ptr() as *mut std::ffi::c_void;
        let v_ptr = vbuf.as_mut_ptr() as *mut std::ffi::c_void;
        let before = present_inplace_half_count();
        kernel
            .execute(
                &[
                    q_in.view(),
                    ck_in.view(),
                    cv_in.view(),
                    TensorView::new(DevicePtr(k_ptr), dt, &cap_shape, &cap_strides, cpu),
                    TensorView::new(DevicePtr(v_ptr), dt, &cap_shape, &cap_strides, cpu),
                    seqlens.view(),
                    tsl.view(),
                    cos.view(),
                    sin.view(),
                ],
                &mut [
                    ip_out.view_mut(),
                    TensorMut::new(DevicePtrMut(k_ptr), dt, &cap_shape, &cap_strides, cpu),
                    TensorMut::new(DevicePtrMut(v_ptr), dt, &cap_shape, &cap_strides, cpu),
                ],
            )
            .unwrap();
        assert!(
            present_inplace_half_count() > before,
            "half in-place path must fire for {kind:?} fused RoPE"
        );
        assert_eq!(
            ip_out
                .to_f32()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            copy_out
                .to_f32()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{kind:?} fused-RoPE attention output must be bit-identical to copy path"
        );
        assert_eq!(
            head_prefix_half(kind, &kbuf, capacity, total),
            head_prefix_half(kind, &copy_pk, total, total),
            "{kind:?} fused-RoPE cached keys must match copy path"
        );
        assert_eq!(
            head_prefix_half(kind, &vbuf, capacity, total),
            head_prefix_half(kind, &copy_pv, total, total),
            "{kind:?} fused-RoPE cached values must match copy path"
        );
    }
}

/// The load-bearing claim of the append path: a decode step must rewrite
/// **only** the new token's rows. This walks four steps through one capacity
/// buffer and asserts, after every step, that the already-resident history
/// and the unattended tail are bit-identical to what they were before the
/// step. A kernel that re-materialised the whole cache — the behaviour every
/// half-precision model got before this path existed — fails here even
/// though its numerics would still be correct.
#[test]
fn inplace_half_rewrites_only_the_new_rows() {
    for kind in [HalfKv::F16, HalfKv::Bf16] {
        let kernel = gqa_kernel(&[]);
        let capacity = 8usize;
        let past0 = 2usize;
        let past_k = vec![1., 0., 0., 1., 10., 0., 0., 10.];
        let past_v = vec![1., 2., 3., 4., 10., 20., 30., 40.];
        let mut kbuf = build_capacity_buffer_half(kind, capacity, past0, &past_k, 3.5);
        let mut vbuf = build_capacity_buffer_half(kind, capacity, past0, &past_v, 3.5);

        for step in 0..4usize {
            let past = past0 + step;
            let total = past + 1;
            let before_k = kbuf.clone();
            let before_v = vbuf.clone();
            let q = vec![0.5, -0.5, 1., 0., 0.25, 1., -1., 0.75];
            let cur_k = vec![0.5, 0.5, 7., 7.];
            let cur_v = vec![7., 8., 70., 80.];
            run_inplace_half_step(
                kernel.as_ref(),
                kind,
                capacity,
                total,
                1,
                &q,
                &cur_k,
                &cur_v,
                &mut kbuf,
                &mut vbuf,
            );

            for h in 0..IP_KV_HEADS {
                let row = h * capacity * IP_DIM;
                let appended = row + past * IP_DIM..row + total * IP_DIM;
                for (name, after, prior) in [("key", &kbuf, &before_k), ("value", &vbuf, &before_v)]
                {
                    for idx in row..row + capacity * IP_DIM {
                        if appended.contains(&idx) {
                            continue;
                        }
                        assert_eq!(
                            after[idx], prior[idx],
                            "{kind:?} step {step} rewrote present_{name} element {idx} \
                                 outside the appended range {appended:?}; the append path must \
                                 leave resident history and unattended capacity untouched"
                        );
                    }
                }
            }
        }
    }
}

/// Prefill (`q_seq > 1`) appends a whole span rather than one row, and must
/// still match the copy path and leave the spare capacity alone.
#[test]
fn inplace_half_prefill_matches_copy_path() {
    for kind in [HalfKv::F16, HalfKv::Bf16] {
        let kernel = gqa_kernel(&[]);
        let capacity = 6usize;
        let q_seq = 3usize;
        let total = 3usize;
        let query = vec![
            0.5, -0.5, 1., 0., 0.25, 1., -1., 0.75, 1., 1., 0., 0., 0.5, 0.5, 2., -2., 1., 0., 0.,
            1., 0.25, 0.25, -1., 1.,
        ];
        let cur_k = vec![1., 0., 10., 0., 0., 1., 0., 10., 0.5, 0.5, 5., 5.];
        let cur_v = vec![1., 2., 10., 20., 3., 4., 30., 40., 5., 6., 50., 60.];

        let (copy_out, copy_pk, copy_pv) = run_copy_step(
            kernel.as_ref(),
            0,
            total,
            q_seq,
            &query,
            &cur_k,
            &cur_v,
            &[],
            &[],
        );

        let mut kbuf = build_capacity_buffer_half(kind, capacity, 0, &[], 0.0);
        let mut vbuf = build_capacity_buffer_half(kind, capacity, 0, &[], 0.0);
        let half_out = run_inplace_half_step(
            kernel.as_ref(),
            kind,
            capacity,
            total,
            q_seq,
            &query,
            &cur_k,
            &cur_v,
            &mut kbuf,
            &mut vbuf,
        );

        assert_eq!(half_out, copy_out, "{kind:?} prefill output must match");
        assert_eq!(
            head_prefix_half(kind, &kbuf, capacity, total),
            copy_pk,
            "{kind:?} prefill present_key must match"
        );
        assert_eq!(
            head_prefix_half(kind, &vbuf, capacity, total),
            copy_pv,
            "{kind:?} prefill present_value must match"
        );
    }
}

/// `f16` and `bf16` share a width but not a bit layout, so a past/present
/// pair that disagrees must NOT be appended under either encoding — doing so
/// would reinterpret every history element. The gate declines, and the
/// owned-scratch path (which converts through the generic writer) handles it.
#[test]
fn detect_inplace_kv_half_rejects_mixed_encodings() {
    let kernel = raw_gqa_kernel(0, false);
    let capacity = 4usize;
    let present_len = IP_KV_HEADS * capacity * IP_DIM;
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let cpu = nxrt_ir::DeviceId::cpu();
    let mut kbuf = vec![0u16; present_len];
    let mut vbuf = vec![0u16; present_len];
    let k_ptr = kbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let v_ptr = vbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let view = |ptr: *mut std::ffi::c_void, dt: DataType| {
        TensorView::new(DevicePtr(ptr), dt, &kv_shape, &kv_strides, cpu)
    };
    let out_mut = |ptr: *mut std::ffi::c_void, dt: DataType| {
        TensorMut::new(DevicePtrMut(ptr), dt, &kv_shape, &kv_strides, cpu)
    };
    let past_view = view(k_ptr, DataType::Float16);
    let past_key = PastCache::from_cache(&past_view, IP_KV_HEADS, "past_key").unwrap();
    let out0 = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);

    let inputs = [
        out0.view(),
        out0.view(),
        out0.view(),
        view(k_ptr, DataType::Float16),
        view(v_ptr, DataType::Float16),
        out0.view(),
        out0.view(),
    ];
    // Same addresses, same width, different encoding on the present side.
    let mismatched = [
        out_mut(
            out0.bytes.as_ptr() as *mut std::ffi::c_void,
            DataType::Float32,
        ),
        out_mut(k_ptr, DataType::BFloat16),
        out_mut(v_ptr, DataType::BFloat16),
    ];
    assert_eq!(
        kernel.detect_inplace_kv_half(&inputs, &mismatched, capacity, present_len, Some(&past_key)),
        None,
        "an f16 past with a bf16 present must not be appended in place"
    );

    // Matched encodings at the same addresses do fire, proving the rejection
    // above is the encoding mismatch and not some unrelated gate condition.
    let matched = [
        out_mut(
            out0.bytes.as_ptr() as *mut std::ffi::c_void,
            DataType::Float32,
        ),
        out_mut(k_ptr, DataType::Float16),
        out_mut(v_ptr, DataType::Float16),
    ];
    assert_eq!(
        kernel.detect_inplace_kv_half(&inputs, &matched, capacity, present_len, Some(&past_key)),
        Some(HalfKv::F16),
        "a matched f16 past/present pair must be appended in place"
    );
}

/// Without structural aliasing there is no resident history to append to, so
/// the gate must decline and leave the pre-existing copy path in charge.
#[test]
fn detect_inplace_kv_half_rejects_unaliased_present() {
    let kernel = raw_gqa_kernel(0, false);
    let capacity = 4usize;
    let present_len = IP_KV_HEADS * capacity * IP_DIM;
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let cpu = nxrt_ir::DeviceId::cpu();
    let mut kbuf = vec![0u16; present_len];
    let mut vbuf = vec![0u16; present_len];
    let mut other_k = vec![0u16; present_len];
    let mut other_v = vec![0u16; present_len];
    let k_ptr = kbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let v_ptr = vbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let dt = DataType::Float16;
    let past_view = TensorView::new(DevicePtr(k_ptr), dt, &kv_shape, &kv_strides, cpu);
    let past_key = PastCache::from_cache(&past_view, IP_KV_HEADS, "past_key").unwrap();
    let out0 = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);
    let inputs = [
        out0.view(),
        out0.view(),
        out0.view(),
        TensorView::new(DevicePtr(k_ptr), dt, &kv_shape, &kv_strides, cpu),
        TensorView::new(DevicePtr(v_ptr), dt, &kv_shape, &kv_strides, cpu),
        out0.view(),
        out0.view(),
    ];
    let outputs = [
        TensorMut::new(
            DevicePtrMut(out0.bytes.as_ptr() as *mut std::ffi::c_void),
            DataType::Float32,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
        TensorMut::new(
            DevicePtrMut(other_k.as_mut_ptr() as *mut std::ffi::c_void),
            dt,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
        TensorMut::new(
            DevicePtrMut(other_v.as_mut_ptr() as *mut std::ffi::c_void),
            dt,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
    ];
    assert_eq!(
        kernel.detect_inplace_kv_half(&inputs, &outputs, capacity, present_len, Some(&past_key)),
        None,
        "distinct present buffers must keep the copy path"
    );
}
