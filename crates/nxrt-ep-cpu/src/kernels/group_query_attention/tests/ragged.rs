use super::*;

#[test]
fn inplace_half_batch_with_ragged_seqlens_matches_copy_path() {
    for kind in [HalfKv::F16, HalfKv::Bf16] {
        // batch 2, per-row histories of 3 and 1 tokens, one new token each.
        half_ragged_case(kind, 2, 6, 1, &[4, 2], 3);
    }
}

#[test]
fn inplace_half_chunked_prefill_matches_copy_path() {
    for kind in [HalfKv::F16, HalfKv::Bf16] {
        // A 3-token chunk appended on top of a 2-token history, spare
        // capacity left over: exercises `cur.seq > 1` with `past_len > 0`.
        half_ragged_case(kind, 1, 8, 3, &[5], 2);
    }
}

#[test]
fn inplace_decode_matches_copy_path_at_exact_capacity() {
    // capacity == total ⇒ the in-place buffer layout is identical to the
    // copy path's present, so the whole cache compares byte-for-byte.
    let kernel = gqa_kernel(&[]);
    let past = 3usize;
    let total = 4usize;
    let capacity = 4usize;
    let query = vec![0.5, -0.5, 1., 0., 0.25, 1., -1., 0.75];
    let past_k = vec![1., 0., 0., 1., 2., -1., 10., 0., 0., 10., 5., 5.];
    let past_v = vec![1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.];
    let cur_k = vec![0.5, 0.5, 7., 7.];
    let cur_v = vec![7., 8., 70., 80.];

    let (copy_out, copy_pk, copy_pv) = run_copy_step(
        kernel.as_ref(),
        past,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &past_k,
        &past_v,
    );

    let mut kbuf = build_capacity_buffer(capacity, past, &past_k, 0.0);
    let mut vbuf = build_capacity_buffer(capacity, past, &past_v, 0.0);
    let inplace_out = run_inplace_step(
        kernel.as_ref(),
        capacity,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &mut kbuf,
        &mut vbuf,
    );

    assert_eq!(inplace_out, copy_out);
    assert_eq!(kbuf, copy_pk);
    assert_eq!(vbuf, copy_pv);
}

#[test]
fn inplace_prefill_then_decode_boundary_matches_copy_path() {
    // Prefill P tokens into an empty capacity buffer, then decode one token,
    // driving BOTH the copy path and the in-place path with the same inputs
    // and asserting identical logits/cache at every step.
    let kernel = gqa_kernel(&[]);
    let capacity = 8usize;
    // ── Prefill: past=0, total=P, q_seq=P ──
    let prefill = 3usize;
    let query_p = vec![
        1., 0., 0., 1., 1., 1., 0., 0., // s0
        0., 1., 1., 0., 0., 1., 1., 1., // s1
        1., 1., 0., 0., 1., 0., 0., 1., // s2
    ];
    let cur_k_p = vec![1., 0., 0., 1., 0., 1., 1., 0., 1., 1., 0., 1.];
    let cur_v_p = vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let empty: Vec<f32> = Vec::new();
    let (copy_out_p, copy_pk_p, copy_pv_p) = run_copy_step(
        kernel.as_ref(),
        0,
        prefill,
        prefill,
        &query_p,
        &cur_k_p,
        &cur_v_p,
        &empty,
        &empty,
    );
    let mut kbuf = vec![0.0f32; IP_KV_HEADS * capacity * IP_DIM];
    let mut vbuf = vec![0.0f32; IP_KV_HEADS * capacity * IP_DIM];
    let inplace_out_p = run_inplace_step(
        kernel.as_ref(),
        capacity,
        prefill,
        prefill,
        &query_p,
        &cur_k_p,
        &cur_v_p,
        &mut kbuf,
        &mut vbuf,
    );
    assert_eq!(inplace_out_p, copy_out_p, "prefill logits mismatch");
    assert_eq!(
        head_prefix(&kbuf, capacity, prefill),
        copy_pk_p,
        "prefill key mismatch"
    );
    assert_eq!(
        head_prefix(&vbuf, capacity, prefill),
        copy_pv_p,
        "prefill value mismatch"
    );

    // ── Decode: past=P, total=P+1, q_seq=1 — reads the prefilled rows ──
    let total = prefill + 1;
    let query_d = vec![0.3, 0.7, 1., -1., 0., 1., 0.5, 0.5];
    let cur_k_d = vec![0.9, 0.1, 2., 2.];
    let cur_v_d = vec![13., 14., 15., 16.];
    // The copy path's past is the prefill present cache [1, KV, P, DIM].
    let (copy_out_d, copy_pk_d, copy_pv_d) = run_copy_step(
        kernel.as_ref(),
        prefill,
        total,
        1,
        &query_d,
        &cur_k_d,
        &cur_v_d,
        &copy_pk_p,
        &copy_pv_p,
    );
    let inplace_out_d = run_inplace_step(
        kernel.as_ref(),
        capacity,
        total,
        1,
        &query_d,
        &cur_k_d,
        &cur_v_d,
        &mut kbuf,
        &mut vbuf,
    );
    assert_eq!(inplace_out_d, copy_out_d, "decode logits mismatch");
    assert_eq!(
        head_prefix(&kbuf, capacity, total),
        copy_pk_d,
        "decode key mismatch"
    );
    assert_eq!(
        head_prefix(&vbuf, capacity, total),
        copy_pv_d,
        "decode value mismatch"
    );
}

#[test]
fn inplace_matches_copy_path_with_rotary_and_local_window() {
    // The append fast path must be invariant to rotary embedding and local
    // (sliding-window) masking, which alter K storage and attention bounds.
    let past = 4usize;
    let total = 5usize;
    let capacity = 7usize;
    let extra = vec![
        ("num_heads", Attribute::Int(IP_NUM_HEADS as i64)),
        ("kv_num_heads", Attribute::Int(IP_KV_HEADS as i64)),
        ("local_window_size", Attribute::Int(3)),
    ];
    let kernel = kernel(&extra);
    let query: Vec<f32> = (0..IP_NUM_HEADS * IP_DIM)
        .map(|i| mixed_scale_value(i, 11))
        .collect();
    let past_k: Vec<f32> = (0..IP_KV_HEADS * past * IP_DIM)
        .map(|i| mixed_scale_value(i, 22))
        .collect();
    let past_v: Vec<f32> = (0..IP_KV_HEADS * past * IP_DIM)
        .map(|i| mixed_scale_value(i, 33))
        .collect();
    let cur_k: Vec<f32> = (0..IP_KV_HEADS * IP_DIM)
        .map(|i| mixed_scale_value(i, 44))
        .collect();
    let cur_v: Vec<f32> = (0..IP_KV_HEADS * IP_DIM)
        .map(|i| mixed_scale_value(i, 55))
        .collect();

    let (copy_out, copy_pk, copy_pv) = run_copy_step(
        kernel.as_ref(),
        past,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &past_k,
        &past_v,
    );
    let mut kbuf = build_capacity_buffer(capacity, past, &past_k, 42.0);
    let mut vbuf = build_capacity_buffer(capacity, past, &past_v, 42.0);
    let inplace_out = run_inplace_step(
        kernel.as_ref(),
        capacity,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &mut kbuf,
        &mut vbuf,
    );

    assert_eq!(inplace_out, copy_out);
    assert_eq!(head_prefix(&kbuf, capacity, total), copy_pk);
    assert_eq!(head_prefix(&vbuf, capacity, total), copy_pv);
}

#[test]
fn detect_inplace_kv_gate_true_only_on_structural_aliasing() {
    let kernel = raw_gqa_kernel(0, false);
    let capacity = 5usize;
    let total = 3usize;
    let present_seq = capacity; // == cache.seq for the aliased buffer
    let present_len = IP_KV_HEADS * present_seq * IP_DIM;
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut kbuf = vec![0.0f32; present_len];
    let mut vbuf = vec![0.0f32; present_len];
    let k_ptr = kbuf.as_mut_ptr();
    let v_ptr = vbuf.as_mut_ptr();
    let cpu = nxrt_ir::DeviceId::cpu();
    let make_view = |ptr: *const f32| {
        TensorView::new(
            DevicePtr(ptr as *const std::ffi::c_void),
            DataType::Float32,
            &kv_shape,
            &kv_strides,
            cpu,
        )
    };
    let make_mut = |ptr: *mut f32| {
        TensorMut::new(
            DevicePtrMut(ptr as *mut std::ffi::c_void),
            DataType::Float32,
            &kv_shape,
            &kv_strides,
            cpu,
        )
    };
    let past_view_gate = make_view(k_ptr);
    let past_key = PastCache::from_cache(&past_view_gate, IP_KV_HEADS, "past_key").unwrap();

    // Aliased (present==past) ⇒ fast path fires.
    let out0 = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);
    let inputs_aliased = [
        out0.view(),
        out0.view(),
        out0.view(),
        make_view(k_ptr),
        make_view(v_ptr),
        out0.view(),
        out0.view(),
    ];
    let outputs_aliased = [make_mut(k_ptr.cast()), make_mut(k_ptr), make_mut(v_ptr)];
    assert!(
        kernel.detect_inplace_kv(
            &inputs_aliased,
            &outputs_aliased,
            present_seq,
            present_len,
            Some(&past_key)
        ),
        "structural present==past aliasing must be detected"
    );

    // Distinct present buffers ⇒ copy path.
    let mut other_k = vec![0.0f32; present_len];
    let mut other_v = vec![0.0f32; present_len];
    let outputs_distinct = [
        make_mut(k_ptr.cast()),
        make_mut(other_k.as_mut_ptr()),
        make_mut(other_v.as_mut_ptr()),
    ];
    assert!(
        !kernel.detect_inplace_kv(
            &inputs_aliased,
            &outputs_distinct,
            present_seq,
            present_len,
            Some(&past_key)
        ),
        "non-aliased present must fall back to the copy path"
    );

    // Capacity does not cover total (present_sequence_length != cache.seq).
    assert!(
        !kernel.detect_inplace_kv(
            &inputs_aliased,
            &outputs_aliased,
            total,
            present_len,
            Some(&past_key)
        ),
        "capacity-limited case must fall back"
    );

    // No past cache ⇒ copy path.
    assert!(
        !kernel.detect_inplace_kv(
            &inputs_aliased,
            &outputs_aliased,
            present_seq,
            present_len,
            None
        ),
        "absent past must fall back"
    );
}

#[test]
fn detect_inplace_kv_gate_rejects_f16_cache() {
    let kernel = raw_gqa_kernel(0, false);
    let capacity = 4usize;
    let present_seq = capacity;
    let present_len = IP_KV_HEADS * present_seq * IP_DIM;
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let cpu = nxrt_ir::DeviceId::cpu();
    // f16 aliased buffer: the *f32* append path is contiguous-f32 only, so
    // this gate must reject it. Half-precision aliasing is handled by
    // `detect_inplace_kv_half`, which routes to the half append path instead.
    let mut kbuf = Owned::f16(&kv_shape, &vec![0.0; present_len]);
    let mut vbuf = Owned::f16(&kv_shape, &vec![0.0; present_len]);
    let k_ptr = kbuf.bytes.as_mut_ptr() as *mut std::ffi::c_void;
    let v_ptr = vbuf.bytes.as_mut_ptr() as *mut std::ffi::c_void;
    let past_view = TensorView::new(
        DevicePtr(k_ptr),
        DataType::Float16,
        &kv_shape,
        &kv_strides,
        cpu,
    );
    let past_key = PastCache::from_cache(&past_view, IP_KV_HEADS, "past_key").unwrap();
    let out0 = Owned::zeros_f32(&[1, 1, IP_NUM_HEADS * IP_DIM]);
    let inputs = [
        out0.view(),
        out0.view(),
        out0.view(),
        TensorView::new(
            DevicePtr(k_ptr),
            DataType::Float16,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
        TensorView::new(
            DevicePtr(v_ptr),
            DataType::Float16,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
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
            DevicePtrMut(k_ptr),
            DataType::Float16,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
        TensorMut::new(
            DevicePtrMut(v_ptr),
            DataType::Float16,
            &kv_shape,
            &kv_strides,
            cpu,
        ),
    ];
    assert!(
        !kernel.detect_inplace_kv(&inputs, &outputs, present_seq, present_len, Some(&past_key)),
        "f16 caches must not take the f32-only in-place path"
    );
}
