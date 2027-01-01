use super::*;

/// The pooled fill must produce exactly the bytes the single-threaded fill
/// does. The gate is lowered rather than the cache enlarged so the whole
/// present tensor stays small enough to compare element by element, and the
/// geometry uses per-batch-differing `seqlens_k` so every row has a
/// different attended length and a different zeroed tail — an off-by-one in
/// the `row_index -> (batch, kv-head)` mapping cannot survive it.
#[test]
fn pooled_present_fill_is_bit_identical_to_the_serial_fill() {
    let serialised = present_test_guard();
    let kernel = gqa_kernel_with_heads(8, 4, &[]);
    // 4 batches x 4 kv-heads = 16 disjoint rows, capacity 24, dim 8.
    let case = PresentCase::with_seqlens(8, 4, 8, 24, &[3, 11, 23, 17]);

    let serial = {
        let _gate = PresentParallelOverride::bytes_per_worker(&serialised, usize::MAX - 1);
        case.run(kernel.as_ref())
    };
    let serial_fills = pooled_fill_count();
    let pooled = {
        let _gate = PresentParallelOverride::bytes_per_worker(&serialised, 1);
        case.run(kernel.as_ref())
    };

    assert_eq!(serial.0, pooled.0, "attention output diverged");
    assert_eq!(serial.1, pooled.1, "present_key diverged");
    assert_eq!(serial.2, pooled.2, "present_value diverged");

    // Falsifier for the gate itself: on any host with more than one decode
    // worker the lowered threshold must actually have engaged the pooled
    // arm, so the two arms above are not both the serial code path.
    if crate::kernels::matmul_nbits::active_decode_worker_count() > 1 {
        assert!(
            pooled_fill_count() > serial_fills,
            "lowered gate did not engage the pooled fill"
        );
    }
}

/// A half-precision past cache widened straight into f32 graph outputs is
/// the layout real models use, and it exercises `widen_run` on the direct
/// arm. It must still match the owned-scratch arm bit for bit, including
/// the per-batch tails.
#[test]
fn direct_present_matches_scratch_with_an_f16_past_cache() {
    let serialised = present_test_guard();
    let kernel = gqa_kernel_with_heads(4, 2, &[]);
    let (batch, heads, kv_heads, dim, capacity) = (2usize, 4usize, 2usize, 8usize, 12usize);
    let seqlens: [i32; 2] = [4, 9];
    let total = seqlens.iter().copied().max().unwrap() + 1;
    let past_bits: Vec<u16> = (0..batch * kv_heads * capacity * dim)
        .map(|i| ((i * 37 + 11) % 30000) as u16)
        .collect();
    let make =
        |n: usize, salt: u64| -> Vec<f32> { (0..n).map(|i| mixed_scale_value(i, salt)).collect() };
    let query = make(batch * heads * dim, 0x71);
    let key = make(batch * kv_heads * dim, 0x72);
    let value = make(batch * kv_heads * dim, 0x73);
    let present_shape = [batch, kv_heads, capacity.max(total as usize), dim];

    let run = || {
        let mut out = Owned::zeros_f32(&[batch, 1, heads * dim]);
        let mut present_key = Owned::zeros_f32(&present_shape);
        let mut present_value = Owned::zeros_f32(&present_shape);
        kernel
            .execute(
                &[
                    Owned::f32(&[batch, 1, heads * dim], &query).view(),
                    Owned::f32(&[batch, 1, kv_heads * dim], &key).view(),
                    Owned::f32(&[batch, 1, kv_heads * dim], &value).view(),
                    Owned::f16_bits(&[batch, kv_heads, capacity, dim], &past_bits).view(),
                    Owned::f16_bits(&[batch, kv_heads, capacity, dim], &past_bits).view(),
                    Owned::i32(&[batch], &seqlens).view(),
                    Owned::i32(&[], &[total]).view(),
                ],
                &mut [
                    out.view_mut(),
                    present_key.view_mut(),
                    present_value.view_mut(),
                ],
            )
            .unwrap();
        (out.to_f32(), present_key.to_f32(), present_value.to_f32())
    };

    let scratch = {
        let _forced = PresentScratchOverride::forced(&serialised);
        run()
    };
    let direct = run();
    assert_eq!(scratch.0, direct.0, "attention output diverged");
    assert_eq!(scratch.1, direct.1, "present_key diverged");
    assert_eq!(scratch.2, direct.2, "present_value diverged");
}

/// Building the present cache inside the graph outputs must produce the
/// exact same bits as the owned-scratch path it replaced — attention output
/// and both present tensors. Covers the no-tail decode geometry.
#[test]
fn direct_present_is_bit_identical_to_owned_scratch() {
    let serialised = present_test_guard();
    let kernel = gqa_kernel_with_heads(8, 2, &[]);
    let case = PresentCase::new(2, 8, 2, 16, 5, 6);

    let scratch = {
        let _forced = PresentScratchOverride::forced(&serialised);
        let before = present_scratch_count();
        let result = case.run(kernel.as_ref());
        assert!(
            present_scratch_count() > before,
            "override must route through the owned-scratch path"
        );
        result
    };

    let before = present_direct_count();
    let direct = case.run(kernel.as_ref());
    assert!(
        present_direct_count() > before,
        "distinct contiguous f32 present outputs must take the direct path"
    );

    assert_eq!(
        direct.0, scratch.0,
        "attention output must be bit-identical"
    );
    assert_eq!(direct.1, scratch.1, "present_key must be bit-identical");
    assert_eq!(direct.2, scratch.2, "present_value must be bit-identical");
}

/// Same equivalence when the cache buffer is larger than the live context,
/// i.e. there is an unattended tail. The direct path zeroes only the tail
/// rows instead of pre-zeroing the whole output, so this pins that the tail
/// really is zero and the prefix is untouched.
#[test]
fn direct_present_zeroes_only_the_unattended_tail() {
    let serialised = present_test_guard();
    const BATCH: usize = 1;
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const PAST: usize = 3;
    const CAPACITY: usize = 9;
    let kernel = gqa_kernel_with_heads(4, KV_HEADS as i64, &[]);
    let case = PresentCase::new(BATCH, 4, KV_HEADS, DIM, PAST, CAPACITY);

    let scratch = {
        let _forced = PresentScratchOverride::forced(&serialised);
        case.run(kernel.as_ref())
    };
    let direct = case.run(kernel.as_ref());
    assert_eq!(direct.0, scratch.0);
    assert_eq!(direct.1, scratch.1);
    assert_eq!(direct.2, scratch.2);

    let total = PAST + 1;
    for head in 0..BATCH * KV_HEADS {
        let base = head * CAPACITY * DIM;
        for row in total..CAPACITY {
            let start = base + row * DIM;
            assert!(
                direct.1[start..start + DIM].iter().all(|&x| x == 0.0),
                "present_key tail row {row} of head {head} must be zero"
            );
            assert!(
                direct.2[start..start + DIM].iter().all(|&x| x == 0.0),
                "present_value tail row {row} of head {head} must be zero"
            );
        }
        // Row `PAST` is the appended current step; rows below it are past.
        let appended = base + PAST * DIM;
        assert!(
            direct.1[appended..appended + DIM].iter().any(|&x| x != 0.0),
            "the appended row must carry the current step's key"
        );
    }
}

/// The gate is structural: an f16 present output, a wrong-sized output, a
/// missing output slot and a present buffer that aliases an input all have
/// to decline to the owned-scratch path.
#[test]
fn direct_present_declines_on_dtype_size_arity_and_aliasing() {
    let _serialised = present_test_guard();
    const KV_HEADS: usize = 2;
    const DIM: usize = 4;
    const SEQ: usize = 3;
    let kernel = GroupQueryAttentionKernel {
        num_heads: 4,
        kv_num_heads: KV_HEADS,
        scale: None,
        do_rotary: false,
        rotary_interleaved: false,
        local_window_size: -1,
        softcap: 0.0,
    };
    let shape = [1usize, KV_HEADS, SEQ, DIM];
    let present_len = KV_HEADS * SEQ * DIM;

    let scalar = Owned::zeros_f32(&[1, 1, 4]);
    let mut good_out = Owned::zeros_f32(&[1, 1, 16]);
    let mut good_k = Owned::zeros_f32(&shape);
    let mut good_v = Owned::zeros_f32(&shape);
    let past_k = Owned::zeros_f32(&shape);
    let past_v = Owned::zeros_f32(&shape);

    let inputs = [
        scalar.view(),
        scalar.view(),
        scalar.view(),
        past_k.view(),
        past_v.view(),
        scalar.view(),
        scalar.view(),
    ];
    {
        let outputs = [good_out.view_mut(), good_k.view_mut(), good_v.view_mut()];
        assert!(
            kernel.detect_direct_present(&inputs, &outputs, present_len),
            "distinct contiguous f32 present outputs must be accepted"
        );
        assert!(
            !kernel.detect_direct_present(&inputs, &outputs, present_len + 1),
            "a present_len mismatch must decline"
        );
        assert!(
            !kernel.detect_direct_present(&inputs, &outputs[..2], present_len),
            "a missing present_value slot must decline"
        );
    }

    let mut f16_k = Owned::zeros(DataType::Float16, &shape);
    {
        let outputs = [good_out.view_mut(), f16_k.view_mut(), good_v.view_mut()];
        assert!(
            !kernel.detect_direct_present(&inputs, &outputs, present_len),
            "an f16 present output needs the narrowing copy path"
        );
    }

    // A present output that aliases the past input it reads from must
    // decline here; exact aliasing is the in-place path's job.
    let cpu = nxrt_ir::DeviceId::cpu();
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let aliased = TensorMut::new(
        DevicePtrMut(past_k.bytes.as_ptr() as *mut std::ffi::c_void),
        DataType::Float32,
        &shape,
        &strides,
        cpu,
    );
    let outputs = [good_out.view_mut(), aliased, good_v.view_mut()];
    assert!(
        !kernel.detect_direct_present(&inputs, &outputs, present_len),
        "a present output aliasing the past input must decline"
    );
}
