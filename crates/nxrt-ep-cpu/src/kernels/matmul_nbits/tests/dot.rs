use super::*;

/// Before/after timing of the int4 512-bit unpack over a realistic decode
/// GEMV (K=2048, N=2048, block_size=32, m=1). "Before" is the previous
/// natural-order `unpacklo/unpackhi + inserti64x4` unpack; "after" is the
/// current deinterleaved-activation + `permutex2var` unpack (the activation
/// deinterleave is done once, amortized over all N rows). Prints median of 5
/// runs. Run with `--ignored --nocapture`.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn int4_unpack_before_after_bench() {
    use std::time::Instant;
    assert!(crate::isa::avx512_vnni(), "bench requires avx512vnni/vl/bw",);
    let k = 2048usize;
    let n = 2048usize;
    let blocks = k / 32;
    // One shared activation row (natural order) + its deinterleaved form.
    let activation: Vec<i8> = (0..k)
        .map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8)
        .collect();
    let activation_deint = deinterleave_activation_int4(&activation);
    let ascales: Vec<f32> = (0..blocks).map(|i| ((i % 11) + 1) as f32 / 50.0).collect();
    // N independent weight rows.
    let packed: Vec<u8> = (0..n * blocks * 16)
        .map(|i| ((i * 53 + 7) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..n * blocks)
        .map(|i| ((i % 17) + 1) as f32 / 100.0)
        .collect();

    let reps = 7u32;
    let median = |mut runs: Vec<u64>| -> u64 {
        runs.sort_unstable();
        runs[runs.len() / 2]
    };
    let mut old_runs = Vec::new();
    let mut new_runs = Vec::new();
    // Interleave old/new reps to share any thermal/load drift.
    for _ in 0..reps {
        let t = Instant::now();
        let mut acc = 0.0f32;
        for row in 0..n {
            let ps = &packed[row * blocks * 16..(row + 1) * blocks * 16];
            let ss = &scales[row * blocks..(row + 1) * blocks];
            // SAFETY: features asserted above; slices sized per row.
            acc += unsafe { int4_dot_row_avx512vnni_old(&activation, ps, ss, &ascales) };
        }
        std::hint::black_box(acc);
        old_runs.push(t.elapsed().as_nanos() as u64);

        let t = Instant::now();
        let mut acc = 0.0f32;
        // Amortized: deinterleave once per matmul (as production does).
        let act = deinterleave_activation_int4(&activation);
        let act_sum8 = activation_block_sums8(&act, blocks);
        for row in 0..n {
            let ps = &packed[row * blocks * 16..(row + 1) * blocks * 16];
            let ss = &scales[row * blocks..(row + 1) * blocks];
            // SAFETY: features asserted above; slices sized per row.
            acc += unsafe { int4_dot_row_avx512vnni(&act, ps, ss, &ascales, &act_sum8) };
        }
        std::hint::black_box(acc);
        new_runs.push(t.elapsed().as_nanos() as u64);
    }
    // Correctness spot-check: new (deinterleaved) == old (natural) per row.
    let ps = &packed[0..blocks * 16];
    let ss = &scales[0..blocks];
    let act_sum8 = activation_block_sums8(&activation_deint, blocks);
    // SAFETY: features asserted above.
    let old0 = unsafe { int4_dot_row_avx512vnni_old(&activation, ps, ss, &ascales) };
    let new0 = unsafe { int4_dot_row_avx512vnni(&activation_deint, ps, ss, &ascales, &act_sum8) };
    assert!(
        (old0 - new0).abs() <= 1e-4 * old0.abs().max(1.0),
        "old {old0} new {new0}"
    );

    let old_ms = median(old_runs) as f64 / 1e6;
    let new_ms = median(new_runs) as f64 / 1e6;
    eprintln!(
        "INT4 UNPACK BEFORE/AFTER (K={k} N={n} block=32, median of {reps}):\n\
             before (unpacklo/unpackhi + inserti64x4): {old_ms:>8.3} ms\n\
             after  (deinterleave-once + permutex2var): {new_ms:>8.3} ms\n\
             speedup: {:.3}x  ({:+.1}%)",
        old_ms / new_ms,
        (old_ms / new_ms - 1.0) * 100.0,
    );
}

/// The 512-bit VNNI int4 block dot must match the scalar reference to a few
/// ULP for any block count, including an odd trailing block routed through
/// the 256-bit remainder. (Only the cross-block f32 accumulation order
/// differs from scalar, exactly as the existing 256-bit kernel does; each
/// block's integer dot is exact.) Skips (no-op passes) where the feature is
/// absent so the same test binary is valid on AVX2-only hosts.
#[cfg(target_arch = "x86_64")]
#[test]
fn int4_dot_row_avx512vnni_matches_scalar() {
    if !crate::isa::avx512_vnni() {
        return;
    }
    // Cover every 4-pair unroll boundary and remainder (pairs % 4 ∈
    // {0,1,2,3}) plus an odd trailing block: block counts 10..=18 exercise
    // the multi-accumulator tail that the [1,2,3,4,5,8,9] set alone misses.
    for blocks in [1usize, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18] {
        let activation: Vec<i8> = (0..blocks * 32)
            .map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8)
            .collect();
        let packed: Vec<u8> = (0..blocks * 16)
            .map(|i| ((i * 53 + 7) % 256) as u8)
            .collect();
        let scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 13 % 17) + 1) as f32 / 100.0)
            .collect();
        let activation_scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 7 % 11) + 1) as f32 / 50.0)
            .collect();
        let scalar = int4_dot_row_scalar(&activation, &packed, &scales, &activation_scales);
        // The SIMD kernel consumes the deinterleaved activation layout; the
        // scalar oracle stays natural-order.
        let activation_deint = deinterleave_activation_int4(&activation);
        let act_sum8 = activation_block_sums8(&activation_deint, blocks);
        // SAFETY: feature support confirmed above.
        let wide = unsafe {
            int4_dot_row_avx512vnni(
                &activation_deint,
                &packed,
                &scales,
                &activation_scales,
                &act_sum8,
            )
        };
        assert!(
            (wide - scalar).abs() <= 1e-4 * scalar.abs().max(1.0),
            "blocks={blocks}: avx512 int4 dot {wide} != scalar {scalar}",
        );
    }
}

/// Multi-accumulator regression: the 4-way-unrolled AVX-512 int4 GEMV must
/// pick the SAME winning output row as the scalar reference on a near-tie
/// across N rows. The four independent f32 accumulators reorder the
/// cross-block reduction; this guards that the reorder never flips the argmax
/// (token divergence) even when two rows are within a few ULP, across every
/// unroll remainder (block counts 6..=18) and an odd trailing block.
#[cfg(target_arch = "x86_64")]
#[test]
fn int4_dot_row_avx512vnni_multiaccumulator_preserves_argmax_vs_scalar() {
    if !crate::isa::avx512_vnni() {
        return;
    }
    for blocks in [6usize, 7, 10, 11, 12, 13, 16, 17, 18] {
        // Two output rows differing only in the last block's weights, so
        // their dots land in a near-tie and any accumulation-order drift
        // would be maximally able to flip the winner.
        let n = 8usize;
        let activation: Vec<i8> = (0..blocks * 32)
            .map(|i| (((i * 29 + 3) % 255) as i32 - 127) as i8)
            .collect();
        let activation_deint = deinterleave_activation_int4(&activation);
        let act_sum8 = activation_block_sums8(&activation_deint, blocks);
        let activation_scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 5 % 13) + 1) as f32 / 40.0)
            .collect();
        let base_packed: Vec<u8> = (0..blocks * 16)
            .map(|i| ((i * 53 + 7) % 256) as u8)
            .collect();
        let base_scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 13 % 17) + 1) as f32 / 100.0)
            .collect();

        let mut scalar_out = vec![0.0f32; n];
        let mut wide_out = vec![0.0f32; n];
        for row in 0..n {
            // Perturb one nibble per row by a single quantum to create a
            // tight spread of dot products across rows.
            let mut packed = base_packed.clone();
            let idx = row % packed.len();
            packed[idx] = packed[idx].wrapping_add(1);
            scalar_out[row] =
                int4_dot_row_scalar(&activation, &packed, &base_scales, &activation_scales);
            // SAFETY: features asserted above.
            wide_out[row] = unsafe {
                int4_dot_row_avx512vnni(
                    &activation_deint,
                    &packed,
                    &base_scales,
                    &activation_scales,
                    &act_sum8,
                )
            };
        }
        assert_eq!(
            argmax(&scalar_out),
            argmax(&wide_out),
            "blocks={blocks}: multi-accumulator avx512 flipped argmax vs scalar\n\
                 scalar={scalar_out:?}\nwide={wide_out:?}",
        );
        for row in 0..n {
            assert!(
                (wide_out[row] - scalar_out[row]).abs() <= 1e-4 * scalar_out[row].abs().max(1.0),
                "blocks={blocks} row={row}: {} != {}",
                wide_out[row],
                scalar_out[row],
            );
        }
    }
}

/// The 256-bit VNNI int4 block dot (`AvxVnni` path) must match the scalar
/// reference for any block count, including an odd trailing block. On this
/// AVX-512 host the selected kernel is `Avx512Vnni`, so this path is not
/// otherwise exercised; the direct call keeps it non-vacuously validated
/// wherever `avxvnni` is present.
#[cfg(target_arch = "x86_64")]
#[test]
fn int4_dot_row_avxvnni_matches_scalar() {
    if !crate::isa::avx_vnni() {
        return;
    }
    for blocks in [1usize, 2, 3, 4, 5, 8, 9] {
        let activation: Vec<i8> = (0..blocks * 32)
            .map(|i| (((i * 41 + 5) % 255) as i32 - 127) as i8)
            .collect();
        let packed: Vec<u8> = (0..blocks * 16)
            .map(|i| ((i * 47 + 3) % 256) as u8)
            .collect();
        let scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 13 % 17) + 1) as f32 / 100.0)
            .collect();
        let activation_scales: Vec<f32> = (0..blocks)
            .map(|i| ((i * 7 % 11) + 1) as f32 / 50.0)
            .collect();
        let scalar = int4_dot_row_scalar(&activation, &packed, &scales, &activation_scales);
        let activation_deint = deinterleave_activation_int4(&activation);
        // SAFETY: avx2 + avxvnni confirmed above.
        let wide = unsafe {
            int4_dot_row_avxvnni(&activation_deint, &packed, &scales, &activation_scales)
        };
        assert!(
            (wide - scalar).abs() <= 1e-4 * scalar.abs().max(1.0),
            "blocks={blocks}: avxvnni int4 dot {wide} != scalar {scalar}",
        );
    }
}

/// The deinterleave transform used by the SIMD int4 kernels is a pure
/// per-block permutation: recombining evens/odds reproduces natural order,
/// so it cannot change any dot result.
#[test]
fn deinterleave_activation_int4_is_a_block_permutation() {
    let activation: Vec<i8> = (0..96i32).map(|i| (i - 48) as i8).collect();
    let deint = deinterleave_activation_int4(&activation);
    assert_eq!(deint.len(), activation.len());
    for block in 0..activation.len() / 32 {
        for i in 0..16 {
            assert_eq!(deint[block * 32 + i], activation[block * 32 + 2 * i]);
            assert_eq!(
                deint[block * 32 + 16 + i],
                activation[block * 32 + 2 * i + 1]
            );
        }
    }
}

/// The 512-bit VNNI `u8 x i8` dot must equal the scalar reduction exactly
/// (pure integer) for lengths that exercise the 64-byte body, the 32-byte
/// 256-bit remainder, and the scalar tail.
#[cfg(target_arch = "x86_64")]
#[test]
fn dot_u8_i8_avx512vnni_matches_scalar() {
    if !crate::isa::avx512_vnni() {
        return;
    }
    for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 96, 129, 200] {
        let activation: Vec<u8> = (0..len).map(|i| ((i * 29 + 7) % 255) as u8).collect();
        let weight: Vec<i8> = (0..len).map(|i| ((i * 17 % 31) as i8) - 15).collect();
        let scalar = dot_u8_i8_scalar(&activation, &weight);
        // SAFETY: feature support confirmed above.
        let wide = unsafe { dot_u8_i8_avx512vnni(&activation, &weight) };
        assert_eq!(wide, scalar, "len={len}: avx512 u8xi8 dot mismatch");
    }
}

/// The AVX2 (non-VNNI) `u8 x i8` dot MUST equal the scalar reduction
/// bit-exactly. This is the correctness proof that the saturation-safe
/// widen + `madd_epi16` sequence avoids the `maddubs` i16-saturation error.
/// Adversarial inputs (0/255 activations, ±128/±127 weights) drive the
/// two-product partial sums to the values that WOULD saturate a naive
/// `maddubs`, across lengths exercising the 16-wide body and the scalar tail.
#[cfg(target_arch = "x86_64")]
#[test]
fn dot_u8_i8_avx2_matches_scalar() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    // Deterministic pseudo-random + adversarial extremes over many blocks.
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for len in [
        0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 200, 255,
        256, 257, 512, 1000,
    ] {
        // Case A: worst-case saturation drivers (all-max u8, weights that
        // maximize |a0*b0 + a1*b1| both positive and negative).
        let a_max = vec![255u8; len];
        let w_pos = vec![127i8; len];
        let w_neg = vec![-128i8; len];
        let a_zero = vec![0u8; len];
        for (act, wgt) in [
            (&a_max, &w_pos),
            (&a_max, &w_neg),
            (&a_zero, &w_neg),
            (&a_max, &a_max.iter().map(|_| -1i8).collect::<Vec<_>>()),
        ] {
            let scalar = dot_u8_i8_scalar(act, wgt);
            // SAFETY: avx2 confirmed above.
            let simd = unsafe { dot_u8_i8_avx2(act, wgt) };
            assert_eq!(simd, scalar, "len={len}: adversarial avx2 dot mismatch");
        }
        // Case B: random full-range inputs.
        let activation: Vec<u8> = (0..len).map(|_| (next() & 0xff) as u8).collect();
        let weight: Vec<i8> = (0..len).map(|_| (next() & 0xff) as u8 as i8).collect();
        let scalar = dot_u8_i8_scalar(&activation, &weight);
        // SAFETY: avx2 confirmed above.
        let simd = unsafe { dot_u8_i8_avx2(&activation, &weight) };
        assert_eq!(simd, scalar, "len={len}: random avx2 dot mismatch");
    }
}

/// End-to-end: force the `Avx2` kernel through the full int4 accuracy_level=4
/// CompInt8 decode (`int8_row` via `dot_u8_i8`) and confirm it is token-exact
/// vs the `Scalar` reference. `selected_dot_kernel()` picks `Avx512Vnni` on
/// this host, so we force `Avx2` explicitly to cover the path on VNNI hosts
/// too (it is the only way CI on this box exercises the AVX2 dot).
#[cfg(target_arch = "x86_64")]
#[test]
fn int8_row_avx2_matches_scalar() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let (k, n, block_size) = (131usize, 7usize, 32usize);
    let padded_k = k.div_ceil(block_size) * block_size;
    let k_blocks = padded_k / block_size;

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let activation: Vec<u8> = (0..padded_k).map(|_| (next() & 0xff) as u8).collect();
    let activation_scales: Vec<f32> = (0..k_blocks)
        .map(|_| (next() & 0xff) as f32 / 512.0 + 0.01)
        .collect();
    let values: Vec<i8> = (0..n * padded_k)
        .map(|_| (next() & 0xff) as u8 as i8)
        .collect();
    let scales: Vec<f32> = (0..n * k_blocks)
        .map(|_| (next() & 0xff) as f32 / 512.0 + 0.01)
        .collect();
    let block_sums: Vec<i32> = values
        .chunks_exact(block_size)
        .map(|b| b.iter().map(|&w| w as i32).sum())
        .collect();
    let weight = Int8Weight {
        values,
        scales,
        block_sums,
    };

    let mut scalar_out = vec![0.0f32; n];
    let mut avx2_out = vec![0.0f32; n];
    int8_row(
        &activation,
        &activation_scales,
        &weight,
        &mut scalar_out,
        k_blocks,
        padded_k,
        block_size,
        DotKernel::Scalar,
        false,
    );
    int8_row(
        &activation,
        &activation_scales,
        &weight,
        &mut avx2_out,
        k_blocks,
        padded_k,
        block_size,
        DotKernel::Avx2,
        false,
    );
    // dot_u8_i8 is bit-exact across kernels, so the accumulated f32 outputs
    // must be identical (not merely close) — token-exact decode.
    assert_eq!(avx2_out, scalar_out, "Avx2 int8_row diverged from Scalar");
}

/// The NEON int8 dot (widen-`vmlal` baseline) must equal the scalar
/// reference bit-for-bit, including on adversarial extremes (all-max u8,
/// ±128/±127 weights) that would saturate a naive i16 intermediate, across
/// lengths exercising the 16-wide body and the scalar tail. Runs on aarch64
/// CI.
#[cfg(target_arch = "aarch64")]
#[test]
fn dot_u8_i8_neon_matches_scalar() {
    // Deterministic pseudo-random + adversarial extremes over many blocks.
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for len in [
        0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 200, 255,
        256, 257, 512, 1000,
    ] {
        let a_max = vec![255u8; len];
        let w_pos = vec![127i8; len];
        let w_neg = vec![-128i8; len];
        let a_zero = vec![0u8; len];
        for (act, wgt) in [
            (&a_max, &w_pos),
            (&a_max, &w_neg),
            (&a_zero, &w_neg),
            (&a_max, &a_max.iter().map(|_| -1i8).collect::<Vec<_>>()),
        ] {
            let scalar = dot_u8_i8_scalar(act, wgt);
            // SAFETY: NEON is baseline on aarch64.
            let simd = unsafe { dot_u8_i8_neon(act, wgt) };
            assert_eq!(simd, scalar, "len={len}: adversarial neon dot mismatch");
        }
        // Random full-range inputs.
        let activation: Vec<u8> = (0..len).map(|_| (next() & 0xff) as u8).collect();
        let weight: Vec<i8> = (0..len).map(|_| (next() & 0xff) as u8 as i8).collect();
        let scalar = dot_u8_i8_scalar(&activation, &weight);
        // SAFETY: NEON is baseline on aarch64.
        let simd = unsafe { dot_u8_i8_neon(&activation, &weight) };
        assert_eq!(simd, scalar, "len={len}: random neon dot mismatch");
    }
}

/// Every `DotKernel` variant, forced through the public dispatcher, on any
/// host, at every length that separates the kernels' vector bodies from
/// their remainder and scalar tails.
///
/// Two independent properties, neither of which needs the exotic hardware:
///
/// 1. **No `SIGILL`.** The `#[target_feature]` kernels are reached from safe
///    code purely on the strength of a `DotKernel` value. Forcing an
///    AVX-512-VNNI request on an AVX2-only host must be answered, not
///    faulted. A test that merely called `selected_dot_kernel()` would prove
///    nothing here -- it can only ever name a kernel the host already runs.
/// 2. **Bit-exactness.** On a host that *does* implement the ISA -- the
///    AVX-512 CI lane, an ARM lane -- the same assertion stops being a clamp
///    check and becomes the only correctness oracle the VNNI kernels have.
///    So this test grows teeth exactly where it is otherwise untested.
///
/// Lengths cover 0 (empty), sub-vector, each vector width and each width
/// plus/minus one, so the AVX-512 path's 64-wide body, its 32-byte VNNI
/// remainder and its scalar tail are all entered.
#[test]
fn every_dot_kernel_is_bit_exact_on_this_host() {
    let kernels = [
        DotKernel::Scalar,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx2,
        #[cfg(target_arch = "x86_64")]
        DotKernel::AvxVnni,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx512Vnni,
        #[cfg(target_arch = "aarch64")]
        DotKernel::Neon,
        #[cfg(target_arch = "aarch64")]
        DotKernel::NeonDot,
    ];
    for len in [
        0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129,
    ] {
        // Extremes, not a mild distribution: 255 x -128 is the product that
        // saturates a 16-bit intermediate, which is how a kernel that used
        // `vpmaddubsw`-style pairwise arithmetic would be caught.
        let activation: Vec<u8> = (0..len)
            .map(|i| {
                if i % 3 == 0 {
                    255
                } else {
                    (i * 37 % 256) as u8
                }
            })
            .collect();
        let weight: Vec<i8> = (0..len)
            .map(|i| {
                if i % 3 == 0 {
                    -128
                } else {
                    ((i * 53 % 256) as i32 - 128) as i8
                }
            })
            .collect();
        let expected = dot_u8_i8_scalar(&activation, &weight);
        for kernel in kernels {
            assert_eq!(
                dot_u8_i8(&activation, &weight, kernel),
                expected,
                "{kernel:?} diverged from scalar at len {len}"
            );
        }
    }
}

/// The clamp must be a real filter, not a constant.
///
/// Falsifies both degenerate implementations: "always keep the request"
/// (which would fault on the unsupported kernels) and "always return the
/// host kernel" (which would silently discard a legitimately supported
/// request and make the ladder unreachable).
#[test]
fn dot_kernel_clamp_keeps_supported_requests_and_rewrites_only_the_rest() {
    let host = host_dot_kernel();
    assert!(
        host.is_runnable_here(),
        "the host's own selection must be runnable on the host"
    );
    assert_eq!(
        host.clamped_to_host(),
        host,
        "clamping must not rewrite a kernel the host supports"
    );
    assert_eq!(
        DotKernel::Scalar.clamped_to_host(),
        DotKernel::Scalar,
        "scalar has no ISA requirement and must survive clamping everywhere"
    );
    assert_eq!(
        host.clamped_to_host().clamped_to_host(),
        host.clamped_to_host(),
        "clamping must be idempotent"
    );
    // Whatever this host is, an unsupported request lands on something it
    // can run -- that is the entire postcondition.
    for kernel in [
        DotKernel::Scalar,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx2,
        #[cfg(target_arch = "x86_64")]
        DotKernel::AvxVnni,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx512Vnni,
        #[cfg(target_arch = "aarch64")]
        DotKernel::Neon,
        #[cfg(target_arch = "aarch64")]
        DotKernel::NeonDot,
    ] {
        assert!(
            kernel.clamped_to_host().is_runnable_here(),
            "{kernel:?} clamped to a kernel this host cannot run"
        );
    }
}

/// The one-hot tags must actually be one-hot and distinct, or the mask
/// aliases two kernels and `is_runnable_here` answers for the wrong one.
#[test]
fn dot_kernel_bits_are_distinct() {
    let kernels = [
        DotKernel::Scalar,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx2,
        #[cfg(target_arch = "x86_64")]
        DotKernel::AvxVnni,
        #[cfg(target_arch = "x86_64")]
        DotKernel::Avx512Vnni,
        #[cfg(target_arch = "aarch64")]
        DotKernel::Neon,
        #[cfg(target_arch = "aarch64")]
        DotKernel::NeonDot,
    ];
    let mut seen = 0u8;
    for kernel in kernels {
        let bit = kernel.bit();
        assert_eq!(bit.count_ones(), 1, "{kernel:?} tag is not one-hot");
        assert_eq!(seen & bit, 0, "{kernel:?} tag collides with an earlier one");
        seen |= bit;
    }
}

/// The AVX-512-VNNI gate must demand every feature its `#[target_feature]`
/// list enables. `vpdpbusd` on `zmm` needs AVX512F+VNNI; the 256-bit
/// remainder in the same function needs AVX512VL; and MLAS's own SQNBit
/// dispatch additionally requires BW, so an AVX512F-only part (Xeon Phi
/// KNL/KNM) must not reach either. Hardware-independent: it reads the gate,
/// it does not need the CPU.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_vnni_selection_requires_the_full_feature_set() {
    let has_all = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512vl");
    assert_eq!(
        selected_dot_kernel() == DotKernel::Avx512Vnni,
        has_all,
        "AVX-512-VNNI must be selected exactly when F+BW+VNNI+VL are all present"
    );
    assert_eq!(
        host_dot_kernel_mask() & DotKernel::Avx512Vnni.bit() != 0,
        has_all,
        "the runnable-kernel mask must agree with the selection gate"
    );
    // AVX-VNNI is the VEX encoding and is *independent* of the AVX-512
    // family: Ice Lake / Cooper Lake server parts have AVX512-VNNI without
    // it. The mask must track it separately, never infer it.
    assert_eq!(
        host_dot_kernel_mask() & DotKernel::AvxVnni.bit() != 0,
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avxvnni"),
        "AVX-VNNI availability must be probed, not implied by AVX-512-VNNI"
    );
}

/// aarch64 must never fall back to the scalar dot: `selected_dot_kernel`
/// picks a NEON-family kernel, and the forced `Neon` int8 dot stays
/// bit-exact vs scalar.
#[cfg(target_arch = "aarch64")]
#[test]
fn selected_dot_kernel_is_neon_on_aarch64() {
    assert!(
        matches!(selected_dot_kernel(), DotKernel::Neon | DotKernel::NeonDot),
        "aarch64 must select a NEON-family dot, never Scalar"
    );
    let activation: Vec<u8> = (0..128).map(|i| ((i * 29 + 7) % 255) as u8).collect();
    let weight: Vec<i8> = (0..128).map(|i| ((i * 17 % 31) as i8) - 15).collect();
    let scalar = dot_u8_i8(&activation, &weight, DotKernel::Scalar);
    assert_eq!(dot_u8_i8(&activation, &weight, DotKernel::Neon), scalar);
}

/// End-to-end: force the `Neon` kernel through the full int4 accuracy_level=4
/// CompInt8 decode (`int8_row` via `dot_u8_i8`) and confirm it is token-exact
/// vs the `Scalar` reference. Runs on aarch64 CI.
#[cfg(target_arch = "aarch64")]
#[test]
fn int8_row_neon_matches_scalar() {
    let (k, n, block_size) = (131usize, 7usize, 32usize);
    let padded_k = k.div_ceil(block_size) * block_size;
    let k_blocks = padded_k / block_size;

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let activation: Vec<u8> = (0..padded_k).map(|_| (next() & 0xff) as u8).collect();
    let activation_scales: Vec<f32> = (0..k_blocks)
        .map(|_| (next() & 0xff) as f32 / 512.0 + 0.01)
        .collect();
    let values: Vec<i8> = (0..n * padded_k)
        .map(|_| (next() & 0xff) as u8 as i8)
        .collect();
    let scales: Vec<f32> = (0..n * k_blocks)
        .map(|_| (next() & 0xff) as f32 / 512.0 + 0.01)
        .collect();
    let block_sums: Vec<i32> = values
        .chunks_exact(block_size)
        .map(|b| b.iter().map(|&w| w as i32).sum())
        .collect();
    let weight = Int8Weight {
        values,
        scales,
        block_sums,
    };

    let mut scalar_out = vec![0.0f32; n];
    let mut neon_out = vec![0.0f32; n];
    int8_row(
        &activation,
        &activation_scales,
        &weight,
        &mut scalar_out,
        k_blocks,
        padded_k,
        block_size,
        DotKernel::Scalar,
        false,
    );
    int8_row(
        &activation,
        &activation_scales,
        &weight,
        &mut neon_out,
        k_blocks,
        padded_k,
        block_size,
        DotKernel::Neon,
        false,
    );
    // dot_u8_i8 is bit-exact across kernels, so the accumulated f32 outputs
    // must be identical (not merely close) — token-exact decode.
    assert_eq!(neon_out, scalar_out, "Neon int8_row diverged from Scalar");
}

/// The 512-bit AVX-512BW grouped `u8 x i16` block dot must agree with an
/// independent serial reference (and the scalar/AVX2 paths) within the same
/// tight tolerance as the AVX2 path, across group and tail sizes that
/// exercise the 32-wide body, the 16-wide remainder, and the scalar tail.
#[cfg(target_arch = "x86_64")]
#[test]
fn dot_u8_i16_avx512_matches_serial_reference() {
    if !have_avx512bw() {
        return;
    }
    for &(group, len) in &[
        (32usize, 32usize),
        (32, 33),
        (32, 48),
        (32, 96),
        (32, 130),
        (16, 48),
        (64, 200),
        (128, 128),
    ] {
        let weight: Vec<u8> = (0..len).map(|i| ((i * 53 + 11) % 256) as u8).collect();
        let activation: Vec<i16> = (0..len)
            .map(|i| (((i * 1103) % 65535) as i32 - 32767) as i16)
            .collect();
        let n_groups = len.div_ceil(group);
        let group_scales: Vec<f32> = (0..n_groups).map(|g| 0.01 * (g as f32 + 1.0)).collect();
        let expected: f32 = (0..n_groups)
            .map(|g| {
                let start = g * group;
                let end = (start + group).min(len);
                let dot: i32 = (start..end)
                    .map(|i| weight[i] as i32 * activation[i] as i32)
                    .sum();
                group_scales[g] * dot as f32
            })
            .sum();
        // SAFETY: have_avx512bw confirmed support above.
        let got = unsafe { block_dot_u8_i16_avx512bw(&weight, &activation, &group_scales, group) };
        assert!(
            (got - expected).abs() <= 1e-3 * expected.abs().max(1.0),
            "group={group} len={len}: avx512bw block dot {got} != reference {expected}",
        );
    }
}

/// 512-bit analog of the massive-activation-channel argmax regression: on a
/// box with AVX-512BW the int16 GEMV routes through `block_dot_u8_i16_avx512bw`.
/// int8-activation quantization FLIPS the argmax; the 512-bit int16 path must
/// keep the fp32-reference winner.
#[cfg(target_arch = "x86_64")]
#[test]
fn gemv_nk_u8_i16_avx512_preserves_argmax_on_massive_activation_channel() {
    if !have_avx512bw() {
        return;
    }
    let (n, k, block_size) = (2usize, 128usize, 128usize);
    let mut values = vec![128u8; n * k];
    for value in values.iter_mut().take(k).skip(1) {
        *value = 132; // row0 small channels -> +4
    }
    values[k] = 129; // row1 massive channel -> +1
    let scales = vec![1.0f32; n];
    let scaled_zero_points = vec![128.0f32; n];
    let mut activation = vec![1.0f32; k];
    activation[0] = 300.0;

    let dequantized: Vec<f32> = values.iter().map(|&v| v as f32 - 128.0).collect();
    let oracle = reference(&activation, &dequantized, 1, k, n);
    let oracle_argmax = argmax(&oracle);

    // int8-activation simulation MUST flip the argmax (proves the case bites).
    let amax = activation.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let i8_scale = amax / 127.0;
    let a_int8: Vec<f32> = activation
        .iter()
        .map(|&v| (v / i8_scale).round().clamp(-127.0, 127.0) * i8_scale)
        .collect();
    let int8_out = reference(&a_int8, &dequantized, 1, k, n);
    assert_ne!(
        argmax(&int8_out),
        oracle_argmax,
        "test is vacuous: int8-activation did not flip the argmax",
    );

    // 512-bit int16 path (via block_dot_u8_i16_avx512bw) must keep the winner.
    let mut out = vec![0.0f32; n];
    gemv_nk_u8_i16(
        &activation,
        &values,
        &scales,
        &scaled_zero_points,
        &mut out,
        k,
        n,
        block_size,
    );
    assert_eq!(
        argmax(&out),
        oracle_argmax,
        "avx512bw int16 flipped the argmax (oracle={oracle:?}, got={out:?})",
    );
}

#[test]
fn matmulnbits_direct_int4_parallel_partial_k_matches_serial() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (77usize, 1025usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 23 % 53) as f32 - 26.0) / 17.0)
        .collect();
    let packed_weight = PackedInt4Weight {
        values: (0..n * blocks * block_size / 2)
            .map(|i| ((i * 29 + 7) % 256) as u8)
            .collect(),
        scales: (0..n * blocks)
            .map(|i| ((i * 13 % 17) + 1) as f32 / 100.0)
            .collect(),
    };
    let mut serial = vec![0.0; n];
    let mut parallel = vec![0.0; n];
    let dot_kernel = selected_dot_kernel();
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            int4_matmul_m1(
                &activations,
                &packed_weight,
                &mut serial,
                k,
                n,
                block_size,
                dot_kernel,
            );
        });
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            int4_matmul_m1(
                &activations,
                &packed_weight,
                &mut parallel,
                k,
                n,
                block_size,
                dot_kernel,
            );
        });
    assert_eq!(parallel, serial);
}

#[test]
fn matmulnbits_parallel_n_partition_matches_serial() {
    let (k, n, block_size) = (1025usize, 1025usize, 32usize);
    let padded_k = k.div_ceil(block_size) * block_size;
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 23 % 53) as f32 - 26.0) / 17.0)
        .collect();
    let values: Vec<i8> = (0..n * padded_k)
        .map(|i| ((i * 11 % 16) as i8) - 8)
        .collect();
    let block_sums = values
        .chunks_exact(block_size)
        .map(|block| block.iter().map(|&value| value as i32).sum())
        .collect();
    let weight = Int8Weight {
        values,
        scales: vec![0.01; n * k.div_ceil(block_size)],
        block_sums,
    };
    let mut serial = vec![0.0; n];
    let mut parallel = vec![0.0; n];
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            int8_matmul(
                &activations,
                &weight,
                &mut serial,
                1,
                k,
                n,
                block_size,
                DotKernel::Scalar,
            );
        });
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            int8_matmul(
                &activations,
                &weight,
                &mut parallel,
                1,
                k,
                n,
                block_size,
                DotKernel::Scalar,
            );
        });
    assert_eq!(parallel, serial);
}
