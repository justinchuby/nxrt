use super::*;

#[test]
fn projection_resolves_runtime_axes_before_output_allocation() {
    let mut kernel = test_kernel(16, 7, 16);
    kernel.post_store_bias = true;
    assert!(kernel.supports_metadata_output_shapes());
    let resolve = |dims: &[usize]| {
        kernel.resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, dims, true)])
    };
    for rows in [0, 3, 11] {
        assert_eq!(
            resolve(&[2, rows, 16]).unwrap(),
            Some(vec![vec![2, rows, 7]])
        );
    }
    assert!(resolve(&[2, 3, 15]).is_err());
    assert!(resolve(&[]).is_err());
    assert!(kernel.resolve_output_shapes(&[]).is_err());
}

#[test]
fn shared_nbits_pack_registry_shares_packs_across_ep_instances_and_releases_on_drop() {
    let _probe = lock_dispatch_probe();
    use nxrt_ep_api::{ExecutionProvider, ImmutableConstantOwner, KernelConstantInput};
    use nxrt_ir::{Attribute, DataType, NodeId};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};

    let governor = MemoryLedger::new(LeaseLedger::new(0, 16 * 1024 * 1024, 0));
    let derived =
        DerivedWeightMemory::governed(&governor, HolderId::new(19)).expect("derived memory");
    let primary_resources = crate::CpuMemoryResources::new(
        derived,
        crate::CpuWeightCacheLimits {
            dense_bytes: 4 * 1024 * 1024,
            expert_bytes: 0,
        },
    )
    .expect("primary resources");
    let worker_resources = primary_resources.clone_derived_weight_caches();

    let ep_a =
        crate::CpuExecutionProvider::with_resources(primary_resources).expect("primary CPU EP");
    let ep_b =
        crate::CpuExecutionProvider::with_resources(worker_resources).expect("worker CPU EP");

    let (k, n, block_size) = (128usize, 32usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let a_vals: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();
    let (packed, scales_f32, zps, _) = quantize(&weights, n, k, block_size, true);
    // Use Float16 scales so even AVX2-without-VNNI hosts build a governed
    // derived pack rather than borrowing raw f32 wire scales directly.
    let scales_f16: Vec<u16> = scales_f32
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let scales_bytes: Vec<u8> = scales_f16
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    let backing_owner = Arc::new(());
    let owner = ImmutableConstantOwner::from_arc(&backing_owner);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales_t = Owned::f16(&[n, blocks], &scales_f32);
    let zp_t = Owned::u8(&[n, blocks.div_ceil(2)], zps.as_ref().unwrap());
    let a_t = Owned::f32(&[1, k], &a_vals);

    let mut node = crate::kernels::test_call(NodeId(0), "MatMulNBits", 3);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(n as i64));
    node.attributes.insert("bits".into(), Attribute::Int(4));
    node.attributes
        .insert("block_size".into(), Attribute::Int(block_size as i64));
    node.attributes
        .insert("accuracy_level".into(), Attribute::Int(4));
    let in_shapes = [
        vec![1, k],
        vec![n, blocks, block_size / 2],
        vec![n, blocks],
        vec![n, blocks.div_ceil(2)],
    ];
    let mut kernel_a = ep_a
        .get_kernel(&node, &in_shapes, 1)
        .expect("create kernel A");
    let mut kernel_b = ep_b
        .get_kernel(&node, &in_shapes, 1)
        .expect("create kernel B");

    let constants = [
        None,
        Some(KernelConstantInput {
            dtype: DataType::Uint8,
            shape: &[n, blocks, block_size / 2],
            bytes: &packed,
            immutable_owner: Some(owner.clone()),
        }),
        Some(KernelConstantInput {
            dtype: DataType::Float16,
            shape: &[n, blocks],
            bytes: &scales_bytes,
            immutable_owner: Some(owner.clone()),
        }),
        Some(KernelConstantInput {
            dtype: DataType::Uint8,
            shape: &[n, blocks.div_ceil(2)],
            bytes: zps.as_ref().unwrap(),
            immutable_owner: Some(owner),
        }),
    ];
    kernel_a.set_constant_inputs(&[false, true, true, true]);
    kernel_b.set_constant_inputs(&[false, true, true, true]);
    kernel_a.prepare_constant_inputs(&constants, &ep_a).unwrap();
    kernel_b.prepare_constant_inputs(&constants, &ep_b).unwrap();

    let mut y_a = Owned::zeros_f32(&[1, n]);
    let mut y_b = Owned::zeros_f32(&[1, n]);
    let views = [a_t.view(), b.view(), scales_t.view(), zp_t.view()];
    kernel_a
        .execute_prepared(&views, &mut [y_a.view_mut()])
        .unwrap();
    let after_a = governor.used(Tier::Host);
    assert!(
        after_a > 0,
        "first worker must populate governed packed weight cache"
    );

    // Second EP instance executes the same constant weight and must reuse
    // the first worker's packed cache with zero additional derived-weight bytes.
    kernel_b
        .execute_prepared(&views, &mut [y_b.view_mut()])
        .unwrap();
    let after_b = governor.used(Tier::Host);
    assert_eq!(
        after_b, after_a,
        "sibling worker must share packed weights instead of doubling Host usage"
    );
    assert_eq!(y_a.to_f32(), y_b.to_f32());

    // Negative control (ABA guard): a kernel prepared with bare borrowed
    // slices (`immutable_owner: None`) must NOT enroll in or reuse the
    // shared registry, keeping its own per-kernel pack cache.
    let mut kernel_borrowed = ep_b
        .get_kernel(&node, &in_shapes, 1)
        .expect("create borrowed kernel");
    let borrowed_constants = [
        None,
        Some(KernelConstantInput {
            dtype: DataType::Uint8,
            shape: &[n, blocks, block_size / 2],
            bytes: &packed,
            immutable_owner: None,
        }),
        Some(KernelConstantInput {
            dtype: DataType::Float16,
            shape: &[n, blocks],
            bytes: &scales_bytes,
            immutable_owner: None,
        }),
        Some(KernelConstantInput {
            dtype: DataType::Uint8,
            shape: &[n, blocks.div_ceil(2)],
            bytes: zps.as_ref().unwrap(),
            immutable_owner: None,
        }),
    ];
    kernel_borrowed.set_constant_inputs(&[false, true, true, true]);
    kernel_borrowed
        .prepare_constant_inputs(&borrowed_constants, &ep_b)
        .unwrap();
    let mut y_borrowed = Owned::zeros_f32(&[1, n]);
    kernel_borrowed
        .execute_prepared(&views, &mut [y_borrowed.view_mut()])
        .unwrap();
    assert_eq!(
        governor.used(Tier::Host),
        after_a * 2,
        "bare borrowed constant inputs must stay isolated from the shared pack registry"
    );
    drop(kernel_borrowed);
    assert_eq!(governor.used(Tier::Host), after_a);

    // Dropping only the first kernel keeps the shared pack alive for the second.
    drop(kernel_a);
    assert_eq!(governor.used(Tier::Host), after_a);

    // Dropping the last kernel releases every governed derived-weight byte.
    drop(kernel_b);
    assert_eq!(
        governor.used(Tier::Host),
        0,
        "dropping all kernels must expire Weak registry entries and release every grant"
    );
    drop(backing_owner);
}

/// Pin how much accuracy `accuracy_level = 4` actually costs int4 decode,
/// measured against an `f64` reading of the operator rather than against
/// another kernel.
///
/// # Why this is worth a test
///
/// `accuracy_level = 4` is a *contract to be less accurate*, so no
/// output-comparison test can fail when it drifts: every existing check
/// either compares acc4 to itself or uses a tolerance wide enough to admit
/// it. That makes its real error a number nobody was tracking. Measuring it
/// found that int4 acc4 decode carries ~3e-3 relative error because it
/// quantizes activations to **int8**, while 8-bit acc4 decode quantizes to
/// **int16** (`gemv_nk_u8_i16`) and lands near 1e-5 -- a ~2 order-of-magnitude
/// asymmetry between two routes selected by the same attribute.
///
/// The bounds are two-sided on purpose. The upper bound catches a silent
/// precision regression. The **lower** bound is what stops this test from
/// rotting into a tautology: if int4 acc4 ever becomes as accurate as the
/// 8-bit route, this test fails and forces the asymmetry above to be
/// re-documented rather than quietly closed. (A packed-nibble int16 kernel
/// does now serve this fixture on AVX2-without-VNNI x86, and the band below
/// is unchanged by it. The asymmetry is an `accuracy_level = 4`
/// property, not a property of any one kernel: int8 activation quantization
/// is what costs the accuracy, and every route here makes it.)
///
/// # Scope
///
/// `supports_int4_direct` requires `!has_zero_points` on x86_64 and this
/// fixture quantizes asymmetrically, so no x86 host takes the int4-direct
/// route and the result is identical across the whole Scalar/AVX2/VNNI
/// ladder. Which route *does* serve it depends on the host: an AVX2 host
/// without VNNI takes the packed-nibble kernel (`int4_nibble`), and every
/// other x86 host the int8-activation route (`prepack_int8_weight` ->
/// `int8_matmul`). Both quantize the activation to int8 per block, which is
/// where the band comes from, so the number below is a property of
/// `accuracy_level = 4` rather than of either kernel. Non-Apple aarch64
/// routes CompInt8 to `kai_sdot_matmul_m1`. Its measured error on
/// Windows ARM64 was `2.839095278992024e-3`, inside the same band.
///
/// This previously asserted that the kai_sdot route was *not* taken, which
/// was a guaranteed failure on `Rust (Windows ARM64)` -- that job runs
/// these tests on exactly the default that selects it. The intent was right
/// (do not pin a number nobody measured); the resolution is to measure it.
#[test]
fn accuracy4_int4_decode_error_envelope_is_pinned_against_f64() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (1024usize, 128usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 40503usize) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let (packed, scales, zero_points, _) = quantize(&weights, n, k, block_size, true);
    let blocks = k.div_ceil(block_size);
    let reference = int4_f64_reference(
        &activations,
        &packed,
        &scales,
        zero_points.as_deref(),
        n,
        k,
        block_size,
    );
    let magnitude = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(magnitude > 1.0, "reference is degenerate: {magnitude}");

    let mut errors = Vec::new();
    let mut reduced_took_kai_sdot = false;
    for accuracy_level in [0i64, 4] {
        let mut kernel = MatMulNBitsKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            accuracy_level,
            ..test_kernel(k, n, block_size)
        };
        kernel.set_constant_inputs(&[false, true, true, true]);
        let a = Owned::f32(&[1, k], &activations);
        let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
        let scales_t = Owned::f32(&[n, blocks], &scales);
        let zp = zero_points
            .as_ref()
            .map(|z| Owned::u8(&[n, blocks.div_ceil(2)], z))
            .expect("asymmetric quantize emits zero points");
        let mut y = Owned::zeros_f32(&[1, n]);
        let kai_before = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scales_t.view(), zp.view()],
                &mut [y.view_mut()],
            )
            .unwrap();
        if accuracy_level == 4 {
            reduced_took_kai_sdot = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) > kai_before;
        }
        let error = y
            .to_f32()
            .iter()
            .zip(&reference)
            .map(|(actual, want)| (*actual as f64 - want).abs())
            .fold(0.0, f64::max)
            / magnitude;
        errors.push(error);
    }
    let (exact, reduced) = (errors[0], errors[1]);
    assert!(
        exact < 1e-5,
        "accuracy_level 0 promises exact fp32 activations; relative error \
             {exact:e} is too large to be rounding",
    );
    assert!(
        reduced > 10.0 * exact,
        "accuracy_level 4 must be measurably less accurate than level 0, \
             otherwise this test is not measuring the trade it claims to \
             (level0={exact:e}, level4={reduced:e})",
    );
    let route = if reduced_took_kai_sdot {
        "aarch64 kai_sdot direct"
    } else {
        "int8-activation (prepack_int8_weight -> int8_matmul)"
    };
    assert!(
        (1e-4..1e-2).contains(&reduced),
        "int4 accuracy_level 4 relative error {reduced:e} left its pinned \
             band on the {route} route; it quantizes activations to int8 \
             (~3e-3). Below the band means the int8/int16 asymmetry with the \
             8-bit route closed and the docs need updating; above means a \
             precision regression",
    );
}

/// Control that could falsify the #971 footprint predictor: for a matrix of
/// bits=4 decode configurations, run a real constant-weight kernel and assert
/// [`nbits_decode_f32_retention_candidate`] agrees with whether the kernel
/// actually materialized the resident f32 `weight_nk`. If the dispatch in
/// `execute` changes which path a config takes and the predictor is not
/// updated to match, this test fails — the engine's accounting cannot silently
/// drift from the kernel (#947).
#[test]
fn predictor_matches_actual_resident_cache() {
    let _probe = lock_dispatch_probe();
    let _guard = CACHE_FLAG_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (k, n, block_size) = (128usize, 16usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let a: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();

    for &accuracy_level in &[0i64, 4] {
        for &asymmetric in &[false, true] {
            for &has_g_idx in &[false, true] {
                let (b, scales_t, a_t, zp_t) =
                    cache_probe_inputs(&weights, &a, n, k, block_size, asymmetric);
                let mut kernel = MatMulNBitsKernel {
                    backend: crate::backend::CpuBackend::from_env().unwrap(),
                    accuracy_level,
                    ..test_kernel(k, n, block_size)
                };
                kernel.set_constant_inputs(&[true; 5]);
                // Natural per-block group indices: in range and identity, but
                // present, which forces the resident `weight_nk` cache — the
                // one config family that still caches after #979.
                let g_idx_t = has_g_idx.then(|| {
                    let indices: Vec<i32> =
                        (0..k).map(|depth| (depth / block_size) as i32).collect();
                    Owned::i32(&[k], &indices)
                });
                let mut inputs = vec![a_t.view(), b.view(), scales_t.view()];
                match (&zp_t, &g_idx_t) {
                    (Some(zp), _) => inputs.push(zp.view()),
                    // g_idx sits at input 4, so a symmetric config must fill
                    // input 3 with an explicit absent placeholder.
                    (None, Some(_)) => inputs.push(TensorView::absent(DataType::Uint8)),
                    (None, None) => {}
                }
                if let Some(g_idx) = &g_idx_t {
                    inputs.push(g_idx.view());
                }
                let mut y = Owned::zeros_f32(&[1, n]);
                kernel
                    .execute_prepared(&inputs, &mut [y.view_mut()])
                    .unwrap();

                let predicted = nbits_decode_f32_retention_candidate(
                    4,
                    block_size,
                    accuracy_level,
                    n,
                    k,
                    asymmetric,
                    has_g_idx,
                );
                assert_eq!(
                    predicted,
                    cached_dense_weight(&kernel).is_some(),
                    "predictor disagreed with actual weight_nk residency \
                         (accuracy_level={accuracy_level}, asymmetric={asymmetric}, \
                         has_g_idx={has_g_idx})",
                );
            }
        }
    }
}

/// Declining the resident cache (#971 governed decision) must hold no f32
/// expansion and yet produce byte-identical decode output: the transient
/// per-call dequant runs the same math, just without retaining it.
#[test]
fn declining_resident_cache_is_byte_identical_and_holds_no_expansion() {
    let _probe = lock_dispatch_probe();
    let _guard = CACHE_FLAG_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (k, n, block_size) = (128usize, 16usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let a: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();
    // bits=4, accuracy_level=0 with a constant `g_idx` reaches the generic
    // `weight_nk` path. Symmetric int4 with no g_idx no longer caches after
    // #979 (the borrowed midpoint-8 path), so `has_g_idx` is what now forces
    // the resident cache: every earlier branch in `execute` (borrowed int4,
    // 2-bit, accuracy_level==4, 8-bit) is gated on `group_indices.is_none()`,
    // so a present g_idx falls through to the `m == 1` `weight_nk` cache.
    assert!(
        nbits_decode_f32_retention_candidate(4, block_size, 0, n, k, false, true),
        "test premise: this config must be a caching config",
    );
    // Natural per-block group indices ([0,0,..,1,1,..]): in range 0..k_blocks
    // and semantically identity, but their mere presence forces the cache.
    let g_idx: Vec<i32> = (0..k).map(|depth| (depth / block_size) as i32).collect();

    let run = |enabled: bool| {
        let (b, scales_t, a_t, _) = cache_probe_inputs(&weights, &a, n, k, block_size, false);
        let g_idx_t = Owned::i32(&[k], &g_idx);
        let mut kernel = test_kernel(k, n, block_size);
        set_test_dense_retention(&mut kernel, enabled);
        kernel.set_constant_inputs(&[true; 5]);
        let mut y = Owned::zeros_f32(&[1, n]);
        kernel
            .execute_prepared(
                &[
                    a_t.view(),
                    b.view(),
                    scales_t.view(),
                    // Symmetric: no zero_points, but g_idx sits at input 4,
                    // so input 3 must be an explicit absent placeholder.
                    TensorView::absent(DataType::Uint8),
                    g_idx_t.view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        let cached = cached_dense_weight(&kernel).is_some();
        (y.bytes, cached)
    };

    let (bytes_enabled, cached_enabled) = run(true);
    let (bytes_disabled, cached_disabled) = run(false);

    assert!(
        cached_enabled,
        "enabled arm must materialize the resident cache"
    );
    assert!(
        !cached_disabled,
        "declined arm must hold no resident f32 expansion",
    );
    assert_eq!(
        bytes_enabled, bytes_disabled,
        "declining the resident cache changed decode output",
    );
}

#[test]
fn matmul_nbits_direct_output_accepts_uninitialized_buffer() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    use std::mem::MaybeUninit;

    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (32usize, 4usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.125)
        .collect();
    let a_vals: Vec<f32> = (0..k).map(|i| (i as f32 - 15.0) * 0.0625).collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let blocks = k.div_ceil(block_size);

    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, blocks, block_size / 2];
    let b_strides = [
        (blocks * (block_size / 2)) as i64,
        (block_size / 2) as i64,
        1,
    ];
    let s_shape = [n, blocks];
    let s_strides = [blocks as i64, 1];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];

    let av = TensorView::new(
        DevicePtr(a_vals.as_ptr().cast()),
        DataType::Float32,
        &a_shape,
        &a_strides,
        DeviceId::cpu(),
    );
    let bv = TensorView::new(
        DevicePtr(packed.as_ptr().cast()),
        DataType::Uint8,
        &b_shape,
        &b_strides,
        DeviceId::cpu(),
    );
    let sv = TensorView::new(
        DevicePtr(scales.as_ptr().cast()),
        DataType::Float32,
        &s_shape,
        &s_strides,
        DeviceId::cpu(),
    );
    let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); n];
    let y_mut = TensorMut::new(
        DevicePtrMut(y_uninit.as_mut_ptr().cast()),
        DataType::Float32,
        &y_shape,
        &y_strides,
        DeviceId::cpu(),
    );
    let kernel = test_kernel(k, n, block_size);
    kernel
        .execute_prepared(&[av, bv, sv], &mut [y_mut])
        .unwrap();
    let got: Vec<f32> = y_uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    let expected = int4_f64_reference(&a_vals, &packed, &scales, None, n, k, block_size);
    for (&g, &w) in got.iter().zip(&expected) {
        assert!((f64::from(g) - w).abs() <= 1e-4, "got {g}, want {w}");
    }
}

#[test]
fn provider_cache_retention_keeps_nbits_expansions_independent() {
    use nxrt_ep_api::ExecutionProvider;
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128usize, 16usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let a: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
        .collect();
    let (b, scales, a, _) = cache_probe_inputs(&weights, &a, n, k, block_size, false);
    let g_idx = Owned::i32(
        &[k],
        &(0..k)
            .map(|depth| (depth / block_size) as i32)
            .collect::<Vec<_>>(),
    );
    let mut node = crate::kernels::test_call(NodeId(0), "MatMulNBits", 3);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (key, value) in [("K", k), ("N", n), ("bits", 4), ("block_size", block_size)] {
        node.attributes
            .insert(key.into(), Attribute::Int(value as i64));
    }
    for admitted_first in [true, false] {
        let make = |admitted| {
            crate::CpuExecutionProvider::with_resources(
                crate::CpuMemoryResources::default()
                    .with_cache_retention(crate::CpuCacheRetention::new(admitted)),
            )
            .unwrap()
        };
        let first = make(admitted_first);
        let second = make(!admitted_first);
        let compile = |provider: &crate::CpuExecutionProvider| {
            let mut kernel = provider
                .get_kernel(
                    &node,
                    &[
                        vec![1, k],
                        b.shape.clone(),
                        scales.shape.clone(),
                        vec![],
                        vec![k],
                    ],
                    1,
                )
                .unwrap();
            kernel.set_constant_inputs(&[false, true, true, false, true]);
            kernel
        };
        let first_kernel = compile(&first);
        let second_kernel = compile(&second);
        let mut reference = None;
        for (kernel, admitted) in [
            (&first_kernel, admitted_first),
            (&second_kernel, !admitted_first),
            (&first_kernel, admitted_first),
        ] {
            let mut y = Owned::zeros_f32(&[1, n]);
            kernel
                .execute_prepared(
                    &[
                        a.view(),
                        b.view(),
                        scales.view(),
                        TensorView::absent(DataType::Uint8),
                        g_idx.view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap();
            let concrete = kernel
                .as_ref()
                .as_any()
                .downcast_ref::<MatMulNBitsKernel>()
                .unwrap();
            assert_eq!(cached_dense_weight(concrete).is_some(), admitted);
            if let Some(expected) = &reference {
                assert_eq!(&y.bytes, expected);
            } else {
                reference = Some(y.bytes);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn acc0_decode_reaches_the_nblocked_kernel_by_default() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        return;
    }
    // Reads a process-global counter delta, so it must not be handed
    // another test's dispatch.
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128usize, 8usize, 32usize);
    let a_values: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 23 % 47) as f32 - 19.0) / 12.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true]);

    let a = Owned::f32(&[1, k], &a_values);
    let b = Owned::u8(&[n, k / block_size, block_size / 2], &packed);
    let scales_t = Owned::f32(&[n, k / block_size], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    let before = BORROWED_INT4_NBLOCK_TEST_CALLS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales_t.view()], &mut [y.view_mut()])
        .unwrap();

    assert_close(&y.to_f32(), &reference(&a_values, &dequantized, 1, k, n));
    assert!(
        BORROWED_INT4_NBLOCK_TEST_CALLS.load(Ordering::Relaxed) > before,
        "accuracy_level=0 int4 decode must reach the register-blocked kernel \
             by default; it is 1.48x the per-column path at block 32"
    );
}
