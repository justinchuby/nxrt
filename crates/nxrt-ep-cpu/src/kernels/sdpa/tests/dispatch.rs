use super::*;

/// The *dispatcher* (not the vectorised body called directly) must stay
/// within tolerance of the scalar oracle for batched, grouped, causal and
/// softcapped shapes. This covers the production dispatch path.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_dispatch_matches_scalar_oracle_across_shapes() {
    // (batch, heads, kv_heads, q_seq, kv_seq, head_size, v_head_size)
    let shapes = [
        (2usize, 8usize, 8usize, 1usize, 1usize, 64usize, 64usize),
        (2, 12, 4, 1, 513, 64, 64),
        (1, 32, 8, 1, 2049, 128, 128),
        (3, 6, 3, 7, 71, 33, 17),
        (1, 4, 1, 129, 129, 80, 80),
    ];
    for (bi, &(batch, heads, kv_heads, q_seq, kv_seq, dh, dv)) in shapes.iter().enumerate() {
        let q = deterministic_values(batch * heads * q_seq * dh, 0x0005_EED0 + bi as u64, 0.9);
        let k = deterministic_values(batch * kv_heads * kv_seq * dh, 0x0005_EED1 + bi as u64, 0.9);
        let v = deterministic_values(batch * kv_heads * kv_seq * dv, 0x0005_EED2 + bi as u64, 0.9);
        let tensors = SdpaTensors {
            q: &q,
            k: &k,
            v: &v,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dh,
            v_head_size: dv,
        };
        for (label, cfg) in [
            (
                "plain",
                SdpaConfig {
                    scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
                    softcap: None,
                    causal: false,
                    past_seq: 0,
                    causal_fill: f32::NEG_INFINITY,
                },
            ),
            (
                "causal-softcap",
                SdpaConfig {
                    scale: ScaleMode::SplitSqrt(1.0 / (dh as f32).sqrt().sqrt()),
                    softcap: Some(30.0),
                    causal: true,
                    past_seq: kv_seq.saturating_sub(q_seq),
                    causal_fill: f32::MIN,
                },
            ),
        ] {
            let y_len = batch * heads * q_seq * dv;
            let mut dispatched = vec![f32::NAN; y_len];
            let mut oracle = vec![f32::NAN; y_len];
            sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut dispatched, None);
            sdpa_f32_scalar(&tensors, &cfg, &NoBias, &NoMask, &mut oracle, None);
            for (&got, &want) in dispatched.iter().zip(&oracle) {
                assert!(
                    got.is_finite(),
                    "shape {bi} {label}: dispatcher produced non-finite output"
                );
                let abs = (got - want).abs();
                // Observed worst case on AVX2 is abs=2.7e-7 / rel=1.1e-3
                // (the relative figure is dominated by the 1e-4 floor on
                // near-zero outputs), so these bounds leave ~75x abs
                // headroom while still catching a single dropped KV lane,
                // which perturbs an output by ~1e-3.
                assert!(
                    abs <= 2e-5 && abs / want.abs().max(1e-4) <= 2e-3,
                    "shape {bi} {label}: dispatcher vs scalar oracle abs={abs:e}"
                );
            }
        }
    }
}

/// A `QkCapture` request must keep taking the scalar reference on every
/// architecture: the captured logits are the oracle the parity goldens pin,
/// so they have to stay bit-identical to `sdpa_f32_scalar`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn qk_capture_stays_bit_identical_to_the_scalar_oracle() {
    let (batch, heads, kv_heads, q_seq, kv_seq, dh) =
        (2usize, 8usize, 2usize, 3usize, 67usize, 64usize);
    let q = deterministic_values(batch * heads * q_seq * dh, 0x00C0_FFE1, 0.8);
    let k = deterministic_values(batch * kv_heads * kv_seq * dh, 0x00C0_FFE2, 0.8);
    let v = deterministic_values(batch * kv_heads * kv_seq * dh, 0x00C0_FFE3, 0.8);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads: heads,
        num_kv_heads: kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dh,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: true,
        past_seq: kv_seq - q_seq,
        causal_fill: f32::NEG_INFINITY,
    };
    let y_len = batch * heads * q_seq * dh;
    let score_len = batch * heads * q_seq * kv_seq;
    for stage in [QkCaptureStage::PreSoftmax, QkCaptureStage::PostSoftmax] {
        let mut y_dispatch = vec![f32::NAN; y_len];
        let mut y_oracle = vec![f32::NAN; y_len];
        let mut scores_dispatch = vec![f32::NAN; score_len];
        let mut scores_oracle = vec![f32::NAN; score_len];
        sdpa_f32(
            &tensors,
            &cfg,
            &NoBias,
            &NoMask,
            &mut y_dispatch,
            Some(QkCapture {
                scores: &mut scores_dispatch,
                stage,
            }),
        );
        sdpa_f32_scalar(
            &tensors,
            &cfg,
            &NoBias,
            &NoMask,
            &mut y_oracle,
            Some(QkCapture {
                scores: &mut scores_oracle,
                stage,
            }),
        );
        assert_eq!(
            scores_dispatch.to_bits_vec(),
            scores_oracle.to_bits_vec(),
            "captured scores diverged from the scalar oracle"
        );
        assert_eq!(
            y_dispatch.to_bits_vec(),
            y_oracle.to_bits_vec(),
            "capture-path output diverged from the scalar oracle"
        );
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_dispatcher_reaches_simd_path() {
    use std::sync::atomic::Ordering;

    // On x86 the SIMD path is runtime-detected; a pre-AVX2 host legitimately
    // stays on the scalar reference.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !crate::backend::require_simd_x86("sdpa_dispatcher_reaches_simd_path") {
        return;
    }

    // Use q_seq > 1 so the Accelerate path fires on macOS (the NEON decode
    // bypass only applies when q_seq == 1 with small per-head work).
    let (batch, num_heads, num_kv_heads, q_seq, kv_seq, dh, dv) =
        (1usize, 4usize, 2usize, 2usize, 11usize, 17usize, 9usize);
    let q = deterministic_values(batch * num_heads * q_seq * dh, 0xA11CE, 0.5);
    let k = deterministic_values(batch * num_kv_heads * kv_seq * dh, 0xB0B, 0.5);
    let v = deterministic_values(batch * num_kv_heads * kv_seq * dv, 0xCAFE, 0.5);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    // On macOS/iOS, the Accelerate path fires instead of NEON.
    // On other aarch64 (Linux), the NEON path fires.
    #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
    let before = SDPA_ACCELERATE_TEST_HITS.load(Ordering::Relaxed);
    #[cfg(not(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios"))))]
    let before = SDPA_SIMD_TEST_HITS.load(Ordering::Relaxed);

    let mut y = vec![f32::NAN; batch * num_heads * q_seq * dv];
    sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut y, None);

    #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
    let after = SDPA_ACCELERATE_TEST_HITS.load(Ordering::Relaxed);
    #[cfg(not(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios"))))]
    let after = SDPA_SIMD_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        after > before,
        "sdpa_f32 dispatcher did not execute the accelerated path"
    );
    assert!(y.iter().all(|value| value.is_finite()));
}

/// Verify the inline NEON decode branch fires for small per-head work
/// (q_seq=1, kv_seq×head_size ≤ 8192) on macOS, bypassing Accelerate.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios"),
    not(miri)
))]
#[test]
fn sdpa_neon_decode_small_dispatch_fires() {
    use std::sync::atomic::Ordering;

    // Decode shape: q_seq=1, head_size=64, kv_seq=64 → 4096 ≤ 8192 → NEON
    let (batch, num_heads, num_kv_heads, q_seq, kv_seq, dh, dv) =
        (1usize, 14usize, 2usize, 1usize, 64usize, 64usize, 64usize);
    let q = deterministic_values(batch * num_heads * q_seq * dh, 0xDEC_0DEA, 0.5);
    let k = deterministic_values(batch * num_kv_heads * kv_seq * dh, 0xDEC_0DEB, 0.5);
    let v = deterministic_values(batch * num_kv_heads * kv_seq * dv, 0xDEC_0DEC, 0.5);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: true,
        past_seq: kv_seq - 1,
        causal_fill: f32::MIN,
    };
    let before = SDPA_NEON_DECODE_TEST_HITS.load(Ordering::Relaxed);
    let mut y = vec![f32::NAN; batch * num_heads * q_seq * dv];
    sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut y, None);
    let after = SDPA_NEON_DECODE_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        after > before,
        "sdpa_f32 did not take the inline NEON decode path for small per-head work"
    );
    assert!(y.iter().all(|v| v.is_finite()));
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
#[test]
fn accelerate_decode_matches_reference_across_layouts_and_work_gates() {
    // Either side of the inline SIMD cutoff, then enough aggregate work
    // to schedule more than one task. Asymmetric V catches stride errors.
    for len in [128, 129, 4096] {
        let (batch, heads, groups, d, dv) = (2, 6, 2, 64, 32);
        let t = SdpaTensors {
            q: &deterministic_values(batch * heads * d, 1, 0.5),
            k: &deterministic_values(batch * groups * len * d, 2, 0.5),
            v: &deterministic_values(batch * groups * len * dv, 3, 0.5),
            batch,
            num_heads: heads,
            num_kv_heads: groups,
            q_seq: 1,
            kv_seq: len,
            head_size: d,
            v_head_size: dv,
        };
        let cfg = SdpaConfig {
            scale: ScaleMode::PostDot(0.125),
            softcap: None,
            causal: true,
            past_seq: len - 1,
            causal_fill: f32::MIN,
        };
        let reference = sdpa_f64_reference(&t, &cfg, &NoBias, &NoMask);
        // Observe the real dispatch without timing assertions or global counters.
        struct Local(std::thread::ThreadId);
        impl AttnBias for Local {
            fn at(&self, _: usize, _: usize, _: usize, _: usize) -> f32 {
                assert_eq!(self.0, std::thread::current().id());
                0.0
            }
        }
        let local = Local(std::thread::current().id());
        let bias: &dyn AttnBias = if len <= 129 { &local } else { &NoBias };
        let mut y = vec![f32::NAN; batch * heads * dv];
        sdpa_f32(&t, &cfg, bias, &NoMask, &mut y, None);
        let mut packed = vec![std::mem::MaybeUninit::new(f32::NAN); y.len()];
        assert!(try_sdpa_bshd(&t, &cfg, bias, &mut packed));
        for ((got, packed), want) in y.into_iter().zip(packed).zip(reference) {
            // SAFETY: each element started initialized, including untouched lanes.
            let packed = unsafe { packed.assume_init() };
            assert!((got - want).abs() < 1e-4, "BHSD at {len}: {got} vs {want}");
            assert!(
                (packed - want).abs() < 1e-4,
                "BSHD at {len}: {packed} vs {want}"
            );
        }
    }
}

/// Numerics parity: inline NEON decode path vs Accelerate and scalar
/// reference on a Qwen-0.5B-like decode shape (14 heads, 2 KV heads, Dh=64).
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios"),
    not(miri)
))]
#[test]
fn sdpa_neon_decode_small_vs_accelerate_and_scalar_parity() {
    // Shape that hits the NEON decode path: kv_seq×head_size=64×64=4096 ≤ 8192
    let (batch, num_heads, num_kv_heads, q_seq, kv_seq, dh, dv) =
        (1usize, 14usize, 2usize, 1usize, 64usize, 64usize, 64usize);
    let q = deterministic_values(batch * num_heads * q_seq * dh, 0xA1_CE0A, 0.5);
    let k = deterministic_values(batch * num_kv_heads * kv_seq * dh, 0xA1_CE0B, 0.5);
    let v = deterministic_values(batch * num_kv_heads * kv_seq * dv, 0xA1_CE0C, 0.5);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: true,
        past_seq: kv_seq - 1,
        causal_fill: f32::MIN,
    };
    let out_len = batch * num_heads * q_seq * dv;

    // Get NEON decode path result (via sdpa_f32 dispatch)
    let mut neon_out = vec![f32::NAN; out_len];
    sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut neon_out, None);

    // Get Accelerate path result (force it by calling directly)
    let mut accel_out = vec![f32::NAN; out_len];
    sdpa_f32_accelerate(
        &tensors,
        &cfg,
        &NoBias,
        &NoMask,
        DenseOutput::Initialized(&mut accel_out),
    );

    // Get scalar reference
    let mut scalar_out = vec![f32::NAN; out_len];
    sdpa_f32_scalar(&tensors, &cfg, &NoBias, &NoMask, &mut scalar_out, None);

    // Get f64 reference
    let f64_ref = sdpa_f64_reference(&tensors, &cfg, &NoBias, &NoMask);

    // NEON path uses the same accumulation order as the scalar reference
    // (no GEMM reorder), so it should match scalar bit-for-bit or very
    // closely. Against f64, allow the same tolerance as the NEON parity
    // tests.
    let mut max_neon_scalar = 0.0f32;
    let mut max_neon_f64 = 0.0f32;
    let mut max_neon_accel = 0.0f32;
    for i in 0..out_len {
        max_neon_scalar = max_neon_scalar.max((neon_out[i] - scalar_out[i]).abs());
        max_neon_f64 = max_neon_f64.max((neon_out[i] - f64_ref[i]).abs());
        max_neon_accel = max_neon_accel.max((neon_out[i] - accel_out[i]).abs());
    }

    assert!(
        max_neon_scalar <= 1e-5,
        "NEON decode vs scalar max_abs={max_neon_scalar:e} (expected ≤ 1e-5)"
    );
    assert!(
        max_neon_f64 <= 1e-3,
        "NEON decode vs f64 max_abs={max_neon_f64:e} (expected ≤ 1e-3)"
    );
    // NEON vs Accelerate: both are float32, different accumulation order
    assert!(
        max_neon_accel <= 1e-4,
        "NEON decode vs Accelerate max_abs={max_neon_accel:e} (expected ≤ 1e-4)"
    );
}

/// Accelerate vs scalar parity at Whisper's encoder shape: 6 heads attend
/// over 1500 frames with head_size=64. This exercises the threaded GEMM
/// path at a scale far beyond LLM decode (M=1) or prefill (M~40).
/// The Accelerate path parallelizes across (batch, head) tiles via Rayon,
/// which alters accumulation order. We verify determinism across runs and
/// check tolerance against the f64 reference.
#[cfg(all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[test]
fn sdpa_accelerate_vs_scalar_parity_matrix() {
    use std::sync::atomic::Ordering;

    let (batch, num_heads, num_kv_heads, q_seq, kv_seq, dh, dv) = (
        1usize, 6usize, 6usize, 1500usize, 1500usize, 64usize, 64usize,
    );
    let q = deterministic_values(batch * num_heads * q_seq * dh, 0x1500_A1CE, 0.5);
    let k = deterministic_values(batch * num_kv_heads * kv_seq * dh, 0x1500_B0B0, 0.5);
    let v = deterministic_values(batch * num_kv_heads * kv_seq * dv, 0x1500_CAFE, 0.75);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };

    // Verify the Accelerate path is reached.
    let before = SDPA_ACCELERATE_TEST_HITS.load(Ordering::Relaxed);
    let mut accelerate_out = vec![f32::NAN; batch * num_heads * q_seq * dv];
    sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut accelerate_out, None);
    let after = SDPA_ACCELERATE_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        after > before,
        "sdpa_f32 did not reach the Accelerate path for Whisper shape"
    );

    // Determinism: run again and confirm bit-exact (no thread-ordering drift).
    let mut accelerate_out2 = vec![f32::NAN; batch * num_heads * q_seq * dv];
    sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut accelerate_out2, None);
    assert_eq!(
        accelerate_out
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        accelerate_out2
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "Accelerate SDPA is non-deterministic across runs at Whisper shape"
    );

    // Tolerance vs f64 reference — the Accelerate path uses GEMM (different
    // accumulation order from sequential scalar), so we compare against the
    // f64 oracle rather than insisting on scalar agreement.
    let f64_ref = sdpa_f64_reference(&tensors, &cfg, &NoBias, &NoMask);
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&got, &expected) in accelerate_out.iter().zip(f64_ref.iter()) {
        assert!(got.is_finite(), "Accelerate produced non-finite output");
        let abs_err = (got - expected).abs();
        max_abs = max_abs.max(abs_err);
        max_rel = max_rel.max(abs_err / expected.abs().max(1e-6));
    }
    // At 1500x1500 with 64-dim heads, accumulation differences are larger
    // than decode shapes. The bounds catch real defects (dropped tiles,
    // transposed operands, wrong softmax normalization) while accommodating
    // GEMM vs sequential accumulation order differences. The relative bound
    // is loose because near-zero output values (where softmax concentrates
    // probability elsewhere) inflate the metric.
    assert!(
        max_abs <= 2e-3,
        "Accelerate vs f64 max_abs={max_abs:e} (Whisper 1500-frame shape)"
    );
    assert!(
        max_rel <= 5e-2,
        "Accelerate vs f64 max_rel={max_rel:e} (Whisper 1500-frame shape)"
    );

    // Also verify against scalar reference with a looser tolerance (both are
    // valid float orderings, but neither is authoritative over the other).
    let mut scalar_out = vec![f32::NAN; batch * num_heads * q_seq * dv];
    sdpa_f32_scalar(&tensors, &cfg, &NoBias, &NoMask, &mut scalar_out, None);
    let mut max_scalar_abs = 0.0f32;
    for (&accel, &scalar) in accelerate_out.iter().zip(scalar_out.iter()) {
        max_scalar_abs = max_scalar_abs.max((accel - scalar).abs());
    }
    assert!(
        max_scalar_abs <= 5e-3,
        "Accelerate vs scalar max_abs={max_scalar_abs:e} (Whisper 1500-frame shape)"
    );
}
