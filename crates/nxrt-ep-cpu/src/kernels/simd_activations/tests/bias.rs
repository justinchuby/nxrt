use super::*;

/// A tensor whose length is not a whole number of bias rows must still have
/// every element written, with the bias broadcast as `bias[i % width]`.
#[test]
fn bias_fusion_writes_a_trailing_partial_row() {
    let width = 48;
    for n in [1usize, width + 1, width * 2 + 7, width * 3 - 1] {
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.03 - 5.0).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.02 - 0.4).collect();

        let mut want = vec![f32::NAN; n];
        for (row_in, row_out) in x.chunks(width).zip(want.chunks_mut(width)) {
            let folded: Vec<f32> = row_in.iter().zip(&bias).map(|(v, b)| v + b).collect();
            tanh_gelu_f32_slice(&folded, row_out);
        }

        let mut got = vec![f32::NAN; n];
        tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

        for (i, g) in got.iter().enumerate() {
            assert!(!g.is_nan(), "n={n} i={i}: element never written");
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "n={n} i={i}");
        }
    }
}

#[test]
fn softplus_simd_accuracy_and_specials() {
    // Miri intentionally perturbs host libm transcendentals by several ULPs.
    let max_ulps = if cfg!(miri) { 16 } else { 4 };
    let mut x: Vec<f32> = vec![
        0.0,
        -0.0,
        1e-7,
        -1e-7,
        -16.0,
        -17.0,
        -18.0,
        -50.0,
        -87.0,
        -88.0,
        -95.0,
        -103.5,
        -105.0,
        16.0,
        18.0,
        50.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fa0_0001), // signaling NaN
    ];
    if !cfg!(miri) {
        for i in -2000..=2000 {
            x.push(i as f32 * 0.02);
        }
    } else {
        for i in -20..=20 {
            x.push(i as f32 * 0.5);
        }
    }
    // Check odd and large lengths across SIMD threshold and tail.
    for len in [1, 3, 7, 15, 31, 33, x.len()] {
        let slice = &x[..len];
        let mut got = vec![f32::NAN; len];
        softplus_f32_slice(slice, &mut got);
        for (idx, (&v, &y)) in slice.iter().zip(&got).enumerate() {
            let want = softplus_scalar(v);
            if want.is_nan() {
                assert!(
                    y.is_nan() && (cfg!(miri) || (y.to_bits() & 0x0040_0000) != 0),
                    "len={len} idx={idx} x={v:#x}: expected quiet NaN, got {y:#x}",
                    v = v.to_bits(),
                    y = y.to_bits()
                );
            } else if v.is_infinite() || (!cfg!(miri) && want == 0.0) {
                assert_eq!(
                    y.to_bits(),
                    want.to_bits(),
                    "len={len} idx={idx} x={v}: got {y} ({:#x}) != {want} ({:#x})",
                    y.to_bits(),
                    want.to_bits()
                );
            } else {
                let ulps = ulp_distance(y, want);
                assert!(
                    ulps <= max_ulps,
                    "len={len} idx={idx} x={v}: got {y} vs {want} ({ulps} ULPs)"
                );
            }
        }
    }

    // Verify `mish_f32_slice` preserves the negative subnormal tail at x = -100.
    let mish_in = vec![-100.0f32; 40];
    let mut mish_out = vec![0.0f32; 40];
    mish_f32_slice(&mish_in, &mut mish_out);
    for (idx, &y) in mish_out.iter().enumerate() {
        assert!(
            y < 0.0 && y.is_finite(),
            "mish(-100.0)[{idx}] lost negative subnormal tail: got {y}"
        );
    }
}

#[test]
fn sin_cos_simd_accuracy_multiples_and_specials() {
    let max_ulps = if cfg!(miri) { 16 } else { 2 };
    let mut x: Vec<f32> = vec![
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        -std::f32::consts::PI,
        201.187_13,
        224.748_89,
        8191.5,
        -8191.5,
        8192.0,
        -8192.0,
        8192.5,
        -8192.5,
        1e6,
        -1e6,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fa0_0001), // signaling NaN
    ];
    if !cfg!(miri) {
        // Dense sweep around multiples of pi/2 up to 8192.
        for m in (-5215..=5215).step_by(19) {
            if m == 0 {
                continue;
            }
            let base = (m as f64 * std::f64::consts::FRAC_PI_2) as f32;
            for delta in -1i32..=1 {
                let v = f32::from_bits(base.to_bits().wrapping_add_signed(delta));
                if v.is_finite() {
                    x.push(v);
                }
            }
        }
        for i in -1000..=1000 {
            x.push(i as f32 * 0.01);
        }
    } else {
        for i in -10..=10 {
            x.push(i as f32 * 0.3);
        }
    }

    for len in [1, 3, 7, 15, 31, 33, x.len()] {
        let slice = &x[..len];
        let mut got_s = vec![f32::NAN; len];
        let mut got_c = vec![f32::NAN; len];
        sin_f32_slice(slice, &mut got_s);
        cos_f32_slice(slice, &mut got_c);

        for (idx, &v) in slice.iter().enumerate() {
            let ref_s = (f64::from(v).sin()) as f32;
            let ref_c = (f64::from(v).cos()) as f32;
            let ys = got_s[idx];
            let yc = got_c[idx];
            if ref_s.is_nan() {
                assert!(ys.is_nan(), "sin len={len} idx={idx} x={v}: got {ys}");
            } else if v == 0.0 {
                assert_eq!(
                    ys.to_bits(),
                    v.to_bits(),
                    "sin({v}) must preserve sign of zero"
                );
            } else {
                let ulps = ulp_distance(ys, ref_s);
                assert!(
                    ulps <= max_ulps,
                    "sin len={len} idx={idx} x={v}: got {ys} vs {ref_s} ({ulps} ULPs)"
                );
            }
            if ref_c.is_nan() {
                assert!(yc.is_nan(), "cos len={len} idx={idx} x={v}: got {yc}");
            } else {
                let ulps = ulp_distance(yc, ref_c);
                assert!(
                    ulps <= max_ulps,
                    "cos len={len} idx={idx} x={v}: got {yc} vs {ref_c} ({ulps} ULPs)"
                );
            }
        }
    }
}
