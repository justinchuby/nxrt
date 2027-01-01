use super::*;

/// Known deviation: `tanh`'s numerator is `x * poly(x^2)`, and for
/// subnormal `x` that product underflows, so the result is a signed zero
/// rather than `x`. The absolute error is bounded by `f32::MIN_POSITIVE`
/// (1.2e-38) and the sign is preserved. `sigmoid` is unaffected.
#[test]
fn subnormal_inputs_underflow_to_signed_zero() {
    let d = f32::from_bits(1);
    let x: Vec<f32> = std::iter::repeat_n(d, PAD)
        .chain([d, -d, f32::MIN_POSITIVE, -f32::MIN_POSITIVE])
        .collect();
    let mut o = vec![0.0f32; x.len()];

    tanh_f32_slice(&x, &mut o);
    for (i, (&got, &inp)) in o.iter().zip(&x).enumerate() {
        assert!(
            (f64::from(got) - f64::from(inp)).abs() <= f64::from(f32::MIN_POSITIVE),
            "lane {i}: tanh({inp:e}) = {got:e} exceeds the documented subnormal bound"
        );
        assert_eq!(
            got.is_sign_negative(),
            inp.is_sign_negative(),
            "lane {i}: tanh({inp:e}) lost the sign"
        );
    }

    sigmoid_f32_slice(&x, &mut o);
    assert!(o.iter().all(|&v| v == 0.5), "sigmoid near zero must be 0.5");
}

/// The scalar reference and the vector path must agree to
/// within the sum of their documented bounds, so a caller cannot observe a
/// discontinuity purely from tensor size.
#[test]
fn scalar_and_vector_paths_agree() {
    if !vector_path_available() {
        return;
    }
    let x: Vec<f32> = (0..SIMD_MIN_LEN * 4)
        .map(|i| (i as f32 - 60.0) * 0.21)
        .collect();
    let mut vector = vec![0.0f32; x.len()];
    tanh_f32_slice(&x, &mut vector);
    for (i, (&xi, &v)) in x.iter().zip(&vector).enumerate() {
        let scalar = tanh_scalar(xi);
        let e = scaled_err(v, scalar, xi);
        assert!(
            e <= TANH_BOUND,
            "lane {i}: vector {v} vs scalar {scalar}, err {e:e}"
        );
    }
    sigmoid_f32_slice(&x, &mut vector);
    for (i, (&xi, &v)) in x.iter().zip(&vector).enumerate() {
        let scalar = sigmoid_scalar(xi);
        let e = scaled_err(v, scalar, xi);
        assert!(
            e <= SIGMOID_BOUND,
            "lane {i}: vector {v} vs scalar {scalar}, err {e:e}"
        );
    }
}

/// `write_mapped` must produce the same bytes whether it took the
/// direct-write arm or the owned-scratch arm. The interesting case is an
/// in-place node (`y = map(y)`), where the widened input borrows the
/// output's own storage: writing through would corrupt the tail of the
/// input mid-kernel, so `output_direct_write_eligible` has to reject it and
/// send us to the scratch buffer.
#[test]
fn write_mapped_agrees_between_direct_and_aliased_outputs() {
    let n = 257; // not a multiple of 8, so the masked tail runs too
    let src: Vec<f32> = (0..n).map(|i| (i as f32 - 128.0) * 0.11).collect();

    let map = |x: &[f32], y: &mut [f32]| {
        for (&x, y) in x.iter().zip(y) {
            *y = x * 1.5 + 0.25;
        }
    };
    let mut expected = vec![0.0f32; n];
    map(&src, &mut expected);

    // Disjoint output: takes the direct-write arm.
    let mut disjoint = Owned::f32(&[n], &vec![0.0f32; n]);
    write_mapped!("test map", &mut disjoint.view_mut(), &src, map).unwrap();
    assert_eq!(disjoint.to_f32(), expected);

    // Aliased output: the input slice *is* the output storage.
    let mut aliased = src.clone();
    {
        let pointer = aliased.as_mut_ptr();
        // SAFETY: `pointer` addresses all `n` initialized elements. The
        // macro finishes reading this slice before publishing the result.
        let borrowed = unsafe { std::slice::from_raw_parts(pointer, n) };
        let shape = [n];
        let strides = [1];
        let mut view = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(pointer.cast()),
            nxrt_ir::DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        write_mapped!("test map", &mut view, borrowed, map).unwrap();
    }
    assert_eq!(aliased, expected);

    // A non-f32 output can never take the direct arm; it must still narrow
    // correctly.
    let mut narrowed = Owned::f16(&[n], &vec![0.0f32; n]);
    write_mapped!("test map", &mut narrowed.view_mut(), &src, map).unwrap();
    let got = narrowed.to_u16_bits();
    for (g, e) in got.iter().zip(&expected) {
        assert_eq!(*g, half::f16::from_f32(*e).to_bits());
    }
}

// Force the scalar control explicitly. Even after narrowing to f16, a
// one-element tail must use the same approximation as the full slice.
#[test]
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
fn a_short_tail_does_not_fall_off_the_vector_path() {
    #[cfg(target_arch = "x86_64")]
    if !vector_path_available() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return;
    }
    let n = NARROW_CHUNK + 1;
    let input: Vec<_> = (0..65536).map(|i| -9.0 + i as f32 / 4096.0).collect();
    let mut witnesses = 0;
    for (name, kernel, scalar) in [
        (
            "Tanh",
            tanh_f32_slice as fn(&[f32], &mut [f32]),
            tanh_scalar as fn(f32) -> f32,
        ),
        ("Erf", erf_f32_slice, erf_scalar),
        ("Sigmoid", sigmoid_f32_slice, sigmoid_scalar),
    ] {
        let mut expected = vec![0.0; input.len()];
        kernel(&input, &mut expected);
        let narrow = |v| half::f16::from_f32(v).to_bits();
        let Some((x, want)) = input
            .iter()
            .copied()
            .zip(expected)
            .find(|&(x, y)| narrow(scalar(x)) != narrow(y))
        else {
            continue;
        };
        witnesses += 1;
        let mut src = vec![0.25f32; n];
        src[n - 1] = x;
        let mut got = Owned::f16(&[n], &vec![0.0f32; n]);
        write_mapped!(name, &mut got.view_mut(), &src, kernel).unwrap();
        assert_eq!(got.to_u16_bits()[n - 1], narrow(want), "{name}({x})");
    }
    assert!(witnesses > 0, "missing f16 rounding witness");
}

#[test]
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
fn fused_narrow_is_bit_identical_across_chunk_boundaries() {
    // Include short tails and a single-element remainder in a full chunk.
    for tail in [137usize, 31, 16, 8, 7, 1, 8191] {
        let n = NARROW_CHUNK * 2 + tail;
        // Straddle the interesting parts of each kernel's domain: the tanh
        // saturation knees, erf's split boundary, and sigmoid's tail, where
        // the scalar and vector approximations part company.
        let src: Vec<f32> = (0..n).map(|i| (i as f32 - 8000.0) * 0.0037).collect();

        for (name, kernel) in [
            ("Tanh", tanh_f32_slice as fn(&[f32], &mut [f32])),
            ("Erf", erf_f32_slice as fn(&[f32], &mut [f32])),
            ("Sigmoid", sigmoid_f32_slice as fn(&[f32], &mut [f32])),
        ] {
            let mut expected = vec![0.0f32; n];
            kernel(&src, &mut expected);

            let mut f16_out = Owned::f16(&[n], &vec![0.0f32; n]);
            write_mapped!(name, &mut f16_out.view_mut(), &src, kernel).unwrap();
            for (i, (g, e)) in f16_out.to_u16_bits().iter().zip(&expected).enumerate() {
                assert_eq!(
                    *g,
                    half::f16::from_f32(*e).to_bits(),
                    "{name} f16 differs at {i} of {n} (tail {tail}, x={})",
                    src[i]
                );
            }

            let mut bf16_out = Owned::bf16(&[n], &vec![0.0f32; n]);
            write_mapped!(name, &mut bf16_out.view_mut(), &src, kernel).unwrap();
            for (i, (g, e)) in bf16_out.to_u16_bits().iter().zip(&expected).enumerate() {
                assert_eq!(
                    *g,
                    half::bf16::from_f32(*e).to_bits(),
                    "{name} bf16 differs at {i} of {n} (tail {tail}, x={})",
                    src[i]
                );
            }
        }
    }
}

#[test]
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
fn fused_narrow_writes_uninitialized_f16_output_across_multiple_chunks() {
    use nxrt_ep_api::{DevicePtrMut, TensorMut};
    use nxrt_ir::{DataType, DeviceId};
    use std::mem::MaybeUninit;

    let n = NARROW_CHUNK + 37;
    let src: Vec<f32> = (0..n).map(|i| (i as f32 - 4000.0) * 0.0025).collect();
    // Use an exact arithmetic closure so the uninitialized-output check is
    // deterministic even under Miri's transcendental rounding perturbation.
    let affine = |inp: &[f32], out: &mut [f32]| {
        for (d, &s) in out.iter_mut().zip(inp) {
            *d = s * 0.5 + 1.0;
        }
    };
    let mut expected = vec![0.0f32; n];
    affine(&src, &mut expected);

    let shape = [n];
    let mut raw = vec![MaybeUninit::<u16>::uninit(); n];
    let mut out = TensorMut::new(
        DevicePtrMut(raw.as_mut_ptr().cast()),
        DataType::Float16,
        &shape,
        &[1],
        DeviceId::cpu(),
    );
    write_mapped!("Affine", &mut out, &src, affine).unwrap();
    for (i, (slot, &want)) in raw.iter().zip(&expected).enumerate() {
        let got = unsafe { slot.assume_init() };
        assert_eq!(got, half::f16::from_f32(want).to_bits(), "mismatch at {i}");
    }
}

/// `chunk_end` is what keeps the kernel off the scalar path for a short
/// trailing remainder. Pin the two properties the bit-identity argument
/// rests on for every tensor size around a chunk boundary: no chunk is
/// both short and not the whole tensor, and no boundary falls off an
/// 8-wide lane.
#[test]
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
fn chunk_end_never_emits_a_short_trailing_chunk() {
    let sizes = (1..80usize)
        .chain([NARROW_CHUNK - 1, NARROW_CHUNK, NARROW_CHUNK + 1])
        .chain((0..80).map(|i| NARROW_CHUNK + i))
        .chain((0..80).map(|i| NARROW_CHUNK * 3 + i));
    for n in sizes {
        let mut start = 0;
        let mut chunks = 0;
        while start < n {
            let end = chunk_end(start, n);
            assert!(end > start, "n={n} made no progress at {start}");
            let len = end - start;
            assert!(
                len >= SIMD_MIN_LEN || (start == 0 && end == n),
                "n={n} chunk [{start},{end}) is short but not the whole tensor"
            );
            assert!(
                end == n || end.is_multiple_of(8),
                "n={n} boundary {end} is not lane-aligned"
            );
            assert!(
                len <= NARROW_CHUNK + SIMD_MIN_LEN,
                "n={n} chunk [{start},{end}) overruns the scratch"
            );
            start = end;
            chunks += 1;
            assert!(chunks < 16, "n={n} did not terminate");
        }
    }
}

/// A closure that reads across lanes must never reach the chunked arm.
/// `BiasGelu`/`FastGelu` declare their bias through `also_read`, and that
/// declaration is the only thing keeping them on the whole-tensor path —
/// so this asserts the row-broadcast result still matches a single-shot
/// reference when the output is f16 and the tensor spans several chunks
/// with a row width that never divides one.
#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn a_row_broadcast_closure_stays_off_the_chunked_arm() {
    let width = 61;
    let n = width * 300;
    assert!(n > NARROW_CHUNK && !NARROW_CHUNK.is_multiple_of(width));
    let src: Vec<f32> = (0..n).map(|i| (i as f32 - 9000.0) * 0.0021).collect();
    let bias: Vec<f32> = (0..width).map(|i| (i as f32 - 30.0) * 0.05).collect();

    let mut expected = vec![0.0f32; n];
    erf_gelu_bias_f32_slice(&src, &bias, width, &mut expected);

    let mut out = Owned::f16(&[n], &vec![0.0f32; n]);
    write_mapped_reading!(
        "BiasGelu",
        &mut out.view_mut(),
        &src,
        &[crate::dtype::slice_byte_range(&bias)],
        |x, y| erf_gelu_bias_f32_slice(x, &bias, width, y),
    )
    .unwrap();
    for (i, (g, e)) in out.to_u16_bits().iter().zip(&expected).enumerate() {
        assert_eq!(
            *g,
            half::f16::from_f32(*e).to_bits(),
            "row-broadcast output differs at {i}"
        );
    }
}

/// Fusing FastGelu's bias into the vector kernel must be bit-identical to
/// materialising `x + bias` and mapping over it — that equivalence is the
/// whole justification for the fused path.
#[test]
fn bias_fusion_is_bit_identical_to_folding_first() {
    for width in [1usize, 7, 8, 31, 32, 33, 64, 129] {
        let rows = 5;
        let n = rows * width;
        let x: Vec<f32> = (0..n).map(|i| (i as f32).sin() * 7.0).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32).cos() * 3.0).collect();

        let mut folded_in = vec![0.0f32; n];
        for (row_in, row_out) in x.chunks(width).zip(folded_in.chunks_mut(width)) {
            for ((o, &v), &b) in row_out.iter_mut().zip(row_in).zip(&bias) {
                *o = v + b;
            }
        }
        let mut want = vec![0.0f32; n];
        tanh_gelu_f32_slice(&folded_in, &mut want);

        let mut got = vec![0.0f32; n];
        tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "width={width} i={i}: fused {g} != folded {w}"
            );
        }
    }
}

/// Special values must survive the fused bias add: `+inf + finite` stays
/// `+inf`, `-inf` maps to `0`, and a NaN bias poisons the row.
#[test]
fn bias_fusion_handles_special_values() {
    let width = 40;
    let mut x = vec![1.0f32; width * 2];
    x[0] = f32::INFINITY;
    x[1] = f32::NEG_INFINITY;
    x[2] = f32::NAN;
    let mut bias = vec![0.5f32; width];
    bias[3] = f32::NAN;
    bias[4] = f32::INFINITY;

    let mut got = vec![0.0f32; x.len()];
    tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

    assert_eq!(got[0], f32::INFINITY);
    assert_eq!(got[1], 0.0);
    assert!(got[2].is_nan());
    assert!(got[3].is_nan());
    assert_eq!(got[4], f32::INFINITY);
}

/// A bias that aliases the output must force the scratch arm. Writing the
/// first row through would otherwise corrupt the bias that every later row
/// still needs, so this is a data-corruption regression test.
#[test]
fn write_mapped_reading_rejects_an_aliasing_extra_read() {
    let width = 40;
    let n = width * 4;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 8.0).collect();
    let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.05 - 1.0).collect();

    let want: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &value)| value + bias[i % width])
        .collect();

    // Place the bias inside the output buffer itself.
    let mut seeded = vec![0.0f32; n];
    seeded[..width].copy_from_slice(&bias);
    let mut out = seeded;
    {
        let pointer = out.as_mut_ptr();
        // SAFETY: `pointer` addresses all `n` initialized elements, and
        // `width <= n`. The macro finishes reading the bias before publish.
        let aliased = unsafe { std::slice::from_raw_parts(pointer, width) };
        let shape = [n];
        let strides = [1];
        let mut view = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(pointer.cast()),
            nxrt_ir::DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        write_mapped_reading!(
            "FastGelu",
            &mut view,
            &x,
            &[crate::dtype::slice_byte_range(aliased)],
            |x, y| {
                for (i, (&value, output)) in x.iter().zip(y).enumerate() {
                    *output = value + aliased[i % width];
                }
            },
        )
        .unwrap();
    }
    assert_eq!(out, want);
}

#[test]
fn write_mapped_macros_accept_uninitialized_output_buffers() {
    use std::mem::MaybeUninit;

    let width = 7usize;
    let n = width * 6;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 - 20.0) * 0.1).collect();
    let bias: Vec<f32> = (0..width).map(|i| (i as f32 - 3.0) * 0.25).collect();
    let shape = [n];
    let strides = [1i64];

    // 1. `write_mapped!` into uninitialized Float32 output.
    let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
    let mut view = TensorMut::new(
        nxrt_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
        nxrt_ir::DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    write_mapped!("Neg", &mut view, &x, neg_f32_slice).unwrap();
    let got: Vec<f32> = uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    let want: Vec<f32> = x.iter().map(|&v| -v).collect();
    assert_eq!(got, want);

    // 2. `write_mapped_reading!` with non-empty `also_read` into uninitialized output.
    let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
    let mut view = TensorMut::new(
        nxrt_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
        nxrt_ir::DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    write_mapped_reading!(
        "BiasAdd",
        &mut view,
        &x,
        &[crate::dtype::slice_byte_range(&bias)],
        |src, dst| {
            for (i, (&v, o)) in src.iter().zip(dst).enumerate() {
                *o = v + bias[i % width];
            }
        },
    )
    .unwrap();
    let got: Vec<f32> = uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    let want: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v + bias[i % width])
        .collect();
    assert_eq!(got, want);

    // 3. `write_mapped_rows!` into uninitialized Float32 output.
    let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
    let mut view = TensorMut::new(
        nxrt_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
        nxrt_ir::DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    write_mapped_rows!(
        "FastGelu",
        &mut view,
        &x,
        width,
        &[crate::dtype::slice_byte_range(&bias)],
        |src, dst| tanh_gelu_bias_f32_slice(src, &bias, width, dst),
    )
    .unwrap();
    let got: Vec<f32> = uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    let mut want = vec![0.0f32; n];
    tanh_gelu_bias_f32_slice(&x, &bias, width, &mut want);
    assert_eq!(got, want);
}
