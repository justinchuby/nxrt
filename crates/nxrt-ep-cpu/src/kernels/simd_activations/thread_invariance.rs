use super::*;

/// Long enough to be split, and not a multiple of the chunk size or the
/// lane count. It *is* divisible by 3, so the width-3 case happens to
/// divide evenly; the adversarial coverage comes from width 4099, which
/// leaves a real partial final row, and from chunk boundaries that are not
/// multiples of 8 (262 146 and 262 336 for widths 3 and 11), which is what
/// would expose a cut made mid-row.
const N: usize = 5 * PAR_MIN_LEN + 37;

fn probe(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32 / 991.0;
            // Spans both saturation bands of every kernel here, plus the
            // near-zero region where the polynomials are least alike.
            (t.sin() * 24.0) + (i % 7) as f32 * 1e-7 - 3.0
        })
        .collect()
}

/// Runs `f` with the global pool serialised, i.e. what a one-core host
/// would compute.
fn serial<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(f)
}

fn assert_same(name: &str, run: impl Fn(&[f32], &mut [f32]) + Sync) {
    if rayon::current_num_threads() < 2 {
        eprintln!(
            "skipped {name}: global pool is single-threaded, so this test \
                 would compare serial against serial and could not fail"
        );
        return;
    }
    let x = probe(N);
    let mut want = vec![0.0f32; N];
    serial(|| run(&x, &mut want));

    let mut got = vec![0.0f32; N];
    run(&x, &mut got);

    for (i, (&w, &g)) in want.iter().zip(&got).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{name}: element {i} differs (serial {w:e}, parallel {g:e}) \
                 — splitting the slice changed the result"
        );
    }
}

#[test]
fn unary_kernels_are_thread_count_invariant() {
    assert_same("tanh", tanh_f32_slice);
    assert_same("sqrt", sqrt_f32_slice);
    assert_same("sigmoid", sigmoid_f32_slice);
    assert_same("exp", exp_f32_slice);
    assert_same("erf", erf_f32_slice);
    assert_same("erf_gelu", erf_gelu_f32_slice);
    assert_same("tanh_gelu", tanh_gelu_f32_slice);
}

#[test]
fn quick_gelu_is_thread_count_invariant() {
    for alpha in [1.702f32, 1.0, -0.5] {
        assert_same("quick_gelu", |x, y| quick_gelu_f32_slice(x, y, alpha));
    }
}

/// Widths are chosen to be coprime with the lane count and not to divide
/// the chunk size, so a mid-row cut cannot go unnoticed.
#[test]
fn bias_kernels_are_thread_count_invariant() {
    for width in [1usize, 3, 7, 11, 64, 4096, 4099] {
        let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.013 - 0.4).collect();
        assert_same("tanh_gelu_bias", |x, y| {
            tanh_gelu_bias_f32_slice(x, &bias, width, y)
        });
        assert_same("erf_gelu_bias", |x, y| {
            erf_gelu_bias_f32_slice(x, &bias, width, y)
        });
    }
}

/// The execution above can only use the core count this machine happens to
/// have. The chunk policy is pure, so sweep it directly over thread counts
/// and lengths the host cannot produce, and assert the two invariants the
/// kernels depend on.
#[test]
fn chunk_policy_holds_across_thread_counts_and_lengths() {
    for threads in [1usize, 2, 3, 4, 7, 16, 64, 256, 4096] {
        for len in [
            0,
            1,
            8,
            PAR_MIN_CHUNK - 1,
            PAR_MIN_CHUNK,
            PAR_MIN_CHUNK + 1,
            PAR_MIN_LEN - 1,
            PAR_MIN_LEN,
            PAR_MIN_LEN + 1,
            N,
            1 << 22,
            (1 << 22) + 13,
        ] {
            if let Some(chunk) = par_chunk_len(len, threads) {
                assert!(chunk < len, "chunk {chunk} !< len {len}");
                assert_eq!(chunk % 8, 0, "chunk {chunk} is not a whole vector");
                assert!(
                    chunk >= PAR_MIN_CHUNK,
                    "chunk {chunk} could drop below the vector threshold"
                );
            }
            for width in [1usize, 3, 8, 64, 4099, PAR_MIN_LEN] {
                if let Some(chunk) = par_chunk_len_rows(len, width, threads) {
                    assert!(chunk < len, "rows: chunk {chunk} !< len {len}");
                    assert_eq!(
                        chunk % width,
                        0,
                        "rows: chunk {chunk} cuts row width {width} in half"
                    );
                    assert!(
                        chunk >= PAR_MIN_CHUNK.min(len),
                        "rows: chunk {chunk} too short"
                    );
                }
            }
        }
    }
}

/// `serial_scope` is what keeps the f16/bf16 sandwich off the pool. If it
/// ever stopped suppressing the split, those paths would silently pick up
/// the measured 0.59-0.79x regression again with nothing to catch it.
#[test]
fn serial_scope_suppresses_the_split() {
    assert!(!force_serial());
    serial_scope(|| {
        assert!(force_serial(), "guard did not take effect");
        assert_eq!(
            par_chunk_len_under_guard(1 << 20, 16),
            None,
            "run_chunked would still split inside serial_scope"
        );
    });
    assert!(!force_serial(), "guard leaked past its scope");
}

/// Mirrors the two early-outs `run_chunked` applies before consulting the
/// policy, so the test above exercises the same condition the kernel does.
fn par_chunk_len_under_guard(len: usize, threads: usize) -> Option<usize> {
    if len < PAR_MIN_LEN || force_serial() {
        return None;
    }
    par_chunk_len(len, threads)
}

/// The guard must be restored even if the closure unwinds, or one panicking
/// kernel would serialise every later call on that thread for the rest of
/// the process -- silently, since results stay correct either way.
#[test]
fn serial_scope_is_restored_after_a_panic() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(|| serial_scope(|| panic!("boom")));
    std::panic::set_hook(prev);

    assert!(r.is_err(), "the panic should still propagate");
    assert!(
        !force_serial(),
        "guard leaked across an unwind: this thread is now serial forever"
    );
}

/// Nesting must restore the outer value, not reset to "parallel".
#[test]
fn serial_scope_nests() {
    serial_scope(|| {
        serial_scope(|| assert!(force_serial()));
        assert!(force_serial(), "inner scope cleared the outer guard");
    });
    assert!(!force_serial());
}

/// A zero width would divide by zero; a width whose row count overflows
/// must not panic either.
#[test]
fn chunk_policy_rejects_degenerate_widths() {
    assert_eq!(par_chunk_len_rows(N, 0, 8), None);
    assert_eq!(par_chunk_len_rows(N, usize::MAX, 8), None);
    assert_eq!(par_chunk_len(N, 0), None);
}
