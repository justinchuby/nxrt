use super::*;

/// Over `PAR_MIN_LEN` so the parallel branch is eligible, and not a
/// multiple of the chunk size or the lane count.
const N: usize = PAR_MIN_LEN + 4099;

fn assert_parallelises(name: &str, run: impl Fn(&[f32], &mut [f32])) {
    if rayon::current_num_threads() < 2 {
        eprintln!(
            "skipped {name}: global pool is single-threaded, so run_chunked \
                 would take its serial branch and this test could not fail"
        );
        return;
    }
    assert!(
        rayon::current_thread_index().is_none(),
        "this test must run outside the pool: run_chunked deliberately \
             stays serial when it is already inside a parallel region"
    );

    let x = vec![0.5f32; N];
    let mut y = vec![0.0f32; N];

    let before = parallel_dispatches();
    run(&x, &mut y);
    let after = parallel_dispatches();

    assert!(
        after > before,
        "{name}: a {N}-element call did not reach run_chunked's parallel \
             branch, so it runs single-threaded no matter how large the pool \
             is. A kernel that calls its backend directly and returns will \
             fail here."
    );
}

#[test]
fn erf_and_exact_gelu_go_through_run_chunked() {
    assert_parallelises("erf", erf_f32_slice);
    assert_parallelises("erf_gelu", erf_gelu_f32_slice);
}

#[test]
fn pure_rust_kernels_go_through_run_chunked() {
    assert_parallelises("tanh", tanh_f32_slice);
    assert_parallelises("sigmoid", sigmoid_f32_slice);
    assert_parallelises("sqrt", sqrt_f32_slice);
    assert_parallelises("tanh_gelu", tanh_gelu_f32_slice);
    assert_parallelises("exp", exp_f32_slice);
}
