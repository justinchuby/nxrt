use super::*;

/// Measured ULP bound of the *plain* (no rmsnorm prologue) fused gate/up
/// SwiGLU decode GEMV against the two-op reference (two standalone
/// MatMulNBits projections + reference silu_mul), swept across activations
/// (many seeds) and shapes at **M==1**.
///
/// WHY THIS EXISTS — and why it is M==1-only:
/// `fp16_gate_up_swiglu_is_bit_exact_to_two_op_path` asserts *byte* equality
/// against the two-op reference. That identity holds only for the particular
/// activations its four tuples happen to sample. The fused decode GEMV
/// carries gate/up in fp32 and the two-op reference rounds each projection to
/// fp16 before silu_mul, so the two differ by up to **2 ULP** depending on
/// the activation — *even at M==1*, the apples-to-apples decode comparison.
/// This measurement is the decision-rule input that HARD-STOPPED the plain
/// half of the batch-decode capture-safe fix: because the plain fused decode
/// GEMV is not within 1 ULP of the two-op path even at M==1, the production
/// per-row decode-GEMV loop is gated to the rmsnorm-prologue path only
/// (`gamma.is_some()`), and plain M>1 stays on the prefill/Marlin GEMM.
/// See the byte-identical rmsnorm analog
/// `fp16_gate_up_swiglu_rmsnorm_two_op_ulp_bound_sweep` (0 ULP at M==1) and
/// issue #1334.
///
/// Restricted to M==1 on purpose. With the plain path no longer looped, the
/// plain M>1 fused gate/up runs through the direct Marlin int4 tensor-core
/// GEMM (`marlin_m_gt_1_enabled()`, default **ON**; split-K
/// `NXRT_MARLIN_SPLITK` is a separate, default-OFF, deterministic
/// path and does not engage here). That direct kernel accumulates in a
/// different order than the tiled two-op reference and is documented
/// *non-byte-identical* to it (its parity tests assert a `2e-2 * max_out`
/// tolerance, not equality — see `marlin_gemm::marlin_m_gt_1_enabled`). So an
/// M>1 plain sweep would measure Marlin's accumulation offset, not this
/// node's decode-vs-two-op bound. It is also why `main` does not actually
/// hold "M>1 is bit-exact to the two-op reference" under the default config:
/// `fp16_gate_up_swiglu_is_bit_exact_to_two_op_path` reds at M=5 with Marlin
/// default-on and only passes under `NXRT_MARLIN_M_GT_1=0` (tiled).
#[test]
fn fp16_gate_up_swiglu_two_op_ulp_bound_sweep() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping gate/up SwiGLU ULP sweep: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping gate/up SwiGLU ULP sweep: fp16 NVRTC headers unavailable");
        return;
    }

    // (K=hidden, N=intermediate), K divisible by block_size (32).
    let shapes = [
        (QWEN_DOWN_N, QWEN_DOWN_K), // Qwen2.5-0.5B gate/up: 896 -> 4864
        (2048usize, 5632usize),     // Llama-7B-ish MLP
        (1024, 2816),
        (896, 896), // square
        (512, 1536),
        (128, 256), // small, grid-starved
        (96, 77),   // odd tail (matches the existing test's small case)
    ];
    // M==1 only: see the doc comment. Plain M>1 routes through the direct
    // Marlin int4 tensor-core GEMM (non-byte-identical to the two-op
    // reference by a different accumulation order), not this node's decode
    // GEMV.
    let ms = [1usize];
    let seeds: [u64; 8] = [
        0x0bad_c0de_dead_beef,
        0x1234_5678_9abc_def0,
        0xdead_beef_cafe_babe,
        0x0f0f_0f0f_f0f0_f0f0,
        0xa5a5_5a5a_1111_2222,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0xff51_afd7_ed55_8ccd,
    ];

    let mut global_max = 0i64;
    let mut m1_max = 0i64;
    let mut m1_nonzero_cases = 0usize;
    let mut m1_cases = 0usize;
    let mut worst = (0usize, 0usize, 0usize, 0u64); // (m,k,n,seed)
    for (k, n) in shapes {
        for m in ms {
            for seed in seeds {
                let (max_ulp, nonzero, total) =
                    gate_up_swiglu_two_op_ulp_case(&runtime, m, k, n, seed);
                assert!(total > 0);
                if m == 1 {
                    m1_cases += 1;
                    if nonzero > 0 {
                        m1_nonzero_cases += 1;
                    }
                    if max_ulp > m1_max {
                        m1_max = max_ulp;
                    }
                }
                if max_ulp > global_max {
                    global_max = max_ulp;
                    worst = (m, k, n, seed);
                }
            }
        }
    }

    eprintln!(
        "gate/up SwiGLU two-op ULP sweep: max_ulp={global_max} \
             (worst: M={} K={} N={} seed={:#018x}); \
             M==1: max_ulp={m1_max}, {m1_nonzero_cases}/{m1_cases} cases had >=1 ULP divergence",
        worst.0, worst.1, worst.2, worst.3
    );

    // Decision-rule input (HARD STOP): the plain fused decode GEMV is a
    // deterministic approximation of the two-op reference, but NOT within
    // 1 ULP even at M==1 — the measured bound is 2 ULP. This is exactly why
    // the plain path is not routed through the M>1 per-row decode loop
    // (that would move plain-path logits >1 ULP vs the two-op path). The
    // bound is asserted at its measured value so a *regression past it*
    // (e.g. a kernel change widening the gap) still fails loudly; loosening
    // this number must be a deliberate, measured edit, not an accident.
    // The rmsnorm half, by contrast, is byte-identical at M==1 (0 ULP) and
    // IS landed — see `fp16_gate_up_swiglu_rmsnorm_two_op_ulp_bound_sweep`.
    assert_eq!(
        global_max, m1_max,
        "sweep is M==1-only; global and M==1 maxima must coincide"
    );
    assert!(
        global_max <= 2,
        "plain fused gate/up SwiGLU exceeded the measured 2 ULP bound vs the \
             two-op reference: max_ulp={global_max} at M={} K={} N={} seed={:#018x}",
        worst.0,
        worst.1,
        worst.2,
        worst.3
    );
}
