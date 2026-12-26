//! Compare CPU inference with a provider that skips portable passes and
//! the committed ONNX Runtime outputs. Check fusion separately on the IR.

#![allow(clippy::result_large_err)]

use std::path::{Path, PathBuf};

use nxrt_session::{InferenceSession, SessionError, Tensor};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bert_toy")
}

fn read_bin(name: &str) -> Vec<u8> {
    let path = fixture_dir().join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read fixture {}: {e}", path.display()))
}

fn i64_input(name: &str) -> Tensor {
    let bytes = read_bin(name);
    let data: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    assert_eq!(data.len(), 8, "{name} expected 8 int64 values");
    Tensor::from_i64(&[1, 8], &data).unwrap()
}

fn f32_reference(name: &str) -> Vec<f32> {
    read_bin(name)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn run_bert(unfused: bool) -> Result<Vec<Tensor>, SessionError> {
    let model_path = fixture_dir().join("model.onnx.textproto");
    let mut builder = InferenceSession::builder().model(&model_path);
    if unfused {
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap();
        builder = builder.execution_provider(std::sync::Arc::new(cpu.without_optional_passes()));
    }
    let mut session = builder.build()?;

    let input_ids = i64_input("input_ids.bin");
    let token_type_ids = i64_input("token_type_ids.bin");
    let input_mask = i64_input("input_mask.bin");
    session.run(&[
        ("input_ids", &input_ids),
        ("token_type_ids", &token_type_ids),
        ("input_mask", &input_mask),
    ])
}

fn max_abs(actual: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(actual.len(), reference.len(), "element count mismatch");
    actual
        .iter()
        .zip(reference)
        .fold(0.0f32, |m, (&a, &r)| m.max((a - r).abs()))
}

const CASES: [(&str, &str, &[usize]); 2] = [
    ("prediction_scores", "prediction_scores.bin", &[1, 8, 99]),
    (
        "seq_relationship_score",
        "seq_relationship_score.bin",
        &[1, 2],
    ),
];

/// CPU provider-scoped optimization collapses each LayerNorm
/// decomposition into a single schema-conformant `com.microsoft::LayerNormalization`
/// (inputs `[X, Scale, B]` + `axis`/`epsilon` attributes) and every `MatMul +
/// Add(bias)` into `com.microsoft::FusedMatMulBias`, both of which have CPU
/// kernels. The fused path therefore executes end-to-end and must match the
/// reference to the same tolerance as the conformance checks.
///
/// Unlike `MatMul + Add → FusedMatMulBias` (byte-identical to the original ops),
/// the fused `LayerNormalization` kernel accumulates mean/variance in a single
/// pass, so its result differs from the 10-op decomposition by a few ULPs. The
/// fused `"all"` graph is therefore **not** byte-identical to opt-off — it is
/// close to it, and (the load-bearing check) close to the onnxruntime reference,
/// both well within the conformance tolerance. We assert against the reference,
/// not against opt-off byte-identity.
///
/// (Note: `bert_toy`'s feed-forward blocks use GELU/`Erf`, not `Relu`, so the
/// `MatMul + Add + Relu → FusedGemm` pattern never fires here. That kernel now
/// exists and is validated by the synthetic end-to-end parity test in
/// `fused_gemm_parity.rs`, since no model in this suite contains the Relu form.)
#[test]
fn full_optimization_fusion_path_matches_reference_and_default() {
    // Same tolerance rationale as bert_toy_conformance.rs (numpy.allclose).
    const ATOL: f32 = 2e-3;
    const RTOL: f32 = 2e-3;
    // The vs-opt-off DRIFT ceiling is independent of (and far tighter than) the
    // vs-reference conformance tolerance. LayerNorm AND the new SDPA/attention
    // fusion each perturb numerics by only a few ULPs (actual combined drift
    // ~1.4e-7), so bound it at 1e-5 — tight enough to catch a subtle future
    // numeric regression, with comfortable headroom.
    const DRIFT_ATOL: f32 = 1e-5;

    let opt_off = run_bert(true).expect("CPU baseline");
    let opt_all = run_bert(false).expect("CPU inference");

    assert_eq!(opt_all.len(), 2, "expected 2 model outputs");

    let mut overall_ref = 0.0f32;
    let mut overall_vs_off = 0.0f32;

    for (i, (label, bin, shape)) in CASES.iter().enumerate() {
        let all = opt_all[i].to_vec_f32();
        let off = opt_off[i].to_vec_f32();
        let reference = f32_reference(bin);

        assert_eq!(
            &opt_all[i].shape, shape,
            "{label}: shape mismatch with default CPU preparation (got {:?}, expected {shape:?})",
            opt_all[i].shape
        );

        let vs_ref = max_abs(&all, &reference);
        let vs_off = max_abs(&all, &off);
        overall_ref = overall_ref.max(vs_ref);
        overall_vs_off = overall_vs_off.max(vs_off);

        eprintln!(
            "{label}: opt=all vs reference max_abs = {vs_ref:.3e}, vs opt-off max_abs = {vs_off:.3e}"
        );

        let n_fail = all
            .iter()
            .zip(reference.iter())
            .filter(|&(&a, &r)| (a - r).abs() > ATOL + RTOL * r.abs())
            .count();
        assert_eq!(
            n_fail, 0,
            "{label}: {n_fail} elements exceed atol={ATOL:.0e}+rtol={RTOL:.0e} vs reference",
        );
    }

    eprintln!(
        "bert_toy opt=all PARITY PASS: vs reference max_abs = {overall_ref:.3e}, \
         vs opt-off max_abs = {overall_vs_off:.3e}"
    );

    // The load-bearing correctness bound: the fused graph matches the committed
    // onnxruntime reference to the conformance tolerance.
    assert!(
        overall_ref < ATOL,
        "opt=all must match the reference within atol={ATOL:.0e} (got {overall_ref:.3e})"
    );
    // LayerNorm and SDPA/attention fusion change numerics by only a few ULPs, so
    // opt=all stays extremely close to opt-off — but is NOT byte-identical (the
    // fused kernels reduce differently). Bound the drift tightly (1e-5, ~2 orders
    // above the observed ~1.4e-7) so a subtle future numeric regression is
    // caught, without loosening the vs-reference conformance tolerance.
    assert!(
        overall_vs_off < DRIFT_ATOL,
        "opt=all must stay within drift atol={DRIFT_ATOL:.0e} of opt-off (got {overall_vs_off:.3e})"
    );
}

/// End-to-end proof the schema-aware fusions actually **fire on the real loaded
/// `bert_toy` graph** — not just on synthetic unit fixtures. Loads the model
/// through the production loader, runs the generic passes plus the provider-owned
/// fusion pass, and asserts the fused op counts.
///
/// This is the coverage gap Deckard's advisory A1 flagged: the LayerNorm
/// schema-aware path was previously exercised only by unit tests because
/// `bert_toy`'s LayerNorm uses two distinct `Sub(x, mean)` nodes, which the old
/// linear-chain matcher rejected. The DAG-aware matcher now fuses it.
#[test]
fn full_optimization_actually_fuses_layernorm_and_matmul_bias() {
    use nxrt_ir::graph_rewrite::PassContext;
    use nxrt_optimizer::{ConstantFolding, DeadNodeElimination, OpFusion, run_passes};

    let model_path = fixture_dir().join("model.onnx.textproto");
    let mut graph = nxrt_loader::load_model(&model_path, &nxrt_loader::OnnxLoadLimits::default())
        .expect("load bert_toy");

    let count = |g: &nxrt_ir::Graph, op: &str| -> usize {
        g.nodes().values().filter(|n| n.op_type == op).count()
    };

    // Before fusion: raw decomposition, no fused ops.
    let ln_chains_before = count(&graph, "ReduceMean");
    assert_eq!(count(&graph, "LayerNormalization"), 0);
    assert_eq!(count(&graph, "FusedMatMulBias"), 0);
    // Each LayerNorm region has two ReduceMean ops (mean + variance).
    assert_eq!(
        ln_chains_before % 2,
        0,
        "expected an even ReduceMean count (2 per LayerNorm region)"
    );
    let expected_layernorms = ln_chains_before / 2;

    let passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> = vec![
        Box::new(ConstantFolding),
        Box::new(DeadNodeElimination),
        Box::new(OpFusion::new()),
    ];
    run_passes(&mut graph, &passes, &PassContext::new()).expect("run optimizer passes");

    let ln_after = count(&graph, "LayerNormalization");
    let mm_after = count(&graph, "FusedMatMulBias");
    let attn_after = count(&graph, "FusedAttention");
    eprintln!(
        "bert_toy fusion counts: LayerNormalization={ln_after} (expected {expected_layernorms}), \
         FusedMatMulBias={mm_after}, FusedAttention={attn_after}"
    );

    // Every LayerNorm region fused, leaving no stray ReduceMean behind.
    assert_eq!(
        ln_after, expected_layernorms,
        "every LayerNorm decomposition must fuse to one LayerNormalization"
    );
    assert_eq!(
        count(&graph, "ReduceMean"),
        0,
        "no ReduceMean should survive: all belonged to fused LayerNorms"
    );
    // Regression guard: MatMul+Add fusion must be unaffected (still 32×).
    assert_eq!(
        mm_after, 32,
        "MatMul+Add → FusedMatMulBias must stay at 32 fusions"
    );

    // Each of the 5 self-attention blocks' SDPA core (QKᵀ·scale + mask →
    // Softmax → ·V) fuses into one com.microsoft::FusedAttention, leaving no
    // standalone Softmax behind.
    assert_eq!(
        attn_after, 5,
        "every SDPA core must fuse to one FusedAttention (bert_toy has 5)"
    );
    assert_eq!(
        count(&graph, "Softmax"),
        0,
        "no Softmax should survive: all belonged to fused attention cores"
    );

    // Each feed-forward block's exact-GELU `Erf` decomposition
    // (0.5·x·(1 + Erf(x / √2))) fuses into one com.microsoft::Gelu, leaving no
    // standalone Erf behind. bert_toy has 6 GELUs (one per FFN block).
    let gelu_after = count(&graph, "Gelu");
    eprintln!("bert_toy fusion counts: Gelu={gelu_after}");
    assert_eq!(
        gelu_after, 6,
        "every GELU decomposition must fuse to one Gelu (bert_toy has 6)"
    );
    assert_eq!(
        count(&graph, "Erf"),
        0,
        "no Erf should survive: all belonged to fused GELUs"
    );
}
