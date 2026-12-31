//! Produce the same standard graphs as strict_session on hosts without Metal.
//! The Python gate evaluates them independently using ONNX ReferenceEvaluator.
#[path = "weight_cases/blocks.rs"]
mod blocks;
#[path = "weight_cases/export.rs"]
mod export;
mod weight_cases;

#[test]
#[ignore = "requires a fresh NXRT_MLX_ABLATION_FIXTURES directory for the ONNX oracle"]
fn export_weight_references() -> anyhow::Result<()> {
    use std::io::Write;
    let dir = std::path::PathBuf::from(
        std::env::var_os("NXRT_MLX_ABLATION_FIXTURES")
            .expect("set NXRT_MLX_ABLATION_FIXTURES to a fresh directory"),
    );
    std::fs::create_dir_all(&dir)?;
    for (op, bank) in weight_cases::cases() {
        let input = export::input(op, bank)?;
        let path = export::source(&dir, op, bank, &input)?;
        let values = weight_cases::expected(op, bank)?;
        let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        std::fs::File::create_new(path.with_extension("f32"))?.write_all(&bytes)?;
    }
    Ok(())
}
