use anyhow::{Result, ensure};
use nxrt_engine::{
    ProcessorAllocationScope,
    pipeline::program::{Budget, SelectionRequest, TextGenerator},
};
use nxrt_model_io::{
    ModelFormat, WeightExport,
    program::{self, Product},
};
use nxrt_session::{CpuExecutionProvider, ExecutionProviderOrder, HostTensorAllocator};
use std::{path::Path, sync::Arc};

#[derive(Debug)]
pub struct BudgetOwner;
impl nxrt_memory_api::source_mapping::ExternalMappingAdmission for BudgetOwner {
    fn reserve(
        &self,
        _: &Path,
        bytes: u64,
    ) -> Result<
        Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        if bytes > 1 << 20 {
            return Err("fixture mapping exceeds 1 MiB".into());
        }
        Ok(Box::new(bytes))
    }
}
fn run(product: &Product) -> Result<String> {
    let resources = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)).into();
    let mut model = TextGenerator::from_product(
        product,
        "generate",
        &resources,
        HostTensorAllocator::standalone(),
    )?;
    let mut result = vec![];
    for sampling in [
        None,
        Some(serde_json::json!({"select":"greedy"})),
        Some(
            serde_json::json!({"select":"categorical","stages":[{"top_k":3},{"temperature":0.8}]}),
        ),
    ] {
        let tokens = model.generate(
            &[1, 3],
            3,
            SelectionRequest {
                sampling,
                seed: Some(33),
                ..Default::default()
            },
            ProcessorAllocationScope::standalone(1 << 22),
            Budget {
                bytes: 1 << 22,
                instructions: 100,
                events: 0,
            },
            &|| false,
        )?;
        assert_eq!(tokens.consumed, tokens.selected.len() + 1);
        result.push(tokens);
    }
    ensure!(
        result.iter().any(|x| x.consumed > 2),
        "expected a continuation call"
    );
    // Verify the raw entry too. Both fixtures expose BNSH float history,
    // integer token IDs and position IDs. Compare every output bit for
    // prefill and the first continuation, including hidden rows and K/V.
    use nxrt_metadata::program::{Dim, Names};
    use nxrt_session::Tensor;
    let mut runtime = nxrt_engine::pipeline::program::ProgramRuntime::from_product(
        product,
        &["step"],
        &resources,
        &Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )?;
    let doc = product.metadata().unwrap().declaration().document();
    let mut history = Names::new();
    for (name, spec) in &doc.programs["step"].inputs {
        if let [_, Dim::Fixed(heads), Dim::Symbol(_), Dim::Fixed(width)] = spec.shape.as_slice() {
            history.insert(
                name.clone(),
                Tensor::from_f32(&[1, *heads as usize, 0, *width as usize], &[])?,
            );
        }
    }
    ensure!(!history.is_empty(), "missing cache bindings");
    let mut trace = vec![];
    for (tokens, pos) in [(&[1, 3][..], &[0, 1][..]), (&[1][..], &[2][..])] {
        let mut inputs = std::mem::take(&mut history);
        inputs.insert(
            "input_ids".into(),
            Tensor::from_i64(&[1, tokens.len()], tokens)?,
        );
        inputs.insert(
            "position_ids".into(),
            Tensor::from_i64(&[1, pos.len()], pos)?,
        );
        let out = runtime.run(
            "step",
            inputs,
            Budget {
                bytes: 1 << 22,
                instructions: 100,
                events: 0,
            },
            &|| false,
        )?;
        for (name, t) in out.values {
            let data = t.to_vec_f32();
            ensure!(data.iter().all(|v| v.is_finite()), "nonfinite {name}");
            if doc.programs["step"].inputs.contains_key(&name) {
                history.insert(name.clone(), Tensor::from_f32(&t.shape, &data)?);
            }
            trace.push((
                name,
                t.shape.clone(),
                data.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            ));
        }
    }
    Ok(format!("{result:?} {trace:?}"))
}

pub fn roundtrip(import: impl FnOnce(&Path) -> Result<Product>) -> Result<()> {
    const REOPEN: &str = "NXRT_IMPORT_DECODER_READER";
    if let Some(path) = std::env::var_os(REOPEN) {
        let product = program::open(
            Path::new(&path),
            "decoder",
            Default::default(),
            &Default::default(),
        )?;
        println!("reopened={}", run(&product)?);
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("model.nxrtpackage");
    let expected = {
        let source = tempfile::tempdir()?;
        let product = import(source.path())?;
        let answer = run(&product)?;
        program::write(
            &product,
            &archive,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        answer
    };
    let moved = dir.path().join("moved.nxrtpackage");
    std::fs::rename(archive, &moved)?;
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["generation_import_and_moved_reload", "--nocapture"])
        .current_dir(dir.path())
        .env(REOPEN, moved)
        .output()?;
    ensure!(child.status.success(), "reader failed: {child:?}");
    let stdout = String::from_utf8(child.stdout)?;
    ensure!(
        stdout.contains(&format!("reopened={expected}")),
        "expected {expected}, got {stdout}"
    );
    Ok(())
}
