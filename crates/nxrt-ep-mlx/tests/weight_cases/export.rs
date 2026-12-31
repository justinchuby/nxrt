//! Share source bytes and basis inputs between the host oracle and Metal replay.
use crate::weight_cases::{self, Bank};
use nxrt_loader::{Model, encode_model};
use nxrt_session::Tensor;
use std::path::{Path, PathBuf};

pub fn input(op: &str, bank: Bank) -> anyhow::Result<Tensor> {
    let side = bank.side();
    let input = if let Some((dtype, bytes, _)) = bank.activation() {
        Tensor::from_raw(dtype, vec![1, side], &bytes)?
    } else if op == "PackedGather" {
        Tensor::from_i64(&[1], &[-1])?
    } else {
        let mut data = vec![0f32; side];
        data[0] = 1.;
        let shape: &[usize] = if op == "PackedConv" {
            &[1, side, 1, 1]
        } else {
            &[1, side]
        };
        Tensor::from_f32(shape, &data)?
    };
    Ok(input)
}

pub fn source(dir: &Path, op: &str, bank: Bank, input: &Tensor) -> anyhow::Result<PathBuf> {
    use std::io::Write;
    let tag = match bank {
        weight_cases::Bank::Gguf(f) => f.name().trim_start_matches("gguf:").to_owned(),
        weight_cases::Bank::Qdq(t) => format!("{t:?}"),
        weight_cases::Bank::Dual(x, w) => format!("{x:?}+{w:?}"),
    };
    let path = dir.join(format!("{op}--{tag}"));
    let source = encode_model(&Model::new(&weight_cases::graph(op, false, bank)))?;
    std::fs::File::create_new(path.with_extension("onnx"))?.write_all(&source)?;
    std::fs::File::create_new(path.with_extension("bin"))?.write_all(input.as_bytes())?;
    Ok(path)
}
