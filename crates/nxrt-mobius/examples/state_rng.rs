//! Export three views of the same Philox block and one explicit successor.
//! The samples are intentionally correlated. Use separate states for independent draws.
use nxrt_ir::DataType;
use nxrt_loader::{Model, encode_model};
use nxrt_mobius::builder::{GraphBuilder, Input, Limits, OpBuilder, Value};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{error::Error, path::PathBuf};

#[path = "../src/state/tests/conformance/denoising.rs"]
mod denoising;

fn builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 1000,
        max_inline_bytes: 4096,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let file = PathBuf::from(args.next().ok_or("provide an output .onnx path")?);
    if let Some(loop_file) = args.next() {
        std::fs::write(loop_file, denoising::model(builder())?)?;
    }
    let mut g = builder();
    let input = g.rng_input("noise", "state", "next")?;
    let mut op = g.ops();
    let (raw, _) = op.rng_draw_block(&input)?;
    let (uniform, _) = op.rng_uniform_block(&input)?;
    let (normal, next) = op.rng_normal_block(&input)?;
    g.output("raw", &raw)?;
    g.output("uniform", &uniform)?;
    g.output("normal", &normal)?;
    g.rng_output(&input, &next)?;
    let component = g.finish_component()?;
    std::fs::write(&file, encode_model(&Model::new(component.graph()))?)?;
    let mut s = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .model_bytes(std::fs::read(file)?)
        .build()?;
    let mut state = Tensor::zeros(DataType::Uint32, vec![6])?;
    for (index, block) in [
        [0x6627e8d5u32, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        [0xf8e4cca4, 0x5cb200db, 0xb1a574eb, 0x097eff67],
    ]
    .into_iter()
    .enumerate()
    {
        let mut out = s.run(&[("state", &state)])?;
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].as_bytes(), block.map(u32::to_le_bytes).concat());
        state = out.pop().unwrap();
        let expected = [index as u32 + 1, 0, 0, 0, 0, 0];
        assert_eq!(state.as_bytes(), expected.map(u32::to_le_bytes).concat());
    }
    Ok(())
}
