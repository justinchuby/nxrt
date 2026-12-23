//! Emit equivalent standalone graphs for independent ONNX checker and runtime tests.
use nxrt_ir::{DataType, Graph, state::expand_kv};
use nxrt_loader::{Model, encode_model};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::{KvSpec, StateEncoding},
};
use std::{error::Error, num::NonZeroUsize, path::PathBuf};

fn model(encoding: StateEncoding) -> Result<Graph, Box<dyn Error>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 1024,
    });
    let p = g.symbol("past")?;
    let t = g.symbol("step")?;
    let spec = KvSpec {
        batch: 1.into(),
        heads: NonZeroUsize::MIN,
        key_width: NonZeroUsize::new(2).unwrap(),
        value_width: NonZeroUsize::new(3).unwrap(),
        capacity: NonZeroUsize::new(64).unwrap(),
    };
    let parent = g.kv_input("kv", 0, spec, p)?;
    let mut input = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), t, width.into()],
        )
    };
    let q = input("query", 2)?;
    let k = input("key", 2)?;
    let v = input("value", 3)?;
    let next = g.ops().kv_append(&parent, &k, &v)?;
    let y = g.ops().kv_attention(&q, &next, None)?;
    g.output("context", &y)?;
    g.kv_output(&parent, &next)?;
    Ok(g.finish_component_with_encoding(encoding)?.into_parts().0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("provide an output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let write = |name: &str, g: &Graph| -> Result<(), Box<dyn Error>> {
        std::fs::write(dir.join(name), encode_model(&Model::new(g))?)?;
        Ok(())
    };
    write("portable.onnx", &model(StateEncoding::Portable)?)?;
    let explicit = model(StateEncoding::ExperimentalV1)?;
    write("explicit.onnx", &explicit)?;
    let (expanded, _) = expand_kv(explicit)?;
    write("expanded.onnx", &expanded)
}
