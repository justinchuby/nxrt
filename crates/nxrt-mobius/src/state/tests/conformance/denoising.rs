//! Shared model fixture for the example, serialized backend cases and
//! transactional tests. Iteration and draw consumption stay in ONNX.
use super::{GraphBuilder, Input, OpBuilder, RngDistribution, Value};
use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, static_shape};
use nxrt_loader::{Model, encode_model};
use std::error::Error;

pub(super) fn denoise(
    op: &mut OpBuilder<'_>,
    latent: &Value,
    bits: &Value,
) -> Result<(Value, Value), Box<dyn Error>> {
    let words = op.cast(bits, DataType::Int64)?;
    let signs = op.onnx("Mod", &[(&words).into(), Input::I64(2)], &[])?;
    let signs = op.cast(&signs, DataType::Float32)?;
    let twice = op.onnx("Mul", &[(&signs).into(), Input::F32(2.)], &[])?;
    let draw = op.onnx("Sub", &[(&twice).into(), Input::F32(1.)], &[])?;
    let drift = op.onnx("Mul", &[latent.into(), Input::F32(0.5)], &[])?;
    let denoised = op.add(&drift, &draw)?;
    Ok((denoised, draw))
}

pub(super) fn model(mut g: GraphBuilder) -> Result<Vec<u8>, Box<dyn Error>> {
    let iter = g.input("iteration", DataType::Int64, vec![])?;
    g.input("running", DataType::Bool, vec![])?;
    let latent = g.input("latent", DataType::Float32, vec![4.into()])?;
    let rng = g.input("state", DataType::Uint32, vec![6.into()])?;
    let mut op = g.ops();
    // Stop after the second iteration even if the requested bound is higher.
    let keep = op.onnx("Less", &[(&iter).into(), Input::I64(1)], &[])?;
    let (bits, next) = op.philox_draw(&rng, &[4], RngDistribution::Raw)?;
    let (denoised, _) = denoise(&mut op, &latent, &bits)?;
    g.output("keep", &keep)?;
    g.output("denoised", &denoised)?;
    g.output("next", &next)?;
    g.output("bits", &bits)?;
    let (body, _) = g.finish_component()?.into_parts();

    let mut root = Graph::new();
    root.ir_version = body.ir_version;
    root.set_opset_import("", 29);
    let trips = root.create_named_value("trips", DataType::Int64, static_shape([]));
    let start = root.create_named_value("start", DataType::Bool, static_shape([]));
    let x = root.create_named_value("x", DataType::Float32, static_shape([4]));
    let r = root.create_named_value("r", DataType::Uint32, static_shape([6]));
    let y = root.create_named_value("y", DataType::Float32, static_shape([4]));
    let s = root.create_named_value("s", DataType::Uint32, static_shape([6]));
    let n = root.intern_symbol("executed");
    let trace = root.create_named_value(
        "draws",
        DataType::Uint32,
        vec![Dim::Symbolic(n), Dim::Static(4)],
    );
    let inputs = [trips, start, x, r];
    for input in inputs {
        root.add_input(input);
    }
    let owner = root.insert_node(Node::new(
        NodeId(0),
        "Loop",
        inputs.map(Some).to_vec(),
        vec![y, s, trace],
    ));
    root.set_subgraph(owner, "body", body);
    root.set_outputs(vec![y, s, trace]);
    Ok(encode_model(&Model::new(&root))?)
}
