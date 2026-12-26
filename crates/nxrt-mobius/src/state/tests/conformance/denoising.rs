//! Shared model fixture for the example, serialized backend cases and
//! transactional tests. Iteration and draw consumption stay in ONNX.
use super::{
    BundleField, BundleSpec, GraphBuilder, Input, OpBuilder, RngDistribution, Value, builder,
};
use nxrt_ir::{DataType, Graph, state::NativeStateGraph};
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

pub(super) fn native(mut g: GraphBuilder) -> Result<Graph, Box<dyn Error>> {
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
    let mut root = builder();
    let trips = root.input("trips", DataType::Int64, vec![])?;
    let start = root.input("start", DataType::Bool, vec![])?;
    let checkpoint = root.bundle_input(
        "checkpoint",
        BundleSpec {
            schema: "example.denoising.philox.v1".into(),
            fields: vec![
                BundleField {
                    name: "latent".into(),
                    dtype: DataType::Float32,
                    shape: vec![4.into()],
                },
                BundleField {
                    name: "stream".into(),
                    dtype: DataType::Uint32,
                    shape: vec![6.into()],
                },
            ],
        },
    )?;
    let mut op = root.ops();
    let fields = checkpoint.read(&mut op)?;
    let step = op.tensor_loop(&trips, &start, &[&fields[0], &fields[1]], g)?;
    let updated = checkpoint.replace(
        &mut op,
        &[("latent", &step.carried[0]), ("stream", &step.carried[1])],
    )?;
    root.bundle_output("updated", &updated)?;
    root.output("draws", &step.scans[0])?;
    Ok(root.finish()?)
}

pub(super) fn model(g: GraphBuilder) -> Result<Vec<u8>, Box<dyn Error>> {
    let graph = native(g)?;
    let ports = [
        (graph.inputs()[2], ["x", "r"]),
        (graph.outputs()[0], ["y", "s"]),
    ];
    let mut export = NativeStateGraph::new(graph, &[])?.lower()?;
    for (state, names) in ports {
        for (&port, name) in export.bundle_ports[&state].iter().zip(names) {
            export.graph.value_mut(port).set_name(Some(name.into()));
        }
    }
    Ok(encode_model(&Model::new(&export.graph))?)
}
