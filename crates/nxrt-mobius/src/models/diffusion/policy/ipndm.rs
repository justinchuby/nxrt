//! Analytic IPNDM coefficients and multistep waveform updates.
use super::*;
use geometry::WaveGeometry;
use std::f32::consts::FRAC_PI_2;

const WIDTH: usize = 5;
pub const MAX_STEPS: usize = 10_000;

/// Build the entire request grid once, including the terminal clean endpoint.
pub fn grid(limits: Limits) -> Result<Graph> {
    grid_with_geometry(limits, None)
}

pub fn grid_with_geometry(limits: Limits, geometry: Option<WaveGeometry>) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let requested = g.input("steps", DataType::Int64, vec![])?;
    let requested = if let Some(profile) = geometry {
        let (steps, samples) = profile.check(&mut g, &requested)?;
        g.output("output_samples", &samples)?;
        steps
    } else {
        requested
    };
    let mut op = g.ops();
    let steps = bounded_extent(&mut op, &requested, 1, MAX_STEPS)?;
    let indices = op.onnx(
        "Range",
        &[Input::I64(0), (&steps).into(), Input::I64(1)],
        &[],
    )?;
    let next = op.onnx("Add", &[(&indices).into(), Input::I64(1)], &[])?;
    let remaining = op.onnx(
        "Range",
        &[(&steps).into(), Input::I64(-1), Input::I64(-1)],
        &[],
    )?;
    let numerator = op.cast(&remaining, F)?;
    let denominator = op.cast(&steps, F)?;
    let fraction = op.div(&numerator, &denominator)?;
    let phase = op.onnx("Mul", &[(&fraction).into(), Input::F32(FRAC_PI_2)], &[])?;
    let sine = op.onnx("Sin", &[(&phase).into()], &[])?;
    let sigma = op.mul(&sine, &sine)?;
    let square = op.mul(&sigma, &sigma)?;
    let variance = op.onnx("Sub", &[Input::F32(1.), (&square).into()], &[])?;
    let alpha = op.onnx("Sqrt", &[(&variance).into()], &[])?;
    let mut at = |x: &Value, i: &Value| op.onnx("Gather", &[x.into(), i.into()], &[]);
    let a = at(&alpha, &indices)?;
    let s = at(&sigma, &indices)?;
    let next_a = at(&alpha, &next)?;
    let next_s = at(&sigma, &next)?;
    // On the nonnegative unit circle asin(sigma) = atan2(sigma, alpha).
    let angle = op.onnx("Asin", &[(&s).into()], &[])?;
    let time = op.onnx("Div", &[(&angle).into(), Input::F32(FRAC_PI_2)], &[])?;
    let (rows, count) = schedule::rows_and_count(&mut op, [time, a, s, next_a, next_s])?;
    g.output("rows", &rows)?;
    g.output("evaluations", &count)?;
    g.finish()
}

/// Select one time and its current and next signal and noise gains.
pub fn coordinate(limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let row = schedule_row(&mut g, WIDTH)?;
    let time = column(&mut g.ops(), &row, 0)?;
    g.output("time", &time)?;
    g.output("row", &row)?;
    g.finish()
}

/// Extrapolate the transformed estimate and advance the caller-owned waveform.
pub fn update(shape: [usize; 3], limits: Limits) -> Result<Graph> {
    let g = GraphBuilder::new(limits);
    let dims = shape.into_iter().map(Into::into).collect();
    build_update(g, dims)
}

/// Use the same update with a runtime sample count.
pub fn waveform_update(channels: usize, limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let n = g.symbol("padded_samples")?;
    build_update(g, vec![1.into(), channels.into(), n])
}

fn build_update(mut g: GraphBuilder, dims: Vec<Dim>) -> Result<Graph> {
    let step = g.input("step", DataType::Int64, vec![])?;
    let row = g.input("row", F, vec![WIDTH.into()])?;
    let mut input = |name| g.input(name, F, dims.clone());
    let x = input("wave")?;
    let y = input("prediction")?;
    let prior = [input("previous")?, input("older")?, input("oldest")?];
    let mut op = g.ops();
    let mut get = |i| op.onnx("Gather", &[(&row).into(), Input::I64(i)], &[]);
    let (a, s, next_a, next_s) = (get(1)?, get(2)?, get(3)?, get(4)?);
    let sample = op.mul(&x, &s)?;
    let residual = op.mul(&y, &a)?;
    let current = op.add(&sample, &residual)?;
    let estimate = extrapolate(&mut op, &step, &current, prior.each_ref(), false)?;
    let scaled = op.mul(&s, &estimate)?;
    let denoised = op.onnx("Sub", &[(&x).into(), (&scaled).into()], &[])?;
    // Preserve the reference operation order at alpha=0 on the first step.
    let denom = op.onnx("Max", &[(&a).into(), Input::F32(1e-8)], &[])?;
    let clean = op.onnx("Div", &[(&denoised).into(), (&denom).into()], &[])?;
    let base = op.mul(&clean, &next_a)?;
    let offset = op.mul(&estimate, &next_s)?;
    let next = op.add(&base, &offset)?;
    g.output("current", &current)?;
    g.output("next", &next)?;
    g.finish()
}
