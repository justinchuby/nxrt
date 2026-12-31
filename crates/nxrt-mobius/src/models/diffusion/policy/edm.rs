//! Deterministic, second-order DPM-Solver++ with EDM preconditioning.
use super::*;

const WIDTH: usize = 6;
pub const MAX_STEPS: usize = 10_000;

#[derive(Clone, Copy)]
pub enum Spacing {
    Karras(f32),
    Exponential,
}

#[derive(Clone, Copy)]
pub struct Schedule {
    pub min: f32,
    pub max: f32,
    pub data: f32,
    pub spacing: Spacing,
    pub velocity: bool,
}

impl Schedule {
    /// Compute coefficients once per request. The terminal clean point is
    /// represented by a zero ratio, never by evaluating log(0).
    pub fn grid(self, shape: [usize; 3], limits: Limits) -> Result<Graph> {
        let Self {
            min,
            max,
            data,
            spacing,
            velocity,
        } = self;
        if !(0. < min
            && min < max
            && data > 0.
            && (max * max + data * data).is_finite()
            && data * data > 0.)
        {
            return Err(invalid("invalid EDM sigma range or data scale"));
        }
        let mut g = GraphBuilder::new(limits);
        let noise = g.input("noise", F, shape.into_iter().map(Into::into).collect())?;
        let request = g.input("steps", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let initial = op.onnx("Mul", &[(&noise).into(), Input::F32(max.hypot(1.))], &[])?;
        let steps = bounded_extent(&mut op, &request, 1, MAX_STEPS)?;
        let i = op.onnx(
            "Range",
            &[Input::I64(0), (&steps).into(), Input::I64(1)],
            &[],
        )?;
        let last = op.onnx("Sub", &[(&steps).into(), Input::I64(1)], &[])?;
        let denom = op.onnx("Max", &[(&last).into(), Input::I64(1)], &[])?;
        let denom = op.cast(&denom, F)?;
        // Exponential spacing reverses a min-to-max linspace, including for one step.
        let (index, start, end) = match spacing {
            Spacing::Exponential => (op.sub(&last, &i)?, min.ln(), max.ln()),
            Spacing::Karras(rho) if rho > 0. && rho.is_finite() => {
                (i.clone(), max.powf(1. / rho), min.powf(1. / rho))
            }
            _ => return Err(invalid("invalid EDM rho")),
        };
        if !start.is_finite() || !end.is_finite() || start == end {
            return Err(invalid("degenerate EDM grid"));
        }
        let index = op.cast(&index, F)?;
        let ramp = op.div(&index, &denom)?;
        let delta = op.onnx("Mul", &[(&ramp).into(), Input::F32(end - start)], &[])?;
        let base = op.onnx("Add", &[(&delta).into(), Input::F32(start)], &[])?;
        let s = match spacing {
            Spacing::Karras(rho) => op.onnx("Pow", &[(&base).into(), Input::F32(rho)], &[])?,
            Spacing::Exponential => op.onnx("Exp", &[(&base).into()], &[])?,
        };
        let log = op.onnx("Log", &[(&s).into()], &[])?;
        let time = op.onnx("Mul", &[(&log).into(), Input::F32(0.25)], &[])?;
        let square = op.mul(&s, &s)?;
        let variance = op.onnx("Add", &[(&square).into(), Input::F32(data * data)], &[])?;
        let skip = op.onnx("Div", &[Input::F32(data * data), (&variance).into()], &[])?;
        let norm = op.onnx("Sqrt", &[(&variance).into()], &[])?;
        let scale = op.onnx("Reciprocal", &[(&norm).into()], &[])?;
        let unit = op.mul(&s, &scale)?;
        let gain = op.onnx(
            "Mul",
            &[
                (&unit).into(),
                Input::F32(if velocity { -data } else { data }),
            ],
            &[],
        )?;
        let next = op.onnx("Add", &[(&i).into(), Input::I64(1)], &[])?;
        let next = op.onnx("Min", &[(&next).into(), (&last).into()], &[])?;
        let following = op.onnx("Gather", &[(&s).into(), (&next).into()], &[])?;
        let ratio = op.div(&following, &s)?;
        let active = op.onnx("Less", &[(&i).into(), (&last).into()], &[])?;
        let ratio = op.onnx(
            "Where",
            &[(&active).into(), (&ratio).into(), Input::F32(0.)],
            &[],
        )?;
        let correction = midpoint_correction(&mut op, &log, &next, &i)?;
        let (rows, count) =
            schedule::rows_and_count(&mut op, [time, scale, skip, gain, ratio, correction])?;
        g.output("rows", &rows)?;
        g.output("evaluations", &count)?;
        g.output("initial", &initial)?;
        g.finish()
    }
}

pub fn coordinate(shape: [usize; 3], limits: Limits, guided: bool) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let row = schedule_row(&mut g, WIDTH)?;
    let state = g.input("state", F, shape.into_iter().map(Into::into).collect())?;
    prepare_inputs(&mut g, &state, &row, guided, F, false)?;
    g.output("row", &row)?;
    g.finish()
}

pub fn update(shape: [usize; 3], limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let row = g.input("row", F, vec![WIDTH.into()])?;
    let mut input = |name| g.input(name, F, shape.into_iter().map(Into::into).collect());
    let state = input("state")?;
    let prediction = input("prediction")?;
    let previous = input("previous")?;
    midpoint_update(g, row, state, prediction, previous, false)
}

/// Variance-preserving DPM-Solver++ carries the previous clean prediction.
/// Noise and signal have independent gains, unlike the EDM parameterization.
pub fn discrete_update(shape: LatentShape, limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = shape.dims(&mut g, false)?;
    let row = schedule_row(&mut g, WIDTH + 1)?;
    let state = g.input("state", F, dims.clone())?;
    let prediction = g.input("prediction", F, dims.clone())?;
    let previous = g.input("previous", F, dims)?;
    midpoint_update(g, row, state, prediction, previous, true)
}

fn midpoint_update(
    mut g: GraphBuilder,
    row: Value,
    state: Value,
    prediction: Value,
    previous: Value,
    separate_gain: bool,
) -> Result<Graph> {
    let mut op = g.ops();
    let skip = column(&mut op, &row, 2)?;
    let gain = column(&mut op, &row, 3)?;
    let ratio = column(&mut op, &row, 4)?;
    let correction = column(&mut op, &row, 5)?;
    let passthrough = op.mul(&state, &skip)?;
    let residual = op.mul(&prediction, &gain)?;
    let current = op.add(&passthrough, &residual)?;
    let diff = op.sub(&current, &previous)?;
    let adjust = op.mul(&diff, &correction)?;
    let estimate = op.add(&current, &adjust)?;
    let weight = if separate_gain {
        column(&mut op, &row, 6)?
    } else {
        op.onnx("Sub", &[Input::F32(1.), (&ratio).into()], &[])?
    };
    let clean = op.mul(&estimate, &weight)?;
    let retained = op.mul(&state, &ratio)?;
    let next = op.add(&retained, &clean)?;
    g.output("next", &next)?;
    g.output("current", &current)?;
    g.finish()
}

pub(super) fn midpoint_correction(
    op: &mut OpBuilder<'_>,
    log: &Value,
    next: &Value,
    i: &Value,
) -> Result<Value> {
    // Midpoint correction h_i / (2 h_{i-1}). Clamping the next index
    // makes the final correction zero. Startup has no usable history.
    let later = op.onnx("Gather", &[log.into(), next.into()], &[])?;
    let h = op.sub(log, &later)?;
    let prev = op.onnx("Sub", &[i.into(), Input::I64(1)], &[])?;
    let prev = op.onnx("Gather", &[(&h).into(), (&prev).into()], &[])?;
    let valid = op.onnx("Greater", &[(&prev).into(), Input::F32(0.)], &[])?;
    let safe = op.onnx(
        "Where",
        &[(&valid).into(), (&prev).into(), Input::F32(1.)],
        &[],
    )?;
    let relative = op.div(&h, &safe)?;
    let half = op.onnx("Mul", &[(&relative).into(), Input::F32(0.5)], &[])?;
    let correction = op.onnx(
        "Where",
        &[(&valid).into(), (&half).into(), Input::F32(0.)],
        &[],
    )?;

    Ok(correction)
}
